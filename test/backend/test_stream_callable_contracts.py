"""Portable leaf packages retain their stream ABI and generated control evidence."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls import lower_alloc_to_sched, lower_fsm_to_uglir
from uhls.backend.hls.lib.callable import export_callable_library, validate_callable_component
from uhls.backend.hls.lib.merge_component_libraries import merged_component_library_payload
from uhls.backend.hls.streams import bounded_stream_loop_contracts
from uhls.backend.hls.uhir import lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.backend.hls.uglir import parse_uglir
from uhls.middleend.uir import parse_module
from uhls.cli import _load_executability_graph
from test.backend.test_modular_rtl import _library_and_graph
from test.backend.test_stream_loops import _fsm
from test.regression.stream_memory_loops.cases import cases


def _consumer_fsm(name="four", algorithm="asap", encoding="binary"):
    library, graph = _library_and_graph()
    module = parse_module(cases()[name].source)
    seq = lower_module_to_seq(module, top="consume")
    return _fsm(lower_seq_to_alloc(seq, executability_graph=graph), algorithm, encoding), library


def _typed_graph():
    root = Path(__file__).resolve().parents[2]
    with patch.dict("os.environ", {"UHLS_ROOT": str(root)}):
        return _load_executability_graph(root / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json")


class StreamCallableContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def _export(self, name="four", *, algorithm="asap", encoding="binary", reset="sync+active_hi"):
        fsm, library = _consumer_fsm(name, algorithm, encoding)
        output = self.root / (name + algorithm + encoding + reset) / "consumer.uhlslib"
        package = export_callable_library(fsm, output, library, Path.cwd(), reset=reset)
        return fsm, output, package["components"]["callable_consume"]

    def test_standalone_consumer_exports_real_loop_and_exact_stream_ports(self):
        for name, algorithm, encoding, reset in (
            ("zero", "asap", "binary", "sync+active_hi"),
            ("one", "alap", "one_hot", "sync+active_lo"),
            ("four", "asap", "one_hot", "sync+active_hi"),
        ):
            with self.subTest(case=name):
                fsm, output, component = self._export(name, algorithm=algorithm, encoding=encoding, reset=reset)
                contract = validate_callable_component("callable_consume", component)
                stream = contract["stream"]
                self.assertEqual(stream["bound"], cases()[name].bound)
                self.assertEqual(contract["signature"]["params"], [{"name": "input", "type": "istream<u32>"}])
                self.assertNotIn("input", component["ports"])
                self.assertEqual(component["ports"]["stream_input_ready"], {"dir": "output", "type": "i1"})
                self.assertEqual(component["ports"]["stream_input_data"], {"dir": "input", "type": "u32"})
                evidence = stream["evidence"]
                stored = parse_uhir(evidence["fsm"])
                self.assertEqual(stored.controllers, fsm.controllers)
                self.assertEqual(len(bounded_stream_loop_contracts(stored)), 1)
                self.assertEqual(stored.component_libraries, [])
                definition = parse_uglir(evidence["uglir"])
                self.assertEqual(definition.name, "uhls_fn_consume")
                self.assertEqual(definition.component_libraries, [])
                self.assertEqual(definition.modules, [])
                hashes = [hashlib.sha256((output.parent / path).read_bytes()).hexdigest()
                          for path in component["hdl"]["sources"]]
                self.assertEqual(hashes, evidence["hdl_sha256"])
                self.assertTrue(all(path.startswith("sha256:")
                                    for primitive in evidence["components"].values()
                                    for path in primitive["hdl"]["sources"]))

    def test_relocation_and_merge_preserve_evidence_without_build_paths(self):
        _, output, component = self._export()
        relocated = self.root / "relocated"
        shutil.copytree(output.parent, relocated)
        merge_path = self.root / "merged.uhlslib"
        merged = merged_component_library_payload([output, relocated / output.name], merge_path)
        copied = merged["components"]["callable_consume"]
        self.assertEqual(copied["callable"], component["callable"])
        self.assertNotIn(str(Path.cwd()), json.dumps(copied["callable"]))
        for source in copied["hdl"]["sources"]:
            self.assertTrue((merge_path.parent / source).is_file())
        validate_callable_component("callable_consume", copied)

    def test_rejects_unsupported_stream_contracts_and_missing_evidence(self):
        _, _, original = self._export()
        mutations = {
            "writer": lambda c: c["callable"]["signature"]["params"][0].update(type="ostream<u32>"),
            "wrong sum type": lambda c: c["callable"]["signature"].update(return_type="u8"),
            "negative bound": lambda c: c["callable"]["stream"].update(bound=-1),
            "boolean bound": lambda c: c["callable"]["stream"].update(bound=True),
            "unknown profile": lambda c: c["callable"]["stream"].update(profile="general_streams"),
            "missing model": lambda c: c["callable"]["stream"]["evidence"].pop("fsm"),
            "missing source identity": lambda c: c["callable"]["stream"]["evidence"]["hdl_sha256"].pop(),
            "unportable primitive": lambda c: next(iter(c["callable"]["stream"]["evidence"]["components"].values()))["hdl"].update(sources=["original-build/alu.v"]),
            "extra port": lambda c: c["ports"].update(input={"dir": "input", "type": "u32"}),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                changed = deepcopy(original)
                mutate(changed)
                with self.assertRaises(ValueError):
                    validate_callable_component("callable_consume", changed)

    def test_parent_export_rejected_and_bodyless_link_keeps_consumer_opaque(self):
        library, graph = _library_and_graph()
        _, _, component = self._export()
        library["callable_consume"] = component
        parent_source = cases()["four"].source.split("func consume", 1)[0]
        seq = lower_module_to_seq(parse_module(parent_source), top="memory_loop",
                                  call_bindings={"consume": "callable_consume"}, component_library=library)
        fsm = _fsm(lower_seq_to_alloc(seq, executability_graph=graph))
        self.assertEqual([c.attributes["region"] for c in fsm.controllers], ["proc_memory_loop"])
        self.assertEqual([c.kind for c in bounded_stream_loop_contracts(fsm).values()], ["producer"])
        hardware = lower_fsm_to_uglir(fsm, library)
        self.assertEqual([module.name for module in hardware.modules], ["uhls_fn_memory_loop"])
        instance, = [resource for resource in hardware.resources if resource.id == "u_proc_consume"]
        self.assertEqual(instance.value, "uhls_fn_consume")
        self.assertTrue(any("proc_consume_stream_input_ready" in assignment.expr for assignment in hardware.assigns))
        rejected = self.root / "unsupported-parent.uhlslib"
        with self.assertRaisesRegex(ValueError, "standalone source-defined bounded leaf"):
            export_callable_library(fsm, rejected, library, Path.cwd())
        self.assertFalse(rejected.exists())

    def test_typed_library_allocation_retains_physical_comparison_and_predicate_capture(self):
        library, _ = _library_and_graph()
        graph = _typed_graph()
        for name in ("zero", "four"):
            with self.subTest(case=name):
                seq = lower_module_to_seq(parse_module(cases()[name].source), top="memory_loop")
                fsm = _fsm(lower_seq_to_alloc(seq, executability_graph=graph))
                hardware = lower_fsm_to_uglir(fsm, library)
                nodes = {node.id: node for region in fsm.regions for node in region.nodes}
                for loop in bounded_stream_loop_contracts(fsm).values():
                    compare, predicate = nodes[loop.condition_id], nodes[loop.predicate_id]
                    self.assertEqual((compare.opcode, compare.result_type), ("lt", "i32"))
                    self.assertEqual((predicate.opcode, predicate.result_type), ("trunc", "i1"))
                    self.assertEqual(predicate.operands, (compare.id,))
                    self.assertEqual(predicate.attributes["capture_step"], compare.attributes["capture_step"] + 1)
                    module = next(module for module in hardware.modules if module.name == "uhls_fn_" + loop.procedure_id.removeprefix("proc_"))
                    reset_targets = {update.target for block in module.seq_blocks for update in block.reset_updates}
                    compare_register = compare.attributes["result_register"] + "_q"
                    predicate_register = predicate.attributes["result_register"] + "_q"
                    self.assertTrue({compare_register, predicate_register} <= reset_targets)
                    capture, = [update for block in module.seq_blocks for update in block.updates
                                if update.target == predicate_register]
                    self.assertIn(compare_register + "[0:0]", capture.value)
                    self.assertIsNotNone(capture.enable)

    def test_comparison_adapter_metadata_and_data_source_must_be_canonical(self):
        graph = _typed_graph()
        seq = lower_module_to_seq(parse_module(cases()["four"].source), top="consume")
        allocated = lower_seq_to_alloc(seq, executability_graph=graph)
        loop, = bounded_stream_loop_contracts(allocated).values()
        mutations = {
            "source type": lambda node: node.attributes.update(source_type="u32"),
            "target type": lambda node: node.attributes.update(target_type="i2"),
            "allocated delay": lambda node: node.attributes.update(delay=1),
            "initiation interval": lambda node: node.attributes.update(ii=1),
            "wrong class": lambda node: node.attributes.update({"class": "GEN_ALU"}),
            "different operation": lambda node: setattr(node, "opcode", "bitcast"),
            "different input": lambda node: setattr(node, "operands", ("index",)),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                damaged = deepcopy(allocated)
                predicate = next(node for region in damaged.regions for node in region.nodes if node.id == loop.predicate_id)
                mutate(predicate)
                with self.assertRaises(ValueError):
                    lower_alloc_to_sched(damaged)
        stale = _fsm(allocated)
        predicate = next(node for region in stale.regions for node in region.nodes if node.id == loop.predicate_id)
        predicate.attributes["delay"] = 0
        library, _ = _library_and_graph()
        with self.assertRaisesRegex(ValueError, "canonical comparison-to-i1 allocation adapter"):
            lower_fsm_to_uglir(stale, library)


if __name__ == "__main__":
    unittest.main()
