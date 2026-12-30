"""Frozen consumer proof bodies must reproduce their actual packaged hardware."""

from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.backend.hls.lib.callable import export_callable_library
from uhls.backend.hls.uhir import format_uhir, parse_uhir
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.verify import export_hierarchical_stream_model, validate_stream_package
from uhls.backend.hls.verify.packaged import expand_stream_packages

from test.backend.test_stream_callable_contracts import _consumer_fsm
from test.regression.stream_library.run import prepare_pair
from test.regression.stream_memory_loops.cases import cases


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


class StreamPackageModelTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="uhls-stream-evidence-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def package(self, *, case="four", reset="sync+active_hi"):
        fsm, library = _consumer_fsm(case)
        path = self.directory / "original" / "consumer.uhlslib"
        exported = export_callable_library(fsm, path, library, Path.cwd(), reset=reset)
        destination = self.directory / "moved"
        shutil.copytree(path.parent, destination)
        shutil.rmtree(path.parent)
        payload = exported["components"]["callable_consume"]
        return payload, destination

    def validate(self, payload, root):
        return validate_stream_package("callable_consume", payload, library_root=root)

    def test_portable_evidence_validates_both_reset_polarities_without_mutating_package(self):
        for case, reset in (("zero", "sync+active_hi"), ("one", "sync+active_lo"), ("four", "sync+active_hi")):
            with self.subTest(case=case, reset=reset), tempfile.TemporaryDirectory(dir=self.directory) as temporary:
                saved = self.directory
                self.directory = Path(temporary)
                payload, root = self.package(case=case, reset=reset)
                before = deepcopy(payload)
                validated = self.validate(payload, root)
                self.assertEqual(validated.loop.bound, cases()[case].bound)
                self.assertEqual(validated.identity["reset"]["active"], reset.removeprefix("sync+active_"))
                self.assertEqual(payload, before)
                self.assertEqual(validated.identity["fsm_sha256"], _hash(payload["callable"]["stream"]["evidence"]["fsm"]))
                self.assertTrue(all(Path(asset["path"]).is_relative_to(root) for asset in validated.identity["assets"]))
                self.directory = saved

    def test_relative_package_requires_explicit_location(self):
        payload, root = self.package()
        with self.assertRaisesRegex(ValueError, "absolute HDL paths|library_root"):
            validate_stream_package("callable_consume", payload)
        self.validate(payload, root)

    def test_each_packaged_asset_is_content_bound(self):
        payload, root = self.package()
        for index, name in enumerate(payload["hdl"]["sources"]):
            with self.subTest(asset=index):
                path = root / name
                previous = path.read_bytes()
                path.write_bytes(previous + b"\n// stale asset\n")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    self.validate(payload, root)
                path.write_bytes(previous)
        (root / payload["hdl"]["sources"][-1]).unlink()
        with self.assertRaisesRegex(ValueError, "unavailable"):
            self.validate(payload, root)

    def test_updating_main_hdl_digest_cannot_substitute_unmodeled_hardware(self):
        payload, root = self.package()
        path = root / payload["hdl"]["sources"][0]
        text = path.read_text() + "\n// changed generated implementation\n"
        path.write_text(text)
        payload["callable"]["stream"]["evidence"]["hdl_sha256"][0] = _hash(text)
        with self.assertRaisesRegex(ValueError, "main HDL does not reproduce"):
            self.validate(payload, root)

    def test_frozen_fsm_local_definition_and_provenance_must_agree(self):
        original, root = self.package()
        for change in ("malformed FSM", "stale controller", "changed local wiring", "false bound", "false hierarchy", "wrong reset"):
            with self.subTest(change=change):
                payload = deepcopy(original)
                stream = payload["callable"]["stream"]
                evidence = stream["evidence"]
                if change == "malformed FSM":
                    evidence["fsm"] = "this is not a modular FSM artifact\n"
                elif change == "stale controller":
                    fsm = parse_uhir(evidence["fsm"])
                    fsm.controllers[0].emits[0].attributes["req_ready"] = False
                    evidence["fsm"] = format_uhir(fsm)
                elif change == "changed local wiring":
                    definition = parse_uglir(evidence["uglir"])
                    index = next(i for i, assignment in enumerate(definition.assigns) if assignment.target == "req_ready")
                    definition.assigns[index] = replace(definition.assigns[index], expr="0")
                    evidence["uglir"] = format_uglir(definition)
                elif change == "false bound":
                    stream["bound"] += 1
                elif change == "false hierarchy":
                    payload["callable"]["provenance"]["regions"] = ["invented_procedure"]
                else:
                    payload["callable"]["protocol"]["reset"]["active"] = "lo"
                    payload["ports"]["rst"]["active"] = "lo"
                with self.assertRaises(ValueError):
                    self.validate(payload, root)

    def test_frozen_primitive_timing_bindings_and_dependency_set_are_checked(self):
        original, root = self.package()
        for change in ("timing", "opcode", "defines", "unbound asset"):
            with self.subTest(change=change):
                payload = deepcopy(original)
                components = payload["callable"]["stream"]["evidence"]["components"]
                primitive = next(component for component in components.values() if "lt" in component["supports"])
                if change == "timing":
                    primitive["supports"]["lt"]["d"] = 2
                elif change == "opcode":
                    primitive["supports"]["lt"]["opcode"] = primitive["supports"]["add"]["opcode"]
                elif change == "defines":
                    payload["hdl"]["defines"] = ["UNRECORDED_BINDING=1"]
                else:
                    primitive["hdl"]["sources"] = ["sha256:" + "0" * 64]
                with self.assertRaises(ValueError):
                    self.validate(payload, root)

    def test_opaque_graph_hashes_and_physical_register_names_survive_scoped_expansion(self):
        pair = prepare_pair(cases()["four"], self.directory / "pair", package_polarity="active_lo")
        fsm, hardware, library = pair.imported
        before_fsm, before_hardware, before_library = format_uhir(fsm), format_uglir(hardware), deepcopy(library)
        model = export_hierarchical_stream_model(fsm, component_library=library)
        self.assertEqual(model.metadata["fsm_sha256"], _hash(before_fsm))
        # The regression saves a normalized text form; compare to the actual
        # lowerer's artifact, as used by checked publication's integrity guard.
        from uhls.backend.hls.uglir import lower_fsm_to_uglir
        actual = lower_fsm_to_uglir(fsm, component_library=library)
        self.assertEqual(model.metadata["uglir_sha256"], _hash(format_uglir(actual)))
        self.assertNotEqual(model.metadata["proof_uglir_sha256"], model.metadata["uglir_sha256"])
        self.assertEqual(list(model.metadata["imported_stream_models"]), ["proc_consume"])
        linked = model.metadata["imported_stream_models"]["proc_consume"]["linked_assets"]
        self.assertTrue(linked)
        self.assertTrue(all(hashlib.sha256(Path(asset["path"]).read_bytes()).hexdigest() == asset["sha256"]
                            for asset in linked))
        expanded, proof, libraries, identities = expand_stream_packages(fsm, actual, library)
        node_ids = [node.id for region in expanded.regions for node in region.nodes]
        self.assertEqual(len(node_ids), len(set(node_ids)))
        self.assertTrue(any(node.startswith("packaged_proc_consume__") for node in node_ids))
        self.assertEqual(set(libraries), {"proc_consume"})
        consumer = next(module for module in proof.modules if module.name == "uhls_fn_consume")
        actual_registers = {resource.id for resource in consumer.resources if resource.kind == "reg"}
        observed = [item for item in model.metadata["trace"] if item.get("imported")]
        self.assertTrue(observed)
        self.assertTrue(all(item["local_signal"] in actual_registers for item in observed))
        self.assertTrue(all("packaged_" not in item["signal"] for item in observed))
        # prepare_pair uses the actual CLI's port-aware allocation, which
        # inserts a scheduled i32 comparator-to-i1 predicate adapter.
        nodes = {node.id: node for region in expanded.regions for node in region.nodes}
        for loop in model.metadata["loops"]:
            self.assertIsNotNone(loop["predicate_id"])
            prefix = "root::u_" + loop["procedure_id"] + "::"
            comparison = nodes[loop["condition_id"]]
            self.assertEqual(comparison.result_type, "i32")
            stored = prefix + comparison.attributes["result_register"] + "_q"
            self.assertEqual(model.metadata["control_ranges"][stored], [0, 1])
            predicate = prefix + nodes[loop["predicate_id"]].attributes["result_register"] + "_q"
            self.assertIn(predicate, model.metadata["model_registers"])
        self.assertEqual(next(a.signal for a in proof.attachments if a.instance == "u_proc_consume" and a.port == "rst"), "rst")
        self.assertEqual(format_uhir(fsm), before_fsm)
        self.assertEqual(format_uglir(hardware), before_hardware)
        self.assertEqual(library, before_library)
        pair.check_package_unchanged()

    def test_package_primitive_binding_is_selected_in_its_own_scope(self):
        pair = prepare_pair(cases()["four"], self.directory / "pair")
        fsm, hardware, library = pair.imported
        expanded, proof, frozen, _ = expand_stream_packages(fsm, hardware, library)
        from uhls.backend.hls.streams import bounded_stream_loop_contracts
        from uhls.backend.hls.verify.hierarchy import _loop_primitives
        loops = bounded_stream_loop_contracts(expanded)
        # Freeze the consumer library independently, then corrupt only the
        # caller's semantic timing for a directly targeted consumer check.
        caller = deepcopy(library)
        caller["GEN_ALU"]["supports"]["lt"]["d"] = 2
        consumer_loops = {key: loop for key, loop in loops.items() if loop.kind == "consumer"}
        models, _, _ = _loop_primitives(expanded, proof, caller, consumer_loops, frozen)
        self.assertEqual(len(models), 2)
        with self.assertRaisesRegex(ValueError, "fixed combinational"):
            _loop_primitives(expanded, proof, caller, consumer_loops)

    def test_incompatible_caller_dependency_cannot_shadow_frozen_primitive(self):
        pair = prepare_pair(cases()["one"], self.directory / "pair")
        fsm, _, library = pair.imported
        caller = deepcopy(library)
        hdl = caller["GEN_ALU"]["hdl"]
        sources = hdl.get("sources", [hdl.get("source")])
        original = Path(sources[0])
        altered = self.directory / "caller_alu.v"
        altered.write_bytes(original.read_bytes() + b"\n// distinct caller implementation\n")
        hdl.pop("source", None)
        hdl["sources"] = [str(altered), *sources[1:]]
        with self.assertRaisesRegex(ValueError, "conflicting HDL module"):
            export_hierarchical_stream_model(fsm, component_library=caller)

    def test_extra_caller_macros_cannot_reconfigure_packaged_primitives(self):
        pair = prepare_pair(cases()["one"], self.directory / "pair")
        fsm, _, library = pair.imported
        caller = deepcopy(library)
        caller["GEN_ALU"]["hdl"]["defines"] = ["UNRECORDED_ALU_MODE=1"]
        with self.assertRaisesRegex(ValueError, "link defines.*frozen primitive configuration"):
            export_hierarchical_stream_model(fsm, component_library=caller)


if __name__ == "__main__":
    unittest.main()
