"""Joint stream events survive ordinary typed allocation and portable linking."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_fsm_to_uglir
from uhls.backend.hls.lib.callable import export_callable_library, validate_callable_component, validate_callable_contract
from uhls.backend.hls.streams import bounded_stream_loop_contracts
from uhls.backend.hls.uhir import lower_module_to_seq, lower_seq_to_alloc
from uhls.backend.hls.verify.packaged import validate_stream_package
from uhls.middleend.uir import parse_module
from test.backend.test_modular_rtl import _library_and_graph
from test.backend.test_stream_callable_contracts import _typed_graph
from test.backend.test_stream_loops import _fsm, _nodes, _roundtrip
from test.regression.stream_join.cases import cases


def _allocate(source, *, top="stream_join", library=None):
    seq = lower_module_to_seq(parse_module(source), top=top,
                              call_bindings={"joiner": "callable_joiner"} if library else None,
                              component_library=library)
    return _roundtrip(lower_seq_to_alloc(_roundtrip(seq), executability_graph=_typed_graph()))


class StreamTransformContractTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.library, _ = _library_and_graph()

    def _package(self, source=None):
        source = source or cases()["four"].source
        fsm = _fsm(_allocate(source, top="joiner"))
        output = self.root / "joiner.uhlslib"
        payload = export_callable_library(fsm, output, self.library, Path.cwd(), reset="sync+active_lo")
        return fsm, output, payload["components"]["callable_joiner"]

    def test_all_cases_retain_joint_events_and_actual_typed_comparison(self):
        for name, case in cases().items():
            for algorithm, encoding in (("asap", "binary"), ("alap", "one_hot")):
                with self.subTest(case=name, algorithm=algorithm, encoding=encoding):
                    fsm = _fsm(_allocate(case.source), algorithm, encoding)
                    loop, = bounded_stream_loop_contracts(fsm).values()
                    self.assertEqual(loop.kind, "transform")
                    self.assertEqual(loop.bound, case.bound)
                    self.assertEqual(tuple(event[1:] for event in loop.stream_events),
                                     (("pop", "A"), ("pop", "B"), ("push", "C")))
                    self.assertIsNone(loop.accumulator_id)
                    self.assertIsNone(loop.pop_id)
                    nodes = _nodes(fsm)
                    self.assertEqual((nodes[loop.condition_id].opcode, nodes[loop.condition_id].result_type), ("lt", "i32"))
                    self.assertEqual(nodes[loop.predicate_id].opcode, "trunc")
                    self.assertEqual(sum(node.opcode == "loop" for node in nodes.values()), 1)
                    hardware = lower_fsm_to_uglir(fsm, self.library)
                    self.assertEqual({module.name for module in hardware.modules}, {"uhls_fn_stream_join", "uhls_fn_joiner"})
                    self.assertEqual(sum(resource.value.startswith("local_fifo<") for resource in hardware.resources), 3)

    def test_payload_dag_uses_existing_scalar_operations_without_a_sum_pattern(self):
        source = cases()["four"].source.replace(
            "value:u32 = add a, b", "difference:u32 = sub a, b\n    product:u32 = mul difference, 7:u32\n    value:u32 = xor product, a")
        fsm = _fsm(_allocate(source))
        loop, = bounded_stream_loop_contracts(fsm).values()
        body = next(region for region in fsm.regions if region.id == loop.body_id)
        self.assertTrue({"sub", "mul", "xor"} <= {node.opcode for node in body.nodes})
        lower_fsm_to_uglir(fsm, self.library)

    def test_saved_loop_cannot_change_joint_order_control_or_return_shape(self):
        allocated = _allocate(cases()["four"].source)
        loop, = bounded_stream_loop_contracts(allocated).values()
        mutations = {
            "joint order": lambda design: next(node for region in design.regions if region.id == loop.body_id
                                                for node in region.nodes if node.attributes.get("role") == "source").attributes.update(
                                                    effect_order=tuple(reversed([event[0] for event in loop.stream_events]))),
            "duplicate reader": lambda design: setattr(_nodes(design)[loop.stream_events[1][0]], "operands", ("A",)),
            "payload condition": lambda design: _nodes(design)[loop.loop_id].attributes.update(condition=loop.stream_events[0][0]),
            "wrong literal return": lambda design: setattr(next(node for region in design.regions if region.id == loop.procedure_id
                                                                  for node in region.nodes if node.opcode == "ret"), "operands", ("3:u32",)),
            "hidden call": lambda design: setattr(next(node for region in design.regions if region.id == loop.body_id
                                                        for node in region.nodes if node.opcode == "add" and node.id != loop.increment_id), "opcode", "call"),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                damaged = deepcopy(allocated)
                mutate(damaged)
                with self.assertRaises(ValueError):
                    lower_alloc_to_sched(damaged)

    def test_export_import_preserves_three_port_abi_and_keeps_leaf_opaque(self):
        _, output, component = self._package()
        contract = validate_callable_component("callable_joiner", component)
        stream = contract["stream"]
        self.assertEqual(stream["profile"], "bounded_transform_v1")
        self.assertEqual(stream["parameters"], [
            {"name": "A", "direction": "in", "element_type": "u32"},
            {"name": "B", "direction": "in", "element_type": "u32"},
            {"name": "C", "direction": "out", "element_type": "u32"},
        ])
        self.assertEqual(stream["events"], [{"operation": operation, "parameter": parameter}
                                            for operation, parameter in (("pop", "A"), ("pop", "B"), ("push", "C"))])
        self.assertEqual(component["ports"]["stream_C_ready"], {"dir": "input", "type": "i1"})
        self.assertEqual(component["ports"]["stream_C_valid"], {"dir": "output", "type": "i1"})
        self.assertEqual(component["ports"]["stream_C_data"], {"dir": "output", "type": "u32"})
        validate_stream_package("callable_joiner", component, library_root=output.parent)
        library = {**self.library, "callable_joiner": component}
        parent = cases()["four"].source.split("func joiner", 1)[0]
        fsm = _fsm(_allocate(parent, library=library))
        self.assertEqual([controller.attributes["region"] for controller in fsm.controllers], ["proc_stream_join"])
        self.assertEqual(bounded_stream_loop_contracts(fsm), {})
        hardware = lower_fsm_to_uglir(fsm, library)
        self.assertEqual([module.name for module in hardware.modules], ["uhls_fn_stream_join"])
        self.assertEqual(next(resource.value for resource in hardware.resources if resource.id == "u_proc_joiner"), "uhls_fn_joiner")

    def test_source_and_import_reject_endpoint_alias_direction_and_type(self):
        _, _, component = self._package()
        library = {**self.library, "callable_joiner": component}
        source = cases()["four"].source
        mutations = {
            "same reader": lambda text: text.replace("fork joiner(A, B, C)", "fork joiner(A, A, C)"),
            "wrong writer direction": lambda text: text.replace("fork joiner(A, B, C)", "fork joiner(A, B, C.reader)"),
            "wrong writer element": lambda text: text.replace("local C:stream<u32>", "local C:stream<u8>"),
        }
        for label, mutate in mutations.items():
            for imported in (False, True):
                with self.subTest(mutation=label, imported=imported):
                    changed = mutate(source)
                    if imported:
                        changed = changed.split("func joiner", 1)[0]
                    with self.assertRaises(ValueError):
                        _fsm(_allocate(changed, library=library if imported else None))

    def test_package_joint_order_rates_types_and_bound_are_evidence_checked(self):
        _, output, original = self._package()
        mutations = {
            "event order": lambda c: c["callable"]["stream"]["events"].reverse(),
            "event rate": lambda c: c["callable"]["stream"]["events"][0].update(rate=2),
            "parameter order": lambda c: c["callable"]["stream"]["parameters"].reverse(),
            "writer direction": lambda c: c["callable"]["stream"]["parameters"][2].update(direction="in"),
            "writer element": lambda c: c["callable"]["stream"]["parameters"][2].update(element_type="u8"),
            "bound": lambda c: c["callable"]["stream"].update(bound=3),
            "legacy reinterpretation": lambda c: c["callable"]["stream"].update(profile="bounded_consumer_v1"),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                changed = deepcopy(original)
                mutate(changed)
                with self.assertRaises(ValueError):
                    validate_stream_package("callable_joiner", changed, library_root=output.parent)

    def test_exact_count_result_rejects_signed_and_unsigned_overflow_in_source_and_saved_fsm(self):
        leaf = "func joiner" + cases()["four"].source.split("func joiner", 1)[1]
        for result_type, bound in (("u8", 256), ("i8", 128), ("i1", 1)):
            with self.subTest(result_type=result_type, bound=bound):
                source = leaf.replace("-> u32", f"-> {result_type}", 1).replace("lt index, 4:u32", f"lt index, {bound}:u32").replace("ret 4:u32", f"ret {bound}:{result_type}")
                with self.assertRaisesRegex(ValueError, "count .* not representable by return type"):
                    _fsm(_allocate(source, top="joiner"))
        fsm = _fsm(_allocate(leaf, top="joiner"))
        procedure = next(region for region in fsm.regions if region.kind == "procedure")
        next(node for node in procedure.nodes if node.attributes.get("role") == "source").attributes["return_type"] = "u2"
        next(node for node in procedure.nodes if node.opcode == "ret").operands = ("4:u2",)
        with self.assertRaisesRegex(ValueError, "count .* not representable by return type"):
            lower_fsm_to_uglir(fsm, self.library)

    def test_exact_count_result_accepts_unsigned_and_signed_boundaries_and_schema_checks_without_evidence_expansion(self):
        leaf = "func joiner" + cases()["four"].source.split("func joiner", 1)[1]
        _, _, original = self._package()
        for result_type, bound in (("u8", 255), ("i8", 127), ("i1", 0)):
            with self.subTest(result_type=result_type, bound=bound):
                source = leaf.replace("-> u32", f"-> {result_type}", 1).replace("lt index, 4:u32", f"lt index, {bound}:u32").replace("ret 4:u32", f"ret {bound}:{result_type}")
                fsm = _fsm(_allocate(source, top="joiner"))
                loop, = bounded_stream_loop_contracts(fsm).values()
                self.assertEqual(loop.bound, bound)
                lower_fsm_to_uglir(fsm, self.library)
        # Callable/saved hardware artifacts permit arbitrary integer widths,
        # even though source µIR currently restricts its scalar type spellings.
        for result_type, bound in (("u2", 3), ("i3", 3), ("u1", 1), ("i1", 0), ("u8", 255), ("i8", 127)):
            with self.subTest(schema_result_type=result_type, bound=bound):
                contract = deepcopy(original["callable"])
                contract["signature"]["return_type"] = result_type
                contract["stream"]["bound"] = bound
                validate_callable_contract(contract)
                contract["stream"]["bound"] = bound + 1
                with self.assertRaisesRegex(ValueError, "count .* not representable by return type"):
                    validate_callable_contract(contract)


if __name__ == "__main__":
    unittest.main()
