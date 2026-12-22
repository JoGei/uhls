"""Memory event typing, effect order and artifact integrity before RTL."""

from copy import deepcopy
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.alloc import ExecutabilityGraph
from uhls.backend.hls.memory import is_memory_operation, memory_endpoint
from uhls.backend.hls.sched.hierarchy import modular_predecessors, modular_static_phases, validate_modular_profile
from uhls.backend.hls.sched.timing_contracts import infer_modular_timing
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import ReturnOp, parse_module
from test.backend.test_modular_rtl import _library_and_graph


_SOURCE = """
int32_t helper(int32_t a[8], int32_t b[8], int32_t x) {
    a[0] = x;
    int32_t old = b[0];
    b[1] = old + 1;
    return a[1];
}
int32_t top(int32_t A[8], int32_t B[8], int32_t x) {
    A[0] = x;
    int32_t live = x * 7;
    if (x > 0) { B[0] = live; } else { A[1] = live; }
    int32_t result = helper(A, A, x);
    int32_t i;
    for (i = 0; i < 2; i = i + 1) { B[i] = A[i]; }
    return result + B[0];
}
"""


def _source(region):
    return next(node for node in region.nodes if node.attributes.get("role") == "source")


def _allocate(source=_SOURCE, *, module=None, graph=None):
    if graph is None:
        _, graph = _library_and_graph()
    sequence = lower_module_to_seq(lower_source_to_uir(source) if module is None else module, top="top")
    return lower_seq_to_alloc(parse_uhir(format_uhir(sequence)), executability_graph=graph)


def _fsm(allocated):
    design = parse_uhir(format_uhir(allocated))
    for lower in (lower_alloc_to_sched, lower_sched_to_bind, lower_bind_to_fsm):
        design = parse_uhir(format_uhir(lower(design)))
    return design


class ModularMemoryContractTests(unittest.TestCase):
    def test_memory_has_event_storage_without_primitive_fu_or_fixed_deadline(self):
        _, graph = _library_and_graph()
        graph = ExecutabilityGraph(graph.functional_units,
                                   tuple(op for op in graph.operations if op not in {"load", "store"}),
                                   tuple(edge for edge in graph.edges if edge[1] not in {"load", "store"}),
                                   graph.support_types)
        fsm = _fsm(_allocate(graph=graph))
        resources = {resource.id: resource for resource in fsm.resources}
        for region in fsm.regions:
            static_ids = {node.id for nodes in modular_static_phases(region).values() for node in nodes}
            for node in region.nodes:
                if not is_memory_operation(node):
                    continue
                self.assertEqual(node.attributes["class"], "CTRL")
                self.assertEqual(node.attributes["timing"], "memory")
                self.assertEqual(node.attributes["memory_type"], "i32")
                self.assertEqual(node.attributes["completion"], f"resp_fire_{memory_endpoint(node)}")
                self.assertNotIn("bind", node.attributes)
                self.assertNotIn("capture_step", node.attributes)
                self.assertNotIn(node.id, static_ids)
                if node.opcode == "load":
                    register = resources[node.attributes["result_register"]]
                    self.assertEqual((register.kind, register.value), ("reg", "i32"))
                else:
                    self.assertNotIn("result_register", node.attributes)
        for procedure in ("proc_top", "proc_helper"):
            attributes = _source(fsm.get_region(procedure)).attributes
            self.assertEqual(attributes["contract_composed_response_kind"], "unknown")
            self.assertNotIn("contract_composed_response_upper", attributes)
            self.assertIsNone(infer_modular_timing(fsm)[procedure].upper)

    def test_effect_order_crosses_aliases_calls_branches_and_iterations(self):
        allocated = _allocate()
        scheduled = lower_alloc_to_sched(allocated)
        top = scheduled.get_region("proc_top")
        order = _source(top).attributes["effect_order"]
        kinds = {node.id: node.opcode for node in top.nodes}
        self.assertEqual([kinds[node_id] for node_id in order], ["store", "branch", "call", "loop", "load"])
        for region in scheduled.regions:
            local = _source(region).attributes["effect_order"]
            predecessors = modular_predecessors(region)
            for earlier, later in zip(local, local[1:]):
                self.assertIn(earlier, predecessors[later])
        helper = scheduled.get_region("proc_helper")
        memory = [node for node in helper.nodes if is_memory_operation(node)]
        self.assertEqual({node.operands[0] for node in memory}, {"a", "b"})
        call = next(node for node in top.nodes if node.opcode == "call")
        self.assertEqual(call.operands[1:3], ("A", "A"))
        self.assertEqual(sum(region.id == "proc_helper" for region in scheduled.regions), 1)

    def test_missing_effect_edges_repair_identically_despite_forged_purity(self):
        clean = _allocate()
        clean.regions = [region for region in clean.regions if region.kind != "executability"]
        changed = deepcopy(clean)
        validate_modular_profile(clean)
        for region in changed.regions:
            order = _source(region).attributes["effect_order"]
            pairs = set(zip(order, order[1:]))
            region.edges = [edge for edge in region.edges if (edge.source, edge.target) not in pairs]
            for node in region.nodes:
                if node.opcode == "call" or node.attributes.get("role") == "source":
                    node.attributes["effects"] = "pure"
        rebuilt = _fsm(changed)
        self.assertEqual(rebuilt.controllers, _fsm(clean).controllers)
        self.assertEqual(infer_modular_timing(rebuilt), infer_modular_timing(_fsm(clean)))

    def test_incomplete_or_duplicate_effect_trace_is_rejected(self):
        for modification in ("missing", "duplicate", "foreign"):
            with self.subTest(modification=modification):
                allocated = _allocate()
                source = _source(allocated.get_region("proc_top"))
                trace = source.attributes["effect_order"]
                source.attributes["effect_order"] = {
                    "missing": trace[1:], "duplicate": (*trace, trace[0]), "foreign": (*trace, "unknown"),
                }[modification]
                with self.assertRaisesRegex(ValueError, "complete unique effect_order"):
                    lower_alloc_to_sched(allocated)

    def test_whole_array_forwarding_accepts_unsized_formals_and_checks_fixed_shapes(self):
        valid = parse_module("""
func helper(a:i32[]) -> i32
block entry:
    value:i32 = load a[0:i32]
    ret value
func top(A:i32[8]) -> i32
block entry:
    result:i32 = call helper(A)
    ret result
""")
        allocated = _allocate(module=valid)
        self.assertEqual(lower_alloc_to_sched(allocated).schedule.kind, "modular")
        invalid_selector = deepcopy(allocated)
        call = next(node for node in invalid_selector.get_region("proc_top").nodes if node.opcode == "call")
        call.operands = ("helper", "0:memref<i32, 8>")
        with self.assertRaisesRegex(ValueError, "forward a whole-array parameter"):
            lower_alloc_to_sched(invalid_selector)
        for signature in ("memref<i16>", "memref<i32, 4>"):
            with self.subTest(signature=signature):
                bad = deepcopy(allocated)
                _source(bad.get_region("proc_helper")).attributes["param_types"] = (signature,)
                with self.assertRaisesRegex(ValueError, "argument 1 .*expected|memory_type|element type"):
                    lower_alloc_to_sched(bad)

    def test_memory_operand_and_element_contracts_are_not_silently_adapted(self):
        for field in ("base", "address", "store_value", "load_type", "memory_type", "primitive_bind"):
            with self.subTest(field=field):
                allocated = _allocate("int32_t top(int32_t A[8], int32_t x) { A[0] = x; return A[0]; }")
                store = next(node for node in allocated.get_region("proc_top").nodes if node.opcode == "store")
                load = next(node for node in allocated.get_region("proc_top").nodes if node.opcode == "load")
                if field == "base": store.operands = ("x_0", *store.operands[1:])
                if field == "address": store.operands = ("A", "1:u64", store.operands[2])
                if field == "store_value": store.operands = (*store.operands[:2], "1:i16")
                if field == "load_type": load.result_type = "i16"
                if field == "memory_type": load.attributes["memory_type"] = "u32"
                if field == "primitive_bind": load.attributes["bind"] = "RAM0"
                with self.assertRaisesRegex(ValueError, "modular (memory|load|store)"):
                    lower_alloc_to_sched(allocated)
        for element in ("i1", "i7", "u12"):
            module = parse_module("func top(A:i32[]) -> i32\nblock entry:\n    value:i32 = load A[0:i32]\n    ret value\n")
            sequence = lower_module_to_seq(module, top="top")
            _source(sequence.get_region("proc_top")).attributes["param_types"] = (f"memref<{element}>",)
            with self.assertRaisesRegex(ValueError, "byte-sized integer"):
                _, graph = _library_and_graph()
                lower_seq_to_alloc(sequence, executability_graph=graph)

    def test_typed_literals_in_void_effects_roundtrip_without_fake_results(self):
        module = parse_module("""
func helper(a:i32[], x:i32) -> i32
block entry:
    store a[0:i32], 9:i32
    ret 0:i32
func top(A:i32[8]) -> i32
block entry:
    call helper(A, 7:i32)
    ret 1:i32
""")
        module.get_function("helper").return_type = None
        module.get_function("helper").blocks[0].terminator = ReturnOp()
        sequence = lower_module_to_seq(module, top="top")
        parsed = parse_uhir(format_uhir(sequence))
        for original_region, parsed_region in zip(sequence.regions, parsed.regions):
            original = {node.id: node for node in original_region.nodes}
            for node in parsed_region.nodes:
                self.assertEqual(node.operands, original[node.id].operands)
                self.assertEqual(node.result_type, original[node.id].result_type)
        _fsm(_allocate(module=module))

    def test_stale_saved_controller_after_effect_reordering_is_rejected(self):
        allocated = _allocate("int32_t top(int32_t A[8], int32_t B[8], int32_t x) { A[0]=x; B[0]=x; return x; }")
        fsm = _fsm(allocated)
        root = fsm.get_region("proc_top")
        source = _source(root)
        order = source.attributes["effect_order"]
        source.attributes["effect_order"] = tuple(reversed(order))
        root.edges = [edge for edge in root.edges if edge.source not in order or edge.target not in order]
        library, _ = _library_and_graph()
        with self.assertRaisesRegex(ValueError, "controller|phase|timing"):
            lower_fsm_to_uglir(fsm, library)


if __name__ == "__main__":
    unittest.main()
