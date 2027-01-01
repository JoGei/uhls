"""Iteration ownership and honest timing for retained modular loops."""

from copy import deepcopy
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.sched.hierarchy import modular_predecessors, modular_static_phases
from uhls.backend.hls.sched.regions import is_loop_carry
from uhls.backend.hls.sched.timing_contracts import infer_modular_timing
from uhls.backend.hls.uhir import UHIRParseError, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from test.backend.test_modular_rtl import _library_and_graph


_SOURCE = """
int32_t top(int32_t x) {
    int32_t live = x * 9;
    int32_t sum = 3;
    int32_t i;
    for (i = 0; i < x; i = i + 1) { sum = sum + live; }
    return sum;
}
"""


def _allocate(source=_SOURCE):
    _, graph = _library_and_graph()
    return lower_seq_to_alloc(lower_module_to_seq(lower_source_to_uir(source), top="top"), executability_graph=graph)


def _fsm(design):
    return lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(design)))


def _loop(design):
    return next(node for region in design.regions for node in region.nodes if node.opcode == "loop")


def _facts(design, region="proc_top"):
    return next(node.attributes for node in design.get_region(region).nodes if node.attributes.get("role") == "source")


class ModularLoopContractTests(unittest.TestCase):
    def test_carries_are_iteration_storage_and_trip_counts_are_not_assumed(self):
        allocated = _allocate()
        _loop(allocated).attributes["trip_count"] = 1  # Unproved annotations are not timing guarantees.
        scheduled = lower_alloc_to_sched(allocated)
        loop = _loop(scheduled)
        header = scheduled.get_region(loop.attributes["header_child"])
        carries = [node for node in header.nodes if is_loop_carry(node)]
        self.assertGreaterEqual(len(carries), 2)
        static = {node.id for nodes in modular_static_phases(header).values() for node in nodes}
        for carry in carries:
            self.assertNotIn(carry.id, static)
            self.assertNotIn(carry.id, modular_predecessors(header))
            self.assertEqual(carry.attributes["timing"], "loop_carry")
            self.assertNotIn("capture_step", carry.attributes)
        facts = _facts(scheduled)
        self.assertEqual(facts["contract_composed_response_kind"], "unknown")
        self.assertEqual(facts["contract_response_kind"], "unknown")
        self.assertNotIn("contract_composed_response_upper", facts)
        self.assertNotIn("contract_uncontended_estimate", facts)
        self.assertIsNone(infer_modular_timing(scheduled)["proc_top"].upper)

    def test_unknown_loop_service_propagates_through_callers(self):
        source = _SOURCE.replace("top(", "iterated(") + """
        int32_t middle(int32_t x) { return iterated(x) + 1; }
        int32_t top(int32_t x) { return middle(x) + 2; }
        """
        fsm = _fsm(_allocate(source))
        for region in ("proc_top", "proc_middle", "proc_iterated"):
            self.assertEqual(_facts(fsm, region)["contract_composed_response_kind"], "unknown")
            self.assertNotIn("contract_composed_response_upper", _facts(fsm, region))
        for call in (node for region in fsm.regions for node in region.nodes if node.opcode == "call"):
            self.assertEqual(call.attributes["contract_service_kind"], "unknown")
            self.assertNotIn("contract_service_upper", call.attributes)
            self.assertEqual(call.attributes["contract_completion"], "handshake")
        library, _ = _library_and_graph()
        lower_fsm_to_uglir(parse_uhir(format_uhir(fsm)), library)

    def test_entry_dependencies_are_reconstructed_from_actual_iteration_uses(self):
        clean = _allocate()
        changed = deepcopy(clean)
        root = changed.get_region("proc_top")
        loop = _loop(changed)
        live = next(mapping.node_id for mapping in root.mappings if mapping.source_id.startswith("live_"))
        root.edges = [edge for edge in root.edges if not (edge.source == live and edge.target == loop.id)]
        for region in changed.regions:
            for node in region.nodes:
                if node.attributes.get("role") == "source":
                    node.attributes.update(live_ins=(), live_outs=(), value_types=())
        repaired = _fsm(changed)
        self.assertIn(live, modular_predecessors(repaired.get_region("proc_top"))[loop.id])
        self.assertEqual(repaired.controllers, _fsm(clean).controllers)

    def test_loop_initialization_cannot_read_its_own_iteration(self):
        allocated = _allocate()
        loop = _loop(allocated)
        header = allocated.get_region(loop.attributes["header_child"])
        carry = next(node for node in header.nodes if is_loop_carry(node))
        carry.attributes["initial_operand"] = carry.id
        carry.operands = (carry.id, carry.operands[1])
        with self.assertRaisesRegex(ValueError, "crosses control scopes"):
            lower_alloc_to_sched(allocated)

    def test_loop_values_must_leave_through_an_explicit_exit_export(self):
        allocated = _allocate()
        loop = _loop(allocated)
        header = allocated.get_region(loop.attributes["header_child"])
        carry = next(node for node in header.nodes if is_loop_carry(node))
        ret = next(node for node in allocated.get_region("proc_top").nodes if node.opcode == "ret")
        ret.operands = (carry.id,)
        with self.assertRaisesRegex(ValueError, "crosses control scopes"):
            lower_alloc_to_sched(allocated)

    def test_saved_transfers_and_timing_cannot_be_forged(self):
        library, _ = _library_and_graph()
        clean = _fsm(_allocate())
        parse_uhir(format_uhir(clean))
        changed = deepcopy(clean)
        _facts(changed)["contract_composed_response_upper"] = 7
        with self.assertRaisesRegex(ValueError, "stale modular timing"):
            lower_fsm_to_uglir(changed, library)
        for corrupt in ("source", "target", "guard"):
            changed = deepcopy(clean)
            emit = next(emit for emit in changed.controllers[0].emits if emit.attributes.get("transfer"))
            transfer = emit.attributes["transfer"][0]
            target, value = transfer.split("<-", 1)
            if corrupt == "source":
                emit.attributes["transfer"] = (target + "<-missing",)
            elif corrupt == "target":
                emit.attributes["transfer"] = ("missing<-" + value,)
            else:
                emit.attributes["when"] = "true"
            with self.subTest(corrupt=corrupt):
                if corrupt == "guard":
                    with self.assertRaisesRegex(ValueError, "stale modular controller"):
                        lower_fsm_to_uglir(changed, library)
                else:
                    with self.assertRaises(UHIRParseError):
                        parse_uhir(format_uhir(changed))


if __name__ == "__main__":
    unittest.main()
