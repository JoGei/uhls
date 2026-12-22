from __future__ import annotations

import copy
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.alloc import dummy_executability_graph
from uhls.backend.hls.sched.hierarchy import modular_predecessors, validate_modular_profile
from uhls.backend.hls.sched.regions import ensure_modular_value_dependencies
from uhls.backend.hls.sched.timing_contracts import infer_modular_timing
from uhls.backend.hls.uhir import UHIRSourceMap, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir


_SOURCE = """
int32_t top(int32_t x, int32_t select, int32_t nested) {
    int32_t live = x * 9;
    int32_t result;
    if (select > 0) {
        if (nested > 0) { result = live + 1; }
        else { result = live - 1; }
    } else { result = live + 2; }
    return result;
}
"""


def _allocate(source=_SOURCE):
    return lower_seq_to_alloc(lower_module_to_seq(lower_source_to_uir(source), top="top"),
                              executability_graph=dummy_executability_graph())


def _fsm(design):
    return lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(design)))


def _root_branch(design):
    root = design.get_region("proc_top")
    branch = next(node for node in root.nodes if node.opcode == "branch")
    return root, branch


def _remove_live_in_edge(design):
    root, branch = _root_branch(design)
    producer = next(mapping.node_id for mapping in root.mappings if mapping.source_id.startswith("live_"))
    root.edges = [edge for edge in root.edges if not (edge.source == producer and edge.target == branch.id)]
    return producer, branch.id


class ModularControlValidationTests(unittest.TestCase):
    def test_missing_activation_edge_is_reconstructed_from_actual_nested_uses(self):
        allocated = _allocate()
        clean = _fsm(allocated)
        changed = copy.deepcopy(allocated)
        producer, branch = _remove_live_in_edge(changed)
        for region in changed.regions:
            for node in region.nodes:
                if node.attributes.get("role") == "source":
                    node.attributes.update(live_ins=(), live_outs=(), value_types=())
        repaired = _fsm(parse_uhir(format_uhir(changed)))
        self.assertIn(producer, modular_predecessors(repaired.get_region("proc_top"))[branch])
        self.assertEqual(repaired.controllers, clean.controllers)
        self.assertEqual(infer_modular_timing(repaired), infer_modular_timing(clean))
        before = format_uhir(repaired)
        validate_modular_profile(repaired)
        validate_modular_profile(repaired)
        self.assertEqual(format_uhir(repaired), before)

    def test_saved_fsm_repairs_graph_without_blessing_stale_control_or_timing(self):
        clean = _fsm(_allocate())
        repaired = copy.deepcopy(clean)
        _remove_live_in_edge(repaired)
        lower_fsm_to_uglir(repaired)
        self.assertEqual(repaired.controllers, clean.controllers)
        for corrupt in ("controller", "contract"):
            with self.subTest(corrupt=corrupt):
                changed = copy.deepcopy(clean)
                _, branch_id = _remove_live_in_edge(changed)
                if corrupt == "controller":
                    emit = next(emit for emit in changed.controllers[0].emits
                                if any(capture.endswith("<-" + branch_id) for capture in emit.attributes.get("capture", ())))
                    emit.attributes["when"] = "true"
                    message = "stale modular controller"
                else:
                    source = next(node for node in changed.get_region("proc_top").nodes if node.attributes.get("role") == "source")
                    source.attributes["contract_composed_response_lower"] += 1
                    message = "stale modular timing contract"
                with self.assertRaisesRegex(ValueError, message):
                    lower_fsm_to_uglir(changed)

    def test_phi_cannot_read_the_other_arm_even_when_selection_metadata_matches(self):
        for artifact in (_allocate(), _fsm(_allocate())):
            with self.subTest(stage=artifact.stage):
                root, _ = _root_branch(artifact)
                phi = next(node for node in root.nodes if node.opcode == "phi")
                false_value = phi.attributes["false_operand"]
                phi.operands = (false_value, false_value)
                phi.attributes["true_operand"] = false_value
                action = lower_alloc_to_sched if artifact.stage == "alloc" else lower_fsm_to_uglir
                with self.assertRaisesRegex(ValueError, "unavailable from its selected arm"):
                    action(artifact)

    def test_phi_cannot_skip_a_nested_merge(self):
        allocated = _allocate()
        root, outer = _root_branch(allocated)
        inner_region = allocated.get_region(outer.attributes["true_child"])
        inner = next(node for node in inner_region.nodes if node.opcode == "branch")
        leaf = allocated.get_region(inner.attributes["true_child"])
        value = next(mapping.source_id for mapping in leaf.mappings if mapping.source_id.startswith("result_"))
        phi = next(node for node in root.nodes if node.opcode == "phi")
        phi.operands = (value, phi.operands[1])
        phi.attributes["true_operand"] = value
        with self.assertRaisesRegex(ValueError, "merge nested control values"):
            lower_alloc_to_sched(allocated)

    def test_ordinary_operations_cannot_read_sibling_or_descendant_values(self):
        for consumer_scope in ("sibling", "parent"):
            with self.subTest(consumer_scope=consumer_scope):
                allocated = _allocate()
                root, branch = _root_branch(allocated)
                false_region = allocated.get_region(branch.attributes["false_child"])
                foreign = next(mapping.source_id for mapping in false_region.mappings if mapping.source_id.startswith("result_"))
                if consumer_scope == "parent":
                    consumer = next(node for node in root.nodes if node.opcode == "ret")
                    consumer.operands = (foreign,)
                else:
                    true_region = allocated.get_region(branch.attributes["true_child"])
                    consumer = next(node for node in true_region.nodes if node.opcode == "branch")
                    # Preserve a boolean condition type so scope validation is the failing check.
                    producer = next(node for node in false_region.nodes if node.id == next(mapping.node_id for mapping in false_region.mappings if mapping.source_id == foreign))
                    producer.result_type = "i1"
                    consumer.operands = (foreign,)
                    root_phi = next(node for node in root.nodes if node.opcode == "phi")
                    root_phi.operands = (root_phi.operands[0], "0:i32")
                    root_phi.attributes["false_operand"] = "0:i32"
                with self.assertRaisesRegex(ValueError, "crosses control scopes"):
                    lower_alloc_to_sched(allocated)

    def test_procedure_wide_alias_and_node_id_collisions_are_rejected(self):
        for collision in ("other_alias", "node_id", "parameter"):
            with self.subTest(collision=collision):
                allocated = _allocate()
                root, branch = _root_branch(allocated)
                false_region = allocated.get_region(branch.attributes["false_child"])
                producer = next(node for node in false_region.nodes if node.result_type == "i32")
                if collision == "other_alias":
                    alias = next(mapping.source_id for mapping in root.mappings if mapping.source_id.startswith("live_"))
                elif collision == "node_id":
                    alias = next(node.id for node in root.nodes if node.result_type == "i32")
                else:
                    alias = "x_0"
                false_region.mappings.append(UHIRSourceMap(producer.id, alias))
                with self.assertRaisesRegex(ValueError, "ambiguous value mapping"):
                    lower_alloc_to_sched(allocated)

    def test_unknown_value_is_not_hidden_by_saved_type_metadata(self):
        allocated = _allocate()
        root, branch = _root_branch(allocated)
        false_region = allocated.get_region(branch.attributes["false_child"])
        operation = next(node for node in false_region.nodes if node.opcode == "add")
        operation.operands = ("missing", operation.operands[1])
        source = next(node for node in root.nodes if node.attributes.get("role") == "source")
        source.attributes["value_types"] += ("missing:i32",)
        with self.assertRaisesRegex(ValueError, "has no scalar producer"):
            lower_alloc_to_sched(allocated)

    def test_forward_live_in_that_depends_on_its_own_branch_is_rejected_as_a_cycle(self):
        allocated = _allocate()
        root, branch = _root_branch(allocated)
        phi_value = next(mapping.source_id for mapping in root.mappings
                         if next(node for node in root.nodes if node.id == mapping.node_id).opcode == "phi")
        false_region = allocated.get_region(branch.attributes["false_child"])
        operation = next(node for node in false_region.nodes if node.opcode == "add")
        operation.operands = (phi_value, operation.operands[1])
        with self.assertRaisesRegex(ValueError, "cyclic operation dependency"):
            lower_alloc_to_sched(allocated)


if __name__ == "__main__":
    unittest.main()
