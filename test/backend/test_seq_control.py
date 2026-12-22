from __future__ import annotations

import unittest

from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import parse_module


def _source(region):
    return next(node for node in region.nodes if node.attributes.get("role") == "source")


def _evaluate_control_regions(design, arguments):
    """Interpret retained branch/phi structure, independently of timing passes."""
    values = dict(arguments)
    selections = {}

    def value(operand):
        if operand in values:
            return values[operand]
        if operand in {"true", "false"}:
            return operand == "true"
        return int(operand.split(":")[0])

    def run(region_id):
        region = design.get_region(region_id)
        aliases = {mapping.node_id: mapping.source_id for mapping in region.mappings}
        for node in region.nodes:
            if node.opcode == "nop":
                continue
            if node.opcode == "branch":
                selected = bool(value(node.operands[0]))
                selections[node.id] = selected
                run(node.attributes["true_child" if selected else "false_child"])
                continue
            if node.opcode == "ret":
                return value(node.operands[0])
            if node.opcode == "phi":
                result = value(node.attributes["true_operand" if selections[node.attributes["merge_branch"]] else "false_operand"])
            else:
                operands = [value(operand) for operand in node.operands]
                result = {
                    "mov": lambda: operands[0],
                    "add": lambda: operands[0] + operands[1],
                    "sub": lambda: operands[0] - operands[1],
                    "mul": lambda: operands[0] * operands[1],
                    "gt": lambda: operands[0] > operands[1],
                    "lt": lambda: operands[0] < operands[1],
                }[node.opcode]()
            values[node.id] = result
            if node.id in aliases:
                values[aliases[node.id]] = result

    root = next(region for region in design.regions if _source(region).attributes.get("entry"))
    return run(root.id)


class StructuredSeqControlTests(unittest.TestCase):
    def test_nested_shared_join_phis_are_factored_and_preserve_values(self):
        module = lower_source_to_uir("""
            int32_t choose(int32_t x, int32_t s, int32_t t) {
                int32_t y;
                if (s > 0) {
                    if (t > 0) { y = x + 1; }
                    else { y = x + 2; }
                } else { y = x + 3; }
                if (t > 0) { y = y * 3; }
                return y;
            }
        """)
        # This is the ordinary frontend shape, not an artificial malformed phi.
        self.assertTrue(any(len(getattr(instruction, "incoming", ())) == 3
                            for block in module.functions[0].blocks for instruction in block.instructions))
        design = lower_module_to_seq(module)
        phis = [(region, node) for region in design.regions for node in region.nodes if node.opcode == "phi"]
        self.assertEqual(len(phis), 3)
        for region, phi in phis:
            branch = next(node for node in region.nodes if node.id == phi.attributes["merge_branch"])
            self.assertEqual(phi.operands, (phi.attributes["true_operand"], phi.attributes["false_operand"]))
            self.assertEqual(phi.attributes["incoming"], (branch.attributes["true_input_label"], branch.attributes["false_input_label"]))
        inner = next(region for region, phi in phis if "source_phi" in phi.attributes)
        self.assertEqual(inner.parent, "proc_choose")
        nested_children = [region for region in design.regions if region.parent == inner.id]
        self.assertEqual(len(nested_children), 2)
        types = _source(design.get_region("proc_choose")).attributes["value_types"]
        self.assertTrue(any("__merge_" in declaration for declaration in types))
        parsed = parse_uhir(format_uhir(design))
        self.assertEqual(format_uhir(parsed), format_uhir(design))
        for x in (-7, 0, 13):
            for s in (-1, 1):
                for t in (-1, 1):
                    expected = x + (1 if t > 0 else 2) if s > 0 else x + 3
                    if t > 0:
                        expected *= 3
                    for candidate in (design, parsed):
                        self.assertEqual(_evaluate_control_regions(candidate, {"x_0": x, "s_0": s, "t_0": t}), expected)

    def test_branch_waits_for_all_arm_live_ins_and_exports_true_producers(self):
        design = lower_module_to_seq(lower_source_to_uir("""
            int32_t choose(int32_t x, int32_t selector) {
                int32_t slow = x * 9;
                int32_t result;
                if (selector > 0) { result = slow + 1; }
                else { result = slow - 1; }
                return result;
            }
        """))
        proc = design.get_region("proc_choose")
        branch = next(node for node in proc.nodes if node.opcode == "branch")
        slow = next(mapping for mapping in proc.mappings if mapping.source_id.startswith("slow_"))
        self.assertIn((slow.node_id, branch.id), {(edge.source, edge.target) for edge in proc.edges if edge.kind == "data"})
        for key in ("true_child", "false_child"):
            arm = design.get_region(branch.attributes[key])
            self.assertIn(slow.source_id, _source(arm).attributes["live_ins"])
            self.assertTrue(_source(arm).attributes["live_outs"])
            self.assertTrue(all(mapping.node_id != branch.id for mapping in arm.mappings))
        phi = next(node for node in proc.nodes if node.opcode == "phi")
        self.assertIn((branch.id, phi.id), {(edge.source, edge.target) for edge in proc.edges if edge.kind == "data"})

    def test_multi_block_arm_keeps_every_operation_and_actual_exit_labels(self):
        module = parse_module("""
func choose(x:i32, select:i1) -> i32
block entry:
    cbr select, left, right
block left:
    a:i32 = add x, 1:i32
    br left_tail
block left_tail:
    b:i32 = mul a, 2:i32
    br join
block right:
    c:i32 = sub x, 3:i32
    br join
block join:
    result:i32 = phi(left_tail: b, right: c)
    ret result
""")
        design = lower_module_to_seq(module)
        proc = design.get_region("proc_choose")
        branch = next(node for node in proc.nodes if node.opcode == "branch")
        self.assertEqual(branch.attributes["true_input_label"], "left_tail")
        arm = design.get_region(branch.attributes["true_child"])
        self.assertEqual([node.opcode for node in arm.nodes if node.opcode != "nop"], ["add", "mul"])
        for selected in (False, True):
            self.assertEqual(_evaluate_control_regions(design, {"x": 4, "select": selected}), 10 if selected else 1)

    def test_nested_scalar_callees_remain_pure_and_shared(self):
        design = lower_module_to_seq(lower_source_to_uir("""
            int32_t helper(int32_t x) {
                int32_t y;
                if (x > 0) { y = x + 1; } else { y = x - 1; }
                return y;
            }
            int32_t top(int32_t x) {
                int32_t y;
                if (x > 2) { y = helper(x); } else { y = helper(0); }
                return y;
            }
        """), top="top")
        self.assertEqual(len([region for region in design.regions if region.id == "proc_helper"]), 1)
        for region in design.regions:
            if region.kind == "procedure":
                self.assertEqual(_source(region).attributes["effects"], "pure")
        calls = [node for region in design.regions for node in region.nodes if node.opcode == "call"]
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(node.attributes["effects"] == "pure" for node in calls))
        self.assertTrue(all(node.attributes["child"] == "proc_helper" for node in calls))

    def test_early_return_is_diagnosed_before_control_information_is_lost(self):
        module = parse_module("""
func choose(x:i32, select:i1) -> i32
block entry:
    cbr select, left, right
block left:
    ret x
block right:
    ret 0:i32
""")
        with self.assertRaisesRegex(ValueError, "one final return; early returns"):
            lower_module_to_seq(module)

    def test_overlapping_non_structured_arms_are_diagnosed(self):
        module = parse_module("""
func choose(select:i1, other:i1) -> i32
block entry:
    cbr select, left, right
block left:
    cbr other, shared, join
block right:
    br shared
block shared:
    br join
block join:
    ret 0:i32
""")
        with self.assertRaisesRegex(ValueError, "overlapping or irreducible region"):
            lower_module_to_seq(module)

    def test_phi_predecessor_mismatch_is_diagnosed(self):
        module = parse_module("""
func choose(x:i32, select:i1) -> i32
block entry:
    cbr select, left, right
block left:
    br join
block right:
    br join
block join:
    result:i32 = phi(left: x, entry: 0:i32)
    ret result
""")
        with self.assertRaisesRegex(ValueError, "does not match its branch predecessors"):
            lower_module_to_seq(module)


if __name__ == "__main__":
    unittest.main()
