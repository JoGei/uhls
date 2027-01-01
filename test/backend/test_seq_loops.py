"""Semantic coverage for retained loop regions before scheduling or RTL."""

from __future__ import annotations

import unittest

from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.interpreter.uhir_interp import run_uhir
from uhls.middleend.uir import format_module, parse_module


def _source(region):
    return next(node for node in region.nodes if node.attributes.get("role") == "source")


def _evaluate(design, arguments):
    return run_uhir(design, arguments=arguments).return_value


class RetainedLoopSeqTests(unittest.TestCase):
    def test_zero_and_repeated_iterations_keep_simultaneous_swaps(self):
        module = parse_module("""
func swap(n:i32, a:i32, b:i32) -> i32
block entry:
    br header
block header:
    i:i32 = phi(entry: 0:i32, body: next)
    left:i32 = phi(entry: a, body: right)
    right:i32 = phi(entry: b, body: left)
    keep:i1 = lt i, n
    cbr keep, body, exit
block body:
    next:i32 = add i, 1:i32
    br header
block exit:
    scaled:i32 = mul left, 100:i32
    result:i32 = add scaled, right
    ret result
""")
        before = format_module(module)
        design = lower_module_to_seq(module)
        self.assertEqual(format_module(module), before, "loop export rewriting must not mutate input µIR")
        loops = [node for region in design.regions for node in region.nodes if node.opcode == "loop"]
        self.assertEqual(len(loops), 1)
        loop = loops[0]
        self.assertEqual(loop.operands, ())
        header = design.get_region(loop.attributes["header_child"])
        carries = [node for node in header.nodes if node.opcode == "phi"]
        self.assertEqual(len(carries), 3)
        self.assertTrue(all(node.attributes["loop_owner"] == loop.id for node in carries))
        self.assertEqual({node.attributes["backedge_operand"] for node in carries}, {"next", "left", "right"})
        for candidate in (design, parse_uhir(format_uhir(design))):
            for n in (-2, 0, 1, 2, 5):
                expected = 703 if n <= 0 or n % 2 == 0 else 307
                self.assertEqual(_evaluate(candidate, {"n": n, "a": 7, "b": 3}), expected)

    def test_nested_loops_branches_and_shared_calls_preserve_scope_and_values(self):
        module = lower_source_to_uir("""
            int32_t helper(int32_t x) { return x * 3 + 1; }
            int32_t nested(int32_t n) {
                int32_t i; int32_t j; int32_t total = 2;
                for (i = 0; i < n; i = i + 1) {
                    int32_t row = 0;
                    if (i > 0) {
                        for (j = 0; j < i; j = j + 1) {
                            if (j < 2) { row = row + helper(i + j); }
                            else { row = row - 1; }
                        }
                    }
                    total = total + row + helper(i);
                }
                if (total > 5) { total = total * 2; }
                return total;
            }
        """)
        design = lower_module_to_seq(module, top="nested")
        loops = [(region, node) for region in design.regions for node in region.nodes if node.opcode == "loop"]
        self.assertEqual(len(loops), 2)
        self.assertEqual(sum(region.id == "proc_helper" for region in design.regions), 1)
        self.assertEqual(sum(node.opcode == "branch" for region in design.regions for node in region.nodes), 3)
        self.assertTrue(all(_source(region).attributes["effects"] == "pure"
                            for region in design.regions if region.kind == "procedure"))
        for region, loop in loops:
            self.assertEqual(design.get_region(loop.attributes["header_child"]).parent, region.id)
            self.assertEqual(design.get_region(loop.attributes["body_child"]).parent, region.id)
            self.assertNotIn("static_trip_count", loop.attributes)
        for candidate in (design, parse_uhir(format_uhir(design))):
            for n in (-3, 0, 1, 2, 4, 6):
                expected = 2
                for i in range(n):
                    row = sum(3 * (i + j) + 1 if j < 2 else -1 for j in range(i))
                    expected += row + 3 * i + 1
                if expected > 5:
                    expected *= 2
                self.assertEqual(_evaluate(candidate, {"n_0": n}), expected)

    def test_inverted_predicate_and_empty_body_preserve_zero_iteration_result(self):
        # A header may itself update values while the body has no operations.
        module = parse_module("""
func countdown(n:i32) -> i32
block entry:
    br header
block header:
    current:i32 = phi(entry: n, body: next)
    next:i32 = sub current, 1:i32
    finished:i1 = lt current, 1:i32
    cbr finished, exit, body
block body:
    br header
block exit:
    ret current
""")
        design = lower_module_to_seq(module)
        loop = next(node for node in design.get_region("proc_countdown").nodes if node.opcode == "loop")
        self.assertFalse(loop.attributes["continue_on_true"])
        body = design.get_region(loop.attributes["body_child"])
        self.assertTrue(all(node.opcode == "nop" for node in body.nodes))
        for candidate in (design, parse_uhir(format_uhir(design))):
            for n in (-2, 0, 1, 4):
                self.assertEqual(_evaluate(candidate, {"n": n}), min(n, 0))

    def test_early_exit_and_irreducible_loop_are_explicit_errors(self):
        early_exit = """
func bad(n:i32, stop:i1) -> i32
block entry:
    br header
block header:
    i:i32 = phi(entry: 0:i32, latch: next)
    keep:i1 = lt i, n
    cbr keep, body, exit
block body:
    cbr stop, exit, latch
block latch:
    next:i32 = add i, 1:i32
    br header
block exit:
    ret 0:i32
"""
        with self.assertRaisesRegex(ValueError, "early exit"):
            lower_module_to_seq(parse_module(early_exit))
        irreducible = """
func bad(a:i1, b:i1) -> i32
block entry:
    cbr a, left, right
block left:
    br right
block right:
    cbr b, left, exit
block exit:
    ret 0:i32
"""
        with self.assertRaisesRegex(ValueError, "irreducible"):
            lower_module_to_seq(parse_module(irreducible))


if __name__ == "__main__":
    unittest.main()
