"""Inlining preserves loop edges and explicit local-array initialization."""

from __future__ import annotations

import unittest

from uhls.frontend import lower_source_to_uir
from uhls.interpreter import run_uir
from uhls.middleend.passes.opt import inline_calls
from uhls.middleend.uir import parse_module, pretty, verify_module


class InlineArrayTests(unittest.TestCase):
    def checked_inline(self, module):
        verify_module(module, require_ssa=True)
        inlined = verify_module(inline_calls(module), allow_calls=False, require_ssa=True)
        text = pretty(inlined)
        self.assertEqual(pretty(verify_module(parse_module(text), require_ssa=True)), text)
        return inlined

    def test_partial_local_initializer_runs_at_each_inlined_loop_call(self):
        module = lower_source_to_uir("""uint32_t helper(uint32_t x) {
            uint32_t values[3] = {x};
            uint32_t result = values[0] + values[2];
            values[2] = 9;
            return result;
        }
        uint32_t caller(uint32_t n) {
            uint32_t i = 0;
            uint32_t total = 0;
            for (i = 0; i < n; i = i + 1) {
                total = total + helper(i + 1);
            }
            return total;
        }""")
        inlined = self.checked_inline(module)
        for n in (0, 1, 4):
            for candidate in (module, inlined):
                with self.subTest(n=n, inlined=candidate is inlined):
                    result = run_uir(candidate.get_function("caller"), [n], module=candidate)
                    self.assertEqual(result.return_value, n * (n + 1) // 2)

    def test_conditional_successor_phis_keep_other_predecessor_values(self):
        module = parse_module("""func caller(use_call:i1, choose_left:i1) -> u8
block entry:
    cbr use_call, work, alternate
block work:
    value:u8 = call identity(7:u8)
    cbr choose_left, left, right
block alternate:
    cbr choose_left, left, right
block left:
    left_value:u8 = phi(work: value, alternate: 11:u8)
    br exit
block right:
    right_value:u8 = phi(work: value, alternate: 13:u8)
    br exit
block exit:
    result:u8 = phi(left: left_value, right: right_value)
    ret result
func identity(value:u8) -> u8
block entry:
    ret value
""")
        inlined = self.checked_inline(module)
        for use_call, choose_left, expected in ((1, 1, 7), (1, 0, 7), (0, 1, 11), (0, 0, 13)):
            with self.subTest(use_call=use_call, choose_left=choose_left):
                result = run_uir(inlined.get_function("caller"), [use_call, choose_left], module=inlined)
                self.assertEqual(result.return_value, expected)

    def test_call_in_a_self_loop_rewrites_its_own_phi_predecessor(self):
        module = parse_module("""func caller() -> u8
block entry:
    br loop
block loop:
    index:u8 = phi(entry: 0:u8, loop: next)
    next:u8 = call increment(index)
    more:i1 = lt next, 3:u8
    cbr more, loop, exit
block exit:
    ret next
func increment(value:u8) -> u8
block entry:
    result:u8 = add value, 1:u8
    ret result
""")
        inlined = self.checked_inline(module)
        self.assertEqual(run_uir(inlined.get_function("caller"), module=inlined).return_value, 3)


if __name__ == "__main__":
    unittest.main()
