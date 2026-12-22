"""Scalar source conditions normalize to canonical µIR Boolean values."""

from __future__ import annotations

import unittest

from uhls.frontend import lower_source_to_uir
from uhls.interpreter import run_uir
from uhls.middleend.uir import verify_module


class FrontendConditionTests(unittest.TestCase):
    def test_signed_and_unsigned_integer_if_conditions_test_all_bits(self):
        for type_name, values in (
            ("int32_t", (0, 2, -2, 65536, -65536, -2147483648)),
            ("uint32_t", (0, 2, 65536, 2147483648)),
        ):
            with self.subTest(type_name=type_name):
                module = lower_source_to_uir(
                    f"int32_t top({type_name} x) {{ int32_t y; if (x) {{ y = 31; }} else {{ y = -7; }} return y; }}"
                )
                verify_module(module)
                for value in values:
                    self.assertEqual(run_uir(module.functions[0], [value]).return_value, 31 if value else -7)

    def test_integer_literals_use_zero_nonzero_semantics(self):
        for value in (0, 2, -2):
            with self.subTest(value=value):
                module = lower_source_to_uir(
                    f"int32_t top(void) {{ int32_t y; if ({value}) {{ y = 31; }} else {{ y = -7; }} return y; }}"
                )
                verify_module(module)
                self.assertEqual(run_uir(module.functions[0]).return_value, 31 if value else -7)

    def test_integer_for_condition_is_normalized_at_each_iteration(self):
        module = lower_source_to_uir("""
            int32_t top(int32_t x) {
                int32_t count = 0;
                int32_t i;
                for (i = x; i; i = i - 1) { count = count + 1; }
                return count;
            }
        """)
        verify_module(module)
        for value in (0, 1, 2, 4):
            self.assertEqual(run_uir(module.functions[0], [value]).return_value, value)

    def test_existing_boolean_comparison_is_not_wrapped_in_another_comparison(self):
        module = lower_source_to_uir(
            "int32_t top(int32_t x) { int32_t y; if (x < 0) { y = 31; } else { y = -7; } return y; }"
        )
        verify_module(module)
        comparisons = [instruction.opcode for block in module.functions[0].blocks for instruction in block.instructions
                       if instruction.opcode in {"eq", "ne", "lt", "le", "gt", "ge"}]
        self.assertEqual(comparisons, ["lt"])


if __name__ == "__main__":
    unittest.main()
