"""Local storage declarations and source-level initialization effects."""

from __future__ import annotations

import unittest

from uhls.frontend import lower_source_to_uir
from uhls.interpreter import run_uir
from uhls.middleend.passes.opt import inline_calls
from uhls.middleend.uir import StoreOp, parse_module, pretty, verify_module


class LocalArrayFrontendTests(unittest.TestCase):
    def lower(self, source):
        module = verify_module(lower_source_to_uir(source), require_ssa=True)
        text = pretty(module)
        self.assertEqual(pretty(verify_module(parse_module(text), require_ssa=True)), text)
        return module

    def test_bare_declaration_does_not_insert_initialization_stores(self):
        module = self.lower("""uint32_t bare() {
            uint32_t values[2];
            return values[0] - values[0];
        }""")
        self.assertFalse(any(isinstance(op, StoreOp) for block in module.functions[0].blocks
                             for op in block.instructions))
        self.assertEqual(run_uir(module.functions[0], module=module).return_value, 0)

    def test_partial_initializer_emits_typed_zero_stores_for_the_tail(self):
        module = self.lower("""uint8_t partial(uint8_t x) {
            uint8_t values[3] = {x};
            return values[0] + values[1] + values[2];
        }""")
        stores = [op for block in module.functions[0].blocks for op in block.instructions
                  if isinstance(op, StoreOp)]
        self.assertEqual([op.index.value for op in stores], [0, 1, 2])
        self.assertEqual([(op.value.value, str(op.value.type)) for op in stores[1:]],
                         [(0, "u8"), (0, "u8")])
        self.assertEqual(run_uir(module.functions[0], [23], module=module).return_value, 23)

    def test_initializer_and_assignment_truncate_to_unsigned_element_width(self):
        for width in (8, 16):
            with self.subTest(width=width):
                module = self.lower(f"""uint32_t narrow(uint32_t seed) {{
                    uint{width}_t values[2] = {{seed}};
                    values[1] = seed + 1;
                    return ((uint32_t)values[0] << {width}) | (uint32_t)values[1];
                }}""")
                stores = [op for block in module.functions[0].blocks for op in block.instructions
                          if isinstance(op, StoreOp)]
                self.assertEqual([str(op.value.type) for op in stores], [f"u{width}"] * 3)
                mask = (1 << width) - 1
                for seed in (0x12345678, 0xFFFF, 0xFFFFFFFF):
                    with self.subTest(seed=seed):
                        expected = ((seed & mask) << width) | ((seed + 1) & mask)
                        self.assertEqual(run_uir(module.functions[0], [seed], module=module).return_value, expected)

    def test_initializer_and_assignment_preserve_signed_widening(self):
        module = self.lower("""int16_t widen(int8_t seed) {
            int16_t values[2] = {seed};
            values[1] = seed;
            return values[0] + values[1];
        }""")
        stores = [op for block in module.functions[0].blocks for op in block.instructions
                  if isinstance(op, StoreOp)]
        self.assertEqual([str(op.value.type) for op in stores], ["i16"] * 3)
        for seed in (-128, -1, 0, 127):
            with self.subTest(seed=seed):
                self.assertEqual(run_uir(module.functions[0], [seed], module=module).return_value, 2 * seed)

    def test_array_parameter_assignment_uses_the_element_type(self):
        module = self.lower("""uint8_t store_value(uint8_t output[1], uint32_t seed) {
            output[0] = seed;
            return output[0];
        }""")
        stores = [op for block in module.functions[0].blocks for op in block.instructions
                  if isinstance(op, StoreOp)]
        self.assertEqual(str(stores[0].value.type), "u8")
        result = run_uir(module.functions[0], [0x1234], arrays={"output": {"data": [0], "element_type": "u8"}},
                         module=module)
        self.assertEqual(result.return_value, 0x34)
        self.assertEqual(result.state.memory.snapshot()["output"], [0x34])

    def test_loop_reexecutes_the_entire_partial_initializer(self):
        module = self.lower("""uint32_t repeated() {
            uint32_t i = 0;
            uint32_t result = 0;
            for (i = 0; i < 2; i = i + 1) {
                uint32_t values[2] = {1};
                result = values[1];
                values[1] = 7;
            }
            return result;
        }""")
        self.assertEqual(run_uir(module.functions[0], module=module).return_value, 0)

    def test_conditional_initializer_stays_at_its_execution_point(self):
        module = self.lower("""uint32_t conditional() {
            uint32_t i = 0;
            uint32_t result = 0;
            for (i = 0; i < 3; i = i + 1) {
                if (i < 2) {
                    uint32_t values[2] = {i};
                    result = result + values[1];
                    values[1] = 7;
                }
            }
            return result + values[1];
        }""")
        # Both selected declarations clear the tail; the skipped declaration
        # leaves the preceding write intact in the function-owned object.
        self.assertEqual(run_uir(module.functions[0], module=module).return_value, 7)

    def test_empty_initializer_initializes_every_element(self):
        module = self.lower("""int16_t empty() {
            int16_t values[3] = {};
            return values[0] + values[1] + values[2];
        }""")
        self.assertEqual(run_uir(module.functions[0], module=module).return_value, 0)

    def test_inlining_preserves_initializer_stores_in_a_callee_loop(self):
        module = self.lower("""uint32_t helper() {
            uint32_t i = 0;
            uint32_t result = 0;
            for (i = 0; i < 2; i = i + 1) {
                uint32_t values[2] = {1};
                result = values[1];
                values[1] = 7;
            }
            return result;
        }
        uint32_t caller() { return helper(); }
        """)
        for candidate in (module, verify_module(inline_calls(module), require_ssa=True)):
            with self.subTest(inlined=candidate is not module):
                self.assertEqual(run_uir(candidate.get_function("caller"), module=candidate).return_value, 0)


if __name__ == "__main__":
    unittest.main()
