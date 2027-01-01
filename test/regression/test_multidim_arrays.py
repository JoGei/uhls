"""Source shape erasure, row-major addressing and initialization acceptance."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import random
import unittest

from uhls.frontend import lower_source_to_uir
from uhls.interpreter import ExecutionState, run_uir
from uhls.middleend.uir import ArrayType, format_module, parse_module, verify_module


FIXTURE = Path(__file__).with_name("multidim_arrays") / "multidim_arrays.c"
VECTORS = tuple((seed, row, column) for seed in (0, 7, 65535, 0xffffffff)
                for row, column in product(range(2), range(3)))
EXTERNAL_COLUMNS = 257
EXTERNAL_VECTORS = ((0, 0), (0, 256), (1, 0), (1, 1), (1, 256))
EXTERNAL_SOURCE = """uint32_t md_external(uint32_t matrix[2][257], uint8_t row,
                                       uint16_t column, uint32_t amount) {
    uint32_t before = matrix[row][column];
    matrix[row][column] = before + amount;
    return matrix[1][256] + matrix[row][column];
}
"""


def reference(seed, row, column):
    """Use nested objects rather than the compiler's flattened address formula."""
    tile = [[seed & 65535, (seed + 1) & 65535, 0], [(seed + 10) & 65535, 0, 0]]
    copied = [[1, 2, 3], [4, 0, 0]]
    tile[row][column] = (tile[row][column] + 5) & 65535
    aliased = tile[row][column]
    copied[row][column] = (tile[row][column] + 9) & 65535
    distinct = tile[row][column]
    return aliased + distinct + sum(map(sum, tile)) + 3 * sum(map(sum, copied))


def checked_module(source):
    module = verify_module(lower_source_to_uir(source), require_ssa=True)
    text = format_module(module)
    restored = verify_module(parse_module(text), require_ssa=True)
    if format_module(restored) != text:
        raise AssertionError("multidimensional source did not lower to canonical flat µIR")
    return restored


class MultidimensionalArraySourceTests(unittest.TestCase):
    def test_partial_initializers_aliases_and_repeated_invocations(self):
        module = checked_module(FIXTURE.read_text())
        top = module.get_function("multidim_arrays")
        child = module.get_function("md_touch")
        self.assertEqual(top.local_arrays, {
            "multidim_arrays$tile": {"element_type": "u16", "size": 6},
            "multidim_arrays$copy": {"element_type": "u16", "size": 6},
        })
        self.assertEqual([parameter.type.extent for parameter in child.params
                          if isinstance(parameter.type, ArrayType)], [6, 6])
        rng = random.Random(0x2DCA11)
        vectors = VECTORS + tuple((rng.getrandbits(32), rng.randrange(2), rng.randrange(3))
                                  for _ in range(24))
        state = ExecutionState()
        previous = None
        for seed, row, column in vectors + tuple(reversed(VECTORS)):
            with self.subTest(seed=seed, row=row, column=column):
                result = run_uir(top, [seed, row, column], module=module, state=state)
                self.assertEqual(result.return_value, reference(seed, row, column))
                slot = state.memory.arrays["multidim_arrays$tile"]
                self.assertIsNot(slot, previous)
                previous = slot

    def test_signed_three_dimensional_initializers_and_mixed_width_indices(self):
        source = """int32_t volume(int16_t seed, uint8_t plane, uint16_t row, int32_t column) {
            int16_t cells[][sizeof(int16_t)][1 << 1] = {{{seed}, {2, -3}}, {{4}, {5}}};
            return (int32_t)cells[plane][row][column];
        }"""
        module = checked_module(source)
        for seed in (-32768, -1, 0, 32767):
            expected = [[[seed, 0], [2, -3]], [[4, 0], [5, 0]]]
            for plane, row, column in product(range(2), repeat=3):
                with self.subTest(seed=seed, plane=plane, row=row, column=column):
                    result = run_uir(module.functions[0], [seed, plane, row, column], module=module)
                    self.assertEqual(result.return_value, expected[plane][row][column])

    def test_loop_reexecutes_nested_partial_initializer(self):
        source = """uint32_t repeated(uint32_t seed, uint8_t count) {
            uint32_t total = 0;
            uint8_t i;
            for (i = 0; i < count; i = i + 1) {
                uint16_t values[][sizeof(uint16_t) + 1] = {{seed + i}, {seed + 2}};
                total = total + values[0][0] + values[0][1] + values[0][2]
                              + values[1][0] + values[1][1] + values[1][2];
                values[0][2] = 99;
                values[1][1] = 111;
            }
            return total;
        }"""
        module = checked_module(source)
        for seed, count in product((0, 65535, 0xffffffff), (0, 1, 4)):
            with self.subTest(seed=seed, count=count):
                result = run_uir(module.functions[0], [seed, count], module=module)
                expected = sum(((seed + i) & 65535) + ((seed + 2) & 65535) for i in range(count))
                self.assertEqual(result.return_value, expected)

    def test_external_parameter_uses_flat_row_major_binding(self):
        module = checked_module(EXTERNAL_SOURCE)
        function = module.functions[0]
        self.assertEqual(function.params[0].type.extent, 2 * EXTERNAL_COLUMNS)
        for row, column in EXTERNAL_VECTORS:
            with self.subTest(row=row, column=column):
                before = [11 + 13 * i for i in range(2 * EXTERNAL_COLUMNS)]
                expected = [before[:EXTERNAL_COLUMNS], before[EXTERNAL_COLUMNS:]]
                expected[row][column] += 101
                result = run_uir(function, [row, column, 101], arrays={"matrix": before}, module=module)
                self.assertEqual(result.state.memory.snapshot()["matrix"], expected[0] + expected[1])
                self.assertEqual(result.return_value, expected[1][-1] + expected[row][column])


if __name__ == "__main__":
    unittest.main()
