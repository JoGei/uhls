"""Source/interpreter acceptance for invocation-local addressed arrays.

Every observed element is initialized by source stores. These checks do not
assign a value to undefined initial contents or establish physical RTL reuse.
"""

from __future__ import annotations

from pathlib import Path
import random
import unittest

from uhls.frontend import lower_source_to_uir
from uhls.interpreter import run_uir
from uhls.middleend.uir import format_module, parse_module, verify_module


FIXTURE = Path(__file__).with_name("local_arrays") / "local_arrays.c"
MASK = (1 << 32) - 1
VECTORS = ((0, 0), (7, 1), (29, 2), (MASK, 3), (MASK - 3, 0),
           (MASK, 1), (7, 3), (0, 2))


def reference(seed: int, index: int) -> int:
    """Independent unsigned arithmetic and array-alias reference."""
    def touch(source, destination, delta):
        destination[index] = (source[index] + delta) & MASK
        return source[index]

    def left(value):
        scratch = [value & MASK, 3, 0, 0]
        scratch[index] = (scratch[index] + 7) & MASK
        result = touch(scratch, scratch, 5)
        return (result + sum(scratch)) & MASK

    def right(value):
        scratch = [(value + 10) & MASK, 9, 13, 17]
        result = touch(scratch, scratch, 11)
        return (result + sum(scratch)) & MASK

    scratch = [seed & MASK, 2, 4, 8]
    alias = touch(scratch, scratch, 5)
    tail = [scratch[0], 0, 0, 0]
    distinct = touch(scratch, tail, 3)
    return (alias + distinct + sum(tail) + left(seed) + right(seed) + left(seed + 20)) & MASK


class LocalArraysInterpreterTests(unittest.TestCase):
    def module(self, source=None):
        module = verify_module(lower_source_to_uir(source or FIXTURE.read_text()), require_ssa=True)
        text = format_module(module)
        parsed = verify_module(parse_module(text), require_ssa=True)
        self.assertEqual(format_module(parsed), text)
        return parsed

    def test_aliases_distinct_owners_runtime_indices_and_repeated_calls(self):
        module = self.module()
        functions = {function.name: function for function in module.functions}
        self.assertEqual(set(functions["local_arrays"].local_arrays),
                         {"local_arrays$scratch", "local_arrays$tail"})
        self.assertEqual(set(functions["local_left"].local_arrays), {"local_left$scratch"})
        self.assertEqual(set(functions["local_right"].local_arrays), {"local_right$scratch"})
        rng = random.Random(0x10CA1)
        vectors = VECTORS + tuple((rng.getrandbits(32), rng.randrange(4)) for _ in range(32))
        for seed, index in vectors + tuple(reversed(VECTORS)):
            with self.subTest(seed=seed, index=index):
                result = run_uir(functions["local_arrays"], [seed, index], module=module)
                self.assertEqual(result.return_value, reference(seed, index))
        self.assertEqual(run_uir(functions["main"], module=module).return_value, 0)

    def test_partial_initializer_stores_execute_at_the_declaration(self):
        module = self.module()
        top = next(function for function in module.functions if function.name == "local_arrays")
        result = run_uir(top, [17, 0], module=module, trace=True)
        events = [event for event in result.state.trace if event.kind == "exec"]
        stores = [event.detail for event in events if event.opcode == "store"]
        # The aliased call changed scratch[0] before tail's initializer reads it.
        tail_stores = [detail for detail in stores if detail.startswith("local_arrays$tail[")]
        self.assertEqual(tail_stores, ["local_arrays$tail[0] = 22", "local_arrays$tail[1] = 0",
                                       "local_arrays$tail[2] = 0", "local_arrays$tail[3] = 0"])
        top_stores = [detail for detail in stores if detail.startswith("local_arrays$scratch[")]
        self.assertEqual(top_stores, ["local_arrays$scratch[0] = 17", "local_arrays$scratch[1] = 2",
                                      "local_arrays$scratch[2] = 4", "local_arrays$scratch[3] = 8"])
        self.assertEqual(result.return_value, reference(17, 0))

    def test_partial_initializer_reexecutes_inside_a_retained_loop(self):
        module = self.module("""uint32_t initialize_each_iteration(uint32_t seed) {
            uint32_t total = 0;
            uint32_t i;
            for (i = 0; i < 3; i = i + 1) {
                uint32_t scratch[3] = {seed + i};
                total = total + scratch[0] + scratch[1] + scratch[2];
                scratch[1] = 99;
            }
            return total;
        }""")
        result = run_uir(module.functions[0], [MASK], module=module, trace=True)
        self.assertEqual(result.return_value, 0)
        zero_stores = [event.detail for event in result.state.trace
                       if event.kind == "exec" and event.opcode == "store"
                       and event.detail.endswith(" = 0")]
        self.assertEqual(zero_stores.count("initialize_each_iteration$scratch[1] = 0"), 3)
        self.assertEqual(zero_stores.count("initialize_each_iteration$scratch[2] = 0"), 3)

    def test_bare_declaration_does_not_add_initializer_stores(self):
        module = self.module("""uint32_t explicit_write(uint32_t index) {
            uint32_t scratch[4];
            scratch[index] = 37;
            return scratch[index];
        }""")
        function = module.functions[0]
        self.assertEqual(sum(op.opcode == "store" for block in function.blocks
                             for op in block.instructions), 1)
        for index in range(4):
            self.assertEqual(run_uir(function, [index], module=module).return_value, 37)


if __name__ == "__main__":
    unittest.main()
