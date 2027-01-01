"""Activation lifetime and borrowed storage for local array objects."""

from __future__ import annotations

import unittest

from uhls.interpreter import CallHookResult, ExecutionState, run_uir
from uhls.interpreter.memory import ArrayMemory
from uhls.middleend.uir import parse_module, verify_module


class LocalArrayInterpreterTests(unittest.TestCase):
    def module(self, source):
        return verify_module(parse_module(source), require_ssa=True)

    def test_unspecified_local_contents_are_stable_and_typed(self):
        memory = ArrayMemory()
        for type_, lower, upper in (("u8", 0, 255), ("i8", -128, 127), ("u32", 0, 2**32 - 1)):
            with self.subTest(type=type_):
                memory.initialize_locals({"data": {"size": 3, "element_type": type_}})
                before = [memory.load("data", i) for i in range(3)]
                self.assertTrue(all(lower <= value <= upper for value in before))
                self.assertEqual([memory.load("data", i) for i in range(3)], before)
                memory.store("data", 1, 5)
                self.assertEqual([memory.load("data", i) for i in range(3)], [before[0], 5, before[2]])
        memory.initialize({"host": {"size": 2, "element_type": "u8"}})
        self.assertEqual(memory.snapshot()["host"], [0, 0])

    def test_repeated_root_activations_get_fresh_local_storage(self):
        module = self.module("""func main() -> u8
local data[1]:u8
block entry:
    before:u8 = load data[0:u8]
    again:u8 = load data[0:u8]
    consistent:u8 = xor before, again
    changed:u8 = xor before, 255:u8
    store data[0:u8], changed
    ret consistent
""")
        state = ExecutionState()
        first = run_uir(module.functions[0], module=module, state=state).return_value
        old_slot = state.memory.arrays["data"]
        old_contents = old_slot.data[:]
        second = run_uir(module.functions[0], module=module, state=state).return_value
        self.assertIsNot(state.memory.arrays["data"], old_slot)
        # Only within-activation read consistency is promised. Do not compare
        # the unspecified initial values of different activations.
        self.assertEqual((first, second), (0, 0))
        self.assertEqual(old_slot.data, old_contents)

    def test_repeated_ordinary_calls_execute_explicit_initialization(self):
        module = self.module("""func parent() -> u8
block entry:
    first:u8 = call child()
    second:u8 = call child()
    difference:u8 = xor first, second
    ret difference
func child() -> u8
local data[1]:u8
block entry:
    store data[0:u8], 23:u8
    before:u8 = load data[0:u8]
    changed:u8 = xor before, 255:u8
    store data[0:u8], changed
    ret before
""")
        result = run_uir(module.functions[0], module=module)
        self.assertEqual(result.return_value, 0)
        self.assertNotIn("data", result.state.memory.arrays)

    def test_callee_formal_names_do_not_replace_caller_bindings(self):
        module = self.module("""func parent(A:u32[1], B:u32[1]) -> u32
block entry:
    ignored:u32 = call child(B)
    value:u32 = load A[0:u32]
    ret value
func child(A:u32[1]) -> u32
block entry:
    store A[0:u32], 33:u32
    ret 0:u32
""")
        result = run_uir(module.functions[0], arrays={"A": [11], "B": [22]}, module=module)
        self.assertEqual(result.return_value, 11)
        self.assertEqual(result.state.memory.snapshot(), {"A": [11], "B": [33]})

    def test_posted_tasks_initialize_local_storage_without_shadowing_parent(self):
        module = self.module("""func parent() -> u8
local data[1]:u8
block entry:
    store data[0:u8], 17:u8
    first:task<u8> = fork child()
    second:task<u8> = fork child()
    a:u8 = join first
    b:u8 = join second
    difference:u8 = xor a, b
    own:u8 = load data[0:u8]
    result:u8 = add difference, own
    ret result
func child() -> u8
local data[1]:u8
block entry:
    store data[0:u8], 23:u8
    before:u8 = load data[0:u8]
    changed:u8 = xor before, 255:u8
    store data[0:u8], changed
    ret before
""")
        result = run_uir(module.functions[0], module=module)
        self.assertEqual(result.return_value, 17)
        self.assertEqual(result.state.memory.snapshot(), {"data": [17]})

    def test_swapped_arguments_and_nested_aliases_share_the_correct_object(self):
        module = self.module("""func parent(A:u8[1], B:u8[1]) -> u8
block entry:
    value:u8 = call middle(B, A)
    a:u8 = load A[0:u8]
    b:u8 = load B[0:u8]
    sum:u8 = add a, b
    result:u8 = add value, sum
    ret result
func middle(A:u8[1], B:u8[1]) -> u8
block entry:
    ignored:u8 = call leaf(A, A)
    value:u8 = load B[0:u8]
    ret value
func leaf(B:u8[1], A:u8[1]) -> u8
block entry:
    store B[0:u8], 9:u8
    value:u8 = load A[0:u8]
    ret value
""")
        result = run_uir(module.functions[0], arrays={"A": [3], "B": [5]}, module=module)
        self.assertEqual(result.return_value, 15)
        self.assertEqual(result.state.memory.snapshot(), {"A": [3], "B": [9]})

    def test_callee_local_name_does_not_replace_parent_storage(self):
        module = self.module("""func parent() -> u8
local data[1]:u8
block entry:
    store data[0:u8], 17:u8
    child_value:u8 = call child()
    own_value:u8 = load data[0:u8]
    result:u8 = add own_value, child_value
    ret result
func child() -> u8
local data[1]:u8
block entry:
    store data[0:u8], 21:u8
    value:u8 = load data[0:u8]
    ret value
""")
        result = run_uir(module.functions[0], module=module)
        self.assertEqual(result.return_value, 38)
        self.assertEqual(result.state.memory.snapshot(), {"data": [17]})

    def test_host_hook_keeps_caller_names_and_updates_borrowed_storage(self):
        module = self.module("""func parent() -> u8
local local[1]:u8
block entry:
    store local[0:u8], 5:u8
    value:u8 = call foreign(local)
    updated:u8 = load local[0:u8]
    result:u8 = add value, updated
    ret result
func foreign(argument:u8[1]) -> u8
block entry:
    ret 0:u8
""")
        def hook(name, callee, scalars, arrays, state):
            self.assertEqual(name, "foreign")
            self.assertEqual(scalars, {})
            self.assertEqual(arrays, {"argument": {"alias": "local"}})
            self.assertEqual(state.memory.snapshot(), {"local": [5]})
            return CallHookResult(2, {"local": [9]})

        result = run_uir(module.functions[0], module=module, call_hook=hook)
        self.assertEqual(result.return_value, 11)
        self.assertEqual(result.state.memory.snapshot(), {"local": [9]})

    def test_local_bounds_errors_remain_explicit(self):
        module = self.module("""func main(index:i32) -> u8
local data[2]:u8
block entry:
    value:u8 = load data[index]
    ret value
""")
        for index in (-1, 2):
            with self.subTest(index=index), self.assertRaisesRegex(IndexError, "out of bounds"):
                run_uir(module.functions[0], [index], module=module)


if __name__ == "__main__":
    unittest.main()
