from __future__ import annotations

import unittest
from textwrap import dedent

from uhls.middleend.uir import (
    Block, CallOp, Function, Module, Parameter, ReturnOp, TaskType, Variable,
    parse_module, pretty, verify_module,
)
from uhls.middleend.uir.types import coerce_scalar_type, normalize_type


_PROGRAM = dedent("""
    func parent(value:u32) -> u32
    block entry:
        work:task<u32> = fork child(value)
        result:u32 = join work
        ret result

    func child(value:u32) -> u32
    block entry:
        ret value
""")


class TaskTypeTests(unittest.TestCase):
    def test_typed_invocation_handle_roundtrips_without_becoming_a_scalar(self):
        module = verify_module(parse_module(_PROGRAM), require_ssa=True)
        fork, join = module.functions[0].blocks[0].instructions
        self.assertEqual(fork.type, TaskType("u32"))
        self.assertEqual(normalize_type("task<u32>"), fork.type)
        self.assertEqual(str(fork.type.result_type), "u32")
        self.assertIsNone(coerce_scalar_type(fork.type))
        self.assertIsNone(coerce_scalar_type("task<u32>"))
        self.assertFalse(hasattr(fork, "dest"))
        self.assertEqual(fork.handle, join.handle)
        formatted = pretty(module)
        self.assertIn("work:task<u32> = fork child(value)", formatted)
        self.assertEqual(pretty(verify_module(parse_module(formatted), require_ssa=True)), formatted)

    def test_declared_handle_result_must_match_callee_and_join(self):
        cases = (
            (_PROGRAM.replace("work:task<u32>", "work:task<u16>")
             .replace("result:u32 = join", "result:u16 = join")
             .replace("ret result", "ret 0:u32"), "task result type"),
            (_PROGRAM.replace("result:u32 = join", "result:u16 = join")
             .replace("ret result", "ret 0:u32"), "result type does not match its task type"),
        )
        for source, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic), self.assertRaisesRegex(ValueError, diagnostic):
                verify_module(parse_module(source), require_ssa=True)

    def test_handle_cannot_name_an_addressed_memory_object(self):
        for operation in ("loaded:u32 = load work[0:u32]", "store work[0:u32], 7:u32"):
            source = _PROGRAM.replace("    result:u32 = join work", "    " + operation + "\n    result:u32 = join work")
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "task handle"):
                verify_module(parse_module(source), require_ssa=True)

    def test_handle_cannot_be_a_scalar_cast_operand_call_argument_or_return(self):
        for operation in (
            "copied:u32 = mov work",
            "narrow:u8 = mov work",
            "sum:u32 = add work, 1:u32",
            "called:u32 = call child(work)",
        ):
            source = _PROGRAM.replace("    result:u32 = join work", "    " + operation + "\n    result:u32 = join work")
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, "task handle"):
                verify_module(parse_module(source), require_ssa=True)
        with self.assertRaisesRegex(ValueError, "task handle"):
            verify_module(parse_module(_PROGRAM.replace("ret result", "ret work")), require_ssa=True)

    def test_task_types_are_not_parameters_storage_or_forged_scalar_operands(self):
        invalid_sources = (
            "func bad(work:task<u32>) -> u32\nblock entry:\n    ret 0:u32",
            "func bad() -> task<u32>\nblock entry:\n    ret 0:u32",
            "func bad() -> u32\nlocal slots[2]:task<u32>\nblock entry:\n    ret 0:u32",
            "func bad() -> u32\nlocal q:stream<task<u32>> depth=1\nblock entry:\n    ret 0:u32",
            "func bad() -> u32\nblock entry:\n    x:task<u32> = const 0:u32\n    ret 0:u32",
        )
        for source in invalid_sources:
            with self.subTest(source=source), self.assertRaises(ValueError):
                verify_module(parse_module(source))
        parent = Function("parent", blocks=[Block("entry", [
            CallOp("child", [Variable("invented", TaskType("u32"))], "result", "u32"),
        ], ReturnOp("result"))], return_type="u32")
        child = Function("child", params=[Parameter("value", "u32")],
                         blocks=[Block("entry", [], ReturnOp("value"))], return_type="u32")
        with self.assertRaisesRegex(ValueError, "task handles are join-only"):
            verify_module(Module([parent, child]), require_ssa=True)

    def test_single_block_backedge_is_not_a_straight_line_task_scope(self):
        with self.assertRaisesRegex(ValueError, "straight-line"):
            verify_module(parse_module(_PROGRAM.replace("ret result", "br entry")), require_ssa=True)

    def test_fork_accepts_an_exactly_typed_local_array_argument(self):
        source = dedent("""
            func parent() -> u32
            local data[2]:u32
            block entry:
                store data[0:u32], 7:u32
                work:task<u32> = fork child(data)
                result:u32 = join work
                ret result

            func child(memory:u32[2]) -> u32
            block entry:
                value:u32 = load memory[0:u32]
                ret value
        """)
        module = verify_module(parse_module(source), require_ssa=True)
        self.assertEqual(pretty(verify_module(parse_module(pretty(module)), require_ssa=True)), pretty(module))
        with self.assertRaisesRegex(ValueError, "argument type"):
            verify_module(parse_module(source.replace("memory:u32[2]", "memory:u32[3]")), require_ssa=True)


if __name__ == "__main__":
    unittest.main()
