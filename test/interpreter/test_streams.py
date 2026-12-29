from __future__ import annotations

import unittest

from uhls.backend.hls.uhir import lower_module_to_seq
from uhls.frontend import lower_source_to_uir
from uhls.interpreter import ExecutionState, InterpreterError, run_uhir, run_uir
from uhls.middleend.uir import parse_module


class UnsupportedUHIRStreamInterpreterTests(unittest.TestCase):
    def test_local_stream_without_accesses_is_still_unsupported(self) -> None:
        module = parse_module("""func stage() -> u8

local tokens:stream<u8> depth=4

block entry:
    ret 0:u8""")
        seq = lower_module_to_seq(module, top="stage")
        for runner, program in ((run_uhir, seq),):
            with self.subTest(runner=runner.__name__):
                state = ExecutionState()
                with self.assertRaisesRegex(InterpreterError, "stream interpretation is unsupported"):
                    runner(program, state=state)
                self.assertEqual(state.steps, 0)
                self.assertFalse(state.returned)

    def test_scalar_fork_join_is_not_silently_executed_sequentially(self) -> None:
        module = parse_module("""func parent() -> u8

block entry:
    worker:task<u8> = fork child(7:u8)
    result:u8 = join worker
    ret result

func child(value:u8) -> u8

block entry:
    ret value""")
        seq = lower_module_to_seq(module, top="parent")
        for runner, program in ((run_uhir, seq),):
            with self.subTest(runner=runner.__name__):
                state = ExecutionState()
                with self.assertRaisesRegex(InterpreterError, "task interpretation is unsupported"):
                    runner(program, state=state)
                self.assertEqual(state.steps, 0)
                self.assertFalse(state.returned)

    def test_stream_endpoints_and_effects_are_rejected_before_execution(self) -> None:
        for statements in (
            "return 0;",
            "uhls_stream_read(input); return 0;",
            "uhls_stream_write(output, 1); return 0;",
        ):
            source = f"""
                uint8_t stage(uhls_stream_reader_u8 input, uhls_stream_writer_u8 output) {{
                    {statements}
                }}
            """
            module = lower_source_to_uir(source)
            seq = lower_module_to_seq(module, top="stage")
            for runner, program in ((run_uhir, seq),):
                with self.subTest(statements=statements, runner=runner.__name__):
                    state = ExecutionState()
                    with self.assertRaisesRegex(InterpreterError, "stream interpretation is unsupported"):
                        runner(program, {"input": 0, "output": 0}, state=state)
                    self.assertEqual(state.steps, 0)
                    self.assertFalse(state.returned)
                    self.assertEqual(state.env, {})


if __name__ == "__main__":
    unittest.main()
