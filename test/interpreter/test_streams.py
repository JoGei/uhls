from __future__ import annotations

import unittest

from uhls.backend.hls.uhir import lower_module_to_seq
from uhls.frontend import lower_source_to_uir
from uhls.interpreter import ExecutionState, InterpreterError, run_uhir, run_uir


class UnsupportedStreamInterpreterTests(unittest.TestCase):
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
            for runner, program in ((run_uir, module.functions[0]), (run_uhir, seq)):
                with self.subTest(statements=statements, runner=runner.__name__):
                    state = ExecutionState()
                    with self.assertRaisesRegex(InterpreterError, "stream interpretation is unsupported"):
                        runner(program, {"input": 0, "output": 0}, state=state)
                    self.assertEqual(state.steps, 0)
                    self.assertFalse(state.returned)
                    self.assertEqual(state.env, {})


if __name__ == "__main__":
    unittest.main()
