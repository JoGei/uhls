"""Host object identity and capacity checks before hardware invocation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls.rtl.verilator import VerilatorWrappedRunner
from uhls.backend.hls.uglir.model import UGLIRAddressMap, UGLIRAddressMapEntry, UGLIRDesign
from uhls.cli import CLIError, _make_verilog_run_call_hook
from uhls.interpreter import CallHookResult, ExecutionState


def _window_design():
    return UGLIRDesign(name="kernel", address_maps=[UGLIRAddressMap("obi", [
        UGLIRAddressMapEntry("memory", "A", {
            "offset": "32'h0000_1000", "span": "32'h0000_1000",
            "depth": 1024, "word_t": "i32",
        }),
    ])])


class ModularMemoryRunnerTests(unittest.TestCase):
    def test_top_level_aliases_are_rejected_by_storage_identity(self):
        for same_name in (True, False):
            with self.subTest(same_name=same_name), patch("uhls.cli.VerilatorWrappedRunner") as factory:
                hook = _make_verilog_run_call_hook(SimpleNamespace(name="kernel"))
                state = ExecutionState()
                state.memory.bind("original", [1, 2], "i32")
                state.memory.alias("other_name", "original")
                arrays = {"left": {"alias": "original"}, "right": {"alias": "original" if same_name else "other_name"}}
                with self.assertRaisesRegex(CLIError, "arguments 'left' and 'right' alias the same host array"):
                    hook("kernel", None, {}, arrays, state)
                factory.return_value.invoke.assert_not_called()

    def test_distinct_equal_arrays_remain_distinct(self):
        with patch("uhls.cli.VerilatorWrappedRunner") as factory:
            factory.return_value.invoke.return_value = CallHookResult(0, {"left": [7, 2], "right": [1, 9]})
            hook = _make_verilog_run_call_hook(SimpleNamespace(name="kernel"))
            state = ExecutionState()
            state.memory.bind("first", [1, 2], "i32")
            state.memory.bind("second", [1, 2], "i32")
            result = hook("kernel", None, {}, {"left": {"alias": "first"}, "right": {"alias": "second"}}, state)
            factory.return_value.invoke.assert_called_once_with({}, {"left": [1, 2], "right": [1, 2]})
            self.assertEqual(result.updated_arrays, {"first": [7, 2], "second": [1, 9]})

    def test_oversized_arrays_fail_before_compilation(self):
        with patch("uhls.backend.hls.rtl.verilator.shutil.which", return_value="verilator"):
            runner = VerilatorWrappedRunner(_window_design())
        try:
            with patch.object(runner, "_ensure_built") as compile_design:
                with self.assertRaisesRegex(ValueError, "1025 elements.*capacity of 1024"):
                    runner.invoke({}, {"A": [0] * 1025})
                compile_design.assert_not_called()
        finally:
            runner.close()

    def test_unsized_window_copyback_preserves_empty_and_short_object_lengths(self):
        with patch("uhls.backend.hls.rtl.verilator.shutil.which", return_value="verilator"):
            runner = VerilatorWrappedRunner(_window_design())
        runner._tempdir = tempfile.TemporaryDirectory(prefix="uhls-memory-runner-")
        runner._binary_path = Path(runner._tempdir.name) / "mock-simulator"

        def simulate(command, **_kwargs):
            values = " ".join(str(index + 10) for index in range(1024))
            Path(command[2]).write_text(f"return 0\narray A 1024 {values}\n", encoding="utf-8")
            return SimpleNamespace(returncode=0)

        try:
            with patch.object(runner, "_ensure_built"), patch("uhls.backend.hls.rtl.verilator.subprocess.run", side_effect=simulate):
                for size in (0, 3, 1024):
                    with self.subTest(size=size):
                        result = runner.invoke({}, {"A": [0] * size})
                        self.assertEqual(result.updated_arrays["A"], list(range(10, size + 10)))
                self.assertEqual(len(runner.invoke({}, {}).updated_arrays["A"]), 1024)
        finally:
            runner.close()


if __name__ == "__main__":
    unittest.main()
