"""Attached µhIR calls borrow storage without leaking callee namespaces."""

from __future__ import annotations

import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest

from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq
from uhls.cli import _make_uhir_run_call_hook, main
from uhls.interpreter import run_uir
from uhls.middleend.uir import parse_module, pretty, verify_module


class LocalArrayCallHookTests(unittest.TestCase):
    def test_hook_preserves_caller_names_and_writes_through_aliases(self):
        module = verify_module(parse_module("""func parent(A:u32[1], B:u32[1]) -> u32
block entry:
    ignored:u32 = call child(B, B)
    value:u32 = load A[0:u32]
    ret value
func child(A:u32[1], other:u32[1]) -> u32
block entry:
    store A[0:u32], 33:u32
    value:u32 = load other[0:u32]
    ret value
"""), require_ssa=True)
        design = lower_module_to_seq(module, top="child")
        observed = []
        hook = _make_uhir_run_call_hook(design)

        def capture(*arguments):
            result = hook(*arguments)
            observed.append(result.return_value)
            return result

        result = run_uir(module.functions[0], arrays={"A": [11], "B": [22]},
                         module=module, call_hook=capture)
        self.assertEqual(observed, [33])
        self.assertEqual(result.return_value, 11)
        self.assertEqual(result.state.memory.snapshot(), {"A": [11], "B": [33]})

    def test_cli_attached_uhir_resolves_swapped_local_arguments_before_binding(self):
        module = verify_module(parse_module("""func main() -> u32
local A[1]:u32
local B[1]:u32
block entry:
    store A[0:u32], 11:u32
    store B[0:u32], 22:u32
    ignored:u32 = call child(B, A)
    a:u32 = load A[0:u32]
    b:u32 = load B[0:u32]
    result:u32 = add a, b
    ret result
func child(A:u32[1], B:u32[1]) -> u32
block entry:
    store A[0:u32], 33:u32
    value:u32 = load B[0:u32]
    ret value
"""), require_ssa=True)
        design = lower_module_to_seq(module, top="child")
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.uir"
            attached = Path(temporary) / "child.uhir"
            source.write_text(pretty(module))
            attached.write_text(format_uhir(design))
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["run", str(source), "--uhir", str(attached)])
        self.assertEqual(code, 0, stderr.getvalue())
        self.assertEqual(stdout.getvalue().strip(), "44")


if __name__ == "__main__":
    unittest.main()
