"""Saved µIR-to-RTL regressions for local FIFOs and concurrent child consumers."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets

from test.regression.local_streams.run import ROOT, synthesize


FIXTURES = Path(__file__).with_name("local_streams")


def memory_vectors():
    # Match the harness's input generator; expected outputs are computed
    # independently by Python arithmetic and the C++ arithmetic reference.
    for seed in (1, 2, 7, 19, 31415, 0xdeadbeef, 124, 128, 129):
        state = seed
        values = []
        for _ in range(8):
            state = (state * 1664525 + 1013904223) & 0xffffffff
            values.append(state ^ 0x8910abcd)
        bias = (state * 1664525 + 1013904223) & 0xffffffff
        yield values, bias


class LocalStreamRegressionTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "local_streams_test_build"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="case-", dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    def _rtl(self, design, library, output, fixture, *, sequential=False, residual=False):
        rtl = output / "design.v"
        rtl.write_text(lower_uglir_to_rtl(design, "verilog"))
        assets = _collect_verilog_support_assets(design, library, ROOT / "src/uhls/backend/hls/impl/generic")
        harness = FIXTURES / f"{fixture}.cpp"
        if fixture == "fork_pair":
            harness = output / "bench.cpp"
            harness.write_text((FIXTURES / "local_fifo.cpp").read_text()
                               .replace("Vlocal_fifo", "Vfork_pair")
                               .replace("18 *", "11 *").replace("+ 51", "+ 23"))
        command = ["verilator", "--cc", "--exe", "--build", "--top-module", design.name,
                   "--Mdir", str(output / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                   "-CFLAGS", "-std=c++17" + (" -DSEQUENTIAL=1" if sequential else "")
                   + (" -DRESIDUAL=1" if residual else ""),
                   str(rtl), *map(str, assets.sources), str(harness),
                   *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines]]
        built = subprocess.run(command, cwd=output, capture_output=True, text=True, timeout=120)
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        result = subprocess.run([str(output / "obj_dir" / f"V{design.name}")],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("checks passed", result.stdout)
        return result.stdout


    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ compiler required")
    def test_local_fifo_wraparound_reset_and_repeated_invocations(self):
        for algorithm, encoding in (("asap", "binary"), ("alap", "one_hot")):
            with self.subTest(algorithm=algorithm, encoding=encoding):
                output = self.output / algorithm
                _, design, library = synthesize(FIXTURES / "local_fifo.uir", output,
                                               algorithm=algorithm, encoding=encoding)
                self.assertEqual({port.name for port in design.inputs}, {"clk", "rst", "req_valid", "resp_ready", "value"})
                self._rtl(design, library, output, "local_fifo")

    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ compiler required")
    def test_two_forked_children_exchange_through_one_local_fifo(self):
        _, design, library = synthesize(FIXTURES / "fork_pair.uir", self.output)
        self._rtl(design, library, self.output, "fork_pair")

    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ compiler required")
    def test_fifo_owned_by_a_called_module_preserves_invocation_lifetime(self):
        nested = (FIXTURES / "fork_pair.uir").read_text().replace("func fork_pair(", "func owning_pair(", 1)
        source = """func fork_pair(value:u8) -> u8
block entry:
    result:u8 = call owning_pair(value)
    ret result

""" + nested
        fixture = self.output / "nested.uir"
        fixture.write_text(source)
        _, design, library = synthesize(fixture, self.output)
        self._rtl(design, library, self.output, "fork_pair")

    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ compiler required")
    def test_memory_to_child_overlap_and_backpressure(self):
        for algorithm, encoding in (("asap", "binary"), ("alap", "one_hot")):
            with self.subTest(algorithm=algorithm, encoding=encoding):
                output = self.output / algorithm
                _, design, library = synthesize(FIXTURES / "memory_to_child.uir", output,
                                               algorithm=algorithm, encoding=encoding)
                modules = [module for module in design.modules if module.name == "uhls_fn_consume"]
                self.assertEqual(len(modules), 1, "child hardware definition must be reused, not flattened")
                self.assertFalse(any("tokens" in port.name for port in (*design.inputs, *design.outputs)),
                                 "local storage must not leak into the external interface")
                observed = self._rtl(design, library, output, "memory_to_child")
                expected = [(values[3] + 2 * values[0] + 3 * values[6] + 5 * values[2] + bias) & 0xffffffff
                            for values, bias in memory_vectors()]
                results = [int(line.split()[1]) for line in observed.splitlines() if line.startswith("RESULT ")]
                self.assertEqual(results, expected, "RTL disagrees with the arithmetic reference on memory-fed child results")

    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ compiler required")
    def test_ordinary_call_does_not_silently_become_concurrent(self):
        source = (FIXTURES / "memory_to_child.uir").read_text()
        source = source.replace("    worker:task<u32> = fork consume(tokens, start, bias)\n", "")
        source = source.replace("result:u32 = join worker", "result:u32 = call consume(tokens, start, bias)")
        fixture = self.output / "sequential.uir"
        fixture.write_text(source)
        _, design, library = synthesize(fixture, self.output)
        self._rtl(design, library, self.output, "memory_to_child", sequential=True)

    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ compiler required")
    def test_completion_cannot_discard_undrained_local_tokens(self):
        source = """func local_fifo(value:u8) -> u8
local tokens:stream<u8> depth=1

block entry:
    push tokens, value
    ret value
"""
        fixture = self.output / "residual.uir"
        fixture.write_text(source)
        _, design, library = synthesize(fixture, self.output)
        self._rtl(design, library, self.output, "local_fifo", residual=True)


if __name__ == "__main__":
    unittest.main()
