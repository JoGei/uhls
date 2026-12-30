"""Relocated stream callable RTL agrees with a source-built consumer."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.interpreter import run_uir
from uhls.middleend.uir import parse_module, verify_module

from test.regression.stream_memory_loops.cases import cases
from test.regression.stream_library.run import CONFIGURATIONS, REPRESENTATIVES, ROOT, compare_rtl, prepare_pair


@unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ are required")
class StreamLibraryRTLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ROOT / "stream_library_build"
        build.mkdir(exist_ok=True)
        cls.output = Path(tempfile.mkdtemp(prefix="rtl-", dir=build)).resolve()

    def _compare(self, name, algorithm, encoding, polarity):
        case = cases()[name]
        directory = self.output / name / algorithm / encoding / polarity
        pair = prepare_pair(case, directory, algorithm=algorithm, encoding=encoding, package_polarity=polarity)
        output = compare_rtl(case, pair)
        if case.expected_completion:
            module = verify_module(parse_module(case.source), require_ssa=True)
            results = [tuple(map(int, line.split()[1:])) for line in output.splitlines() if line.startswith("RESULT ")]
            self.assertGreaterEqual(len(results), 40)
            for *values, actual in results:
                self.assertEqual(actual, case.expected_result(values))
                memory = list(values)
                reference = run_uir(module.functions[0], {}, arrays={"memory": memory}, module=module)
                self.assertEqual(actual, reference.return_value)
                self.assertEqual(memory, values)
        else:
            expected = (f"BLOCKED pushes={case.expected_push_count} pops={case.expected_pop_count} "
                        f"loads={case.expected_load_count} producer_index={case.expected_push_count}")
            self.assertEqual(output.count(expected), 2)
            self.assertNotIn("RESULT ", output)
        summary = json.loads((directory / "rtl_comparison.json").read_text())
        self.assertTrue(summary["matched"])
        self.assertFalse(summary["opaque_child_internal_taps"])

    def test_four_tokens_for_each_independent_package_schedule_encoding_and_reset(self):
        for algorithm, encoding, polarity in CONFIGURATIONS:
            with self.subTest(algorithm=algorithm, encoding=encoding, package_polarity=polarity):
                self._compare("four", algorithm, encoding, polarity)

    def test_zero_one_and_blocking_cases_after_package_relocation(self):
        for name in ("zero", "one", "underfed", "early_join"):
            for algorithm, encoding, polarity in REPRESENTATIVES:
                with self.subTest(case=name, algorithm=algorithm, encoding=encoding, package_polarity=polarity):
                    self._compare(name, algorithm, encoding, polarity)


if __name__ == "__main__":
    unittest.main()
