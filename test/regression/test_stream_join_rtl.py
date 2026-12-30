"""Typed allocation and relocated three-port callable RTL acceptance."""

from pathlib import Path
import shutil
import tempfile
import unittest

from test.regression.stream_join.cases import cases
from test.regression.stream_join.run import ROOT, CONFIGURATIONS, REPRESENTATIVES, compare_rtl, prepare_pair


@unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ required")
class StreamJoinRTLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ROOT / "stream_join_build"
        build.mkdir(exist_ok=True)
        cls.output = Path(tempfile.mkdtemp(prefix="rtl-", dir=build)).resolve()

    def _compare(self, name, algorithm, encoding, polarity):
        case = cases()[name]
        pair = prepare_pair(case, self.output / name / algorithm / encoding / polarity,
                            algorithm=algorithm, encoding=encoding, package_polarity=polarity)
        rows = compare_rtl(case, pair)
        if case.expected_completion:
            self.assertGreaterEqual(len(rows), 34)
            for row in rows:
                values = list(map(int, row.split()[1:]))
                self.assertEqual(len(values), 13)
                left, right, actual = values[:4], values[4:8], values[8:12]
                self.assertEqual(actual[:case.bound], list(case.output_values(left, right)))
                self.assertEqual(values[12], case.bound)
        else:
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0], rows[1])

    def test_four_tokens_for_all_independent_package_configurations(self):
        for algorithm, encoding, polarity in CONFIGURATIONS:
            with self.subTest(algorithm=algorithm, encoding=encoding, polarity=polarity):
                self._compare("four", algorithm, encoding, polarity)

    def test_all_other_cases_with_both_representative_packages(self):
        for name in cases():
            if name == "four":
                continue
            for algorithm, encoding, polarity in REPRESENTATIVES:
                with self.subTest(case=name, algorithm=algorithm, encoding=encoding, polarity=polarity):
                    self._compare(name, algorithm, encoding, polarity)


if __name__ == "__main__":
    unittest.main()
