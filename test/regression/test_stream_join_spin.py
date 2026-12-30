"""Generated-model safety/completion and external RTL edge correspondence."""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import tempfile
import unittest

from test.regression.stream_join.cases import cases
from test.regression.stream_join.run import ROOT, REPRESENTATIVES, compare_eager, compare_proofs, prepare_pair


SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")


@unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
class StreamJoinSpinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ROOT / "stream_join_build"
        build.mkdir(exist_ok=True)
        cls.output = Path(tempfile.mkdtemp(prefix="proof-", dir=build)).resolve()

    def test_safety_and_completion_for_every_source_and_imported_case(self):
        def check(case, algorithm, encoding, polarity):
            pair = prepare_pair(case, self.output / case.name / algorithm, algorithm=algorithm,
                                encoding=encoding, package_polarity=polarity)
            return compare_proofs(case, pair, spin=SPIN, cc=CC)

        # Each pair owns its package, compiler artifacts and SPIN directory.
        # Two independent searches keep this complete finite matrix practical.
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = {pool.submit(check, case, algorithm, encoding, polarity): (case, algorithm, encoding)
                     for case in cases().values() for algorithm, encoding, polarity in REPRESENTATIVES}
            for task in as_completed(tasks):
                case, algorithm, encoding = tasks[task]
                with self.subTest(case=case.name, algorithm=algorithm, encoding=encoding):
                    wanted = ("proved", "proved" if case.expected_completion else "counterexample")
                    self.assertEqual(task.result(), {"source": wanted, "imported": wanted})

    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ required")
    def test_external_eager_edges_match_success_and_each_distinct_deadlock(self):
        for name in ("four", "underfed_b", "input_order", "output_full"):
            with self.subTest(case=name):
                case = cases()[name]
                pair = prepare_pair(case, self.output / "eager" / name, algorithm="alap",
                                    encoding="one_hot", package_polarity="active_lo")
                edges = compare_eager(case, pair, spin=SPIN)
                self.assertGreater(edges["source"], 0)
                self.assertEqual(edges["source"], edges["imported"])


if __name__ == "__main__":
    unittest.main()
