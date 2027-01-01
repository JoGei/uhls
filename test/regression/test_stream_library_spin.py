"""Generated-model proofs survive opaque stream callable export and relocation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from test.regression.stream_memory_loops.cases import cases
from test.regression.stream_library.run import (
    CONFIGURATIONS, REPRESENTATIVES, ROOT, compare_eager, compare_proofs, models, prepare_pair,
)


SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")
RTL = shutil.which("verilator") and shutil.which("c++")


class StreamLibraryModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ROOT / "stream_library_build"
        build.mkdir(exist_ok=True)
        cls.output = Path(tempfile.mkdtemp(prefix="models-", dir=build)).resolve()

    def test_all_package_variants_preserve_dynamic_budgets_and_opaque_hardware(self):
        for algorithm, encoding, polarity in CONFIGURATIONS:
            with self.subTest(algorithm=algorithm, encoding=encoding, package_polarity=polarity):
                case = cases()["four"]
                pair = prepare_pair(case, self.output / algorithm / encoding / polarity,
                                    algorithm=algorithm, encoding=encoding, package_polarity=polarity)
                exported = models(case, pair)
                self.assertEqual(set(exported), {"source", "imported"})
                self.assertFalse((pair.output / "original").exists())


@unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
class StreamLibrarySpinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ROOT / "stream_library_build"
        build.mkdir(exist_ok=True)
        cls.output = Path(tempfile.mkdtemp(prefix="proof-", dir=build)).resolve()

    def test_source_and_imported_proofs_agree_for_successes_and_exact_deadlock_prefixes(self):
        for name in ("zero", "one", "four", "underfed", "early_join"):
            for algorithm, encoding, polarity in REPRESENTATIVES:
                with self.subTest(case=name, algorithm=algorithm, encoding=encoding, package_polarity=polarity):
                    case = cases()[name]
                    pair = prepare_pair(case, self.output / name / algorithm, algorithm=algorithm,
                                        encoding=encoding, package_polarity=polarity)
                    statuses = compare_proofs(case, pair, spin=SPIN, cc=CC)
                    expected = ("proved", "proved" if case.expected_completion else "counterexample")
                    self.assertEqual(statuses, {"source": expected, "imported": expected})
                    if not case.expected_completion:
                        source = json.loads((pair.output / "source/fair/blocked_prefix.json").read_text())
                        imported = json.loads((pair.output / "imported/fair/blocked_prefix.json").read_text())
                        self.assertEqual(source, imported)

    @unittest.skipUnless(RTL, "Verilator and C++ required for eager model/RTL correspondence")
    def test_external_eager_edges_match_actual_packaged_hdl(self):
        for name in ("four", "underfed"):
            with self.subTest(case=name):
                case = cases()[name]
                pair = prepare_pair(case, self.output / "eager" / name, algorithm="alap",
                                    encoding="one_hot", package_polarity="active_lo")
                edges = compare_eager(case, pair, spin=SPIN)
                self.assertGreater(edges["source"], 0)
                self.assertEqual(edges["source"], edges["imported"])


if __name__ == "__main__":
    unittest.main()
