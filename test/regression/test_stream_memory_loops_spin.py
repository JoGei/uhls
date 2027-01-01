"""Exact generated-controller proofs for concurrent retained memory/stream loops."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.backend.hls.verify import export_hierarchical_stream_model

from test.regression.local_streams.run import synthesize
from test.regression.stream_memory_loops.cases import cases
from test.regression.stream_memory_loops.verify import (
    CONFIGURATIONS, ROOT, compare_eager_rtl, proof_case, validate_metadata, verify_case,
)


SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")
RTL = shutil.which("verilator") and shutil.which("c++")


class StreamMemoryLoopModelRegressionTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "stream_memory_loops_proof_test_build"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="case-", dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    def test_dynamic_transfer_budgets_survive_saved_synthesis_stages(self):
        for case in cases().values():
            with self.subTest(case=case.name):
                output = self.output / case.name
                output.mkdir()
                source = output / "source.uir"
                source.write_text(case.source)
                fsm, _, library = synthesize(source, output)
                model = export_hierarchical_stream_model(fsm, component_library=library)
                validate_metadata(case, model.metadata)

    @unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
    def test_zero_one_four_complete_for_each_schedule_and_encoding(self):
        for name in ("zero", "one", "four"):
            for algorithm, encoding in CONFIGURATIONS:
                with self.subTest(case=name, algorithm=algorithm, encoding=encoding):
                    *_, safety, completion = verify_case(
                        cases()[name], self.output / name / f"{algorithm}-{encoding}",
                        algorithm=algorithm, encoding=encoding, spin=SPIN, cc=CC,
                    )
                    self.assertEqual((safety.status, completion.status), ("proved", "proved"))

    @unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
    def test_underfed_and_balanced_early_join_have_exact_replayed_failures(self):
        for name in ("underfed", "early_join"):
            for algorithm, encoding in (("asap", "binary"), ("alap", "one_hot")):
                with self.subTest(case=name, algorithm=algorithm, encoding=encoding):
                    output = self.output / name / algorithm
                    *_, safety, completion = verify_case(
                        cases()[name], output, algorithm=algorithm, encoding=encoding, spin=SPIN, cc=CC,
                    )
                    self.assertEqual((safety.status, completion.status), ("proved", "counterexample"))
                    self.assertTrue((output / "blocked_prefix.json").is_file())
                    self.assertTrue((completion.directory / "model.pml.trail").is_file())

    @unittest.skipUnless(SPIN and RTL, "SPIN, Verilator and C++ compiler required")
    def test_eager_model_and_rtl_match_iteration_and_deadlock_edges(self):
        for name in ("zero", "one", "four", "underfed", "early_join"):
            with self.subTest(case=name):
                case = cases()[name]
                output = self.output / name
                output.mkdir()
                source = output / "source.uir"
                source.write_text(case.source)
                fsm, design, library = synthesize(source, output)
                self.assertGreater(compare_eager_rtl(proof_case(case), fsm, design, library,
                                                    output / "eager", spin=SPIN), 0)


if __name__ == "__main__":
    unittest.main()
