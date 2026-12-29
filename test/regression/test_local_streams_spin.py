"""Generated local FIFO hierarchy: exact SPIN checks and eager RTL correspondence."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.interpreter import InterpreterError, StreamFIFO, run_uir
from uhls.middleend.uir import ArrayType, StreamType, parse_module, verify_module

from test.regression.local_streams.verify import (
    CONFIGURATIONS, ROOT, cases, check_case, compare_eager_rtl, synthesize, trace_rows,
)


SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")
RTL = shutil.which("verilator") and shutil.which("c++")


class LocalHierarchyProofFixturesTests(unittest.TestCase):
    def test_all_proof_sources_roundtrip_through_the_actual_synthesis_pipeline(self):
        scratch = ROOT / "local_streams_proof_test_build"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="synthesis-", dir=scratch) as temporary:
            for case in cases().values():
                with self.subTest(case=case.name):
                    output = Path(temporary) / case.name
                    output.mkdir()
                    source = output / "source.uir"
                    source.write_text(case.source)
                    synthesize(source, output)

    def test_passing_fixtures_and_deliberate_failures_have_independent_reference_outcomes(self):
        expected = {"local_fifo": 177, "fork_pair": 100, "nested_owner": 100,
                    "memory_to_child": 44, "sequential_depth4": 44}
        for case in cases().values():
            with self.subTest(case=case.name):
                module = verify_module(parse_module(case.source), require_ssa=True)
                entry = module.functions[0]
                arguments, arrays = {}, {}
                for parameter in entry.params:
                    if isinstance(parameter.type, StreamType):
                        arguments[parameter.name] = StreamFIFO(str(parameter.type.element_type), 1, [1]).reader
                    elif isinstance(parameter.type, ArrayType):
                        arrays[parameter.name] = list(range(8))
                    else:
                        arguments[parameter.name] = 13 if parameter.name == "bias" else 7
                if case.completion == "proved":
                    self.assertEqual(run_uir(entry, arguments, arrays, module).return_value, expected[case.name])
                else:
                    reason = "not drained" if case.name == "residual" else "deadlock"
                    with self.assertRaisesRegex(InterpreterError, reason):
                        run_uir(entry, arguments, arrays, module)

    def test_trace_reader_preserves_idle_edges_and_ignores_source_listing(self):
        text = 'HIER_EDGE 0 0 0\n  [printf("HIER_EDGE %d %d %d", a,b,c)]\nHIER_EDGE 0 0 0\nHIER_EDGE 1 1 0\n'
        self.assertEqual(trace_rows(text, 3), [(0, 0, 0), (0, 0, 0), (1, 1, 0)])


@unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
class LocalHierarchySpinRegressionTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "local_streams_proof_test_build"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="case-", dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    def test_local_fifo_fork_join_nested_owner_and_fair_memory_service_complete(self):
        for case in cases().values():
            if case.completion != "proved":
                continue
            for algorithm, encoding in CONFIGURATIONS:
                with self.subTest(case=case.name, algorithm=algorithm, encoding=encoding):
                    *_, model, safety, completion = check_case(
                        case, self.output / case.name / algorithm, algorithm=algorithm,
                        encoding=encoding, spin=SPIN, cc=CC,
                    )
                    self.assertEqual(safety.errors, 0)
                    self.assertEqual(completion.errors, 0)
                    self.assertTrue(model.metadata["trace"])

    def test_ordering_depth_and_residual_failures_have_replayed_fair_counterexamples(self):
        for case in cases().values():
            if case.completion != "counterexample":
                continue
            with self.subTest(case=case.name):
                *_, safety, completion = check_case(case, self.output / case.name, spin=SPIN, cc=CC)
                self.assertEqual(safety.errors, 0)
                self.assertGreater(completion.errors, 0)
                self.assertTrue((completion.directory / "model.pml.trail").is_file())
                self.assertIn("START OF CYCLE", (completion.directory / "replay.stdout").read_text())

    @unittest.skipUnless(RTL, "Verilator and C++ compiler required")
    def test_eager_model_and_rtl_match_every_dispatch_fifo_call_and_retirement_edge(self):
        # Fair proofs above quantify over unbounded finite external delays. This
        # separate deterministic check tests extractor/RTL correspondence, and
        # deliberately retains idle edges before and after the token transfers.
        for name in ("local_fifo", "fork_pair", "nested_owner", "memory_to_child", "residual"):
            case = cases()[name]
            with self.subTest(case=name):
                output = self.output / name
                output.mkdir()
                source = output / "source.uir"
                source.write_text(case.source)
                fsm, design, library = synthesize(source, output)
                self.assertGreater(compare_eager_rtl(case, fsm, design, library, output / "eager", spin=SPIN), 0)


if __name__ == "__main__":
    unittest.main()
