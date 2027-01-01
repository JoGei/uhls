"""Real RTL for retained memory producer/stream consumer loops."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.interpreter import run_uir
from uhls.middleend.uir import parse_module, verify_module

from test.regression.stream_memory_loops.cases import cases
from test.regression.stream_memory_loops.rtl import ROOT, run_case


@unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ are required")
class StreamMemoryLoopRTLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ROOT / "stream_memory_loops_build"
        build.mkdir(exist_ok=True)
        # Retain saved stages, instrumented RTL, logs, and per-configuration
        # results so an assertion includes replayable simulation evidence.
        cls.output = Path(tempfile.mkdtemp(prefix="rtl-", dir=build)).resolve()

    def _run_polarities(self, case, algorithm, encoding):
        outputs = {}
        for polarity in ("active_hi", "active_lo"):
            with self.subTest(case=case.name, algorithm=algorithm, encoding=encoding, polarity=polarity):
                directory = self.output / case.name / algorithm / encoding / polarity
                outputs[polarity] = run_case(case, directory, algorithm=algorithm, encoding=encoding,
                                             reset=f"sync+{polarity}")
        self.assertEqual(outputs["active_hi"], outputs["active_lo"],
                         "physical reset polarity changed logical traces, payloads, or stall behavior")
        return outputs["active_hi"]

    def test_zero_one_four_retained_iterations_with_stalls_and_reset(self):
        for name in ("zero", "one", "four"):
            case = cases()[name]
            module = verify_module(parse_module(case.source), require_ssa=True)
            for algorithm in ("asap", "alap"):
                for encoding in ("binary", "one_hot"):
                    with self.subTest(case=name, algorithm=algorithm, encoding=encoding):
                        output = self._run_polarities(case, algorithm, encoding)
                        results = [tuple(map(int, line.split()[1:])) for line in output.splitlines()
                                   if line.startswith("RESULT ")]
                        self.assertGreaterEqual(len(results), 36, "reference/random/repeated coverage missing")
                        for *values, actual in results:
                            self.assertEqual(actual, case.expected_result(values))
                            memory = list(values)
                            reference = run_uir(module.functions[0], {}, arrays={"memory": memory}, module=module)
                            self.assertEqual(actual, reference.return_value)
                            self.assertEqual(memory, values, "the producer must only read memory")
                        self.assertIn("COVERAGE completed=", output)
                        self.assertIn("TRACE ", output)

    def test_underfed_and_early_join_never_fabricate_completion(self):
        observed = {}
        for name in ("underfed", "early_join"):
            case = cases()[name]
            for algorithm, encoding in (("asap", "binary"), ("alap", "one_hot")):
                with self.subTest(case=name, algorithm=algorithm, encoding=encoding):
                    output = self._run_polarities(case, algorithm, encoding)
                    self.assertNotIn("RESULT ", output)
                    expected = (f"BLOCKED pushes={case.expected_push_count} pops={case.expected_pop_count} "
                                f"index={case.expected_pop_count} loads={case.expected_load_count} "
                                f"producer_index={case.expected_push_count}")
                    self.assertEqual(output.count(expected), 2, "negative must block again after reset/restart")
                    observed[f"{name}/{algorithm}/{encoding}"] = expected
        (self.output / "negative_observations.json").write_text(json.dumps(observed, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main()
