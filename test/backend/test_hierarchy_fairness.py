"""The compact fairness observer preserves independent recurrent service."""

import os
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.backend.hls.verify import verify_spin
from uhls.backend.hls.verify.hierarchy import _fairness_observer


_SPIN = shutil.which(os.environ.get("UHLS_SPIN", "spin"))
_CC = shutil.which(os.environ.get("UHLS_CC", "cc"))


def _model(count, choices, claim, declarations=()):
    flags = [f"service_{index}" for index in range(count)]
    state, observer = _fairness_observer(flags)
    return "\n".join([
        *(f"bool {flag} = false;" for flag in flags), *declarations, *state,
        "active proctype service() { do :: atomic {", *choices,
        "d_step {", *observer, "}", "} od }", f"ltl check {{ {claim} }}",
    ])


@unittest.skipUnless(_SPIN and _CC, "SPIN and a C compiler are required")
class HierarchyFairnessTests(unittest.TestCase):
    def check_model(self, model):
        with tempfile.TemporaryDirectory(prefix="uhls-fairness-") as temporary:
            result = verify_spin(model, output_dir=Path(temporary), claim="check", spin=_SPIN, cc=_CC)
            self.assertEqual(result.status, "proved", result.reason)

    def test_round_observer_is_equivalent_for_all_independent_three_flag_traces(self):
        # This finite observer model explores arbitrary independent allowance
        # sequences, including permanent starvation and staggered recurrence.
        flags = [f"service_{index}" for index in range(3)]
        choices = [f"if :: {flag} = false :: {flag} = true fi;" for flag in flags]
        independent = " && ".join(f"([]<> {flag})" for flag in flags)
        # Check both implications separately: their conjunction is equivalence,
        # but expanding a single biconditional inflates SPIN's LTL translator.
        for claim in (f"({independent}) -> ([]<> fair_round)",
                      f"([]<> fair_round) -> ({independent})"):
            with self.subTest(claim=claim):
                self.check_model(_model(3, choices, claim))

    def test_seven_fair_services_need_not_be_allowed_on_the_same_edge(self):
        # Exactly one service is allowed on each edge. Every service recurs,
        # while their simultaneous conjunction is never true.
        choices = [f"service_{index} = (turn == {index});" for index in range(7)]
        choices.append("turn = (turn + 1) % 7;")
        self.check_model(_model(7, choices, "[]<> fair_round", ["byte turn = 0;"]))

    def test_any_permanently_missing_service_prevents_completed_rounds(self):
        # Choose the missing member once; prove the assertion for all seven
        # choices. Safety has no fairness assumption to exclude these traces.
        flags = [f"service_{index}" for index in range(7)]
        declarations, observer = _fairness_observer(flags)
        model = "\n".join([
            "byte missing = 0;", *(f"bool {flag} = false;" for flag in flags), *declarations,
            "active proctype service() { if",
            *(f":: missing = {index}" for index in range(7)), "fi;",
            "do :: d_step {", *(f"{flag} = (missing != {index});" for index, flag in enumerate(flags)),
            *observer, "assert(!fair_round);", "} od }",
        ])
        with tempfile.TemporaryDirectory(prefix="uhls-fairness-missing-") as temporary:
            result = verify_spin(model, output_dir=Path(temporary), spin=_SPIN, cc=_CC)
            self.assertEqual(result.status, "proved", result.reason)


if __name__ == "__main__":
    unittest.main()
