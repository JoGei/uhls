"""Ordinary calls wait for stream input; only an explicit fork overlaps a feeder."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.interpreter import InterpreterError, run_uir
from uhls.middleend.uir import parse_module, verify_module

from test.regression.local_streams.verify import (
    ProofCase, ROOT, check_case, compare_eager_rtl, synthesize,
)


SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")
RTL = shutil.which("verilator") and shutil.which("c++")


def _case(name: str, body: str, *, deadlocks: bool = False) -> ProofCase:
    # Keep these user-facing examples independent of the larger loop/memory
    # fixtures: a single token and depth one distinguish call from fork.
    source = f"""func {name}() -> u8
local q:stream<u8> depth=1
block entry:
    {body}

func child(input:istream<u8>) -> u8
block entry:
    value:u8 = pop input
    ret value
"""
    return ProofCase(name, source, "counterexample" if deadlocks else "proved",
                     0 if deadlocks else None)


CASES = (
    _case("call_before_push", """result:u8 = call child(q)
    push q, 8:u8
    ret result""", deadlocks=True),
    _case("push_before_call", """push q, 8:u8
    result:u8 = call child(q)
    ret result"""),
    _case("fork_then_push", """work:task<u8> = fork child(q)
    push q, 8:u8
    result:u8 = join work
    ret result"""),
)


def _interpret(case: ProofCase):
    module = verify_module(parse_module(case.source), require_ssa=True)
    return run_uir(module.functions[0], module=module, trace=True)


def _output_directory() -> Path:
    scratch = ROOT / "stream_call_ordering_build"
    scratch.mkdir(exist_ok=True)
    # Preserve generated models, counterexample trails and RTL traces in the
    # ignored build tree so a failure remains directly inspectable.
    return Path(tempfile.mkdtemp(prefix="case-", dir=scratch))


class StreamCallOrderingReferenceTests(unittest.TestCase):
    def test_call_before_push_blocks_without_implicit_async_execution(self):
        with self.assertRaisesRegex(InterpreterError, "stream/task deadlock") as caught:
            _interpret(CASES[0])
        self.assertIn("call waits", str(caught.exception))
        self.assertIn("occupancy=0/1", str(caught.exception))

    def _assert_one_token_result(self, case):
        result = _interpret(case)
        self.assertEqual(result.return_value, 8)
        self.assertEqual(
            [(event["operation"], event["value"], event["occupancy"])
             for event in result.state.stream_transfers],
            [("push", 8, 1), ("pop", 8, 0)],
        )

    def test_push_before_call_returns_the_prefilled_token(self):
        self._assert_one_token_result(CASES[1])

    def test_fork_allows_the_parent_to_feed_the_child(self):
        self._assert_one_token_result(CASES[2])

    def test_all_three_cases_roundtrip_through_saved_synthesis_artifacts(self):
        output = _output_directory()
        for case in CASES:
            with self.subTest(case=case.name):
                destination = output / case.name
                destination.mkdir()
                source = destination / "source.uir"
                source.write_text(case.source)
                synthesize(source, destination)


@unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
class StreamCallOrderingFormalTests(unittest.TestCase):
    def test_call_order_controls_completion_under_fair_external_service(self):
        output = _output_directory()
        for case in CASES:
            with self.subTest(case=case.name):
                *_, safety, completion = check_case(case, output / case.name, spin=SPIN, cc=CC)
                self.assertEqual(safety.errors, 0)
                self.assertEqual(completion.status, case.completion)
                if case.completion == "counterexample":
                    replay = (completion.directory / "replay.stdout").read_text()
                    self.assertIn("START OF CYCLE", replay)
                    self.assertGreater(completion.errors, 0)
                else:
                    self.assertEqual(completion.errors, 0)

    @unittest.skipUnless(RTL, "Verilator and C++ compiler required")
    def test_eager_model_and_rtl_agree_for_prefill_fork_and_blocked_call(self):
        output = _output_directory()
        for case in CASES:
            with self.subTest(case=case.name):
                destination = output / case.name
                destination.mkdir()
                source = destination / "source.uir"
                source.write_text(case.source)
                fsm, design, library = synthesize(source, destination)
                edges = compare_eager_rtl(case, fsm, design, library, destination / "eager", spin=SPIN)
                if case.completion == "counterexample":
                    # This finite correspondence check supports the formal
                    # counterexample above; a timeout alone is not a proof.
                    self.assertEqual(edges, 256)
                else:
                    self.assertGreater(edges, 0)


if __name__ == "__main__":
    unittest.main()
