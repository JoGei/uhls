"""Check real finite Promela models and conservative SPIN result handling."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls.verify.spin import verify_spin


_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES = Path(__file__).with_name("fixtures") / "streams"
_SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
_CC = os.environ.get("UHLS_CC") or shutil.which("cc")
_DONE = "bool done = false; init { done = true; }\nltl completion { <> done }\n"
_SUMMARY = """Full statespace search for:
    never claim             - (not selected)
    assertion violations    +
    acceptance cycles       - (not selected)
    invalid end states      +
State-vector 20 byte, depth reached 3, errors: 0
    3 states, stored
    3 transitions (= stored+matched)
"""


class _Artifacts(unittest.TestCase):
    def setUp(self):
        scratch = _ROOT / "spin_test_build"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="adapter-", dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def report(self, result, model, claim=None):
        self.assertEqual(result.directory.parent, self.root)
        self.assertEqual((result.directory / "model.pml").read_text(), model)
        report = json.loads((result.directory / "report.json").read_text())
        self.assertEqual(report["status"], result.status)
        self.assertEqual(report["errors"], result.errors)
        self.assertEqual(report["claim"], claim)
        self.assertEqual(report["mode"], "safety" if claim is None else "ltl")
        self.assertEqual(report["model_sha256"], sha256(model.encode()).hexdigest())
        for command in report["commands"]:
            self.assertIsInstance(command["argv"], list)
            self.assertTrue(all(isinstance(argument, str) for argument in command["argv"]))
            self.assertTrue((result.directory / command["stdout"]).is_file())
            self.assertTrue((result.directory / command["stderr"]).is_file())
        return report


class SpinFailureTests(_Artifacts):
    def fake_tools(self, *, output=_SUMMARY, stderr="", pan_error=None,
                   compile_failure=False, version="Spin Version 6.5.2 -- 6 December 2019"):
        spin, cc = self.root / "mock-spin", self.root / "mock-cc"
        for path in (spin, cc):
            path.write_text("mock executable; subprocess is intercepted\n")
            path.chmod(0o700)

        def run(command, directory, timeout):
            self.assertIsInstance(command, list)
            if command[-1] == "-V":
                return subprocess.CompletedProcess(command, 0, version, "")
            if command[-1] == "--version":
                return subprocess.CompletedProcess(command, 0, "cc test compiler", "")
            if command[0] == str(spin):
                (directory / "pan.c").write_text("mock verifier\n")
                return subprocess.CompletedProcess(command, 0, "", "")
            if command[0] == str(cc):
                if compile_failure:
                    return subprocess.CompletedProcess(command, 1, "", "compiler rejected verifier")
                (directory / "pan").write_text("mock compiled verifier\n")
                return subprocess.CompletedProcess(command, 0, "", "")
            self.assertEqual(Path(command[0]).name, "pan")
            if pan_error:
                raise pan_error
            return subprocess.CompletedProcess(command, 0, output, stderr)

        return str(spin), str(cc), run

    def test_completed_exact_mock_records_commands_versions_and_unique_runs(self):
        spin, cc, run = self.fake_tools()
        with patch("uhls.backend.hls.verify.spin._run", side_effect=run):
            results = [verify_spin(_DONE, output_dir=self.root, spin=spin, cc=cc) for _ in range(2)]
        self.assertNotEqual(results[0].directory, results[1].directory)
        for result in results:
            self.assertEqual(result.status, "proved", result.reason)
            report = self.report(result, _DONE)
            self.assertEqual(set(report["versions"]), {"spin", "cc"})
            commands = {entry["stage"]: entry["argv"] for entry in report["commands"]}
            self.assertIn("-DNOREDUCE", commands["compile"])
            self.assertIn("-DSAFETY", commands["compile"])
            self.assertIn("-DNOCLAIM", commands["compile"])
            self.assertIn("-b", commands["verify"])

    def test_successful_exit_cannot_hide_an_incomplete_or_unrecognized_search(self):
        cases = {
            "no_summary": "verifier finished without a recognizable summary",
            "partial_search": _SUMMARY + "Warning: Search not completed\n",
            "depth_limit": _SUMMARY + "error: max search depth too small\n",
            "memory_limit": _SUMMARY + "out of memory\n",
            "bitstate": _SUMMARY + "Bitstate search\n",
            "hash_compact": _SUMMARY + "Hash-compact search\n",
            "unknown_warning": _SUMMARY + "warning: unrecognized verification limitation\n",
            "assertions_disabled": _SUMMARY.replace("assertion violations    +", "assertion violations    -"),
            "end_states_disabled": _SUMMARY.replace("invalid end states      +", "invalid end states      -"),
        }
        for label, output in cases.items():
            with self.subTest(case=label):
                spin, cc, run = self.fake_tools(output=output)
                with patch("uhls.backend.hls.verify.spin._run", side_effect=run):
                    result = verify_spin(_DONE, output_dir=self.root, spin=spin, cc=cc)
                self.assertEqual(result.status, "unknown", result.reason)
                self.report(result, _DONE)

    def test_timeout_preserves_partial_logs_without_claiming_a_counterexample(self):
        error = subprocess.TimeoutExpired(["pan"], 0.1, output=b"partial search\n", stderr=b"stopped\n")
        spin, cc, run = self.fake_tools(pan_error=error)
        with patch("uhls.backend.hls.verify.spin._run", side_effect=run):
            result = verify_spin(_DONE, output_dir=self.root, spin=spin, cc=cc, timeout=0.1)
        self.assertEqual(result.status, "unknown", result.reason)
        report = self.report(result, _DONE)
        self.assertTrue(report["commands"][-1]["timed_out"])
        self.assertEqual((result.directory / "verify.stdout").read_text(), "partial search\n")
        self.assertEqual((result.directory / "verify.stderr").read_text(), "stopped\n")

    def test_missing_tool_compile_failure_and_unsupported_version_are_errors(self):
        missing = verify_spin(_DONE, output_dir=self.root, spin=str(self.root / "absent-spin"))
        self.assertEqual(missing.status, "error", missing.reason)
        self.report(missing, _DONE)
        for options in ({"compile_failure": True}, {"version": "Spin Version 6.4.0"},
                        {"version": "not recognizable as a SPIN version"}):
            with self.subTest(options=options):
                spin, cc, run = self.fake_tools(**options)
                with patch("uhls.backend.hls.verify.spin._run", side_effect=run):
                    result = verify_spin(_DONE, output_dir=self.root, spin=spin, cc=cc)
                self.assertEqual(result.status, "error", result.reason)
                self.report(result, _DONE)

    def test_invalid_configuration_is_rejected_before_starting_tools(self):
        for options in ({"timeout": 0}, {"timeout": float("nan")}, {"max_depth": 0},
                        {"memory_mb": 0}, {"claim": "completion;other"}):
            with self.subTest(options=options), patch("uhls.backend.hls.verify.spin._run") as run:
                with self.assertRaises(ValueError):
                    verify_spin(_DONE, output_dir=self.root, **options)
                run.assert_not_called()

    def vector_tools(self, outputs):
        spin, cc, base = self.fake_tools()
        attempts = iter(outputs)

        def run(command, directory, timeout):
            if Path(command[0]).name != "pan":
                return base(command, directory, timeout)
            output = next(attempts)
            if isinstance(output, Exception):
                raise output
            if "VECTORSZ" in output:
                (directory / "model.pml.trail").write_text("aborted configuration trail\n")
            return subprocess.CompletedProcess(command, 0, output, "")
        return spin, cc, run

    def test_exact_vector_failure_recompiles_with_same_limits_and_archives_aborted_trail(self):
        diagnostic = "pan: error, VECTORSZ too small, recompile pan.c with -DVECTORSZ=N with N>1332\n"
        spin, cc, run = self.vector_tools([diagnostic, _SUMMARY])
        with patch("uhls.backend.hls.verify.spin._run", side_effect=run):
            result = verify_spin(_DONE, output_dir=self.root, spin=spin, cc=cc,
                                 max_depth=12345, memory_mb=73, timeout=7)
        self.assertEqual(result.status, "proved", result.reason)
        report = self.report(result, _DONE)
        self.assertEqual(report["trails"], [])
        self.assertEqual([attempt["vector_bytes"] for attempt in report["attempts"]], [1024, 2048])
        self.assertEqual(report["attempts"][0]["status"], "vector_too_small")
        self.assertEqual(report["attempts"][1]["status"], "proved")
        archive, = report["attempts"][0]["archived_trails"]
        self.assertEqual((result.directory / archive).read_text(), "aborted configuration trail\n")
        self.assertEqual((result.directory / "verify.stdout").read_text(), _SUMMARY)
        self.assertEqual((result.directory / "verify-attempt-1.stdout").read_text(), diagnostic)
        for entry in report["commands"]:
            if entry["stage"] == "compile":
                self.assertIn("-DMEMLIM=73", entry["argv"])
                self.assertIn("-DNOREDUCE", entry["argv"])
            if entry["stage"] == "verify":
                self.assertIn("-m12345", entry["argv"])
                self.assertIn("-b", entry["argv"])
        self.assertEqual(report["limits"]["timeout_seconds_per_command"], 7)

    def test_vector_retries_are_bounded_and_do_not_handle_other_failures(self):
        exact = "pan: error, VECTORSZ too small, recompile pan.c with -DVECTORSZ=N with N>{}\n"
        cases = {
            "attempt limit": ([exact.format(1332), exact.format(2500), exact.format(5000)], 3),
            "capacity limit": ([exact.format(1048576)], 1),
            "nonexact diagnostic": (["pan: VECTORSZ is too small\n"], 1),
            "additional memory failure": ([exact.format(1332) + "out of memory\n"], 1),
        }
        for label, (outputs, expected_attempts) in cases.items():
            with self.subTest(case=label):
                spin, cc, run = self.vector_tools(outputs)
                with patch("uhls.backend.hls.verify.spin._run", side_effect=run):
                    result = verify_spin(_DONE, output_dir=self.root, spin=spin, cc=cc)
                self.assertEqual(result.status, "unknown", result.reason)
                report = self.report(result, _DONE)
                self.assertEqual(len(report["attempts"]), expected_attempts)
                self.assertNotIn("replay", {entry["stage"] for entry in report["commands"]})

    def test_timeout_after_vector_resize_is_still_unknown_and_preserves_each_log(self):
        diagnostic = "pan: error, VECTORSZ too small, recompile pan.c with -DVECTORSZ=N with N>1332\n"
        error = subprocess.TimeoutExpired(["pan"], 0.1, output="partial second search\n", stderr="stopped\n")
        spin, cc, run = self.vector_tools([diagnostic, error])
        with patch("uhls.backend.hls.verify.spin._run", side_effect=run):
            result = verify_spin(_DONE, output_dir=self.root, spin=spin, cc=cc, timeout=0.1)
        self.assertEqual(result.status, "unknown", result.reason)
        report = self.report(result, _DONE)
        self.assertEqual(report["trails"], [])
        self.assertEqual(report["attempts"][-1]["status"], "unknown")
        self.assertTrue(report["commands"][-1]["timed_out"])
        self.assertEqual((result.directory / "verify-attempt-1.stdout").read_text(), diagnostic)
        self.assertEqual((result.directory / "verify-attempt-2.stdout").read_text(), "partial second search\n")


@unittest.skipUnless(_SPIN and _CC, "SPIN and a C compiler are required; set UHLS_SPIN/UHLS_CC")
class SpinIntegrationTests(_Artifacts):
    def verify(self, model, *, claim=None, **options):
        result = verify_spin(model, output_dir=self.root, claim=claim, spin=_SPIN, cc=_CC, **options)
        report = self.report(result, model, claim)
        return result, report

    @staticmethod
    def fixture(name, *, depth=1, count=3):
        return (f"#define FIFO_DEPTH {depth}\n#define TOKEN_COUNT {count}\n" +
                (_FIXTURES / f"{name}.pml").read_text())

    def test_relay_and_multi_input_join_safety_and_completion_at_two_depths(self):
        for name in ("relay", "join"):
            for depth in (1, 2):
                for claim in (None, "completion"):
                    with self.subTest(fixture=name, depth=depth, claim=claim):
                        result, _ = self.verify(self.fixture(name, depth=depth), claim=claim)
                        self.assertEqual(result.status, "proved", result.reason)
                        self.assertEqual(result.errors, 0)
        result, _ = self.verify(self.fixture("join", count=0), claim="completion")
        self.assertEqual(result.status, "proved", result.reason)

    def test_balanced_ordering_deadlock_has_a_replayed_trail_and_depth_repair(self):
        model = self.fixture("ordering_deadlock", depth=1, count=2)
        safety, _ = self.verify(model)
        self.assertEqual(safety.status, "proved", safety.reason)
        deadlock, report = self.verify(model, claim="completion")
        self.assertEqual(deadlock.status, "counterexample", deadlock.reason)
        self.assertGreater(deadlock.errors, 0)
        self.assertTrue(report["trails"])
        self.assertTrue(all((deadlock.directory / trail).is_file() for trail in report["trails"]))
        self.assertIn("replay", {command["stage"] for command in report["commands"]})
        replay = (deadlock.directory / "replay.stdout").read_text()
        self.assertIn("trail ends after", replay)
        self.assertIn("START OF CYCLE", replay)
        repaired, _ = self.verify(self.fixture("ordering_deadlock", depth=2, count=2), claim="completion")
        self.assertEqual(repaired.status, "proved", repaired.reason)

    def test_real_depth_truncation_and_malformed_input_are_not_proofs(self):
        model = "byte q = 0; init { do :: q < 100 -> q++; assert(q <= 100) :: else -> break od }\n"
        limited, report = self.verify(model, max_depth=3)
        self.assertEqual(limited.status, "unknown", limited.reason)
        self.assertEqual(report["limits"]["max_depth"], 3)
        malformed, _ = self.verify("init { this is not valid Promela; }\n")
        self.assertEqual(malformed.status, "error", malformed.reason)

    def test_safety_violations_require_replayable_assertion_or_end_state_witnesses(self):
        for model, violation in (("init { assert(false) }\n", "assertion violated"),
                                 ("init { false }\n", "invalid end state")):
            with self.subTest(violation=violation):
                result, report = self.verify(model)
                self.assertEqual(result.status, "counterexample", result.reason)
                self.assertIn(violation, result.reason)
                self.assertTrue(report["trails"])
                self.assertIn("trail ends after", (result.directory / "replay.stdout").read_text())

    def test_named_claim_selection_cannot_silently_check_a_different_property(self):
        named, _ = self.verify(_DONE.replace("completion", "no_error"), claim="no_error")
        self.assertEqual(named.status, "proved", named.reason)
        missing, _ = self.verify(_DONE, claim="not_completion")
        self.assertEqual(missing.status, "error", missing.reason)
        model = _DONE + "ltl never_done { [] !done }\n"
        good, _ = self.verify(model, claim="completion")
        self.assertEqual(good.status, "proved", good.reason)
        bad, report = self.verify(model, claim="never_done")
        self.assertEqual(bad.status, "counterexample", bad.reason)
        self.assertEqual(report["claim"], "never_done")
        self.assertIn("(never_done)", (bad.directory / "verify.stdout").read_text())

    def test_real_large_state_vector_recompiles_then_checks_safety_and_selected_claim(self):
        model = "byte payload[1300]; bool done=false; init { payload[1299]=1; assert(payload[1299]==1); done=true; }\nltl completion { <> done }\n"
        for claim in (None, "completion"):
            with self.subTest(claim=claim):
                result, report = self.verify(model, claim=claim)
                self.assertEqual(result.status, "proved", result.reason)
                self.assertEqual(len(report["attempts"]), 2)
                self.assertEqual(report["attempts"][0]["status"], "vector_too_small")
                self.assertGreater(report["attempts"][1]["vector_bytes"], 1300)
                self.assertEqual(report["trails"], [])
                self.assertTrue(report["attempts"][0]["archived_trails"])

    def test_real_violation_after_vector_resize_replays_only_the_new_trail(self):
        model = "byte payload[1300]; init { payload[1299]=1; assert(payload[1299]==0); }\n"
        result, report = self.verify(model)
        self.assertEqual(result.status, "counterexample", result.reason)
        self.assertEqual(len(report["attempts"]), 2)
        self.assertEqual(report["attempts"][-1]["status"], "counterexample")
        self.assertEqual(report["trails"], ["model.pml.trail"])
        self.assertTrue(report["attempts"][0]["archived_trails"])
        replay = (result.directory / "replay.stdout").read_text()
        self.assertIn("assertion violated", replay)
        self.assertNotIn("VECTORSZ", replay)


if __name__ == "__main__":
    unittest.main()
