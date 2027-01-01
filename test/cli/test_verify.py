"""Saved-FSM verification, evidence identity and checked RTL publication."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from uhls.backend.hls.uhir import format_uhir
from uhls.backend.hls.verify import SpinResult
from uhls.cli import main

from test.regression.local_streams.verify import ROOT, cases, synthesize
from test.regression.test_stream_call_ordering import CASES


SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")
SENTINEL = b"// existing reviewed RTL must survive an unsuccessful check\n"


class _VerifyFixture(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "verify_cli_test_build"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="case-", dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.proofs = self.root / "proofs"
        self.library = self.root / "resources.json"
        generic = ROOT / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json"
        self.library.write_text(generic.read_text().replace("${UHLS_ROOT}", str(ROOT)))

    def prepare(self, name, source, *, recorded=False):
        destination = self.root / name
        destination.mkdir(exist_ok=True)
        source_path = destination / "source.uir"
        source_path.write_text(source)
        fsm, design, _ = synthesize(source_path, destination)
        # Exercise artifact-relative provenance, not the current directory.
        fsm.component_libraries = ["../resources.json"] if recorded else []
        path = destination / "fsm.uhir"
        path.write_text(format_uhir(fsm))
        return path, design

    def command(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def verify(self, path, *options, explicit=True):
        before = set(self.proofs.glob("run-*/report.json"))
        arguments = ["verify", str(path), "-o", str(self.proofs)]
        if explicit:
            arguments += ["-res", str(self.library)]
        code, stdout, stderr = self.command([*arguments, *options])
        reports = set(self.proofs.glob("run-*/report.json")) - before
        self.assertEqual(len(reports), 1, (code, stdout, stderr))
        report_path = reports.pop()
        report = json.loads(report_path.read_text())
        self.assertEqual(Path(report["directory"]), report_path.parent)
        self.assertIn(str(report_path.parent), stdout)
        self.assertEqual(report["environment"], "fair")
        return code, report, report_path.parent

    def assert_model_evidence(self, report, directory):
        for key in ("fsm_sha256", "component_library_sha256", "model_sha256", "uglir_sha256"):
            self.assertRegex(report["hashes"][key], r"^[0-9a-f]{64}$")
        for name in ("input.fsm.uhir", "component_library.json", "model.pml", "model.json", "design.uglir"):
            self.assertTrue((directory / name).is_file(), name)
        metadata = json.loads((directory / "model.json").read_text())
        self.assertEqual(metadata["profile"], "local_fifo_hierarchy_v1")


class VerifyCLIGuardTests(_VerifyFixture):
    def test_incomplete_completion_check_preserves_rtl_and_forwards_limits_and_tool_defaults(self):
        path, _ = self.prepare("prefill", CASES[1].source)
        rtl = self.root / "checked.v"
        rtl.write_bytes(SENTINEL)

        def fake_check(_model, *, output_dir, claim=None, **_options):
            directory = Path(output_dir) / ("fake-safety" if claim is None else "fake-completion")
            directory.mkdir(parents=True)
            return SpinResult("proved" if claim is None else "unknown",
                              "completed safety" if claim is None else "model checking timed out",
                              directory, 0 if claim is None else None)

        with patch.dict(os.environ, {"UHLS_SPIN": "selected-spin", "UHLS_CC": "selected-cc"}), patch(
            "uhls.backend.hls.verify.workflow.verify_spin", side_effect=fake_check,
        ) as checker:
            code, report, directory = self.verify(
                path, "--rtl", str(rtl), "--timeout", "0.125", "--max-depth", "321", "--memory-mb", "64",
            )
        self.assertEqual(code, 3)
        self.assertEqual(report["status"], "unknown")
        self.assertEqual(report["checks"]["safety"]["status"], "proved")
        self.assertEqual(report["checks"]["completion"]["status"], "unknown")
        self.assertFalse(report["rtl"]["published"])
        self.assertEqual(rtl.read_bytes(), SENTINEL)
        self.assertEqual(checker.call_count, 2)
        for call in checker.call_args_list:
            self.assertEqual(call.kwargs["spin"], "selected-spin")
            self.assertEqual(call.kwargs["cc"], "selected-cc")
            self.assertEqual(call.kwargs["timeout"], 0.125)
            self.assertEqual(call.kwargs["max_depth"], 321)
            self.assertEqual(call.kwargs["memory_mb"], 64)
        self.assert_model_evidence(report, directory)

    def test_missing_tool_and_changed_inputs_always_create_fresh_evidence(self):
        path, _ = self.prepare("prefill", CASES[1].source)
        rtl = self.root / "checked.v"
        rtl.write_bytes(SENTINEL)
        options = ("--spin", str(self.root / "missing-spin"), "--rtl", str(rtl))
        code, first, first_directory = self.verify(path, *options)
        self.assertEqual(code, 1)
        self.assertEqual(first["status"], "error")
        self.assertIn("unavailable", first["checks"]["safety"]["reason"])
        code, repeated, repeated_directory = self.verify(path, *options)
        self.assertEqual(code, 1)
        self.assertNotEqual(first_directory, repeated_directory)
        self.assertEqual(first["hashes"], repeated["hashes"])

        path, _ = self.prepare("prefill", CASES[1].source.replace("8:u8", "9:u8"))
        code, changed_source, source_directory = self.verify(path, *options)
        self.assertEqual(code, 1)
        self.assertNotEqual(repeated["hashes"]["fsm_sha256"], changed_source["hashes"]["fsm_sha256"])
        payload = json.loads(self.library.read_text())
        component = next(value for value in payload["components"].values() if "hdl" in value)
        component["hdl"].setdefault("defines", []).append("UHLS_VERIFY_TEST_REVISION=1")
        self.library.write_text(json.dumps(payload))
        code, changed_library, library_directory = self.verify(path, *options)
        self.assertEqual(code, 1)
        self.assertNotEqual(changed_source["hashes"]["component_library_sha256"],
                            changed_library["hashes"]["component_library_sha256"])
        self.assertEqual(len({first_directory, repeated_directory, source_directory, library_directory}), 4)
        self.assertEqual(rtl.read_bytes(), SENTINEL)
        self.assert_model_evidence(changed_library, library_directory)

    def test_retained_input_and_library_replay_through_cli_with_identical_hashes(self):
        path, _ = self.prepare("prefill", CASES[1].source)
        payload = json.loads(self.library.read_text())
        name, component = next((name, value) for name, value in payload["components"].items()
                               if value.get("hdl", {}).get("source"))
        original_source = Path(component["hdl"]["source"]).resolve()
        original_include = original_source.parent
        relative_source = os.path.relpath(original_source, self.library.parent)
        component["hdl"].update(source=relative_source, sources=[relative_source],
                                include_dirs=[os.path.relpath(original_include, self.library.parent)])
        self.library.write_text(json.dumps(payload))

        def fake_check(_model, *, output_dir, claim=None, **_options):
            directory = Path(output_dir) / "fake-completed-check"
            directory.mkdir(parents=True)
            return SpinResult("proved", "completed fixture check", directory, 0)

        with patch("uhls.backend.hls.verify.workflow.verify_spin", side_effect=fake_check) as checker:
            code, original, original_directory = self.verify(path)
            self.assertEqual(code, 0)
            retained_library = original_directory / "component_library.json"
            retained = json.loads(retained_library.read_text())
            retained_hdl = retained["components"][name]["hdl"]
            self.assertEqual(retained_hdl["source"], str(original_source))
            self.assertEqual(retained_hdl["sources"], [str(original_source)])
            self.assertEqual(retained_hdl["include_dirs"], [str(original_include)])
            with patch.object(self, "library", retained_library):
                code, replayed, replay_directory = self.verify(original_directory / "input.fsm.uhir")
        self.assertEqual(code, 0)
        self.assertEqual(checker.call_count, 4)
        self.assertNotEqual(original_directory, replay_directory)
        self.assertEqual(original["hashes"], replayed["hashes"])
        self.assert_model_evidence(replayed, replay_directory)

    def test_unsupported_profile_preserves_rtl_and_normal_scalar_rtl_still_works(self):
        path, design = self.prepare("scalar", """func scalar(value:u8) -> u8
block entry:
    ret value
""")
        rtl = self.root / "checked.v"
        rtl.write_bytes(SENTINEL)
        with patch("uhls.backend.hls.verify.workflow.verify_spin") as checker:
            code, report, _ = self.verify(path, "--rtl", str(rtl))
        self.assertEqual(code, 4)
        self.assertEqual(report["status"], "unsupported")
        self.assertFalse(report["rtl"]["published"])
        self.assertEqual(rtl.read_bytes(), SENTINEL)
        checker.assert_not_called()
        # Existing direct RTL generation has no implicit formal-verification gate.
        code, stdout, stderr = self.command([
            "rtl", str(path.parent / "design.uglir"), "--hdl", "verilog",
            "--reset", "async+active_lo", "-o", str(rtl),
        ])
        self.assertEqual(code, 0, (stdout, stderr))
        self.assertIn(f"module {design.name}", rtl.read_text())

    def test_rtl_cannot_overwrite_input_or_explicit_or_recorded_resource(self):
        for recorded in (False, True):
            path, _ = self.prepare("recorded" if recorded else "explicit", CASES[1].source, recorded=recorded)
            for target in (path, self.library):
                with self.subTest(recorded=recorded, target=target.name):
                    before = target.read_bytes()
                    arguments = ["verify", str(path), "-o", str(self.proofs), "--rtl", str(target)]
                    if not recorded:
                        arguments += ["--resources", str(self.library)]
                    with patch("uhls.backend.hls.verify.workflow.verify_hierarchy") as workflow:
                        code, stdout, stderr = self.command(arguments)
                    self.assertNotEqual(code, 0, (stdout, stderr))
                    self.assertEqual(target.read_bytes(), before)
                    workflow.assert_not_called()

    def test_bad_options_and_weaker_environment_never_publish_rtl(self):
        path, _ = self.prepare("prefill", CASES[1].source)
        rtl = self.root / "checked.v"
        rtl.write_bytes(SENTINEL)
        for option in (("--timeout", "0"), ("--timeout", "nan"), ("--max-depth", "0"),
                       ("--memory-mb", "0"), ("--hdl", "not-an-hdl"),
                       ("--reset", "async+active_lo"), ("--environment", "eager")):
            with self.subTest(option=option):
                code, stdout, stderr = self.command([
                    "verify", str(path), "-res", str(self.library), "-o", str(self.proofs),
                    "--rtl", str(rtl), *option,
                ])
                self.assertNotEqual(code, 0, (stdout, stderr))
                self.assertEqual(rtl.read_bytes(), SENTINEL)


@unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
class VerifyCLIRealSpinTests(_VerifyFixture):
    def test_prefill_and_fork_prove_with_explicit_and_recorded_resources(self):
        for case, recorded, reset in ((CASES[1], False, "sync+active_hi"), (CASES[2], True, "sync+active_lo")):
            with self.subTest(case=case.name, recorded=recorded, reset=reset):
                path, design = self.prepare(case.name, case.source, recorded=recorded)
                rtl = path.parent / "checked.v"
                rtl.write_bytes(SENTINEL)
                with patch.dict(os.environ, {"UHLS_SPIN": str(SPIN), "UHLS_CC": str(CC)}):
                    code, report, directory = self.verify(path, "--rtl", str(rtl), "--reset", reset,
                                                          explicit=not recorded)
                self.assertEqual(code, 0)
                self.assertEqual(report["status"], "proved")
                self.assertEqual([report["checks"][name]["status"] for name in ("safety", "completion")],
                                 ["proved", "proved"])
                self.assertTrue(report["rtl"]["published"])
                self.assertEqual(report["rtl"]["reset"], reset)
                self.assertEqual(report["rtl"]["sha256"], hashlib.sha256(rtl.read_bytes()).hexdigest())
                self.assertIn(f"module {design.name}", rtl.read_text())
                self.assert_model_evidence(report, directory)

    def test_real_call_deadlock_and_fifo_depth_repair_never_reuse_a_failed_proof(self):
        rtl = self.root / "checked.v"
        rtl.write_bytes(SENTINEL)
        tools = ("--spin", str(SPIN), "--cc", str(CC), "--rtl", str(rtl))
        path, _ = self.prepare("call_before_push", CASES[0].source)
        code, report, _ = self.verify(path, *tools)
        self.assertEqual(code, 2)
        self.assertEqual(report["checks"]["safety"]["status"], "proved")
        self.assertEqual(report["checks"]["completion"]["status"], "counterexample")
        replay = Path(report["checks"]["completion"]["directory"]) / "replay.stdout"
        self.assertIn("START OF CYCLE", replay.read_text())
        self.assertEqual(rtl.read_bytes(), SENTINEL)

        path, _ = self.prepare("depth", cases()["insufficient_depth2"].source)
        code, blocked, blocked_directory = self.verify(path, *tools)
        self.assertEqual(code, 2)
        self.assertFalse(blocked["rtl"]["published"])
        self.assertEqual(rtl.read_bytes(), SENTINEL)
        path, _ = self.prepare("depth", cases()["local_fifo"].source)
        code, repaired, repaired_directory = self.verify(path, *tools)
        self.assertEqual(code, 0)
        self.assertNotEqual(blocked_directory, repaired_directory)
        self.assertNotEqual(blocked["hashes"]["fsm_sha256"], repaired["hashes"]["fsm_sha256"])
        self.assertTrue(repaired["rtl"]["published"])
        self.assertNotEqual(rtl.read_bytes(), SENTINEL)


if __name__ == "__main__":
    unittest.main()
