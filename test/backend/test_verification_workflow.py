"""Checked publication uses fresh model proofs and never consumes old receipts."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.uhir import format_uhir
from uhls.backend.hls.uglir import format_uglir
from uhls.backend.hls.verify import SpinResult, verify_hierarchy
from uhls.backend.hls.verify.hierarchy import export_hierarchical_stream_model

from test.backend.test_local_streams import _compile, _FORK


_WORKFLOW = "uhls.backend.hls.verify.workflow."


class VerificationWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fsm, _, cls.library = _compile(_FORK)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="uhls-proof-workflow-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "checked.v"
        self.output.write_text("previous RTL must survive a failed attempt\n")
        self.previous = self.output.read_bytes()

    def verify(self, design=None, library=None, **options):
        return verify_hierarchy(self.fsm if design is None else design,
                                component_library=self.library if library is None else library,
                                output_dir=self.root / "proofs", **options)

    def adapter(self, statuses=("proved", "proved"), callback=None):
        calls = []

        def verify(model, *, output_dir, claim, **options):
            calls.append((claim, options))
            if callback is not None:
                callback(claim)
            status = statuses[int(claim is not None)]
            output_dir.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix="spin-", dir=output_dir))
            (directory / "model.pml").write_text(model)
            errors = 0 if status == "proved" else 1 if status == "counterexample" else None
            (directory / "report.json").write_text(json.dumps({"status": status, "errors": errors}))
            return SpinResult(status, f"test {status} result", directory, errors)

        return verify, calls

    def report(self, result):
        self.assertTrue(result.directory.name.startswith("run-"))
        self.assertEqual(result.directory.parent, self.root / "proofs")
        self.assertEqual(json.loads((result.directory / "report.json").read_text()), result.report)
        self.assertEqual(result.status, result.report["status"])
        for name, filename in (("fsm", "input.fsm.uhir"), ("component_library", "component_library.json"),
                               ("model", "model.pml"), ("uglir", "design.uglir")):
            if name + "_sha256" in result.report["hashes"]:
                self.assertEqual(result.report["hashes"][name + "_sha256"],
                                 sha256((result.directory / filename).read_bytes()).hexdigest())
        return result.report

    def test_proved_workflow_retains_identity_and_publishes_the_checked_graph(self):
        adapter, calls = self.adapter()
        original_replace = os.replace
        publications = []

        def publish(source, destination):
            receipt = next((self.root / "proofs").glob("run-*/report.json"))
            self.assertFalse(json.loads(receipt.read_text())["rtl"]["published"])
            publications.append(Path(destination))
            if Path(destination) == self.output:
                self.assertEqual(Path(source).parent, self.output.parent)
                self.assertEqual(self.output.read_bytes(), self.previous)
            else:
                self.assertEqual(Path(destination), receipt)
                self.assertEqual(Path(source).parent, receipt.parent)
                final = json.loads(Path(source).read_text())
                self.assertTrue(final["rtl"]["published"])
                self.assertEqual(final["rtl"]["sha256"], sha256(self.output.read_bytes()).hexdigest())
            return original_replace(source, destination)

        with patch(_WORKFLOW + "verify_spin", side_effect=adapter), patch(_WORKFLOW + "os.replace", side_effect=publish), \
                patch(_WORKFLOW + "lower_uglir_to_rtl", wraps=lower_uglir_to_rtl) as renderer:
            result = self.verify(rtl_output=self.output, timeout=7, max_depth=1234, memory_mb=64)
        self.assertEqual(result.status, "proved", result.reason)
        self.assertEqual(publications, [self.output, result.directory / "report.json"])
        report = self.report(result)
        self.assertEqual([claim for claim, _ in calls], [None, "completion"])
        self.assertEqual([options["timeout"] for _, options in calls], [7, 7])
        self.assertEqual([options["max_depth"] for _, options in calls], [1234, 1234])
        self.assertEqual([options["memory_mb"] for _, options in calls], [64, 64])
        self.assertEqual((result.directory / "input.fsm.uhir").read_text(), format_uhir(self.fsm))
        self.assertEqual(json.loads((result.directory / "component_library.json").read_text()), {"components": self.library})
        metadata = json.loads((result.directory / "model.json").read_text())
        self.assertEqual(metadata["environment"]["mode"], "fair")
        self.assertTrue(metadata["assumptions"])
        self.assertTrue(metadata["trace"])
        checked = renderer.call_args.args[0]
        self.assertEqual(format_uglir(checked), (result.directory / "design.uglir").read_text())
        self.assertEqual(self.output.read_text(), lower_uglir_to_rtl(checked, "verilog"))
        self.assertEqual(report["rtl"]["sha256"], sha256(self.output.read_bytes()).hexdigest())
        self.assertIn("does not hash external HDL", report["scope"])

    def test_every_nonproof_checks_both_properties_and_preserves_existing_output(self):
        cases = (("counterexample", "proved", "counterexample"),
                 ("error", "counterexample", "counterexample"),
                 ("unknown", "proved", "unknown"), ("error", "unknown", "error"),
                 ("proved", "error", "error"))
        for safety, completion, expected in cases:
            adapter, calls = self.adapter((safety, completion))
            with self.subTest(safety=safety, completion=completion), patch(_WORKFLOW + "verify_spin", side_effect=adapter):
                result = self.verify(rtl_output=self.output)
                self.assertEqual(result.status, expected)
                report = self.report(result)
                self.assertEqual([claim for claim, _ in calls], [None, "completion"])
                self.assertEqual(report["checks"]["safety"]["status"], safety)
                self.assertEqual(report["checks"]["completion"]["status"], completion)
                self.assertFalse(report["rtl"]["published"])
                self.assertEqual(self.output.read_bytes(), self.previous)

    def test_missing_tool_is_an_error_for_both_properties(self):
        result = self.verify(spin=str(self.root / "missing-spin"), rtl_output=self.output)
        self.assertEqual(result.status, "error", result.reason)
        report = self.report(result)
        for check in report["checks"].values():
            self.assertEqual(check["status"], "error")
            self.assertIn("executable unavailable", check["reason"])
            self.assertTrue((Path(check["directory"]) / "report.json").is_file())
        self.assertEqual(self.output.read_bytes(), self.previous)

    def test_unsupported_saved_controller_retains_inputs_without_running_tools(self):
        changed = deepcopy(self.fsm)
        emit = next(e for controller in changed.controllers for e in controller.emits
                    if "stream_node" in e.attributes)
        emit.attributes["when"] = "true"
        with patch(_WORKFLOW + "verify_spin") as adapter:
            result = self.verify(changed, rtl_output=self.output)
        self.assertEqual(result.status, "unsupported", result.reason)
        self.assertIn("stale modular controller", result.reason)
        self.report(result)
        self.assertTrue((result.directory / "input.fsm.uhir").is_file())
        self.assertEqual(result.report["checks"], {"safety": None, "completion": None})
        adapter.assert_not_called()
        self.assertEqual(self.output.read_bytes(), self.previous)

    def test_model_artifact_identity_mismatch_never_publishes(self):
        for field in ("fsm_sha256", "model_sha256", "uglir_sha256"):
            def damaged(*args, **kwargs):
                model = export_hierarchical_stream_model(*args, **kwargs)
                model.metadata[field] = "0" * 64
                return model

            adapter, calls = self.adapter()
            with self.subTest(field=field), patch(_WORKFLOW + "export_hierarchical_stream_model", side_effect=damaged), \
                    patch(_WORKFLOW + "verify_spin", side_effect=adapter):
                result = self.verify(rtl_output=self.output)
                self.assertEqual(result.status, "error", result.reason)
                self.assertIn(field, result.reason)
                self.assertEqual(len(calls), 2)
                self.assertFalse(self.report(result)["rtl"]["published"])
                self.assertEqual(self.output.read_bytes(), self.previous)

    def test_fresh_runs_recheck_source_and_library_and_ignore_old_success(self):
        adapter, calls = self.adapter()
        with patch(_WORKFLOW + "verify_spin", side_effect=adapter):
            first = self.verify()
            changed = deepcopy(self.fsm)
            source = next(n for n in changed.get_region("proc_top").nodes if n.attributes.get("role") == "source")
            source.attributes["local_streams"] = '{"q":{"depth":1,"element_type":"u8"}}'
            second = self.verify(changed)
            library = deepcopy(self.library)
            library["GEN_ALU"]["ppa_estimate"]["area_um2"] += 1
            third = self.verify(changed, library)
        self.assertEqual(len(calls), 6)
        self.assertEqual(len({result.directory for result in (first, second, third)}), 3)
        for result in (first, second, third):
            self.assertEqual(result.status, "proved", result.reason)
            self.assertFalse(self.report(result)["rtl"]["published"])
        self.assertNotEqual(first.report["hashes"]["fsm_sha256"], second.report["hashes"]["fsm_sha256"])
        self.assertNotEqual(first.report["hashes"]["uglir_sha256"], second.report["hashes"]["uglir_sha256"])
        self.assertNotEqual(second.report["hashes"]["component_library_sha256"], third.report["hashes"]["component_library_sha256"])
        failing, _ = self.adapter(("unknown", "proved"))
        with patch(_WORKFLOW + "verify_spin", side_effect=failing):
            rerun = self.verify(rtl_output=self.output)
        self.assertEqual(rerun.status, "unknown")
        self.assertEqual(self.output.read_bytes(), self.previous)

    def test_external_input_mutation_cannot_change_snapshotted_proof_or_rtl(self):
        design, library = deepcopy(self.fsm), deepcopy(self.library)
        before, library_before = format_uhir(design), deepcopy(library)

        def mutate(claim):
            design.name = "changed_while_checking"
            library.clear()

        adapter, _ = self.adapter(callback=mutate)
        with patch(_WORKFLOW + "verify_spin", side_effect=adapter):
            result = self.verify(design, library, rtl_output=self.output)
        self.assertEqual(result.status, "proved", result.reason)
        self.assertEqual((result.directory / "input.fsm.uhir").read_text(), before)
        self.assertEqual(json.loads((result.directory / "component_library.json").read_text()), {"components": library_before})
        self.assertNotIn("changed_while_checking", self.output.read_text())

    def test_render_and_publication_errors_leave_old_rtl_and_failed_receipt(self):
        for failure in ("render", "replace"):
            adapter, calls = self.adapter()
            tool = "lower_uglir_to_rtl" if failure == "render" else "os.replace"
            with self.subTest(failure=failure), patch(_WORKFLOW + "verify_spin", side_effect=adapter), \
                    patch(_WORKFLOW + tool, side_effect=OSError("injected publication failure")):
                result = self.verify(rtl_output=self.output)
            self.assertEqual(result.status, "error", result.reason)
            self.assertEqual(len(calls), 2)
            self.assertFalse(self.report(result)["rtl"]["published"])
            self.assertEqual(self.output.read_bytes(), self.previous)
            self.assertEqual(list(self.root.glob(".checked.v.verify-*")), [])

    def test_final_report_failure_restores_regular_symlink_and_absent_outputs(self):
        referent = self.root / "old-referent.v"
        referent.write_bytes(self.previous)
        original_replace = os.replace
        for kind in ("regular", "symlink", "absent"):
            self.output.unlink(missing_ok=True)
            if kind == "regular":
                self.output.write_bytes(self.previous)
            elif kind == "symlink":
                self.output.symlink_to(referent.name)
            adapter, _ = self.adapter()
            replacement_count = 0

            def publish(source, destination):
                nonlocal replacement_count
                if Path(destination).name == "report.json":
                    replacement_count += 1
                    self.assertNotEqual(self.output.read_bytes(), self.previous)
                    self.assertFalse(json.loads(Path(destination).read_text())["rtl"]["published"])
                    raise OSError("final receipt replacement failed")
                return original_replace(source, destination)

            with self.subTest(kind=kind), patch(_WORKFLOW + "verify_spin", side_effect=adapter), \
                    patch(_WORKFLOW + "os.replace", side_effect=publish):
                result = self.verify(rtl_output=self.output)
                self.assertEqual(result.status, "error", result.reason)
                self.assertIn("final receipt replacement failed", result.reason)
                report = self.report(result)
                self.assertFalse(report["rtl"]["published"])
                self.assertEqual(report["rtl"]["rollback"], {"status": "restored"})
                self.assertEqual(replacement_count, 1)
                if kind == "absent":
                    self.assertFalse(self.output.exists())
                else:
                    self.assertEqual(self.output.read_bytes(), self.previous)
                    self.assertEqual(self.output.is_symlink(), kind == "symlink")
                if kind == "symlink":
                    self.assertEqual(os.readlink(self.output), referent.name)
                self.assertEqual(referent.read_bytes(), self.previous)
                self.assertEqual(list(self.root.glob(".checked.v.verify-*")), [])
                self.assertEqual(list(result.directory.glob(".report.json.verify-*")), [])

    def test_failed_rollback_retains_backup_and_reports_changed_output(self):
        adapter, _ = self.adapter()
        original_replace = os.replace

        def publish(source, destination):
            if Path(destination).name == "report.json":
                raise OSError("final receipt replacement failed")
            if "verify-backup-" in Path(source).name:
                raise OSError("cannot restore original output")
            return original_replace(source, destination)

        with patch(_WORKFLOW + "verify_spin", side_effect=adapter), \
                patch(_WORKFLOW + "os.replace", side_effect=publish):
            result = self.verify(rtl_output=self.output)
        self.assertEqual(result.status, "error", result.reason)
        self.assertIn("rollback failed", result.reason)
        self.assertIn("RTL output may have changed", result.reason)
        rollback = self.report(result)["rtl"]["rollback"]
        self.assertEqual(rollback["status"], "failed")
        self.assertEqual(Path(rollback["backup"]).read_bytes(), self.previous)
        self.assertNotEqual(self.output.read_bytes(), self.previous)

    def test_publication_replaces_symlink_and_refuses_prior_evidence(self):
        referent = self.root / "previous-referent.v"
        referent.write_bytes(self.previous)
        self.output.unlink()
        self.output.symlink_to(referent)
        adapter, _ = self.adapter()
        with patch(_WORKFLOW + "verify_spin", side_effect=adapter):
            successful = self.verify(rtl_output=self.output)
        self.assertEqual(successful.status, "proved", successful.reason)
        self.assertFalse(self.output.is_symlink())
        self.assertEqual(referent.read_bytes(), self.previous)
        receipt = successful.directory / "report.json"
        before = receipt.read_bytes()
        for target in (receipt, self.root / "receipt-link"):
            if target != receipt:
                target.symlink_to(receipt)
            with self.subTest(target=target), patch(_WORKFLOW + "verify_spin") as checker:
                failed = self.verify(rtl_output=target)
                self.assertEqual(failed.status, "error")
                self.assertIn("verification run directory", failed.reason)
                checker.assert_not_called()
                self.assertEqual(receipt.read_bytes(), before)

    def test_invalid_limits_do_not_create_partial_evidence(self):
        for options in ({"timeout": float("nan")}, {"timeout": float("inf")}, {"timeout": 0},
                        {"max_depth": 0}, {"max_depth": True}, {"memory_mb": 1.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.verify(**options)
        self.assertFalse((self.root / "proofs").exists())

    def test_reset_polarity_preserves_the_model_and_changes_emitted_rtl_identity(self):
        results = []
        for reset in ("sync+active_hi", "sync+active_lo"):
            adapter, _ = self.adapter()
            with self.subTest(reset=reset), patch(_WORKFLOW + "verify_spin", side_effect=adapter):
                result = self.verify(rtl_output=self.output, reset=reset)
                self.assertEqual(result.status, "proved", result.reason)
                report = self.report(result)
                self.assertEqual(report["rtl"]["reset"], reset)
                self.assertTrue(report["rtl"]["published"])
                self.assertEqual(report["rtl"]["sha256"], sha256(self.output.read_bytes()).hexdigest())
                results.append(report)
        self.assertEqual(results[0]["hashes"], results[1]["hashes"])
        self.assertNotEqual(results[0]["rtl"]["sha256"], results[1]["rtl"]["sha256"])

    def test_unvalidated_reset_profiles_cannot_publish_checked_rtl(self):
        for reset in ("async+active_hi", "async+active_lo", "invalid"):
            with self.subTest(reset=reset), patch(_WORKFLOW + "verify_spin") as checker:
                result = self.verify(rtl_output=self.output, reset=reset)
                self.assertEqual(result.status, "error", result.reason)
                self.assertIn("requires synchronous reset", result.reason)
                self.assertTrue((result.directory / "input.fsm.uhir").is_file())
                self.assertFalse(self.report(result)["rtl"]["published"])
                self.assertEqual(self.output.read_bytes(), self.previous)
                checker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
