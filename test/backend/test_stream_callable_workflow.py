"""Checked publication remains bound to the imported stream HDL being proved."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.verify import SpinResult, verify_hierarchy
from test.regression.stream_library.run import prepare_pair
from test.regression.stream_memory_loops.cases import cases


_WORKFLOW = "uhls.backend.hls.verify.workflow."


class StreamCallableWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="uhls-stream-package-workflow-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pair = prepare_pair(cases()["one"], self.root / "pair", package_polarity="active_lo")
        self.fsm, _, self.library = self.pair.imported
        self.asset = Path(self.library["callable_consume"]["hdl"]["sources"][0])
        self.original = self.asset.read_bytes()
        self.target = self.root / "checked.v"
        self.target.write_text("previous output\n")

    def verify(self, callback=None, *, publish=True):
        calls = []

        def adapter(model, *, output_dir, claim, **options):
            calls.append(claim)
            output_dir.mkdir(parents=True)
            if callback is not None:
                callback(claim)
            return SpinResult("proved", "mock exact search", output_dir, 0)

        with patch(_WORKFLOW + "verify_spin", side_effect=adapter):
            result = verify_hierarchy(self.fsm, component_library=self.library,
                                      output_dir=self.root / "proofs",
                                      rtl_output=self.target if publish else None)
        self.assertEqual(calls, [None, "completion"], result.reason)
        self.assertEqual(json.loads((result.directory / "report.json").read_text()), result.report)
        return result

    def test_receipt_records_imported_identity_and_publishes_opaque_hardware(self):
        result = self.verify()
        self.assertEqual(result.status, "proved", result.reason)
        self.assertTrue(result.report["rtl"]["published"])
        identity = result.report["imported_stream_models"]["proc_consume"]
        self.assertEqual(identity["reset"]["active"], "lo")
        self.assertEqual(identity["assets"][0]["path"], str(self.asset))
        self.assertNotIn("module uhls_fn_consume", self.target.read_text())
        self.assertIn("uhls_fn_consume", self.target.read_text())
        self.pair.check_package_unchanged()

    def test_asset_change_or_removal_during_checks_rejects_success(self):
        for publish in (False, True):
            for remove in (False, True):
                with self.subTest(publish=publish, remove=remove):
                    self.asset.write_bytes(self.original)

                    def mutate(claim):
                        if claim == "completion":
                            if remove:
                                self.asset.unlink()
                            else:
                                self.asset.write_bytes(self.original + b"\n// changed during proof\n")

                    result = self.verify(mutate, publish=publish)
                    self.assertEqual(result.status, "error", result.reason)
                    self.assertIn("imported stream HDL asset", result.reason)
                    self.assertFalse(result.report["rtl"]["published"])
                    self.assertEqual(self.target.read_text(), "previous output\n")

    def test_asset_change_during_rendering_prevents_publication(self):
        def mutate(*args, **kwargs):
            text = lower_uglir_to_rtl(*args, **kwargs)
            self.asset.write_bytes(self.original + b"\n// changed during rendering\n")
            return text

        with patch(_WORKFLOW + "lower_uglir_to_rtl", side_effect=mutate):
            result = self.verify()
        self.assertEqual(result.status, "error", result.reason)
        self.assertIn("changed during verification", result.reason)
        self.assertFalse(result.report["rtl"]["published"])
        self.assertEqual(self.target.read_text(), "previous output\n")

    def test_selected_caller_primitive_is_also_bound_to_the_proof(self):
        hdl = self.library["GEN_ALU"]["hdl"]
        source = self.root / "parent_alu.v"
        source.write_text(Path(hdl["source"]).read_text().replace("GEN_ALU", "PARENT_ALU"))
        hdl.update(module="PARENT_ALU", source=str(source))

        def mutate(claim):
            if claim == "completion":
                source.write_text(source.read_text() + "\n// caller HDL changed\n")

        result = self.verify(mutate)
        self.assertEqual(result.status, "error", result.reason)
        identity = result.report["imported_stream_models"]["proc_consume"]
        self.assertIn(str(source), [asset["path"] for asset in identity["linked_assets"]])
        self.assertNotIn(str(source), [asset["path"] for asset in identity["assets"]])
        self.assertIn("changed during verification", result.reason)
        self.assertFalse(result.report["rtl"]["published"])
        self.assertEqual(self.target.read_text(), "previous output\n")

    def test_rtl_destination_cannot_replace_the_imported_asset_or_its_symlink(self):
        alias = self.root / "package-alias.v"
        alias.symlink_to(self.asset)
        for target in (self.asset, alias):
            with self.subTest(target=target):
                self.target = target
                result = self.verify()
                self.assertEqual(result.status, "error", result.reason)
                self.assertIn("cannot replace an imported stream HDL asset", result.reason)
                self.assertFalse(result.report["rtl"]["published"])
                self.assertTrue(alias.is_symlink())
                self.pair.check_package_unchanged()


if __name__ == "__main__":
    unittest.main()
