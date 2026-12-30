"""Typed CLI synthesis and checked publication of a bodyless stream transform."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls.uhir import parse_uhir
from uhls.backend.hls.uglir import parse_uglir
from uhls.cli import main
from test.regression.stream_join.cases import cases


ROOT = Path(__file__).resolve().parents[2]
GENERIC = ROOT / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json"
SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")


class StreamJoinCLITests(unittest.TestCase):
    def setUp(self):
        build = ROOT / "stream_join_build"
        build.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="cli-", dir=build))

    def command(self, *arguments, expected=0):
        args = list(map(str, arguments))
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {"UHLS_ROOT": str(ROOT)}), redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(args)
        with (self.root / "commands.log").open("a") as log:
            log.write(json.dumps(args) + f"\nexit={code}\n{stdout.getvalue()}{stderr.getvalue()}\n")
        self.assertEqual(code, expected, f"{args}\n{stdout.getvalue()}{stderr.getvalue()}\n{self.root}")

    def compile(self, source, directory, top, package=None):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "input.uir"
        path.write_text(source)
        for stage in ("seq", "alloc", "sched", "bind", "fsm"):
            destination = directory / f"{stage}.uhir"
            options = {"seq": ["--top", top], "alloc": ["-exg", GENERIC],
                       "sched": ["--algo", "asap"], "fsm": ["--encoding", "binary"]}.get(stage, [])
            if stage == "seq" and package is not None:
                options += ["--resources", package, "--bind-call", "joiner=callable_joiner"]
            self.command(stage, path, *options, "-o", destination)
            if package is not None:
                artifact = parse_uhir(destination.read_text())
                region = artifact.get_region("proc_joiner")
                self.assertEqual([node.opcode for node in region.nodes], ["nop", "nop"])
                self.assertFalse(any(c.attributes.get("region") == "proc_joiner" for c in artifact.controllers))
                self.assertIn(package.resolve(), {(directory / lib).resolve() for lib in artifact.component_libraries})
            path = destination
        return path

    def package(self):
        _, child = cases()["four"].source.split("func joiner", 1)
        original = self.root / "original"
        fsm = self.compile("func joiner" + child, original / "child", "joiner")
        package = original / "package" / "joiner.uhlslib"
        package.parent.mkdir()
        self.command("lib", fsm, "--export-callable", "--reset", "sync+active_lo", "-o", package)
        component = json.loads(package.read_text())["components"]["callable_joiner"]
        self.assertEqual(component["callable"]["stream"]["profile"], "bounded_transform_v1")
        for port, direction in (("A", "input"), ("B", "input"), ("C", "output")):
            self.assertEqual(component["ports"][f"stream_{port}_valid"]["dir"], direction)
            self.assertEqual(component["ports"][f"stream_{port}_data"]["dir"], direction)
        moved = self.root / "relocated"
        shutil.copytree(package.parent, moved)
        shutil.rmtree(original)
        return moved / package.name

    def parent(self, name, package):
        source = cases()[name].source.split("func joiner", 1)[0]
        fsm = self.compile(source, self.root / name, "stream_join", package)
        glue = fsm.parent / "design.uglir"
        self.command("glue", fsm, "-o", glue)
        hardware = parse_uglir(glue.read_text())
        self.assertEqual([module.name for module in hardware.modules], ["uhls_fn_stream_join"])
        self.assertEqual(sum(r.kind == "inst" and r.value == "uhls_fn_joiner" for r in hardware.resources), 1)
        self.assertEqual(sum(r.kind == "port" and r.value.startswith("local_fifo<") for r in hardware.resources), 3)
        return fsm

    def verify(self, fsm, rtl, spin, expected):
        proofs = fsm.parent / "proofs"
        self.command("verify", fsm, "-o", proofs, "--spin", spin, "--cc", CC or "cc",
                     "--timeout", "60", "--memory-mb", "1024", "--rtl", rtl,
                     "--reset", "sync+active_hi", expected=expected)
        report_path, = proofs.glob("run-*/report.json")
        report = json.loads(report_path.read_text())
        metadata = json.loads((report_path.parent / "model.json").read_text())
        identity = metadata["imported_stream_models"]["proc_joiner"]
        self.assertEqual(identity["profile"], "bounded_transform_v1")
        self.assertEqual(identity["reset"]["active"], "lo")
        self.assertEqual(len(metadata["fifos"]), 3)
        return report

    def test_missing_tool_keeps_existing_rtl_after_bodyless_typed_stages(self):
        package = self.package()
        fsm = self.parent("four", package)
        rtl = self.root / "checked.v"
        rtl.write_text("previous output\n")
        report = self.verify(fsm, rtl, self.root / "missing-spin", 1)
        self.assertEqual(report["status"], "error")
        self.assertFalse(report["rtl"]["published"])
        self.assertEqual(rtl.read_text(), "previous output\n")

    @unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
    def test_positive_then_balanced_order_counterexample_preserves_checked_rtl(self):
        package = self.package()
        rtl = self.root / "checked.v"
        report = self.verify(self.parent("four", package), rtl, SPIN, 0)
        self.assertEqual(report["status"], "proved")
        self.assertTrue(report["rtl"]["published"])
        published = rtl.read_bytes()
        self.assertNotIn(b"module uhls_fn_joiner", published)
        report = self.verify(self.parent("input_order", package), rtl, SPIN, 2)
        self.assertEqual(report["checks"]["safety"]["status"], "proved")
        self.assertEqual(report["checks"]["completion"]["status"], "counterexample")
        self.assertFalse(report["rtl"]["published"])
        self.assertEqual(rtl.read_bytes(), published)


if __name__ == "__main__":
    unittest.main()
