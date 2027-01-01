"""Normal CLI stages preserve relocated blocking stream-consumer packages."""

from __future__ import annotations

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
from test.regression.stream_memory_loops.cases import cases


ROOT = Path(__file__).resolve().parents[2]
GENERIC = ROOT / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json"
SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")
SENTINEL = b"// Existing RTL must survive an incomplete or failed proof.\n"


class StreamCallableCLITests(unittest.TestCase):
    def setUp(self):
        build = ROOT / "stream_library_build"
        build.mkdir(exist_ok=True)
        # Keep the actual commands, stage artifacts, package and proof trails
        # available after the test, including when a command unexpectedly fails.
        self.root = Path(tempfile.mkdtemp(prefix="cli-", dir=build))

    def command(self, *arguments):
        arguments = list(map(str, arguments))
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {"UHLS_ROOT": str(ROOT)}), redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(arguments)
        with (self.root / "commands.log").open("a") as log:
            log.write(json.dumps(arguments) + f"\nexit={code}\n")
            log.write(stdout.getvalue() + stderr.getvalue() + "\n")
        return code, stdout.getvalue(), stderr.getvalue()

    def ok(self, *arguments):
        code, stdout, stderr = self.command(*arguments)
        self.assertEqual(code, 0, f"{arguments}\n{stdout}{stderr}\nartifacts: {self.root}")

    def stage_path(self, unit, stage, extension="uhir"):
        path = self.root / unit / stage / ("design." + extension)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def backend(self, unit, source, top, *, package=None):
        input_path = self.stage_path(unit, "input", "uir")
        input_path.write_text(source)
        previous = self.stage_path(unit, "seq")
        options = ["--resources", package, "--bind-call", "consume=callable_consume"] if package else []
        self.ok("seq", input_path, "--top", top, *options, "-o", previous)
        saved = [previous]
        for stage in ("alloc", "sched", "bind", "fsm"):
            destination = self.stage_path(unit, stage)
            options = {"alloc": ["-exg", GENERIC], "sched": ["--algo", "asap"],
                       "fsm": ["--encoding", "binary"]}.get(stage, [])
            self.ok(stage, previous, *options, "-o", destination)
            previous = destination
            saved.append(previous)
        for path in saved:
            artifact = parse_uhir(path.read_text())
            if package is not None:
                self.assertIn(package.resolve(), {(path.parent / resource).resolve()
                                                 for resource in artifact.component_libraries})
                consumer = artifact.get_region("proc_consume")
                self.assertEqual([node.opcode for node in consumer.nodes], ["nop", "nop"])
                self.assertFalse(any(controller.attributes.get("region") == "proc_consume"
                                     for controller in artifact.controllers))
        return previous

    def relocated_package(self):
        _, child = cases()["four"].source.split("func consume", 1)
        fsm = self.backend("original/consumer", "func consume" + child, "consume")
        package = self.root / "original" / "package" / "consumer.uhlslib"
        package.parent.mkdir()
        self.ok("lib", fsm, "--export-callable", "--reset", "sync+active_lo", "-o", package)
        component = json.loads(package.read_text())["components"]["callable_consume"]
        self.assertEqual(component["callable"]["stream"]["profile"], "bounded_consumer_v1")
        self.assertEqual(component["callable"]["protocol"]["reset"]["active"], "lo")
        self.assertEqual(component["ports"]["rst"]["active"], "lo")
        moved = self.root / "relocated"
        shutil.copytree(package.parent, moved)
        shutil.rmtree(self.root / "original")
        package = moved / package.name
        self.assertFalse((self.root / "original").exists())
        for source in component["hdl"]["sources"]:
            self.assertTrue((moved / source).is_file())
        return package

    def parent(self, name, package):
        source = cases()[name].source.split("func consume", 1)[0]
        self.assertNotIn("func consume", source)
        self.assertIn("fork consume(q)", source)
        fsm = self.backend(name, source, "memory_loop", package=package)
        glue = self.stage_path(name, "glue", "uglir")
        link_report = glue.parent / "link.json"
        self.ok("glue", fsm, "--link-report", link_report, "-o", glue)
        hardware = parse_uglir(glue.read_text())
        self.assertEqual([module.name for module in hardware.modules], ["uhls_fn_memory_loop"])
        unit = next(unit for unit in json.loads(link_report.read_text())["units"] if unit["symbol"] == "consume")
        self.assertEqual((unit["implementation"], unit["component"], unit["module"]),
                         ("imported", "callable_consume", "uhls_fn_consume"))
        reset, = [attachment.signal for attachment in hardware.attachments
                  if attachment.instance == "u_proc_consume" and attachment.port == "rst"]
        self.assertNotEqual(reset, "rst")
        self.assertTrue(any(assignment.target == reset and "!rst" in assignment.expr for assignment in hardware.assigns))
        rtl = self.stage_path(name, "rtl", "v")
        self.ok("rtl", glue, "--hdl", "verilog", "--reset", "sync+active_hi", "-o", rtl)
        self.assertIn("uhls_fn_consume u_proc_consume", rtl.read_text())
        self.assertNotIn("module uhls_fn_consume", rtl.read_text())
        return fsm

    def verify(self, fsm, rtl, spin):
        directory = fsm.parents[1] / "proofs"
        code, stdout, stderr = self.command("verify", fsm, "-o", directory,
                                             "--spin", spin, "--cc", CC or "cc", "--timeout", "60",
                                             "--rtl", rtl, "--reset", "sync+active_hi")
        reports = list(directory.glob("run-*/report.json"))
        self.assertEqual(len(reports), 1, (code, stdout, stderr, self.root))
        report_path = reports[0]
        report = json.loads(report_path.read_text())
        self.assertIn(str(report_path.parent), stdout)
        metadata = json.loads((report_path.parent / "model.json").read_text())
        self.assertEqual(metadata["profile"], "local_fifo_bounded_loop_v1")
        imported = metadata["imported_stream_models"]["proc_consume"]
        self.assertEqual(imported["reset"]["active"], "lo")
        self.assertTrue(imported["assets"])
        self.assertTrue(all(Path(asset["path"]).is_relative_to(self.root / "relocated") for asset in imported["assets"]))
        self.assertEqual({loop["kind"] for loop in metadata["loops"]}, {"producer", "consumer"})
        return code, report, report_path.parent

    def test_relocated_package_bodyless_stages_and_missing_tool_keep_existing_output(self):
        package = self.relocated_package()
        fsm = self.parent("four", package)
        rtl = self.root / "checked.v"
        rtl.write_bytes(SENTINEL)
        code, report, _ = self.verify(fsm, rtl, self.root / "missing-spin")
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "error")
        self.assertTrue(all(check["status"] == "error" for check in report["checks"].values()))
        self.assertFalse(report["rtl"]["published"])
        self.assertEqual(rtl.read_bytes(), SENTINEL)

    @unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
    def test_real_positive_publication_and_underfed_counterexample_preserve_checked_rtl(self):
        package = self.relocated_package()
        rtl = self.root / "checked.v"
        rtl.write_bytes(SENTINEL)
        fsm = self.parent("four", package)
        code, report, _ = self.verify(fsm, rtl, SPIN)
        self.assertEqual(code, 0, report)
        self.assertEqual(report["status"], "proved")
        self.assertEqual([report["checks"][key]["status"] for key in ("safety", "completion")], ["proved", "proved"])
        self.assertTrue(report["rtl"]["published"])
        published = rtl.read_bytes()
        self.assertNotEqual(published, SENTINEL)
        self.assertNotIn(b"module uhls_fn_consume", published)

        fsm = self.parent("underfed", package)
        code, report, proof = self.verify(fsm, rtl, SPIN)
        self.assertEqual(code, 2, report)
        self.assertEqual(report["status"], "counterexample")
        self.assertEqual([report["checks"][key]["status"] for key in ("safety", "completion")], ["proved", "counterexample"])
        self.assertFalse(report["rtl"]["published"])
        self.assertEqual(rtl.read_bytes(), published)
        self.assertTrue(list(proof.rglob("*.trail")))


if __name__ == "__main__":
    unittest.main()
