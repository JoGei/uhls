"""The release gate must expose missing coverage and failed printed testbenches."""

import io
import json
import os
from pathlib import Path
import subprocess
import signal
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import release_check


class ReleaseCheckTests(unittest.TestCase):
    def test_missing_required_tools_are_distinct_from_unrun_asic_inventory(self):
        with patch.object(release_check.shutil, "which", return_value=None):
            inventory, missing = release_check.tool_inventory({"PATH": ""})
        self.assertEqual(set(missing), {"spin", "cc", "c++", "verilator", "make", "yosys"})
        self.assertTrue(inventory["yosys"]["required"])
        self.assertIn("separate", inventory["openroad"]["execution"])
        self.assertFalse(inventory["ORFS_ROOT"]["exists"])

    def test_selected_tool_must_execute_successfully(self):
        def locate(command, **_):
            return "/selected/spin" if command == "custom-spin" else "/tools/" + command

        def probe(argv, **_):
            return subprocess.CompletedProcess(argv, 3 if argv[0] == "/selected/spin" else 0, "version", "")

        with patch.object(release_check.shutil, "which", side_effect=locate), patch.object(
                release_check.subprocess, "run", side_effect=probe):
            inventory, missing = release_check.tool_inventory({"UHLS_SPIN": "custom-spin"})
        self.assertEqual(missing, ["spin"])
        self.assertEqual(inventory["spin"]["requested"], "custom-spin")

    def test_discovery_rejects_a_test_hidden_in_a_nonpackage_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "test/hidden").mkdir(parents=True)
            (root / "test/__init__.py").write_text("")
            source = "import unittest\nclass Check(unittest.TestCase):\n def test_ok(self): pass\n"
            (root / "test/test_visible.py").write_text(source)
            (root / "test/hidden/test_missing.py").write_text(source)
            program = (
                "import json,sys; from pathlib import Path; "
                f"sys.path.insert(0,{str(release_check.ROOT)!r}); "
                "from scripts.release_check import discover_tests; "
                f"_, report=discover_tests(Path({str(root)!r})); print(json.dumps(report))"
            )
            result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=True)
            report = json.loads(result.stdout)
            self.assertEqual(report["test_count"], 1)
            self.assertEqual(report["modules"], ["test/test_visible.py"])
            self.assertEqual(report["undiscovered_modules"], ["test/hidden/test_missing.py"])

    def test_a_green_unittest_skip_fails_release_policy(self):
        class Skipped(unittest.TestCase):
            @unittest.skip("deliberately missing a required tool")
            def test_tool(self):
                pass

        with tempfile.TemporaryDirectory() as temporary:
            report = release_check.run_tests(unittest.defaultTestLoader.loadTestsFromTestCase(Skipped),
                                             Path(temporary) / "unittest.log")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(len(report["skipped"]), 1)
        self.assertIn("required tool", report["skipped"][0]["reason"])

    def test_testbench_checks_return_value_next_to_success_banner(self):
        banner = "fixture: all 4 cases passed"
        release_check.check_testbench(banner + "\n0\nRTL timing: 20\n", banner)
        for output in (banner + "\n1\n0\n", "0\n", banner + "\nnot a result\n0\n"):
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                release_check.check_testbench(output, banner)

    def test_alap_workflow_keeps_normal_typed_allocation_and_saved_stages(self):
        calls = []
        result = release_check.build_fsm(lambda *args: calls.append(args), Path("/tmp/example/design"), "alap")
        self.assertEqual([call[0] for call in calls], ["alloc", "sched", "bind", "fsm"])
        self.assertIn(release_check.GENERIC, calls[0])
        self.assertIn("--sgu_latency_max", calls[1])
        self.assertIn("asap+2", calls[1])
        self.assertEqual(result, Path("/tmp/example/design.fsm.uhir"))

    def test_command_timeout_must_be_finite_and_positive(self):
        for value in ("nan", "inf", "0", "-1"):
            with self.subTest(value=value), patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as caught:
                release_check.main(["--command-timeout", value])
            self.assertEqual(caught.exception.code, 2)

    def test_cli_timeout_retains_output_and_stops_compiler_descendant(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child_pid = root / "child.pid"
            (root / "uhls").write_text(
                "import subprocess,sys,time\nfrom pathlib import Path\n"
                "print('before timeout',flush=True)\n"
                "print('compiler diagnostic',file=sys.stderr,flush=True)\n"
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
                f"Path({str(child_pid)!r}).write_text(str(child.pid))\n"
                "time.sleep(60)\n"
            )
            try:
                with patch.object(release_check, "ROOT", root), self.assertRaises(RuntimeError):
                    release_check.Commands(root / "logs", dict(os.environ), 0.3)("run")
                self.assertIn("before timeout", (root / "logs/000-run.stdout").read_text())
                self.assertIn("compiler diagnostic", (root / "logs/000-run.stderr").read_text())
                self.assertTrue(json.loads((root / "logs/commands.json").read_text())[0]["timed_out"])
                pid = int(child_pid.read_text())
                status = Path(f"/proc/{pid}/stat")
                self.assertTrue(not status.exists() or status.read_text().split()[2] == "Z",
                                "compiler descendant survived the CLI timeout")
            finally:
                if child_pid.exists():
                    try:
                        os.kill(int(child_pid.read_text()), signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
