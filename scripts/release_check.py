#!/usr/bin/env python3
"""Run the v0.1.0 release checks with required external tools and retained evidence."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
REGRESSIONS = ROOT / "test/regression"
GENERIC = ROOT / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json"
MODULAR_CASES = ("modular_calls", "modular_branches", "modular_loops", "modular_memory")


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def tool_inventory(environment: dict[str, str]) -> tuple[dict, list[str]]:
    selected = {"spin": environment.get("UHLS_SPIN", "spin"),
                "cc": environment.get("UHLS_CC", "cc"),
                "c++": "c++", "verilator": "verilator", "make": "make",
                "yosys": environment.get("YOSYS_EXE") or "yosys"}
    inventory, missing = {}, []
    for name, command in selected.items():
        path = shutil.which(command, path=environment.get("PATH"))
        entry = {"requested": command, "path": path, "required": True}
        if path:
            try:
                result = subprocess.run([path, "-V" if name == "spin" else "--version"],
                                        capture_output=True, text=True, timeout=15, env=environment)
                entry.update(version=(result.stdout or result.stderr).strip(), returncode=result.returncode)
                if result.returncode:
                    missing.append(name)
            except (OSError, subprocess.TimeoutExpired) as error:
                entry["error"] = str(error)
                missing.append(name)
        else:
            missing.append(name)
        inventory[name] = entry
    # Physical ASIC execution belongs to the separate EDA-container CI job.
    # Availability is inventory only: presence does not mean a flow was run.
    for name, variable in (("openroad", "OPENROAD_EXE"),):
        command = environment.get(variable) or name
        inventory[name] = {"requested": command, "path": shutil.which(command, path=environment.get("PATH")),
                           "required": False, "execution": "separate examples-asic CI job"}
    for name in ("ORFS_ROOT", "PDK_ROOT", "IHP130_PDK_ROOT"):
        value = environment.get(name)
        inventory[name] = {"path": value, "exists": bool(value and Path(value).is_dir()),
                           "required": False, "execution": "separate examples-asic CI job"}
    return inventory, missing


def tests_in(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from tests_in(test)
        else:
            yield test


def discover_tests(root: Path = ROOT):
    loader = unittest.TestLoader()
    suite = loader.discover(str(root / "test"), pattern="test*.py", top_level_dir=str(root))
    tests = list(tests_in(suite))
    expected = {path.resolve() for path in (root / "test").rglob("test*.py")}
    discovered = set()
    for test in tests:
        module = sys.modules.get(type(test).__module__)
        if module is not None and getattr(module, "__file__", None):
            discovered.add(Path(module.__file__).resolve())
    missing = sorted(str(path.relative_to(root)) for path in expected - discovered)
    inventory = {"pattern": "test*.py", "test_count": len(tests),
                 "test_ids": [test.id() for test in tests],
                 "modules": sorted(str(path.relative_to(root)) for path in discovered if path in expected),
                 "undiscovered_modules": missing, "import_errors": loader.errors}
    return suite, inventory


def run_tests(suite, log: Path) -> dict:
    started = time.monotonic()
    with log.open("w") as stream, redirect_stdout(stream), redirect_stderr(stream):
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    # A missing-tool decorator must never turn release coverage into a green skip.
    passed = result.wasSuccessful() and not result.skipped
    return {"status": "passed" if passed else "failed", "tests_run": result.testsRun,
            "failures": [{"test": test.id(), "traceback": trace} for test, trace in result.failures],
            "errors": [{"test": test.id(), "traceback": trace} for test, trace in result.errors],
            "skipped": [{"test": test.id(), "reason": reason} for test, reason in result.skipped],
            "expected_failures": [test.id() for test, _ in result.expectedFailures],
            "unexpected_successes": [test.id() for test in result.unexpectedSuccesses],
            "seconds": time.monotonic() - started, "log": str(log)}


def check_testbench(stdout: str, banner: str) -> None:
    # `uhls run` prints main's return value; its process status is not that value.
    if not re.search(r"^" + re.escape(banner) + r"\r?\n0\r?$", stdout, re.MULTILINE):
        raise RuntimeError(f"testbench did not report its success banner followed by return value 0: {banner}")


def run_command(argv, *, cwd, environment, timeout):
    """Stop the complete CLI/compiler process group on timeout or interruption."""
    with subprocess.Popen(argv, cwd=cwd, env=environment, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except BaseException as error:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
            if isinstance(error, subprocess.TimeoutExpired):
                error.output, error.stderr = stdout, stderr
            raise
        return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


class Commands:
    def __init__(self, directory: Path, environment: dict[str, str], timeout: float):
        self.directory, self.environment, self.timeout = directory, environment, timeout
        self.records = []
        directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, *arguments) -> str:
        argv = [sys.executable, str(ROOT / "uhls"), *map(str, arguments)]
        prefix = self.directory / f"{len(self.records):03d}-{arguments[0]}"
        record = {"argv": argv, "stdout": str(prefix.with_suffix(".stdout")),
                  "stderr": str(prefix.with_suffix(".stderr")), "timeout_seconds": self.timeout}
        self.records.append(record)
        started = time.monotonic()
        try:
            result = run_command(argv, cwd=ROOT, environment=self.environment, timeout=self.timeout)
            prefix.with_suffix(".stdout").write_text(result.stdout)
            prefix.with_suffix(".stderr").write_text(result.stderr)
            record.update(returncode=result.returncode, seconds=time.monotonic() - started)
            if result.returncode:
                raise RuntimeError(f"CLI stage {arguments[0]} failed; see {prefix.with_suffix('.stderr')}")
            return result.stdout
        except (OSError, subprocess.TimeoutExpired) as error:
            record["error"] = str(error)
            if isinstance(error, subprocess.TimeoutExpired):
                prefix.with_suffix(".stdout").write_text(error.stdout or "")
                prefix.with_suffix(".stderr").write_text(error.stderr or "")
                record["timed_out"] = True
            raise RuntimeError(f"CLI stage {arguments[0]} did not complete: {error}") from error
        finally:
            write_json(self.directory / "commands.json", self.records)


def build_fsm(command: Commands, prefix: Path, algorithm: str) -> Path:
    command("alloc", prefix.with_suffix(".seq.uhir"), "-exg", GENERIC, "-o", prefix.with_suffix(".alloc.uhir"))
    schedule = ["sched", prefix.with_suffix(".alloc.uhir"), "--algo", algorithm]
    if algorithm == "alap":
        schedule.extend(("--sgu_latency_max", "asap+2"))
    command(*schedule, "-o", prefix.with_suffix(".sched.uhir"))
    command("bind", prefix.with_suffix(".sched.uhir"), "-o", prefix.with_suffix(".bind.uhir"))
    command("fsm", prefix.with_suffix(".bind.uhir"), "-o", prefix.with_suffix(".fsm.uhir"))
    return prefix.with_suffix(".fsm.uhir")


def banner_from(source: Path) -> str:
    banners = re.findall(r'uhls_printf\("([^"\n]+: all [0-9]+ cases passed)"\)', source.read_text())
    if len(banners) != 1:
        raise RuntimeError(f"expected one success banner in {source}")
    return banners[0]


def modular_workflow(name: str, algorithm: str, directory: Path, environment: dict, timeout: float):
    command = Commands(directory, environment, timeout)
    source = REGRESSIONS / name / f"{name}.c"
    uir, prefix = directory / "input.uir", directory / "design"
    command("parse", source, "-o", uir)
    check_testbench(command("run", uir, "--function", "main"), banner_from(source))
    command("seq", uir, "--top", name, "-o", prefix.with_suffix(".seq.uhir"))
    fsm = build_fsm(command, prefix, algorithm)
    command("glue", fsm, "-o", directory / "design.uglir")
    command("rtl", directory / "design.uglir", "--hdl", "verilog", "-o", directory / "design.v")
    command("glue", fsm, "--wrap=slave", "--protocol=obi", "-o", directory / "obi.uglir")
    output = command("run", uir, "--function", "main", "--backend=verilator", "--uglir", directory / "obi.uglir")
    check_testbench(output, banner_from(source))


def library_workflow(algorithm: str, directory: Path, environment: dict, timeout: float):
    command = Commands(directory, environment, timeout)
    source = REGRESSIONS / "modular_library"
    packages = directory / "packages"
    packages.mkdir()
    command("parse", source / "helper.c", "-o", directory / "helper.uir")
    command("seq", directory / "helper.uir", "--top", "helper", "-o", directory / "helper.seq.uhir")
    helper = build_fsm(command, directory / "helper", algorithm)
    command("lib", helper, "--export-callable", "-o", packages / "helper.uhlslib")
    for unit in ("left", "right"):
        command("seq", source / f"{unit}.uir", "--top", unit,
                "--resources", packages / "helper.uhlslib", "--bind-call", "helper=callable_helper",
                "-o", directory / f"{unit}.seq.uhir")
        fsm = build_fsm(command, directory / unit, algorithm)
        command("lib", fsm, "--export-callable", "-o", packages / f"{unit}.uhlslib")
    command("lib", packages / "left.uhlslib", "--merge", packages / "right.uhlslib", "-o", packages / "library.uhlslib")
    command("seq", source / "top.uir", "--top", "modular_library", "--resources", packages / "library.uhlslib",
            "--bind-call", "left=callable_left", "--bind-call", "right=callable_right", "-o", directory / "top.seq.uhir")
    fsm = build_fsm(command, directory / "top", algorithm)
    command("glue", fsm, "--link-report", directory / "link.json", "-o", directory / "design.uglir")
    command("rtl", directory / "design.uglir", "--hdl", "verilog", "-o", directory / "design.v")
    command("parse", source / "reference.c", "-o", directory / "reference.uir")
    check_testbench(command("run", directory / "reference.uir", "--function", "main"), banner_from(source / "reference.c"))
    command("glue", fsm, "--wrap=slave", "--protocol=obi", "-o", directory / "obi.uglir")
    output = command("run", directory / "reference.uir", "--function", "main", "--backend=verilator", "--uglir", directory / "obi.uglir")
    check_testbench(output, banner_from(source / "reference.c"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "release_check_build")
    parser.add_argument("--inventory-only", action="store_true", help="report discovery/tools without executing checks (not a release pass)")
    parser.add_argument("--command-timeout", type=float, default=300, help="timeout for each modular CLI command; proof suites retain their own limits")
    args = parser.parse_args(argv)
    if not math.isfinite(args.command_timeout) or args.command_timeout <= 0:
        parser.error("--command-timeout must be finite and positive")
    os.chdir(ROOT)
    for path in (ROOT, ROOT / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ.update(UHLS_ROOT=str(ROOT), UHLS_STRESS_SEED="0", UHLS_STRESS_SEEDS="100")
    os.environ["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")))
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=args.output.resolve()))
    runner_source = Path(__file__).read_bytes()
    (directory / "release_check.py").write_bytes(runner_source)
    git = {}
    for key, arguments in (("head", ["rev-parse", "HEAD"]), ("branch", ["branch", "--show-current"]),
                           ("dirty", ["status", "--porcelain", "--untracked-files=normal"])):
        try:
            result = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, timeout=15)
            git[key] = (bool(result.stdout.strip()) if key == "dirty" else result.stdout.strip()) if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            git[key] = None
    report = {"release": "v0.1.0", "started": datetime.now(timezone.utc).isoformat(), "directory": str(directory),
              "status": "running", "tool_policy": "all discovered tests required; any skipped test fails",
              "source_revision": git,
              "source_scope": "HEAD/branch/dirty status only; dirty source and test contents are not snapshotted",
              "runner": {"source": str(directory / "release_check.py"),
                         "sha256": hashlib.sha256(runner_source).hexdigest(), "python": sys.version},
              "stress": {"seed": 0, "seeds": 100}, "workflows": [],
              "external_ci": {"legacy_examples": "separate examples-all job; see its explicit CI matrix",
                              "physical_asic": "separate examples-asic job (ORFS/IHP130); not run by this command"}}
    inventory, missing = tool_inventory(dict(os.environ))
    report["tools"], report["missing_required_tools"] = inventory, missing
    if inventory["spin"]["path"]:
        os.environ["UHLS_SPIN"] = inventory["spin"]["path"]
    if inventory["cc"]["path"]:
        os.environ["UHLS_CC"] = inventory["cc"]["path"]
    suite, discovery = discover_tests()
    report["discovery"] = discovery
    write_json(directory / "report.json", report)
    print(f"Release checks: {directory}", flush=True)
    print(f"Discovered {discovery['test_count']} tests in {len(discovery['modules'])} modules", flush=True)
    if missing or discovery["undiscovered_modules"] or discovery["import_errors"]:
        report["status"] = "failed_preflight"
        write_json(directory / "report.json", report)
        print("Preflight failed; see report.json for required tools or undiscovered/import-failing modules", file=sys.stderr)
        return 1
    if args.inventory_only:
        report["status"] = "inventory_only"
        write_json(directory / "report.json", report)
        return 0
    print("Running all discovered tests; progress is retained in unittest.log", flush=True)
    report["unittest"] = run_tests(suite, directory / "unittest.log")
    write_json(directory / "report.json", report)
    environment = dict(os.environ)
    for name in (*MODULAR_CASES, "modular_library"):
        for algorithm in ("asap", "alap"):
            output = directory / name / algorithm
            record = {"case": name, "algorithm": algorithm, "directory": str(output), "status": "running"}
            report["workflows"].append(record)
            print(f"Running CLI workflow {name}/{algorithm}", flush=True)
            try:
                if name == "modular_library":
                    library_workflow(algorithm, output, environment, args.command_timeout)
                else:
                    modular_workflow(name, algorithm, output, environment, args.command_timeout)
                record["status"] = "passed"
            except (RuntimeError, OSError) as error:
                record.update(status="failed", reason=str(error))
            write_json(directory / "report.json", report)
    passed = report["unittest"]["status"] == "passed" and all(row["status"] == "passed" for row in report["workflows"])
    report["status"] = "passed" if passed else "failed"
    report["finished"] = datetime.now(timezone.utc).isoformat()
    write_json(directory / "report.json", report)
    print(f"Release checks {report['status']}: {directory / 'report.json'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
