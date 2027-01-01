"""Run exact SPIN checks and retain evidence, without treating incomplete runs as proofs.

This adapter checks self-contained Promela supplied by the caller. It does not
extract models from µIR or establish correspondence with generated hardware.
Safety (claim=None) and named LTL checks are separate verification runs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


_INITIAL_VECTOR_BYTES = 1024
_MAX_VECTOR_BYTES = 1024 * 1024
_MAX_VECTOR_ATTEMPTS = 3
_VECTOR_DIAGNOSTIC = re.compile(
    r"^pan: error, VECTORSZ too small, recompile pan\.c with -DVECTORSZ=N with N>([0-9]+)\s*$",
    re.M,
)


@dataclass(frozen=True)
class SpinResult:
    status: Literal["proved", "counterexample", "unknown", "error"]
    reason: str
    directory: Path
    errors: int | None = None


def _run(command: list[str], directory: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    # Kill the whole tool process group on timeout, including compiler children.
    # A fixed locale makes diagnostics used for classification reproducible.
    with subprocess.Popen(command, cwd=directory, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, encoding="utf-8",
                          errors="replace", env={**os.environ, "LC_ALL": "C"},
                          start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The last process in the group exited at the deadline.
            stdout, stderr = process.communicate()
            raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from None
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _text(value: str | bytes | None) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""


def verify_spin(
    model: str, *, output_dir: Path, claim: str | None = None,
    spin: str = "spin", cc: str = "cc", timeout: float = 30,
    max_depth: int = 100000, memory_mb: int = 256,
) -> SpinResult:
    """Check a model, saving report.json, commands, logs, verifier and trails.

    Each call creates a fresh child of output_dir. ``proved`` means an exact,
    completed check of this finite model/property only. ``counterexample``
    requires a replayed model-level witness; neither result certifies RTL.
    Limits apply to each subprocess; pan also has a search memory/depth bound.
    An exact VECTORSZ-too-small diagnostic permits at most two recompilations,
    with a vector capacity bounded by one MiB and the requested memory limit.
    Every attempt and aborted trail is retained separately; the final verifier
    still has to complete an exact check under the original search limits.
    SPIN 6.5.2+ in the 6.x series and a GCC/Clang-compatible C compiler are
    supported. Invalid adapter arguments raise ValueError; tool failures are
    returned as results. The output directory must be writable.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if not isinstance(max_depth, int) or not 1 <= max_depth <= 2**31 - 1:
        raise ValueError("max_depth must be a positive signed 32-bit integer")
    if not isinstance(memory_mb, int) or not 1 <= memory_mb <= 2**31 - 1:
        raise ValueError("memory_mb must be a positive signed 32-bit integer")
    if claim is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", claim):
        raise ValueError("claim must be a Promela identifier")

    parent = Path(output_dir).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="spin-", dir=parent))
    (directory / "model.pml").write_text(model, encoding="utf-8")
    report = {
        "mode": "safety" if claim is None else "ltl", "claim": claim,
        "scope": "supplied finite Promela model; no RTL correspondence established",
        "model_sha256": hashlib.sha256(model.encode("utf-8")).hexdigest(),
        "limits": {"timeout_seconds_per_command": timeout, "max_depth": max_depth,
                   "memory_mb": memory_mb, "vector_bytes_max": min(_MAX_VECTOR_BYTES, memory_mb * 1024 * 1024),
                   "vector_attempts_max": _MAX_VECTOR_ATTEMPTS},
        "versions": {}, "commands": [], "attempts": [],
    }

    def finish(status, reason, errors=None):
        if report["attempts"] and report["attempts"][-1]["status"] == "running":
            report["attempts"][-1].update(status=status, reason=reason)
        report.update(status=status, reason=reason, errors=errors,
                      trails=sorted(path.name for path in directory.glob("*.trail")))
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return SpinResult(status, reason, directory, errors)

    def run(stage, command, *, attempt=None):
        log_name = stage if attempt is None else f"{stage}-attempt-{attempt}"
        entry = {"stage": stage, "argv": command, "returncode": None,
                 "stdout": f"{log_name}.stdout", "stderr": f"{log_name}.stderr", "timed_out": False}
        if attempt is not None:
            entry["attempt"] = attempt
        report["commands"].append(entry)
        try:
            completed = _run(command, directory, timeout)
            entry["returncode"] = completed.returncode
            stdout, stderr = completed.stdout, completed.stderr
        except subprocess.TimeoutExpired as error:
            entry["timed_out"] = True
            stdout, stderr = _text(error.stdout), _text(error.stderr)
            completed = None
        except OSError as error:
            stdout, stderr = "", str(error)
            entry["execution_error"] = str(error)
            completed = None
        (directory / entry["stdout"]).write_text(stdout, encoding="utf-8")
        (directory / entry["stderr"]).write_text(stderr, encoding="utf-8")
        if attempt is not None:
            # Existing consumers read these convenient final-attempt aliases.
            # Report entries always refer to the preserved attempt-specific logs.
            (directory / f"{stage}.stdout").write_text(stdout, encoding="utf-8")
            (directory / f"{stage}.stderr").write_text(stderr, encoding="utf-8")
        return completed

    def failed(stage, errors=None):
        if report["commands"][-1]["timed_out"]:
            return finish("unknown", f"{stage} timed out; verification did not complete", errors)
        return finish("error", f"{stage} failed; see retained command and logs", errors)

    executables = {}
    for name, requested, option in (("spin", spin, "-V"), ("cc", cc, "--version")):
        executable = shutil.which(requested)
        if executable is None:
            return finish("error", f"required executable unavailable: {requested}")
        # Resolve before changing cwd, including explicitly supplied relative paths.
        executables[name] = str(Path(executable).absolute())
        completed = run(f"{name}-version", [executables[name], option])
        if completed is None or completed.returncode != 0:
            return failed(f"{name} version detection")
        report["versions"][name] = (completed.stdout + completed.stderr).strip()
    version = re.search(r"Spin Version (\d+)\.(\d+)\.(\d+)", report["versions"]["spin"])
    if version is None or not (6, 5, 2) <= tuple(map(int, version.groups())) < (7, 0, 0):
        return finish("error", "unsupported SPIN version; expected SPIN 6.x, at least 6.5.2")

    # SPIN internally invokes its preprocessor through a shell: quote the selected
    # executable there, while every Python subprocess uses an argument list.
    preprocessor = f"-P{shlex.quote(executables['cc'])} -E -x c"
    completed = run("generate", [executables["spin"], preprocessor, "-a", "model.pml"])
    if completed is None or completed.returncode != 0 or not (directory / "pan.c").is_file():
        return failed("verifier generation")
    flags = ["-O2", "-DNOREDUCE", f"-DMEMLIM={memory_mb}"]
    if claim is None:
        flags += ["-DSAFETY", "-DNOCLAIM"]
    command = [str(directory / "pan"), f"-m{max_depth}", "-b", "-w18"]
    if claim is not None:
        command += ["-a", "-N", claim]
    vector_bytes = _INITIAL_VECTOR_BYTES
    for attempt in range(1, _MAX_VECTOR_ATTEMPTS + 1):
        attempt_report = {"attempt": attempt, "vector_bytes": vector_bytes, "status": "running"}
        report["attempts"].append(attempt_report)
        completed = run("compile", [executables["cc"], *flags, f"-DVECTORSZ={vector_bytes}", "-o", "pan", "pan.c"], attempt=attempt)
        if completed is None or completed.returncode != 0 or not (directory / "pan").is_file():
            return failed("verifier compilation")
        completed = run("verify", command, attempt=attempt)
        if completed is None:
            return failed("model checking")
        output = completed.stdout + "\n" + completed.stderr
        resize = _VECTOR_DIAGNOSTIC.search(output)
        if resize is None:
            break
        required = int(resize[1])
        attempt_report.update(status="vector_too_small", required_bytes_above=required,
                              reason="verifier aborted before completing its state-vector check", archived_trails=[])
        # SPIN emits an error trail for this configuration failure. It is not a
        # model witness and must never leak into a later proved report/replay.
        for trail in sorted(directory.glob("*.trail")):
            archive = directory / f"vector-attempt-{attempt}" / trail.name
            archive.parent.mkdir(exist_ok=True)
            trail.replace(archive)
            attempt_report["archived_trails"].append(str(archive.relative_to(directory)))
        # Increasing the vector cannot repair any other resource failure.
        if re.search(r"max search depth|depth limit|out of memory|memory limit|cannot allocate|not enough memory|time limit", output, re.I):
            return finish("unknown", "search resource limit reached during vector sizing; no complete proof")
        proposed = max(vector_bytes * 2, 1 << required.bit_length())
        if attempt == _MAX_VECTOR_ATTEMPTS or proposed > report["limits"]["vector_bytes_max"]:
            return finish("unknown", "state-vector sizing limit reached; no complete proof")
        attempt_report["retry_vector_bytes"] = proposed
        vector_bytes = proposed
    summary = re.search(r"State-vector\s+\d+\s+byte,\s*depth reached\s+\d+,\s*errors:\s*(\d+)", output)
    errors = int(summary[1]) if summary else None
    # -b deliberately emits an error trail at the depth limit. That trail is
    # evidence of truncation, never evidence of a design violation.
    if re.search(r"max search depth|depth limit|out of memory|memory limit|VECTORSZ|"
                 r"cannot allocate|not enough memory|time limit", output, re.I):
        return finish("unknown", "search resource limit reached; no complete proof", errors)
    if completed.returncode != 0:
        return finish("error", "verifier execution failed; see verify logs", errors)
    if summary is None:
        return finish("unknown", "missing recognized search summary; no complete proof")
    if claim is not None and not (
            re.search(r"acceptance\s+cycles\s+\+", output)
            and re.search(r"never claim\s+\+\s*\(" + re.escape(claim) + r"\)", output)):
        return finish("error", "requested LTL claim was not checked", errors)

    if errors:
        violation = re.search(r"pan:\d+:\s*(assertion violated|acceptance cycle|invalid end state)", output)
        trail = directory / "model.pml.trail"
        if violation is None or not trail.is_file():
            return finish("error", "verifier reported an error without a recognized witness", errors)
        completed = run("replay", [executables["spin"], preprocessor, "-t", "-p", "-g", "-l",
                                   "-k", trail.name, "model.pml"])
        if completed is None or completed.returncode != 0:
            return failed("counterexample replay", errors)
        replay = completed.stdout + completed.stderr
        if "trail ends after" not in replay or re.search(r"trail file error|no trail file|cannot find", replay, re.I):
            return finish("error", "counterexample replay did not finish successfully", errors)
        return finish("counterexample", f"replayed model-level {violation[1]}", errors)

    if "Full statespace search for:" not in output or re.search(
            r"bitstate|hash.compact|search (?:not completed|incomplete|aborted|interrupted)", output, re.I):
        return finish("unknown", "search did not report completed exact state storage", errors)
    if not re.search(r"assertion violations\s+\+", output):
        return finish("unknown", "assertion checking was not enabled", errors)
    if claim is None:
        if not re.search(r"invalid end states\s+\+", output):
            return finish("unknown", "invalid-end-state checking was not enabled", errors)
    # SPIN warns when -N names the sole claim; the summary above must still name
    # exactly the requested claim. Any other warning conservatively blocks proof.
    diagnostics = re.sub(r"warning: only one claim defined, -N ignored\s*", "", output, flags=re.I)
    # Do not mistake a claim/process identifier such as no_error, or an unexecuted
    # statement in the unreached-state listing, for a tool diagnostic.
    if re.search(r"^\s*(?:(?:pan|spin)(?::\d+)?:\s*)?"
                 r"(?:warning|error|fatal|aborted|interrupted)\b", diagnostics, re.I | re.M):
        return finish("unknown", "unresolved verifier diagnostic; no complete proof", errors)
    return finish("proved", "completed exact check of the supplied finite model and selected property", 0)
