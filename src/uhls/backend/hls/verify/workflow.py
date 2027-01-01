"""Fresh finite hierarchy proofs with evidence and checked RTL publication."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Literal

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.uhir import UHIRDesign, format_uhir
from uhls.backend.hls.uglir import format_uglir, lower_fsm_to_uglir

from .hierarchy import export_hierarchical_stream_model
from .spin import verify_spin


@dataclass(frozen=True)
class HierarchyVerificationResult:
    status: Literal["proved", "counterexample", "unknown", "unsupported", "error"]
    reason: str
    directory: Path
    report: dict


_SCOPE = (
    "One reset-free invocation of the supported finite communication model, "
    "with conditional completion under the recorded fair environment. "
    "RTL lowering and external primitive HDL remain trusted; this is not an RTL "
    "equivalence or payload-correctness proof. The RTL hash covers generated text "
    "only; the effective library hash does not hash external HDL collateral. "
    "Imported stream-model identities separately bind packaged and selected link HDL assets "
    "by content, rechecked before reporting success or publishing RTL."
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_text(value) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _check_imported_assets(identities: dict, target: Path | None = None) -> None:
    """Reject package changes during a proof; receipts do not lock future files."""
    for identity in identities.values():
        for asset in identity["assets"] + identity.get("linked_assets", []):
            path = Path(asset["path"])
            if target is not None and target.resolve() == path:
                raise ValueError(f"RTL output cannot replace an imported stream HDL asset: '{path}'")
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as error:
                raise ValueError(f"imported stream HDL asset is no longer available: '{path}'") from error
            if actual != asset["sha256"]:
                raise ValueError(f"imported stream HDL asset changed during verification: '{path}'")


def _protect_evidence(target: Path, parent: Path) -> None:
    """Never publish over this workflow's current or prior evidence bundles."""
    for ancestor in target.parents:
        if ancestor.parent == parent and ancestor.name.startswith("run-"):
            raise ValueError("RTL output cannot be inside a verification run directory")
    if target == parent:
        raise ValueError("RTL output cannot replace the verification output directory")


def _stage_text(target: Path, text: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, filename = tempfile.mkstemp(prefix=f".{target.name}.verify-", dir=target.parent)
    staged = Path(filename)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            staged.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return staged


def _backup_target(target: Path) -> Path | None:
    """Keep a restorable sibling copy, preserving a symlink rather than its referent."""
    try:
        mode = target.lstat().st_mode
    except FileNotFoundError:
        return None
    if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
        raise ValueError("RTL output must be a regular file or symlink")
    descriptor, filename = tempfile.mkstemp(prefix=f".{target.name}.verify-backup-", dir=target.parent)
    os.close(descriptor)
    backup = Path(filename)
    try:
        if stat.S_ISLNK(mode):
            backup.unlink()
            backup.symlink_to(os.readlink(target))
        else:
            shutil.copy2(target, backup)
    except BaseException:
        try:
            backup.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return backup


def verify_hierarchy(
    design: UHIRDesign, *, component_library: dict | None, output_dir: Path,
    spin: str = "spin", cc: str = "cc", timeout: float = 30,
    max_depth: int = 100000, memory_mb: int = 256,
    rtl_output: Path | None = None, hdl: str = "verilog", reset: str = "sync+active_hi",
) -> HierarchyVerificationResult:
    """Check both exact properties, retaining a fresh ``run-*`` evidence bundle.

    The canonical FSM and effective library mapping are snapshotted once. There
    is no receipt reuse. A requested RTL output is atomically replaced only
    after both properties pass and the regenerated composition matches the
    model's recorded graph. A failed final receipt publication restores the old
    output; a failed restoration is reported explicitly with its backup path.
    The two file replacements are not a crash-atomic multi-file transaction.
    Invalid limits raise ``ValueError`` before creating a run. Failure to create
    the evidence directory or write its final report raises ``OSError``.
    """
    try:
        valid_timeout = math.isfinite(timeout) and timeout > 0
    except (TypeError, ValueError):
        valid_timeout = False
    if not valid_timeout:
        raise ValueError("timeout must be finite and positive")
    for label, value in (("max_depth", max_depth), ("memory_mb", memory_mb)):
        if type(value) is not int or not 1 <= value <= 2**31 - 1:
            raise ValueError(f"{label} must be a positive signed 32-bit integer")
    parent = Path(output_dir).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    target = Path(rtl_output).absolute() if rtl_output is not None else None
    report = {
        "version": 1, "directory": str(directory), "environment": "fair", "scope": _SCOPE,
        "input_identity": "canonical formatted FSM and effective component-library mapping",
        "hashes": {}, "checks": {"safety": None, "completion": None}, "artifacts": {},
        "limits": {"timeout_seconds_per_command": timeout, "max_depth": max_depth, "memory_mb": memory_mb},
        "tools": {"spin": str(spin), "cc": str(cc)},
        "requested_output": str(target) if target is not None else None,
        "rtl": {"path": str(target) if target is not None else None, "published": False,
                "hdl": hdl, "reset": reset, "sha256": None},
    }

    def finish(status, reason):
        report.update(status=status, reason=reason)
        (directory / "report.json").write_text(_json_text(report), encoding="utf-8")
        return HierarchyVerificationResult(status, reason, directory, report)

    def save(key, filename, text):
        (directory / filename).write_text(text, encoding="utf-8")
        report["artifacts"][key] = filename

    try:
        if target is not None:
            _protect_evidence(target.resolve(), parent)
        frozen_design, frozen_library = deepcopy(design), deepcopy(component_library or {})
        source_text = format_uhir(frozen_design)
        library_text = _json_text({"components": frozen_library})
        save("input", "input.fsm.uhir", source_text)
        save("component_library", "component_library.json", library_text)
        report["hashes"].update(fsm_sha256=_digest(source_text), component_library_sha256=_digest(library_text))
    except ValueError as error:
        # A destination collision is a workflow configuration error, not a
        # statement about whether the source falls inside the proof profile.
        return finish("error", f"could not snapshot verification inputs: {error}")
    except (TypeError, OSError) as error:
        return finish("error", f"could not snapshot verification inputs: {error}")

    if target is not None and reset not in {"sync+active_hi", "sync+active_lo"}:
        return finish("error", "checked hierarchy RTL currently requires synchronous reset "
                      "(sync+active_hi or sync+active_lo)")

    try:
        model = export_hierarchical_stream_model(frozen_design, component_library=frozen_library, environment="fair")
    except ValueError as error:
        return finish("unsupported", str(error))
    except Exception as error:
        return finish("error", f"communication-model extraction failed: {error}")
    try:
        save("model", "model.pml", model.promela)
        save("model_metadata", "model.json", _json_text(model.metadata))
    except (ValueError, TypeError, OSError) as error:
        return finish("error", f"could not retain the extracted model: {error}")
    report["hashes"]["model_sha256"] = _digest(model.promela)
    report["profile"] = model.metadata.get("profile")
    report["imported_stream_models"] = deepcopy(model.metadata.get("imported_stream_models", {}))

    # Keep both the model's graph and the graph which will be rendered tied to
    # this invocation's snapshots. Even an integrity failure does not suppress
    # either requested model-property check after successful extraction.
    hardware, integrity_error = None, None
    try:
        hardware = lower_fsm_to_uglir(frozen_design, component_library=frozen_library)
        glue_text = format_uglir(hardware)
        save("uglir", "design.uglir", glue_text)
        report["hashes"]["uglir_sha256"] = _digest(glue_text)
        for field in ("fsm_sha256", "model_sha256", "uglir_sha256"):
            if model.metadata.get(field) != report["hashes"][field]:
                raise ValueError(f"extracted model {field} does not match the retained synthesis artifacts")
    except Exception as error:
        integrity_error = f"composition identity check failed: {error}"

    for property_name, claim in (("safety", None), ("completion", "completion")):
        try:
            result = verify_spin(model.promela, output_dir=directory / property_name, claim=claim,
                                 spin=spin, cc=cc, timeout=timeout, max_depth=max_depth, memory_mb=memory_mb)
            if result.status not in {"proved", "counterexample", "unknown", "error"}:
                raise ValueError(f"unrecognized adapter result '{result.status}'")
            report["checks"][property_name] = {
                "status": result.status, "reason": result.reason,
                "directory": str(result.directory), "errors": result.errors,
            }
        except Exception as error:
            report["checks"][property_name] = {
                "status": "error", "reason": f"verification adapter failed: {error}",
                "directory": None, "errors": None,
            }

    try:
        _check_imported_assets(report["imported_stream_models"], target)
    except ValueError as error:
        integrity_error = str(error)
    if integrity_error is not None:
        return finish("error", integrity_error)
    for status in ("counterexample", "error", "unknown"):
        failed = [name for name, result in report["checks"].items() if result["status"] == status]
        if failed:
            return finish(status, "; ".join(f"{name}: {report['checks'][name]['reason']}" for name in failed))
    reason = "safety and conditional completion proved by completed exact checks of the finite communication model"
    if target is None:
        return finish("proved", reason)

    staged = staged_report = backup = None
    rtl_replaced = rollback_failed = False
    try:
        rtl = lower_uglir_to_rtl(hardware, hdl, reset=reset)
        staged = _stage_text(target, rtl)
        report["rtl"].update(sha256=_digest(rtl), published=False)
        finish("proved", reason + "; RTL publication is pending")
        final_report = deepcopy(report)
        final_report["reason"] = reason
        final_report["rtl"]["published"] = True
        staged_report = _stage_text(directory / "report.json", _json_text(final_report))
        backup = _backup_target(target)
        _check_imported_assets(report["imported_stream_models"], target)
        os.replace(staged, target)
        staged = None
        rtl_replaced = True
        # A concurrent reader can only see published=true after the new RTL is
        # installed. If this second replacement fails, restore the prior output.
        os.replace(staged_report, directory / "report.json")
        staged_report = None
        return HierarchyVerificationResult("proved", reason, directory, final_report)
    except Exception as error:
        report["rtl"]["published"] = False
        failure = f"RTL rendering or publication failed: {error}"
        if rtl_replaced:
            try:
                if backup is None:
                    target.unlink()
                else:
                    os.replace(backup, target)
                    backup = None
                report["rtl"]["rollback"] = {"status": "restored"}
            except Exception as rollback_error:
                rollback_failed = True
                report["rtl"]["rollback"] = {
                    "status": "failed", "reason": str(rollback_error),
                    "backup": str(backup) if backup is not None else None,
                }
                failure += f"; rollback failed: {rollback_error}; RTL output may have changed"
                if backup is not None:
                    failure += f"; original output backup retained at {backup}"
        return finish("error", failure)
    finally:
        # Cleanup must not convert a completed publication into an error. Keep
        # the original-output backup if restoration failed so it can be recovered.
        for leftover in (staged, staged_report, None if rollback_failed else backup):
            if leftover is None:
                continue
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass
