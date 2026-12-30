"""Physical multiport join scoreboard and protocol-preserving stall gates."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import re
import subprocess

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.streams import stream_endpoint
from uhls.backend.hls.uglir import (
    UGLIRAssign, UGLIRPort, UGLIRResource, UGLIRSeqBlock, UGLIRSeqUpdate,
    format_uglir, parse_uglir, validate_uglir_for_rtl,
)
from test.regression.stream_library.run import ROOT, GENERIC


def instrument(canonical, case):
    design = deepcopy(canonical)
    instances = {resource.value: resource.id for resource in design.resources if resource.kind == "inst"}
    if set(instances) != {"uhls_fn_stream_join", "uhls_fn_joiner"}:
        raise AssertionError("join fixture must retain one parent and one child instance")
    parent, child = instances["uhls_fn_stream_join"], instances["uhls_fn_joiner"]

    def tap(name, signal, type_name="i1"):
        design.outputs.append(UGLIRPort("output", name, type_name))
        design.assigns.append(UGLIRAssign(name, signal))

    rows = []
    boundaries = [("request", child, "req_valid", "req_ready", None, False),
                  ("response", child, "resp_valid", "resp_ready", "result", True)]
    for port in "ABC":
        for operation in ("push", "pop"):
            parent_side = (port != "C") == (operation == "push")
            endpoint = stream_endpoint(f"{port}.{'writer' if operation == 'push' else 'reader'}") if parent_side else f"stream_{port}"
            boundaries.append((port + operation, parent if parent_side else child,
                               endpoint + "_valid", endpoint + "_ready", endpoint + "_data", operation == "push"))
    for label, instance, valid, ready, data, producer_inside in boundaries:
        attached = {item.port: item.signal for item in design.attachments if item.instance == instance}
        old = {"valid": attached[valid], "ready": attached[ready]}
        local = {kind: f"test_{label}_{kind}" for kind in old}
        design.resources.extend(UGLIRResource("net", signal, "i1") for signal in local.values())
        replacement = {valid: local["valid"], ready: local["ready"]}
        design.attachments = [replace(item, signal=replacement[item.port])
                              if item.instance == instance and item.port in replacement else item
                              for item in design.attachments]
        source, downstream = (local, old) if producer_inside else (old, local)
        permit, opened, allow = f"permit_{label}", f"test_{label}_open_q", f"test_{label}_allow"
        design.inputs.append(UGLIRPort("input", permit, "i1"))
        design.resources.extend((UGLIRResource("reg", opened, "i1"), UGLIRResource("net", allow, "i1")))
        design.assigns.extend((UGLIRAssign(allow, f"!rst & ({opened} | {permit})"),
                               UGLIRAssign(downstream["valid"], f"{source['valid']} & {allow}"),
                               UGLIRAssign(source["ready"], f"{downstream['ready']} & {allow}")))
        design.seq_blocks.append(UGLIRSeqBlock("clk", "rst", [UGLIRSeqUpdate(opened, "false")],
                                              [UGLIRSeqUpdate(opened, f"{downstream['valid']} & !{downstream['ready']}")]))
        for prefix, signals in (("s", source), ("d", downstream)):
            for kind, suffix in (("valid", "v"), ("ready", "r")):
                tap(f"tap_{label}_{prefix}{suffix}", signals[kind])
        tap(f"tap_{label}_data", attached[data] if data else "0:u32", "u32")
        rows.append(f'Gate{{"{label}", &d.{permit}, &d.tap_{label}_sv, &d.tap_{label}_sr, '
                    f'&d.tap_{label}_dv, &d.tap_{label}_dr, &d.tap_{label}_data}}')
    found = {}
    for resource in list(design.resources):
        match = re.fullmatch(r"local_fifo<element=u32, depth=(\d+), name=([ABC])>", resource.value)
        if match:
            depth, port = match.groups()
            found[port] = int(depth)
            prefix = resource.id.removesuffix("_metadata")
            for role in ("count", "push", "pop"):
                candidates = [r for r in design.resources if r.kind in {"reg", "net"} and r.id.startswith(prefix + "_" + role + "_")]
                if len(candidates) != 1:
                    raise AssertionError(f"missing physical FIFO {port} {role}")
                signal = candidates[0]
                tap(f"tap_{port}_{role}", signal.id, signal.value)
    if tuple(found.get(port) for port in "ABC") != case.depths:
        raise AssertionError("physical FIFO capacities differ from acceptance fixture")
    validate_uglir_for_rtl(design)
    design = parse_uglir(format_uglir(design))
    return design, ",\n        ".join(rows)


def run_design(case, output: Path, fsm, canonical, library, *, reset="sync+active_hi"):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    design, gates = instrument(canonical, case)
    (output / "instrumented.uglir").write_text(format_uglir(design))
    rtl = output / "instrumented.v"
    rtl.write_text(lower_uglir_to_rtl(design, "verilog", reset=reset))
    harness = Path(__file__).with_name("bench.cpp").read_text()
    replacements = {
        "_GATES_": gates, "_BOUND_": str(case.bound), "_COMPLETE_": str(case.expected_completion).lower(),
        "_SUBTRACT_": str(case.arithmetic == "sub").lower(), "_RESET_ACTIVE_": "1" if reset == "sync+active_hi" else "0",
        "_DEPTHS_": ",".join(map(str, case.depths)), "_PUSHES_": ",".join(map(str, case.accepted.pushes)),
        "_POPS_": ",".join(map(str, case.accepted.pops)),
        "_MEMORIES_": ",".join(map(str, (*case.accepted.loads, case.accepted.stores))),
        "_ACTIONS_": ",".join(f"Action{{{ord(port)-ord('A')},{index}}}" for port, index in case.actions),
        "_ACTION_COUNT_": str(len(case.actions)),
        "_FAILURE_": str({None: 0, "underfed_b": 1, "input_order": 2, "output_full": 3}[case.failure]),
    }
    for old, new in replacements.items():
        harness = harness.replace(old, new)
    bench = output / "bench.cpp"
    bench.write_text(harness)
    assets = _collect_verilog_support_assets(design, library, GENERIC)
    command = ["verilator", "--cc", "--exe", "--build", "--top-module", design.name,
               "--Mdir", str(output / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
               "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(bench),
               *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines]]
    built = subprocess.run(command, cwd=output, capture_output=True, text=True, timeout=120)
    (output / "build.log").write_text(built.stdout + built.stderr)
    if built.returncode:
        raise AssertionError(f"join RTL build failed: {output / 'build.log'}")
    run = subprocess.run([str(output / "obj_dir" / f"V{design.name}")], cwd=output,
                         capture_output=True, text=True, timeout=30)
    (output / "stdout.txt").write_text(run.stdout)
    (output / "stderr.txt").write_text(run.stderr)
    (output / "run.json").write_text(json.dumps({"case": case.name, "reset": reset, "returncode": run.returncode,
        "scope": "finite simulation; eight sticky stall gates, three addressed memory services, no opaque HDL edits"}, indent=2) + "\n")
    if run.returncode or "stream join checks passed" not in run.stdout:
        raise AssertionError(f"{case.name}/{reset}: {run.stderr}; evidence: {output}")
    return run.stdout
