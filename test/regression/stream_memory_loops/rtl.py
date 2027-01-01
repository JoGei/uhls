#!/usr/bin/env python3
"""Run retained memory/stream-loop RTL with protocol-preserving test stall gates."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.streams import stream_endpoint
from uhls.backend.hls.uglir import (
    UGLIRAssign, UGLIRAttach, UGLIRPort, UGLIRResource, UGLIRSeqBlock, UGLIRSeqUpdate,
    format_uglir, parse_uglir, validate_uglir_for_rtl,
)
from test.regression.local_streams.run import synthesize
from test.regression.stream_memory_loops.cases import cases


def instrument(design, fsm, *, observe_child=True):
    """Observe the physical FIFO and loop carries; gate four exact boundaries.

    Permissions may delay a valid offer. Once exposed, an RTL sticky-open bit
    preserves the offer until acceptance. Ready and valid are masked together,
    so neither connected participant observes a transfer hidden from the other.
    These gates belong to simulation instrumentation, not the proof artifact.
    """
    from uhls.backend.hls.streams import bounded_stream_loop_contracts

    design = deepcopy(design)
    definitions = {module.name: module for module in design.modules}
    instances = {resource.value: resource.id for resource in design.resources if resource.kind == "inst"}
    parent, child = instances["uhls_fn_memory_loop"], instances["uhls_fn_consume"]
    if len(instances) != 2 or (len(definitions) != 2 if observe_child else len(definitions) not in {1, 2}):
        raise AssertionError("fixture must keep one parent and one child instance")
    fifo = [resource for resource in design.resources if resource.value.startswith("local_fifo<")]
    if len(fifo) != 1 or "depth=1" not in fifo[0].value:
        raise AssertionError("fixture must keep one physical depth-one local FIFO")

    def tap(name, signal, type_name="i1"):
        design.outputs.append(UGLIRPort("output", name, type_name))
        design.assigns.append(UGLIRAssign(name, signal))

    gate_rows = []
    for label, instance, valid, ready, data, producer_inside in (
        ("request", child, "req_valid", "req_ready", None, False),
        ("response", child, "resp_valid", "resp_ready", "result", True),
        ("push", parent, stream_endpoint("q.writer") + "_valid", stream_endpoint("q.writer") + "_ready",
         stream_endpoint("q.writer") + "_data", True),
        ("pop", child, "stream_input_valid", "stream_input_ready", "stream_input_data", False),
    ):
        attached = {item.port: item.signal for item in design.attachments if item.instance == instance}
        old = {"valid": attached[valid], "ready": attached[ready]}
        local = {kind: f"test_{label}_{kind}" for kind in old}
        for signal in local.values():
            design.resources.append(UGLIRResource("net", signal, "i1"))
        replacement = {valid: local["valid"], ready: local["ready"]}
        design.attachments = [replace(item, signal=replacement[item.port])
                              if item.instance == instance and item.port in replacement else item
                              for item in design.attachments]
        source, downstream = (local, old) if producer_inside else (old, local)
        permit, opened, allow = f"permit_{label}", f"test_{label}_open_q", f"test_{label}_allow"
        design.inputs.append(UGLIRPort("input", permit, "i1"))
        design.resources.extend((UGLIRResource("reg", opened, "i1"), UGLIRResource("net", allow, "i1")))
        design.assigns.extend((
            UGLIRAssign(allow, f"!rst & ({opened} | {permit})"),
            UGLIRAssign(downstream["valid"], f"{source['valid']} & {allow}"),
            UGLIRAssign(source["ready"], f"{downstream['ready']} & {allow}"),
        ))
        design.seq_blocks.append(UGLIRSeqBlock("clk", "rst", [UGLIRSeqUpdate(opened, "false")],
                                              [UGLIRSeqUpdate(opened, f"{downstream['valid']} & !{downstream['ready']}")]))
        for prefix, signals in (("s", source), ("d", downstream)):
            for kind, suffix in (("valid", "v"), ("ready", "r")):
                tap(f"tap_{label}_{prefix}{suffix}", signals[kind])
        tap(f"tap_{label}_data", attached[data] if data is not None else "0:u32", "u32")
        gate_rows.append(f'Gate{{"{label}", &d.{permit}, &d.tap_{label}_sv, &d.tap_{label}_sr, '
                         f'&d.tap_{label}_dv, &d.tap_{label}_dr, &d.tap_{label}_data}}')

    def fifo_signal(role):
        found = [resource.id for resource in design.resources
                 if resource.id.startswith(f"local_fifo_0_{role}_") and resource.kind in {"reg", "net"}]
        if len(found) != 1:
            raise AssertionError(f"missing or ambiguous FIFO {role} signal")
        return found[0]

    tap("tap_count", fifo_signal("count"), "u1")
    tap("tap_fifo_push", fifo_signal("push"))
    tap("tap_fifo_pop", fifo_signal("pop"))
    contracts = bounded_stream_loop_contracts(fsm)
    if observe_child and (len(contracts) != 2 or {item.kind for item in contracts.values()} != {"producer", "consumer"}):
        raise AssertionError("fixture must retain one producer and one consumer loop")
    producer = next(item for item in contracts.values() if item.kind == "producer")
    nodes = {node.id: node for region in fsm.regions for node in region.nodes}
    if observe_child:
        contract = next(item for item in contracts.values() if item.kind == "consumer")
        definition = definitions["uhls_fn_consume"]
        for name, node_id in (("index", contract.induction_id), ("total", contract.accumulator_id)):
            signal = nodes[node_id].attributes["result_register"] + "_q"
            if not any(resource.kind == "reg" and resource.id == signal for resource in definition.resources):
                raise AssertionError(f"missing retained loop carry {signal}")
            definition.outputs.append(UGLIRPort("output", f"test_{name}", "u32"))
            definition.assigns.append(UGLIRAssign(f"test_{name}", signal))
            design.outputs.append(UGLIRPort("output", f"tap_{name}", "u32"))
            design.attachments.append(UGLIRAttach(child, f"test_{name}", f"tap_{name}"))
    definition = definitions["uhls_fn_memory_loop"]
    signal = nodes[producer.induction_id].attributes["result_register"] + "_q"
    if not any(resource.kind == "reg" and resource.id == signal for resource in definition.resources):
        raise AssertionError("missing producer induction carry")
    definition.outputs.append(UGLIRPort("output", "test_producer_index", "u32"))
    definition.assigns.append(UGLIRAssign("test_producer_index", signal))
    design.outputs.append(UGLIRPort("output", "tap_producer_index", "u32"))
    design.attachments.append(UGLIRAttach(parent, "test_producer_index", "tap_producer_index"))
    validate_uglir_for_rtl(design)
    if parse_uglir(format_uglir(design)) != design:
        raise AssertionError("instrumented memory/stream-loop hierarchy did not round-trip")
    return design, ",\n            ".join(gate_rows)


def run_case(case, output: Path, *, algorithm="asap", encoding="binary", reset="sync+active_hi"):
    """Retain every source/IR/RTL/build artifact and return the executed bench output."""
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = output / "source.uir"
    source.write_text(case.source)
    fsm, canonical, library = synthesize(source, output, algorithm=algorithm, encoding=encoding)
    if sum(node.opcode == "loop" for region in fsm.regions for node in region.nodes) != 2:
        raise AssertionError("producer or consumer loop was flattened or duplicated")
    if sum(node.opcode == "pop" for region in fsm.regions for node in region.nodes) != 1:
        raise AssertionError("dynamic loop iterations were unrolled into separate pops")
    if sum(node.opcode == "load" for region in fsm.regions for node in region.nodes) != 1:
        raise AssertionError("dynamic producer loop was unrolled into separate loads")
    return run_design(case, output, fsm, canonical, library, algorithm=algorithm, encoding=encoding, reset=reset)


def run_design(case, output: Path, fsm, canonical, library, *, algorithm="asap", encoding="binary",
               reset="sync+active_hi", observe_child=True):
    """Run the shared memory scoreboard against an already compiled hierarchy.

    Opaque callable tests disable child-internal taps on both compared graphs;
    all physical call, stream, memory, FIFO and parent carry checks remain.
    """
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    design, gates = instrument(canonical, fsm, observe_child=observe_child)
    (output / "instrumented.uglir").write_text(format_uglir(design))
    rtl = output / "instrumented.v"
    rtl.write_text(lower_uglir_to_rtl(design, "verilog", reset=reset))
    harness = Path(__file__).with_name("bench.cpp").read_text().replace("_GATES_", gates)
    harness = harness.replace("_BOUND_", str(case.bound)).replace("_PUSH_COUNT_", str(case.expected_push_count))
    harness = harness.replace("_COMPLETE_", "true" if case.expected_completion else "false")
    harness = harness.replace("_RESET_ACTIVE_", "1" if reset == "sync+active_hi" else "0")
    harness = f"#define OBSERVE_CHILD_INTERNALS {int(observe_child)}\n" + harness
    bench = output / "bench.cpp"
    bench.write_text(harness)
    assets = _collect_verilog_support_assets(design, library, ROOT / "src/uhls/backend/hls/impl/generic")
    command = ["verilator", "--cc", "--exe", "--build", "--top-module", design.name,
               "--Mdir", str(output / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
               "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(bench),
               *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines]]
    built = subprocess.run(command, cwd=output, capture_output=True, text=True, timeout=120)
    (output / "build.log").write_text(built.stdout + built.stderr)
    if built.returncode:
        raise AssertionError(f"memory/stream-loop RTL build failed: {output / 'build.log'}")
    run = subprocess.run([str(output / "obj_dir" / f"V{design.name}")], cwd=output,
                         capture_output=True, text=True, timeout=30)
    (output / "stdout.txt").write_text(run.stdout)
    (output / "stderr.txt").write_text(run.stderr)
    (output / "run.json").write_text(json.dumps({
        "case": case.name, "algorithm": algorithm, "encoding": encoding, "reset": reset,
        "returncode": run.returncode, "instrumented": True, "observe_child_internals": observe_child,
        "scope": "finite RTL simulation with four protocol-preserving stall gates; not a deadlock proof",
    }, indent=2) + "\n")
    if run.returncode:
        raise AssertionError(f"{case.name}/{algorithm}/{encoding}/{reset}: {run.stderr}; evidence: {output}")
    if "memory stream loop checks passed" not in run.stdout:
        raise AssertionError(f"memory/stream-loop harness did not finish: {output}")
    return run.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "stream_memory_loops_build/rtl")
    parser.add_argument("--case", choices=tuple(cases()), default="four")
    parser.add_argument("--algorithm", choices=("asap", "alap"), default="asap")
    parser.add_argument("--encoding", choices=("binary", "one_hot"), default="binary")
    parser.add_argument("--reset", choices=("sync+active_hi", "sync+active_lo"), default="sync+active_hi")
    args = parser.parse_args()
    print(run_case(cases()[args.case], args.output, algorithm=args.algorithm, encoding=args.encoding, reset=args.reset), end="")


if __name__ == "__main__":
    main()
