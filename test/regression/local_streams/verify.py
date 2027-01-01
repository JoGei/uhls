#!/usr/bin/env python3
"""Check local FIFO hierarchy with SPIN and optional exact eager RTL traces."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.uglir import UGLIRAssign, UGLIRAttach, UGLIRPort
from uhls.backend.hls.verify import verify_spin

from test.regression.local_streams.run import synthesize


FIXTURES = Path(__file__).parent
CONFIGURATIONS = (("asap", "binary"), ("alap", "one_hot"))


@dataclass(frozen=True)
class ProofCase:
    name: str
    source: str
    completion: str = "proved"
    blocked_occupancy: int | None = None


def cases() -> dict[str, ProofCase]:
    """Derive deliberate failures from the actual checked synthesis fixtures."""
    local = (FIXTURES / "local_fifo.uir").read_text()
    pair = (FIXTURES / "fork_pair.uir").read_text()
    memory = (FIXTURES / "memory_to_child.uir").read_text()
    nested = """func fork_pair(value:u8) -> u8
block entry:
    result:u8 = call owning_pair(value)
    ret result

""" + pair.replace("func fork_pair(", "func owning_pair(", 1)
    sequential = memory.replace("    worker:task<u32> = fork consume(tokens, start, bias)\n", "")
    sequential = sequential.replace("result:u32 = join worker", "result:u32 = call consume(tokens, start, bias)")
    early_join = memory.replace("    result:u32 = join worker\n", "")
    early_join = early_join.replace("    a:u32 = load memory", "    result:u32 = join worker\n    a:u32 = load memory", 1)
    residual = """func local_fifo(value:u8) -> u8
local tokens:stream<u8> depth=1
block entry:
    push tokens, value
    ret value
"""
    result = (
        ProofCase("local_fifo", local),
        ProofCase("fork_pair", pair),
        ProofCase("nested_owner", nested),
        ProofCase("memory_to_child", memory),
        ProofCase("sequential_depth4", sequential.replace("depth=1", "depth=4", 1)),
        ProofCase("sequential_depth1", sequential, "counterexample", 1),
        ProofCase("early_join", early_join, "counterexample", 0),
        ProofCase("insufficient_depth2", local.replace("depth=3", "depth=2", 1), "counterexample", 2),
        ProofCase("residual", residual, "counterexample", 1),
    )
    return {case.name: case for case in result}


def trace_rows(text: str, width: int) -> list[tuple[int, ...]]:
    """Read actual printf output, ignoring SPIN's printed source statements."""
    rows = []
    for line in text.splitlines():
        if "HIER_EDGE " not in line:
            continue
        fields = line.split("HIER_EDGE ", 1)[1].split()
        try:
            values = tuple(int(field) for field in fields)
        except ValueError:
            continue
        if len(values) == width:
            rows.append(values)
    return rows


def _export(fsm, library, environment):
    from uhls.backend.hls.verify import export_hierarchical_stream_model

    return export_hierarchical_stream_model(fsm, component_library=library, environment=environment)


def check_case(case: ProofCase, output: Path, *, algorithm="asap", encoding="binary",
               spin="spin", cc="cc", timeout=60, memory_mb=512):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = output / "source.uir"
    source.write_text(case.source)
    fsm, design, library = synthesize(source, output, algorithm=algorithm, encoding=encoding)
    model = _export(fsm, library, "fair")
    (output / "model.pml").write_text(model.promela)
    (output / "model.json").write_text(json.dumps(model.metadata, indent=2) + "\n")
    safety = verify_spin(model.promela, output_dir=output, spin=spin, cc=cc,
                         timeout=timeout, memory_mb=memory_mb)
    completion = verify_spin(model.promela, output_dir=output, spin=spin, cc=cc,
                             claim="completion", timeout=timeout, memory_mb=memory_mb)
    summary = {"case": case.name, "algorithm": algorithm, "encoding": encoding,
               "safety": {"status": safety.status, "reason": safety.reason, "directory": str(safety.directory)},
               "completion": {"status": completion.status, "reason": completion.reason,
                              "expected": case.completion, "directory": str(completion.directory)}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if safety.status != "proved" or completion.status != case.completion:
        raise RuntimeError(f"{case.name}: safety={safety.status} ({safety.reason}); "
                           f"completion={completion.status} ({completion.reason}); expected {case.completion}")
    if case.completion == "counterexample":
        replay = (completion.directory / "replay.stdout").read_text()
        if "START OF CYCLE" not in replay:
            raise RuntimeError(f"{case.name}: completion failure lacks a replayed liveness cycle")
        trace = model.metadata["trace"]
        rows = trace_rows(replay, len(trace))
        counts = [index for index, item in enumerate(trace) if "local_fifo_" in item["signal"]
                  and "count" in item["signal"]]
        if not rows or len(counts) != 1 or rows[-1][counts[0]] != case.blocked_occupancy:
            raise RuntimeError(f"{case.name}: replay does not reach the expected blocked FIFO occupancy")
    print(f"{case.name} {algorithm}/{encoding}: safety={safety.status}, completion={completion.status}", flush=True)
    return fsm, design, library, model, safety, completion


def compare_eager_rtl(case: ProofCase, fsm, design, library, output: Path, *, spin="spin", external_only=False,
                      simulation_steps=100000):
    """Compare reset-free edges, optionally restricting taps to composition signals."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = _export(fsm, library, "eager")
    model_path = output / "model.pml"
    model_path.write_text(model.promela)
    (output / "model.json").write_text(json.dumps(model.metadata, indent=2) + "\n")
    executable = shutil.which(spin)
    if executable is None:
        raise RuntimeError(f"SPIN unavailable: {spin}")
    simulation = subprocess.run([str(Path(executable).absolute()), f"-u{simulation_steps}", str(model_path)], cwd=output,
                                capture_output=True, text=True, timeout=30)
    (output / "model_trace.txt").write_text(simulation.stdout)
    (output / "model_trace.stderr").write_text(simulation.stderr)
    if simulation.returncode:
        raise RuntimeError(f"SPIN trace simulation failed: {simulation.stderr}")

    instrumented = deepcopy(design)
    reserved = {item.name for item in (*design.inputs, *design.outputs, *design.constants)}
    reserved.update(item.id for item in design.resources)
    definitions = {module.name: module for module in instrumented.modules}
    instances = {resource.id: resource.value for resource in instrumented.resources if resource.kind == "inst"}
    for module in definitions.values():
        reserved.update(item.name for item in (*module.inputs, *module.outputs, *module.constants))
        reserved.update(item.id for item in module.resources)
    trace = model.metadata["trace"]
    selected = [index for index, item in enumerate(trace) if not external_only or "instance" not in item]
    selected_trace = [trace[index] for index in selected]
    taps = []
    for index, item in enumerate(selected_trace):
        tap = f"proof_tap_{index}"
        while tap in reserved:
            tap += "_"
        reserved.add(tap)
        taps.append(tap)
        instrumented.outputs.append(UGLIRPort("output", tap, item["type"]))
        if "instance" in item:
            instance = item["instance"]
            module_name = instances.get(instance)
            definition = definitions.get(module_name)
            if definition is None or sum(value == module_name for value in instances.values()) != 1:
                raise RuntimeError("internal proof taps require one dedicated generated child instance")
            definition.outputs.append(UGLIRPort("output", tap, item["type"]))
            definition.assigns.append(UGLIRAssign(tap, item["local_signal"]))
            instrumented.attachments.append(UGLIRAttach(instance, tap, tap))
        else:
            instrumented.assigns.append(UGLIRAssign(tap, item["signal"]))
    rtl = output / "design.v"
    rtl.write_text(lower_uglir_to_rtl(instrumented, "verilog"))
    harness = output / "bench.cpp"
    harness.write_text(_trace_bench(design, model.metadata, taps, case.completion == "proved"))
    assets = _collect_verilog_support_assets(instrumented, library, ROOT / "src/uhls/backend/hls/impl/generic")
    command = ["verilator", "--cc", "--exe", "--build", "--top-module", design.name,
               "--Mdir", str(output / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
               "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(harness),
               *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines]]
    built = subprocess.run(command, cwd=output, capture_output=True, text=True, timeout=120)
    (output / "build.log").write_text(built.stdout + built.stderr)
    if built.returncode:
        raise RuntimeError(f"Verilator build failed; see {output / 'build.log'}")
    observed = subprocess.run([str(output / "obj_dir" / f"V{design.name}")], cwd=output,
                              capture_output=True, text=True, timeout=30)
    (output / "rtl_trace.txt").write_text(observed.stdout)
    (output / "rtl_trace.stderr").write_text(observed.stderr)
    if observed.returncode:
        raise RuntimeError(f"RTL trace failed: {observed.stderr}")
    width = len(taps)
    expected = [tuple(row[index] for index in selected) for row in trace_rows(simulation.stdout, len(trace))]
    actual = trace_rows(observed.stdout, width)
    if not actual or len(expected) < len(actual):
        raise RuntimeError("model/RTL trace missing committed edges")
    # Failed cases stutter forever; compare the complete finite RTL observation
    # prefix. Their liveness counterexample is checked separately above.
    if case.completion == "proved" and len(expected) != len(actual):
        raise RuntimeError(f"model/RTL retirement differs: {len(expected)} vs {len(actual)} edges")
    for edge, (wanted, received) in enumerate(zip(expected, actual)):
        if wanted != received:
            changes = [f"{selected_trace[i]['name']} model={wanted[i]} RTL={received[i]}"
                       for i in range(width) if wanted[i] != received[i]]
            raise RuntimeError(f"{case.name} edge {edge}: " + "; ".join(changes))
    (output / "trace_comparison.json").write_text(json.dumps({
        "case": case.name, "edges": len(actual), "fields": selected_trace,
        "scope": ("external" if external_only else "all") + " eager pre-edge control/handshake observations from dispatch through retirement or finite blocked prefix",
        "matched": True,
    }, indent=2) + "\n")
    print(f"{case.name}: {len(actual)} eager model/RTL edges agree", flush=True)
    return len(actual)


def _trace_bench(design, metadata, taps, completes):
    streams = metadata["environment"]["external_streams"]
    memories = metadata["environment"]["memory_ports"]
    declarations, drive, sample, commit = [], [], [], []
    for index, stream in enumerate(streams):
        port = stream["port"]
        declarations.append(f"unsigned remaining{index} = {stream['count']};")
        if stream["direction"] == "in":
            drive.extend((f"d.{port}_valid = accepted && remaining{index} > 0;", f"d.{port}_data = 0;"))
        else:
            drive.append(f"d.{port}_ready = 1;")
        sample.append(f"bool stream{index} = d.{port}_valid && d.{port}_ready;")
        commit.append(f"if (stream{index}) {{ check(remaining{index} > 0, \"extra stream transfer\"); --remaining{index}; }}")
    fast = []
    for index, memory in enumerate(memories):
        port = memory["port"]
        declarations.append(f"bool pending{index} = false;")
        drive.extend((f"d.{port}_req_ready = !pending{index};", f"d.{port}_resp_valid = pending{index};",
                      f"d.{port}_rdata = 0;"))
        fast.append(f"if (d.{port}_req_valid && d.{port}_req_ready) d.{port}_resp_valid = 1;")
        sample.extend((f"bool req{index} = d.{port}_req_valid && d.{port}_req_ready;",
                       f"bool resp{index} = d.{port}_resp_valid && d.{port}_resp_ready;",
                       f"check(!req{index} || !pending{index}, \"memory capacity exceeded\");",
                       f"check(!resp{index} || pending{index} || req{index}, \"unsolicited memory response\");"))
        commit.append(f"pending{index} = (pending{index} || req{index}) && !resp{index};")
    initialize = "\n        ".join(f"d.{port.name} = 0;" for port in design.inputs)
    trace = 'std::cout << "HIER_EDGE"' + ''.join(f' << " " << static_cast<unsigned long long>(d.{tap})' for tap in taps) + ' << "\\n";'
    return """#include "V_TOP_.h"
#include "verilated.h"
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    V_TOP_ d;
    unsigned cycle = 0;
    auto check = [&](bool okay, const char *why) {
        if (!okay) throw std::runtime_error("edge " + std::to_string(cycle) + ": " + why);
    };
    auto settle = [&]() { d.clk = 0; d.eval(); };
    auto edge = [&]() { d.clk = 1; d.eval(); d.clk = 0; d.eval(); };
    try {
        _INITIALIZE_
        d.rst = 1; settle(); edge(); edge(); d.rst = 0;
        bool accepted = false, retired = false;
        _DECLARATIONS_
        for (cycle = 0; cycle < _LIMIT_; ++cycle) {
            d.req_valid = !accepted; d.resp_ready = 1;
            _DRIVE_
            settle();
            _FAST_
            settle();
            bool request = d.req_valid && d.req_ready;
            bool response = d.resp_valid && d.resp_ready;
            check(!request || !accepted, "duplicate root admission");
            check(!response || accepted, "unsolicited root response");
            _SAMPLE_
            _TRACE_
            edge();
            accepted = accepted || request;
            _COMMIT_
            if (response) { retired = true; break; }
        }
        check(retired == _COMPLETES_, "unexpected root completion status");
        d.final(); std::cout << "hierarchical stream trace checks passed\\n";
    } catch (const std::exception &error) { std::cerr << error.what() << "\\n"; return 1; }
}
""".replace("_TOP_", design.name).replace("_INITIALIZE_", initialize).replace(
        "_DECLARATIONS_", "\n        ".join(declarations)).replace("_DRIVE_", "\n            ".join(drive)).replace(
        "_FAST_", "\n            ".join(fast)).replace("_SAMPLE_", "\n            ".join(sample)).replace(
        "_TRACE_", trace).replace("_COMMIT_", "\n            ".join(commit)).replace(
        "_LIMIT_", "4096" if completes else "256").replace("_COMPLETES_", "true" if completes else "false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "local_streams_proof_build")
    parser.add_argument("--spin", default=os.environ.get("UHLS_SPIN", "spin"))
    parser.add_argument("--cc", default=os.environ.get("UHLS_CC", "cc"))
    parser.add_argument("--case", action="append", choices=tuple(cases()))
    parser.add_argument("--rtl", action="store_true", help="compare every eager model/RTL edge; requires Verilator")
    args = parser.parse_args()
    for name, case in cases().items():
        if args.case and name not in args.case:
            continue
        configurations = CONFIGURATIONS if case.completion == "proved" else CONFIGURATIONS[:1]
        for algorithm, encoding in configurations:
            output = args.output / name / f"{algorithm}-{encoding}"
            fsm, design, library, *_ = check_case(case, output, algorithm=algorithm, encoding=encoding,
                                                 spin=args.spin, cc=args.cc)
            if args.rtl:
                compare_eager_rtl(case, fsm, design, library, output / "eager", spin=args.spin)
    print(f"Local FIFO hierarchy finite-model checks completed. Evidence: {args.output}")


if __name__ == "__main__":
    main()
