#!/usr/bin/env python3
"""Compare a three-port stream transform as source and relocated callable HDL."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from uhls.backend.hls.lib import export_callable_library
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.verify import export_hierarchical_stream_model, verify_spin
from uhls.middleend.uir import Module, parse_module, verify_module
from test.regression.stream_library.run import (
    CONFIGURATIONS, REPRESENTATIVES, GENERIC, Pair, _fingerprints, _package_library, compile_unit, generic_library,
)
from test.regression.local_streams.verify import ProofCase, compare_eager_rtl, trace_rows
from test.regression.stream_join.cases import cases
from test.regression.stream_join.rtl import run_design


def prepare_pair(case, output: Path, *, algorithm="asap", encoding="binary", package_polarity="active_hi"):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    module = verify_module(parse_module(case.source), require_ssa=True)
    child = Module(functions=[deepcopy(module.get_function("joiner"))])
    parent = Module(functions=[deepcopy(module.get_function("stream_join"))])
    original = output / "original"
    package = original / "package" / "joiner.uhlslib"
    fsm, _, generic = compile_unit(child, original / "child", top="joiner", algorithm=algorithm,
                                   encoding=encoding, library=generic_library())
    exported = export_callable_library(fsm, package, generic, GENERIC, reset=f"sync+{package_polarity}")
    if set(exported["components"]) != {"callable_joiner"}:
        raise AssertionError("join package must contain only the separately compiled child")
    if exported["components"]["callable_joiner"]["callable"]["stream"]["profile"] != "bounded_transform_v1":
        raise AssertionError("join package lacks its multiport transform profile")
    relocated = output / "relocated"
    shutil.copytree(package.parent, relocated, dirs_exist_ok=True)
    shutil.rmtree(original)
    package = relocated / package.name
    hashes = _fingerprints(relocated)
    library = _package_library(package)
    imported = compile_unit(parent, output / "imported", top="stream_join", algorithm=algorithm,
                            encoding=encoding, library=library, bindings={"joiner": "callable_joiner"})
    imported_fsm, glue, _ = imported
    stubs = [region for region in imported_fsm.regions
             if any("import_component" in node.attributes for node in region.nodes)]
    if len(stubs) != 1 or len(stubs[0].nodes) != 2 or any(node.opcode != "nop" for node in stubs[0].nodes):
        raise AssertionError("selected joiner must remain a bodyless opaque procedure")
    if [definition.name for definition in glue.modules] != ["uhls_fn_stream_join"]:
        raise AssertionError("bodyless parent regenerated the joiner HDL")
    if sum(resource.kind == "inst" and resource.value == "uhls_fn_joiner" for resource in glue.resources) != 1:
        raise AssertionError("joiner must have one physical imported instance")
    assets = _collect_verilog_support_assets(glue, library, GENERIC)
    if not any(relocated in path.parents for path in assets.sources) or any(original in path.parents for path in assets.sources):
        raise AssertionError("joiner dependency closure did not relocate")
    if not all(path.is_file() for path in assets.sources):
        raise AssertionError("joiner dependency closure has missing HDL")
    source = compile_unit(module, output / "source", top="stream_join", algorithm=algorithm,
                          encoding=encoding, library=generic_library())
    pair = Pair(source, imported, output, package, hashes, algorithm, encoding, f"sync+{package_polarity}",
                "sync+active_lo" if package_polarity == "active_hi" else "sync+active_hi")
    pair.check_package_unchanged()
    (output / "package.json").write_text(json.dumps({"case": case.name, "package": str(package),
        "package_reset": pair.package_reset, "top_reset": pair.top_reset, "algorithm": algorithm,
        "encoding": encoding, "files": hashes, "original_export_removed": not original.exists(),
        "bodyless_parent": True}, indent=2) + "\n")
    return pair


def compare_rtl(case, pair):
    outcomes = {}
    for kind in ("source", "imported"):
        fsm, glue, library = getattr(pair, kind)
        text = run_design(case, pair.output / kind / "rtl", fsm, glue, library, reset=pair.top_reset)
        outcomes[kind] = [line for line in text.splitlines() if line.startswith(("RESULT ", "BLOCKED "))]
    if not outcomes["source"] or outcomes["source"] != outcomes["imported"]:
        raise AssertionError(f"join source/imported accepted results or prefixes differ: {pair.output}")
    pair.check_package_unchanged()
    (pair.output / "rtl_comparison.json").write_text(json.dumps({"matched": True,
        "scope": "accepted payloads, per-port effects, exact blocked prefixes and reset/restart",
        "results": outcomes["imported"], "opaque_child_internal_taps": False}, indent=2) + "\n")
    return outcomes["imported"]


def validate_metadata(case, metadata):
    loops = metadata["loops"]
    if len(loops) != 1 or loops[0]["kind"] != "transform" or loops[0]["bound"] != case.bound:
        raise AssertionError("proof must retain the one bounded multiport child loop")
    if metadata["profile"] != "local_fifo_bounded_loop_v1":
        raise AssertionError("join proof lacks bounded-loop profile")
    fifos = {fifo["name"]: fifo for fifo in metadata["fifos"]}
    if set(fifos) != set("ABC"):
        raise AssertionError("join proof lost a local FIFO")
    for i, port in enumerate("ABC"):
        fifo = fifos[port]
        budgets = (case.intended_counts[i], case.bound) if port != "C" else (case.bound, case.intended_counts[i])
        if (fifo["depth"], fifo["writes"], fifo["reads"]) != (case.depths[i], *budgets):
            raise AssertionError(f"join proof has wrong {port} capacity/declared transfer budget")
    environment = metadata["environment"]
    if environment["memory_transactions"] != len(case.actions) or len(environment["memory_ports"]) != 3:
        raise AssertionError("join proof must count every parent load/store and all three physical services")
    if len(metadata["calls"]) != 1 or metadata["calls"][0]["expected"] != 1:
        raise AssertionError("join proof must retain one forked child invocation")
    if {p["function"] for p in metadata["procedures"]} != {"stream_join", "joiner"} or any(
        p["expected"] != 1 for p in metadata["procedures"]
    ):
        raise AssertionError("join proof duplicated or discarded a procedure activation")


def validate_counterexample(case, metadata, completion):
    replay = (completion.directory / "replay.stdout").read_text()
    columns = {item["signal"]: i for i, item in enumerate(metadata["trace"])}
    rows = trace_rows(replay, len(columns))
    if not rows or "START OF CYCLE" not in replay:
        raise AssertionError("join deadlock needs a replayed liveness cycle")
    observed = {}
    for fifo in metadata["fifos"]:
        port = fifo["name"]
        index = "ABC".index(port)
        counts = (sum(row[columns[fifo["push"]]] for row in rows), sum(row[columns[fifo["pop"]]] for row in rows),
                  rows[-1][columns[fifo["occupancy"]]])
        expected = (case.accepted.pushes[index], case.accepted.pops[index], case.accepted.occupancy[index])
        if counts != expected:
            raise AssertionError(f"{case.name}: {port} deadlock prefix {counts} != {expected}")
        observed[port] = dict(zip(("pushes", "pops", "occupancy"), counts))
    def fires(valid, ready):
        return sum(bool(row[columns[valid]]) and bool(row[columns[ready]]) for row in rows)
    for memory in metadata["environment"]["memory_ports"]:
        name, port = memory["name"], memory["port"]
        counts = tuple(fires(port + "_" + kind + "_valid", port + "_" + kind + "_ready") for kind in ("req", "resp"))
        expected = dict(zip(("left", "right", "destination"), (*case.accepted.loads, case.accepted.stores)))[name]
        if counts != (expected, expected):
            raise AssertionError(f"{case.name}: memory {name} prefix {counts} != {expected}")
        observed[name] = {"requests": counts[0], "responses": counts[1]}
    signal = metadata["calls"][0]["signals"]
    requests, responses = (fires(signal[kind + "_valid"], signal[kind + "_ready"]) for kind in ("req", "resp"))
    if (requests, responses) != (1, 0):
        raise AssertionError("join deadlock must retain its admitted child")
    observed["child"] = {"requests": requests, "responses": responses}
    return observed


def compare_proofs(case, pair, *, spin="spin", cc="cc", timeout=None):
    # The depth-four output repair has a larger complete state space than the
    # depth-one cases. Keep its explicit search budget separate from semantics.
    if timeout is None:
        timeout = 180 if case.name == "output_depth_repair" else 90
    observed = {}
    for kind in ("source", "imported"):
        fsm, _, library = getattr(pair, kind)
        model = export_hierarchical_stream_model(fsm, component_library=library, environment="fair")
        validate_metadata(case, model.metadata)
        directory = pair.output / kind / "fair"
        directory.mkdir(exist_ok=True)
        (directory / "model.pml").write_text(model.promela)
        (directory / "model.json").write_text(json.dumps(model.metadata, indent=2) + "\n")
        safety = verify_spin(model.promela, output_dir=directory, spin=spin, cc=cc, timeout=timeout, memory_mb=1024)
        completion = verify_spin(model.promela, output_dir=directory, spin=spin, cc=cc, timeout=timeout,
                                 memory_mb=1024, claim="completion")
        wanted = "proved" if case.expected_completion else "counterexample"
        if (safety.status, completion.status) != ("proved", wanted):
            raise AssertionError(f"{case.name}/{kind}: {safety.status}/{completion.status}: {safety.reason}; {completion.reason}; {directory}")
        observed[kind] = (safety.status, completion.status)
        if not case.expected_completion:
            prefix = validate_counterexample(case, model.metadata, completion)
            (directory / "blocked_prefix.json").write_text(json.dumps(prefix, indent=2) + "\n")
    if not case.expected_completion:
        left, right = (json.loads((pair.output / kind / "fair/blocked_prefix.json").read_text()) for kind in ("source", "imported"))
        if left != right:
            raise AssertionError("source/imported join deadlock prefixes differ")
    pair.check_package_unchanged()
    (pair.output / "proof_comparison.json").write_text(json.dumps(observed, indent=2) + "\n")
    return observed


def compare_eager(case, pair, *, spin="spin"):
    proof_case = ProofCase(case.name, case.source, "proved" if case.expected_completion else "counterexample", None)
    # SPIN counts Promela statements, not clock edges. Three memory services
    # and three FIFOs need more statements to reach the same 256-edge prefix.
    observed = {kind: compare_eager_rtl(proof_case, *getattr(pair, kind), pair.output / kind / "eager",
                                      spin=spin, external_only=True, simulation_steps=500000) for kind in ("source", "imported")}
    if observed["source"] != observed["imported"]:
        raise AssertionError("join source/imported eager edge counts differ")
    pair.check_package_unchanged()
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(cases()), default="four")
    parser.add_argument("--output", type=Path, default=ROOT / "stream_join_build/run")
    parser.add_argument("--algorithm", choices=("asap", "alap"), default="asap")
    parser.add_argument("--encoding", choices=("binary", "one_hot"), default="binary")
    parser.add_argument("--package-polarity", choices=("active_hi", "active_lo"), default="active_hi")
    parser.add_argument("--rtl", action="store_true")
    parser.add_argument("--spin", default=None)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    case = cases()[args.case]
    pair = prepare_pair(case, args.output, algorithm=args.algorithm, encoding=args.encoding, package_polarity=args.package_polarity)
    if args.rtl:
        compare_rtl(case, pair)
    if args.spin:
        compare_proofs(case, pair, spin=args.spin)
    if args.eager:
        compare_eager(case, pair, spin=args.spin or os.environ.get("UHLS_SPIN", "spin"))
    print(f"Join comparisons completed: {pair.output}")


if __name__ == "__main__":
    main()
