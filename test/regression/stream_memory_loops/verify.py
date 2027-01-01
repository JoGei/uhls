#!/usr/bin/env python3
"""Prove retained memory/stream loops and replay deliberate deadlocks."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from test.regression.local_streams.verify import (
    ProofCase, check_case, compare_eager_rtl, trace_rows,
)
from test.regression.stream_memory_loops.cases import MemoryLoopCase, cases


CONFIGURATIONS = tuple((algorithm, encoding) for algorithm in ("asap", "alap")
                       for encoding in ("binary", "one_hot"))


def proof_case(case: MemoryLoopCase) -> ProofCase:
    return ProofCase(case.name, case.source,
                     "proved" if case.expected_completion else "counterexample",
                     None if case.expected_completion else 0)


def validate_metadata(case: MemoryLoopCase, metadata: dict) -> None:
    """Check dynamic budgets independently of the extractor's implementation."""
    if metadata["profile"] != "local_fifo_bounded_loop_v1":
        raise RuntimeError("retained stream loop lacks its bounded-loop proof profile")
    roles = {loop["kind"]: loop for loop in metadata["loops"]}
    if len(metadata["loops"]) != 2 or set(roles) != {"producer", "consumer"}:
        raise RuntimeError("proof must retain both role-tagged loop controllers")
    if (roles["producer"]["bound"], roles["consumer"]["bound"]) != (case.producer_bound, case.bound):
        raise RuntimeError("proof did not derive both literal iteration bounds")
    environment = metadata["environment"]
    if environment["memory_transactions"] != case.producer_bound or len(environment["memory_ports"]) != 1:
        raise RuntimeError("memory budget must count producer iterations, not static load nodes")
    if not metadata["trusted_control_primitives"]:
        raise RuntimeError("proof must record the control primitive semantics it uses")
    fifos = metadata["fifos"]
    if len(fifos) != 1 or fifos[0]["depth"] != 1:
        raise RuntimeError("proof must retain one depth-one local FIFO")
    # These are declared dynamic budgets, even when join prevents production.
    if (fifos[0]["writes"], fifos[0]["reads"]) != (case.push_count, case.bound):
        raise RuntimeError("proof transfer budgets must count iterations, not static operations")
    procedures = metadata["procedures"]
    if {p["function"] for p in procedures} != {"memory_loop", "consume"} or any(
        p["expected"] != 1 for p in procedures
    ):
        raise RuntimeError("loop iterations must not become separate child invocations")
    if len(metadata["calls"]) != 1 or metadata["calls"][0]["expected"] != 1:
        raise RuntimeError("proof must retain the one forked child invocation")


def validate_counterexample(case: MemoryLoopCase, metadata: dict, completion) -> dict:
    """Distinguish the blocked third/fourth-token boundary from an early join."""
    replay = (completion.directory / "replay.stdout").read_text()
    columns = {item["signal"]: i for i, item in enumerate(metadata["trace"])}
    rows = trace_rows(replay, len(columns))
    if not rows or "START OF CYCLE" not in replay:
        raise RuntimeError("missing replayed non-completing cycle")
    fifo = metadata["fifos"][0]
    writes = sum(row[columns[fifo["push"]]] for row in rows)
    reads = sum(row[columns[fifo["pop"]]] for row in rows)
    expected = 3 if case.name == "underfed" else 0
    if (writes, reads) != (expected, expected):
        raise RuntimeError(f"{case.name}: counterexample reached the wrong transfer prefix: {writes}/{reads}")
    signals = metadata["calls"][0]["signals"]

    def fires(prefix):
        return sum(bool(row[columns[signals[prefix + "_valid"]]])
                   and bool(row[columns[signals[prefix + "_ready"]]]) for row in rows)

    if fires("req") != 1 or fires("resp") != 0:
        raise RuntimeError("counterexample must leave the admitted child invocation outstanding")
    if rows[-1][columns[fifo["occupancy"]]] != 0:
        raise RuntimeError("counterexample must block on an empty local FIFO")
    memory = metadata["environment"]["memory_ports"][0]["port"]
    def memory_fires(prefix):
        return sum(bool(row[columns[memory + "_" + prefix + "_valid"]])
                   and bool(row[columns[memory + "_" + prefix + "_ready"]]) for row in rows)
    requests, responses = memory_fires("req"), memory_fires("resp")
    if (requests, responses) != (case.expected_load_count, case.expected_load_count):
        raise RuntimeError(f"{case.name}: wrong memory prefix {requests}/{responses}")
    return {"accepted_memory_requests": requests, "accepted_memory_responses": responses,
            "accepted_pushes": writes, "accepted_pops": reads,
            "child_requests": 1, "child_responses": 0, "blocked_occupancy": 0,
            "replayed_liveness_cycle": True}


def verify_case(case: MemoryLoopCase, output: Path, **options):
    result = check_case(proof_case(case), output, **options)
    _, _, _, model, _, completion = result
    validate_metadata(case, model.metadata)
    if not case.expected_completion:
        observed = validate_counterexample(case, model.metadata, completion)
        (output / "blocked_prefix.json").write_text(json.dumps(observed, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "stream_memory_loops_proof_build")
    parser.add_argument("--spin", default=os.environ.get("UHLS_SPIN", "spin"))
    parser.add_argument("--cc", default=os.environ.get("UHLS_CC", "cc"))
    parser.add_argument("--case", action="append", choices=tuple(cases()))
    parser.add_argument("--algorithm", choices=("asap", "alap"))
    parser.add_argument("--encoding", choices=("binary", "one_hot"))
    parser.add_argument("--rtl", action="store_true", help="compare every eager model/RTL observation edge")
    args = parser.parse_args()
    for case in cases().values():
        if args.case and case.name not in args.case:
            continue
        for algorithm, encoding in CONFIGURATIONS:
            if (args.algorithm and algorithm != args.algorithm) or (args.encoding and encoding != args.encoding):
                continue
            output = args.output.resolve() / case.name / f"{algorithm}-{encoding}"
            fsm, design, library, *_ = verify_case(case, output, algorithm=algorithm, encoding=encoding,
                                                  spin=args.spin, cc=args.cc)
            if args.rtl:
                compare_eager_rtl(proof_case(case), fsm, design, library, output / "eager", spin=args.spin)
    print(f"Memory/stream loop model checks completed. Evidence: {args.output}")


if __name__ == "__main__":
    main()
