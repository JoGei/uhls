#!/usr/bin/env python3
"""Build real C stages and check the deliberate deadlock and both repairs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.lib import validate_component_library
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.sched.builtin.alap import ALAPScheduler
from uhls.backend.hls.stream_composition import compose_stream_region
from uhls.backend.hls.streams import StreamConnection
from uhls.backend.hls.uhir import (
    ExecutabilityGraph, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir,
)
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.verify import verify_spin
from uhls.backend.hls.verify.streams import export_stream_model
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import format_module, parse_module


def generic_library():
    path = ROOT / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json"
    payload = json.loads(path.read_text().replace("${UHLS_ROOT}", str(ROOT)))
    library = validate_component_library(payload["components"])
    graph = ExecutabilityGraph.from_mapping({
        name: component["supports"] for name, component in library.items()
        if isinstance(component.get("supports"), dict)
    })
    return library, graph


def synthesize(source: Path, output: Path, *, algorithm="asap", encoding="binary"):
    """Use the ordinary compiler passes, saving and reparsing every artifact."""
    if algorithm not in {"asap", "alap"}:
        raise ValueError(f"unsupported regression scheduler '{algorithm}'")
    output.mkdir(parents=True, exist_ok=True)
    text = format_module(lower_source_to_uir(source.read_text()))
    (output / "input.uir").write_text(text)
    module = parse_module(text)
    if format_module(module) != text:
        raise RuntimeError("source µIR did not round-trip")
    library, graph = generic_library()
    stages = {}
    for symbol in ("producer", "consumer"):
        def save(design):
            text = format_uhir(design)
            (output / f"{symbol}.{design.stage}.uhir").write_text(text)
            parsed = parse_uhir(text)
            if format_uhir(parsed) != text:
                raise RuntimeError(f"{symbol} {design.stage} did not round-trip")
            return parsed

        seq = save(lower_module_to_seq(module, top=symbol))
        alloc = save(lower_seq_to_alloc(seq, executability_graph=graph))
        scheduler = None if algorithm == "asap" else ALAPScheduler(sgu_latency_max={"mode": "asap", "slack": 2})
        scheduled = save(lower_alloc_to_sched(alloc, scheduler=scheduler))
        bound = save(lower_sched_to_bind(scheduled))
        stages[symbol] = save(lower_bind_to_fsm(bound, encoding=encoding))
    return stages, library


def connections(depth):
    return tuple(StreamConnection(name.lower(), "producer", name, "consumer", name, depth)
                 for name in ("A", "B"))


def check_case(stages, library, output, *, depth, expected, spin="spin", cc="cc"):
    output.mkdir(parents=True, exist_ok=True)
    # A failed rerun must not leave an older passing RTL artifact beside its
    # new counterexample or unknown/error report.
    for artifact in ("design.uglir", "design.v"):
        (output / artifact).unlink(missing_ok=True)
    edges = connections(depth)
    model = export_stream_model(stages, edges)
    (output / "model.pml").write_text(model.promela)
    (output / "composition.json").write_text(json.dumps(model.metadata, indent=2) + "\n")
    safety = verify_spin(model.promela, output_dir=output, spin=spin, cc=cc)
    completion = verify_spin(model.promela, output_dir=output, spin=spin, cc=cc, claim="completion")
    if safety.status != "proved" or completion.status != expected:
        raise RuntimeError(f"{output.name}: safety={safety.status} ({safety.reason}); "
                           f"completion={completion.status} ({completion.reason}); expected {expected}")
    # The deliberate failure retains its model and trail; only proved cases
    # receive a normal composed RTL artifact from this runner.
    if completion.status == "proved":
        design = compose_stream_region(stages, edges, component_library=library)
        serialized = format_uglir(design)
        design = parse_uglir(serialized)
        if parse_uglir(format_uglir(design)) != design:
            raise RuntimeError("composed µglIR did not round-trip")
        (output / "design.uglir").write_text(serialized)
        (output / "design.v").write_text(lower_uglir_to_rtl(design, "verilog"))
    print(f"{output.name}: safety={safety.status}, completion={completion.status}", flush=True)
    return model, safety, completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "stream_ordering_build")
    parser.add_argument("--spin", default=os.environ.get("UHLS_SPIN", "spin"))
    parser.add_argument("--cc", default=os.environ.get("UHLS_CC", "cc"))
    args = parser.parse_args()
    fixtures = Path(__file__).parent
    stages, library = synthesize(fixtures / "stream_ordering.c", args.output / "original")
    for depth, expected in ((1, "counterexample"), (2, "proved")):
        check_case(stages, library, args.output / f"depth{depth}", depth=depth,
                   expected=expected, spin=args.spin, cc=args.cc)
    repaired, library = synthesize(fixtures / "reordered.c", args.output / "reordered")
    check_case(repaired, library, args.output / "reordered_depth1", depth=1,
               expected="proved", spin=args.spin, cc=args.cc)
    print(f"C-derived deadlock and both repairs checked. Artifacts: {args.output}")


if __name__ == "__main__":
    main()
