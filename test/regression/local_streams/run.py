#!/usr/bin/env python3
"""Synthesize local FIFO and memory-fed child fixtures through saved artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.lib import validate_component_library
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.sched.builtin.alap import ALAPScheduler
from uhls.backend.hls.uhir import (
    ExecutabilityGraph, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir,
)
from uhls.backend.hls.uglir import format_uglir, lower_fsm_to_uglir, parse_uglir
from uhls.middleend.uir import format_module, parse_module, verify_module


def synthesize(source: Path, output: Path, *, algorithm="asap", encoding="binary"):
    output.mkdir(parents=True, exist_ok=True)
    module = verify_module(parse_module(source.read_text()), require_ssa=True)
    canonical = format_module(module)
    (output / "input.uir").write_text(canonical)
    module = verify_module(parse_module(canonical), require_ssa=True)
    if format_module(module) != canonical:
        raise RuntimeError("local-stream µIR did not round-trip")
    generic = ROOT / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json"
    payload = json.loads(generic.read_text().replace("${UHLS_ROOT}", str(ROOT)))
    library = validate_component_library(payload["components"])
    graph = ExecutabilityGraph.from_mapping({
        name: component["supports"] for name, component in library.items()
        if isinstance(component.get("supports"), dict)
    })

    def save(design):
        text = format_uhir(design)
        (output / f"{design.stage}.uhir").write_text(text)
        parsed = parse_uhir(text)
        if format_uhir(parsed) != text:
            raise RuntimeError(f"local-stream {design.stage} artifact did not round-trip")
        return parsed

    seq = save(lower_module_to_seq(module, top=module.functions[0].name))
    allocated = save(lower_seq_to_alloc(seq, executability_graph=graph))
    scheduler = None if algorithm == "asap" else ALAPScheduler(sgu_latency_max={"mode": "asap", "slack": 2})
    scheduled = save(lower_alloc_to_sched(allocated, scheduler=scheduler))
    bound = save(lower_sched_to_bind(scheduled))
    fsm = save(lower_bind_to_fsm(bound, encoding=encoding))
    design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
    if parse_uglir(format_uglir(design)) != design:
        raise RuntimeError("local-stream µglIR did not round-trip")
    (output / "design.uglir").write_text(format_uglir(design))
    (output / "design.v").write_text(lower_uglir_to_rtl(design, "verilog"))
    return fsm, design, library


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "local_streams_build")
    parser.add_argument("--algorithm", choices=("asap", "alap"), default="asap")
    parser.add_argument("--encoding", choices=("binary", "one_hot"), default="binary")
    args = parser.parse_args()
    for name in ("local_fifo", "fork_pair", "memory_to_child"):
        destination = args.output / name
        synthesize(Path(__file__).with_name(name + ".uir"), destination,
                   algorithm=args.algorithm, encoding=args.encoding)
        print(f"{name}: saved synthesis artifacts in {destination}")
    print("These fixtures exercise RTL synthesis; use 'uhls verify' on the saved FSMs for SPIN checks and checked RTL output.")


if __name__ == "__main__":
    main()
