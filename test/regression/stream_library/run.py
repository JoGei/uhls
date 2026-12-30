#!/usr/bin/env python3
"""Compare a source-built consumer with its relocated callable package."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.lib import export_callable_library, validate_component_library
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.sched.builtin.alap import ALAPScheduler
from uhls.backend.hls.uhir import (
    format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir,
)
from uhls.backend.hls.uglir import format_uglir, lower_fsm_to_uglir, parse_uglir
from uhls.backend.hls.verify import export_hierarchical_stream_model, verify_spin
from uhls.middleend.uir import Module, format_module, parse_module, verify_module

from test.regression.stream_memory_loops.cases import cases
from test.regression.stream_memory_loops.rtl import run_design
from test.regression.stream_memory_loops.verify import (
    proof_case, validate_counterexample, validate_metadata,
)
from test.regression.local_streams.verify import compare_eager_rtl


CONFIGURATIONS = tuple((algorithm, encoding, polarity)
                       for algorithm in ("asap", "alap")
                       for encoding in ("binary", "one_hot")
                       for polarity in ("active_hi", "active_lo"))
REPRESENTATIVES = (("asap", "binary", "active_hi"), ("alap", "one_hot", "active_lo"))
GENERIC = ROOT / "src/uhls/backend/hls/impl/generic"


def generic_library():
    payload = json.loads((GENERIC / "gen.uhlslib.json").read_text().replace("${UHLS_ROOT}", str(ROOT)))
    return validate_component_library(payload["components"])


def compile_unit(module, output, *, top, algorithm, encoding, library, bindings=None):
    """Use the normal saved-stage pipeline, resolving imports before validation."""
    output.mkdir(parents=True, exist_ok=True)
    text = format_module(module)
    (output / "input.uir").write_text(text)
    module = parse_module(text)
    if format_module(module) != text:
        raise AssertionError("callable fixture µIR did not round-trip")
    if not bindings:
        verify_module(module, require_ssa=True)
    # Use the CLI loader so primitive port/support types participate in
    # allocation, including the comparator-result adapter required by gen.
    # A supports-only graph would silently omit those physical boundaries.
    from uhls.cli import _load_executability_graph

    allocation_library = output / "allocation.uhlslib.json"
    allocation_library.write_text(json.dumps({"components": {
        name: component for name, component in library.items()
        if isinstance(component.get("supports"), dict)
    }}, indent=2) + "\n")
    graph = _load_executability_graph(allocation_library)

    def save(design):
        rendered = format_uhir(design)
        (output / f"{design.stage}.uhir").write_text(rendered)
        parsed = parse_uhir(rendered)
        if format_uhir(parsed) != rendered:
            raise AssertionError(f"callable {design.stage} artifact did not round-trip")
        return parsed

    seq = save(lower_module_to_seq(module, top=top, call_bindings=bindings, component_library=library))
    allocated = save(lower_seq_to_alloc(seq, executability_graph=graph))
    scheduler = None if algorithm == "asap" else ALAPScheduler(sgu_latency_max={"mode": "asap", "slack": 2})
    scheduled = save(lower_alloc_to_sched(allocated, scheduler=scheduler))
    bound = save(lower_sched_to_bind(scheduled))
    fsm = save(lower_bind_to_fsm(bound, encoding=encoding))
    glue = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
    text = format_uglir(glue)
    if parse_uglir(text) != glue:
        raise AssertionError("callable µglIR did not round-trip")
    (output / "design.uglir").write_text(text)
    return fsm, glue, library


def _package_library(path):
    components = json.loads(path.read_text())["components"]
    for component in components.values():
        hdl = component.get("hdl", {})
        if isinstance(hdl.get("source"), str):
            hdl["source"] = str((path.parent / hdl["source"]).resolve())
        for field in ("sources", "include_dirs"):
            if isinstance(hdl.get(field), list):
                hdl[field] = [str((path.parent / value).resolve()) for value in hdl[field]]
    return validate_component_library({**generic_library(), **components})


def _fingerprints(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


@dataclass
class Pair:
    source: tuple
    imported: tuple
    output: Path
    package: Path
    package_hashes: dict
    algorithm: str
    encoding: str
    package_reset: str
    top_reset: str

    def check_package_unchanged(self):
        if _fingerprints(self.package.parent) != self.package_hashes:
            raise AssertionError("comparison modified the relocated callable package")


def prepare_pair(case, output: Path, *, algorithm="asap", encoding="binary", package_polarity="active_hi"):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    module = verify_module(parse_module(case.source), require_ssa=True)
    child = Module(functions=[deepcopy(module.get_function("consume"))])
    parent = Module(functions=[deepcopy(module.get_function("memory_loop"))])
    original = output / "original"
    package = original / "package" / "consume.uhlslib"
    child_fsm, _, generic = compile_unit(child, original / "consumer", top="consume",
                                         algorithm=algorithm, encoding=encoding, library=generic_library())
    exported = export_callable_library(child_fsm, package, generic, GENERIC,
                                       reset=f"sync+{package_polarity}")
    if set(exported["components"]) != {"callable_consume"}:
        raise AssertionError("standalone consumer export unexpectedly contains parent hardware")
    relocated = output / "relocated"
    shutil.copytree(package.parent, relocated, dirs_exist_ok=True)
    shutil.rmtree(original)
    package = relocated / package.name
    package_hashes = _fingerprints(relocated)
    library = _package_library(package)
    # Compile the actual bodyless caller before materializing any source-built
    # baseline. No original source, FSM or HDL path remains at the export site.
    imported = compile_unit(parent, output / "imported", top="memory_loop", algorithm=algorithm,
                            encoding=encoding, library=library, bindings={"consume": "callable_consume"})
    imported_fsm, imported_glue, _ = imported
    stubs = [region for region in imported_fsm.regions
             if any("import_component" in node.attributes for node in region.nodes)]
    if len(stubs) != 1 or len(stubs[0].nodes) != 2 or any(node.opcode != "nop" for node in stubs[0].nodes):
        raise AssertionError("imported consumer was regenerated instead of retained as an opaque declaration")
    if [definition.name for definition in imported_glue.modules] != ["uhls_fn_memory_loop"]:
        raise AssertionError("bodyless caller embeds a generated consumer definition")
    if sum(resource.kind == "inst" and resource.value == "uhls_fn_consume"
           for resource in imported_glue.resources) != 1:
        raise AssertionError("imported consumer lacks one dedicated hardware instance")
    if len(parse_module((output / "imported/input.uir").read_text()).functions) != 1:
        raise AssertionError("bodyless caller artifact accidentally retained consumer source")
    support = _collect_verilog_support_assets(imported_glue, library, GENERIC)
    if not any(relocated in path.parents for path in support.sources) or any(original in path.parents for path in support.sources):
        raise AssertionError("imported HDL dependencies did not follow the relocated package")
    if not all(path.is_file() for path in support.sources):
        raise AssertionError("imported HDL dependency is missing")
    source = compile_unit(module, output / "source", top="memory_loop", algorithm=algorithm,
                          encoding=encoding, library=generic_library())
    top_polarity = "active_lo" if package_polarity == "active_hi" else "active_hi"
    pair = Pair(source, imported, output, package, package_hashes, algorithm, encoding,
                f"sync+{package_polarity}", f"sync+{top_polarity}")
    pair.check_package_unchanged()
    (output / "package.json").write_text(json.dumps({
        "package": str(package), "package_reset": pair.package_reset, "top_reset": pair.top_reset,
        "algorithm": algorithm, "encoding": encoding, "files": package_hashes,
        "original_export_removed": not original.exists(), "bodyless_parent": True,
    }, indent=2) + "\n")
    return pair


def compare_rtl(case, pair: Pair):
    observed = {}
    for kind in ("source", "imported"):
        fsm, glue, library = getattr(pair, kind)
        observed[kind] = run_design(case, pair.output / kind / "rtl", fsm, glue, library,
                                    algorithm=pair.algorithm, encoding=pair.encoding, reset=pair.top_reset,
                                    observe_child=False)
    # These matched independent compiler settings should produce the same
    # external edge trace, not merely the same sum or accepted token counts.
    if observed["source"] != observed["imported"]:
        raise AssertionError(f"source/imported external RTL traces differ; evidence: {pair.output}")
    pair.check_package_unchanged()
    (pair.output / "rtl_comparison.json").write_text(json.dumps({
        "matched": True, "scope": "external edge fingerprint, accepted memory/FIFO/call effects, results and reset behavior",
        "opaque_child_internal_taps": False,
    }, indent=2) + "\n")
    return observed["imported"]


def models(case, pair: Pair, *, environment="fair"):
    result = {}
    for kind in ("source", "imported"):
        fsm, _, library = getattr(pair, kind)
        model = export_hierarchical_stream_model(fsm, component_library=library, environment=environment)
        validate_metadata(case, model.metadata)
        directory = pair.output / kind / environment
        directory.mkdir(exist_ok=True)
        (directory / "model.pml").write_text(model.promela)
        (directory / "model.json").write_text(json.dumps(model.metadata, indent=2) + "\n")
        result[kind] = model
    pair.check_package_unchanged()
    return result


def compare_proofs(case, pair: Pair, *, spin="spin", cc="cc", timeout=60):
    exported = models(case, pair)
    statuses = {}
    for kind, model in exported.items():
        output = pair.output / kind / "fair"
        safety = verify_spin(model.promela, output_dir=output, spin=spin, cc=cc, timeout=timeout, memory_mb=512)
        completion = verify_spin(model.promela, output_dir=output, spin=spin, cc=cc, timeout=timeout,
                                 memory_mb=512, claim="completion")
        expected = "proved" if case.expected_completion else "counterexample"
        statuses[kind] = (safety.status, completion.status)
        if statuses[kind] != ("proved", expected):
            raise AssertionError(f"{kind} {case.name}: {safety.status}/{completion.status}: "
                                 f"{safety.reason}; {completion.reason}; evidence: {output}")
        if not case.expected_completion:
            blocked = validate_counterexample(case, model.metadata, completion)
            (output / "blocked_prefix.json").write_text(json.dumps(blocked, indent=2) + "\n")
    if statuses["source"] != statuses["imported"]:
        raise AssertionError("source/imported proof outcomes differ")
    pair.check_package_unchanged()
    (pair.output / "proof_comparison.json").write_text(json.dumps(statuses, indent=2) + "\n")
    return statuses


def compare_eager(case, pair: Pair, *, spin="spin"):
    edges = {}
    for kind in ("source", "imported"):
        fsm, glue, library = getattr(pair, kind)
        edges[kind] = compare_eager_rtl(proof_case(case), fsm, glue, library,
                                        pair.output / kind / "eager", spin=spin, external_only=True)
    pair.check_package_unchanged()
    return edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "stream_library_build")
    parser.add_argument("--case", choices=tuple(cases()), default="four")
    parser.add_argument("--algorithm", choices=("asap", "alap"), default="asap")
    parser.add_argument("--encoding", choices=("binary", "one_hot"), default="binary")
    parser.add_argument("--package-polarity", choices=("active_hi", "active_lo"), default="active_hi")
    parser.add_argument("--rtl", action="store_true")
    parser.add_argument("--spin", default=os.environ.get("UHLS_SPIN"))
    parser.add_argument("--cc", default=os.environ.get("UHLS_CC", "cc"))
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    case = cases()[args.case]
    pair = prepare_pair(case, args.output, algorithm=args.algorithm, encoding=args.encoding,
                        package_polarity=args.package_polarity)
    models(case, pair)
    if args.rtl:
        print(compare_rtl(case, pair), end="")
    if args.spin:
        compare_proofs(case, pair, spin=args.spin, cc=args.cc)
        if args.eager:
            compare_eager(case, pair, spin=args.spin)
    print(f"Stream callable comparisons retained in {pair.output}")


if __name__ == "__main__":
    main()
