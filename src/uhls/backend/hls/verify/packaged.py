"""Validate and expose frozen bounded stream control from callable packages.

This is evidence validation, not an imported-call progress assumption. The
shipped HDL must reproduce the frozen generated definition exactly; primitive
arithmetic semantics and fixed timing retain their explicit library trust.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re

from uhls.backend.hls.callable_imports import imported_contract
from uhls.backend.hls.lib.callable import _source_names, validate_callable_component
from uhls.backend.hls.lib.component_library import validate_component_library
from uhls.backend.hls.rtl.lower import parse_reset_spec
from uhls.backend.hls.rtl.verilog import emit_uglir_to_verilog
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.sched.regions import procedure_regions
from uhls.backend.hls.streams import BoundedStreamLoop, bounded_stream_loop_contracts, stream_type
from uhls.backend.hls.uhir import UHIRDesign, format_uhir, parse_uhir
from uhls.backend.hls.uglir import UGLIRDesign, format_uglir, parse_uglir, validate_uglir_for_rtl
from uhls.backend.hls.uglir.composition import lower_function_definitions


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class ValidatedStreamPackage:
    fsm: UHIRDesign
    definition: UGLIRDesign
    components: dict
    loop: BoundedStreamLoop
    identity: dict


def validate_stream_package(component_name: str, payload: dict, *, library_root: Path | None = None) -> ValidatedStreamPackage:
    """Check a generated leaf model against its actual selected package files.

    Relative asset paths require an explicit base. Normal CLI verification
    supplies absolute selected HDL paths, so the proof never depends on cwd.
    No supplied digest alone authorizes a model: canonical FSM regeneration,
    exact local µglIR, emitted main HDL, dependencies and defines all agree.
    """
    contract = validate_callable_component(component_name, payload, {component_name: payload})
    stream = contract.get("stream")
    profiles = {"bounded_consumer_v1": "consumer", "bounded_transform_v1": "transform"}
    if not isinstance(stream, dict) or stream.get("profile") not in profiles:
        raise ValueError(f"imported stream '{component_name}' requires recognized bounded leaf generated evidence")
    evidence = stream["evidence"]
    if contract["services"] or contract["memory"] or contract["effects"]["memory"] != "none":
        raise ValueError("packaged stream proof supports a memory-free leaf stream stage only")
    linkage = payload["hdl"]
    if linkage.get("include_dirs"):
        raise ValueError("packaged stream proof requires self-contained HDL assets")
    assets, data_by_hash, paths_by_hash = [], {}, {}
    sources = _source_names(linkage)
    hashes = evidence["hdl_sha256"]
    if len(sources) != len(hashes) or not sources:
        raise ValueError("packaged stream HDL evidence does not cover every ordered source")
    for source, expected in zip(sources, hashes, strict=True):
        path = Path(source)
        if not path.is_absolute():
            if library_root is None:
                raise ValueError("packaged stream proof requires absolute HDL paths or an explicit library_root")
            path = Path(library_root) / path
        path = path.resolve()
        try:
            data = path.read_bytes()
        except OSError as error:
            raise ValueError(f"packaged stream HDL asset is unavailable: '{path}'") from error
        actual = _digest(data)
        if actual != expected:
            raise ValueError(f"packaged stream HDL asset hash mismatch: '{path}'")
        if re.search(rb"`\s*include\b", data):
            raise ValueError("packaged stream proof does not support HDL include directives")
        assets.append({"path": str(path), "sha256": actual})
        data_by_hash[actual], paths_by_hash[actual] = data, str(path)

    components = deepcopy(evidence["components"])
    for name, component in components.items():
        if "callable" in component:
            raise ValueError("packaged stream evidence cannot contain imported callees")
        hdl = component.get("hdl", {})
        if hdl.get("include_dirs"):
            raise ValueError("packaged stream primitive evidence cannot contain include directories")
        for key in ("source", "sources"):
            if key not in hdl:
                continue
            names = [hdl[key]] if key == "source" else hdl[key]
            resolved = []
            for reference in names:
                match = re.fullmatch(r"sha256:([0-9a-f]{64})", reference)
                if match is None or match[1] not in paths_by_hash or match[1] not in hashes[1:]:
                    raise ValueError(f"packaged stream primitive '{name}' references an unbound HDL asset")
                resolved.append(paths_by_hash[match[1]])
            hdl[key] = resolved[0] if key == "source" else resolved
    components = validate_component_library(components)
    fsm = parse_uhir(evidence["fsm"])
    definition = parse_uglir(evidence["uglir"])
    if format_uhir(fsm) != evidence["fsm"] or format_uglir(definition) != evidence["uglir"]:
        raise ValueError("packaged stream evidence requires canonical FSM and local µglIR text")
    if (fsm.stage != "fsm" or fsm.schedule is None or fsm.schedule.kind != "modular"
            or fsm.component_libraries or definition.component_libraries or definition.modules):
        raise ValueError("packaged stream evidence requires a self-contained standalone modular leaf")
    groups = procedure_regions(fsm)
    if len(groups) != 1:
        raise ValueError("packaged stream evidence requires exactly one leaf procedure")
    proc, regions = next(iter(groups.items()))
    if set(contract["provenance"]["regions"]) != {region.id for region in regions}:
        raise ValueError("packaged stream provenance does not match the retained procedure regions")
    signature = next(node for node in regions[0].nodes if node.attributes.get("role") == "source").attributes
    expected_params = tuple((parameter["name"], parameter["type"]) for parameter in contract["signature"]["params"])
    if (signature.get("symbol") != contract["symbol"] or signature.get("entry") is not True
            or tuple(zip(signature.get("params", ()), signature.get("param_types", ()), strict=True)) != expected_params
            or signature.get("return_type") != contract["signature"]["return_type"]
            or any(imported_contract(region) is not None for region in fsm.regions if region.kind == "procedure")):
        raise ValueError("packaged stream evidence does not match the callable signature")
    loops = bounded_stream_loop_contracts(fsm, groups)
    if len(loops) != 1:
        raise ValueError("packaged stream evidence requires one canonical bounded leaf loop")
    loop = next(iter(loops.values()))
    if loop.kind != profiles[stream["profile"]] or loop.bound != stream["bound"]:
        raise ValueError("packaged stream role or bound does not match its actual retained loop")
    nodes = {node.id: node for region in regions for node in region.nodes}
    if loop.kind == "consumer":
        pop = nodes[loop.pop_id]
        if pop.operands != (stream["parameter"],) or pop.result_type != stream["element_type"]:
            raise ValueError("packaged stream endpoint metadata does not match the actual pop")
    else:
        parameters = []
        for name, kind in expected_params:
            endpoint = stream_type(kind)
            if endpoint is None:
                raise ValueError("packaged transform requires stream-only parameters")
            parameters.append({"name": name, "direction": endpoint[0], "element_type": endpoint[1]})
        events = [{"operation": operation, "parameter": parameter}
                  for _node, operation, parameter in loop.stream_events]
        if parameters != stream["parameters"] or events != stream["events"]:
            raise ValueError("packaged stream endpoint directions or joint event order do not match its actual retained loop")
    definitions = lower_function_definitions(fsm, components)
    if set(definitions) != {proc} or format_uglir(parse_uglir(format_uglir(definitions[proc]))) != evidence["uglir"]:
        raise ValueError("packaged stream local µglIR does not reproduce its validated FSM and primitive bindings")
    if definition.name != linkage["module"] or definition.name != f"uhls_fn_{contract['symbol']}":
        raise ValueError("packaged stream model does not match the selected HDL module")
    reset = contract["protocol"]["reset"]
    reset_spec = parse_reset_spec(f"{reset['kind']}+active_{reset['active']}")
    expected_hdl = emit_uglir_to_verilog(definition, reset=reset_spec).encode()
    if expected_hdl != data_by_hash[hashes[0]]:
        raise ValueError("packaged stream main HDL does not reproduce its generated local model")
    support = _collect_verilog_support_assets(definition, components, Path("/"))
    if ([_digest(path.read_bytes()) for path in support.sources] != hashes[1:]
            or list(support.defines) != linkage.get("defines", []) or support.include_dirs):
        raise ValueError("packaged stream HDL dependencies or defines do not match frozen primitive bindings")
    identity = {
        "component": component_name, "profile": stream["profile"], "module": definition.name,
        "reset": deepcopy(reset), "assets": assets, "defines": list(support.defines),
        "fsm_sha256": _digest(evidence["fsm"].encode()),
        "uglir_sha256": _digest(evidence["uglir"].encode()),
        "primitive_bindings_sha256": _digest(json.dumps(evidence["components"], sort_keys=True, separators=(",", ":")).encode()),
    }
    return ValidatedStreamPackage(fsm, definition, components, loop, identity)


def expand_stream_packages(design, hardware, component_library):
    """Build proof-only body/catalog views while retaining actual instance wiring.

    Independent synthesis may reuse v0 and local resource names. Namespace only
    analytical region/node identities; physical register and cell names remain
    exactly the ones in the validated package. No expanded body is rescheduled.
    """
    analytical, proof = deepcopy(design), deepcopy(hardware)
    groups = procedure_regions(design)
    packages, libraries = {}, {}
    occupied = {region.id for region in design.regions}
    occupied.update(node.id for region in design.regions for node in region.nodes)
    occupied.update(mapping.source_id for region in design.regions for mapping in region.mappings)
    replacements = {}
    validate_uglir_for_rtl(hardware)
    actual_defines = set()
    linked_assets = []
    if any(imported_contract(members[0]) is not None for members in groups.values()):
        # A package may be valid alone yet collide with a caller's selected
        # primitive module or define. Use the same physical asset collector as
        # executable RTL to reject that composition before claiming a proof.
        actual_support = _collect_verilog_support_assets(hardware, component_library, Path("/"))
        actual_defines = set(actual_support.defines)
        linked_assets = [{"path": str(path.resolve()), "sha256": _digest(path.read_bytes())}
                         for path in actual_support.sources]
    for proc, members in groups.items():
        contract = imported_contract(members[0])
        if contract is None:
            continue
        source = next(node for node in members[0].nodes if node.attributes.get("role") == "source")
        component = source.attributes["import_component"]
        package = validate_stream_package(component, component_library[component])
        # Defines are global compilation inputs. Even a nonconflicting caller
        # macro could select an unrecorded branch in packaged primitive HDL.
        if actual_defines != set(package.identity["defines"]):
            raise ValueError("packaged stream proof requires actual link defines to match its frozen primitive configuration")
        package.identity["linked_assets"] = deepcopy(linked_assets)
        instance = f"u_{proc}"
        actual = next((resource for resource in proof.resources if resource.kind == "inst" and resource.id == instance), None)
        if actual is None or actual.value != package.definition.name or actual.target != component:
            raise ValueError("packaged stream proof instance does not match its physical imported binding")
        if any(module.name == package.definition.name for module in proof.modules):
            raise ValueError("packaged stream model collides with an existing generated module")
        # Actual composition was validated above, including the imported reset
        # attachment's declared polarity. Generated µglIR always uses asserted
        # high reset internally; the shipped HDL was regenerated with its exact
        # physical polarity before this proof-only normalization.
        proof.resources = [resource for resource in proof.resources
                           if not (resource.kind == "port" and resource.target == instance
                                   and resource.value.startswith("callable_import<"))]
        proof.attachments = [replace(attachment, signal="rst") if attachment.instance == instance and attachment.port == "rst"
                             else attachment for attachment in proof.attachments]
        proof.modules.append(deepcopy(package.definition))
        leaf_groups = procedure_regions(package.fsm)
        leaf_proc, leaf_regions = next(iter(leaf_groups.items()))
        prefix = f"packaged_{proc}__"
        names = {region.id for region in leaf_regions}
        names.update(node.id for region in leaf_regions for node in region.nodes)
        while any(prefix + name in occupied for name in names):
            prefix += "_"
        region_ids = {region.id: proc if region.id == leaf_proc else prefix + region.id for region in leaf_regions}
        node_ids = {node.id: prefix + node.id for region in leaf_regions for node in region.nodes}
        copied = deepcopy(leaf_regions)
        for region in copied:
            original_region = region.id
            region.id = region_ids[region.id]
            region.parent = region_ids.get(region.parent, region.parent)
            region.region_refs = [replace(reference, target=region_ids.get(reference.target, reference.target))
                                  for reference in region.region_refs]
            for node in region.nodes:
                original_node = node.id
                node.id = node_ids[node.id]
                node.operands = tuple(node_ids.get(value, value) for value in node.operands)
                for key in ("condition", "initial_operand", "backedge_operand", "loop_owner", "loop_result"):
                    if isinstance(node.attributes.get(key), str):
                        node.attributes[key] = node_ids.get(node.attributes[key], node.attributes[key])
                for key in ("header_child", "body_child"):
                    if key in node.attributes:
                        node.attributes[key] = region_ids[node.attributes[key]]
                if "effect_order" in node.attributes:
                    node.attributes["effect_order"] = tuple(node_ids[value] for value in node.attributes["effect_order"])
                node.attributes["packaged_node_id"] = original_node
                node.attributes["packaged_region_id"] = original_region
                if region.kind == "procedure" and node.attributes.get("role") == "source":
                    node.attributes["entry"] = False
            for edge in region.edges:
                edge.source = node_ids.get(edge.source, region_ids.get(edge.source, edge.source))
                edge.target = node_ids.get(edge.target, region_ids.get(edge.target, edge.target))
            region.mappings = [replace(mapping, node_id=node_ids[mapping.node_id]) for mapping in region.mappings]
            region.value_bindings = [replace(binding, producer=node_ids.get(binding.producer, binding.producer))
                                     for binding in region.value_bindings]
        occupied.update(region_ids.values())
        occupied.update(node_ids.values())
        replacements[proc] = list(copied)
        packages[proc], libraries[proc] = package.identity, package.components
    analytical.regions = [replacement for region in analytical.regions
                          for replacement in replacements.get(region.id, [region])]
    validate_uglir_for_rtl(proof)
    return analytical, proof, libraries, packages
