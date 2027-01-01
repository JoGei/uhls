"""Validated, relocatable packages for capacity-one callable RTL definitions.

A package contains local function RTL and its primitive HDL dependencies. Calls
and memory accesses remain service ports: the final linker owns their routing.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, TYPE_CHECKING

from uhls.backend.hls.memory import local_arrays, memory_byte_count, memory_element_type

if TYPE_CHECKING:
    from uhls.backend.hls.uhir.model import UHIRDesign


_PROTOCOL = {
    "name": "uhls.req_resp", "version": 1, "capacity": 1,
    "ordering": "in_order", "clock": "clk",
    "reset": {"port": "rst", "kind": "sync", "active": "hi"},
    "response": "registered",
}
_FLOW_CONTROL = {
    "request_stable_until_accept": True, "response_stable_until_accept": True,
    "request_requires_ready": False, "response_requires_ready": False,
}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9$]*\Z")
_SCALAR = re.compile(r"[iu][1-9][0-9]*\Z")


def _object(value: object, fields: set[str], context: str) -> dict:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{context} must define exactly: {', '.join(sorted(fields))}")
    return value


def _identifier(value: object, context: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{context} must be one identifier")
    return value


def _type(value: object, context: str, *, memory: bool = False, void: bool = False) -> str:
    if isinstance(value, str):
        if _SCALAR.fullmatch(value) or (void and value == "void"):
            return value
        element = memory_element_type(value) if memory else None
        if element is not None:
            memory_byte_count(element)
            return value
    raise ValueError(f"{context} uses an unsupported callable type {value!r}")


def validate_callable_contract(contract: dict) -> dict:
    """Validate the saved, port-independent callable-v1 contract without mutation."""
    fields = {
        "version", "symbol", "signature", "protocol", "effects", "timing",
        "services", "memory", "provenance", "flow_control",
    }
    if isinstance(contract, dict) and "stream" in contract:
        fields.add("stream")
    _object(contract, fields, "callable contract")
    if type(contract["version"]) is not int or contract["version"] != 1:
        raise ValueError("callable contract requires version=1")
    _identifier(contract["symbol"], "callable symbol")
    signature = _object(contract["signature"], {"params", "return_type"}, "callable signature")
    if not isinstance(signature["params"], list):
        raise ValueError("callable signature.params must be a list")
    params: dict[str, str] = {}
    reserved = {"clk", "rst", "req_valid", "req_ready", "resp_valid", "resp_ready", "result"}
    for parameter in signature["params"]:
        _object(parameter, {"name", "type"}, "callable parameter")
        name = _identifier(parameter["name"], "callable parameter name")
        if name in params or name in reserved:
            raise ValueError(f"duplicate or reserved callable parameter '{name}'")
        from uhls.backend.hls.streams import stream_type
        if "stream" in contract and stream_type(parameter["type"]) is not None:
            params[name] = parameter["type"]
        else:
            params[name] = _type(parameter["type"], f"callable parameter '{name}'", memory=True)
    _type(signature["return_type"], "callable return", void=True)
    # JSON equality alone equates True and 1; retain strict protocol field types.
    protocol = _object(contract["protocol"], set(_PROTOCOL), "callable protocol")
    reset = _object(protocol["reset"], {"port", "kind", "active"}, "callable reset")
    expected_protocol = {**_PROTOCOL, "reset": reset}
    if (protocol != expected_protocol or type(protocol.get("version")) is not int
            or type(protocol.get("capacity")) is not int or reset["port"] != "rst"
            or reset["kind"] != "sync" or reset["active"] not in ("hi", "lo")):
        raise ValueError("callable protocol requires registered, synchronous capacity-one uhls.req_resp v1 with rst active hi or lo")
    flow = contract["flow_control"]
    if flow != _FLOW_CONTROL or not isinstance(flow, dict) or any(type(value) is not bool for value in flow.values()):
        raise ValueError("callable flow_control requires stable valid/payload independent of ready")
    effects = _object(contract["effects"], {"memory", "ordering", "state", "store_completion"}, "callable effects")
    if (effects["memory"] not in ("none", "read_write") or effects["ordering"] != "source"
            or effects["state"] != "invocation" or effects["store_completion"] != "visible"):
        raise ValueError("callable effects require source ordering, invocation-local state, and visible store completion")
    if contract["timing"] != {"kind": "unknown"}:
        raise ValueError("callable v1 timing must be unknown")
    endpoints: set[str] = set()
    if not isinstance(contract["services"], list) or not isinstance(contract["memory"], list):
        raise ValueError("callable services and memory must be lists")
    for service in contract["services"]:
        _object(service, {"id", "symbol", "component", "arguments"}, "callable service")
        endpoint = _identifier(service["id"], "callable service id")
        if endpoint in endpoints:
            raise ValueError(f"duplicate callable endpoint '{endpoint}'")
        endpoints.add(endpoint)
        _identifier(service["symbol"], "callable service symbol")
        _identifier(service["component"], "callable service component")
        if not isinstance(service["arguments"], list):
            raise ValueError(f"callable service '{endpoint}' arguments must be a list")
        for argument in service["arguments"]:
            if argument is not None and (not isinstance(argument, str) or memory_element_type(params.get(argument)) is None):
                raise ValueError(f"callable service '{endpoint}' memory argument must name a parent memref parameter")
    for access in contract["memory"]:
        _object(access, {"id", "parameter", "operation", "type"}, "callable memory access")
        endpoint = _identifier(access["id"], "callable memory id")
        if endpoint in endpoints:
            raise ValueError(f"duplicate callable endpoint '{endpoint}'")
        endpoints.add(endpoint)
        _type(access["type"], f"callable memory access '{endpoint}'")
        if not isinstance(access["parameter"], str) or memory_element_type(params.get(access["parameter"])) != access["type"]:
            raise ValueError(f"callable memory access '{endpoint}' must match a declared memref parameter element type")
        memory_byte_count(access["type"])
        if access["operation"] not in ("load", "store"):
            raise ValueError(f"callable memory access '{endpoint}' operation must be load or store")
    if contract["memory"] and effects["memory"] != "read_write":
        raise ValueError("callable with memory accesses must advertise read_write effects")
    provenance = _object(contract["provenance"], {"regions"}, "callable provenance")
    regions = provenance["regions"]
    if not isinstance(regions, list) or not regions:
        raise ValueError("callable provenance.regions must be a non-empty list")
    for region in regions:
        _identifier(region, "callable provenance region")
    if len(set(regions)) != len(regions):
        raise ValueError("callable provenance regions must be unique")
    if "stream" in contract:
        _validate_stream_contract(contract, params)
    return contract


def _validate_stream_contract(contract: dict, params: dict[str, str]) -> None:
    """Validate portable evidence shape; physical verification also checks files."""
    raw = contract["stream"]
    profile = raw.get("profile") if isinstance(raw, dict) else None
    fields = {"version", "profile", "bound", "evidence"}
    fields.update({"parameters", "events"} if profile == "bounded_transform_v1" else {"parameter", "element_type"})
    stream = _object(raw, fields, "callable stream")
    if (type(stream["version"]) is not int or stream["version"] != 1
            or profile not in {"bounded_consumer_v1", "bounded_transform_v1"}):
        raise ValueError("callable stream requires bounded_consumer_v1 or bounded_transform_v1 version=1")
    if contract["services"] or contract["memory"] or contract["effects"]["memory"] != "none":
        raise ValueError("callable stream leaf profiles cannot contain services or memory")
    if profile == "bounded_consumer_v1":
        parameter = _identifier(stream["parameter"], "callable stream parameter")
        element = _type(stream["element_type"], "callable stream element")
        if params != {parameter: f"istream<{element}>"} or contract["signature"]["return_type"] != element:
            raise ValueError("callable stream profile requires one reader, its scalar sum result, and no services or memory")
    else:
        parameters = stream["parameters"]
        if not isinstance(parameters, list) or len(parameters) != 3:
            raise ValueError("callable transform requires three signature-ordered stream parameters")
        names, elements, expected_params = [], [], []
        for parameter, direction in zip(parameters, ("in", "in", "out"), strict=True):
            parameter = _object(parameter, {"name", "direction", "element_type"}, "callable transform parameter")
            name = _identifier(parameter["name"], "callable transform parameter name")
            element = _type(parameter["element_type"], "callable transform element")
            if parameter["direction"] != direction or re.fullmatch(r"[iu][1-9][0-9]*", element) is None:
                raise ValueError("callable transform requires two readers then one writer of scalar elements")
            names.append(name)
            elements.append(element)
            expected_params.append((name, f"{'i' if direction == 'in' else 'o'}stream<{element}>"))
        if len(set(names)) != 3 or len(set(elements)) != 1 or list(params.items()) != expected_params:
            raise ValueError("callable transform parameters must match its ordered typed signature")
        expected_events = [{"operation": operation, "parameter": name}
                           for operation, name in zip(("pop", "pop", "push"), names, strict=True)]
        if stream["events"] != expected_events:
            raise ValueError("callable transform requires ordered pop/pop/push events with unit rates")
        if re.fullmatch(r"[iu][1-9][0-9]*", contract["signature"]["return_type"]) is None:
            raise ValueError("callable transform requires a scalar literal iteration-count result")
    if type(stream["bound"]) is not int or stream["bound"] < 0:
        raise ValueError("callable stream bound must be a nonnegative literal integer")
    if profile == "bounded_transform_v1":
        from uhls.backend.hls.streams import validate_transform_count_result
        validate_transform_count_result(stream["bound"], contract["signature"]["return_type"])
    evidence = _object(stream["evidence"], {"fsm", "uglir", "components", "hdl_sha256"}, "callable stream evidence")
    if any(not isinstance(evidence[key], str) or not evidence[key].strip() for key in ("fsm", "uglir")):
        raise ValueError("callable stream evidence requires standalone FSM and local UGLIR text")
    hashes = evidence["hdl_sha256"]
    if not isinstance(hashes, list) or not hashes or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None for value in hashes):
        raise ValueError("callable stream evidence requires ordered HDL sha256 identities")
    components = evidence["components"]
    if not isinstance(components, dict) or not components:
        raise ValueError("callable stream evidence requires frozen primitive components")
    from .component_library import validate_component_library
    validate_component_library(components)
    for component in components.values():
        if "callable" in component:
            raise ValueError("callable stream evidence cannot contain callable services")
        hdl = component.get("hdl", {})
        if hdl.get("include_dirs") or "source" in hdl:
            raise ValueError("callable stream primitive evidence requires content-addressed sources")
        sources = _source_names(hdl)
        if not sources or any(not isinstance(value, str) or not value.startswith("sha256:") or value[7:] not in hashes[1:] for value in sources):
            raise ValueError("callable stream primitive evidence sources must identify packaged dependency hashes")


def _expected_ports(contract: dict, components: dict[str, dict] | None) -> dict[str, dict]:
    ports: dict[str, dict] = {}

    def add(name: str, direction: str, type_name: str, **attributes: str) -> None:
        if name in ports:
            raise ValueError(f"callable '{contract['symbol']}' has colliding port '{name}'")
        ports[name] = {"dir": direction, "type": type_name, **attributes}

    def handshake(prefix: str, *, outgoing: bool) -> None:
        for suffix, requester_output in (("req_valid", True), ("req_ready", False), ("resp_valid", False), ("resp_ready", True)):
            direction = "output" if requester_output == outgoing else "input"
            add(f"{prefix}{suffix}", direction, "i1")

    add("clk", "input", "clock")
    reset = contract["protocol"]["reset"]
    add(reset["port"], "input", "reset", kind=reset["kind"], active=reset["active"])
    handshake("", outgoing=False)
    parameters = {parameter["name"]: parameter["type"] for parameter in contract["signature"]["params"]}
    for name, type_name in parameters.items():
        from uhls.backend.hls.streams import stream_endpoint, stream_type
        endpoint = stream_type(type_name)
        if endpoint is not None:
            prefix = stream_endpoint(name)
            data_direction = "input" if endpoint[0] == "in" else "output"
            add(prefix + "_valid", data_direction, "i1")
            add(prefix + "_ready", "output" if endpoint[0] == "in" else "input", "i1")
            add(prefix + "_data", data_direction, endpoint[1])
        else:
            add(name, "input", "u32" if memory_element_type(type_name) else type_name)
    if contract["signature"]["return_type"] != "void":
        add("result", "output", contract["signature"]["return_type"])
    for service in contract["services"]:
        if components is None:
            raise ValueError("callable services require a component library for signature validation")
        target = components.get(service["component"])
        if not isinstance(target, dict) or not isinstance(target.get("callable"), dict):
            raise ValueError(f"callable service '{service['id']}' references missing callable component '{service['component']}'")
        child = validate_callable_contract(target["callable"])
        if "stream" in child:
            raise ValueError("callable packages cannot expose imported stream consumers as services")
        if child["symbol"] != service["symbol"]:
            raise ValueError(f"callable service '{service['id']}' has a mismatched symbol")
        params = child["signature"]["params"]
        if len(params) != len(service["arguments"]):
            raise ValueError(f"callable service '{service['id']}' has a mismatched argument count")
        if child["effects"]["memory"] != "none" and contract["effects"]["memory"] == "none":
            raise ValueError(f"callable service '{service['id']}' requires transitive read_write effects")
        prefix = service["id"] + "_"
        handshake(prefix, outgoing=True)
        for index, (parameter, actual) in enumerate(zip(params, service["arguments"], strict=True)):
            element = memory_element_type(parameter["type"])
            if element is not None:
                actual_type = parameters.get(actual) if isinstance(actual, str) else None
                expected_extent = re.search(r",\s*([1-9][0-9]*)>", parameter["type"])
                actual_extent = re.search(r",\s*([1-9][0-9]*)>", actual_type or "")
                if (memory_element_type(actual_type) != element
                        or (expected_extent is not None and (actual_extent is None or actual_extent.group(1) != expected_extent.group(1)))):
                    raise ValueError(f"callable service '{service['id']}' memory argument {index} has a mismatched type")
            elif actual is not None:
                raise ValueError(f"callable service '{service['id']}' scalar argument {index} must be null")
            add(f"{prefix}arg{index}", "output", "u32" if element else parameter["type"])
        if child["signature"]["return_type"] != "void":
            add(f"{prefix}result", "input", child["signature"]["return_type"])
    for access in contract["memory"]:
        prefix = access["id"] + "_mem_"
        handshake(prefix, outgoing=True)
        for name, type_name in {"object": "u32", "addr": "u32", "write": "i1", "wdata": access["type"], "be": f"u{memory_byte_count(access['type'])}"}.items():
            add(prefix + name, "output", type_name)
        add(prefix + "rdata", "input", access["type"])
    return ports


def validate_callable_component(name: str, payload: dict, components: dict[str, dict] | None = None) -> dict:
    """Validate a complete callable component, dependencies, and its exact ABI."""
    _identifier(name, "callable component name")
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(component_name: str, component: dict) -> dict:
        if component_name in visiting:
            raise ValueError(f"cyclic callable service dependency through '{component_name}'")
        contract = validate_callable_contract(component.get("callable"))
        if component_name in visited:
            return contract
        # This API is also called directly, outside library loading. Validate
        # ordinary HDL/port metadata without recursively validating this callable.
        from .component_library import validate_component_library

        validate_component_library({component_name: {key: value for key, value in component.items() if key != "callable"}})
        if component.get("kind") != "sequential" or component.get("parameters") or component.get("supports"):
            raise ValueError(f"callable component '{component_name}' requires kind=sequential without primitive supports or parameters")
        hdl = component.get("hdl")
        if not isinstance(hdl, dict) or hdl.get("language") != "verilog" or hdl.get("parameters"):
            raise ValueError(f"callable component '{component_name}' requires unparameterized Verilog linkage")
        _identifier(hdl.get("module"), f"callable '{component_name}' HDL module")
        sources = _source_names(hdl)
        if not sources or any(not isinstance(path, str) or not path.strip() for path in sources):
            raise ValueError(f"callable component '{component_name}' requires HDL sources")
        if "stream" in contract and len(sources) != len(contract["stream"]["evidence"]["hdl_sha256"]):
            raise ValueError("callable stream evidence must identify every packaged HDL source")
        expected = _expected_ports(contract, components)
        if component.get("ports") != expected:
            actual = component.get("ports")
            actual = actual if isinstance(actual, dict) else {}
            missing = sorted(set(expected) - set(actual))
            extra = sorted(set(actual) - set(expected))
            wrong = sorted(port for port in set(expected) & set(actual) if expected[port] != actual[port])
            raise ValueError(f"callable '{component_name}' ports do not match its contract (missing={missing}, extra={extra}, mismatched={wrong})")
        visiting.add(component_name)
        for service in contract["services"]:
            assert components is not None
            visit(service["component"], components[service["component"]])
        visiting.remove(component_name)
        visited.add(component_name)
        return contract

    return visit(name, payload)


def _source_names(hdl: dict) -> list[str]:
    paths = []
    if "source" in hdl:
        paths.append(hdl["source"])
    if "sources" in hdl:
        if not isinstance(hdl["sources"], list):
            raise ValueError("callable hdl.sources must be a list")
        paths.extend(hdl["sources"])
    return paths


def _resolve_asset(path: str, root: Path) -> Path:
    expanded = os.path.expandvars(path)
    if "$" in expanded:
        raise ValueError(f"unresolved environment variable in callable HDL path '{path}'")
    resolved = Path(expanded)
    return (resolved if resolved.is_absolute() else root / resolved).resolve()


def callable_implementation_identity(payload: dict, root: Path) -> dict:
    """Compare relocated callable packages by metadata and actual HDL contents."""
    normalized = deepcopy(payload)
    hdl = normalized.get("hdl")
    if not isinstance(hdl, dict):
        return normalized
    sources = _source_names(hdl)
    hdl.pop("source", None)
    hdl.pop("sources", None)
    fingerprints = []
    for path in sources:
        asset = _resolve_asset(path, root)
        if not asset.is_file():
            raise ValueError(f"cannot compare callable implementation: missing HDL source '{asset}'")
        fingerprints.append(hashlib.sha256(asset.read_bytes()).hexdigest())
    hdl["source_contents"] = fingerprints
    for key in ("include_dirs", "lef_files", "liberty_files", "gds_files"):
        if key in hdl:
            hdl[key] = [str(_resolve_asset(path, root)) for path in hdl[key]]
    return normalized


def export_callable_library(
    design: UHIRDesign, output_path: Path, component_library: dict, library_root: Path,
    *, reset: str = "sync+active_hi",
) -> dict:
    """Export all reachable local definitions and imported service dependencies.

    Asset paths are relative to the output JSON. Include directives/directories
    are diagnosed until their search-path semantics can be preserved reliably.
    """
    from uhls.backend.hls.lib.component_library import validate_component_library
    from uhls.backend.hls.callable_imports import imported_contract
    from uhls.backend.hls.rtl.verilog import emit_uglir_to_verilog
    from uhls.backend.hls.rtl.lower import parse_reset_spec
    from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
    from uhls.backend.hls.sched.regions import procedure_regions
    from uhls.backend.hls.streams import bounded_stream_loop_contracts, endpoint_types
    from uhls.backend.hls.uhir import format_uhir
    from uhls.backend.hls.uglir import format_uglir, parse_uglir
    from uhls.backend.hls.uglir.composition import lower_function_definitions

    reset_spec = parse_reset_spec(reset)
    if reset_spec.kind != "sync":
        raise ValueError("callable export requires a synchronous reset (sync+active_hi or sync+active_lo)")
    reset_active = "hi" if reset_spec.polarity == "active_hi" else "lo"
    if design.stage != "fsm":
        raise ValueError("callable export requires a validated fsm artifact")
    validate_component_library(component_library)
    groups = procedure_regions(design)
    signatures = {}
    keys = {}
    for procedure, regions in groups.items():
        source = next((node for node in regions[0].nodes if node.attributes.get("role") == "source"), None)
        if source is None or source.attributes.get("interface") != "req_resp":
            raise ValueError(f"procedure '{procedure}' lacks a callable signature")
        if local_arrays(source):
            raise ValueError(
                f"callable export of '{source.attributes['symbol']}' with owned local arrays is unsupported; "
                "local storage requires a relocatable ownership contract"
            )
        signatures[procedure] = source.attributes
        keys[procedure] = source.attributes.get("import_component", f"callable_{source.attributes['symbol']}")
        frozen = imported_contract(regions[0])
        if frozen is not None:
            component = component_library.get(keys[procedure])
            if not isinstance(component, dict) or component.get("callable") != frozen:
                raise ValueError(f"imported procedure '{procedure}' has a stale callable contract; rerun seq with the selected library")
    if len(set(keys.values())) != len(keys):
        raise ValueError("callable export requires unique procedure component names")
    stream_loops = {}
    if any(endpoint_types(signature) for signature in signatures.values()):
        stream_loops = bounded_stream_loop_contracts(design, groups)
        if (len(groups) != 1 or len(stream_loops) != 1
                or next(iter(stream_loops.values())).kind not in {"consumer", "transform"}
                or any("import_component" in signature for signature in signatures.values())):
            raise ValueError("stream callable export requires one standalone source-defined bounded leaf consumer or transform")
    definitions = lower_function_definitions(design, component_library)
    support_library = deepcopy(component_library)
    for component in support_library.values():
        hdl = component.get("hdl")
        if isinstance(hdl, dict):
            if isinstance(hdl.get("source"), str):
                hdl["source"] = os.path.expandvars(hdl["source"])
            for key in ("sources", "include_dirs"):
                if isinstance(hdl.get(key), list):
                    hdl[key] = [os.path.expandvars(path) for path in hdl[key]]
    components: dict[str, dict] = {}
    for procedure, regions in groups.items():
        signature = signatures[procedure]
        if "import_component" in signature:
            continue
        params = [{"name": name, "type": type_name} for name, type_name in zip(signature["params"], signature["param_types"], strict=True)]
        services = []
        memory = []
        for region in regions:
            for node in region.nodes:
                if node.opcode == "call":
                    child = node.attributes["child"]
                    child_signature = signatures[child]
                    services.append({
                        "id": node.id, "symbol": child_signature["symbol"], "component": keys[child],
                        "arguments": [actual if memory_element_type(type_name) else None for actual, type_name in zip(node.operands[1:], child_signature["param_types"], strict=True)],
                    })
                elif node.opcode in {"load", "store"}:
                    memory.append({"id": node.id, "parameter": node.operands[0], "operation": node.opcode, "type": node.attributes["memory_type"]})
        contract = {
            "version": 1, "symbol": signature["symbol"], "signature": {"params": params, "return_type": signature["return_type"]},
            "protocol": deepcopy(_PROTOCOL), "effects": {"memory": "read_write" if memory else "none", "ordering": "source", "state": "invocation", "store_completion": "visible"},
            "timing": {"kind": "unknown"}, "services": services, "memory": memory,
            "provenance": {"regions": [region.id for region in regions]}, "flow_control": dict(_FLOW_CONTROL),
        }
        contract["protocol"]["reset"]["active"] = reset_active
        components[keys[procedure]] = {"kind": "sequential", "callable": contract}

    def include_import(name: str) -> None:
        if name in components:
            return
        payload = component_library.get(name)
        if not isinstance(payload, dict) or "callable" not in payload:
            raise ValueError(f"callable export cannot resolve service component '{name}'")
        validate_callable_component(name, payload, component_library)
        components[name] = deepcopy(payload)
        for service in payload["callable"]["services"]:
            include_import(service["component"])

    for procedure, signature in signatures.items():
        if "import_component" in signature:
            include_import(keys[procedure])
    for component in list(components.values()):
        for service in component["callable"]["services"]:
            include_import(service["component"])
    # Effects propagate through the service DAG even for wrappers with no accesses.
    visiting: set[str] = set()
    done: set[str] = set()

    def effects(name: str) -> str:
        if name in visiting:
            raise ValueError(f"cyclic callable dependency through '{name}'")
        contract = components[name]["callable"]
        if name not in done:
            visiting.add(name)
            child_effects = [effects(service["component"]) for service in contract["services"]]
            if "read_write" in child_effects:
                contract["effects"]["memory"] = "read_write"
            visiting.remove(name)
            done.add(name)
        return contract["effects"]["memory"]

    for name in components:
        effects(name)

    output_path = Path(output_path).resolve()
    assets_name = output_path.stem + "_assets"
    pending_assets: dict[str, bytes] = {}

    def asset(data: bytes, suffix: str) -> str:
        # Full content hashes avoid basename collisions across merged libraries.
        filename = hashlib.sha256(data).hexdigest() + suffix
        pending_assets[filename] = data
        return f"{assets_name}/{filename}"

    def copy_sources(hdl: dict) -> None:
        if hdl.get("include_dirs"):
            raise ValueError("portable callable export does not yet support hdl.include_dirs; supply self-contained HDL sources")
        rewritten = []
        for source in _source_names(hdl):
            path = _resolve_asset(source, Path(library_root))
            if not path.is_file():
                raise ValueError(f"callable HDL source '{path}' does not exist")
            data = path.read_bytes()
            if re.search(rb"`\s*include\b", data):
                raise ValueError(f"portable callable export does not yet support Verilog include directives in '{path}'")
            destination = asset(data, path.suffix or ".v")
            if destination not in rewritten:
                rewritten.append(destination)
        hdl.pop("source", None)
        hdl["sources"] = rewritten
        for key in ("lef_files", "liberty_files", "gds_files"):
            if key in hdl:
                copied = []
                for source in hdl[key]:
                    path = _resolve_asset(source, Path(library_root))
                    if not path.is_file():
                        raise ValueError(f"callable physical asset '{path}' does not exist")
                    copied.append(asset(path.read_bytes(), path.suffix))
                hdl[key] = copied

    for procedure, definition in definitions.items():
        name = keys[procedure]
        if stream_loops:
            definition = deepcopy(definition)
            definition.component_libraries = []
            definition = parse_uglir(format_uglir(definition))
        if definition.name != f"uhls_fn_{signatures[procedure]['symbol']}" or definition.modules:
            raise ValueError("callable export requires one local uhls_fn_<symbol> definition without embedded callees")
        support = _collect_verilog_support_assets(definition, support_library, Path(library_root))
        hdl: dict[str, Any] = {"language": "verilog", "module": definition.name, "sources": [str(path) for path in support.sources]}
        if support.include_dirs:
            hdl["include_dirs"] = [str(path) for path in support.include_dirs]
        if support.defines:
            hdl["defines"] = list(support.defines)
        copy_sources(hdl)
        hdl["sources"].insert(0, asset(emit_uglir_to_verilog(definition, reset=reset_spec).encode("utf-8"), ".v"))
        component = components[name]
        component["hdl"] = hdl
        component["ports"] = {
            port.name: ({"dir": "input", "type": "reset", "kind": "sync", "active": reset_active} if port.name == "rst" else {"dir": port.direction, "type": port.type})
            for port in [*definition.inputs, *definition.outputs]
        }
        if stream_loops:
            from uhls.backend.hls.rtl.verilator import _resolve_instance_component

            loop, = stream_loops.values()
            signature = signatures[procedure]
            frozen = {}
            for resource in definition.resources:
                if resource.kind != "inst":
                    continue
                selected, _ = _resolve_instance_component(support_library, resource.value)
                primitive = deepcopy(support_library[selected])
                primitive_hdl = primitive.get("hdl", {})
                copied = []
                for source in _source_names(primitive_hdl):
                    data = _resolve_asset(source, Path(library_root)).read_bytes()
                    copied.append("sha256:" + hashlib.sha256(data).hexdigest())
                primitive_hdl.pop("source", None)
                primitive_hdl["sources"] = copied
                # Physical implementation assets do not participate in this
                # behavioral Verilog evidence and can contain private paths.
                for key in ("lef_files", "liberty_files", "gds_files"):
                    primitive_hdl.pop(key, None)
                frozen[selected] = primitive
            evidence_fsm = deepcopy(design)
            evidence_fsm.component_libraries = []
            evidence_definition = deepcopy(definition)
            evidence_definition.component_libraries = []
            component["callable"]["stream"] = {
                "version": 1, "profile": "bounded_consumer_v1", "bound": loop.bound,
                "evidence": {
                    "fsm": format_uhir(evidence_fsm), "uglir": format_uglir(evidence_definition),
                    "components": frozen,
                    "hdl_sha256": [hashlib.sha256(pending_assets[Path(path).name]).hexdigest() for path in hdl["sources"]],
                },
            }
            stream = component["callable"]["stream"]
            if loop.kind == "transform":
                from uhls.backend.hls.streams import stream_type
                stream.update(
                    profile="bounded_transform_v1",
                    parameters=[{"name": name, "direction": stream_type(type_name)[0], "element_type": stream_type(type_name)[1]}
                                for name, type_name in zip(signature["params"], signature["param_types"], strict=True)],
                    events=[{"operation": operation, "parameter": parameter} for _, operation, parameter in loop.stream_events],
                )
            else:
                stream.update(parameter=signature["params"][0], element_type=signature["return_type"])
    local_names = {keys[procedure] for procedure in definitions}
    for name, component in components.items():
        if name not in local_names:
            copy_sources(component["hdl"])
    defines: dict[str, str] = {}
    for component in components.values():
        for define in component["hdl"].get("defines", []):
            key = define.partition("=")[0]
            if key in defines and defines[key] != define:
                raise ValueError(f"callable package has conflicting HDL define '{key}'")
            defines[key] = define
    validate_component_library(components)
    payload = {"components": components}
    # Complete validation before exposing the new artifact to consumers.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assets_path = output_path.parent / assets_name
    assets_path.mkdir(exist_ok=True)
    for filename, data in pending_assets.items():
        (assets_path / filename).write_bytes(data)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
