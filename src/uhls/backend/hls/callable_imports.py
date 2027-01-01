"""Validated opaque callable declarations shared by the existing HLS passes."""

from __future__ import annotations

import json
import re

from .memory import memory_element_type


def imported_contract(region):
    """Return an imported contract, rejecting partial or fabricated stubs."""
    sources = [node for node in region.nodes if node.attributes.get("role") == "source"]
    if not any("import_component" in node.attributes or "import_contract" in node.attributes for node in region.nodes):
        return None
    from .lib.callable import validate_callable_contract

    if region.kind != "procedure" or region.parent is not None or len(sources) != 1:
        raise ValueError(f"imported callable '{region.id}' requires one procedure source")
    source = sources[0]
    component, encoded = source.attributes.get("import_component"), source.attributes.get("import_contract")
    if not isinstance(component, str) or re.fullmatch(r"[A-Za-z_][A-Za-z_0-9$]*", component) is None or not isinstance(encoded, str):
        raise ValueError(f"imported callable '{region.id}' requires import_component and import_contract")
    try:
        contract = validate_callable_contract(json.loads(encoded))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"imported callable '{region.id}' has an invalid contract: {exc}") from exc
    if encoded != json.dumps(contract, sort_keys=True, separators=(",", ":")):
        raise ValueError(f"imported callable '{region.id}' requires canonical import_contract JSON")
    signature = contract["signature"]
    expected = {
        "symbol": contract["symbol"], "interface": "req_resp", "entry": False,
        "params": tuple(parameter["name"] for parameter in signature["params"]),
        "param_types": tuple(parameter["type"] for parameter in signature["params"]),
        "return_type": signature["return_type"],
    }
    if any(source.attributes.get(key) != value for key, value in expected.items()) or source.attributes.get("entry") is not False:
        raise ValueError(f"imported callable '{region.id}' has a stale signature or entry marker")
    if (len(region.nodes) != 2 or {node.attributes.get("role") for node in region.nodes} != {"source", "sink"}
            or any(node.opcode != "nop" or node.operands or node.result_type is not None for node in region.nodes)):
        raise ValueError(f"imported callable '{region.id}' must be an opaque source/sink declaration without a body")
    sink = next(node for node in region.nodes if node.attributes.get("role") == "sink")
    if (len(region.edges) != 1 or region.edges[0].kind != "data"
            or (region.edges[0].source, region.edges[0].target) != (source.id, sink.id)
            or region.mappings or region.value_bindings or region.muxes):
        raise ValueError(f"imported callable '{region.id}' has implementation data in its opaque declaration")
    if source.attributes.get("effect_order") != () or source.attributes.get("local_arrays") or source.attributes.get("local_streams"):
        raise ValueError(f"imported callable '{region.id}' cannot declare local effects or storage")
    for node in region.nodes:
        if any(key in node.attributes for key in ("bind", "result_register", "capture_step")):
            raise ValueError(f"imported callable '{region.id}' cannot own scheduled implementation storage")
        for key in ("phase", "start", "end", "delay", "ii"):
            if key in node.attributes and (type(node.attributes[key]) is not int or node.attributes[key] != 0):
                raise ValueError(f"imported callable '{region.id}' cannot contain local implementation timing")
        if "class" in node.attributes and node.attributes["class"] != "CTRL":
            raise ValueError(f"imported callable '{region.id}' cannot contain an allocated implementation class")
    if "control_model" in source.attributes and source.attributes["control_model"] != "dependency":
        raise ValueError(f"imported callable '{region.id}' requires the dependency composition profile")
    if "capacity" in source.attributes and (type(source.attributes["capacity"]) is not int or source.attributes["capacity"] != 1):
        raise ValueError(f"imported callable '{region.id}' requires capacity one")
    return contract


def validate_imported_procedures(design):
    """Validate service closure and cycles, without scheduling opaque internals."""
    if not any("import_component" in node.attributes or "import_contract" in node.attributes
               for region in design.regions for node in region.nodes):
        return {}
    procedures = {region.id: region for region in design.regions if region.kind == "procedure"}
    symbols = {}
    contracts = {}
    for region_id, region in procedures.items():
        source = next((node for node in region.nodes if node.attributes.get("role") == "source"), None)
        if source is not None and isinstance(source.attributes.get("symbol"), str):
            symbol = source.attributes["symbol"]
            if symbol in symbols:
                raise ValueError(f"modular procedures have duplicate callable symbol '{symbol}'")
            symbols[symbol] = region_id
        if (contract := imported_contract(region)) is not None:
            contracts[region_id] = contract
    if not contracts:
        return contracts
    children = {region_id: set() for region_id in procedures}
    # Find the procedure owner of calls in nested branch/loop regions as well.
    regions = {region.id: region for region in design.regions}
    for region in design.regions:
        owner, seen = region, set()
        while owner.parent is not None:
            if owner.id in seen or owner.parent not in regions:
                raise ValueError("imported callable validation found invalid region ownership")
            seen.add(owner.id)
            owner = regions[owner.parent]
        if owner.id in children:
            children[owner.id].update(node.attributes.get("child") for node in region.nodes if node.opcode == "call")
    for region_id, contract in contracts.items():
        region = procedures[region_id]
        parameters = {parameter["name"]: parameter["type"] for parameter in contract["signature"]["params"]}
        targets = set()
        for service in contract["services"]:
            target = symbols.get(service["symbol"])
            child = contracts.get(target)
            if child is None:
                raise ValueError(f"imported callable '{region_id}' requires imported service '{service['symbol']}'")
            child_source = next(node for node in procedures[target].nodes if node.attributes.get("role") == "source")
            if child_source.attributes["import_component"] != service["component"]:
                raise ValueError(f"imported service '{service['symbol']}' has conflicting component bindings")
            actuals, formals = service["arguments"], child["signature"]["params"]
            if len(actuals) != len(formals):
                raise ValueError(f"imported service '{service['symbol']}' has an incompatible argument ABI")
            for actual, formal in zip(actuals, formals, strict=True):
                expected = formal["type"]
                if memory_element_type(expected) is None:
                    if actual is not None:
                        raise ValueError(f"imported service '{service['symbol']}' requires null scalar argument bindings")
                else:
                    actual_type = parameters.get(actual)
                    if (memory_element_type(actual_type) != memory_element_type(expected)
                            or ("," in expected and actual_type.replace(" ", "") != expected.replace(" ", ""))):
                        raise ValueError(f"imported service '{service['symbol']}' has an incompatible memory argument binding")
            if child["effects"]["memory"] != "none" and contract["effects"]["memory"] == "none":
                raise ValueError(f"imported callable '{region_id}' hides a service's memory effects")
            targets.add(target)
        if {ref.target for ref in region.region_refs} != targets or len(region.region_refs) != len(targets):
            raise ValueError(f"imported callable '{region_id}' has stale service references")
        children[region_id].update(targets)
    for controller in design.controllers:
        if controller.attributes.get("region") in contracts:
            raise ValueError("imported callable declarations must not have generated controllers")
    if any(resource.target in contracts for resource in design.resources):
        raise ValueError("imported callable declarations must not have allocated implementation resources")
    active, visited = set(), set()

    def visit(region_id):
        if region_id in active:
            raise ValueError(f"imported callable graph does not support recursive services at '{region_id}'")
        if region_id in visited:
            return
        if region_id not in children:
            raise ValueError(f"imported callable graph references unknown procedure '{region_id}'")
        active.add(region_id)
        for child in children[region_id]:
            visit(child)
        active.remove(region_id)
        visited.add(region_id)

    for region_id in children:
        visit(region_id)
    return contracts
