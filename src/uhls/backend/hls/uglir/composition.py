"""Compose separately controlled function definitions using existing µglIR wiring."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from math import ceil, log2

from uhls.backend.hls.callable_imports import imported_contract

from uhls.backend.hls.streams import endpoint_types, local_streams, stream_endpoint, stream_type
from uhls.backend.hls.memory import MEM_CONTEXT_TYPE, local_arrays, memory_element_type
from uhls.backend.hls.sched.hierarchy import validate_modular_profile
from uhls.backend.hls.sched.regions import procedure_regions
from uhls.backend.hls.sched.timing_contracts import validate_modular_composition_timing
from uhls.backend.hls.uhir.model import UHIRDesign, UHIRNode, UHIRPort, UHIRRegion, UHIRSchedule
from .model import (
    UGLIRAssign, UGLIRAttach, UGLIRDesign, UGLIRPort, UGLIRResource,
    UGLIRSeqBlock, UGLIRSeqUpdate,
)


def _signature(region):
    source = next((node for node in region.nodes if node.attributes.get("role") == "source"), None)
    if source is None or source.attributes.get("interface") != "req_resp":
        raise ValueError(f"procedure '{region.id}' is missing its callable signature")
    return source.attributes


def lower_function_definitions(design: UHIRDesign, component_library=None) -> dict[str, UGLIRDesign]:
    """Lower source bodies only, leaving their outgoing service ports exposed."""
    from .lower import lower_fsm_to_uglir

    validate_modular_profile(design)
    validate_modular_composition_timing(design, component_library)
    owned_regions = procedure_regions(design)
    procedures = {name: owned[0] for name, owned in owned_regions.items()}
    signatures = {name: _signature(region) for name, region in procedures.items()}
    definitions = {}
    for region_id, region in procedures.items():
        if imported_contract(region) is not None:
            continue
        signature = signatures[region_id]
        local = UHIRDesign(
            name=f"uhls_fn_{signature['symbol']}", stage="fsm",
            component_libraries=list(design.component_libraries),
            schedule=UHIRSchedule("modular_local"),
        )
        local.inputs = [
            UHIRPort("input", name, MEM_CONTEXT_TYPE if memory_element_type(type_name) else type_name)
            for name, type_name in zip(signature.get("params", ()), signature.get("param_types", ()), strict=True)
            if stream_type(type_name) is None
        ]
        # Composition assigns stable object identities to instance-owned arrays.
        # These hidden selectors are not callable arguments or public ports.
        local.inputs.extend(UHIRPort("input", name, MEM_CONTEXT_TYPE)
                            for name in local_arrays(signature))
        return_type = signature.get("return_type", "void")
        if return_type != "void":
            local.outputs = [UHIRPort("output", "result", return_type)]
        local.constants = deepcopy(design.constants)
        local.regions = deepcopy(list(owned_regions[region_id]))
        local.controllers = [deepcopy(controller) for controller in design.controllers if controller.attributes.get("region") == region_id]
        if len(local.controllers) != 1:
            raise ValueError(f"procedure '{region_id}' requires exactly one controller")
        owned = {
            value for owned in owned_regions[region_id] for node in owned.nodes for key in ("bind", "result_register")
            if isinstance((value := node.attributes.get(key)), str)
        }
        local.resources = [deepcopy(resource) for resource in design.resources if resource.id in owned]
        for node in (node for owned in local.regions for node in owned.nodes):
            if node.opcode != "call":
                continue
            child = node.attributes.get("child")
            if child not in signatures:
                raise ValueError(f"call '{node.id}' references an unresolved procedure '{child}'")
            child_signature = signatures[child]
            node.attributes["arg_types"] = tuple(
                MEM_CONTEXT_TYPE if memory_element_type(type_name) else type_name
                for type_name in child_signature.get("param_types", ())
            )
            if node.result_type not in (None, "void", child_signature.get("return_type")):
                raise ValueError(f"call '{node.id}' has a mismatched return type")
        definitions[region_id] = lower_fsm_to_uglir(local, component_library)

    return definitions


def _imported_interface(region, component_library):
    """Validate the frozen import against its selected HDL component."""
    from uhls.backend.hls.lib.callable import validate_callable_component

    contract = imported_contract(region)
    component_name = _signature(region)["import_component"]
    if component_library is None or component_name not in component_library:
        raise ValueError(f"imported procedure '{region.id}' requires component '{component_name}'")
    component = component_library[component_name]
    current = validate_callable_component(component_name, component, component_library)
    if current != contract:
        raise ValueError(f"imported procedure '{region.id}' has a stale callable contract; rerun seq with the selected library")
    interface = UGLIRDesign(name=component["hdl"]["module"])
    for name, payload in component["ports"].items():
        direction = payload["dir"]
        port_type = "i1" if payload["type"] == "reset" else payload["type"]
        (interface.inputs if direction == "input" else interface.outputs).append(UGLIRPort(direction, name, port_type))
    return interface


def _routing_regions(owned_regions, signatures):
    """Describe opaque service endpoints for routing, never as scheduled bodies.

    These ephemeral descriptors reuse the routing helpers' node interface. They
    contain no datapath instructions, and are not added to the saved µhIR.
    """
    by_symbol = {signature["symbol"]: proc for proc, signature in signatures.items()}
    routing = dict(owned_regions)
    for proc, members in owned_regions.items():
        contract = imported_contract(members[0])
        if contract is None:
            continue
        endpoints = UHIRRegion(id=proc, kind="procedure")
        for service in contract["services"]:
            child = by_symbol[service["symbol"]]
            endpoints.nodes.append(UHIRNode(
                service["id"], "call",
                (service["symbol"], *(argument if argument is not None else "0" for argument in service["arguments"])),
                signatures[child]["return_type"], {"child": child},
            ))
        for memory in contract["memory"]:
            endpoints.nodes.append(UHIRNode(
                memory["id"], memory["operation"], (memory["parameter"],),
                attributes={"memory_type": memory["type"]},
            ))
        routing[proc] = (endpoints,)
    return routing


def callable_link_report(design: UHIRDesign, component_library=None, *, buffer_calls: bool = False) -> dict:
    """Report implementation selection and composition-owned physical instances."""
    groups = procedure_regions(design)
    units = []
    for proc, members in groups.items():
        signature = _signature(members[0])
        contract = imported_contract(members[0])
        if contract is not None:
            module_name = _imported_interface(members[0], component_library).name
        else:
            module_name = f"uhls_fn_{signature['symbol']}"
        unit = {
            "symbol": signature["symbol"], "procedure": proc,
            "implementation": "imported" if contract is not None else "source",
            "component": signature.get("import_component"), "module": module_name,
            "instance": f"u_{proc}", "owner": design.name,
            "regions": contract["provenance"]["regions"] if contract is not None else [region.id for region in members],
        }
        if buffer_calls and signature.get("entry") is not True:
            unit["call_buffer"] = {
                "module": f"uhls_call_buffer_{signature['symbol']}",
                "instance": f"u_buffer_{proc}", "capacity": 1,
                "request_registered": True, "response_registered": True,
            }
        units.append(unit)
    report = {"version": 1, "design": design.name, "units": units}
    if any("call_buffer" in unit for unit in units):
        # Saved µhIR validates local scheduling and the original unbuffered
        # composition. Its composed bounds do not describe these new adapters.
        report["composed_timing"] = {"kind": "unknown", "reason": "registered_call_buffers"}
    return report


def lower_modular_fsm(design: UHIRDesign, component_library=None, *, buffer_calls: bool = False) -> UGLIRDesign:
    """Link source and opaque callable implementations with one instance per symbol."""
    from .lower import _apply_signal_naming_convention, _uglir_signal_name

    if buffer_calls and (design.stage != "fsm" or design.schedule is None or design.schedule.kind != "modular"):
        raise ValueError("call buffering requires modular fsm-stage µhIR input")
    definitions = lower_function_definitions(design, component_library)
    owned_regions = procedure_regions(design)
    signatures = {name: _signature(owned[0]) for name, owned in owned_regions.items()}
    if buffer_calls and any(endpoint_types(signature) for signature in signatures.values()):
        raise ValueError("call buffering is not yet supported for stream endpoint hierarchies")
    roots = [name for name, signature in signatures.items() if signature.get("entry") is True]
    if len(roots) != 1:
        raise ValueError("modular composition requires exactly one entry procedure")
    root_id = roots[0]
    interfaces = dict(definitions)
    for proc, members in owned_regions.items():
        if imported_contract(members[0]) is not None:
            interfaces[proc] = _imported_interface(members[0], component_library)
    buffers = {}
    if buffer_calls:
        from .call_buffer import build_call_buffer

        buffers = {
            proc: build_call_buffer(
                signature["symbol"], zip(signature["params"], signature["param_types"], strict=True),
                signature.get("return_type", "void"),
            )
            for proc, signature in signatures.items() if proc != root_id
        }
    module_names = [design.name, *(interface.name for interface in interfaces.values()),
                    *(buffer.name for buffer in buffers.values())]
    if len(set(module_names)) != len(module_names):
        raise ValueError("callable linking requires distinct HDL module names for selected implementations")
    routing_regions = _routing_regions(owned_regions, signatures)
    callers = {name: [] for name in signatures}
    for proc, members in routing_regions.items():
        for node in (node for region in members for node in region.nodes if node.opcode == "call"):
            callers[node.attributes["child"]].append((proc, node))
    root_definition = definitions[root_id]
    public = {"clk", "rst", "req_valid", "req_ready", "resp_valid", "resp_ready", "result"}
    public.update(
        name for name, type_name in zip(signatures[root_id].get("params", ()), signatures[root_id].get("param_types", ()), strict=True)
        if not memory_element_type(type_name)
    )
    for parameter, type_name in zip(signatures[root_id].get("params", ()), signatures[root_id].get("param_types", ()), strict=True):
        if stream_type(type_name) is not None:
            public.update(f"{stream_endpoint(parameter)}_{suffix}" for suffix in ("valid", "ready", "data"))
    composition = UGLIRDesign(name=design.name, component_libraries=list(design.component_libraries))
    composition.inputs = [port for port in root_definition.inputs if port.name in public]
    composition.outputs = [port for port in root_definition.outputs if port.name in public]
    composition.modules = [*definitions.values(), *buffers.values()]
    root_stream_ports = {f"{stream_endpoint(parameter)}_{suffix}"
                         for parameter in endpoint_types(signatures[root_id]) if "." not in parameter
                         for suffix in ("valid", "ready", "data")}
    root_local_handshake = {"req_valid", "req_ready", "resp_valid", "resp_ready"} if local_streams(signatures[root_id]) else set()
    signals = {}
    low_reset_instances = set()
    for region_id, definition in interfaces.items():
        instance = f"u_{region_id}"
        target = signatures[region_id].get("import_component", region_id)
        composition.resources.append(UGLIRResource("inst", instance, definition.name, target))
        if "import_component" in signatures[region_id]:
            component = signatures[region_id]["import_component"]
            contract = imported_contract(owned_regions[region_id][0])
            reset = contract["protocol"]["reset"]
            if reset["active"] == "lo":
                low_reset_instances.add(instance)
            contract_id = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            composition.resources.append(UGLIRResource(
                "port", f"import_{region_id}",
                f"callable_import<component={component}, profile=req_resp_v1, contract={contract_id}, "
                f"reset_kind={reset['kind']}, reset_active={reset['active']}>", instance,
            ))
        for port in [*definition.inputs, *definition.outputs]:
            if port.name in {"clk", "rst"} or (region_id == root_id and port.name in public and port.name not in root_stream_ports | root_local_handshake):
                signal = port.name
            else:
                signal = f"{region_id}_{port.name}"
                composition.resources.append(UGLIRResource("net", signal, port.type))
            signals[region_id, port.name] = signal
            composition.attachments.append(UGLIRAttach(instance, port.name, signal))

    # Routers see adapter upstream ports. Memory routing still uses the actual
    # function interfaces and captured selectors, not those transport inputs.
    call_signals = dict(signals)
    for callee, buffer in buffers.items():
        instance = f"u_buffer_{callee}"
        composition.resources.append(UGLIRResource("inst", instance, buffer.name, f"buffer_{callee}"))
        arguments = {f"arg{index}": parameter for index, parameter in enumerate(signatures[callee]["params"])}
        upstream = {"req_valid", "req_ready", "resp_valid", "resp_ready", "result", *arguments}
        for port in (*buffer.inputs, *buffer.outputs):
            if port.name in {"clk", "rst"}:
                signal = port.name
            elif port.name in upstream:
                signal = f"buffer_{callee}_{port.name}"
                composition.resources.append(UGLIRResource("net", signal, port.type))
                call_signals[callee, arguments.get(port.name, port.name)] = signal
            else:
                original_port = port.name.removeprefix("callee_")
                signal = signals[callee, arguments.get(original_port, original_port)]
            composition.attachments.append(UGLIRAttach(instance, port.name, signal))

    from .streams import compose_streams
    compose_streams(composition, owned_regions, signatures, root_id, signals, call_signals)

    for callee, callsites in callers.items():
        if callee == root_id:
            if callsites:
                raise ValueError("recursive calls to the selected entry are unsupported")
            continue
        if not callsites:
            raise ValueError(f"unreachable procedure '{callee}' has no invocation source")
        _route_calls(composition, callee, callsites, signatures[callee], call_signals)
    from .memory import compose_memory
    compose_memory(composition, routing_regions, signatures, root_id, signals)
    if low_reset_instances:
        # µglIR uses asserted-high reset throughout. Opaque low-reset packages
        # consume its inverse; the RTL emitter normalizes physical top polarity.
        occupied = {port.name for port in (*composition.inputs, *composition.outputs)}
        occupied.update(constant.name for constant in composition.constants)
        occupied.update(resource.id for resource in composition.resources)
        occupied.update(_uglir_signal_name(resource.kind, resource.id)
                        for resource in composition.resources if resource.kind in {"reg", "net", "mux"})
        inverse, suffix = "rst_n", 0
        while inverse in occupied or _uglir_signal_name("net", inverse) in occupied:
            suffix += 1
            inverse = f"rst_n_{suffix}"
        composition.resources.append(UGLIRResource("net", inverse, "i1"))
        composition.assigns.append(UGLIRAssign(inverse, "!rst"))
        composition.attachments = [
            UGLIRAttach(item.instance, item.port, inverse)
            if item.instance in low_reset_instances and item.port == "rst" else item
            for item in composition.attachments
        ]
    return _apply_signal_naming_convention(composition)


def _choose(choices, fallback):
    expr = fallback
    for condition, value in reversed(choices):
        expr = f"({condition}) ? {value} : ({expr})"
    return expr


def _route_calls(design, callee, callsites, signature, signals):
    """Reserve a stable grant before offering a request; retain it through retirement."""
    count = len(callsites)
    width = max(1, ceil(log2(count)))
    prefix = f"route_{callee}"
    state, owner, cursor = f"{prefix}_state", f"{prefix}_owner", f"{prefix}_cursor"
    grant = f"{prefix}_grant"
    for name, type_name in ((state, "u2"), (owner, f"u{width}"), (cursor, f"u{width}")):
        design.resources.append(UGLIRResource("reg", name, type_name))
    design.resources.append(UGLIRResource("net", grant, f"u{width}"))
    child = lambda port: signals[callee, port]
    caller = lambda index, port: signals[callsites[index][0], f"{callsites[index][1].id}_{port}"]
    valid = [caller(index, "req_valid") for index in range(count)]
    any_valid = " | ".join(valid)
    selections = []
    for first in range(count):
        order = [(first + offset) % count for offset in range(count)]
        selections.append((f"{cursor} == {first}", _choose([(valid[i], str(i)) for i in order], str(first))))
    design.assigns.append(UGLIRAssign(grant, _choose(selections, "0")))

    selected_valid = _choose([(f"{owner} == {i}", valid[i]) for i in range(count)], "false")
    selected_ready = _choose([(f"{owner} == {i}", caller(i, "resp_ready")) for i in range(count)], "false")
    design.assigns.extend([
        UGLIRAssign(child("req_valid"), f"!rst & ({state} == 1) & ({selected_valid})"),
        UGLIRAssign(child("resp_ready"), f"!rst & ({state} == 2) & ({selected_ready})"),
    ])
    for index in range(count):
        selected = f"({owner} == {index})"
        design.assigns.extend([
            UGLIRAssign(caller(index, "req_ready"), f"!rst & ({state} == 1) & {selected} & {child('req_ready')}"),
            UGLIRAssign(caller(index, "resp_valid"), f"!rst & ({state} == 2) & {selected} & {child('resp_valid')}"),
        ])
        node = callsites[index][1]
        if node.result_type not in (None, "void"):
            design.assigns.append(UGLIRAssign(caller(index, "result"), child("result")))
    for argument, (parameter, type_name) in enumerate(zip(signature.get("params", ()), signature.get("param_types", ()), strict=True)):
        if stream_type(type_name) is not None:
            continue
        design.assigns.append(UGLIRAssign(
            child(parameter),
            _choose([(f"{owner} == {i}", caller(i, f"arg{argument}")) for i in range(count)], "0"),
        ))

    accept = f"{child('req_valid')} & {child('req_ready')}"
    retire = f"{child('resp_valid')} & {child('resp_ready')}"
    reserve = f"({state} == 0) & ({any_valid})"
    next_state = _choose([
        (reserve, "1"),
        (f"({state} == 1) & ({accept})", "2"),
        (f"({state} == 2) & ({retire})", "0"),
    ], state)
    next_cursor = _choose([(f"{owner} == {i}", str((i + 1) % count)) for i in range(count)], "0")
    design.seq_blocks.append(UGLIRSeqBlock(
        "clk", "rst",
        [UGLIRSeqUpdate(state, "0"), UGLIRSeqUpdate(owner, "0"), UGLIRSeqUpdate(cursor, "0")],
        [UGLIRSeqUpdate(state, next_state), UGLIRSeqUpdate(owner, grant, reserve),
         UGLIRSeqUpdate(cursor, next_cursor, f"({state} == 2) & ({retire})")],
    ))
