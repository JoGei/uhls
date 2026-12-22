"""Compose separately controlled function definitions using existing µglIR wiring."""

from __future__ import annotations

from copy import deepcopy
from math import ceil, log2

from uhls.backend.hls.memory import MEM_CONTEXT_TYPE, memory_element_type
from uhls.backend.hls.sched.hierarchy import validate_modular_profile
from uhls.backend.hls.sched.regions import procedure_regions
from uhls.backend.hls.sched.timing_contracts import validate_modular_composition_timing
from uhls.backend.hls.uhir.model import UHIRDesign, UHIRPort, UHIRSchedule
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
        signature = signatures[region_id]
        local = UHIRDesign(
            name=f"uhls_fn_{signature['symbol']}", stage="fsm",
            component_libraries=list(design.component_libraries),
            schedule=UHIRSchedule("modular_local"),
        )
        local.inputs = [
            UHIRPort("input", name, MEM_CONTEXT_TYPE if memory_element_type(type_name) else type_name)
            for name, type_name in zip(signature.get("params", ()), signature.get("param_types", ()), strict=True)
        ]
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


def lower_modular_fsm(design: UHIRDesign, component_library=None) -> UGLIRDesign:
    """Compose source function definitions with one shared instance per symbol."""
    from .lower import _apply_signal_naming_convention

    definitions = lower_function_definitions(design, component_library)
    owned_regions = procedure_regions(design)
    signatures = {name: _signature(owned[0]) for name, owned in owned_regions.items()}
    roots = [name for name, signature in signatures.items() if signature.get("entry") is True]
    if len(roots) != 1:
        raise ValueError("modular composition requires exactly one entry procedure")
    root_id = roots[0]
    interfaces = dict(definitions)
    module_names = [design.name, *(interface.name for interface in interfaces.values())]
    if len(set(module_names)) != len(module_names):
        raise ValueError("callable linking requires distinct HDL module names for selected implementations")
    routing_regions = owned_regions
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
    composition = UGLIRDesign(name=design.name, component_libraries=list(design.component_libraries))
    composition.inputs = [port for port in root_definition.inputs if port.name in public]
    composition.outputs = [port for port in root_definition.outputs if port.name in public]
    composition.modules = list(definitions.values())
    signals = {}
    for region_id, definition in interfaces.items():
        instance = f"u_{region_id}"
        composition.resources.append(UGLIRResource("inst", instance, definition.name, region_id))
        for port in [*definition.inputs, *definition.outputs]:
            if port.name in {"clk", "rst"} or (region_id == root_id and port.name in public):
                signal = port.name
            else:
                signal = f"{region_id}_{port.name}"
                composition.resources.append(UGLIRResource("net", signal, port.type))
            signals[region_id, port.name] = signal
            composition.attachments.append(UGLIRAttach(instance, port.name, signal))

    for callee, callsites in callers.items():
        if callee == root_id:
            if callsites:
                raise ValueError("recursive calls to the selected entry are unsupported")
            continue
        if not callsites:
            raise ValueError(f"unreachable procedure '{callee}' has no invocation source")
        _route_calls(composition, callee, callsites, signatures[callee], signals)
    from .memory import compose_memory
    compose_memory(composition, routing_regions, signatures, root_id, signals)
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
    for argument, parameter in enumerate(signature.get("params", ())):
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
