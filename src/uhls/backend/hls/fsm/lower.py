"""Bind-to-FSM lowering entrypoint."""

from __future__ import annotations

from collections import defaultdict

from uhls.utils.graph import topological_sort
from uhls.backend.hls.streams import endpoint_types, is_stream_operation, stream_endpoint, stream_type
from uhls.backend.hls.memory import is_memory_operation, memory_endpoint
from uhls.backend.hls.uhir.timing import TimingExpr
from uhls.backend.hls.uhir.model import (
    UHIRConstant,
    UHIRController,
    UHIRControllerEmit,
    UHIRControllerLink,
    UHIRControllerState,
    UHIRControllerTransition,
    UHIRDesign,
    UHIREdge,
    UHIRMux,
    UHIRNode,
    UHIRPort,
    UHIRRegion,
    UHIRRegionRef,
    UHIRResource,
    UHIRSchedule,
    UHIRSourceMap,
    UHIRValueBinding,
)

FSM_ENCODINGS = ("binary", "one_hot")
_NON_ISSUABLE_CLASSES = frozenset({"CTRL", "ADAPT"})


def lower_bind_to_fsm(design: UHIRDesign, *, encoding: str = "binary") -> UHIRDesign:
    """Lower one bind-stage µhIR design to an fsm-stage controller shell."""
    if design.stage != "bind":
        raise ValueError(f"fsm lowering expects bind-stage µhIR input, got stage '{design.stage}'")
    normalized_encoding = encoding.strip().lower().replace("-", "_")
    if normalized_encoding not in FSM_ENCODINGS:
        supported = ", ".join(FSM_ENCODINGS)
        raise ValueError(f"unsupported fsm encoding '{encoding}'; expected one of: {supported}")
    modular = design.schedule is not None and design.schedule.kind == "modular"
    symbolic = _design_has_symbolic_timing(design)
    if modular:
        _validate_modular_bind_timing(design)
    elif symbolic:
        _validate_supported_dynamic_bind_timing(design)
    else:
        _validate_concrete_bind_timing(design)

    lowered = UHIRDesign(name=design.name, stage="fsm", component_libraries=list(design.component_libraries))
    lowered.inputs = [_clone_port(port) for port in design.inputs]
    lowered.outputs = [_clone_port(port) for port in design.outputs]
    lowered.constants = [_clone_constant(constant) for constant in design.constants]
    lowered.schedule = None if design.schedule is None else UHIRSchedule(design.schedule.kind)
    lowered.resources = [UHIRResource(resource.kind, resource.id, resource.value, resource.target) for resource in design.resources]
    if modular:
        from uhls.backend.hls.callable_imports import imported_contract
        from uhls.backend.hls.sched.regions import procedure_regions

        reserved_names = modular_controller_reserved_names(design)
        lowered.controllers = [
            _build_modular_controller(owned[0], normalized_encoding, reserved_names=reserved_names, regions=owned)
            for owned in procedure_regions(design).values()
            if imported_contract(owned[0]) is None
        ]
    elif symbolic:
        lowered.controllers = [_build_dynamic_controller(design, normalized_encoding)]
        lowered.controllers.extend(_build_dynamic_child_controllers(design, normalized_encoding))
    else:
        lowered.controllers = [_build_static_controller(design, normalized_encoding)]
    lowered.regions = [_clone_fsm_region(region) for region in design.regions]
    return lowered


def _validate_modular_bind_timing(design: UHIRDesign) -> None:
    """Check the capacity-one scalar profile without falling back to flattening."""
    from uhls.backend.hls.sched.hierarchy import (
        _dependency_order, modular_predecessors, validate_modular_profile,
    )
    from uhls.backend.hls.sched.regions import is_loop_carry, procedure_regions

    # Older saved serial modular artifacts predate complete source/sink
    # signatures. Dependency-controlled designs use the full current contract.
    if any(node.attributes.get("control_model") == "dependency" or node.opcode == "loop"
           for region in design.regions for node in region.nodes):
        validate_modular_profile(design)
    owned_regions = procedure_regions(design)
    region_ids = set(owned_regions)
    all_region_ids = {region.id for region in design.regions}
    for region in design.regions:
        sources = [node for node in region.nodes if node.attributes.get("role") == "source"]
        if len(sources) != 1 or (region.kind == "procedure" and not isinstance(sources[0].attributes.get("symbol"), str)):
            raise ValueError(f"modular region '{region.id}' must declare one source and procedures require symbol=...")
        dependency_control = sources[0].attributes.get("control_model") == "dependency"
        for node in region.nodes:
            if node.opcode == "print":
                raise ValueError(f"modular fsm lowering does not yet support '{node.opcode}' node '{node.id}'")
            for name in ("phase", "start", "end"):
                value = node.attributes.get(name)
                if type(value) is not int or value < 0:
                    raise ValueError(f"modular node '{node.id}' must declare a non-negative integer {name}")
            if node.attributes["end"] < node.attributes["start"]:
                raise ValueError(f"modular node '{node.id}' has end < start")
            if is_stream_operation(node):
                endpoint = stream_endpoint(node.operands[0])
                if not dependency_control or node.attributes.get("timing") != "stream" or node.attributes.get("handshake") != "ready_valid":
                    raise ValueError(f"stream operation '{node.id}' requires dependency control and ready_valid timing")
                if node.attributes.get("capacity") != 1 or node.attributes.get("completion") != f"fire_{endpoint}":
                    raise ValueError(f"stream operation '{node.id}' has a stale completion contract")
                for name in ("delay", "ii"):
                    value = node.attributes.get(name)
                    if not isinstance(value, TimingExpr) or str(value) != f"symb_{name}_{node.id}":
                        raise ValueError(f"stream operation '{node.id}' has stale {name}; rerun scheduling")
                if node.attributes["start"] != 0 or node.attributes["end"] != 0 or "bind" in node.attributes or "capture_step" in node.attributes:
                    raise ValueError(f"stream operation '{node.id}' must be an event without a fixed capture step")
                if node.opcode == "pop" and not isinstance(node.attributes.get("result_register"), str):
                    raise ValueError(f"stream read '{node.id}' requires owned result storage")
                if node.opcode == "push" and "result_register" in node.attributes:
                    raise ValueError(f"stream write '{node.id}' cannot declare result storage")
            elif is_memory_operation(node):
                if not dependency_control:
                    raise ValueError(f"modular memory operation '{node.id}' requires dependency control")
                if node.attributes.get("timing") != "memory" or node.attributes.get("handshake") != "req_resp":
                    raise ValueError(f"modular memory operation '{node.id}' must use timing=memory handshake=req_resp")
                if node.attributes.get("capacity") != 1:
                    raise ValueError(f"modular memory operation '{node.id}' must declare capacity=1")
                for name, expected in (
                    ("delay", f"symb_delay_{node.id}"),
                    ("ii", f"symb_ii_{node.id}"),
                    ("ready", f"req_ready_{memory_endpoint(node)}"),
                    ("completion", f"resp_fire_{memory_endpoint(node)}"),
                ):
                    value = node.attributes.get(name)
                    if str(value) != expected or (name in {"delay", "ii"} and not isinstance(value, TimingExpr)):
                        raise ValueError(f"modular memory operation '{node.id}' has a stale {name} contract; rerun sched/bind")
                if node.attributes["start"] != 0 or node.attributes["end"] != 0:
                    raise ValueError(f"modular memory operation '{node.id}' must use local start=end=0")
                if "bind" in node.attributes or "capture_step" in node.attributes:
                    raise ValueError(f"modular memory operation '{node.id}' cannot use a fixed FU binding or capture step")
                if node.opcode == "load" and not isinstance(node.attributes.get("result_register"), str):
                    raise ValueError(f"modular load '{node.id}' requires owned result storage")
                if node.opcode == "store" and "result_register" in node.attributes:
                    raise ValueError(f"modular store '{node.id}' cannot declare result storage")
            elif node.opcode == "call":
                if node.attributes.get("timing") != "handshake" or node.attributes.get("handshake") != "req_resp":
                    raise ValueError(f"modular call '{node.id}' must use timing=handshake handshake=req_resp")
                if node.attributes.get("child") not in region_ids:
                    raise ValueError(f"modular call '{node.id}' references an unknown procedure")
                if node.attributes.get("capacity") != 1:
                    raise ValueError(f"modular call '{node.id}' must declare capacity=1")
            elif node.opcode == "branch":
                if not dependency_control or len(node.operands) != 1:
                    raise ValueError(f"modular branch '{node.id}' requires dependency control and one condition")
                if any(node.attributes.get(key) not in all_region_ids for key in ("true_child", "false_child")):
                    raise ValueError(f"modular branch '{node.id}' references an unknown arm region")
            elif node.opcode == "loop":
                if not dependency_control or node.operands:
                    raise ValueError(f"modular loop '{node.id}' requires dependency control and a header condition")
                if any(node.attributes.get(key) not in all_region_ids for key in ("header_child", "body_child")):
                    raise ValueError(f"modular loop '{node.id}' references an unknown iteration region")
            elif not isinstance(node.attributes.get("delay"), int):
                raise ValueError(f"modular primitive '{node.id}' must have a concrete delay")
            elif dependency_control and (
                node.attributes["delay"] < 0
                or node.attributes["end"] != node.attributes["start"] + max(1, node.attributes["delay"]) - 1
            ):
                raise ValueError(f"modular primitive '{node.id}' has timing inconsistent with its allocated delay")
            register = node.attributes.get("result_register")
            if register is not None and not isinstance(register, str):
                raise ValueError(f"modular node '{node.id}' has an invalid result_register")
            if register is not None and node.opcode not in {"call", "branch", "loop"} and not is_memory_operation(node) and not is_stream_operation(node) and not is_loop_carry(node):
                capture_step = node.attributes.get("capture_step")
                if type(capture_step) is not int or capture_step < node.attributes["start"]:
                    raise ValueError(f"modular node '{node.id}' must declare capture_step >= start")
                if dependency_control and capture_step != node.attributes["end"]:
                    raise ValueError(f"modular node '{node.id}' must capture at its declared end step")
        if dependency_control:
            nodes = {node.id: node for node in region.nodes}
            phases: dict[int, list[UHIRNode]] = defaultdict(list)
            dependencies = modular_predecessors(region)
            _dependency_order(region, dependencies)
            for node_id, predecessors in dependencies.items():
                consumer = nodes[node_id]
                phases[consumer.attributes["phase"]].append(consumer)
                for predecessor in predecessors:
                    producer = nodes[predecessor]
                    if producer.attributes["phase"] != consumer.attributes["phase"] or producer.opcode in {"call", "branch", "loop"} or is_memory_operation(producer) or is_stream_operation(producer):
                        continue
                    if consumer.attributes["start"] < producer.attributes["start"] + producer.attributes["delay"]:
                        raise ValueError(f"modular schedule violates dependency '{region.id}/{predecessor} -> {node_id}'")
            for phase, members in phases.items():
                if any(node.opcode in {"call", "branch", "loop"} or is_memory_operation(node) or is_stream_operation(node) for node in members) and len(members) != 1:
                    raise ValueError(f"modular region '{region.id}' phase {phase} must isolate one call, branch, loop or memory operation")


def modular_controller_reserved_names(design: UHIRDesign) -> tuple[str, ...]:
    """Public/global declarations unavailable to generated progress registers."""
    names = {port.name for port in (*design.inputs, *design.outputs)}
    names.update(constant.name for constant in design.constants)
    for resource in design.resources:
        names.add(resource.id)
        names.add(resource.id + ("_q" if resource.kind == "reg" else "_n"))
    return tuple(sorted(names))


def _build_modular_controller(region: UHIRRegion, encoding: str, *, reserved_names=(), regions=None) -> UHIRController:
    source = next(node for node in region.nodes if node.attributes.get("role") == "source")
    if source.attributes.get("control_model") == "dependency":
        return _build_dependency_modular_controller(region, encoding, reserved_names=reserved_names, regions=regions)
    # Older saved modular artifacts describe an explicitly serial phase list.
    return _build_serial_modular_controller(region, encoding)


def _build_dependency_modular_controller(region: UHIRRegion, encoding: str, *, reserved_names=(), regions=None) -> UHIRController:
    """One activation controller with independent fixed segments and calls.

    A phase counter is zero before launch, step+1 while executing that step,
    and last_step+2 after completion. Once launched it never stalls. Calls
    retain separate accepted/completed state, including void response tokens.
    Loop iterations reuse owned regions after an atomic carry commit and reset
    of their entire control subtree; only one iteration can be active at once.
    """
    from uhls.backend.hls.sched.hierarchy import (
        modular_phase_dependencies, modular_predecessors, modular_static_phases,
    )
    from uhls.backend.hls.sched.regions import is_loop_carry

    regions = tuple(regions) if regions is not None else (region,)
    phases = {(local.id, phase): members for local in regions
              for phase, members in modular_static_phases(local).items()}
    predecessors = {node_id: deps for local in regions for node_id, deps in modular_predecessors(local).items()}
    phase_dependencies = {(local.id, phase): deps for local in regions
                          for phase, deps in modular_phase_dependencies(local).items()}
    nodes = {node.id: node for local in regions for node in local.nodes}
    node_regions = {node.id: local.id for local in regions for node in local.nodes}
    ordered_nodes = sorted(nodes.values(), key=lambda node: node.id)
    source = next(node for node in region.nodes if node.attributes.get("role") == "source")
    occupied = set(reserved_names) | set(source.attributes.get("params", ()))
    occupied.update(("state", "state_q", "next_state", "next_state_n", "req_fire", "resp_fire"))
    occupied.update(mapping.source_id for local in regions for mapping in local.mappings)
    for node in ordered_nodes:
        occupied.add(node.id)
        occupied.update(node.operands)
        for attr in ("bind", "result_register"):
            if isinstance(node.attributes.get(attr), str):
                occupied.update((node.attributes[attr], f"{node.attributes[attr]}_q", f"{node.attributes[attr]}_n"))
        if node.opcode == "call":
            occupied.update(f"{node.id}_{suffix}" for suffix in ("req_valid", "req_ready", "resp_valid", "resp_ready", "result"))
            occupied.update(f"{node.id}_arg{index}" for index in range(len(node.operands) - 1))
        elif is_memory_operation(node):
            occupied.update(f"{memory_endpoint(node)}_{suffix}" for suffix in (
                "req_valid", "req_ready", "resp_valid", "resp_ready", "addr", "write", "wdata", "be", "object", "rdata",
            ))

    def allocate(base):
        candidate, suffix = base, 0
        while candidate in occupied or f"{candidate}_q" in occupied:
            suffix += 1
            candidate = f"{base}_{suffix}"
        occupied.update((candidate, f"{candidate}_q"))
        return candidate

    counter_names = {
        key: allocate(f"progress_phase_{key[1]}" if key[0] == region.id else f"progress_{key[0]}_phase_{key[1]}")
        for key in phases
    }
    issued_names = {node.id: allocate(f"issued_{node.id}") for node in ordered_nodes if node.opcode == "call" or is_memory_operation(node)}
    done_names = {node.id: allocate(f"completed_{node.id}") for node in ordered_nodes if node.opcode in {"call", "branch"} or is_memory_operation(node) or is_stream_operation(node)}
    branches = [node for node in ordered_nodes if node.opcode == "branch"]
    loops = [node for node in ordered_nodes if node.opcode == "loop"]
    started_names = {node.id: allocate(f"started_{node.id}") for node in branches}
    selector_names = {node.id: allocate(f"selected_{node.id}") for node in (*branches, *loops)}
    # 0: awaiting entry, 1: header, 2: captured decision, 3: body, 4: complete.
    loop_states = {node.id: allocate(f"loop_state_{node.id}") for node in loops}
    active = {region.id: "true"}
    for node in branches:
        active[node.attributes["true_child"]] = f"{started_names[node.id]} && {selector_names[node.id]}"
        active[node.attributes["false_child"]] = f"{started_names[node.id]} && !{selector_names[node.id]}"
    for node in loops:
        active[node.attributes["header_child"]] = f"{loop_states[node.id]} == 1"
        active[node.attributes["body_child"]] = f"{loop_states[node.id]} == 3"
    if set(active) != {local.id for local in regions}:
        raise ValueError(f"procedure '{region.id}' contains regions without a unique control activation")
    registers: list[str] = []
    emits = [UHIRControllerEmit("IDLE", {"req_ready": True}),
             UHIRControllerEmit("DONE", {"resp_valid": True})]
    completed: dict[str, list[str]] = {local.id: [] for local in regions}
    progress_by_region: dict[str, list[str]] = {local.id: [] for local in regions}
    for (region_id, _), counter in counter_names.items():
        progress_by_region[region_id].append(counter)
    for node in ordered_nodes:
        if node.opcode == "call" or is_memory_operation(node):
            progress_by_region[node_regions[node.id]].extend((issued_names[node.id], done_names[node.id]))
        elif is_stream_operation(node):
            progress_by_region[node_regions[node.id]].append(done_names[node.id])
        elif node.opcode == "branch":
            progress_by_region[node_regions[node.id]].extend((started_names[node.id], selector_names[node.id], done_names[node.id]))
        elif node.opcode == "loop":
            progress_by_region[node_regions[node.id]].extend((loop_states[node.id], selector_names[node.id]))

    def conjoin(parts):
        return " && ".join(f"({part})" for part in parts) or "true"

    def available(node_id: str) -> str:
        node = nodes[node_id]
        if node.opcode == "loop":
            return f"{loop_states[node.id]} == 4"
        if is_loop_carry(node):
            return "true"  # Entry/commit installed this iteration's carry value.
        if node.opcode in {"call", "branch"} or is_memory_operation(node) or is_stream_operation(node):
            return done_names[node.id]
        step = node.attributes.get("capture_step", node.attributes["end"])
        return f"{counter_names[node_regions[node_id], node.attributes['phase']]} >= {step + 2}"

    for phase, members in phases.items():
        counter = counter_names[phase]
        last_step = max(node.attributes["end"] for node in members)
        final = last_step + 2
        registers.append(f"{counter}:u{max(1, final.bit_length())}")
        completed[phase[0]].append(f"{counter} == {final}")
        deps = conjoin(available(node_id) for node_id in phase_dependencies[phase])
        if phase[0] != region.id:
            deps = conjoin((active[phase[0]], deps))
        emits.append(UHIRControllerEmit("RUN", {
            "when": f"({counter} == 0) && ({deps})", "update": (f"{counter}<-1",),
        }))
        emits.append(UHIRControllerEmit("RUN", {
            "when": f"({counter} >= 1) && ({counter} < {final})", "update": (f"{counter}<-{counter} + 1",),
        }))
        for node in members:
            bind = node.attributes.get("bind")
            if _is_issuable_binding(bind, node.attributes.get("class")):
                emits.append(UHIRControllerEmit("RUN", {
                    "when": f"{counter} == {node.attributes['start'] + 1}", "issue": (f"{bind}<-{node.id}",),
                }))
            register = node.attributes.get("result_register")
            if isinstance(register, str):
                emits.append(UHIRControllerEmit("RUN", {
                    "when": f"{counter} == {node.attributes['capture_step'] + 1}",
                    "capture": (f"{register}<-{node.id}",), "latch": (register,),
                }))

    inputs = [UHIRPort("input", "req_valid", "i1"), UHIRPort("input", "resp_ready", "i1")]
    outputs = [UHIRPort("output", "req_ready", "i1"), UHIRPort("output", "resp_valid", "i1")]
    for node in ordered_nodes:
        if node.opcode != "call" and not is_memory_operation(node):
            continue
        issued, done = issued_names[node.id], done_names[node.id]
        registers.extend((f"{issued}:i1", f"{done}:i1"))
        completed[node_regions[node.id]].append(done)
        deps = conjoin(available(node_id) for node_id in predecessors[node.id])
        if node_regions[node.id] != region.id:
            deps = conjoin((active[node_regions[node.id]], deps))
        endpoint = memory_endpoint(node) if is_memory_operation(node) else node.id
        req_fire = f"{endpoint}_req_valid && {endpoint}_req_ready"
        resp_fire = f"{endpoint}_resp_valid && {endpoint}_resp_ready"
        offer = f"!{issued} && ({deps})"
        # A memory response may accompany acceptance. Result storage is
        # reserved already, so readiness must not wait for the issued flop.
        response_ready = f"!{done} && ({issued} || ({offer}))" if is_memory_operation(node) else f"{issued} && !{done}"
        emits.extend((
            UHIRControllerEmit("RUN", {"when": offer, f"{endpoint}_req_valid": True}),
            UHIRControllerEmit("RUN", {"when": response_ready, f"{endpoint}_resp_ready": True}),
            UHIRControllerEmit("RUN", {"when": req_fire, "update": (f"{issued}<-1",)}),
        ))
        response: dict = {"when": resp_fire, "update": (f"{done}<-1",)}
        register = node.attributes.get("result_register")
        if isinstance(register, str):
            response.update(capture=(f"{register}<-{node.id}",), latch=(register,))
        emits.append(UHIRControllerEmit("RUN", response))
        inputs.extend((UHIRPort("input", f"{endpoint}_req_ready", "i1"), UHIRPort("input", f"{endpoint}_resp_valid", "i1")))
        outputs.extend((UHIRPort("output", f"{endpoint}_req_valid", "i1"), UHIRPort("output", f"{endpoint}_resp_ready", "i1")))
    for parameter, type_name in endpoint_types(source).items():
        endpoint_type = stream_type(type_name)
        if endpoint_type is None:
            continue
        endpoint = stream_endpoint(parameter)
        incoming, outgoing = ("valid", "ready") if endpoint_type[0] == "in" else ("ready", "valid")
        inputs.append(UHIRPort("input", f"{endpoint}_{incoming}", "i1"))
        outputs.append(UHIRPort("output", f"{endpoint}_{outgoing}", "i1"))
    for node in ordered_nodes:
        if not is_stream_operation(node):
            continue
        done = done_names[node.id]
        registers.append(f"{done}:i1")
        completed[node_regions[node.id]].append(done)
        deps = conjoin(available(node_id) for node_id in predecessors[node.id])
        endpoint = stream_endpoint(node.operands[0])
        if node_regions[node.id] != region.id:
            deps = conjoin((active[node_regions[node.id]], deps))
        offer = f"!{done} && ({deps})"
        signal = "ready" if node.opcode == "pop" else "valid"
        emits.append(UHIRControllerEmit("RUN", {
            "when": offer, f"{endpoint}_{signal}": True, "stream_node": node.id,
        }))
        transfer = {"when": f"({offer}) && {endpoint}_valid && {endpoint}_ready", "update": (f"{done}<-1",)}
        register = node.attributes.get("result_register")
        if isinstance(register, str):
            transfer.update(capture=(f"{register}<-{node.id}",), latch=(register,))
        emits.append(UHIRControllerEmit("RUN", transfer))
    for node in branches:
        completed[node_regions[node.id]].append(done_names[node.id])
    for node in loops:
        completed[node_regions[node.id]].append(f"{loop_states[node.id]} == 4")
    for node in branches:
        started, selected, done = started_names[node.id], selector_names[node.id], done_names[node.id]
        registers.extend((f"{started}:i1", f"{selected}:i1", f"{done}:i1"))
        deps = conjoin((active[node_regions[node.id]], *(available(pred) for pred in predecessors[node.id])))
        child_done = f"({selected} ? ({conjoin(completed[node.attributes['true_child']])}) : ({conjoin(completed[node.attributes['false_child']])}))"
        emits.extend((
            UHIRControllerEmit("RUN", {
                "when": f"!{started} && ({deps})", "update": (f"{started}<-1",),
                "capture": (f"{selected}<-{node.id}",),
            }),
            UHIRControllerEmit("RUN", {
                "when": f"{started} && !{done} && {child_done}", "update": (f"{done}<-1",),
            }),
        ))
    reset_emits = []
    for node in loops:
        state, selected = loop_states[node.id], selector_names[node.id]
        header, body = node.attributes["header_child"], node.attributes["body_child"]
        registers.extend((f"{state}:u3", f"{selected}:i1"))
        carries = [member for member in ordered_nodes if is_loop_carry(member) and member.attributes["loop_owner"] == node.id]
        initial = tuple(f"{carry.attributes['result_register']}<-{carry.attributes['initial_operand']}" for carry in carries)
        backedge = tuple(f"{carry.attributes['result_register']}<-{carry.attributes['backedge_operand']}" for carry in carries)
        deps = conjoin((active[node_regions[node.id]], *(available(pred) for pred in predecessors[node.id])))
        commit = conjoin((f"{state} == 3", conjoin(completed[body])))
        predicate = selected if node.attributes.get("continue_on_true", True) else f"!{selected}"
        emits.extend((
            UHIRControllerEmit("RUN", {
                "when": f"({state} == 0) && ({deps})", "update": (f"{state}<-1",), "transfer": initial,
            }),
            UHIRControllerEmit("RUN", {
                "when": conjoin((f"{state} == 1", conjoin(completed[header]))),
                "capture": (f"{selected}<-{node.id}",), "update": (f"{state}<-2",),
            }),
            UHIRControllerEmit("RUN", {
                "when": f"({state} == 2) && ({predicate})", "update": (f"{state}<-3",),
            }),
            UHIRControllerEmit("RUN", {
                "when": f"({state} == 2) && !({predicate})", "update": (f"{state}<-4",),
            }),
            UHIRControllerEmit("RUN", {
                "when": commit, "update": (f"{state}<-1",), "transfer": backedge,
            }),
        ))
        subtree = {header, body}
        while True:
            expanded = subtree | {local.id for local in regions if local.parent in subtree}
            if expanded == subtree:
                break
            subtree = expanded
        reset = tuple(f"{name}<-0" for local in regions if local.id in subtree for name in progress_by_region[local.id])
        if reset:
            reset_emits.append(UHIRControllerEmit("RUN", {"when": commit, "update": reset}))
    # Storage lowering gives earlier guarded assignments priority. Iteration
    # reset must win over any update in a nested region at the boundary edge.
    emits[2:2] = reset_emits
    attributes = {"encoding": encoding, "protocol": "req_resp", "completion_order": "in_order",
                  "capacity": 1, "overlap": False, "region": region.id, "function": source.attributes["symbol"],
                  "control_model": "dependency", "registers": tuple(registers)}
    if branches:
        attributes["branch_selectors"] = tuple(f"{node.id}:{selector_names[node.id]}" for node in branches)
    return UHIRController(
        name=f"C_{region.id}",
        attributes=attributes,
        inputs=inputs, outputs=outputs,
        states=[UHIRControllerState(name, {"code": _state_code(index, encoding)})
                for index, name in enumerate(("IDLE", "RUN", "DONE"))],
        transitions=[
            UHIRControllerTransition("IDLE", "RUN", {"when": "req_valid && req_ready"}),
            UHIRControllerTransition("RUN", "DONE", {"when": conjoin(completed[region.id])}),
            UHIRControllerTransition("DONE", "IDLE", {"when": "resp_valid && resp_ready"}),
        ], emits=emits,
    )


def _build_serial_modular_controller(region: UHIRRegion, encoding: str) -> UHIRController:
    """Build local fixed schedules separated by accepted call transactions.

    Calls expose endpoints owned by this procedure. Physical instance sharing
    and arbitration are composition concerns, rather than private child links.
    """
    phases: dict[int, list[UHIRNode]] = defaultdict(list)
    for node in region.nodes:
        phases[node.attributes["phase"]].append(node)

    state_names = ["IDLE"]
    transitions: list[UHIRControllerTransition] = []
    emits = [
        UHIRControllerEmit("IDLE", {"req_ready": True}),
        UHIRControllerEmit("DONE", {"resp_valid": True}),
    ]
    # Each entry records the first/last state of a phase and its completion
    # condition. A false handshake guard means the state must hold.
    segments: list[tuple[str, str, str | None]] = []
    for phase, nodes in sorted(phases.items()):
        calls = [node for node in nodes if node.opcode == "call"]
        if calls:
            if len(calls) != 1 or any(node.opcode not in {"call", "nop"} for node in nodes):
                raise ValueError(f"modular procedure '{region.id}' phase {phase} must isolate one call")
            call = calls[0]
            send, wait = f"SEND_{call.id}", f"WAIT_{call.id}"
            state_names.extend((send, wait))
            req_fire = f"{call.id}_req_valid && {call.id}_req_ready"
            resp_fire = f"{call.id}_resp_valid && {call.id}_resp_ready"
            transitions.append(UHIRControllerTransition(send, wait, {"when": req_fire}))
            emits.append(UHIRControllerEmit(send, {f"{call.id}_req_valid": True}))
            emits.append(UHIRControllerEmit(wait, {f"{call.id}_resp_ready": True}))
            register = call.attributes.get("result_register")
            if isinstance(register, str):
                emits.append(UHIRControllerEmit(wait, {
                    "capture": (f"{register}<-{call.id}",),
                    "latch": (register,),
                    "when": resp_fire,
                }))
            segments.append((send, wait, resp_fire))
            continue

        actions: dict[int, dict[str, list[str]]] = defaultdict(lambda: {"issue": [], "capture": [], "latch": []})
        last_step = max((node.attributes["end"] for node in nodes), default=0)
        for node in nodes:
            bind = node.attributes.get("bind")
            if _is_issuable_binding(bind, node.attributes.get("class")):
                actions[node.attributes["start"]]["issue"].append(f"{bind}<-{node.id}")
            register = node.attributes.get("result_register")
            if isinstance(register, str):
                capture_step = node.attributes["capture_step"]
                actions[capture_step]["capture"].append(f"{register}<-{node.id}")
                actions[capture_step]["latch"].append(register)
                last_step = max(last_step, capture_step)
        local_states = [f"P{phase}_T{step}" for step in range(last_step + 1)]
        state_names.extend(local_states)
        for source, target in zip(local_states, local_states[1:]):
            transitions.append(UHIRControllerTransition(source, target))
        for step, step_actions in sorted(actions.items()):
            attrs = {key: tuple(sorted(values)) for key, values in step_actions.items() if values}
            if attrs:
                emits.append(UHIRControllerEmit(local_states[step], attrs))
        segments.append((local_states[0], local_states[-1], None))

    state_names.append("DONE")
    transitions.insert(0, UHIRControllerTransition(
        "IDLE", segments[0][0] if segments else "DONE", {"when": "req_valid && req_ready"}
    ))
    for index, (_, last_state, completion) in enumerate(segments):
        target = segments[index + 1][0] if index + 1 < len(segments) else "DONE"
        transitions.append(UHIRControllerTransition(last_state, target, {} if completion is None else {"when": completion}))
    transitions.append(UHIRControllerTransition("DONE", "IDLE", {"when": "resp_valid && resp_ready"}))

    inputs = [UHIRPort("input", "req_valid", "i1"), UHIRPort("input", "resp_ready", "i1")]
    outputs = [UHIRPort("output", "req_ready", "i1"), UHIRPort("output", "resp_valid", "i1")]
    for node in region.nodes:
        if node.opcode == "call":
            inputs.extend((UHIRPort("input", f"{node.id}_req_ready", "i1"), UHIRPort("input", f"{node.id}_resp_valid", "i1")))
            outputs.extend((UHIRPort("output", f"{node.id}_req_valid", "i1"), UHIRPort("output", f"{node.id}_resp_ready", "i1")))
    source = next(node for node in region.nodes if node.attributes.get("role") == "source")
    return UHIRController(
        name=f"C_{region.id}",
        attributes={"encoding": encoding, "protocol": "req_resp", "completion_order": "in_order",
                    "capacity": 1, "overlap": False, "region": region.id, "function": source.attributes["symbol"]},
        inputs=inputs, outputs=outputs,
        states=[UHIRControllerState(name, {"code": _state_code(index, encoding)}) for index, name in enumerate(state_names)],
        transitions=transitions, emits=emits,
    )


def _validate_concrete_bind_timing(design: UHIRDesign) -> None:
    """Reject symbolic bind timing until dynamic FSM synthesis exists."""
    for region in design.regions:
        if region.steps is not None and any(isinstance(value, TimingExpr) for value in region.steps):
            raise ValueError(
                f"fsm lowering currently requires concrete bind timing; region '{region.id}' has symbolic steps"
            )
        if isinstance(region.latency, TimingExpr):
            raise ValueError(
                f"fsm lowering currently requires concrete bind timing; region '{region.id}' has symbolic latency"
            )
        if isinstance(region.initiation_interval, TimingExpr):
            raise ValueError(
                f"fsm lowering currently requires concrete bind timing; region '{region.id}' has symbolic ii"
            )
        for node in region.nodes:
            delay = node.attributes.get("delay")
            start = node.attributes.get("start")
            end = node.attributes.get("end")
            if isinstance(delay, TimingExpr) or isinstance(start, TimingExpr) or isinstance(end, TimingExpr):
                raise ValueError(
                    "fsm lowering currently requires concrete bind timing; "
                    f"node '{region.id}/{node.id}' still carries symbolic delay/start/end"
                )


def _validate_supported_dynamic_bind_timing(design: UHIRDesign) -> None:
    """Reject dynamic bind features that the current recursive FSM model cannot consume."""
    root_regions = _root_regions(design)
    if len(root_regions) != 1:
        raise ValueError("dynamic fsm lowering currently expects exactly one top-level scheduled region")


def _build_dynamic_controller(design: UHIRDesign, encoding: str) -> UHIRController:
    """Build one coarse-grained dynamic controller over one symbolic top-level region."""
    # TODO: recursive dynamic FSM synthesis should introduce child controllers with
    # the internal handshake {act_valid, done_ready} -> {act_ready, done_valid} instead of
    # flattening all dynamic hierarchy progress into this one coarse controller.
    root_region = _root_regions(design)[0]
    phases = _collect_dynamic_phases(root_region)
    phase_ids = sorted(phases)

    state_names = ["IDLE"]
    for phase_id in phase_ids:
        state_names.append(f"P{phase_id}")
        symbolic_nodes = [node for node in phases[phase_id] if _is_symbolic_hierarchy_node(node)]
        if symbolic_nodes:
            if len(symbolic_nodes) == 1:
                state_names.append(f"WAIT_{symbolic_nodes[0].id}")
            else:
                state_names.append(f"WAIT_P{phase_id}")
    state_names.append("DONE")

    states = [
        UHIRControllerState(name=state_name, attributes={"code": _state_code(index, encoding)})
        for index, state_name in enumerate(state_names)
    ]

    transitions: list[UHIRControllerTransition] = []
    emits: list[UHIRControllerEmit] = [
        UHIRControllerEmit("IDLE", {"req_ready": True}),
        UHIRControllerEmit("DONE", {"resp_valid": True}),
    ]

    first_phase = phase_ids[0] if phase_ids else None
    if first_phase is None:
        transitions.append(UHIRControllerTransition("IDLE", "DONE", {"when": "req_valid && req_ready"}))
    else:
        first_when = _conjoin_conditions(("req_valid && req_ready", _dynamic_phase_ready_condition(phases[first_phase])))
        transitions.append(UHIRControllerTransition("IDLE", f"P{first_phase}", {"when": first_when}))

    for index, phase_id in enumerate(phase_ids):
        phase_state = f"P{phase_id}"
        phase_nodes = phases[phase_id]
        symbolic_nodes = [node for node in phase_nodes if _is_symbolic_hierarchy_node(node)]
        issue_actions = sorted(
            f"{bind}<-{node.id}"
            for node in phase_nodes
            if _is_issuable_binding((bind := node.attributes.get("bind")), node.attributes.get("class"))
        )
        activate_actions = sorted(node.id for node in symbolic_nodes)
        emit_attrs: dict[str, object] = {}
        if issue_actions:
            emit_attrs["issue"] = tuple(issue_actions)
        if activate_actions:
            emit_attrs["activate"] = tuple(activate_actions)
        if emit_attrs:
            emits.append(UHIRControllerEmit(phase_state, emit_attrs))

        next_state = "DONE" if index == len(phase_ids) - 1 else f"P{phase_ids[index + 1]}"
        if symbolic_nodes:
            wait_state = f"WAIT_{symbolic_nodes[0].id}" if len(symbolic_nodes) == 1 else f"WAIT_P{phase_id}"
            transitions.append(UHIRControllerTransition(phase_state, wait_state))
            wait_when = _dynamic_phase_completion_condition(symbolic_nodes)
            transition_attrs = {} if wait_when is None else {"when": wait_when}
            transitions.append(UHIRControllerTransition(wait_state, next_state, transition_attrs))
        else:
            ready_when = _dynamic_phase_ready_condition(phases[phase_ids[index + 1]]) if next_state.startswith("P") else None
            transition_attrs = {} if ready_when is None else {"when": ready_when}
            transitions.append(UHIRControllerTransition(phase_state, next_state, transition_attrs))

    transitions.append(UHIRControllerTransition("DONE", "IDLE", {"when": "resp_valid && resp_ready"}))

    return UHIRController(
        name="C0",
        attributes={
            "encoding": encoding,
            "protocol": "req_resp",
            "completion_order": "in_order",
            "overlap": True,
            "region": root_region.id,
        },
        inputs=[
            UHIRPort("input", "req_valid", "i1"),
            UHIRPort("input", "resp_ready", "i1"),
        ],
        outputs=[
            UHIRPort("output", "req_ready", "i1"),
            UHIRPort("output", "resp_valid", "i1"),
        ],
        states=states,
        transitions=transitions,
        emits=emits,
        links=_build_dynamic_top_level_links(root_region),
    )


def _build_dynamic_child_controllers(design: UHIRDesign, encoding: str) -> list[UHIRController]:
    """Build recursive child controllers for supported dynamic hierarchy nodes."""
    region_by_id = {region.id: region for region in design.regions}
    controllers: list[UHIRController] = []
    seen_regions: set[str] = set()
    for region in design.regions:
        for node in region.nodes:
            if node.attributes.get("timing") != "symbolic":
                continue
            child_id = node.attributes.get("child")
            if node.opcode == "loop":
                if not isinstance(child_id, str) or child_id in seen_regions:
                    continue
                child_region = region_by_id.get(child_id)
                if child_region is None:
                    continue
                controllers.append(_build_dynamic_loop_child_controller(node, child_region, region_by_id, encoding))
                seen_regions.add(child_id)
            elif node.opcode == "call":
                if not isinstance(child_id, str) or child_id in seen_regions:
                    continue
                child_region = region_by_id.get(child_id)
                if child_region is None:
                    continue
                controllers.append(_build_dynamic_call_child_controller(node, child_region, region_by_id, encoding))
                seen_regions.add(child_id)
            elif node.opcode == "branch":
                if node.id in seen_regions:
                    continue
                controllers.append(_build_dynamic_branch_child_controller(node, region_by_id, encoding))
                seen_regions.add(node.id)
            else:
                continue
    return controllers


def _build_dynamic_top_level_links(root_region: UHIRRegion) -> list[UHIRControllerLink]:
    """Build explicit parent-to-child controller links for one dynamic top-level controller."""
    links: list[UHIRControllerLink] = []
    for node in root_region.nodes:
        if node.opcode not in {"loop", "call", "branch"} or node.attributes.get("timing") != "symbolic":
            continue
        if node.opcode == "branch":
            child_name = f"C_{node.id}"
        else:
            child_id = node.attributes.get("child")
            if not isinstance(child_id, str):
                continue
            child_name = f"C_{child_id}"
        links.append(
            UHIRControllerLink(
                child=child_name,
                node=node.id,
                attributes={
                    "act": ("activate", "act_valid"),
                    "ready": ("ready", "act_ready"),
                    "done": ("completion", "done_valid"),
                    "done_ready": ("resp_ready", "done_ready"),
                },
            )
        )
    return links


def _build_dynamic_branch_child_controller(
    branch_node: UHIRNode,
    region_by_id: dict[str, UHIRRegion],
    encoding: str,
) -> UHIRController:
    """Build one recursive controller for one dynamic branch node."""
    true_child = branch_node.attributes.get("true_child")
    false_child = branch_node.attributes.get("false_child")
    if not isinstance(true_child, str) or not isinstance(false_child, str):
        raise ValueError(f"dynamic branch node '{branch_node.id}' must declare true_child/false_child")
    condition = branch_node.attributes.get("branch_condition")
    if not isinstance(condition, str) or not condition:
        raise ValueError(f"dynamic branch node '{branch_node.id}' is missing branch_condition=...")

    true_max_step = _concrete_subtree_max_end(true_child, region_by_id)
    false_max_step = _concrete_subtree_max_end(false_child, region_by_id)
    state_names = [
        "IDLE",
        *[f"TRUE_T{time_step}" for time_step in range(true_max_step + 1)],
        *[f"FALSE_T{time_step}" for time_step in range(false_max_step + 1)],
        "DONE",
    ]
    states = [
        UHIRControllerState(name=state_name, attributes={"code": _state_code(index, encoding)})
        for index, state_name in enumerate(state_names)
    ]

    transitions: list[UHIRControllerTransition] = [
        UHIRControllerTransition("IDLE", "TRUE_T0", {"when": f"act_valid && act_ready && {condition}"}),
        UHIRControllerTransition("IDLE", "FALSE_T0", {"when": f"act_valid && act_ready && !{condition}"}),
    ]
    for time_step in range(true_max_step):
        transitions.append(UHIRControllerTransition(f"TRUE_T{time_step}", f"TRUE_T{time_step + 1}"))
    transitions.append(UHIRControllerTransition(f"TRUE_T{true_max_step}", "DONE"))
    for time_step in range(false_max_step):
        transitions.append(UHIRControllerTransition(f"FALSE_T{time_step}", f"FALSE_T{time_step + 1}"))
    transitions.append(UHIRControllerTransition(f"FALSE_T{false_max_step}", "DONE"))
    transitions.append(UHIRControllerTransition("DONE", "IDLE", {"when": "done_valid && done_ready"}))

    true_actions = _collect_region_subtree_actions(true_child, region_by_id)
    false_actions = _collect_region_subtree_actions(false_child, region_by_id)
    emits: list[UHIRControllerEmit] = [
        UHIRControllerEmit("IDLE", {"act_ready": True}),
        UHIRControllerEmit("DONE", {"done_valid": True}),
    ]
    for time_step in range(true_max_step + 1):
        attrs = _emit_attrs_for_actions(true_actions.get(time_step, {}))
        if attrs:
            emits.append(UHIRControllerEmit(f"TRUE_T{time_step}", attrs))
    for time_step in range(false_max_step + 1):
        attrs = _emit_attrs_for_actions(false_actions.get(time_step, {}))
        if attrs:
            emits.append(UHIRControllerEmit(f"FALSE_T{time_step}", attrs))

    return UHIRController(
        name=f"C_{branch_node.id}",
        attributes={
            "encoding": encoding,
            "protocol": "act_done",
            "completion_order": "in_order",
            "overlap": True,
            "region": true_child,
            "false_region": false_child,
            "parent_node": branch_node.id,
            "branch_condition": condition,
        },
        inputs=[
            UHIRPort("input", "act_valid", "i1"),
            UHIRPort("input", "done_ready", "i1"),
        ],
        outputs=[
            UHIRPort("output", "act_ready", "i1"),
            UHIRPort("output", "done_valid", "i1"),
        ],
        states=states,
        transitions=transitions,
        emits=emits,
    )


def _build_dynamic_call_child_controller(
    call_node: UHIRNode,
    child_region: UHIRRegion,
    region_by_id: dict[str, UHIRRegion],
    encoding: str,
) -> UHIRController:
    """Build one recursive controller for one dynamic call child region."""
    if child_region.steps is not None and all(isinstance(value, int) for value in child_region.steps):
        _, max_step = child_region.steps
    else:
        max_step = _concrete_subtree_max_end(child_region.id, region_by_id)
    state_names = ["IDLE", *[f"T{time_step}" for time_step in range(max_step + 1)], "DONE"]
    states = [
        UHIRControllerState(name=state_name, attributes={"code": _state_code(index, encoding)})
        for index, state_name in enumerate(state_names)
    ]

    transitions: list[UHIRControllerTransition] = [
        UHIRControllerTransition("IDLE", "T0", {"when": "act_valid && act_ready"})
    ]
    for time_step in range(max_step):
        transitions.append(UHIRControllerTransition(f"T{time_step}", f"T{time_step + 1}"))
    transitions.append(UHIRControllerTransition(f"T{max_step}", "DONE"))
    transitions.append(UHIRControllerTransition("DONE", "IDLE", {"when": "done_valid && done_ready"}))

    subtree_actions = _collect_region_subtree_actions(child_region.id, region_by_id)
    emits: list[UHIRControllerEmit] = [
        UHIRControllerEmit("IDLE", {"act_ready": True}),
        UHIRControllerEmit("DONE", {"done_valid": True}),
    ]
    for time_step in range(max_step + 1):
        issues = sorted(subtree_actions.get(time_step, {}).get("issue", ()))
        latches = sorted(subtree_actions.get(time_step, {}).get("latch", ()))
        selects = sorted(subtree_actions.get(time_step, {}).get("select", ()))
        attrs = _emit_attrs_from_lists(issues, latches, selects)
        if attrs:
            emits.append(UHIRControllerEmit(f"T{time_step}", attrs))

    return UHIRController(
        name=f"C_{child_region.id}",
        attributes={
            "encoding": encoding,
            "protocol": "act_done",
            "completion_order": "in_order",
            "overlap": True,
            "region": child_region.id,
            "parent_node": call_node.id,
        },
        inputs=[
            UHIRPort("input", "act_valid", "i1"),
            UHIRPort("input", "done_ready", "i1"),
        ],
        outputs=[
            UHIRPort("output", "act_ready", "i1"),
            UHIRPort("output", "done_valid", "i1"),
        ],
        states=states,
        transitions=transitions,
        emits=emits,
    )


def _build_static_controller(design: UHIRDesign, encoding: str) -> UHIRController:
    """Build the first concrete static control-step controller."""
    time_step_actions = _collect_time_step_actions(design)
    max_time = max([_design_max_end(design), *time_step_actions], default=0)
    state_names = ["IDLE", *[f"T{time_step}" for time_step in range(max_time + 1)], "DONE"]
    states = [
        UHIRControllerState(name=state_name, attributes={"code": _state_code(index, encoding)})
        for index, state_name in enumerate(state_names)
    ]

    transitions: list[UHIRControllerTransition] = [
        UHIRControllerTransition("IDLE", "T0", {"when": "req_valid && req_ready"})
    ]
    for time_step in range(max_time):
        transitions.append(UHIRControllerTransition(f"T{time_step}", f"T{time_step + 1}"))
    transitions.append(UHIRControllerTransition(f"T{max_time}", "DONE"))
    transitions.append(UHIRControllerTransition("DONE", "IDLE", {"when": "resp_valid && resp_ready"}))

    emits: list[UHIRControllerEmit] = [
        UHIRControllerEmit("IDLE", {"req_ready": True}),
        UHIRControllerEmit("DONE", {"resp_valid": True}),
    ]
    for time_step, actions in sorted(time_step_actions.items()):
        if not actions:
            continue
        attrs: dict[str, object] = {}
        if actions["issue"]:
            attrs["issue"] = tuple(actions["issue"])
        if actions["latch"]:
            attrs["latch"] = tuple(actions["latch"])
        if actions["select"]:
            attrs["select"] = tuple(actions["select"])
        emits.append(UHIRControllerEmit(f"T{time_step}", attrs))

    return UHIRController(
        name="C0",
        attributes={
            "encoding": encoding,
            "protocol": "req_resp",
            "completion_order": "in_order",
            "overlap": True,
            "region": next((region.id for region in _root_regions(design)), ""),
        },
        inputs=[
            UHIRPort("input", "req_valid", "i1"),
            UHIRPort("input", "resp_ready", "i1"),
        ],
        outputs=[
            UHIRPort("output", "req_ready", "i1"),
            UHIRPort("output", "resp_valid", "i1"),
        ],
        states=states,
        transitions=transitions,
        emits=emits,
    )


def _build_dynamic_loop_child_controller(
    loop_node: UHIRNode,
    header_region: UHIRRegion,
    region_by_id: dict[str, UHIRRegion],
    encoding: str,
) -> UHIRController:
    """Build one recursive controller for one dynamic loop-header region."""
    if header_region.steps is None or not all(isinstance(value, int) for value in header_region.steps):
        raise ValueError(
            f"dynamic loop child controller currently requires concrete local header timing; region '{header_region.id}' is missing integer steps"
        )
    branch = next((node for node in header_region.nodes if node.opcode == "branch"), None)
    if branch is None:
        raise ValueError(f"dynamic loop child controller requires a branch in loop region '{header_region.id}'")
    branch_start = branch.attributes.get("start")
    if not isinstance(branch_start, int):
        raise ValueError(f"loop header branch '{header_region.id}/{branch.id}' requires one concrete start time")
    true_child = branch.attributes.get("true_child")
    if not isinstance(true_child, str):
        raise ValueError(f"loop header branch '{header_region.id}/{branch.id}' must declare true_child")

    _, max_step = header_region.steps
    state_names = ["IDLE", *[f"T{time_step}" for time_step in range(max_step + 1)], "DONE"]
    states = [
        UHIRControllerState(name=state_name, attributes={"code": _state_code(index, encoding)})
        for index, state_name in enumerate(state_names)
    ]

    transitions: list[UHIRControllerTransition] = [
        UHIRControllerTransition("IDLE", "T0", {"when": "act_valid && act_ready"})
    ]
    for time_step in range(max(branch_start - 1, 0)):
        transitions.append(UHIRControllerTransition(f"T{time_step}", f"T{time_step + 1}"))
    if branch_start == 0:
        transitions.append(UHIRControllerTransition("T0", "DONE", {"when": _require_loop_condition(loop_node, "exit_when")}))
        if max_step >= 0:
            transitions.append(UHIRControllerTransition("T0", "T0", {"when": _require_loop_condition(loop_node, "iterate_when")}))
    else:
        decision_source = f"T{branch_start - 1}"
        decision_target = f"T{branch_start}"
        transitions.append(UHIRControllerTransition(decision_source, decision_target, {"when": _require_loop_condition(loop_node, "iterate_when")}))
        transitions.append(UHIRControllerTransition(decision_source, "DONE", {"when": _require_loop_condition(loop_node, "exit_when")}))
        for time_step in range(branch_start, max_step):
            transitions.append(UHIRControllerTransition(f"T{time_step}", f"T{time_step + 1}"))
        transitions.append(UHIRControllerTransition(f"T{max_step}", "T0"))
    transitions.append(UHIRControllerTransition("DONE", "IDLE", {"when": "done_valid && done_ready"}))

    header_actions = _collect_region_local_actions(header_region)
    body_actions = _collect_region_subtree_actions(true_child, region_by_id)
    emits: list[UHIRControllerEmit] = [
        UHIRControllerEmit("IDLE", {"act_ready": True}),
        UHIRControllerEmit("DONE", {"done_valid": True}),
    ]
    for time_step in range(max_step + 1):
        issues = sorted([*header_actions.get(time_step, {}).get("issue", ()), *body_actions.get(time_step, {}).get("issue", ())])
        latches = sorted([*header_actions.get(time_step, {}).get("latch", ()), *body_actions.get(time_step, {}).get("latch", ())])
        selects = sorted([*header_actions.get(time_step, {}).get("select", ()), *body_actions.get(time_step, {}).get("select", ())])
        attrs = _emit_attrs_from_lists(issues, latches, selects)
        if attrs:
            emits.append(UHIRControllerEmit(f"T{time_step}", attrs))

    return UHIRController(
        name=f"C_{header_region.id}",
        attributes={
            "encoding": encoding,
            "protocol": "act_done",
            "completion_order": "in_order",
            "overlap": True,
            "region": header_region.id,
            "parent_node": loop_node.id,
        },
        inputs=[
            UHIRPort("input", "act_valid", "i1"),
            UHIRPort("input", "done_ready", "i1"),
        ],
        outputs=[
            UHIRPort("output", "act_ready", "i1"),
            UHIRPort("output", "done_valid", "i1"),
        ],
        states=states,
        transitions=transitions,
        emits=emits,
    )


def _design_max_end(design: UHIRDesign) -> int:
    """Return the last occupied control step in one concrete bind design."""
    max_node_end = max((node.attributes["end"] for region in design.regions for node in region.nodes), default=0)
    max_live_end = max(
        (
            live_end
            for region in design.regions
            for binding in region.value_bindings
            for _live_start, live_end in binding.live_intervals
        ),
        default=0,
    )
    return max(max_node_end, max_live_end)


def _emit_attrs_for_actions(actions: dict[str, tuple[str, ...]]) -> dict[str, object]:
    """Build one controller emit attribute bundle from one action dictionary."""
    return _emit_attrs_from_lists(
        list(actions.get("issue", ())),
        list(actions.get("latch", ())),
        list(actions.get("select", ())),
    )


def _emit_attrs_from_lists(
    issues: list[str],
    latches: list[str],
    selects: list[str],
) -> dict[str, object]:
    """Build one controller emit attribute bundle from normalized action lists."""
    attrs: dict[str, object] = {}
    if issues:
        attrs["issue"] = tuple(issues)
    if latches:
        attrs["latch"] = tuple(latches)
    if selects:
        attrs["select"] = tuple(selects)
    return attrs


def _concrete_subtree_max_end(region_id: str, region_by_id: dict[str, UHIRRegion]) -> int:
    """Return the last occupied concrete control step in one static region subtree."""
    max_end = 0

    def visit(current_region_id: str) -> None:
        nonlocal max_end
        region = region_by_id[current_region_id]
        for node in region.nodes:
            end = node.attributes.get("end")
            if not isinstance(end, int):
                raise ValueError(
                    f"dynamic call child controller currently requires concrete local callee timing; "
                    f"node '{region.id}/{node.id}' is missing integer end"
                )
            max_end = max(max_end, end)
        for node in region.nodes:
            for child_id in _node_children(node):
                visit(child_id)

    visit(region_id)
    return max_end


def _design_has_symbolic_timing(design: UHIRDesign) -> bool:
    """Return whether one bind artifact still carries symbolic timing."""
    for region in design.regions:
        if region.steps is not None and any(isinstance(value, TimingExpr) for value in region.steps):
            return True
        if isinstance(region.latency, TimingExpr) or isinstance(region.initiation_interval, TimingExpr):
            return True
        for node in region.nodes:
            for attr_name in ("delay", "start", "end", "ii"):
                if isinstance(node.attributes.get(attr_name), TimingExpr):
                    return True
    return False


def _state_code(index: int, encoding: str) -> int:
    """Return one concrete state code for one encoding family."""
    if encoding == "one_hot":
        return 1 << index
    return index


def _collect_time_step_actions(design: UHIRDesign) -> dict[int, dict[str, list[str]]]:
    """Collect issue/latch/select actions keyed by global control step."""
    actions: dict[int, dict[str, list[str]]] = defaultdict(lambda: {"issue": [], "latch": [], "select": []})
    region_by_id = {region.id: region for region in design.regions}

    def append_region(region_id: str, offset: int, suffix: str = "") -> None:
        region = region_by_id[region_id]
        muxes_by_output: dict[str, list[UHIRMux]] = defaultdict(list)
        for mux in region.muxes:
            muxes_by_output[mux.output].append(mux)
        for node in region.nodes:
            bind = node.attributes.get("bind")
            class_name = node.attributes.get("class")
            if _is_issuable_binding(bind, class_name):
                start = node.attributes["start"] + offset
                actions[start]["issue"].append(f"{bind}<-{node.id}{suffix}")
        for binding in region.value_bindings:
            write_time = binding.live_intervals[0][0] + offset
            actions[write_time]["latch"].append(binding.register)
            for mux in muxes_by_output.get(binding.register, ()):
                actions[write_time]["select"].append(f"{mux.id}<-{mux.select}")

        for node in region.nodes:
            node_start = node.attributes.get("start")
            if not isinstance(node_start, int):
                continue
            if node.opcode == "loop":
                child_id = node.attributes.get("child")
                trip_count = node.attributes.get("static_trip_count")
                iter_ii = node.attributes.get("iter_initiation_interval")
                if not isinstance(child_id, str) or not isinstance(trip_count, int) or not isinstance(iter_ii, int):
                    raise ValueError(
                        f"fsm lowering currently requires fully static loop summaries; node '{region.id}/{node.id}' is missing child/static_trip_count/iter_initiation_interval"
                    )
                for iteration in range(trip_count):
                    append_loop_header(child_id, offset + node_start + iteration * iter_ii, iteration, expand_body=True)
                append_loop_header(child_id, offset + node_start + trip_count * iter_ii, trip_count, expand_body=False)
                continue
            for key in ("child", "true_child", "false_child"):
                child_id = node.attributes.get(key)
                if not isinstance(child_id, str) or not child_id:
                    continue
                append_region(child_id, offset + _child_region_shift(node, key), suffix=suffix)

    def append_loop_header(region_id: str, offset: int, iteration: int, *, expand_body: bool) -> None:
        region = region_by_id[region_id]
        suffix = f"@{iteration}"
        muxes_by_output: dict[str, list[UHIRMux]] = defaultdict(list)
        for mux in region.muxes:
            muxes_by_output[mux.output].append(mux)
        for node in region.nodes:
            bind = node.attributes.get("bind")
            class_name = node.attributes.get("class")
            if _is_issuable_binding(bind, class_name):
                start = node.attributes["start"] + offset
                actions[start]["issue"].append(f"{bind}<-{node.id}{suffix}")
        for binding in region.value_bindings:
            write_time = binding.live_intervals[0][0] + offset
            actions[write_time]["latch"].append(binding.register)
            for mux in muxes_by_output.get(binding.register, ()):
                actions[write_time]["select"].append(f"{mux.id}<-{mux.select}")

        for node in region.nodes:
            if node.opcode == "branch":
                true_child = node.attributes.get("true_child")
                false_child = node.attributes.get("false_child")
                if expand_body and isinstance(true_child, str):
                    append_region(true_child, offset, suffix=suffix)
                if not expand_body and isinstance(false_child, str):
                    append_region(false_child, offset, suffix=suffix)
                continue
            for key in ("child", "true_child", "false_child"):
                child_id = node.attributes.get(key)
                if not isinstance(child_id, str) or not child_id:
                    continue
                append_region(child_id, offset + _child_region_shift(node, key), suffix=suffix)

    for region in _root_region_ids(design):
        append_region(region, 0)

    for kind_actions in actions.values():
        for key in ("issue", "latch", "select"):
            kind_actions[key].sort()
    return dict(actions)


def _node_children(node: UHIRNode) -> tuple[str, ...]:
    """Return direct child region ids referenced by one hierarchy node."""
    children: list[str] = []
    for attr_name in ("child", "true_child", "false_child"):
        child = node.attributes.get(attr_name)
        if isinstance(child, str) and child:
            children.append(child)
    return tuple(children)


def _root_region_ids(design: UHIRDesign) -> tuple[str, ...]:
    referenced = {
        child_id
        for region in design.regions
        for node in region.nodes
        for child_id in _node_children(node)
    }
    return tuple(
        sorted(
            region.id
            for region in design.regions
            if region.parent is None and region.id not in referenced
        )
    )


def _root_regions(design: UHIRDesign) -> list[UHIRRegion]:
    region_by_id = {region.id: region for region in design.regions}
    return [region_by_id[region_id] for region_id in _root_region_ids(design)]


def _child_region_shift(node: UHIRNode, key: str) -> int:
    if key != "child":
        return 0
    if node.attributes.get("child_timebase") == "global":
        return 0
    node_start = node.attributes.get("start")
    if isinstance(node_start, int):
        return node_start
    return 0


def _is_issuable_binding(bind: object, class_name: object) -> bool:
    return isinstance(bind, str) and isinstance(class_name, str) and class_name not in _NON_ISSUABLE_CLASSES


def _collect_region_local_actions(region: UHIRRegion) -> dict[int, dict[str, tuple[str, ...]]]:
    """Collect local issue/latch/select actions for one region only."""
    actions: dict[int, dict[str, list[str]]] = defaultdict(lambda: {"issue": [], "latch": [], "select": []})
    muxes_by_output: dict[str, list[UHIRMux]] = defaultdict(list)
    for mux in region.muxes:
        muxes_by_output[mux.output].append(mux)
    for node in region.nodes:
        bind = node.attributes.get("bind")
        class_name = node.attributes.get("class")
        start = node.attributes.get("start")
        if _is_issuable_binding(bind, class_name) and isinstance(start, int):
            actions[start]["issue"].append(f"{bind}<-{node.id}")
    for binding in region.value_bindings:
        if not binding.live_intervals:
            continue
        write_time = binding.live_intervals[0][0]
        actions[write_time]["latch"].append(binding.register)
        for mux in muxes_by_output.get(binding.register, ()):
            actions[write_time]["select"].append(f"{mux.id}<-{mux.select}")
    return {
        time_step: {
            key: tuple(sorted(values))
            for key, values in kind_actions.items()
            if values
        }
        for time_step, kind_actions in actions.items()
    }


def _collect_region_subtree_actions(region_id: str, region_by_id: dict[str, UHIRRegion]) -> dict[int, dict[str, tuple[str, ...]]]:
    """Collect issue/latch/select actions for one static subtree rooted at one child region."""
    actions: dict[int, dict[str, list[str]]] = defaultdict(lambda: {"issue": [], "latch": [], "select": []})

    def visit(current_region_id: str) -> None:
        region = region_by_id[current_region_id]
        muxes_by_output: dict[str, list[UHIRMux]] = defaultdict(list)
        for mux in region.muxes:
            muxes_by_output[mux.output].append(mux)
        for node in region.nodes:
            bind = node.attributes.get("bind")
            class_name = node.attributes.get("class")
            start = node.attributes.get("start")
            if _is_issuable_binding(bind, class_name) and isinstance(start, int):
                actions[start]["issue"].append(f"{bind}<-{node.id}")
        for binding in region.value_bindings:
            if not binding.live_intervals:
                continue
            write_time = binding.live_intervals[0][0]
            actions[write_time]["latch"].append(binding.register)
            for mux in muxes_by_output.get(binding.register, ()):
                actions[write_time]["select"].append(f"{mux.id}<-{mux.select}")
        for node in region.nodes:
            for child_id in _node_children(node):
                visit(child_id)

    visit(region_id)
    return {
        time_step: {
            key: tuple(sorted(values))
            for key, values in kind_actions.items()
            if values
        }
        for time_step, kind_actions in actions.items()
    }


def _collect_dynamic_phases(region: UHIRRegion) -> dict[int, tuple[UHIRNode, ...]]:
    """Group one top-level region's local nodes into coarse dynamic controller phases."""
    node_by_id = {node.id: node for node in region.nodes}

    def neighbors(node: UHIRNode) -> tuple[UHIRNode, ...]:
        next_nodes: list[UHIRNode] = []
        for edge in region.edges:
            if not edge.directed:
                continue
            target = node_by_id.get(edge.target)
            if edge.source == node.id and target is not None:
                next_nodes.append(target)
        return tuple(next_nodes)

    ordered_nodes = topological_sort(region.nodes, neighbors, key=lambda node: node.id)
    phase_of: dict[str, int] = {}
    preds_by_id: dict[str, list[str]] = defaultdict(list)
    for edge in region.edges:
        if edge.directed and edge.source in node_by_id and edge.target in node_by_id:
            preds_by_id[edge.target].append(edge.source)

    for node in ordered_nodes:
        preds = preds_by_id.get(node.id, [])
        phase_of[node.id] = max((phase_of[pred_id] + _phase_advance(node_by_id[pred_id]) for pred_id in preds), default=0)

    phases: dict[int, list[UHIRNode]] = defaultdict(list)
    for node in ordered_nodes:
        if node.opcode == "nop":
            continue
        phases[phase_of[node.id]].append(node)
    return {phase_id: tuple(nodes) for phase_id, nodes in sorted(phases.items())}


def _phase_advance(node: UHIRNode) -> int:
    """Return the coarse phase distance contributed by one predecessor node."""
    delay = node.attributes.get("delay")
    if _is_symbolic_hierarchy_node(node):
        return 1
    if isinstance(delay, int):
        return max(delay, 0)
    return 1


def _is_symbolic_hierarchy_node(node: UHIRNode) -> bool:
    """Return whether one node is controlled through the dynamic ready/done contract."""
    return (
        node.opcode in {"call", "loop", "branch"}
        and node.attributes.get("timing") == "symbolic"
        and isinstance(node.attributes.get("completion"), str)
    )


def _dynamic_phase_ready_condition(nodes: tuple[UHIRNode, ...]) -> str | None:
    """Return the admission condition for one dynamic phase."""
    ready_conditions = sorted(
        ready
        for node in nodes
        if _is_symbolic_hierarchy_node(node)
        and isinstance((ready := node.attributes.get("ready")), str)
    )
    return _conjoin_conditions(ready_conditions)


def _dynamic_phase_completion_condition(nodes: list[UHIRNode]) -> str | None:
    """Return the completion condition for one symbolic wait state."""
    completion_conditions = sorted(
        completion
        for node in nodes
        if isinstance((completion := node.attributes.get("completion")), str)
    )
    return _conjoin_conditions(completion_conditions)


def _conjoin_conditions(parts: tuple[str | None, ...] | list[str] | tuple[str, ...]) -> str | None:
    """Join condition fragments with && while skipping missing parts."""
    normalized = [part.strip() for part in parts if isinstance(part, str) and part.strip()]
    if not normalized:
        return None
    return " && ".join(normalized)


def _require_loop_condition(loop_node: UHIRNode, attr_name: str) -> str:
    """Return one required dynamic loop control condition."""
    condition = loop_node.attributes.get(attr_name)
    if not isinstance(condition, str) or not condition:
        raise ValueError(f"dynamic loop node '{loop_node.id}' is missing {attr_name}=...")
    return condition


def _clone_fsm_region(region: UHIRRegion) -> UHIRRegion:
    cloned = UHIRRegion(id=region.id, kind=region.kind, parent=region.parent)
    cloned.region_refs = [UHIRRegionRef(ref.target) for ref in region.region_refs]
    cloned.nodes = [_clone_node(node) for node in region.nodes]
    cloned.edges = [UHIREdge(edge.kind, edge.source, edge.target, dict(edge.attributes), edge.directed) for edge in region.edges]
    cloned.mappings = [UHIRSourceMap(mapping.node_id, mapping.source_id) for mapping in region.mappings]
    cloned.value_bindings = [
        UHIRValueBinding(binding.producer, binding.register, binding.live_intervals)
        for binding in region.value_bindings
    ]
    cloned.muxes = [UHIRMux(mux.id, mux.inputs, mux.output, mux.select, dict(mux.attributes)) for mux in region.muxes]
    cloned.steps = region.steps
    cloned.latency = region.latency
    cloned.initiation_interval = region.initiation_interval
    return cloned


def _clone_node(node: UHIRNode) -> UHIRNode:
    return UHIRNode(node.id, node.opcode, node.operands, node.result_type, dict(node.attributes))


def _clone_port(port: UHIRPort) -> UHIRPort:
    return UHIRPort(port.direction, port.name, port.type)


def _clone_constant(constant: UHIRConstant) -> UHIRConstant:
    return UHIRConstant(constant.name, constant.value, constant.type)
