"""Finite communication proofs for generated local FIFO and call hierarchies.

The model slices actual composed µglIR control. External service choices are
unconstrained for safety; completion is conditional on edge-sampled fair service.
Datapath-dependent control is rejected by the slice rather than abstracted away.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from dataclasses import asdict

from uhls.backend.hls.lib import materialize_hdl_component_spec, resolve_component_definition, resolve_component_type
from uhls.backend.hls.memory import local_arrays
from uhls.backend.hls.sched.regions import procedure_regions
from uhls.backend.hls.streams import bounded_stream_loop_contracts, resolve_stream_bindings, stream_endpoint, stream_type
from uhls.backend.hls.uhir import format_uhir, parse_uhir
from uhls.backend.hls.uglir import format_uglir, lower_fsm_to_uglir

from .control_slice import PrimitiveControlModel, extract_control
from .packaged import expand_stream_packages
from .streams import StreamModel


def _budget(value):
    if not 0 <= value < 2**30:
        raise ValueError("hierarchy proof requires finite counts below 2**30")
    return value


def _loop_primitives(design, hardware, library, loops, procedure_libraries=None):
    """Validate the two exact, dedicated primitive contracts crossing the slice.

    The implementation's arithmetic semantics remain a trusted library promise,
    as its fixed timing already is. Every actual generated operand and selector
    connection is retained; no payload arithmetic or arbitrary cell is modeled.
    """
    models, bounds, evidence = {}, {}, []
    nodes = {node.id: node for region in design.regions for node in region.nodes}
    modules = {module.name: module for module in hardware.modules}
    instances = {resource.id: resource.value for resource in hardware.resources if resource.kind == "inst"}
    groups = procedure_regions(design)
    for loop in loops.values():
        selected_library = (procedure_libraries or {}).get(loop.procedure_id, library)
        procedure_nodes = [node for region in groups[loop.procedure_id] for node in region.nodes]
        _budget(loop.bound + 1)
        module = modules[instances[f"u_{loop.procedure_id}"]]
        resources = {resource.id: resource for resource in module.resources}
        for node_id in (loop.induction_id, loop.increment_id):
            register = nodes[node_id].attributes.get("result_register")
            # The generated local signal convention is checked against the
            # actual declaration, rather than inventing an abstract counter.
            name = register + "_q" if isinstance(register, str) else ""
            resource = resources.get(name)
            if resource is None or resource.kind != "reg" or resource.value != loop.induction_type:
                raise ValueError(f"bounded loop '{loop.loop_id}' lacks its generated induction storage")
            bounds[module.name, name] = loop.bound
        comparison = nodes[loop.condition_id]
        if comparison.result_type not in {"i1", "u1"}:
            register = comparison.attributes.get("result_register")
            name = register + "_q" if isinstance(register, str) else ""
            resource = resources.get(name)
            if resource is None or resource.kind != "reg" or resource.value != comparison.result_type:
                raise ValueError("bounded loop comparison lacks its generated Boolean storage")
            # A selected less-than cell produces exactly 0 or 1. Retain the
            # original stored width and assert this range before any use or
            # next-state commit; the following adapter remains actual wiring.
            bounds[module.name, name] = 1
        for node_id, operation in ((loop.increment_id, "add"), (loop.condition_id, "lt")):
            node = nodes[node_id]
            resource_id = node.attributes.get("bind")
            if sum(n.attributes.get("bind") == resource_id for n in procedure_nodes) != 1:
                raise ValueError("bounded loop control requires dedicated arithmetic resources")
            instance = resources.get(resource_id)
            component_spec = node.attributes.get("class")
            _, params, component = resolve_component_definition(selected_library, component_spec)
            support = component.get("supports", {}).get(operation, {})
            if (node.opcode != operation or component.get("kind") != "combinational"
                    or support.get("d") != 1 or support.get("ii") != 1
                    or node.attributes.get("delay") != 1 or node.attributes.get("ii") != 1):
                raise ValueError("bounded loop control requires fixed combinational d=1, ii=1 add/lt implementations")
            if instance is None or instance.kind != "inst" or instance.value != materialize_hdl_component_spec(selected_library, component_spec):
                raise ValueError("bounded loop dedicated control primitive does not match the selected implementation")
            bindings = support.get("bind", {})
            ports = component.get("ports", {})
            selected = {}
            for semantic, direction in (("operand0", "input"), ("operand1", "input"), ("result", "output")):
                matches = [port for port, meaning in bindings.items() if meaning == semantic]
                if len(matches) != 1 or ports.get(matches[0], {}).get("dir") != direction:
                    raise ValueError("bounded loop control primitive requires exact binary operand/result bindings")
                selected[semantic] = matches[0]
            if set(bindings) != set(selected.values()):
                raise ValueError("bounded loop control primitive has unsupported side inputs")
            remaining = set(ports) - set(bindings)
            selector, opcode = None, support.get("opcode")
            if opcode is not None:
                if isinstance(opcode, bool) or not isinstance(opcode, int) or opcode < 0 or len(remaining) != 1:
                    raise ValueError("bounded loop control primitive requires one fixed opcode selector")
                selector = next(iter(remaining))
                if ports[selector].get("dir") != "input":
                    raise ValueError("bounded loop control primitive opcode must be an input")
            elif remaining:
                raise ValueError("bounded loop control primitive has unsupported unbound ports")
            resolved_types = {port: resolve_component_type(payload.get("type", ""), params)
                              for port, payload in ports.items()}
            for port, kind in resolved_types.items():
                if re.fullmatch(r"[iu](?:[1-9]|[12][0-9]|3[012])", kind) is None:
                    raise ValueError("bounded loop control primitive requires integer ports of at most 32 bits")
                width = int(kind[1:])
                needed = loop.bound + 1 if operation == "add" else loop.bound
                if port in selected.values() and (operation != "lt" or port != selected["result"]):
                    if needed >= 2 ** (width - int(kind.startswith("i") and width > 1)):
                        raise ValueError("bounded loop control primitive cannot represent the induction range")
            if selector and opcode >= 2 ** int(resolved_types[selector][1:]):
                raise ValueError("bounded loop control opcode exceeds the selector width")
            models[module.name, resource_id] = PrimitiveControlModel(
                operation, (selected["operand0"], selected["operand1"]), selected["result"], selector, opcode)
            actual_ports = {a.port: a.signal for a in module.attachments if a.instance == resource_id}
            evidence.append({"procedure": loop.procedure_id, "node": node_id, "instance": resource_id,
                             "module": module.name, "component": component_spec, "operation": operation,
                             "kind": "combinational", "delay": 1, "ii": 1,
                             "ports": actual_ports, "port_types": resolved_types, "opcode": opcode})
    return models, bounds, evidence


def export_hierarchical_stream_model(design, *, component_library, environment="fair") -> StreamModel:
    """Export one reset-free invocation of canonical modular FSM-stage input.

    ``fair`` allows arbitrary external stalls and uses explicit GF service
    assumptions only for completion. ``eager`` fixes all external allowances
    true, permitting deterministic edge-by-edge correspondence checks.
    """
    if environment not in {"fair", "eager"}:
        raise ValueError("hierarchy environment must be 'fair' or 'eager'")
    if design.stage != "fsm" or design.schedule is None or design.schedule.kind != "modular":
        raise ValueError("hierarchy proof requires modular fsm-stage input")
    source_text = format_uhir(design)
    design = parse_uhir(source_text)
    # Internal RAM contents and its transaction accounting are outside the
    # current external-memory environment. Do not silently include local loads
    # in external budgets or claim a proof for an unmodeled storage lifetime.
    for regions in procedure_regions(design).values():
        source = next(n for n in regions[0].nodes if n.attributes.get("role") == "source")
        if local_arrays(source):
            raise ValueError("hierarchy proof does not yet support instance-owned local arrays")
    # Validate exactly the opaque saved input and actual physical composition
    # before opening any imported evidence. Expanded bodies are analytical
    # views only: they are never rescheduled or used to regenerate the caller.
    hardware = lower_fsm_to_uglir(design, component_library=component_library)
    hardware_sha256 = hashlib.sha256(format_uglir(hardware).encode()).hexdigest()
    design, hardware, procedure_libraries, packages = expand_stream_packages(design, hardware, component_library)
    groups = procedure_regions(design)
    try:
        loops = bounded_stream_loop_contracts(design, groups) if any(
            node.opcode == "loop" for region in design.regions for node in region.nodes) else {}
    except ValueError as error:
        raise ValueError(f"hierarchy proof requires straight-line procedures or canonical bounded stream loops: {error}") from error
    if len(loops) > 2:
        raise ValueError("hierarchy proof supports one bounded stream leaf and its optional memory producer loop")
    loop_regions = {region for loop in loops.values() for region in (loop.header_id, loop.body_id)}
    loop_carries = {node for loop in loops.values() for node in (loop.induction_id, loop.accumulator_id)
                    if node is not None}
    signatures = {}
    for proc, regions in groups.items():
        if regions[0].kind != "procedure" or any(r.id not in loop_regions for r in regions[1:]):
            raise ValueError("hierarchy proof requires straight-line procedures")
        source = next(n for n in regions[0].nodes if n.attributes.get("role") == "source")
        if source.attributes.get("import_component") or source.attributes.get("control_model") != "dependency":
            raise ValueError("hierarchy proof requires generated dependency controllers")
        if any(n.opcode in {"branch", "print"} or (n.opcode == "phi" and n.id not in loop_carries)
               for r in regions for n in r.nodes):
            raise ValueError("hierarchy proof does not support branches, loops, phi, or print")
        signatures[proc] = source.attributes
    roots = [p for p, s in signatures.items() if s.get("entry") is True]
    if len(roots) != 1:
        raise ValueError("hierarchy proof requires one entry procedure")
    root = roots[0]
    bindings, _, objects = resolve_stream_bindings(groups)
    if not objects:
        raise ValueError("hierarchy proof requires at least one owned local FIFO")
    multiplicity = {region.id: 1 for region in design.regions}
    for loop in loops.values():
        multiplicity[loop.header_id], multiplicity[loop.body_id] = loop.bound + 1, loop.bound
    calls = [(p, n) for p, rs in groups.items() for region in rs for n in region.nodes if n.opcode == "call"]
    # Count paths through the shared call graph without expanding every dynamic
    # invocation. Reuse can otherwise make this traversal exponentially large.
    invocations = {p: int(p == root) for p in groups}
    children, incoming = {p: [] for p in groups}, {p: 0 for p in groups}
    for parent, node in calls:
        child = node.attributes["child"]
        children[parent].append(child)
        incoming[child] += 1
    ready = deque(p for p in groups if incoming[p] == 0)
    visited = 0
    while ready:
        proc = ready.popleft()
        visited += 1
        for child in children[proc]:
            invocations[child] = _budget(invocations[child] + invocations[proc])
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
    if visited != len(groups):
        raise ValueError("hierarchy proof requires an acyclic call graph")
    transfers = {}
    for proc, regions in groups.items():
        for region in regions:
            for node in region.nodes:
                if node.opcode in {"pop", "push"}:
                    identity = bindings[proc, node.operands[0]]
                    transfers[identity] = _budget(transfers.get(identity, 0) + invocations[proc] * multiplicity[region.id])
    memory_budget = _budget(sum(invocations[p] * multiplicity[r.id] for p, rs in groups.items()
                               for r in rs for n in r.nodes if n.opcode in {"load", "store"}))
    attached = {(a.instance, a.port): a.signal for a in hardware.attachments}
    types = {p.name: p.type for p in (*hardware.inputs, *hardware.outputs)}
    types.update({r.id: r.value for r in hardware.resources if r.kind in {"net", "reg"}})
    trace = []
    seeds = set()

    def tap(name):
        if name not in types:
            raise ValueError(f"missing generated hierarchy control signal '{name}'")
        if name not in seeds:
            trace.append({"name": name, "signal": name, "type": types[name]})
            seeds.add(name)
        return name

    def channels(instance, prefix=""):
        return {suffix: tap(attached[instance, prefix + suffix])
                for suffix in ("req_valid", "req_ready", "resp_valid", "resp_ready")}

    top = {name: tap(name) for name in ("req_valid", "req_ready", "resp_valid", "resp_ready")}
    procedures = [{"procedure": proc, "function": signatures[proc]["symbol"],
                   "expected": invocations[proc], "signals": channels(f"u_{proc}")}
                  for proc in groups]
    callsites = [{"procedure": proc, "node": node.id, "child": node.attributes["child"],
                  "expected": invocations[proc], "task": node.attributes.get("task_handle"),
                  "signals": channels(f"u_{proc}", node.id + "_")}
                 for proc, node in calls]
    fifos = []
    for resource in hardware.resources:
        if resource.kind != "port" or not resource.value.startswith("local_fifo<"):
            continue
        match = re.fullmatch(r"local_fifo<element=([^,]+), depth=(\d+), name=([^>]+)>", resource.value)
        if match is None or not resource.target or not resource.target.startswith("u_"):
            raise ValueError("malformed generated local FIFO metadata")
        element, depth, name = match.groups()
        proc, prefix = resource.target[2:], resource.id.removesuffix("_metadata")
        fifo = {"owner": proc, "name": name, "element_type": element, "depth": int(depth),
                "writes": transfers.get((proc, name, "out"), 0), "reads": transfers.get((proc, name, "in"), 0),
                "occupancy": tap(prefix + "_count_q_q"), "push": tap(prefix + "_push_n_n"),
                "pop": tap(prefix + "_pop_n_n"), "active": tap(f"stream_owner_{proc}_active_q_q")}
        fifos.append(fifo)
    if len(fifos) != len(objects):
        raise ValueError("generated local FIFO metadata does not match declarations")
    external_streams = []
    for name, type_name in zip(signatures[root]["params"], signatures[root]["param_types"], strict=True):
        endpoint = stream_type(type_name)
        if endpoint:
            direction, element = endpoint
            port = stream_endpoint(name)
            external_streams.append({"name": name, "port": port, "direction": direction,
                                     "element_type": element, "count": transfers.get((root, name, direction), 0)})
            tap(port + "_valid")
            tap(port + "_ready")
    memory_ports = []
    for resource in hardware.resources:
        if resource.kind == "port" and resource.value.startswith("handshaked_memory<"):
            port = "mem_" + resource.target
            memory_ports.append({"name": resource.target, "port": port})
            for suffix in ("req_valid", "req_ready", "resp_valid", "resp_ready"):
                tap(port + "_" + suffix)

    # Internal observation taps are real generated storage, not surrogate loop
    # counters. RTL correspondence harnesses expose them on instrumented copies.
    generated = {module.name: module for module in hardware.modules}
    physical = {r.id: r.value for r in hardware.resources if r.kind == "inst"}
    nodes = {n.id: n for region in design.regions for n in region.nodes}
    for loop in loops.values():
        instance = f"u_{loop.procedure_id}"
        module = generated[physical[instance]]
        observed = {nodes[node].attributes["result_register"] + "_q"
                    for node in (loop.induction_id, loop.increment_id, loop.condition_id)}
        if getattr(loop, "predicate_id", None) is not None:
            observed.add(nodes[loop.predicate_id].attributes["result_register"] + "_q")
        physical_loop = nodes[loop.loop_id].attributes.get("packaged_node_id", loop.loop_id)
        observed.update((f"loop_state_{physical_loop}_q", f"selected_{physical_loop}_q"))
        events = (loop.pop_id, getattr(loop, "load_id", None), getattr(loop, "push_id", None))
        events += tuple(event[0] for event in getattr(loop, "stream_events", ()))
        observed.update(f"completed_{nodes[node_id].attributes.get('packaged_node_id', node_id)}_q"
                        for node_id in events if node_id is not None)
        physical_regions = [next(node for node in region.nodes if node.attributes.get("role") == "source")
                            .attributes.get("packaged_region_id", region.id)
                            for region in groups[loop.procedure_id] if region.id in (loop.header_id, loop.body_id)]
        observed.update(r.id for r in module.resources if r.kind == "reg" and any(
            r.id.startswith(f"progress_{region}_phase_") for region in physical_regions))
        local_types = {r.id: r.value for r in module.resources if r.kind == "reg"}
        for local in sorted(observed):
            if local not in local_types:
                raise ValueError(f"missing generated bounded-loop observation '{local}'")
            full = f"root::{instance}::{local}"
            seeds.add(full)
            trace.append({"name": full, "signal": full, "type": local_types[local],
                          "instance": instance, "local_signal": local})
            if loop.procedure_id in packages:
                trace[-1]["imported"] = True

    allowed = {"rst", "req_valid", "resp_ready"}
    allowed.update(s["port"] + ("_valid" if s["direction"] == "in" else "_ready") for s in external_streams)
    allowed.update(m["port"] + suffix for m in memory_ports for suffix in ("_req_ready", "_resp_valid"))
    primitives, register_bounds, trusted = _loop_primitives(design, hardware, component_library, loops, procedure_libraries)
    sliced = extract_control(hardware, seeds, allowed, primitive_models=primitives, bounded_registers=register_bounds)
    metadata = {
        "profile": "local_fifo_bounded_loop_v1" if loops else "local_fifo_hierarchy_v1", "design": design.name,
        "scope": "one reset-free top invocation; exact generated communication control; payload/result values omitted",
        "correspondence": "composed UGLIR control slice; RTL lowering and primitive fixed timing remain trusted",
        "fsm_sha256": hashlib.sha256(source_text.encode()).hexdigest(),
        "uglir_sha256": hardware_sha256,
        "procedures": procedures, "calls": callsites, "fifos": fifos,
        "environment": {"mode": environment, "external_streams": external_streams, "memory_ports": memory_ports,
                        "memory_transactions": memory_budget, "memory": "nonfaulting address-independent responsive service; one outstanding per port; same-edge response permitted"},
        "assumptions": ["reset-initialized generated state", "one top invocation",
                        "external input token budgets inferred from the finite call graph and validated constant loop iterations",
                        "completion only: infinitely recurring independent edge-sampled external service allowances"],
        "properties": ["FIFO occupancy, lifetime and finite transfer budgets", "procedure/call capacity and exactly-once retirement",
                       "memory request/response matching", "conditional top completion and complete drain"],
        "trace": trace, "trace_format": "HIER_EDGE" + " %d" * len(trace) + "\n",
        "model_registers": {},
    }
    if packages:
        metadata["imported_stream_models"] = packages
        metadata["proof_uglir_sha256"] = hashlib.sha256(format_uglir(hardware).encode()).hexdigest()
        metadata["assumptions"].append("imported stream controls reproduced from frozen generated evidence and exact shipped HDL assets")
    if loops:
        metadata["loops"] = [asdict(loop) for loop in loops.values()]
        metadata["trusted_control_primitives"] = trusted
        metadata["induction_proof"] = (
            "canonical init=0, step=1, nonnegative index<literal bound; no wrap; original register widths retained; "
            "current/next register and derived wide-net ranges asserted, never assumed or truncated")
        metadata["assumptions"][2:2] = ["selected combinational control add/lt cells implement their validated library arithmetic contracts"]
        metadata["control_ranges"] = {name: list(bounds) for name, bounds in sliced.ranges.items()}
    return _promela(sliced, metadata, top)


def _fairness_observer(flags):
    """Recognize independent recurrent service without an exponential LTL claim.

    On infinite edge sequences the observer completes infinitely many rounds
    exactly when every sampled allowance occurs infinitely often. It changes
    no environment choice and makes no demand on internal hardware progress.
    Advance at most once per edge, using the just-committed service samples.
    """
    if not flags:
        raise ValueError("a fairness observer requires at least one sampled allowance")
    declarations = ["int fairness_cursor = 0;", "bool fair_round = false;"]
    updates = ["fair_round = false;", "if"]
    for index, flag in enumerate(flags):
        following = (index + 1) % len(flags)
        update = f"fairness_cursor = {following};"
        if following == 0:
            update += " fair_round = true;"
        updates.append(f":: fairness_cursor == {index} && {flag} -> {update}")
    updates.extend((":: else -> skip", "fi;"))
    return declarations, updates


def _promela(sliced, metadata, top):
    declarations = ["bool done = false;", "bool accepted = false;", "bool blocked = false;"]
    evaluate, monitors, updates, next_registers, commit, progress = [], [], [], [], [], []
    state_ranges, next_ranges = [], []
    flags, choose = [], []
    environment = metadata["environment"]

    def flag():
        raw, sample = f"allow_{len(flags)}", f"service_{len(flags)}"
        declarations.extend((f"bool {raw} = false;", f"bool {sample} = false;"))
        choose.append(f"if :: {raw} = false :: {raw} = true fi;" if environment["mode"] == "fair" else f"{raw} = true;")
        updates.append(f"{sample} = {raw};")
        flags.append(sample)
        return raw

    external = {"rst": lambda: "false", "req_valid": lambda: "!accepted"}
    retire_allow = flag()
    external["resp_ready"] = lambda: retire_allow
    register_names = {name: f"r{index}" for index, name in enumerate(sliced.registers)}
    metadata["model_registers"] = register_names
    for name, register in sliced.registers.items():
        target = register_names[name]
        # Next values are pseudo-local d_step scratch: every one is assigned
        # before any read and consumed before leaving that same edge. They are
        # not persistent state; the current hardware registers remain visible.
        declarations.extend((f"int {target} = {register.reset};", f"hidden int {target}_next = {register.reset};"))
        if name in sliced.ranges:
            low, high = sliced.ranges[name]
            state_ranges.append(f"assert({target} >= {low} && {target} <= {high});")
            next_ranges.append(f"assert({target}_next >= {low} && {target}_next <= {high});")
    cache, resolving = {}, set()
    input_names = {sliced.signal(name): name for name in external}
    all_names = {name: f"n{index}" for index, name in enumerate((*sliced.nets, *sliced.inputs))}

    def resolve(name):
        if name in register_names:
            return register_names[name]
        if name in cache:
            return cache[name]
        if name in resolving:
            raise ValueError(f"cyclic hierarchical/environment communication control at '{name}'")
        resolving.add(name)
        if name in sliced.nets:
            expression = sliced.nets[name].render(resolve)
        elif name in input_names:
            expression = external[input_names[name]]()
        else:
            raise ValueError(f"unbound communication-control input '{name}'")
        target, width = all_names[name], sliced.widths[name]
        # Resolved combinational nets have the same edge-local lifetime. The
        # recursive resolver emits dependencies before their first use, and
        # no property or transition outside d_step reads these scratch values.
        declarations.append(f"hidden int {target} = 0;")
        evaluate.append(f"{target} = ({expression})" + (f" & {(1 << width) - 1}" if width < 32 else "") + ";")
        if name in sliced.ranges:
            low, high = sliced.ranges[name]
            evaluate.append(f"assert({target} >= {low} && {target} <= {high});")
        resolving.remove(name)
        cache[name] = target
        return target

    def signal(name):
        return resolve(sliced.signal(name))

    def fire(signals, channel):
        return f"({signal(signals[channel + '_valid'])} && {signal(signals[channel + '_ready'])})"

    def counter(name, event, limit):
        declarations.append(f"int {name} = 0;")
        monitors.append(f"assert(!({event}) || {name} < {limit});")
        updates.append(f"{name} = {name} + ({event});")
        return name

    # Register all external formulae before resolving signals: a zero-latency
    # memory response depends on the actual same-edge request handshake.
    stream_records = []
    for index, endpoint in enumerate(environment["external_streams"]):
        prefix, port = f"s{index}", endpoint["port"]
        allow = flag()
        declarations.append(f"int {prefix}_count = 0;")
        if endpoint["direction"] == "in":
            declarations.append(f"bool {prefix}_held = false;")
            external[port + "_valid"] = lambda p=prefix, a=allow, n=endpoint["count"]: f"({p}_held || (accepted && {p}_count < {n} && {a}))"
        else:
            external[port + "_ready"] = lambda a=allow: a
        stream_records.append((prefix, endpoint))
    memory_records = []
    for index, memory in enumerate(environment["memory_ports"]):
        prefix, port = f"m{index}", memory["port"]
        req_allow, resp_allow = flag(), flag()
        declarations.extend((f"bool {prefix}_pending = false;", f"bool {prefix}_held = false;"))
        external[port + "_req_ready"] = lambda p=prefix, a=req_allow: f"(!{p}_pending && {a})"
        external[port + "_resp_valid"] = lambda p=prefix, a=resp_allow, port=port: f"({p}_held || ({a} && ({p}_pending || ({signal(port + '_req_valid')} && {signal(port + '_req_ready')}))))"
        memory_records.append((prefix, memory))
    input_names.update({sliced.signal(name): name for name in external})

    root_req, root_resp = fire(top, "req"), fire(top, "resp")
    monitors.extend((f"assert(!{root_req} || !accepted);", f"assert(!{root_resp} || accepted);"))
    updates.append(f"accepted = accepted || {root_req};")
    progress.extend((root_req, root_resp))
    completed = []
    for index, unit in enumerate((*metadata["procedures"], *metadata["calls"])):
        request, response = fire(unit["signals"], "req"), fire(unit["signals"], "resp")
        requests = counter(f"u{index}_requests", request, unit["expected"])
        responses = counter(f"u{index}_responses", response, unit["expected"])
        monitors.extend((f"assert(!{request} || {requests} == {responses});",
                         f"assert(!{response} || {responses} < {requests});"))
        completed.extend((f"{requests} == {unit['expected']}", f"{responses} == {unit['expected']}"))
        progress.extend((request, response))
    for index, fifo in enumerate(metadata["fifos"]):
        occupancy, push, pop, active = (signal(fifo[k]) for k in ("occupancy", "push", "pop", "active"))
        writes = counter(f"f{index}_writes", push, fifo["writes"])
        reads = counter(f"f{index}_reads", pop, fifo["reads"])
        monitors.extend((f"assert({occupancy} >= 0 && {occupancy} <= {fifo['depth']});",
                         f"assert({writes} - {reads} == {occupancy});",
                         f"assert(!{push} || ({active} && {occupancy} < {fifo['depth']}));",
                         f"assert(!{pop} || ({active} && {occupancy} > 0));"))
        # Completion is checked with updated counters but old register values.
        # Include this edge's transfers when checking the final occupancy.
        completed.extend((f"({occupancy} + {push} - {pop}) == 0",
                          f"{writes} == {fifo['writes']}", f"{reads} == {fifo['reads']}"))
        progress.extend((push, pop))
    for prefix, endpoint in stream_records:
        port = endpoint["port"]
        valid, ready = signal(port + "_valid"), signal(port + "_ready")
        event = f"({valid} && {ready})"
        monitors.append(f"assert(!{event} || (accepted && {prefix}_count < {endpoint['count']}));")
        updates.append(f"{prefix}_count = {prefix}_count + {event};")
        if endpoint["direction"] == "in":
            updates.append(f"{prefix}_held = {valid} && !{ready};")
        completed.append(f"{prefix}_count == {endpoint['count']}")
        progress.append(event)
    memory_requests, memory_responses = [], []
    for prefix, memory in memory_records:
        port = memory["port"]
        signals = {name: port + "_" + name for name in ("req_valid", "req_ready", "resp_valid", "resp_ready")}
        request, response = fire(signals, "req"), fire(signals, "resp")
        counter(prefix + "_requests", request, environment["memory_transactions"])
        counter(prefix + "_responses", response, environment["memory_transactions"])
        memory_requests.append(request)
        memory_responses.append(response)
        monitors.extend((f"assert(!{request} || !{prefix}_pending);",
                         f"assert(!{response} || ({prefix}_pending || {request}));"))
        updates.extend((f"{prefix}_pending = ({prefix}_pending || {request}) && !{response};",
                        f"{prefix}_held = {signal(port + '_resp_valid')} && !{response};"))
        completed.append(f"!{prefix}_pending")
        progress.extend((request, response))
    if memory_records:
        _budget(len(memory_records))
        for name, events in (("memory_requests", memory_requests), ("memory_responses", memory_responses)):
            declarations.append(f"int {name} = 0;")
            count = "(" + " + ".join(events) + ")"
            # Bound the aggregate before addition, including simultaneous ports;
            # summing independently bounded per-port counters could overflow.
            monitors.append(f"assert({count} <= {environment['memory_transactions']} - {name});")
            updates.append(f"{name} = {name} + {count};")
            completed.append(f"{name} == {environment['memory_transactions']}")
    for name, register in sliced.registers.items():
        value = register.update.render(resolve)
        target = register_names[name]
        if register.enable is not None:
            value = f"({register.enable.render(resolve)} -> ({value}) : {target})"
        next_registers.append(f"{target}_next = ({value})" +
                              (f" & {(1 << register.width) - 1}" if register.width < 32 else "") + ";")
        progress.append(f"{target} != {target}_next")
        commit.append(f"{target} = {target}_next;")
    trace_values = [signal(item["signal"]) for item in metadata["trace"]]
    trace_format = metadata["trace_format"].replace("\n", "\\n")
    if environment["mode"] == "fair":
        observer_declarations, observer_updates = _fairness_observer(flags)
        declarations.extend(observer_declarations)
        updates.extend(observer_updates)
    body = [*state_ranges, *evaluate, *next_registers, *next_ranges, *monitors,
            f'printf("{trace_format}", {", ".join(trace_values)});',
            "blocked = !(" + " || ".join(progress) + ");", *updates,
            f"assert(!{root_resp} || ({' && '.join(completed)}));", f"done = {root_resp};", *commit]
    lines = ["/* Exact generated communication-control slice; see model metadata. */", *declarations,
             "", "active proctype hierarchy() {", "    do", "    :: !done -> atomic {"]
    lines.extend("        " + line for line in choose)
    lines.append("        d_step {")
    lines.extend("            " + line for line in body)
    lines.extend(("        }", "    }", "    :: done -> break", "    od", "}", ""))
    lines.append("ltl completion { ([]<> fair_round) -> <> done }" if environment["mode"] == "fair" else "ltl completion { <> done }")
    model = "\n".join(lines) + "\n"
    metadata["environment"]["fairness_samples"] = flags if environment["mode"] == "fair" else []
    metadata["scratch_storage"] = "combinational nets and next values are hidden d_step locals, assigned before every read; persistent hardware and monitor state remains visible"
    if environment["mode"] == "fair":
        metadata["environment"]["fairness_observer"] = {
            "kind": "round_robin", "cursor": "fairness_cursor", "completed_round": "fair_round",
            "equivalence": "infinitely many completed rounds iff every sampled allowance recurs infinitely often",
        }
    metadata["model_sha256"] = hashlib.sha256(model.encode()).hexdigest()
    json.dumps(metadata, sort_keys=True)
    return StreamModel(model, metadata)
