"""Shared contracts for the first finite, point-to-point stream profile."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class StreamConnection:
    name: str
    producer: str
    producer_port: str
    consumer: str
    consumer_port: str
    depth: int = 1


@dataclass(frozen=True)
class BoundedStreamLoop:
    """Derived facts for retained producer, accumulator and transform loops.

    These facts describe actual operations, not optional saved trip-count
    annotations. The induction value starts at zero and increases by one; its
    declared integer type can represent every value through the final bound.
    """

    procedure_id: str
    loop_id: str
    header_id: str
    body_id: str
    induction_id: str
    increment_id: str
    condition_id: str
    accumulator_id: str | None
    accumulation_id: str | None
    pop_id: str | None
    bound: int
    induction_type: str
    kind: str = "consumer"
    load_id: str | None = None
    push_id: str | None = None
    predicate_id: str | None = None
    stream_events: tuple[tuple[str, str, str], ...] = ()


def validate_transform_count_result(bound: int, result_type: str) -> None:
    """The scalar transform result is the exact count, not a wrapped literal."""
    kind = re.fullmatch(r"([iu])([1-9][0-9]*)", result_type or "")
    if (type(bound) is not int or bound < 0 or kind is None
            or bound.bit_length() > int(kind[2]) - int(kind[1] == "i")):
        raise ValueError(f"bounded stream transform iteration count {bound} is not representable by return type '{result_type}'")


def bounded_stream_loop_contracts(design, groups=None) -> dict[str, BoundedStreamLoop]:
    """Validate the first stream-loop profile from canonical region contents.

    A parent forks one dedicated leaf: either a one-reader accumulator or a
    two-reader/one-writer scalar transform. A memory-producer parent may feed
    the accumulator from its own addressed-load/push loop. All loops use
    index=0, index<literal_bound, index+=1, with ordered blocking stream events.
    Token counts in the parent deliberately need not match: underfeeding and
    an early join remain synthesizable deadlocks for verification to diagnose.
    """
    from .sched.regions import procedure_regions

    if groups is None:
        # Allocation artifacts also carry the library executability graph;
        # it is not part of the procedure ownership tree.
        from copy import copy
        owned = copy(design)
        owned.regions = [region for region in design.regions if region.kind != "executability"]
        groups = procedure_regions(owned)
    loops = [(proc, members, node) for proc, members in groups.items()
             for member in members for node in member.nodes if node.opcode == "loop"]
    imported_consumers = imported_stream_consumers(groups)
    if not loops and not imported_consumers:
        return {}
    if len(loops) > 2 or len({proc for proc, _, _ in loops}) != len(loops):
        raise ValueError("stream synthesis supports one nonnested literal-bound consumer or transform loop and an optional memory-producer loop")
    if any(node.opcode == "branch" for owned in groups.values() for region in owned for node in region.nodes):
        raise ValueError("bounded stream loops do not support branches")
    loop_procedures = {proc for proc, _, _ in loops}
    if any(len(owned) != 1 for name, owned in groups.items() if name not in loop_procedures):
        raise ValueError("bounded stream loops require straight-line procedures outside the bounded producer and leaf")
    contracts = {loop.id: _bounded_stream_loop_contract(proc, members, loop, stage=design.stage)
                 for proc, members, loop in loops}
    consumers = [contract for contract in contracts.values() if contract.kind in {"consumer", "transform"}]
    producers = [contract for contract in contracts.values() if contract.kind == "producer"]
    if len(consumers) + len(imported_consumers) != 1 or len(producers) > 1:
        raise ValueError("bounded stream loops require one consumer or transform and at most one memory producer")
    # A separately compiled leaf has no incoming call in its compilation unit.
    # Its actual loop is still validated above; exporting it does not invent a
    # parent or replace its blocking stream events with an atomic call summary.
    if len(groups) == 1 and len(consumers) == 1 and not producers:
        source = next(node for node in next(iter(groups.values()))[0].nodes if node.attributes.get("role") == "source")
        if source.attributes.get("entry") is True:
            return contracts
    consumer_id = consumers[0].procedure_id if consumers else next(iter(imported_consumers))
    calls = [(parent, node) for parent, owned in groups.items() for region in owned
             for node in region.nodes if node.opcode == "call" and node.attributes.get("child") == consumer_id]
    if len(calls) != 1 or calls[0][1].attributes.get("async_fork") is not True:
        raise ValueError(f"bounded stream loop '{consumer_id}' requires one dedicated fork from a straight-line parent or memory producer")
    if producers:
        leaf_profile = consumers[0].kind if consumers else imported_consumers[consumer_id]["profile"]
        if leaf_profile not in {"consumer", "bounded_consumer_v1"}:
            raise ValueError("bounded memory producer requires the single-reader consumer profile")
        producer = producers[0]
        if calls[0][0] != producer.procedure_id:
            raise ValueError("bounded memory producer must directly fork its stream consumer")
        source = next(node for node in groups[producer.procedure_id][0].nodes if node.attributes.get("role") == "source")
        queue, = local_streams(source)
        if calls[0][1].operands[1:] != (queue + ".reader",):
            raise ValueError("bounded memory producer must delegate its own FIFO reader to the consumer")
    return contracts


def imported_stream_consumers(groups) -> dict[str, dict]:
    """Return validated leaf stream declarations, without exposing hidden nodes."""
    from .callable_imports import imported_contract

    return {proc: contract["stream"] for proc, members in groups.items()
            if (contract := imported_contract(members[0])) is not None and "stream" in contract}


def _bounded_stream_loop_contract(proc, members, loop, *, stage):
    """Derive one role from actual retained operations and scalar recurrences."""
    from .memory import memory_element_type

    def reject(detail):
        raise ValueError(f"bounded stream loop '{proc}/{loop.id}' {detail}")

    if len(members) != 3 or loop not in members[0].nodes:
        reject("requires one nonnested loop with separate header and body regions")
    source = next((node for node in members[0].nodes if node.attributes.get("role") == "source"), None)
    if source is None:
        reject("requires a procedure source signature")
    owned = local_streams(source)
    endpoints = endpoint_types(source)
    readers = {name: kind for name, kind in endpoints.items() if stream_type(kind)[0] == "in"}
    kind = "producer" if owned else "transform" if len(endpoints) > 1 else "consumer"
    if kind == "consumer":
        if len(readers) != 1 or len(endpoints) != 1:
            reject("requires one formal reader endpoint and no private stream storage")
    elif kind == "transform":
        signature = tuple(zip(source.attributes.get("params", ()), source.attributes.get("param_types", ()), strict=True))
        endpoint_kinds = tuple(stream_type(type_name) for _, type_name in signature)
        if (len(signature) != 3 or len(endpoints) != 3
                or any(endpoint is None for endpoint in endpoint_kinds)
                or tuple(endpoint[0] for endpoint in endpoint_kinds) != ("in", "in", "out")
                or len({endpoint[1] for endpoint in endpoint_kinds}) != 1):
            reject("requires two reader formals followed by one writer of the same element type")
    elif len(owned) != 1 or len(endpoints) != 2 or source.attributes.get("entry") is not True:
        reject("requires one entry-owned FIFO and no external stream endpoints")
    node_regions = {node.id: region.id for region in members for node in region.nodes}
    nodes = {node.id: node for region in members for node in region.nodes}
    aliases = dict(nodes)
    for region in members:
        for mapping in region.mappings:
            target = nodes.get(mapping.node_id)
            if target is None or node_regions[target.id] != region.id:
                reject("has a missing or nonlocal value producer")
            previous = aliases.get(mapping.source_id)
            if previous is not None and previous.id != target.id:
                reject("has ambiguous value producers")
            aliases[mapping.source_id] = target
    regions = {region.id: region for region in members}
    header_id, body_id = loop.attributes.get("header_child"), loop.attributes.get("body_child")
    if (not isinstance(header_id, str) or not isinstance(body_id, str)
            or header_id == body_id or header_id not in regions or body_id not in regions):
        reject("requires valid, distinct owned header and body regions")
    header, body = regions[header_id], regions[body_id]

    def operations(region):
        for node in region.nodes:
            if node.attributes.get("role") in {"source", "sink"} and (node.opcode != "nop" or node.operands or node.result_type is not None):
                reject("requires nop source/sink boundaries without hidden operations")
        return [node for node in region.nodes if node.attributes.get("role") not in {"source", "sink"}]

    def literal(operand, type_name):
        match = re.fullmatch(r"([0-9]+):([iu][1-9][0-9]*)", operand) if isinstance(operand, str) else None
        return int(match[1]) if match is not None and match[2] == type_name else None

    condition_name = loop.attributes.get("condition")
    condition = aliases.get(condition_name) if isinstance(condition_name, str) else None
    predicate = None
    if condition is not None and condition.opcode == "trunc":
        # A typed component library can expose a full-word comparison result.
        # Allocation then stores that actual result and restores the semantic
        # i1 predicate with one explicit adapter. Keep both timed operations;
        # recognizing their relation must not bypass either capture edge.
        predicate = condition
        physical = aliases.get(predicate.operands[0]) if len(predicate.operands) == 1 else None
        if (physical is None or node_regions.get(predicate.id) != header_id
                or predicate.result_type != "i1" or predicate.attributes.get("class") != "ADAPT"
                or predicate.attributes.get("source_type") != physical.result_type
                or predicate.attributes.get("target_type") != "i1"
                # The scheduler marks its output stage before validating the
                # allocation input. capture_step distinguishes that transient
                # input from the normalized one-edge stored adapter.
                or predicate.attributes.get("delay") != (1 if stage in {"bind", "fsm"} or "capture_step" in predicate.attributes else 0)
                or predicate.attributes.get("ii") != 0
                or re.fullmatch(r"[iu](?:[2-9]|[1-9][0-9]+)", physical.result_type or "") is None):
            reject("requires a canonical comparison-to-i1 allocation adapter")
        condition = physical
    if (condition is None or node_regions[condition.id] != header_id or condition.opcode != "lt"
            or (predicate is None and condition.result_type != "i1") or len(condition.operands) != 2
            or loop.attributes.get("continue_on_true") is not True):
        reject("requires an index < literal-bound header with a true body edge")
    induction = aliases.get(condition.operands[0])
    carries = [node for node in operations(header) if node.opcode == "phi" and node.attributes.get("loop_owner") == loop.id]
    expected_header = {condition.id, *(node.id for node in carries)}
    if predicate is not None:
        expected_header.add(predicate.id)
    if induction not in carries or len(carries) != (2 if kind == "consumer" else 1) or set(node.id for node in operations(header)) != expected_header:
        reject("requires exactly the induction carry, optional consumer accumulation carry, and header comparison")
    for carry in carries:
        if carry.operands != (carry.attributes.get("initial_operand"), carry.attributes.get("backedge_operand")):
            reject("requires carry operands matching their initialization and backedge")
    induction_type = induction.result_type
    integer = re.fullmatch(r"([iu])([1-9][0-9]*)", induction_type or "")
    bound = literal(condition.operands[1], induction_type)
    if integer is None or bound is None or literal(induction.attributes.get("initial_operand"), induction_type) != 0:
        reject("requires a zero initial induction value and a typed literal bound")
    maximum = (1 << (int(integer[2]) - (integer[1] == "i"))) - 1
    if maximum < 1 or bound > maximum:
        reject("requires a representable nonnegative bound without induction wraparound")
    increment = aliases.get(induction.attributes.get("backedge_operand"))
    if (increment is None or node_regions[increment.id] != body_id or increment.opcode != "add"
            or increment.result_type != induction_type or len(increment.operands) != 2
            or not any(aliases.get(increment.operands[i]) is induction
                       and literal(increment.operands[1 - i], induction_type) == 1 for i in (0, 1))):
        reject("requires a unit induction increment in the unique body/latch")
    if kind == "producer":
        loads = [node for node in operations(body) if node.opcode == "load"]
        pushes = [node for node in operations(body) if node.opcode == "push"]
        if len(loads) != 1 or len(pushes) != 1:
            reject("requires exactly one addressed load and one FIFO push per iteration")
        load, push = loads[0], pushes[0]
        queue, spec = next(iter(owned.items()))
        params = dict(zip(source.attributes.get("params", ()), source.attributes.get("param_types", ()), strict=True))
        memory_type = params.get(load.operands[0]) if len(load.operands) == 2 else None
        if (len(params) != 1 or memory_element_type(memory_type) != spec["element_type"]
                or load.result_type != spec["element_type"] or aliases.get(load.operands[1]) is not induction):
            reject("requires a matching whole-array parameter load indexed by its induction carry")
        extent = re.fullmatch(r"memref<[iu][1-9][0-9]*,\s*([1-9][0-9]*)>", memory_type)
        if extent is None or bound > int(extent[1]):
            reject("requires a fixed memory extent covering every literal-bound load")
        if (len(push.operands) != 2 or push.operands[0] != queue + ".writer"
                or aliases.get(push.operands[1]) is not load or push.result_type is not None):
            reject("must push the held load result to its own FIFO writer")
        if {node.id for node in operations(body)} != {load.id, push.id, increment.id}:
            reject("does not support additional producer body operations, stores, calls, or nested control")
        roots = operations(members[0])
        forks = [node for node in roots if node.opcode == "call" and node.attributes.get("async_fork") is True]
        joins = [node for node in roots if "async_join" in node.attributes]
        returns = [node for node in roots if node.opcode == "ret"]
        if (len(forks) != 1 or len(joins) != 1 or len(returns) != 1
                or joins[0].attributes.get("async_join") != forks[0].id
                or len(returns[0].operands) != 1 or aliases.get(returns[0].operands[0]) is not joins[0]
                or {node.id for node in roots} != {loop.id, forks[0].id, joins[0].id, returns[0].id}):
            reject("requires one fork, loop, scalar join and final joined-result return")
        order = source.attributes.get("effect_order")
        if (not isinstance(order, tuple) or any(node.id not in order for node in (loop, forks[0], joins[0]))
                or order.index(forks[0].id) >= order.index(loop.id)
                or order.index(forks[0].id) >= order.index(joins[0].id)):
            reject("requires its fork before the producer loop and matching join")
        return BoundedStreamLoop(proc, loop.id, header_id, body_id, induction.id,
                                 increment.id, condition.id, None, None, None, bound,
                                 induction_type, kind="producer", load_id=load.id, push_id=push.id,
                                 predicate_id=predicate.id if predicate is not None else None,
                                 stream_events=((push.id, "push", push.operands[0]),))
    if kind == "transform":
        # Communication order is joint across ports. Scalar payload operations
        # retain normal allocation/scheduling legality and are not recognized as
        # a special addition/subtraction stream primitive.
        from .sched.hierarchy import PURE_SCALAR_OPS

        body_ops = operations(body)
        events = [node for node in body_ops if is_stream_operation(node)]
        body_source = next(node for node in body.nodes if node.attributes.get("role") == "source")
        order = body_source.attributes.get("effect_order")
        by_id = {node.id: node for node in events}
        if not isinstance(order, tuple) or len(order) != 3 or set(order) != set(by_id):
            reject("requires exactly three ordered stream events per iteration")
        ordered = [by_id[node_id] for node_id in order]
        expected = tuple(zip(("pop", "pop", "push"), (name for name, _ in signature), strict=True))
        if tuple((node.opcode, node.operands[0] if node.operands else None) for node in ordered) != expected:
            reject("requires the joint event order pop first reader, pop second reader, push writer")
        if any(node.opcode not in PURE_SCALAR_OPS and node.id not in by_id for node in body_ops):
            reject("requires a pure scalar payload DAG without memory, calls, carries, or nested control")
        returns = [node for node in operations(members[0]) if node.opcode == "ret"]
        if (len(returns) != 1 or len(returns[0].operands) != 1
                or literal(returns[0].operands[0], source.attributes.get("return_type")) != bound
                or {node.id for node in operations(members[0])} != {loop.id, returns[0].id}):
            reject("must return its literal iteration bound after the loop")
        validate_transform_count_result(bound, source.attributes.get("return_type"))
        return BoundedStreamLoop(proc, loop.id, header_id, body_id, induction.id,
                                 increment.id, condition.id, None, None, None, bound,
                                 induction_type, kind="transform", push_id=ordered[-1].id,
                                 predicate_id=predicate.id if predicate is not None else None,
                                 stream_events=tuple((node.id, node.opcode, node.operands[0]) for node in ordered))
    accumulator = next(node for node in carries if node is not induction)
    pops = [node for node in operations(body) if node.opcode == "pop"]
    if len(pops) != 1 or pops[0].operands != (next(iter(readers)),):
        reject("requires exactly one blocking pop from its reader per iteration")
    pop = pops[0]
    accumulation = aliases.get(accumulator.attributes.get("backedge_operand"))
    if (accumulation is None or node_regions[accumulation.id] != body_id or accumulation.opcode != "add"
            or accumulation.result_type != accumulator.result_type or pop.result_type != accumulator.result_type
            or literal(accumulator.attributes.get("initial_operand"), accumulator.result_type) != 0
            or len(accumulation.operands) != 2
            or {aliases.get(value).id if aliases.get(value) is not None else None for value in accumulation.operands}
            != {accumulator.id, pop.id}):
        reject("requires a zero-initialized scalar sum of each accepted pop")
    if {node.id for node in operations(body)} != {pop.id, increment.id, accumulation.id}:
        reject("does not support additional body operations, memory, calls, or nested control")
    exported = [node for node in operations(members[0]) if node.attributes.get("loop_result") == loop.id]
    returns = [node for node in operations(members[0]) if node.opcode == "ret"]
    if (len(exported) != 1 or exported[0].opcode != "mov" or len(exported[0].operands) != 1
            or aliases.get(exported[0].operands[0]) is not accumulator or len(returns) != 1
            or len(returns[0].operands) != 1 or aliases.get(returns[0].operands[0]) is not exported[0]
            or {node.id for node in operations(members[0])} != {loop.id, exported[0].id, returns[0].id}):
        reject("must return its final accumulator through the loop exit export")
    return BoundedStreamLoop(proc, loop.id, header_id, body_id, induction.id,
                             increment.id, condition.id, accumulator.id, accumulation.id,
                             pop.id, bound, induction_type, predicate_id=predicate.id if predicate is not None else None,
                             stream_events=((pop.id, "pop", pop.operands[0]),))


def stream_type(type_name: object) -> tuple[str, str] | None:
    """Return direction and scalar element type for a canonical endpoint type."""
    if not isinstance(type_name, str):
        return None
    match = re.fullmatch(r"(i|o)stream<([iu][1-9][0-9]*)>", type_name)
    return ("in" if match[1] == "i" else "out", match[2]) if match else None


def stream_endpoint(parameter: str) -> str:
    return f"stream_local_{parameter.replace('.', '_')}" if "." in parameter else f"stream_{parameter}"


def is_stream_operation(node: object) -> bool:
    return getattr(node, "opcode", None) in {"pop", "push"}


def local_streams(source: object) -> dict[str, dict]:
    """Validate the frozen, procedure-owned FIFO declarations in a signature."""
    import json

    attributes = source if isinstance(source, dict) else source.attributes
    raw = attributes.get("local_streams")
    if raw is None:
        return {}
    if not isinstance(raw, str):
        raise ValueError("local_streams must be a canonical JSON object string")
    try:
        declarations = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("local_streams must be a canonical JSON object string") from exc
    if not isinstance(declarations, dict) or json.dumps(declarations, sort_keys=True, separators=(",", ":")) != raw:
        raise ValueError("local_streams must be a canonical JSON object string")
    parameters = set(attributes.get("params", ()))
    for name, spec in declarations.items():
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) is None or name in parameters:
            raise ValueError(f"invalid or colliding local stream name '{name}'")
        if not isinstance(spec, dict) or set(spec) != {"element_type", "depth"}:
            raise ValueError(f"local stream '{name}' requires element_type and depth")
        if not isinstance(spec["element_type"], str) or re.fullmatch(r"[iu][1-9][0-9]*", spec["element_type"]) is None:
            raise ValueError(f"local stream '{name}' requires a scalar integer element type")
        if type(spec["depth"]) is not int or spec["depth"] < 1:
            raise ValueError(f"local stream '{name}' requires a positive integer depth")
    return declarations


def endpoint_types(source: object) -> dict[str, str]:
    """Map formal and local endpoint references to their directional types."""
    attributes = source if isinstance(source, dict) else source.attributes
    result = {
        name: type_name
        for name, type_name in zip(attributes.get("params", ()), attributes.get("param_types", ()), strict=True)
        if stream_type(type_name) is not None
    }
    for name, spec in local_streams(source).items():
        result[f"{name}.reader"] = f"istream<{spec['element_type']}>"
        result[f"{name}.writer"] = f"ostream<{spec['element_type']}>"
    ports = [stream_endpoint(endpoint) for endpoint in result]
    if len(ports) != len(set(ports)):
        raise ValueError("formal and local stream endpoints have colliding HDL port names")
    return result


def resolve_stream_bindings(groups):
    """Resolve static endpoint identities without copying FIFO storage.

    Shared functions may reuse one binding, but cannot select a different
    physical endpoint on each call in this profile. Each physical direction
    has one actor that actually performs transfers; forwarding is not an actor.
    """
    sources = {proc: next(n for n in members[0].nodes if n.attributes.get("role") == "source")
               for proc, members in groups.items()}
    bindings = {}
    objects = {}
    for proc, source in sources.items():
        for name, spec in local_streams(source).items():
            objects[proc, name] = spec
            for suffix, direction in (("reader", "in"), ("writer", "out")):
                bindings[proc, f"{name}.{suffix}"] = (proc, name, direction)
        if source.attributes.get("entry") is True:
            for parameter, type_name in endpoint_types(source).items():
                if "." not in parameter:
                    bindings[proc, parameter] = (proc, parameter, stream_type(type_name)[0])
    calls = [(proc, node) for proc, members in groups.items() for member in members
             for node in member.nodes if node.opcode == "call"]
    for _ in range(len(groups) + 1):
        changed = False
        for proc, node in calls:
            child = node.attributes["child"]
            signature = sources[child].attributes
            for actual, formal, type_name in zip(node.operands[1:], signature["params"], signature["param_types"], strict=True):
                if stream_type(type_name) is None:
                    continue
                identity = bindings.get((proc, actual))
                if identity is None:
                    continue
                previous = bindings.get((child, formal))
                if previous is not None and previous != identity:
                    raise ValueError(f"stream parameter '{child}/{formal}' has multiple physical bindings; dynamic endpoint selection is unsupported")
                if previous is None:
                    bindings[child, formal] = identity
                    changed = True
        if not changed:
            break
    users = {}
    for proc, members in groups.items():
        for endpoint in endpoint_types(sources[proc]):
            if (proc, endpoint) not in bindings:
                raise ValueError(f"stream endpoint '{proc}/{endpoint}' has no static physical binding")
        endpoints_used = [node.operands[0] for member in members for node in member.nodes if is_stream_operation(node)]
        # An opaque leaf performs its advertised blocking transfers internally;
        # each formal is a physical actor, not a forwarding-only endpoint.
        imported = imported_stream_consumers({proc: members})
        if proc in imported:
            endpoints_used.extend(endpoint_types(sources[proc]))
        for endpoint in endpoints_used:
            key = proc, endpoint
            identity = bindings[key]
            if identity in users and users[identity] != key:
                raise ValueError(f"stream endpoint '{identity[0]}/{identity[1]}' has multiple direct {identity[2]} actors")
            users[identity] = key
    return bindings, users, objects
