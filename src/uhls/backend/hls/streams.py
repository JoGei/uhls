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
    """Derived facts for one retained scalar-accumulating stream consumer loop.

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
    accumulator_id: str
    accumulation_id: str
    pop_id: str
    bound: int
    induction_type: str
    predicate_id: str | None = None


def bounded_stream_loop_contracts(design, groups=None) -> dict[str, BoundedStreamLoop]:
    """Validate one retained consumer loop from canonical region contents.

    A straight-line parent forks one dedicated leaf with index=0,
    index<literal_bound, index+=1, and one blocking pop added to its scalar
    accumulator each iteration. Parent token counts deliberately need not
    match: underfeeding and an early join remain synthesizable deadlocks.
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
    if not loops:
        return {}
    if len(loops) != 1:
        raise ValueError("stream synthesis supports one nonnested literal-bound consumer loop")
    if any(node.opcode == "branch" for owned in groups.values() for region in owned for node in region.nodes):
        raise ValueError("bounded stream loops do not support branches")
    consumer_id, members, loop = loops[0]
    if any(len(owned) != 1 for name, owned in groups.items() if name != consumer_id):
        raise ValueError("bounded stream loops require straight-line procedures outside the consumer")
    contract = _bounded_stream_loop_contract(consumer_id, members, loop, stage=design.stage)
    calls = [node for owned in groups.values() for region in owned for node in region.nodes
             if node.opcode == "call" and node.attributes.get("child") == consumer_id]
    if len(calls) != 1 or calls[0].attributes.get("async_fork") is not True:
        raise ValueError(f"bounded stream loop '{consumer_id}' requires one dedicated fork from a straight-line parent")
    return {loop.id: contract}


def _bounded_stream_loop_contract(proc, members, loop, *, stage):
    """Derive the consumer contract from actual operations and recurrences."""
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
    if owned or len(readers) != 1 or len(endpoints) != 1:
        reject("requires one formal reader endpoint and no private stream storage")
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
    if induction not in carries or len(carries) != 2 or set(node.id for node in operations(header)) != expected_header:
        reject("requires exactly the induction carry, accumulation carry, and header comparison")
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
                             pop.id, bound, induction_type, predicate_id=predicate.id if predicate is not None else None)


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
        for endpoint in endpoints_used:
            key = proc, endpoint
            identity = bindings[key]
            if identity in users and users[identity] != key:
                raise ValueError(f"stream endpoint '{identity[0]}/{identity[1]}' has multiple direct {identity[2]} actors")
            users[identity] = key
    return bindings, users, objects
