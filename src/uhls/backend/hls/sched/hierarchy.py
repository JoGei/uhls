"""Dependency-driven local schedules around retained request/response calls."""

from __future__ import annotations

from collections.abc import Callable
import re

from uhls.backend.hls.alloc import _operand_type
from uhls.backend.hls.callable_imports import imported_contract, validate_imported_procedures
from uhls.backend.hls.streams import bounded_stream_loop_contracts, endpoint_types, imported_stream_consumers, is_stream_operation, local_streams, resolve_stream_bindings, stream_endpoint, stream_type
from uhls.backend.hls.memory import is_memory_operation, local_arrays, memory_byte_count, memory_element_type, memory_endpoint, memory_types
from uhls.backend.hls.uhir.model import UHIRDesign, UHIREdge, UHIRNode, UHIRRegion
from uhls.backend.hls.uhir.timing import TimingVar

from .interfaces import SGUScheduleResult, SGUScheduler, SGUSchedulerBase
from .regions import ensure_modular_value_dependencies, is_loop_carry, procedure_regions


_SCALAR_OPS = frozenset({
    "nop", "const", "ret", "call", "branch", "loop", "load", "store", "pop", "push", "phi", "mov", "neg", "not", "add", "sub", "mul", "div", "mod",
    "and", "or", "xor", "shl", "shr", "eq", "ne", "lt", "le", "gt", "ge", "sext", "zext", "trunc",
})
_DYNAMIC_OPS = frozenset({"call", "branch", "loop", "load", "store", "pop", "push"})
PURE_SCALAR_OPS = _SCALAR_OPS - _DYNAMIC_OPS - {"nop", "ret", "phi"}


def is_modular_design(design: UHIRDesign) -> bool:
    """New source procedures opt into retained request/response interfaces."""
    return any(
        node.opcode == "nop" and node.attributes.get("role") == "source"
        and node.attributes.get("interface") == "req_resp"
        for region in design.regions for node in region.nodes
    )


def schedule_modular_regions(
    design: UHIRDesign,
    scheduler: SGUScheduler,
    *,
    apply_schedule_result: Callable[[UHIRRegion, SGUScheduleResult], None],
) -> None:
    """Schedule static segments independently around dynamic dependencies.

    Phase numbers identify local timelines, never a serial execution order.
    Calls retain event-driven completion and shared procedures are not cloned.
    """
    validate_modular_profile(design)
    for region in design.regions:
        if imported_contract(region) is not None:
            # Declaration coordinates satisfy the stage format; no opaque
            # operations or external service endpoints are scheduled here.
            for node in region.nodes:
                node.attributes.update(phase=0, start=0, end=0)
            source = next(node for node in region.nodes if node.attributes.get("role") == "source")
            source.attributes.update(capacity=1, control_model="dependency")
            continue
        _schedule_procedure(region, scheduler, apply_schedule_result)


def validate_modular_profile(design: UHIRDesign) -> None:
    """Check callable shape and signatures at source and saved-artifact entries."""
    helper = SGUSchedulerBase()
    groups = procedure_regions(design)
    imports = validate_imported_procedures(design)
    sources: dict[str, UHIRNode] = {}
    symbols: set[str] = set()
    for members in groups.values():
        region = members[0]
        source = helper.get_source(region)
        helper.get_sink(region)
        if source.attributes.get("interface") != "req_resp":
            raise ValueError(f"modular scheduling requires a defined req_resp procedure for '{region.id}'; unresolved callees are unsupported")
        symbol = source.attributes.get("symbol")
        if not isinstance(symbol, str) or not symbol or symbol in symbols:
            raise ValueError(f"modular procedure '{region.id}' requires a unique symbol")
        symbols.add(symbol)
        sources[region.id] = source
        params = source.attributes.get("params")
        param_types = source.attributes.get("param_types")
        if not isinstance(params, tuple) or not isinstance(param_types, tuple) or len(params) != len(param_types):
            raise ValueError(f"modular procedure '{region.id}' requires matching params and param_types tuples")
        if len(set(params)) != len(params):
            raise ValueError(f"modular procedure '{region.id}' has duplicate parameter names")
        if any(not _scalar_type(value) and memory_element_type(value) is None and stream_type(value) is None for value in param_types):
            raise ValueError(f"modular scheduling requires scalar, whole-array memref, or directional stream parameters in '{region.id}'")
        for value in param_types:
            if (element := memory_element_type(value)) is not None:
                memory_byte_count(element)
        result_type = source.attributes.get("return_type")
        if result_type != "void" and not _scalar_type(result_type):
            raise ValueError(f"modular scalar scheduling requires a scalar or void return_type in '{region.id}'")
        endpoint_types(source)
        arrays = local_arrays(source)
        if arrays and region.id in imports:
            raise ValueError(f"imported procedure '{region.id}' cannot declare source-local arrays")
        if set(arrays) & set(local_streams(source)):
            raise ValueError(f"modular procedure '{region.id}' has a local array/stream name collision")
        returns = [node for member in members for node in member.nodes if node.opcode == "ret"]
        if region.id not in imports and (len(returns) != 1 or len(returns[0].operands) != (0 if result_type == "void" else 1)):
            raise ValueError(f"modular scalar procedure '{region.id}' requires one matching return")
        if returns and returns[0] not in region.nodes:
            raise ValueError(f"modular procedure '{region.id}' rejects noncanonical early returns inside control regions")
        for member in members:
            helper.get_source(member)
            helper.get_sink(member)
        for node in (node for member in members for node in member.nodes):
            if node.opcode not in _SCALAR_OPS:
                raise ValueError(
                    f"modular scalar scheduling does not yet support retained '{node.opcode}' in '{region.id}/{node.id}'; "
                    "this operation has no supported modular protocol"
                )
            if node.result_type is not None and not _scalar_type(node.result_type):
                raise ValueError(f"modular scalar scheduling requires a scalar result for '{region.id}/{node.id}'")
            if node.opcode not in {"call", "branch", "loop"} and any(key in node.attributes for key in ("child", "true_child", "false_child", "header_child", "body_child")):
                raise ValueError(f"modular scalar scheduling only supports retained call/branch/loop hierarchy, got '{region.id}/{node.id}'")
        for member in members:
            local = {node.id: node for node in member.nodes}
            for node in member.nodes:
                if node.opcode != "phi" or is_loop_carry(node):
                    continue
                branch = local.get(node.attributes.get("merge_branch"))
                incoming = node.attributes.get("incoming", ())
                if branch is None or branch.opcode != "branch" or len(node.operands) != 2 or len(incoming) != 2:
                    raise ValueError(f"modular phi '{node.id}' requires a canonical two-arm merge_branch")
                choices = dict(zip(incoming, node.operands, strict=True))
                for arm in ("true", "false"):
                    operand = node.attributes.get(f"{arm}_operand")
                    if operand is None or choices.get(branch.attributes.get(f"{arm}_input_label")) != operand:
                        raise ValueError(f"modular phi '{node.id}' has inconsistent {arm} predecessor selection")
    has_streams = any(endpoint_types(source) for source in sources.values()) or any(
        is_stream_operation(node) for region in design.regions for node in region.nodes
    )
    if has_streams:
        if any("stream" not in contract for contract in imports.values()):
            raise ValueError("stream synthesis only imports bounded leaf consumer or transform packages")
        stream_loops = bounded_stream_loop_contracts(design, groups)
        if not stream_loops and (any(len(members) != 1 for members in groups.values())
                                or any(node.opcode in {"branch", "phi"} for region in design.regions for node in region.nodes)):
            raise ValueError("stream synthesis supports straight-line procedures without branches or loops")
    else:
        stream_loops = {}
    loop_consumers = {contract.procedure_id for contract in stream_loops.values() if contract.kind in {"consumer", "transform"}}
    loop_consumers.update(imported_stream_consumers(groups))
    entries = [region_id for region_id, source in sources.items() if source.attributes.get("entry") is True]
    if len(entries) != 1:
        raise ValueError("modular scheduling requires exactly one entry procedure")

    children: dict[str, list[str]] = {name: [] for name in groups}
    symbol_regions = {source.attributes["symbol"]: name for name, source in sources.items()}
    for name, contract in imports.items():
        children[name].extend(symbol_regions[service["symbol"]] for service in contract["services"])
    for region_id, members in groups.items():
        region = members[0]
        value_types = _procedure_value_types(design, members, sources[region_id])
        for node in (node for member in members for node in member.nodes):
            if is_stream_operation(node):
                _validate_stream_operation(node, sources[region_id], value_types)
            elif node.opcode != "call" and any(stream_type(_operand_type(value, node, value_types)) is not None for value in node.operands):
                raise ValueError(f"stream endpoint cannot be used as a scalar value in '{node.id}'")
            if is_memory_operation(node):
                _validate_memory_operation(node, sources[region_id], value_types)
            elif node.opcode != "call" and any(memory_element_type(_operand_type(value, node, value_types)) is not None for value in node.operands):
                raise ValueError(f"modular node '{node.id}' cannot compute with a memref; whole arrays may only be accessed or forwarded to calls")
            if node.opcode in {"branch", "loop"}:
                # Integer conditions use C's zero/nonzero rule. The controller
                # captures the comparison, never a truncation to the low bit.
                condition = node.operands[0] if node.opcode == "branch" else node.attributes["condition"]
                condition_type = _operand_type(condition, node, value_types)
                if not _scalar_type(condition_type) and condition not in {"true", "false"}:
                    raise ValueError(f"modular {node.opcode} '{node.id}' requires a known scalar integer condition")
            if node.opcode == "phi":
                for operand in node.operands:
                    actual_type = _operand_type(operand, node, value_types)
                    if operand in {"true", "false"}:
                        actual_type = "i1"
                    if (actual_type is not None or is_loop_carry(node)) and actual_type != node.result_type:
                        raise ValueError(f"modular phi '{node.id}' has a mismatched input type")
            if "loop_result" in node.attributes and len(node.operands) == 1:
                if _operand_type(node.operands[0], node, value_types) != node.result_type:
                    raise ValueError(f"modular loop result '{node.id}' has a mismatched header type")
            if node.opcode != "call":
                continue
            child = node.attributes.get("child")
            if not isinstance(child, str) or child not in sources:
                raise ValueError(f"modular call '{region.id}/{node.id}' references an unknown procedure")
            callee = sources[child]
            if not node.operands or node.operands[0] != callee.attributes["symbol"]:
                raise ValueError(f"modular call '{region.id}/{node.id}' has a callee symbol/child mismatch")
            if len(node.operands) - 1 != len(callee.attributes["params"]):
                raise ValueError(f"modular call '{region.id}/{node.id}' has an argument count mismatch")
            for index, (operand, expected_type) in enumerate(
                zip(node.operands[1:], callee.attributes["param_types"], strict=True), start=1,
            ):
                if memory_element_type(expected_type) is not None:
                    caller_memories = memory_types(sources[region_id])
                    if operand not in caller_memories:
                        raise ValueError(f"modular call '{region.id}/{node.id}' argument {index} must forward a whole-array parameter or local object, not a computed selector")
                actual_type = _operand_type(operand, node, value_types)
                if actual_type is None and operand in {"true", "false"}:
                    actual_type = "i1"
                if actual_type is None:
                    raise ValueError(
                        f"modular call '{region.id}/{node.id}' argument {index} ('{operand}') has no known scalar type; "
                        "use a typed literal or an explicit cast before the call"
                    )
                if not _argument_types_match(actual_type, expected_type):
                    raise ValueError(
                        f"modular call '{region.id}/{node.id}' argument {index} ('{operand}') has type '{actual_type}', "
                        f"expected '{expected_type}'; insert an explicit cast before the call"
                    )
            if (node.result_type or "void") != callee.attributes["return_type"]:
                raise ValueError(f"modular call '{region.id}/{node.id}' has a return type mismatch")
            children[region.id].append(child)

    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(region_id: str) -> None:
        if region_id in visiting:
            raise ValueError(f"modular scheduling does not support recursive procedure calls at '{region_id}'")
        if region_id in visited:
            return
        visiting.add(region_id)
        for child in children[region_id]:
            visit(child)
        visiting.remove(region_id)
        visited.add(region_id)

    for region_id in children:
        visit(region_id)
    if has_streams:
        resolve_stream_bindings(groups)
    calls = [(proc, node) for proc, members in groups.items() for member in members
             for node in member.nodes if node.opcode == "call"]
    for proc, fork in calls:
        if fork.attributes.get("async_fork") is not True:
            continue
        child = fork.attributes["child"]
        if sum(node.attributes["child"] == child for _, node in calls) != 1:
            raise ValueError(f"fork '{fork.id}' requires a dedicated callee with one physical callsite")
        if not endpoint_types(sources[child]):
            raise ValueError(f"fork '{fork.id}' requires a stream-bearing callee in this profile")
        pending, checked = [child], set()
        while pending:
            descendant = pending.pop()
            if descendant in checked:
                continue
            checked.add(descendant)
            if local_arrays(sources[descendant]):
                raise ValueError(f"fork '{fork.id}' cannot overlap a child owning local arrays")
            if ((descendant in imports and descendant not in loop_consumers)
                    or (len(groups[descendant]) != 1 and descendant not in loop_consumers)):
                raise ValueError(f"fork '{fork.id}' requires straight-line source callees or a bounded stream consumer or transform")
            # A shared descendant could receive the same delegated endpoint
            # from an unrelated caller while the task is active. Static wiring
            # alone would hide that alias behind one physical stream actor.
            if endpoint_types(sources[descendant]) and sum(node.attributes["child"] == descendant for _, node in calls) != 1:
                raise ValueError(f"fork '{fork.id}' requires dedicated stream callees throughout its subtree")
            for node in (node for region in groups[descendant] for node in region.nodes):
                if is_memory_operation(node):
                    raise ValueError(f"fork '{fork.id}' cannot overlap a child with addressed-memory effects")
                if node.attributes.get("async_fork") is True:
                    raise ValueError(f"fork '{fork.id}' does not yet support nested forks")
                if node.opcode == "call":
                    pending.append(node.attributes["child"])
    ensure_modular_value_dependencies(design, groups)


def _argument_types_match(actual: str, expected: str) -> bool:
    actual_element, expected_element = memory_element_type(actual), memory_element_type(expected)
    if expected_element is None:
        return actual == expected
    # Unsized formals accept whole arrays of the same element type. A fixed
    # formal retains its shape contract and cannot silently narrow an object.
    return actual_element == expected_element and ("," not in expected or actual.replace(" ", "") == expected.replace(" ", ""))


def _validate_stream_operation(node: UHIRNode, source: UHIRNode, value_types: dict[str, str]) -> None:
    expected_operands = 1 if node.opcode == "pop" else 2
    if len(node.operands) != expected_operands:
        raise ValueError(f"stream operation '{node.id}' requires {expected_operands} operands")
    endpoint = stream_type(endpoint_types(source).get(node.operands[0]))
    direction = "in" if node.opcode == "pop" else "out"
    if endpoint is None or endpoint[0] != direction:
        raise ValueError(f"stream operation '{node.id}' requires a matching directional endpoint parameter")
    element = endpoint[1]
    if node.opcode == "pop":
        if node.result_type != element:
            raise ValueError(f"stream read '{node.id}' must return its endpoint element type '{element}'")
    elif node.result_type is not None or _operand_type(node.operands[1], node, value_types) != element:
        raise ValueError(f"stream write '{node.id}' requires exactly element type '{element}' and no result")
    if node.attributes.get("stream_type") != element or node.attributes.get("class") != "CTRL" or "bind" in node.attributes:
        raise ValueError(f"stream operation '{node.id}' has a stale allocation contract; rerun allocation")


def _validate_memory_operation(node: UHIRNode, source: UHIRNode, value_types: dict[str, str]) -> None:
    expected_operands = 2 if node.opcode == "load" else 3
    if len(node.operands) != expected_operands:
        raise ValueError(f"modular memory '{node.id}' requires {expected_operands} operands")
    element = memory_element_type(memory_types(source).get(node.operands[0]))
    if element is None:
        raise ValueError(f"modular memory '{node.id}' requires a whole-array memref parameter or local object as its base")
    memory_byte_count(element)
    address_type = _operand_type(node.operands[1], node, value_types)
    if not _scalar_type(address_type) or int(address_type[1:]) > 32:
        raise ValueError(f"modular memory '{node.id}' requires an integer element index of at most 32 bits; use an explicit checked cast")
    if node.opcode == "load":
        if node.result_type != element:
            raise ValueError(f"modular load '{node.id}' must return its memory element type '{element}'")
    elif node.result_type is not None or _operand_type(node.operands[2], node, value_types) != element:
        raise ValueError(f"modular store '{node.id}' requires a value of memory element type '{element}' and no result; use an explicit cast")
    if node.attributes.get("memory_type") != element:
        raise ValueError(f"modular memory '{node.id}' has a missing or inconsistent memory_type; rerun allocation")
    if node.attributes.get("class") != "CTRL" or "bind" in node.attributes:
        raise ValueError(f"modular memory '{node.id}' is an event, not a primitive memory FU")


def _procedure_value_types(design: UHIRDesign, regions: tuple[UHIRRegion, ...], source: UHIRNode) -> dict[str, str]:
    """Resolve semantic value names in their owning procedure, not globally."""
    value_types = {constant.name: constant.type for constant in design.constants}
    value_types.update(zip(source.attributes["params"], source.attributes["param_types"], strict=True))
    value_types.update(endpoint_types(source))
    value_types.update(memory_types(source))
    node_by_id = {node.id: node for region in regions for node in region.nodes}
    for node in node_by_id.values():
        if node.result_type is not None:
            value_types[node.id] = node.result_type
    for mapping in (mapping for region in regions for mapping in region.mappings):
        node = node_by_id.get(mapping.node_id)
        if node is not None and node.result_type is not None:
            value_types[mapping.source_id] = node.result_type
    return value_types


def _scalar_type(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[iu][1-9][0-9]*", value) is not None


def _schedule_procedure(
    region: UHIRRegion,
    scheduler: SGUScheduler,
    apply_schedule_result: Callable[[UHIRRegion, SGUScheduleResult], None],
) -> None:
    helper = SGUSchedulerBase()
    source, sink = helper.get_source(region), helper.get_sink(region)
    for node in region.nodes:
        if is_loop_carry(node):
            node.attributes.update(phase=0, start=0, end=0, delay=0, ii=0, timing="loop_carry")
            node.attributes.pop("capture_step", None)
    predecessors = modular_predecessors(region)
    node_by_id = {node.id: node for node in region.nodes}
    order = _dependency_order(region, predecessors)
    ancestors: dict[str, frozenset[str]] = {}
    groups: dict[tuple[str, ...], list[UHIRNode]] = {}
    for node_id in order:
        node = node_by_id[node_id]
        required_calls: set[str] = set()
        for predecessor in predecessors[node_id]:
            required_calls.update(ancestors[predecessor])
            if node_by_id[predecessor].opcode in _DYNAMIC_OPS:
                required_calls.add(predecessor)
        ancestors[node_id] = frozenset(required_calls)
        key = ("event", node_id) if node.opcode in _DYNAMIC_OPS else ("static", *sorted(required_calls))
        groups.setdefault(key, []).append(node)

    source.attributes.update(phase=0, start=0, end=0, capacity=1, control_model="dependency")
    sink.attributes.update(phase=0, start=0, end=0)
    has_calls = False
    last_local: UHIRRegion | None = None
    for phase, nodes in enumerate(groups.values()):
        for node in nodes:
            node.attributes["phase"] = phase
        if nodes[0].opcode in _DYNAMIC_OPS:
            has_calls = True
            node = nodes[0]
            node.attributes.update(
                start=0, end=0, timing="handshake", handshake="req_resp", capacity=1,
                delay=TimingVar(f"symb_delay_{node.id}"), ii=TimingVar(f"symb_ii_{node.id}"),
                completion=f"resp_fire_{node.id}", ready=f"req_ready_{node.id}",
            )
            if node.opcode in {"branch", "loop"}:
                node.attributes.update(timing=node.opcode, completion=f"completed_{node.id}")
                node.attributes.pop("handshake", None)
                node.attributes.pop("ready", None)
            elif is_stream_operation(node):
                endpoint = stream_endpoint(node.operands[0])
                node.attributes.update(timing="stream", handshake="ready_valid", completion=f"fire_{endpoint}")
                node.attributes.pop("ready", None)
            elif is_memory_operation(node):
                node.attributes.update(timing="memory", completion=f"resp_fire_{memory_endpoint(node)}", ready=f"req_ready_{memory_endpoint(node)}")
            continue
        for node in nodes:
            delay = node.attributes.get("delay")
            if not isinstance(delay, int) or delay < 0:
                raise ValueError(f"modular primitive '{region.id}/{node.id}' requires fixed nonnegative delay")
            if node.result_type is not None and node.opcode != "const":
                node.attributes["delay"] = max(1, delay)
        local = _local_segment(region, source, sink, nodes)
        apply_schedule_result(local, scheduler.schedule_sgu(local))
        _validate_local_timing(local)
        for node in nodes:
            if not isinstance(node.attributes["start"], int) or not isinstance(node.attributes["end"], int):
                raise ValueError(f"modular primitive '{region.id}/{node.id}' requires concrete phase-local timing")
            if node.result_type is not None and node.opcode != "const":
                node.attributes["capture_step"] = node.attributes["end"]
        last_local = local

    if has_calls:
        region.steps = None
        region.latency = TimingVar(f"symb_delay_{region.id}")
        region.initiation_interval = TimingVar(f"symb_ii_{region.id}")
    elif last_local is not None:
        region.steps = last_local.steps
        region.latency = last_local.latency
        region.initiation_interval = last_local.initiation_interval
        local_sink = helper.get_sink(last_local)
        sink.attributes.update(start=local_sink.attributes["start"], end=local_sink.attributes["end"])


def modular_predecessors(region: UHIRRegion) -> dict[str, tuple[str, ...]]:
    """Actual operation dependencies, excluding boundary nops and hierarchy.

    Include semantic operand producers as well as graph edges. Text artifacts
    cannot remove a value dependency merely by omitting its redundant edge.
    """
    nodes = {node.id: node for node in region.nodes}
    operations = {node.id: node for node in region.nodes
                  if node.attributes.get("role") not in {"source", "sink"} and not is_loop_carry(node)}
    predecessors: dict[str, set[str]] = {node_id: set() for node_id in operations}
    for edge in region.edges:
        if edge.kind == "seq":
            continue
        if edge.source not in nodes or edge.target not in nodes:
            raise ValueError(f"modular procedure '{region.id}' contains a nonlocal dependency")
        if edge.source in operations and edge.target in operations:
            predecessors[edge.target].add(edge.source)
    producers = {node.id: node.id for node in operations.values() if node.result_type is not None}
    aliases: dict[str, str] = {}
    for mapping in region.mappings:
        if mapping.node_id not in operations or operations[mapping.node_id].result_type is None:
            continue
        previous = aliases.get(mapping.source_id)
        if ((previous is not None and previous != mapping.node_id)
                or (mapping.source_id in nodes and mapping.source_id != mapping.node_id)):
            raise ValueError(f"modular procedure '{region.id}' has ambiguous value mapping '{mapping.source_id}'")
        aliases[mapping.source_id] = mapping.node_id
    producers.update(aliases)
    for node in operations.values():
        if "loop_result" in node.attributes:
            loop = node.attributes["loop_result"]
            if loop in operations:
                predecessors[node.id].add(loop)
        if node.opcode == "phi":
            branch = node.attributes.get("merge_branch")
            if branch in operations:
                predecessors[node.id].add(branch)
        operands = node.operands[1:] if node.opcode == "call" else node.operands
        for operand in operands:
            if operand in producers:
                predecessors[node.id].add(producers[operand])
    return {node_id: tuple(sorted(values)) for node_id, values in predecessors.items()}


def _dependency_order(region: UHIRRegion, predecessors: dict[str, tuple[str, ...]]) -> list[str]:
    remaining = dict(predecessors)
    ordered: list[str] = []
    completed: set[str] = set()
    while remaining:
        ready = [node_id for node_id, deps in remaining.items() if set(deps) <= completed]
        if not ready:
            raise ValueError(f"modular procedure '{region.id}' contains a cyclic operation dependency")
        ordered.extend(ready)
        completed.update(ready)
        for node_id in ready:
            del remaining[node_id]
    return ordered


def modular_static_phases(region: UHIRRegion) -> dict[int, list[UHIRNode]]:
    """Static operation groups sharing a local, independently started timeline."""
    phases: dict[int, list[UHIRNode]] = {}
    for node in region.nodes:
        if node.opcode not in _DYNAMIC_OPS and not is_loop_carry(node) and node.attributes.get("role") not in {"source", "sink"}:
            phases.setdefault(node.attributes["phase"], []).append(node)
    return {phase: sorted(nodes, key=lambda node: node.id) for phase, nodes in sorted(phases.items())}


def modular_phase_dependencies(region: UHIRRegion) -> dict[int, tuple[str, ...]]:
    predecessors = modular_predecessors(region)
    return {
        phase: tuple(sorted({predecessor for node in nodes for predecessor in predecessors[node.id]
                             if predecessor not in {member.id for member in nodes}}))
        for phase, nodes in modular_static_phases(region).items()
    }


def _validate_local_timing(region: UHIRRegion) -> None:
    """Reject schedules that could read a stored value on its capture edge."""
    node_by_id = {node.id: node for node in region.nodes}
    for node in region.nodes:
        start, end = node.attributes["start"], node.attributes["end"]
        delay = node.attributes["delay"]
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError(f"modular primitive '{region.id}/{node.id}' requires concrete phase-local timing")
        if start < 0 or end != start + max(1, delay) - 1:
            raise ValueError(f"modular primitive '{region.id}/{node.id}' has timing inconsistent with its allocated delay")
    for edge in region.edges:
        producer, consumer = node_by_id[edge.source], node_by_id[edge.target]
        ready = producer.attributes["start"] + producer.attributes["delay"]
        if consumer.attributes["start"] < ready:
            raise ValueError(f"modular schedule violates dependency '{region.id}/{edge.source} -> {edge.target}'; consumer precedes result availability")


def _local_segment(region: UHIRRegion, source: UHIRNode, sink: UHIRNode, nodes: list[UHIRNode]) -> UHIRRegion:
    """Expose an ordinary flat SGU to the selected existing scheduler."""
    local = UHIRRegion(region.id, region.kind)
    local.nodes = [
        UHIRNode(source.id, "nop", attributes={"role": "source", "class": "CTRL", "delay": 0, "ii": 0}),
        *nodes,
        UHIRNode(sink.id, "nop", attributes={"role": "sink", "class": "CTRL", "delay": 0, "ii": 0}),
    ]
    ids = {node.id for node in nodes}
    for target, predecessors in modular_predecessors(region).items():
        if target in ids:
            local.edges.extend(UHIREdge("data", predecessor, target) for predecessor in predecessors if predecessor in ids)
    incoming = {edge.target for edge in local.edges}
    outgoing = {edge.source for edge in local.edges}
    local.edges.extend(UHIREdge("data", source.id, node.id) for node in nodes if node.id not in incoming)
    local.edges.extend(UHIREdge("data", node.id, sink.id) for node in nodes if node.id not in outgoing)
    return local
