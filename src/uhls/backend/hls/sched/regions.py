"""Ownership of structured regions within a callable procedure.

Control regions are local activations, not separately instantiated functions.
Only call edges may share a procedure definition; branch arms have one owner.
"""

from __future__ import annotations

from uhls.backend.hls.alloc import _looks_like_literal_operand
from uhls.backend.hls.callable_imports import imported_contract, validate_imported_procedures
from uhls.backend.hls.streams import endpoint_types, is_stream_operation
from uhls.backend.hls.memory import is_memory_operation, local_arrays, memory_types
from uhls.backend.hls.uhir.model import UHIREdge, UHIRDesign, UHIRNode, UHIRRegion


def is_loop_carry(node: UHIRNode) -> bool:
    return node.opcode == "phi" and "loop_owner" in node.attributes


def control_children(node: UHIRNode) -> tuple[str, ...]:
    if node.opcode == "loop":
        return ("header_child", "body_child")
    if node.opcode == "branch":
        return ("true_child", "false_child")
    return ()


def procedure_regions(design: UHIRDesign) -> dict[str, tuple[UHIRRegion, ...]]:
    """Return each procedure followed by its recursively owned control regions.

    Reject unsupported control before treating its body as unconditional work.
    The traversal also validates saved artifacts, which may bypass source lowering.
    """
    regions = {region.id: region for region in design.regions}
    if len(regions) != len(design.regions):
        raise ValueError("modular scheduling requires unique region identifiers")
    procedures = {name: region for name, region in regions.items() if region.kind == "procedure"}
    owned: set[str] = set()
    groups: dict[str, tuple[UHIRRegion, ...]] = {}
    for name, procedure in procedures.items():
        if procedure.parent is not None:
            raise ValueError(f"modular procedure '{name}' must not have a control-region parent")
        members: list[UHIRRegion] = []

        def visit(region: UHIRRegion) -> None:
            if region.id in owned:
                raise ValueError(f"modular control region '{region.id}' has cyclic or multiple ownership")
            owned.add(region.id)
            members.append(region)
            for node in region.nodes:
                if node.opcode == "branch" and node.attributes.get("control_kind") == "loop":
                    raise ValueError(f"legacy loop control in '{region.id}' requires resequencing for modular synthesis")
                if not control_children(node):
                    continue
                if node.opcode == "branch" and (len(node.operands) != 1 or node.result_type is not None):
                    raise ValueError(f"modular branch '{node.id}' requires one condition and no scalar result")
                if node.opcode == "loop":
                    if node.operands or node.result_type is not None:
                        raise ValueError(f"modular loop '{node.id}' requires no scalar operands or result")
                    if not isinstance(node.attributes.get("condition"), str) or not node.attributes["condition"]:
                        raise ValueError(f"modular loop '{node.id}' requires a header condition")
                    if type(node.attributes.get("continue_on_true")) is not bool:
                        raise ValueError(f"modular loop '{node.id}' requires boolean continue_on_true")
                for attr in control_children(node):
                    child = regions.get(node.attributes.get(attr))
                    if child is None or child.kind not in {"basicblock", "empty"}:
                        raise ValueError(f"modular {node.opcode} '{node.id}' requires an owned {attr} region")
                    if child.parent != region.id:
                        raise ValueError(f"modular {node.opcode} '{node.id}' child '{child.id}' has the wrong parent")
                    visit(child)

        visit(procedure)
        groups[name] = tuple(members)
    if owned != set(regions):
        missing = ", ".join(sorted(set(regions) - owned))
        raise ValueError(f"modular scheduling has unsupported or unowned control regions: {missing}")
    return groups


def ensure_modular_effect_dependencies(
    design: UHIRDesign,
    groups: dict[str, tuple[UHIRRegion, ...]] | None = None,
) -> None:
    """Restore conservative effect chains from authoritative source order.

    All memory objects may alias in this profile. Formal names and saved purity
    annotations therefore cannot remove ordering. Region/control completion
    represents its recursively contained effects; calls represent callee effects.
    """
    groups = procedure_regions(design) if groups is None else groups
    task_loop_scopes = set()
    if any(len(members) != 1 and any("async_fork" in node.attributes or "async_join" in node.attributes
                                   for region in members for node in region.nodes)
           for members in groups.values()):
        from uhls.backend.hls.streams import bounded_stream_loop_contracts
        task_loop_scopes = {contract.procedure_id for contract in bounded_stream_loop_contracts(design, groups).values()
                            if contract.kind == "producer"}
    imports = validate_imported_procedures(design)
    regions = {region.id: region for members in groups.values() for region in members}
    effectful: dict[str, bool] = {}
    visiting: set[str] = set()

    def region_has_effects(region_id: str) -> bool:
        if region_id in effectful:
            return effectful[region_id]
        if region_id in visiting:
            raise ValueError(f"modular effects require acyclic calls and ownership at '{region_id}'")
        if region_id not in regions:
            raise ValueError(f"modular effects reference unknown region '{region_id}'")
        visiting.add(region_id)
        # Evaluate every child, rather than short-circuiting past malformed calls.
        effects = [node_has_effects(node) for node in regions[region_id].nodes]
        if region_id in imports:
            contract = imports[region_id]
            effects.append("stream" in contract or contract["effects"]["memory"] != "none" or contract["effects"]["state"] != "invocation")
        visiting.remove(region_id)
        effectful[region_id] = any(effects)
        return effectful[region_id]

    def node_has_effects(node: UHIRNode) -> bool:
        if is_memory_operation(node) or is_stream_operation(node) or "async_join" in node.attributes:
            return True
        if node.opcode == "call":
            callee_effects = region_has_effects(node.attributes.get("child"))
            return node.attributes.get("async_fork") is True or callee_effects
        return any([region_has_effects(node.attributes.get(attr)) for attr in control_children(node)])

    for procedure, members in groups.items():
        for region in members:
            _validate_async_tasks(region, members, allow_loop_scope=region.id in task_loop_scopes)
        if not region_has_effects(procedure):
            continue
        for region in members:
            if region.id in imports:
                continue
            source = next(node for node in region.nodes if node.attributes.get("role") == "source")
            candidates = {node.id: node for node in region.nodes
                          if node.opcode in {"load", "store", "call", "branch", "loop", "pop", "push"}
                          or "async_join" in node.attributes}
            order = source.attributes.get("effect_order")
            if (not isinstance(order, tuple) or any(not isinstance(value, str) for value in order)
                    or len(order) != len(set(order)) or set(order) != set(candidates)):
                raise ValueError(f"modular memory region '{region.id}' requires a complete unique effect_order source trace; resequence the source")
            selected = [node_id for node_id in order if node_has_effects(candidates[node_id])]
            existing = {(edge.source, edge.target) for edge in region.edges if edge.kind != "seq"}
            previous = None
            for successor in selected:
                node = candidates[successor]
                predecessors = [] if previous is None else [previous]
                if "async_join" in node.attributes:
                    predecessors.append(node.attributes["async_join"])
                for predecessor in predecessors:
                    if (predecessor, successor) not in existing:
                        region.edges.append(UHIREdge("control", predecessor, successor, {"effect": True}))
                        existing.add((predecessor, successor))
                # Posting a task does not wait for child admission or completion.
                # The next parent effect still follows the preceding parent
                # effect; only its explicit join advances the chain past a task.
                if node.attributes.get("async_fork") is not True:
                    previous = successor
            joins = [node for node in candidates.values() if "async_join" in node.attributes]
            for join in joins:
                for node in region.nodes:
                    if node.opcode == "ret" and (join.id, node.id) not in existing:
                        region.edges.append(UHIREdge("control", join.id, node.id, {"effect": True}))
                        existing.add((join.id, node.id))


def _validate_async_tasks(region: UHIRRegion, members: tuple[UHIRRegion, ...], *, allow_loop_scope: bool = False) -> None:
    """Validate the authoritative fork/join pairing before restoring edges.

    Fork results are private controller storage. A matching join is their only
    scalar reader; deleting graph edges cannot expose those results early.
    """
    calls = {}
    joins = {}
    handles = set()
    for node in region.nodes:
        if "async_fork" in node.attributes:
            handle = node.attributes.get("task_handle")
            if (node.opcode != "call" or node.attributes["async_fork"] is not True
                    or not isinstance(handle, str) or not handle or handle in handles
                    or node.result_type is None or node.attributes.get("role") is not None
                    or "async_join" in node.attributes):
                raise ValueError(f"modular fork '{node.id}' requires a unique handle and a scalar-return call")
            handles.add(handle)
            calls[node.id] = node
        if "async_join" in node.attributes:
            target = node.attributes["async_join"]
            if not isinstance(target, str) or target in joins:
                raise ValueError(f"modular join '{node.id}' requires one unique fork")
            joins[target] = node
        if "task_handle" in node.attributes and not ({"async_fork", "async_join"} & node.attributes.keys()):
            raise ValueError(f"modular task handle on '{node.id}' requires fork/join metadata")
    if not calls and not joins:
        return
    if not allow_loop_scope and (len(members) != 1 or any(node.opcode in {"branch", "loop"} for node in region.nodes)):
        raise ValueError(f"modular fork/join in '{region.id}' requires one straight-line procedure")
    if set(calls) != set(joins):
        raise ValueError(f"modular fork/join in '{region.id}' requires exactly one join per fork")
    source = next(node for node in region.nodes if node.attributes.get("role") == "source")
    order = source.attributes.get("effect_order")
    if not isinstance(order, tuple):
        raise ValueError(f"modular fork/join in '{region.id}' requires an effect_order source trace")
    for call_id, call in calls.items():
        join = joins[call_id]
        if (join.opcode != "mov" or join.operands != (call_id,) or join.attributes.get("role") is not None
                or join.result_type != call.result_type
                or join.attributes.get("task_handle") != call.attributes["task_handle"]
                or call_id not in order or join.id not in order or order.index(call_id) >= order.index(join.id)):
            raise ValueError(f"modular join '{join.id}' requires a matching earlier scalar fork")
        if any(mapping.node_id == call_id for member in members for mapping in member.mappings):
            raise ValueError(f"modular fork '{call_id}' result must be exposed only by its join")
        for node in (node for member in members for node in member.nodes):
            operands = node.operands[1:] if node.opcode == "call" else node.operands
            if node.id != join.id and call_id in operands:
                raise ValueError(f"modular fork '{call_id}' result must be consumed only by its join")


def ensure_modular_value_dependencies(
    design: UHIRDesign,
    groups: dict[str, tuple[UHIRRegion, ...]] | None = None,
) -> None:
    """Validate value ownership and restore semantic region-entry dependencies.

    A region's source metadata is descriptive, not proof of operand availability.
    Reconstruct live-ins from actual uses: an ancestor value must be ready before
    the first branch on the path into its consumer's region starts. Child values
    may leave their region only through a phi selecting that immediate arm.

    Install missing local data edges so scheduling, controller rebuilding and
    timing inference consume the same dependencies, including saved artifacts.
    This operation is deterministic and idempotent; ordinary local dependency
    cycle validation still applies after reconstruction.
    """
    groups = procedure_regions(design) if groups is None else groups
    ensure_modular_effect_dependencies(design, groups)
    constants = {constant.name for constant in design.constants}
    if len(constants) != len(design.constants):
        raise ValueError("modular values require unique constant names")
    all_node_ids = [node.id for members in groups.values() for region in members for node in region.nodes]
    if len(set(all_node_ids)) != len(all_node_ids):
        raise ValueError("modular values require globally unique node identifiers")
    additions: dict[str, set[tuple[str, str]]] = {}
    region_by_id = {region.id: region for members in groups.values() for region in members}
    for members in groups.values():
        procedure = members[0]
        source = next(node for node in procedure.nodes if node.attributes.get("role") == "source")
        parameters = set(source.attributes.get("params", ()))
        if parameters & constants:
            raise ValueError(f"modular procedure '{procedure.id}' has a parameter/constant name collision")
        if set(local_arrays(source)) & constants:
            raise ValueError(f"modular procedure '{procedure.id}' has a local array/constant name collision")
        inputs = parameters | constants | set(endpoint_types(source)) | set(memory_types(source))
        nodes = {node.id: (region, node) for region in members for node in region.nodes}
        producers: dict[str, tuple[UHIRRegion, UHIRNode]] = {
            node_id: pair for node_id, pair in nodes.items() if pair[1].result_type is not None
        }
        if inputs & producers.keys():
            raise ValueError(f"modular procedure '{procedure.id}' has an input/producer name collision")
        for region in members:
            for mapping in region.mappings:
                pair = nodes.get(mapping.node_id)
                if pair is None or pair[0].id != region.id:
                    raise ValueError(f"modular value mapping '{mapping.source_id}' has a nonlocal or missing producer")
                if pair[1].result_type is None:
                    # Void calls retain non-value source provenance such as call:f.
                    continue
                previous = producers.get(mapping.source_id)
                if (mapping.source_id in inputs
                        or (mapping.source_id in nodes and mapping.source_id != mapping.node_id)
                        or (previous is not None and previous[1].id != mapping.node_id)):
                    raise ValueError(f"modular procedure '{procedure.id}' has ambiguous value mapping '{mapping.source_id}'")
                producers[mapping.source_id] = pair

        owner: dict[str, tuple[UHIRRegion, UHIRNode]] = {}
        for region in members:
            for node in region.nodes:
                if control_children(node):
                    for attr in control_children(node):
                        owner[node.attributes[attr]] = (region, node)

        loops = {node.id: (region, node) for region in members for node in region.nodes if node.opcode == "loop"}

        def ancestor_entry(ancestor_id: str, descendant_id: str):
            """Return the branch in ancestor_id whose activation admits the use."""
            current = descendant_id
            while current in owner:
                parent, branch = owner[current]
                if parent.id == ancestor_id:
                    return branch
                current = parent.id
            return None

        def within(root: str, descendant: str) -> bool:
            return root == descendant or ancestor_entry(root, descendant) is not None

        def check_use(region: UHIRRegion, node: UHIRNode, operand: str, *, selected_arm: str | None = None,
                      allowed_regions: tuple[str, ...] = ()):
            pair = producers.get(operand)
            if pair is None:
                if operand in inputs or _looks_like_literal_operand(operand):
                    return
                raise ValueError(f"modular value '{operand}' used by '{region.id}/{node.id}' has no scalar producer")
            producer_region, producer = pair
            if producer_region.id == region.id:
                return  # The local scheduler reconstructs this operand edge.
            entry = ancestor_entry(producer_region.id, region.id)
            if entry is not None:
                additions.setdefault(producer_region.id, set()).add((producer.id, entry.id))
                return
            if producer_region.id in allowed_regions:
                return
            # A loop body runs only after its complete header, so header values
            # dominate all body uses despite the regions having a common parent.
            for _, loop in loops.values():
                if (producer_region.id == loop.attributes["header_child"]
                        and within(loop.attributes["body_child"], region.id)):
                    return
            if selected_arm == producer_region.id:
                return  # Selected-arm completion makes its held result available.
            if selected_arm is not None:
                raise ValueError(
                    f"modular phi '{node.id}' input '{operand}' is unavailable from its selected arm; "
                    "merge nested control values in their owning region"
                )
            raise ValueError(
                f"modular value '{operand}' crosses control scopes at '{region.id}/{node.id}' without a selected phi"
            )

        for region in members:
            for node in region.nodes:
                if is_loop_carry(node):
                    pair = loops.get(node.attributes["loop_owner"])
                    if pair is None or pair[1].attributes["header_child"] != region.id:
                        raise ValueError(f"modular loop phi '{node.id}' requires its owning loop header")
                    parent, loop = pair
                    initial, backedge = node.attributes.get("initial_operand"), node.attributes.get("backedge_operand")
                    incoming = node.attributes.get("incoming")
                    if (not isinstance(initial, str) or not isinstance(backedge, str)
                            or node.operands != (initial, backedge) or not isinstance(incoming, tuple)
                            or len(incoming) != 2 or len(set(incoming)) != 2 or "merge_branch" in node.attributes):
                        raise ValueError(f"modular loop phi '{node.id}' requires matching initial/backedge operands")
                    check_use(parent, loop, initial)
                    initial_producer = producers.get(initial)
                    if initial_producer is not None and initial_producer[0].id == parent.id:
                        additions.setdefault(parent.id, set()).add((initial_producer[1].id, loop.id))
                    check_use(region_by_id[loop.attributes["body_child"]], node, backedge,
                              allowed_regions=(region.id,))
                elif node.opcode == "loop":
                    check_use(region_by_id[node.attributes["header_child"]], node, node.attributes["condition"])
                elif "loop_result" in node.attributes:
                    pair = loops.get(node.attributes["loop_result"])
                    if pair is None or pair[0].id != region.id or node.opcode != "mov" or len(node.operands) != 1:
                        raise ValueError(f"modular loop result '{node.id}' requires one owning loop and header value")
                    producer = producers.get(node.operands[0])
                    if producer is None or producer[0].id != pair[1].attributes["header_child"]:
                        raise ValueError(f"modular loop result '{node.id}' must export its header's exit value")
                    additions.setdefault(region.id, set()).add((pair[1].id, node.id))
                elif node.opcode == "phi":
                    pair = nodes.get(node.attributes.get("merge_branch"))
                    if pair is None or pair[0].id != region.id or pair[1].opcode != "branch":
                        raise ValueError(f"modular phi '{node.id}' requires an owning merge_branch")
                    branch = pair[1]
                    for arm in ("true", "false"):
                        operand = node.attributes.get(f"{arm}_operand")
                        if not isinstance(operand, str):
                            raise ValueError(f"modular phi '{node.id}' requires a {arm}_operand")
                        check_use(region, node, operand, selected_arm=branch.attributes[f"{arm}_child"])
                else:
                    operands = node.operands[1:] if node.opcode == "call" else node.operands
                    for operand in operands:
                        check_use(region, node, operand)

    for region_id, dependencies in sorted(additions.items()):
        region = region_by_id[region_id]
        existing = {(edge.source, edge.target) for edge in region.edges if edge.kind != "seq"}
        region.edges.extend(UHIREdge("data", producer, branch)
                            for producer, branch in sorted(dependencies - existing))
