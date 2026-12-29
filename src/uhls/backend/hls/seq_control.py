"""Recursive, single-exit scalar control regions for seq-stage lowering.

Each arm owns its entire CFG interval up to the nearest common postdominator.
Shared joins from the frontend can have more than two phi inputs; those merges
are factored along the retained branch tree, without executing an inactive arm.
Pretest loops own separate header/body activations and explicit carried state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any

from uhls.middleend.passes.analyze import detect_loops
from uhls.middleend.passes.opt.copy_prop import _rewrite_instruction_operands, _rewrite_terminator_operands
from uhls.middleend.uir import BranchOp, CondBranchOp, Function, PhiOp, ReturnOp, UnaryOp, type_name


@dataclass(frozen=True)
class _Loop:
    header: str
    latch: str
    preheader: str
    body: frozenset[str]
    body_entry: str
    exit: str
    continue_on_true: bool


def _structured_cfg(function: Function):
    """Validate pretest natural loops before collapsing them for local analysis."""
    blocks = function.block_map()
    if len(blocks) != len(function.blocks) or function.entry not in blocks:
        raise ValueError(f"structured control in '{function.name}' requires unique blocks and a valid entry")
    successors: dict[str, tuple[str, ...]] = {}
    pending = [function.entry]
    while pending:
        label = pending.pop()
        if label in successors:
            continue
        if label not in blocks:
            raise ValueError(f"structured control in '{function.name}' references missing block '{label}'")
        terminator = blocks[label].terminator
        if isinstance(terminator, BranchOp):
            targets = (terminator.target,)
        elif isinstance(terminator, CondBranchOp):
            targets = tuple(dict.fromkeys((terminator.true_target, terminator.false_target)))
        elif isinstance(terminator, ReturnOp):
            targets = ()
        else:
            raise ValueError(f"structured control in '{function.name}/{label}' requires an explicit branch or return")
        successors[label] = targets
        pending.extend(targets)
    if sum(not targets for targets in successors.values()) != 1:
        raise ValueError(f"structured control in '{function.name}' requires one final return; early returns are unsupported")
    predecessors = {label: set() for label in successors}
    for label, targets in successors.items():
        for target in targets:
            predecessors[target].add(label)
    loops: dict[str, _Loop] = {}
    for info in detect_loops(function):
        if info.header not in successors:
            continue
        header = blocks[info.header]
        preheaders = predecessors[info.header] - info.body
        if len(info.latches) != 1 or len(preheaders) != 1 or len(info.exits) != 1:
            raise ValueError(f"retained loop '{function.name}/{info.header}' requires one entry, latch and exit; early exits are unsupported")
        latch = info.latches[0]
        if not isinstance(header.terminator, CondBranchOp) or not isinstance(blocks[latch].terminator, BranchOp) or blocks[latch].terminator.target != info.header:
            raise ValueError(f"retained loop '{function.name}/{info.header}' requires a pretest header and unconditional latch")
        inside = [target for target in successors[info.header] if target in info.body]
        outside = [target for target in successors[info.header] if target not in info.body]
        if len(inside) != 1 or len(outside) != 1 or set(outside) != set(info.exits):
            raise ValueError(f"retained loop '{function.name}/{info.header}' requires one pretest body and exit edge")
        for label in info.body - {info.header}:
            if (predecessors[label] - info.body) or any(target not in info.body for target in successors[label]):
                raise ValueError(f"retained loop '{function.name}/{info.header}' has an early exit or additional entry")
        loops[info.header] = _Loop(info.header, latch, next(iter(preheaders)), info.body,
                                   inside[0], outside[0], header.terminator.true_target == inside[0])
    for left in loops.values():
        for right in loops.values():
            if left.body & right.body and not (left.body <= right.body or right.body <= left.body):
                raise ValueError(f"structured control in '{function.name}' has overlapping or irreducible loops")
    # Each scope must become acyclic after its nested loops become local events.
    root_scope = _scope_cfg(function, blocks, successors, loops, set(successors), function.entry, None)
    body_scopes = {
        loop.header: _scope_cfg(function, blocks, successors, loops, set(loop.body) - {loop.header}, loop.body_entry, loop.header)
        for loop in loops.values()
    }
    return blocks, successors, loops, root_scope, body_scopes


def _scope_cfg(function, blocks, successors, loops, allowed, start, stop):
    hidden = set().union(*(set(loop.body) - {loop.header} for loop in loops.values() if set(loop.body) <= allowed))
    order, local, visiting = [], {}, set()

    def visit(label):
        if label in visiting:
            raise ValueError(f"structured control in '{function.name}' does not support irreducible control cycles")
        if label in local:
            return
        if label == stop:
            targets = ()
        elif label not in allowed or label in hidden:
            raise ValueError(f"structured control in '{function.name}' enters a nested region at '{label}'")
        elif label in loops:
            targets = (loops[label].exit,)
        else:
            targets = successors[label]
        visiting.add(label)
        for target in targets:
            visit(target)
        visiting.remove(label)
        local[label] = targets
        order.append(label)

    visit(start)
    postdominators = {}
    for label in order:
        targets = local[label]
        common = set.intersection(*(postdominators[target] for target in targets)) if targets else set()
        postdominators[label] = {label, *common}
    joins = {}
    for label in local:
        if label != stop and label not in loops and isinstance(blocks[label].terminator, CondBranchOp):
            candidates = postdominators[label] - {label}
            if not candidates:
                raise ValueError(f"structured branch '{function.name}/{label}' has no common join")
            joins[label] = max(candidates, key=lambda candidate: (len(postdominators[candidate]), candidate))
    return postdominators, joins


def is_structured_control(function: Function) -> bool:
    """Whether scalar control can be retained without changing its CFG meaning."""
    try:
        _structured_cfg(function)
    except ValueError:
        return False
    return True


@dataclass
class _Region:
    unit: Any
    source: Any
    sink: Any
    cursor: str
    definitions: dict[str, str] = field(default_factory=dict)
    memory: dict[str, str] = field(default_factory=dict)
    exits: set[str] = field(default_factory=set)
    tail_branch: Any = None


@dataclass
class _Branch:
    node: Any
    true: _Region
    false: _Region


def lower_structured_control_function(lowerer, function: Function):
    """Build recursive branch and pretest-loop regions using existing opcodes."""
    # seq imports this helper; SG classes are available when lowering starts.
    from . import seq

    function = deepcopy(function)
    blocks, successors, loops, root_scope, body_scopes = _structured_cfg(function)
    contexts: list[_Region] = []
    branches: dict[str, _Branch] = {}
    claimed: dict[str, str] = {}
    names = {parameter.name for parameter in function.params}
    names.update(seq._instruction_dest(instruction) for block in function.blocks for instruction in block.instructions
                 if seq._instruction_dest(instruction) is not None)
    exports: dict[str, list[tuple[str, str, object]]] = {header: [] for header in loops}
    replacements: dict[str, dict[str, str]] = {label: {} for label in successors}
    for loop in loops.values():
        outside_uses = set()
        for label in successors.keys() - loop.body:
            block = blocks[label]
            for instruction in block.instructions:
                outside_uses.update(seq._instruction_uses(instruction))
            terminator = block.terminator
            if isinstance(terminator, CondBranchOp):
                outside_uses.add(seq._format_operand_name(terminator.cond))
            elif isinstance(terminator, ReturnOp) and terminator.value is not None:
                outside_uses.add(seq._format_operand_name(terminator.value))
        for instruction in blocks[loop.header].instructions:
            value = seq._instruction_dest(instruction)
            if value is None or value not in outside_uses:
                continue
            stem = f"{value}__loop_result_{seq._sanitize(loop.header)}"
            alias, index = stem, 0
            while alias in names:
                index += 1
                alias = f"{stem}_{index}"
            names.add(alias)
            exports[loop.header].append((value, alias, instruction.type))
            for label in successors.keys() - loop.body:
                replacements[label][value] = alias
    for label, rename in replacements.items():
        block = blocks[label]
        block.instructions = [_rewrite_instruction_operands(instruction, rename) for instruction in block.instructions]
        block.terminator = _rewrite_terminator_operands(block.terminator, rename)
    loop_children: dict[str, tuple[Any, _Region, _Region]] = {}

    def new_region(region_id: str, kind: str, parent: str | None) -> _Region:
        unit = seq.SGUnit(region_id, kind, parent=parent)
        source, sink = lowerer._nop_node("source"), lowerer._nop_node("sink")
        unit.nodes.extend((source, sink))
        context = _Region(unit, source, sink, source.id)
        contexts.append(context)
        return context

    procedure = new_region(seq._function_region_id(function.name), "procedure", None)
    procedure.source.attributes.update(
        symbol=function.name, return_type=type_name(function.return_type) or "void",
        entry=function.name == lowerer.top.name, interface="req_resp",
        params=tuple(parameter.name for parameter in function.params),
        param_types=tuple(seq._parameter_type_name(parameter.type) for parameter in function.params),
    )
    if function.name in lowerer.pure_functions:
        procedure.source.attributes["effects"] = "pure"
    if function.local_arrays:
        procedure.source.attributes["local_arrays"] = tuple(sorted(function.local_arrays))

    def append(context: _Region, instruction):
        context.cursor, _ = lowerer._append_instructions(
            context.unit, [instruction], cursor=context.cursor,
            node_defs=context.definitions, last_memory=context.memory,
        )
        return context.unit.nodes[-1]

    def synthetic_name(base: str, branch) -> str:
        stem = f"{base}__merge_{seq._sanitize(branch.attributes['header_label'])}"
        name, index = stem, 0
        while name in names:
            index += 1
            name = f"{stem}_{index}"
        names.add(name)
        return name

    def arm_value(context: _Region, incoming: dict[str, str], template: PhiOp) -> str:
        missing = context.exits - incoming.keys()
        if missing:
            raise ValueError(f"phi '{function.name}/{template.dest}' is missing predecessors {sorted(missing)}")
        values = {incoming[label] for label in context.exits}
        if len(values) == 1:
            return next(iter(values))
        if context.tail_branch is None:
            raise ValueError(f"phi '{function.name}/{template.dest}' requires a structured branch merge")
        branch = context.tail_branch
        name = synthetic_name(template.dest, branch.node)
        materialize_phi(context, branch, template, incoming, name)
        return name

    def materialize_phi(context: _Region, branch: _Branch, template: PhiOp, incoming: dict[str, str], dest: str):
        true_value = arm_value(branch.true, incoming, template)
        false_value = arm_value(branch.false, incoming, template)
        true_label = branch.node.attributes["true_input_label"]
        false_label = branch.node.attributes["false_input_label"]
        node = append(context, PhiOp(dest, template.type, [(true_label, true_value), (false_label, false_value)]))
        node.attributes.update(
            merge_branch=branch.node.id, true_operand=true_value, false_operand=false_value,
        )
        if dest != template.dest:
            node.attributes["source_phi"] = template.dest
        # A merge is enabled by branch completion, even when both alternatives
        # refer to the same ancestor value or a literal.
        context.unit.edges.append(seq.SGEdge("data", branch.node.id, node.id))

    def lower_loop(context: _Region, loop: _Loop) -> None:
        header_id = f"loop_header_{seq._sanitize(function.name)}_{seq._sanitize(loop.header)}"
        body_id = f"loop_body_{seq._sanitize(function.name)}_{seq._sanitize(loop.header)}"
        header = new_region(header_id, "basicblock", context.unit.id)
        body = new_region(body_id, "basicblock", context.unit.id)
        header.source.attributes["control_role"] = "loop_header"
        body.source.attributes["control_role"] = "loop_body"
        block = blocks[loop.header]
        node = seq.SGNode(
            lowerer._new_node_id(), "loop",
            attributes={"header_child": header_id, "body_child": body_id,
                        "header_label": loop.header, "latch_label": loop.latch,
                        "exit_label": loop.exit,
                        "condition": seq._format_operand_name(block.terminator.cond),
                        "continue_on_true": loop.continue_on_true},
            children=(header_id, body_id),
        )
        context.unit.nodes.append(node)
        cursor_node = next(candidate for candidate in context.unit.nodes if candidate.id == context.cursor)
        if cursor_node.attributes.get("async_fork") is True:
            # A posted invocation does not make the following parent loop
            # await child completion. Preserve its preceding local work;
            # fork completion remains an explicit dependency of the join.
            predecessors = {edge.source for edge in context.unit.edges
                            if edge.target == cursor_node.id and edge.kind in {"data", "control", "mem"}
                            and any(candidate.id == edge.source for candidate in context.unit.nodes)}
            for predecessor in sorted(predecessors or {context.source.id}):
                context.unit.edges.append(seq.SGEdge("data", predecessor, node.id))
        else:
            context.unit.edges.append(seq.SGEdge("data", context.cursor, node.id))
        for child in (header, body):
            context.unit.region_refs.append(child.unit.id)
            context.unit.edges.extend((seq._hier_edge(node.id, child.unit.id),
                                       seq._hier_edge(child.unit.id, node.id)))
        if loop.header in claimed:
            raise ValueError(f"structured control in '{function.name}' has overlapping loop header '{loop.header}'")
        claimed[loop.header] = header_id
        ordinary = []
        for instruction in block.instructions:
            if not isinstance(instruction, PhiOp):
                ordinary.append(instruction)
                continue
            if ordinary:
                raise ValueError(f"phi '{function.name}/{instruction.dest}' must precede ordinary instructions")
            incoming = {item.pred: seq._format_operand_name(item.value) for item in instruction.incoming}
            if len(incoming) != len(instruction.incoming) or set(incoming) != {loop.preheader, loop.latch}:
                raise ValueError(f"loop phi '{function.name}/{instruction.dest}' requires one initial and one latch input")
            initial, backedge = incoming[loop.preheader], incoming[loop.latch]
            normalized = PhiOp(instruction.dest, instruction.type,
                               [(loop.preheader, initial), (loop.latch, backedge)])
            carry = lowerer._instruction_node(normalized)
            carry.attributes.update(loop_owner=node.id, initial_operand=initial, backedge_operand=backedge)
            header.unit.nodes.append(carry)
            header.unit.mappings.extend(seq._instruction_maps(carry.id, normalized))
            header.definitions[instruction.dest] = carry.id
            # Recurrences are state transfers at loop entry/iteration commit,
            # not combinational dependencies from this iteration to the next.
        if ordinary:
            header.cursor, _ = lowerer._append_instructions(
                header.unit, ordinary, cursor=header.cursor,
                node_defs=header.definitions, last_memory=header.memory,
            )
        lower_region(body, loop.body_entry, loop.header, body_scopes[loop.header])
        loop_children[node.id] = (node, header, body)
        context.cursor = node.id
        for original, alias, value_type in exports[loop.header]:
            exported = append(context, UnaryOp("mov", alias, value_type, original))
            exported.attributes["loop_result"] = node.id
            context.unit.edges.append(seq.SGEdge("data", node.id, exported.id))

    def lower_region(context: _Region, start: str, stop: str | None, scope,
                     empty_predecessor: str | None = None):
        postdominators, joins = scope
        if start == stop:
            context.exits.add(empty_predecessor)
            return
        current = start
        pending_merge: _Branch | None = None
        while current != stop:
            if current in loops:
                loop = loops[current]
                lower_loop(context, loop)
                if loop.exit == stop:
                    context.exits.add(loop.header)
                current = loop.exit
                pending_merge = None
                continue
            if current in claimed:
                raise ValueError(f"structured control in '{function.name}' has overlapping or irreducible region at '{current}'")
            claimed[current] = context.unit.id
            block = blocks[current]
            ordinary = []
            for instruction in block.instructions:
                if not isinstance(instruction, PhiOp):
                    ordinary.append(instruction)
                    continue
                if ordinary:
                    raise ValueError(f"phi '{function.name}/{instruction.dest}' must precede ordinary instructions")
                incoming = {item.pred: seq._format_operand_name(item.value) for item in instruction.incoming}
                if len(incoming) != len(instruction.incoming):
                    raise ValueError(f"phi '{function.name}/{instruction.dest}' has duplicate predecessor labels")
                if pending_merge is None:
                    if len(incoming) != 1:
                        raise ValueError(f"phi '{function.name}/{instruction.dest}' has no owning structured branch")
                    append(context, UnaryOp("mov", instruction.dest, instruction.type, next(iter(incoming.values()))))
                else:
                    expected = pending_merge.true.exits | pending_merge.false.exits
                    if set(incoming) != expected:
                        raise ValueError(f"phi '{function.name}/{instruction.dest}' does not match its branch predecessors")
                    materialize_phi(context, pending_merge, instruction, incoming, instruction.dest)
            if ordinary:
                context.cursor, _ = lowerer._append_instructions(
                    context.unit, ordinary, cursor=context.cursor,
                    node_defs=context.definitions, last_memory=context.memory,
                )
            terminator = block.terminator
            if isinstance(terminator, ReturnOp):
                if stop is not None:
                    raise ValueError(f"structured control in '{function.name}' does not support early returns")
                context.cursor = lowerer._append_return_node(context.unit, terminator, context.cursor, context.definitions)
                return
            if isinstance(terminator, BranchOp):
                if terminator.target == stop:
                    context.exits.add(current)
                current = terminator.target
                pending_merge = None
                continue

            join = joins[current]
            if stop is not None and stop not in postdominators[join]:
                raise ValueError(f"branch '{function.name}/{current}' escapes its owning region")
            children = []
            for arm, target in (("true", terminator.true_target), ("false", terminator.false_target)):
                empty = target == join
                region_id = (seq._branch_empty_region_id(function.name, current, arm) if empty
                             else seq._block_region_id(function.name, target))
                child = new_region(region_id, "empty" if empty else "basicblock", context.unit.id)
                lower_region(child, target, join, scope, current)
                children.append(child)
                context.unit.region_refs.append(region_id)
            true, false = children
            # Multiple actual CFG predecessors are summarized by the arm entry
            # label. Factored phis use these same labels, preserving a canonical
            # two-input merge even when nested branches share one CFG join.
            true_label = next(iter(true.exits)) if len(true.exits) == 1 else terminator.true_target
            false_label = next(iter(false.exits)) if len(false.exits) == 1 else terminator.false_target
            if true_label == false_label:
                true_label, false_label = f"{current}:true", f"{current}:false"
            node = seq.SGNode(
                lowerer._new_node_id(), "branch", (seq._format_operand_name(terminator.cond),),
                attributes={"control_kind": "branch", "header_label": current, "join_label": join,
                            "true_label": terminator.true_target, "false_label": terminator.false_target,
                            "true_input_label": true_label, "false_input_label": false_label},
                children=(true.unit.id, false.unit.id),
            )
            context.unit.nodes.append(node)
            context.unit.edges.append(seq.SGEdge("data", context.cursor, node.id))
            for selected, child in ((True, true), (False, false)):
                context.unit.edges.extend((seq._hier_edge(node.id, child.unit.id, {"when": selected}),
                                           seq._hier_edge(child.unit.id, node.id, {"when": selected})))
                # Exported SSA names are available in this region only after
                # the selected child has completed, never via its local clock.
                context.definitions.update((name, node.id) for name in child.definitions)
            pending_merge = _Branch(node, true, false)
            branches[node.id] = pending_merge
            context.cursor = node.id
            if join == stop:
                context.exits.update(true.exits | false.exits)
                context.tail_branch = pending_merge
            current = join

    lower_region(procedure, function.entry, None, root_scope)
    if set(claimed) != set(successors):
        raise ValueError(f"structured control in '{function.name}' did not preserve every reachable block")

    by_id = {context.unit.id: context for context in contexts}
    local_definitions = {
        context.unit.id: {mapping.source_id for mapping in context.unit.mappings}
        for context in contexts
    }
    local_uses: dict[str, set[str]] = {}
    for context in contexts:
        used = set()
        for node in context.unit.nodes:
            operands = node.operands[1:] if node.opcode == "call" else node.operands
            used.update(value for value in operands if seq._looks_like_symbol_operand(value)
                        and value not in {"true", "false"})
        local_uses[context.unit.id] = used

    def descendants(region_id: str) -> set[str]:
        owned = {region_id}
        for child in contexts:
            if child.unit.parent == region_id:
                owned.update(descendants(child.unit.id))
        return owned

    for context in contexts:
        owned = descendants(context.unit.id)
        defined = set().union(*(local_definitions[region_id] for region_id in owned))
        used = set().union(*(local_uses[region_id] for region_id in owned))
        outside = set().union(*(values for region_id, values in local_uses.items() if region_id not in owned))
        context.source.attributes.update(live_ins=tuple(sorted(used - defined)), live_outs=tuple(sorted(defined & outside)))

    for context in contexts:
        for node in context.unit.nodes:
            if node.opcode not in {"branch", "loop"}:
                continue
            if node.opcode == "branch":
                branch = branches[node.id]
                live_ins = set(branch.true.source.attributes["live_ins"]) | set(branch.false.source.attributes["live_ins"])
                live_ins.update(node.operands)
            else:
                _, header, body = loop_children[node.id]
                owned = descendants(header.unit.id) | descendants(body.unit.id)
                defined = set().union(*(local_definitions[region_id] for region_id in owned))
                used = set().union(*(local_uses[region_id] for region_id in owned))
                live_ins = used - defined
            for value in sorted(live_ins):
                if not seq._looks_like_symbol_operand(value) or value in {"true", "false"}:
                    continue
                producer = context.definitions.get(value, context.source.id)
                if producer == node.id:
                    raise ValueError(f"{node.opcode} '{function.name}/{node.attributes['header_label']}' uses a value from its own inactive region")
                context.unit.edges.append(seq.SGEdge("data", producer, node.id))
        lowerer._connect_produced_nodes_to_sink(context.unit, [node.id for node in context.unit.nodes if node.opcode != "nop"])
        if len(context.unit.nodes) == 2:
            context.unit.edges.append(seq.SGEdge("data", context.source.id, context.sink.id))

    value_types = {parameter.name: seq._parameter_type_name(parameter.type) for parameter in function.params}
    for context in contexts:
        nodes = {node.id: node for node in context.unit.nodes}
        for mapping in context.unit.mappings:
            node = nodes[mapping.node_id]
            if node.result_type is not None:
                value_types[mapping.source_id] = node.result_type
    procedure.source.attributes["value_types"] = tuple(f"{name}:{value_types[name]}" for name in sorted(value_types))
    return [context.unit for context in contexts]
