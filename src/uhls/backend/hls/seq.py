"""Sequencing-graph construction for HLS lowering."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field
import json

from uhls.backend.hls.uhir.model import (
    AttributeValue,
    UHIREdge,
    UHIRDesign,
    UHIRNode,
    UHIRPort,
    UHIRRegion,
    UHIRRegionRef,
    UHIRSourceMap,
)
from uhls.middleend.uir import (
    ArrayType,
    BinaryOp,
    BranchOp,
    CallOp,
    ForkOp,
    JoinOp,
    CompareOp,
    CondBranchOp,
    ConstOp,
    Function,
    LoadOp,
    Module,
    ParamOp,
    Parameter,
    PhiOp,
    PrintOp,
    PopOp,
    PushOp,
    ReturnOp,
    StoreOp,
    StreamType,
    UnaryOp,
    type_name,
    normalize_type,
    verify_module,
)
from uhls.middleend.uir.streams import resolve_stream_endpoint
from uhls.utils.graph import breadth_first_walk
from .streams import is_stream_operation, stream_type
from .memory import local_arrays
from .seq_loops import LoopSummary, detect_top_level_loops, loop_defined_names, lower_loop_body_unit, lower_loop_empty_unit
from .seq_control import is_structured_control, lower_structured_control_function


@dataclass(slots=True)
class SGNode:
    """One node inside a sequencing graph unit."""

    id: str
    opcode: str
    operands: tuple[str, ...] = ()
    result_type: str | None = None
    attributes: dict[str, AttributeValue] = field(default_factory=dict)
    children: tuple[str, ...] = ()


@dataclass(slots=True)
class SGEdge:
    """One edge inside a sequencing graph unit."""

    kind: str
    source: str
    target: str
    attributes: dict[str, AttributeValue] = field(default_factory=dict)


@dataclass(slots=True)
class SGUnit:
    """One sequencing graph unit."""

    id: str
    kind: str
    parent: str | None = None
    region_refs: list[str] = field(default_factory=list)
    nodes: list[SGNode] = field(default_factory=list)
    edges: list[SGEdge] = field(default_factory=list)
    mappings: list[UHIRSourceMap] = field(default_factory=list)


@dataclass(slots=True)
class SGDesign:
    """One hierarchical sequencing graph."""

    name: str
    inputs: list[UHIRPort] = field(default_factory=list)
    outputs: list[UHIRPort] = field(default_factory=list)
    units: list[SGUnit] = field(default_factory=list)

    def get_unit(self, unit_id: str) -> SGUnit | None:
        """Return one SGU by id."""
        for unit in self.units:
            if unit.id == unit_id:
                return unit
        return None


def build_sequencing_graph(
    module: Module,
    top: str | None = None,
    *,
    call_bindings: dict[str, str] | None = None,
    component_library: dict | None = None,
) -> SGDesign:
    """Lower one canonical µIR module to an internal sequencing graph."""
    root = _select_top_function(module, top)
    imports = _resolve_callable_imports(module, root, call_bindings or {}, component_library or {})
    signatures = {
        symbol: Function(symbol, params=[Parameter(p["name"], normalize_type(p["type"]))
                                        for p in contract["signature"]["params"]],
                         return_type=contract["signature"]["return_type"])
        for symbol, (_, contract) in imports.items()
        if any(stream_type(p["type"]) for p in contract["signature"]["params"])
    }
    if signatures:
        source = Module(functions=_reachable_functions(module, root, stop_at=frozenset(imports)))
        verify_module(source, require_ssa=True, external_signatures=signatures)
    module = _resolve_local_stream_operands(module, signatures, skip=frozenset(imports))
    root = _select_top_function(module, top)
    reachable = _reachable_functions(module, root, stop_at=frozenset(imports))
    external_callees = [name for name in _reachable_external_callees(module, reachable) if name not in imports]
    lowerer = _SeqLowerer(module=module, reachable=reachable, external_callees=external_callees, top=root,
                         imported_callables=imports)
    return lowerer.lower()


def _resolve_local_stream_operands(module: Module, imported_signatures=None, *, skip=frozenset()) -> Module:
    """Keep directional identities in µhIR without mutating contextual µIR."""
    if not any(function.local_streams for function in module.functions):
        return module
    result = deepcopy(module)
    for function in result.functions:
        if not function.local_streams or function.name in skip:
            continue
        for block in function.blocks:
            for instruction in block.instructions:
                if isinstance(instruction, (PopOp, PushOp)):
                    direction = "in" if isinstance(instruction, PopOp) else "out"
                    endpoint = resolve_stream_endpoint(function, instruction.endpoint, direction)
                    if endpoint is not None:
                        instruction.endpoint = endpoint[0]
                elif isinstance(instruction, (CallOp, ForkOp)):
                    callee = (imported_signatures or {}).get(instruction.callee) or result.get_function(instruction.callee)
                    for index, actual in enumerate(instruction.operands):
                        name = actual if isinstance(actual, str) else getattr(actual, "name", None)
                        formal_type = (normalize_type(callee.params[index].type)
                                       if callee is not None and index < len(callee.params) else None)
                        if isinstance(formal_type, StreamType):
                            endpoint = resolve_stream_endpoint(function, name, formal_type.direction)
                            if endpoint is not None:
                                instruction.operands[index] = endpoint[0]
                        elif name in function.local_streams:
                            raise ValueError(f"local stream '{name}' requires a known stream parameter")
    return result


def lower_module_to_seq(
    module: Module,
    top: str | None = None,
    *,
    call_bindings: dict[str, str] | None = None,
    component_library: dict | None = None,
) -> UHIRDesign:
    """Lower one canonical µIR module to hierarchical `seq` µhIR."""
    design = _sequencing_graph_to_uhir(build_sequencing_graph(
        module, top, call_bindings=call_bindings, component_library=component_library,
    ))
    from .callable_imports import validate_imported_procedures

    validate_imported_procedures(design)
    if any("async_fork" in node.attributes or "async_join" in node.attributes
           for region in design.regions for node in region.nodes):
        from .sched.regions import ensure_modular_effect_dependencies
        ensure_modular_effect_dependencies(design)
    return design


def _sequencing_graph_to_uhir(graph: SGDesign) -> UHIRDesign:
    design = UHIRDesign(name=graph.name, stage="seq")
    design.inputs = list(graph.inputs)
    design.outputs = list(graph.outputs)
    design.regions = [_sg_unit_to_uhir(unit) for unit in graph.units]
    return design


def _sg_unit_to_uhir(unit: SGUnit) -> UHIRRegion:
    region = UHIRRegion(id=unit.id, kind=unit.kind, parent=unit.parent)
    seen_refs: set[str] = set(unit.region_refs)
    for node in unit.nodes:
        seen_refs.update(node.children)
        region.nodes.append(_sg_node_to_uhir(node))
    for edge in unit.edges:
        if _looks_like_region_ref(edge.source):
            seen_refs.add(edge.source)
        if _looks_like_region_ref(edge.target):
            seen_refs.add(edge.target)
        region.edges.append(UHIREdge(edge.kind, edge.source, edge.target, dict(edge.attributes)))
    region.region_refs.extend(UHIRRegionRef(target) for target in sorted(seen_refs))
    region.mappings = list(unit.mappings)
    return region


def _sg_node_to_uhir(node: SGNode) -> UHIRNode:
    attributes = dict(node.attributes)
    if node.opcode in {"call", "loop"} and node.children:
        attributes["child"] = node.children[0]
    if node.opcode == "branch":
        if len(node.children) >= 1:
            attributes["true_child"] = node.children[0]
        if len(node.children) >= 2:
            attributes["false_child"] = node.children[1]
    return UHIRNode(node.id, node.opcode, node.operands, node.result_type, attributes)


def _looks_like_region_ref(name: str) -> bool:
    return name.startswith(("proc_", "bb_", "loop_"))


def _memref_type_name(array_type: ArrayType) -> str:
    if array_type.extent is None:
        return f"memref<{array_type.element_type}>"
    return f"memref<{array_type.element_type}, {array_type.extent}>"


def _parameter_type_name(parameter_type: object) -> str:
    if isinstance(parameter_type, ArrayType):
        return _memref_type_name(parameter_type)
    return type_name(parameter_type) or "i32"


def _local_arrays_metadata(function: Function) -> str:
    declarations = {}
    for name, spec in function.local_arrays.items():
        if not isinstance(spec, dict) or set(spec) != {"element_type", "size"}:
            raise ValueError(f"local array '{name}' requires exactly element_type and size; initialize it with source stores")
        declarations[name] = {"element_type": type_name(spec["element_type"]), "size": spec["size"]}
    raw = json.dumps(declarations, sort_keys=True, separators=(",", ":"))
    local_arrays({"local_arrays": raw, "params": tuple(parameter.name for parameter in function.params)})
    return raw


def _node_id_by_role(unit: SGUnit, role: str) -> str | None:
    for node in unit.nodes:
        if node.opcode == "nop" and node.attributes.get("role") == role:
            return node.id
    return None


def _select_top_function(module: Module, requested: str | None) -> Function:
    if requested is not None:
        function = module.get_function(requested)
        if function is None:
            raise ValueError(f"unknown top function '{requested}'")
        return function
    if len(module.functions) == 1:
        return module.functions[0]
    main_function = module.get_function("main")
    if main_function is not None:
        return main_function
    raise ValueError("module contains multiple functions; pass --top")


def _reachable_functions(module: Module, root: Function, *, stop_at: frozenset[str] = frozenset()) -> list[Function]:
    discovered: dict[str, Function] = {}
    worklist = [root]
    while worklist:
        function = worklist.pop()
        if function.name in discovered:
            continue
        discovered[function.name] = function
        for block in function.blocks:
            for instruction in block.instructions:
                if isinstance(instruction, (CallOp, ForkOp)):
                    callee = module.get_function(instruction.callee)
                    if callee is not None and callee.name not in stop_at:
                        worklist.append(callee)
    return [discovered[root.name], *sorted((f for name, f in discovered.items() if name != root.name), key=lambda item: item.name)]


def _resolve_callable_imports(module, root, bindings, components):
    """Resolve explicit implementations before traversing any selected body."""
    if not isinstance(bindings, dict) or any(not isinstance(key, str) or not isinstance(value, str) for key, value in bindings.items()):
        raise ValueError("call_bindings requires a symbol-to-component mapping")
    if root.name in bindings:
        raise ValueError("the selected entry must have a source implementation; bind its callees instead")
    if not bindings:
        return {}
    from .lib.callable import validate_callable_component

    imports, visiting, traversed = {}, set(), set()

    def imported(symbol, component):
        if symbol == root.name:
            raise ValueError("an imported service cannot replace the selected source entry")
        if symbol in visiting:
            raise ValueError(f"imported callable graph does not support recursive services at '{symbol}'")
        if symbol in imports:
            if imports[symbol][0] != component:
                raise ValueError(f"callable '{symbol}' has conflicting component bindings")
            return
        if symbol in bindings and bindings[symbol] != component:
            raise ValueError(f"callable '{symbol}' has conflicting explicit and service component bindings")
        payload = components.get(component)
        if payload is None:
            raise ValueError(f"callable binding '{symbol}' references missing component '{component}'")
        contract = validate_callable_component(component, payload, components=components)
        if contract["symbol"] != symbol:
            raise ValueError(f"callable binding '{symbol}' has a mismatched component symbol")
        function = module.get_function(symbol)
        if function is not None:
            actual = tuple(_parameter_type_name(parameter.type) for parameter in function.params)
            expected = tuple(parameter["type"] for parameter in contract["signature"]["params"])
            if (tuple(value.replace(" ", "") for value in actual) != tuple(value.replace(" ", "") for value in expected)
                    or (type_name(function.return_type) or "void") != contract["signature"]["return_type"]):
                raise ValueError(f"callable binding '{symbol}' has an incompatible source signature")
        visiting.add(symbol)
        imports[symbol] = (component, contract)
        for service in contract["services"]:
            imported(service["symbol"], service["component"])
        visiting.remove(symbol)

    def source(function):
        if function.name in traversed:
            return
        traversed.add(function.name)
        for block in function.blocks:
            for instruction in block.instructions:
                if not isinstance(instruction, (CallOp, ForkOp)):
                    continue
                if instruction.callee in bindings:
                    imported(instruction.callee, bindings[instruction.callee])
                elif instruction.callee in imports:
                    continue
                elif (callee := module.get_function(instruction.callee)) is not None:
                    source(callee)

    for symbol, component in bindings.items():
        imported(symbol, component)
    source(root)
    # A service selected while traversing another package may also be called
    # directly from source; the final reachability walk stops at every import.
    used = set()

    def retain(symbol):
        if symbol in used:
            return
        used.add(symbol)
        for service in imports[symbol][1]["services"]:
            retain(service["symbol"])

    for function in _reachable_functions(module, root, stop_at=frozenset(imports)):
        for block in function.blocks:
            for instruction in block.instructions:
                if isinstance(instruction, (CallOp, ForkOp)) and instruction.callee in imports:
                    retain(instruction.callee)
    return {symbol: imports[symbol] for symbol in sorted(used)}


def _reachable_external_callees(module: Module, reachable: list[Function]) -> list[str]:
    locals_by_name = {function.name for function in module.functions}
    externals: set[str] = set()
    for function in reachable:
        for block in function.blocks:
            for instruction in block.instructions:
                if isinstance(instruction, (CallOp, ForkOp)) and instruction.callee not in locals_by_name:
                    externals.add(instruction.callee)
    return sorted(externals)


def _pure_scalar_functions(module: Module, *, opaque_pure: dict[str, bool] | None = None) -> frozenset[str]:
    """Prove the narrow effect-free call summary used to remove source barriers.

    Unknown/external calls, memory, output, local arrays and unsupported control
    stay conservative. The fixed point deliberately does not bless recursion.
    """
    opaque_pure = opaque_pure or {}
    pure: set[str] = {symbol for symbol, is_pure in opaque_pure.items() if is_pure}
    changed = True
    while changed:
        changed = False
        for function in module.functions:
            if function.name in opaque_pure or function.name in pure or function.local_arrays or function.local_streams or not is_structured_control(function):
                continue
            if any(isinstance(parameter.type, ArrayType) for parameter in function.params):
                continue
            if all(
                (isinstance(instruction, CallOp) and instruction.callee in pure)
                or isinstance(instruction, (BinaryOp, CompareOp, ConstOp, ParamOp, UnaryOp, PhiOp))
                for block in function.blocks for instruction in block.instructions
            ):
                pure.add(function.name)
                changed = True
    return frozenset(pure)


@dataclass
class _BranchSummary:
    header: str
    true_target: str
    false_target: str
    true_region_id: str
    false_region_id: str
    child_blocks: frozenset[str]
    join_target: str | None = None
    empty_region_id: str | None = None


@dataclass
class _SeqLowerer:
    module: Module
    reachable: list[Function]
    external_callees: list[str]
    top: Function
    value_counter: int = 0
    pure_functions: frozenset[str] = field(default_factory=frozenset)
    imported_callables: dict = field(default_factory=dict)

    def lower(self) -> SGDesign:
        self.pure_functions = _pure_scalar_functions(self.module, opaque_pure={
            symbol: contract["effects"]["memory"] == "none" and contract["effects"]["state"] == "invocation"
            and not any(stream_type(p["type"]) for p in contract["signature"]["params"])
            for symbol, (_, contract) in self.imported_callables.items()
        })
        design = SGDesign(name=self.module.name or self.top.name)
        design.inputs.extend(self._top_inputs())
        if type_name(self.top.return_type) is not None:
            design.outputs.append(UHIRPort("output", "result", type_name(self.top.return_type) or "i32"))

        units: list[SGUnit] = []
        for function in self.reachable:
            function_units = self._lower_function(function)
            if function.local_streams:
                procedure = next(unit for unit in function_units if unit.kind == "procedure")
                source = next(node for node in procedure.nodes if node.attributes.get("role") == "source")
                source.attributes["local_streams"] = json.dumps(function.local_streams, sort_keys=True, separators=(",", ":"))
            units.extend(function_units)
        # A saved graph must retain semantic effect order even after its nodes
        # are formatted topologically or its redundant dependency edges vanish.
        # Pure call/control events are recorded too; actual effect summaries are
        # recomputed transitively when the modular profile is validated.
        for unit in units:
            source = next(node for node in unit.nodes if node.attributes.get("role") == "source")
            source.attributes["effect_order"] = tuple(
                node.id for node in unit.nodes if node.opcode in {"load", "store", "call", "branch", "loop", "pop", "push"}
                or "async_join" in node.attributes
            )
        for callee in self.external_callees:
            units.append(self._external_stub_unit(callee))
        for symbol, (component, contract) in sorted(self.imported_callables.items()):
            unit = self._external_stub_unit(symbol)
            source, sink = unit.nodes
            signature = contract["signature"]
            source.attributes.update(
                symbol=symbol, interface="req_resp", entry=False,
                params=tuple(parameter["name"] for parameter in signature["params"]),
                param_types=tuple(parameter["type"] for parameter in signature["params"]),
                return_type=signature["return_type"], effect_order=(),
                import_component=component,
                import_contract=json.dumps(contract, sort_keys=True, separators=(",", ":")),
            )
            unit.edges.append(SGEdge("data", source.id, sink.id))
            unit.region_refs = sorted({_function_region_id(service["symbol"]) for service in contract["services"]})
            units.append(unit)
        for unit in units:
            self._close_dangling_vertices(unit)
            self._prune_redundant_boundary_edges(unit)
            self._prune_transitive_data_edges(unit)
            self._dedupe_edges(unit)
        design.units = units
        self._relabel_nodes_breadth_first(design, _function_region_id(self.top.name))
        return design

    def _top_inputs(self) -> list[UHIRPort]:
        ports: list[UHIRPort] = []
        for parameter in self.top.params:
            parameter_type = parameter.type
            if isinstance(parameter_type, ArrayType):
                ports.append(UHIRPort("input", parameter.name, _memref_type_name(parameter_type)))
            else:
                ports.append(UHIRPort("input", parameter.name, type_name(parameter_type) or "i32"))
        return ports

    def _lower_function(self, function: Function) -> list[SGUnit]:
        from uhls.middleend.uir.tasks import task_scope_blocks
        task_scope_blocks(function)
        if (any(isinstance(block.terminator, CondBranchOp) for block in function.blocks)
                or not is_structured_control(function)):
            return lower_structured_control_function(self, function)
        return self._lower_function_legacy(function)

    def _lower_function_legacy(self, function: Function) -> list[SGUnit]:
        """Preserved construction for historical artifact fixtures, not a fallback."""
        proc_id = _function_region_id(function.name)
        top_level_loops = detect_top_level_loops(function)
        loop_by_header = {loop.header: loop for loop in top_level_loops}
        loop_body_blocks = {label for loop in top_level_loops for label in loop.body if label != loop.header}
        branch_layouts = self._branch_layouts(function, loop_by_header, ignored_blocks=loop_body_blocks)
        branch_child_blocks = {label for layout in branch_layouts.values() for label in layout.child_blocks}
        block_units = [
            self._lower_block(function, label, proc_id)
            for label in sorted(branch_child_blocks - set(loop_body_blocks))
        ]
        block_units.extend(
            self._lower_branch_empty_unit(layout.empty_region_id, proc_id)
            for layout in branch_layouts.values()
            if layout.empty_region_id is not None
        )
        synthetic_loop_units: list[SGUnit] = []
        for loop in top_level_loops:
            synthetic_loop_units.append(
                lower_loop_body_unit(
                    function,
                    loop,
                    parent_id=proc_id,
                    kind="basicblock",
                    make_unit=SGUnit,
                    nop_node=self._nop_node,
                    append_instructions=self._append_instructions,
                    connect_produced_nodes_to_sink=self._connect_produced_nodes_to_sink,
                )
            )
            synthetic_loop_units.append(
                lower_loop_empty_unit(
                    loop,
                    parent_id=proc_id,
                    make_unit=SGUnit,
                    nop_node=self._nop_node,
                    make_edge=SGEdge,
                )
            )

        proc_unit = SGUnit(id=proc_id, kind="procedure")
        source = self._nop_node("source")
        source.attributes.update(
            symbol=function.name,
            return_type=type_name(function.return_type) or "void",
            entry=function.name == self.top.name,
            interface="req_resp",
            params=tuple(parameter.name for parameter in function.params),
            param_types=tuple(_parameter_type_name(parameter.type) for parameter in function.params),
        )
        if function.name in self.pure_functions:
            source.attributes["effects"] = "pure"
        if function.local_arrays:
            source.attributes["local_arrays"] = _local_arrays_metadata(function)
        sink = self._nop_node("sink")
        proc_unit.nodes.extend([source, sink])

        proc_unit.region_refs.extend(
            sorted(
                {_block_region_id(function.name, label) for label in branch_child_blocks}
                | {layout.empty_region_id for layout in branch_layouts.values() if layout.empty_region_id is not None}
            )
        )
        proc_unit.region_refs.extend(sorted(loop.body_region_id for loop in top_level_loops))
        proc_unit.region_refs.extend(sorted(loop.empty_region_id for loop in top_level_loops))
        self._lower_top_level_proc(
            function,
            proc_unit,
            source.id,
            sink.id,
            loop_by_header,
            branch_child_blocks,
            branch_layouts,
        )

        return [proc_unit, *synthetic_loop_units, *block_units]

    def _branch_layouts(
        self,
        function: Function,
        loop_by_header: dict[str, LoopSummary],
        *,
        ignored_blocks: set[str],
    ) -> dict[str, _BranchSummary]:
        layouts: dict[str, _BranchSummary] = {}
        for block in function.blocks:
            terminator = block.terminator
            if not isinstance(terminator, CondBranchOp):
                continue
            if block.label in loop_by_header:
                continue
            if block.label in ignored_blocks:
                continue
            join_target = self._branch_join_target(function, terminator.true_target, terminator.false_target)
            empty_region_id: str | None = None
            true_region_id = _block_region_id(function.name, terminator.true_target)
            false_region_id = _block_region_id(function.name, terminator.false_target)
            child_blocks = {terminator.true_target, terminator.false_target}
            if join_target is None:
                if _target_reaches_target(function, terminator.true_target, terminator.false_target):
                    join_target = terminator.false_target
                elif _target_reaches_target(function, terminator.false_target, terminator.true_target):
                    join_target = terminator.true_target
            if join_target == terminator.true_target:
                empty_region_id = _branch_empty_region_id(function.name, block.label, "true")
                true_region_id = empty_region_id
                child_blocks.discard(terminator.true_target)
            elif join_target == terminator.false_target:
                empty_region_id = _branch_empty_region_id(function.name, block.label, "false")
                false_region_id = empty_region_id
                child_blocks.discard(terminator.false_target)
            layouts[block.label] = _BranchSummary(
                header=block.label,
                true_target=terminator.true_target,
                false_target=terminator.false_target,
                true_region_id=true_region_id,
                false_region_id=false_region_id,
                child_blocks=frozenset(child_blocks),
                join_target=join_target,
                empty_region_id=empty_region_id,
            )
        return layouts

    def _lower_top_level_proc(
        self,
        function: Function,
        proc_unit: SGUnit,
        source_id: str,
        sink_id: str,
        loop_by_header: dict[str, LoopSummary],
        branch_child_blocks: set[str],
        branch_layouts: dict[str, _BranchSummary],
    ) -> None:
        block_map = function.block_map()
        node_defs: dict[str, str] = {}
        last_memory: dict[str, str] = {}
        cursor = source_id
        current = function.entry
        visited: set[str] = set()

        while current not in visited:
            if current in branch_child_blocks:
                proc_unit.edges.append(SGEdge("data", cursor, sink_id))
                return
            if current in loop_by_header:
                loop = loop_by_header[current]
                header_block = block_map[current]
                cursor, _ = self._append_instructions(
                    proc_unit,
                    header_block.instructions,
                    cursor=cursor,
                    node_defs=node_defs,
                    last_memory=last_memory,
                )
                helper = SGNode(
                    self._new_node_id(),
                    "branch",
                    (_format_operand_name(header_block.terminator.cond),),
                    attributes={
                        "control_kind": "loop",
                        "header_label": header_block.label,
                        "true_label": header_block.terminator.true_target,
                        "false_label": header_block.terminator.false_target,
                        "true_input_label": _loop_latch_label(function, loop, header_block),
                        "false_input_label": header_block.label,
                    },
                    children=(loop.body_region_id, loop.empty_region_id),
                )
                proc_unit.nodes.append(helper)
                proc_unit.edges.append(SGEdge("data", cursor, helper.id))
                proc_unit.edges.append(_hier_edge(helper.id, loop.body_region_id, {"when": True}))
                proc_unit.edges.append(_hier_edge(helper.id, loop.empty_region_id, {"when": False}))
                proc_unit.edges.append(_hier_edge(loop.body_region_id, helper.id, {"when": True}))
                proc_unit.edges.append(_hier_edge(loop.empty_region_id, helper.id, {"when": False}))
                for defined_name in loop_defined_names(function, loop, instruction_dest=_instruction_dest):
                    node_defs[defined_name] = helper.id
                cursor = helper.id
                current = _loop_exit_target(header_block.terminator)
                if current is None:
                    proc_unit.edges.append(SGEdge("data", cursor, sink_id))
                    return
                continue

            visited.add(current)
            block = block_map[current]
            cursor, _ = self._append_instructions(
                proc_unit,
                block.instructions,
                cursor=cursor,
                node_defs=node_defs,
                last_memory=last_memory,
            )
            terminator = block.terminator

            if isinstance(terminator, BranchOp):
                current = terminator.target
                continue

            if isinstance(terminator, CondBranchOp):
                layout = branch_layouts[current]
                helper_id = self._new_node_id()
                helper = SGNode(
                    helper_id,
                    "branch",
                    (_format_operand_name(terminator.cond),),
                    attributes={
                        "control_kind": "branch",
                        "header_label": block.label,
                        "true_label": terminator.true_target,
                        "false_label": terminator.false_target,
                        "true_input_label": block.label if layout.join_target == terminator.true_target else terminator.true_target,
                        "false_input_label": block.label if layout.join_target == terminator.false_target else terminator.false_target,
                    },
                    children=(layout.true_region_id, layout.false_region_id),
                )
                proc_unit.nodes.append(helper)
                proc_unit.edges.append(SGEdge("data", cursor, helper.id))
                proc_unit.edges.append(_hier_edge(helper.id, layout.true_region_id, {"when": True}))
                proc_unit.edges.append(_hier_edge(helper.id, layout.false_region_id, {"when": False}))
                proc_unit.edges.append(_hier_edge(layout.true_region_id, helper.id, {"when": True}))
                proc_unit.edges.append(_hier_edge(layout.false_region_id, helper.id, {"when": False}))
                cursor = helper.id
                join_target = layout.join_target
                if join_target is None or join_target in branch_child_blocks:
                    proc_unit.edges.append(SGEdge("data", cursor, sink_id))
                    return
                current = join_target
                continue

            if isinstance(terminator, ReturnOp):
                cursor = self._append_return_node(proc_unit, terminator, cursor, node_defs)
            else:
                proc_unit.edges.append(SGEdge("data", cursor, sink_id))
            return

        proc_unit.edges.append(SGEdge("data", cursor, sink_id))

    def _append_instructions(
        self,
        unit: SGUnit,
        instructions: list[object],
        *,
        cursor: str,
        node_defs: dict[str, str],
        last_memory: dict[str, str],
    ) -> tuple[str, list[str]]:
        source_id = _node_id_by_role(unit, "source")
        assert source_id is not None

        produced_nodes: list[str] = []
        last_node_id = cursor
        for instruction in instructions:
            node = self._join_node(unit, instruction) if isinstance(instruction, JoinOp) else self._instruction_node(instruction)
            prior_nodes = [candidate for candidate in unit.nodes if candidate.opcode != "nop"
                           and not candidate.attributes.get("async_fork")]
            prior_call = next((candidate for candidate in reversed(prior_nodes)
                               if (candidate.opcode == "call" and candidate.attributes.get("effects") != "pure")
                               or "async_join" in candidate.attributes), None)
            if isinstance(instruction, ForkOp) and any(
                    candidate.attributes.get("task_handle") == instruction.handle for candidate in unit.nodes):
                raise ValueError(f"duplicate fork handle '{instruction.handle}'")
            unit.nodes.append(node)
            produced_nodes.append(node.id)
            unit.mappings.extend(_instruction_maps(node.id, instruction))

            if len(produced_nodes) == 1 and cursor != source_id:
                unit.edges.append(SGEdge("data", cursor, node.id))

            for operand_name in _instruction_uses(instruction):
                producer = node_defs.get(operand_name, source_id)
                unit.edges.append(SGEdge("data", producer, node.id))

            memory_name = _instruction_memory_name(instruction)
            if memory_name is not None:
                producer = last_memory.get(memory_name, source_id)
                unit.edges.append(SGEdge("mem", producer, node.id))
                last_memory[memory_name] = node.id

            if isinstance(instruction, JoinOp):
                unit.edges.append(SGEdge("control", node.attributes["async_join"], node.id))
                if prior_call is not None:
                    unit.edges.append(SGEdge("control", prior_call.id, node.id))
            elif isinstance(instruction, (CallOp, ForkOp)):
                if isinstance(instruction, CallOp) and instruction.callee in self.pure_functions:
                    node.attributes["effects"] = "pure"
                    if prior_call is not None:
                        unit.edges.append(SGEdge("control", prior_call.id, node.id))
                else:
                    # Preserve barriers unless the complete reachable callee
                    # summary proves the scalar operation has no effects.
                    for predecessor in prior_nodes:
                        unit.edges.append(SGEdge("control", predecessor.id, node.id))
                self._connect_call_hierarchy(unit, node.id, instruction.callee)
            elif prior_call is not None:
                unit.edges.append(SGEdge("control", prior_call.id, node.id))

            last_node_id = node.id
            dest_name = _instruction_dest(instruction)
            if dest_name is not None:
                node_defs[dest_name] = node.id

        return last_node_id, produced_nodes

    def _connect_call_hierarchy(self, unit: SGUnit, node_id: str, callee: str) -> None:
        callee_region = _function_region_id(callee)
        if callee_region not in unit.region_refs:
            unit.region_refs.append(callee_region)
        unit.edges.append(_hier_edge(node_id, callee_region))
        unit.edges.append(_hier_edge(callee_region, node_id))

    def _connect_produced_nodes_to_sink(self, unit: SGUnit, produced_nodes: list[str]) -> None:
        sink_id = _node_id_by_role(unit, "sink")
        assert sink_id is not None
        used_as_source = {edge.source for edge in unit.edges if edge.kind == "data"}
        for node_id in produced_nodes:
            if node_id not in used_as_source:
                unit.edges.append(SGEdge("data", node_id, sink_id))

    def _append_return_node(
        self,
        unit: SGUnit,
        terminator: ReturnOp,
        cursor: str,
        node_defs: dict[str, str],
    ) -> str:
        operands = () if terminator.value is None else (_format_operand_name(terminator.value),)
        node = SGNode(self._new_node_id(), "ret", operands)
        prior_call = next((candidate for candidate in reversed(unit.nodes)
                           if (candidate.opcode == "call" and candidate.attributes.get("effects") != "pure"
                               and not candidate.attributes.get("async_fork"))
                           or "async_join" in candidate.attributes), None)
        unit.nodes.append(node)
        if prior_call is not None:
            unit.edges.append(SGEdge("control", prior_call.id, node.id))
        added_predecessor = False
        if terminator.value is not None:
            operand_name = _format_operand_name(terminator.value)
            if _looks_like_symbol_operand(operand_name):
                source = next(candidate for candidate in unit.nodes if candidate.attributes.get("role") == "source")
                fallback = source.id if source.attributes.get("effects") == "pure" else cursor
                producer = node_defs.get(operand_name, fallback)
                unit.edges.append(SGEdge("data", producer, node.id))
                added_predecessor = True
        if not added_predecessor:
            unit.edges.append(SGEdge("data", cursor, node.id))
        unit.edges.append(SGEdge("data", node.id, unit.nodes[1].id))
        return node.id

    def _branch_join_target(
        self,
        function: Function,
        true_target: str,
        false_target: str,
    ) -> str | None:
        block_map = function.block_map()

        def successors(label: str) -> Iterator[str]:
            successor = _direct_successor_label(block_map[label].terminator)
            if successor is not None:
                yield successor

        false_reachable = set(breadth_first_walk([false_target], successors))
        for label in breadth_first_walk([true_target], successors):
            if label in false_reachable and label not in {true_target, false_target}:
                return label
        return None

    def _lower_branch_empty_unit(self, region_id: str, parent_id: str) -> SGUnit:
        unit = SGUnit(id=region_id, kind="empty", parent=parent_id)
        source = self._nop_node("source")
        sink = self._nop_node("sink")
        unit.nodes.extend([source, sink])
        unit.edges.append(SGEdge("data", source.id, sink.id))
        return unit

    def _lower_block(self, function: Function, block_label: str, parent_id: str) -> SGUnit:
        block = function.block_map()[block_label]
        unit = SGUnit(id=_block_region_id(function.name, block_label), kind="basicblock", parent=parent_id)
        source = self._nop_node("source")
        sink = self._nop_node("sink")
        unit.nodes.extend([source, sink])

        node_defs: dict[str, str] = {}
        last_memory: dict[str, str] = {}
        last_node_id, produced_nodes = self._append_instructions(
            unit,
            block.instructions,
            cursor=source.id,
            node_defs=node_defs,
            last_memory=last_memory,
        )

        if isinstance(block.terminator, ReturnOp):
            last_node_id = self._append_return_node(unit, block.terminator, last_node_id, node_defs)
        elif not produced_nodes:
            unit.edges.append(SGEdge("data", source.id, sink.id))
        self._connect_produced_nodes_to_sink(unit, produced_nodes)
        return unit

    def _instruction_node(self, instruction: object) -> SGNode:
        node_id = self._new_node_id()
        opcode = getattr(instruction, "opcode", instruction.__class__.__name__)
        operands = tuple(_instruction_operands(instruction))
        # Task handles are control identities; only the retained child scalar
        # result crosses into the hardware allocation pipeline.
        result_type = None if isinstance(instruction, ForkOp) else type_name(getattr(instruction, "type", None))
        if isinstance(instruction, (CallOp, ForkOp)):
            attributes = {}
            if isinstance(instruction, ForkOp):
                callee = self.module.get_function(instruction.callee)
                imported = self.imported_callables.get(instruction.callee)
                if imported is not None:
                    contract = imported[1]
                    result_type = contract["signature"]["return_type"]
                    if not any(stream_type(p["type"]) for p in contract["signature"]["params"]):
                        raise ValueError(f"fork '{instruction.handle}' requires a validated stream-bearing imported child")
                else:
                    result_type = type_name(callee.return_type) if callee is not None else None
                if result_type in {None, "void"}:
                    raise ValueError(f"fork '{instruction.handle}' requires a defined scalar-return child")
                declared_type = type_name(getattr(instruction.type, "result_type", None))
                if declared_type != result_type:
                    raise ValueError(f"fork '{instruction.handle}' task result type must match child return type '{result_type}'")
                attributes = {"async_fork": True, "task_handle": instruction.handle}
            return SGNode(
                node_id,
                "call",
                operands,
                result_type,
                attributes=attributes,
                children=(_function_region_id(instruction.callee),),
            )
        if isinstance(instruction, PhiOp):
            return SGNode(
                node_id,
                opcode,
                operands,
                result_type,
                attributes={"incoming": tuple(item.pred for item in instruction.incoming)},
            )
        return SGNode(node_id, opcode, operands, result_type)

    def _join_node(self, unit: SGUnit, instruction: JoinOp) -> SGNode:
        calls = [node for node in unit.nodes if node.attributes.get("async_fork") is True
                 and node.attributes.get("task_handle") == instruction.handle]
        if len(calls) != 1:
            raise ValueError(f"join '{instruction.handle}' requires an earlier unique fork")
        call = calls[0]
        if any(node.attributes.get("async_join") == call.id for node in unit.nodes):
            raise ValueError(f"fork '{instruction.handle}' requires exactly one join")
        result_type = type_name(instruction.type)
        if instruction.dest is None or result_type != call.result_type:
            raise ValueError(f"join '{instruction.handle}' requires a scalar result matching its child")
        return SGNode(self._new_node_id(), "mov", (call.id,), result_type,
                      attributes={"async_join": call.id, "task_handle": instruction.handle})

    def _external_stub_unit(self, callee: str) -> SGUnit:
        unit = SGUnit(id=_function_region_id(callee), kind="procedure")
        source = self._nop_node("source")
        sink = self._nop_node("sink")
        unit.nodes.extend([source, sink])
        return unit

    def _close_dangling_vertices(self, unit: SGUnit) -> None:
        source_id = _node_id_by_role(unit, "source")
        sink_id = _node_id_by_role(unit, "sink")
        if source_id is None or sink_id is None:
            return

        predecessor_kinds = {"data", "mem"}
        successor_kinds = {"data", "mem"}
        existing = {(edge.kind, edge.source, edge.target) for edge in unit.edges}

        for node in unit.nodes:
            if node.id in {source_id, sink_id}:
                continue

            has_predecessor = any(
                edge.kind in predecessor_kinds and edge.target == node.id and edge.source != node.id for edge in unit.edges
            )
            if not has_predecessor and ("data", source_id, node.id) not in existing:
                unit.edges.append(SGEdge("data", source_id, node.id))
                existing.add(("data", source_id, node.id))

            has_successor = any(
                edge.kind in successor_kinds and edge.source == node.id and edge.target != node.id for edge in unit.edges
            )
            if not has_successor and ("data", node.id, sink_id) not in existing:
                unit.edges.append(SGEdge("data", node.id, sink_id))
                existing.add(("data", node.id, sink_id))

    def _dedupe_edges(self, unit: SGUnit) -> None:
        seen: set[tuple[object, ...]] = set()
        unique: list[SGEdge] = []
        for edge in unit.edges:
            key = (
                edge.kind,
                edge.source,
                edge.target,
                tuple(sorted(edge.attributes.items())),
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(edge)
        unit.edges = unique

    def _prune_redundant_boundary_edges(self, unit: SGUnit) -> None:
        source_id = _node_id_by_role(unit, "source")
        sink_id = _node_id_by_role(unit, "sink")
        if source_id is None or sink_id is None:
            return

        incoming_by_target: dict[str, list[SGEdge]] = {}
        outgoing_by_source: dict[str, list[SGEdge]] = {}
        for edge in unit.edges:
            if edge.kind not in {"data", "mem"}:
                continue
            incoming_by_target.setdefault(edge.target, []).append(edge)
            outgoing_by_source.setdefault(edge.source, []).append(edge)

        kept: list[SGEdge] = []
        for edge in unit.edges:
            if edge.kind not in {"data", "mem"}:
                kept.append(edge)
                continue

            if edge.source == source_id and edge.target not in {source_id, sink_id}:
                has_other_incoming = any(other.source != source_id for other in incoming_by_target.get(edge.target, []))
                if has_other_incoming:
                    continue

            if edge.target == sink_id and edge.source not in {source_id, sink_id}:
                has_other_outgoing = any(other.target != sink_id for other in outgoing_by_source.get(edge.source, []))
                if has_other_outgoing:
                    continue

            kept.append(edge)
        unit.edges = kept

    def _prune_transitive_data_edges(self, unit: SGUnit) -> None:
        data_edges = [edge for edge in unit.edges if edge.kind == "data"]
        if len(data_edges) < 2:
            return

        adjacency: dict[str, list[str]] = {}
        for edge in data_edges:
            adjacency.setdefault(edge.source, []).append(edge.target)

        def reaches(source: str, target: str, skipped_edge: SGEdge) -> bool:
            visited: set[str] = set()

            def successors(node_id: str) -> Iterator[str]:
                for succ_id in adjacency.get(node_id, []):
                    if node_id == skipped_edge.source and succ_id == skipped_edge.target:
                        continue
                    if succ_id not in visited:
                        yield succ_id

            for node_id in breadth_first_walk([source], successors):
                if node_id == source:
                    continue
                if node_id == target:
                    return True
                visited.add(node_id)
            return False

        kept: list[SGEdge] = []
        for edge in unit.edges:
            if edge.kind != "data":
                kept.append(edge)
                continue
            if reaches(edge.source, edge.target, edge):
                continue
            kept.append(edge)
        unit.edges = kept

    def _nop_node(self, role: str) -> SGNode:
        return SGNode(self._new_node_id(), "nop", attributes={"role": role})

    def _new_node_id(self) -> str:
        self.value_counter += 1
        return f"v{self.value_counter}"

    def _relabel_nodes_breadth_first(self, design: SGDesign, root_unit_id: str) -> None:
        unit_by_id = {unit.id: unit for unit in design.units}
        ordered_units = [
            unit_by_id[unit_id]
            for unit_id in breadth_first_walk(
                [root_unit_id] if root_unit_id in unit_by_id else [],
                lambda unit_id: self._child_unit_ids(unit_by_id[unit_id], unit_by_id),
            )
        ]

        for unit in design.units:
            if unit not in ordered_units:
                ordered_units.append(unit)

        rename: dict[str, str] = {}
        next_id = 0
        for unit in ordered_units:
            for node in self._breadth_first_nodes(unit):
                rename[node.id] = f"v{next_id}"
                next_id += 1

        for unit in design.units:
            for node in unit.nodes:
                node.id = rename[node.id]
                if "async_join" in node.attributes:
                    node.operands = tuple(rename.get(value, value) for value in node.operands)
                for key in ("merge_branch", "loop_owner", "loop_result", "async_join"):
                    if isinstance(node.attributes.get(key), str):
                        node.attributes[key] = rename[node.attributes[key]]
                if isinstance(node.attributes.get("effect_order"), tuple):
                    node.attributes["effect_order"] = tuple(rename[value] for value in node.attributes["effect_order"])
            for edge in unit.edges:
                edge.source = rename.get(edge.source, edge.source)
                edge.target = rename.get(edge.target, edge.target)
            for mapping in unit.mappings:
                object.__setattr__(mapping, "node_id", rename[mapping.node_id])

    def _breadth_first_nodes(self, unit: SGUnit) -> list[SGNode]:
        node_by_id = {node.id: node for node in unit.nodes}
        node_order = {node.id: index for index, node in enumerate(unit.nodes)}
        source = next(
            (node for node in unit.nodes if node.opcode == "nop" and node.attributes.get("role") == "source"),
            None,
        )
        sink = next((node for node in unit.nodes if node.opcode == "nop" and node.attributes.get("role") == "sink"), None)
        if source is None:
            return list(unit.nodes)

        adjacency: dict[str, list[str]] = {node.id: [] for node in unit.nodes}
        seen_pairs: set[tuple[str, str]] = set()
        for edge in unit.edges:
            if edge.kind not in {"data", "mem"}:
                continue
            if edge.source not in node_by_id or edge.target not in node_by_id:
                continue
            pair = (edge.source, edge.target)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            adjacency[edge.source].append(edge.target)
        for targets in adjacency.values():
            targets.sort(key=lambda target_id: node_order[target_id])

        sink_id = None if sink is None else sink.id
        ordered = [
            node_by_id[node_id]
            for node_id in breadth_first_walk(
                [source.id],
                lambda node_id: (target_id for target_id in adjacency[node_id] if target_id != sink_id),
            )
        ]
        visited = {node.id for node in ordered}

        for node in unit.nodes:
            if node.id in visited or node.id == sink_id:
                continue
            ordered.append(node)
            visited.add(node.id)

        if sink is not None:
            ordered.append(sink)
        return ordered

    def _child_unit_ids(self, unit: SGUnit, unit_by_id: dict[str, SGUnit]) -> Iterator[str]:
        for node in self._breadth_first_nodes(unit):
            for child_id in node.children:
                if child_id in unit_by_id:
                    yield child_id


def _function_region_id(name: str) -> str:
    return f"proc_{_sanitize(name)}"


def _block_region_id(function_name: str, block_label: str) -> str:
    return f"bb_{_sanitize(function_name)}_{_sanitize(block_label)}"


def _branch_empty_region_id(function_name: str, header: str, arm: str) -> str:
    return f"branch_empty_{_sanitize(function_name)}_{_sanitize(header)}_{_sanitize(arm)}"


def _loop_latch_label(function: Function, loop: LoopSummary, header_block: object) -> str:
    predecessors: set[str] = set()
    for block in function.blocks:
        if block.label == loop.header or block.label not in loop.body:
            continue
        terminator = block.terminator
        if isinstance(terminator, BranchOp) and terminator.target == loop.header:
            predecessors.add(block.label)
        elif isinstance(terminator, CondBranchOp):
            if terminator.true_target == loop.header or terminator.false_target == loop.header:
                predecessors.add(block.label)

    if len(predecessors) == 1:
        return next(iter(predecessors))

    phi_predecessors: set[str] = set()
    for instruction in getattr(header_block, "instructions", []):
        if not isinstance(instruction, PhiOp):
            continue
        for incoming in instruction.incoming:
            predecessor = incoming.pred
            if predecessor != loop.header and predecessor in loop.body:
                phi_predecessors.add(predecessor)
    if len(phi_predecessors) == 1:
        return next(iter(phi_predecessors))

    return header_block.terminator.true_target


def _sanitize(text: str) -> str:
    safe = "".join(char if char.isalnum() or char == "_" else "_" for char in text)
    if not safe:
        return "anon"
    if safe[0].isdigit():
        return f"_{safe}"
    return safe


def _instruction_dest(instruction: object) -> str | None:
    return getattr(instruction, "dest", None)


def _instruction_uses(instruction: object) -> list[str]:
    operands = _instruction_operands(instruction)
    return [operand for operand in operands if _looks_like_symbol_operand(operand)]


def _instruction_operands(instruction: object) -> list[str]:
    if is_stream_operation(instruction):
        return [instruction.endpoint] + ([_format_operand_name(instruction.value)] if instruction.opcode == "push" else [])
    if isinstance(instruction, ConstOp):
        return [str(instruction.value)]
    if isinstance(instruction, UnaryOp):
        return [_format_operand_name(instruction.value)]
    if isinstance(instruction, (BinaryOp, CompareOp)):
        return [_format_operand_name(instruction.lhs), _format_operand_name(instruction.rhs)]
    if isinstance(instruction, LoadOp):
        return [instruction.array, _format_operand_name(instruction.index)]
    if isinstance(instruction, StoreOp):
        return [instruction.array, _format_operand_name(instruction.index), _format_operand_name(instruction.value)]
    if isinstance(instruction, PhiOp):
        return [_format_operand_name(item.value) for item in instruction.incoming]
    if isinstance(instruction, (CallOp, ForkOp)):
        return [instruction.callee, *[_format_operand_name(operand) for operand in instruction.operands]]
    if isinstance(instruction, PrintOp):
        return [_format_operand_name(operand) for operand in instruction.operands]
    if isinstance(instruction, ParamOp):
        return [str(instruction.index), _format_operand_name(instruction.value)]
    return []


def _instruction_memory_name(instruction: object) -> str | None:
    if isinstance(instruction, (LoadOp, StoreOp)):
        return instruction.array
    return None


def _instruction_maps(node_id: str, instruction: object) -> list[UHIRSourceMap]:
    dest = _instruction_dest(instruction)
    if dest is not None:
        return [UHIRSourceMap(node_id=node_id, source_id=dest)]
    if isinstance(instruction, CallOp):
        return [UHIRSourceMap(node_id=node_id, source_id=f"call:{instruction.callee}")]
    return []


def _looks_like_symbol_operand(text: str) -> bool:
    if not text:
        return False
    if text.startswith(("i", "u")) and ":" in text:
        return False
    return text[0].isalpha() or text[0] in {"_", "%"}


def _direct_successor_label(terminator: object) -> str | None:
    if isinstance(terminator, BranchOp):
        return terminator.target
    return None


def _target_reaches_target(function: Function, start: str, target: str) -> bool:
    block_map = function.block_map()

    def successors(label: str) -> Iterator[str]:
        successor = _direct_successor_label(block_map[label].terminator)
        if successor is not None:
            yield successor

    return target in set(breadth_first_walk([start], successors))


def _loop_exit_target(terminator: object) -> str | None:
    if isinstance(terminator, CondBranchOp):
        return terminator.false_target
    return None


def _hier_edge(source: str, target: str, attributes: dict[str, AttributeValue] | None = None) -> SGEdge:
    merged = {"hierarchy": True}
    if attributes is not None:
        merged.update(attributes)
    return SGEdge("seq", source, target, merged)


def _format_operand_name(value: object) -> str:
    if hasattr(value, "name"):
        return str(getattr(value, "name"))
    return str(value)
