"""Extract synchronous communication models from generated stream controllers.

This first profile retains every controller clock step and omits only datapath
values which cannot affect control. It checks a single reset-free activation,
with eager concurrent dispatch/retirement and registered point-to-point FIFOs.
It does not prove payload arithmetic or unrestricted RTL correspondence.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import re

from uhls.backend.hls.streams import StreamConnection, is_stream_operation, stream_endpoint, stream_type
from uhls.backend.hls.uhir import UHIRDesign, format_uhir, parse_uhir


@dataclass(frozen=True)
class StreamModel:
    promela: str
    metadata: dict


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_BINOPS = {ast.Add: "+", ast.BitAnd: "&", ast.BitOr: "|"}
_COMPARE = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


def _expression(value, resolve) -> str:
    """Translate the small generated control language, rejecting data references."""
    if value is None:
        value = "true"
    if isinstance(value, bool):
        value = "true" if value else "false"
    if not isinstance(value, str):
        raise ValueError(f"unsupported stream controller expression {value!r}")
    text = re.sub(r"!(?!=)", " not ", value.replace("&&", " and ").replace("||", " or ")).strip()
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError as error:
        raise ValueError(f"unsupported stream controller expression {value!r}") from error

    def render(node):
        if isinstance(node, ast.Name):
            if node.id in {"true", "false"}:
                return node.id
            return resolve(node.id)
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value < 2**30:
            return str(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"!({render(node.operand)})"
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            operation = " && " if isinstance(node.op, ast.And) else " || "
            return "(" + operation.join(render(item) for item in node.values) + ")"
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return f"({render(node.left)} {_BINOPS[type(node.op)]} {render(node.right)})"
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            return f"({render(node.left)} {_COMPARE[type(node.ops[0])]} {render(node.comparators[0])})"
        raise ValueError(f"unsupported stream controller expression {value!r}")

    return render(tree)


def _registers(controller) -> dict[str, int]:
    result = {}
    for declaration in controller.attributes.get("registers", ()):
        match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*):(i1|u[1-9][0-9]*)", declaration)
        if match is None or not 1 <= int(match[2][1:]) <= 30 or match[1] in result:
            raise ValueError(f"unsupported stream progress register '{declaration}'")
        result[match[1]] = int(match[2][1:])
    return result


def _check_controller(controller) -> None:
    registers = _registers(controller)
    inputs = {port.name for port in controller.inputs}
    outputs = {port.name for port in controller.outputs}
    permitted = set(registers) | inputs | outputs

    def resolve(name):
        if name not in permitted:
            raise ValueError(f"stream communication control depends on unsupported/datapath value '{name}'")
        return name

    if {state.name for state in controller.states} != {"IDLE", "RUN", "DONE"}:
        raise ValueError("stream model requires the generated IDLE/RUN/DONE controller")
    for transition in controller.transitions:
        _expression(transition.attributes.get("when"), resolve)
    for emit in controller.emits:
        _expression(emit.attributes.get("when"), resolve)
        for action in emit.attributes.get("update", ()):
            target, separator, value = action.partition("<-")
            if not separator or target not in registers:
                raise ValueError(f"unsupported stream controller update '{action}'")
            _expression(value, resolve)
        for action in emit.attributes.get("capture", ()):
            if action.partition("<-")[0] in registers:
                raise ValueError("stream model cannot omit datapath captured into communication control")
        if emit.attributes.get("transfer"):
            raise ValueError("stream model does not support carried-value transfers")
        for name, value in emit.attributes.items():
            if name in outputs and type(value) is not bool:
                raise ValueError(f"stream controller output '{name}' must be Boolean")
            if name not in outputs | {"when", "update", "capture", "latch", "issue", "stream_node"}:
                raise ValueError(f"unsupported stream controller emit field '{name}'")


def validate_stream_composition(
    stages: Mapping[str, UHIRDesign], connections: Sequence[StreamConnection],
) -> dict:
    """Validate the finite profile and return shared composition/source metadata.

    Endpoint names are the actual source signature names. Every endpoint must
    occur in exactly one connection, with matching direction, type and count.
    Canonical controller validation prevents stale schedules/control from being
    silently replaced by the model exporter.
    """
    from uhls.backend.hls.sched.timing_contracts import validate_modular_composition_timing

    if not stages or not connections:
        raise ValueError("stream composition requires stages and point-to-point connections")
    metadata = {
        "profile": "straightline_stream_fsm_v1",
        "scope": "one reset-free activation; controller/communication behavior only; payload/result values omitted",
        "assumptions": ["reset-initialized idle state", "eager concurrent member dispatch",
                        "eager independent response retirement", "fixed terminating primitive schedules",
                        "registered FIFOs without bypass or full replacement", "no external token stalls"],
        "properties": ["FIFO occupancy and transfer counts", "endpoint lifetime", "member/region completion"],
        "correspondence": "generated FSM controls retained; datapath has no communication influence; RTL lowering remains trusted",
        "entry_boundary": "region request already accepted; members idle; first model edge accepts member requests",
        "completion_boundary": "all member responses captured and FIFOs drained; outer registered response follows one edge later in RTL",
        "source_mapping_scope": "function/region/node IDs and available prior SSA mappings; no C line locations",
        "stages": {}, "connections": [],
    }
    endpoints = {}
    for instance, design in stages.items():
        if not isinstance(instance, str) or not _IDENTIFIER.fullmatch(instance):
            raise ValueError(f"invalid stream stage instance '{instance}'")
        if design.stage != "fsm" or design.schedule is None or design.schedule.kind != "modular":
            raise ValueError(f"stream stage '{instance}' requires modular fsm-stage input")
        if len(design.regions) != 1 or design.regions[0].kind != "procedure" or len(design.controllers) != 1:
            raise ValueError(f"stream stage '{instance}' must have one straight-line procedure/controller")
        region, controller = design.regions[0], design.controllers[0]
        sources = [node for node in region.nodes if node.attributes.get("role") == "source"]
        if len(sources) != 1:
            raise ValueError(f"stream stage '{instance}' requires one source signature")
        source = sources[0]
        if "local_streams" in source.attributes:
            raise ValueError("stream models do not yet support function-local FIFOs or fork/join hierarchy")
        if source.attributes.get("import_component") or source.attributes.get("control_model") != "dependency":
            raise ValueError("stream models require generated dependency controllers, not imported stages")
        names, types = source.attributes.get("params", ()), source.attributes.get("param_types", ())
        if len(names) != len(types) or len(set(names)) != len(names):
            raise ValueError(f"invalid stream stage signature '{instance}'")
        if [(port.name, port.type) for port in design.inputs] != list(zip(names, types)):
            raise ValueError(f"stream stage '{instance}' input ports differ from its source signature")
        return_type = source.attributes.get("return_type")
        if return_type != "void" and (not isinstance(return_type, str) or not re.fullmatch(r"[iu][1-9][0-9]*", return_type)):
            raise ValueError(f"stream stage '{instance}' requires a scalar or void result")
        expected_outputs = [] if return_type == "void" else [("result", return_type)]
        if [(port.name, port.type) for port in design.outputs] != expected_outputs:
            raise ValueError(f"stream stage '{instance}' output ports differ from its return signature")
        parameters = []
        for name, type_name in zip(names, types):
            endpoint_type = stream_type(type_name)
            if endpoint_type is None:
                raise ValueError(f"stream stage '{instance}' only supports endpoint parameters, got '{name}:{type_name}'")
            direction, element = endpoint_type
            parameter = {"name": name, "type": type_name, "direction": direction,
                         "element_type": element, "port": stream_endpoint(name), "count": 0}
            parameters.append(parameter)
            endpoints[instance, name] = parameter
        if not parameters:
            raise ValueError(f"stream stage '{instance}' has no endpoints")
        nodes = []
        for node in region.nodes:
            if node.opcode in {"branch", "loop", "call", "load", "store", "print", "phi"}:
                raise ValueError(f"stream model does not support '{node.opcode}' in '{instance}/{node.id}'")
            if is_stream_operation(node):
                endpoint = endpoints.get((instance, node.operands[0] if node.operands else ""))
                expected = "in" if node.opcode == "pop" else "out"
                if endpoint is None or endpoint["direction"] != expected:
                    raise ValueError(f"invalid stream endpoint for '{instance}/{node.id}'")
                endpoint["count"] += 1
                nodes.append({"id": node.id, "opcode": node.opcode, "endpoint": endpoint["name"],
                              "source_ids": [mapping.source_id for mapping in region.mappings if mapping.node_id == node.id]})
            elif node.opcode not in {"nop", "const", "ret"}:
                if type(node.attributes.get("delay")) is not int or node.attributes["delay"] < 0:
                    raise ValueError(f"stream model requires fixed primitive progress at '{instance}/{node.id}'")
        _check_controller(controller)
        # These are the same saved-artifact checks used by actual RTL composition.
        parse_uhir(format_uhir(design))
        validate_modular_composition_timing(design)
        metadata["stages"][instance] = {
            "function": source.attributes["symbol"], "region": region.id, "controller": controller.name,
            "parameters": parameters, "nodes": nodes,
            "fsm_sha256": hashlib.sha256(format_uhir(design).encode()).hexdigest(),
        }
    used = set()
    connection_names = set()
    successors = {instance: set() for instance in stages}
    for connection in connections:
        if not isinstance(connection, StreamConnection):
            raise ValueError("stream connections must use StreamConnection descriptors")
        if not _IDENTIFIER.fullmatch(connection.name) or connection.name in connection_names:
            raise ValueError(f"invalid/duplicate stream connection name '{connection.name}'")
        connection_names.add(connection.name)
        if type(connection.depth) is not int or not 1 <= connection.depth < 2**30:
            raise ValueError(f"stream connection '{connection.name}' requires positive finite FIFO depth")
        writer_key = (connection.producer, connection.producer_port)
        reader_key = (connection.consumer, connection.consumer_port)
        writer, reader = endpoints.get(writer_key), endpoints.get(reader_key)
        if writer is None or reader is None:
            raise ValueError(f"stream connection '{connection.name}' names an unknown endpoint")
        if writer_key in used or reader_key in used or writer_key == reader_key:
            raise ValueError(f"stream connection '{connection.name}' violates exclusive point-to-point ownership")
        if writer["direction"] != "out" or reader["direction"] != "in":
            raise ValueError(f"stream connection '{connection.name}' has incompatible endpoint directions")
        if writer["element_type"] != reader["element_type"]:
            raise ValueError(f"stream connection '{connection.name}' has incompatible element types")
        if writer["count"] != reader["count"]:
            raise ValueError(f"stream connection '{connection.name}' has unequal transfer counts")
        used.update((writer_key, reader_key))
        successors[connection.producer].add(connection.consumer)
        metadata["connections"].append({
            "name": connection.name, "producer": connection.producer, "producer_port": connection.producer_port,
            "consumer": connection.consumer, "consumer_port": connection.consumer_port, "depth": connection.depth,
            "element_type": writer["element_type"], "count": writer["count"],
        })
    if used != set(endpoints):
        raise ValueError(f"stream composition has unbound endpoints: {sorted(set(endpoints) - used)}")
    visiting, visited = set(), set()

    def visit(instance):
        if instance in visiting:
            raise ValueError("stream composition requires an acyclic stage graph")
        if instance in visited:
            return
        visiting.add(instance)
        for child in successors[instance]:
            visit(child)
        visiting.remove(instance)
        visited.add(instance)

    for instance in stages:
        visit(instance)
    return metadata


def export_stream_model(
    stages: Mapping[str, UHIRDesign], connections: Sequence[StreamConnection],
) -> StreamModel:
    """Generate direct Promela from actual controller emits and transitions."""
    metadata = validate_stream_composition(stages, connections)
    declarations = ["bool done = false;", "bool blocked = false;"]
    evaluate, commit, monitors, changes = [], [], [], []
    stage_contexts = {}
    channel_names = {connection.name: f"fifo_{connection.name}" for connection in connections}
    endpoint_channels = {}
    for connection in connections:
        endpoint_channels[connection.producer, connection.producer_port] = connection
        endpoint_channels[connection.consumer, connection.consumer_port] = connection
        prefix = channel_names[connection.name]
        declarations.extend((f"int {prefix}_q = 0;", f"int {prefix}_next = 0;",
                             f"int {prefix}_writes = 0;", f"int {prefix}_reads = 0;",
                             f"bool {prefix}_push = false;", f"bool {prefix}_pop = false;"))

    for index, (instance, design) in enumerate(stages.items()):
        prefix, controller = f"m{index}", design.controllers[0]
        codes = {state.name: state.attributes["code"] for state in controller.states}
        registers = _registers(controller)
        register_names = {name: f"{prefix}_r{number}" for number, name in enumerate(registers)}
        declarations.extend((f"int {prefix}_state = {codes['IDLE']};", f"int {prefix}_next_state = {codes['IDLE']};",
                             f"bool {prefix}_accepted = false;", f"bool {prefix}_retired = false;",
                             f"bool {prefix}_req_fire = false;", f"bool {prefix}_resp_fire = false;"))
        for name in register_names.values():
            declarations.extend((f"int {name} = 0;", f"int {name}_next = 0;"))
        metadata["stages"][instance]["model_state"] = f"{prefix}_state"
        metadata["stages"][instance]["model_registers"] = register_names
        inputs = {"req_valid": f"!{prefix}_accepted", "resp_ready": "true"}
        for parameter in metadata["stages"][instance]["parameters"]:
            connection = endpoint_channels[instance, parameter["name"]]
            fifo = channel_names[connection.name]
            if parameter["direction"] == "out":
                inputs[parameter["port"] + "_ready"] = f"({fifo}_q < {connection.depth})"
            else:
                inputs[parameter["port"] + "_valid"] = f"({fifo}_q > 0)"
        outputs = {port.name for port in controller.outputs}
        cache, resolving = {}, set()

        # Default arguments bind each stage's environment before the next stage
        # is processed; resolvers are reused later when wiring the FIFOs.
        def resolver(name, *, regs=register_names, ins=inputs, outs=outputs, cache=cache,
                     resolving=resolving, ctrl=controller, codes=codes, prefix=prefix):
            if name in regs:
                return regs[name]
            if name in ins:
                return f"({ins[name]})"
            if name in cache:
                return cache[name]
            if name not in outs or name in resolving:
                raise ValueError(f"unsupported/cyclic stream controller signal '{name}'")
            resolving.add(name)
            choices = []
            for emit in ctrl.emits:
                if emit.attributes.get(name) is True:
                    condition = _expression(emit.attributes.get("when"), resolver)
                    choices.append(f"({prefix}_state == {codes[emit.state]} && ({condition}))")
            resolving.remove(name)
            cache[name] = "(" + " || ".join(choices) + ")" if choices else "false"
            return cache[name]

        # Resolve all outputs now. Canonical outputs only depend on old progress
        # and FIFO signals; no cross-stage output dependencies remain.
        for output in outputs:
            resolver(output)
        stage_contexts[instance] = (prefix, resolver)
        req_fire = f"({resolver('req_valid')} && {resolver('req_ready')})"
        resp_fire = f"({resolver('resp_valid')} && {resolver('resp_ready')})"
        evaluate.extend((f"{prefix}_req_fire = {req_fire};", f"{prefix}_resp_fire = {resp_fire};"))
        transitions = [(f"({prefix}_state == {codes[t.source]} && ({_expression(t.attributes.get('when'), resolver)}))",
                        str(codes[t.target])) for t in controller.transitions]
        evaluate.extend(_priority_assignment(f"{prefix}_next_state", transitions, f"{prefix}_state"))
        for register, width in registers.items():
            choices = [(f"{prefix}_req_fire", "0")]
            for emit in controller.emits:
                condition = f"({prefix}_state == {codes[emit.state]} && ({_expression(emit.attributes.get('when'), resolver)}))"
                for action in emit.attributes.get("update", ()):
                    target, _, value = action.partition("<-")
                    if target == register:
                        choices.append((condition, f"({_expression(value, resolver)} & {(1 << width) - 1})"))
            name = register_names[register]
            evaluate.extend(_priority_assignment(name + "_next", choices, name))
            changes.append(f"{name} != {name}_next")
            commit.append(f"{name} = {name}_next;")
        changes.extend((f"{prefix}_state != {prefix}_next_state", f"{prefix}_req_fire", f"{prefix}_resp_fire"))
        monitors.extend((f"assert(!{prefix}_req_fire || !{prefix}_accepted);",
                         f"assert(!{prefix}_resp_fire || ({prefix}_accepted && !{prefix}_retired));"))
        commit.extend((f"{prefix}_state = {prefix}_next_state;",
                       f"{prefix}_accepted = {prefix}_accepted || {prefix}_req_fire;",
                       f"{prefix}_retired = {prefix}_retired || {prefix}_resp_fire;"))

    channel_monitors = []
    for connection, item in zip(connections, metadata["connections"]):
        fifo = channel_names[connection.name]
        producer, producer_signals = stage_contexts[connection.producer]
        consumer, consumer_signals = stage_contexts[connection.consumer]
        valid = producer_signals(stream_endpoint(connection.producer_port) + "_valid")
        ready = consumer_signals(stream_endpoint(connection.consumer_port) + "_ready")
        evaluate.extend((f"{fifo}_push = ({valid}) && ({fifo}_q < {connection.depth});",
                         f"{fifo}_pop = ({ready}) && ({fifo}_q > 0);",
                         f"{fifo}_next = {fifo}_q + {fifo}_push - {fifo}_pop;"))
        monitors.extend((f"assert(!({valid}) || ({producer}_accepted && !{producer}_retired));",
                         f"assert(!({ready}) || ({consumer}_accepted && !{consumer}_retired));"))
        changes.extend((f"{fifo}_push", f"{fifo}_pop"))
        commit.extend((f"{fifo}_q = {fifo}_next;", f"{fifo}_writes = {fifo}_writes + {fifo}_push;",
                       f"{fifo}_reads = {fifo}_reads + {fifo}_pop;"))
        channel_monitors.extend((f"assert({fifo}_q >= 0 && {fifo}_q <= {connection.depth});",
                                 f"assert({fifo}_reads <= {fifo}_writes && {fifo}_writes <= {item['count']});",
                                 f"assert({fifo}_writes - {fifo}_reads == {fifo}_q);"))
        item["model_occupancy"] = fifo + "_q"
    retired = " && ".join(f"{prefix}_retired" for prefix, _ in stage_contexts.values())
    drained = " && ".join(f"{channel_names[item['name']]}_q == 0 && "
                           f"{channel_names[item['name']]}_reads == {item['count']} && "
                           f"{channel_names[item['name']]}_writes == {item['count']}" for item in metadata["connections"])
    trace_format = "STREAM_EDGE" + "".join(f" {item.name} %d %d %d" for item in connections) + "\\n"
    trace_values = ", ".join(f"{channel_names[item.name]}_q, {channel_names[item.name]}_push, {channel_names[item.name]}_pop"
                              for item in connections)
    lines = ["/* Generated from canonical fsm-stage controllers; see model metadata.",
             " * No payload-dependent communication or reset during this activation. */", *declarations,
             "", "active proctype synchronous_region() {", "    do", "    :: !done -> d_step {"]
    body = [*evaluate, *monitors, f'printf("{trace_format}", {trace_values});',
            "blocked = !(" + " || ".join(changes) + ");", *commit, *channel_monitors,
            f"assert(!({retired}) || ({drained}));", f"done = ({retired}) && ({drained});"]
    lines.extend("        " + line for line in body)
    lines.extend(("    }", "    :: done -> break", "    od", "}", "", "ltl completion { <> done }", ""))
    model = "\n".join(lines)
    metadata["model_sha256"] = hashlib.sha256(model.encode()).hexdigest()
    # Assert metadata remains suitable for a persisted reproducibility report.
    json.dumps(metadata, sort_keys=True)
    return StreamModel(model, metadata)


def _priority_assignment(target, choices, fallback):
    """Emit deterministic first-match priority, matching controller RTL muxes."""
    lines = []
    for index, (condition, value) in enumerate(choices):
        indent = "    " * index
        lines.extend((indent + "if", indent + f":: {condition} -> {target} = {value}", indent + ":: else ->"))
    lines.append("    " * len(choices) + f"{target} = {fallback}")
    for index in reversed(range(len(choices))):
        lines.append("    " * index + "fi" + (";" if index == 0 else ""))
    if not choices:
        lines[-1] += ";"
    return lines
