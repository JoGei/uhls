"""Well-formedness checks for canonical µhLS IR."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import re
from typing import Any

from .function import Function
from .module import Module
from .streams import resolve_stream_endpoint
from .tasks import task_scope_blocks
from .types import ArrayType, StreamType, TaskType, coerce_scalar_type, normalize_type
from .types import type_name
from .values import IncomingValue, Literal, Parameter, Variable

_TERMINATORS = frozenset({"br", "cbr", "ret"})
_VALUE_OPS = frozenset(
    {
        "const",
        "mov",
        "neg",
        "not",
        "add",
        "sub",
        "mul",
        "div",
        "mod",
        "and",
        "or",
        "xor",
        "shl",
        "shr",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "load",
        "pop",
        "phi",
        "call",
    }
)
_COMPARE_OPS = frozenset({"eq", "ne", "lt", "le", "gt", "ge"})
_LOCAL_STREAM_OBJECT = object()


class IRVerificationError(ValueError):
    """Raised when a canonical IR object is malformed."""


def verify_module(
    module: Module,
    *,
    require_ssa: bool | None = None,
    allow_calls: bool = True,
    allow_param: bool = False,
    external_signatures: Mapping[str, Function] | None = None,
) -> Module:
    """Verify functions, optionally using externally supplied callable headers.

    External signatures provide types and endpoint ownership, not executable
    bodies. The interpreter still requires an implementation for execution.
    """
    seen: set[str] = set()
    for function in module.functions:
        if function.name in seen:
            raise IRVerificationError(f"duplicate function '{function.name}'")
        seen.add(function.name)
        verify_function(
            function,
            require_ssa=require_ssa,
            allow_calls=allow_calls,
            allow_param=allow_param,
        )
    _verify_stream_calls_and_tasks(module, external_signatures)
    return module


def verify_function(
    function: Function,
    *,
    require_ssa: bool | None = None,
    allow_calls: bool = True,
    allow_param: bool = False,
) -> Function:
    """Verify one function against the canonical µhLS IR rules."""
    if not function.blocks:
        raise IRVerificationError(f"function '{function.name}' has no blocks")

    block_map: dict[str, Any] = {}
    for block in function.blocks:
        if not block.label:
            raise IRVerificationError(f"function '{function.name}' has a block with no label")
        if block.label in block_map:
            raise IRVerificationError(f"function '{function.name}' has duplicate block '{block.label}'")
        block_map[block.label] = block

    if function.entry not in block_map:
        raise IRVerificationError(
            f"function '{function.name}' entry block '{function.entry}' does not exist"
        )

    if isinstance(normalize_type(function.return_type), StreamType):
        raise IRVerificationError("stream endpoints cannot be function results")

    symbol_types: dict[str, Any] = {}
    param_names: set[str] = set()
    for parameter in function.params:
        if isinstance(normalize_type(parameter.type), TaskType):
            raise IRVerificationError("task handles cannot be function parameters")
        if parameter.name in param_names:
            raise IRVerificationError(f"function '{function.name}' has duplicate parameter '{parameter.name}'")
        param_names.add(parameter.name)
        symbol_types[parameter.name] = parameter.type
    for local_name, spec in function.local_arrays.items():
        if local_name in symbol_types:
            raise IRVerificationError(
                f"function '{function.name}' has local array '{local_name}' that conflicts with another symbol"
            )
        if not isinstance(spec, dict):
            raise IRVerificationError(
                f"function '{function.name}' has malformed local array declaration for '{local_name}'"
            )
        size = spec.get("size")
        if not isinstance(size, int) or size < 0:
            raise IRVerificationError(
                f"function '{function.name}' has invalid local array size for '{local_name}'"
            )
        element_type = normalize_type(spec.get("element_type"))
        if element_type is None:
            raise IRVerificationError(
                f"function '{function.name}' local array '{local_name}' is missing an element type"
            )
        if isinstance(element_type, (ArrayType, StreamType, TaskType)):
            raise IRVerificationError(
                f"function '{function.name}' local array '{local_name}' must use a scalar element type"
            )
        symbol_types[local_name] = ArrayType(element_type, size)

    if not isinstance(function.local_streams, dict):
        raise IRVerificationError(f"function '{function.name}' has malformed local streams")
    for local_name, spec in function.local_streams.items():
        if not isinstance(local_name, str) or not re.fullmatch(r"[A-Za-z_]\w*", local_name):
            raise IRVerificationError("local stream names must be identifiers")
        names = (local_name, f"{local_name}.reader", f"{local_name}.writer")
        if any(name in symbol_types for name in names):
            raise IRVerificationError(f"local stream '{local_name}' conflicts with another symbol")
        if not isinstance(spec, dict) or set(spec) != {"element_type", "depth"}:
            raise IRVerificationError(f"local stream '{local_name}' requires element_type and depth")
        if type(spec["depth"]) is not int or spec["depth"] <= 0:
            raise IRVerificationError(f"local stream '{local_name}' requires a positive integer depth")
        element_type = coerce_scalar_type(spec["element_type"]) if isinstance(spec["element_type"], str) else None
        if element_type is None:
            raise IRVerificationError(f"local stream '{local_name}' requires a scalar element type")
        symbol_types[local_name] = _LOCAL_STREAM_OBJECT
        symbol_types[f"{local_name}.reader"] = StreamType("in", element_type)
        symbol_types[f"{local_name}.writer"] = StreamType("out", element_type)

    _verify_task_structure(function, set(symbol_types))

    has_phi = any(
        getattr(instruction, "opcode", None) == "phi"
        for block in function.blocks
        for instruction in block.instructions
    )
    ssa_mode = has_phi if require_ssa is None else require_ssa
    defined_names = set(param_names)
    successors: dict[str, set[str]] = {label: set() for label in block_map}

    for block in task_scope_blocks(function):
        if block.terminator is None:
            raise IRVerificationError(f"block '{block.label}' has no terminator")

        saw_non_phi = False
        for instruction in block.instructions:
            opcode = _opcode(instruction)
            if opcode in _TERMINATORS:
                raise IRVerificationError(
                    f"block '{block.label}' contains terminator '{opcode}' before the end of the block"
                )
            if opcode == "phi":
                if saw_non_phi:
                    raise IRVerificationError(
                        f"block '{block.label}' has phi instructions after non-phi instructions"
                    )
            else:
                saw_non_phi = True
            _verify_instruction(
                instruction,
                function=function,
                function_name=function.name,
                block_label=block.label,
                symbol_types=symbol_types,
                defined_names=defined_names,
                ssa_mode=ssa_mode,
                allow_calls=allow_calls,
                allow_param=allow_param,
            )

        terminator = block.terminator
        opcode = _opcode(terminator)
        if opcode == "br":
            target = str(getattr(terminator, "target"))
            successors[block.label].add(target)
        elif opcode == "cbr":
            cond_type = _operand_type(getattr(terminator, "cond"), symbol_types)
            if cond_type is not None and type_name(cond_type) != "i1":
                raise IRVerificationError(
                    f"cbr in block '{block.label}' must use an i1 condition, got '{type_name(cond_type)}'"
                )
            successors[block.label].add(str(getattr(terminator, "true_target")))
            successors[block.label].add(str(getattr(terminator, "false_target")))
        elif opcode == "ret":
            _verify_return(terminator, function.return_type, symbol_types, block.label)
        else:
            raise IRVerificationError(f"block '{block.label}' has unsupported terminator '{opcode}'")

    for label, targets in successors.items():
        for target in targets:
            if target not in block_map:
                raise IRVerificationError(f"block '{label}' branches to unknown block '{target}'")

    predecessors: dict[str, set[str]] = defaultdict(set)
    for source, targets in successors.items():
        for target in targets:
            predecessors[target].add(source)

    for block in function.blocks:
        expected_preds = predecessors.get(block.label, set())
        for instruction in block.instructions:
            if _opcode(instruction) != "phi":
                break
            incoming = list(getattr(instruction, "incoming"))
            actual_preds = [item.pred if isinstance(item, IncomingValue) else str(item[0]) for item in incoming]
            if len(actual_preds) != len(set(actual_preds)):
                raise IRVerificationError(
                    f"phi '{getattr(instruction, 'dest')}' in block '{block.label}' has duplicate predecessors"
                )
            if set(actual_preds) != expected_preds:
                raise IRVerificationError(
                    f"phi '{getattr(instruction, 'dest')}' in block '{block.label}' does not match CFG predecessors"
                )
            dest_type = getattr(instruction, "type", None)
            for item in incoming:
                value = item.value if isinstance(item, IncomingValue) else item[1]
                incoming_type = _operand_type(value, symbol_types)
                if (
                    incoming_type is not None
                    and dest_type is not None
                    and type_name(incoming_type) != type_name(dest_type)
                ):
                    raise IRVerificationError(
                        f"phi '{getattr(instruction, 'dest')}' in block '{block.label}' has mismatched incoming type"
                    )

    return function


def _verify_instruction(
    instruction: Any,
    *,
    function: Function,
    function_name: str,
    block_label: str,
    symbol_types: dict[str, Any],
    defined_names: set[str],
    ssa_mode: bool,
    allow_calls: bool,
    allow_param: bool,
) -> None:
    opcode = _opcode(instruction)

    if opcode == "param" and not allow_param:
        raise IRVerificationError(f"function '{function_name}' uses non-canonical 'param' in block '{block_label}'")

    if opcode in {"call", "fork"} and not allow_calls:
        raise IRVerificationError(f"function '{function_name}' uses disallowed '{opcode}' in block '{block_label}'")

    if opcode not in _VALUE_OPS and opcode not in {"store", "push", "param", "print", "fork", "join"}:
        raise IRVerificationError(f"block '{block_label}' uses unsupported opcode '{opcode}'")

    if opcode in _VALUE_OPS or opcode == "join":
        dest = getattr(instruction, "dest", None)
        result_type = getattr(instruction, "type", None)
        if not dest:
            raise IRVerificationError(f"opcode '{opcode}' in block '{block_label}' is missing a result name")
        if opcode != "call" or dest is not None:
            if result_type is None:
                raise IRVerificationError(f"opcode '{opcode}' in block '{block_label}' is missing a result type")
        if ssa_mode and dest in defined_names:
            raise IRVerificationError(f"SSA value '{dest}' is defined more than once")
        if isinstance(symbol_types.get(dest), StreamType) or symbol_types.get(dest) is _LOCAL_STREAM_OBJECT:
            raise IRVerificationError(f"stream object or endpoint '{dest}' cannot be assigned a scalar result")
        if isinstance(normalize_type(result_type), StreamType):
            raise IRVerificationError("stream endpoints must be parameters or local stream projections, not instruction results")
        if isinstance(normalize_type(result_type), TaskType):
            raise IRVerificationError("task handles can only be defined by fork")
        defined_names.add(dest)
        if result_type is not None:
            symbol_types[dest] = result_type

    if opcode in {"pop", "push"}:
        endpoint = getattr(instruction, "endpoint", None)
        direction = "in" if opcode == "pop" else "out"
        try:
            resolved = resolve_stream_endpoint(function, endpoint, direction)
        except ValueError as error:
            raise IRVerificationError(str(error)) from error
        if resolved is None:
            required_type = "istream<T>" if direction == "in" else "ostream<T>"
            raise IRVerificationError(f"{opcode} requires a named {required_type} endpoint in block '{block_label}'")
        _, endpoint_type = resolved
        if opcode == "pop":
            value_type = getattr(instruction, "type", None)
        else:
            value_type = _require_operand(getattr(instruction, "value", None), symbol_types, block_label, opcode)
        if value_type is None or type_name(value_type) != type_name(endpoint_type.element_type):
            raise IRVerificationError(f"{opcode} element type mismatch in block '{block_label}'; use an explicit scalar cast")
        return

    if opcode == "const":
        return
    if opcode in {"mov", "neg", "not"}:
        _require_operand(getattr(instruction, "value", None), symbol_types, block_label, opcode)
        return
    if opcode in {
        "add",
        "sub",
        "mul",
        "div",
        "mod",
        "and",
        "or",
        "xor",
        "shl",
        "shr",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
    }:
        lhs_type = _require_operand(getattr(instruction, "lhs", None), symbol_types, block_label, opcode)
        rhs_type = _require_operand(getattr(instruction, "rhs", None), symbol_types, block_label, opcode)
        if (
            opcode in _COMPARE_OPS
            and getattr(instruction, "type", None) is not None
            and type_name(getattr(instruction, "type")) != "i1"
        ):
            raise IRVerificationError(f"compare '{opcode}' in block '{block_label}' must produce i1")
        if opcode in {"shl", "shr"}:
            if lhs_type is not None and coerce_scalar_type(lhs_type) is None:
                raise IRVerificationError(
                    f"opcode '{opcode}' in block '{block_label}' requires a scalar left operand"
                )
            if rhs_type is not None and coerce_scalar_type(rhs_type) is None:
                raise IRVerificationError(
                    f"opcode '{opcode}' in block '{block_label}' requires a scalar shift amount"
                )
            return
        if (
            lhs_type is not None
            and rhs_type is not None
            and type_name(lhs_type) != type_name(rhs_type)
        ):
            raise IRVerificationError(
                f"opcode '{opcode}' in block '{block_label}' uses mismatched operand types"
            )
        return
    if opcode == "load":
        if isinstance(symbol_types.get(getattr(instruction, "array", None)), StreamType) or symbol_types.get(getattr(instruction, "array", None)) is _LOCAL_STREAM_OBJECT:
            raise IRVerificationError("stream endpoints cannot be indexed as memory")
        _require_operand(getattr(instruction, "index", None), symbol_types, block_label, opcode)
        return
    if opcode == "store":
        if isinstance(symbol_types.get(getattr(instruction, "array", None)), StreamType) or symbol_types.get(getattr(instruction, "array", None)) is _LOCAL_STREAM_OBJECT:
            raise IRVerificationError("stream endpoints cannot be indexed as memory")
        _require_operand(getattr(instruction, "index", None), symbol_types, block_label, opcode)
        _require_operand(getattr(instruction, "value", None), symbol_types, block_label, opcode)
        return
    if opcode == "phi":
        if not getattr(instruction, "incoming", None):
            raise IRVerificationError(f"phi '{getattr(instruction, 'dest')}' in block '{block_label}' has no inputs")
        return
    if opcode in {"call", "fork"}:
        for operand in getattr(instruction, "operands", []):
            _require_operand(operand, symbol_types, block_label, opcode)
        return
    if opcode == "join":
        return
    if opcode == "print":
        for operand in getattr(instruction, "operands", []):
            _require_operand(operand, symbol_types, block_label, opcode)
        return
    if opcode == "param":
        _require_operand(getattr(instruction, "value", None), symbol_types, block_label, opcode)


def _verify_return(terminator: Any, return_type: Any, symbol_types: dict[str, Any], block_label: str) -> None:
    value = getattr(terminator, "value", None)
    if value is None:
        raise IRVerificationError(f"ret in block '{block_label}' must return a value")
    operand_type = _operand_type(value, symbol_types)
    if operand_type is not None and type_name(operand_type) != type_name(return_type):
        raise IRVerificationError(
            f"ret in block '{block_label}' returns '{type_name(operand_type)}' but function expects '{type_name(return_type)}'"
        )


def _require_operand(operand: Any, symbol_types: dict[str, Any], block_label: str, opcode: str) -> Any:
    if operand is None:
        raise IRVerificationError(f"opcode '{opcode}' in block '{block_label}' is missing an operand")
    name = operand if isinstance(operand, str) else getattr(operand, "name", None)
    if opcode in {"call", "fork"} and symbol_types.get(name) is _LOCAL_STREAM_OBJECT:
        # A module-level check supplies the callee formal's required direction.
        return _LOCAL_STREAM_OBJECT
    operand_type = _operand_type(operand, symbol_types)
    if isinstance(operand_type, TaskType):
        raise IRVerificationError("task handles are join-only, not operand values")
    if isinstance(operand_type, StreamType) and opcode not in {"call", "fork"}:
        raise IRVerificationError(f"opcode '{opcode}' cannot use a stream endpoint as a scalar")
    return operand_type


def _operand_type(operand: Any, symbol_types: dict[str, Any]) -> Any | None:
    if isinstance(operand, Literal):
        return operand.type
    if isinstance(operand, (Parameter, Variable)):
        declared_type = symbol_types.get(operand.name)
        if declared_type is _LOCAL_STREAM_OBJECT:
            raise IRVerificationError(f"local stream '{operand.name}' requires pop, push, or a known stream parameter")
        if isinstance(declared_type, StreamType):
            if operand.type is not None and type_name(operand.type) != type_name(declared_type):
                raise IRVerificationError(f"stream endpoint '{operand.name}' has a mismatched operand type")
            return declared_type
        if isinstance(operand.type, StreamType):
            raise IRVerificationError(f"use of undefined stream endpoint '{operand.name}'")
        if operand.type is not None:
            return operand.type
        return symbol_types.get(operand.name)
    if isinstance(operand, bool):
        return "i1"
    if isinstance(operand, int):
        return None
    if isinstance(operand, str):
        if operand not in symbol_types:
            raise IRVerificationError(f"use of undefined value '{operand}'")
        if symbol_types[operand] is _LOCAL_STREAM_OBJECT:
            raise IRVerificationError(f"local stream '{operand}' requires pop, push, or a known stream parameter")
        return symbol_types[operand]
    name = getattr(operand, "name", None)
    if name is not None:
        if name not in symbol_types:
            raise IRVerificationError(f"use of undefined value '{name}'")
        return symbol_types[name]
    return getattr(operand, "type", None)


def _opcode(instruction: Any) -> str:
    opcode = getattr(instruction, "opcode", None)
    if not isinstance(opcode, str):
        raise IRVerificationError(f"instruction {instruction!r} is missing an opcode")
    return opcode


def _verify_task_structure(function: Function, reserved_names: set[str]) -> None:
    try:
        ordered_blocks = task_scope_blocks(function)
    except ValueError as error:
        raise IRVerificationError(str(error)) from error
    tasks = [op for block in ordered_blocks for op in block.instructions
             if _opcode(op) in {"fork", "join"}]
    if not tasks:
        return
    reserved_names |= {
        op.dest for block in function.blocks for op in block.instructions
        if isinstance(getattr(op, "dest", None), str)
    }
    forked: set[str] = set()
    task_types: dict[str, TaskType] = {}
    joined: set[str] = set()
    for op in tasks:
        handle = getattr(op, "handle", None)
        if not isinstance(handle, str) or not re.fullmatch(r"[A-Za-z_]\w*", handle):
            raise IRVerificationError("task handles must be statically named identifiers")
        if _opcode(op) == "fork":
            if not isinstance(getattr(op, "type", None), TaskType):
                raise IRVerificationError("fork requires a task<T> handle type")
            if handle in reserved_names or handle in forked:
                raise IRVerificationError(f"task handle '{handle}' is duplicated or conflicts with another symbol")
            forked.add(handle)
            task_types[handle] = op.type
        else:
            if handle not in forked:
                raise IRVerificationError(f"join '{handle}' has no preceding fork")
            if handle in joined:
                raise IRVerificationError(f"task '{handle}' is joined more than once")
            if getattr(op, "dest", None) is None or getattr(op, "type", None) is None:
                raise IRVerificationError("join requires a scalar result; void task joins are unsupported")
            if normalize_type(op.type) != task_types[handle].result_type:
                raise IRVerificationError(f"join '{handle}' result type does not match its task type")
            joined.add(handle)
    if forked != joined:
        raise IRVerificationError(f"forked tasks require exactly one join: {', '.join(sorted(forked - joined))}")
    for block in function.blocks:
        for op in [*block.instructions, block.terminator]:
            values = list(getattr(op, "operands", ()))
            values.extend(getattr(op, name, None) for name in ("value", "lhs", "rhs", "array", "index", "cond"))
            for value in values:
                name = value if isinstance(value, str) else getattr(value, "name", None)
                if name in forked:
                    raise IRVerificationError(f"task handle '{name}' is not a scalar or endpoint value")


def _verify_stream_calls_and_tasks(module: Module, external_signatures=None) -> None:
    functions = {function.name: function for function in module.functions}
    for symbol, signature in (external_signatures or {}).items():
        if (not isinstance(signature, Function) or signature.name != symbol or signature.blocks
                or signature.local_arrays or signature.local_streams):
            raise IRVerificationError("external signatures require matching bodyless function headers")
        if symbol in functions:
            raise IRVerificationError(f"external signature '{symbol}' conflicts with a source function")
        names = [parameter.name for parameter in signature.params]
        if len(set(names)) != len(names) or any(isinstance(parameter.type, TaskType) for parameter in signature.params):
            raise IRVerificationError("external signatures require unique parameters without task handles")
        functions[symbol] = signature
    for function in module.functions:
        endpoints = {param.name: param.type for param in function.params if isinstance(param.type, StreamType)}
        for name, spec in function.local_streams.items():
            endpoints[f"{name}.reader"] = StreamType("in", spec["element_type"])
            endpoints[f"{name}.writer"] = StreamType("out", spec["element_type"])
        symbols = {param.name: param.type for param in function.params} | endpoints
        symbols.update({name: _LOCAL_STREAM_OBJECT for name in function.local_streams})
        symbols.update({name: ArrayType(normalize_type(spec["element_type"]), spec["size"])
                        for name, spec in function.local_arrays.items()})
        symbols.update({op.dest: op.type for block in function.blocks for op in block.instructions
                        if getattr(op, "dest", None) is not None})
        forks: dict[str, Any] = {}
        delegated: dict[str, str] = {}
        for block in task_scope_blocks(function):
            for op in block.instructions:
                opcode = _opcode(op)
                if opcode in {"pop", "push"}:
                    resolved = resolve_stream_endpoint(function, op.endpoint, "in" if opcode == "pop" else "out")
                    if resolved is not None and resolved[0] in delegated:
                        raise IRVerificationError(f"endpoint '{resolved[0]}' is delegated until join '{delegated[resolved[0]]}'")
                if opcode == "join":
                    fork = forks[op.handle]
                    callee = functions[fork.callee]
                    if type_name(op.type) != type_name(callee.return_type):
                        raise IRVerificationError(f"join '{op.handle}' result type does not match '{callee.name}'")
                    delegated = {endpoint: owner for endpoint, owner in delegated.items() if owner != op.handle}
                    continue
                if opcode not in {"call", "fork"}:
                    continue
                callee = functions.get(op.callee)
                if opcode == "fork":
                    if callee is None:
                        raise IRVerificationError(f"fork requires a defined task function '{op.callee}'")
                    if op.type.result_type != callee.return_type:
                        raise IRVerificationError(f"fork '{op.handle}' task result type does not match '{callee.name}'")
                    forks[op.handle] = op
                actual_names = [value if isinstance(value, str) else getattr(value, "name", None) for value in op.operands]
                stream_arguments = []
                has_stream_argument = any(name in endpoints or name in function.local_streams for name in actual_names)
                if callee is None and any(name in function.local_streams for name in actual_names):
                    raise IRVerificationError(f"{opcode} to unknown function '{op.callee}' cannot infer a local stream direction")
                if callee is not None and (opcode == "fork" or has_stream_argument or any(isinstance(p.type, StreamType) for p in callee.params)):
                    if len(op.operands) != len(callee.params):
                        raise IRVerificationError(f"{opcode} to '{callee.name}' has mismatched argument count")
                    for actual, name, formal in zip(op.operands, actual_names, callee.params, strict=True):
                        if isinstance(formal.type, StreamType):
                            try:
                                resolved = resolve_stream_endpoint(function, name, formal.type.direction)
                            except ValueError as error:
                                raise IRVerificationError(str(error)) from error
                            if resolved is None or resolved[1] != formal.type:
                                raise IRVerificationError(f"{opcode} to '{callee.name}' requires a named endpoint of matching direction and element type")
                            if isinstance(actual, (Parameter, Variable)) and actual.type is not None and normalize_type(actual.type) != resolved[1]:
                                raise IRVerificationError(f"stream endpoint '{name}' has a mismatched operand type")
                            stream_arguments.append(resolved[0])
                        elif name in endpoints or name in function.local_streams:
                            raise IRVerificationError(f"{opcode} to '{callee.name}' cannot pass a stream endpoint as a scalar or memory object")
                        elif opcode == "fork" and type_name(_operand_type(actual, symbols)) != type_name(formal.type):
                            raise IRVerificationError(f"fork to '{callee.name}' has mismatched argument type; use an explicit cast")
                else:
                    # Preserve already directional arguments to external calls;
                    # only a bare local object requires signature inference.
                    stream_arguments = [name for name in actual_names if name in endpoints]
                if len(stream_arguments) != len(set(stream_arguments)):
                    raise IRVerificationError(f"{opcode} to '{op.callee}' aliases a stream endpoint")
                for endpoint in stream_arguments:
                    if endpoint in delegated:
                        raise IRVerificationError(f"endpoint '{endpoint}' is delegated until join '{delegated[endpoint]}'")
                if opcode == "fork":
                    delegated.update({endpoint: op.handle for endpoint in stream_arguments})
