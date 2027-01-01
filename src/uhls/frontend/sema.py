"""Semantic checks for the small µC frontend."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod

from uhls.middleend.uir import ArrayType, ScalarType, StreamType, type_name
from uhls.utils.graph import assert_acyclic

from . import ast

_TYPE_MAP = {
    "bool": ScalarType("i1"),
    "int8_t": ScalarType("i8"),
    "int16_t": ScalarType("i16"),
    "int32_t": ScalarType("i32"),
    "uint8_t": ScalarType("u8"),
    "uint16_t": ScalarType("u16"),
    "uint32_t": ScalarType("u32"),
}
_ARITHMETIC_OPS = {"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"}
_COMPARE_OPS = {"<", "<=", ">", ">=", "==", "!="}


class SemanticError(ValueError):
    """Raised when a µC program violates the supported subset."""


@dataclass
class FunctionInfo:
    """Typed information derived for one function."""

    symbols: dict[str, object] = field(default_factory=dict)
    expr_types: dict[int, ScalarType] = field(default_factory=dict)
    local_arrays: dict[str, ArrayType] = field(default_factory=dict)
    array_shapes: dict[str, tuple[int, ...]] = field(default_factory=dict)
    array_initializers: dict[str, dict[int, ast.Expr]] = field(default_factory=dict)
    array_parameters: set[str] = field(default_factory=set)
    incomplete_arrays: set[str] = field(default_factory=set)
    resolved_types: dict[int, object] = field(default_factory=dict)
    sizeof_values: dict[int, int] = field(default_factory=dict)
    unevaluated: int = 0
    parameter_type_context: bool = False
    called_functions: set[str] = field(default_factory=set)
    return_type: ScalarType | None = None
    signatures: dict[str, "FunctionSignature"] = field(default_factory=dict)


@dataclass(frozen=True)
class FunctionSignature:
    """Callable signature information for one source function."""

    return_type: ScalarType
    param_types: tuple[object, ...]
    param_shapes: tuple[tuple[int, ...], ...]


@dataclass
class ProgramInfo:
    """Typed information derived for a full program."""

    functions: dict[str, FunctionInfo] = field(default_factory=dict)
    signatures: dict[str, FunctionSignature] = field(default_factory=dict)

    def expr_type(self, expr: ast.Expr, function_name: str) -> ScalarType:
        """Return the inferred scalar type of ``expr`` in ``function_name``."""
        return self.functions[function_name].expr_types[id(expr)]


def _base_type(type_ref: ast.TypeRef) -> ScalarType | StreamType:
    for prefix, direction in (("uhls_stream_reader_", "in"), ("uhls_stream_writer_", "out")):
        if type_ref.name.startswith(prefix):
            if type_ref.is_array:
                raise SemanticError("stream endpoints cannot be arrays")
            try:
                return StreamType(direction, type_ref.name[len(prefix):])
            except ValueError as exc:
                raise SemanticError(f"unsupported stream type '{type_ref.name}'") from exc
    try:
        scalar = _TYPE_MAP[type_ref.name]
    except KeyError as exc:
        raise SemanticError(f"unsupported source type '{type_ref.name}'") from exc
    return scalar


def lowerable_type(type_ref: ast.TypeRef) -> ScalarType | ArrayType | StreamType:
    """Resolve a type whose dimensions need no function-local symbols."""
    return _resolve_type(type_ref, "<type>", FunctionInfo())[0]


def _resolve_type(type_ref: ast.TypeRef, function_name: str, info: FunctionInfo,
                  initializer: ast.Expr | None = None, name: str = "<type>") -> tuple[object, tuple[int, ...]]:
    base = _base_type(type_ref)
    if not type_ref.is_array:
        info.resolved_types[id(type_ref)] = base
        return base, ()
    dimensions: list[int | None] = []
    for position, expression in enumerate(type_ref.shape):
        if expression is None:
            if position != 0:
                raise SemanticError("only the outermost local array dimension may be omitted")
            dimensions.append(None)
            continue
        value = expression if type(expression) is int else _constant_value(expression, function_name, info)[0]
        if not 1 <= value <= 0xffffffff:
            raise SemanticError("array sizes must be positive and within the u32 address limit (0xffffffff)")
        dimensions.append(value)
    if dimensions[0] is None:
        if not isinstance(initializer, ast.ArrayLiteral) or not initializer.elements:
            raise SemanticError("an omitted outer array dimension requires a nonempty local brace initializer")
        _, inferred = _initializer_layout(initializer, tuple(dimensions), name)
        dimensions[0] = inferred
    shape = tuple(dimensions)
    extent = prod(shape)
    if extent > 0xffffffff:
        raise SemanticError("array element count exceeds the u32 address limit (0xffffffff)")
    result = ArrayType(base, extent)
    info.resolved_types[id(type_ref)] = result
    return result, shape


def analyze_program(program: ast.Program) -> ProgramInfo:
    """Analyze all functions in one program."""
    info = ProgramInfo()
    seen: set[str] = set()
    for function in program.functions:
        if function.name in {"uhls_stream_read", "uhls_stream_write"}:
            raise SemanticError(f"function name '{function.name}' is reserved for a stream builtin")
        if function.name in seen:
            raise SemanticError(f"duplicate function '{function.name}'")
        seen.add(function.name)
        info.signatures[function.name] = _function_signature(function)
    for function in program.functions:
        info.functions[function.name] = analyze_function(function, info.signatures)
    _reject_recursive_calls(info)
    return info


def analyze_function(
    function: ast.FunctionDef,
    signatures: dict[str, FunctionSignature] | None = None,
) -> FunctionInfo:
    """Analyze one function definition."""
    signature = signatures[function.name] if signatures is not None else _function_signature(function)
    info = FunctionInfo(return_type=signature.return_type, signatures=signatures or {})
    info.resolved_types[id(function.return_type)] = signature.return_type
    for param, param_type, shape in zip(function.params, signature.param_types, signature.param_shapes, strict=True):
        _bind_symbol(info, param.name, param_type)
        info.resolved_types[id(param.type)] = param_type
        if shape:
            info.array_shapes[param.name] = shape
            info.array_parameters.add(param.name)

    _check_block(function.body, function.name, info)
    return info


def _check_block(block: ast.Block, function_name: str, info: FunctionInfo) -> None:
    for statement in block.statements:
        _check_statement(statement, function_name, info)


def _array_initializer(
    initializer: ast.ArrayLiteral, shape: tuple[int, ...], name: str,
) -> dict[int, ast.Expr]:
    return _initializer_layout(initializer, shape, name)[0]


def _initializer_layout(
    initializer: ast.ArrayLiteral, shape: tuple[int | None, ...], name: str,
) -> tuple[dict[int, ast.Expr], int]:
    """Place explicit expressions in row-major slots; omitted slots are zero.

    An explicit brace list bounds one subobject. Without braces a subarray
    consumes just enough items from its parent's list to fill its own slots.
    Keeping holes sparse avoids expanding large omitted tails during analysis.
    """
    slots: dict[int, ast.Expr] = {}

    def excess() -> None:
        raise SemanticError(f"array initializer for '{name}' has excess elements in a subobject")

    def scalar(item: ast.Expr, offset: int) -> None:
        if isinstance(item, ast.ArrayLiteral):
            if len(item.elements) > 1:
                excess()
            if item.elements:
                scalar(item.elements[0], offset)
        else:
            slots[offset] = item

    def consume(dimensions: tuple[int | None, ...], items: list[ast.Expr], cursor: int, offset: int) -> tuple[int, int]:
        stride = prod(dimensions[1:])
        used = 0
        for child in range(len(items) if dimensions[0] is None else dimensions[0]):
            if cursor == len(items):
                break
            child_offset = offset + child * stride
            used += 1
            item = items[cursor]
            if len(dimensions) == 1:
                scalar(item, child_offset)
                cursor += 1
            elif isinstance(item, ast.ArrayLiteral):
                end, _ = consume(dimensions[1:], item.elements, 0, child_offset)
                if end != len(item.elements):
                    excess()
                cursor += 1
            else:
                cursor, _ = consume(dimensions[1:], items, cursor, child_offset)
        return cursor, used

    end, used = consume(shape, initializer.elements, 0, 0)
    if end != len(initializer.elements):
        excess()
    return slots, used


def _check_array_indices(
    name: str, indices: tuple[ast.Expr, ...], function_name: str, info: FunctionInfo,
) -> None:
    rank = len(info.array_shapes[name])
    if len(indices) != rank:
        raise SemanticError(
            f"array '{name}' requires {rank} indices, got {len(indices)}; subarray views are unsupported"
        )
    for dimension, (index, extent) in enumerate(zip(indices, info.array_shapes[name], strict=True), 1):
        _check_scalar_expr(index, function_name, info)
        if info.unevaluated:
            continue
        value = _known_index_value(index, info)
        # A boolean index denotes its one bit, including signed i1 values.
        if value is not None and info.expr_types[id(index)].width == 1:
            value &= 1
        if value is not None and not 0 <= value < extent:
            raise SemanticError(
                f"array '{name}' dimension {dimension}: constant index {value} "
                f"is outside the valid range 0..{extent - 1}"
            )


def _known_index_value(expr: ast.Expr, info: FunctionInfo) -> int | None:
    """Evaluate pure indices with the widths assigned by expression checking.

    Unlike declaration bounds, ordinary integer operations wrap at their typed
    result width. Variables, memory reads and calls remain unknown; this is not
    constant propagation. Undefined shifts/division and uncertain computed-i1
    combinations are left unknown rather than introducing a runtime restriction.
    """
    scalar = info.expr_types[id(expr)]

    def normalized(value: int, target: ScalarType) -> int:
        value %= 1 << target.width
        if target.signed and value >= 1 << (target.width - 1):
            value -= 1 << target.width
        return value

    def literal_form(value: ast.Expr) -> bool:
        if isinstance(value, ast.CastExpr):
            return literal_form(value.value)
        return isinstance(value, (ast.IntegerLiteral, ast.BoolLiteral, ast.SizeofExpr))

    def operand(value: ast.Expr, target: ScalarType | None = None) -> int | None:
        known = _known_index_value(value, info)
        source = info.expr_types[id(value)]
        if known is None or target is None or source == target:
            return known
        # Predicate results are represented as 0/1 by the reference interpreter,
        # while i1 is signed in width conversions. Do not infer a wider value
        # for a computed predicate until that conversion has a uniform contract.
        if source.width == 1 and not literal_form(value):
            return None
        return normalized(known, target)

    if isinstance(expr, ast.IntegerLiteral):
        return normalized(expr.value, scalar)
    if isinstance(expr, ast.BoolLiteral):
        return normalized(int(expr.value), scalar)
    if isinstance(expr, ast.SizeofExpr):
        return info.sizeof_values[id(expr)]
    if isinstance(expr, ast.CastExpr):
        return operand(expr.value, scalar)
    if isinstance(expr, ast.UnaryExpr):
        value = operand(expr.operand)
        if value is None:
            return None
        if expr.op == "!":
            return int(not value)
        if expr.op == "-":
            return normalized(-value, scalar)
        if expr.op == "~":
            return normalized(~value, scalar)
    if isinstance(expr, ast.BinaryExpr):
        # Combining a computed predicate with another i1 operand also depends
        # on the reference model's 0/1 versus signed-i1 representation, even
        # without widening. Direct predicates as indices remain unambiguous.
        if any(info.expr_types[id(value)].width == 1 and not literal_form(value)
               for value in (expr.lhs, expr.rhs)):
            return None
        if expr.op in _COMPARE_OPS:
            left = operand(expr.lhs)
            right = operand(expr.rhs, info.expr_types[id(expr.lhs)])
        elif expr.op in {"<<", ">>"}:
            left, right = operand(expr.lhs), operand(expr.rhs)
        else:
            left, right = operand(expr.lhs, scalar), operand(expr.rhs, scalar)
        if left is None or right is None:
            return None
        if expr.op in _COMPARE_OPS:
            predicates = {"<": left < right, "<=": left <= right, ">": left > right,
                          ">=": left >= right, "==": left == right, "!=": left != right}
            return int(predicates[expr.op])
        if expr.op in {"<<", ">>"}:
            if not 0 <= right < info.expr_types[id(expr.lhs)].width:
                return None
            if expr.op == ">>" and not scalar.signed:
                left %= 1 << scalar.width
            return normalized(left << right if expr.op == "<<" else left >> right, scalar)
        if expr.op in {"/", "%"}:
            if right == 0:
                return None
            quotient = abs(left) // abs(right)
            if (left < 0) != (right < 0):
                quotient = -quotient
            return normalized(quotient if expr.op == "/" else left - quotient * right, scalar)
        operations = {"+": lambda: left + right, "-": lambda: left - right,
                      "*": lambda: left * right, "&": lambda: left & right,
                      "|": lambda: left | right, "^": lambda: left ^ right}
        if expr.op in operations:
            return normalized(operations[expr.op](), scalar)
    return None


def _sizeof_value(expr: ast.SizeofExpr, function_name: str, info: FunctionInfo) -> int:
    cached = info.sizeof_values.get(id(expr))
    if cached is not None:
        return cached
    operand = expr.operand
    info.unevaluated += 1
    try:
        if isinstance(operand, ast.TypeRef):
            value_type, shape = _resolve_type(operand, function_name, info)
        elif isinstance(operand, ast.VarRef):
            if operand.name not in info.symbols:
                raise SemanticError(f"use of undeclared symbol '{operand.name}'")
            value_type = info.symbols[operand.name]
            shape = info.array_shapes.get(operand.name, ())
            if shape and operand.name in info.array_parameters:
                raise SemanticError("sizeof directly on an array parameter is unsupported: µC has no parameter pointer representation")
            if operand.name in info.incomplete_arrays:
                raise SemanticError("sizeof requires a complete array type during its initializer")
        elif isinstance(operand, ast.ArrayRef):
            array_type = _require_array_symbol(info, operand.name)
            complete_shape = info.array_shapes[operand.name]
            if len(operand.indices) > len(complete_shape):
                raise SemanticError(f"array '{operand.name}' has too many indices in sizeof")
            for index in operand.indices:
                _check_scalar_expr(index, function_name, info)
            shape = complete_shape[len(operand.indices):]
            value_type = array_type.element_type
        else:
            value_type = _check_scalar_expr(operand, function_name, info)
            shape = ()
        element_type = value_type.element_type if isinstance(value_type, ArrayType) else value_type
        if not isinstance(element_type, ScalarType):
            raise SemanticError("sizeof supports scalar integers and fixed arrays, not stream endpoints")
        size = max(1, element_type.width // 8) * prod(shape)
        if size > 0xffffffff:
            raise SemanticError("sizeof byte count overflows u32 (0xffffffff)")
        info.sizeof_values[id(expr)] = size
        return size
    finally:
        info.unevaluated -= 1


def _constant_value(expr: ast.Expr, function_name: str, info: FunctionInfo) -> tuple[int, ScalarType]:
    """Evaluate bounded integer expressions; casts wrap, arithmetic does not.

    Values never grow beyond 32 bits except one bounded multiply/shift before
    its range check. Runtime variables and calls are not constant expressions.
    """
    def checked(value: int, scalar: ScalarType) -> tuple[int, ScalarType]:
        low = -(1 << (scalar.width - 1)) if scalar.signed and scalar.width != 1 else 0
        high = (1 << (scalar.width - (1 if scalar.signed and scalar.width != 1 else 0))) - 1
        if not low <= value <= high:
            raise SemanticError(f"constant expression arithmetic overflow for {scalar}")
        return value, scalar

    if isinstance(expr, ast.IntegerLiteral):
        if not 0 <= expr.value <= 0xffffffff:
            raise SemanticError("constant integer literal overflows the supported 32-bit range")
        return expr.value, ScalarType("i32" if expr.value <= 0x7fffffff else "u32")
    if isinstance(expr, ast.BoolLiteral):
        return int(expr.value), ScalarType("i1")
    if isinstance(expr, ast.SizeofExpr):
        return _sizeof_value(expr, function_name, info), ScalarType("u32")
    if isinstance(expr, ast.CastExpr):
        scalar = _base_type(expr.type)
        if expr.type.is_array or not isinstance(scalar, ScalarType):
            raise SemanticError("constant casts require a scalar integer type")
        value, _ = _constant_value(expr.value, function_name, info)
        value %= 1 << scalar.width
        if scalar.signed and scalar.width != 1 and value >= 1 << (scalar.width - 1):
            value -= 1 << scalar.width
        return value, scalar
    if isinstance(expr, ast.UnaryExpr):
        value, scalar = _constant_value(expr.operand, function_name, info)
        if expr.op == "!":
            return int(not value), ScalarType("i1")
        if expr.op == "-":
            if isinstance(expr.operand, ast.IntegerLiteral) and value <= 0x80000000:
                scalar = ScalarType("i32")
            return checked(-value, scalar)
        if expr.op == "~":
            bits = (~value) & ((1 << scalar.width) - 1)
            if scalar.signed and scalar.width != 1 and bits >= 1 << (scalar.width - 1):
                bits -= 1 << scalar.width
            return checked(bits, scalar)
    if isinstance(expr, ast.BinaryExpr):
        left, scalar = _constant_value(expr.lhs, function_name, info)
        right, right_type = _constant_value(expr.rhs, function_name, info)
        # Match µC's left-operand arithmetic width, with a contextual literal
        # on the left adopting the explicit right operand's type.
        if isinstance(expr.lhs, ast.IntegerLiteral) and not isinstance(expr.rhs, ast.IntegerLiteral):
            scalar = right_type
        checked(left, scalar)
        if expr.op not in {"<<", ">>"}:
            checked(right, scalar)
        if expr.op in _COMPARE_OPS:
            predicates = {"<": left < right, "<=": left <= right, ">": left > right,
                          ">=": left >= right, "==": left == right, "!=": left != right}
            return int(predicates[expr.op]), ScalarType("i1")
        if expr.op in {"<<", ">>"}:
            if not 0 <= right < scalar.width:
                raise SemanticError("constant shift count must be nonnegative and smaller than the operand width")
            if left < 0:
                raise SemanticError("constant shifts require a nonnegative left operand")
            return checked(left << right if expr.op == "<<" else left >> right, scalar)
        if expr.op in {"/", "%"}:
            if right == 0:
                raise SemanticError("division or remainder by zero in constant array expression")
            quotient = abs(left) // abs(right)
            if (left < 0) != (right < 0):
                quotient = -quotient
            checked(quotient, scalar)
            return checked(quotient if expr.op == "/" else left - quotient * right, scalar)
        operations = {"+": lambda: left + right, "-": lambda: left - right,
                      "*": lambda: left * right, "&": lambda: left & right,
                      "|": lambda: left | right, "^": lambda: left ^ right}
        if expr.op in operations:
            return checked(operations[expr.op](), scalar)
    raise SemanticError("array dimensions require constant integer expressions; variables, loads, and calls are unsupported")


def _check_statement(statement: ast.Stmt, function_name: str, info: FunctionInfo) -> None:
    if isinstance(statement, ast.Block):
        _check_block(statement, function_name, info)
        return

    if isinstance(statement, ast.Decl):
        declared_type, shape = _resolve_type(statement.type, function_name, info, statement.init, statement.name)
        if isinstance(declared_type, StreamType):
            raise SemanticError("stream endpoints must be function parameters; local stream declarations are unsupported")
        _bind_symbol(info, statement.name, declared_type)
        if isinstance(declared_type, ArrayType):
            info.local_arrays[statement.name] = declared_type
            info.array_shapes[statement.name] = shape
            if statement.init is not None:
                if not isinstance(statement.init, ast.ArrayLiteral):
                    raise SemanticError(f"array declaration '{statement.name}' requires a brace initializer")
                elements = _array_initializer(statement.init, shape, statement.name)
                info.array_initializers[statement.name] = elements
                if statement.type.omitted_outer:
                    info.incomplete_arrays.add(statement.name)
                try:
                    for element in elements.values():
                        _check_assignment_type(declared_type.element_type, element, function_name, info)
                finally:
                    info.incomplete_arrays.discard(statement.name)
            return
        if statement.init is not None:
            _check_assignment_type(declared_type, statement.init, function_name, info)
        return

    if isinstance(statement, ast.Assign):
        target_type = _require_scalar_symbol(info, statement.target)
        _check_assignment_type(target_type, statement.value, function_name, info)
        return

    if isinstance(statement, ast.ArrayAssign):
        array_type = _require_array_symbol(info, statement.target)
        _check_array_indices(statement.target, statement.indices, function_name, info)
        _check_assignment_type(array_type.element_type, statement.value, function_name, info)
        return

    if isinstance(statement, ast.If):
        _check_scalar_expr(statement.condition, function_name, info)
        _check_block(statement.then_branch, function_name, info)
        if statement.else_branch is not None:
            _check_block(statement.else_branch, function_name, info)
        return

    if isinstance(statement, ast.For):
        if not isinstance(statement.init, ast.Assign) or not isinstance(statement.step, ast.Assign):
            raise SemanticError("for-loop init and step must be simple assignments")
        _require_scalar_symbol(info, statement.init.target)
        _require_scalar_symbol(info, statement.step.target)
        _check_statement(statement.init, function_name, info)
        _check_scalar_expr(statement.condition, function_name, info)
        _check_statement(statement.step, function_name, info)
        _check_block(statement.body, function_name, info)
        return

    if isinstance(statement, ast.Return):
        assert info.return_type is not None
        _check_assignment_type(info.return_type, statement.value, function_name, info)
        return

    if isinstance(statement, ast.ExprStmt):
        if isinstance(statement.expr, ast.CallExpr) and statement.expr.callee == "uhls_stream_write":
            expr = statement.expr
            endpoint = _stream_builtin_endpoint(expr, "out", 2, info)
            value = expr.args[1]
            value_type = _check_scalar_expr(
                value, function_name, info,
                expected_type=endpoint.element_type if isinstance(value, ast.IntegerLiteral) else None,
            )
            if type_name(value_type) != type_name(endpoint.element_type):
                raise SemanticError("stream write value must exactly match the endpoint element type; use an explicit cast")
            return
        if isinstance(statement.expr, ast.CallExpr) and statement.expr.callee == "uhls_printf":
            _check_uhls_printf(statement.expr, function_name, info)
            return
        _check_scalar_expr(statement.expr, function_name, info)
        return

    raise SemanticError(f"unsupported statement node {statement!r}")


def _check_assignment_type(
    target_type: ScalarType,
    value: ast.Expr,
    function_name: str,
    info: FunctionInfo,
) -> None:
    expr_type = _check_scalar_expr(value, function_name, info, expected_type=target_type)
    if type_name(expr_type) == "i1" and type_name(target_type) != "i1":
        return
    if type_name(target_type) == "i1" and type_name(expr_type) != "i1":
        return


def _check_scalar_expr(
    expr: ast.Expr,
    function_name: str,
    info: FunctionInfo,
    expected_type: ScalarType | None = None,
) -> ScalarType:
    cached = info.expr_types.get(id(expr))
    if cached is not None:
        if expected_type is not None and isinstance(expr, ast.IntegerLiteral):
            info.expr_types[id(expr)] = expected_type
            return expected_type
        return cached

    if isinstance(expr, ast.IntegerLiteral):
        result = expected_type or ScalarType("i32")
    elif isinstance(expr, ast.BoolLiteral):
        result = ScalarType("i1")
    elif isinstance(expr, ast.SizeofExpr):
        _sizeof_value(expr, function_name, info)
        result = ScalarType("u32")
    elif isinstance(expr, ast.VarRef):
        result = _require_scalar_symbol(info, expr.name)
    elif isinstance(expr, ast.ArrayRef):
        array_type = _require_array_symbol(info, expr.name)
        _check_array_indices(expr.name, expr.indices, function_name, info)
        result = array_type.element_type
    elif isinstance(expr, ast.CallExpr):
        if info.parameter_type_context:
            raise SemanticError("sizeof calls in parameter bounds are unsupported; use a fixed scalar type or a prior parameter")
        if expr.callee == "uhls_printf":
            raise SemanticError("uhls_printf may only be used as a statement")
        if expr.callee == "uhls_stream_write":
            raise SemanticError("uhls_stream_write may only be used as a statement")
        if expr.callee == "uhls_stream_read":
            result = _stream_builtin_endpoint(expr, "in", 1, info).element_type
            info.expr_types[id(expr)] = result
            return result
        try:
            signature = info.signatures[expr.callee]
        except KeyError as exc:
            raise SemanticError(f"call to undeclared function '{expr.callee}'") from exc

        if len(expr.args) != len(signature.param_types):
            raise SemanticError(
                f"call to '{expr.callee}' expects {len(signature.param_types)} arguments, got {len(expr.args)}"
            )
        delegated_streams: set[str] = set()
        for arg, param_type, param_shape in zip(expr.args, signature.param_types, signature.param_shapes, strict=True):
            if isinstance(param_type, StreamType):
                if not isinstance(arg, ast.VarRef) or info.symbols.get(arg.name) != param_type:
                    raise SemanticError(f"stream parameter to '{expr.callee}' requires a named endpoint of exactly matching direction and element type")
                if arg.name in delegated_streams:
                    raise SemanticError(f"call to '{expr.callee}' aliases stream endpoint '{arg.name}'")
                delegated_streams.add(arg.name)
                continue
            if isinstance(param_type, ArrayType):
                if not isinstance(arg, ast.VarRef):
                    raise SemanticError(f"array parameter to '{expr.callee}' must be passed by name")
                actual_type = _require_array_symbol(info, arg.name)
                actual_shape = info.array_shapes[arg.name]
                if actual_type.element_type != param_type.element_type or actual_shape != param_shape:
                    raise SemanticError(
                        f"array argument '{arg.name}' to '{expr.callee}' requires exactly matching "
                        f"element type and shape: expected {param_type.element_type}{param_shape}, "
                        f"got {actual_type.element_type}{actual_shape}"
                    )
                continue
            _check_scalar_expr(arg, function_name, info, expected_type=param_type)
        if not info.unevaluated:
            info.called_functions.add(expr.callee)
        result = signature.return_type
    elif isinstance(expr, ast.CastExpr):
        result = lowerable_type(expr.type)
        if not isinstance(result, ScalarType):
            raise SemanticError("explicit casts require a scalar type")
        _check_scalar_expr(expr.value, function_name, info)
    elif isinstance(expr, ast.StringLiteral | ast.ArrayLiteral):
        raise SemanticError(f"unsupported expression node {expr!r}")
    elif isinstance(expr, ast.UnaryExpr):
        operand_type = _check_scalar_expr(
            expr.operand,
            function_name,
            info,
            expected_type=None if expr.op == "!" else expected_type,
        )
        result = ScalarType("i1") if expr.op == "!" else operand_type
    elif isinstance(expr, ast.BinaryExpr):
        if expr.op in _COMPARE_OPS:
            lhs_type = _check_scalar_expr(expr.lhs, function_name, info)
            rhs_type = _check_scalar_expr(expr.rhs, function_name, info, expected_type=lhs_type)
            if type_name(lhs_type) != type_name(rhs_type) and isinstance(expr.lhs, ast.IntegerLiteral):
                lhs_type = _check_scalar_expr(expr.lhs, function_name, info, expected_type=rhs_type)
            result = ScalarType("i1")
        elif expr.op in _ARITHMETIC_OPS:
            operand_type = expected_type if expected_type is not None and type_name(expected_type) != "i1" else None
            lhs_type = _check_scalar_expr(expr.lhs, function_name, info, expected_type=operand_type)
            rhs_type = _check_scalar_expr(
                expr.rhs,
                function_name,
                info,
                expected_type=operand_type or lhs_type,
            )
            if type_name(lhs_type) != type_name(rhs_type) and isinstance(expr.lhs, ast.IntegerLiteral):
                lhs_type = _check_scalar_expr(
                    expr.lhs,
                    function_name,
                    info,
                    expected_type=rhs_type,
                )
            result = operand_type or lhs_type
        else:
            raise SemanticError(f"unsupported binary operator '{expr.op}'")
    else:
        raise SemanticError(f"unsupported expression node {expr!r}")

    info.expr_types[id(expr)] = result
    return result


def _bind_symbol(info: FunctionInfo, name: str, symbol_type: object) -> None:
    if name in info.symbols:
        raise SemanticError(f"duplicate declaration of '{name}'")
    info.symbols[name] = symbol_type


def _require_scalar_symbol(info: FunctionInfo, name: str) -> ScalarType:
    try:
        symbol_type = info.symbols[name]
    except KeyError as exc:
        raise SemanticError(f"use of undeclared symbol '{name}'") from exc
    if isinstance(symbol_type, ArrayType):
        raise SemanticError(f"symbol '{name}' is an array, not a scalar")
    if isinstance(symbol_type, StreamType):
        raise SemanticError(f"symbol '{name}' is a stream endpoint, not a scalar")
    return symbol_type


def _require_array_symbol(info: FunctionInfo, name: str) -> ArrayType:
    try:
        symbol_type = info.symbols[name]
    except KeyError as exc:
        raise SemanticError(f"use of undeclared symbol '{name}'") from exc
    if not isinstance(symbol_type, ArrayType):
        raise SemanticError(f"symbol '{name}' is not an array")
    return symbol_type


def _check_uhls_printf(expr: ast.CallExpr, function_name: str, info: FunctionInfo) -> None:
    if not expr.args:
        raise SemanticError("uhls_printf requires a format string")
    if not isinstance(expr.args[0], ast.StringLiteral):
        raise SemanticError("uhls_printf requires a string literal as its first argument")
    for arg in expr.args[1:]:
        _check_scalar_expr(arg, function_name, info)


def _function_signature(function: ast.FunctionDef) -> FunctionSignature:
    return_type = lowerable_type(function.return_type)
    if not isinstance(return_type, ScalarType):
        raise SemanticError(f"function '{function.name}' must return a scalar type")
    info = FunctionInfo(parameter_type_context=True)
    param_types, param_shapes = [], []
    for param in function.params:
        param_type, shape = _resolve_type(param.type, function.name, info)
        _bind_symbol(info, param.name, param_type)
        if shape:
            info.array_shapes[param.name] = shape
            info.array_parameters.add(param.name)
        param_types.append(param_type)
        param_shapes.append(shape)
    return FunctionSignature(return_type, tuple(param_types), tuple(param_shapes))


def _stream_builtin_endpoint(
    expr: ast.CallExpr, direction: str, arity: int, info: FunctionInfo,
) -> StreamType:
    if len(expr.args) != arity:
        raise SemanticError(f"{expr.callee} expects {arity} arguments, got {len(expr.args)}")
    endpoint = expr.args[0]
    if not isinstance(endpoint, ast.VarRef):
        raise SemanticError(f"{expr.callee} requires a named stream endpoint")
    endpoint_type = info.symbols.get(endpoint.name)
    if not isinstance(endpoint_type, StreamType) or endpoint_type.direction != direction:
        role = "reader" if direction == "in" else "writer"
        raise SemanticError(f"{expr.callee} requires a stream {role} endpoint")
    return endpoint_type


def _reject_recursive_calls(program_info: ProgramInfo) -> None:
    edges = {
        function_name: {
            callee for callee in info.called_functions if callee in program_info.functions
        }
        for function_name, info in program_info.functions.items()
    }
    assert_acyclic(
        edges,
        lambda function_name: edges[function_name],
        cycle_error=lambda function_name: SemanticError(
            f"recursive cycle involving '{function_name}' is not supported"
        ),
    )
