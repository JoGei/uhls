"""Lower the µC AST into canonical µIR."""

from __future__ import annotations

from dataclasses import dataclass, field

from uhls.middleend.uir import (
    ArrayType,
    BinaryOp,
    Block,
    BranchOp,
    CallOp,
    CompareOp,
    CondBranchOp,
    ConstOp,
    Function,
    Literal,
    LoadOp,
    Module,
    Parameter,
    PrintOp,
    ReturnOp,
    ScalarType,
    StoreOp,
    PopOp,
    StreamType,
    PushOp,
    UnaryOp,
    Variable,
    type_name,
)

from . import ast
from .parser import parse_program
from .sema import FunctionInfo, ProgramInfo, analyze_program, lowerable_type
from .ssa import to_uir_function

_UNARY_OP_MAP = {"-": "neg", "~": "not"}
_BINARY_OP_MAP = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "%": "mod",
    "&": "and",
    "|": "or",
    "^": "xor",
    "<<": "shl",
    ">>": "shr",
}
_COMPARE_OP_MAP = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne"}


@dataclass
class _BlockBuilder:
    label: str
    instructions: list[object] = field(default_factory=list)
    terminator: object | None = None

    def build(self) -> Block:
        return Block(self.label, list(self.instructions), self.terminator)


@dataclass
class _FunctionLowerer:
    function: ast.FunctionDef
    info: FunctionInfo
    temp_counter: int = 0
    block_counter: int = 0
    blocks: list[_BlockBuilder] = field(default_factory=list)
    local_array_symbols: dict[str, str] = field(default_factory=dict)
    local_arrays: dict[str, dict[str, object]] = field(default_factory=dict)

    def lower(self) -> Function:
        self.collect_local_arrays(self.function.body)
        entry = self.new_block("entry")
        current = self.lower_block(self.function.body, entry)
        if current is not None and current.terminator is None:
            raise ValueError(f"function '{self.function.name}' does not end in return")

        params = [
            Parameter(param.name, self.info.resolved_types[id(param.type)])
            for param in self.function.params
        ]
        return Function(
            name=self.function.name,
            params=params,
            blocks=[block.build() for block in self.blocks],
            return_type=self.info.return_type,
            entry="entry",
            local_arrays=dict(self.local_arrays),
        )

    def lower_block(self, block: ast.Block, current: _BlockBuilder | None) -> _BlockBuilder | None:
        active = current
        for statement in block.statements:
            if active is None:
                break
            active = self.lower_statement(statement, active)
        return active

    def lower_statement(self, statement: ast.Stmt, current: _BlockBuilder) -> _BlockBuilder | None:
        if isinstance(statement, ast.Block):
            return self.lower_block(statement, current)

        if isinstance(statement, ast.Decl):
            if not statement.type.is_array and statement.init is not None:
                value = self.lower_expr(statement.init, current)
                declared_type = self.info.symbols[statement.name]
                value = self.coerce_value(value, declared_type, current)
                self.assign_scalar(statement.name, value, declared_type, current)
                return current
            if statement.type.is_array and isinstance(statement.init, ast.ArrayLiteral):
                array_name = self.resolve_array_name(statement.name)
                array_type = self.info.symbols[statement.name]
                assert isinstance(array_type, ArrayType)
                # Brace initialization covers the complete object each time the
                # declaration executes, including inside a loop or branch.
                # A bare local declaration itself does not initialize storage.
                elements = self.info.array_initializers[statement.name]
                assert array_type.extent is not None
                index_type = "u32" if len(self.info.array_shapes[statement.name]) > 1 else "i32"
                for index in range(array_type.extent):
                    element = elements.get(index)
                    value = Literal(0, array_type.element_type) if element is None else self.coerce_value(
                        self.lower_expr(element, current), array_type.element_type, current,
                    )
                    current.instructions.append(StoreOp(array_name, Literal(index, index_type), value))
            return current

        if isinstance(statement, ast.Assign):
            value = self.lower_expr(statement.value, current)
            self.assign_scalar(statement.target, value, self.info.symbols[statement.target], current)
            return current

        if isinstance(statement, ast.ArrayAssign):
            index = self.lower_array_index(statement.target, statement.indices, current)
            value = self.lower_expr(statement.value, current)
            array_type = self.info.symbols[statement.target]
            assert isinstance(array_type, ArrayType)
            value = self.coerce_value(value, array_type.element_type, current)
            current.instructions.append(StoreOp(self.resolve_array_name(statement.target), index, value))
            return current

        if isinstance(statement, ast.Return):
            value = self.lower_expr(statement.value, current)
            value = self.coerce_value(value, self.info.return_type, current)
            current.terminator = ReturnOp(value)
            return None

        if isinstance(statement, ast.ExprStmt):
            if isinstance(statement.expr, ast.CallExpr) and statement.expr.callee == "uhls_stream_write":
                endpoint, value = statement.expr.args
                assert isinstance(endpoint, ast.VarRef)
                current.instructions.append(PushOp(endpoint.name, self.lower_expr(value, current)))
                return current
            if isinstance(statement.expr, ast.CallExpr) and statement.expr.callee == "uhls_printf":
                self.lower_printf(statement.expr, current)
                return current
            self.lower_expr(statement.expr, current)
            return current

        if isinstance(statement, ast.If):
            condition = self.lower_condition(statement.condition, current)
            then_block = self.new_block("if_then")
            else_block = self.new_block("if_else")
            merge_block = self.new_block("if_end")
            current.terminator = CondBranchOp(condition, then_block.label, else_block.label)

            then_end = self.lower_block(statement.then_branch, then_block)
            if then_end is not None and then_end.terminator is None:
                then_end.terminator = BranchOp(merge_block.label)

            else_branch = statement.else_branch or ast.Block()
            else_end = self.lower_block(else_branch, else_block)
            if else_end is not None and else_end.terminator is None:
                else_end.terminator = BranchOp(merge_block.label)

            if then_end is None and else_end is None:
                return None
            return merge_block

        if isinstance(statement, ast.For):
            self.lower_statement(statement.init, current)
            header = self.new_block("for_header")
            body = self.new_block("for_body")
            latch = self.new_block("for_latch")
            exit_block = self.new_block("for_exit")
            current.terminator = BranchOp(header.label)

            condition = self.lower_condition(statement.condition, header)
            header.terminator = CondBranchOp(condition, body.label, exit_block.label)

            body_end = self.lower_block(statement.body, body)
            if body_end is not None and body_end.terminator is None:
                body_end.terminator = BranchOp(latch.label)

            if latch.terminator is None:
                self.lower_statement(statement.step, latch)
                latch.terminator = BranchOp(header.label)
            return exit_block

        raise ValueError(f"unsupported statement {statement!r}")

    def lower_condition(self, expr: ast.Expr, current: _BlockBuilder) -> object:
        value = self.lower_expr(expr, current)
        value_type = self.info.expr_types[id(expr)]
        if type_name(value_type) == "i1":
            return value
        # µC permits scalar integer conditions; canonical µIR branches use i1.
        # Comparing against a matching-width zero preserves every source bit.
        temp = self.new_temp()
        current.instructions.append(CompareOp("ne", temp, value, Literal(0, value_type)))
        return Variable(temp, "i1")

    def lower_expr(self, expr: ast.Expr, current: _BlockBuilder) -> object:
        if isinstance(expr, ast.SizeofExpr):
            return Literal(self.info.sizeof_values[id(expr)], "u32")
        if isinstance(expr, ast.IntegerLiteral):
            return Literal(expr.value, self.info.expr_types[id(expr)])
        if isinstance(expr, ast.BoolLiteral):
            return Literal(1 if expr.value else 0, "i1")
        if isinstance(expr, ast.VarRef):
            return Variable(expr.name, self.info.expr_types[id(expr)])
        if isinstance(expr, ast.ArrayRef):
            index = self.lower_array_index(expr.name, expr.indices, current)
            target_type = self.info.expr_types[id(expr)]
            temp = self.new_temp()
            current.instructions.append(LoadOp(temp, target_type, self.resolve_array_name(expr.name), index))
            return Variable(temp, target_type)
        if isinstance(expr, ast.CallExpr):
            if expr.callee == "uhls_stream_read":
                endpoint = expr.args[0]
                assert isinstance(endpoint, ast.VarRef)
                result_type = self.info.expr_types[id(expr)]
                temp = self.new_temp()
                current.instructions.append(PopOp(temp, result_type, endpoint.name))
                return Variable(temp, result_type)
            operands: list[object] = []
            signature = self.info.signatures[expr.callee]
            for arg, param_type in zip(expr.args, signature.param_types, strict=True):
                if isinstance(param_type, StreamType):
                    assert isinstance(arg, ast.VarRef)
                    operands.append(Variable(arg.name, param_type))
                    continue
                if isinstance(param_type, ArrayType):
                    assert isinstance(arg, ast.VarRef)
                    operands.append(Variable(self.resolve_array_name(arg.name), param_type))
                    continue
                operands.append(self.coerce_value(self.lower_expr(arg, current), param_type, current))
            result_type = self.info.expr_types[id(expr)]
            temp = self.new_temp()
            current.instructions.append(CallOp(expr.callee, operands, dest=temp, type=result_type))
            return Variable(temp, result_type)
        if isinstance(expr, ast.CastExpr):
            value = self.lower_expr(expr.value, current)
            result_type = self.info.expr_types[id(expr)]
            return self.coerce_value(value, result_type, current)
        if isinstance(expr, ast.UnaryExpr):
            operand = self.lower_expr(expr.operand, current)
            result_type = self.info.expr_types[id(expr)]
            temp = self.new_temp()
            if expr.op == "!":
                operand_type = self.info.expr_types[id(expr.operand)]
                current.instructions.append(CompareOp("eq", temp, operand, Literal(0, operand_type)))
            else:
                opcode = _UNARY_OP_MAP[expr.op]
                current.instructions.append(UnaryOp(opcode, temp, result_type, operand))
            return Variable(temp, result_type)
        if isinstance(expr, ast.BinaryExpr):
            lhs = self.lower_expr(expr.lhs, current)
            rhs = self.lower_expr(expr.rhs, current)
            result_type = self.info.expr_types[id(expr)]
            temp = self.new_temp()
            if expr.op in _COMPARE_OP_MAP:
                lhs_type = self.info.expr_types[id(expr.lhs)]
                rhs_type = self.info.expr_types[id(expr.rhs)]
                if type_name(lhs_type) != type_name(rhs_type):
                    rhs = self.coerce_value(rhs, lhs_type, current)
                current.instructions.append(CompareOp(_COMPARE_OP_MAP[expr.op], temp, lhs, rhs))
            else:
                if expr.op not in {"<<", ">>"}:
                    lhs = self.coerce_value(lhs, result_type, current)
                    rhs = self.coerce_value(rhs, result_type, current)
                current.instructions.append(BinaryOp(_BINARY_OP_MAP[expr.op], temp, result_type, lhs, rhs))
            return Variable(temp, result_type)
        raise ValueError(f"unsupported expression {expr!r}")

    def lower_array_index(self, name: str, indices: tuple[ast.Expr, ...], current: _BlockBuilder) -> object:
        if len(indices) == 1 and type_name(self.info.expr_types[id(indices[0])]) != "i1":
            return self.lower_expr(indices[0], current)
        # Widen before computing strides: a valid u8 row index can select a
        # flat element beyond 255. Each source index is evaluated exactly once.
        offset = None
        for dimension, expr in zip(self.info.array_shapes[name], indices, strict=True):
            index = self.coerce_value(self.lower_expr(expr, current), "u32", current)
            if type_name(self.info.expr_types[id(expr)]) == "i1":
                if isinstance(index, Literal):
                    index = Literal(index.value & 1, "u32")
                else:
                    boolean = self.new_temp()
                    current.instructions.append(BinaryOp("and", boolean, "u32", index, Literal(1, "u32")))
                    index = Variable(boolean, "u32")
            if offset is None:
                offset = index
                continue
            if isinstance(offset, Literal) and isinstance(index, Literal):
                offset = Literal(offset.value * dimension + index.value, "u32")
                continue
            product = self.new_temp()
            current.instructions.append(BinaryOp("mul", product, "u32", offset, Literal(dimension, "u32")))
            total = self.new_temp()
            current.instructions.append(BinaryOp("add", total, "u32", Variable(product, "u32"), index))
            offset = Variable(total, "u32")
        assert offset is not None
        return offset

    def assign_scalar(self, target: str, value: object, target_type: object, current: _BlockBuilder) -> None:
        if isinstance(value, Literal):
            current.instructions.append(ConstOp(target, target_type, value.value))
            return
        if isinstance(value, Variable) and value.name == target:
            return
        current.instructions.append(UnaryOp("mov", target, target_type, value))

    def coerce_value(self, value: object, target_type: object, current: _BlockBuilder) -> object:
        if type_name(getattr(value, "type", None)) == type_name(target_type):
            return value
        if isinstance(value, Literal):
            # Interpret the source width before changing its type. In particular,
            # widening (u8)257 must preserve the preceding truncation to one.
            source_type = value.type
            assert isinstance(source_type, ScalarType)
            bits = value.value % (1 << source_type.width)
            if source_type.signed and bits >= 1 << (source_type.width - 1):
                bits -= 1 << source_type.width
            return Literal(bits, target_type)
        temp = self.new_temp()
        current.instructions.append(UnaryOp("mov", temp, target_type, value))
        return Variable(temp, target_type)

    def collect_local_arrays(self, block: ast.Block) -> None:
        for statement in block.statements:
            if isinstance(statement, ast.Block):
                self.collect_local_arrays(statement)
                continue
            if isinstance(statement, ast.If):
                self.collect_local_arrays(statement.then_branch)
                if statement.else_branch is not None:
                    self.collect_local_arrays(statement.else_branch)
                continue
            if isinstance(statement, ast.For):
                self.collect_local_arrays(statement.body)
                continue
            if not isinstance(statement, ast.Decl) or not statement.type.is_array:
                continue
            lowered_type = self.info.symbols[statement.name]
            assert isinstance(lowered_type, ArrayType)
            lowered_name = f"{self.function.name}${statement.name}"
            self.local_array_symbols[statement.name] = lowered_name
            self.local_arrays[lowered_name] = {
                "size": lowered_type.extent,
                "element_type": lowered_type.element_type,
            }

    def resolve_array_name(self, name: str) -> str:
        return self.local_array_symbols.get(name, name)

    def lower_printf(self, expr: ast.CallExpr, current: _BlockBuilder) -> None:
        assert isinstance(expr.args[0], ast.StringLiteral)
        operands = [self.lower_expr(arg, current) for arg in expr.args[1:]]
        current.instructions.append(PrintOp(expr.args[0].value, operands))

    def new_temp(self) -> str:
        name = f"t{self.temp_counter}"
        self.temp_counter += 1
        return name

    def new_block(self, prefix: str) -> _BlockBuilder:
        label = prefix if prefix == "entry" and not self.blocks else f"{prefix}_{self.block_counter}"
        self.block_counter += 1
        block = _BlockBuilder(label)
        self.blocks.append(block)
        return block


def _lower_function_plain(function: ast.FunctionDef, info: ProgramInfo | None = None) -> Function:
    """Lower one µC function to pre-SSA frontend IR."""
    program = ast.Program([function])
    program_info = info or analyze_program(program)
    return _FunctionLowerer(function, program_info.functions[function.name]).lower()


def lower_program(program: ast.Program, info: ProgramInfo | None = None) -> Module:
    """Lower one full µC translation unit to canonical µIR."""
    program_info = info or analyze_program(program)
    return Module(functions=[lower_function(function, program_info) for function in program.functions])


def lower_function(function: ast.FunctionDef, info: ProgramInfo | None = None) -> Function:
    """Lower one µC function to canonical µIR."""
    return to_uir_function(_lower_function_plain(function, info))


def lower_source_to_uir(source: str) -> Module:
    """Parse, analyze, and lower one µC source string."""
    program = parse_program(source)
    return lower_program(program)
