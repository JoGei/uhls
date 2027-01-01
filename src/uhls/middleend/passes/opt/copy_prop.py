"""Copy propagation for canonical µhLS IR."""

from __future__ import annotations

from copy import deepcopy

from uhls.middleend.uir import (
    BinaryOp,
    Block,
    BranchOp,
    CallOp,
    ForkOp,
    CompareOp,
    CondBranchOp,
    ConstOp,
    Function,
    IncomingValue,
    LoadOp,
    Module,
    ParamOp,
    PhiOp,
    PrintOp,
    ReturnOp,
    StoreOp,
    PushOp,
    UnaryOp,
    Variable,
)
from uhls.middleend.passes.util.pass_manager import function_or_module_pass


def copy_prop_function(function: Function) -> Function:
    """Propagate SSA copies produced by ``mov`` instructions."""
    result = deepcopy(function)
    replacements = _collect_copy_replacements(result)
    rewritten_blocks: list[Block] = []

    for block in result.blocks:
        new_instructions: list[object] = []
        for instruction in block.instructions:
            rewritten = _rewrite_instruction_operands(instruction, replacements)
            new_instructions.append(rewritten)

        rewritten_blocks.append(
            Block(
                label=block.label,
                instructions=new_instructions,
                terminator=_rewrite_terminator_operands(block.terminator, replacements),
            )
        )
    result = Function(
        name=result.name,
        params=deepcopy(result.params),
        blocks=rewritten_blocks,
        return_type=result.return_type,
        entry=result.entry,
        local_arrays=deepcopy(result.local_arrays),
        local_streams=deepcopy(result.local_streams),
    )
    return result


def _collect_copy_replacements(function: Function) -> dict[str, str]:
    raw: dict[str, str] = {}
    for block in function.blocks:
        for instruction in block.instructions:
            if not isinstance(instruction, UnaryOp) or instruction.opcode != "mov":
                continue
            source = _copy_source_name(instruction.value)
            if source is None:
                continue
            raw[instruction.dest] = source
    return {dest: _rewrite_name(source, raw) for dest, source in raw.items()}


def copy_prop_module(module: Module) -> Module:
    """Propagate SSA copies from every function in one module."""
    result = deepcopy(module)
    result.functions = [copy_prop_function(function) for function in result.functions]
    return result


def CopyPropPass():
    """Return a pass-manager compatible copy-propagation pass wrapper."""
    return function_or_module_pass("copy_prop", copy_prop_function, copy_prop_module)


def _rewrite_instruction_operands(instruction: object, replacements: dict[str, str]) -> object:
    if isinstance(instruction, ConstOp):
        return deepcopy(instruction)
    if isinstance(instruction, UnaryOp):
        return UnaryOp(
            instruction.opcode,
            instruction.dest,
            instruction.type,
            _rewrite_operand(instruction.value, replacements),
        )
    if isinstance(instruction, BinaryOp):
        return BinaryOp(
            instruction.opcode,
            instruction.dest,
            instruction.type,
            _rewrite_operand(instruction.lhs, replacements),
            _rewrite_operand(instruction.rhs, replacements),
        )
    if isinstance(instruction, CompareOp):
        return CompareOp(
            instruction.opcode,
            instruction.dest,
            _rewrite_operand(instruction.lhs, replacements),
            _rewrite_operand(instruction.rhs, replacements),
        )
    if isinstance(instruction, LoadOp):
        return LoadOp(
            instruction.dest,
            instruction.type,
            instruction.array,
            _rewrite_operand(instruction.index, replacements),
        )
    if isinstance(instruction, StoreOp):
        return StoreOp(
            instruction.array,
            _rewrite_operand(instruction.index, replacements),
            _rewrite_operand(instruction.value, replacements),
        )
    if isinstance(instruction, PhiOp):
        return PhiOp(
            instruction.dest,
            instruction.type,
            [
                IncomingValue(incoming.pred, _rewrite_operand(incoming.value, replacements))
                for incoming in instruction.incoming
            ],
        )
    if isinstance(instruction, PushOp):
        return PushOp(instruction.endpoint, _rewrite_operand(instruction.value, replacements))
    if isinstance(instruction, ForkOp):
        return ForkOp(instruction.handle, instruction.type, instruction.callee,
                        [_rewrite_operand(value, replacements) for value in instruction.operands])
    if isinstance(instruction, CallOp):
        return CallOp(
            instruction.callee,
            [_rewrite_operand(operand, replacements) for operand in instruction.operands],
            dest=instruction.dest,
            type=instruction.type,
            arg_count=instruction.arg_count,
        )
    if isinstance(instruction, PrintOp):
        return PrintOp(instruction.format, [_rewrite_operand(operand, replacements) for operand in instruction.operands])
    if isinstance(instruction, ParamOp):
        return ParamOp(instruction.index, _rewrite_operand(instruction.value, replacements))
    return deepcopy(instruction)


def _rewrite_terminator_operands(terminator: object, replacements: dict[str, str]) -> object:
    if isinstance(terminator, BranchOp):
        return deepcopy(terminator)
    if isinstance(terminator, CondBranchOp):
        return CondBranchOp(
            _rewrite_operand(terminator.cond, replacements),
            terminator.true_target,
            terminator.false_target,
        )
    if isinstance(terminator, ReturnOp):
        if terminator.value is None:
            return ReturnOp()
        return ReturnOp(_rewrite_operand(terminator.value, replacements))
    return deepcopy(terminator)


def _rewrite_operand(operand: object, replacements: dict[str, str]) -> object:
    if isinstance(operand, Variable):
        return Variable(_rewrite_name(operand.name, replacements), operand.type)
    if isinstance(operand, str):
        return _rewrite_name(operand, replacements)
    return operand


def _copy_source_name(value: object) -> str | None:
    if isinstance(value, Variable):
        return value.name
    if isinstance(value, str):
        return value
    return None


def _rewrite_name(name: str, replacements: dict[str, str]) -> str:
    current = name
    while current in replacements:
        current = replacements[current]
    return current
