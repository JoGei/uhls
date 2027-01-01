"""Finite invocation-handle lifetimes around a canonical pretest loop."""

from __future__ import annotations


def task_scope_blocks(function):
    """Return structural execution order for supported task-bearing functions.

    Forks execute once in the entry block. Joins execute once either there or
    at the sole exit, allowing an early join to remain a diagnosable deadlock.
    A loop body may execute repeatedly but cannot create or consume handles.
    Scalar loop/bound semantics are validated by the ordinary IR/backend rules.
    """
    blocks = function.block_map()
    task_blocks = [block for block in function.blocks
                   if any(getattr(op, "opcode", None) in {"fork", "join"} for op in block.instructions)]
    if not task_blocks:
        return list(function.blocks)

    def reject():
        raise ValueError("fork/join require one straight-line basic block ending in return or one canonical pretest loop with tasks outside its body")

    entry = blocks.get(function.entry)
    if entry is None or entry.terminator is None or len(blocks) != len(function.blocks):
        reject()
    if len(blocks) == 1:
        if entry.terminator.opcode != "ret":
            reject()
        return [entry]
    if entry.terminator.opcode != "br":
        reject()
    header = blocks.get(entry.terminator.target)
    if header is None or header is entry or getattr(header.terminator, "opcode", None) != "cbr":
        reject()
    condition = header.terminator
    # This first task scope uses the canonical true-body / false-exit form.
    exit_block = blocks.get(condition.false_target)
    if exit_block is None or exit_block is entry or exit_block is header or getattr(exit_block.terminator, "opcode", None) != "ret":
        reject()
    ordered = [entry, header]
    visited = {entry.label, header.label, exit_block.label}
    label = condition.true_target
    while label != header.label:
        block = blocks.get(label)
        if block is None or label in visited or getattr(block.terminator, "opcode", None) != "br":
            reject()
        visited.add(label)
        ordered.append(block)
        label = block.terminator.target
    if len(ordered) == 2 or visited != set(blocks):
        reject()
    for block in ordered[1:]:
        if any(getattr(op, "opcode", None) in {"fork", "join"} for op in block.instructions):
            reject()
    if any(getattr(op, "opcode", None) == "fork" for op in exit_block.instructions):
        reject()
    return [*ordered, exit_block]
