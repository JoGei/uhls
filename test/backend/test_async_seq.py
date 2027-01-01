from __future__ import annotations

import copy
import json
import unittest
from textwrap import dedent

from uhls.backend.hls.alloc import dummy_executability_graph
from uhls.backend.hls.sched.hierarchy import modular_predecessors
from uhls.backend.hls.uhir import (
    format_uhir, lower_alloc_to_sched, lower_module_to_seq,
    lower_seq_to_alloc, parse_uhir,
)
from uhls.middleend.uir import BranchOp, Block, parse_module, verify_module


_PROGRAM = dedent("""
    func parent(memory:u32[2]) -> u32
    local q:stream<u32> depth=1
    block entry:
        before:u32 = load memory[0:u32]
        worker:task<u32> = fork child(q, before)
        after:u32 = load memory[1:u32]
        push q, after
        result:u32 = join worker
        store memory[0:u32], result
        ret before

    func child(input:istream<u32>, bias:u32) -> u32
    block entry:
        value:u32 = pop input
        result:u32 = add value, bias
        ret result
""")


def _seq():
    module = verify_module(parse_module(_PROGRAM), require_ssa=True)
    return lower_module_to_seq(module, top="parent")


def _allocated():
    return lower_seq_to_alloc(_seq(), executability_graph=dummy_executability_graph())


def _named(region, name):
    node_id = next(mapping.node_id for mapping in region.mappings if mapping.source_id == name)
    return next(node for node in region.nodes if node.id == node_id)


class AsyncSequencingTests(unittest.TestCase):
    def test_fork_posts_without_waiting_for_child_and_join_orders_effects(self):
        scheduled = lower_alloc_to_sched(_allocated())
        parent = scheduled.get_region("proc_parent")
        source = next(node for node in parent.nodes if node.attributes.get("role") == "source")
        self.assertEqual(json.loads(source.attributes["local_streams"]),
                         {"q": {"element_type": "u32", "depth": 1}})
        call = next(node for node in parent.nodes if node.opcode == "call")
        join = _named(parent, "result")
        before, after = _named(parent, "before"), _named(parent, "after")
        push = next(node for node in parent.nodes if node.opcode == "push")
        store = next(node for node in parent.nodes if node.opcode == "store")
        ret = next(node for node in parent.nodes if node.opcode == "ret")
        predecessors = modular_predecessors(parent)
        self.assertIs(call.attributes["async_fork"], True)
        self.assertEqual(join.attributes["async_join"], call.id)
        self.assertEqual(join.operands, (call.id,))
        self.assertIn(before.id, predecessors[call.id])
        self.assertIn(before.id, predecessors[after.id])
        self.assertNotIn(call.id, predecessors[after.id])
        self.assertNotIn(call.id, predecessors[push.id])
        self.assertIn(call.id, predecessors[join.id])
        self.assertIn(push.id, predecessors[join.id])
        self.assertIn(join.id, predecessors[store.id])
        self.assertIn(join.id, predecessors[ret.id])
        self.assertEqual(format_uhir(parse_uhir(format_uhir(scheduled))), format_uhir(scheduled))

    def test_saved_effect_trace_restores_fork_and_join_dependencies(self):
        allocated = parse_uhir(format_uhir(_allocated()))
        parent = allocated.get_region("proc_parent")
        parent.edges.clear()
        scheduled = lower_alloc_to_sched(allocated)
        parent = scheduled.get_region("proc_parent")
        call = next(node for node in parent.nodes if node.opcode == "call")
        join = _named(parent, "result")
        before, after = _named(parent, "before"), _named(parent, "after")
        push = next(node for node in parent.nodes if node.opcode == "push")
        store = next(node for node in parent.nodes if node.opcode == "store")
        ret = next(node for node in parent.nodes if node.opcode == "ret")
        predecessors = modular_predecessors(parent)
        self.assertIn(before.id, predecessors[call.id])
        self.assertIn(before.id, predecessors[after.id])
        self.assertNotIn(call.id, predecessors[after.id])
        self.assertIn(call.id, predecessors[join.id])
        self.assertIn(push.id, predecessors[join.id])
        self.assertIn(join.id, predecessors[store.id])
        self.assertIn(join.id, predecessors[ret.id])

    def test_saved_fork_join_contract_cannot_be_bypassed(self):
        allocated = _allocated()
        for mutation, message in (
            ("missing_join", "exactly one join"),
            ("wrong_handle", "matching earlier scalar fork"),
            ("wrong_type", "matching earlier scalar fork"),
            ("early_join", "matching earlier scalar fork"),
            ("leaked_result", "consumed only by its join"),
            ("false_flag", "unique handle"),
            ("hidden_join", "matching earlier scalar fork"),
        ):
            with self.subTest(mutation=mutation):
                design = copy.deepcopy(allocated)
                parent = design.get_region("proc_parent")
                call = next(node for node in parent.nodes if node.opcode == "call")
                join = _named(parent, "result")
                source = next(node for node in parent.nodes if node.attributes.get("role") == "source")
                if mutation == "missing_join":
                    del join.attributes["async_join"]
                    del join.attributes["task_handle"]
                elif mutation == "wrong_handle":
                    join.attributes["task_handle"] = "different"
                elif mutation == "wrong_type":
                    join.result_type = "u16"
                    store = next(node for node in parent.nodes if node.opcode == "store")
                    store.operands = (*store.operands[:2], "0:u32")
                elif mutation == "early_join":
                    order = list(source.attributes["effect_order"])
                    order.remove(join.id)
                    order.insert(0, join.id)
                    source.attributes["effect_order"] = tuple(order)
                elif mutation == "leaked_result":
                    next(node for node in parent.nodes if node.opcode == "ret").operands = (call.id,)
                elif mutation == "false_flag":
                    call.attributes["async_fork"] = False
                else:
                    join.attributes["role"] = "sink"
                with self.assertRaisesRegex(ValueError, message):
                    lower_alloc_to_sched(design)

    def test_explicit_task_result_type_is_checked_before_scalar_lowering(self):
        module = parse_module(_PROGRAM.replace("worker:task<u32>", "worker:task<u16>"))
        with self.assertRaisesRegex(ValueError, "task result type must match child return type"):
            lower_module_to_seq(module, top="parent")
        seq = _seq()
        call = next(node for node in seq.get_region("proc_parent").nodes if node.opcode == "call")
        self.assertEqual(call.result_type, "u32")
        self.assertFalse(any("task<" in (node.result_type or "")
                             for region in seq.regions for node in region.nodes))

    def test_task_control_scope_and_unjoined_source_are_diagnosed(self):
        module = parse_module(_PROGRAM)
        parent = module.functions[0]
        entry = parent.blocks[0]
        parent.blocks.append(Block("exit", [], entry.terminator))
        entry.terminator = BranchOp("exit")
        with self.assertRaisesRegex(ValueError, "one straight-line basic block"):
            lower_module_to_seq(module, top="parent")
        module = parse_module(_PROGRAM)
        block = module.functions[0].blocks[0]
        block.instructions = [instruction for instruction in block.instructions if instruction.opcode != "join"]
        with self.assertRaisesRegex(ValueError, "exactly one join"):
            lower_module_to_seq(module, top="parent")


if __name__ == "__main__":
    unittest.main()
