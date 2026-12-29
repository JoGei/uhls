"""Invocation handles live once across canonical retained loop iterations."""

from copy import deepcopy
import unittest

from uhls.middleend.uir import BranchOp, CondBranchOp, parse_module, pretty, verify_module
from uhls.middleend.uir.tasks import task_scope_blocks
from test.regression.stream_memory_loops.cases import cases


class TaskLoopScopeTests(unittest.TestCase):
    def test_normal_and_early_join_lifetimes_ignore_block_declaration_order(self):
        for name, case in cases().items():
            with self.subTest(case=name):
                module = parse_module(case.source)
                parent = module.functions[0]
                parent.blocks.reverse()
                verify_module(module, require_ssa=True)
                self.assertEqual([block.label for block in task_scope_blocks(parent)],
                                 ["entry", "header", "body", "latch", "exit"])
                text = pretty(module)
                self.assertEqual(pretty(verify_module(parse_module(text), require_ssa=True)), text)

    def test_repeated_skipped_or_conditional_task_lifetimes_are_rejected(self):
        original = parse_module(cases()["four"].source)
        for label in ("fork in body", "join in body", "fork in exit", "conditional entry", "backedge to entry", "skip exit"):
            with self.subTest(mutation=label):
                module = deepcopy(original)
                blocks = module.functions[0].block_map()
                if label.startswith("fork in"):
                    fork = blocks["entry"].instructions.pop(0)
                    blocks["body" if label.endswith("body") else "exit"].instructions.insert(0, fork)
                elif label == "join in body":
                    blocks["body"].instructions.append(blocks["exit"].instructions.pop(0))
                elif label == "conditional entry":
                    blocks["entry"].terminator = CondBranchOp("1:i1", "header", "exit")
                elif label == "backedge to entry":
                    blocks["latch"].terminator = BranchOp("entry")
                else:
                    blocks["body"].terminator = BranchOp("exit")
                with self.assertRaisesRegex(ValueError, "canonical pretest loop"):
                    verify_module(module, require_ssa=True)

    def test_delegation_remains_active_inside_loop_even_when_exit_is_declared_first(self):
        source = cases()["four"].source.replace("    value:u32 = load memory[index]", "    stolen:u32 = pop q.reader\n    value:u32 = load memory[index]")
        module = parse_module(source)
        module.functions[0].blocks.reverse()
        with self.assertRaisesRegex(ValueError, "delegated until join"):
            verify_module(module, require_ssa=True)


if __name__ == "__main__":
    unittest.main()
