"""Reference behavior for a retained memory producer and stream consumer."""

from __future__ import annotations

import unittest

from uhls.interpreter import ExecutionState, InterpreterError, run_uir
from uhls.middleend.uir import parse_module, pretty, verify_module

from test.regression.stream_memory_loops.cases import PAYLOADS, cases


class StreamMemoryLoopReferenceTests(unittest.TestCase):
    def test_roundtrip_retains_two_loops_and_one_task_lifetime(self):
        for case in cases().values():
            with self.subTest(case=case.name):
                module = verify_module(parse_module(case.source), require_ssa=True)
                formatted = pretty(module)
                restored = verify_module(parse_module(formatted), require_ssa=True)
                self.assertEqual(pretty(restored), formatted)
                parent, child = restored.functions
                self.assertEqual(set(parent.local_streams), {"q"})
                for function in (parent, child):
                    blocks = function.block_map()
                    self.assertEqual(set(blocks), {"entry", "header", "body", "latch", "exit"})
                    self.assertEqual(blocks["header"].terminator.opcode, "cbr")
                    self.assertEqual(blocks["latch"].terminator.opcode, "br")
                parent_blocks = parent.block_map()
                self.assertEqual([op.opcode for op in parent_blocks["body"].instructions], ["load", "push"])
                self.assertEqual([op.opcode for op in child.block_map()["body"].instructions], ["pop", "add"])
                operations = [op.opcode for block in parent.blocks for op in block.instructions]
                for opcode in ("fork", "join", "load", "push"):
                    self.assertEqual(operations.count(opcode), 1)
                join_block = "entry" if case.failure == "early_join" else "exit"
                self.assertIn("join", [op.opcode for op in parent_blocks[join_block].instructions])

    def _check_transfers(self, case, state, values):
        expected = list(values[:case.expected_load_count])
        loads = [event for event in state.trace if event.opcode == "load"]
        self.assertEqual([event.detail for event in loads],
                         [f"value = memory[{index}] -> {value}" for index, value in enumerate(expected)])
        for operation, function in (("push", "memory_loop"), ("pop", "consume")):
            transfers = [item for item in state.stream_transfers if item["operation"] == operation]
            self.assertEqual([item["value"] for item in transfers], expected)
            self.assertTrue(all(item["function"] == function for item in transfers))
        self.assertTrue(all(0 <= item["occupancy"] <= item["depth"] == 1 for item in state.stream_transfers))
        self.assertEqual(state.memory.snapshot()["memory"], list(values))

    def test_zero_one_four_memory_results_and_repeated_activations(self):
        for name in ("zero", "one", "four"):
            case = cases()[name]
            module = verify_module(parse_module(case.source), require_ssa=True)
            for values in PAYLOADS:
                with self.subTest(case=name, values=values):
                    original = list(values)
                    result = run_uir(module.functions[0], {}, arrays={"memory": original},
                                     module=module, trace=True)
                    self.assertEqual(result.return_value, sum(values[:case.bound]) & 0xFFFFFFFF)
                    self.assertEqual(original, list(values))
                    self._check_transfers(case, result.state, values)
                    calls = [event.opcode for event in result.state.trace if event.kind == "call"]
                    self.assertEqual(calls, ["fork", "join"])
                    decisions = [event.detail for event in result.state.trace
                                 if event.kind == "branch" and event.block == "header"]
                    self.assertEqual(decisions.count("1 -> body"), 2 * case.bound)
                    self.assertEqual(decisions.count("0 -> exit"), 2)

    def test_underfeeding_and_early_join_stop_at_the_expected_memory_prefix(self):
        for name in ("underfed", "early_join"):
            with self.subTest(case=name):
                case = cases()[name]
                module = verify_module(parse_module(case.source), require_ssa=True)
                state = ExecutionState(trace_enabled=True)
                with self.assertRaisesRegex(InterpreterError, "stream/task deadlock") as caught:
                    run_uir(module.functions[0], {}, arrays={"memory": PAYLOADS[0]},
                            module=module, state=state, trace=True)
                self.assertIn("join worker waits", str(caught.exception))
                self.assertIn("pop input waits", str(caught.exception))
                self.assertIn("occupancy=0/1", str(caught.exception))
                self.assertFalse(state.returned)
                self._check_transfers(case, state, PAYLOADS[0])


if __name__ == "__main__":
    unittest.main()
