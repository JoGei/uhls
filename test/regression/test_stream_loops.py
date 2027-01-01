"""Reference semantics for the planned retained stream-loop hardware regression."""

from __future__ import annotations

import unittest

from uhls.interpreter import ExecutionState, InterpreterError, run_uir
from uhls.middleend.uir import parse_module, pretty, verify_module

from test.regression.stream_loops.cases import PARAMETERS, cases


PAYLOADS = (
    (7, 3, 11, 5),
    (5, 11, 3, 7),
    (0xFFFFFFFF, 2, 0xFFFFFFF0, 17),
    (0, 0, 0, 0),
)


class StreamLoopReferenceTests(unittest.TestCase):
    def test_variants_roundtrip_with_one_retained_child_loop(self):
        for name, case in cases().items():
            with self.subTest(case=name):
                module = verify_module(parse_module(case.source), require_ssa=True)
                formatted = pretty(module)
                restored = verify_module(parse_module(formatted), require_ssa=True)
                self.assertEqual(pretty(restored), formatted)
                parent, child = restored.functions
                self.assertEqual(len(parent.blocks), 1)
                self.assertEqual(set(parent.local_streams), {"q"})
                parent_ops = [op.opcode for op in parent.blocks[0].instructions]
                self.assertEqual(parent_ops.count("fork"), 1)
                self.assertEqual(parent_ops.count("join"), 1)
                self.assertEqual(parent_ops.count("push"), case.push_count)
                self.assertLess(parent_ops.index("fork"), parent_ops.index("join"))
                if case.push_count:
                    if case.failure == "early_join":
                        self.assertLess(parent_ops.index("join"), parent_ops.index("push"))
                    else:
                        self.assertLess(max(i for i, op in enumerate(parent_ops) if op == "push"),
                                        parent_ops.index("join"))
                blocks = child.block_map()
                self.assertEqual(set(blocks), {"entry", "header", "body", "latch", "exit"})
                self.assertEqual([op.opcode for op in blocks["header"].instructions], ["phi", "phi", "lt"])
                self.assertEqual([op.opcode for op in blocks["body"].instructions], ["pop", "add"])
                self.assertEqual([op.opcode for op in blocks["latch"].instructions], ["add"])
                self.assertEqual(blocks["header"].terminator.opcode, "cbr")
                self.assertEqual(blocks["latch"].terminator.opcode, "br")
                self.assertEqual(blocks["exit"].terminator.opcode, "ret")

    def test_results_fifo_order_and_repeated_reference_activations(self):
        for name in ("zero", "one", "four"):
            case = cases()[name]
            module = verify_module(parse_module(case.source), require_ssa=True)
            # Reuse the parsed program, with fresh activation-local storage on
            # each run. These are reference executions, not RTL reset checks.
            for values in PAYLOADS:
                with self.subTest(case=name, values=values):
                    result = run_uir(module.functions[0], dict(zip(PARAMETERS, values)),
                                     module=module, trace=True)
                    expected = list(values[:case.bound])
                    self.assertEqual(result.return_value, sum(expected) & 0xFFFFFFFF)
                    transfers = result.state.stream_transfers
                    for operation, function in (("push", "consumer_loop"), ("pop", "consume")):
                        accepted = [item for item in transfers if item["operation"] == operation]
                        self.assertEqual([item["value"] for item in accepted], expected)
                        self.assertTrue(all(item["function"] == function for item in accepted))
                    self.assertEqual(len(transfers), 2 * case.bound)
                    self.assertTrue(all(0 <= item["occupancy"] <= item["depth"] == 1 for item in transfers))
                    if transfers:
                        self.assertEqual(len({item["stream"] for item in transfers}), 1)
                        self.assertEqual(transfers[-1]["occupancy"], 0)
                    trace = result.state.trace
                    self.assertEqual([event.opcode for event in trace if event.kind == "call"], ["fork", "join"])
                    decisions = [event.detail for event in trace
                                 if event.kind == "branch" and event.block == "header"]
                    self.assertEqual(decisions, ["1 -> body"] * case.bound + ["0 -> exit"])

    def test_underfed_child_and_early_join_report_blocked_participants(self):
        for name in ("underfed", "early_join"):
            with self.subTest(case=name):
                case = cases()[name]
                module = verify_module(parse_module(case.source), require_ssa=True)
                state = ExecutionState()
                with self.assertRaisesRegex(InterpreterError, "stream/task deadlock") as caught:
                    run_uir(module.functions[0], dict(zip(PARAMETERS, PAYLOADS[0])), module=module, state=state)
                diagnostic = str(caught.exception)
                self.assertIn("join worker waits", diagnostic)
                self.assertIn("pop input waits", diagnostic)
                self.assertIn("occupancy=0/1", diagnostic)
                expected = list(PAYLOADS[0][:3]) if name == "underfed" else []
                for operation in ("push", "pop"):
                    self.assertEqual([item["value"] for item in state.stream_transfers
                                      if item["operation"] == operation], expected)
                self.assertFalse(state.returned)


if __name__ == "__main__":
    unittest.main()
