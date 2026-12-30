"""Interpreter acceptance for a retained two-input/one-output stream loop.

These are source semantics tests, not RTL, callable-package, or SPIN coverage.
"""

from __future__ import annotations

from collections import deque
import re
import unittest

from uhls.interpreter import ExecutionState, InterpreterError, run_uir
from uhls.middleend.uir import format_module, parse_module, verify_module

from test.regression.stream_join.cases import PAYLOADS, SENTINELS, cases


class StreamJoinInterpreterTests(unittest.TestCase):
    def _module(self, case):
        module = verify_module(parse_module(case.source), require_ssa=True)
        text = format_module(module)
        parsed = verify_module(parse_module(text), require_ssa=True)
        self.assertEqual(format_module(parsed), text)
        return parsed

    def test_fixture_scope_retains_one_child_loop_and_unrolled_parent(self):
        for case in cases().values():
            with self.subTest(case=case.name):
                module = self._module(case)
                parent, child = module.functions
                self.assertEqual(len(parent.blocks), 1)
                self.assertEqual(set(parent.local_streams), {"A", "B", "C"})
                self.assertEqual([str(parameter.type) for parameter in child.params],
                                 ["istream<u32>", "istream<u32>", "ostream<u32>"])
                # The acceptance fixture must not silently unroll the child:
                # its sole decision is the literal-bounded iteration header.
                branches = [block for block in child.blocks if block.terminator.opcode == "cbr"]
                self.assertEqual([block.label for block in branches], ["header"])
                self.assertIn(case.bound, (0, 1, 4))

    def _execute(self, case, left_values, right_values):
        module = self._module(case)
        left, right, output = list(left_values), list(right_values), list(SENTINELS)
        state = ExecutionState(trace_enabled=True)
        arrays = {"left": left, "right": right, "destination": output}
        if case.expected_completion:
            result = run_uir(module.functions[0], module=module, arrays=arrays, state=state)
            self.assertEqual(result.return_value, case.bound)
            self.assertTrue(state.returned)
        else:
            with self.assertRaisesRegex(InterpreterError, "stream/task deadlock") as caught:
                run_uir(module.functions[0], module=module, arrays=arrays, state=state)
            message = str(caught.exception)
            self.assertFalse(state.returned)
            self.assertIsNone(state.return_value)
            self.assertFalse(any(event.opcode == "join" for event in state.trace))
            waits = {
                "underfed_b": ("pop C waits", "pop B waits", "occupancy=0/1"),
                "input_order": ("push B waits", "pop A waits", "occupancy=1/1", "occupancy=0/1"),
                "output_full": ("push A waits", "push C waits", "occupancy=1/1"),
            }
            for expected in waits[case.failure]:
                self.assertIn(expected, message)
        memory = state.memory.snapshot()
        self.assertEqual(memory["left"], list(left_values))
        self.assertEqual(memory["right"], list(right_values))
        values = case.output_values(left, right)
        self.assertEqual(memory["destination"], list(values[:case.accepted.stores]) + list(SENTINELS[case.accepted.stores:]))
        self._check_transfers(case, state, left, right, values)
        self._check_memory(case, state, left, right, values)
        return state

    def _check_transfers(self, case, state, left, right, values):
        expected_values = {"A": left, "B": right, "C": values}
        queues = {port: deque() for port in "ABC"}
        accepted = {(port, op): [] for port in "ABC" for op in ("push", "pop")}
        parent_events, child_events = [], []
        previous_step = -1
        for transfer in state.stream_transfers:
            port = transfer["stream"].rsplit(".", 1)[1]
            op, value = transfer["operation"], transfer["value"]
            self.assertGreater(transfer["step"], previous_step)
            previous_step = transfer["step"]
            accepted[port, op].append(value)
            queue = queues[port]
            if op == "push":
                self.assertLess(len(queue), case.depths["ABC".index(port)])
                queue.append(value)
            else:
                self.assertTrue(queue, "pop fabricated a token")
                self.assertEqual(value, queue.popleft(), "FIFO reordered or duplicated payload")
            self.assertEqual(transfer["occupancy"], len(queue))
            self.assertEqual(transfer["depth"], case.depths["ABC".index(port)])
            self.assertEqual(transfer["endpoint"], port)
            if transfer["function"] == "stream_join":
                self.assertEqual(op, "pop" if port == "C" else "push")
                parent_events.append(port)
            else:
                self.assertEqual(transfer["function"], "joiner")
                child_events.append((op, port))
        for index, port in enumerate("ABC"):
            for op, counts in (("push", case.accepted.pushes), ("pop", case.accepted.pops)):
                self.assertEqual(accepted[port, op], list(expected_values[port][:counts[index]]), (port, op))
        self.assertEqual(tuple(len(queues[port]) for port in "ABC"), case.accepted.occupancy)
        # A partial pair is owned by the child after pop A. It cannot consume
        # another A or emit C until the matching B has been accepted.
        child_order = [(op, port) for _ in range(case.bound)
                       for op, port in (("pop", "A"), ("pop", "B"), ("push", "C"))]
        self.assertEqual(child_events, child_order[:len(child_events)])
        self.assertEqual(parent_events, [port for port, _ in case.actions[:len(parent_events)]])

    def _check_memory(self, case, state, left, right, values):
        actual = []
        for event in state.trace:
            if event.kind != "exec" or event.opcode not in {"load", "store"}:
                continue
            if event.opcode == "load":
                match = re.fullmatch(r"\w+ = (left|right)\[(\d+)\] -> (\d+)", event.detail or "")
            else:
                match = re.fullmatch(r"(destination)\[(\d+)\] = (\d+)", event.detail or "")
            self.assertIsNotNone(match, event)
            array, index, value = match.groups()
            actual.append((event.opcode, array, int(index), int(value)))
        # Memory reads precede their push, including one blocked offered word.
        # Stores follow accepted C pops. No retry may repeat a memory effect.
        limits = {"A": case.accepted.loads[0], "B": case.accepted.loads[1], "C": case.accepted.stores}
        expected = []
        for port, index in case.actions:
            if index >= limits[port]:
                continue
            if port == "C":
                expected.append(("store", "destination", index, values[index]))
            else:
                array, payload = ("left", left) if port == "A" else ("right", right)
                expected.append(("load", array, index, payload[index]))
        self.assertEqual(actual, expected)

    def test_normal_reversed_zero_and_one_token_invocations(self):
        variants = cases()
        for name in ("zero", "one", "four", "reversed", "subtract"):
            for left, right in PAYLOADS:
                with self.subTest(case=name, left=left, right=right):
                    # Repeat the same definition with fresh local ownership;
                    # output memory's untouched suffix remains a canary.
                    for _ in range(2):
                        self._execute(variants[name], left, right)

    def test_missing_input_and_balanced_deadlocks_have_exact_accepted_prefixes(self):
        variants = cases()
        for name in ("underfed_b", "input_order", "output_full"):
            for left, right in PAYLOADS:
                with self.subTest(case=name, left=left, right=right):
                    self._execute(variants[name], left, right)
        self.assertEqual(variants["underfed_b"].intended_counts, (4, 3, 4))
        for name in ("input_order", "output_full"):
            self.assertEqual(variants[name].intended_counts, (4, 4, 4))

    def test_fifo_depth_or_access_order_repairs_complete_and_preserve_values(self):
        variants = cases()
        for failed, repaired, changed_port in (("input_order", "input_depth_repair", "B"),
                                              ("output_full", "output_depth_repair", "C")):
            self.assertEqual(variants[failed].actions, variants[repaired].actions)
            self.assertEqual([port for port, x, y in zip("ABC", variants[failed].depths, variants[repaired].depths)
                              if x != y], [changed_port])
            for left, right in PAYLOADS:
                with self.subTest(case=repaired, left=left, right=right):
                    self._execute(variants[repaired], left, right)
                    # Interleaved order is the independent depth-one repair.
                    self._execute(variants["four"], left, right)


if __name__ == "__main__":
    unittest.main()
