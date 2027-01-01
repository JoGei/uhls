"""Behavioral checks of the emitted concurrent scalar controller artifacts."""

from __future__ import annotations

import copy
import re
import unittest

from uhls.backend.hls import lower_bind_to_fsm, lower_fsm_to_uglir
from uhls.backend.hls.alloc import ExecutabilityGraph, dummy_executability_graph
from uhls.backend.hls.uhir import (
    UHIRParseError, format_uhir, lower_alloc_to_sched, lower_module_to_seq,
    lower_sched_to_bind, lower_seq_to_alloc, parse_uhir,
)
from uhls.frontend import lower_source_to_uir


SOURCE = """
int32_t left(int32_t x) { return x + 1; }
int32_t right(int32_t x) { return x + 2; }
int32_t top(int32_t x) {
    int32_t saved = x * 7;
    int32_t a = left(x);
    int32_t b = right(x);
    int32_t c = left(a + b);
    return saved + c;
}
"""


def _build(source=SOURCE, *, encoding="binary", multiply_delay=3):
    graph = dummy_executability_graph()
    graph = ExecutabilityGraph(graph.functional_units, graph.operations, tuple(
        (fu, op, ii, multiply_delay if op == "mul" else delay) for fu, op, ii, delay in graph.edges
    ))
    allocated = lower_seq_to_alloc(lower_module_to_seq(lower_source_to_uir(source), top="top"),
                                   executability_graph=graph)
    return lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(allocated)), encoding=encoding)


class _Machine:
    """Interpret guarded controller actions, independently of glue lowering."""

    def __init__(self, controller):
        self.controller = controller
        self.state = "IDLE"
        self.registers = {declaration.partition(":")[0]: 0 for declaration in controller.attributes["registers"]}
        self.captures = []
        self.issues = []

    def clock(self, **inputs):
        signals = {port.name: False for port in (*self.controller.inputs, *self.controller.outputs)}
        signals.update(self.registers)
        signals.update(inputs)

        def value(expression):
            expression = expression.replace("&&", " and ").replace("||", " or ")
            expression = re.sub(r"!(?!=)", " not ", expression)
            return eval(expression, {"__builtins__": {}}, {"true": True, "false": False, **signals})

        active = [emit for emit in self.controller.emits if emit.state == self.state]
        for emit in active:
            if value(emit.attributes.get("when", "true")):
                signals.update({name: item for name, item in emit.attributes.items() if isinstance(item, bool)})
        updates = {}
        for emit in active:
            if not value(emit.attributes.get("when", "true")):
                continue
            self.captures.extend(emit.attributes.get("capture", ()))
            self.issues.extend(emit.attributes.get("issue", ()))
            for update in emit.attributes.get("update", ()):
                target, _, expression = update.partition("<-")
                if target in updates:
                    raise AssertionError(f"overlapping updates for {target}")
                updates[target] = value(expression)
        enabled = [transition for transition in self.controller.transitions
                   if transition.source == self.state and value(transition.attributes.get("when", "true"))]
        if len(enabled) > 1:
            raise AssertionError("overlapping transitions")
        if enabled:
            self.state = enabled[0].target
        if signals["req_valid"] and signals["req_ready"]:
            self.registers = dict.fromkeys(self.registers, 0)
        else:
            self.registers.update(updates)
        return signals


class ModularDependencyFSMTests(unittest.TestCase):
    def test_in_memory_pipeline_then_only_fsm_roundtrip_preserves_canonical_controller(self):
        # Crossing v9/v10 exposes lexical reordering that intermediate CLI
        # roundtrips can mask. Independent nodes remain semantically unordered.
        primitives = "\n".join(f"int32_t p{i} = x * {i + 2};" for i in range(12))
        calls = "\n".join(f"int32_t a{i} = helper(x);" for i in range(12))
        result = " + ".join(f"a{i} + p{i}" for i in range(12))
        for declarations in (primitives + calls, calls + primitives):
            source = f"int32_t helper(int32_t x) {{ return x+1; }} int32_t top(int32_t x) {{ {declarations} return {result}; }}"
            for encoding in ("binary", "one_hot"):
                with self.subTest(encoding=encoding, calls_first=declarations.startswith(calls)):
                    fsm = _build(source, encoding=encoding)
                    parsed = parse_uhir(format_uhir(fsm))
                    self.assertNotEqual([node.id for node in fsm.get_region("proc_top").nodes],
                                        [node.id for node in parsed.get_region("proc_top").nodes])
                    self.assertEqual(parsed.controllers, fsm.controllers)
                    lower_fsm_to_uglir(fsm)
                    lower_fsm_to_uglir(parsed)

    def test_independent_calls_collect_responses_while_another_request_stalls(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                fsm = _build(encoding=encoding)
                region = fsm.get_region("proc_top")
                calls = [node for node in region.nodes if node.opcode == "call"]
                first, second, dependent = calls
                controller = next(c for c in fsm.controllers if c.attributes["region"] == region.id)
                machine = _Machine(controller)
                mul = next(node for node in region.nodes if node.opcode == "mul")
                expected_mul = f"{mul.attributes['result_register']}<-{mul.id}"
                for activation in range(2):
                    machine.clock(req_valid=True)
                    before = len(machine.captures)
                    for _ in range(8):
                        signals = machine.clock()
                        self.assertTrue(signals[f"{first.id}_req_valid"])
                        self.assertTrue(signals[f"{second.id}_req_valid"])
                        self.assertFalse(signals[f"{dependent.id}_req_valid"])
                    self.assertEqual(machine.captures[before:].count(expected_mul), 1)
                    machine.clock(**{f"{second.id}_req_ready": True})
                    signals = machine.clock(**{f"{second.id}_resp_valid": True})
                    self.assertTrue(signals[f"{second.id}_resp_ready"])
                    self.assertTrue(signals[f"{first.id}_req_valid"])
                    for _ in range(4):
                        signals = machine.clock(**{f"{second.id}_resp_valid": True})
                        self.assertFalse(signals[f"{second.id}_req_valid"])
                        self.assertFalse(signals[f"{second.id}_resp_ready"])
                        self.assertFalse(signals[f"{dependent.id}_req_valid"])
                    machine.clock(**{f"{first.id}_req_ready": True})
                    machine.clock(**{f"{first.id}_resp_valid": True})
                    for _ in range(20):
                        if machine.clock()[f"{dependent.id}_req_valid"]:
                            break
                    else:
                        self.fail("dependent call did not become ready")
                    machine.clock(**{f"{dependent.id}_req_ready": True})
                    machine.clock(**{f"{dependent.id}_resp_valid": True})
                    for _ in range(30):
                        if machine.clock()["resp_valid"]:
                            break
                    else:
                        self.fail("parent did not join completed calls")
                    saved_count = len(machine.captures)
                    for _ in range(5):
                        self.assertTrue(machine.clock()["resp_valid"])
                    self.assertEqual(len(machine.captures), saved_count)
                    machine.clock(resp_ready=True)
                    for call in calls:
                        capture = f"{call.attributes['result_register']}<-{call.id}"
                        self.assertEqual(machine.captures.count(capture), activation + 1)
                self.assertEqual(machine.captures.count(expected_mul), 2)

    def test_call_issues_after_its_own_producer_before_unrelated_long_primitive(self):
        fsm = _build("""
            int32_t left(int32_t x) { return x; }
            int32_t top(int32_t x) {
                int32_t slow = x * 7;
                int32_t fast = x + 1;
                int32_t a = left(fast);
                return a + slow;
            }
        """, multiply_delay=12)
        region = fsm.get_region("proc_top")
        call = next(node for node in region.nodes if node.opcode == "call")
        mul = next(node for node in region.nodes if node.opcode == "mul")
        machine = _Machine(fsm.controllers[0])
        machine.clock(req_valid=True)
        for _ in range(8):
            if machine.clock()[f"{call.id}_req_valid"]:
                break
        else:
            self.fail("call waited for unrelated long computation")
        self.assertNotIn(f"{mul.attributes['result_register']}<-{mul.id}", machine.captures)

    def test_dependency_controller_roundtrip_and_progress_validation(self):
        fsm = _build()
        parsed = parse_uhir(format_uhir(fsm))
        self.assertEqual(parsed.controllers, fsm.controllers)
        self.assertEqual(format_uhir(parsed), format_uhir(fsm))
        for corrupt in ("duplicate", "missing", "target"):
            invalid = copy.deepcopy(fsm)
            controller = invalid.controllers[0]
            if corrupt == "duplicate":
                controller.attributes["registers"] += (controller.attributes["registers"][0],)
            elif corrupt == "missing":
                del controller.attributes["registers"]
            else:
                next(emit for emit in controller.emits if "update" in emit.attributes).attributes["update"] = ("missing<-1",)
            with self.subTest(corrupt=corrupt), self.assertRaises(UHIRParseError):
                parse_uhir(format_uhir(invalid))

    def test_expression_attributes_preserve_following_actions_and_tuples(self):
        fsm = _build()
        controller = fsm.controllers[0]
        emit = next(emit for emit in controller.emits if "update" in emit.attributes)
        target = controller.attributes["registers"][0].partition(":")[0]
        for operator in ("<", "<=", ">", ">=", "<<", ">>"):
            with self.subTest(operator=operator):
                emit.attributes.clear()
                emit.attributes.update({
                    "when": f"(({target} {operator} 2) && ({target} >= 0))",
                    "update": (f"{target}<-({target} > 0) ? 1 : 0", f"{target}<-{target} << 1"),
                    "capture": ("r0<-v1",),
                })
                parsed = parse_uhir(format_uhir(fsm))
                self.assertEqual(parsed.controllers, fsm.controllers)


if __name__ == "__main__":
    unittest.main()
