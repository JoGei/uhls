from __future__ import annotations

import copy
import unittest

from uhls.backend.hls import lower_bind_to_fsm
from uhls.backend.hls.uhir import (
    TimingVar, UHIRDesign, UHIRNode, UHIRParseError, UHIRRegion,
    UHIRResource, UHIRSchedule, format_uhir, parse_uhir,
)


def _node(node_id, opcode, phase=0, **attrs):
    return UHIRNode(node_id, opcode, attributes={
        "class": "CTRL", "ii": 0, "delay": 0, "start": 0, "end": 0,
        "phase": phase, **attrs,
    })


def _procedure(symbol, *, entry=False):
    return UHIRRegion(id=f"proc_{symbol}", kind="procedure", nodes=[
        _node(f"{symbol}_src", "nop", role="source", symbol=symbol,
              return_type="i32", entry=entry, params=("x",), param_types=("i32",), interface="req_resp"),
    ])


def _call(node_id, callee, phase):
    node = _node(node_id, "call", phase, child=f"proc_{callee}", timing="handshake",
                 handshake="req_resp", capacity=1, delay=TimingVar(f"latency_{node_id}"),
                 ii=TimingVar(f"ii_{node_id}"), result_register=f"r_{node_id}")
    node.operands = (callee, "x")
    node.result_type = "i32"
    return node


def _shared_design():
    top = _procedure("top", entry=True)
    add = _node("top_add", "add", bind="top_alu", result_register="r_top_add", capture_step=0)
    add.attributes.update({"class": "EWMS", "delay": 1, "ii": 1})
    add.operands, add.result_type = ("x", "1:i32"), "i32"
    ret = _node("top_ret", "ret", 3)
    ret.operands = ("second",)
    top.nodes.extend((add, _call("first", "helper", 1), _call("second", "helper", 2), ret))
    helper = _procedure("helper")
    helper_ret = _node("helper_ret", "ret")
    helper_ret.operands = ("x",)
    helper.nodes.append(helper_ret)
    return UHIRDesign(name="top", stage="bind", schedule=UHIRSchedule("modular"),
                      resources=[UHIRResource("fu", "top_alu", "EWMS"),
                                 *[UHIRResource("reg", name, "i32") for name in ("r_top_add", "r_first", "r_second")]],
                      regions=[top, helper])


class ModularFSMTests(unittest.TestCase):
    def test_shared_definition_has_one_controller_and_distinct_call_endpoints(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                fsm = lower_bind_to_fsm(_shared_design(), encoding=encoding)
                self.assertEqual([controller.name for controller in fsm.controllers], ["C_proc_top", "C_proc_helper"])
                caller = fsm.controllers[0]
                self.assertEqual(caller.attributes["capacity"], 1)
                self.assertIs(caller.attributes["overlap"], False)
                self.assertEqual(caller.links, [])
                self.assertEqual([port.name for port in caller.outputs], [
                    "req_ready", "resp_valid", "first_req_valid", "first_resp_ready",
                    "second_req_valid", "second_resp_ready",
                ])
                codes = [state.attributes["code"] for state in caller.states]
                self.assertEqual(len(codes), len(set(codes)))
                if encoding == "one_hot":
                    self.assertTrue(all(code > 0 and code & (code - 1) == 0 for code in codes))

    def test_stalled_calls_and_response_capture_follow_accepted_transfers(self):
        controller = lower_bind_to_fsm(_shared_design()).controllers[0]
        state = "IDLE"
        captures, issues = [], []

        def clock(**inputs):
            nonlocal state
            signals = {port.name: False for port in controller.inputs + controller.outputs}
            signals.update(inputs)
            active_emits = [emit for emit in controller.emits if emit.state == state]
            for emit in active_emits:
                signals.update({name: value for name, value in emit.attributes.items() if isinstance(value, bool)})

            def accepted(condition):
                return condition is None or all(signals[name.strip()] for name in condition.split("&&"))

            for emit in active_emits:
                if accepted(emit.attributes.get("when")):
                    captures.extend(emit.attributes.get("capture", ()))
                    issues.extend(emit.attributes.get("issue", ()))
            enabled = [transition for transition in controller.transitions
                       if transition.source == state and accepted(transition.attributes.get("when"))]
            self.assertLessEqual(len(enabled), 1)
            if enabled:
                state = enabled[0].target
            return signals

        clock(req_valid=True)
        clock()
        self.assertEqual(state, "SEND_first")
        for _ in range(5):
            self.assertTrue(clock()["first_req_valid"])
            self.assertEqual(state, "SEND_first")
        clock(first_req_ready=True)
        self.assertEqual(state, "WAIT_first")
        for _ in range(5):
            self.assertTrue(clock(resp_ready=False)["first_resp_ready"])
            self.assertEqual(state, "WAIT_first")
        self.assertEqual(captures, ["r_top_add<-top_add"])
        clock(first_resp_valid=True, resp_ready=False)
        self.assertEqual(state, "SEND_second")
        clock(second_req_ready=True)
        clock(second_resp_valid=True, resp_ready=False)
        clock()
        self.assertEqual(state, "DONE")
        for _ in range(5):
            self.assertTrue(clock(resp_ready=False)["resp_valid"])
            self.assertEqual(state, "DONE")
        clock(resp_ready=True)
        self.assertEqual(state, "IDLE")
        self.assertEqual(captures, ["r_top_add<-top_add", "r_first<-first", "r_second<-second"])
        self.assertEqual(issues, ["top_alu<-top_add"])

    def test_diamond_keeps_one_controller_per_definition(self):
        design = _shared_design()
        design.regions[0].nodes[2].attributes["child"] = "proc_left"
        design.regions[0].nodes[3].attributes["child"] = "proc_right"
        for symbol in ("left", "right"):
            procedure = _procedure(symbol)
            call = _call(f"{symbol}_helper", "helper", 1)
            procedure.nodes.extend((call, _node(f"{symbol}_ret", "ret", 2)))
            design.regions.append(procedure)
            design.resources.append(UHIRResource("reg", f"r_{symbol}_helper", "i32"))
        controllers = lower_bind_to_fsm(design).controllers
        self.assertEqual(len(controllers), 4)
        self.assertEqual(sum(controller.attributes["function"] == "helper" for controller in controllers), 1)
        self.assertTrue(all(not controller.links for controller in controllers))

    def test_capture_step_is_kept_before_a_call_wait(self):
        design = _shared_design()
        add = design.regions[0].nodes[1]
        add.attributes.update(delay=3, end=2, capture_step=2)
        caller = lower_bind_to_fsm(design).controllers[0]
        capture = next(emit for emit in caller.emits if "r_top_add<-top_add" in emit.attributes.get("capture", ()))
        self.assertEqual(capture.state, "P0_T2")
        self.assertIn(("P0_T2", "SEND_first"), [(transition.source, transition.target) for transition in caller.transitions])

    def test_modular_bind_and_fsm_text_roundtrip(self):
        design = _shared_design()
        design.regions[0].latency = TimingVar("top_completion")
        parsed_bind = parse_uhir(format_uhir(design))
        fsm = lower_bind_to_fsm(parsed_bind)
        self.assertEqual(format_uhir(parse_uhir(format_uhir(fsm))), format_uhir(fsm))

    def test_resource_free_identity_function_roundtrip(self):
        design = _shared_design()
        design.regions = [design.regions[1]]
        design.resources = []
        fsm = lower_bind_to_fsm(parse_uhir(format_uhir(design)))
        self.assertEqual(format_uhir(parse_uhir(format_uhir(fsm))), format_uhir(fsm))

    def test_malformed_modular_text_is_rejected(self):
        fsm = lower_bind_to_fsm(_shared_design())
        for mutation in (
            lambda design: design.controllers[0].attributes.update(capacity=2),
            lambda design: design.controllers[0].attributes.update(overlap=True),
            lambda design: design.controllers[0].inputs.pop(),
            lambda design: design.regions[0].nodes[1].attributes.update(phase=-1),
            lambda design: design.regions[0].nodes[1].attributes.update(delay=TimingVar("unknown")),
            lambda design: design.regions[0].nodes[1].attributes.update(result_register="missing"),
        ):
            malformed = copy.deepcopy(fsm)
            mutation(malformed)
            with self.assertRaises(UHIRParseError):
                parse_uhir(format_uhir(malformed))

    def test_legacy_capacity_rule_is_not_relaxed(self):
        fsm = lower_bind_to_fsm(_shared_design())
        fsm.schedule = UHIRSchedule("control_steps")
        with self.assertRaisesRegex(UHIRParseError, "overlap=true"):
            parse_uhir(format_uhir(fsm))

    def test_memory_requires_dependency_control_in_saved_artifacts(self):
        for opcode in ("load", "store"):
            design = _shared_design()
            design.regions[0].nodes[1].opcode = opcode
            with self.subTest(opcode=opcode), self.assertRaisesRegex(ValueError, "memory operation.*requires dependency control"):
                lower_bind_to_fsm(design)

    def test_malformed_loop_diagnoses_without_flattening(self):
        design = _shared_design()
        design.regions[0].nodes[1].opcode = "loop"
        with self.assertRaisesRegex(ValueError, "modular loop.*requires"):
            lower_bind_to_fsm(design)


if __name__ == "__main__":
    unittest.main()
