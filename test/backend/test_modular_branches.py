"""Execute retained scalar branch control with real RTL and stalled callees."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import shutil
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.uglir import UGLIRAssign, UGLIRPort, UGLIRResource, format_uglir, parse_uglir
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import format_module, parse_module

from test.backend.test_modular_concurrency import (
    _endpoint, _harness, _simulate, _substitute_variable_latency_helper,
)
from test.backend.test_modular_rtl import _library_and_graph


_SCALAR_SOURCE = """
int32_t scalar_branches_case(int32_t x) {
    int32_t live = x * 7;
    int32_t value = x + 2;
    if (x < 0) {
        value = x * 3;
        if (x < -5) { value = value + 11; }
        else { value = value - 2; }
    } else {
        if (x > 4) { value = x * 5; }
        else {}
    }
    if (value > 10) { value = value + 17; }
    else { value = value - 3; }
    return live + value;
}
"""

# Distinct literal arguments identify callsites without depending on generated
# node names. Every call invokes the same physical helper in the composition.
_CALLS_SOURCE = """
int32_t helper(int32_t x) { return x * 3 + 1; }
int32_t branch_calls_case(int32_t x) {
    int32_t live = x * 7;
    int32_t value = x + 2;
    if (x < 0) {
        value = helper(101);
        if (x < -5) { value = value + helper(102); }
        else { value = value - 2; }
    } else {
        if (x > 4) { value = helper(103); }
        else {}
    }
    if (value > 250) { value = value + helper(104); }
    else { value = value - 3; }
    return live + value;
}
"""


def _lower_roundtripped(testcase, source, top, encoding):
    """Saved artifacts must preserve branch predicates, merges, and call guards."""
    library, graph = _library_and_graph()
    source_text = format_module(lower_source_to_uir(source))
    module = parse_module(source_text)
    testcase.assertEqual(format_module(module), source_text)

    def roundtrip(design):
        text = format_uhir(design)
        parsed = parse_uhir(text)
        testcase.assertEqual(format_uhir(parsed), text, design.stage)
        return parsed

    seq = roundtrip(lower_module_to_seq(module, top=top))
    alloc = roundtrip(lower_seq_to_alloc(seq, executability_graph=graph))
    sched = roundtrip(lower_alloc_to_sched(alloc))
    bound = roundtrip(lower_sched_to_bind(sched))
    fsm = roundtrip(lower_bind_to_fsm(bound, encoding=encoding))
    design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
    testcase.assertEqual(parse_uglir(format_uglir(design)), design)
    return design, library


def _call_prefixes(caller):
    return [port.name.removesuffix("_req_valid") for port in caller.outputs
            if port.name.endswith("_req_valid")]


def _branch_harness(top, endpoints, body):
    # Service inputs are driven before the edge's assertions and sampling.
    # Updating them in the observation callback would race the DUT clock edge.
    return (_harness(top, endpoints, body)
            .replace("std::function<void()> observe", "std::function<void()> drive = []() {};\n    std::function<void()> observe")
            .replace("void tick() {\n        settle();", "void tick() {\n        drive();\n        settle();"))


def _observe_calls(design, caller):
    """Expose call channels and allow legal, seeded response backpressure."""
    design = deepcopy(design)
    instance = next(resource.id for resource in design.resources
                    if resource.kind == "inst" and resource.value == caller.name)
    signals = {attachment.port: attachment.signal for attachment in design.attachments
               if attachment.instance == instance}
    prefixes = _call_prefixes(caller)
    for index, prefix in enumerate(prefixes):
        wires = {port: signals[f"{prefix}_{port}"]
                 for port in ("req_valid", "req_ready", "resp_valid", "resp_ready", "arg0", "result")}
        for port, wire in wires.items():
            name = f"tap_h{index}_{port}"
            design.outputs.append(UGLIRPort("output", name, "i32" if port in {"arg0", "result"} else "i1"))
            design.assigns.append(UGLIRAssign(name, wire))
        permission = f"permit_h{index}"
        raw_ready, gated_valid = f"test_h{index}_raw_ready", f"test_h{index}_gated_valid"
        design.inputs.append(UGLIRPort("input", permission, "i1"))
        design.resources.extend((UGLIRResource("net", raw_ready, "i1"), UGLIRResource("net", gated_valid, "i1")))
        design.attachments = [
            replace(attachment, signal=raw_ready)
            if attachment.instance == instance and attachment.port == f"{prefix}_resp_ready"
            else replace(attachment, signal=gated_valid)
            if attachment.instance == instance and attachment.port == f"{prefix}_resp_valid"
            else attachment for attachment in design.attachments
        ]
        design.assigns.extend((
            UGLIRAssign(wires["resp_ready"], f"{raw_ready} & {permission}"),
            UGLIRAssign(gated_valid, f"{wires['resp_valid']} & {permission}"),
        ))
    return design


_SCALAR_BODY = r"""
        unsigned random = 0x6593a1u;
        auto next_random = [&]() { random = random * 1664525u + 1013904223u; return random; };
        auto expected = [](int x) {
            if (x < -5) return x * 10 + 8;
            if (x < 0) return x * 10 - 5;
            if (x <= 4) return x * 8 - 1;
            return x * 12 + 17;
        };
        auto reset = [&]() {
            b.dut.rst = 1; b.dut.req_valid = 1; b.dut.resp_ready = 1;
            b.tick(); b.tick();
            b.dut.rst = 0; b.dut.req_valid = 0; b.dut.resp_ready = 0;
            b.clear_counts(); b.idle(5);
        };
        auto run = [&](int x) {
            b.accept(x);
            b.wait_for([&]() { return b.dut.resp_valid; }, "scalar branch response timeout");
            b.check(static_cast<int32_t>(b.dut.result) == expected(x), "scalar branch/phi result incorrect");
            for (unsigned i = 0, count = 1 + next_random() % 17; i < count; ++i) b.tick();
            b.retire(expected(x));
        };
        reset();
        for (int x : {-12, -6, -5, -1, 0, 1, 4, 5, 17, -8, 2, 9}) run(x);
        b.accept(-9); b.tick(); reset(); b.idle(12); run(3);
        b.accept(11);
        b.wait_for([&]() { return b.dut.resp_valid; }, "held reset fixture did not complete");
        for (int i = 0; i < 7; ++i) b.tick();
        reset(); b.idle(12); run(-3);
"""


_CALLS_BODY = r"""
        unsigned random = 0x8bf123u;
        auto next_random = [&]() { random = random * 1664525u + 1013904223u; return random; };
        int x = 0, request_stalls = 0, response_waits = 0;
        bool active = false, freeze_responses = false;
        std::vector<int> wanted(4), seen(4), returned(4), endpoint_tags(4, -1);
        auto expected = [](int value) {
            if (value < -5) return value * 7 + 924;
            if (value < 0) return value * 7 + 615;
            if (value <= 4) return value * 8 - 1;
            return value * 7 + 623;
        };
        _MODEL_SETUP_
        b.observe = [&]() {
            if (!active) return;
            for (unsigned i = 0; i < b.calls.size(); ++i) {
                auto &call = b.calls[i];
                if (*call.req_valid) {
                    int tag = static_cast<int32_t>(*call.argument) - 101;
                    b.check(tag >= 0 && tag < 4, "branch call argument was not retained");
                    b.check(wanted[tag], "inactive branch issued a helper request");
                    if (tag == 3)
                        for (int prior = 0; prior < 3; ++prior)
                            b.check(returned[prior] == wanted[prior], "later predicate used a phi before its selected inputs completed");
                    request_stalls += !*call.req_ready;
                    if (*call.req_ready) {
                        b.check(++seen[tag] == 1, "selected branch called a helper twice");
                        endpoint_tags[i] = tag;
                    }
                }
                if (*call.resp_valid && *call.resp_ready) {
                    int tag = endpoint_tags[i];
                    b.check(tag >= 0 && seen[tag] == 1, "response has no selected caller");
                    b.check(++returned[tag] == 1, "branch helper response replayed");
                    b.check(static_cast<int32_t>(*call.result) == (tag + 101) * 3 + 1,
                            "helper response delivered with the wrong payload");
                }
                _MODEL_OBSERVE_
            }
            if (b.dut.resp_valid) {
                b.check(seen == wanted && returned == wanted, "branch returned before all selected calls completed");
                b.check(static_cast<int32_t>(b.dut.result) == expected(x), "call branch/phi result incorrect");
            }
        };
        auto clear = [&]() {
            seen.assign(4, 0); returned.assign(4, 0); endpoint_tags.assign(4, -1);
            _MODEL_CLEAR_
        };
        auto reset = [&]() {
            b.dut.rst = 1; b.dut.req_valid = 1; b.dut.resp_ready = 1;
            b.tick(); b.tick();
            active = false; freeze_responses = false; clear();
            b.dut.rst = 0; b.dut.req_valid = 0; b.dut.resp_ready = 0;
            b.clear_counts(); b.idle(5);
        };
        auto begin = [&](int value) {
            x = value; clear(); wanted = {x < 0, x < -5, x > 4, x < 0 || x > 4};
            active = true; b.accept(value);
        };
        auto run = [&](int value) {
            begin(value);
            b.wait_for([&]() { return b.dut.resp_valid; }, "selected branch helper stalled permanently", 1000);
            for (unsigned i = 0, count = 1 + next_random() % 19; i < count; ++i) b.tick();
            b.retire(expected(value));
            b.check(seen == wanted && returned == wanted, "wrong selected-call counts after retirement");
            active = false;
        };
        reset();
        for (int value : {-12, -6, -5, -1, 0, 1, 4, 5, 17, -8, 2, 9}) run(value);
        freeze_responses = true; begin(-11);
        b.wait_for([&]() {
            for (auto &call : b.calls) if (call.requests) return true;
            return false;
        }, "pending reset fixture never accepted a call");
        for (int i = 0; i < 7; ++i) b.tick();
        b.check(returned == std::vector<int>(4, 0), "reset fixture did not retain an outstanding response");
        reset(); b.idle(17); run(2); run(-7);
        begin(8);
        b.wait_for([&]() { return b.dut.resp_valid; }, "held reset fixture did not complete", 1000);
        for (int i = 0; i < 6; ++i) b.tick();
        reset(); b.idle(13); run(-1); run(0); run(12);
        b.check(request_stalls > 0, "test did not exercise callee request backpressure");
        b.check(response_waits > 0, "test did not exercise callee response delay/backpressure");
"""


_ISOLATED_MODEL = {
    "_MODEL_SETUP_": r"""
        struct Service { int admission = -1, delay = -1, argument = 0; bool accepted = false, finished = false; };
        std::vector<Service> service(4);
        b.drive = [&]() {
            for (unsigned i = 0; i < b.calls.size(); ++i) {
                auto &call = b.calls[i]; auto &model = service[i];
                *call.req_ready = 0; *call.resp_valid = 0; *call.result = 0x6badcafe;
                if (b.dut.rst || !active) continue;
                if (!model.accepted) {
                    if (*call.req_valid && model.admission < 0) model.admission = 2 + next_random() % 7;
                    if (model.admission > 0) --model.admission;
                    *call.req_ready = model.admission == 0 && next_random() % 4 == 0;
                } else if (!model.finished) {
                    if (model.delay > 0) { --model.delay; ++response_waits; }
                    if (!freeze_responses && model.delay == 0) {
                        *call.resp_valid = 1; *call.result = model.argument * 3 + 1;
                    }
                }
            }
        };
    """,
    "_MODEL_OBSERVE_": r"""
                if (*call.req_valid && *call.req_ready) {
                    service[i].accepted = true; service[i].argument = static_cast<int32_t>(*call.argument);
                    service[i].delay = 2 + next_random() % 13;
                }
                if (*call.resp_valid && *call.resp_ready) service[i].finished = true;
    """,
    "_MODEL_CLEAR_": "service.assign(4, Service{});",
}


_COMPOSED_MODEL = {
    "_MODEL_SETUP_": r"""
        std::vector<CData *> permit = {&b.dut.permit_h0, &b.dut.permit_h1, &b.dut.permit_h2, &b.dut.permit_h3};
        std::vector<int> delay(4, -1);
        b.drive = [&]() {
            for (unsigned i = 0; i < b.calls.size(); ++i) {
                if (b.dut.rst || !active) { *permit[i] = 0; continue; }
                if (*permit[i]) continue; // Never withdraw an exposed response.
                if (*b.calls[i].resp_valid && delay[i] < 0) delay[i] = 2 + next_random() % 13;
                if (delay[i] > 0) { --delay[i]; ++response_waits; }
                if (!freeze_responses && delay[i] == 0) *permit[i] = 1;
            }
        };
    """,
    "_MODEL_OBSERVE_": "",
    "_MODEL_CLEAR_": "delay.assign(4, -1); for (auto *value : permit) *value = 0;",
}


def _calls_body(model):
    body = _CALLS_BODY
    for token, code in model.items():
        body = body.replace(token, code)
    return body


class ModularBranchDiagnosticsTests(unittest.TestCase):
    def test_local_memory_and_early_returns_remain_explicitly_unsupported(self):
        fixtures = (
            ("int32_t top(int32_t x) { int32_t values[4]; return x; }", "local memory"),
            ("int32_t top(int32_t x) { if (x < 0) { return x; } return x + 1; }",
             "one final return|early return"),
        )
        for source, diagnostic in fixtures:
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    _lower_roundtripped(self, source, "top", "binary")


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
class ModularBranchRTLTests(unittest.TestCase):
    def test_nested_sequential_and_empty_scalar_arms_preserve_phi_values(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library = _lower_roundtripped(self, _SCALAR_SOURCE, "scalar_branches_case", encoding)
                _simulate(self, design, library, _branch_harness(design.name, [], _SCALAR_BODY))

    def test_selected_call_endpoints_tolerate_randomized_service_stalls(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library = _lower_roundtripped(self, _CALLS_SOURCE, "branch_calls_case", encoding)
                caller = next(module for module in design.modules if module.name == "uhls_fn_branch_calls_case")
                prefixes = _call_prefixes(caller)
                self.assertEqual(len(prefixes), 4)
                endpoints = [_endpoint(f"branch helper {index}", prefix) for index, prefix in enumerate(prefixes)]
                _simulate(self, caller, library, _branch_harness(caller.name, endpoints, _calls_body(_ISOLATED_MODEL)))

    def test_selected_calls_reuse_one_helper_with_response_backpressure(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library = _lower_roundtripped(self, _CALLS_SOURCE, "branch_calls_case", encoding)
                self.assertEqual(sum(resource.kind == "inst" and resource.value == "uhls_fn_helper"
                                     for resource in design.resources), 1)
                caller = next(module for module in design.modules if module.name == "uhls_fn_branch_calls_case")
                self.assertEqual(len(_call_prefixes(caller)), 4)
                design = _substitute_variable_latency_helper(_observe_calls(design, caller))
                endpoints = [_endpoint(f"shared branch helper {index}", f"tap_h{index}") for index in range(4)]
                _simulate(self, design, library, _branch_harness(design.name, endpoints, _calls_body(_COMPOSED_MODEL)))


if __name__ == "__main__":
    unittest.main()
