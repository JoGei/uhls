"""Behavioral RTL regressions for independent scalar calls and shared callees."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.uglir import UGLIRAssign, UGLIRPort, UGLIRResource, UGLIRSeqBlock, UGLIRSeqUpdate
from uhls.backend.hls.uhir import lower_module_to_seq, lower_seq_to_alloc
from uhls.frontend import lower_source_to_uir

from test.backend.test_modular_rtl import _GENERIC, _library_and_graph


_CALLER_SOURCE = """
int32_t left(int32_t x) { return x * 3 + 1; }
int32_t right(int32_t x) { return x * 5 - 2; }
int32_t follow(int32_t x) { return x * 5 - 2; }
int32_t concurrent_case(int32_t x) {
    int32_t live = x * 7;
    int32_t a = left(x + 1);
    int32_t b = right(x + 2);
    int32_t progress = follow(a * 11);
    int32_t c = left(a + b);
    return live + a + b + c * 2 + progress;
}
"""

_SHARED_SOURCE = """
int32_t helper(int32_t x) { return x * 3 + 1; }
int32_t left(int32_t x) { return helper(x) + 11; }
int32_t right(int32_t x) { return helper(x) - 5; }
int32_t shared_case(int32_t x) {
    int32_t live = x * 7;
    int32_t a = left(x + 1);
    int32_t b = right(x + 2);
    int32_t c = helper(x + 3);
    int32_t d = helper(x + 4);
    return live + a + b + c + d;
}
"""


def _lower(source, top, encoding):
    library, graph = _library_and_graph()
    seq = lower_module_to_seq(lower_source_to_uir(source), top=top)
    alloc = lower_seq_to_alloc(seq, executability_graph=graph)
    sched = lower_alloc_to_sched(alloc)
    bound = lower_sched_to_bind(sched)
    fsm = lower_bind_to_fsm(bound, encoding=encoding)
    return lower_fsm_to_uglir(fsm, component_library=library), library, fsm


def _simulate(testcase, design, library, harness):
    assets = _collect_verilog_support_assets(design, library, _GENERIC.parent)
    with tempfile.TemporaryDirectory(prefix="uhls-concurrent-rtl-") as temporary:
        build = Path(temporary)
        rtl, cpp = build / "design.v", build / "testbench.cpp"
        rtl.write_text(lower_uglir_to_rtl(design, "verilog"), encoding="utf-8")
        cpp.write_text(harness, encoding="utf-8")
        command = [
            "verilator", "--cc", "--exe", "--build", "--top-module", design.name,
            "--Mdir", str(build / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
            "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(cpp),
            *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines],
        ]
        compiled = subprocess.run(command, cwd=build, capture_output=True, text=True, timeout=120)
        testcase.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
        result = subprocess.run([str(build / "obj_dir" / f"V{design.name}")],
                                capture_output=True, text=True, timeout=30)
        testcase.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        testcase.assertIn("concurrency checks passed", result.stdout)


_BENCH = r"""
#include "V_TOP_.h"
#include "verilated.h"
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Endpoint {
    const char *name;
    CData *req_valid, *req_ready, *resp_valid, *resp_ready;
    IData *argument, *result;
    int requests = 0, responses = 0;
    bool request_stalled = false, response_stalled = false;
    int32_t held_argument = 0, held_result = 0;
};

struct Bench {
    V_TOP_ dut;
    std::vector<Endpoint> calls;
    std::function<void()> observe = []() {};
    int cycle = 0, top_requests = 0, top_responses = 0;
    bool response_stalled = false;
    int32_t held_result = 0;
    Bench() : calls{_ENDPOINTS_} {
        dut.clk = 0; dut.rst = 0; dut.req_valid = 0; dut.resp_ready = 0; dut.x_0 = 0;
    }
    void check(bool condition, const std::string &message) {
        if (!condition) throw std::runtime_error("cycle " + std::to_string(cycle) + ": " + message);
    }
    void settle() { dut.clk = 0; dut.eval(); }
    void clear_counts() {
        top_requests = top_responses = 0;
        response_stalled = false;
        for (auto &call : calls) {
            call.requests = call.responses = 0;
            call.request_stalled = call.response_stalled = false;
        }
    }
    void tick() {
        settle();
        if (dut.rst) {
            check(!dut.req_ready && !dut.resp_valid, "reset exposed a top-level transaction");
            for (auto &call : calls) {
                check(!*call.req_valid && !*call.resp_ready,
                      std::string(call.name) + " exposed a transaction during reset");
            }
        } else {
            if (response_stalled)
                check(dut.resp_valid && static_cast<int32_t>(dut.result) == held_result,
                      "blocked top-level response changed or disappeared");
            response_stalled = dut.resp_valid && !dut.resp_ready;
            held_result = static_cast<int32_t>(dut.result);
            top_requests += dut.req_valid && dut.req_ready;
            top_responses += dut.resp_valid && dut.resp_ready;
            check(top_requests <= 1 && top_responses <= top_requests,
                  "capacity-one invocation was replayed or retired without acceptance");
            for (auto &call : calls) {
                const std::string name(call.name);
                if (call.request_stalled)
                    check(*call.req_valid && static_cast<int32_t>(*call.argument) == call.held_argument,
                          name + " request changed while stalled");
                if (call.response_stalled)
                    check(*call.resp_valid && static_cast<int32_t>(*call.result) == call.held_result,
                          name + " response changed while stalled");
                call.request_stalled = *call.req_valid && !*call.req_ready;
                call.response_stalled = *call.resp_valid && !*call.resp_ready;
                call.held_argument = static_cast<int32_t>(*call.argument);
                call.held_result = static_cast<int32_t>(*call.result);
                call.requests += *call.req_valid && *call.req_ready;
                call.responses += *call.resp_valid && *call.resp_ready;
                check(call.requests <= 1, name + " request replayed after acceptance");
                check(call.responses <= call.requests, name + " response captured without a pending request");
                if (call.responses)
                    check(call.responses == 1, name + " response captured more than once");
            }
            observe();
        }
        dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval(); ++cycle;
    }
    void wait_for(const std::function<bool()> &condition, const std::string &message, int limit = 250) {
        for (int count = 0; count < limit; ++count) {
            settle();
            if (condition()) return;
            tick();
        }
        check(false, message);
    }
    void idle(int count) {
        for (int i = 0; i < count; ++i) {
            settle();
            check(dut.req_ready && !dut.resp_valid, "idle did not remain empty");
            for (auto &call : calls)
                check(!*call.req_valid && !*call.resp_ready, "idle leaked a call transaction");
            tick();
        }
    }
    void accept(int x) {
        settle(); check(dut.req_ready, "top-level request not ready");
        clear_counts();
        dut.x_0 = x; dut.req_valid = 1; tick();
        dut.req_valid = 0; dut.x_0 = 0x13572468;
        check(top_requests == 1, "top-level request was not accepted");
    }
    void retire(int expected) {
        wait_for([&]() { return dut.resp_valid; }, "top-level response timeout");
        check(static_cast<int32_t>(dut.result) == expected,
              "wrong result: got " + std::to_string(static_cast<int32_t>(dut.result)) +
              ", expected " + std::to_string(expected));
        dut.req_valid = 1; dut.x_0 = 123456;
        for (int i = 0; i < 9; ++i) {
            settle(); check(!dut.req_ready, "blocked result allowed a second invocation"); tick();
        }
        dut.resp_ready = 1; tick();
        dut.resp_ready = 0; dut.req_valid = 0;
        wait_for([&]() { return dut.req_ready; }, "controller did not return to idle");
        check(top_responses == 1, "top-level result did not retire once");
        idle(5);
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    try {
        Bench b;
        _BODY_
        b.dut.final();
        std::cout << "concurrency checks passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
"""


_CALLER_BODY = r"""
        auto &a = b.calls[0]; auto &other = b.calls[1];
        auto &progress = b.calls[2]; auto &join = b.calls[3];
        auto clear_inputs = [&]() {
            for (auto &call : b.calls) {
                *call.req_ready = 0; *call.resp_valid = 0; *call.result = 0;
            }
        };
        auto reset = [&]() {
            b.dut.rst = 1; b.dut.req_valid = 1; b.dut.resp_ready = 1;
            b.tick(); b.tick();
            b.dut.req_valid = 0; b.dut.resp_ready = 0;
            clear_inputs(); b.dut.rst = 0; b.clear_counts(); b.idle(5);
        };
        b.observe = [&]() {
            if (*progress.req_valid)
                b.check(a.responses == 1, "dependent multiply/call issued before its input response");
            if (*join.req_valid)
                b.check(a.responses == 1 && other.responses == 1, "dependent call issued before both input responses");
            if (b.dut.resp_valid)
                b.check(join.responses == 1 && progress.responses == 1,
                        "function returned before dependent call completion");
        };
        auto deliver = [&](Endpoint &call, int value, int delay) {
            for (int i = 0; i < delay; ++i) b.tick();
            *call.result = value; *call.resp_valid = 1;
            b.wait_for([&]() { return call.responses == 1; }, std::string(call.name) + " response not consumed");
            *call.resp_valid = 0;
            *call.result = 0x6badcafe; // A captured result must survive changes at the external port.
        };
        auto advance = [&](int av, int delay) {
            b.wait_for([&]() { return *progress.req_valid; }, "multiply/call did not progress independently");
            b.check(static_cast<int32_t>(*progress.argument) == av * 11,
                    "multicycle multiply lost its result while a sibling call was stalled");
            for (int i = 0; i < 3; ++i) b.tick();
            *progress.req_ready = 1;
            b.wait_for([&]() { return progress.requests == 1; }, "multiply-dependent call not accepted");
            deliver(progress, av * 11 * 5 - 2, delay);
        };
        auto begin = [&](int x) {
            clear_inputs(); b.accept(x);
            b.wait_for([&]() { return *a.req_valid && *other.req_valid; },
                       "independent calls were serialized behind response completion");
            b.check(a.requests == 0 && other.requests == 0, "request accepted while ready was low");
            b.check(static_cast<int32_t>(*a.argument) == x + 1, "first call payload incorrect");
            b.check(static_cast<int32_t>(*other.argument) == x + 2, "second call payload incorrect");
            for (int i = 0; i < 5; ++i) b.tick();
        };
        clear_inputs(); reset();
        for (int round = 0; round < 4; ++round) {
            const int x = round == 0 ? -5 : round == 1 ? 0 : round == 2 ? 9 : 23;
            const int av = 3 * (x + 1) + 1, bv = 5 * (x + 2) - 2;
            begin(x);
            if (round == 0) {
                // One response must retire while its independent sibling's
                // request remains blocked, otherwise separate callees deadlock.
                *other.req_ready = 1;
                b.wait_for([&]() { return other.requests == 1; }, "second request not accepted");
                deliver(other, bv, 7);
                for (int i = 0; i < 6; ++i) b.tick();
                b.check(a.requests == 0 && other.responses == 1, "sibling request stall blocked response progress");
                *a.req_ready = 1;
                b.wait_for([&]() { return a.requests == 1; }, "first request not accepted");
                deliver(a, av, 3);
            } else {
                *a.req_ready = *other.req_ready = 1;
                b.wait_for([&]() { return a.requests == 1 && other.requests == 1; }, "independent accept timeout");
                b.check(!a.responses && !other.responses, "test did not overlap accepted calls");
                if (round % 2) {
                    deliver(a, av, round + 1);
                    advance(av, round + 2);
                    b.check(other.responses == 0, "test did not exercise arithmetic during a pending sibling call");
                    deliver(other, bv, 11 - round);
                }
                else { deliver(other, bv, round + 2); deliver(a, av, 10 - round); }
            }
            if (!progress.responses) advance(av, round + 1);
            b.wait_for([&]() { return *join.req_valid; }, "dependent join request timeout");
            b.check(static_cast<int32_t>(*join.argument) == av + bv,
                    "join used an uncaptured or overwritten response");
            for (int i = 0; i < 7; ++i) b.tick();
            *join.req_ready = 1;
            b.wait_for([&]() { return join.requests == 1; }, "dependent call was not accepted");
            const int cv = (av + bv) * 3 + 1;
            deliver(join, cv, 2 + round * 3);
            b.retire(x * 7 + av + bv + cv * 2 + av * 11 * 5 - 2);
            for (auto &call : b.calls)
                b.check(call.requests == 1 && call.responses == 1, "lost or replayed call after a complete invocation");
        }
        begin(7);
        *a.req_ready = *other.req_ready = 1;
        b.wait_for([&]() { return a.requests == 1 && other.requests == 1; }, "reset fixture did not overlap calls");
        deliver(a, 25, 2); // B stays outstanding while A has already completed.
        b.wait_for([&]() { return *progress.req_valid; }, "reset fixture did not create an unaccepted dependent request");
        reset(); b.idle(15);
        begin(-2);
        *a.req_ready = *other.req_ready = 1;
        b.wait_for([&]() { return a.requests == 1 && other.requests == 1; }, "post-reset acceptance timeout");
        deliver(other, -2, 4); deliver(a, -2, 3);
        advance(-2, 3);
        b.wait_for([&]() { return *join.req_valid; }, "post-reset join timeout");
        b.check(static_cast<int32_t>(*join.argument) == -4, "reset retained stale call progress/data");
        *join.req_ready = 1;
        b.wait_for([&]() { return join.requests == 1; }, "post-reset join acceptance timeout");
        deliver(join, -11, 5); b.retire(-152);
"""


def _endpoint(name, prefix):
    return (f'{{"{name}", &dut.{prefix}_req_valid, &dut.{prefix}_req_ready, '
            f'&dut.{prefix}_resp_valid, &dut.{prefix}_resp_ready, '
            f'&dut.{prefix}_arg0, &dut.{prefix}_result}}')


def _harness(top, endpoints, body):
    return _BENCH.replace("_TOP_", top).replace("_ENDPOINTS_", ",\n".join(endpoints)).replace("_BODY_", body)


def _observe_shared_composition(design, fsm):
    """Expose existing interfaces and insert legal response-channel stalls.

    Monitor ports attach to composition connections, so assertions do not rely
    on generated controller states or Verilator's private hierarchical names.
    Each test gate blocks valid and ready together at a callsite boundary.
    """
    design = deepcopy(design)
    instance_by_region = {resource.target: resource.id for resource in design.resources if resource.kind == "inst"}
    signals = {
        region: {attachment.port: attachment.signal for attachment in design.attachments if attachment.instance == instance}
        for region, instance in instance_by_region.items()
    }
    direct = [node for node in fsm.get_region("proc_shared_case").nodes if node.opcode == "call" and node.operands[0] == "helper"]
    callsites = [
        ("proc_left", next(node for node in fsm.get_region("proc_left").nodes if node.opcode == "call")),
        ("proc_right", next(node for node in fsm.get_region("proc_right").nodes if node.opcode == "call")),
        ("proc_shared_case", direct[0]), ("proc_shared_case", direct[1]),
    ]

    def monitor(prefix, wires):
        for port, signal in wires.items():
            name = f"{prefix}_{port}"
            design.outputs.append(UGLIRPort("output", name, "i32" if port in {"arg0", "result"} else "i1"))
            design.assigns.append(UGLIRAssign(name, signal))

    for label, region in (("left", "proc_left"), ("right", "proc_right"), ("helper", "proc_helper")):
        wires = {port: signals[region][port] for port in ("req_valid", "req_ready", "resp_valid", "resp_ready", "result")}
        wires["arg0"] = signals[region]["x_0"]
        monitor(f"tap_{label}", wires)

    for index, (region, node) in enumerate(callsites):
        wires = {port: signals[region][f"{node.id}_{port}"]
                 for port in ("req_valid", "req_ready", "resp_valid", "resp_ready", "arg0", "result")}
        monitor(f"tap_h{index}", wires)
        permission = f"permit_h{index}"
        raw_ready, gated_valid = f"test_h{index}_raw_ready", f"test_h{index}_gated_valid"
        design.inputs.append(UGLIRPort("input", permission, "i1"))
        design.resources.extend((UGLIRResource("net", raw_ready, "i1"), UGLIRResource("net", gated_valid, "i1")))
        instance = instance_by_region[region]
        design.attachments = [
            replace(attachment, signal=raw_ready) if attachment.instance == instance and attachment.port == f"{node.id}_resp_ready"
            else replace(attachment, signal=gated_valid) if attachment.instance == instance and attachment.port == f"{node.id}_resp_valid"
            else attachment for attachment in design.attachments
        ]
        design.assigns.extend((
            UGLIRAssign(wires["resp_ready"], f"{raw_ready} & {permission}"),
            UGLIRAssign(gated_valid, f"{wires['resp_valid']} & {permission}"),
        ))
    return design


def _substitute_variable_latency_helper(design):
    """Replace only helper implementation, preserving every caller and port.

    This test component computes the same scalar function, but varies request
    admission by clock phase and response latency by accepted input. No caller
    is rescheduled to accommodate the replacement.
    """
    design = deepcopy(design)
    helper = next(module for module in design.modules if module.name == "uhls_fn_helper")
    helper.resources = [
        UGLIRResource("reg", "test_state", "u2"),
        UGLIRResource("reg", "test_delay", "u4"),
        UGLIRResource("reg", "test_clock", "u3"),
        UGLIRResource("reg", "test_result", "i32"),
    ]
    helper.attachments = []
    helper.muxes = []
    helper.constants = []
    helper.assigns = [
        UGLIRAssign("req_ready", "!rst & (test_state == 0:u2) & (test_clock[1:0] == 2:u2)"),
        UGLIRAssign("resp_valid", "!rst & (test_state == 2:u2)"),
        UGLIRAssign("result", "test_result"),
    ]
    fire = "req_valid & req_ready"
    helper.seq_blocks = [UGLIRSeqBlock("clk", "rst", [
        UGLIRSeqUpdate("test_state", "0:u2"), UGLIRSeqUpdate("test_delay", "0:u4"),
        UGLIRSeqUpdate("test_clock", "0:u3"), UGLIRSeqUpdate("test_result", "0:i32"),
    ], [
        UGLIRSeqUpdate("test_clock", "test_clock + 1:u3"),
        UGLIRSeqUpdate("test_state", f"({fire}) ? 1:u2 : "
                       "(((test_state == 1:u2) & (test_delay == 0:u4)) ? 2:u2 : "
                       "((resp_valid & resp_ready) ? 0:u2 : test_state))"),
        UGLIRSeqUpdate("test_delay", f"({fire}) ? ({{0:u1, x_0[2:0]}} + 3:u4) : "
                       "(((test_state == 1:u2) & (test_delay != 0:u4)) ? "
                       "(test_delay - 1:u4) : test_delay)"),
        UGLIRSeqUpdate("test_result", "x_0 * 3:i32 + 1:i32", fire),
    ])]
    return design


_SHARED_BODY = r"""
        std::vector<CData *> permit = {&b.dut.permit_h0, &b.dut.permit_h1, &b.dut.permit_h2, &b.dut.permit_h3};
        int x = 0, pending = -1, pending_argument = 0;
        int helper_requests = 0, helper_responses = 0, left_requests = 0, right_requests = 0;
        int left_responses = 0, right_responses = 0;
        bool contended = false, helper_request_stalled = false, helper_response_stalled = false;
        int held_argument = 0, held_result = 0;
        auto permissions = [&](bool allow) { for (auto *value : permit) *value = allow; };
        auto clear_observations = [&]() {
            pending = -1; helper_requests = helper_responses = 0;
            left_requests = right_requests = left_responses = right_responses = 0;
            contended = helper_request_stalled = helper_response_stalled = false;
        };
        b.observe = [&]() {
            left_requests += b.dut.tap_left_req_valid && b.dut.tap_left_req_ready;
            right_requests += b.dut.tap_right_req_valid && b.dut.tap_right_req_ready;
            left_responses += b.dut.tap_left_resp_valid && b.dut.tap_left_resp_ready;
            right_responses += b.dut.tap_right_resp_valid && b.dut.tap_right_resp_ready;
            b.check(left_requests <= 1 && right_requests <= 1 && left_responses <= 1 && right_responses <= 1,
                    "independent procedure invocation replayed");
            if (left_responses || right_responses)
                b.check(left_requests == 1 && right_requests == 1,
                        "independent left/right requests were serialized behind retirement");
            int offers = 0, accepts = 0, retires = 0, accepting = -1, retiring = -1;
            for (int i = 0; i < 4; ++i) {
                auto &call = b.calls[i];
                offers += *call.req_valid;
                if (*call.req_valid && *call.req_ready) { ++accepts; accepting = i; }
                if (*call.resp_valid && *call.resp_ready) { ++retires; retiring = i; }
            }
            contended |= offers > 1;
            const bool accept = b.dut.tap_helper_req_valid && b.dut.tap_helper_req_ready;
            const bool retire = b.dut.tap_helper_resp_valid && b.dut.tap_helper_resp_ready;
            b.check(accepts <= 1 && accepts == accept, "shared helper duplicated or lost request acceptance");
            b.check(retires <= 1 && retires == retire, "shared helper duplicated or lost response retirement");
            if (helper_request_stalled)
                b.check(b.dut.tap_helper_req_valid && static_cast<int32_t>(b.dut.tap_helper_arg0) == held_argument,
                        "arbitration changed its grant/payload during request backpressure");
            if (helper_response_stalled)
                b.check(b.dut.tap_helper_resp_valid && static_cast<int32_t>(b.dut.tap_helper_result) == held_result,
                        "shared helper response changed while its selected caller was stalled");
            helper_request_stalled = b.dut.tap_helper_req_valid && !b.dut.tap_helper_req_ready;
            helper_response_stalled = b.dut.tap_helper_resp_valid && !b.dut.tap_helper_resp_ready;
            held_argument = static_cast<int32_t>(b.dut.tap_helper_arg0);
            held_result = static_cast<int32_t>(b.dut.tap_helper_result);
            if (accept) {
                b.check(pending == -1, "capacity-one shared helper accepted overlapping requests");
                pending = accepting;
                pending_argument = static_cast<int32_t>(b.dut.tap_helper_arg0);
                b.check(pending_argument == x + accepting + 1, "request routed with another caller's payload");
                ++helper_requests;
            }
            if (retire) {
                b.check(pending == retiring && pending >= 0, "response delivered to the wrong callsite");
                b.check(static_cast<int32_t>(*b.calls[retiring].result) == pending_argument * 3 + 1,
                        "response payload does not match the retained caller");
                pending = -1; ++helper_responses;
            }
            if (b.dut.resp_valid)
                b.check(helper_responses == 4 && left_responses == 1 && right_responses == 1,
                        "top-level join completed before every independent call");
        };
        auto reset = [&]() {
            b.dut.rst = 1; b.dut.req_valid = 1; b.dut.resp_ready = 1;
            b.tick(); b.tick();
            b.dut.req_valid = 0; b.dut.resp_ready = 0; permissions(false);
            b.dut.rst = 0; b.clear_counts(); clear_observations(); b.idle(5);
        };
        auto begin_blocked = [&](int value) {
            x = value; clear_observations(); permissions(false); b.accept(value);
            b.wait_for([&]() {
                return left_requests == 1 && right_requests == 1 && b.dut.tap_helper_resp_valid;
            }, "independent callers did not both start before shared-helper retirement");
            b.check(helper_requests == 1 && helper_responses == 0,
                    "response backpressure failed to retain the selected owner");
            for (int i = 0; i < 8; ++i) b.tick();
            b.check(contended, "test never offered concurrent requests to the shared helper");
            b.check(helper_requests == 1 && helper_responses == 0,
                    "another request bypassed the blocked shared response");
        };
        permissions(false); reset();
        for (int value : {3, -4, 12}) {
            begin_blocked(value); permissions(true); b.retire(value * 19 + 40);
            b.check(helper_requests == 4 && helper_responses == 4 && pending == -1,
                    "shared function reuse lost or duplicated a transaction");
            for (auto &call : b.calls)
                b.check(call.requests == 1 && call.responses == 1, "one shared callsite failed to retire exactly once");
        }
        begin_blocked(9); reset(); b.idle(15);
        begin_blocked(-2); permissions(true); b.retire(2);
        b.check(helper_requests == 4 && helper_responses == 4,
                "reset left stale arbitration ownership or call progress");
"""


class ModularConcurrencyTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
    def test_independent_call_endpoints_progress_and_capture_once_under_stalls(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library, fsm = _lower(_CALLER_SOURCE, "concurrent_case", encoding)
                caller = next(module for module in design.modules if module.name == "uhls_fn_concurrent_case")
                calls = [node for node in fsm.get_region("proc_concurrent_case").nodes if node.opcode == "call"]
                self.assertEqual([node.operands[0] for node in calls], ["left", "right", "follow", "left"])
                harness = _harness(caller.name, [_endpoint(str(index), node.id) for index, node in enumerate(calls)], _CALLER_BODY)
                _simulate(self, caller, library, harness)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
    def test_shared_helper_arbitrates_concurrent_calls_and_accepts_latency_substitution(self):
        for encoding in ("binary", "one_hot"):
            for substitute in (False, True):
                with self.subTest(encoding=encoding, substitute=substitute):
                    design, library, fsm = _lower(_SHARED_SOURCE, "shared_case", encoding)
                    instances = [resource for resource in design.resources if resource.kind == "inst"]
                    self.assertEqual(sum(resource.target == "proc_helper" for resource in instances), 1)
                    design = _observe_shared_composition(design, fsm)
                    if substitute:
                        design = _substitute_variable_latency_helper(design)
                    harness = _harness(design.name, [_endpoint(f"helper caller {index}", f"tap_h{index}") for index in range(4)], _SHARED_BODY)
                    _simulate(self, design, library, harness)


if __name__ == "__main__":
    unittest.main()
