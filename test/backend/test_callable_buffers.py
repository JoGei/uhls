"""Registered callable boundaries retain one invocation through both channels."""

import shutil
import unittest

from uhls.backend.hls import lower_fsm_to_uglir
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.uglir.call_buffer import build_call_buffer
from uhls.backend.hls.uhir.model import UHIRDesign
from uhls.frontend import lower_source_to_uir
from test.backend.test_callable_linking import _compile
from test.backend.test_modular_concurrency import _simulate
from test.backend.test_modular_rtl import _library_and_graph


# Legal source names must not collide with the adapter's private indexed ports.
_PARAMETERS = (("callee_req_valid", "i64"), ("arg0", "i16"),
               ("callee_arg0", "u32"), ("object", "memref<i32,8>"))


_BENCH = r'''
#include "V_TOP_.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

struct Payload { uint64_t wide; uint16_t small; uint32_t bits, object; };
struct Bench {
    V_TOP_ dut;
    unsigned accepted = 0, forwarded = 0, completed = 0, retired = 0;
    unsigned cycle = 0;
    Payload held{};
    uint64_t result = 0;
    void check(bool okay, const char *reason) {
        if (!okay) throw std::runtime_error("cycle " + std::to_string(cycle) + ": " + reason);
    }
    void settle() { dut.clk = 0; dut.eval(); }
    void tick() {
        settle();
        if (dut.rst) {
            check(!dut.req_ready && !dut.resp_valid &&
                  !dut.callee_req_valid && !dut.callee_resp_ready, "reset exposed a transfer");
        } else {
            accepted += dut.req_valid && dut.req_ready;
            forwarded += dut.callee_req_valid && dut.callee_req_ready;
            completed += dut.callee_resp_valid && dut.callee_resp_ready;
            retired += dut.resp_valid && dut.resp_ready;
            check(accepted >= retired && accepted - retired <= 1, "end-to-end capacity exceeded");
            check(forwarded <= accepted && completed <= forwarded && retired <= completed,
                  "channel transfer lost its invocation");
        }
        dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval(); ++cycle;
    }
    void idle(unsigned count = 5) {
        for (unsigned i = 0; i < count; ++i) {
            settle();
            check(dut.req_ready && !dut.resp_valid && !dut.callee_req_valid && !dut.callee_resp_ready,
                  "idle replayed a request or response");
            tick();
        }
    }
    void reset() {
        dut.rst = 1; dut.req_valid = dut.resp_ready = 1;
        dut.callee_req_ready = dut.callee_resp_valid = 1;
        tick(); tick();
        accepted = forwarded = completed = retired = 0;
        dut.req_valid = dut.resp_ready = dut.callee_req_ready = dut.callee_resp_valid = 0;
        dut.rst = 0; idle();
    }
    void drive(Payload value) {
        dut.arg0 = value.wide; dut.arg1 = value.small;
        dut.arg2 = value.bits; dut.arg3 = value.object;
    }
    void check_payload() {
        check(dut.callee_arg0 == held.wide && dut.callee_arg1 == held.small &&
              dut.callee_arg2 == held.bits && dut.callee_arg3 == held.object,
              "request payload lost width, sign bits, or memory selector");
    }
    void accept(Payload value) {
        held = value; drive(value); dut.req_valid = 1; dut.callee_req_ready = 0; settle();
        check(dut.req_ready && !dut.callee_req_valid, "request bypassed its register");
        tick(); dut.req_valid = 0;
        drive({~value.wide, uint16_t(~value.small), ~value.bits, ~value.object});
        for (unsigned i = 0; i < 8; ++i) {
            settle(); check(!dut.req_ready && dut.callee_req_valid && !dut.resp_valid,
                            "held request vanished or admitted another invocation");
            check_payload(); tick();
        }
        check(accepted == 1 && forwarded == 0, "stalled request transferred incorrectly");
    }
    void forward() {
        dut.callee_req_ready = 1; settle(); check_payload();
        check(dut.callee_req_valid, "request did not reach callee"); tick();
        dut.callee_req_ready = 0;
        for (unsigned i = 0; i < 3; ++i) {
            settle(); check(!dut.req_ready && !dut.callee_req_valid && dut.callee_resp_ready,
                            "executing invocation replayed or lost response capacity"); tick();
        }
        check(forwarded == 1, "callee did not accept exactly once");
    }
    void respond(uint64_t value) {
        result = value;
        _DRIVE_RESULT_
        dut.callee_resp_valid = 1; settle();
        check(dut.callee_resp_ready && !dut.resp_valid, "response bypassed its register");
        tick(); dut.callee_resp_valid = 0;
        _POISON_RESULT_
        settle(); check(dut.resp_valid, "registered completion was not retained");
        _CHECK_RESULT_
    }
    void retire() {
        // The callee is idle again, but the upstream invocation still occupies
        // capacity until its registered response is accepted.
        dut.req_valid = 1; dut.callee_req_ready = 1;
        for (unsigned i = 0; i < 32; ++i) {
            settle();
            check(!dut.req_ready && dut.resp_valid && !dut.callee_req_valid && !dut.callee_resp_ready,
                  "held response admitted or replayed another invocation");
            _CHECK_RESULT_
            tick();
        }
        dut.resp_ready = 1; settle();
        check(!dut.req_ready, "retirement edge admitted a replacement request");
        tick(); dut.req_valid = dut.resp_ready = dut.callee_req_ready = 0;
        check(accepted == 1 && forwarded == 1 && completed == 1 && retired == 1,
              "invocation did not transfer exactly once on each boundary");
        idle(); accepted = forwarded = completed = retired = 0;
    }
};

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    try {
        Bench b; b.dut.clk = 0; b.reset();
        const Payload first{UINT64_C(0x8123fedc8765ba98), 0x8001, 0xfedcba98u, 0x13572468u};
        const Payload second{UINT64_C(0xffffffffffffffff), 0xffff, 0x80000000u, 0xffffffffu};
        for (unsigned abort = 0; abort < 3; ++abort) {
            b.accept(first);
            if (abort >= 1) b.forward();
            if (abort >= 2) b.respond(UINT64_C(0xfedcba9876543210));
            b.reset();
            b.accept(second); b.forward(); b.respond(UINT64_C(0x8123456789abcdef)); b.retire();
        }
        b.accept(first); b.forward(); b.respond(UINT64_C(0xffffffffffffffff)); b.retire();
        b.dut.final(); std::cout << "concurrency checks passed: registered callable buffers\n";
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
'''


class CallableBufferCompositionTests(unittest.TestCase):
    def test_buffers_preserve_function_definitions_and_outer_memory_interface(self):
        library, _ = _library_and_graph()
        module = lower_source_to_uir("""
int32_t helper(int32_t callee_req_valid, int16_t arg0, uint32_t callee_arg0, int32_t A[8]) {
    return A[0] + callee_req_valid;
}
int32_t caller(int32_t callee_req_valid, int16_t arg0, uint32_t callee_arg0, int32_t A[8]) {
    return helper(callee_req_valid, arg0, callee_arg0, A);
}
""")
        fsm = _compile(self, module, "caller", library)
        plain = lower_fsm_to_uglir(fsm, component_library=library)
        buffered = lower_fsm_to_uglir(fsm, component_library=library, buffer_calls=True)
        self.assertEqual(buffered.inputs, plain.inputs)
        self.assertEqual(buffered.outputs, plain.outputs)
        self.assertIn("mem_A_req_valid", {port.name for port in buffered.outputs})
        self.assertIn("mem_A_resp_valid", {port.name for port in buffered.inputs})
        original = {item.name: format_uglir(item) for item in plain.modules}
        self.assertEqual({item.name: format_uglir(item) for item in buffered.modules
                          if item.name in original}, original)
        additions = [item for item in buffered.modules if item.name not in original]
        self.assertEqual([item.name for item in additions], ["uhls_call_buffer_helper"])
        instances = [item for item in buffered.resources if item.kind == "inst"]
        self.assertEqual(sum(item.value == "uhls_fn_helper" for item in instances), 1)
        self.assertEqual([(item.id, item.target) for item in instances
                          if item.value == "uhls_call_buffer_helper"],
                         [("u_buffer_proc_helper", "buffer_proc_helper")])
        # Parsing normalizes redundant parentheses in existing controller guards.
        saved = parse_uglir(format_uglir(buffered))
        self.assertEqual(parse_uglir(format_uglir(saved)), saved)

    def test_option_rejects_nonmodular_artifacts(self):
        with self.assertRaisesRegex(ValueError, "modular"):
            lower_fsm_to_uglir(UHIRDesign(name="legacy", stage="fsm"), buffer_calls=True)


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required for callable buffer execution")
class CallableBufferRTLTests(unittest.TestCase):
    def test_wide_arguments_memory_selector_and_void_completion_survive_holds_and_reset(self):
        for return_type in ("i64", "void"):
            with self.subTest(return_type=return_type):
                design = build_call_buffer("payload_case", _PARAMETERS, return_type)
                self.assertEqual(parse_uglir(format_uglir(design)), design)
                self.assertEqual(next(port.type for port in design.inputs if port.name == "arg3"), "u32")
                harness = _BENCH.replace("_TOP_", design.name)
                harness = harness.replace("_DRIVE_RESULT_", "dut.callee_result = value;" if return_type != "void" else "")
                harness = harness.replace("_POISON_RESULT_", "dut.callee_result = ~value;" if return_type != "void" else "")
                harness = harness.replace("_CHECK_RESULT_", 'check(dut.result == result, "held response payload changed");'
                                          if return_type != "void" else "")
                if return_type == "void":
                    self.assertFalse(any(port.name in {"result", "callee_result"}
                                         for port in (*design.inputs, *design.outputs)))
                _simulate(self, design, {}, harness)


if __name__ == "__main__":
    unittest.main()
