"""Blocking stream events use real scheduled controllers and held RTL storage."""

from copy import deepcopy
import shutil
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.sched.builtin.alap import ALAPScheduler
from uhls.backend.hls.uglir import (
    UGLIRDesign, UGLIRPort, UGLIRResource, UGLIRSeqBlock, UGLIRSeqUpdate,
    format_uglir, parse_uglir,
)
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import format_module, parse_module

from test.backend.test_modular_concurrency import _simulate
from test.backend.test_modular_rtl import _library_and_graph


_SOURCE = """
uint8_t stream_stage(uhls_stream_reader_u8 A, uhls_stream_reader_u8 B,
                     uhls_stream_writer_u8 C) {
    uint8_t first = uhls_stream_read(A);
    uint8_t second = uhls_stream_read(B);
    uhls_stream_write(C, first);
    uhls_stream_write(C, second);
    uhls_stream_read(A);
    return first;
}
"""


def _lower(source=_SOURCE, *, encoding="binary", algorithm="asap"):
    library, graph = _library_and_graph()
    module = parse_module(format_module(lower_source_to_uir(source)))
    stages = {}

    def roundtrip(design):
        text = format_uhir(design)
        parsed = parse_uhir(text)
        if format_uhir(parsed) != text:
            raise AssertionError(f"noncanonical {design.stage} roundtrip")
        stages[design.stage] = parsed
        return parsed

    seq = roundtrip(lower_module_to_seq(module, top="stream_stage"))
    alloc = roundtrip(lower_seq_to_alloc(seq, executability_graph=graph))
    scheduler = None if algorithm == "asap" else ALAPScheduler(sgu_latency_max={"mode": "asap", "slack": 2})
    sched = roundtrip(lower_alloc_to_sched(alloc, scheduler=scheduler))
    bound = roundtrip(lower_sched_to_bind(sched))
    fsm = roundtrip(lower_bind_to_fsm(bound, encoding=encoding))
    glue = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, library)))
    return glue, library, stages


_BENCH = r"""
#include "Vstream_stage.h"
#include "verilated.h"
#include <iostream>
#include <stdexcept>

struct Bench {
    Vstream_stage d;
    static void check(bool value, const char* message) {
        if (!value) throw std::runtime_error(message);
    }
    void settle() { d.clk = 0; d.eval(); }
    void tick() { settle(); d.clk = 1; d.eval(); settle(); }
    void reset() {
        d.rst = 1; d.req_valid = 1; d.resp_ready = 1;
        d.stream_A_valid = 1; d.stream_B_valid = 1; d.stream_C_ready = 1;
        settle();
        check(!d.req_ready && !d.resp_valid && !d.stream_A_ready &&
              !d.stream_B_ready && !d.stream_C_valid, "reset did not mask transfers");
        tick(); tick();
        d.rst = 0; d.req_valid = 0; d.resp_ready = 0;
        d.stream_A_valid = 0; d.stream_B_valid = 0; d.stream_C_ready = 0;
        for (int i=0; i<4; ++i) {
            settle();
            check(d.req_ready && !d.resp_valid && !d.stream_A_ready &&
                  !d.stream_B_ready && !d.stream_C_valid, "stale event after reset");
            tick();
        }
    }
    template<class P> void wait(P condition, const char* message) {
        for (int i=0; i<80; ++i) { settle(); if (condition()) return; tick(); }
        throw std::runtime_error(message);
    }
    void begin() {
        wait([&]{return d.req_ready;}, "no request admission");
        d.req_valid = 1; tick(); d.req_valid = 0;
    }
    void first(int value) {
        wait([&]{return d.stream_A_ready;}, "first read not offered");
        check(!d.stream_B_ready && !d.stream_C_valid, "later effect bypassed first read");
        for (int i=0; i<32; ++i) { tick(); check(d.stream_A_ready, "blocked read withdrew ready"); }
        d.stream_A_data = value; d.stream_A_valid = 1; tick();
        d.stream_A_valid = 0; d.stream_A_data = 231;
    }
    void second(int value) {
        wait([&]{return d.stream_B_ready;}, "second read not offered");
        for (int i=0; i<32; ++i) {
            check(!d.stream_A_ready && !d.stream_C_valid, "read order changed under stall"); tick();
        }
        d.stream_B_data = value; d.stream_B_valid = 1; tick();
        d.stream_B_valid = 0; d.stream_B_data = 232;
    }
    void write(int value) {
        wait([&]{return d.stream_C_valid;}, "write not offered");
        for (int i=0; i<32; ++i) {
            check(d.stream_C_valid && d.stream_C_data == value, "blocked write changed payload");
            check(!d.stream_A_ready && !d.stream_B_ready, "later read bypassed blocked write"); tick();
        }
        d.stream_C_ready = 1; tick(); d.stream_C_ready = 0;
    }
    void finish(int value) {
        wait([&]{return d.stream_A_ready;}, "unused read was eliminated");
        for (int i=0; i<32; ++i) { check(!d.resp_valid, "returned before unused read completed"); tick(); }
        d.stream_A_data = 199; d.stream_A_valid = 1; tick(); d.stream_A_valid = 0;
        wait([&]{return d.resp_valid;}, "missing result");
        for (int i=0; i<32; ++i) {
            check(d.resp_valid && d.result == value && !d.req_ready, "blocked result changed or readmitted");
            check(!d.stream_A_ready && !d.stream_B_ready && !d.stream_C_valid, "completed stream operation replayed"); tick();
        }
        d.resp_ready = 1; tick(); d.resp_ready = 0;
    }
};
int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    try {
        Bench b; b.reset();
        b.begin(); b.first(17); b.reset();
        b.begin(); b.first(21); b.second(89);
        b.wait([&]{return b.d.stream_C_valid;}, "no held write before reset"); b.reset();
        for (int invocation=0; invocation<2; ++invocation) {
            b.begin(); b.first(31 + invocation); b.second(97 + invocation);
            b.write(31 + invocation); b.write(97 + invocation); b.finish(31 + invocation);
        }
        b.reset(); b.d.final();
        std::cout << "concurrency checks passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
"""


class StreamStageTests(unittest.TestCase):
    def test_fifo_typed_literal_enable_roundtrips_and_unknown_signal_rejects(self):
        design = UGLIRDesign("typed_enable")
        design.inputs = [UGLIRPort("input", "clk", "clock"),
                         UGLIRPort("input", "rst", "i1"),
                         UGLIRPort("input", "push", "i1"), UGLIRPort("input", "tail", "u1")]
        design.resources = [UGLIRResource("reg", "word", "u8")]
        design.seq_blocks = [UGLIRSeqBlock("clk", "rst", reset_updates=[UGLIRSeqUpdate("word", "0:u8")], updates=[
            UGLIRSeqUpdate("word", "7:u8", "push & (tail == 0:u1)"),
        ])]
        self.assertEqual(parse_uglir(format_uglir(design)), design)
        with self.assertRaisesRegex(ValueError, "unknown signal"):
            parse_uglir(format_uglir(design).replace("tail ==", "misspelled_tail =="))

    def test_roundtrip_effect_order_and_saved_controller_validation(self):
        for encoding in ("binary", "one_hot"):
            for algorithm in ("asap", "alap"):
                with self.subTest(encoding=encoding, algorithm=algorithm):
                    glue, library, stages = _lower(encoding=encoding, algorithm=algorithm)
                    self.assertEqual(parse_uglir(format_uglir(glue)), glue)
                    self.assertFalse(any(port.name in {"A", "B", "C"} for port in glue.inputs))
                    fsm = stages["fsm"]
                    source = next(node for node in fsm.regions[0].nodes if node.attributes.get("role") == "source")
                    self.assertEqual(source.attributes["param_types"],
                                     ("istream<u8>", "istream<u8>", "ostream<u8>"))
                    self.assertEqual(source.attributes["contract_unknown_reason"], "stream_backpressure")
                    effects = [node for node in fsm.regions[0].nodes if node.opcode in {"pop", "push"}]
                    self.assertEqual(len(effects), 5)
                    self.assertEqual(len({n.attributes["result_register"] for n in effects if n.opcode == "pop"}), 3)
                    damaged = deepcopy(fsm)
                    damaged.controllers[0].emits.pop()
                    with self.assertRaisesRegex(ValueError, "stale modular controller"):
                        lower_fsm_to_uglir(damaged, library)
                    missing_trace = deepcopy(stages["alloc"])
                    next(n for n in missing_trace.regions[0].nodes if n.attributes.get("role") == "source").attributes["effect_order"] = ()
                    with self.assertRaisesRegex(ValueError, "effect_order"):
                        lower_alloc_to_sched(missing_trace)

    def test_unsupported_control_is_rejected(self):
        source = """uint8_t stream_stage(uhls_stream_reader_u8 A) {
            uint8_t x = 0; uint8_t i;
            for (i = 0; i < 2; i = i + 1) { x = uhls_stream_read(A); }
            return x;
        }"""
        with self.assertRaisesRegex(ValueError, "requires a zero initial induction value and a typed literal bound"):
            _lower(source)

    def test_saved_endpoint_direction_and_payload_types_are_validated(self):
        _, _, stages = _lower()
        for mutation in ("direction", "payload"):
            with self.subTest(mutation=mutation):
                damaged = deepcopy(stages["alloc"])
                region = next(region for region in damaged.regions if region.kind == "procedure")
                write = next(node for node in region.nodes if node.opcode == "push")
                write.operands = (("A", write.operands[1]) if mutation == "direction" else ("C", "7:u16"))
                with self.assertRaisesRegex(ValueError, "directional endpoint|exactly element type"):
                    lower_alloc_to_sched(damaged)

    def test_zero_effect_stage_keeps_declared_endpoints(self):
        source = """uint8_t stream_stage(uhls_stream_reader_u8 A,
                        uhls_stream_writer_u8 C) { return (uint8_t)0; }"""
        glue, _, _ = _lower(source)
        inputs = {port.name for port in glue.inputs}
        outputs = {port.name for port in glue.outputs}
        self.assertTrue({"stream_A_valid", "stream_A_data", "stream_C_ready"} <= inputs)
        self.assertTrue({"stream_A_ready", "stream_C_valid", "stream_C_data"} <= outputs)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator required")
    def test_rtl_stalls_capture_reset_and_repeated_activation(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library, _ = _lower(encoding=encoding)
                _simulate(self, design, library, _BENCH)


if __name__ == "__main__":
    unittest.main()
