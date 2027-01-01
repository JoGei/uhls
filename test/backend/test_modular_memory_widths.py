"""Exercise payload bits and byte enables at the bare addressed interface."""

import shutil
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import parse_module
from test.backend.test_modular_concurrency import _simulate
from test.backend.test_modular_rtl import _library_and_graph


_BENCH = r'''
#include "Vwidth_case.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vwidth_case dut;
    constexpr unsigned width = WIDTH_BITS;
    constexpr uint64_t mask = WIDTH_MASK;
    auto check = [](bool ok) { if (!ok) throw std::runtime_error("memory width/byte-enable mismatch"); };
    auto edge = [&]() { dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval(); };
    dut.clk = 0; dut.rst = 1; dut.req_valid = 0; dut.resp_ready = 0;
    dut.mem_A_req_ready = 0; dut.mem_A_resp_valid = 0; dut.mem_A_rdata = 0;
    edge(); edge(); dut.rst = 0;
    for (uint64_t pattern : {UINT64_C(0), UINT64_C(0xffffffffffffffff),
                            UINT64_C(0x8123fedc8765ba98), UINT64_C(0x13572468abcdef01)}) {
        uint64_t resident = 0;
        int requests = 0;
        dut.x_0 = pattern & mask; dut.req_valid = 1; dut.eval();
        check(dut.req_ready); edge(); dut.req_valid = 0;
        for (int cycle = 0; cycle < 200; ++cycle) {
            dut.mem_A_req_ready = 1; dut.mem_A_resp_valid = 0; dut.eval();
            dut.mem_A_resp_valid = dut.mem_A_req_valid;
            dut.mem_A_rdata = resident; dut.eval();
            if (dut.mem_A_req_valid) {
                check(dut.mem_A_resp_ready && dut.mem_A_addr == 1);
                check(dut.mem_A_be == ((1U << (width / 8)) - 1));
                check(requests < 2 && static_cast<bool>(dut.mem_A_write) == (requests == 0));
                if (dut.mem_A_write) {
                    check((static_cast<uint64_t>(dut.mem_A_wdata) & mask) == (pattern & mask));
                    resident = dut.mem_A_wdata;
                }
                ++requests;
            }
            bool done = dut.resp_valid;
            edge();
            if (done) break;
        }
        check(dut.resp_valid && requests == 2);
        check((static_cast<uint64_t>(dut.result) & mask) == (pattern & mask));
        dut.resp_ready = 1; dut.mem_A_resp_valid = 0; edge(); dut.resp_ready = 0;
        for (int cycle = 0; !dut.req_ready && cycle < 10; ++cycle) edge();
        check(dut.req_ready);
    }
    std::cout << "concurrency checks passed: payload bits and byte enables\n";
}
'''


class ModularMemoryInterfaceTests(unittest.TestCase):
    def test_memory_ports_cannot_shadow_scalar_inputs(self):
        library, graph = _library_and_graph()
        module = parse_module("""func collision_case(A:i32[2], mem_A_addr:i32) -> i32
block entry:
    value:i32 = load A[0:i32]
    result:i32 = add value, mem_A_addr
    ret result
""")
        design = lower_module_to_seq(module, top="collision_case")
        design = lower_seq_to_alloc(design, executability_graph=graph)
        design = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(design)))
        with self.assertRaisesRegex(ValueError, "memory ports collide.*mem_A_addr"):
            lower_fsm_to_uglir(design, component_library=library)


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
class ModularMemoryWidthTests(unittest.TestCase):
    def test_signed_unsigned_byte_halfword_and_wide_transactions(self):
        library, graph = _library_and_graph()
        for width in (8, 16, 64):
            for signed in (True, False):
                with self.subTest(width=width, signed=signed):
                    c_type = f"{'int' if signed else 'uint'}{min(width, 32)}_t"
                    source = f"{c_type} width_case({c_type} A[2], {c_type} x) {{ A[1] = x; return A[1]; }}"
                    design = lower_module_to_seq(lower_source_to_uir(source), top="width_case")
                    if width == 64:
                        # µC/µIR expose 8/16/32-bit types. A saved µhIR artifact
                        # may also carry wider integer payloads; its element
                        # indices remain 32 bits.
                        old_type = "i32" if signed else "u32"
                        word_type = "i64" if signed else "u64"
                        text = format_uhir(design).replace(old_type, word_type)
                        design = parse_uhir(text.replace(f"1:{word_type}", "1:i32"))
                    design = lower_seq_to_alloc(design, executability_graph=graph)
                    design = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(design)))
                    glue = parse_uglir(format_uglir(lower_fsm_to_uglir(design, component_library=library)))
                    harness = _BENCH.replace("WIDTH_BITS", str(width)).replace("WIDTH_MASK", f"UINT64_C({(1 << width) - 1})")
                    _simulate(self, glue, library, harness)
