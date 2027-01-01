"""Executable integration of retained memory channels with host bus windows."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import shutil
import unittest

from uhls.backend.hls import (
    lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir,
    lower_sched_to_bind, wrap_uglir_design,
)
from uhls.backend.hls.rtl.verilator import VerilatorWrappedRunner
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.uglir.model import UGLIRAssign, UGLIRPort, UGLIRResource
from uhls.backend.hls.uglir.memory import memory_channel_types
from uhls.backend.hls.uhir import lower_module_to_seq, lower_seq_to_alloc
from uhls.frontend import lower_source_to_uir
from test.backend.test_modular_concurrency import _simulate
from test.backend.test_modular_rtl import _library_and_graph


def _memory_design(element_type="int32_t"):
    library, graph = _library_and_graph()
    source = f"""
        {element_type} memory_helper({element_type} A[4], int32_t i, {element_type} x) {{
            A[i] = x;
            return A[i];
        }}
        {element_type} wrapped_memory({element_type} A[4], int32_t i, {element_type} x) {{
            return memory_helper(A, i, x);
        }}
    """
    design = lower_module_to_seq(lower_source_to_uir(source), top="wrapped_memory")
    design = lower_seq_to_alloc(design, executability_graph=graph)
    design = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(design)))
    return lower_fsm_to_uglir(design, component_library=library), library


class ModularMemoryAdapterTests(unittest.TestCase):
    def test_unsized_windows_and_overlap_validation(self):
        original, library = _memory_design()
        for protocol in ("obi", "wishbone"):
            with self.subTest(protocol=protocol):
                unsized = deepcopy(original)
                marker = next(resource for resource in unsized.resources if resource.kind == "port")
                unsized.resources = [replace(resource, value="handshaked_memory<word_t=i32>") if resource is marker else resource for resource in unsized.resources]
                wrapped = wrap_uglir_design(unsized, "slave", protocol, component_library=library)
                window = next(entry for entry in wrapped.address_maps[0].entries if entry.kind == "memory")
                self.assertEqual(window.attributes["depth"], 1024)
                self.assertEqual(window.attributes["span"], "32'h0000_1000")

                two = deepcopy(original)
                first = next(resource for resource in two.resources if resource.kind == "port")
                two.resources = [replace(resource, value="handshaked_memory<word_t=i32, word_len=1024>") if resource is first else resource for resource in two.resources]
                for field, (direction, type_name) in memory_channel_types("i32").items():
                    port = UGLIRPort(direction, f"mem_B_{field}", type_name)
                    (two.inputs if direction == "input" else two.outputs).append(port)
                    if direction == "output":
                        two.assigns.append(UGLIRAssign(port.name, "0"))
                two.resources.append(UGLIRResource("port", "mem_B", "handshaked_memory<word_t=i32, word_len=1025>", "B"))
                # The final window may safely extend past its nominal slot.
                wrapped = wrap_uglir_design(two, "slave", protocol, component_library=library)
                self.assertEqual([entry.attributes["depth"] for entry in wrapped.address_maps[0].entries if entry.kind == "memory"], [1024, 1025])
                two.resources = [replace(resource, value="handshaked_memory<word_t=i32, word_len=1025>") if resource.id == first.id else resource for resource in two.resources]
                with self.assertRaisesRegex(ValueError, "memory windows 'A' and 'B' overlap"):
                    wrap_uglir_design(two, "slave", protocol, component_library=library)

    def test_host_windows_reject_unsupported_element_width(self):
        design, library = _memory_design("int16_t")
        # The bare channel remains usable; only the 32-bit host-window profile
        # rejects a width that its address layout cannot currently represent.
        self.assertIn("mem_A_rdata", {port.name for port in design.inputs})
        for protocol in ("obi", "wishbone"):
            with self.subTest(protocol=protocol), self.assertRaisesRegex(ValueError, "require 32-bit elements"):
                wrap_uglir_design(design, "slave", protocol, component_library=library)

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_memory_windows_execute_hierarchy_and_preserve_byte_lanes(self):
        original, library = _memory_design()
        original_text = format_uglir(original)
        # Present explicit byte masks to the adapter. Normal typed source stores
        # use every lane, but the exposed transaction contract accepts masks.
        requester = deepcopy(original)
        requester.inputs.append(UGLIRPort("input", "lane_mask", "u4"))
        requester.assigns = [
            UGLIRAssign(assign.target, "lane_mask") if assign.target == "mem_A_be" else assign
            for assign in requester.assigns
        ]
        for protocol in ("obi", "wishbone"):
            with self.subTest(protocol=protocol):
                wrapped = wrap_uglir_design(requester, "slave", protocol, component_library=library)
                self.assertEqual({module.name for module in wrapped.modules}, {module.name for module in original.modules})
                memory_entries = [entry for entry in wrapped.address_maps[0].entries if entry.kind == "memory"]
                self.assertEqual([entry.name for entry in memory_entries], ["A"])
                wrapped = parse_uglir(format_uglir(wrapped))
                runner = VerilatorWrappedRunner(wrapped, component_library=library, library_root=Path.cwd())
                try:
                    for mask in (0, 1, 2, 5, 15):
                        before = [0x12345678, 0x56781234, 17, 91]
                        replacement = 0xDEADBEEF
                        lane_bits = sum(0xFF << (8 * lane) for lane in range(4) if mask & (1 << lane))
                        expected = (before[1] & ~lane_bits) | (replacement & lane_bits)
                        result = runner.invoke(
                            {"i_0": 1, "x_0": replacement, "lane_mask": mask}, {"A": before}
                        )
                        self.assertEqual(result.return_value & 0xFFFFFFFF, expected)
                        self.assertEqual(result.updated_arrays["A"], [before[0], expected, before[2], before[3]])
                finally:
                    runner.close()
        self.assertEqual(format_uglir(original), original_text, "wrapping must not mutate the bare design")

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_host_memory_transactions_wait_for_accelerator_ownership(self):
        design, library = _memory_design()
        for protocol in ("obi", "wishbone"):
            with self.subTest(protocol=protocol):
                wrapped = wrap_uglir_design(design, "slave", protocol, component_library=library)
                if protocol == "obi":
                    initialize = "dut.obi_req_i=0; dut.obi_we_i=0; dut.obi_addr_i=0; dut.obi_wdata_i=0; dut.obi_be_i=15; dut.obi_rready_i=1;"
                    offer = "dut.obi_addr_i=address; dut.obi_we_i=write; dut.obi_wdata_i=value; dut.obi_req_i=1;"
                    accepted = "dut.obi_gnt_o"
                    clear = "dut.obi_req_i=0;"
                    response = "for(int n=0;n<1000;n++){ dut.eval(); if(dut.obi_rvalid_o){ data=dut.obi_rdata_o; tick(); return data; } tick(); } throw std::runtime_error(\"response timeout\");"
                    sample = ""
                else:
                    initialize = "dut.wb_cyc_i=0; dut.wb_stb_i=0; dut.wb_we_i=0; dut.wb_adr_i=0; dut.wb_dat_i=0; dut.wb_sel_i=15;"
                    offer = "dut.wb_adr_i=address; dut.wb_we_i=write; dut.wb_dat_i=value; dut.wb_cyc_i=1; dut.wb_stb_i=1;"
                    accepted = "dut.wb_ack_o"
                    clear = "dut.wb_cyc_i=0; dut.wb_stb_i=0;"
                    response = "return data;"
                    sample = "data=dut.wb_dat_o;"
                harness = r'''
#include "Vwrapped_memory.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vwrapped_memory dut;
    auto check=[](bool ok){if(!ok) throw std::runtime_error("host memory ownership mismatch");};
    auto tick=[&](){dut.clk=0;dut.eval();dut.clk=1;dut.eval();dut.clk=0;dut.eval();};
    dut.clk=0; dut.rst=1; _INITIALIZE_
    tick();tick();dut.rst=0;tick();
    int stalls=0;
    auto access=[&](uint32_t address, bool write, uint32_t value) {
        _OFFER_
        uint32_t data=0; bool fired=false; stalls=0;
        for(int n=0;n<1000;n++) {
            dut.eval(); bool ready=(_ACCEPTED_);
            if(ready){_SAMPLE_}
            tick(); if(ready){fired=true;break;} ++stalls;
        }
        if(!fired) throw std::runtime_error("request timeout");
        _CLEAR_
        _RESPONSE_
    };
    access(0x1000,true,17);
    access(0x100,true,0); // index
    access(0x104,true,0x5a5a); // value
    access(0,true,1); // start
    check(access(0x1000,false,0)==0x5a5a);
    check(stalls>0); // the read was offered during accelerator ownership
    check(access(0x200,false,0)==0x5a5a);
    access(0x104,true,0x7b7b);
    access(0,true,1);
    access(0x1000,true,0x1234);
    check(stalls>0); // a blocked host write must neither vanish nor race
    check(access(0x200,false,0)==0x7b7b);
    check(access(0x1000,false,0)==0x1234);
    std::cout << "concurrency checks passed\n";
}
'''
                for key, value in {
                    "_INITIALIZE_": initialize, "_OFFER_": offer, "_ACCEPTED_": accepted,
                    "_SAMPLE_": sample, "_CLEAR_": clear, "_RESPONSE_": response,
                }.items():
                    harness = harness.replace(key, value)
                _simulate(self, wrapped, library, harness)


if __name__ == "__main__":
    unittest.main()
