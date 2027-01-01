"""Flat modular hardware must preserve multidimensional source semantics."""

from __future__ import annotations

import shutil
import unittest

from uhls.backend.hls import lower_fsm_to_uglir, wrap_uglir_design
from uhls.backend.hls.memory import local_arrays
from uhls.backend.hls.rtl.verilator import VerilatorWrappedRunner
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.frontend import lower_source_to_uir
from test.backend.test_local_arrays import _compile, _simulate
from test.backend.test_modular_rtl import _GENERIC, _library_and_graph
from test.regression.test_multidim_arrays import (
    EXTERNAL_COLUMNS, EXTERNAL_SOURCE, EXTERNAL_VECTORS, FIXTURE, VECTORS, reference,
    LOOP_FIXTURE, LOOP_VECTORS, loop_reference,
)


_BENCH = r'''
#include "Vmultidim_arrays.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
int main() {
    Vmultidim_arrays d;
    auto check=[](bool ok){if(!ok) throw std::runtime_error("multidimensional hierarchy mismatch");};
    auto tick=[&](){d.clk=0;d.eval();d.clk=1;d.eval();d.clk=0;d.eval();};
    auto reset=[&](){d.rst=_ASSERT_;d.req_valid=0;d.resp_ready=0;tick();tick();
                    check(!d.req_ready && !d.resp_valid);d.rst=_RELEASE_;tick();};
    auto start=[&](uint32_t seed,unsigned row,unsigned column){
        d.seed_0=seed;d.row_0=row;d.column_0=column;d.req_valid=1;d.eval();check(d.req_ready);
        tick();d.req_valid=0;d.seed_0=0xdeadbeef;d.row_0=99;d.column_0=99;
    };
    auto finish=[&](uint32_t expected){
        bool done=false;
        for(int n=0;n<20000;n++){d.eval();if(d.resp_valid){done=true;break;}tick();}
        check(done && d.result==expected);
        for(int n=0;n<9;n++){check(d.resp_valid && d.result==expected && !d.req_ready);tick();}
        d.resp_ready=1;tick();d.resp_ready=0;check(!d.resp_valid);
    };
    d.clk=0;d.seed_0=0;d.row_0=0;d.column_0=0;reset();
    const uint32_t cases[][4]={_CASES_};
    for(int repeat=0;repeat<2;repeat++) for(auto &c:cases){start(c[0],c[1],c[2]);finish(c[3]);}
    for(int delay: {1,17,71}) {
        start(71,1,2);for(int n=0;n<delay;n++)tick();reset();
        for(int n=0;n<5;n++){check(!d.resp_valid);tick();}
        start(cases[7][0],cases[7][1],cases[7][2]);finish(cases[7][3]);
    }
    std::cout << "local array checks passed\n";
}
'''


_LOOP_BENCH = r'''
#include "Vmultidim_loops.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
int main() {
    Vmultidim_loops d;
    std::array<uint32_t,12> memory{};
    std::array<bool,12> written{};
    unsigned cycle=0,writes=0,immediate=0,delayed=0,stalled=0;
    bool pending=false,held=false;
    unsigned delay=0,held_addr=0,held_be=0;
    uint32_t held_data=0;
    auto check=[](bool ok){if(!ok)throw std::runtime_error("nested matrix loop mismatch");};
    auto tick=[&](){
        d.clk=0;
        d.mem_observed_req_ready=!pending && cycle%7!=2 && cycle%7!=3;
        d.mem_observed_resp_valid=pending && delay==0;
        d.mem_observed_rdata=0;
        d.eval();
        if(!pending && d.mem_observed_req_ready && d.mem_observed_req_valid && cycle%3==0)
            d.mem_observed_resp_valid=1;
        d.eval();
        if(d.rst==_ASSERT_) {
            check(!d.req_ready && !d.resp_valid && !d.mem_observed_req_valid
                  && !d.mem_observed_resp_ready);
            pending=false;held=false;
        } else {
            if(held)check(d.mem_observed_req_valid && d.mem_observed_write
                          && d.mem_observed_addr==held_addr && d.mem_observed_be==held_be
                          && d.mem_observed_wdata==held_data);
            held=d.mem_observed_req_valid && !d.mem_observed_req_ready;
            if(held){held_addr=d.mem_observed_addr;held_be=d.mem_observed_be;
                     held_data=d.mem_observed_wdata;stalled++;}
            bool request=d.mem_observed_req_valid && d.mem_observed_req_ready;
            bool response=d.mem_observed_resp_valid && d.mem_observed_resp_ready;
            check(!response || pending || request);
            if(request){
                check(!pending && d.mem_observed_write && d.mem_observed_be==15
                      && d.mem_observed_addr<12 && !written[d.mem_observed_addr]);
                memory[d.mem_observed_addr]=d.mem_observed_wdata;
                written[d.mem_observed_addr]=true;writes++;
                if(response)immediate++;
                else {pending=true;delay=d.mem_observed_resp_valid ? 0 : 1+cycle%5;delayed++;}
            } else if(pending && response)pending=false;
            else if(pending && delay)delay--;
        }
        d.clk=1;d.eval();d.clk=0;d.eval();cycle++;
    };
    auto reset=[&](){d.rst=_ASSERT_;d.req_valid=0;d.resp_ready=0;tick();tick();
                    d.rst=_RELEASE_;tick();};
    struct Case {uint32_t seed;unsigned rows,columns;uint32_t result;std::array<uint32_t,12> values;};
    const Case cases[]={_CASES_};
    auto start=[&](const Case &c){
        check(!pending);memory.fill(0xdeadbeef);written.fill(false);writes=0;
        d.seed_0=c.seed;d.rows_0=c.rows;d.columns_0=c.columns;d.req_valid=1;d.eval();
        check(d.req_ready);tick();d.req_valid=0;
        d.seed_0=0xdeadbeef;d.rows_0=99;d.columns_0=99;
    };
    auto finish=[&](const Case &c){
        bool done=false;
        for(int n=0;n<20000;n++){d.eval();if(d.resp_valid){done=true;break;}tick();}
        check(done && d.result==c.result && writes==12 && memory==c.values && !pending);
        for(int n=0;n<11;n++){
            check(d.resp_valid && !d.req_ready && d.result==c.result && memory==c.values);
            tick();check(writes==12);
        }
        d.resp_ready=1;tick();d.resp_ready=0;check(!d.resp_valid);
    };
    d.clk=0;d.seed_0=0;d.rows_0=0;d.columns_0=0;reset();
    for(int repeat=0;repeat<2;repeat++)for(const auto &c:cases){start(c);finish(c);}
    // Interrupt initialization/iteration progress and restart with fresh locals.
    for(int pause: {1,50,250}){
        start(cases[8]);for(int n=0;n<pause;n++)tick();reset();
        unsigned before=writes;
        for(int n=0;n<9;n++){check(!d.resp_valid);tick();check(writes==before);}
        start(cases[17]);finish(cases[17]);
    }
    // Also abort after visible stores have committed, including a pending ack.
    start(cases[8]);
    for(int n=0;n<20000 && !(writes>=5 && pending);n++)tick();
    check(writes>=5 && pending);reset();start(cases[35]);finish(cases[35]);
    start(cases[17]);for(int n=0;n<20000 && !d.resp_valid;n++)tick();
    check(d.resp_valid);reset();start(cases[0]);finish(cases[0]);
    check(immediate>0 && delayed>0 && stalled>0);
    std::cout<<"local array checks passed\n";
}
'''


class MultidimensionalArrayHardwareTests(unittest.TestCase):
    def test_nested_loop_pipeline_retains_two_loops_and_one_shared_helper(self):
        library, _ = _library_and_graph()
        fsm = _compile(self, lower_source_to_uir(LOOP_FIXTURE.read_text()), library, top="multidim_loops")
        self.assertEqual(sum(node.opcode == "loop" for region in fsm.regions for node in region.nodes), 2)
        self.assertEqual(sum(node.opcode == "call" for region in fsm.regions for node in region.nodes), 2)
        design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
        self.assertEqual(sum(module.name == "uhls_fn_md_loop_touch" for module in design.modules), 1)
        self.assertEqual(sum(resource.kind == "inst" and resource.value == "uhls_fn_md_loop_touch"
                             for resource in design.resources), 1)
        self.assertEqual([resource.target for resource in design.resources
                          if resource.kind == "port" and resource.value.startswith("handshaked_memory")], ["observed"])

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_nested_runtime_loops_match_all_elements_under_stalls_and_reset(self):
        module = lower_source_to_uir(LOOP_FIXTURE.read_text())
        library, _ = _library_and_graph()
        cases = []
        for seed, rows, columns in LOOP_VECTORS:
            result, tile, copied = loop_reference(seed, rows, columns)
            values = ",".join(f"{value}u" for value in tile[0] + copied[0] + tile[1] + copied[1])
            cases.append(f"{{{seed}u,{rows}u,{columns}u,{result}u,{{{values}}}}}")
        for algorithm, encoding, polarity in (("asap", "binary", "hi"), ("alap", "one_hot", "lo")):
            with self.subTest(algorithm=algorithm, encoding=encoding, reset=polarity):
                fsm = _compile(self, module, library, top="multidim_loops", algorithm=algorithm, encoding=encoding)
                design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
                harness = _LOOP_BENCH.replace("_CASES_", ",".join(cases)).replace(
                    "_ASSERT_", "1" if polarity == "hi" else "0").replace("_RELEASE_", "0" if polarity == "hi" else "1")
                _simulate(self, design, library, harness, reset=f"sync+active_{polarity}")

    def test_saved_pipeline_uses_only_flat_owned_arrays_and_one_shared_child(self):
        library, _ = _library_and_graph()
        fsm = _compile(self, lower_source_to_uir(FIXTURE.read_text()), library, top="multidim_arrays")
        source = next(node for node in fsm.get_region("proc_multidim_arrays").nodes
                      if node.attributes.get("role") == "source")
        self.assertEqual(local_arrays(source), {
            "multidim_arrays$copy": {"element_type": "u16", "size": 6},
            "multidim_arrays$tile": {"element_type": "u16", "size": 6},
        })
        child = next(node for node in fsm.get_region("proc_md_touch").nodes
                     if node.attributes.get("role") == "source")
        self.assertEqual(child.attributes["param_types"][:2], ("memref<u16, 6>", "memref<u16, 6>"))
        design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
        self.assertEqual(parse_uglir(format_uglir(design)), design)
        self.assertFalse(any(port.name.startswith("mem_") for port in (*design.inputs, *design.outputs)))
        self.assertEqual(sum(module.name == "uhls_fn_md_touch" for module in design.modules), 1)
        memories = [resource.value for module in design.modules for resource in module.resources
                    if resource.kind == "mem"]
        self.assertEqual(memories, ["u16[6]", "u16[6]"])

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_local_aliases_dynamic_indices_and_repeated_rtl_invocations(self):
        module = lower_source_to_uir(FIXTURE.read_text())
        library, _ = _library_and_graph()
        cases = ",".join("{%du,%du,%du,%du}" % (seed,row,column,reference(seed,row,column))
                         for seed,row,column in VECTORS)
        for algorithm, encoding, polarity in (("asap", "binary", "hi"), ("alap", "one_hot", "lo")):
            with self.subTest(algorithm=algorithm, encoding=encoding, polarity=polarity):
                fsm = _compile(self, module, library, top="multidim_arrays", algorithm=algorithm, encoding=encoding)
                design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
                harness = _BENCH.replace("_CASES_", cases).replace("_ASSERT_", "1" if polarity == "hi" else "0").replace("_RELEASE_", "0" if polarity == "hi" else "1")
                _simulate(self, design, library, harness, reset=f"sync+active_{polarity}")

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_external_multidimensional_parameter_keeps_flat_host_window(self):
        library, _ = _library_and_graph()
        module = lower_source_to_uir(EXTERNAL_SOURCE)
        for algorithm, encoding in (("asap", "binary"), ("alap", "one_hot")):
            with self.subTest(algorithm=algorithm, encoding=encoding):
                fsm = _compile(self, module, library, top="md_external", algorithm=algorithm, encoding=encoding)
                design = lower_fsm_to_uglir(fsm, component_library=library)
                wrapped = wrap_uglir_design(design, "slave", "obi", component_library=library)
                runner = VerilatorWrappedRunner(wrapped, component_library=library, library_root=_GENERIC.parent)
                try:
                    for row, column in EXTERNAL_VECTORS:
                        before = [11 + 13 * i for i in range(2 * EXTERNAL_COLUMNS)]
                        expected = [before[:EXTERNAL_COLUMNS], before[EXTERNAL_COLUMNS:]]
                        expected[row][column] += 101
                        result = runner.invoke({"row_0": row, "column_0": column, "amount_0": 101}, {"matrix": before})
                        self.assertEqual(result.updated_arrays["matrix"], expected[0] + expected[1])
                        self.assertEqual(result.return_value, expected[1][-1] + expected[row][column])
                finally:
                    runner.close()

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_boolean_signed_and_casted_literal_indices_in_actual_rtl(self):
        source = """uint32_t md_indices(bool row, int8_t column) {
            uint32_t line[2] = {5, 7};
            uint32_t grid[][sizeof(uint32_t) - 1] = {{11, 13, 17}, {23, 29, 31}};
            uint32_t cube[][1 + 1][sizeof(grid[0]) / sizeof(grid[0][0])] = {{{37, 41, 43}, {47, 53, 59}},
                                       {{61, 67, 71}, {73, 79, 83}}};
            uint32_t dynamic = grid[row][column];
            uint32_t truncated = grid[(uint8_t)257][column];
            uint32_t nested = grid[(uint32_t)(uint8_t)257][column];
            uint32_t volume = cube[(uint8_t)257][row][column];
            return dynamic + 3 * truncated + 5 * nested + 7 * volume
                 + 11 * line[row] + 13 * line[!2] + 17 * line[!0];
        }"""
        library, _ = _library_and_graph()
        fsm = _compile(self, lower_source_to_uir(source), library, top="md_indices",
                       algorithm="alap", encoding="one_hot")
        design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
        grid = [[11, 13, 17], [23, 29, 31]]
        selected_plane = [[61, 67, 71], [73, 79, 83]]
        for protocol in ("obi", "wishbone"):
            with self.subTest(protocol=protocol):
                wrapped = wrap_uglir_design(design, "slave", protocol, component_library=library)
                runner = VerilatorWrappedRunner(wrapped, component_library=library, library_root=_GENERIC.parent)
                try:
                    for repeat in range(2):
                        for row in (0, 1):
                            for column in range(3):
                                result = runner.invoke({"row_0": row, "column_0": column}, {})
                                expected = (grid[row][column] + 8 * grid[1][column] + 7 * selected_plane[row][column]
                                            + 11 * [5, 7][row] + 13 * 5 + 17 * 7)
                                self.assertEqual(result.return_value, expected,
                                                 (protocol, repeat, row, column))
                finally:
                    runner.close()


if __name__ == "__main__":
    unittest.main()
