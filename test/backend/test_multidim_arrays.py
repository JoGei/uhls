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


class MultidimensionalArrayHardwareTests(unittest.TestCase):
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
