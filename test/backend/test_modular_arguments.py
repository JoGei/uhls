from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.uglir import UGLIRDesign, UGLIRPort, UGLIRResource
from uhls.backend.hls.uglir.lower import _apply_signal_naming_convention
from uhls.backend.hls.uhir import UHIRConstant, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import parse_module, verify_module

from test.backend.test_modular_rtl import _library_and_graph


def _argument_name_design():
    library, graph = _library_and_graph()
    source = "int32_t argument_names(int32_t x, int32_t arg_x) { return arg_x; }"
    design = lower_module_to_seq(lower_source_to_uir(source), top="argument_names")
    design = lower_seq_to_alloc(design, executability_graph=graph)
    design = lower_alloc_to_sched(design)
    design = lower_sched_to_bind(design)
    return lower_fsm_to_uglir(lower_bind_to_fsm(design), component_library=library)


def _progress_name_design():
    library, graph = _library_and_graph()
    module = verify_module(parse_module("""
func progress_names(progress_phase_0:i32, progress_phase_0_q:i32) -> i32
block entry:
    sum:i32 = add progress_phase_0, progress_phase_0_q
    ret sum
"""))
    design = lower_seq_to_alloc(lower_module_to_seq(module, top="progress_names"), executability_graph=graph)
    # Even unused global constants survive the local callable extraction and
    # must reserve their names before controller state is allocated.
    design.constants.append(UHIRConstant("progress_phase_0_1", 17, "i32"))
    design = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(design)))
    design = parse_uhir(format_uhir(design))
    return lower_fsm_to_uglir(design, component_library=library)


class ModularArgumentNamesTests(unittest.TestCase):
    def test_controller_progress_names_avoid_public_inputs_and_global_constants(self):
        design = _progress_name_design()
        function = design.modules[0]
        public = {port.name for port in function.inputs}
        public.update(constant.name for constant in function.constants)
        registers = {resource.id for resource in function.resources if resource.kind == "reg"}
        self.assertFalse(public & registers)
        self.assertIn("progress_phase_0_2_q", registers)

    def test_source_arguments_keep_distinct_capture_sources(self):
        design = _argument_name_design()
        function = design.modules[0]
        updates = function.seq_blocks[0].updates
        captures = {update.value: update.target for update in updates if update.enable == "req_fire_n"}
        self.assertIn("x_0", captures)
        self.assertIn("arg_x_0", captures)
        self.assertNotEqual(captures["x_0"], captures["arg_x_0"])
        result = next(assign.expr for assign in function.assigns if assign.target == "result")
        self.assertEqual(result, captures["arg_x_0"])

    def test_other_generated_name_collisions_are_diagnosed(self):
        for port_name in ("state", "state_q"):
            with self.subTest(port_name=port_name):
                design = UGLIRDesign("collision")
                design.inputs = [UGLIRPort("input", port_name, "i32")]
                design.resources = [UGLIRResource("reg", "state", "u2")]
                with self.assertRaisesRegex(ValueError, "collides with another declaration"):
                    _apply_signal_naming_convention(design)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
    def test_source_argument_collision_regression_in_rtl(self):
        design = _argument_name_design()
        harness_text = r'''
#include "Vargument_names.h"
#include "verilated.h"
#include <cstdint>
#include <stdexcept>
int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vargument_names dut;
    auto tick = [&]() {
        dut.clk = 0; dut.eval();
        dut.clk = 1; dut.eval();
        dut.clk = 0; dut.eval();
    };
    dut.rst = 1; dut.req_valid = 0; dut.resp_ready = 0; tick();
    dut.rst = 0; dut.eval();
    for (int invocation = 0; invocation < 2; ++invocation) {
        const int expected = invocation == 0 ? 37 : -6;
        dut.x_0 = invocation == 0 ? 5 : -19;
        dut.arg_x_0 = expected;
        if (!dut.req_ready) throw std::runtime_error("request not ready");
        dut.req_valid = 1; tick(); dut.req_valid = 0;
        dut.x_0 = 101; dut.arg_x_0 = 202;
        for (int cycles = 0; !dut.resp_valid && cycles < 20; ++cycles) tick();
        if (!dut.resp_valid) throw std::runtime_error("missing response");
        for (int stall = 0; stall < 3; ++stall) {
            if (static_cast<int32_t>(dut.result) != expected)
                throw std::runtime_error("argument captured from another argument register");
            tick();
        }
        dut.resp_ready = 1; tick(); dut.resp_ready = 0;
    }
}
'''
        with tempfile.TemporaryDirectory(prefix="uhls-modular-arguments-") as temporary:
            build = Path(temporary)
            rtl, harness = build / "argument_names.v", build / "harness.cpp"
            rtl.write_text(lower_uglir_to_rtl(design, "verilog"), encoding="utf-8")
            harness.write_text(harness_text, encoding="utf-8")
            command = [
                "verilator", "--cc", "--exe", "--build", "--top-module", design.name,
                "--Mdir", str(build / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                "-CFLAGS", "-std=c++17", str(rtl), str(harness),
            ]
            compiled = subprocess.run(command, cwd=build, capture_output=True, text=True, timeout=120)
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            result = subprocess.run([str(build / "obj_dir" / f"V{design.name}")],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
    def test_controller_progress_collision_regression_in_rtl(self):
        design = _progress_name_design()
        harness_text = r'''
#include "Vprogress_names.h"
#include "verilated.h"
#include <cstdint>
#include <stdexcept>
int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vprogress_names dut;
    auto tick = [&]() {
        dut.clk = 0; dut.eval(); dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval();
    };
    dut.rst = 1; dut.req_valid = 0; dut.resp_ready = 0; tick();
    dut.rst = 0; dut.eval();
    for (int invocation = 0; invocation < 2; ++invocation) {
        dut.progress_phase_0 = invocation ? -11 : 37;
        dut.progress_phase_0_q = invocation ? 2 : 5;
        int expected = invocation ? -9 : 42;
        if (!dut.req_ready) throw std::runtime_error("not ready");
        dut.req_valid = 1; tick(); dut.req_valid = 0;
        dut.progress_phase_0 = 101; dut.progress_phase_0_q = 202;
        for (int cycle = 0; !dut.resp_valid && cycle < 30; ++cycle) tick();
        if (!dut.resp_valid) throw std::runtime_error("no response");
        for (int stall = 0; stall < 4; ++stall) {
            if (static_cast<int32_t>(dut.result) != expected)
                throw std::runtime_error("controller progress corrupted public arguments");
            tick();
        }
        dut.resp_ready = 1; tick(); dut.resp_ready = 0;
    }
}
'''
        with tempfile.TemporaryDirectory(prefix="uhls-modular-progress-names-") as temporary:
            build = Path(temporary)
            rtl, harness = build / "progress_names.v", build / "harness.cpp"
            rtl.write_text(lower_uglir_to_rtl(design, "verilog"), encoding="utf-8")
            harness.write_text(harness_text, encoding="utf-8")
            command = ["verilator", "--cc", "--exe", "--build", "--top-module", design.name,
                       "--Mdir", str(build / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                       "-CFLAGS", "-std=c++17", str(rtl), str(harness),
                       str(Path(__file__).resolve().parents[2] / "src/uhls/backend/hls/impl/generic/gen_alu.v")]
            compiled = subprocess.run(command, cwd=build, capture_output=True, text=True, timeout=120)
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            result = subprocess.run([str(build / "obj_dir" / f"V{design.name}")],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
