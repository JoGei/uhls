from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.lib import validate_component_library
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.uhir import (
    ExecutabilityGraph, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir,
)
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import format_module, parse_module


_ROOT = Path(__file__).resolve().parents[2]
_GENERIC = _ROOT / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json"
_SOURCE = """
int32_t helper(int32_t x) { return x * 3 + 1; }
int32_t left(int32_t x) { return helper(x) + 4; }
int32_t right(int32_t x) { return helper(x) - 2; }
int32_t modular_rtl_case(int32_t x) {
    int32_t live = x * 7;
    int32_t a = helper(x + 1);
    int32_t b = helper(a + 2);
    int32_t c = left(b);
    int32_t d = right(a);
    return (live + a + b + c + d) * 2;
}
"""


def _library_and_graph():
    # Match the configured generic library's UHLS_ROOT convention, independent
    # of the shell working directory and environment used to launch the tests.
    payload = json.loads(_GENERIC.read_text(encoding="utf-8").replace("${UHLS_ROOT}", str(_ROOT)))
    library = validate_component_library(payload["components"])
    graph = ExecutabilityGraph.from_mapping({
        name: component["supports"]
        for name, component in library.items() if isinstance(component.get("supports"), dict)
    })
    return library, graph


def _lower(testcase: unittest.TestCase, encoding: str):
    library, graph = _library_and_graph()
    source_ir = format_module(lower_source_to_uir(_SOURCE))
    module = parse_module(source_ir)
    testcase.assertEqual(format_module(module), source_ir)
    stages = {}

    def roundtrip(design):
        text = format_uhir(design)
        parsed = parse_uhir(text)
        testcase.assertEqual(format_uhir(parsed), text, design.stage)
        stages[design.stage] = parsed
        return parsed

    seq = roundtrip(lower_module_to_seq(module, top="modular_rtl_case"))
    alloc = roundtrip(lower_seq_to_alloc(seq, executability_graph=graph))
    sched = roundtrip(lower_alloc_to_sched(alloc))
    bind = roundtrip(lower_sched_to_bind(sched))
    fsm = roundtrip(lower_bind_to_fsm(bind, encoding=encoding))
    uglir = lower_fsm_to_uglir(fsm, component_library=library)
    text = format_uglir(uglir)
    parsed = parse_uglir(text)
    # Parsing canonicalizes redundant expression parentheses.
    testcase.assertEqual(parse_uglir(format_uglir(parsed)), parsed)
    return parsed, library, stages


_HARNESS = r"""
#include "Vmodular_rtl_case.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

static int expected(int x) {
    const int live = x * 7;
    const int a = (x + 1) * 3 + 1;
    const int b = (a + 2) * 3 + 1;
    const int c = b * 3 + 1 + 4;
    const int d = a * 3 + 1 - 2;
    return (live + a + b + c + d) * 2;
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vmodular_rtl_case dut;
    int cycles = 0, accepted = 0, retired = 0;
    auto check = [&](bool ok, const std::string &message) {
        if (!ok) throw std::runtime_error("cycle " + std::to_string(cycles) + ": " + message);
    };
    auto settle = [&]() { dut.clk = 0; dut.eval(); };
    auto tick = [&]() {
        settle();
        if (dut.rst) {
            check(!dut.req_ready && !dut.resp_valid, "reset exposed a transaction");
        } else {
            accepted += dut.req_valid && dut.req_ready;
            retired += dut.resp_valid && dut.resp_ready;
        }
        dut.clk = 1; dut.eval();
        dut.clk = 0; dut.eval();
        ++cycles;
    };
    auto reset = [&]() {
        dut.rst = 1; dut.req_valid = 1; dut.resp_ready = 1;
        tick(); tick();
        dut.req_valid = 0; dut.resp_ready = 0; dut.rst = 0;
        settle();
        check(dut.req_ready && !dut.resp_valid, "reset did not restore idle");
    };
    auto idle = [&](int count) {
        for (int i = 0; i < count; ++i) {
            settle();
            check(dut.req_ready && !dut.resp_valid, "idle produced a stale response or remained busy");
            tick();
        }
    };
    auto accept = [&](int x) {
        check(dut.req_ready, "request not ready");
        dut.x_0 = x; dut.req_valid = 1;
        tick();
        dut.req_valid = 0;
        dut.x_0 = 0x13572468;  // A callable must retain the accepted argument.
        settle();
        check(!dut.req_ready, "capacity-one procedure accepted overlapping work");
    };
    auto await_response = [&](int x) {
        for (int i = 0; i < 1000; ++i) {
            settle();
            if (dut.resp_valid) {
                check(static_cast<int32_t>(dut.result) == expected(x),
                      "incorrect result for " + std::to_string(x) + ": got " +
                      std::to_string(static_cast<int32_t>(dut.result)) + ", expected " +
                      std::to_string(expected(x)));
                return;
            }
            check(!dut.req_ready, "request became ready before response retirement");
            dut.x_0 = 0x24681357 + i;
            tick();
        }
        check(false, "response timeout");
    };
    auto retire = [&]() {
        dut.resp_ready = 1;
        tick();
        dut.resp_ready = 0;
        settle();
        check(!dut.resp_valid, "response was not retired exactly once");
    };

    try {
        dut.clk = 0; dut.rst = 0; dut.req_valid = 0; dut.resp_ready = 0; dut.x_0 = 0;
        reset(); idle(5);
        accept(3); await_response(3);

        // Hold DONE for several cycles with another request waiting. This is
        // also a behavioral regression for a false transition falling to IDLE.
        dut.req_valid = 1; dut.x_0 = 4;
        for (int i = 0; i < 7; ++i) {
            settle();
            check(dut.resp_valid && static_cast<int32_t>(dut.result) == expected(3),
                  "blocked response changed or disappeared");
            check(!dut.req_ready, "request accepted while response blocked");
            tick();
        }
        check(accepted == 1 && retired == 0, "blocked transfer was counted");
        retire();
        for (int i = 0; !dut.req_ready && i < 10; ++i) tick();
        check(dut.req_ready, "second request could not advance");
        tick();  // Accept the request held stable through backpressure.
        dut.req_valid = 0; dut.x_0 = 123456;
        await_response(4); retire();
        check(accepted == 2 && retired == 2, "back-to-back requests were lost or duplicated");

        accept(7);
        for (int i = 0; i < 8; ++i) {
            check(!dut.resp_valid, "test reset did not interrupt pending computation");
            tick();
        }
        reset(); idle(12);
        accept(-3); await_response(-3); retire();
        check(accepted == 4 && retired == 3, "pending reset leaked an old response");

        accept(10); await_response(10);
        reset(); idle(12);  // Reset also cancels a held, completed response.
        accept(-5); await_response(-5); retire();
        idle(20);
        check(accepted == 6 && retired == 4, "reset or sharing duplicated a transaction");
        dut.final();
        std::cout << "accepted=6 retired=4 aborted=2\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
"""


class ModularRTLTests(unittest.TestCase):
    def test_pipeline_roundtrips_preserve_shared_call_graph_and_dependencies(self):
        design, library, stages = _lower(self, "binary")
        expected = {"proc_modular_rtl_case", "proc_helper", "proc_left", "proc_right"}
        for stage, artifact in stages.items():
            if stage == "alloc":
                regions = [region for region in artifact.regions if region.kind != "executability"]
            else:
                regions = artifact.regions
            self.assertEqual({region.id for region in regions}, expected, stage)
        for stage in ("sched", "bind", "fsm"):
            self.assertEqual(stages[stage].schedule.kind, "modular")
            calls = [node for region in stages[stage].regions for node in region.nodes if node.opcode == "call"]
            self.assertEqual(sum(node.attributes["child"] == "proc_helper" for node in calls), 4)
            self.assertTrue(all(node.attributes["timing"] == "handshake" for node in calls))
        self.assertEqual({module.name for module in design.modules}, {
            "uhls_fn_modular_rtl_case", "uhls_fn_helper", "uhls_fn_left", "uhls_fn_right",
        })
        instances = [resource for resource in design.resources if resource.kind == "inst"]
        self.assertEqual(len(instances), 4)
        self.assertEqual(sum(resource.value == "uhls_fn_helper" for resource in instances), 1)
        rtl = lower_uglir_to_rtl(design, "verilog")
        self.assertEqual(rtl.count("module uhls_fn_helper ("), 1)
        assets = _collect_verilog_support_assets(design, library, _GENERIC.parent)
        self.assertEqual({path.name for path in assets.sources}, {"gen_alu.v", "gen_mul.v"})
        self.assertEqual(len(assets.sources), 2)
        self.assertTrue(all(path.is_absolute() and path.is_file() for path in assets.sources))

    @unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
    def test_binary_and_one_hot_rtl_obey_transaction_and_reset_contract(self):
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                design, library, _ = _lower(self, encoding)
                assets = _collect_verilog_support_assets(design, library, _GENERIC.parent)
                with tempfile.TemporaryDirectory(prefix="uhls-modular-rtl-") as temporary:
                    build = Path(temporary)
                    rtl = build / "modular_rtl_case.v"
                    harness = build / "harness.cpp"
                    rtl.write_text(lower_uglir_to_rtl(design, "verilog"), encoding="utf-8")
                    harness.write_text(_HARNESS, encoding="utf-8")
                    command = [
                        "verilator", "--cc", "--exe", "--build", "--top-module", design.name,
                        "--Mdir", str(build / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                        "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(harness),
                        *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines],
                    ]
                    compiled = subprocess.run(command, cwd=build, capture_output=True, text=True, timeout=120)
                    self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
                    result = subprocess.run([str(build / "obj_dir" / f"V{design.name}")],
                                            capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("accepted=6 retired=4 aborted=2", result.stdout)


if __name__ == "__main__":
    unittest.main()
