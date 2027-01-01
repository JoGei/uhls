"""C-to-controller-to-SPIN negative regression, with independent RTL checks."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.stream_composition import compose_stream_region
from uhls.backend.hls.uglir import UGLIRAssign, UGLIRPort
from uhls.backend.hls.verify.streams import export_stream_model

from test.regression.stream_ordering.run import ROOT, check_case, connections, synthesize


FIXTURES = Path(__file__).with_name("stream_ordering")
SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")


def _trace(text):
    result = []
    for line in text.splitlines():
        if "STREAM_EDGE " not in line:
            continue
        fields = line.split("STREAM_EDGE ", 1)[1].split()
        if len(fields) == 8 and fields[0] == "a" and fields[4] == "b":
            result.append(tuple(int(fields[index]) for index in (1, 2, 3, 5, 6, 7)))
    return result


def _active_trace(trace):
    """Keep every edge from first to last token transfer, including idle edges."""
    active = [index for index, row in enumerate(trace) if any(row[i] for i in (1, 2, 4, 5))]
    if not active:
        raise AssertionError("the model/RTL trace contains no accepted token")
    return trace[active[0]:active[-1] + 1]


BENCH = r'''
#include "Vstream_region.h"
#include "verilated.h"
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vstream_region d;
    std::deque<int> queues[2];
    int writes[2] = {0, 0}, reads[2] = {0, 0};
    int cycle = 0;
    bool recording = true;
    auto check = [&](bool okay, const std::string &message) {
        if (!okay) throw std::runtime_error("cycle " + std::to_string(cycle) + ": " + message);
    };
    auto settle = [&]() { d.clk = 0; d.eval(); };
    auto tick = [&]() {
        settle();
        if (d.rst) {
            check(!d.req_ready && !d.resp_valid, "reset exposed a region handshake");
            check(!d.tap_a_push && !d.tap_a_pop && !d.tap_b_push && !d.tap_b_pop,
                  "reset transferred a token");
        } else {
            int q[2] = {d.tap_a_count, d.tap_b_count};
            int push[2] = {d.tap_a_push, d.tap_b_push};
            int pop[2] = {d.tap_a_pop, d.tap_b_pop};
            int wdata[2] = {d.tap_a_wdata, d.tap_b_wdata};
            int rdata[2] = {d.tap_a_rdata, d.tap_b_rdata};
            if (recording) std::cout << "STREAM_EDGE a " << q[0] << " " << push[0] << " " << pop[0]
                                     << " b " << q[1] << " " << push[1] << " " << pop[1] << "\n";
            for (int port = 0; port < 2; ++port) {
                check(q[port] == static_cast<int>(queues[port].size()), "FIFO occupancy mismatch");
                check(!push[port] || q[port] < DEPTH, "full FIFO accepted replacement");
                check(!pop[port] || q[port] > 0, "empty FIFO bypassed a write");
                if (pop[port]) {
                    check(rdata[port] == queues[port].front(), "token reordered/corrupted");
                    queues[port].pop_front(); ++reads[port];
                }
                if (push[port]) {
                    check(writes[port] < 2 && wdata[port] == 10 + 10 * port + writes[port],
                          "wrong or duplicate source token");
                    ++writes[port]; queues[port].push_back(wdata[port]);
                }
            }
        }
        d.clk = 1; d.eval(); d.clk = 0; d.eval(); ++cycle;
    };
    auto clear = [&]() {
        for (int i = 0; i < 2; ++i) { queues[i].clear(); writes[i] = 0; reads[i] = 0; }
    };
    auto reset = [&]() {
        d.rst = 1; d.req_valid = 0; d.resp_ready = 0; tick(); tick();
        d.rst = 0; clear(); settle();
        check(d.req_ready && !d.resp_valid, "reset did not restore idle");
    };
    auto invoke = [&]() {
        check(d.req_ready, "region did not become ready");
        d.req_valid = 1; tick(); d.req_valid = 0;
    };
    try {
        d.clk = 0; d.rst = 0; d.req_valid = 0; d.resp_ready = 0;
        reset();
        for (int repetition = 0; repetition < 2; ++repetition) {
            clear(); invoke();
            for (int wait = 0; wait < 256 && !d.resp_valid; ++wait) tick();
            if (DEADLOCK) {
                check(!d.resp_valid && !d.req_ready, "deadlocked region completed");
                check(writes[0] == 1 && writes[1] == 0 && reads[0] == 0 && reads[1] == 0,
                      "unexpected ordering deadlock state");
                check(d.tap_a_count == 1 && d.tap_b_count == 0, "incorrect blocked FIFO state");
                recording = false; reset();
            } else {
                check(d.resp_valid && !d.req_ready, "repaired region failed to complete");
                check(d.result_producer == 0 && d.result_consumer == 62, "wrong captured result");
                for (int port = 0; port < 2; ++port)
                    check(writes[port] == 2 && reads[port] == 2 && queues[port].empty(), "incomplete join");
                recording = false;
                d.req_valid = 1; // Backpressure must retain completion and reject a new invocation.
                for (int hold = 0; hold < 7; ++hold) {
                    check(d.resp_valid && !d.req_ready && d.result_consumer == 62, "held response changed");
                    tick();
                }
                d.req_valid = 0; d.resp_ready = 1; tick(); d.resp_ready = 0;
                settle(); check(d.req_ready && !d.resp_valid, "response retirement failed");
            }
        }
        // Cancel after a token has entered a FIFO, then start a clean activation.
        reset(); invoke();
        for (int i = 0; i < 128 && !d.tap_a_count && !d.tap_b_count; ++i) tick();
        check(d.tap_a_count || d.tap_b_count, "no token available for reset test");
        reset(); invoke();
        for (int i = 0; i < 256 && !d.resp_valid; ++i) tick();
        check(DEADLOCK ? !d.resp_valid : d.resp_valid && d.result_consumer == 62,
              "restart leaked an old token or completion");
        d.final(); std::cout << "stream RTL checks passed\n";
    } catch (const std::exception &error) { std::cerr << error.what() << "\n"; return 1; }
}
'''


class StreamOrderingRegressionTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "stream_ordering_test_build"
        scratch.mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="case-", dir=scratch)
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    @unittest.skipUnless(SPIN and CC, "SPIN and C compiler required; set UHLS_SPIN/UHLS_CC")
    def test_c_derived_deadlock_depth_repair_and_source_order_repair(self):
        for algorithm, encoding in (("asap", "binary"), ("alap", "one_hot")):
            with self.subTest(algorithm=algorithm, encoding=encoding):
                output = self.output / algorithm
                stages, library = synthesize(FIXTURES / "stream_ordering.c", output / "original",
                                             algorithm=algorithm, encoding=encoding)
                bad, _, failure = check_case(stages, library, output / "depth1", depth=1,
                                             expected="counterexample", spin=SPIN, cc=CC)
                self.assertIn("START OF CYCLE", (failure.directory / "replay.stdout").read_text())
                good, _, _ = check_case(stages, library, output / "depth2", depth=2,
                                       expected="proved", spin=SPIN, cc=CC)
                self.assertEqual(bad.metadata["stages"], good.metadata["stages"])
                reordered, library = synthesize(FIXTURES / "reordered.c", output / "reordered",
                                                algorithm=algorithm, encoding=encoding)
                repaired, _, _ = check_case(reordered, library, output / "reordered_depth1", depth=1,
                                            expected="proved", spin=SPIN, cc=CC)
                self.assertNotEqual(bad.promela, repaired.promela)
                self.assertEqual(bad.metadata["stages"]["consumer"], repaired.metadata["stages"]["consumer"])

    def _rtl(self, stages, library, directory, *, depth, deadlock):
        design = deepcopy(compose_stream_region(stages, connections(depth), component_library=library))
        for index, channel in enumerate(("a", "b")):
            for suffix, signal, type_name in (
                ("count", f"f{index}_count_q", f"u{max(1, depth.bit_length())}"),
                ("push", f"f{index}_push_n", "i1"), ("pop", f"f{index}_pop_n", "i1"),
                ("wdata", f"s0_stream_{channel.upper()}_data_n", "u8"),
                ("rdata", f"s1_stream_{channel.upper()}_data_n", "u8"),
            ):
                port = f"tap_{channel}_{suffix}"
                design.outputs.append(UGLIRPort("output", port, type_name))
                design.assigns.append(UGLIRAssign(port, signal))
        directory.mkdir(parents=True, exist_ok=True)
        rtl, harness = directory / "design.v", directory / "bench.cpp"
        rtl.write_text(lower_uglir_to_rtl(design, "verilog"))
        harness.write_text(BENCH.replace("DEPTH", str(depth)).replace("DEADLOCK", "true" if deadlock else "false"))
        assets = _collect_verilog_support_assets(design, library, ROOT / "src/uhls/backend/hls/impl/generic")
        command = ["verilator", "--cc", "--exe", "--build", "--top-module", "stream_region",
                   "--Mdir", str(directory / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                   "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(harness),
                   *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines]]
        built = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=120)
        self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
        result = subprocess.run([str(directory / "obj_dir/Vstream_region")], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("stream RTL checks passed", result.stdout)
        return result.stdout

    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ compiler required")
    def test_generated_rtl_blocking_payloads_reset_and_repeated_invocations(self):
        for fixture, depth, deadlock in (("stream_ordering.c", 1, True),
                                          ("stream_ordering.c", 2, False), ("reordered.c", 1, False)):
            with self.subTest(fixture=fixture, depth=depth):
                directory = self.output / f"{Path(fixture).stem}-{depth}"
                stages, library = synthesize(FIXTURES / fixture, directory)
                rtl_trace = self._rtl(stages, library, directory, depth=depth, deadlock=deadlock)
                if SPIN:
                    model = export_stream_model(stages, connections(depth))
                    model_path = directory / "model.pml"
                    model_path.write_text(model.promela)
                    simulation = subprocess.run([SPIN, "-u10000", str(model_path)],
                                                capture_output=True, text=True, timeout=30, cwd=directory)
                    self.assertEqual(simulation.returncode, 0, simulation.stdout + simulation.stderr)
                    self.assertEqual(_active_trace(_trace(simulation.stdout)), _active_trace(_trace(rtl_trace)),
                                     "model and RTL disagree on committed FIFO edges")


if __name__ == "__main__":
    unittest.main()
