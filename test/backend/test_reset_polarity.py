"""Physical reset polarity preserves generated FIFO/fork communication semantics."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.uglir import UGLIRAssign, UGLIRPort
from uhls.backend.hls.verify import export_hierarchical_stream_model

from test.regression.local_streams.run import ROOT, synthesize
from test.regression.local_streams.verify import _trace_bench, trace_rows


FIXTURES = ROOT / "test/regression/local_streams"
SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
RTL = shutil.which("verilator") and shutil.which("c++")


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise AssertionError(f"shared reset fixture changed: {old!r}")
    return text.replace(old, new, 1)


def _bench(design, metadata, taps, asserted):
    # Reuse the independent environment's exact eager trace, then exercise
    # nonzero payloads, stalls, cancellation, and repeated activations.
    eager = _trace_bench(design, metadata, taps, True)
    eager = _replace_once(eager, "int main(", "int trace_main(")
    eager = _replace_once(eager, "d.rst = 1; settle(); edge(); edge(); d.rst = 0;",
                          f"d.rst = {asserted}; settle(); edge(); edge(); d.rst = {1 - asserted};")
    before, last = eager.rsplit("}", 1)
    eager = before + "    return 0;\n}" + last

    stress = (FIXTURES / "memory_to_child.cpp").read_text()
    # Rewrite assignments simultaneously so an inverted assignment is not
    # mistaken for an original occurrence by the second substitution.
    stress = stress.replace("d.rst = 0", "d.rst = RESET_INACTIVE").replace(
        "d.rst = 1", "d.rst = RESET_ACTIVE")
    stress = stress.replace("RESET_INACTIVE", str(1 - asserted)).replace("RESET_ACTIVE", str(asserted))
    stress = stress.replace("!d.rst", "!reset_active()").replace("if (d.rst)", "if (reset_active())")
    stress = _replace_once(stress, "    void tick() {", f"""    bool reset_active() const {{ return d.rst == {asserted}; }}
    unsigned child_requests = 0, child_responses = 0;
    void tick() {{""")

    signal_tap = {item["signal"]: taps[i] for i, item in enumerate(metadata["trace"])}
    call = metadata["calls"][0]["signals"]
    child_request = f"d.{signal_tap[call['req_valid']]} && d.{signal_tap[call['req_ready']]}"
    child_response = f"d.{signal_tap[call['resp_valid']]} && d.{signal_tap[call['resp_ready']]}"
    fifo_count = next(taps[i] for i, item in enumerate(metadata["trace"])
                      if "local_fifo_" in item["signal"] and "count" in item["signal"])
    fifo_transfers = [taps[i] for i, item in enumerate(metadata["trace"])
                      if "local_fifo_" in item["signal"] and ("push" in item["signal"] or "pop" in item["signal"])]
    stress = _replace_once(stress, '"reset exposed a transfer");',
                          '"reset exposed a transfer");\n' +
                          f'            check(!({child_request}) && !({child_response}) && ' +
                          " && ".join(f"!d.{tap}" for tap in fifo_transfers) +
                          ', "reset exposed an internal call or FIFO transfer");')
    stress = _replace_once(stress, "        } else {\n            if (request_held)", f"""        }} else {{
            child_requests += ({child_request});
            child_responses += ({child_response});
            check(child_requests <= 1 && child_responses <= child_requests,
                  "child invocation replayed or returned without admission");
            if (request_held)""")
    trace = 'std::cout << "RESET_EDGE"' + ''.join(
        f' << " " << static_cast<unsigned long long>(d.{tap})' for tap in taps) + ' << "\\n";'
    stress = _replace_once(stress, "        d.clk = 1; d.eval(); d.clk = 0; d.eval(); ++cycle;",
                          f"        if (!reset_active()) {{ {trace} }}\n" +
                          "        d.clk = 1; d.eval(); d.clk = 0; d.eval(); ++cycle;")
    stress = stress.replace("requests = responses = starts = 0;",
                            "requests = responses = starts = child_requests = child_responses = 0;")
    stress = _replace_once(stress, 'check(d.req_ready && !d.resp_valid, "reset did not restore idle");',
                          f'check(d.req_ready && !d.resp_valid && d.{fifo_count} == 0, '
                          '"reset did not restore empty idle hierarchy");')
    stress = _replace_once(stress, "        // The depth-one FIFO holds the first token.", f"""        check(d.{fifo_count} == 1 && child_requests == 1 && child_responses == 0,
              "cancellation did not cover a queued token and pending child");
        // The depth-one FIFO holds the first token.""")
    stress = _replace_once(stress, "check(requests == 4 && responses == 4 && starts == 1 && !pending,",
                          "check(requests == 4 && responses == 4 && starts == 1 && !pending &&\n"
                          "              child_requests == 1 && child_responses == 1,")
    stress = _replace_once(stress, '        check(fast && stalled && delayed, "memory timing coverage incomplete");',
                          """        // Also cancel a completed invocation while its response is held.
        const uint32_t abandoned = prepare(500, true);
        d.stream_start_valid = 1;
        for (int wait = 0; wait < 1500 && !d.resp_valid; ++wait) tick();
        check(d.resp_valid && d.result == abandoned, "held-response reset phase not reached");
        for (int wait = 0; wait < 8; ++wait) tick();
        reset(); finish(prepare(501, true));
        check(fast && stalled && delayed, "memory timing coverage incomplete");""")
    stress = _replace_once(stress, "    try { Bench bench; bench.run(); }",
                          "    if (trace_main(argc, argv)) return 1;\n    try { Bench bench; bench.run(); }")
    return eager + "\n" + stress


@unittest.skipUnless(RTL, "Verilator and C++ are required")
class ResetPolarityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = ROOT / "reset_polarity_build"
        build.mkdir(exist_ok=True)
        cls.output = Path(tempfile.mkdtemp(prefix="rtl-", dir=build)).resolve()
        fsm, design, library = synthesize(FIXTURES / "memory_to_child.uir", cls.output / "source")
        cls.model = export_hierarchical_stream_model(fsm, component_library=library, environment="eager")
        cls.width = len(cls.model.metadata["trace"])
        instrumented = deepcopy(design)
        taps = []
        for i, item in enumerate(cls.model.metadata["trace"]):
            tap = f"reset_test_tap_{i}"
            taps.append(tap)
            instrumented.outputs.append(UGLIRPort("output", tap, item["type"]))
            instrumented.assigns.append(UGLIRAssign(tap, item["signal"]))
        assets = _collect_verilog_support_assets(instrumented, library, ROOT / "src/uhls/backend/hls/impl/generic")
        cls.outputs = {}
        for polarity, asserted in (("active_hi", 1), ("active_lo", 0)):
            output = cls.output / polarity
            output.mkdir()
            rtl, bench = output / "design.v", output / "bench.cpp"
            rtl.write_text(lower_uglir_to_rtl(instrumented, "verilog", reset=f"sync+{polarity}"))
            bench.write_text(_bench(design, cls.model.metadata, taps, asserted))
            command = ["verilator", "--cc", "--exe", "--build", "--top-module", design.name,
                       "--Mdir", str(output / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                       "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(bench),
                       *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines]]
            built = subprocess.run(command, cwd=output, capture_output=True, text=True, timeout=120)
            (output / "build.log").write_text(built.stdout + built.stderr)
            if built.returncode:
                raise AssertionError(f"reset RTL build failed: {output / 'build.log'}")
            run = subprocess.run([str(output / "obj_dir" / f"V{design.name}")], cwd=output,
                                 capture_output=True, text=True, timeout=30)
            (output / "trace.txt").write_text(run.stdout)
            (output / "trace.stderr").write_text(run.stderr)
            if run.returncode:
                raise AssertionError(f"{polarity}: {run.stderr}; evidence: {output}")
            cls.outputs[polarity] = run.stdout

    def test_polarities_preserve_all_edges_results_and_reset_restart(self):
        high, low = self.outputs["active_hi"], self.outputs["active_lo"]
        self.assertIn("memory-to-child checks passed", high)
        self.assertIn("memory-to-child checks passed", low)
        self.assertEqual(len([line for line in high.splitlines() if line.startswith("RESULT ")]), 10)
        for marker in ("HIER_EDGE", "RESET_EDGE"):
            expected = trace_rows("\n".join(line.replace(marker, "HIER_EDGE") for line in high.splitlines()
                                            if line.startswith(marker + " ")), self.width)
            actual = trace_rows("\n".join(line.replace(marker, "HIER_EDGE") for line in low.splitlines()
                                          if line.startswith(marker + " ")), self.width)
            self.assertTrue(expected)
            self.assertEqual(actual, expected, marker)
        self.assertEqual(high, low)

    @unittest.skipUnless(SPIN, "SPIN is required for canonical model correspondence")
    def test_both_polarities_match_every_canonical_model_edge(self):
        model = self.output / "model.pml"
        model.write_text(self.model.promela)
        (self.output / "model.json").write_text(json.dumps(self.model.metadata, indent=2) + "\n")
        run = subprocess.run([SPIN, "-u100000", str(model)], cwd=self.output,
                             capture_output=True, text=True, timeout=30)
        (self.output / "model_trace.txt").write_text(run.stdout)
        self.assertEqual(run.returncode, 0, run.stderr)
        expected = trace_rows(run.stdout, self.width)
        self.assertTrue(expected)
        for polarity, output in self.outputs.items():
            with self.subTest(polarity=polarity):
                self.assertEqual(trace_rows(output, self.width), expected)


if __name__ == "__main__":
    unittest.main()
