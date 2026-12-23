"""Stress exported call graphs through their public request/response interfaces."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.lib import merge_component_libraries, validate_component_library
from uhls.backend.hls.lib.callable import export_callable_library
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.sched.registry import create_builtin_scheduler
from uhls.backend.hls.uglir import (
    UGLIRAssign, UGLIRPort, UGLIRResource, UGLIRSeqBlock, UGLIRSeqUpdate,
    format_uglir, parse_uglir, validate_uglir_for_rtl,
)
from uhls.backend.hls.uhir import (
    format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir,
)
from uhls.frontend import lower_source_to_uir

from test.backend.test_callable_linking import _glue, _load_package, _only
from test.backend.test_modular_rtl import _GENERIC, _ROOT, _library_and_graph


_SOURCE = """
int32_t helper(int32_t x) { return x * 3 + 1; }
int32_t left(int32_t x) {
    int32_t sum = 0;
    int32_t i;
    for (i = 0; i < 3; i = i + 1) { sum = sum + helper(x + i); }
    return sum + 11;
}
int32_t right(int32_t x) {
    int32_t sum = 0;
    int32_t i;
    for (i = 0; i < 4; i = i + 1) { sum = sum + helper(x + i); }
    return sum - 5;
}
int32_t imported_stress(int32_t x) {
    int32_t live = x * 7;
    int32_t a = left(x + 100);
    int32_t b = right(x + 200);
    int32_t c = helper(x + 300);
    int32_t d = helper(x + 400);
    return live + a + b + c + d;
}
"""
_SIGNALS = ("req_valid", "req_ready", "resp_valid", "resp_ready", "arg0", "result")
_FIXTURE = Path(__file__).with_name("fixtures") / "callable_stress.cpp"


def _compile(testcase, module, top, library, bindings, encoding, algorithm):
    """Schedule the actual exported implementations, not just the composition."""
    _, graph = _library_and_graph()

    def roundtrip(design):
        rendered = format_uhir(design)
        parsed = parse_uhir(rendered)
        testcase.assertEqual(format_uhir(parsed), rendered, design.stage)
        return parsed

    options = {"sgu_latency_max": {"mode": "asap", "slack": 2}} if algorithm == "alap" else {}
    scheduler = create_builtin_scheduler(algorithm, **options)
    seq = roundtrip(lower_module_to_seq(module, top=top, call_bindings=bindings, component_library=library))
    alloc = roundtrip(lower_seq_to_alloc(seq, executability_graph=graph))
    sched = roundtrip(lower_alloc_to_sched(alloc, scheduler=scheduler))
    bound = roundtrip(lower_sched_to_bind(sched))
    return roundtrip(lower_bind_to_fsm(bound, encoding=encoding))


def _instrument(design, fsm, library):
    """Insert legal, unbuffered gates and observe both sides of each boundary.

    Only public instance ports are rewired. Permission may delay presentation;
    after valid is exposed, a sticky open bit preserves it through acceptance.
    Masking ready and valid together preserves transfer identity across a gate.
    """
    design = deepcopy(design)
    instances = {resource.value: resource.id for resource in design.resources if resource.kind == "inst"}
    calls = [node for node in fsm.get_region("proc_imported_stress").nodes if node.opcode == "call"]
    assert [node.operands[0] for node in calls] == ["left", "right", "helper", "helper"]
    boundaries = [
        (label, "imported_stress", node.id + "_", "arg0", kind, False)
        for label, node, kind in zip(("tl", "tr", "td0", "td1"), calls,
                                     ("Left", "Right", "Helper", "Helper"), strict=True)
    ]
    for label, symbol in (("lh", "left"), ("rh", "right")):
        services = library[f"callable_{symbol}"]["callable"]["services"]
        assert len(services) == 1 and services[0]["symbol"] == "helper"
        boundaries.append((label, symbol, services[0]["id"] + "_", "arg0", "Helper", False))
    for symbol in ("left", "right", "helper"):
        parameter = library[f"callable_{symbol}"]["callable"]["signature"]["params"][0]["name"]
        boundaries.append((symbol, symbol, "", parameter, symbol.title(), True))

    endpoints = []
    for label, symbol, prefix, argument, kind, intake in boundaries:
        instance = instances[f"uhls_fn_{symbol}"]
        attachments = {item.port: item.signal for item in design.attachments if item.instance == instance}
        wires = {name: attachments[prefix + (argument if name == "arg0" else name)] for name in _SIGNALS}
        local = {name: f"stress_{label}_{name}" for name in _SIGNALS[:4]}
        for signal in local.values():
            design.resources.append(UGLIRResource("net", signal, "i1"))
        design.attachments = [
            replace(item, signal=local[item.port.removeprefix(prefix)])
            if item.instance == instance and item.port in {prefix + name for name in local}
            else item for item in design.attachments
        ]
        # Service: local side produces requests. Intake: local side consumes them.
        source, down = ({**wires}, {**wires, **local}) if intake else ({**wires, **local}, {**wires})
        for channel in ("req", "resp"):
            permission = f"permit_{label}_{channel}"
            opened, allow = f"stress_{label}_{channel}_open", f"stress_{label}_{channel}_allow"
            design.inputs.append(UGLIRPort("input", permission, "i1"))
            design.resources.extend((UGLIRResource("reg", opened, "i1"), UGLIRResource("net", allow, "i1")))
            design.assigns.append(UGLIRAssign(allow, f"!rst & ({opened} | {permission})"))
            producer, consumer = (source, down) if channel == "req" else (down, source)
            valid, ready = f"{channel}_valid", f"{channel}_ready"
            design.assigns.extend((
                UGLIRAssign(consumer[valid], f"{producer[valid]} & {allow}"),
                UGLIRAssign(producer[ready], f"{consumer[ready]} & {allow}"),
            ))
            design.seq_blocks.append(UGLIRSeqBlock(
                "clk", "rst", [UGLIRSeqUpdate(opened, "0")],
                [UGLIRSeqUpdate(opened, f"{consumer[valid]} & !{consumer[ready]}")],
            ))
        channels = []
        for suffix, signals in (("", source), ("_down", down)):
            names = []
            for name in _SIGNALS:
                tap = f"tap_{label}{suffix}_{name}"
                design.outputs.append(UGLIRPort("output", tap, "i32" if name in _SIGNALS[4:] else "i1"))
                design.assigns.append(UGLIRAssign(tap, signals[name]))
                names.append(f"&dut.{tap}")
            channels.append("Channel{" + ", ".join(names) + "}")
        endpoints.append(f'Endpoint{{"{label}", Kind::{kind}, &dut.permit_{label}_req, '
                         f'&dut.permit_{label}_resp, {", ".join(channels)}}}')
    validate_uglir_for_rtl(design)
    assert parse_uglir(format_uglir(design)) == design
    harness = _FIXTURE.read_text(encoding="utf-8").replace("_TOP_", design.name)
    return design, harness.replace("_ENDPOINTS_", ",\n".join(endpoints))


def _replace_helper(directory, library, variant):
    """Replace HDL alone under the identical capacity-one, unknown-timing ABI."""
    library = deepcopy(library)
    component = library["callable_helper"]
    argument = component["callable"]["signature"]["params"][0]["name"]
    delay = "8'd23" if variant == "fixed_long" else f"8'd1 + {{4'd0, {argument}[3:0]}}"
    path = directory / "replacement_helper.v"
    path.write_text(f"""module {component['hdl']['module']} (
    input wire clk, rst, req_valid, resp_ready,
    input wire signed [31:0] {argument},
    output wire req_ready, resp_valid,
    output wire signed [31:0] result
);
    reg busy_q, valid_q;
    reg [7:0] remaining_q;
    reg signed [31:0] result_q;
    assign req_ready = !rst && !busy_q;
    assign resp_valid = !rst && valid_q;
    assign result = result_q;
    always @(posedge clk) begin
        if (rst) begin
            busy_q <= 0; valid_q <= 0; remaining_q <= 0; result_q <= 0;
        end else if (req_valid && req_ready) begin
            busy_q <= 1; valid_q <= 0; remaining_q <= {delay};
            result_q <= {argument} * 3 + 1;
        end else if (busy_q && !valid_q) begin
            if (remaining_q == 0) valid_q <= 1;
            else remaining_q <= remaining_q - 1;
        end else if (resp_valid && resp_ready) begin
            busy_q <= 0; valid_q <= 0;
        end
    end
endmodule
""", encoding="utf-8")
    component["hdl"]["sources"] = [str(path)]
    component["hdl"].pop("source", None)
    return validate_component_library(library)


def _simulate(testcase, directory, design, library, harness, *, buffered=False, check_monitors=False):
    assets = _collect_verilog_support_assets(design, library, _GENERIC.parent)
    rtl, cpp = directory / "design.v", directory / "testbench.cpp"
    rtl.write_text(lower_uglir_to_rtl(design, "verilog"), encoding="utf-8")
    cpp.write_text(harness, encoding="utf-8")
    command = [
        "verilator", "--cc", "--exe", "--build", "--top-module", design.name,
        "--Mdir", str(directory / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
        "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(cpp),
        *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines],
    ]
    compiled = subprocess.run(command, cwd=directory, capture_output=True, text=True, timeout=120)
    testcase.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
    executable = str(directory / "obj_dir" / f"V{design.name}")
    if check_monitors:
        checks = subprocess.run([executable, "--check-monitors"], capture_output=True, text=True, timeout=30)
        testcase.assertEqual(checks.returncode, 0, checks.stdout + checks.stderr)
        testcase.assertIn("callable monitor checks passed", checks.stdout)
    seed, seeds = os.environ.get("UHLS_STRESS_SEED", "0"), os.environ.get("UHLS_STRESS_SEEDS", "100")
    result = subprocess.run([executable, "--seed", seed, "--seeds", seeds, *(["--buffered"] if buffered else [])],
                            capture_output=True, text=True, timeout=60)
    testcase.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    testcase.assertIn("callable stress checks passed", result.stdout)
    traces = [json.loads(line.removeprefix("TRACE ")) for line in result.stdout.splitlines() if line.startswith("TRACE ")]
    testcase.assertTrue(traces, "the stress harness must report completed invocation traces")
    return traces


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required for imported handshake stress")
class CallableStressTests(unittest.TestCase):
    def _check(self, encoding, algorithm):
        module = lower_source_to_uir(_SOURCE)
        generic, _ = _library_and_graph()
        scratch = _ROOT / "callable_stress_build"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{encoding}-{algorithm}-", dir=scratch) as temporary:
            root = Path(temporary)

            def export(symbol, library, bindings=None):
                directory = root / symbol
                directory.mkdir()
                path = directory / f"{symbol}.uhlslib"
                fsm = _compile(self, _only(module, symbol), symbol, library, bindings, encoding, algorithm)
                export_callable_library(fsm, path, library, _GENERIC.parent)
                return path

            helper = export("helper", generic)
            helper_library = _load_package(helper)
            # Each caller is built in isolation against a bodyless helper import.
            callers = [export(symbol, helper_library, {"helper": "callable_helper"})
                       for symbol in ("left", "right")]
            package = root / "combined.uhlslib"
            merge_component_libraries(callers, package)
            library = _load_package(package)
            bindings = {symbol: f"callable_{symbol}" for symbol in ("left", "right", "helper")}
            fsm = _compile(self, _only(module, "imported_stress"), "imported_stress", library,
                           bindings, encoding, algorithm)
            self.assertEqual(len(fsm.controllers), 1, "imported loops must remain opaque")
            plain = _glue(self, fsm, library)
            buffered = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library, buffer_calls=True)))
            self.assertEqual([local for local in buffered.modules if local.name.startswith("uhls_fn_")], plain.modules)
            designs = {}
            for enabled, composition in ((False, plain), (True, buffered)):
                design, harness = _instrument(composition, fsm, library)
                instances = [resource.value for resource in design.resources if resource.kind == "inst"]
                self.assertCountEqual([name for name in instances if name.startswith("uhls_fn_")],
                                      [f"uhls_fn_{name}" for name in (*bindings, "imported_stress")])
                self.assertCountEqual([name for name in instances if name.startswith("uhls_call_buffer_")],
                                      [f"uhls_call_buffer_{name}" for name in bindings] if enabled else [])
                designs[enabled] = (design, harness, format_uglir(design), lower_uglir_to_rtl(design, "verilog"))
            saved_fsm = format_uhir(fsm)
            caller_sources = {Path(path): Path(path).read_bytes() for symbol in ("left", "right")
                              for path in library[f"callable_{symbol}"]["hdl"]["sources"]}
            old_helper = Path(library["callable_helper"]["hdl"]["sources"][0])
            reference = None
            for variant in ("native", "fixed_long", "data_dependent"):
                variant_dir = root / variant
                variant_dir.mkdir()
                selected = library if variant == "native" else _replace_helper(variant_dir, library, variant)
                for component in bindings.values():
                    self.assertEqual(selected[component]["callable"], library[component]["callable"])
                for enabled, (design, harness, saved_glue, saved_rtl) in designs.items():
                    with self.subTest(encoding=encoding, scheduler=algorithm, implementation=variant, buffered=enabled):
                        directory = variant_dir / ("buffered" if enabled else "unbuffered")
                        directory.mkdir()
                        if variant != "native":
                            assets = _collect_verilog_support_assets(design, selected, _GENERIC.parent)
                            self.assertNotIn(old_helper, assets.sources)
                        # The selected composition and caller HDL remain fixed
                        # across all helper substitutions. Compare per-callsite
                        # order; independent pure callers may interleave differently.
                        traces = _simulate(self, directory, design, selected, harness, buffered=enabled,
                                           check_monitors=(encoding, algorithm, variant, enabled) ==
                                           ("binary", "asap", "native", False))
                        if reference is None:
                            reference = traces
                        self.assertEqual(len(traces), len(reference))
                        for expected, actual in zip(reference, traces, strict=True):
                            self.assertEqual(actual, expected, "buffering or latency substitution changed a transaction trace")
                        self.assertEqual(format_uhir(fsm), saved_fsm)
                        self.assertEqual(format_uglir(design), saved_glue)
                        self.assertEqual(lower_uglir_to_rtl(design, "verilog"), saved_rtl)
                        for path, contents in caller_sources.items():
                            self.assertEqual(path.read_bytes(), contents)

    def test_binary_asap(self):
        self._check("binary", "asap")

    def test_binary_alap(self):
        self._check("binary", "alap")

    def test_one_hot_asap(self):
        self._check("one_hot", "asap")

    def test_one_hot_alap(self):
        self._check("one_hot", "alap")


if __name__ == "__main__":
    unittest.main()
