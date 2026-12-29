"""Executable acceptance checks for exported callable packages and shared services."""

from __future__ import annotations

from copy import deepcopy
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import io
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.lib import merge_component_libraries, validate_component_library
from uhls.backend.hls.lib.callable import export_callable_library
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.cli import _resolve_component_library_for_design, main
from uhls.middleend.uir import Module, format_module, parse_module

from test.backend.test_modular_concurrency import _simulate
from test.backend.test_modular_memory import _MEMORY_BENCH, _SOURCE as _MEMORY_SOURCE
from test.backend.test_modular_rtl import _GENERIC, _HARNESS, _ROOT, _SOURCE, _library_and_graph


def _only(module, *names):
    """Use actual bodyless µIR callers; no callee definition reaches sequencing."""
    return parse_module(format_module(Module(functions=[
        deepcopy(function) for function in module.functions if function.name in names
    ])))


def _load_package(path):
    components = json.loads(path.read_text(encoding="utf-8"))["components"]
    # Python consumers provide a library plus its root. The shared RTL harness
    # uses the generic root, so resolve this package's source paths explicitly.
    for component in components.values():
        hdl = component.get("hdl", {})
        for field in ("source",):
            if isinstance(hdl.get(field), str):
                hdl[field] = str((path.parent / hdl[field]).resolve())
        for field in ("sources", "include_dirs"):
            if isinstance(hdl.get(field), list):
                hdl[field] = [str((path.parent / value).resolve()) for value in hdl[field]]
    generic, _ = _library_and_graph()
    return validate_component_library({**generic, **components})


def _compile(testcase, module, top, library, bindings=None, encoding="binary"):
    _, graph = _library_and_graph()

    def roundtrip(design):
        rendered = format_uhir(design)
        parsed = parse_uhir(rendered)
        testcase.assertEqual(format_uhir(parsed), rendered, design.stage)
        return parsed

    seq = roundtrip(lower_module_to_seq(module, top=top, call_bindings=bindings, component_library=library))
    alloc = roundtrip(lower_seq_to_alloc(seq, executability_graph=graph))
    sched = roundtrip(lower_alloc_to_sched(alloc))
    bound = roundtrip(lower_sched_to_bind(sched))
    return roundtrip(lower_bind_to_fsm(bound, encoding=encoding))


def _glue(testcase, fsm, library):
    design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
    testcase.assertEqual(parse_uglir(format_uglir(design)), design)
    return design


def _export(testcase, directory, module, top, library, bindings=None):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{top}.uhlslib"
    fsm = _compile(testcase, module, top, library, bindings)
    payload = export_callable_library(fsm, path, library, _GENERIC.parent)
    testcase.assertEqual(json.loads(path.read_text(encoding="utf-8")), payload)
    return path


class CallableCLIPathTests(unittest.TestCase):
    def test_export_import_cli_preserves_dependencies_across_output_directories(self):
        with tempfile.TemporaryDirectory(prefix="uhls-callable-cli-") as temporary:
            root = Path(temporary)

            def invoke(*args):
                output = io.StringIO()
                with redirect_stdout(output), redirect_stderr(output):
                    result = main(list(map(str, args)))
                self.assertEqual(result, 0, output.getvalue())

            def artifact(unit, stage, extension="uhir"):
                path = root / unit / stage / f"design.{extension}"
                path.parent.mkdir(parents=True, exist_ok=True)
                return path

            def backend(unit, seq):
                previous = seq
                for stage in ("alloc", "sched", "bind", "fsm"):
                    output = artifact(unit, stage)
                    options = {"alloc": ["-exg", _GENERIC], "sched": ["--algo", "asap"]}.get(stage, [])
                    invoke(stage, previous, *options, "-o", output)
                    previous = output
                    design = parse_uhir(output.read_text(encoding="utf-8"))
                    self.assertTrue(design.component_libraries)
                    self.assertTrue(all((output.parent / path).is_file() for path in design.component_libraries))
                return previous

            with patch.dict("os.environ", {"UHLS_ROOT": str(_ROOT)}):
                helper_input = artifact("helper", "input", "uir")
                helper_input.write_text(format_module(lower_source_to_uir(
                    "int32_t helper(int32_t x) { return x * 3 + 1; }")), encoding="utf-8")
                helper_seq = artifact("helper", "seq")
                invoke("seq", helper_input, "--top", "helper", "-o", helper_seq)
                helper_fsm = backend("helper", helper_seq)
                package = root / "package" / "helper.uhlslib"
                package.parent.mkdir()
                invoke("lib", helper_fsm, "--export-callable", "--reset", "sync+active_lo", "-o", package)
                exported = json.loads(package.read_text(encoding="utf-8"))["components"]["callable_helper"]
                self.assertEqual(exported["callable"]["protocol"]["reset"]["active"], "lo")
                self.assertEqual(exported["ports"]["rst"]["active"], "lo")
                moved = root / "relocated"
                shutil.copytree(package.parent, moved)
                shutil.rmtree(package.parent)
                package = moved / package.name

                caller_input = artifact("caller", "input", "uir")
                caller_input.write_text("""func caller(x:i32) -> i32
block entry:
  a:i32 = call helper(x)
  b:i32 = call helper(a)
  ret b
""", encoding="utf-8")
                caller_seq = artifact("caller", "seq")
                invoke("seq", caller_input, "--top", "caller", "--resources", package,
                       "--bind-call", "helper=callable_helper", "-o", caller_seq)
                caller_fsm = backend("caller", caller_seq)
                glue = artifact("caller", "glue", "uglir")
                report = glue.parent / "link.json"
                invoke("glue", caller_fsm, "--link-report", report, "-o", glue)
                rtl = artifact("caller", "rtl", "v")
                invoke("rtl", glue, "--hdl", "verilog", "-o", rtl)
                linked = json.loads(report.read_text(encoding="utf-8"))
                selected = {unit["symbol"]: unit for unit in linked["units"]}
                self.assertEqual(set(selected), {"caller", "helper"})
                self.assertEqual(selected["helper"]["implementation"], "imported")
                self.assertEqual(selected["helper"]["component"], "callable_helper")
                self.assertEqual(selected["caller"]["implementation"], "source")
                self.assertNotIn("module uhls_fn_helper (", rtl.read_text(encoding="utf-8"))
                design = parse_uglir(glue.read_text(encoding="utf-8"))
                library, library_root = _resolve_component_library_for_design(
                    design, explicit_path=None, artifact_path=glue)
                assets = _collect_verilog_support_assets(design, library, library_root)
                self.assertTrue(assets.sources)
                self.assertTrue(all(path.is_file() for path in assets.sources))
                self.assertTrue(any(moved in path.parents for path in assets.sources))

                # Buffering is a composition choice; saved function HDL and
                # imported dependencies remain usable through wrapper emission.
                buffered_glue = artifact("caller", "buffered", "uglir")
                buffered_report = buffered_glue.parent / "link.json"
                invoke("glue", caller_fsm, "--buffer-calls", "--link-report", buffered_report,
                       "-o", buffered_glue)
                buffered = parse_uglir(buffered_glue.read_text(encoding="utf-8"))
                buffered_selection = json.loads(buffered_report.read_text(encoding="utf-8"))
                units = {unit["symbol"]: unit for unit in buffered_selection["units"]}
                self.assertNotIn("call_buffer", units["caller"])
                self.assertEqual(units["helper"]["call_buffer"], {
                    "module": "uhls_call_buffer_helper", "instance": "u_buffer_proc_helper",
                    "capacity": 1, "request_registered": True, "response_registered": True,
                })
                self.assertEqual(buffered_selection["composed_timing"], {
                    "kind": "unknown", "reason": "registered_call_buffers",
                })
                self.assertEqual([local for local in buffered.modules if local.name.startswith("uhls_fn_")],
                                 design.modules)
                self.assertTrue(any(resource.value == "uhls_call_buffer_helper" for resource in buffered.resources))
                buffered_rtl = artifact("caller", "buffered_rtl", "v")
                invoke("rtl", buffered_glue, "--hdl", "verilog", "-o", buffered_rtl)
                self.assertIn("module uhls_call_buffer_helper (", buffered_rtl.read_text(encoding="utf-8"))
                wrapped = artifact("caller", "buffered_obi", "uglir")
                invoke("glue", buffered_glue, "--wrap", "slave", "--protocol", "obi", "-o", wrapped)
                invoke("rtl", wrapped, "--hdl", "verilog", "-o", artifact("caller", "buffered_obi_rtl", "v"))
                diagnostics = io.StringIO()
                with redirect_stdout(diagnostics), redirect_stderr(diagnostics):
                    result = main(["glue", str(buffered_glue), "--buffer-calls"])
                self.assertNotEqual(result, 0)
                self.assertIn("requires modular fsm-stage", diagnostics.getvalue())


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required for callable linking acceptance")
class CallableLinkingTests(unittest.TestCase):
    def test_independent_packages_share_one_helper_after_relocation_and_source_override(self):
        module = lower_source_to_uir(_SOURCE)
        generic, _ = _library_and_graph()
        bench = _HARNESS.replace("accepted=6 retired=4 aborted=2", "concurrency checks passed")
        with tempfile.TemporaryDirectory(prefix="uhls-callable-link-") as temporary:
            root = Path(temporary)
            original = root / "original"
            helper = _export(self, original / "helper", _only(module, "helper"), "helper", generic)
            helper_library = _load_package(helper)
            packages = []
            for symbol in ("left", "right"):
                packages.append(_export(self, original / symbol, _only(module, symbol), symbol,
                                        helper_library, {"helper": "callable_helper"}))
            # Independently exported callers each carry the same service's HDL.
            # Merging must retain one component identity and one physical helper.
            merged = original / "merged.uhlslib"
            merge_component_libraries(packages, merged)
            relocated = root / "relocated"
            shutil.copytree(original, relocated)
            shutil.rmtree(original)
            library = _load_package(relocated / "merged.uhlslib")
            bindings = {symbol: f"callable_{symbol}" for symbol in ("helper", "left", "right")}

            for encoding, caller in (
                ("binary", _only(module, "modular_rtl_case")),
                # Explicit bindings must override matching source bodies. These
                # bodies deliberately compute different answers to reveal an
                # accidental regeneration that a structural check could miss.
                ("one_hot", lower_source_to_uir(_SOURCE.replace("x * 3 + 1", "x * 9 + 99")
                                                .replace("helper(x) + 4", "x + 123")
                                                .replace("helper(x) - 2", "x - 456"))),
            ):
                with self.subTest(encoding=encoding):
                    fsm = _compile(self, caller, "modular_rtl_case", library, bindings, encoding)
                    imported = [region for region in fsm.regions if any(
                        "import_component" in node.attributes for node in region.nodes)]
                    self.assertEqual(len(imported), 3)
                    self.assertTrue(all(len(region.nodes) == 2 for region in imported))
                    design = _glue(self, fsm, library)
                    instances = [resource.value for resource in design.resources if resource.kind == "inst"]
                    self.assertEqual(len(instances), 4)
                    for symbol, component in bindings.items():
                        self.assertEqual(instances.count(f"uhls_fn_{symbol}"), 1, instances)
                        self.assertTrue(any(resource.kind == "port" and
                                            f"component={component}," in resource.value
                                            for resource in design.resources))
                    self.assertEqual([local.name for local in design.modules], ["uhls_fn_modular_rtl_case"])
                    assets = _collect_verilog_support_assets(design, library, _GENERIC.parent)
                    self.assertTrue(all(path.is_file() for path in assets.sources))
                    self.assertTrue(any(relocated in path.parents for path in assets.sources))
                    self.assertFalse(any(original in path.parents for path in assets.sources))
                    _simulate(self, design, library, bench)

            # The same independent golden vectors, holds, and reset sequences
            # also exercise automatic whole-source hierarchy construction and
            # known local timing with optional transport latency.
            whole = _compile(self, module, "modular_rtl_case", generic)
            for buffered in (False, True):
                with self.subTest(whole_source=True, buffered=buffered):
                    whole_design = parse_uglir(format_uglir(lower_fsm_to_uglir(
                        whole, component_library=generic, buffer_calls=buffered)))
                    self.assertCountEqual([resource.value for resource in whole_design.resources
                                           if resource.kind == "inst" and resource.value.startswith("uhls_fn_")],
                                          [f"uhls_fn_{symbol}" for symbol in ("modular_rtl_case", "helper", "left", "right")])
                    _simulate(self, whole_design, generic, bench)

    def test_bodyless_import_keeps_loop_memory_alias_and_zero_latency_response_semantics(self):
        source = _MEMORY_SOURCE.replace("int32_t memory_case(", "int32_t memory_body(") + """
int32_t memory_case(int32_t x, int32_t A[8], int32_t B[8]) {
    return memory_body(x, A, B);
}
"""
        module = lower_source_to_uir(source)
        generic, _ = _library_and_graph()
        with tempfile.TemporaryDirectory(prefix="uhls-callable-memory-") as temporary:
            root = Path(temporary)
            package = _export(self, root / "original", module, "memory_body", generic)
            relocated = root / "relocated"
            shutil.copytree(package.parent, relocated)
            shutil.rmtree(package.parent)
            library = _load_package(relocated / package.name)
            caller = _only(module, "memory_case")
            self.assertEqual([function.name for function in caller.functions], ["memory_case"])
            fsm = _compile(self, caller, "memory_case", library, {"memory_body": "callable_memory_body"})
            self.assertEqual(len(fsm.controllers), 1, "opaque loop/function bodies must not be regenerated")
            for buffered in (False, True):
                with self.subTest(buffered=buffered):
                    design = parse_uglir(format_uglir(lower_fsm_to_uglir(
                        fsm, component_library=library, buffer_calls=buffered)))
                    instances = [resource.value for resource in design.resources if resource.kind == "inst"]
                    for symbol in ("memory_body", "forward", "leaf"):
                        self.assertEqual(instances.count(f"uhls_fn_{symbol}"), 1)
                        self.assertEqual(instances.count(f"uhls_call_buffer_{symbol}"), int(buffered))
                    # The same independent golden effect trace exercises captured
                    # array selectors, aliasing, final-false header reads, zero-
                    # latency memory responses, stalls and store reset/replay.
                    _simulate(self, design, library, _MEMORY_BENCH)


if __name__ == "__main__":
    unittest.main()
