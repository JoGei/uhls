"""Saved link artifacts must retain import selection and ABI assumptions."""

from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls import lower_fsm_to_uglir
from uhls.backend.hls.lib.callable import export_callable_library
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilog import emit_uglir_to_verilog
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.impl import collect_flow_macros, estimate_analytical_area
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.uglir.wrap import wrap_uglir_design
from uhls.frontend import lower_source_to_uir
from test.backend.test_callable_linking import _compile, _export, _glue, _load_package, _only
from test.backend.test_modular_rtl import _GENERIC, _library_and_graph
from test.backend.test_modular_concurrency import _simulate


class CallableLinkContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="uhls-callable-contract-link-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        module = lower_source_to_uir("""
int32_t helper(int32_t x) { return x + 1; }
int32_t caller(int32_t x) { return helper(x); }
""")
        generic, _ = _library_and_graph()
        package = _export(self, self.root, _only(module, "helper"), "helper", generic)
        self.library = _load_package(package)
        self.fsm = _compile(self, _only(module, "caller"), "caller", self.library,
                            {"helper": "callable_helper"})
        self.design = _glue(self, self.fsm, self.library)

    def test_explicit_selection_survives_saved_glue_and_same_module_alternative(self):
        alternative = deepcopy(self.library["callable_helper"])
        alternative["hdl"]["sources"] = [str(self.root / "unselected-missing.v")]
        library = {"alternative_helper": alternative, **self.library}
        saved = parse_uglir(format_uglir(self.design))
        assets = _collect_verilog_support_assets(saved, library, _GENERIC.parent)
        self.assertTrue(all(source.is_file() for source in assets.sources))
        self.assertFalse(any(source.name == "unselected-missing.v" for source in assets.sources))
        self.assertEqual(len(assets.sources), len({source.read_bytes() for source in assets.sources}))

    def test_saved_glue_rejects_changed_callable_abi(self):
        library = deepcopy(self.library)
        changed = library["callable_helper"]
        changed["callable"]["signature"]["return_type"] = "i64"
        changed["ports"]["result"]["type"] = "i64"
        with self.assertRaisesRegex(ValueError, "stale callable contract"):
            _collect_verilog_support_assets(self.design, library, _GENERIC.parent)
        with self.assertRaisesRegex(ValueError, "stale callable contract"):
            _glue(self, self.fsm, library)

    def test_imported_instances_remain_resolvable_by_implementation_tools(self):
        collaterals = collect_flow_macros(None, self.design, self.library)
        helper = next(item for item in collaterals if item.instance_name == "u_proc_helper")
        self.assertEqual(helper.component_name, "callable_helper")
        report = estimate_analytical_area(self.design, component_library=self.library, library_root=_GENERIC.parent)
        self.assertTrue(any(item.label == "callable_helper" for item in report.items))

    def test_missing_and_orphaned_import_metadata_are_diagnosed(self):
        from dataclasses import replace

        missing = deepcopy(self.design)
        missing.resources = [item for item in missing.resources if not item.value.startswith("callable_import<")]
        with self.assertRaisesRegex(ValueError, "requires callable_import contract metadata"):
            _collect_verilog_support_assets(missing, self.library, _GENERIC.parent)
        orphaned = deepcopy(self.design)
        orphaned.resources = [replace(item, target="missing_instance") if item.value.startswith("callable_import<") else item
                              for item in orphaned.resources]
        with self.assertRaisesRegex(ValueError, "unique instance target"):
            lower_uglir_to_rtl(orphaned, "verilog")

    def test_root_name_override_cannot_shadow_imported_module(self):
        with self.assertRaisesRegex(ValueError, "collides"):
            emit_uglir_to_verilog(self.design, module_name="uhls_fn_helper")

    def test_opaque_reset_polarity_adapts_but_kind_cannot_change_after_wrapping(self):
        wrapped = wrap_uglir_design(self.design, wrap="slave", protocol="obi", component_library=self.library)
        for design in (self.design, parse_uglir(format_uglir(wrapped))):
            self.assertIn("module", lower_uglir_to_rtl(design, "verilog"))
            self.assertIn("module", lower_uglir_to_rtl(design, "verilog", reset="sync+active_lo"))
            for reset in ("async+active_hi", "async+active_lo"):
                with self.subTest(wrapped=design is not self.design, reset=reset):
                    with self.assertRaisesRegex(ValueError, "requires sync reset"):
                        lower_uglir_to_rtl(design, "verilog", reset=reset)

    def test_saved_import_reset_metadata_matches_selected_contract(self):
        from dataclasses import replace

        legacy = deepcopy(self.design)
        legacy.resources = [replace(item, value=item.value.replace(", reset_kind=sync, reset_active=hi", ""))
                            if item.value.startswith("callable_import<") else item for item in legacy.resources]
        self.assertIn("module", lower_uglir_to_rtl(legacy, "verilog", reset="sync+active_lo"))
        _collect_verilog_support_assets(legacy, self.library, _GENERIC.parent)
        for replacement in ("reset_kind=sync, reset_active=lo", "reset_kind=sync", "reset_kind=async, reset_active=hi"):
            changed = deepcopy(self.design)
            changed.resources = [replace(item, value=item.value.replace("reset_kind=sync, reset_active=hi", replacement))
                                 if item.value.startswith("callable_import<") else item for item in changed.resources]
            with self.subTest(metadata=replacement):
                with self.assertRaisesRegex(ValueError, "reset"):
                    _collect_verilog_support_assets(changed, self.library, _GENERIC.parent)
        malformed = deepcopy(self.design)
        malformed.resources = [replace(item, value=item.value.replace(", reset_active=hi", ""))
                               if item.value.startswith("callable_import<") else item for item in malformed.resources]
        with self.assertRaisesRegex(ValueError, "callable import"):
            lower_uglir_to_rtl(malformed, "verilog")

    def test_primitive_reset_metadata_matches_selected_library(self):
        from dataclasses import replace

        generic, _ = _library_and_graph()
        module = lower_source_to_uir("int32_t primitive(int32_t x) { return x * 3 + 1; }")
        design = _glue(self, _compile(self, module, "primitive", generic), generic)
        _collect_verilog_support_assets(design, generic, _GENERIC.parent)
        for change in (None, "kind=async", "active=lo", "port=missing"):
            changed = deepcopy(design)
            local = next(local for local in changed.modules
                         if any(item.value.startswith("instance_reset<") for item in local.resources))
            metadata = next(item for item in local.resources if item.value.startswith("instance_reset<"))
            if change is None:
                local.resources.remove(metadata)
            else:
                import re
                key = change.split("=")[0]
                value = re.sub(rf"{key}=[^,>]+", change, metadata.value)
                local.resources[local.resources.index(metadata)] = replace(metadata, value=value)
            with self.subTest(change=change):
                with self.assertRaisesRegex(ValueError, "missing or stale instance_reset metadata; rerun glue"):
                    _collect_verilog_support_assets(changed, generic, _GENERIC.parent)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator is required")
    def test_mixed_callable_reset_polarities_execute_and_recover_after_reset(self):
        module = lower_source_to_uir("""
int32_t high(int32_t x) { return x * 3 + 1; }
int32_t low(int32_t x) { return x * 5 - 2; }
int32_t mixed(int32_t x) { return high(x) + low(x + 2); }
""")
        generic, _ = _library_and_graph()
        library = dict(generic)
        for symbol, active in (("high", "hi"), ("low", "lo")):
            path = self.root / symbol / "package.json"
            fsm = _compile(self, _only(module, symbol), symbol, generic)
            export_callable_library(fsm, path, generic, _GENERIC.parent, reset=f"sync+active_{active}")
            library.update(_load_package(path))
        fsm = _compile(self, _only(module, "mixed"), "mixed", library,
                       {"high": "callable_high", "low": "callable_low"})
        for buffered in (False, True):
            design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library, buffer_calls=buffered)))
            resets = {item.target: item.value for item in design.resources if item.value.startswith("callable_import<")}
            self.assertIn("reset_active=hi", resets["u_proc_high"])
            self.assertIn("reset_active=lo", resets["u_proc_low"])
            for active in ("hi", "lo"):
                with self.subTest(buffered=buffered, active=active):
                    harness = _MIXED_RESET_BENCH.replace("_TOP_", design.name).replace("_ASSERTED_", "1" if active == "hi" else "0")
                    with patch("test.backend.test_modular_concurrency.lower_uglir_to_rtl",
                               side_effect=lambda d, h: lower_uglir_to_rtl(d, h, reset=f"sync+active_{active}")):
                        _simulate(self, design, library, harness)

    def test_link_diagnoses_absent_module_and_conflicting_support_sources(self):
        library = deepcopy(self.library)
        empty = self.root / "empty.v"
        empty.write_text("// No implementation here.\n", encoding="utf-8")
        library["callable_helper"]["hdl"]["sources"] = [str(empty)]
        with self.assertRaisesRegex(ValueError, "do not define selected module"):
            _collect_verilog_support_assets(self.design, library, _GENERIC.parent)

        library = deepcopy(self.library)
        duplicate = self.root / "other-helper.v"
        source = next(Path(path) for path in library["callable_helper"]["hdl"]["sources"]
                      if "module uhls_fn_helper" in Path(path).read_text(encoding="utf-8"))
        duplicate.write_bytes(source.read_bytes() + b"\n// Independent, conflicting source file.\n")
        library["callable_helper"]["hdl"]["sources"].append(str(duplicate))
        with self.assertRaisesRegex(ValueError, "conflicting HDL module 'uhls_fn_helper'"):
            _collect_verilog_support_assets(self.design, library, _GENERIC.parent)


_MIXED_RESET_BENCH = r'''
#include "V_TOP_.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  V_TOP_ dut;
  constexpr bool asserted = _ASSERTED_;
  auto check = [](bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
  };
  auto tick = [&]() { dut.clk = 0; dut.eval(); dut.clk = 1; dut.eval(); dut.clk = 0; dut.eval(); };
  auto reset = [&]() {
    dut.rst = asserted; dut.req_valid = 1; dut.resp_ready = 1;
    for (int i = 0; i < 3; ++i) {
      dut.eval(); check(!dut.req_ready && !dut.resp_valid, "reset must mask root handshake"); tick();
    }
    dut.req_valid = 0; dut.resp_ready = 0; dut.rst = !asserted; tick();
    check(!dut.resp_valid, "reset left a stale response");
  };
  auto accept = [&](int x) {
    dut.x_0 = x; dut.req_valid = 1;
    bool accepted = false;
    for (int i = 0; i < 200; ++i) {
      dut.eval(); bool fire = dut.req_ready; tick();
      if (fire) { accepted = true; break; }
    }
    check(accepted, "request timeout"); dut.req_valid = 0; dut.x_0 = 0x6badcafe;
  };
  auto wait_result = [&](int x) {
    for (int i = 0; i < 400 && !dut.resp_valid; ++i) tick();
    check(dut.resp_valid, "mixed reset callable completion timeout");
    for (int i = 0; i < 32; ++i) {
      check(dut.resp_valid && !dut.req_ready, "held response/capacity lost");
      check(static_cast<int32_t>(dut.result) == 8 * x + 9, "mixed reset result mismatch"); tick();
    }
  };
  try {
    reset();
    accept(13); for (int i = 0; i < 6; ++i) tick(); reset(); // Abort work in callees/buffers.
    accept(-7); wait_result(-7); reset(); // Abort a held completed response.
    for (int x : {0, 5, -12, 31}) {
      accept(x); wait_result(x); dut.resp_ready = 1; tick(); dut.resp_ready = 0;
      for (int i = 0; i < 3; ++i) { tick(); check(!dut.resp_valid, "duplicate response"); }
    }
  } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
  std::cout << "concurrency checks passed\n";
}
'''


if __name__ == "__main__":
    unittest.main()
