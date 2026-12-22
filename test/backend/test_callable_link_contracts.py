"""Saved link artifacts must retain import selection and ABI assumptions."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilog import emit_uglir_to_verilog
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.impl import collect_flow_macros, estimate_analytical_area
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.uglir.wrap import wrap_uglir_design
from uhls.frontend import lower_source_to_uir
from test.backend.test_callable_linking import _compile, _export, _glue, _load_package, _only
from test.backend.test_modular_rtl import _GENERIC, _library_and_graph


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

    def test_opaque_reset_profile_cannot_be_retargeted_even_after_bus_wrapping(self):
        wrapped = wrap_uglir_design(self.design, wrap="slave", protocol="obi", component_library=self.library)
        for design in (self.design, parse_uglir(format_uglir(wrapped))):
            self.assertIn("module", lower_uglir_to_rtl(design, "verilog"))
            for reset in ("sync+active_lo", "async+active_hi", "async+active_lo"):
                with self.subTest(wrapped=design is not self.design, reset=reset):
                    with self.assertRaisesRegex(ValueError, "opaque HDL cannot be retargeted"):
                        lower_uglir_to_rtl(design, "verilog", reset=reset)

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


if __name__ == "__main__":
    unittest.main()
