from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.backend.hls import lower_uglir_to_rtl, wrap_uglir_design
from uhls.backend.hls.rtl.verilator import VerilatorWrappedRunner, _collect_verilog_support_assets
from uhls.backend.hls.uglir import (
    UGLIRAttach,
    UGLIRDesign,
    UGLIRParseError,
    UGLIRPort,
    UGLIRResource,
    format_uglir,
    parse_uglir,
    validate_uglir_for_rtl,
)


_COMPOSITION = """design composed
stage uglir
input clk : clock
input rst : i1
input req_valid : i1
input resp_ready : i1
input x : i32
output req_ready : i1
output resp_valid : i1
output result : i32
resources {
  inst helper_inst : helper
}
helper_inst.clk(clk)
helper_inst.rst(rst)
helper_inst.req_valid(req_valid)
helper_inst.resp_ready(resp_ready)
helper_inst.x(x)
helper_inst.req_ready(req_ready)
helper_inst.resp_valid(resp_valid)
helper_inst.result(result)
module helper {
  input clk : clock
  input rst : i1
  input req_valid : i1
  input resp_ready : i1
  input x : i32
  output req_ready : i1
  output resp_valid : i1
  output result : i32
  resources {
    reg pending_q : i1
    reg x_q : i32
    inst arithmetic : plus_one
  }
  arithmetic.x(x_q)
  arithmetic.y(result)
  assign req_ready = !rst & !pending_q
  assign resp_valid = !rst & pending_q
  seq clk {
    if rst {
      pending_q <= false
      x_q <= 0:i32
    } else {
      pending_q <= (req_valid & req_ready) ? true : ((resp_valid & resp_ready) ? false : pending_q)
      if req_valid & req_ready {
        x_q <= x
      }
    }
  }
}
module plus_one {
  input x : i32
  output y : i32
  assign y = x + 1:i32
}
"""


class GeneratedModuleTests(unittest.TestCase):
    def test_roundtrip_preserves_definition_catalog_and_local_names(self) -> None:
        design = parse_uglir(_COMPOSITION)
        rendered = format_uglir(design)
        self.assertEqual(parse_uglir(rendered), design)
        self.assertEqual([module.name for module in design.modules], ["helper", "plus_one"])
        self.assertEqual(rendered.count("module helper {"), 1)
        validate_uglir_for_rtl(design)

    def test_emits_generated_hierarchy_and_each_definition_once(self) -> None:
        design = parse_uglir(_COMPOSITION)
        verilog = lower_uglir_to_rtl(design, "verilog")
        for name in ("composed", "helper", "plus_one"):
            self.assertEqual(verilog.count(f"module {name} ("), 1)
        self.assertEqual(verilog.count("helper helper_inst ("), 1)
        self.assertIn("plus_one arithmetic (", verilog)
        self.assertIn(".result(result)", verilog)

    def test_multiple_instances_do_not_duplicate_definition_emission(self) -> None:
        design = parse_uglir("""design twice
stage uglir
input x : i32
output result : i32
resources {
  net middle : i32
  inst first : plus_one
  inst second : plus_one
}
first.x(x)
first.y(middle)
second.x(middle)
second.y(result)
module plus_one {
  input x : i32
  output y : i32
  assign y = x + 1:i32
}
""")
        verilog = lower_uglir_to_rtl(design, "verilog")
        self.assertEqual(verilog.count("module plus_one ("), 1)
        self.assertIn("plus_one first (", verilog)
        self.assertIn("plus_one second (", verilog)

    def test_rejects_duplicate_definition_names(self) -> None:
        design = parse_uglir(_COMPOSITION)
        design.modules.append(deepcopy(design.modules[0]))
        for action in (format_uglir, validate_uglir_for_rtl):
            with self.subTest(action=action.__name__):
                with self.assertRaisesRegex(ValueError, "duplicate generated module"):
                    action(design)
        with self.assertRaisesRegex(UGLIRParseError, "duplicate generated module"):
            parse_uglir(_COMPOSITION + "\nmodule helper {\n}\n")

    def test_rejects_invalid_names_and_nested_definition_catalogs(self) -> None:
        design = parse_uglir(_COMPOSITION)
        design.modules[0].name = "invalid.name"
        with self.assertRaisesRegex(ValueError, "invalid generated module name"):
            validate_uglir_for_rtl(design)
        design = parse_uglir(_COMPOSITION)
        design.modules[0].modules.append(UGLIRDesign("nested"))
        with self.assertRaisesRegex(ValueError, "nested definition catalog"):
            validate_uglir_for_rtl(design)

    def test_rejects_generated_port_signature_errors(self) -> None:
        cases = (
            ("missing", lambda design: design.attachments.pop(0), "missing ports"),
            ("unknown", lambda design: design.attachments.append(UGLIRAttach("helper_inst", "bad", "x")), "unknown ports"),
            ("type", lambda design: design.inputs.__setitem__(4, UGLIRPort("input", "x", "i16")), "expects 'i32'"),
            ("direction", lambda design: design.attachments.__setitem__(-1, UGLIRAttach("helper_inst", "result", "x")), "must drive a net or output"),
        )
        for name, mutate, message in cases:
            with self.subTest(case=name):
                design = parse_uglir(_COMPOSITION)
                mutate(design)
                with self.assertRaisesRegex(ValueError, message):
                    validate_uglir_for_rtl(design)

    def test_rejects_multiple_generated_output_drivers(self) -> None:
        design = parse_uglir(_COMPOSITION)
        design.resources.append(UGLIRResource("inst", "duplicate", "helper"))
        design.attachments.extend(
            UGLIRAttach("duplicate", attachment.port, attachment.signal)
            for attachment in list(design.attachments)
        )
        with self.assertRaisesRegex(ValueError, "driver"):
            validate_uglir_for_rtl(design)

    def test_rejects_generated_instantiation_cycles(self) -> None:
        design = UGLIRDesign("top", resources=[UGLIRResource("inst", "a_inst", "a")])
        design.modules = [
            UGLIRDesign("a", resources=[UGLIRResource("inst", "b_inst", "b")]),
            UGLIRDesign("b", resources=[UGLIRResource("inst", "a_inst", "a")]),
        ]
        with self.assertRaisesRegex(ValueError, "cyclic generated module"):
            validate_uglir_for_rtl(design)

    def test_legacy_external_instances_remain_supported(self) -> None:
        design = UGLIRDesign("top", resources=[UGLIRResource("inst", "external", "VENDOR")])
        validate_uglir_for_rtl(design)
        self.assertIn("VENDOR external (", lower_uglir_to_rtl(design, "verilog"))
        with self.assertRaisesRegex(ValueError, "requires --resources"):
            _collect_verilog_support_assets(design, None, Path.cwd())

    def test_collects_and_deduplicates_transitive_external_sources(self) -> None:
        design = UGLIRDesign("top", resources=[UGLIRResource("inst", "helper_inst", "helper")])
        design.modules = [
            UGLIRDesign("helper", resources=[UGLIRResource("inst", "leaf_inst", "leaf")]),
            UGLIRDesign("leaf", resources=[
                UGLIRResource("inst", "first", "VENDOR"),
                UGLIRResource("inst", "second", "VENDOR"),
            ]),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "vendor.v"
            source.write_text("module vendor(); endmodule\n", encoding="utf-8")
            library = {"VENDOR": {"hdl": {
                "language": "verilog", "module": "vendor", "source": "vendor.v",
                "include_dirs": ["."], "defines": ["VENDOR_FEATURE"],
            }}}
            assets = _collect_verilog_support_assets(design, library, root)
            self.assertEqual(assets.sources, (source,))
            self.assertEqual(assets.include_dirs, (root,))
            self.assertEqual(assets.defines, ("VENDOR_FEATURE",))

    def test_wrappers_preserve_generated_catalog_and_core_attachments(self) -> None:
        for protocol in ("wishbone", "obi"):
            with self.subTest(protocol=protocol):
                design = parse_uglir(_COMPOSITION)
                wrapped = wrap_uglir_design(design, "slave", protocol)
                self.assertEqual(wrapped.modules, design.modules)
                self.assertIsNot(wrapped.modules[0], design.modules[0])
                reparsed = parse_uglir(format_uglir(wrapped))
                self.assertEqual(reparsed.modules, wrapped.modules)
                validate_uglir_for_rtl(reparsed)
                verilog = lower_uglir_to_rtl(wrapped, "verilog")
                self.assertIn("helper helper_inst (", verilog)
                self.assertEqual(verilog.count("module helper ("), 1)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
    def test_wrapped_generated_modules_execute_without_external_library(self) -> None:
        design = wrap_uglir_design(parse_uglir(_COMPOSITION), "slave", "wishbone")
        runner = VerilatorWrappedRunner(design)
        try:
            self.assertEqual(runner.invoke({"x": 7}, {}).return_value, 8)
            self.assertEqual(runner.invoke({"x": 41}, {}).return_value, 42)
        finally:
            runner.close()


if __name__ == "__main__":
    unittest.main()
