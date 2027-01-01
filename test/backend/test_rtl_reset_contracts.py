"""Reset retargeting preserves canonical control and opaque reset contracts."""

from copy import deepcopy
from dataclasses import replace
import unittest

from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilog import emit_uglir_to_verilog
from uhls.backend.hls.uglir import UGLIRAssign, UGLIRResource, format_uglir, parse_uglir

from test.backend.test_generated_modules import _COMPOSITION


_OPAQUE = """design resets
stage uglir
input clk : clock
input rst : i1
input valid : i1
output ready : i1
resources {
  reg pending : i1
  net rst_n : i1
  inst high : HIGH
  inst low : LOW
  port high_reset : instance_reset<port=reset, kind=sync, active=hi> high
  port low_reset : instance_reset<port=reset_n, kind=sync, active=lo> low
}
high.reset(rst)
low.reset_n(rst_n)
assign rst_n = !rst
assign ready = !rst & !pending
seq clk {
  if rst {
    pending <= false
  } else {
    if !rst & valid {
      pending <= !rst
    }
  }
}
"""


class RTLResetContractTests(unittest.TestCase):
    def test_polarity_rewrites_control_and_opaque_bindings_without_mutating_graph(self):
        design = parse_uglir(_OPAQUE)
        before = format_uglir(design)
        high = lower_uglir_to_rtl(design, "verilog")
        low = lower_uglir_to_rtl(design, "verilog", reset="sync+active_lo")
        self.assertIn("assign ready = !rst & !pending;", high)
        self.assertIn(".reset(rst)", high)
        self.assertIn("assign __uhls_reset_active_rst = !rst;", low)
        self.assertIn("assign ready = !__uhls_reset_active_rst & !pending;", low)
        self.assertIn("if (!__uhls_reset_active_rst & valid)", low)
        self.assertIn("pending <= !__uhls_reset_active_rst;", low)
        self.assertIn(".reset(__uhls_reset_active_rst)", low)
        self.assertIn("assign rst_n = !__uhls_reset_active_rst;", low)
        self.assertIn(".reset_n(rst_n)", low)
        self.assertIn("if (!(rst)) begin", low)
        self.assertEqual(format_uglir(design), before)
        self.assertEqual(lower_uglir_to_rtl(design, "verilog", reset="sync+active_lo"), low)
        self.assertEqual(emit_uglir_to_verilog(design), high)

    def test_generated_reset_passthrough_and_alias_collision(self):
        design = parse_uglir(_COMPOSITION)
        design.resources.append(UGLIRResource("net", "__uhls_reset_active_rst", "i1"))
        design.assigns.append(UGLIRAssign("__uhls_reset_active_rst", "false"))
        low = lower_uglir_to_rtl(design, "verilog", reset="async+active_lo")
        root, helper, arithmetic = low.split("endmodule")[:3]
        self.assertIn("assign __uhls_reset_active_rst_ = !rst;", root)
        self.assertIn(".rst(rst)", root)
        self.assertIn("assign req_ready = !__uhls_reset_active_rst & !pending_q;", helper)
        self.assertIn("always @(posedge clk or negedge rst)", helper)
        self.assertNotIn("__uhls_reset_active", arithmetic)

    def test_fixed_opaque_reset_kind_cannot_be_changed_by_polarity(self):
        design = parse_uglir(_OPAQUE)
        for polarity in ("hi", "lo"):
            with self.subTest(polarity=polarity), self.assertRaisesRegex(ValueError, "requires sync reset"):
                lower_uglir_to_rtl(design, "verilog", reset=f"async+active_{polarity}")
        asynchronous = deepcopy(design)
        asynchronous.resources = [replace(resource, value=resource.value.replace("kind=sync", "kind=async"))
                                  if resource.kind == "port" else resource for resource in asynchronous.resources]
        with self.assertRaisesRegex(ValueError, "requires async reset"):
            emit_uglir_to_verilog(asynchronous)
        self.assertIn("negedge rst", lower_uglir_to_rtl(asynchronous, "verilog", reset="async+active_lo"))

    def test_direct_emission_checks_retained_reset_metadata(self):
        design = parse_uglir(_OPAQUE)
        index = next(i for i, resource in enumerate(design.resources) if resource.id == "high_reset")
        for value in ("instance_reset<port=reset, kind=sync>",
                      "instance_reset<port=reset, kind=sync, active=invalid>",
                      "instance_reset<port=reset, kind=sync, active=lo>",
                      "instance_reset<port=missing, kind=sync, active=hi>"):
            changed = deepcopy(design)
            changed.resources[index] = replace(changed.resources[index], value=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "instance reset"):
                emit_uglir_to_verilog(changed)


if __name__ == "__main__":
    unittest.main()
