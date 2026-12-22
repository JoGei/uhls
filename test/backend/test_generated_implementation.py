from __future__ import annotations

from copy import deepcopy
import unittest

from uhls.backend.hls.impl import collect_flow_macros, estimate_analytical_area
from uhls.backend.hls.uglir import UGLIRDesign, UGLIRMux, UGLIRMuxCase, UGLIRResource


def _hierarchy():
    leaf = UGLIRDesign("leaf", resources=[
        UGLIRResource("reg", "state_q", "u8"),
        UGLIRResource("mem", "local_mem", "i8[2]"),
        UGLIRResource("inst", "memory", "RM_IHPSG13_TEST<W=8>", "RAM<word_t=i8>"),
    ], muxes=[UGLIRMux("select", "u8", "choice", [
        UGLIRMuxCase("false", "a"), UGLIRMuxCase("true", "b"),
    ])])
    wrapper = UGLIRDesign("wrapper", resources=[
        UGLIRResource("reg", "state_q", "u4"),
        UGLIRResource("inst", "nested", "leaf", "proc_leaf"),
    ])
    unused = UGLIRDesign("unused", resources=[UGLIRResource("inst", "absent", "UNLINKED")])
    return UGLIRDesign("top", resources=[
        UGLIRResource("reg", "state_q", "u2"),
        UGLIRResource("inst", "left", "wrapper", "proc_left"),
        UGLIRResource("inst", "right", "wrapper", "proc_right"),
        UGLIRResource("inst", "shared", "leaf", "proc_shared"),
    ], modules=[wrapper, leaf, unused])


_LIBRARY = {
    "RAM": {
        "parameters": {"word_t": {"kind": "type"}},
        "ppa_estimate": {"area_um2": 10.0},
        "hdl": {
            "language": "verilog", "module": "RM_IHPSG13_TEST", "source": "ram.v",
            "include_dirs": ["include"], "defines": ["FUNCTIONAL"],
            "lef_files": ["ram.lef"], "liberty_files": ["ram.lib"], "gds_files": ["ram.gds"],
        },
    },
}


class GeneratedImplementationTests(unittest.TestCase):
    def test_area_counts_physical_instances_and_ignores_unused_definitions(self):
        design = _hierarchy()
        original = deepcopy(design)
        report = estimate_analytical_area(design, component_library=_LIBRARY)
        by_category = {item.category: item for item in report.items}
        self.assertAlmostEqual(report.total_area_um2, 127.6)
        self.assertEqual(by_category["component"].count, 3)
        self.assertEqual(by_category["component"].total_area_um2, 30.0)
        self.assertEqual(by_category["registers"].count, 6)
        self.assertEqual(by_category["registers"].total_area_um2, 34.0)
        self.assertEqual(by_category["memories"].count, 3)
        self.assertEqual(by_category["muxes"].count, 3)
        self.assertFalse(report.warnings)
        self.assertEqual(design, original)

    def test_macro_paths_distinguish_repeated_instances_and_vendor_overrides(self):
        design = _hierarchy()
        original = deepcopy(design)
        for target in (None, "ihp130"):
            with self.subTest(target=target):
                macros = collect_flow_macros(target, design, _LIBRARY)
                self.assertEqual({macro.instance_name for macro in macros}, {
                    "left/nested/memory", "right/nested/memory", "shared/memory",
                })
                self.assertEqual(len(macros), 3)
                for macro in macros:
                    self.assertEqual(macro.component_name, "RAM" if target == "ihp130" else "RAM<word_t=i8>")
                    self.assertEqual(macro.module_name, "RM_IHPSG13_TEST")
                    self.assertEqual(macro.verilog_sources, ("ram.v",))
                    self.assertEqual(macro.include_dirs, ("include",))
                    self.assertEqual(macro.defines, ("FUNCTIONAL",))
                    self.assertEqual(macro.lef_files, ("ram.lef",))
                    self.assertEqual(macro.liberty_files, ("ram.lib",))
                    self.assertEqual(macro.gds_files, ("ram.gds",))
        self.assertEqual(design, original)

    def test_rejects_recursive_physical_hierarchy_before_estimating(self):
        design = UGLIRDesign("top", resources=[UGLIRResource("inst", "first", "recursive")], modules=[
            UGLIRDesign("recursive", resources=[UGLIRResource("inst", "again", "recursive")]),
        ])
        for action in (lambda: estimate_analytical_area(design), lambda: collect_flow_macros(None, design, {})):
            with self.assertRaisesRegex(ValueError, "cyclic generated module instantiation"):
                action()


if __name__ == "__main__":
    unittest.main()
