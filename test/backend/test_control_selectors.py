"""Captured fixed object identities retain their actual reset and enable state."""

import unittest

from uhls.backend.hls.uglir import (
    UGLIRAssign, UGLIRDesign, UGLIRPort, UGLIRResource,
    UGLIRSeqBlock, UGLIRSeqUpdate,
)
from uhls.backend.hls.verify.control_slice import extract_control
from test.backend.test_control_slice import _step


def _selector():
    return UGLIRDesign(
        "captured_selector",
        inputs=[UGLIRPort("input", "clk", "clock"),
                UGLIRPort("input", "rst", "i1"),
                UGLIRPort("input", "capture", "i1")],
        outputs=[UGLIRPort("output", "selected", "i1")],
        resources=[UGLIRResource("reg", "selector", "u32")],
        assigns=[UGLIRAssign("selected", "selector == 2:u32")],
        seq_blocks=[UGLIRSeqBlock(
            "clk", "rst", [UGLIRSeqUpdate("selector", "0:u32")],
            [UGLIRSeqUpdate("selector", "2:u32", "capture")])],
    )


class CapturedSelectorTests(unittest.TestCase):
    def test_fixed_selector_keeps_full_width_reset_and_enabled_capture(self):
        control = extract_control(_selector(), ["selected"], ["capture"])
        name = control.signal("selector")
        self.assertEqual(control.registers[name].width, 32)
        self.assertEqual(control.widths[name], 32)
        self.assertEqual(control.ranges[name], (0, 2))
        self.assertEqual(control.registers[name].reset, 0)
        self.assertEqual(set(control.inputs), {control.signal("capture")})
        state = {name: control.registers[name].reset}
        observed = []
        for capture in (0, 0, 1, 0, 1):
            values, following = _step(control, state, {"capture": capture})
            observed.append((state[name], values[control.signal("selected")]))
            state = following
        self.assertEqual(observed, [(0, 0), (0, 0), (0, 0), (2, 1), (2, 1)])
        self.assertEqual(state[name], 2)

    def test_reset_value_contributes_to_the_inferred_range(self):
        design = _selector()
        design.seq_blocks[0].reset_updates[0] = UGLIRSeqUpdate("selector", "7:u32")
        control = extract_control(design, ["selected"], ["capture"])
        name = control.signal("selector")
        self.assertEqual(control.ranges[name], (0, 7))
        self.assertEqual(control.registers[name].reset, 7)
        _, state = _step(control, {name: 7}, {"capture": 0})
        self.assertEqual(state[name], 7)
        _, state = _step(control, state, {"capture": 1})
        self.assertEqual(state[name], 2)

    def test_unrestricted_capture_is_not_inferred_from_its_reset(self):
        design = _selector()
        design.inputs.append(UGLIRPort("input", "payload", "u32"))
        design.seq_blocks[0].updates[0] = UGLIRSeqUpdate("selector", "payload", "capture")
        with self.assertRaisesRegex(ValueError, "at most 30 bits"):
            extract_control(design, ["selected"], ["capture", "payload"])

    def test_values_outside_the_model_arithmetic_range_are_rejected(self):
        for value in (1 << 30, (1 << 32) - 1):
            with self.subTest(value=value):
                design = _selector()
                design.seq_blocks[0].updates[0] = UGLIRSeqUpdate("selector", f"{value}:u32", "capture")
                with self.assertRaisesRegex(ValueError, "at most 30 bits"):
                    extract_control(design, ["selected"], ["capture"])


if __name__ == "__main__":
    unittest.main()
