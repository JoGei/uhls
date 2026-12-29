"""The allocated Boolean predicate adapter selects bit zero, not nonzero."""

import shutil
import unittest

from uhls.backend.hls.uglir import UGLIRAssign, UGLIRDesign, UGLIRPort
from uhls.backend.hls.verify.control_slice import extract_control
from test.backend.test_control_slice import _step


def _design():
    design = UGLIRDesign("lowbit_control", inputs=[
        UGLIRPort("input", "clk", "clock"), UGLIRPort("input", "rst", "i1"),
        UGLIRPort("input", "value", "u4"), UGLIRPort("input", "flag", "i1"),
    ])
    expressions = {
        "bit_value": ("i1", "value[0:0]"),
        "wide_value": ("u4", "value[0:0]"),
        "inverted": ("i1", "!value[0:0]"),
        "selected": ("u2", "flag ? value[0:0] : 2:u2"),
        "incremented": ("u2", "value[0:0] + 1:u1"),
    }
    for name, (kind, expression) in expressions.items():
        design.outputs.append(UGLIRPort("output", name, kind))
        design.assigns.append(UGLIRAssign(name, expression))
    return design, expressions


class ControlLowBitTests(unittest.TestCase):
    def test_exact_low_bit_and_self_determined_unsigned_width(self):
        design, expressions = _design()
        control = extract_control(design, expressions, ["value", "flag"])
        for value in range(16):
            for flag in range(2):
                values, _ = _step(control, {}, {"value": value, "flag": flag})
                bit = value & 1
                self.assertEqual({name: values[control.signal(name)] for name in expressions}, {
                    "bit_value": bit, "wide_value": bit, "inverted": 1 - bit,
                    "selected": bit if flag else 2, "incremented": bit + 1,
                })

    def test_unimplemented_or_malformed_slices_reject(self):
        for expression in ("value[1:0]", "value[0:1]", "value[flag:0]", "value[0]", "value[0:0", "value[0:0][0:0]"):
            with self.subTest(expression=expression):
                design, _ = _design()
                design.assigns[0] = UGLIRAssign("bit_value", expression)
                with self.assertRaisesRegex(ValueError, "unsupported communication-control"):
                    extract_control(design, ["bit_value"], ["value"])

    @unittest.skipUnless(shutil.which("verilator") and shutil.which("c++"), "Verilator and C++ required")
    def test_bit_slice_matches_generated_rtl_for_every_input(self):
        from test.backend.test_modular_concurrency import _simulate
        design, expressions = _design()
        control = extract_control(design, expressions, ["value", "flag"])
        checks = []
        for value in range(16):
            for flag in range(2):
                values, _ = _step(control, {}, {"value": value, "flag": flag})
                checks.append(f"d.value={value}; d.flag={flag}; d.eval();")
                for name in expressions:
                    expected = values[control.signal(name)]
                    checks.append(f'if (d.{name} != {expected}) throw std::runtime_error("{name} value={value} flag={flag}");')
        bench = '\n'.join([
            '#include "Vlowbit_control.h"', '#include "verilated.h"',
            '#include <stdexcept>', '#include <iostream>',
            'int main(int argc, char **argv) { Verilated::commandArgs(argc,argv);',
            'try { Vlowbit_control d; d.clk=0; d.rst=0;', *checks,
            'std::cout << "concurrency checks passed\\n"; return 0;',
            '} catch(const std::exception& e) { std::cerr << e.what(); return 1; }}',
        ])
        _simulate(self, design, {}, bench)


if __name__ == "__main__":
    unittest.main()
