"""Control extraction follows physical hierarchy and refuses hidden influences."""

import unittest
import shutil

from uhls.backend.hls.uglir import (
    UGLIRAssign, UGLIRAttach, UGLIRConstant, UGLIRDesign, UGLIRPort, UGLIRResource,
    UGLIRSeqBlock, UGLIRSeqUpdate,
)
from uhls.backend.hls.verify.control_slice import extract_control


def _design(name="control"):
    return UGLIRDesign(name, inputs=[UGLIRPort("input", "clk", "clock"),
                                    UGLIRPort("input", "rst", "i1")])


def _counter():
    design = _design()
    design.inputs.append(UGLIRPort("input", "enable", "i1"))
    design.outputs.append(UGLIRPort("output", "done", "i1"))
    design.resources = [UGLIRResource("reg", "q", "u2"), UGLIRResource("net", "next_q", "u2")]
    design.assigns = [UGLIRAssign("done", "q == 3:u2"), UGLIRAssign("next_q", "q + 1:u2")]
    design.seq_blocks = [UGLIRSeqBlock("clk", "rst", [UGLIRSeqUpdate("q", "0:u2")],
                                     [UGLIRSeqUpdate("q", "next_q", "enable")])]
    return design


def _step(control, state, inputs):
    values = {**state, **{control.signal(key): value for key, value in inputs.items()}}
    for name, expression in control.nets.items():
        values[name] = expression.evaluate(values) & ((1 << control.widths[name]) - 1)
    following = {name: (reg.update.evaluate(values) if reg.enable is None or reg.enable.evaluate(values)
                        else state[name]) & ((1 << reg.width) - 1)
                 for name, reg in control.registers.items()}
    return values, following


class ControlSliceTests(unittest.TestCase):
    def test_registered_feedback_uses_old_state_and_exact_width(self):
        design = _counter()
        control = extract_control(design, ["next_q", "done"], ["rst", "enable"])
        state = {name: register.reset for name, register in control.registers.items()}
        observed = []
        for enable in (1, 1, 0, 1, 1):
            values, following = _step(control, state, {"enable": enable})
            observed.append((state[control.signal("q")], values[control.signal("done")]))
            state = following
        self.assertEqual(observed, [(0, 0), (1, 0), (2, 0), (2, 0), (3, 1)])
        self.assertEqual(state[control.signal("q")], 0)

    def test_typed_literal_precedence_ternary_and_assignment_context(self):
        design = _design()
        design.inputs += [UGLIRPort("input", "flag", "i1"), UGLIRPort("input", "input_bit", "u1")]
        expressions = {
            "precedence": ("i1", "flag & input_bit == 0:u1"),
            "wrap": ("i1", "(input_bit + 1:u1) == 0:u1"),
            "wide": ("u2", "1:u1 + 1:u1"),
            "wide_conditional": ("u2", "flag ? (1:u1 + 1:u1) : 0:u1"),
            "conditional": ("u2", "flag ? input_bit ? 2:u2 : 1:u2 : 3:u2"),
            "signed": ("i1", "flag == 1"),
            "signed_assign": ("u2", "flag"),
        }
        for name, (kind, expression) in expressions.items():
            design.outputs.append(UGLIRPort("output", name, kind))
            design.assigns.append(UGLIRAssign(name, expression))
        control = extract_control(design, expressions, ["flag", "input_bit"])
        values, _ = _step(control, {}, {"flag": 1, "input_bit": 1})
        self.assertEqual({name: values[control.signal(name)] for name in expressions},
                         {"precedence": 0, "wrap": 1, "wide": 2, "wide_conditional": 2, "conditional": 2, "signed": 1, "signed_assign": 1})
        rendered = control.nets[control.signal("conditional")].render(lambda name: name.replace("::", "__"))
        self.assertIn(" -> ", rendered)
        self.assertNotIn("?", rendered)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator required")
    def test_expression_slice_matches_emitted_rtl_for_finite_inputs(self):
        from test.backend.test_modular_concurrency import _simulate

        design = _design("expression_control")
        design.inputs += [UGLIRPort("input", "flag", "i1"), UGLIRPort("input", "input_bit", "u1")]
        design.constants.append(UGLIRConstant("small_constant", 1, "u1"))
        expressions = {
            "precedence": ("i1", "flag & input_bit == 0:u1"),
            "wrap": ("i1", "(input_bit + 1:u1) == 0:u1"),
            "wide": ("u2", "1:u1 + 1:u1"),
            "wide_conditional": ("u2", "flag ? (1:u1 + 1:u1) : 0:u1"),
            "conditional": ("u2", "flag ? input_bit ? 2:u2 : 1:u2 : 3:u2"),
            "signed_compare": ("i1", "flag == 1"),
            "signed_assign": ("u2", "flag"),
            "signed_literal": ("u2", "1:i1"),
            "underflow": ("i1", "(input_bit - 1) > 1"),
            "small_underflow": ("i1", "(input_bit - 1:u1) > 0:u1"),
            "inferred_constant_width": ("i1", "(small_constant + 1:u1) == 0:u1"),
        }
        for name, (kind, expression) in expressions.items():
            design.outputs.append(UGLIRPort("output", name, kind))
            design.assigns.append(UGLIRAssign(name, expression))
        control = extract_control(design, expressions, ["flag", "input_bit"])
        checks = []
        for flag in (0, 1):
            for bit in (0, 1):
                values, _ = _step(control, {}, {"flag": flag, "input_bit": bit})
                checks.append(f"d.flag={flag}; d.input_bit={bit}; d.eval();")
                for name in expressions:
                    expected = values[control.signal(name)]
                    checks.append(f'if (d.{name} != {expected}) throw std::runtime_error("{name} flag={flag} bit={bit}");')
        bench = '\n'.join([
            '#include "Vexpression_control.h"', '#include "verilated.h"',
            '#include <stdexcept>', '#include <iostream>',
            'int main(int argc, char **argv) { Verilated::commandArgs(argc,argv);',
            'try { Vexpression_control d; d.clk=0; d.rst=0;', *checks,
            'std::cout << "concurrency checks passed\\n"; return 0;',
            '} catch(const std::exception& e) { std::cerr << e.what(); return 1; }}',
        ])
        _simulate(self, design, {}, bench)

    def test_instances_are_physical_and_ports_are_aliases(self):
        leaf = _counter()
        leaf.name = "leaf"
        top = _design("top")
        top.inputs += [UGLIRPort("input", "a", "i1"), UGLIRPort("input", "b", "i1")]
        top.outputs += [UGLIRPort("output", "left_done", "i1"), UGLIRPort("output", "right_done", "i1")]
        top.modules = [leaf]
        for instance, enable, output in (("left", "a", "left_done"), ("right", "b", "right_done")):
            top.resources.append(UGLIRResource("inst", instance, "leaf"))
            top.attachments.extend(UGLIRAttach(instance, port, signal) for port, signal in
                                   (("clk", "clk"), ("rst", "rst"), ("enable", enable), ("done", output)))
        control = extract_control(top, ["left_done", "right_done"], ["a", "b"])
        reversed_control = extract_control(top, ["right_done", "left_done", "right_done"], ["b", "a"])
        self.assertEqual(control, reversed_control)
        self.assertEqual(list(control.registers), list(reversed_control.registers))
        self.assertEqual(list(control.nets), list(reversed_control.nets))
        self.assertEqual(list(control.inputs), list(reversed_control.inputs))
        self.assertEqual(set(control.registers), {"root::left::q", "root::right::q"})
        self.assertEqual(set(control.inputs), {"root::a", "root::b"})
        state = {name: 0 for name in control.registers}
        for _ in range(3):
            _, state = _step(control, state, {"a": 1, "b": 0})
        values, _ = _step(control, state, {"a": 0, "b": 0})
        self.assertEqual(values["root::left_done"], 1)
        self.assertEqual(values["root::right_done"], 0)

    def test_constant_captured_selector_reduces_but_wide_variable_rejects(self):
        design = _design()
        design.inputs.append(UGLIRPort("input", "capture", "i1"))
        design.outputs.append(UGLIRPort("output", "selected", "i1"))
        design.resources = [UGLIRResource("reg", "selector", "u32")]
        design.assigns = [UGLIRAssign("selected", "selector == 0")]
        design.seq_blocks = [UGLIRSeqBlock("clk", "rst", [UGLIRSeqUpdate("selector", "0:u32")],
                                         [UGLIRSeqUpdate("selector", "0:u32", "capture")])]
        control = extract_control(design, ["selected"], [])
        self.assertFalse(control.registers)
        self.assertFalse(control.inputs)
        self.assertEqual(control.nets[control.signal("selected")].evaluate({}), 1)
        design.inputs.append(UGLIRPort("input", "data", "u32"))
        design.seq_blocks[0].updates[0] = UGLIRSeqUpdate("selector", "data", "capture")
        with self.assertRaisesRegex(ValueError, "at most 30 bits"):
            extract_control(design, ["selected"], ["data", "capture"])

    def test_datapath_and_opaque_dependencies_reject_only_when_reachable(self):
        design = _counter()
        design.inputs.append(UGLIRPort("input", "payload", "u8"))
        design.resources += [UGLIRResource("inst", "primitive", "ExternalCell"), UGLIRResource("net", "raw", "u8")]
        design.attachments.append(UGLIRAttach("primitive", "result", "raw"))
        extract_control(design, ["done"], ["enable"])
        design.assigns[0] = UGLIRAssign("done", "payload != 0:u8")
        with self.assertRaisesRegex(ValueError, "undeclared external/datapath"):
            extract_control(design, ["done"], ["enable"])
        design.assigns[0] = UGLIRAssign("done", "raw != 0:u8")
        with self.assertRaisesRegex(ValueError, "opaque primitive"):
            extract_control(design, ["done"], ["enable"])

    def test_noncanonical_expression_cycle_and_clock_reject(self):
        design = _counter()
        design.assigns[1] = UGLIRAssign("next_q", "q * 2:u2")
        with self.assertRaisesRegex(ValueError, "unsupported communication-control expression"):
            extract_control(design, ["done"], ["enable"])
        design.assigns[1] = UGLIRAssign("next_q", "next_q + 1:u2")
        with self.assertRaisesRegex(ValueError, "combinational cycle"):
            extract_control(design, ["done"], ["enable"])
        design = _counter()
        design.inputs.append(UGLIRPort("input", "other_clk", "clock"))
        design.seq_blocks[0].clock = "other_clk"
        with self.assertRaisesRegex(ValueError, "common clk/rst"):
            extract_control(design, ["done"], ["enable"])


if __name__ == "__main__":
    unittest.main()
