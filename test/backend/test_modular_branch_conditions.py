"""Integer branch conditions preserve C zero/nonzero semantics in real RTL."""

from __future__ import annotations

import shutil
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.sched.hierarchy import validate_modular_profile
from uhls.backend.hls.uhir import (
    UHIRConstant, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir,
)
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.frontend import lower_source_to_uir

from test.backend.test_modular_branches import _lower_roundtripped
from test.backend.test_modular_concurrency import _harness, _simulate
from test.backend.test_modular_rtl import _library_and_graph


_SOURCE = """
int32_t integer_condition_case(int32_t x) {
    int32_t result;
    if (x) { result = 31; }
    else { result = -7; }
    int32_t condition = x & 2147483646;
    if (condition) { result = result + 100; }
    else { result = result + 200; }
    return result;
}
"""


def _condition_fixture():
    design = lower_module_to_seq(lower_source_to_uir(
        "int32_t top(int32_t x) { int32_t y; if (x) { y = 31; } else { y = -7; } return y; }"
    ), top="top")
    source = next(node for node in design.get_region("proc_top").nodes
                  if node.attributes.get("role") == "source")
    branch = next(node for node in design.get_region("proc_top").nodes if node.opcode == "branch")
    # Saved µhIR can carry a scalar condition directly, independently of the
    # frontend's comparison that preserves canonical µIR's i1 branch contract.
    branch.operands = (source.attributes["params"][0],)
    return design, source, branch


def _lower_saved_integer_conditions(testcase, encoding):
    library, graph = _library_and_graph()
    seq = lower_module_to_seq(lower_source_to_uir(_SOURCE), top="integer_condition_case")
    for region in seq.regions:
        nodes = {node.id: node for node in region.nodes}
        producers = {mapping.source_id: nodes[mapping.node_id] for mapping in region.mappings}
        for node in region.nodes:
            if node.opcode == "branch":
                comparison = producers[node.operands[0]]
                testcase.assertEqual(comparison.opcode, "ne")
                node.operands = (comparison.operands[0],)
    seq = parse_uhir(format_uhir(seq))
    allocated = lower_seq_to_alloc(seq, executability_graph=graph)
    fsm = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(allocated)), encoding=encoding)
    design = parse_uglir(format_uglir(lower_fsm_to_uglir(parse_uhir(format_uhir(fsm)), component_library=library)))
    return design, library


class ModularBranchConditionProfileTests(unittest.TestCase):
    def test_signed_unsigned_and_boolean_integer_conditions_are_supported(self):
        for type_name in ("i1", "u1", "i8", "u16", "i32", "u64"):
            with self.subTest(type_name=type_name):
                design, source, _ = _condition_fixture()
                source.attributes["param_types"] = (type_name,)
                validate_modular_profile(design)

    def test_typed_integer_and_boolean_literals_are_supported(self):
        for operand in ("0:i32", "2:i32", "-2:i32", "4294967296:u64", "true", "false"):
            with self.subTest(operand=operand):
                design, _, branch = _condition_fixture()
                branch.operands = (operand,)
                validate_modular_profile(design)

    def test_unknown_untyped_and_nonscalar_conditions_are_rejected(self):
        for operand in ("missing", "2", "floating_condition"):
            with self.subTest(operand=operand):
                design, _, branch = _condition_fixture()
                design.constants.append(UHIRConstant("floating_condition", 1, "f32"))
                branch.operands = (operand,)
                with self.assertRaisesRegex(ValueError, "requires a known scalar integer condition"):
                    validate_modular_profile(design)


@unittest.skipUnless(shutil.which("verilator"), "Verilator is required for RTL execution")
class ModularBranchConditionRTLTests(unittest.TestCase):
    def test_integer_truth_uses_every_bit_of_captured_and_computed_conditions(self):
        body = r"""
            b.dut.rst = 1; b.tick(); b.tick();
            b.dut.rst = 0; b.idle(5);
            for (int32_t x : {0, 2, -2, 4, -4, 65536, -65536,
                              INT32_MIN, 1073741824, 1, -1, 0, 2, 0}) {
                const int expected = (x != 0 ? 31 : -7)
                    + ((static_cast<uint32_t>(x) & 2147483646u) != 0 ? 100 : 200);
                b.accept(x);
                b.wait_for([&]() { return b.dut.resp_valid; }, "integer condition response timeout");
                b.check(static_cast<int32_t>(b.dut.result) == expected,
                        "integer branch condition was truncated or used a live input");
                b.retire(expected);
            }
        """
        for encoding in ("binary", "one_hot"):
            for saved_integer_conditions in (False, True):
                with self.subTest(encoding=encoding, saved_integer_conditions=saved_integer_conditions):
                    if saved_integer_conditions:
                        design, library = _lower_saved_integer_conditions(self, encoding)
                    else:
                        design, library = _lower_roundtripped(self, _SOURCE, "integer_condition_case", encoding)
                    _simulate(self, design, library, _harness(design.name, [], body))


if __name__ == "__main__":
    unittest.main()
