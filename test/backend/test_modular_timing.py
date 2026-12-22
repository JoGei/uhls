from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.lib import validate_component_library
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
from uhls.backend.hls.sched.timing_contracts import infer_modular_timing
from uhls.backend.hls.uhir import ExecutabilityGraph, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir


_ROOT = Path(__file__).resolve().parents[2]
_GENERIC = _ROOT / "src/uhls/backend/hls/impl/generic/gen.uhlslib.json"


def _build(source, *, encoding="binary"):
    payload = json.loads(_GENERIC.read_text().replace("${UHLS_ROOT}", str(_ROOT)))
    library = validate_component_library(payload["components"])
    graph = ExecutabilityGraph.from_mapping({name: component["supports"] for name, component in library.items()})
    seq = lower_module_to_seq(lower_source_to_uir(source), top="top")
    sched = lower_alloc_to_sched(lower_seq_to_alloc(seq, executability_graph=graph))
    fsm = lower_bind_to_fsm(lower_sched_to_bind(sched), encoding=encoding)
    return sched, fsm, library


def _facts(design, region="proc_top"):
    return next(node.attributes for node in design.get_region(region).nodes if node.attributes.get("role") == "source")


class ModularTimingTests(unittest.TestCase):
    def test_exact_leaf_includes_controller_edges_and_retirement_remains_dynamic(self):
        for expression, expected in (("x", 3), ("x+1", 4), ("x*3+1", 6)):
            with self.subTest(expression=expression):
                sched, fsm, library = _build(f"int32_t top(int32_t x) {{ return {expression}; }}")
                facts = _facts(sched)
                self.assertEqual(facts["contract_response_kind"], "exact")
                self.assertEqual(facts["contract_response_cycles"], expected)
                self.assertEqual(facts["contract_composed_response_lower"], expected)
                self.assertEqual(facts["contract_composed_response_upper"], expected)
                self.assertEqual(facts["contract_composed_no_stall_ii_lower"], expected + 2)
                self.assertEqual(facts["contract_retirement_kind"], "unknown")
                for artifact in (sched, fsm):
                    roundtrip = parse_uhir(format_uhir(artifact))
                    self.assertEqual(_facts(roundtrip), _facts(artifact))
                lower_fsm_to_uglir(fsm, library)

    def test_recursive_inference_preserves_local_facts_and_checks_sharing(self):
        source = """
        int32_t helper(int32_t x) { return x*3+1; }
        int32_t left(int32_t x) { return helper(x)+x; }
        int32_t right(int32_t x) { return helper(x+2)-x; }
        int32_t top(int32_t x) { return left(x)+right(x); }
        """
        sched, fsm, library = _build(source)
        leaf = _facts(sched, "proc_helper")
        self.assertEqual(leaf["contract_response_cycles"], 6)
        for name in ("proc_top", "proc_left", "proc_right"):
            facts = _facts(sched, name)
            self.assertEqual(facts["contract_response_kind"], "unknown")
            self.assertNotIn("contract_response_cycles", facts)
            self.assertEqual(facts["contract_composed_response_kind"], "bounded")
            self.assertLess(facts["contract_composed_response_lower"], facts["contract_composed_response_upper"])
        contracts = infer_modular_timing(sched, validate=True)
        self.assertEqual(set(contracts), {"proc_top", "proc_left", "proc_right", "proc_helper"})
        for region in sched.regions:
            for node in region.nodes:
                if node.opcode == "call" and node.attributes["child"] == "proc_helper":
                    self.assertEqual(node.attributes["contract_callee_response_cycles"], 6)
                    self.assertEqual(node.attributes["contract_route_callers"], 2)
        lower_fsm_to_uglir(fsm, library)

    def test_pure_branch_reports_path_bounds_and_callers_preserve_them(self):
        sched, fsm, library = _build("""
        int32_t choose(int32_t x) {
            int32_t y=x;
            if (x>0) { y=x*3+1; }
            return y;
        }
        int32_t top(int32_t x) { return choose(x); }
        """)
        facts = _facts(sched, "proc_choose")
        self.assertEqual(facts["contract_response_kind"], "bounded")
        self.assertLess(facts["contract_response_lower"], facts["contract_response_upper"])
        self.assertNotIn("contract_response_cycles", facts)
        call = next(node for node in sched.get_region("proc_top").nodes if node.opcode == "call")
        self.assertEqual(call.attributes["contract_callee_response_kind"], "bounded")
        self.assertEqual(call.attributes["contract_callee_response_lower"], facts["contract_response_lower"])
        self.assertEqual(call.attributes["contract_callee_response_upper"], facts["contract_response_upper"])
        self.assertNotIn("contract_callee_response_cycles", call.attributes)
        lower_fsm_to_uglir(parse_uhir(format_uhir(fsm)), library)

    def test_branch_ownership_phi_selection_and_controller_cannot_be_stale(self):
        _, fsm, library = _build("""
        int32_t top(int32_t x) {
            int32_t y=x;
            if (x>0) { y=x*3; } else { y=x-2; }
            return y;
        }
        """)
        changed = copy.deepcopy(fsm)
        phi = next(node for node in changed.regions[0].nodes if node.opcode == "phi")
        phi.attributes["true_operand"] = phi.attributes["false_operand"]
        with self.assertRaisesRegex(ValueError, "predecessor selection"):
            lower_fsm_to_uglir(changed, library)
        changed = copy.deepcopy(fsm)
        changed.regions[1].parent = changed.regions[2].id
        with self.assertRaisesRegex(ValueError, "wrong parent"):
            lower_fsm_to_uglir(changed, library)
        changed = copy.deepcopy(fsm)
        changed.controllers[0].attributes["branch_selectors"] = ()
        with self.assertRaisesRegex(ValueError, "stale modular controller"):
            lower_fsm_to_uglir(changed, library)

    def test_exclusive_service_tree_has_exact_composed_timing(self):
        sched, fsm, library = _build("""
        int32_t a(int32_t x) { return x+1; }
        int32_t b(int32_t x) { return x*3; }
        int32_t top(int32_t x) { return a(x)+b(x); }
        """)
        facts = _facts(sched)
        self.assertEqual(facts["contract_response_kind"], "unknown")
        self.assertEqual(facts["contract_composed_response_kind"], "exact")
        self.assertEqual(facts["contract_composed_response_lower"], facts["contract_composed_response_upper"])
        lower_fsm_to_uglir(fsm, library)

    def test_saved_artifact_revalidates_primitive_timing_and_storage(self):
        _, fsm, library = _build("int32_t top(int32_t x) { return x*3+1; }")
        for field in ("d", "ii"):
            with self.subTest(field=field):
                changed = copy.deepcopy(library)
                component = next(node.attributes["class"] for node in fsm.regions[0].nodes if node.opcode == "mul")
                changed[component]["supports"]["mul"][field] += 1
                with self.assertRaisesRegex(ValueError, "primitive timing changed.*rerun"):
                    lower_fsm_to_uglir(fsm, changed)
        changed = copy.deepcopy(fsm)
        operation = next(node for node in changed.regions[0].nodes if node.opcode == "mul")
        register_id = operation.attributes["result_register"]
        changed.resources = [resource for resource in changed.resources if resource.id != register_id]
        with self.assertRaisesRegex(ValueError, "reserved storage"):
            lower_fsm_to_uglir(changed, library)

    def test_stale_contract_or_controller_diagnosed(self):
        _, fsm, library = _build("int32_t top(int32_t x) { return x+1; }")
        changed = copy.deepcopy(fsm)
        _facts(changed)["contract_composed_response_upper"] += 1
        with self.assertRaisesRegex(ValueError, "stale modular timing contract"):
            lower_fsm_to_uglir(changed, library)
        changed = copy.deepcopy(fsm)
        changed.controllers[0].transitions.pop()
        with self.assertRaisesRegex(ValueError, "stale modular controller"):
            lower_fsm_to_uglir(changed, library)

    def test_removed_or_unknown_control_marker_cannot_bypass_validation(self):
        _, fsm, library = _build("int32_t top(int32_t x) { return x+1; }")
        for marker in (None, "unsupported"):
            with self.subTest(marker=marker):
                changed = copy.deepcopy(fsm)
                if marker is None:
                    del _facts(changed)["control_model"]
                else:
                    _facts(changed)["control_model"] = marker
                with self.assertRaisesRegex(ValueError, "control model"):
                    lower_fsm_to_uglir(changed, library)

    def test_capacity_change_invalidates_current_composition_profile(self):
        _, fsm, library = _build("int32_t top(int32_t x) { return x+1; }")
        _facts(fsm)["capacity"] = 2
        with self.assertRaisesRegex(ValueError, "capacity-one storage"):
            lower_fsm_to_uglir(fsm, library)

    def test_boolean_library_weights_are_not_integer_timing_contracts(self):
        _, fsm, library = _build("int32_t top(int32_t x) { return x+1; }")
        component = next(node.attributes["class"] for node in fsm.regions[0].nodes if node.opcode == "add")
        for field in ("d", "ii"):
            with self.subTest(field=field):
                changed = copy.deepcopy(library)
                changed[component]["supports"]["add"][field] = True
                with self.assertRaisesRegex(ValueError, "primitive timing changed"):
                    lower_fsm_to_uglir(fsm, changed)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator required")
    def test_reported_composed_bounds_match_rtl_and_blocked_response_visibility(self):
        # Repeated invocations exercise different arbitration cursor states.
        # The outer response is blocked throughout computation and after valid.
        cases = (
            ("int32_t top(int32_t x) { return x*3+1; }", "x*3+1"),
            ("""
             int32_t a(int32_t x) { return x+1; }
             int32_t b(int32_t x) { return x*3; }
             int32_t top(int32_t x) { return a(x)+b(x); }
             """, "x*4+1"),
            ("""
             int32_t helper(int32_t x) { return x*3+1; }
             int32_t left(int32_t x) { return helper(x)+x; }
             int32_t right(int32_t x) { return helper(x+2)-x; }
             int32_t top(int32_t x) { return left(x)+right(x); }
             """, "x*6+8"),
            ("""
             int32_t top(int32_t x) {
                 int32_t y=x;
                 if (x>0) { y=x*3+1; }
                 return y;
             }
             """, "(x>0 ? x*3+1 : x)"),
            ("""
             int32_t helper(int32_t x) { return x*3+1; }
             int32_t top(int32_t x) {
                 int32_t y=x;
                 if (x>0) {
                     if (x>2) { y=helper(x); } else { y=x+1; }
                 } else { y=helper(x+2); }
                 return y+3;
             }
             """, "(x>0 ? (x>2 ? x*3+1 : x+1) : (x+2)*3+1)+3"),
        )
        for source, expected in cases:
            with self.subTest(expected=expected):
                sched, fsm, library = _build(source)
                facts = _facts(sched)
                lower, upper = facts["contract_composed_response_lower"], facts["contract_composed_response_upper"]
                design = lower_fsm_to_uglir(fsm, library)
                assets = _collect_verilog_support_assets(design, library, _GENERIC.parent)
                argument = next(port.name for port in design.inputs if port.type == "i32")
                harness = r'''
                #include "Vtop.h"
                #include "verilated.h"
                #include <cstdint>
                #include <iostream>
                #include <stdexcept>
                int main() {
                  Vtop d;
                  auto check = [](bool ok) { if (!ok) throw std::runtime_error("timing/response mismatch"); };
                  auto tick = [&]() { d.clk=0; d.eval(); d.clk=1; d.eval(); d.clk=0; d.eval(); };
                  d.rst=1; d.req_valid=0; d.resp_ready=0; tick();
                  d.rst=0; d.eval();
                  for (int x=-3; x<=3; ++x) {
                    check(d.req_ready); d.ARG=x; d.req_valid=1; tick();
                    d.req_valid=0; d.ARG=123456; d.eval();
                    int cycles=0;
                    while (!d.resp_valid && cycles<=UPPER) { tick(); ++cycles; }
                    check(cycles>=LOWER && cycles<=UPPER);
                    check(d.resp_valid && static_cast<int32_t>(d.result)==EXPECTED);
                    for (int stall=0; stall<32; ++stall) {
                      check(!d.req_ready && d.resp_valid && static_cast<int32_t>(d.result)==EXPECTED); tick();
                    }
                    d.resp_ready=1; tick(); d.resp_ready=0; d.eval();
                    check(d.req_ready && !d.resp_valid);
                  }
                  // With no consumer stalls, response visibility and II differ
                  // by the retirement and following request-acceptance edges.
                  d.req_valid=1; d.resp_ready=1;
                  int last_accept=-1, accepts=0;
                  for (int edge=0; accepts<6 && edge<6*(UPPER+3); ++edge) {
                    d.ARG=7; d.eval();
                    if (d.req_ready) {
                      if (last_accept>=0) check(edge-last_accept>=LOWER+2 && edge-last_accept<=UPPER+2);
                      last_accept=edge; ++accepts;
                    }
                    tick();
                  }
                  check(accepts==6);
                  std::cout << "timing and blocked visibility passed\n";
                }
                '''.replace("ARG", argument).replace("LOWER", str(lower)).replace("UPPER", str(upper)).replace("EXPECTED", expected)
                with tempfile.TemporaryDirectory(prefix="uhls-timing-") as temporary:
                    build = Path(temporary)
                    rtl, cpp = build / "top.v", build / "main.cpp"
                    rtl.write_text(lower_uglir_to_rtl(design, "verilog"))
                    cpp.write_text(harness)
                    command = ["verilator", "--cc", "--exe", "--build", "--top-module", "top",
                               "--Mdir", str(build / "obj"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                               str(rtl), *map(str, assets.sources), str(cpp),
                               *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines]]
                    result = subprocess.run(command, cwd=build, capture_output=True, text=True, timeout=120)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    result = subprocess.run([str(build / "obj" / "Vtop")], capture_output=True, text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("blocked visibility passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
