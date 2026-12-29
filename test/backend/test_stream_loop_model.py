"""Bounded loop proof contracts preserve generated state and reject shortcuts."""

from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from uhls.backend.hls.streams import bounded_stream_loop_contracts
from uhls.backend.hls.uhir import format_uhir, parse_uhir
from uhls.backend.hls.uglir import (
    UGLIRAssign, UGLIRAttach, UGLIRDesign, UGLIRPort, UGLIRResource, UGLIRSeqBlock, UGLIRSeqUpdate,
)
from uhls.backend.hls.verify import export_hierarchical_stream_model, verify_spin
from uhls.backend.hls.verify.control_slice import PrimitiveControlModel, extract_control
from uhls.backend.hls.verify.hierarchy import _loop_primitives, _promela

from test.backend.test_control_slice import _step
from test.backend.test_local_streams import _compile
from test.regression.stream_loops.cases import cases


SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")


def _counter(*, safe):
    design = UGLIRDesign("wide_counter")
    design.inputs = [UGLIRPort("input", name, kind) for name, kind in
                     (("clk", "clock"), ("rst", "i1"), ("req_valid", "i1"), ("resp_ready", "i1"))]
    design.outputs = [UGLIRPort("output", name, "i1") for name in ("req_ready", "resp_valid")]
    design.resources = [UGLIRResource("reg", "q", "u32")]
    design.assigns = [UGLIRAssign("req_ready", "q == 0:u32"), UGLIRAssign("resp_valid", "q == 4:u32")]
    design.seq_blocks = [UGLIRSeqBlock("clk", "rst", [UGLIRSeqUpdate("q", "0:u32")],
                                     [UGLIRSeqUpdate("q", "q + 1:u32", "q < 4:u32" if safe else None)])]
    signals = {name: name for name in ("req_valid", "req_ready", "resp_valid", "resp_ready")}
    control = extract_control(design, signals, ["rst", "req_valid", "resp_ready"],
                              bounded_registers={(design.name, "q"): 4})
    metadata = {"environment": {"mode": "eager", "external_streams": [], "memory_ports": [],
                                "memory_transactions": 0},
                "procedures": [{"signals": signals, "expected": 1}], "calls": [], "fifos": [],
                "trace": [{"signal": name, "name": name, "type": "i1"} for name in signals],
                "trace_format": "HIER_EDGE %d %d %d %d\n"}
    return control, _promela(control, metadata, signals)


class BoundedLoopModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fsm, cls.hardware, cls.library = _compile(cases()["four"].source.replace(
            "func consumer_loop(", "func top(", 1))

    def test_exact_counts_internal_observations_and_unchanged_source(self):
        before, library = format_uhir(self.fsm), deepcopy(self.library)
        model = export_hierarchical_stream_model(self.fsm, component_library=self.library)
        again = export_hierarchical_stream_model(parse_uhir(before), component_library=self.library)
        self.assertEqual(model, again)
        self.assertEqual(format_uhir(self.fsm), before)
        self.assertEqual(self.library, library)
        self.assertEqual(model.metadata["profile"], "local_fifo_bounded_loop_v1")
        self.assertEqual([loop["bound"] for loop in model.metadata["loops"]], [4])
        self.assertEqual([(fifo["writes"], fifo["reads"]) for fifo in model.metadata["fifos"]], [(4, 4)])
        self.assertTrue(all(unit["expected"] == 1 for unit in model.metadata["procedures"] + model.metadata["calls"]))
        self.assertEqual({cell["operation"] for cell in model.metadata["trusted_control_primitives"]}, {"add", "lt"})
        observations = [item for item in model.metadata["trace"] if "local_signal" in item]
        self.assertTrue(any("loop_state_" in item["local_signal"] for item in observations))
        self.assertTrue(any(item["type"] == "u32" for item in observations))
        self.assertTrue(all(item["instance"] == "u_proc_consume" for item in observations))
        loop = next(iter(bounded_stream_loop_contracts(self.fsm).values()))
        nodes = {node.id: node for region in self.fsm.regions for node in region.nodes}

        def storage_path(node_id):
            register = nodes[node_id].attributes["result_register"]
            return f"root::u_{loop.procedure_id}::{register}_q"

        for field in ("model_registers", "control_ranges"):
            with self.subTest(field=field):
                for node_id in (loop.induction_id, loop.increment_id):
                    self.assertIn(storage_path(node_id), model.metadata[field])
                for node_id in (loop.accumulator_id, loop.accumulation_id, loop.pop_id):
                    self.assertNotIn(storage_path(node_id), model.metadata[field])

    def test_primitive_contracts_reject_shared_resource_and_noncombinational_cell(self):
        loops = bounded_stream_loop_contracts(self.fsm)
        loop = next(iter(loops.values()))
        changed = deepcopy(self.fsm)
        nodes = {node.id: node for region in changed.regions for node in region.nodes}
        nodes[loop.accumulation_id].attributes["bind"] = nodes[loop.increment_id].attributes["bind"]
        with self.assertRaisesRegex(ValueError, "dedicated"):
            _loop_primitives(changed, self.hardware, self.library, loops)
        library = deepcopy(self.library)
        library["GEN_ALU"]["kind"] = "pipelined"
        with self.assertRaisesRegex(ValueError, "fixed combinational"):
            _loop_primitives(self.fsm, self.hardware, library, loops)

    def test_saved_bound_annotation_cannot_override_actual_induction(self):
        changed = deepcopy(self.fsm)
        loop = next(iter(bounded_stream_loop_contracts(changed).values()))
        node = next(n for region in changed.regions for n in region.nodes if n.id == loop.increment_id)
        node.operands = (node.operands[0], "2:u32")
        next(n for region in changed.regions for n in region.nodes if n.id == loop.loop_id).attributes["static_trip_count"] = 4
        with self.assertRaisesRegex(ValueError, "step|increment"):
            export_hierarchical_stream_model(changed, component_library=self.library)

    def test_wide_state_is_preserved_and_invalid_next_value_is_not_truncated(self):
        control, _ = _counter(safe=False)
        register = control.signal("q")
        self.assertEqual(control.registers[register].width, 32)
        self.assertEqual(control.ranges[register], (0, 4))
        _, following = _step(control, {register: 4}, {"req_valid": 0, "resp_ready": 1})
        self.assertEqual(following[register], 5)

    @unittest.skipUnless(SPIN and CC, "SPIN and C compiler are required")
    def test_range_is_a_checked_property_not_an_assumption(self):
        with tempfile.TemporaryDirectory(prefix="uhls-loop-range-") as temporary:
            for safe, expected in ((True, "proved"), (False, "counterexample")):
                _, model = _counter(safe=safe)
                result = verify_spin(model.promela, output_dir=Path(temporary), spin=SPIN, cc=CC)
                with self.subTest(safe=safe):
                    self.assertEqual(result.status, expected, result.reason)
                    if not safe:
                        self.assertTrue(list(result.directory.glob("*.trail")))

    def test_primitive_selector_must_prove_the_exact_constant_opcode(self):
        design = UGLIRDesign("selector", inputs=[UGLIRPort("input", "sel", "u1")],
                             outputs=[UGLIRPort("output", "result", "u2")])
        design.resources = [UGLIRResource("inst", "cell", "Adder"), UGLIRResource("net", "a", "u2"),
                            UGLIRResource("net", "b", "u2"), UGLIRResource("net", "raw", "u2")]
        design.assigns = [UGLIRAssign("a", "1:u2"), UGLIRAssign("b", "1:u2"), UGLIRAssign("result", "raw")]
        design.attachments = [UGLIRAttach("cell", port, signal) for port, signal in
                              (("left", "a"), ("right", "b"), ("op", "sel"), ("out", "raw"))]
        models = {("selector", "cell"): PrimitiveControlModel("add", ("left", "right"), "out", "op", 0)}
        with self.assertRaisesRegex(ValueError, "constant opcode"):
            extract_control(design, ["result"], ["sel"], primitive_models=models)


if __name__ == "__main__":
    unittest.main()
