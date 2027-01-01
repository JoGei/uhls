"""Proof budgets and dependency slices for two concurrent retained loops."""

from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from uhls.backend.hls.streams import bounded_stream_loop_contracts
from uhls.backend.hls.uhir import format_uhir, parse_uhir
from uhls.backend.hls.verify import export_hierarchical_stream_model, verify_spin
from uhls.backend.hls.verify.hierarchy import _loop_primitives, _promela

from test.backend.test_local_streams import _compile
from test.regression.stream_memory_loops.cases import cases


SPIN = os.environ.get("UHLS_SPIN") or shutil.which("spin")
CC = os.environ.get("UHLS_CC") or shutil.which("cc")


class MemoryStreamLoopModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiled = {
            name: _compile(case.source.replace("func memory_loop(", "func top(", 1))
            for name, case in cases().items()
        }

    def test_each_loop_contributes_its_own_dynamic_transfer_budget(self):
        for name, case in cases().items():
            with self.subTest(case=name):
                fsm, _, library = self.compiled[name]
                model = export_hierarchical_stream_model(fsm, component_library=library)
                loops = {loop["kind"]: loop for loop in model.metadata["loops"]}
                self.assertEqual(set(loops), {"producer", "consumer"})
                self.assertEqual(loops["producer"]["bound"], case.producer_bound)
                self.assertEqual(loops["consumer"]["bound"], case.bound)
                self.assertEqual(model.metadata["environment"]["memory_transactions"], case.producer_bound)
                self.assertEqual([(fifo["writes"], fifo["reads"]) for fifo in model.metadata["fifos"]],
                                 [(case.producer_bound, case.bound)])
                self.assertTrue(all(unit["expected"] == 1 for unit in
                                    model.metadata["procedures"] + model.metadata["calls"]))
                # Top retirement and the memory request/response service each
                # have their own fairness sample. No internal loop/FIFO service
                # is assumed fair merely to force progress.
                self.assertEqual(len(model.metadata["environment"]["fairness_samples"]), 3)

    def test_actual_induction_and_memory_progress_are_retained_without_payloads(self):
        fsm, _, library = self.compiled["four"]
        model = export_hierarchical_stream_model(fsm, component_library=library)
        loops = bounded_stream_loop_contracts(fsm)
        nodes = {node.id: node for region in fsm.regions for node in region.nodes}
        retained = model.metadata["model_registers"]
        ranges = model.metadata["control_ranges"]
        traced = {item["signal"] for item in model.metadata["trace"]}

        for loop in loops.values():
            prefix = f"root::u_{loop.procedure_id}::"
            for node_id in (loop.induction_id, loop.increment_id):
                path = prefix + nodes[node_id].attributes["result_register"] + "_q"
                self.assertIn(path, retained)
                self.assertEqual(ranges[path], [0, loop.bound])
                self.assertIn(path, traced)
            payloads = (loop.accumulator_id, loop.accumulation_id, loop.pop_id, loop.load_id)
            for node_id in payloads:
                if node_id is None:
                    continue
                path = prefix + nodes[node_id].attributes["result_register"] + "_q"
                self.assertNotIn(path, retained)
                self.assertNotIn(path, ranges)
            if loop.kind == "producer":
                self.assertIn(prefix + f"issued_{loop.load_id}_q", retained)
                self.assertIn(prefix + f"completed_{loop.load_id}_q", retained)
                self.assertIn(prefix + f"completed_{loop.push_id}_q", retained)
        self.assertEqual(len(model.metadata["trusted_control_primitives"]), 4)
        self.assertEqual({cell["procedure"] for cell in model.metadata["trusted_control_primitives"]},
                         {"proc_top", "proc_consume"})

    def test_saved_roundtrip_and_environment_do_not_mutate_source_or_library(self):
        fsm, _, library = self.compiled["four"]
        source, before_library = format_uhir(fsm), deepcopy(library)
        fair = export_hierarchical_stream_model(fsm, component_library=library)
        self.assertEqual(fair, export_hierarchical_stream_model(parse_uhir(source), component_library=library))
        eager = export_hierarchical_stream_model(fsm, component_library=library, environment="eager")
        self.assertEqual(eager.metadata["environment"]["fairness_samples"], [])
        self.assertEqual(fair.metadata["environment"]["memory_transactions"],
                         eager.metadata["environment"]["memory_transactions"])
        self.assertEqual(format_uhir(fsm), source)
        self.assertEqual(library, before_library)

    def test_memory_payload_cannot_replace_the_validated_induction_predicate(self):
        original, _, library = self.compiled["four"]
        fsm = deepcopy(original)
        loop = next(loop for loop in bounded_stream_loop_contracts(fsm).values() if loop.kind == "producer")
        nodes = {node.id: node for region in fsm.regions for node in region.nodes}
        nodes[loop.condition_id].operands = (loop.load_id, nodes[loop.condition_id].operands[1])
        with self.assertRaisesRegex(ValueError, "induction|header"):
            export_hierarchical_stream_model(fsm, component_library=library)

    def test_two_loop_control_cells_cannot_be_implicitly_shared(self):
        original, hardware, library = self.compiled["four"]
        fsm = deepcopy(original)
        loops = bounded_stream_loop_contracts(fsm)
        roles = {loop.kind: loop for loop in loops.values()}
        nodes = {node.id: node for region in fsm.regions for node in region.nodes}
        nodes[roles["producer"].increment_id].attributes["bind"] = (
            nodes[roles["consumer"].increment_id].attributes["bind"])
        with self.assertRaisesRegex(ValueError, "dedicated"):
            _loop_primitives(fsm, hardware, library, loops)

    @unittest.skipUnless(SPIN and CC, "SPIN and C compiler are required")
    def test_memory_budget_detects_excess_requests_instead_of_suppressing_service(self):
        fsm, _, library = self.compiled["four"]

        def incorrect_budget(control, metadata, top):
            # Keep the actual four-iteration controller, FIFO and call budgets.
            # A deliberately understated monitor must expose the fourth memory
            # transaction, never prevent the environment from accepting it.
            self.assertEqual(metadata["environment"]["memory_transactions"], 4)
            metadata["environment"]["memory_transactions"] = 3
            return _promela(control, metadata, top)

        with patch("uhls.backend.hls.verify.hierarchy._promela", side_effect=incorrect_budget):
            model = export_hierarchical_stream_model(fsm, component_library=library, environment="eager")
        with tempfile.TemporaryDirectory(prefix="uhls-memory-loop-budget-") as temporary:
            result = verify_spin(model.promela, output_dir=Path(temporary), spin=SPIN, cc=CC)
            self.assertEqual(result.status, "counterexample", result.reason)
            replay = (result.directory / "replay.stdout").read_text()
            self.assertIn("assertion violated", replay)
            self.assertIn("m0_requests", replay)


if __name__ == "__main__":
    unittest.main()
