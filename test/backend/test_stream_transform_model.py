"""Proof extraction preserves joint three-port order and imported leaf identity."""

from copy import deepcopy
import hashlib
from pathlib import Path
import re
import tempfile
import unittest

from uhls.backend.hls.streams import bounded_stream_loop_contracts
from uhls.backend.hls.uhir import format_uhir, parse_uhir
from uhls.backend.hls.verify import export_hierarchical_stream_model, validate_stream_package
from test.regression.stream_join.cases import cases
from test.regression.stream_join.run import prepare_pair, validate_metadata


class StreamTransformModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="uhls-transform-model-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.pairs = {name: prepare_pair(case, cls.root / name, package_polarity="active_lo")
                     for name, case in cases().items()}

    def test_all_cases_keep_per_endpoint_budgets_and_actual_joint_order(self):
        for name, case in cases().items():
            for implementation in ("source", "imported"):
                with self.subTest(case=name, implementation=implementation):
                    fsm, _, library = getattr(self.pairs[name], implementation)
                    model = export_hierarchical_stream_model(fsm, component_library=library)
                    validate_metadata(case, model.metadata)
                    loop, = model.metadata["loops"]
                    self.assertEqual([(operation, endpoint) for _, operation, endpoint in loop["stream_events"]],
                                     [("pop", "A"), ("pop", "B"), ("push", "C")])
                    self.assertIsNone(loop["accumulator_id"])
                    self.assertIsNotNone(loop["predicate_id"])
                    self.assertEqual(len(model.metadata["trusted_control_primitives"]), 2)
                    # Only top retirement and request/response service for each
                    # memory object are fair. Internal FIFO/call progress is not.
                    self.assertEqual(len(model.metadata["environment"]["fairness_samples"]), 7)
                    self.assertEqual(model.metadata["environment"]["external_streams"], [])
                    if implementation == "imported":
                        identity = model.metadata["imported_stream_models"]["proc_joiner"]
                        self.assertEqual(identity["profile"], "bounded_transform_v1")
                        self.assertEqual(identity["reset"]["active"], "lo")
                        self.assertTrue(identity["assets"])
                        self.assertTrue(identity["linked_assets"])
                    self.pairs[name].check_package_unchanged()

    def test_partial_iteration_progress_is_retained_and_payloads_are_excluded(self):
        fsm, _, library = self.pairs["four"].source
        model = export_hierarchical_stream_model(fsm, component_library=library)
        loop, = bounded_stream_loop_contracts(fsm).values()
        nodes = {node.id: node for region in fsm.regions for node in region.nodes}
        prefix = "root::u_" + loop.procedure_id + "::"
        retained = model.metadata["model_registers"]
        traced = {item["signal"] for item in model.metadata["trace"]}
        for node_id, operation, _ in loop.stream_events:
            completion = prefix + "completed_" + node_id + "_q"
            self.assertIn(completion, retained)
            self.assertIn(completion, traced)
            if operation == "pop":
                payload = prefix + nodes[node_id].attributes["result_register"] + "_q"
                self.assertNotIn(payload, retained)
        control_nodes = {loop.induction_id, loop.increment_id, loop.condition_id, loop.predicate_id}
        body = next(region for region in fsm.regions if region.id == loop.body_id)
        payloads = [node for node in body.nodes if node.id not in control_nodes and "result_register" in node.attributes]
        self.assertGreaterEqual(len(payloads), 3)  # two held inputs plus computed output
        for node in payloads:
            self.assertNotIn(prefix + node.attributes["result_register"] + "_q", retained)
        compare = prefix + nodes[loop.condition_id].attributes["result_register"] + "_q"
        self.assertEqual(model.metadata["control_ranges"][compare], [0, 1])

    def test_payload_arithmetic_does_not_change_the_communication_transition_model(self):
        models = []
        for name in ("four", "subtract"):
            fsm, _, library = self.pairs[name].source
            models.append(export_hierarchical_stream_model(fsm, component_library=library, environment="eager"))
        self.assertEqual(models[0].promela, models[1].promela)
        self.assertNotEqual(models[0].metadata["fsm_sha256"], models[1].metadata["fsm_sha256"])

    def test_hidden_scratch_is_written_before_reads_and_never_escapes_an_edge(self):
        # Prove the generated storage-lifetime precondition, rather than merely
        # checking that some names were prefixed with 'hidden'. A stale scratch
        # read or an architectural/monitor state hidden by mistake must fail.
        for implementation in ("source", "imported"):
            with self.subTest(implementation=implementation):
                fsm, _, library = getattr(self.pairs["four"], implementation)
                model = export_hierarchical_stream_model(fsm, component_library=library)
                scratch = set(re.findall(r"^hidden int (\w+) = \d+;$", model.promela, re.M))
                self.assertTrue(scratch)
                self.assertTrue(all(re.fullmatch(r"n\d+|r\d+_next", name) for name in scratch))
                self.assertTrue(set(model.metadata["model_registers"].values()).isdisjoint(scratch))
                prefix, remainder = model.promela.split("        d_step {\n")
                body, suffix = remainder.split("        }\n", 1)
                outside = re.sub(r"^hidden int \w+ = \d+;\n", "", prefix, flags=re.M) + suffix
                self.assertTrue(set(re.findall(r"\b\w+\b", outside)).isdisjoint(scratch))
                written = set()
                for line in body.splitlines():
                    statement = re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', '""', line).strip()
                    assignment = re.fullmatch(r"(\w+) = (.*);", statement)
                    reads = set(re.findall(r"\b\w+\b", assignment[2] if assignment else statement)) & scratch
                    self.assertLessEqual(reads, written, statement)
                    if assignment and assignment[1] in scratch:
                        self.assertNotIn(assignment[1], written, statement)
                        written.add(assignment[1])
                self.assertEqual(written, scratch)

    def test_payload_dependent_loop_predicate_is_rejected(self):
        original, _, library = self.pairs["four"].source
        fsm = deepcopy(original)
        loop, = bounded_stream_loop_contracts(fsm).values()
        nodes = {node.id: node for region in fsm.regions for node in region.nodes}
        pop_a = loop.stream_events[0][0]
        nodes[loop.condition_id].operands = (pop_a, nodes[loop.condition_id].operands[1])
        with self.assertRaises(ValueError):
            export_hierarchical_stream_model(fsm, component_library=library)

    def test_imported_event_evidence_cannot_change_endpoint_order_or_role(self):
        _, _, library = self.pairs["four"].imported
        original = library["callable_joiner"]
        for change in ("event order", "endpoint direction", "bound", "actual operand"):
            with self.subTest(change=change):
                component = deepcopy(original)
                stream = component["callable"]["stream"]
                if change == "event order":
                    stream["events"][0], stream["events"][1] = stream["events"][1], stream["events"][0]
                elif change == "endpoint direction":
                    stream["parameters"][2]["direction"] = "in"
                elif change == "bound":
                    stream["bound"] += 1
                else:
                    fsm = parse_uhir(stream["evidence"]["fsm"])
                    loop, = bounded_stream_loop_contracts(fsm).values()
                    node = next(node for region in fsm.regions for node in region.nodes if node.id == loop.stream_events[0][0])
                    node.operands = ("B",)
                    stream["evidence"]["fsm"] = format_uhir(fsm)
                with self.assertRaises(ValueError):
                    validate_stream_package("callable_joiner", component)
        self.pairs["four"].check_package_unchanged()

    def test_saved_opaque_identity_and_imported_physical_register_names_are_preserved(self):
        pair = self.pairs["one"]
        fsm, _, library = pair.imported
        saved, original_library = format_uhir(fsm), deepcopy(library)
        model = export_hierarchical_stream_model(parse_uhir(saved), component_library=library)
        self.assertEqual(model.metadata["fsm_sha256"], hashlib.sha256(saved.encode()).hexdigest())
        self.assertNotEqual(model.metadata["proof_uglir_sha256"], model.metadata["uglir_sha256"])
        observed = [item for item in model.metadata["trace"] if item.get("imported")]
        self.assertTrue(observed)
        self.assertTrue(all(item["instance"] == "u_proc_joiner" and "packaged_" not in item["signal"] for item in observed))
        self.assertEqual(format_uhir(fsm), saved)
        self.assertEqual(library, original_library)
        pair.check_package_unchanged()


if __name__ == "__main__":
    unittest.main()
