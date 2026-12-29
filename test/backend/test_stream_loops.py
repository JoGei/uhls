"""Retained bounded consumers reuse loop controllers and blocking stream events."""

from copy import deepcopy
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.sched.hierarchy import validate_modular_profile
from uhls.backend.hls.sched.registry import create_builtin_scheduler
from uhls.backend.hls.streams import bounded_stream_loop_contracts
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import parse_module
from test.backend.test_modular_rtl import _library_and_graph
from test.regression.stream_loops.cases import cases


def _roundtrip(design):
    text = format_uhir(design)
    parsed = parse_uhir(text)
    if format_uhir(parsed) != text:
        raise AssertionError(f"noncanonical {design.stage} artifact")
    return parsed


def _allocated(name="four"):
    _, graph = _library_and_graph()
    source = parse_module(cases()[name].source)
    seq = _roundtrip(lower_module_to_seq(source, top="consumer_loop"))
    return _roundtrip(lower_seq_to_alloc(seq, executability_graph=graph))


def _fsm(allocated, algorithm="asap", encoding="binary"):
    scheduler = create_builtin_scheduler(algorithm, **({"sgu_latency_max": {"mode": "asap", "slack": 2}} if algorithm == "alap" else {}))
    scheduled = _roundtrip(lower_alloc_to_sched(allocated, scheduler=scheduler))
    bound = _roundtrip(lower_sched_to_bind(scheduled))
    return _roundtrip(lower_bind_to_fsm(bound, encoding=encoding))


def _nodes(design):
    return {node.id: node for region in design.regions for node in region.nodes}


class BoundedStreamLoopTests(unittest.TestCase):
    def test_control_carry_cone_has_defined_reset_without_resetting_payload_storage(self):
        library, _ = _library_and_graph()
        for encoding in ("binary", "one_hot"):
            with self.subTest(encoding=encoding):
                fsm = _fsm(_allocated(), encoding=encoding)
                contract, = bounded_stream_loop_contracts(fsm).values()
                nodes = _nodes(fsm)
                glue = lower_fsm_to_uglir(fsm, library)
                child = next(module for module in glue.modules if module.name == "uhls_fn_consume")
                resets = {update.target: update.value for block in child.seq_blocks
                          for update in block.reset_updates}
                control = {contract.induction_id, contract.increment_id, contract.condition_id}
                payload = {contract.accumulator_id, contract.accumulation_id, contract.pop_id}
                for node_id in control:
                    register = nodes[node_id].attributes["result_register"] + "_q"
                    self.assertIn(register, resets)
                    self.assertIn(resets[register], ("0", "false", "0:u32", "0:i1"))
                for node_id in payload:
                    self.assertNotIn(nodes[node_id].attributes["result_register"] + "_q", resets)
                # The induction phi points back to its increment. Reaching
                # glue above checks cycle-safe traversal of that actual cone.

    def test_nonloop_control_resets_only_predicate_producers(self):
        library, graph = _library_and_graph()
        sources = {
            "branch_cone": """
                uint32_t branch_cone(uint32_t x) {
                    uint32_t payload = x * 7;
                    uint32_t control = x + 1;
                    uint32_t selected = payload;
                    if (control < 5) { selected = payload + 2; }
                    else { selected = payload + 3; }
                    return selected;
                }
            """,
            "no_control": "uint32_t no_control(uint32_t x) { return x * 7 + 1; }",
        }
        for top, source in sources.items():
            with self.subTest(top=top):
                seq = lower_module_to_seq(lower_source_to_uir(source), top=top)
                fsm = _fsm(lower_seq_to_alloc(seq, executability_graph=graph))
                glue = lower_fsm_to_uglir(fsm, library)
                module = next(module for module in glue.modules if module.name == f"uhls_fn_{top}")
                resets = {update.target for block in module.seq_blocks for update in block.reset_updates}
                nodes = list(_nodes(fsm).values())
                stored = {node.attributes["result_register"] + "_q" for node in nodes
                          if "result_register" in node.attributes}
                if top == "no_control":
                    self.assertFalse(stored & resets)
                else:
                    predicate, = (node for node in nodes if node.opcode == "lt")
                    control, = (node for node in nodes if node.opcode == "add" and "1:u32" in node.operands)
                    copy_id, = (mapping.node_id for region in fsm.regions for mapping in region.mappings
                                if mapping.source_id == predicate.operands[0])
                    control_copy = _nodes(fsm)[copy_id]
                    expected = {node.attributes["result_register"] + "_q"
                                for node in (predicate, control, control_copy)}
                    self.assertEqual(stored & resets, expected)

    def test_all_cases_retain_one_child_loop_pop_and_fifo_across_stage_roundtrips(self):
        library, _ = _library_and_graph()
        for name, case in cases().items():
            for algorithm in ("asap", "alap"):
                for encoding in ("binary", "one_hot"):
                    with self.subTest(case=name, algorithm=algorithm, encoding=encoding):
                        fsm = _fsm(_allocated(name), algorithm, encoding)
                        contract, = bounded_stream_loop_contracts(fsm).values()
                        self.assertEqual(contract.bound, case.bound)
                        nodes = list(_nodes(fsm).values())
                        self.assertEqual(sum(node.opcode == "loop" for node in nodes), 1)
                        self.assertEqual(sum(node.opcode == "pop" for node in nodes), 1)
                        self.assertEqual(sum(node.opcode == "call" for node in nodes), 1)
                        self.assertEqual(sum("async_join" in node.attributes for node in nodes), 1)
                        self.assertEqual(sum(node.opcode == "push" for node in nodes), case.push_count)
                        self.assertEqual(len(fsm.controllers), 2)
                        glue = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, library)))
                        rendered = format_uglir(glue)
                        self.assertEqual(format_uglir(parse_uglir(rendered)), rendered)
                        self.assertEqual({module.name for module in glue.modules},
                                         {"uhls_fn_consumer_loop", "uhls_fn_consume"})
                        self.assertEqual(sum(item.value.startswith("local_fifo<") for item in glue.resources), 1)

    def test_zero_bound_pop_is_body_gated_and_iteration_commit_rearms_it(self):
        fsm = _fsm(_allocated("zero"))
        contract, = bounded_stream_loop_contracts(fsm).values()
        controller = next(c for c in fsm.controllers if c.attributes["region"] == contract.procedure_id)
        offers = [emit for emit in controller.emits if emit.attributes.get("stream_node") == contract.pop_id]
        self.assertEqual(len(offers), 1)
        loop_state = f"loop_state_{contract.loop_id}"
        self.assertIn(f"{loop_state} == 3", offers[0].attributes["when"])
        captures = [emit for emit in controller.emits
                    if any(value.endswith("<-" + contract.pop_id) for value in emit.attributes.get("capture", ()))]
        self.assertEqual(len(captures), 1)
        self.assertIn(f"{loop_state} == 3", captures[0].attributes["when"])
        done = f"completed_{contract.pop_id}"
        iteration_reset = [emit for emit in controller.emits if f"{done}<-0" in emit.attributes.get("update", ())]
        self.assertTrue(iteration_reset)
        self.assertIn(f"{loop_state} == 3", iteration_reset[0].attributes["when"])
        self.assertIn(done, iteration_reset[0].attributes["when"])
        # A stale saved controller cannot remove the guard and consume a token
        # before the zero-trip header has decided not to enter its body.
        offers[0].attributes["when"] = "true"
        library, _ = _library_and_graph()
        with self.assertRaisesRegex(ValueError, "stale modular controller"):
            lower_fsm_to_uglir(fsm, library)

    def test_bounds_are_derived_from_actual_induction_not_saved_trip_counts(self):
        allocated = _allocated()
        contract, = bounded_stream_loop_contracts(allocated).values()
        _nodes(allocated)[contract.loop_id].attributes["trip_count"] = 999
        derived, = bounded_stream_loop_contracts(_fsm(allocated)).values()
        self.assertEqual(derived.bound, 4)

    def test_pop_value_dependency_is_restored_when_saved_edges_are_missing(self):
        clean = _allocated()
        changed = deepcopy(clean)
        contract, = bounded_stream_loop_contracts(changed).values()
        body = changed.get_region(contract.body_id)
        body.edges = [edge for edge in body.edges
                      if (edge.source, edge.target) != (contract.pop_id, contract.accumulation_id)]
        self.assertEqual(_fsm(changed).controllers, _fsm(clean).controllers)

    def test_unsupported_or_forged_consumer_shapes_are_rejected(self):
        original = _allocated()
        contract, = bounded_stream_loop_contracts(original).values()
        mutations = {
            "dynamic bound": lambda n: setattr(n[contract.condition_id], "operands", ("index", "total")),
            "bound wraps": lambda n: setattr(n[contract.condition_id], "operands", ("index", "4294967296:u32")),
            "wrong comparison": lambda n: setattr(n[contract.condition_id], "opcode", "le"),
            "wrong step": lambda n: setattr(n[contract.increment_id], "operands", ("index", "2:u32")),
            "wrong accumulation": lambda n: setattr(n[contract.accumulation_id], "opcode", "mul"),
            "wrong carry owner": lambda n: n[contract.accumulator_id].attributes.update(loop_owner="missing"),
            "carry operands disagree": lambda n: setattr(n[contract.induction_id], "operands", ("1:u32", "next_index")),
            "wrong body edge": lambda n: n[contract.loop_id].attributes.update(continue_on_true=False),
            "missing header": lambda n: n[contract.loop_id].attributes.update(header_child="missing"),
            "missing condition": lambda n: n[contract.loop_id].attributes.pop("condition"),
            "aliased children": lambda n: n[contract.loop_id].attributes.update(body_child=contract.header_id),
            "phi in body": lambda n: setattr(n[contract.accumulation_id], "opcode", "phi"),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                changed = deepcopy(original)
                mutate(_nodes(changed))
                with self.assertRaises(ValueError):
                    lower_alloc_to_sched(changed)
        # Direct saved-FSM entry gets the same semantic checks as scheduling.
        saved = _fsm(original)
        _nodes(saved)[contract.increment_id].operands = ("index", "2:u32")
        with self.assertRaisesRegex(ValueError, "unit induction increment"):
            validate_modular_profile(saved)
        library, _ = _library_and_graph()
        with self.assertRaisesRegex(ValueError, "unit induction increment"):
            lower_fsm_to_uglir(saved, library)


if __name__ == "__main__":
    unittest.main()
