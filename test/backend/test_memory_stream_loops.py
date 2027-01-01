"""Retained producer iterations load once and hold data until FIFO acceptance."""

from copy import deepcopy
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_fsm_to_uglir
from uhls.backend.hls.sched.hierarchy import modular_predecessors
from uhls.backend.hls.streams import bounded_stream_loop_contracts
from uhls.backend.hls.uhir import lower_module_to_seq, lower_seq_to_alloc
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.middleend.uir import parse_module, verify_module

from test.backend.test_modular_rtl import _library_and_graph
from test.backend.test_stream_loops import _fsm, _nodes, _roundtrip
from test.regression.stream_memory_loops.cases import cases


def _allocated(name="four"):
    _, graph = _library_and_graph()
    module = verify_module(parse_module(cases()[name].source), require_ssa=True)
    return _roundtrip(lower_seq_to_alloc(_roundtrip(lower_module_to_seq(module, top="memory_loop")),
                                        executability_graph=graph))


class MemoryStreamLoopTests(unittest.TestCase):
    def test_all_variants_retain_two_loops_one_memory_event_and_one_fifo(self):
        library, _ = _library_and_graph()
        for name, case in cases().items():
            for algorithm in ("asap", "alap"):
                for encoding in ("binary", "one_hot"):
                    with self.subTest(case=name, algorithm=algorithm, encoding=encoding):
                        fsm = _fsm(_allocated(name), algorithm, encoding)
                        contracts = {item.kind: item for item in bounded_stream_loop_contracts(fsm).values()}
                        self.assertEqual({kind: item.bound for kind, item in contracts.items()},
                                         {"producer": case.producer_bound, "consumer": case.bound})
                        nodes = list(_nodes(fsm).values())
                        for opcode, count in (("loop", 2), ("load", 1), ("push", 1), ("pop", 1), ("call", 1)):
                            self.assertEqual(sum(node.opcode == opcode for node in nodes), count)
                        self.assertEqual(len(fsm.controllers), 2)
                        hardware = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, library)))
                        self.assertEqual(parse_uglir(format_uglir(hardware)), hardware)
                        self.assertEqual(len(hardware.modules), 2)
                        self.assertEqual(sum(item.value.startswith("local_fifo<") for item in hardware.resources), 1)
                        self.assertEqual(sum(item.value.startswith("handshaked_memory<") for item in hardware.resources), 1)

    def test_fork_does_not_make_producer_wait_for_child_response(self):
        design = _allocated()
        producer = next(item for item in bounded_stream_loop_contracts(design).values() if item.kind == "producer")
        region = design.get_region(producer.procedure_id)
        fork = next(node for node in region.nodes if node.attributes.get("async_fork"))
        join = next(node for node in region.nodes if "async_join" in node.attributes)
        predecessors = modular_predecessors(region)
        self.assertNotIn(fork.id, predecessors[producer.loop_id])
        self.assertIn(fork.id, predecessors[join.id])
        self.assertIn(producer.loop_id, predecessors[join.id])
        early = _allocated("early_join")
        parent = early.get_region(producer.procedure_id)
        loop = next(node for node in parent.nodes if node.opcode == "loop")
        join = next(node for node in parent.nodes if "async_join" in node.attributes)
        self.assertIn(join.id, modular_predecessors(parent)[loop.id])

    def test_load_is_held_until_push_and_iteration_commit_requires_both_events(self):
        library, _ = _library_and_graph()
        for name in ("zero", "four"):
            with self.subTest(case=name):
                fsm = _fsm(_allocated(name))
                producer = next(item for item in bounded_stream_loop_contracts(fsm).values() if item.kind == "producer")
                controller = next(c for c in fsm.controllers if c.attributes["region"] == producer.procedure_id)
                load, push = producer.load_id, producer.push_id
                request = next(emit for emit in controller.emits if emit.attributes.get(load + "_mem_req_valid") is True)
                offer = next(emit for emit in controller.emits if emit.attributes.get("stream_node") == push)
                self.assertIn(f"loop_state_{producer.loop_id} == 3", request.attributes["when"])
                self.assertIn("!issued_" + load, request.attributes["when"])
                self.assertIn("completed_" + load, offer.attributes["when"])
                iteration = next(emit for emit in controller.emits if "issued_" + load + "<-0" in emit.attributes.get("update", ()))
                self.assertIn("completed_" + load, iteration.attributes["when"])
                self.assertIn("completed_" + push, iteration.attributes["when"])
                hardware = lower_fsm_to_uglir(fsm, library)
                parent = next(module for module in hardware.modules if module.name == "uhls_fn_memory_loop")
                held = _nodes(fsm)[load].attributes["result_register"] + "_q"
                writes = [update for block in parent.seq_blocks for update in block.updates if update.target == held]
                self.assertEqual(len(writes), 1)
                self.assertIn(load + "_mem_resp_valid", writes[0].enable)
                self.assertIn(load + "_mem_resp_ready", writes[0].enable)
                data = next(assign.expr for assign in parent.assigns if assign.target == "stream_local_q_writer_data")
                self.assertIn(held, data)

    def test_deleted_effect_edges_rebuild_identical_iteration_and_join_control(self):
        original = _allocated()
        changed = deepcopy(original)
        producer = next(item for item in bounded_stream_loop_contracts(changed).values() if item.kind == "producer")
        parent = changed.get_region(producer.procedure_id)
        join = next(node for node in parent.nodes if "async_join" in node.attributes)
        parent.edges = [edge for edge in parent.edges if edge.target != join.id]
        body = changed.get_region(producer.body_id)
        body.edges = [edge for edge in body.edges if (edge.source, edge.target) != (producer.load_id, producer.push_id)]
        self.assertEqual(_fsm(changed).controllers, _fsm(original).controllers)

    def test_saved_noncanonical_memory_producer_contracts_are_rejected(self):
        original = _allocated()
        producer = next(item for item in bounded_stream_loop_contracts(original).values() if item.kind == "producer")
        mutations = {
            "noninduction address": lambda n: setattr(n[producer.load_id], "operands", ("memory", "0:u32")),
            "wrong pushed value": lambda n: setattr(n[producer.push_id], "operands", ("q.writer", "8:u32")),
            "out of extent": lambda n: setattr(n[producer.condition_id], "operands", ("index", "5:u32")),
            "nonunit step": lambda n: setattr(n[producer.increment_id], "operands", ("index", "2:u32")),
            "store in body": lambda n: setattr(n[producer.load_id], "opcode", "store"),
        }
        for label, mutate in mutations.items():
            with self.subTest(mutation=label):
                changed = deepcopy(original)
                mutate(_nodes(changed))
                with self.assertRaises(ValueError):
                    lower_alloc_to_sched(changed)
        stale = _fsm(original)
        controller = next(c for c in stale.controllers if c.attributes["region"] == producer.procedure_id)
        offer = next(e for e in controller.emits if e.attributes.get("stream_node") == producer.push_id)
        offer.attributes["when"] = "true"
        library, _ = _library_and_graph()
        with self.assertRaisesRegex(ValueError, "stale modular controller"):
            lower_fsm_to_uglir(stale, library)


if __name__ == "__main__":
    unittest.main()
