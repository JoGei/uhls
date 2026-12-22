from __future__ import annotations

import copy
import unittest
from textwrap import dedent

from uhls.backend.hls import lower_bind_to_fsm, lower_fsm_to_uglir
from uhls.backend.hls.alloc import ExecutabilityGraph, dummy_executability_graph
from uhls.backend.hls.bind import LeftEdgeBinder
from uhls.backend.hls.sched import ALAPScheduler, CallableSGUScheduler, SGUScheduleResult
from uhls.backend.hls.sched.hierarchy import modular_predecessors
from uhls.backend.hls.uhir import (
    TimingExpr,
    format_uhir,
    lower_alloc_to_sched,
    lower_module_to_seq,
    lower_sched_to_bind,
    lower_seq_to_alloc,
    parse_uhir,
)
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import BinaryOp, Block, CallOp, COMPACT_OPCODE_LABELS, Function, Module, Parameter, PrintOp, ReturnOp, parse_module, verify_module


def _function(name, instructions=(), result="x", *, type_name="i32", params=None):
    return Function(
        name=name,
        params=[Parameter("x", type_name)] if params is None else params,
        return_type=type_name,
        blocks=[Block("entry", list(instructions), ReturnOp(result))],
    )


def _allocate(functions, *, top="top", graph=None):
    seq = lower_module_to_seq(Module(name="modular", functions=functions), top=top)
    return lower_seq_to_alloc(seq, executability_graph=graph or dummy_executability_graph())


def _source(region):
    return next(node for node in region.nodes if node.attributes.get("role") == "source")


class ModularSchedulingTests(unittest.TestCase):
    def test_seq_removes_call_barriers_only_after_transitive_purity_proof(self):
        leaf = _function("leaf", [PrintOp("%d", ["x"])])
        wrapper = _function("wrapper", [CallOp("leaf", ["x"], "y", "i32")], "y")
        pure = _function("pure")
        top = _function("top", [CallOp("wrapper", ["x"], "a", "i32"),
                                CallOp("pure", ["x"], "b", "i32")], "b")
        seq = lower_module_to_seq(Module(functions=[top, wrapper, leaf, pure]), top="top")
        region = seq.get_region("proc_top")
        first, second = [node for node in region.nodes if node.opcode == "call"]
        self.assertNotEqual(first.attributes.get("effects"), "pure")
        self.assertEqual(second.attributes.get("effects"), "pure")
        self.assertTrue(any(edge.kind == "control" and edge.source == first.id and edge.target == second.id
                            for edge in region.edges))
        allocated = lower_seq_to_alloc(seq, executability_graph=dummy_executability_graph())
        with self.assertRaisesRegex(ValueError, "does not yet support retained 'print'"):
            lower_alloc_to_sched(allocated)

    def test_source_metadata_includes_empty_signature_and_entry(self):
        unit = _function("top", result=0, params=[])
        seq = lower_module_to_seq(Module(functions=[unit]))
        source = _source(seq.regions[0])
        self.assertEqual(source.attributes["symbol"], "top")
        self.assertEqual(source.attributes["return_type"], "i32")
        self.assertIs(source.attributes["entry"], True)
        self.assertEqual(source.attributes["interface"], "req_resp")
        self.assertEqual(source.attributes["params"], ())
        self.assertEqual(source.attributes["param_types"], ())
        bound = lower_sched_to_bind(lower_alloc_to_sched(_allocate([unit])))
        self.assertEqual(bound.schedule.kind, "modular")
        self.assertEqual(bound.resources, [])
        self.assertEqual(format_uhir(parse_uhir(format_uhir(bound))), format_uhir(bound))

    def test_repeated_calls_keep_one_definition_and_separate_event_storage(self):
        helper = _function("helper", [BinaryOp("add", "y", "i32", "x", 1)], "y")
        top = _function("top", [
            BinaryOp("mul", "saved", "i32", "x", 2),
            CallOp("helper", ["x"], "a", "i32"),
            CallOp("helper", ["x"], "b", "i32"),
            BinaryOp("add", "y", "i32", "saved", "b"),
        ], "y")
        allocated = _allocate([top, helper])
        scheduled = lower_alloc_to_sched(allocated)
        bound = lower_sched_to_bind(scheduled)
        self.assertEqual([region.id for region in bound.regions], ["proc_top", "proc_helper"])
        caller = bound.get_region("proc_top")
        calls = [node for node in caller.nodes if node.opcode == "call"]
        self.assertEqual([node.attributes["phase"] for node in calls], [1, 2])
        self.assertEqual({node.attributes["child"] for node in calls}, {"proc_helper"})
        self.assertFalse(any(edge.kind == "control" and edge.source == calls[0].id and edge.target == calls[1].id for edge in caller.edges))
        self.assertNotIn(calls[0].id, modular_predecessors(caller)[calls[1].id])
        for node in calls:
            self.assertEqual(node.attributes["timing"], "handshake")
            self.assertEqual(node.attributes["handshake"], "req_resp")
            self.assertIsInstance(node.attributes["delay"], TimingExpr)
            self.assertIsInstance(node.attributes["ii"], TimingExpr)
            self.assertNotIn("capture_step", node.attributes)
            self.assertNotIn("bind", node.attributes)
        self.assertIsInstance(caller.latency, TimingExpr)
        self.assertIsNone(caller.steps)
        registers = [node.attributes["result_register"] for region in bound.regions for node in region.nodes if node.result_type is not None]
        self.assertEqual(len(registers), len(set(registers)))
        self.assertFalse(any(region.value_bindings for region in bound.regions))
        callee_add = next(node for node in bound.get_region("proc_helper").nodes if node.opcode == "add")
        self.assertEqual(callee_add.attributes["start"], 0)
        self.assertEqual(callee_add.attributes["capture_step"], 0)
        self.assertEqual(format_uhir(parse_uhir(format_uhir(bound))), format_uhir(bound))

    def test_diamond_keeps_shared_helper_and_resources_in_procedure_scopes(self):
        helper = _function("helper", [BinaryOp("add", "y", "i32", "x", 1)], "y")
        left = _function("left", [CallOp("helper", ["x"], "y", "i32")], "y")
        right = _function("right", [CallOp("helper", ["x"], "y", "i32")], "y")
        top = _function("top", [CallOp("left", ["x"], "a", "i32"), CallOp("right", ["a"], "y", "i32")], "y")
        bound = lower_sched_to_bind(lower_alloc_to_sched(_allocate([top, left, right, helper])))
        self.assertEqual(len(bound.regions), 4)
        self.assertEqual(len([region for region in bound.regions if region.id == "proc_helper"]), 1)
        self.assertEqual(len([resource for resource in bound.resources if resource.kind == "fu"]), 1)
        for region in bound.regions:
            for node in region.nodes:
                for key in ("bind", "result_register"):
                    if key in node.attributes:
                        self.assertIn(region.id, node.attributes[key])

    def test_multicycle_capture_precedes_consumer_and_phase_does_not_shift_callee(self):
        graph = dummy_executability_graph()
        graph = ExecutabilityGraph(graph.functional_units, graph.operations, tuple(
            (fu, op, ii, 3 if op == "mul" else delay) for fu, op, ii, delay in graph.edges
        ))
        top = _function("top", [BinaryOp("mul", "y", "i32", "x", 2), BinaryOp("add", "z", "i32", "y", 1)], "z")
        for scheduler in (None, ALAPScheduler(sgu_latency_max={"mode": "asap", "slack": 2})):
            with self.subTest(scheduler=type(scheduler).__name__):
                scheduled = lower_alloc_to_sched(_allocate([top], graph=graph), scheduler=scheduler)
                nodes = {node.opcode: node for node in scheduled.regions[0].nodes}
                self.assertEqual(nodes["mul"].attributes["capture_step"], nodes["mul"].attributes["start"] + 2)
                self.assertGreater(nodes["add"].attributes["start"], nodes["mul"].attributes["capture_step"])
                self.assertGreater(nodes["ret"].attributes["start"], nodes["add"].attributes["capture_step"])

    def test_allocated_adapter_results_are_registered_before_use(self):
        operations = tuple(sorted(COMPACT_OPCODE_LABELS))
        graph = ExecutabilityGraph(
            ("GENERIC", "ALU32"), operations,
            tuple(("GENERIC", operation, 1, 1) for operation in operations if operation != "add") + (("ALU32", "add", 1, 1),),
            (("ALU32", "add", (("operand0", "i32"), ("operand1", "i32"), ("return", "i32"))),),
        )
        top = _function("top", [BinaryOp("add", "y", "i8", "x", 1)], "y", type_name="i8")
        bound = lower_sched_to_bind(lower_alloc_to_sched(_allocate([top], graph=graph)))
        region = bound.regions[0]
        nodes = {node.id: node for node in region.nodes}
        adapters = [node for node in region.nodes if node.attributes["class"] == "ADAPT"]
        self.assertTrue(adapters)
        for node in adapters:
            self.assertEqual(node.attributes["delay"], 1)
            self.assertIn("result_register", node.attributes)
            for edge in region.edges:
                if edge.source == node.id and edge.kind != "seq":
                    self.assertGreater(nodes[edge.target].attributes["start"], node.attributes["capture_step"])

    def test_alloc_scopes_colliding_parameter_and_ssa_names(self):
        operations = tuple(sorted(COMPACT_OPCODE_LABELS))
        graph = ExecutabilityGraph(
            ("GENERIC", "ALU32"), operations,
            tuple(("GENERIC", operation, 1, 1) for operation in operations if operation != "add") + (("ALU32", "add", 1, 1),),
            (("ALU32", "add", (("operand0", "i32"), ("operand1", "i32"), ("return", "i32"))),),
        )
        helper = _function("helper", [BinaryOp("add", "y", "i8", "x", 1), BinaryOp("add", "z", "i8", "y", 1)], "z", type_name="i8")
        top = _function("top", [BinaryOp("add", "y", "i32", "x", 1), CallOp("helper", [1], "a", "i8")], "y")
        allocated = _allocate([top, helper], graph=graph)
        self.assertFalse(any(node.opcode in {"sext", "trunc"} for node in allocated.get_region("proc_top").nodes))
        adapter = next(node for node in allocated.get_region("proc_helper").nodes if node.opcode == "sext" and node.operands == ("x",))
        self.assertEqual(adapter.attributes["source_type"], "i8")
        self.assertEqual(adapter.result_type, "i32")

    def test_void_call_remains_in_activation_join_without_ordering_independent_return(self):
        helper = _function("helper", result=None)
        top = _function("top", [CallOp("helper", ["x"])])
        allocated = _allocate([top, helper])
        # Canonical source µIR currently requires scalar returns. A handwritten
        # procedure artifact can already describe a void response signature.
        _source(allocated.get_region("proc_helper")).attributes["return_type"] = "void"
        scheduled = lower_alloc_to_sched(allocated)
        region = scheduled.get_region("proc_top")
        nodes = {node.opcode: node for node in region.nodes}
        self.assertNotIn(nodes["call"].id, modular_predecessors(region)[nodes["ret"].id])
        controller = lower_bind_to_fsm(lower_sched_to_bind(scheduled)).controllers[0]
        join = next(transition for transition in controller.transitions if transition.source == "RUN")
        self.assertIn(f"completed_{nodes['call'].id}", join.attributes["when"])

    def test_rejects_flattening_modular_procedures(self):
        scheduled = lower_alloc_to_sched(_allocate([_function("top")]))
        with self.assertRaisesRegex(ValueError, "explicit source inline/unroll"):
            lower_sched_to_bind(scheduled, binder=LeftEdgeBinder(flatten=True))

    def test_rejects_injected_schedule_that_reads_result_on_capture_edge(self):
        top = _function("top", [BinaryOp("add", "y", "i32", "x", 1)], "y")
        scheduler = CallableSGUScheduler(lambda region: SGUScheduleResult(
            region.id, {node.id: (0, 0) for node in region.nodes}, latency=1,
        ))
        with self.assertRaisesRegex(ValueError, "consumer precedes result availability"):
            lower_alloc_to_sched(_allocate([top]), scheduler=scheduler)

    def test_rejects_unresolved_or_recursive_calls(self):
        for target in ("missing", "top"):
            with self.subTest(target=target):
                top = _function("top", [CallOp(target, ["x"], "y", "i32")], "y")
                with self.assertRaisesRegex(ValueError, "unresolved callees|recursive procedure"):
                    lower_alloc_to_sched(_allocate([top]))

    def test_handwritten_call_argument_types_require_explicit_casts(self):
        for actual_type, expected_type in (("i32", "i8"), ("u32", "i32")):
            with self.subTest(actual_type=actual_type, expected_type=expected_type):
                # The canonical µIR verifier currently checks operand existence,
                # but does not compare argument types with callee signatures.
                module = verify_module(parse_module(dedent(f"""
                    func helper(x:{expected_type}) -> {expected_type}
                    block entry:
                        ret x
                    func top(x:{actual_type}) -> {expected_type}
                    block entry:
                        y:{expected_type} = call helper(x)
                        ret y
                """)))
                allocated = lower_seq_to_alloc(lower_module_to_seq(module, top="top"),
                                               executability_graph=dummy_executability_graph())
                with self.assertRaisesRegex(ValueError, "argument 1 .*explicit cast"):
                    lower_alloc_to_sched(allocated)

    def test_call_argument_types_resolve_local_mappings_and_typed_literals(self):
        # Frontend coercion creates a local SSA result with the callee's type;
        # the caller's and callee's identically named parameters differ in type.
        module = lower_source_to_uir(
            "int8_t helper(int8_t x) { return x; } int8_t top(int32_t x) { return helper(x); }"
        )
        allocated = lower_seq_to_alloc(lower_module_to_seq(module, top="top"),
                                       executability_graph=dummy_executability_graph())
        self.assertEqual(lower_alloc_to_sched(allocated).schedule.kind, "modular")
        for literal, accepted in (("7:i8", True), ("7:i32", False), ("7", False)):
            with self.subTest(literal=literal):
                call = next(node for node in allocated.get_region("proc_top").nodes if node.opcode == "call")
                call.operands = ("helper", literal)
                if accepted:
                    self.assertEqual(lower_alloc_to_sched(allocated).schedule.kind, "modular")
                else:
                    with self.assertRaisesRegex(ValueError, "argument 1 .*explicit cast"):
                        lower_alloc_to_sched(allocated)

    def test_direct_fsm_artifact_cannot_bypass_modular_signature_and_shape_checks(self):
        helper = _function("helper")
        top = _function("top", [CallOp("helper", ["x"], "y", "i32")], "y")
        fsm = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(_allocate([top, helper]))))
        for invalid_shape in (False, True):
            with self.subTest(invalid_shape=invalid_shape):
                malformed = copy.deepcopy(fsm)
                call = next(node for node in malformed.get_region("proc_top").nodes if node.opcode == "call")
                if invalid_shape:
                    call.opcode = "load"
                    message = "only supports retained call/branch/loop hierarchy"
                else:
                    call.operands = ("helper", "7:i8")
                    message = "argument 1 .*explicit cast"
                with self.assertRaisesRegex(ValueError, message):
                    lower_fsm_to_uglir(malformed)

    def test_rejects_local_memory_profiles(self):
        for source in (
            "int32_t top(int32_t x) { int32_t a[2]; return x; }",
        ):
            with self.subTest(source=source):
                module = lower_source_to_uir(source)
                allocated = lower_seq_to_alloc(lower_module_to_seq(module, top="top"), executability_graph=dummy_executability_graph())
                with self.assertRaisesRegex(ValueError, "modular scalar"):
                    lower_alloc_to_sched(allocated)

    def test_legacy_alloc_without_interface_retains_legacy_scheduler(self):
        allocated = _allocate([_function("top", [BinaryOp("add", "y", "i32", "x", 1)], "y")])
        del _source(allocated.get_region("proc_top")).attributes["interface"]
        scheduled = lower_alloc_to_sched(allocated)
        self.assertEqual(scheduled.schedule.kind, "hierarchical")
        self.assertTrue(all("phase" not in node.attributes for node in scheduled.regions[0].nodes))


if __name__ == "__main__":
    unittest.main()
