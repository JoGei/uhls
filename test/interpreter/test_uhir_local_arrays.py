"""Local objects and memory-effect ordering in saved µhIR artifacts."""

from __future__ import annotations

import copy
import unittest

from uhls.backend.hls import lower_alloc_to_sched
from uhls.backend.hls.uhir import (
    UHIREdge, UHIRDesign, UHIRNode, UHIRPort, UHIRRegion,
    format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir,
)
from uhls.frontend import lower_source_to_uir
from uhls.interpreter import ExecutionState, run_uhir
from uhls.middleend.uir import parse_module, verify_module
from test.backend.test_modular_rtl import _library_and_graph
from test.regression.test_local_arrays import FIXTURE, VECTORS, reference


class UHIRLocalArrayTests(unittest.TestCase):
    def stages(self, module, top):
        seq = parse_uhir(format_uhir(lower_module_to_seq(module, top=top)))
        _, graph = _library_and_graph()
        sched = lower_alloc_to_sched(lower_seq_to_alloc(seq, executability_graph=graph))
        return (seq, parse_uhir(format_uhir(sched)))

    def test_saved_seq_and_sched_run_local_owner_and_shared_alias_fixture(self):
        module = verify_module(lower_source_to_uir(FIXTURE.read_text()), require_ssa=True)
        for design in self.stages(module, "local_arrays"):
            saved = copy.deepcopy(design)
            state = ExecutionState()
            prior_slot = None
            for seed, index in VECTORS:
                with self.subTest(stage=design.stage, seed=seed, index=index):
                    result = run_uhir(design, {"seed_0": seed, "index_0": index}, state=state)
                    self.assertEqual(result.return_value, reference(seed, index))
                    self.assertEqual(set(state.memory.arrays),
                                     {"local_arrays$scratch", "local_arrays$tail"})
                    slot = state.memory.arrays["local_arrays$scratch"]
                    self.assertIsNot(slot, prior_slot)
                    prior_slot = slot
            # Effect dependency reconstruction is an execution detail, not an
            # edit of the caller's saved graph (even on raw seq artifacts).
            self.assertEqual(design, saved)

    def test_borrowed_arguments_and_repeated_local_names_restore_parent(self):
        module = verify_module(parse_module("""func parent(A:u32[1], B:u32[1]) -> u32
local data[1]:u32
block entry:
    store data[0:u32], 17:u32
    first:u32 = call child(B, A)
    second:u32 = call child(data, data)
    own:u32 = load data[0:u32]
    original:u32 = load A[0:u32]
    subtotal:u32 = add first, second
    total:u32 = add subtotal, own
    result:u32 = add total, original
    ret result
func child(A:u32[1], B:u32[1]) -> u32
local data[1]:u32
block entry:
    store data[0:u32], 21:u32
    store A[0:u32], 9:u32
    borrowed:u32 = load B[0:u32]
    own:u32 = load data[0:u32]
    result:u32 = add borrowed, own
    ret result
"""), require_ssa=True)
        for design in self.stages(module, "parent"):
            with self.subTest(stage=design.stage):
                state = ExecutionState()
                state.memory.initialize({"A": [3], "B": [5]})
                a, b = state.memory.arrays["A"], state.memory.arrays["B"]
                result = run_uhir(design, state=state)
                self.assertEqual(result.return_value, 66)
                self.assertEqual(state.memory.snapshot(), {"A": [3], "B": [9], "data": [9]})
                self.assertIs(state.memory.arrays["A"], a)
                self.assertIs(state.memory.arrays["B"], b)

    def test_raw_seq_restores_load_store_load_order_for_aliased_formals(self):
        module = verify_module(parse_module("""func touch(P:u32[1], Q:u32[1]) -> u32
block entry:
    before:u32 = load P[0:u32]
    next:u32 = add before, 5:u32
    store Q[0:u32], next
    after:u32 = load P[0:u32]
    ret after
"""), require_ssa=True)
        design = lower_module_to_seq(module, top="touch")
        saved = copy.deepcopy(design)
        state = ExecutionState()
        state.memory.initialize({"P": [7]})
        state.memory.alias("Q", "P")
        result = run_uhir(design, state=state, trace=True)
        self.assertEqual(result.return_value, 12)
        self.assertEqual(state.memory.snapshot(), {"P": [12], "Q": [12]})
        self.assertEqual([event.opcode for event in state.trace
                          if event.kind == "exec" and event.opcode in {"load", "store"}],
                         ["load", "store", "load"])
        self.assertEqual(design, saved)

    def test_modular_return_waits_for_trailing_effect_but_legacy_return_does_not(self):
        # The independent return sorts before the store. A req_resp procedure
        # must retire all work; legacy seq interpretation keeps its historical
        # immediate-return semantics rather than acquiring a new contract.
        for modular in (False, True):
            attrs = {"role": "source", "symbol": "trailing", "entry": True,
                     "params": ("A",), "param_types": ("memref<u32,1>",),
                     "return_type": "u32", "effect_order": ("c_store",)}
            if modular:
                attrs["interface"] = "req_resp"
            region = UHIRRegion("proc_trailing", "procedure", nodes=[
                UHIRNode("a_source", "nop", attributes=attrs),
                UHIRNode("b_ret", "ret", ("5:u32",)),
                UHIRNode("c_store", "store", ("A", "0:u32", "9:u32")),
                UHIRNode("z_sink", "nop", attributes={"role": "sink"}),
            ], edges=[UHIREdge("control", start, end) for start, end in (
                ("a_source", "b_ret"), ("a_source", "c_store"),
                ("b_ret", "z_sink"), ("c_store", "z_sink"),
            )])
            design = UHIRDesign("trailing", "seq", regions=[region],
                                inputs=[UHIRPort("input", "A", "memref<u32,1>")],
                                outputs=[UHIRPort("output", "result", "u32")])
            with self.subTest(modular=modular):
                result = run_uhir(design, arrays={"A": [2]})
                self.assertEqual(result.return_value, 5)
                self.assertEqual(result.state.memory.snapshot()["A"], [9 if modular else 2])


if __name__ == "__main__":
    unittest.main()
