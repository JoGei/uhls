"""Owned array identities, types and saved-stage contracts before RTL."""

from copy import deepcopy
import json
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.memory import local_arrays, memory_types
from uhls.backend.hls.sched.hierarchy import modular_predecessors
from uhls.backend.hls.sched.timing_contracts import infer_modular_timing
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import parse_module
from test.backend.test_modular_rtl import _library_and_graph


_SOURCE = """
int32_t helper(int32_t first[4], int32_t second[4]) {
    first[1] = second[0] + 1;
    return second[1];
}
int32_t top(int32_t x) {
    int32_t values[4];
    values[0] = x;
    int32_t result = helper(values, values);
    return result + values[0];
}
"""


def _source(design, procedure="proc_top"):
    return next(node for node in design.get_region(procedure).nodes if node.attributes.get("role") == "source")


def _seq(source=_SOURCE, *, module=None):
    return lower_module_to_seq(lower_source_to_uir(source) if module is None else module, top="top")


def _alloc(sequence):
    _, graph = _library_and_graph()
    return lower_seq_to_alloc(sequence, executability_graph=graph)


def _canonical(design):
    text = format_uhir(design)
    parsed = parse_uhir(text)
    if format_uhir(parsed) != text:
        raise AssertionError(f"noncanonical {design.stage} artifact")
    return parsed


class LocalArrayContractTests(unittest.TestCase):
    def test_typed_owned_metadata_survives_every_saved_stage(self):
        design = _seq()
        expected = {"top$values": {"element_type": "i32", "size": 4}}
        for lower in (None, _alloc, lower_alloc_to_sched, lower_sched_to_bind, lower_bind_to_fsm):
            if lower is not None:
                design = lower(design)
            design = _canonical(design)
            with self.subTest(stage=design.stage):
                source = _source(design)
                self.assertEqual(local_arrays(source), expected)
                self.assertEqual(memory_types(source), {"top$values": "memref<i32,4>"})
                self.assertEqual(source.attributes["params"], ("x_0",))
                self.assertNotIn("top$values", {port.name for port in design.inputs})
                if design.stage != "seq":
                    for region in design.regions:
                        for node in region.nodes:
                            if node.opcode in {"load", "store"}:
                                self.assertEqual(node.attributes["memory_type"], "i32")
                                self.assertEqual(node.attributes["class"], "CTRL")
                                self.assertNotIn("bind", node.attributes)
        self.assertIsNone(infer_modular_timing(design)["proc_top"].upper)

    def test_blocking_borrow_preserves_alias_identity_and_effect_order(self):
        design = lower_alloc_to_sched(_alloc(_seq()))
        top = design.get_region("proc_top")
        call = next(node for node in top.nodes if node.opcode == "call")
        self.assertEqual(call.operands[1:], ("top$values", "top$values"))
        order = _source(design).attributes["effect_order"]
        opcodes = {node.id: node.opcode for node in top.nodes}
        self.assertEqual([opcodes[node_id] for node_id in order], ["store", "call", "load"])
        predecessors = modular_predecessors(top)
        for earlier, later in zip(order, order[1:]):
            self.assertIn(earlier, predecessors[later])
        self.assertEqual(sum(region.id == "proc_helper" for region in design.regions), 1)

    def test_local_type_scope_reaches_branches_and_loop_bodies(self):
        source = """
int32_t top(int32_t x) {
    int32_t values[4];
    int32_t i;
    for (i = 0; i < 4; i = i + 1) { values[i] = x + i; }
    if (x > 0) { values[0] = values[1]; }
    else { values[0] = values[2]; }
    return values[0];
}
"""
        design = _canonical(_seq(source))
        for lower in (_alloc, lower_alloc_to_sched, lower_sched_to_bind, lower_bind_to_fsm):
            design = _canonical(lower(design))
        self.assertEqual(local_arrays(_source(design))["top$values"]["size"], 4)
        children = [region for region in design.regions if region.parent is not None]
        self.assertTrue(any(node.opcode == "store" for region in children for node in region.nodes))
        self.assertTrue(any(node.opcode == "load" for region in children for node in region.nodes))
        self.assertTrue(all(node.attributes["memory_type"] == "i32"
                            for region in children for node in region.nodes if node.opcode in {"load", "store"}))

    def test_identical_local_names_in_distinct_owners_keep_distinct_types(self):
        module = parse_module("""
func narrow() -> u8
local scratch[2]:u8
block entry:
    store scratch[0:u32], 7:u8
    result:u8 = load scratch[0:u32]
    ret result
func top() -> i32
local scratch[3]:i32
block entry:
    store scratch[0:u32], 11:i32
    ignored:u8 = call narrow()
    result:i32 = load scratch[0:u32]
    ret result
""")
        design = _alloc(_canonical(_seq(module=module)))
        for lower in (lower_alloc_to_sched, lower_sched_to_bind, lower_bind_to_fsm):
            design = _canonical(lower(design))
        for procedure, element, size in (("proc_top", "i32", 3), ("proc_narrow", "u8", 2)):
            with self.subTest(procedure=procedure):
                self.assertEqual(local_arrays(_source(design, procedure)),
                                 {"scratch": {"element_type": element, "size": size}})
                for node in design.get_region(procedure).nodes:
                    if node.opcode in {"load", "store"}:
                        self.assertEqual(node.attributes["memory_type"], element)

    def test_saved_local_metadata_is_complete_canonical_and_checked(self):
        seq = _seq()
        invalid = [("top$values",), "not-json", '{ "top$values":{"element_type":"i32","size":4}}', "[]"]
        invalid.extend(json.dumps({"top$values": {"element_type": element, "size": size}},
                                  sort_keys=True, separators=(",", ":"))
                       for element, size in (("i32", 0), ("i32", -1), ("i32", True), ("i1", 4), ("f32", 4), ("i32[2]", 4)))
        invalid.extend(json.dumps(declaration, sort_keys=True, separators=(",", ":")) for declaration in (
            {"top$values": {"size": 4}},
            {"top$values": {"element_type": "i32", "size": 4, "fill": 0}},
            {"x_0": {"element_type": "i32", "size": 4}},
        ))
        for metadata in invalid:
            with self.subTest(metadata=metadata):
                changed = deepcopy(seq)
                _source(changed).attributes["local_arrays"] = metadata
                with self.assertRaises(ValueError):
                    parse_uhir(format_uhir(changed))
                with self.assertRaises(ValueError):
                    _alloc(changed)

    def test_source_initializer_metadata_is_not_silently_discarded(self):
        for field, value in (("fill", 7), ("data", [1, 2, 3, 4])):
            with self.subTest(field=field):
                module = lower_source_to_uir(_SOURCE)
                top = next(function for function in module.functions if function.name == "top")
                top.local_arrays["top$values"][field] = value
                with self.assertRaisesRegex(ValueError, "initialize it with source stores"):
                    _seq(module=module)

    def test_extent_fits_the_u32_memory_depth_comparison(self):
        seq = _seq()
        source = _source(seq)
        for size in (0xffffffff, 0x100000000, 0x100000001):
            source.attributes["local_arrays"] = json.dumps(
                {"top$values": {"element_type": "i32", "size": size}},
                sort_keys=True, separators=(",", ":"))
            with self.subTest(size=size):
                if size == 0xffffffff:
                    saved = parse_uhir(format_uhir(seq))
                    self.assertEqual(local_arrays(_source(saved))["top$values"]["size"], size)
                else:
                    with self.assertRaisesRegex(ValueError, "size in 1..0xffffffff"):
                        parse_uhir(format_uhir(seq))
                    with self.assertRaisesRegex(ValueError, "size in 1..0xffffffff"):
                        _alloc(seq)

        module = parse_module("""func top() -> u8
local scratch[4294967296]:u8
block entry:
    ret 0:u8
""")
        with self.assertRaisesRegex(ValueError, "size in 1..0xffffffff"):
            _seq(module=module)

    def test_local_borrow_cannot_change_shape_or_become_a_scalar_selector(self):
        allocated = _alloc(_seq())
        wrong_shape = deepcopy(allocated)
        _source(wrong_shape, "proc_helper").attributes["param_types"] = ("memref<i32,8>", "memref<i32,4>")
        with self.assertRaisesRegex(ValueError, "argument 1 .*expected"):
            lower_alloc_to_sched(wrong_shape)
        computed = deepcopy(allocated)
        call = next(node for node in computed.get_region("proc_top").nodes if node.opcode == "call")
        call.operands = (call.operands[0], "0:u32", call.operands[2])
        with self.assertRaisesRegex(ValueError, "not a computed selector"):
            lower_alloc_to_sched(computed)

    def test_forked_memory_borrow_remains_explicitly_unsupported(self):
        module = parse_module("""
func child(A:i32[4], gate:istream<i32>) -> i32
block entry:
    token:i32 = pop gate
    value:i32 = load A[0:u32]
    ret value
func top() -> i32
local values[4]:i32
local q:stream<i32> depth=1
block entry:
    store values[0:u32], 9:i32
    work:task<i32> = fork child(values, q)
    push q, 1:i32
    result:i32 = join work
    ret result
""")
        with self.assertRaisesRegex(ValueError, "cannot overlap a child with addressed-memory effects"):
            lower_alloc_to_sched(_alloc(_seq(module=module)))
