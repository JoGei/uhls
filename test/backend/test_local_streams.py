"""Local FIFO ownership and endpoint identity survive saved synthesis stages."""

from copy import deepcopy
import json
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind
from uhls.backend.hls.sched.builtin.alap import ALAPScheduler
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.backend.hls.uglir import format_uglir, parse_uglir, validate_uglir_for_rtl
from uhls.middleend.uir import parse_module, verify_module
from test.backend.test_modular_rtl import _library_and_graph


_CHILD = """
func child(input:istream<u8>, bias:u8) -> u8
block entry:
    x:u8 = pop input
    result:u8 = add x, bias
    ret result
"""


def _source(body, *, declarations="local q:stream<u8> depth=2", child=_CHILD):
    return f"func top(value:u8) -> u8\n{declarations}\nblock entry:\n    {body}\n{child}"


_ORDINARY = _source("push q, value\n    result:u8 = call child(q, 2:u8)\n    ret result")
_FORK = _source("work:task<u8> = fork child(q, 2:u8)\n    push q, value\n    result:u8 = join work\n    ret result")


def _allocate(source):
    library, graph = _library_and_graph()
    module = verify_module(parse_module(source), require_ssa=True)
    seq = parse_uhir(format_uhir(lower_module_to_seq(module, top="top")))
    alloc = parse_uhir(format_uhir(lower_seq_to_alloc(seq, executability_graph=graph)))
    return alloc, library


def _compile(source, *, algorithm="asap", encoding="binary"):
    alloc, library = _allocate(source)
    scheduler = None if algorithm == "asap" else ALAPScheduler(sgu_latency_max={"mode": "asap", "slack": 2})
    sched = parse_uhir(format_uhir(lower_alloc_to_sched(alloc, scheduler=scheduler)))
    bound = parse_uhir(format_uhir(lower_sched_to_bind(sched)))
    fsm = parse_uhir(format_uhir(lower_bind_to_fsm(bound, encoding=encoding)))
    glue = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, library)))
    validate_uglir_for_rtl(glue)
    return fsm, glue, library


class LocalStreamBackendTests(unittest.TestCase):
    def test_inferred_endpoints_match_explicit_lowering_without_mutating_uir(self):
        for source in (_ORDINARY, _FORK):
            module = verify_module(parse_module(source), require_ssa=True)
            original = deepcopy(module)
            inferred = lower_module_to_seq(module, top="top")
            explicit = source.replace("push q, value", "push q.writer, value").replace("child(q,", "child(q.reader,")
            expected = lower_module_to_seq(verify_module(parse_module(explicit)), top="top")
            self.assertEqual(module, original)
            self.assertEqual(format_uhir(inferred), format_uhir(expected))

    def test_ordinary_and_forked_calls_share_one_local_fifo_without_scalar_endpoint_payload(self):
        for source in (_ORDINARY, _FORK):
            for algorithm, encoding in (("asap", "binary"), ("alap", "one_hot")):
                with self.subTest(fork="= fork " in source, algorithm=algorithm, encoding=encoding):
                    fsm, glue, _ = _compile(source, algorithm=algorithm, encoding=encoding)
                    declaration = next(n for n in fsm.get_region("proc_top").nodes if n.attributes.get("role") == "source")
                    self.assertEqual(json.loads(declaration.attributes["local_streams"]), {"q": {"depth": 2, "element_type": "u8"}})
                    storage = [r for r in glue.resources if r.kind == "port" and r.value.startswith("local_fifo<")]
                    self.assertEqual(len(storage), 1)
                    self.assertEqual(storage[0].target, "u_proc_top")
                    self.assertEqual(len([r for r in glue.resources if r.kind == "reg" and "local_fifo_0_word" in r.id]), 2)
                    self.assertFalse(any(r.value.startswith("local_fifo<") for module in glue.modules for r in module.resources))
                    parent = next(module for module in glue.modules if module.name == "uhls_fn_top")
                    child = next(module for module in glue.modules if module.name == "uhls_fn_child")
                    call = next(n for n in fsm.get_region("proc_top").nodes if n.opcode == "call")
                    self.assertNotIn(f"{call.id}_arg0", {p.name for p in parent.outputs})
                    self.assertIn(f"{call.id}_arg1", {p.name for p in parent.outputs})
                    self.assertNotIn("input", {p.name for p in child.inputs})
                    self.assertTrue({"stream_input_valid", "stream_input_data"} <= {p.name for p in child.inputs})
                    self.assertFalse(any(p.name.startswith("stream_local_") for p in (*glue.inputs, *glue.outputs)))
                    self.assertEqual(parse_uglir(format_uglir(glue)), glue)

    def test_local_fifo_in_called_procedure_has_one_owner_and_completion_gate(self):
        child = """func child(value:u8) -> u8
local inner:stream<u8> depth=1
block entry:
    push inner, value
    result:u8 = pop inner
    ret result
"""
        source = _source("result:u8 = call child(value)\n    ret result", declarations="", child=child)
        _, glue, _ = _compile(source)
        metadata = next(r for r in glue.resources if r.kind == "port" and r.value.startswith("local_fifo<"))
        self.assertEqual(metadata.target, "u_proc_child")
        self.assertTrue(any("stream_owner_proc_child_empty" in a.expr and "resp_valid" in a.target for a in glue.assigns))

    def test_saved_local_metadata_and_direction_are_validated(self):
        alloc, _ = _allocate(_ORDINARY)
        for bad in ("[]", '{"q":{"element_type":"u8","depth":0}}',
                    '{"q":{"depth":true,"element_type":"u8"}}',
                    '{"value":{"depth":2,"element_type":"u8"}}'):
            with self.subTest(metadata=bad):
                damaged = deepcopy(alloc)
                next(n for n in damaged.get_region("proc_top").nodes if n.attributes.get("role") == "source").attributes["local_streams"] = bad
                with self.assertRaisesRegex(ValueError, "local.stream|canonical JSON"):
                    lower_alloc_to_sched(damaged)
        damaged = deepcopy(alloc)
        write = next(n for n in damaged.get_region("proc_top").nodes if n.opcode == "push")
        write.operands = ("q.reader", write.operands[1])
        with self.assertRaisesRegex(ValueError, "directional endpoint"):
            lower_alloc_to_sched(damaged)

    def test_saved_forwarding_cannot_select_multiple_objects_or_multiple_actors(self):
        source = _source("push q, value\n    a:u8 = call child(q, 2:u8)\n    push r, value\n    result:u8 = call child(r, a)\n    ret result",
                         declarations="local q:stream<u8> depth=2\nlocal r:stream<u8> depth=2")
        alloc, _ = _allocate(source)
        with self.assertRaisesRegex(ValueError, "multiple physical bindings"):
            lower_alloc_to_sched(alloc)
        source = _source("push q, value\n    x:u8 = pop q\n    push q, value\n    result:u8 = call child(q, x)\n    ret result")
        alloc, _ = _allocate(source)
        with self.assertRaisesRegex(ValueError, "multiple direct"):
            lower_alloc_to_sched(alloc)

    def test_saved_fork_cannot_use_shared_callee_or_child_memory_effects(self):
        source = _source("work:task<u8> = fork child(q, 2:u8)\n    push q, value\n    a:u8 = join work\n    push q, value\n    result:u8 = call child(q, a)\n    ret result")
        alloc, _ = _allocate(source)
        with self.assertRaisesRegex(ValueError, "dedicated callee"):
            lower_alloc_to_sched(alloc)
        source = """func top(memory:u8[8], value:u8) -> u8
local q:stream<u8> depth=1
block entry:
    work:task<u8> = fork child(q, memory)
    push q, value
    result:u8 = join work
    ret result
func child(input:istream<u8>, memory:u8[8]) -> u8
block entry:
    ignored:u8 = pop input
    result:u8 = load memory[0:u32]
    ret result
"""
        alloc, _ = _allocate(source)
        with self.assertRaisesRegex(ValueError, "addressed-memory effects"):
            lower_alloc_to_sched(alloc)

    def test_saved_fork_cannot_hide_delegation_alias_behind_shared_descendant(self):
        source = """func top(a:istream<u8>, b:istream<u8>) -> u8
block entry:
    work:task<u8> = fork left(a)
    y:u8 = call right(b)
    x:u8 = join work
    z:u8 = add x, y
    ret z
func left(a:istream<u8>) -> u8
block entry:
    x:u8 = call leaf(a)
    ret x
func right(b:istream<u8>) -> u8
block entry:
    x:u8 = call leaf(b)
    ret x
func leaf(input:istream<u8>) -> u8
block entry:
    x:u8 = pop input
    ret x
"""
        alloc, _ = _allocate(source)
        other = next(n for n in alloc.get_region("proc_top").nodes if n.opcode == "call" and n.operands[0] == "right")
        # A saved-artifact edit can alias the borrowed endpoint without adding
        # a second physical pop actor: both calls eventually use the same leaf.
        other.operands = ("right", "a")
        with self.assertRaisesRegex(ValueError, "dedicated stream callees throughout"):
            lower_alloc_to_sched(alloc)

    def test_call_buffering_rejects_stream_hierarchy(self):
        fsm, _, library = _compile(_FORK)
        with self.assertRaisesRegex(ValueError, "call buffering.*stream endpoint"):
            lower_fsm_to_uglir(fsm, library, buffer_calls=True)


if __name__ == "__main__":
    unittest.main()
