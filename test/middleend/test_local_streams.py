from __future__ import annotations

from copy import deepcopy
import unittest

from uhls.frontend import to_uir_module
from uhls.middleend.passes.opt import (
    canonicalize_loops_module, const_prop_module, copy_prop_module, cse_module,
    dce_module, inline_calls, mov_to_add_zero_module, prune_functions_module,
    simplify_cfg_module, unroll_loops_function,
)
from uhls.middleend.uir import IRVerificationError, Parameter, parse_module, pretty, verify_module


CHILD = """func consume(input:istream<u8>, increment:u8) -> u8

block entry:
    value:u8 = pop input
    result:u8 = add value, increment
    ret result"""


def task_module(body: str = "", *, local: str = "local tokens:stream<u8> depth=4"):
    if not body:
        body = "worker:task<u8> = fork consume(tokens, 2:u8)\n    push tokens, 7:u8\n    result:u8 = join worker\n    ret result"
    return parse_module(f"func parent() -> u8\n\n{local}\n\nblock entry:\n    {body}\n\n{CHILD}")


class LocalStreamTests(unittest.TestCase):
    def test_declaration_inferred_endpoints_and_tasks_roundtrip(self) -> None:
        module = task_module()
        verify_module(module, require_ssa=True)
        self.assertEqual(module.functions[0].local_streams, {"tokens": {"element_type": "u8", "depth": 4}})
        text = pretty(module)
        self.assertIn("local tokens:stream<u8> depth=4", text)
        self.assertIn("worker:task<u8> = fork consume(tokens, 2:u8)", text)
        self.assertIn("push tokens, 7:u8", text)
        self.assertIn("result:u8 = join worker", text)
        self.assertEqual(pretty(parse_module(text)), text)
        verify_module(parse_module(text), require_ssa=True)

    def test_local_fifo_without_tasks_and_sequential_endpoint_forwarding(self) -> None:
        module = task_module("push tokens, 7:u8\n    result:u8 = call consume(tokens, 2:u8)\n    ret result")
        verify_module(module, require_ssa=True)
        inlined = inline_calls(module)
        verify_module(inlined, require_ssa=True)
        self.assertEqual(inlined.functions[0].local_streams, module.functions[0].local_streams)
        self.assertIn("pop tokens", pretty(inlined.functions[0]))
        module = task_module("push tokens, 7:u8\n    result:u8 = pop tokens\n    ret result")
        verify_module(module, require_ssa=True)

    def test_all_scalar_transforms_and_ssa_preserve_local_stream_ownership(self) -> None:
        module = task_module("value:u8 = const 7:u8\n    alias:u8 = mov value\n    worker:task<u8> = fork consume(tokens, alias)\n    push tokens, alias\n    unused:u8 = join worker\n    ret 0:u8")
        expected = deepcopy(module.functions[0].local_streams)
        for transform in (to_uir_module, copy_prop_module, cse_module, const_prop_module,
                          dce_module, mov_to_add_zero_module, simplify_cfg_module, canonicalize_loops_module):
            with self.subTest(transform=transform.__name__):
                result = transform(module)
                verify_module(result, require_ssa=True)
                self.assertEqual(result.functions[0].local_streams, expected)
                self.assertIsNot(result.functions[0].local_streams, module.functions[0].local_streams)
                self.assertIn("worker:task<u8> = fork", pretty(result))
                self.assertIn("join worker", pretty(result))
                self.assertEqual(pretty(parse_module(pretty(result))), pretty(result))
        pruned = prune_functions_module(module, pass_args=("parent",))
        self.assertEqual([function.name for function in pruned.functions], ["parent", "consume"])

    def test_invalid_depth_type_duplicate_and_colliding_objects(self) -> None:
        for declaration in (
            "local tokens:stream<u8> depth=0", "local tokens:stream<u8> depth=-1",
            "local tokens:stream<u8> depth=1.5", "local tokens:stream<u8>",
            "local tokens:stream<u64> depth=4", "local tokens:stream<istream<u8>> depth=4",
            "local tokens:stream<u8> depth=4\nlocal tokens:stream<u8> depth=2",
            "local tokens[4]:u8\nlocal tokens:stream<u8> depth=4",
        ):
            with self.subTest(declaration=declaration), self.assertRaises(ValueError):
                task_module(local=declaration)
        for spec in ({"element_type": "u8", "depth": True}, {"element_type": "u8", "depth": 0},
                     {"element_type": "istream<u8>", "depth": 1}, {"element_type": "u8"}):
            with self.subTest(spec=spec), self.assertRaises(IRVerificationError):
                module = task_module()
                module.functions[0].local_streams["tokens"] = spec
                verify_module(module)
        module = task_module()
        module.functions[0].params = deepcopy(module.functions[1].params)
        module.functions[0].params[0] = Parameter("tokens", "istream<u8>")
        with self.assertRaisesRegex(IRVerificationError, "conflicts"):
            verify_module(module)

    def test_endpoint_object_misuse_and_wrong_direction_are_rejected(self) -> None:
        for body in (
            "x:u8 = pop tokens.writer\n    ret x",
            "push tokens.reader, 7:u8\n    ret 0:u8",
            "x:u8 = mov tokens.reader\n    ret x",
            "x:u8 = mov tokens\n    ret x",
            "tokens:u8 = const 0:u8\n    ret tokens",
            "x:u8 = load tokens[0:u8]\n    ret x",
            "x:u8 = call consume(tokens.writer, 2:u8)\n    ret x",
        ):
            with self.subTest(body=body), self.assertRaises(IRVerificationError):
                verify_module(task_module(body))

    def test_bad_fork_join_lifetimes_and_types_are_rejected(self) -> None:
        for body, message in (
            ("worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    ret 0:u8", "exactly one join"),
            ("x:u8 = join worker\n    ret x", "preceding fork"),
            ("worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    x:u8 = join worker\n    y:u8 = join worker\n    ret x", "more than once"),
            ("worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    x:u8 = join worker\n    ret x", "duplicated"),
            ("tokens:task<u8> = fork consume(tokens.reader, 2:u8)\n    x:u8 = join tokens\n    ret x", "conflicts"),
            ("worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    worker:u8 = join worker\n    ret worker", "conflicts"),
            ("worker:task<u8> = fork missing(tokens.reader, 2:u8)\n    x:u8 = join worker\n    ret x", "defined task function"),
            ("worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    x:u32 = join worker\n    ret 0:u8", "result type"),
            ("worker:task<u8> = fork consume(tokens.reader, 2:u32)\n    x:u8 = join worker\n    ret x", "argument type"),
            ("worker:task<u8> = fork consume(tokens.reader)\n    x:u8 = join worker\n    ret x", "argument count"),
            ("worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    join worker\n    ret 0:u8", "void task joins"),
            ("worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    x:u8 = join worker\n    ret worker", "not a scalar"),
        ):
            with self.subTest(body=body), self.assertRaisesRegex(IRVerificationError, message):
                verify_module(task_module(body))

    def test_delegated_endpoint_is_exclusive_until_join(self) -> None:
        for interference in ("x:u8 = pop tokens.reader", "x:u8 = call consume(tokens.reader, 3:u8)",
                             "other:task<u8> = fork consume(tokens.reader, 3:u8)\n    x:u8 = join other"):
            body = f"worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    {interference}\n    result:u8 = join worker\n    ret result"
            with self.subTest(interference=interference), self.assertRaisesRegex(IRVerificationError, "delegated until join"):
                verify_module(task_module(body))
        # A writer is a distinct endpoint; the reader returns to the parent at join.
        verify_module(task_module("worker:task<u8> = fork consume(tokens.reader, 2:u8)\n    push tokens.writer, 7:u8\n    result:u8 = join worker\n    again:u8 = pop tokens.reader\n    ret result"))

    def test_inline_and_unroll_reject_unsupported_task_or_object_cloning(self) -> None:
        module = task_module()
        with self.assertRaisesRegex(ValueError, "task-containing"):
            inline_calls(module)
        with self.assertRaisesRegex(ValueError, "task-containing"):
            unroll_loops_function(module.functions[0], "loop", 2)
        module = task_module("push tokens.writer, 7:u8\n    result:u8 = pop tokens.reader\n    ret result")
        caller = parse_module("func caller() -> u8\n\nblock entry:\n    result:u8 = call parent()\n    ret result").functions[0]
        module.functions.append(caller)
        with self.assertRaisesRegex(ValueError, "owned local streams"):
            inline_calls(module)

    def test_task_control_flow_is_explicitly_outside_initial_profile(self) -> None:
        module = task_module()
        module.functions[0].blocks.append(deepcopy(module.functions[0].blocks[0]))
        module.functions[0].blocks[1].label = "other"
        with self.assertRaisesRegex(IRVerificationError, "one straight-line basic block"):
            verify_module(module)


if __name__ == "__main__":
    unittest.main()
