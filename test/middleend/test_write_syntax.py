"""Destination-first writes preserve the established textual and Python APIs."""

import unittest

from uhls.middleend.uir import (
    IRParseError, IRVerificationError, LoadOp, PopOp, PushOp, StoreOp, format_instruction,
    format_module, format_operand, parse_module, verify_module,
)


def _module(body, *, local=False):
    declaration = "local q:stream<i32> depth=2\n" if local else ""
    return parse_module(
        "func write(memory:i32[8], input:istream<i32>, output:ostream<i32>, value:i32, offset:u32) -> i32\n"
        + declaration + "block entry:\n    " + body + "\n    ret value\n"
    )


class WriteSyntaxTests(unittest.TestCase):
    def test_push_preserves_endpoint_first_syntax_and_roundtrips(self):
        module = verify_module(_module("push output, value\n    push output, -7:i32"), require_ssa=True)
        first, second = module.functions[0].blocks[0].instructions
        self.assertIsInstance(first, PushOp)
        self.assertEqual((first.endpoint, first.value), ("output", "value"))
        self.assertEqual(first.operands, ["output", "value"])
        self.assertEqual(format_operand(second.value), "-7:i32")
        rendered = format_module(module)
        self.assertIn("push output, value", rendered)
        self.assertIn("push output, -7:i32", rendered)
        self.assertEqual(format_module(verify_module(parse_module(rendered))), rendered)

    def test_store_preserves_address_first_syntax_and_roundtrips(self):
        module = verify_module(_module("store memory[offset], value\n    store memory[3:u32], -7:i32"), require_ssa=True)
        first, second = module.functions[0].blocks[0].instructions
        self.assertIsInstance(first, StoreOp)
        self.assertEqual((first.array, first.index, first.value), ("memory", "offset", "value"))
        self.assertEqual(format_operand(second.index), "3:u32")
        self.assertEqual(format_operand(second.value), "-7:i32")
        rendered = format_module(module)
        self.assertIn("store memory[offset], value", rendered)
        self.assertEqual(format_module(verify_module(parse_module(rendered))), rendered)
        # Existing programmatic construction and backend operands do not change.
        self.assertEqual(format_instruction(StoreOp("memory", "offset", "value")), "store memory[offset], value")
        self.assertEqual(format_instruction(PushOp("output", "value")), "push output, value")

    def test_load_and_pop_keep_result_first_syntax(self):
        module = verify_module(_module("loaded:i32 = load memory[offset]\n    read:i32 = pop input"), require_ssa=True)
        load, pop = module.functions[0].blocks[0].instructions
        self.assertIsInstance(load, LoadOp)
        self.assertEqual((load.dest, load.array, load.index), ("loaded", "memory", "offset"))
        self.assertIsInstance(pop, PopOp)
        self.assertEqual((pop.dest, pop.endpoint), ("read", "input"))
        rendered = format_module(module)
        self.assertIn("loaded:i32 = load memory[offset]", rendered)
        self.assertIn("read:i32 = pop input", rendered)
        self.assertEqual(format_module(verify_module(parse_module(rendered))), rendered)

    def test_bare_and_explicit_local_endpoint_spellings_remain_distinct_in_ast(self):
        for endpoint in ("q", "q.writer"):
            with self.subTest(endpoint=endpoint):
                module = _module(f"push {endpoint}, value\n    read:i32 = pop q", local=True)
                before = format_module(module)
                verify_module(module, require_ssa=True)
                self.assertEqual(module.functions[0].blocks[0].instructions[0].endpoint, endpoint)
                self.assertEqual(format_module(module), before)
                self.assertEqual(format_module(verify_module(parse_module(before))), before)
        with self.assertRaisesRegex(IRVerificationError, "direction"):
            verify_module(_module("push q.reader, value", local=True))

    def test_value_first_push_is_rejected(self):
        for text in ("push value, output", "push value, q", "push value, q.writer"):
            with self.subTest(text=text), self.assertRaises(IRVerificationError):
                verify_module(_module(text, local=True))
        with self.assertRaises(IRParseError):
            _module("push -7:i32, output")

    def test_value_first_store_is_rejected_by_parser(self):
        for text in ("store value, memory[offset]", "store -7:i32, memory[3:u32]"):
            with self.subTest(text=text), self.assertRaisesRegex(IRParseError, "array reference"):
                _module(text)

    def test_malformed_write_operands_are_rejected(self):
        cases = (
            "push output", "push , value", "push output,", "push output, value, value",
            "push memory[offset], value", "store memory[offset]", "store , value",
            "store memory[offset],", "store memory[offset], value, value", "store memory, value",
            "store memory[], value", "store memory[ ], value",
        )
        for text in cases:
            with self.subTest(text=text), self.assertRaises(IRParseError):
                _module(text)


if __name__ == "__main__":
    unittest.main()
