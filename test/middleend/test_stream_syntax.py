from __future__ import annotations

import unittest

from uhls.middleend.uir import (
    IRVerificationError,
    PopOp,
    PushOp,
    StreamType,
    normalize_type,
    parse_module,
    pretty,
    verify_module,
)


class StreamSyntaxTests(unittest.TestCase):
    def test_canonical_endpoint_types_pop_and_push_roundtrip(self) -> None:
        text = """func stage(input:istream<u8>, output:ostream<u8>, increment:u8) -> u8

block entry:
    value:u8 = pop input
    updated:u8 = add value, increment
    push output, updated
    ret updated"""
        module = parse_module(text)
        verify_module(module, require_ssa=True)
        self.assertEqual(pretty(module), text)
        self.assertIsInstance(module.functions[0].blocks[0].instructions[0], PopOp)
        self.assertIsInstance(module.functions[0].blocks[0].instructions[2], PushOp)
        self.assertEqual([str(param.type) for param in module.functions[0].params],
                         ["istream<u8>", "ostream<u8>", "u8"])
        self.assertEqual(pretty(parse_module(pretty(module))), text)

    def test_scalar_element_spellings_and_template_whitespace(self) -> None:
        for element in ("i1", "i8", "i16", "i32", "u8", "u16", "u32"):
            for prefix, direction in (("istream", "in"), ("ostream", "out")):
                with self.subTest(element=element, direction=direction):
                    canonical = f"{prefix}<{element}>"
                    self.assertEqual(str(StreamType(direction, element)), canonical)
                    self.assertEqual(normalize_type(f"{prefix}< {element} >"), StreamType(direction, element))
                    module = parse_module(f"func f(endpoint:{prefix}< {element} >) -> u8\n\nblock entry:\n    ret 0:u8")
                    self.assertIn(f"endpoint:{canonical}", pretty(module))

    def test_rejects_invalid_endpoint_type_and_old_type_spellings(self) -> None:
        for type_text in ("istream<u64>", "ostream<void>", "istream<istream<u8>>",
                          "stream_in_u8", "stream_out_u8", "istream<u8", "ostreamu8>",
                          "istream<u8>[2]", "ostream<i8,u8>"):
            with self.subTest(type_text=type_text), self.assertRaises(ValueError):
                parse_module(f"func f(endpoint:{type_text}) -> u8\n\nblock entry:\n    ret 0:u8")

    def test_rejects_malformed_pop_push_and_old_opcode_spellings(self) -> None:
        for instruction in ("value:u8 = pop input, output", "value:u8 = pop 0:u8",
                            "pop input", "push output", "push output, 1:u8, 2:u8",
                            "value:u8 = push output, 1:u8", "push 0:u8, 1:u8",
                            "value:u8 = stream_read input", "stream_write output, 1:u8"):
            with self.subTest(instruction=instruction), self.assertRaises(ValueError):
                parse_module(f"""func f(input:istream<u8>, output:ostream<u8>) -> u8

block entry:
    {instruction}
    ret 0:u8""")

    def test_forwarded_endpoints_are_named_operands_not_typed_scalar_literals(self) -> None:
        text = """func outer(input:istream<u8>, output:ostream<u8>) -> u8

block entry:
    result:u8 = call relay(input, output)
    ret result

func relay(source:istream<u8>, sink:ostream<u8>) -> u8

block entry:
    value:u8 = pop source
    push sink, value
    ret value"""
        module = parse_module(text)
        verify_module(module, require_ssa=True)
        self.assertEqual(pretty(module), text)
        self.assertEqual(module.functions[0].blocks[0].instructions[0].operands, ["input", "output"])
        with self.assertRaisesRegex(IRVerificationError, "undefined value"):
            verify_module(parse_module(text.replace("relay(input, output)", "relay(input:istream<u8>, output)")))


if __name__ == "__main__":
    unittest.main()
