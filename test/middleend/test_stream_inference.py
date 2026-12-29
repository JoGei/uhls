"""Bare local streams select directional endpoints from their use sites."""

import unittest

from uhls.middleend.uir import IRVerificationError, Variable, parse_module, pretty, verify_module
from uhls.middleend.uir.streams import resolve_stream_endpoint
from uhls.middleend.uir.types import StreamType


_READER = """func consume(input:istream<u8>) -> u8
block entry:
    value:u8 = pop input
    ret value
"""
_PAIR = """func pair(left:istream<u8>, right:istream<u8>) -> u8
block entry:
    a:u8 = pop left
    b:u8 = pop right
    result:u8 = add a, b
    ret result
"""
_BOTH = """func exchange(input:istream<u8>, output:ostream<u8>) -> u8
block entry:
    push output, 7:u8
    result:u8 = pop input
    ret result
"""


def _module(body, children=_READER, parameters=""):
    return parse_module(f"func parent({parameters}) -> u8\nlocal q:stream<u8> depth=2\n"
                        f"block entry:\n    {body}\n{children}")


class StreamInferenceTests(unittest.TestCase):
    def test_contextual_resolution_is_nonmutating_and_preserves_formal_direction(self):
        module = _module("ret value", parameters="input:istream<u8>, output:ostream<u8>, value:u8")
        function = module.functions[0]
        before = pretty(module)
        for spelling, direction, identity in (("q", "in", "q.reader"), ("q", "out", "q.writer"),
                                               ("q.reader", "in", "q.reader"), ("q.writer", "out", "q.writer"),
                                               ("input", "in", "input"), ("output", "out", "output")):
            self.assertEqual(resolve_stream_endpoint(function, spelling, direction),
                             (identity, StreamType(direction, "u8")))
        for name in ("value", "missing", "q.unknown"):
            self.assertIsNone(resolve_stream_endpoint(function, name, "in"))
        for name, direction in (("q.reader", "out"), ("q.writer", "in"), ("input", "out"), ("output", "in")):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "direction"):
                resolve_stream_endpoint(function, name, direction)
        self.assertEqual(pretty(module), before)

    def test_bare_local_pop_push_and_known_call_infer_direction(self):
        for body in ("push q, 7:u8\n    result:u8 = pop q\n    ret result",
                     "push q, 7:u8\n    result:u8 = call consume(q)\n    ret result"):
            module = _module(body)
            before = pretty(module)
            verify_module(module, require_ssa=True)
            self.assertEqual(pretty(module), before)
            verify_module(parse_module(before), require_ssa=True)

    def test_opposite_sides_of_one_object_are_distinct_call_arguments(self):
        for body in ("result:u8 = call exchange(q, q)\n    ret result",
                     "work:task<u8> = fork exchange(q, q)\n    result:u8 = join work\n    ret result"):
            with self.subTest(body=body):
                verify_module(_module(body, _BOTH), require_ssa=True)
        for operands in ("q, q", "q, q.reader", "q.reader, q"):
            for fork in (False, True):
                call = (f"work:task<u8> = fork pair({operands})\n    result:u8 = join work" if fork
                        else f"result:u8 = call pair({operands})")
                with self.subTest(operands=operands, fork=fork), self.assertRaisesRegex(IRVerificationError, "aliases"):
                    verify_module(_module(call + "\n    ret result", _PAIR))

    def test_borrowing_uses_resolved_direction_across_bare_and_explicit_names(self):
        for borrowed, use in (("q", "x:u8 = pop q.reader"), ("q.reader", "x:u8 = pop q"),
                              ("q", "x:u8 = call consume(q.reader)"), ("q.reader", "x:u8 = call consume(q)"),
                              ("q", "other:task<u8> = fork consume(q.reader)\n    x:u8 = join other")):
            body = f"work:task<u8> = fork consume({borrowed})\n    {use}\n    result:u8 = join work\n    ret result"
            with self.subTest(borrowed=borrowed, use=use), self.assertRaisesRegex(IRVerificationError, "delegated until join"):
                verify_module(_module(body))
        verify_module(_module("work:task<u8> = fork consume(q)\n    push q, 7:u8\n"
                              "    result:u8 = join work\n    push q, 8:u8\n    again:u8 = pop q\n    ret result"))
        with self.assertRaisesRegex(IRVerificationError, "delegated until join"):
            verify_module(_module("work:task<u8> = fork exchange(q, q)\n    push q, 7:u8\n"
                                  "    result:u8 = join work\n    ret result", _BOTH))

    def test_inference_requires_known_stream_formal_and_matching_element_type(self):
        scalar = "func scalar(value:u8) -> u8\nblock entry:\n    ret value\n"
        cases = (("result:u8 = call absent(q)\n    ret result", "", "cannot infer"),
                 ("result:u8 = call scalar(q)\n    ret result", scalar, "scalar or memory"),
                 ("result:u8 = call consume(q.writer)\n    ret result", _READER, "direction"),
                 ("result:u16 = call consume(q)\n    ret 0:u8", _READER.replace("u8", "u16"), "element type"),
                 ("result:u8 = call consume(output)\n    ret result", _READER, "direction"))
        for body, children, message in cases:
            with self.subTest(body=body), self.assertRaisesRegex(IRVerificationError, message):
                verify_module(_module(body, children, "output:ostream<u8>"))
        module = _module("result:u8 = call consume(q)\n    ret result")
        module.functions[0].blocks[0].instructions[0].operands[0] = Variable("q", "u8")
        with self.assertRaisesRegex(IRVerificationError, "mismatched operand type"):
            verify_module(module)
        # A legacy explicit endpoint already carries a direction and therefore
        # needs no inference from the external callee's unavailable signature.
        explicit = _module("result:u8 = call absent(q.reader)\n    ret result", "")
        verify_module(explicit)
        self.assertIn("call absent(q.reader)", pretty(explicit))
        verify_module(parse_module(pretty(explicit)))

    def test_local_objects_remain_invalid_scalar_values_and_memory(self):
        for body in ("result:u8 = mov q\n    ret result", "ret q",
                     "result:u8 = add q, 1:u8\n    ret result",
                     "result:u8 = load q[0:u8]\n    ret result",
                     "push q, q\n    ret 0:u8",
                     "result:u8 = pop q.writer\n    ret result",
                     "push q.reader, 1:u8\n    ret 0:u8"):
            with self.subTest(body=body), self.assertRaises(IRVerificationError):
                verify_module(_module(body))


if __name__ == "__main__":
    unittest.main()
