from __future__ import annotations

import unittest

from uhls.frontend import SemanticError, lower_source_to_uir
from uhls.middleend.passes.analyze.dfg import build_block_dfg
from uhls.middleend.passes.opt import (
    const_prop_module,
    copy_prop_module,
    cse_module,
    dce_module,
    inline_calls,
    unroll_loops_module,
)
from uhls.middleend.uir import (
    IRVerificationError,
    Literal,
    PopOp,
    StreamType,
    PushOp,
    normalize_type,
    parse_module,
    pretty,
    verify_module,
)


def stream_operations(module):
    return [
        op for function in module.functions for block in function.blocks
        for op in block.instructions if isinstance(op, (PopOp, PushOp))
    ]


class StreamFrontendTests(unittest.TestCase):
    def test_directional_endpoint_types_roundtrip(self) -> None:
        for element in ("i1", "i8", "i16", "i32", "u8", "u16", "u32"):
            for direction in ("in", "out"):
                with self.subTest(element=element, direction=direction):
                    type_ = StreamType(direction, element)
                    self.assertEqual(normalize_type(str(type_)), type_)
        with self.assertRaisesRegex(ValueError, "direction"):
            StreamType("both", "u8")
        with self.assertRaisesRegex(ValueError, "scalar type"):
            StreamType("in", "u64")

    def test_joint_port_order_survives_source_ssa_and_text(self) -> None:
        module = lower_source_to_uir("""
            uint8_t producer(uhls_stream_writer_u8 A, uhls_stream_writer_u8 B) {
                uhls_stream_write(A, 1); uhls_stream_write(A, 2);
                uhls_stream_write(B, 3); uhls_stream_write(B, 4);
                return 0;
            }
            uint8_t consumer(uhls_stream_reader_u8 A, uhls_stream_reader_u8 B) {
                uint8_t b0 = uhls_stream_read(B);
                uint8_t b1 = uhls_stream_read(B);
                uint8_t a0 = uhls_stream_read(A);
                uint8_t a1 = uhls_stream_read(A);
                return b0 + b1 + a0 + a1;
            }
        """)
        text = pretty(module)
        reloaded = parse_module(text)
        verify_module(reloaded, require_ssa=True)
        self.assertEqual(pretty(reloaded), text)
        self.assertEqual(
            [(op.opcode, op.endpoint) for op in stream_operations(reloaded)],
            [("push", name) for name in ("A", "A", "B", "B")]
            + [("pop", name) for name in ("B", "B", "A", "A")],
        )
        self.assertEqual([param.name for param in module.functions[0].params], ["A", "B"])
        self.assertNotIn("call ", text)
        self.assertNotIn("load ", text)
        self.assertNotIn("store ", text)
        producer_graph = build_block_dfg(reloaded.functions[0], "entry")
        self.assertEqual([(edge.source, edge.target) for edge in producer_graph.edges if edge.kind == "stream"],
                         [("entry:0", "entry:1"), ("entry:1", "entry:2"), ("entry:2", "entry:3")])

    def test_scalar_optimizations_keep_effects_and_write_dependencies(self) -> None:
        module = lower_source_to_uir("""
            uint8_t stage(uhls_stream_reader_u8 input, uhls_stream_writer_u8 output) {
                uhls_stream_read(input);
                uint8_t a = uhls_stream_read(input);
                uint8_t b = uhls_stream_read(input);
                uint8_t alias = a;
                uint8_t first = alias + b;
                uint8_t same = a + b;
                uhls_stream_write(output, first);
                uhls_stream_write(output, same);
                uint8_t constant = 7;
                uhls_stream_write(output, constant);
                return 0;
            }
        """)
        expected = [(op.opcode, op.endpoint) for op in stream_operations(module)]
        for transform in (copy_prop_module, cse_module, const_prop_module, dce_module):
            module = transform(module)
            verify_module(module, require_ssa=True)
            self.assertEqual([(op.opcode, op.endpoint) for op in stream_operations(module)], expected)
        operations = stream_operations(module)
        self.assertEqual(len([op for op in operations if isinstance(op, PopOp)]), 3)
        self.assertEqual(operations[-1].value, Literal(7, "u8"))
        self.assertEqual(pretty(parse_module(pretty(module))), pretty(module))
        # The values used only by writes must remain live after DCE.
        self.assertIn(" = add ", pretty(module))

    def test_ssa_tracks_write_value_across_branches(self) -> None:
        module = lower_source_to_uir("""
            uint8_t stage(bool choose, uhls_stream_reader_u8 input, uhls_stream_writer_u8 output) {
                uint8_t value = uhls_stream_read(input);
                if (choose) { value = value + 1; } else { value = value + 2; }
                uhls_stream_write(output, value);
                return 0;
            }
        """)
        module = dce_module(module)
        verify_module(module, require_ssa=True)
        self.assertIn(" = phi(", pretty(module))
        self.assertEqual([op.endpoint for op in stream_operations(module)], ["input", "output"])

    def test_stream_write_requires_exact_type_or_explicit_cast(self) -> None:
        for value in ("wide", "wide + 1", "signed_value"):
            with self.subTest(value=value), self.assertRaisesRegex(SemanticError, "explicit cast"):
                lower_source_to_uir(f"""
                    uint8_t f(uhls_stream_writer_u8 output, uint32_t wide, int8_t signed_value) {{
                        uhls_stream_write(output, {value}); return 0;
                    }}
                """)
        module = lower_source_to_uir("""
            uint8_t f(uhls_stream_writer_u8 output, uint32_t wide) {
                uhls_stream_write(output, (uint8_t)wide);
                uhls_stream_write(output, 255);
                return 0;
            }
        """)
        verify_module(module, require_ssa=True)
        self.assertEqual(len(stream_operations(module)), 2)

    def test_invalid_endpoint_operations_are_diagnosed(self) -> None:
        statements = (
            "uhls_stream_read(output);",
            "uhls_stream_write(input, 1);",
            "uhls_stream_read(value);",
            "uhls_stream_read(input, 1);",
            "uhls_stream_write(output);",
            "value = uhls_stream_write(output, 1);",
            "value = input + 1;",
            "value = (uint8_t)input;",
            "value = input[0];",
            "input = input;",
            "uhls_stream_reader_u8 local;",
        )
        for statement in statements:
            with self.subTest(statement=statement), self.assertRaises(SemanticError):
                lower_source_to_uir(f"""
                    uint8_t f(uhls_stream_reader_u8 input, uhls_stream_writer_u8 output) {{
                        uint8_t value = 0; {statement} return value;
                    }}
                """)
        with self.assertRaisesRegex(SemanticError, "cannot be arrays"):
            lower_source_to_uir("uint8_t f(uhls_stream_reader_u8 input[2]) { return 0; }")
        with self.assertRaisesRegex(SemanticError, "return a scalar type"):
            lower_source_to_uir("uhls_stream_reader_u8 f(uhls_stream_reader_u8 input) { return input; }")

    def test_forwarding_preserves_endpoint_identity_and_explicit_inlining(self) -> None:
        module = lower_source_to_uir("""
            uint8_t relay(uhls_stream_reader_u8 source, uhls_stream_writer_u8 sink) {
                uint8_t value = uhls_stream_read(source);
                uhls_stream_write(sink, value);
                return value;
            }
            uint8_t outer(uhls_stream_reader_u8 input, uhls_stream_writer_u8 output) {
                return relay(input, output);
            }
        """)
        verify_module(module, require_ssa=True)
        call = next(op for op in module.functions[1].blocks[0].instructions if op.opcode == "call")
        self.assertEqual([operand.name for operand in call.operands], ["input", "output"])
        self.assertTrue(all(isinstance(operand.type, StreamType) for operand in call.operands))
        reloaded = parse_module(pretty(module))
        verify_module(reloaded, require_ssa=True)
        self.assertEqual(pretty(reloaded), pretty(module))
        reloaded_call = next(op for op in reloaded.functions[1].blocks[0].instructions if op.opcode == "call")
        self.assertEqual(reloaded_call.operands, ["input", "output"])
        self.assertIn("input:istream<u8>, output:ostream<u8>", pretty(reloaded))
        inlined = inline_calls(module)
        verify_module(inlined, require_ssa=True)
        outer_ops = [op for block in inlined.functions[1].blocks for op in block.instructions
                     if isinstance(op, (PopOp, PushOp))]
        self.assertEqual([op.endpoint for op in outer_ops], ["input", "output"])

    def test_forwarding_rejects_wrong_direction_and_endpoint_aliases(self) -> None:
        for arguments in ("input, input", "input, output"):
            with self.subTest(arguments=arguments), self.assertRaises(SemanticError):
                lower_source_to_uir(f"""
                    uint8_t child(uhls_stream_reader_u8 A, uhls_stream_reader_u8 B) {{ return 0; }}
                    uint8_t outer(uhls_stream_reader_u8 input, uhls_stream_writer_u8 output) {{
                        return child({arguments});
                    }}
                """)
        with self.assertRaisesRegex(SemanticError, "matching direction and element type"):
            lower_source_to_uir("""
                uint8_t child(uhls_stream_reader_u16 input) { return 0; }
                uint8_t outer(uhls_stream_reader_u8 input) { return child(input); }
            """)

    def test_explicit_unroll_preserves_stream_event_count_and_order(self) -> None:
        module = lower_source_to_uir("""
            uint8_t stage(uhls_stream_reader_u8 input, uhls_stream_writer_u8 output) {
                int32_t i;
                for (i = 0; i < 2; i = i + 1) {
                    uint8_t value = uhls_stream_read(input);
                    uhls_stream_write(output, value);
                }
                return 0;
            }
        """)
        module = unroll_loops_module(module, "1", 2)
        verify_module(module, require_ssa=True)
        self.assertEqual([op.opcode for op in stream_operations(module)],
                         ["pop", "push", "pop", "push"])

    def test_saved_uir_validates_stream_direction_type_and_reference_kind(self) -> None:
        for instruction in (
            "x:u8 = pop output",
            "x:u32 = pop input",
            "push output, 1:u32",
            "push input, 1:u8",
            "push output, input",
            "x:u8 = mov input",
            "x:u8 = load input[0:u32]",
            "input:u8 = const 1:u8",
        ):
            with self.subTest(instruction=instruction), self.assertRaises(IRVerificationError):
                verify_module(parse_module(f"""
                    func stage(input:istream<u8>, output:ostream<u8>) -> u8
                    block entry:
                        {instruction}
                        ret 0:u8
                """))


if __name__ == "__main__":
    unittest.main()
