"""Source shape checks and row-major lowering into flat memory operations."""

from __future__ import annotations

import unittest

from uhls.frontend import SemanticError, analyze_program, lower_source_to_uir, parse_program
from uhls.interpreter import run_uir
from uhls.middleend.uir import CallOp, StoreOp, parse_module, pretty, verify_module


class MultidimensionalArrayFrontendTests(unittest.TestCase):
    def lower(self, source):
        module = verify_module(lower_source_to_uir(source), require_ssa=True)
        text = pretty(module)
        restored = verify_module(parse_module(text), require_ssa=True)
        self.assertEqual(pretty(restored), text)
        return restored

    def test_parser_retains_all_dimensions_and_indices(self):
        program = parse_program("""uint8_t read(uint8_t A[2][0x3][4]) {
            uint8_t B[2][3][4];
            B[1][2][3] = A[0][1][2];
            return B[1][2][3];
        }""")
        function = program.functions[0]
        self.assertEqual(function.params[0].type.shape, (2, 3, 4))
        declaration, assignment, returned = function.body.statements
        self.assertEqual(declaration.type.shape, (2, 3, 4))
        self.assertEqual([index.value for index in assignment.indices], [1, 2, 3])
        self.assertEqual([index.value for index in assignment.value.indices], [0, 1, 2])
        self.assertEqual([index.value for index in returned.value.indices], [1, 2, 3])

    def test_initializer_subobject_boundaries_and_brace_elision(self):
        cases = (
            ("[2][3]", "{{1}, {2, 3}}", [1, 0, 0, 2, 3, 0]),
            ("[2][3]", "{1, 2, 3, 4}", [1, 2, 3, 4, 0, 0]),
            ("[2][3]", "{1, {2}, 3, 4}", [1, 2, 3, 4, 0, 0]),
            ("[2][3]", "{{1, 2}, 3, 4}", [1, 2, 0, 3, 4, 0]),
            ("[2][3]", "{1, 2, 3, {4}}", [1, 2, 3, 4, 0, 0]),
            ("[2][3]", "{{}, {5}}", [0, 0, 0, 5, 0, 0]),
            ("[2][3]", "{{1,}, {2, 3,},}", [1, 0, 0, 2, 3, 0]),
            ("[2][3]", "{}", [0] * 6),
            ("[2][2][2]", "{{{1}, {2, 3}}, {{4}}}", [1, 0, 2, 3, 4, 0, 0, 0]),
            ("[2][2][2]", "{1, 2, {3}, 4, 5}", [1, 2, 3, 0, 4, 5, 0, 0]),
        )
        for dimensions, initializer, expected in cases:
            with self.subTest(dimensions=dimensions, initializer=initializer):
                module = self.lower(f"uint8_t init() {{ uint8_t A{dimensions} = {initializer}; return 0; }}")
                result = run_uir(module.functions[0], module=module)
                self.assertEqual(result.state.memory.snapshot()["init$A"], expected)
                stores = [op for block in module.functions[0].blocks for op in block.instructions
                          if isinstance(op, StoreOp)]
                self.assertEqual(len(stores), len(expected))

    def test_initializer_rejects_excess_at_each_brace_boundary(self):
        for initializer in ("{{1,2,3,4}}", "{{1},{2},{3}}", "{1,2,3,4,5,6,7}",
                            "{1,{2,3}}", "{{{1,2}}}"):
            with self.subTest(initializer=initializer), self.assertRaisesRegex(SemanticError, "excess elements"):
                lower_source_to_uir(f"uint8_t init() {{ uint8_t A[2][3] = {initializer}; return 0; }}")

    def test_bare_declaration_has_no_implicit_stores(self):
        module = self.lower("uint8_t bare() { uint8_t A[2][3]; return 0; }")
        self.assertEqual(module.functions[0].local_arrays["bare$A"]["size"], 6)
        self.assertFalse(any(isinstance(op, StoreOp) for block in module.functions[0].blocks
                             for op in block.instructions))

    def test_narrow_indices_are_widened_before_stride_arithmetic(self):
        module = self.lower("""uint32_t read(uint32_t A[3][200], uint8_t row, uint8_t col) {
            return A[row][col];
        }""")
        data = [11 * index for index in range(600)]
        for row, col in ((0, 0), (1, 100), (2, 199)):
            with self.subTest(row=row, col=col):
                result = run_uir(module.functions[0], [row, col], arrays={"A": data}, module=module)
                self.assertEqual(result.return_value, data[row * 200 + col])
        self.assertEqual(str(module.functions[0].params[0].type), "u32[600]")

    def test_boolean_and_signed_indices_preserve_nonnegative_values(self):
        module = self.lower("""uint8_t read(uint8_t A[2][3], bool row, int8_t col) {
            return A[row][col];
        }""")
        for row in (0, 1):
            for col in range(3):
                result = run_uir(module.functions[0], [row, col],
                                 arrays={"A": {"data": [2, 3, 5, 7, 11, 13], "element_type": "u8"}}, module=module)
                self.assertEqual(result.return_value, [[2, 3, 5], [7, 11, 13]][row][col])

    def test_each_index_expression_is_evaluated_once(self):
        module = self.lower("""uint32_t next(uint32_t C[1]) {
            uint32_t previous = C[0]; C[0] = previous + 1; return previous;
        }
        uint32_t read() {
            uint32_t C[1] = {0};
            uint32_t A[2][2] = {{0, 42}, {0, 0}};
            uint32_t value = A[next(C)][next(C)];
            return value + C[0];
        }""")
        function = module.get_function("read")
        self.assertEqual(sum(isinstance(op, CallOp) for block in function.blocks for op in block.instructions), 2)
        self.assertEqual(run_uir(function, module=module).return_value, 44)

    def test_literal_index_widening_preserves_prior_casts(self):
        for expression, expected in (("(uint8_t)257", 21), ("(uint8_t)256", 11),
                                     ("(uint32_t)(uint8_t)257", 21), ("(bool)3", 21),
                                     ("true", 21), ("false", 11)):
            with self.subTest(expression=expression):
                module = self.lower(f"""uint32_t read() {{
                    uint32_t A[2][2] = {{{{11, 12}}, {{21, 22}}}};
                    return A[{expression}][0];
                }}""")
                self.assertEqual(run_uir(module.functions[0], module=module).return_value, expected)

    def test_constant_bounds_check_each_source_dimension_for_loads_and_stores(self):
        cases = (
            ("[2]", "[-1]", 1, -1, 1),
            ("[2]", "[2]", 1, 2, 1),
            ("[2][3]", "[0][3]", 2, 3, 2),  # Flat address 3 is valid; its source column is not.
            ("[2][3]", "[1][-1]", 2, -1, 2),
            ("[2][3]", "[2][0]", 1, 2, 1),
            ("[2][3][4]", "[0][1][4]", 3, 4, 3),
            ("[2][3][4]", "[0][3][0]", 2, 3, 2),
            ("[2][3][4]", "[-1][2][3]", 1, -1, 1),
        )
        for shape, indices, dimension, index, high in cases:
            for local in (False, True):
                for store in (False, True):
                    with self.subTest(shape=shape, indices=indices, local=local, store=store):
                        parameter = "" if local else f"uint32_t A{shape}"
                        declaration = f"uint32_t A{shape};" if local else ""
                        statement = f"A{indices} = 7; return 0;" if store else f"return A{indices};"
                        message = (f"array 'A' dimension {dimension}: constant index {index} "
                                   f"is outside the valid range 0..{high}")
                        with self.assertRaises(SemanticError) as raised:
                            lower_source_to_uir(f"uint32_t top({parameter}) {{ {declaration} {statement} }}")
                        self.assertEqual(str(raised.exception), message)

    def test_known_dimension_is_checked_alongside_dynamic_indices(self):
        for indices, dimension in (("[row][3][0]", 2), ("[row][0][4]", 3),
                                   ("[0][column][-1]", 3), ("[2][column][0]", 1)):
            with self.subTest(indices=indices), self.assertRaisesRegex(
                    SemanticError, f"array 'A' dimension {dimension}: constant index"):
                lower_source_to_uir(f"""uint32_t top(uint32_t A[2][3][4], uint32_t row, uint32_t column) {{
                    return A{indices};
                }}""")

    def test_constant_index_arithmetic_wraps_at_its_uc_type(self):
        valid = (
            ("(uint8_t)255 + (uint8_t)2", 1),
            ("(uint8_t)255 + (uint8_t)1", 0),
            ("(uint32_t)((uint8_t)255 + (uint8_t)2)", 1),
            ("(uint8_t)128 * (uint8_t)2", 0),
            ("(uint8_t)255 / (uint8_t)255", 1),
            ("(uint8_t)255 % (uint8_t)2", 1),
            ("((uint8_t)128 << 1)", 0),
            ("((uint8_t)128 >> 7)", 1),
            ("~(uint8_t)254", 1),
            ("(uint8_t)255 & (uint8_t)1", 1),
            ("((uint8_t)2 ^ (uint8_t)3) | (uint8_t)0", 1),
            ("sizeof(uint16_t) - 1", 1),
            ("(int8_t)255 + (int8_t)2", 1),
            ("(int8_t)-1 < (uint8_t)255", 0),
        )
        for expression, index in valid:
            with self.subTest(expression=expression):
                module = self.lower(f"uint32_t top() {{ uint32_t A[2] = {{13, 29}}; return A[{expression}]; }}")
                self.assertEqual(run_uir(module.functions[0], module=module).return_value, (13, 29)[index])
        for expression, index in (("(uint8_t)255 + (uint8_t)3", 2),
                                  ("(int8_t)127 + (int8_t)1", -128),
                                  ("(int8_t)255", -1),
                                  ("sizeof(uint16_t)", 2),
                                  ("(uint32_t)-1", 4294967295)):
            with self.subTest(expression=expression), self.assertRaisesRegex(
                    SemanticError, f"constant index {index} is outside"):
                lower_source_to_uir(f"uint32_t top(uint32_t A[2]) {{ return A[{expression}]; }}")

    def test_constant_edge_indices_keep_valid_row_major_accesses(self):
        module = self.lower("""uint32_t top() {
            uint32_t A[2][3][4] = {0,1,2,3,4,5,6,7,8,9,10,11,
                                    12,13,14,15,16,17,18,19,20,21,22,23};
            A[0][0][0] = 100;
            A[1][2][3] = 200;
            return A[0][0][0] + A[1][2][3] + A[1][0][0];
        }""")
        self.assertEqual(run_uir(module.functions[0], module=module).return_value, 312)

    def test_runtime_indices_are_not_constant_propagated_or_evaluated(self):
        # A local initializer does not make the subsequently mutable scalar a
        # compile-time index. Neither calls nor loads are executed by analysis.
        module = self.lower("""uint32_t choose(uint32_t x) { return x; }
            uint32_t top(uint32_t index, uint32_t A[2], uint32_t I[1]) {
                uint32_t local = 99;
                local = index;
                A[local] = A[choose(index)];
                return A[I[0]];
            }""")
        self.assertEqual(run_uir(module.get_function("top"), [1],
                                 arrays={"A": [13, 29], "I": [1]}, module=module).return_value, 29)
        self.lower("uint32_t top(uint32_t A[2]) { uint32_t index = 99; return A[index]; }")
        for expression in ("1 / 0", "1 % 0", "1 << -1", "1 << 1000000000"):
            with self.subTest(expression=expression):
                self.lower(f"uint32_t top(uint32_t A[2]) {{ return A[{expression}]; }}")
        # A computed i1 predicate's promotion/comparison currently differs
        # between bit-level hardware and integer reference representation.
        # Bounds checking must not turn that uncertainty into a false error.
        for expression in ("(uint32_t)(1 < 2)", "true != (1 < 2)", "true == (1 < 2)"):
            with self.subTest(expression=expression):
                self.lower(f"uint32_t top(uint32_t A[1]) {{ return A[{expression}]; }}")

    def test_sizeof_never_checks_bounds_of_unevaluated_nested_accesses(self):
        module = self.lower("""uint32_t child(uint32_t x) { return x; }
            uint32_t top(uint32_t P[2][3]) {
                uint16_t A[2][3] = {};
                uint8_t B[1] = {0};
                return sizeof(A[99]) + sizeof(A[-1][3]) + sizeof(A[B[-1]][0])
                     + sizeof(child(B[2])) + sizeof(P[99][-1]);
            }""")
        function = module.get_function("top")
        self.assertEqual(run_uir(function, arrays={"P": [0] * 6}, module=module).return_value, 18)
        self.assertFalse(any(isinstance(op, CallOp) for block in function.blocks for op in block.instructions))
        # The sizeof itself is a known value when used by an evaluated access.
        with self.assertRaisesRegex(SemanticError, "constant index 4 is outside"):
            lower_source_to_uir("uint32_t top(uint32_t A[2]) { return A[sizeof(A[-1])]; }")

    def test_one_dimensional_boolean_indices_and_logical_not_use_zero_or_one(self):
        for expression, index in (("true", 1), ("false", 0), ("(bool)3", 1),
                                   ("!2", 0), ("!0", 1), ("!!2", 1), ("2 < 3", 1)):
            for shape, suffix in (("[2]", ""), ("[2][1]", "[0]")):
                with self.subTest(expression=expression, shape=shape):
                    module = self.lower(f"""uint32_t top() {{
                        uint32_t A{shape} = {{13, 29}};
                        A[{expression}]{suffix} = 71;
                        return A[0]{suffix} + 100 * A[1]{suffix};
                    }}""")
                    self.assertEqual(run_uir(module.functions[0], module=module).return_value,
                                     71 + 100 * 29 if index == 0 else 13 + 100 * 71)
        module = self.lower("""uint32_t top(uint32_t x, bool row) {
            uint32_t A[2] = {13, 29}; return A[row] + A[!x];
        }""")
        for x in (0, 1, 2, 0xffffffff):
            for row in (0, 1):
                self.assertEqual(run_uir(module.functions[0], [x, row], module=module).return_value,
                                 (13, 29)[row] + (29 if x == 0 else 13))

    def test_source_calls_reject_shape_and_element_type_mismatch_before_flattening(self):
        for declaration in ("uint8_t A[3][2]", "uint8_t A[6]", "uint8_t A[1][6]",
                            "int8_t A[2][3]", "uint16_t A[2][3]"):
            with self.subTest(declaration=declaration), self.assertRaisesRegex(SemanticError, "matching element type and shape"):
                lower_source_to_uir(f"""uint8_t child(uint8_t A[2][3]) {{ return A[0][0]; }}
                    uint8_t parent() {{ {declaration}; return child(A); }}""")

    def test_all_accesses_require_full_rank(self):
        for statement in ("return A[0];", "return A[0][0][0];", "A[0] = 3; return 0;",
                          "A[0][0][0] = 3; return 0;"):
            with self.subTest(statement=statement), self.assertRaisesRegex(SemanticError, "requires 2 indices"):
                lower_source_to_uir(f"uint8_t rank(uint8_t A[2][3]) {{ {statement} }}")

    def test_subarray_calls_and_array_assignment_are_rejected(self):
        with self.assertRaisesRegex(SemanticError, "must be passed by name"):
            lower_source_to_uir("""uint8_t child(uint8_t row[3]) { return row[0]; }
                uint8_t parent(uint8_t A[2][3]) { return child(A[0]); }""")
        with self.assertRaisesRegex(SemanticError, "array, not a scalar"):
            lower_source_to_uir("uint8_t copy(uint8_t A[2][3], uint8_t B[2][3]) { A = B; return 0; }")

    def test_dimensions_accept_integer_constant_expressions(self):
        cases = (("[1 + 2][(3 << 1) - 2]", 12),
                 ("[9 / 2][9 % 4]", 4),
                 ("[(~0 & 3)][-(-2)]", 6),
                 ("[sizeof(uint16_t[2][3]) / sizeof(uint16_t)]", 6),
                 ("[(uint8_t)257 + 1][sizeof(bool)]", 2))
        for dimensions, expected in cases:
            with self.subTest(dimensions=dimensions):
                module = self.lower(f"uint8_t size() {{ uint8_t A{dimensions}; return 0; }}")
                self.assertEqual(module.functions[0].local_arrays["size$A"]["size"], expected)

    def test_inferred_outer_extent_preserves_initializer_subobjects(self):
        cases = (
            ("[]", "{1, 2, 3}", [1, 2, 3]),
            ("[][3]", "{{1}, {2, 3}}", [1, 0, 0, 2, 3, 0]),
            ("[][3]", "{1, 2, 3, 4}", [1, 2, 3, 4, 0, 0]),
            ("[][3]", "{{1, 2}, 3, 4}", [1, 2, 0, 3, 4, 0]),
            ("[][2][2]", "{1, 2, 3, 4, 5}", [1, 2, 3, 4, 5, 0, 0, 0]),
            ("[][2][2]", "{{{1}, {2, 3}}, {{4}}}", [1, 0, 2, 3, 4, 0, 0, 0]),
        )
        for dimensions, initializer, expected in cases:
            with self.subTest(dimensions=dimensions, initializer=initializer):
                module = self.lower(f"uint8_t init() {{ uint8_t A{dimensions} = {initializer}; return 0; }}")
                function = module.functions[0]
                self.assertEqual(function.local_arrays["init$A"]["size"], len(expected))
                self.assertEqual(run_uir(function, module=module).state.memory.snapshot()["init$A"], expected)
                self.assertEqual(sum(isinstance(op, StoreOp) for block in function.blocks
                                     for op in block.instructions), len(expected))

    def test_inferred_arrays_keep_exact_call_shapes(self):
        module = self.lower("""uint8_t child(uint8_t A[1 + 1][3]) { return A[1][0]; }
            uint8_t parent() { uint8_t A[][3] = {1, 2, 3, 7}; return child(A); }""")
        self.assertEqual(run_uir(module.get_function("parent"), module=module).return_value, 7)
        for parameter in ("[3][2]", "[6]", "[1][6]"):
            with self.subTest(parameter=parameter), self.assertRaisesRegex(SemanticError, "matching element type and shape"):
                lower_source_to_uir(f"""uint8_t child(uint8_t A{parameter}) {{ return 0; }}
                    uint8_t parent() {{ uint8_t A[][3] = {{1, 2, 3, 4}}; return child(A); }}""")

    def test_sizeof_local_rows_elements_and_fixed_type_names(self):
        module = self.lower("""uint32_t sizes() {
            uint16_t grid[][3] = {{1}, {2, 3}};
            uint8_t bytes[sizeof(grid) + sizeof(grid[0]) + sizeof(grid[0][0])
                          + sizeof(uint32_t) + sizeof(uint8_t[2][3])] = {};
            return sizeof(grid) * 10000 + sizeof(grid[0]) * 1000
                 + sizeof(grid[0][0]) * 100 + sizeof(uint32_t) * 10
                 + sizeof(uint8_t[2][3]);
        }""")
        function = module.functions[0]
        self.assertEqual(function.local_arrays["sizes$bytes"]["size"], 30)
        self.assertEqual(run_uir(function, module=module).return_value, 126246)

    def test_sizeof_operands_are_unevaluated_including_indices_and_self_calls(self):
        module = self.lower("""uint32_t bump(uint32_t C[1]) {
            uint32_t previous = C[0]; C[0] = previous + 1; return previous;
        }
        uint32_t quiet() {
            uint16_t A[][3] = {{1}, {2}};
            uint32_t C[1] = {0};
            uint32_t size = sizeof(A[bump(C)]) + sizeof(A[bump(C)][bump(C)])
                          + sizeof(bump(C)) + sizeof(quiet());
            return size + 100 * C[0];
        }""")
        function = module.get_function("quiet")
        self.assertFalse(any(isinstance(op, CallOp) for block in function.blocks for op in block.instructions))
        result = run_uir(function, module=module)
        self.assertEqual(result.return_value, 16)
        self.assertEqual(result.state.memory.snapshot()["quiet$C"], [0])

    def test_sizeof_uses_uc_expression_types_and_u32_result_before_context_conversion(self):
        source = """uint8_t small() { return sizeof(uint16_t[2][3]); }
            uint32_t arithmetic() {
                uint8_t narrowed = sizeof(uint16_t[2][3]);
                uint32_t size = sizeof((uint8_t)1 + (uint8_t)2);
                return (uint32_t)narrowed * 100 + size * 10 + sizeof narrowed;
            }
            uint32_t wide() { return sizeof(uint16_t[2][3]) * 1000; }
            uint32_t narrowed() { uint8_t bytes = sizeof(uint8_t[257]); return bytes; }
            uint8_t truncated() { return sizeof(uint8_t[257]); }"""
        program = parse_program(source)
        info = analyze_program(program)
        sizeof_return = program.functions[0].body.statements[0].value
        self.assertEqual(str(info.expr_type(sizeof_return, "small")), "u32")
        module = self.lower(source)
        for name, expected in (("small", 12), ("arithmetic", 1211), ("wide", 12000),
                               ("narrowed", 1), ("truncated", 1)):
            with self.subTest(name=name):
                self.assertEqual(run_uir(module.get_function(name), module=module).return_value, expected)

    def test_sizeof_formal_rows_is_allowed_but_bare_formal_array_is_not(self):
        module = self.lower("""uint32_t sizes(uint16_t A[2][3]) {
            return sizeof(A[1]) + sizeof(A[1][2]);
        }""")
        result = run_uir(module.functions[0], arrays={"A": {"data": [1] * 6, "element_type": "u16"}}, module=module)
        self.assertEqual(result.return_value, 8)
        with self.assertRaisesRegex(SemanticError, "parameter"):
            lower_source_to_uir("uint32_t sizes(uint16_t A[2][3]) { return sizeof(A); }")

    def test_parameter_bounds_can_size_prior_scalars_and_array_rows(self):
        module = self.lower("""uint8_t from_scalar(uint16_t width,
                                    uint8_t A[sizeof(width)][1 + 2]) {
                return A[1][2];
            }
            uint8_t from_row(uint16_t A[2][3], uint8_t B[sizeof(A[0])]) {
                return B[5];
            }""")
        scalar = module.get_function("from_scalar")
        row = module.get_function("from_row")
        self.assertEqual(str(scalar.params[1].type), "u8[6]")
        self.assertEqual(str(row.params[1].type), "u8[6]")
        self.assertEqual(run_uir(scalar, [65535], arrays={
            "A": {"data": [1, 2, 3, 4, 5, 37], "element_type": "u8"}}, module=module).return_value, 37)
        self.assertEqual(run_uir(row, arrays={
            "A": {"data": [1] * 6, "element_type": "u16"},
            "B": {"data": [2, 3, 5, 7, 11, 41], "element_type": "u8"}}, module=module).return_value, 41)
        # Signature collection deliberately cannot resolve sizeof(call()).
        with self.assertRaises(SemanticError):
            lower_source_to_uir("""uint32_t width() { return 3; }
                uint8_t invalid(uint8_t A[sizeof(width())]) { return A[0]; }""")

    def test_inferred_initializer_can_size_an_element_but_not_its_incomplete_array(self):
        module = self.lower("""uint32_t sizes() {
            uint32_t inferred[] = {sizeof(inferred[0])};
            uint32_t explicit_size[2] = {sizeof(explicit_size)};
            return inferred[0] + explicit_size[0];
        }""")
        self.assertEqual(module.functions[0].local_arrays["sizes$inferred"]["size"], 1)
        self.assertEqual(run_uir(module.functions[0], module=module).return_value, 12)
        with self.assertRaisesRegex(SemanticError, "complete array"):
            lower_source_to_uir("uint32_t sizes() { uint32_t A[] = {sizeof(A)}; return 0; }")

    def test_dimensions_must_be_positive_constants_with_a_u32_product(self):
        for dimensions in ("[0][2]", "[2][0]", "[2][3][0]"):
            with self.subTest(dimensions=dimensions), self.assertRaisesRegex(SemanticError, "positive"):
                lower_source_to_uir(f"uint8_t size() {{ uint8_t A{dimensions}; return 0; }}")
        for dimensions in ("[65536][65536]", "[1][4294967296]"):
            with self.subTest(dimensions=dimensions), self.assertRaisesRegex(SemanticError, "u32 address limit"):
                lower_source_to_uir(f"uint8_t size(uint8_t A{dimensions}) {{ return 0; }}")
        module = self.lower("uint8_t limit(uint8_t A[1][4294967295]) { return 0; }")
        self.assertEqual(str(module.functions[0].params[0].type), "u8[4294967295]")
        for dimensions in ("[][3]", "[2][]", "[2][n]", "[2][-1]"):
            with self.subTest(dimensions=dimensions), self.assertRaises(SemanticError):
                lower_source_to_uir(f"uint8_t size(uint8_t n) {{ uint8_t A{dimensions}; return 0; }}")

    def test_invalid_constant_expressions_and_incomplete_inference_are_rejected(self):
        declarations = (
            "uint8_t A[] = {}", "uint8_t A[][2] = {}", "uint8_t A[2][] = {{1}}",
            "uint8_t A[1 / 0]", "uint8_t A[3 % 0]", "uint8_t A[1 << -1]",
            "uint8_t A[1 << 32]", "uint8_t A[(uint8_t)1 << 8]",
            "uint8_t A[2 - 2]", "uint8_t A[65536][65536]",
            "uint8_t A[sizeof(uint8_t[])]", "uint8_t A[sizeof(uint32_t[1073741824])]",
        )
        for declaration in declarations:
            with self.subTest(declaration=declaration), self.assertRaises(SemanticError):
                lower_source_to_uir(f"uint8_t invalid() {{ {declaration}; return 0; }}")
        with self.assertRaisesRegex(SemanticError, "constant"):
            lower_source_to_uir("""uint32_t extent() { return 3; }
                uint8_t invalid() { uint8_t A[extent()]; return 0; }""")


if __name__ == "__main__":
    unittest.main()
