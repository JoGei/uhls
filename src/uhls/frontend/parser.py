"""Recursive-descent parser for the small µC language."""

from __future__ import annotations

from dataclasses import dataclass

from . import ast
from .lexer import STREAM_TYPE_KEYWORDS, Token, tokenize

_TYPE_KEYWORDS = {
    "bool",
    "int8_t",
    "int16_t",
    "int32_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
}
_TYPE_KEYWORDS.update(STREAM_TYPE_KEYWORDS)

_UNARY_OPS = {"-", "~", "!"}
_BINARY_PRECEDENCE = [
    {"|"},
    {"^"},
    {"&"},
    {"==", "!="},
    {"<", "<=", ">", ">="},
    {"<<", ">>"},
    {"+", "-"},
    {"*", "/", "%"},
]


class ParseError(ValueError):
    """Raised when the source does not match the supported grammar."""


@dataclass
class Parser:
    """Token-stream parser."""

    tokens: list[Token]
    index: int = 0

    def parse_program(self) -> ast.Program:
        functions: list[ast.FunctionDef] = []
        while self.peek().kind != "EOF":
            functions.append(self.parse_function())
        return ast.Program(functions)

    def parse_function(self) -> ast.FunctionDef:
        return_type = self.parse_type()
        name = self.expect("IDENT").text
        self.expect("(")
        params: list[ast.Param] = []
        if self.peek().kind != ")":
            if self.peek().kind == "void" and self.peek(1).kind == ")":
                self.advance()
            else:
                while True:
                    param_type = self.parse_type()
                    param_name = self.expect("IDENT").text
                    param_type = self.parse_array_dimensions(param_type)
                    params.append(ast.Param(param_name, param_type))
                    if not self.match(","):
                        break
        self.expect(")")
        body = self.parse_block()
        return ast.FunctionDef(name, return_type, params, body)

    def parse_block(self) -> ast.Block:
        self.expect("{")
        statements: list[ast.Stmt] = []
        while self.peek().kind != "}":
            statements.append(self.parse_statement())
        self.expect("}")
        return ast.Block(statements)

    def parse_statement(self) -> ast.Stmt:
        token = self.peek()
        if token.kind in _TYPE_KEYWORDS:
            statement = self.parse_declaration()
            self.expect(";")
            return statement
        if token.kind == "if":
            return self.parse_if()
        if token.kind == "for":
            return self.parse_for()
        if token.kind == "return":
            self.advance()
            value = self.parse_expression()
            self.expect(";")
            return ast.Return(value)
        if token.kind == "{":
            return self.parse_block()

        if token.kind == "IDENT" and self.peek(1).kind in {"=", "["}:
            statement = self.parse_assignment()
            self.expect(";")
            return statement

        expr = self.parse_expression()
        self.expect(";")
        return ast.ExprStmt(expr)

    def parse_declaration(self) -> ast.Decl:
        type_ref = self.parse_type()
        name = self.expect("IDENT").text
        type_ref = self.parse_array_dimensions(type_ref)
        init = None
        if self.match("="):
            if type_ref.is_array and self.peek().kind == "{":
                init = self.parse_array_literal()
            else:
                init = self.parse_expression()
        return ast.Decl(name, type_ref, init)

    def parse_array_dimensions(self, type_ref: ast.TypeRef) -> ast.TypeRef:
        dimensions: list[int | ast.Expr | None] = []
        while self.match("["):
            value = None if self.peek().kind == "]" else self.parse_expression()
            dimensions.append(value.value if isinstance(value, ast.IntegerLiteral) else value)
            self.expect("]")
        if not dimensions:
            return type_ref
        return ast.TypeRef(type_ref.name, dimensions[0], tuple(dimensions[1:]), dimensions[0] is None)

    def parse_indices(self) -> tuple[ast.Expr, ...]:
        indices: list[ast.Expr] = []
        while self.match("["):
            indices.append(self.parse_expression())
            self.expect("]")
        return tuple(indices)

    def parse_assignment(self) -> ast.Assign | ast.ArrayAssign:
        name = self.expect("IDENT").text
        if self.match("++"):
            return ast.Assign(name, ast.BinaryExpr("+", ast.VarRef(name), ast.IntegerLiteral(1)))
        if self.match("--"):
            return ast.Assign(name, ast.BinaryExpr("-", ast.VarRef(name), ast.IntegerLiteral(1)))
        indices = self.parse_indices()
        if indices:
            self.expect("=")
            value = self.parse_expression()
            return ast.ArrayAssign(name, indices[0], value, indices[1:])
        self.expect("=")
        value = self.parse_expression()
        return ast.Assign(name, value)

    def parse_if(self) -> ast.If:
        self.expect("if")
        self.expect("(")
        condition = self.parse_expression()
        self.expect(")")
        then_branch = self.parse_block()
        else_branch = self.parse_block() if self.match("else") else None
        return ast.If(condition, then_branch, else_branch)

    def parse_for(self) -> ast.For:
        self.expect("for")
        self.expect("(")
        init = self.parse_assignment()
        self.expect(";")
        condition = self.parse_expression()
        self.expect(";")
        step = self.parse_assignment()
        self.expect(")")
        body = self.parse_block()
        return ast.For(init, condition, step, body)

    def parse_expression(self) -> ast.Expr:
        return self.parse_binary_level(0)

    def parse_binary_level(self, level: int) -> ast.Expr:
        if level == len(_BINARY_PRECEDENCE):
            return self.parse_unary()

        expr = self.parse_binary_level(level + 1)
        while self.peek().kind in _BINARY_PRECEDENCE[level]:
            op = self.advance().kind
            rhs = self.parse_binary_level(level + 1)
            expr = ast.BinaryExpr(op, expr, rhs)
        return expr

    def parse_unary(self) -> ast.Expr:
        if self.match("sizeof"):
            if self.peek().kind == "(" and self._starts_type(self.index + 1):
                self.advance()
                operand = self.parse_array_dimensions(self.parse_type())
                self.expect(")")
                return ast.SizeofExpr(operand)
            return ast.SizeofExpr(self.parse_unary())
        if self.peek().kind in _UNARY_OPS:
            return ast.UnaryExpr(self.advance().kind, self.parse_unary())
        if self._is_cast():
            self.expect("(")
            cast_type = self.parse_type()
            self.expect(")")
            return ast.CastExpr(cast_type, self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> ast.Expr:
        token = self.peek()
        if token.kind == "INT":
            return ast.IntegerLiteral(int(self.advance().text, 0))
        if token.kind == "STRING":
            return ast.StringLiteral(self.advance().text)
        if token.kind == "true":
            self.advance()
            return ast.BoolLiteral(True)
        if token.kind == "false":
            self.advance()
            return ast.BoolLiteral(False)
        if token.kind == "IDENT":
            name = self.advance().text
            if self.match("("):
                args: list[ast.Expr] = []
                if self.peek().kind != ")":
                    while True:
                        args.append(self.parse_expression())
                        if not self.match(","):
                            break
                self.expect(")")
                return ast.CallExpr(name, args)
            indices = self.parse_indices()
            if indices:
                return ast.ArrayRef(name, indices[0], indices[1:])
            return ast.VarRef(name)
        if token.kind == "(":
            self.advance()
            expr = self.parse_expression()
            self.expect(")")
            return expr
        raise ParseError(f"unexpected token {token.kind!r} at offset {token.position}")

    def parse_array_literal(self) -> ast.ArrayLiteral:
        self.expect("{")
        elements: list[ast.Expr] = []
        if self.peek().kind != "}":
            while True:
                elements.append(self.parse_array_literal() if self.peek().kind == "{" else self.parse_expression())
                if not self.match(",") or self.peek().kind == "}":
                    break
        self.expect("}")
        return ast.ArrayLiteral(elements)

    def parse_type(self) -> ast.TypeRef:
        while self.match("const"):
            pass
        token = self.peek()
        if token.kind not in _TYPE_KEYWORDS:
            raise ParseError(f"expected type keyword at offset {token.position}")
        self.advance()
        return ast.TypeRef(token.text)

    def peek(self, offset: int = 0) -> Token:
        return self.tokens[self.index + offset]

    def advance(self) -> Token:
        token = self.tokens[self.index]
        self.index += 1
        return token

    def expect(self, kind: str) -> Token:
        token = self.peek()
        if token.kind != kind:
            raise ParseError(f"expected {kind!r} at offset {token.position}, got {token.kind!r}")
        return self.advance()

    def match(self, kind: str) -> bool:
        if self.peek().kind != kind:
            return False
        self.advance()
        return True

    def _is_cast(self) -> bool:
        if self.peek().kind != "(":
            return False
        index = self.index + 1
        while self.tokens[index].kind == "const":
            index += 1
        if self.tokens[index].kind not in _TYPE_KEYWORDS:
            return False
        return self.tokens[index + 1].kind == ")"

    def _starts_type(self, index: int) -> bool:
        while self.tokens[index].kind == "const":
            index += 1
        return self.tokens[index].kind in _TYPE_KEYWORDS


def parse_program(source: str) -> ast.Program:
    """Parse one full µC translation unit."""
    return Parser(tokenize(source)).parse_program()
