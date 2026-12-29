"""Strict backward slices of generated synchronous µglIR communication control.

Generated definitions are expanded per physical instance. Arithmetic cells and
payload storage are omitted only when they cannot influence a requested seed.
This module supplies a transition relation, not an environment or a proof.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable, Iterable, Mapping
import re

from uhls.backend.hls.lib import parse_component_spec
from uhls.backend.hls.uglir.model import UGLIRDesign, generated_module_catalog
from uhls.backend.hls.uglir.validate import validate_uglir_for_rtl


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple["Expr", ...] = ()
    value: int | str | None = None

    @property
    def dependencies(self) -> frozenset[str]:
        if self.op == "name":
            return frozenset((self.value,))
        return frozenset().union(*(arg.dependencies for arg in self.args))

    def render(self, resolve: Callable[[str], str]) -> str:
        if self.op == "number":
            return str(self.value)
        if self.op == "name":
            return resolve(self.value)
        args = [arg.render(resolve) for arg in self.args]
        if self.op == "?:":
            return f"(({args[0]}) -> ({args[1]}) : ({args[2]}))"
        if self.op == "!":
            return f"!({args[0]})"
        if self.op == "neg":
            return f"(-({args[0]}))"
        return f"({args[0]} {self.op} {args[1]})"

    def evaluate(self, values: Mapping[str, int]) -> int:
        if self.op == "number":
            return self.value
        if self.op == "name":
            return values[self.value]
        a = self.args[0].evaluate(values)
        if self.op == "?:":
            return self.args[1 if a else 2].evaluate(values)
        if self.op == "!":
            return int(not a)
        if self.op == "neg":
            return _int32(-a)
        b = self.args[1].evaluate(values)
        result = {"+": lambda: a + b, "-": lambda: a - b, "&": lambda: a & b,
                "|": lambda: a | b, "&&": lambda: int(bool(a) and bool(b)),
                "||": lambda: int(bool(a) or bool(b)), "==": lambda: int(a == b),
                "!=": lambda: int(a != b), "<": lambda: int(a < b), "<=": lambda: int(a <= b),
                ">": lambda: int(a > b), ">=": lambda: int(a >= b)}[self.op]()
        return _int32(result)


def _int32(value):
    bits = value & 0xFFFFFFFF
    return bits - 2**32 if bits >= 2**31 else bits


@dataclass(frozen=True)
class ControlRegister:
    width: int
    reset: int
    update: Expr
    enable: Expr | None


@dataclass(frozen=True)
class ControlSlice:
    registers: dict[str, ControlRegister]
    nets: dict[str, Expr]
    inputs: dict[str, int]
    roots: dict[str, str]
    widths: dict[str, int]
    ranges: dict[str, tuple[int, int]] = field(default_factory=dict)

    def signal(self, name: str) -> str:
        return self.roots.get(name, name)


@dataclass(frozen=True)
class PrimitiveControlModel:
    """One validated combinational primitive operation, with actual port names."""

    operation: str
    operands: tuple[str, str]
    result: str
    selector: str | None = None
    opcode: int | None = None


@dataclass(frozen=True)
class _Type:
    width: int
    signed: bool = False


@dataclass(frozen=True)
class _Raw:
    op: str
    args: tuple["_Raw", ...] = ()
    value: int | str | None = None
    literal_type: _Type | None = None

    @property
    def dependencies(self):
        return frozenset((self.value,)) if self.op == "name" else frozenset().union(*(a.dependencies for a in self.args))


_TOKEN = re.compile(r"\s*(?:(\d+(?::[iu][1-9][0-9]*)?)|([A-Za-z_][A-Za-z_0-9$]*)|(&&|\|\||==|!=|<=|>=|[!+\-&|<>()?:\[\]]))")
_PRECEDENCE = {"||": 1, "&&": 2, "|": 3, "&": 4, "==": 5, "!=": 5,
               "<": 6, "<=": 6, ">": 6, ">=": 6, "+": 7, "-": 7}


def _parse(text: str, resolve: Callable[[str], str]) -> _Raw:
    text = text.strip()
    tokens, position = [], 0
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise ValueError(f"unsupported communication-control expression: {text!r}")
        tokens.append(next(value for value in match.groups() if value is not None))
        position = match.end()
    tokens.append("<end>")
    index = 0

    def expression(minimum=0):
        nonlocal index
        token = tokens[index]
        index += 1
        if token in {"!", "-"}:
            left = _Raw("!" if token == "!" else "neg", (expression(8),))
        elif token == "(":
            left = expression()
            if tokens[index] != ")":
                raise ValueError(f"unbalanced communication-control expression: {text!r}")
            index += 1
        elif token in {"true", "false"}:
            left = _Raw("number", value=int(token == "true"), literal_type=_Type(1))
        elif token[0:1].isdigit():
            value, separator, type_name = token.partition(":")
            kind = _Type(int(type_name[1:]), type_name[0] == "i") if separator else _Type(32, True)
            if kind.width > 32 or int(value) >= 2**kind.width:
                raise ValueError(f"control literal is outside its supported bit width: {token}")
            left = _Raw("number", value=int(value), literal_type=kind)
        elif re.fullmatch(r"[A-Za-z_][A-Za-z_0-9$]*", token):
            left = _Raw("name", value=resolve(token))
        else:
            raise ValueError(f"unsupported communication-control expression: {text!r}")
        if tokens[index] == "[":
            # The allocator's Boolean result adapter is a real low-bit slice,
            # not a nonzero test. Keep that distinction and its unsigned width.
            if tokens[index:index + 5] != ["[", "0", ":", "0", "]"]:
                raise ValueError(f"unsupported communication-control bit slice: {text!r}")
            index += 5
            left = _Raw("lowbit", (left,))
        while tokens[index] in _PRECEDENCE and _PRECEDENCE[tokens[index]] >= minimum:
            operator = tokens[index]
            index += 1
            left = _Raw(operator, (left, expression(_PRECEDENCE[operator] + 1)))
        if minimum == 0 and tokens[index] == "?":
            index += 1
            yes = expression()
            if tokens[index] != ":":
                raise ValueError(f"malformed conditional control expression: {text!r}")
            index += 1
            left = _Raw("?:", (left, yes, expression()))
        return left

    result = expression()
    if tokens[index] != "<end>":
        raise ValueError(f"unsupported communication-control expression: {text!r}")
    return result


def _kind(node, types):
    if node.op == "number":
        return node.literal_type
    if node.op == "name":
        kind = types.get(node.value)
        if kind is None:
            raise ValueError(f"communication control reaches a noninteger signal '{node.value}'")
        return kind
    if node.op in {"!", "lowbit", "&&", "||", "==", "!=", "<", "<=", ">", ">="}:
        return _Type(1)
    children = node.args[1:] if node.op == "?:" else node.args
    kinds = [_kind(arg, types) for arg in children]
    return _Type(max(k.width for k in kinds), all(k.signed for k in kinds))


def _number(value):
    return Expr("number", value=value)


def _binary(op, a, b):
    return Expr(op, (a, b))


def _mask(value, width):
    # SPIN arithmetic uses a signed 32-bit int. The mask for smaller vectors
    # gives an exact nonnegative bit pattern; width32 is normalized separately.
    return _binary("&", value, _number((1 << width) - 1)) if width < 32 else value


def _signed(value, width):
    if width == 32:
        return value
    return Expr("?:", (_binary(">=", value, _number(1 << (width - 1))),
                       _binary("-", value, _number(1 << width)), value))


def _compile(node, types, context=None):
    """Apply Verilog expression widths before rendering into SPIN integers."""
    natural = _kind(node, types)
    effective = _Type(max(natural.width, context.width), context.signed) if context else natural
    op = node.op
    if op in {"number", "name"}:
        value = _number(node.value) if op == "number" else Expr("name", value=node.value)
        if natural.width == 32 and op == "number" and node.value >= 2**31:
            value = _number(node.value - 2**32)
        if effective.signed and natural.signed and natural.width < effective.width:
            value = _signed(value, natural.width)
        return _mask(value, effective.width)
    if op == "!":
        return Expr("!", (_compile(node.args[0], types),))
    if op == "lowbit":
        return _mask(_compile(node.args[0], types), 1)
    if op in {"&&", "||"}:
        return _binary(op, *(_compile(arg, types) for arg in node.args))
    if op in {"==", "!=", "<", "<=", ">", ">="}:
        kinds = [_kind(arg, types) for arg in node.args]
        common = _Type(max(k.width for k in kinds), all(k.signed for k in kinds))
        a, b = (_compile(arg, types, common) for arg in node.args)
        if common.signed:
            a, b = _signed(a, common.width), _signed(b, common.width)
        comparison = _binary(op, a, b)
        if common.width == 32 and not common.signed and op not in {"==", "!="}:
            same_sign = _binary("==", _binary("<", a, _number(0)), _binary("<", b, _number(0)))
            different = _binary(">=" if op in {"<", "<="} else "<", a, _number(0))
            comparison = Expr("?:", (same_sign, comparison, different))
        return comparison
    if op == "?:":
        result = Expr("?:", (_compile(node.args[0], types),
                              _compile(node.args[1], types, effective), _compile(node.args[2], types, effective)))
    elif op == "neg":
        result = Expr("neg", (_compile(node.args[0], types, effective),))
    else:
        result = _binary(op, *(_compile(arg, types, effective) for arg in node.args))
    return _mask(result, effective.width)


def _assignment(node, types, target):
    # The destination supplies width, while expression operands determine
    # signedness. Assigning a signed one-bit value to u2 still sign-extends it.
    context = _Type(target.width, _kind(node, types).signed)
    return _mask(_compile(node, types, context), target.width)


def _fold(node, constants, types):
    if node.op == "name" and node.value in constants:
        return _Raw("number", value=constants[node.value], literal_type=types[node.value])
    if not node.args:
        return node
    kind = _kind(node, types)
    args = tuple(_fold(arg, constants, types) for arg in node.args)
    candidate = _Raw(node.op, args)
    # Do not eagerly evaluate a narrow arithmetic subexpression: its parent
    # or assignment context can widen it before arithmetic in Verilog.
    if node.op == "?:":
        if args[1].op == "number" and args[2].op == "number":
            yes = _compile(args[1], types, kind).evaluate({}) & ((1 << kind.width) - 1)
            no = _compile(args[2], types, kind).evaluate({}) & ((1 << kind.width) - 1)
            if yes == no:
                return _Raw("number", value=yes, literal_type=kind)
        if args[1] == args[2] and _kind(args[1], types) == kind:
            return args[1]
        if not args[0].dependencies:
            condition = _compile(args[0], types).evaluate({})
            selected = args[1 if condition else 2]
            if _kind(selected, types) == kind:
                return selected
    return candidate


def extract_control(design: UGLIRDesign, seeds: Iterable[str], allowed_inputs: Iterable[str], *,
                    primitive_models: Mapping[tuple[str, str], PrimitiveControlModel] | None = None,
                    bounded_registers: Mapping[tuple[str, str], int] | None = None) -> ControlSlice:
    """Extract exact selected control, rejecting unknown influences or clocks.

    Only explicitly allowed root inputs may remain nondeterministic. Wider
    selector registers are admitted only when reset and every update prove the
    same constant, or when an explicitly checked induction range is supplied.
    The latter keeps the original width and emits range proof obligations; it
    never truncates state or assumes a range by excluding executions. Only
    explicitly validated primitive models may cross an opaque HDL boundary.
    """
    validate_uglir_for_rtl(design)
    catalog = generated_module_catalog(design)
    types, drivers, states, roots, external, opaque = {}, {}, {}, {}, set(), set()
    primitive_models = primitive_models or {}
    bounded_registers = bounded_registers or {}
    bounds, selectors = {}, []

    def visit(module, path, ports):
        def name(local):
            return ports.get(local, path + "::" + local)
        local_types = {p.name: p.type for p in (*module.inputs, *module.outputs)}
        local_types.update({r.id: r.value for r in module.resources if r.kind in {"net", "reg", "mux", "mem"}})
        local_types.update({c.name: c.type for c in module.constants})
        enums = {}
        for mux in module.muxes:
            keys = tuple(case.key for case in mux.cases)
            if mux.select in enums and tuple(enums[mux.select]) != keys:
                raise ValueError("control extraction requires consistent shared mux selector encodings")
            enums[mux.select] = {key: index for index, key in enumerate(keys)}
        for local, value in local_types.items():
            match = re.fullmatch(r"([iu])([1-9][0-9]*)", value)
            # The RTL emitter represents one-bit i1 signals as unsigned wires;
            # signedness on explicitly typed literals remains independent.
            types[name(local)] = _Type(int(match[2]), match[1] == "i" and int(match[2]) > 1) if match else None
            if value == "ctrl" and local in enums:
                types[name(local)] = _Type(max(1, (len(enums[local]) - 1).bit_length()))
            if (module.name, local) in bounded_registers:
                upper = bounded_registers[module.name, local]
                if isinstance(upper, bool) or not isinstance(upper, int) or not 0 <= upper < 2**30:
                    raise ValueError("bounded control registers require a finite nonnegative range below 2**30")
                bounds[name(local)] = upper
        if path == "root":
            roots.update({local: name(local) for local in local_types})
            external.update(name(port.name) for port in module.inputs)
        for assign in module.assigns:
            if name(assign.target) in drivers:
                raise ValueError(f"control extraction found multiple drivers for '{name(assign.target)}'")
            expr = assign.expr
            if assign.target in enums:
                width = types[name(assign.target)].width
                expr = re.sub(r"\b[A-Za-z_][\w$]*\b", lambda m: (
                    f"{enums[assign.target][m[0]]}:u{width}" if m[0] in enums[assign.target] else m[0]), expr)
            drivers[name(assign.target)] = (expr, name)
        for mux in module.muxes:
            width = types[name(mux.select)].width
            expression = mux.cases[-1].source
            for case in reversed(mux.cases[:-1]):
                expression = f"({mux.select} == {enums[mux.select][case.key]}:u{width}) ? {case.source} : ({expression})"
            if name(mux.name) in drivers:
                raise ValueError(f"control extraction found multiple drivers for '{name(mux.name)}'")
            drivers[name(mux.name)] = (expression, name)
        for constant in module.constants:
            literal = str(constant.value)
            if types[name(constant.name)] is not None and types[name(constant.name)].width == 1:
                # Width-one localparams also omit a declaration type in RTL;
                # their initializer determines the actual width/signedness.
                types[name(constant.name)] = _kind(_parse(literal, name), types)
            drivers[name(constant.name)] = (literal, name)
        for block in module.seq_blocks:
            resets = {update.target: update for update in block.reset_updates}
            updates = {update.target: update for update in block.updates}
            for target in sorted(resets.keys() | updates.keys()):
                if name(target) in states:
                    raise ValueError(f"control extraction found duplicate register '{name(target)}'")
                states[name(target)] = (updates.get(target), resets.get(target), name(block.clock),
                                       name(block.reset) if block.reset else None, name)
        attached = {}
        for attachment in module.attachments:
            attached.setdefault(attachment.instance, {})[attachment.port] = name(attachment.signal)
        for resource in module.resources:
            if resource.kind != "inst":
                continue
            component, parameters = parse_component_spec(resource.value)
            if component in catalog:
                if parameters:
                    raise ValueError("generated control instances cannot override parameters")
                visit(catalog[component], path + "::" + resource.id, attached.get(resource.id, {}))
            else:
                opaque.update(attached.get(resource.id, {}).values())
                model = primitive_models.get((module.name, resource.id))
                if model is not None:
                    primitive_ports = attached.get(resource.id, {})
                    if model.operation not in {"add", "lt"}:
                        raise ValueError("control primitive expansion supports only validated add/lt operations")
                    required = (*model.operands, model.result, *((model.selector,) if model.selector else ()))
                    if any(port not in primitive_ports for port in required):
                        raise ValueError(f"control primitive '{resource.id}' has missing port bindings")
                    target = primitive_ports[model.result]
                    if target in drivers or target in states:
                        raise ValueError(f"control primitive '{resource.id}' has a multiply driven result")
                    # Parse port names locally; resolving them uses the actual
                    # generated attachments, including every operand mux.
                    operator = "+" if model.operation == "add" else "<"
                    drivers[target] = (f"{model.operands[0]} {operator} {model.operands[1]}", primitive_ports.__getitem__)
                    if model.selector:
                        selectors.append((primitive_ports[model.selector], model.opcode))

    visit(design, "root", {})
    if any(name not in states for name in bounds):
        raise ValueError("bounded control ranges may describe only physical registers")
    if len(bounds) != len(bounded_registers):
        # A generated definition can be instantiated more than once, but this
        # profile supplies ranges only for the dedicated consumer instance.
        raise ValueError("bounded control register declarations must identify one physical instance each")
    allowed = {roots.get(name, name) for name in allowed_inputs}
    if not allowed <= external:
        raise ValueError("allowed control inputs must name root input ports")
    selected = sorted({roots.get(name, name) for name in seeds})
    if not selected:
        raise ValueError("communication control extraction requires at least one seed")
    parsed, register_data, requested = {}, {}, set()

    def discover(name):
        if name in requested:
            return
        requested.add(name)
        if name not in types:
            raise ValueError(f"unknown communication control seed/dependency '{name}'")
        dependencies = set()
        if name in drivers:
            text, resolve = drivers[name]
            parsed[name] = _parse(text, resolve)
            dependencies.update(parsed[name].dependencies)
        elif name in states:
            update, reset, clock, reset_signal, resolve = states[name]
            if clock != roots.get("clk") or reset_signal != roots.get("rst"):
                raise ValueError(f"control register '{name}' requires the common clk/rst domain")
            if reset is None or reset.enable is not None:
                raise ValueError(f"control register '{name}' requires an unconditional reset value")
            reset_expr = _parse(reset.value, resolve)
            update_expr = _parse(update.value, resolve) if update else _Raw("name", value=name)
            enable_expr = _parse(update.enable, resolve) if update and update.enable else None
            register_data[name] = (reset_expr, update_expr, enable_expr)
            for expression in (reset_expr, update_expr, enable_expr):
                if expression is not None:
                    dependencies.update(expression.dependencies)
        for dependency in sorted(dependencies):
            discover(dependency)

    for name in selected:
        discover(name)
    for name, _ in selectors:
        discover(name)
    constants = {}
    changed = True
    while changed:
        changed = False
        for name, expression in parsed.items():
            folded = _fold(expression, constants, types)
            if not folded.dependencies and name not in constants:
                kind = types[name]
                if kind is None:
                    continue
                constants[name] = _assignment(folded, types, kind).evaluate({}) & ((1 << kind.width) - 1)
                changed = True
        for name, (reset, update, enable) in register_data.items():
            if name in constants:
                continue
            reset = _fold(reset, constants, types)
            if reset.dependencies:
                continue
            kind = types[name]
            if kind is None:
                raise ValueError(f"control state '{name}' requires an integer type")
            value = _assignment(reset, types, kind).evaluate({}) & ((1 << kind.width) - 1)
            candidate = _fold(update, {**constants, name: value}, types)
            gate = _fold(enable, constants, types) if enable else None
            if ((gate is not None and not gate.dependencies and _compile(gate, types).evaluate({}) == 0)
                    or (not candidate.dependencies and (_assignment(candidate, types, kind).evaluate({}) & ((1 << kind.width) - 1)) == value)):
                constants[name] = value
                changed = True
    # Captured memory object selectors can reset to zero and later capture a
    # different fixed object index. They are finite state, not reset-preserved
    # constants. Infer only this exact constant-reset/constant-update case;
    # retain the original width, update enable and transition relation, and
    # assert the resulting range rather than narrowing or assuming it.
    for name, (reset, update, _enable) in register_data.items():
        kind = types[name]
        if name in constants or name in bounds or kind is None or kind.width != 32:
            continue
        initial, following = _fold(reset, constants, types), _fold(update, constants, types)
        if initial.dependencies or following.dependencies:
            continue
        values = [(_assignment(value, types, kind).evaluate({}) & 0xFFFFFFFF)
                  for value in (initial, following)]
        if all(value < 2**30 for value in values):
            bounds[name] = max(values)
    for name, expected in selectors:
        if constants.get(name) != expected:
            raise ValueError(f"control primitive selector '{name}' is not the selected constant opcode {expected}")
    registers, nets, inputs, widths, ranges = {}, {}, {}, {}, {}
    visiting, retained = set(), set()
    pending_registers = []

    def retain(name):
        if name in retained:
            return
        if name in visiting:
            raise ValueError(f"combinational cycle in communication control at '{name}'")
        kind = types.get(name)
        if kind is None or kind.width > 32:
            raise ValueError(f"unsupported communication control type for '{name}'")
        if name in constants:
            value = constants[name]
            if value >= 2**30:
                raise ValueError(f"wide control constant '{name}' exceeds the supported SPIN integer range")
            widths[name] = min(kind.width, max(1, value.bit_length()))
            nets[name] = _number(value)
            retained.add(name)
            return
        wide = kind.width > 30 or (kind.signed and kind.width != 1)
        if wide and not (kind.width == 32 and (name in bounds or name in parsed)):
            raise ValueError(f"control signal '{name}' requires an unsigned width of at most 30 bits or a proven constant")
        widths[name] = kind.width
        if name in register_data:
            # Defer update cones: state is a graph input during combinational
            # evaluation, even when the initial seed itself is next_state.
            retained.add(name)
            pending_registers.append(name)
            if name in bounds:
                ranges[name] = (0, bounds[name])
        elif name in parsed:
            visiting.add(name)
            expression = _fold(parsed[name], constants, types)
            for dependency in sorted(expression.dependencies):
                retain(dependency)
            nets[name] = _assignment(expression, types, kind)
            if wide:
                lower, upper = _expression_range(nets[name], lambda dep: ranges.get(dep, (0, (1 << widths[dep]) - 1)))
                if not 0 <= lower <= upper < 2**30:
                    raise ValueError(f"wide control expression '{name}' has no nonnegative bounded range")
                ranges[name] = (lower, upper)
            visiting.remove(name)
            retained.add(name)
        elif name in allowed:
            inputs[name] = kind.width
            retained.add(name)
        elif name in external:
            raise ValueError(f"communication control depends on undeclared external/datapath input '{name}'")
        elif name in opaque:
            raise ValueError(f"communication control depends on opaque primitive output '{name}'")
        else:
            raise ValueError(f"communication control has an undriven or unsupported dependency '{name}'")

    for name in selected:
        retain(name)
    index = 0
    while index < len(pending_registers):
        name = pending_registers[index]
        index += 1
        kind = types[name]
        reset, update, enable = (_fold(expr, constants, types) if expr is not None else None
                                 for expr in register_data[name])
        if reset.dependencies:
            raise ValueError(f"control register '{name}' requires a constant reset")
        for expression in (update, enable):
            if expression is not None:
                for dependency in sorted(expression.dependencies):
                    retain(dependency)
        reset_value = _assignment(reset, types, kind).evaluate({}) & ((1 << kind.width) - 1)
        registers[name] = ControlRegister(kind.width, reset_value, _assignment(update, types, kind),
                                          _compile(enable, types) if enable is not None else None)
    return ControlSlice(registers, nets, inputs, roots, widths, ranges)


def _expression_range(expression: Expr, lookup) -> tuple[int, int]:
    """Conservative arithmetic ranges; never remove a reachable execution."""
    if expression.op == "number":
        return expression.value, expression.value
    if expression.op == "name":
        return lookup(expression.value)
    a, b = _expression_range(expression.args[0], lookup)
    if expression.op == "!":
        return (1, 1) if a == b == 0 else (0, 0) if a > 0 or b < 0 else (0, 1)
    if expression.op == "neg":
        return -b, -a
    if expression.op == "?:":
        yes, no = (_expression_range(arg, lookup) for arg in expression.args[1:])
        if a == b == 0:
            return no
        if a > 0 or b < 0:
            return yes
        return min(yes[0], no[0]), max(yes[1], no[1])
    c, d = _expression_range(expression.args[1], lookup)
    if expression.op == "+":
        return a + c, b + d
    if expression.op == "-":
        return a - d, b - c
    if expression.op == "&" and min(a, c) >= 0:
        return 0, min(b, d)
    if expression.op == "|" and min(a, c) >= 0:
        return 0, (1 << max(b, d).bit_length()) - 1
    if expression.op in {"&&", "||", "==", "!=", "<", "<=", ">", ">="}:
        if expression.op == "<" and (b < c or a >= d):
            return (1, 1) if b < c else (0, 0)
        if expression.op == ">=" and (a >= d or b < c):
            return (1, 1) if a >= d else (0, 0)
        if expression.op == "==" and (b < c or d < a):
            return 0, 0
        return 0, 1
    raise ValueError("wide control arithmetic lacks a supported finite range proof")
