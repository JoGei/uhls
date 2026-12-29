"""Cooperative µIR execution with bounded FIFOs and explicit fork/join tasks.

Steps are committed IR operations, not hardware clock cycles. Scalar operations,
memory accesses, phi resolution, and terminators use the ordinary µIR engine.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from uhls.middleend.uir import ArrayType, Function, Module, StreamType, normalize_type, verify_module
from uhls.middleend.uir.streams import resolve_stream_endpoint
from uhls.middleend.uir.types import normalize_scalar_type

from .eval import normalize_int
from .memory import ArrayMemory
from .runtime import ExecutionResult, ExecutionState, InterpreterError


@dataclass(frozen=True)
class StreamEndpoint:
    fifo: "StreamFIFO"
    direction: str

    @property
    def type(self) -> StreamType:
        return StreamType(self.direction, self.fifo.element_type)


class StreamFIFO:
    """Finite reference FIFO; bind its reader/writer to stream parameters."""

    def __init__(self, element_type: str, depth: int, values: Sequence[int] = ()) -> None:
        if type(depth) is not int or depth <= 0:
            raise InterpreterError("stream FIFO depth must be a positive integer")
        self.element_type = str(normalize_scalar_type(element_type))
        self.depth = depth
        self._values = deque(normalize_int(value, self.element_type) for value in values)
        if len(self._values) > depth:
            raise InterpreterError("initial stream contents exceed FIFO capacity")
        self.reader = StreamEndpoint(self, "in")
        self.writer = StreamEndpoint(self, "out")
        self.name = "external"
        self.alive = True

    @property
    def values(self) -> tuple[int, ...]:
        return tuple(self._values)


@dataclass
class _Invocation:
    function: Any
    arguments: dict[str, int]
    endpoints: dict[str, StreamEndpoint]
    state: ExecutionState
    activation: "_Activation | None" = None

    @property
    def label(self) -> str:
        return self.activation.label if self.activation else f"posted {self.function.name}"


@dataclass
class _Activation:
    number: int
    function: Any
    state: ExecutionState
    endpoints: dict[str, StreamEndpoint]
    owned: dict[str, StreamFIFO]
    block: str
    index: int = 0
    entering: bool = True
    predecessor: str | None = None
    done: bool = False
    result: int | None = None
    blocked: str = ""
    call: _Invocation | None = None
    tasks: dict[str, _Invocation] = field(default_factory=dict)
    delegated: dict[str, str] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.function.name}#{self.number}"


def requires_cooperation(engine: Any, function: Any, module: Any, seen: set[str] | None = None) -> bool:
    seen = set() if seen is None else seen
    name = engine.adapter.function_name(function)
    if name in seen:
        return False
    seen.add(name)
    if getattr(function, "local_streams", None):
        return True
    if any(isinstance(normalize_type(engine.adapter.parameter_type(p)), StreamType)
           for p in engine.adapter.parameters(function)):
        return True
    for block in engine.adapter.blocks(function).values():
        for op in engine.adapter.body_instructions(block):
            opcode = engine.adapter.opcode(op)
            if opcode in {"pop", "push", "fork", "join"}:
                return True
            if opcode == "call" and module is not None:
                try:
                    callee = engine._lookup_callee(module, engine.adapter.call_callee(op))
                except InterpreterError:
                    continue
                if requires_cooperation(engine, callee, module, seen):
                    return True
    return False


class CooperativeUIR:
    def __init__(self, engine: Any, module: Any, step_limit: int) -> None:
        self.engine = engine
        self.module = module
        self.step_limit = step_limit
        self.activations: list[_Activation] = []
        self.busy: dict[str, _Activation] = {}
        self.pending: list[_Invocation] = []
        self.steps = 0

    def run(self, function: Any, arguments: Any, arrays: Any, *, trace: bool,
            state: ExecutionState | None) -> ExecutionResult:
        if isinstance(function, Function):
            if isinstance(self.module, Module):
                validation = self.module
            elif isinstance(self.module, Mapping):
                validation = Module(list(self.module.values()))
            else:
                validation = Module([function])
            try:
                verify_module(validation)
            except ValueError as exc:
                raise InterpreterError(f"invalid µIR: {exc}") from exc
        if self.engine.call_hook is not None:
            raise InterpreterError("call hooks are unsupported during cooperative stream/task execution")
        state = state or ExecutionState(trace_enabled=trace)
        state.trace_enabled = trace or state.trace_enabled
        state.returned, state.return_value = False, None
        state.pending_params.clear()
        state.memory.initialize(arrays)
        self.steps = state.steps
        root = self._activate(function, arguments, state, {})
        while not root.done:
            progressed = False
            # Fork posts capture arguments without waiting for admission. Oldest
            # pending posts to a free capacity-one callee are admitted fairly.
            for invocation in tuple(self.pending):
                if invocation.function.name not in self.busy:
                    invocation.activation = self._activate(invocation.function, invocation.arguments,
                                                           invocation.state, invocation.endpoints)
                    self.pending.remove(invocation)
                    progressed = True
            # A newly posted child begins on the next scheduling round.
            for activation in tuple(self.activations):
                if not activation.done:
                    progressed = self._advance(activation) or progressed
            if not progressed:
                waits = "; ".join(f"{a.label}: {a.blocked}" for a in self.activations if not a.done)
                raise InterpreterError(f"stream/task deadlock: {waits}")
        state.steps = self.steps
        return ExecutionResult(root.result, state)

    def _activate(self, function: Any, arguments: Any, state: ExecutionState,
                  endpoints: dict[str, StreamEndpoint]) -> _Activation:
        parameters = self.engine.adapter.parameters(function)
        argument_params = [p for p in parameters if not isinstance(normalize_type(p.type), ArrayType)]
        if isinstance(arguments, Mapping):
            values = dict(arguments)
        else:
            supplied = [] if arguments is None else list(arguments)
            if len(supplied) != len(argument_params):
                raise InterpreterError(f"function '{function.name}' expected {len(argument_params)} scalar/endpoint arguments")
            values = {p.name: value for p, value in zip(argument_params, supplied, strict=True)}
        endpoints = dict(endpoints)
        for parameter in parameters:
            type_ = normalize_type(parameter.type)
            if isinstance(type_, ArrayType):
                if not state.memory.has(parameter.name):
                    raise InterpreterError(f"array parameter '{parameter.name}' is not bound in memory")
                continue
            if isinstance(type_, StreamType):
                endpoint = endpoints.get(parameter.name, values.get(parameter.name))
                if not isinstance(endpoint, StreamEndpoint) or endpoint.type != type_ or not endpoint.fifo.alive:
                    raise InterpreterError(f"stream parameter '{parameter.name}' requires a live endpoint of type {type_}")
                endpoints[parameter.name] = endpoint
                continue
            if parameter.name not in values:
                raise InterpreterError(f"missing argument '{parameter.name}'")
            state.bind_scalar(parameter.name, normalize_int(int(values[parameter.name]), type_), type_)
        identities = [(id(endpoint.fifo), endpoint.direction) for endpoint in endpoints.values()]
        if len(set(identities)) != len(identities):
            raise InterpreterError("stream endpoint arguments must not alias the same direction")
        state.memory.initialize(getattr(function, "local_arrays", None))
        number = len(self.activations)
        owned = {}
        for name, spec in getattr(function, "local_streams", {}).items():
            fifo = StreamFIFO(spec["element_type"], spec["depth"])
            fifo.name = f"{function.name}#{number}.{name}"
            owned[name] = fifo
            endpoints[f"{name}.reader"], endpoints[f"{name}.writer"] = fifo.reader, fifo.writer
        blocks = self.engine.adapter.blocks(function)
        activation = _Activation(number, function, state, endpoints, owned,
                                 self.engine.adapter.entry_label(function, blocks))
        self.activations.append(activation)
        self.busy[function.name] = activation
        return activation

    def _commit(self, activation: _Activation, opcode: str, detail: str = "", kind: str = "exec") -> None:
        self.steps += 1
        if self.steps > self.step_limit:
            raise InterpreterError(f"step limit exceeded ({self.step_limit})")
        activation.state.steps = self.steps
        activation.blocked = ""
        if detail:
            activation.state.record(kind, block=f"{activation.label}:{activation.block}", opcode=opcode, detail=detail)

    def _endpoint(self, activation: _Activation, name: str, direction: str) -> StreamEndpoint:
        try:
            resolved = resolve_stream_endpoint(activation.function, name, direction)
        except ValueError as exc:
            raise InterpreterError(str(exc)) from exc
        if resolved is not None:
            name = resolved[0]
        endpoint = activation.endpoints.get(name)
        if endpoint is None or endpoint.direction != direction or not endpoint.fifo.alive:
            raise InterpreterError(f"{activation.label}: invalid {direction} stream endpoint '{name}'")
        if name in activation.delegated:
            raise InterpreterError(f"endpoint '{name}' is delegated until join '{activation.delegated[name]}'")
        return endpoint

    def _post_child(self, parent: _Activation, op: Any) -> _Invocation:
        callee = self.engine._lookup_callee(self.module, op.callee)
        if getattr(op, "arg_count", None) is not None:
            raise InterpreterError("lowered param/call pseudo-ops are unsupported in cooperative execution")
        if len(op.operands) != len(callee.params):
            raise InterpreterError(f"{op.opcode} '{callee.name}' has mismatched argument count")
        values, endpoints = {}, {}
        memory = ArrayMemory()
        for formal, actual in zip(callee.params, op.operands, strict=True):
            type_ = normalize_type(formal.type)
            name = actual if isinstance(actual, str) else getattr(actual, "name", None)
            if isinstance(type_, StreamType):
                endpoint = self._endpoint(parent, name, type_.direction)
                if endpoint.type != type_:
                    raise InterpreterError(f"{op.opcode} '{callee.name}' has mismatched endpoint type")
                endpoints[formal.name] = endpoint
            elif isinstance(type_, ArrayType):
                if not parent.state.memory.has(name):
                    raise InterpreterError(f"array argument '{name}' is not bound in memory")
                memory.arrays[formal.name] = parent.state.memory.arrays[name]
            else:
                values[formal.name] = self.engine._resolve_operand(actual, parent.state)
        child_state = ExecutionState(memory=memory, trace_enabled=parent.state.trace_enabled,
                                     trace=parent.state.trace, stdout=parent.state.stdout,
                                     stream_transfers=parent.state.stream_transfers, steps=self.steps)
        invocation = _Invocation(callee, values, endpoints, child_state)
        self.pending.append(invocation)
        return invocation

    def _advance(self, activation: _Activation) -> bool:
        state, function = activation.state, activation.function
        blocks = self.engine.adapter.blocks(function)
        block = blocks.get(activation.block)
        if block is None:
            raise InterpreterError(f"jump to unknown block '{activation.block}'")
        state.steps, state.current_block, state.predecessor_block = self.steps, activation.block, activation.predecessor
        if activation.entering:
            self.engine.adapter.on_block_entry(self.engine, function, block, state, activation.predecessor)
            activation.entering = False
        body = self.engine.adapter.body_instructions(block)
        if activation.index == len(body):
            op = self.engine.adapter.terminator(block)
            self._commit(activation, op.opcode)
            action = self.engine._execute_terminator(function, block, op, state)
            if action.kind == "jump":
                activation.predecessor, activation.block = activation.block, action.target
                activation.index, activation.entering = 0, True
                return True
            if activation.tasks:
                raise InterpreterError(f"{activation.label} returned with unjoined tasks")
            residual = [f"{name}={len(fifo._values)}/{fifo.depth}" for name, fifo in activation.owned.items() if fifo._values]
            if residual:
                raise InterpreterError(f"{activation.label} completed with local streams not drained: {', '.join(residual)}")
            for fifo in activation.owned.values():
                fifo.alive = False
            activation.done, activation.result = True, action.value
            state.returned, state.return_value = True, action.value
            self.busy.pop(function.name)
            return True
        op = body[activation.index]
        if op.opcode in {"push", "pop"}:
            endpoint = self._endpoint(activation, op.endpoint, "out" if op.opcode == "push" else "in")
            fifo = endpoint.fifo
            blocked = len(fifo._values) == fifo.depth if op.opcode == "push" else not fifo._values
            if blocked:
                activation.blocked = f"{op.opcode} {op.endpoint} waits on {fifo.name} occupancy={len(fifo._values)}/{fifo.depth}"
                return False
            self._commit(activation, op.opcode)
            if op.opcode == "push":
                value = normalize_int(self.engine._resolve_operand(op.value, state), fifo.element_type)
                fifo._values.append(value)
            else:
                value = fifo._values.popleft()
                self.engine._assign(op, value, state)
            record = {"step": self.steps, "function": function.name, "activation": activation.number,
                      "stream": fifo.name, "endpoint": op.endpoint, "operation": op.opcode,
                      "value": value, "occupancy": len(fifo._values), "depth": fifo.depth}
            state.stream_transfers.append(record)
            state.record("stream", block=f"{activation.label}:{activation.block}", opcode=op.opcode,
                         detail=f"{fifo.name} {op.endpoint} {value} occupancy={len(fifo._values)}/{fifo.depth}")
        elif op.opcode in {"call", "fork"}:
            if op.opcode == "call" and activation.call is not None:
                invocation = activation.call
                child = invocation.activation
                if child is None or not child.done:
                    activation.blocked = f"call waits for {invocation.label}"
                    return False
                self._commit(activation, "call", f"{child.label} returned {child.result}", "call")
                if op.dest is not None:
                    self.engine._assign(op, normalize_int(child.result, op.type), state)
                activation.call = None
            else:
                invocation = self._post_child(activation, op)
                self._commit(activation, op.opcode, invocation.label, "call")
                if op.opcode == "call":
                    activation.call = invocation
                    return True
                if op.handle in activation.tasks:
                    raise InterpreterError(f"task handle '{op.handle}' is already active")
                activation.tasks[op.handle] = invocation
                for formal, actual in zip(invocation.function.params, op.operands, strict=True):
                    type_ = normalize_type(formal.type)
                    if not isinstance(type_, StreamType):
                        continue
                    name = actual if isinstance(actual, str) else getattr(actual, "name", None)
                    resolved = resolve_stream_endpoint(function, name, type_.direction)
                    if resolved is not None:
                        activation.delegated[resolved[0]] = op.handle
        elif op.opcode == "join":
            invocation = activation.tasks.get(op.handle)
            if invocation is None:
                raise InterpreterError(f"join '{op.handle}' has no active fork")
            child = invocation.activation
            if child is None or not child.done:
                activation.blocked = f"join {op.handle} waits for {invocation.label}"
                return False
            self._commit(activation, "join", f"joined {child.label} result={child.result}", "call")
            self.engine._assign(op, normalize_int(child.result, op.type), state)
            del activation.tasks[op.handle]
            activation.delegated = {name: owner for name, owner in activation.delegated.items() if owner != op.handle}
        else:
            self._commit(activation, op.opcode)
            self.engine._execute_instruction(function, self.module, block, op, state, self.step_limit)
        activation.index += 1
        return True
