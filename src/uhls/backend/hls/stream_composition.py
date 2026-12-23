"""Explicit finite stream regions for the first compiler/model regression.

This structural builder is also used to test rejected compositions against RTL.
It does not run SPIN or certify progress; callers must check the generated model
before treating a composition as a verified streaming design.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import re

from .streams import StreamConnection
from .uhir import UHIRDesign
from .uglir import (
    UGLIRAssign, UGLIRAttach, UGLIRDesign, UGLIRPort, UGLIRResource,
    UGLIRSeqBlock, UGLIRSeqUpdate, lower_fsm_to_uglir, validate_uglir_for_rtl,
)


def compose_stream_region(
    stages: Mapping[str, UHIRDesign], connections: Sequence[StreamConnection], *,
    component_library: dict, name: str = "stream_region",
) -> UGLIRDesign:
    """Instantiate distinct stages with registered FIFOs and explicit fork/join.

    Each region invocation independently dispatches each member once, retains
    its result, and joins only after every response retires and all FIFOs drain.
    Only the finite straight-line profile accepted by the model exporter is
    supported. Changing depth does not rebuild or retime the stage controllers.
    """
    from .verify.streams import validate_stream_composition

    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError("stream region requires a valid module name")
    metadata = validate_stream_composition(stages, connections)
    design = UGLIRDesign(name=name)
    design.inputs = [UGLIRPort("input", "clk", "clock"),
                     UGLIRPort("input", "rst", "i1"),
                     UGLIRPort("input", "req_valid", "i1"),
                     UGLIRPort("input", "resp_ready", "i1")]
    design.outputs = [UGLIRPort("output", "req_ready", "i1"),
                      UGLIRPort("output", "resp_valid", "i1")]
    block = UGLIRSeqBlock("clk", "rst")
    design.seq_blocks.append(block)

    def net(signal, type_name, expr=None):
        design.resources.append(UGLIRResource("net", signal, type_name))
        if expr is not None:
            design.assigns.append(UGLIRAssign(signal, expr))
        return signal

    def reg(signal, type_name, value, enable=None):
        design.resources.append(UGLIRResource("reg", signal, type_name))
        block.reset_updates.append(UGLIRSeqUpdate(signal, f"0:{type_name}"))
        block.updates.append(UGLIRSeqUpdate(signal, value, enable))
        return signal

    accept = net("accept_n", "i1", "req_valid & req_ready")
    retire = net("retire_n", "i1", "resp_valid & resp_ready")
    join = net("join_n", "i1")
    active = reg("active_q", "i1", f"{accept} ? true : ({join} ? false : active_q)")
    done = reg("done_q", "i1", f"{retire} ? false : ({join} ? true : done_q)")
    design.assigns.extend((UGLIRAssign("req_ready", f"!rst & !{active} & !{done}"),
                           UGLIRAssign("resp_valid", f"!rst & {done}")))
    signals = {}
    completed = []
    definitions = {}
    for index, (instance, fsm) in enumerate(stages.items()):
        module = lower_fsm_to_uglir(fsm, component_library=component_library)
        for definition in (module, *module.modules):
            definition = deepcopy(definition)
            definition.modules = []
            if definition.name == name:
                raise ValueError(f"stream region name '{name}' collides with a stage module")
            if definition.name in definitions and definitions[definition.name] != definition:
                raise ValueError(f"conflicting stream module definition '{definition.name}'")
            definitions[definition.name] = definition
        prefix = f"s{index}"
        instance_id = f"stage_{instance}"
        design.resources.append(UGLIRResource("inst", instance_id, module.name))
        local = {}
        for port in (*module.inputs, *module.outputs):
            signal = port.name if port.name in {"clk", "rst"} else net(f"{prefix}_{port.name}_n", port.type)
            local[port.name] = signal
            design.attachments.append(UGLIRAttach(instance_id, port.name, signal))
        signals[instance] = local
        issued = f"{prefix}_issued_q"
        captured = f"{prefix}_completed_q"
        issue = f"{local['req_valid']} & {local['req_ready']}"
        capture = f"{local['resp_valid']} & {local['resp_ready']}"
        reg(issued, "i1", f"{accept} ? false : (({issue}) ? true : {issued})")
        reg(captured, "i1", f"{accept} ? false : (({capture}) ? true : {captured})")
        completed.append(captured)
        design.assigns.extend((
            UGLIRAssign(local["req_valid"], f"!rst & {active} & !{issued}"),
            UGLIRAssign(local["resp_ready"], f"!rst & {active} & {issued} & !{captured}"),
        ))
        if "result" in local:
            result_type = next(port.type for port in module.outputs if port.name == "result")
            held = reg(f"{prefix}_result_q", result_type, local["result"], capture)
            result_port = f"result_{instance}"
            design.outputs.append(UGLIRPort("output", result_port, result_type))
            design.assigns.append(UGLIRAssign(result_port, held))

    empty = []
    for index, channel in enumerate(metadata["connections"]):
        depth, element = channel["depth"], channel["element_type"]
        producer = signals[channel["producer"]]
        consumer = signals[channel["consumer"]]
        write = "stream_" + channel["producer_port"]
        read = "stream_" + channel["consumer_port"]
        prefix = f"f{index}"
        count, head, tail = f"{prefix}_count_q", f"{prefix}_head_q", f"{prefix}_tail_q"
        count_type = f"u{max(1, depth.bit_length())}"
        index_type = f"u{max(1, (depth - 1).bit_length())}"
        # All guards use pre-edge occupancy, including simultaneous push/pop.
        design.assigns.extend((
            UGLIRAssign(producer[f"{write}_ready"], f"!rst & {active} & ({count} < {depth}:{count_type})"),
            UGLIRAssign(consumer[f"{read}_valid"], f"!rst & {active} & ({count} > 0:{count_type})"),
        ))
        push = net(f"{prefix}_push_n", "i1", f"{producer[write + '_valid']} & {producer[write + '_ready']}")
        pop = net(f"{prefix}_pop_n", "i1", f"{consumer[read + '_valid']} & {consumer[read + '_ready']}")
        reg(count, count_type,
            f"({push} & !{pop}) ? ({count} + 1:{count_type}) : "
            f"((!{push} & {pop}) ? ({count} - 1:{count_type}) : {count})")
        for cursor, enabled in ((head, pop), (tail, push)):
            reg(cursor, index_type,
                f"({cursor} == {depth - 1}:{index_type}) ? 0:{index_type} : ({cursor} + 1:{index_type})", enabled)
        slots = []
        for slot in range(depth):
            slots.append(reg(f"{prefix}_word{slot}_q", element, producer[f"{write}_data"],
                             f"{push} & ({tail} == {slot}:{index_type})"))
        data = slots[-1]
        for slot in reversed(range(depth - 1)):
            data = f"({head} == {slot}:{index_type}) ? {slots[slot]} : ({data})"
        design.assigns.append(UGLIRAssign(consumer[f"{read}_data"], data))
        empty.append(f"({count} == 0:{count_type})")
    design.assigns.append(UGLIRAssign(join, " & ".join((active, *completed, *empty))))
    design.modules = list(definitions.values())
    validate_uglir_for_rtl(design)
    return design
