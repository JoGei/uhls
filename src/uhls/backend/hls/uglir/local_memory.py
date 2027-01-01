"""Instance-owned addressed storage with a registered, capacity-one response."""

from __future__ import annotations

from .memory import memory_channel_types
from .model import (
    UGLIRAssign, UGLIRAttach, UGLIRDesign, UGLIRPort, UGLIRResource,
    UGLIRSeqBlock, UGLIRSeqUpdate,
)
from ..memory import memory_byte_count


def build_local_memory(name: str, element_type: str, depth: int) -> UGLIRDesign:
    """Build storage without reset or invocation initialization of its words.

    Reads sample on request acceptance; responses remain registered until
    consumed. Writes commit once on acceptance, including masked byte writes.
    Invalid indices do not wrap onto an in-range word; their values are outside
    the source contract. The controller does not retire and replace in one edge.
    """
    if type(depth) is not int or not 0 < depth < (1 << 32):
        raise ValueError("local memory requires a positive constant depth below 2**32")
    lanes = memory_byte_count(element_type)
    design = UGLIRDesign(name=name)
    design.inputs = [UGLIRPort("input", "clk", "clock"), UGLIRPort("input", "rst", "i1")]
    for field, (direction, type_name) in memory_channel_types(element_type).items():
        direction = "input" if direction == "output" else "output"
        (design.inputs if direction == "input" else design.outputs).append(UGLIRPort(direction, field, type_name))
    design.resources = [
        UGLIRResource("mem", "words", f"{element_type}[{depth}]"),
        UGLIRResource("reg", "pending_q", "i1"),
        UGLIRResource("reg", "data_q", element_type),
        UGLIRResource("net", "accept_n", "i1"),
        UGLIRResource("net", "retire_n", "i1"),
    ]
    design.assigns = [
        UGLIRAssign("req_ready", "!rst & !pending_q"),
        UGLIRAssign("resp_valid", "!rst & pending_q"),
        UGLIRAssign("rdata", "data_q"),
        UGLIRAssign("accept_n", "req_valid & req_ready"),
        UGLIRAssign("retire_n", "resp_valid & resp_ready"),
    ]
    design.seq_blocks.append(UGLIRSeqBlock(
        "clk", "rst", [UGLIRSeqUpdate("pending_q", "false")],
        [UGLIRSeqUpdate("pending_q", "(pending_q | accept_n) & !retire_n")],
    ))
    if lanes == 1:
        masked = "(be ? wdata : words[addr])"
    else:
        parts = [f"(be[{lane}] ? wdata[{8 * lane + 7}:{8 * lane}] : words[addr][{8 * lane + 7}:{8 * lane}])"
                 for lane in reversed(range(lanes))]
        masked = "{" + ", ".join(parts) + "}"
    # Keep the memory/read register outside reset branches, allowing storage
    # implementations whose bits have no reset. accept_n already masks reset.
    design.seq_blocks.append(UGLIRSeqBlock("clk", updates=[
        UGLIRSeqUpdate("words[addr]", masked, f"accept_n & write & (addr < {depth}:u32)"),
        UGLIRSeqUpdate("data_q", f"(addr < {depth}:u32) ? words[addr] : 0:{element_type}", "accept_n & !write"),
    ]))
    return design


def attach_local_memory(design, index, owner, name, element_type, depth):
    """Give one logical owner a distinct physical memory under composition."""
    prefix = f"local_memory_{index}"
    module = build_local_memory(f"{design.name}_{prefix}", element_type, depth)
    if module.name in {design.name, *(item.name for item in design.modules)}:
        raise ValueError(f"local memory module name collision: '{module.name}'")
    design.modules.append(module)
    instance = f"u_{prefix}"
    design.resources.append(UGLIRResource("inst", instance, module.name, module.name))
    signals = {}
    for port in (*module.inputs, *module.outputs):
        if port.name in {"clk", "rst"}:
            signal = port.name
        else:
            signal = f"{prefix}_{port.name}"
            design.resources.append(UGLIRResource("net", signal, port.type))
            signals[port.name] = signal
        design.attachments.append(UGLIRAttach(instance, port.name, signal))
    design.resources.append(UGLIRResource(
        "port", f"{prefix}_metadata", f"local_array<element={element_type}, depth={depth}, name={name}>", f"u_{owner}",
    ))
    return signals
