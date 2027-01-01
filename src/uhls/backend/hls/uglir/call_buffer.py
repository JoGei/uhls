"""Registered transport for one complete callable invocation at a time."""

from __future__ import annotations

from collections.abc import Iterable

from uhls.backend.hls.memory import MEM_CONTEXT_TYPE, memory_element_type
from .model import (
    UGLIRAssign, UGLIRDesign, UGLIRPort, UGLIRResource,
    UGLIRSeqBlock, UGLIRSeqUpdate,
)


def build_call_buffer(
    symbol: str, parameters: Iterable[tuple[str, str]], return_type: str,
) -> UGLIRDesign:
    """Hold arguments and a response without increasing invocation capacity.

    The upstream request reserves the entire adapter until the upstream
    response retires. Downstream request and upstream response each cross a
    register; neither channel bypasses its storage or replaces a retiring
    invocation on the same edge. Memory arguments are captured object selectors,
    while memory service channels remain outside this adapter. Private argument
    ports use signature positions (``arg0``, ``callee_arg0``, ...) so source
    parameter names cannot collide with adapter control ports.
    """
    from .lower import _apply_signal_naming_convention

    parameters = [
        (name, MEM_CONTEXT_TYPE if memory_element_type(type_name) else type_name)
        for name, type_name in parameters
    ]
    design = UGLIRDesign(name=f"uhls_call_buffer_{symbol}")
    design.inputs = [
        UGLIRPort("input", "clk", "clock"),
        UGLIRPort("input", "rst", "i1"),
        UGLIRPort("input", "req_valid", "i1"),
        UGLIRPort("input", "resp_ready", "i1"),
        UGLIRPort("input", "callee_req_ready", "i1"),
        UGLIRPort("input", "callee_resp_valid", "i1"),
        *(UGLIRPort("input", f"arg{index}", type_name)
          for index, (_, type_name) in enumerate(parameters)),
    ]
    design.outputs = [
        UGLIRPort("output", "req_ready", "i1"),
        UGLIRPort("output", "resp_valid", "i1"),
        UGLIRPort("output", "callee_req_valid", "i1"),
        UGLIRPort("output", "callee_resp_ready", "i1"),
        *(UGLIRPort("output", f"callee_arg{index}", type_name)
          for index, (_, type_name) in enumerate(parameters)),
    ]
    if return_type != "void":
        design.inputs.append(UGLIRPort("input", "callee_result", return_type))
        design.outputs.append(UGLIRPort("output", "result", return_type))
    occupied = {port.name for port in (*design.inputs, *design.outputs)}

    def register(base: str, type_name: str) -> str:
        name, suffix = base, 0
        while name in occupied or f"{name}_q" in occupied:
            suffix += 1
            name = f"{base}_{suffix}"
        occupied.update((name, f"{name}_q"))
        design.resources.append(UGLIRResource("reg", name, type_name))
        return name

    # 0: idle; 1: held request; 2: executing; 3: held response.
    state = register("buffer_state", "u2")
    design.assigns = [
        UGLIRAssign("req_ready", f"!rst & ({state} == 0:u2)"),
        UGLIRAssign("callee_req_valid", f"!rst & ({state} == 1:u2)"),
        UGLIRAssign("callee_resp_ready", f"!rst & ({state} == 2:u2)"),
        UGLIRAssign("resp_valid", f"!rst & ({state} == 3:u2)"),
    ]
    accept = "req_valid & req_ready"
    issue = "callee_req_valid & callee_req_ready"
    capture = "callee_resp_valid & callee_resp_ready"
    retire = "resp_valid & resp_ready"
    resets = [UGLIRSeqUpdate(state, "0:u2")]
    updates = [UGLIRSeqUpdate(
        state,
        f"({accept}) ? 1:u2 : (({issue}) ? 2:u2 : "
        f"(({capture}) ? 3:u2 : (({retire}) ? 0:u2 : {state})))",
    )]
    for index, (_, type_name) in enumerate(parameters):
        held = register(f"buffer_arg{index}", type_name)
        design.assigns.append(UGLIRAssign(f"callee_arg{index}", held))
        resets.append(UGLIRSeqUpdate(held, f"0:{type_name}"))
        updates.append(UGLIRSeqUpdate(held, f"arg{index}", accept))
    if return_type != "void":
        held = register("buffer_result", return_type)
        design.assigns.append(UGLIRAssign("result", held))
        resets.append(UGLIRSeqUpdate(held, f"0:{return_type}"))
        updates.append(UGLIRSeqUpdate(held, "callee_result", capture))
    design.seq_blocks.append(UGLIRSeqBlock("clk", "rst", resets, updates))
    return _apply_signal_naming_convention(design)
