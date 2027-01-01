"""Adapt addressed transactions to the slave wrappers' inferred RAM bundles."""

from __future__ import annotations

from copy import deepcopy

from uhls.backend.hls.lib import parse_component_spec
from uhls.backend.hls.memory import MEM_ADDRESS_TYPE, memory_byte_count
from .model import (
    UGLIRAssign, UGLIRConstant, UGLIRDesign, UGLIRPort, UGLIRResource,
    UGLIRSeqBlock, UGLIRSeqUpdate,
)


def adapt_handshaked_memories(design: UGLIRDesign) -> tuple[UGLIRDesign, tuple[str, ...]]:
    """Keep the callable hierarchy and expose raw RAM bundles to host wrappers.

    The wrapper provides combinational reads and edge-triggered writes. Each
    accepted transaction is performed once; its response is registered and
    retained until consumed. Library timing is deliberately irrelevant here:
    the handshaked-memory resource is interface metadata, not a component.
    """
    interfaces = []
    for resource in design.resources:
        if resource.kind != "port":
            continue
        component, parameters = parse_component_spec(resource.value)
        if component == "handshaked_memory":
            interfaces.append((resource, parameters))
    if not interfaces:
        return design, ()

    adapted = deepcopy(design)
    names = {port.name for port in (*adapted.inputs, *adapted.outputs)}
    names.update(resource.id for resource in adapted.resources)
    names.update(constant.name for constant in adapted.constants)

    def allocate(base):
        candidate, suffix = base, 0
        while candidate in names:
            suffix += 1
            candidate = f"{base}_{suffix}"
        names.add(candidate)
        return candidate

    bases = []
    for resource, parameters in interfaces:
        endpoint = resource.id
        base = resource.target
        if not isinstance(base, str) or not base or base in bases:
            raise ValueError(f"handshaked memory '{endpoint}' requires a unique logical object name")
        element_type = parameters.get("word_t")
        if not isinstance(element_type, str):
            raise ValueError(f"handshaked memory '{endpoint}' must declare word_t")
        byte_count = memory_byte_count(element_type)
        if byte_count != 4:
            raise ValueError(
                f"slave memory windows require 32-bit elements, but '{base}' uses {element_type}; "
                "other byte-sized elements are supported by the exposed handshaked interface"
            )
        depth = parameters.get("word_len")
        if depth is not None and (not depth.isdigit() or int(depth) <= 0):
            raise ValueError(f"handshaked memory '{endpoint}' has invalid word_len")
        expected = {
            "req_valid": ("output", "i1"), "req_ready": ("input", "i1"),
            "resp_valid": ("input", "i1"), "resp_ready": ("output", "i1"),
            "addr": ("output", MEM_ADDRESS_TYPE), "write": ("output", "i1"),
            "wdata": ("output", element_type), "be": ("output", f"u{byte_count}"),
            "rdata": ("input", element_type),
        }
        ports = {port.name: port for port in (*adapted.inputs, *adapted.outputs)}
        endpoint_ports = {f"{endpoint}_{suffix}" for suffix in expected}
        for suffix, (direction, type_name) in expected.items():
            port = ports.get(f"{endpoint}_{suffix}")
            if port is None or (port.direction, port.type) != (direction, type_name):
                raise ValueError(f"handshaked memory '{endpoint}' has an invalid {suffix} port")
        raw_ports = [
            UGLIRPort("input", f"{base}_rdata", element_type),
            UGLIRPort("output", f"{base}_addr", MEM_ADDRESS_TYPE),
            UGLIRPort("output", f"{base}_wdata", element_type),
            UGLIRPort("output", f"{base}_we", "i1"),
        ]
        for port in raw_ports:
            if port.name in names:
                raise ValueError(f"adapted memory port '{port.name}' collides with an existing declaration")
            names.add(port.name)
        adapted.inputs = [port for port in adapted.inputs if port.name not in endpoint_ports]
        adapted.outputs = [port for port in adapted.outputs if port.name not in endpoint_ports]
        adapted.inputs.extend(port for port in raw_ports if port.direction == "input")
        adapted.outputs.extend(port for port in raw_ports if port.direction == "output")
        adapted.resources = [item for item in adapted.resources if item.id != resource.id]
        adapted.resources.extend(UGLIRResource("net", name, ports[name].type) for name in sorted(endpoint_ports))
        if depth is not None:
            constant_name = f"{base}_depth"
            existing = next((constant for constant in adapted.constants if constant.name == constant_name), None)
            if existing is None:
                if constant_name in names:
                    raise ValueError(f"adapted memory depth '{constant_name}' collides with an existing declaration")
                adapted.constants.append(UGLIRConstant(constant_name, int(depth), "u32"))
                names.add(constant_name)
            elif existing.value != int(depth):
                raise ValueError(f"handshaked memory '{endpoint}' has inconsistent depth metadata")

        pending = allocate(f"{endpoint}_response_pending_q")
        read_data = allocate(f"{endpoint}_response_data_q")
        accept = allocate(f"{endpoint}_accept_n")
        retire = allocate(f"{endpoint}_retire_n")
        adapted.resources.extend((
            UGLIRResource("reg", pending, "i1"),
            UGLIRResource("reg", read_data, element_type),
            UGLIRResource("net", accept, "i1"),
            UGLIRResource("net", retire, "i1"),
        ))
        lanes = [
            f"({endpoint}_be[{lane}] ? {endpoint}_wdata[{8 * lane + 7}:{8 * lane}] : {base}_rdata[{8 * lane + 7}:{8 * lane}])"
            for lane in reversed(range(byte_count))
        ]
        merged_write = lanes[0] if byte_count == 1 else "{" + ", ".join(lanes) + "}"
        adapted.assigns.extend((
            UGLIRAssign(f"{endpoint}_req_ready", f"!rst & !{pending}"),
            UGLIRAssign(f"{endpoint}_resp_valid", f"!rst & {pending}"),
            UGLIRAssign(f"{endpoint}_rdata", read_data),
            UGLIRAssign(accept, f"{endpoint}_req_valid & {endpoint}_req_ready"),
            UGLIRAssign(retire, f"{endpoint}_resp_valid & {endpoint}_resp_ready"),
            UGLIRAssign(f"{base}_addr", f"{endpoint}_addr"),
            UGLIRAssign(f"{base}_wdata", merged_write),
            UGLIRAssign(f"{base}_we", f"{accept} & {endpoint}_write"),
        ))
        adapted.seq_blocks.append(UGLIRSeqBlock(
            "clk", "rst",
            [UGLIRSeqUpdate(pending, "false"), UGLIRSeqUpdate(read_data, f"0:{element_type}")],
            [UGLIRSeqUpdate(pending, f"({pending} | {accept}) & !{retire}"),
             UGLIRSeqUpdate(read_data, f"{base}_rdata", accept)],
        ))
        bases.append(base)
    return adapted, tuple(bases)
