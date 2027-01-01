"""Addressed-memory object bindings and one-outstanding transaction routing."""

from __future__ import annotations

from math import ceil, log2

from ..memory import MEM_ADDRESS_TYPE, local_arrays, memory_types, memory_byte_count, memory_element_type, memory_endpoint
from .model import UGLIRAssign, UGLIRPort, UGLIRResource, UGLIRSeqBlock, UGLIRSeqUpdate


def _choose(choices, fallback="0"):
    expression = fallback
    for condition, value in reversed(choices):
        expression = f"({condition}) ? {value} : ({expression})"
    return expression


def memory_channel_types(element_type):
    """Physical channel directions, relative to the requesting design."""
    return {
        "req_valid": ("output", "i1"), "req_ready": ("input", "i1"),
        "resp_valid": ("input", "i1"), "resp_ready": ("output", "i1"),
        "addr": ("output", MEM_ADDRESS_TYPE), "write": ("output", "i1"),
        "wdata": ("output", element_type),
        "be": ("output", f"u{memory_byte_count(element_type)}"),
        "rdata": ("input", element_type),
    }


def _object_bindings(owned_regions, signatures, root_id):
    """Propagate external and instance-owned objects through whole-array arguments.

    The selector itself is captured and forwarded at runtime; these sets only
    remove unreachable routing choices. Formal names never establish aliases.
    """
    objects = [
        (root_id, name, type_name, False) for name, type_name in zip(
            signatures[root_id]["params"], signatures[root_id]["param_types"], strict=True
        ) if memory_element_type(type_name)
    ]
    objects.extend(
        (proc, name, f"memref<{spec['element_type']}, {spec['size']}>", True)
        for proc, signature in signatures.items()
        for name, spec in local_arrays(signature).items()
    )
    bindings = {
        (proc, name): set()
        for proc, signature in signatures.items()
        for name in memory_types(signature)
    }
    for index, (proc, name, _, _) in enumerate(objects):
        bindings[proc, name].add(index)
    changed = True
    while changed:
        changed = False
        for proc, regions in owned_regions.items():
            for node in (node for region in regions for node in region.nodes if node.opcode == "call"):
                child = node.attributes["child"]
                for formal, actual in zip(signatures[child]["params"], node.operands[1:], strict=True):
                    if (child, formal) not in bindings:
                        continue
                    if (proc, actual) not in bindings:
                        raise ValueError(f"call '{node.id}' requires a whole-array argument for '{formal}'")
                    target = bindings[child, formal]
                    previous = len(target)
                    target.update(bindings[proc, actual])
                    changed |= len(target) != previous
    return objects, bindings


def compose_memory(design, owned_regions, signatures, root_id, signals):
    """Connect every operation to its captured memory object, without copying it."""
    objects, bindings = _object_bindings(owned_regions, signatures, root_id)
    endpoints = {index: [] for index in range(len(objects))}
    for index, (proc, name, _, _) in enumerate(objects):
        design.assigns.append(UGLIRAssign(signals[proc, name], str(index)))

    for proc, regions in owned_regions.items():
        for node in (node for region in regions for node in region.nodes if node.opcode in {"load", "store"}):
            candidates = sorted(bindings.get((proc, node.operands[0]), ()))
            if not candidates:
                raise ValueError(f"memory operation '{node.id}' has no reachable memory object")
            element_type = node.attributes["memory_type"]
            channel = memory_channel_types(element_type)
            local = {field: signals[proc, f"{memory_endpoint(node)}_{field}"] for field in channel}
            selector = signals[proc, f"{memory_endpoint(node)}_object"]
            responses = {field: [] for field, (direction, _) in channel.items() if direction == "input"}
            for index in candidates:
                if memory_element_type(objects[index][2]) != element_type:
                    raise ValueError(f"memory operation '{node.id}' has an incompatible object binding")
                selected = f"{selector} == {index}"
                proxy = {}
                for field, (direction, type_name) in channel.items():
                    signal = f"memory_{index}_{proc}_{node.id}_{field}"
                    proxy[field] = signal
                    design.resources.append(UGLIRResource("net", signal, type_name))
                    if direction == "output":
                        expression = local[field]
                        if field in {"req_valid", "resp_ready"}:
                            expression = f"({selected}) & {expression}"
                        design.assigns.append(UGLIRAssign(signal, expression))
                    else:
                        responses[field].append((selected, signal))
                endpoints[index].append(proxy)
            for field, choices in responses.items():
                design.assigns.append(UGLIRAssign(local[field], _choose(choices)))

    for index, (proc, name, type_name, owned) in enumerate(objects):
        element_type = memory_element_type(type_name)
        channel = memory_channel_types(element_type)
        if owned:
            from .local_memory import attach_local_memory

            spec = local_arrays(signatures[proc])[name]
            external = attach_local_memory(design, index, proc, name, element_type, spec["size"])
            route_memory(design, f"route_local_memory_{index}", endpoints[index], external)
            continue
        prefix = f"mem_{name}"
        external = {field: f"{prefix}_{field}" for field in channel}
        occupied = {port.name for port in (*design.inputs, *design.outputs)}
        occupied.update(resource.id for resource in design.resources)
        occupied.update(constant.name for constant in design.constants)
        collisions = occupied.intersection(external.values())
        if collisions:
            raise ValueError(f"generated memory ports collide with existing declarations: {', '.join(sorted(collisions))}")
        for field, (direction, port_type) in channel.items():
            ports = design.inputs if direction == "input" else design.outputs
            ports.append(UGLIRPort(direction, external[field], port_type))
        extent = type_name.removeprefix("memref<").removesuffix(">").split(",")
        parameters = f"word_t={element_type}"
        if len(extent) == 2:
            parameters += f", word_len={int(extent[1])}"
        design.resources.append(UGLIRResource("port", prefix, f"handshaked_memory<{parameters}>", name))
        route_memory(design, f"route_{prefix}", endpoints[index], external)


def route_memory(design, prefix, endpoints, external):
    """Reserve a fair, stable grant and retain ownership until response transfer.

    State 1 offers a request; state 2 waits for an accepted request's response.
    Response routing is already active on the request acceptance edge. There is
    no replacement request on an old response's retirement edge.
    """
    if not endpoints:
        for field in ("req_valid", "resp_ready", "addr", "write", "wdata", "be"):
            design.assigns.append(UGLIRAssign(external[field], "0"))
        return
    count = len(endpoints)
    width = max(1, ceil(log2(count)))
    state, owner, cursor = (f"{prefix}_{field}" for field in ("state", "owner", "cursor"))
    grant = f"{prefix}_grant"
    for signal, type_name in ((state, "u2"), (owner, f"u{width}"), (cursor, f"u{width}")):
        design.resources.append(UGLIRResource("reg", signal, type_name))
    design.resources.append(UGLIRResource("net", grant, f"u{width}"))
    valid = [endpoint["req_valid"] for endpoint in endpoints]
    rotations = []
    for first in range(count):
        order = [(first + offset) % count for offset in range(count)]
        rotations.append((f"{cursor} == {first}", _choose([(valid[i], str(i)) for i in order], str(first))))
    design.assigns.append(UGLIRAssign(grant, _choose(rotations)))
    selected = lambda field: _choose([(f"{owner} == {i}", endpoint[field]) for i, endpoint in enumerate(endpoints)])
    design.assigns.append(UGLIRAssign(external["req_valid"], f"!rst & ({state} == 1) & ({selected('req_valid')})"))
    accept = f"{external['req_valid']} & {external['req_ready']}"
    response_active = f"!rst & (({state} == 2) | (({state} == 1) & ({accept})))"
    # Ready is prearmed independently of response-valid, including fast memory.
    response_ready = f"!rst & (({state} == 2) | (({state} == 1) & ({selected('req_valid')})))"
    design.assigns.append(UGLIRAssign(external["resp_ready"], f"({response_ready}) & ({selected('resp_ready')})"))
    for field in ("addr", "write", "wdata", "be"):
        design.assigns.append(UGLIRAssign(external[field], selected(field)))
    for index, endpoint in enumerate(endpoints):
        own = f"{owner} == {index}"
        design.assigns.extend([
            UGLIRAssign(endpoint["req_ready"], f"!rst & ({state} == 1) & ({own}) & {external['req_ready']}"),
            UGLIRAssign(endpoint["resp_valid"], f"({response_active}) & ({own}) & {external['resp_valid']}"),
            UGLIRAssign(endpoint["rdata"], external["rdata"]),
        ])
    retire = f"({response_active}) & {external['resp_valid']} & {external['resp_ready']}"
    reserve = f"({state} == 0) & ({' | '.join(valid)})"
    next_state = _choose([
        (f"({retire})", "0"),
        (reserve, "1"),
        (f"({state} == 1) & ({accept})", "2"),
    ], state)
    next_cursor = _choose([(f"{owner} == {i}", str((i + 1) % count)) for i in range(count)])
    design.seq_blocks.append(UGLIRSeqBlock(
        "clk", "rst",
        [UGLIRSeqUpdate(state, "0"), UGLIRSeqUpdate(owner, "0"), UGLIRSeqUpdate(cursor, "0")],
        [UGLIRSeqUpdate(state, next_state), UGLIRSeqUpdate(owner, grant, reserve),
         UGLIRSeqUpdate(cursor, next_cursor, retire)],
    ))
