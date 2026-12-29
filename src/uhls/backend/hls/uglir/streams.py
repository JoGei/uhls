"""Composition-owned local FIFOs and static directional endpoint forwarding."""

from uhls.backend.hls.streams import endpoint_types, local_streams, resolve_stream_bindings, stream_endpoint, stream_type
from .model import UGLIRAssign, UGLIRResource, UGLIRSeqBlock, UGLIRSeqUpdate


def compose_streams(design, groups, signatures, root_id, signals, call_signals):
    """Wire one physical FIFO per declaration and preserve invocation lifetime.

    Endpoint arguments are compile-time identities. Only the procedure that
    executes a pop/push drives that direction; forwarding generates no actor.
    Local FIFOs start empty, clear only on reset, and must drain before their
    owner's response can retire. Occupancy guards use the pre-edge state.
    """
    bindings, users, objects = resolve_stream_bindings(groups)
    if not bindings:
        return
    block = UGLIRSeqBlock("clk", "rst")
    design.seq_blocks.append(block)

    def net(name, type_name, expr=None):
        design.resources.append(UGLIRResource("net", name, type_name))
        if expr is not None:
            design.assigns.append(UGLIRAssign(name, expr))
        return name

    def reg(name, type_name, value, enable=None):
        design.resources.append(UGLIRResource("reg", name, type_name))
        block.reset_updates.append(UGLIRSeqUpdate(name, f"0:{type_name}"))
        block.updates.append(UGLIRSeqUpdate(name, value, enable))
        return name

    def channel(key):
        proc, endpoint = key
        return {suffix: signals[proc, f"{stream_endpoint(endpoint)}_{suffix}"]
                for suffix in ("valid", "ready", "data")}

    used = set(users.values())
    for proc, signature in signatures.items():
        for endpoint, type_name in endpoint_types(signature).items():
            if (proc, endpoint) in used:
                continue
            ports = channel((proc, endpoint))
            direction, element = stream_type(type_name)
            if direction == "in":
                design.assigns.extend((UGLIRAssign(ports["valid"], "false"), UGLIRAssign(ports["data"], f"0:{element}")))
            else:
                design.assigns.append(UGLIRAssign(ports["ready"], "false"))

    # Root endpoint ports are external identities even when a child is their
    # only actor. The root module's unused forwarding ports remain disconnected.
    for parameter, type_name in endpoint_types(signatures[root_id]).items():
        if "." in parameter:
            continue
        direction, element = stream_type(type_name)
        public = {suffix: f"{stream_endpoint(parameter)}_{suffix}" for suffix in ("valid", "ready", "data")}
        user = users.get((root_id, parameter, direction))
        local = channel(user) if user is not None else None
        if direction == "in":
            design.assigns.append(UGLIRAssign(public["ready"], local["ready"] if local else "false"))
            if local:
                design.assigns.extend(UGLIRAssign(local[suffix], public[suffix]) for suffix in ("valid", "data"))
        else:
            design.assigns.extend((UGLIRAssign(public["valid"], local["valid"] if local else "false"),
                                   UGLIRAssign(public["data"], local["data"] if local else f"0:{element}")))
            if local:
                design.assigns.append(UGLIRAssign(local["ready"], public["ready"]))

    active, empty = {}, {}
    for proc, signature in signatures.items():
        if not local_streams(signature):
            continue
        prefix = f"stream_owner_{proc}"
        active[proc] = f"{prefix}_active_q"
        empty[proc] = net(f"{prefix}_empty_n", "i1")
        actual = {port: signals[proc, port] for port in ("req_valid", "req_ready", "resp_valid", "resp_ready")}
        exposed = {
            port: port if proc == root_id else net(f"{prefix}_{port}", "i1")
            for port in actual
        }
        call_signals.update({(proc, port): value for port, value in exposed.items()})
        design.assigns.extend((
            UGLIRAssign(actual["req_valid"], f"!rst & {empty[proc]} & {exposed['req_valid']}"),
            UGLIRAssign(exposed["req_ready"], f"!rst & {empty[proc]} & {actual['req_ready']}"),
            UGLIRAssign(exposed["resp_valid"], f"!rst & {empty[proc]} & {actual['resp_valid']}"),
            UGLIRAssign(actual["resp_ready"], f"!rst & {empty[proc]} & {exposed['resp_ready']}"),
        ))
        accept = f"{actual['req_valid']} & {actual['req_ready']}"
        retire = f"{actual['resp_valid']} & {actual['resp_ready']}"
        reg(active[proc], "i1", f"({accept}) ? true : (({retire}) ? false : {active[proc]})")

    empties = {proc: [] for proc in active}
    for index, ((proc, name), spec) in enumerate(objects.items()):
        depth, element = spec["depth"], spec["element_type"]
        prefix = f"local_fifo_{index}"
        count, head, tail = f"{prefix}_count_q", f"{prefix}_head_q", f"{prefix}_tail_q"
        count_type = f"u{max(1, depth.bit_length())}"
        index_type = f"u{max(1, (depth - 1).bit_length())}"
        writer, reader = users.get((proc, name, "out")), users.get((proc, name, "in"))
        write = channel(writer) if writer else None
        read = channel(reader) if reader else None
        if write:
            design.assigns.append(UGLIRAssign(write["ready"], f"!rst & {active[proc]} & ({count} < {depth}:{count_type})"))
        if read:
            design.assigns.append(UGLIRAssign(read["valid"], f"!rst & {active[proc]} & ({count} > 0:{count_type})"))
        push = net(f"{prefix}_push_n", "i1", f"{write['valid']} & {write['ready']}" if write else "false")
        pop = net(f"{prefix}_pop_n", "i1", f"{read['valid']} & {read['ready']}" if read else "false")
        reg(count, count_type,
            f"({push} & !{pop}) ? ({count} + 1:{count_type}) : "
            f"((!{push} & {pop}) ? ({count} - 1:{count_type}) : {count})")
        for cursor, enabled in ((head, pop), (tail, push)):
            reg(cursor, index_type, f"({cursor} == {depth - 1}:{index_type}) ? 0:{index_type} : ({cursor} + 1:{index_type})", enabled)
        slots = [reg(f"{prefix}_word{slot}_q", element, write["data"] if write else f"0:{element}",
                     f"{push} & ({tail} == {slot}:{index_type})") for slot in range(depth)]
        data = slots[-1]
        for slot in reversed(range(depth - 1)):
            data = f"({head} == {slot}:{index_type}) ? {slots[slot]} : ({data})"
        if read:
            design.assigns.append(UGLIRAssign(read["data"], data))
        empties[proc].append(f"({count} == 0:{count_type})")
        design.resources.append(UGLIRResource("port", f"{prefix}_metadata", f"local_fifo<element={element}, depth={depth}, name={name}>", f"u_{proc}"))
    for proc, conditions in empties.items():
        design.assigns.append(UGLIRAssign(empty[proc], " & ".join(conditions)))
    if not block.updates:
        design.seq_blocks.remove(block)
