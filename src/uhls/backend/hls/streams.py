"""Shared contracts for the first finite, point-to-point stream profile."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class StreamConnection:
    name: str
    producer: str
    producer_port: str
    consumer: str
    consumer_port: str
    depth: int = 1


def stream_type(type_name: object) -> tuple[str, str] | None:
    """Return direction and scalar element type for a canonical endpoint type."""
    if not isinstance(type_name, str):
        return None
    match = re.fullmatch(r"(i|o)stream<([iu][1-9][0-9]*)>", type_name)
    return ("in" if match[1] == "i" else "out", match[2]) if match else None


def stream_endpoint(parameter: str) -> str:
    return f"stream_local_{parameter.replace('.', '_')}" if "." in parameter else f"stream_{parameter}"


def is_stream_operation(node: object) -> bool:
    return getattr(node, "opcode", None) in {"pop", "push"}


def local_streams(source: object) -> dict[str, dict]:
    """Validate the frozen, procedure-owned FIFO declarations in a signature."""
    import json

    attributes = source if isinstance(source, dict) else source.attributes
    raw = attributes.get("local_streams")
    if raw is None:
        return {}
    if not isinstance(raw, str):
        raise ValueError("local_streams must be a canonical JSON object string")
    try:
        declarations = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("local_streams must be a canonical JSON object string") from exc
    if not isinstance(declarations, dict) or json.dumps(declarations, sort_keys=True, separators=(",", ":")) != raw:
        raise ValueError("local_streams must be a canonical JSON object string")
    parameters = set(attributes.get("params", ()))
    for name, spec in declarations.items():
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name) is None or name in parameters:
            raise ValueError(f"invalid or colliding local stream name '{name}'")
        if not isinstance(spec, dict) or set(spec) != {"element_type", "depth"}:
            raise ValueError(f"local stream '{name}' requires element_type and depth")
        if not isinstance(spec["element_type"], str) or re.fullmatch(r"[iu][1-9][0-9]*", spec["element_type"]) is None:
            raise ValueError(f"local stream '{name}' requires a scalar integer element type")
        if type(spec["depth"]) is not int or spec["depth"] < 1:
            raise ValueError(f"local stream '{name}' requires a positive integer depth")
    return declarations


def endpoint_types(source: object) -> dict[str, str]:
    """Map formal and local endpoint references to their directional types."""
    attributes = source if isinstance(source, dict) else source.attributes
    result = {
        name: type_name
        for name, type_name in zip(attributes.get("params", ()), attributes.get("param_types", ()), strict=True)
        if stream_type(type_name) is not None
    }
    for name, spec in local_streams(source).items():
        result[f"{name}.reader"] = f"istream<{spec['element_type']}>"
        result[f"{name}.writer"] = f"ostream<{spec['element_type']}>"
    ports = [stream_endpoint(endpoint) for endpoint in result]
    if len(ports) != len(set(ports)):
        raise ValueError("formal and local stream endpoints have colliding HDL port names")
    return result


def resolve_stream_bindings(groups):
    """Resolve static endpoint identities without copying FIFO storage.

    Shared functions may reuse one binding, but cannot select a different
    physical endpoint on each call in this profile. Each physical direction
    has one actor that actually performs transfers; forwarding is not an actor.
    """
    sources = {proc: next(n for n in members[0].nodes if n.attributes.get("role") == "source")
               for proc, members in groups.items()}
    bindings = {}
    objects = {}
    for proc, source in sources.items():
        for name, spec in local_streams(source).items():
            objects[proc, name] = spec
            for suffix, direction in (("reader", "in"), ("writer", "out")):
                bindings[proc, f"{name}.{suffix}"] = (proc, name, direction)
        if source.attributes.get("entry") is True:
            for parameter, type_name in endpoint_types(source).items():
                if "." not in parameter:
                    bindings[proc, parameter] = (proc, parameter, stream_type(type_name)[0])
    calls = [(proc, node) for proc, members in groups.items() for member in members
             for node in member.nodes if node.opcode == "call"]
    for _ in range(len(groups) + 1):
        changed = False
        for proc, node in calls:
            child = node.attributes["child"]
            signature = sources[child].attributes
            for actual, formal, type_name in zip(node.operands[1:], signature["params"], signature["param_types"], strict=True):
                if stream_type(type_name) is None:
                    continue
                identity = bindings.get((proc, actual))
                if identity is None:
                    continue
                previous = bindings.get((child, formal))
                if previous is not None and previous != identity:
                    raise ValueError(f"stream parameter '{child}/{formal}' has multiple physical bindings; dynamic endpoint selection is unsupported")
                if previous is None:
                    bindings[child, formal] = identity
                    changed = True
        if not changed:
            break
    users = {}
    for proc, members in groups.items():
        for endpoint in endpoint_types(sources[proc]):
            if (proc, endpoint) not in bindings:
                raise ValueError(f"stream endpoint '{proc}/{endpoint}' has no static physical binding")
        endpoints_used = [node.operands[0] for member in members for node in member.nodes if is_stream_operation(node)]
        for endpoint in endpoints_used:
            key = proc, endpoint
            identity = bindings[key]
            if identity in users and users[identity] != key:
                raise ValueError(f"stream endpoint '{identity[0]}/{identity[1]}' has multiple direct {identity[2]} actors")
            users[identity] = key
    return bindings, users, objects
