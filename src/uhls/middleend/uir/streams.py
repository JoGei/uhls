"""Resolve stream object references using the direction required by their use."""

from __future__ import annotations

from .function import Function
from .types import StreamType, normalize_type


def resolve_stream_endpoint(function: Function, name: str, direction: str) -> tuple[str, StreamType] | None:
    """Return a stable directional identity without rewriting the source IR.

    A local object's bare name selects the required side. Explicit local
    projections remain accepted and resolve to the same identity. A formal
    endpoint already has a direction and cannot be reinterpreted as its other
    side. Non-stream names return ``None`` for the caller to diagnose by context.
    """
    if direction not in {"in", "out"}:
        raise ValueError("stream direction must be 'in' or 'out'")
    if not isinstance(name, str):
        return None
    local_name, separator, projection = name.partition(".")
    if local_name in function.local_streams and (not separator or projection in {"reader", "writer"}):
        actual_direction = {"reader": "in", "writer": "out"}.get(projection, direction)
        if actual_direction != direction:
            raise ValueError(f"stream endpoint '{name}' has direction '{actual_direction}', expected '{direction}'")
        suffix = "reader" if direction == "in" else "writer"
        return f"{local_name}.{suffix}", StreamType(direction, function.local_streams[local_name]["element_type"])
    for parameter in function.params:
        if parameter.name != name:
            continue
        endpoint_type = normalize_type(parameter.type)
        if not isinstance(endpoint_type, StreamType):
            return None
        if endpoint_type.direction != direction:
            raise ValueError(f"stream endpoint '{name}' has direction '{endpoint_type.direction}', expected '{direction}'")
        return name, endpoint_type
    return None
