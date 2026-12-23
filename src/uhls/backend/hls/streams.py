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
    return f"stream_{parameter}"


def is_stream_operation(node: object) -> bool:
    return getattr(node, "opcode", None) in {"pop", "push"}
