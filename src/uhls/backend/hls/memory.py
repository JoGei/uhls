"""Shared vocabulary for retained addressed-memory transactions."""

from __future__ import annotations

import re


MEM_CONTEXT_TYPE = "u32"
MEM_ADDRESS_TYPE = "u32"


def memory_element_type(type_name: object) -> str | None:
    """Return the element type of a typed whole-array reference, if present."""
    if not isinstance(type_name, str):
        return None
    match = re.fullmatch(r"memref<([iu][1-9][0-9]*)(?:,\s*[1-9][0-9]*)?>", type_name)
    return match.group(1) if match else None


def is_memory_operation(node) -> bool:
    return node.opcode in {"load", "store"}


def memory_endpoint(node) -> str:
    return f"{node.id}_mem"


def memory_byte_count(element_type: str) -> int:
    if not re.fullmatch(r"[iu][1-9][0-9]*", element_type) or int(element_type[1:]) % 8:
        raise ValueError(f"handshaked memory requires a byte-sized integer element, got '{element_type}'")
    return int(element_type[1:]) // 8
