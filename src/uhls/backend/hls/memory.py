"""Shared vocabulary for retained addressed-memory transactions."""

from __future__ import annotations

import json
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


def local_arrays(source: object) -> dict[str, dict]:
    """Validate complete, procedure-owned fixed-array declarations.

    Object names are semantic identities, not scalar selectors. The linker
    supplies their private selector inputs without adding source parameters.
    """
    attributes = source if isinstance(source, dict) else source.attributes
    raw = attributes.get("local_arrays")
    if raw is None:
        return {}
    if not isinstance(raw, str):
        raise ValueError("local_arrays requires canonical JSON with element_type and size; resequence the source")
    try:
        declarations = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("local_arrays must be a canonical JSON object string") from exc
    if not isinstance(declarations, dict) or json.dumps(declarations, sort_keys=True, separators=(",", ":")) != raw:
        raise ValueError("local_arrays must be a canonical JSON object string")
    parameters = set(attributes.get("params", ()))
    for name, spec in declarations.items():
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][\w$]*", name) is None or name in parameters:
            raise ValueError(f"invalid or colliding local array name '{name}'")
        if not isinstance(spec, dict) or set(spec) != {"element_type", "size"}:
            raise ValueError(f"local array '{name}' requires exactly element_type and size")
        if not isinstance(spec["element_type"], str):
            raise ValueError(f"local array '{name}' requires a byte-sized integer element type")
        memory_byte_count(spec["element_type"])
        if type(spec["size"]) is not int or not 1 <= spec["size"] <= 0xffffffff:
            raise ValueError(f"local array '{name}' requires an integer size in 1..0xffffffff")
    return declarations


def memory_types(source: object) -> dict[str, str]:
    """Map formal and owned whole-array identities to their semantic types."""
    attributes = source if isinstance(source, dict) else source.attributes
    result = {
        name: type_name
        for name, type_name in zip(attributes.get("params", ()), attributes.get("param_types", ()), strict=True)
        if memory_element_type(type_name) is not None
    }
    result.update((name, f"memref<{spec['element_type']},{spec['size']}>")
                  for name, spec in local_arrays(source).items())
    return result
