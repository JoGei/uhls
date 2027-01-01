"""Conservative procedure-owned resources for retained handshake calls."""

from __future__ import annotations

import re

from uhls.backend.hls.uhir.model import UHIRDesign, UHIRResource
from uhls.backend.hls.callable_imports import validate_imported_procedures
from uhls.backend.hls.streams import is_stream_operation
from uhls.backend.hls.memory import is_memory_operation

from .interfaces import OperationBinderBase, OperationBindingResult
from uhls.backend.hls.sched.regions import is_loop_carry, procedure_regions


def bind_modular_operations(design: UHIRDesign, *, flatten: bool = False) -> OperationBindingResult:
    """Allocate dedicated local FUs and result storage without call expansion.

    Register lifetimes cross arbitrarily long call stalls, so integer global
    live intervals cannot describe them. Explicit result-register ownership
    keeps those values stable until the next accepted procedure invocation.
    """
    helper = OperationBinderBase()
    helper.validate_sched_stage(design)
    procedure_regions(design)
    validate_imported_procedures(design)
    if flatten:
        raise ValueError("modular binding preserves procedures; use explicit source inline/unroll transforms instead of --flatten")
    resources: list[UHIRResource] = []
    node_bindings: dict[str, str] = {}
    result_registers: dict[str, str] = {}
    used_ids: set[str] = set()
    seen_nodes: set[str] = set()
    for region in design.regions:
        if region.kind not in {"procedure", "basicblock", "empty"}:
            raise ValueError(f"modular scalar binding requires owned control regions, got '{region.id}'")
        for node in region.nodes:
            if node.id in seen_nodes:
                raise ValueError(f"modular binding requires globally unique node identifiers, got '{node.id}'")
            seen_nodes.add(node.id)
            phase = node.attributes.get("phase")
            if not isinstance(phase, int) or phase < 0:
                raise ValueError(f"modular node '{region.id}/{node.id}' requires a nonnegative phase")
            helper.get_node_interval(region, node)
            class_name = node.attributes.get("class")
            if not isinstance(class_name, str) or not class_name:
                raise ValueError(f"modular node '{region.id}/{node.id}' is missing its allocated class")
            if class_name not in {"CTRL", "ADAPT"}:
                resource_id = _resource_id(f"fu_{region.id}_{node.id}", used_ids)
                resources.append(UHIRResource("fu", resource_id, class_name))
                node_bindings[node.id] = resource_id
            if node.result_type is None or node.opcode == "const":
                continue
            if node.opcode != "call" and not is_memory_operation(node) and not is_stream_operation(node) and not is_loop_carry(node) and not isinstance(node.attributes.get("capture_step"), int):
                raise ValueError(f"modular result '{region.id}/{node.id}' requires a concrete capture_step")
            register_id = _resource_id(f"r_{region.id}_{node.id}", used_ids)
            resources.append(UHIRResource("reg", register_id, node.result_type))
            result_registers[node.id] = register_id
    return OperationBindingResult(
        tuple(resources), node_bindings,
        metadata={"mode": "modular", "storage_model": "dedicated_results", "result_registers": result_registers},
    )


def _resource_id(candidate: str, used_ids: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_]", "_", candidate)
    resource_id = base
    index = 1
    while resource_id in used_ids:
        resource_id = f"{base}_{index}"
        index += 1
    used_ids.add(resource_id)
    return resource_id
