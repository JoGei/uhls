"""Timing contracts for capacity-one scalar modules and their composition.

All cycle counts start at the edge accepting a procedure request. Response
visibility means valid is asserted *after* the named edge; retirement can
therefore occur on the following edge. The analysis never replaces a call's
accepted-transfer event with an estimate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from uhls.backend.hls.lib import resolve_component_definition
from uhls.backend.hls.callable_imports import imported_contract, validate_imported_procedures
from uhls.backend.hls.streams import is_stream_operation
from uhls.backend.hls.memory import is_memory_operation
from uhls.backend.hls.uhir.model import UHIRDesign, UHIRNode, UHIRRegion
from .regions import ensure_modular_value_dependencies, procedure_regions


_PREFIX = "contract_"
_VERSION = "scalar_dependency_v1"
_COMPOSITION_ASSUMPTIONS = (
    "fixed_primitives", "dedicated_storage", "capacity_one",
    "registered_round_robin", "eager_internal_responses", "no_reset",
)


@dataclass(frozen=True)
class ResponseTiming:
    """Proven post-edge response-visibility bounds in the closed composition."""

    lower: int | None
    upper: int | None
    has_calls: bool

    @property
    def kind(self) -> str:
        if self.lower is None or self.upper is None:
            return "unknown"
        return "exact" if self.lower == self.upper else "bounded"


def _source(region: UHIRRegion) -> UHIRNode:
    return next(node for node in region.nodes if node.attributes.get("role") == "source")


def infer_modular_timing(design: UHIRDesign, *, validate: bool = False) -> dict[str, ResponseTiming]:
    """Infer each definition once; separately account for shared-service waits.

    A callable with external service ports has unknown unconditional latency.
    Its closed generated composition can have finite bounds: fixed primitive
    service, round-robin routing, and eager internal response capture discharge
    the progress obligations. Metadata is checked again against the actual
    bound/controller/library inputs before glue emits that composition.
    """
    from .hierarchy import modular_predecessors, modular_static_phases

    groups = procedure_regions(design)
    ensure_modular_value_dependencies(design, groups)
    imports = validate_imported_procedures(design)
    symbol_regions = {_source(members[0]).attributes["symbol"]: name for name, members in groups.items()}
    regions = {region.id: region for region in design.regions}
    counts = Counter(
        node.attributes["child"]
        for region in design.regions for node in region.nodes if node.opcode == "call"
    )
    counts.update(symbol_regions[service["symbol"]] for contract in imports.values() for service in contract["services"])
    contracts: dict[str, ResponseTiming] = {}
    visiting: set[str] = set()

    def visit(region_id: str) -> ResponseTiming:
        if region_id in contracts:
            return contracts[region_id]
        if region_id in visiting:
            raise ValueError(f"modular timing requires acyclic calls at '{region_id}'")
        visiting.add(region_id)
        members = groups[region_id]
        region = members[0]
        if _source(region).attributes.get("control_model") != "dependency":
            raise ValueError(f"modular timing for '{region_id}' requires dependency scheduling; rerun sched")
        if region_id in imports:
            contract = imports[region_id]
            for service in contract["services"]:
                visit(symbol_regions[service["symbol"]])
            timing = ResponseTiming(None, None, bool(contract["services"]))
            _store_or_validate(_source(region), {
                "version": _VERSION, "start_event": "req_fire", "end_event": "resp_valid",
                "edge_convention": "post_edge", "response_kind": "unknown", "retirement_kind": "unknown",
                "composed_response_kind": "unknown", "composed_no_stall_ii_kind": "unknown",
                "unknown_reason": "opaque_callable_service", "uncontended_estimate_kind": "unknown",
            }, validate=validate, context=region_id)
            contracts[region_id] = timing
            visiting.remove(region_id)
            return timing
        calls = {node.id: node for member in members for node in member.nodes if node.opcode == "call"}
        children = {node_id: visit(node.attributes["child"]) for node_id, node in calls.items()}

        has_memory = any(is_memory_operation(node) for member in members for node in member.nodes)
        has_streams = any(is_stream_operation(node) for member in members for node in member.nodes)
        unknown = has_memory or has_streams or any(node.opcode == "loop" for member in members for node in member.nodes) or any(
            child.kind == "unknown" for child in children.values()
        )

        def finish_times(upper: bool) -> int:
            region_finished: dict[str, int] = {}

            def region_finish(local: UHIRRegion) -> int:
                if local.id in region_finished:
                    return region_finished[local.id]
                predecessors = modular_predecessors(local)
                phases = modular_static_phases(local)
                phase_by_node = {node.id: phase for phase, nodes in phases.items() for node in nodes}
                node_by_id = {node.id: node for node in local.nodes}
                completed: dict[str, int] = {}
                phase_bases: dict[int, int] = {}
                pending: set[tuple[str, object]] = set()

                def phase_base(phase: int) -> int:
                    if phase in phase_bases:
                        return phase_bases[phase]
                    key = ("phase", phase)
                    if key in pending:
                        raise ValueError(f"modular timing found cyclic phase dependencies in '{local.id}'")
                    pending.add(key)
                    ids = {node.id for node in phases[phase]}
                    external = {pred for node_id in ids for pred in predecessors[node_id] if pred not in ids}
                    base = max((finish(pred) for pred in external), default=0)
                    pending.remove(key)
                    phase_bases[phase] = base
                    return base

                def finish(node_id: str) -> int:
                    if node_id in completed:
                        return completed[node_id]
                    key = ("node", node_id)
                    if key in pending:
                        raise ValueError(f"modular timing found cyclic dependencies in '{local.id}'")
                    pending.add(key)
                    node = node_by_id[node_id]
                    if node.opcode == "call":
                        child = children[node_id]
                        base = max((finish(pred) for pred in predecessors[node_id]), default=0)
                        # Registered routing, child visibility, response transfer.
                        bound = child.upper if upper else child.lower
                        # Unknown paths are still traversed to check dependencies.
                        # Their placeholder cost is never published as a bound.
                        service = (0 if bound is None else bound) + 3
                        if upper:
                            service *= counts[node.attributes["child"]]
                        result = base + service
                    elif is_memory_operation(node) or is_stream_operation(node):
                        # Traverse dependencies for validation, without inventing
                        # a bounded external memory service time.
                        result = max((finish(pred) for pred in predecessors[node_id]), default=0)
                    elif node.opcode == "branch":
                        base = max((finish(pred) for pred in predecessors[node_id]), default=0)
                        arm_times = [region_finish(regions[node.attributes[key]])
                                     for key in ("true_child", "false_child")]
                        # Capture selection, run one arm, then observe its completion.
                        result = base + 2 + (max(arm_times) if upper else min(arm_times))
                    elif node.opcode == "loop":
                        base = max((finish(pred) for pred in predecessors[node_id]), default=0)
                        region_finish(regions[node.attributes["header_child"]])
                        region_finish(regions[node.attributes["body_child"]])
                        result = base  # Structural validation only; trip count is not proved.
                    elif node_id in phase_by_node:
                        result = phase_base(phase_by_node[node_id]) + node.attributes["end"] + 2
                    else:
                        result = 0
                    pending.remove(key)
                    completed[node_id] = result
                    return result

                result = max((finish(node_id) for node_id in predecessors), default=0)
                region_finished[local.id] = result
                return result

            # Only the selected branch arm contributes; inactive regions never block DONE.
            return region_finish(region) + 1

        lower, upper = finish_times(False), finish_times(True)
        timing = ResponseTiming(None if unknown else lower, None if unknown else upper, bool(calls))
        contracts[region_id] = timing
        visiting.remove(region_id)
        attrs = {
            "version": _VERSION,
            "start_event": "req_fire",
            "end_event": "resp_valid",
            "edge_convention": "post_edge",
            "response_kind": "unknown" if calls else timing.kind,
            "retirement_kind": "unknown",
            "composed_response_kind": timing.kind,
            "composed_no_stall_ii_kind": timing.kind,
        }
        if unknown:
            attrs.update(unknown_reason="stream_backpressure" if has_streams else "external_memory_service" if has_memory else "unproved_loop_or_callee_service", uncontended_estimate_kind="unknown")
        else:
            attrs.update(
                composed_response_lower=timing.lower, composed_response_upper=timing.upper,
                composed_assumptions=_COMPOSITION_ASSUMPTIONS,
                uncontended_estimate_kind="estimate", uncontended_estimate=timing.lower,
                estimate_assumptions=("idealized_ignore_contention", "fixed_primitives", "eager_internal_responses"),
                composed_no_stall_ii_lower=timing.lower + 2, composed_no_stall_ii_upper=timing.upper + 2,
                ii_assumptions=("continuous_req_valid", "continuous_resp_ready", *_COMPOSITION_ASSUMPTIONS),
            )
        if not calls and not unknown:
            if timing.kind == "exact":
                attrs["response_cycles"] = timing.lower
            else:
                attrs.update(response_lower=timing.lower, response_upper=timing.upper)
        _store_or_validate(_source(region), attrs, validate=validate, context=region_id)
        for node_id, call in calls.items():
            child = children[node_id]
            count = counts[call.attributes["child"]]
            call_attrs = {
                "version": _VERSION,
                "start_event": "req_valid_offer",
                "end_event": "resp_fire",
                "edge_convention": "post_edge",
                "callee_response_kind": "unknown" if child.has_calls else child.kind,
                "route_callers": count,
                "completion": "handshake",
            }
            if child.kind == "unknown":
                call_attrs["service_kind"] = "unknown"
            else:
                call_attrs.update(service_lower=child.lower + 3, service_upper=count * (child.upper + 3),
                                  service_assumptions=_COMPOSITION_ASSUMPTIONS)
            if not child.has_calls and child.kind != "unknown":
                if child.kind == "exact":
                    call_attrs["callee_response_cycles"] = child.lower
                else:
                    call_attrs.update(callee_response_lower=child.lower, callee_response_upper=child.upper)
            _store_or_validate(call, call_attrs, validate=validate, context=f"{region_id}/{node_id}")
        return timing

    for region_id in groups:
        visit(region_id)
    return contracts


def _store_or_validate(node: UHIRNode, facts: dict, *, validate: bool, context: str) -> None:
    expected = {_PREFIX + key: value for key, value in facts.items()}
    old = {key: value for key, value in node.attributes.items() if key.startswith(_PREFIX)}
    if validate:
        if old != expected:
            raise ValueError(f"stale modular timing contract at '{context}'; rerun sched/bind/fsm for this composition")
    else:
        for key in old:
            del node.attributes[key]
        node.attributes.update(expected)


def validate_modular_composition_timing(design: UHIRDesign, component_library=None) -> None:
    """Reject timing/storage/controller changes that invalidate a saved schedule."""
    from uhls.backend.hls.fsm.lower import (
        _build_modular_controller, _validate_modular_bind_timing, modular_controller_reserved_names,
    )

    # Legacy serial-phase artifacts do not contain the new timing promises.
    # Their existing validation/lowering path remains available.
    models = [_source(region).attributes.get("control_model") for region in design.regions]
    if any(model not in {None, "dependency"} for model in models):
        raise ValueError("unsupported modular control model; rerun sched/bind/fsm")
    if all(model is None for model in models):
        has_new_contract = any(
            any(key.startswith(_PREFIX) for key in node.attributes)
            for region in design.regions for node in region.nodes
        )
        has_new_controller = any(
            controller.attributes.get("control_model") == "dependency"
            for controller in design.controllers
        )
        if has_new_contract or has_new_controller:
            raise ValueError("missing dependency control model on a modular timing artifact; rerun sched/bind/fsm")
        return
    if any(model is None for model in models):
        raise ValueError("mixed serial and dependency modular control models; rerun sched/bind/fsm")
    _validate_modular_bind_timing(design)
    infer_modular_timing(design, validate=True)
    groups = procedure_regions(design)
    implemented_groups = {name: members for name, members in groups.items() if imported_contract(members[0]) is None}
    controllers = {controller.attributes.get("region"): controller for controller in design.controllers}
    if set(controllers) != set(implemented_groups) or len(controllers) != len(design.controllers):
        raise ValueError("modular composition requires one controller per source procedure and none for imported callables")
    resources = {resource.id: resource for resource in design.resources}
    if len(resources) != len(design.resources):
        raise ValueError("modular composition contains duplicate physical resources")
    used_resources: set[str] = set()
    reserved_names = modular_controller_reserved_names(design)
    for members in implemented_groups.values():
        region = members[0]
        capacity = _source(region).attributes.get("capacity")
        if type(capacity) is not int or capacity != 1:
            raise ValueError(f"modular timing for '{region.id}' requires capacity-one storage and admission")
        controller = controllers.get(region.id)
        if controller is None or controller != _build_modular_controller(
            region, controller.attributes.get("encoding"), reserved_names=reserved_names, regions=members,
        ):
            raise ValueError(f"stale modular controller for '{region.id}'; rerun fsm after schedule changes")
        for node in (node for member in members for node in member.nodes):
            if node.result_type is not None and node.opcode != "const":
                register = resources.get(node.attributes.get("result_register"))
                if register is None or register.kind != "reg" or register.value != node.result_type:
                    raise ValueError(f"modular result '{region.id}/{node.id}' requires matching reserved storage")
                if register.id in used_resources:
                    raise ValueError(f"modular result '{region.id}/{node.id}' aliases live invocation storage")
                used_resources.add(register.id)
            component = node.attributes.get("class")
            if component in {"CTRL", "ADAPT"}:
                continue
            resource = resources.get(node.attributes.get("bind"))
            if resource is None or resource.kind != "fu" or resource.value != component:
                raise ValueError(f"modular primitive '{region.id}/{node.id}' has a stale resource binding; rerun bind")
            if resource.id in used_resources:
                raise ValueError(f"modular primitive '{region.id}/{node.id}' requires a dedicated resource")
            used_resources.add(resource.id)
            delay, interval = node.attributes.get("delay"), node.attributes.get("ii")
            if type(delay) is not int or type(interval) is not int or not 1 <= interval <= delay:
                raise ValueError(f"modular primitive '{region.id}/{node.id}' requires fixed 1 <= ii <= delay")
            if component_library is None:
                continue
            _, _, definition = resolve_component_definition(component_library, component)
            support = definition.get("supports", {}).get(node.opcode, {})
            if (type(support.get("d")) is not int or type(support.get("ii")) is not int
                    or support.get("d") != delay or support.get("ii") != interval):
                raise ValueError(
                    f"modular primitive timing changed for '{region.id}/{node.id}' ({component}); "
                    "rerun alloc/sched/bind/fsm with the selected library"
                )
