"""Opaque callable declarations through the existing scheduling pipeline."""

from copy import deepcopy
import json
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.callable_imports import imported_contract, validate_imported_procedures
from uhls.backend.hls.lib.callable import _expected_ports
from uhls.backend.hls.sched.hierarchy import modular_predecessors
from uhls.backend.hls.sched.timing_contracts import infer_modular_timing, validate_modular_composition_timing
from uhls.backend.hls.uhir import UHIRNode, UHIRRegionRef, UHIRResource, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from uhls.middleend.uir import parse_module
from test.backend.test_modular_rtl import _library_and_graph


def _contract(symbol, *, memory=False, services=()):
    return {
        "version": 1, "symbol": symbol,
        "signature": {"params": [{"name": "A", "type": "memref<i32, 8>"}] if memory else [{"name": "x", "type": "i32"}], "return_type": "i32"},
        "protocol": {"name": "uhls.req_resp", "version": 1, "capacity": 1, "ordering": "in_order", "clock": "clk",
                     "reset": {"port": "rst", "kind": "sync", "active": "hi"}, "response": "registered"},
        "effects": {"memory": "read_write" if memory else "none", "ordering": "source", "state": "invocation", "store_completion": "visible"},
        "timing": {"kind": "unknown"}, "services": list(services),
        "memory": [{"id": "original_load", "parameter": "A", "operation": "load", "type": "i32"}] if memory else [],
        "provenance": {"regions": [f"proc_{symbol}"]},
        "flow_control": {"request_stable_until_accept": True, "response_stable_until_accept": True,
                         "request_requires_ready": False, "response_requires_ready": False},
    }


def _library(*contracts):
    library, _ = _library_and_graph()
    for contract in contracts:
        symbol = contract["symbol"]
        library[f"callable_{symbol}"] = {
            "kind": "sequential", "parameters": {}, "supports": {}, "callable": deepcopy(contract),
            "hdl": {"language": "verilog", "module": f"uhls_fn_{symbol}", "source": f"{symbol}.v"},
        }
    for contract in contracts:
        library[f"callable_{contract['symbol']}"]["ports"] = _expected_ports(contract, library)
    return library


def _source(region):
    return next(node for node in region.nodes if node.attributes.get("role") == "source")


def _set_contract(region, contract):
    _source(region).attributes["import_contract"] = json.dumps(contract, sort_keys=True, separators=(",", ":"))


def _compile(module, library, bindings):
    _, graph = _library_and_graph()
    design = lower_module_to_seq(module, top="top", call_bindings=bindings, component_library=library)
    stages = {}
    for lower in (lambda value: lower_seq_to_alloc(value, executability_graph=graph), lower_alloc_to_sched,
                  lower_sched_to_bind, lower_bind_to_fsm, None):
        rendered = format_uhir(design)
        design = parse_uhir(rendered)
        if format_uhir(design) != rendered:
            raise AssertionError(f"unstable {design.stage} roundtrip")
        stages[design.stage] = deepcopy(design)
        if lower is not None:
            design = lower(design)
    return stages


_CALLER = """func top(x:i32) -> i32
block entry:
    first:i32 = call helper(x)
    second:i32 = call helper(first)
    ret second
"""


class CallableImportTests(unittest.TestCase):
    def test_bodyless_import_has_no_scheduled_body_controller_or_resources(self):
        library = _library(_contract("helper"))
        stages = _compile(parse_module(_CALLER), library, {"helper": "callable_helper"})
        for stage, design in stages.items():
            region = design.get_region("proc_helper")
            self.assertIsNotNone(imported_contract(region))
            self.assertEqual([node.opcode for node in region.nodes], ["nop", "nop"])
            self.assertFalse(any(resource.target == region.id for resource in design.resources))
        fsm = stages["fsm"]
        self.assertEqual([controller.attributes["region"] for controller in fsm.controllers], ["proc_top"])
        self.assertEqual(len([node for region in fsm.regions for node in region.nodes if node.opcode == "call"]), 2)
        self.assertEqual(fsm.resources and {resource.kind for resource in fsm.resources}, {"reg"})
        self.assertTrue(all(fact.kind == "unknown" for fact in infer_modular_timing(fsm, validate=True).values()))
        validate_modular_composition_timing(fsm, library)

    def test_binding_overrides_source_without_traversing_its_unsupported_body(self):
        module = lower_source_to_uir("""
        int32_t hidden(int32_t x) { int32_t local[8]; local[0] = x; return local[0]; }
        int32_t helper(int32_t original_name) { return hidden(original_name); }
        int32_t top(int32_t x) { return helper(x); }
        """)
        library = _library(_contract("helper"))
        fsm = _compile(module, library, {"helper": "callable_helper"})["fsm"]
        self.assertEqual({region.id for region in fsm.regions}, {"proc_top", "proc_helper"})
        self.assertEqual(imported_contract(fsm.get_region("proc_helper"))["signature"]["params"][0]["name"], "x")
        bad = deepcopy(library)
        bad["callable_helper"]["callable"]["signature"]["return_type"] = "u32"
        bad["callable_helper"]["ports"] = _expected_ports(bad["callable_helper"]["callable"], bad)
        with self.assertRaisesRegex(ValueError, "incompatible source signature"):
            lower_module_to_seq(module, top="top", call_bindings={"helper": "callable_helper"}, component_library=bad)

    def test_transitive_imported_services_share_one_declaration_without_fake_calls(self):
        service = {"id": "original_call", "symbol": "helper", "component": "callable_helper", "arguments": [None]}
        library = _library(_contract("helper"), _contract("left", services=[service]), _contract("right", services=[service]))
        module = parse_module(_CALLER.replace("helper(x)", "left(x)").replace("helper(first)", "right(first)"))
        fsm = _compile(module, library, {"left": "callable_left", "right": "callable_right"})["fsm"]
        self.assertEqual(set(validate_imported_procedures(fsm)), {"proc_helper", "proc_left", "proc_right"})
        self.assertEqual(len(fsm.controllers), 1)
        self.assertEqual(sum(node.opcode == "call" for region in fsm.regions for node in region.nodes), 2)
        for parent in ("proc_left", "proc_right"):
            self.assertEqual([ref.target for ref in fsm.get_region(parent).region_refs], ["proc_helper"])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            lower_module_to_seq(module, top="top", call_bindings={"left": "callable_left", "helper": "alternative"}, component_library=library)

    def test_imported_memory_effects_restore_order_across_aliases(self):
        module = parse_module("""func top(A:i32[8]) -> i32
block entry:
    store A[0:i32], 5:i32
    result:i32 = call helper(A)
    value:i32 = load A[0:i32]
    result2:i32 = add value, result
    ret result2
""")
        library = _library(_contract("helper", memory=True))
        clean = _compile(module, library, {"helper": "callable_helper"})
        allocated = clean["alloc"]
        top = allocated.get_region("proc_top")
        events = _source(top).attributes["effect_order"]
        effect_pairs = set(zip(events, events[1:]))
        top.edges = [edge for edge in top.edges if (edge.source, edge.target) not in effect_pairs]
        next(node for node in top.nodes if node.opcode == "call").attributes["effects"] = "pure"
        scheduled = lower_alloc_to_sched(allocated)
        dependencies = modular_predecessors(scheduled.get_region("proc_top"))
        self.assertTrue(all(earlier in dependencies[later] for earlier, later in zip(events, events[1:])))
        repaired = lower_bind_to_fsm(lower_sched_to_bind(scheduled))
        self.assertEqual(repaired.controllers, clean["fsm"].controllers)
        self.assertTrue(all(timing.kind == "unknown" for timing in infer_modular_timing(repaired).values()))

    def test_saved_opaque_shape_signature_metadata_and_ownership_are_validated(self):
        library = _library(_contract("helper"))
        clean = _compile(parse_module(_CALLER), library, {"helper": "callable_helper"})["fsm"]
        for change in ("body", "signature", "partial", "noncanonical", "controller", "storage", "local_delay", "class", "fixed_timing"):
            with self.subTest(change=change):
                design = deepcopy(clean)
                region = design.get_region("proc_helper")
                if change == "body": region.nodes.append(UHIRNode("fake_ret", "ret", ("x",)))
                if change == "signature": _source(region).attributes["param_types"] = ("u32",)
                if change == "partial": del _source(region).attributes["import_contract"]
                if change == "noncanonical": _source(region).attributes["import_contract"] += " "
                if change == "controller":
                    controller = deepcopy(design.controllers[0]); controller.attributes["region"] = region.id
                    design.controllers.append(controller)
                if change == "storage": design.resources.append(UHIRResource("reg", "hidden", "i32", region.id))
                if change == "local_delay": _source(region).attributes["delay"] = 1
                if change == "class": _source(region).attributes["class"] = "EWMS"
                if change == "fixed_timing": _source(region).attributes["contract_composed_response_upper"] = 1
                with self.assertRaisesRegex(ValueError, "imported|stale modular timing"):
                    validate_modular_composition_timing(design, library)

    def test_saved_import_service_cycles_and_stale_bindings_are_rejected(self):
        service = {"id": "call_helper", "symbol": "helper", "component": "callable_helper", "arguments": [None]}
        library = _library(_contract("helper"), _contract("left", services=[service]))
        module = parse_module(_CALLER.replace("helper", "left"))
        clean = _compile(module, library, {"left": "callable_left"})["seq"]
        for change in ("missing", "component", "recursive", "arguments"):
            with self.subTest(change=change):
                design = deepcopy(clean)
                left, helper = design.get_region("proc_left"), design.get_region("proc_helper")
                if change == "missing": design.regions.remove(helper)
                if change == "component": _source(helper).attributes["import_component"] = "different"
                if change == "recursive":
                    contract = deepcopy(imported_contract(helper))
                    contract["services"] = [{"id": "cycle", "symbol": "left", "component": "callable_left", "arguments": [None]}]
                    _set_contract(helper, contract); helper.region_refs = [UHIRRegionRef("proc_left")]
                if change == "arguments":
                    contract = deepcopy(imported_contract(left)); contract["services"][0]["arguments"] = []
                    _set_contract(left, contract)
                with self.assertRaisesRegex(ValueError, "imported"):
                    parse_uhir(format_uhir(design))

    def test_imported_signature_checks_call_arguments_and_rejects_missing_binding(self):
        library = _library(_contract("helper"))
        with self.assertRaisesRegex(ValueError, "missing component"):
            lower_module_to_seq(parse_module(_CALLER), top="top", call_bindings={"helper": "missing"}, component_library=library)
        wrong = parse_module(_CALLER.replace("helper(x)", "helper(1:u32)"))
        with self.assertRaisesRegex(ValueError, "argument 1.*expected"):
            _compile(wrong, library, {"helper": "callable_helper"})
        with self.assertRaisesRegex(ValueError, "defined req_resp procedure"):
            _compile(parse_module(_CALLER), library, {})

    def test_import_override_effects_replace_source_purity_transitively(self):
        module = lower_source_to_uir("""
        int32_t helper(int32_t x) { return x; }
        int32_t middle(int32_t x) { return helper(x); }
        int32_t top(int32_t x) { int32_t a = middle(x); return a + middle(x + 1); }
        """)
        contract = _contract("helper")
        contract["effects"]["memory"] = "read_write"  # Deliberately conservative opaque effects.
        library = _library(contract)
        stages = _compile(module, library, {"helper": "callable_helper"})
        calls = [node for node in stages["seq"].get_region("proc_top").nodes if node.opcode == "call"]
        self.assertTrue(all(node.attributes.get("effects") != "pure" for node in calls))
        dependencies = modular_predecessors(stages["sched"].get_region("proc_top"))
        self.assertIn(calls[0].id, dependencies[calls[1].id])

    def test_bodyless_void_call_keeps_completion_without_result_storage(self):
        contract = _contract("helper")
        contract["signature"]["return_type"] = "void"
        library = _library(contract)
        module = parse_module("func top(x:i32) -> i32\nblock entry:\n    call helper(x)\n    ret x\n")
        fsm = _compile(module, library, {"helper": "callable_helper"})["fsm"]
        call = next(node for node in fsm.get_region("proc_top").nodes if node.opcode == "call")
        self.assertNotIn("result_register", call.attributes)
        controller = fsm.controllers[0]
        self.assertIn(f"{call.id}_resp_valid", {port.name for port in controller.inputs})
        self.assertIn(f"{call.id}_resp_ready", {port.name for port in controller.outputs})


if __name__ == "__main__":
    unittest.main()
