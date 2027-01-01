from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.lib.callable import (
    export_callable_library, validate_callable_component, validate_callable_contract,
)
from uhls.backend.hls.lib.component_library import validate_component_library
from uhls.backend.hls.lib.merge_component_libraries import merged_component_library_payload
from uhls.backend.hls.uhir import lower_module_to_seq, lower_seq_to_alloc
from uhls.frontend import lower_source_to_uir
from test.backend.test_modular_rtl import _library_and_graph


_SOURCE = """
int32_t leaf(int32_t x, int32_t A[4]) {
    A[0] = x + 1;
    return A[0];
}
int32_t package_top(int32_t x, int32_t A[4]) {
    return leaf(x, A) + 3;
}
"""


class CallableContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library, graph = _library_and_graph()
        seq = lower_module_to_seq(lower_source_to_uir(_SOURCE), top="package_top")
        alloc = lower_seq_to_alloc(seq, executability_graph=graph)
        cls.fsm = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(alloc)))
        cls.workspace = tempfile.TemporaryDirectory()
        cls.root = Path(cls.workspace.name)
        cls.package_path = cls.root / "original" / "package.uhlslib.json"
        cls.package = export_callable_library(cls.fsm, cls.package_path, cls.library, Path.cwd())

    @classmethod
    def tearDownClass(cls):
        cls.workspace.cleanup()

    def test_exported_service_abi_effects_and_local_hdl(self):
        components = self.package["components"]
        self.assertEqual(set(components), {"callable_package_top", "callable_leaf"})
        top = components["callable_package_top"]
        contract = validate_callable_component("callable_package_top", top, components)
        self.assertEqual(contract["effects"]["memory"], "read_write")
        self.assertEqual(contract["memory"], [])
        self.assertEqual(contract["timing"], {"kind": "unknown"})
        self.assertEqual(contract["services"][0]["component"], "callable_leaf")
        self.assertEqual(contract["services"][0]["arguments"], [None, "A"])
        self.assertEqual(top["ports"]["A"], {"dir": "input", "type": "u32"})
        local_text = (self.package_path.parent / top["hdl"]["sources"][0]).read_text()
        self.assertIn("module uhls_fn_package_top", local_text)
        self.assertNotIn("uhls_fn_leaf", local_text)
        self.assertIn(contract["services"][0]["id"] + "_req_valid", local_text)
        leaf = components["callable_leaf"]
        self.assertEqual([access["operation"] for access in leaf["callable"]["memory"]], ["store", "load"])
        for component in components.values():
            self.assertTrue(component["hdl"]["sources"])
            for source in component["hdl"]["sources"]:
                self.assertFalse(Path(source).is_absolute())
                self.assertNotIn("$", source)
                self.assertTrue((self.package_path.parent / source).is_file())

    def test_rejects_contract_profiles_and_wrong_ports(self):
        original = self.package["components"]["callable_leaf"]
        mutations = [
            lambda c: c["callable"].update(version=True),
            lambda c: c["callable"]["protocol"].update(capacity=2),
            lambda c: c["callable"]["protocol"]["reset"].update(kind="async"),
            lambda c: c["callable"]["protocol"]["reset"].update(active="invalid"),
            lambda c: c["callable"]["protocol"]["reset"].update(port="rst_n"),
            lambda c: c["callable"]["protocol"]["reset"].pop("active"),
            lambda c: c["callable"]["protocol"]["reset"].update(active="lo"),
            lambda c: c["ports"]["rst"].update(active="lo"),
            lambda c: c["callable"]["effects"].update(state="persistent"),
            lambda c: c["callable"]["effects"].update(memory="none"),
            lambda c: c["callable"].update(timing={"kind": "exact", "latency": 5}),
            lambda c: c["callable"]["flow_control"].update(request_requires_ready=True),
            lambda c: c["callable"]["signature"]["params"][0].update(type="f32"),
            lambda c: c["callable"]["memory"][0].update(parameter="missing"),
            lambda c: c["ports"].pop("req_ready"),
            lambda c: c["ports"]["req_valid"].update(dir="output"),
            lambda c: c["ports"].update(extra={"dir": "input", "type": "i1"}),
            lambda c: c.update(kind="pipelined"),
            lambda c: c["hdl"].update(sources=[]),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                component = deepcopy(original)
                mutate(component)
                with self.assertRaises(ValueError):
                    validate_component_library({"callable_leaf": component})

    def test_export_declares_low_reset_and_rejects_async_before_writing(self):
        output = self.root / "low" / "package.uhlslib.json"
        package = export_callable_library(self.fsm, output, self.library, Path.cwd(), reset="sync+active_lo")
        for component in package["components"].values():
            self.assertEqual(component["callable"]["protocol"]["reset"], {"port": "rst", "kind": "sync", "active": "lo"})
            self.assertEqual(component["ports"]["rst"], {"dir": "input", "type": "reset", "kind": "sync", "active": "lo"})
            text = (output.parent / component["hdl"]["sources"][0]).read_text()
            self.assertIn("!rst", text)
        validate_component_library(package["components"])
        for reset in ("async+active_hi", "async+active_lo"):
            rejected = self.root / reset / "package.json"
            with self.assertRaisesRegex(ValueError, "synchronous reset"):
                export_callable_library(self.fsm, rejected, self.library, Path.cwd(), reset=reset)
            self.assertFalse(rejected.parent.exists())

    def test_services_require_matching_dependencies_and_no_cycles(self):
        originals = self.package["components"]
        with self.assertRaisesRegex(ValueError, "missing callable component"):
            validate_component_library({"callable_package_top": deepcopy(originals["callable_package_top"])})
        for mutate in (
            lambda c: c["callable_package_top"]["callable"]["services"][0].update(symbol="wrong"),
            lambda c: c["callable_package_top"]["callable"]["services"][0].update(arguments=[None, None]),
            lambda c: c["callable_package_top"]["callable"]["services"][0].update(arguments=["A", "A"]),
            lambda c: c["callable_package_top"]["callable"]["effects"].update(memory="none"),
        ):
            components = deepcopy(originals)
            mutate(components)
            with self.assertRaises(ValueError):
                validate_component_library(components)
        components = deepcopy(originals)
        top = components["callable_package_top"]
        top["callable"]["services"][0].update(symbol="package_top", component="callable_package_top")
        with self.assertRaisesRegex(ValueError, "cyclic"):
            validate_component_library(components)
        contract = deepcopy(originals["callable_package_top"]["callable"])
        self.assertEqual(validate_callable_contract(contract), contract)

    def test_fixed_actual_can_bind_unsized_memory_formal(self):
        components = deepcopy(self.package["components"])
        components["callable_leaf"]["callable"]["signature"]["params"][1]["type"] = "memref<i32>"
        validate_component_library(components)
        components["callable_leaf"]["callable"]["signature"]["params"][1]["type"] = "memref<i32, 8>"
        with self.assertRaisesRegex(ValueError, "mismatched type"):
            validate_component_library(components)

    @unittest.skipUnless(shutil.which("verilator"), "Verilator is required")
    def test_relocated_package_contains_all_primitive_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export_path = root / "before" / "package.uhlslib.json"
            export_callable_library(self.fsm, export_path, self.library, Path.cwd())
            shutil.copytree(export_path.parent, root / "after")
            shutil.rmtree(export_path.parent)
            relocated = root / "after" / export_path.name
            components = json.loads(relocated.read_text())["components"]
            validate_component_library(components)
            for component in components.values():
                result = subprocess.run([
                    "verilator", "--lint-only", "--top-module", component["hdl"]["module"],
                    "-Wno-fatal", *[str(relocated.parent / source) for source in component["hdl"]["sources"]],
                ], capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_merge_identical_relocated_callables_and_reject_conflicting_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            other = root / "other"
            shutil.copytree(self.package_path.parent, other)
            copy = other / self.package_path.name
            inputs = [self.package_path, copy]
            merged = merged_component_library_payload(inputs, root / "merged.uhlslib.json")
            self.assertEqual(set(merged["components"]), set(self.package["components"]))
            validate_component_library(merged["components"])
            changed_path = other / self.package["components"]["callable_leaf"]["hdl"]["sources"][0]
            changed_path.write_text(changed_path.read_text() + "\n// distinct implementation revision\n")
            with self.assertRaisesRegex(ValueError, "conflicting callable component 'callable_leaf'"):
                merged_component_library_payload(inputs, root / "merged.uhlslib.json")

    def test_export_preserves_defines_and_diagnoses_include_paths(self):
        library = deepcopy(self.library)
        library["GEN_ALU"]["hdl"]["defines"] = ["UHLS_PACKAGE_TEST=1"]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "package.uhlslib.json"
            package = export_callable_library(self.fsm, output, library, Path.cwd())
            self.assertEqual(package["components"]["callable_leaf"]["hdl"]["defines"], ["UHLS_PACKAGE_TEST=1"])
            library["GEN_ALU"]["hdl"]["include_dirs"] = [temporary]
            rejected_output = Path(temporary) / "rejected.uhlslib.json"
            with self.assertRaisesRegex(ValueError, "include_dirs"):
                export_callable_library(self.fsm, rejected_output, library, Path.cwd())
            self.assertFalse(rejected_output.exists())

    def test_export_rejects_stale_imported_contract_before_writing(self):
        library = {**deepcopy(self.library), **deepcopy(self.package["components"])}
        _, graph = _library_and_graph()
        seq = lower_module_to_seq(
            lower_source_to_uir(_SOURCE), top="package_top",
            call_bindings={"leaf": "callable_leaf"}, component_library=library,
        )
        fsm = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(
            lower_seq_to_alloc(seq, executability_graph=graph),
        )))
        library["callable_leaf"]["callable"]["provenance"]["regions"].append("different_implementation")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "stale.uhlslib.json"
            with self.assertRaisesRegex(ValueError, "stale callable contract"):
                export_callable_library(fsm, output, library, self.package_path.parent)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
