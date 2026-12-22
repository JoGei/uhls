"""Callable ASIC bundles share copied HDL dependencies across physical instances."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from uhls.backend.hls.impl.macros import collect_flow_macros
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.cli import _emit_asic_bundle
from uhls.frontend import lower_source_to_uir
from test.backend.test_callable_linking import _compile, _export, _glue, _load_package, _only
from test.backend.test_modular_rtl import _GENERIC, _library_and_graph


class CallableASICBundleTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(prefix="uhls-callable-asic-")
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        module = lower_source_to_uir("""
int32_t helper(int32_t x) { return x + 1; }
int32_t caller(int32_t x) { return helper(x) + x * 3; }
""")
        generic, _ = _library_and_graph()
        package = _export(self, self.root / "package", _only(module, "helper"), "helper", generic)
        self.library = _load_package(package)
        fsm = _compile(self, _only(module, "caller"), "caller", self.library, {"helper": "callable_helper"})
        self.design = parse_uglir(format_uglir(_glue(self, fsm, self.library)))

    def emit(self, library=None):
        return _emit_asic_bundle(
            self.design, target="ihp130", component_library=self.library if library is None else library,
            library_root=_GENERIC.parent, outdir=self.root / "asic", clock_period_ns=10.0,
            reset_name="sync+active_hi",
        )

    def test_saved_glue_bundle_deduplicates_package_and_source_primitive_paths(self):
        original = collect_flow_macros("ihp130", self.design, self.library)
        original_paths = {Path(path).resolve() for macro in original for path in macro.verilog_sources}
        self.assertGreater(len(original_paths), len({path.read_bytes() for path in original_paths}))
        bundle = self.emit()
        payload = json.loads((bundle / "macros.json").read_text())
        self.assertEqual({entry["instance"] for entry in payload}, {macro.instance_name for macro in original})
        self.assertTrue(any(entry["component"] == "callable_helper" for entry in payload))
        macro_paths = {(bundle / path).resolve() for entry in payload for path in entry["verilog_sources"]}
        self.assertEqual(len(macro_paths), len({path.read_bytes() for path in macro_paths}))
        for config in (bundle / "orfs.mk", bundle / "orfs" / "config.mk"):
            line = next(line for line in config.read_text().splitlines() if line.startswith("export VERILOG_FILES ="))
            sources = [(config.parent / path).resolve() for path in line.partition("=")[2].split()]
            self.assertTrue(all(source.is_file() for source in sources))
            self.assertEqual(len(sources), len(set(sources)))
            self.assertEqual(len(sources), len({source.read_bytes() for source in sources}))
            self.assertTrue(macro_paths.issubset(sources))

    def test_bundle_revalidates_saved_callable_contract(self):
        library = deepcopy(self.library)
        library["callable_helper"]["callable"]["signature"]["return_type"] = "i64"
        library["callable_helper"]["ports"]["result"]["type"] = "i64"
        with self.assertRaisesRegex(ValueError, "stale callable contract"):
            self.emit(library)


if __name__ == "__main__":
    unittest.main()
