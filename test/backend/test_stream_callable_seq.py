"""Selected stream package signatures drive bodyless fork sequencing."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.callable_imports import imported_contract
from uhls.backend.hls.lib.callable import export_callable_library
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.backend.hls.uglir import lower_fsm_to_uglir
from uhls.middleend.uir import parse_module, pretty
from test.backend.test_modular_rtl import _library_and_graph
from test.regression.stream_memory_loops.cases import cases


class StreamCallableSequencingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="uhls-stream-seq-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.output = Path(cls.temporary.name)
        cls.library, cls.graph = _library_and_graph()
        cls.parent, child = cases()["four"].source.split("func consume", 1)
        standalone = lower_module_to_seq(parse_module("func consume" + child), top="consume")
        for lower in (lambda d: lower_seq_to_alloc(d, executability_graph=cls.graph),
                      lower_alloc_to_sched, lower_sched_to_bind, lower_bind_to_fsm):
            standalone = lower(standalone)
        package = export_callable_library(standalone, cls.output / "consumer.uhlslib", cls.library,
                                          Path(__file__).resolve().parents[2] / "src/uhls/backend/hls/impl/generic")
        cls.library.update(package["components"])

    def _seq(self, source, bindings=None):
        return lower_module_to_seq(parse_module(source), top="memory_loop",
                                   call_bindings={"consume": "callable_consume"} if bindings is None else bindings,
                                   component_library=self.library)

    def test_bodyless_import_roundtrips_without_a_child_controller_or_definition(self):
        design = self._seq(self.parent)
        for lower in (lambda d: lower_seq_to_alloc(d, executability_graph=self.graph),
                      lower_alloc_to_sched, lower_sched_to_bind, lower_bind_to_fsm, None):
            text = format_uhir(design)
            design = parse_uhir(text)
            self.assertEqual(format_uhir(design), text)
            region = design.get_region("proc_consume")
            self.assertEqual([node.opcode for node in region.nodes], ["nop", "nop"])
            self.assertEqual(imported_contract(region)["stream"]["bound"], 4)
            if lower:
                design = lower(design)
        self.assertEqual([controller.attributes["region"] for controller in design.controllers], ["proc_memory_loop"])
        hardware = lower_fsm_to_uglir(design, component_library=self.library)
        self.assertEqual([module.name for module in hardware.modules], ["uhls_fn_memory_loop"])
        self.assertEqual([(r.value, r.target) for r in hardware.resources if r.kind == "inst" and r.id == "u_proc_consume"],
                         [("uhls_fn_consume", "callable_consume")])

    def test_selected_package_overrides_source_without_normalizing_its_unused_body(self):
        unused = """func consume(input:istream<u32>) -> u32
local ignored:stream<u32> depth=1
block entry:
    result:u32 = call unavailable(ignored)
    ret result
"""
        before = deepcopy(self.library)
        module = parse_module(self.parent + unused)
        source_text = pretty(module)
        expected = format_uhir(self._seq(self.parent))
        actual = lower_module_to_seq(module, top="memory_loop", call_bindings={"consume": "callable_consume"},
                                     component_library=self.library)
        self.assertEqual(format_uhir(actual), expected)
        self.assertEqual(pretty(module), source_text)
        self.assertEqual(self.library, before)

    def test_imported_fork_still_checks_type_direction_and_exclusive_ownership(self):
        for source in (self.parent.replace("task<u32>", "task<u16>"),
                       self.parent.replace("consume(q)", "consume(q.writer)"),
                       self.parent.replace("stream<u32>", "stream<u16>"),
                       self.parent.replace("    value:u32 = load", "    stolen:u32 = pop q.reader\n    value:u32 = load")):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self._seq(source)
        with self.assertRaisesRegex(ValueError, "known stream parameter"):
            self._seq(self.parent, bindings={})


if __name__ == "__main__":
    unittest.main()
