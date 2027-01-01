"""Bodyless stream tasks keep type and endpoint-ownership verification."""

from copy import deepcopy
import unittest

from uhls.middleend.uir import Function, Parameter, parse_module, pretty, verify_module
from test.regression.stream_memory_loops.cases import cases


class ExternalStreamSignatureTests(unittest.TestCase):
    def setUp(self):
        self.source = cases()["four"].source.split("func consume", 1)[0]
        self.header = Function("consume", [Parameter("input", "istream<u32>")], return_type="u32")

    def test_external_header_verifies_bodyless_fork_without_inserting_a_body(self):
        module = parse_module(self.source)
        before = pretty(module)
        with self.assertRaisesRegex(ValueError, "defined task function"):
            verify_module(module, require_ssa=True)
        verify_module(module, require_ssa=True, external_signatures={"consume": self.header})
        self.assertEqual(pretty(module), before)
        self.assertEqual([function.name for function in module.functions], ["memory_loop"])
        self.assertEqual(self.header.blocks, [])

    def test_selected_header_checks_types_and_endpoint_delegation(self):
        for source in (self.source.replace("task<u32>", "task<u16>"),
                       self.source.replace("fork consume(q)", "fork consume(q.writer)"),
                       self.source.replace("stream<u32>", "stream<u16>"),
                       self.source.replace("    value:u32 = load", "    stolen:u32 = pop q.reader\n    value:u32 = load")):
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    verify_module(parse_module(source), require_ssa=True,
                                  external_signatures={"consume": self.header})

    def test_external_headers_cannot_replace_or_smuggle_source_bodies(self):
        module = parse_module(cases()["four"].source)
        with self.assertRaisesRegex(ValueError, "conflicts with a source"):
            verify_module(module, external_signatures={"consume": self.header})
        for header in (module.functions[1], Function("other", return_type="u32")):
            with self.assertRaisesRegex(ValueError, "bodyless function headers"):
                verify_module(parse_module(self.source), external_signatures={"consume": header})
        malformed = deepcopy(self.header)
        malformed.params.append(malformed.params[0])
        with self.assertRaisesRegex(ValueError, "unique parameters"):
            verify_module(parse_module(self.source), external_signatures={"consume": malformed})


if __name__ == "__main__":
    unittest.main()
