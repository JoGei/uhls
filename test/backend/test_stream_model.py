"""Finite-profile and saved-controller validation for generated stream models."""

from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.streams import StreamConnection
from uhls.backend.hls.uhir import UHIRPort, format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.backend.hls.verify import export_stream_model, validate_stream_composition
from uhls.frontend import lower_source_to_uir

from test.backend.test_modular_rtl import _library_and_graph


_PRODUCER = """
uint8_t producer(uhls_stream_writer_u8 A, uhls_stream_writer_u8 B) {
    uhls_stream_write(A, (uint8_t)10);
    uhls_stream_write(A, (uint8_t)11);
    uhls_stream_write(B, (uint8_t)20);
    uhls_stream_write(B, (uint8_t)21);
    return (uint8_t)0;
}
"""
_CONSUMER = """
uint8_t consumer(uhls_stream_reader_u8 A, uhls_stream_reader_u8 B) {
    uint8_t a = uhls_stream_read(B);
    uint8_t b = uhls_stream_read(B);
    uint8_t c = uhls_stream_read(A);
    uint8_t d = uhls_stream_read(A);
    return a + b + c + d;
}
"""


def _compile(source, top):
    _, graph = _library_and_graph()
    seq = lower_module_to_seq(lower_source_to_uir(source), top=top)
    alloc = lower_seq_to_alloc(seq, executability_graph=graph)
    return lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(alloc)))


class StreamModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stages = {"p": _compile(_PRODUCER, "producer"), "c": _compile(_CONSUMER, "consumer")}
        cls.connections = tuple(StreamConnection(name.lower(), "p", name, "c", name) for name in ("A", "B"))

    def test_roundtripped_generated_controllers_retain_identity_and_scope(self):
        before = {name: format_uhir(stage) for name, stage in self.stages.items()}
        stages = {name: parse_uhir(text) for name, text in before.items()}
        model = export_stream_model(stages, self.connections)
        self.assertEqual(model.metadata["model_sha256"], hashlib.sha256(model.promela.encode()).hexdigest())
        self.assertEqual([item["count"] for item in model.metadata["connections"]], [2, 2])
        self.assertEqual(model.metadata["stages"]["p"]["function"], "producer")
        self.assertEqual(model.metadata["stages"]["c"]["function"], "consumer")
        self.assertEqual({node["opcode"] for node in model.metadata["stages"]["p"]["nodes"]}, {"push"})
        self.assertEqual({node["opcode"] for node in model.metadata["stages"]["c"]["nodes"]}, {"pop"})
        self.assertEqual({parameter["type"] for parameter in model.metadata["stages"]["p"]["parameters"]},
                         {"ostream<u8>"})
        self.assertEqual({parameter["type"] for parameter in model.metadata["stages"]["c"]["parameters"]},
                         {"istream<u8>"})
        for name, stage in stages.items():
            info = model.metadata["stages"][name]
            self.assertEqual(info["fsm_sha256"], hashlib.sha256(before[name].encode()).hexdigest())
            self.assertEqual(set(info["model_registers"]),
                             {item.split(":")[0] for item in stage.controllers[0].attributes["registers"]})
            self.assertEqual(format_uhir(stage), before[name])
        self.assertEqual(json.loads(json.dumps(model.metadata)), model.metadata)
        self.assertIn("payload/result values omitted", model.metadata["scope"])

    def test_wiring_requires_exclusive_typed_balanced_finite_channels(self):
        a, b = self.connections
        cases = {
            "unbound": ((a,), "unbound endpoints"),
            "fanout": ((a, replace(b, producer_port="A")), "exclusive point-to-point"),
            "unknown": ((replace(a, consumer_port="missing"), b), "unknown endpoint"),
            "direction": ((replace(a, producer="c", consumer="p"), b), "directions"),
            "depth": ((replace(a, depth=0), b), "positive finite"),
            "duplicate": ((a, replace(b, name="a")), "duplicate stream connection"),
        }
        for label, (connections, message) in cases.items():
            with self.subTest(case=label), self.assertRaisesRegex(ValueError, message):
                validate_stream_composition(self.stages, connections)
        short = _CONSUMER.replace("uint8_t d = uhls_stream_read(A);", "uint8_t d = (uint8_t)0;")
        with self.assertRaisesRegex(ValueError, "unequal transfer counts"):
            validate_stream_composition({**self.stages, "c": _compile(short, "consumer")}, self.connections)
        wide = _CONSUMER.replace("uint8_t", "uint16_t").replace("reader_u8", "reader_u16")
        with self.assertRaisesRegex(ValueError, "incompatible element types"):
            validate_stream_composition({**self.stages, "c": _compile(wide, "consumer")}, self.connections)

    def test_saved_control_changes_and_datapath_guards_are_rejected(self):
        changed = copy.deepcopy(self.stages)
        controller = changed["p"].controllers[0]
        offer = next(emit for emit in controller.emits if "stream_node" in emit.attributes)
        offer.attributes["when"] = "true"
        with self.assertRaisesRegex(ValueError, "stale modular controller"):
            export_stream_model(changed, self.connections)
        changed = copy.deepcopy(self.stages)
        controller = changed["c"].controllers[0]
        data_register = next(resource.id for resource in changed["c"].resources if resource.kind == "reg")
        controller.transitions[1].attributes["when"] = f"{data_register} == 0"
        with self.assertRaisesRegex(ValueError, "communication control depends on unsupported/datapath"):
            export_stream_model(changed, self.connections)
        changed = copy.deepcopy(self.stages)
        changed["p"].controllers[0].transitions[1].attributes["when"] = "unknown_function()"
        with self.assertRaisesRegex(ValueError, "unsupported stream controller expression"):
            export_stream_model(changed, self.connections)

    def test_local_fifo_metadata_does_not_silently_extend_proof_scope(self):
        changed = copy.deepcopy(self.stages)
        source = next(node for node in changed["p"].regions[0].nodes if node.attributes.get("role") == "source")
        source.attributes["local_streams"] = '{"q":{"depth":1,"element_type":"u8"}}'
        with self.assertRaisesRegex(ValueError, "function-local FIFOs or fork/join hierarchy"):
            export_stream_model(changed, self.connections)

    def test_scalar_arguments_and_cyclic_stage_graph_are_outside_profile(self):
        changed = copy.deepcopy(self.stages)
        source = next(node for node in changed["p"].regions[0].nodes if node.attributes.get("role") == "source")
        source.attributes["params"] += ("x",)
        source.attributes["param_types"] += ("u8",)
        changed["p"].inputs.append(UHIRPort("input", "x", "u8"))
        with self.assertRaisesRegex(ValueError, "only supports endpoint parameters"):
            validate_stream_composition(changed, self.connections)
        relay = _compile("""uint8_t relay(uhls_stream_reader_u8 A, uhls_stream_writer_u8 B) {
            uint8_t x = uhls_stream_read(A); uhls_stream_write(B, x); return x;
        }""", "relay")
        with self.assertRaisesRegex(ValueError, "acyclic stage graph"):
            validate_stream_composition({"r0": relay, "r1": relay}, (
                StreamConnection("a", "r0", "B", "r1", "A"),
                StreamConnection("b", "r1", "B", "r0", "A"),
            ))


if __name__ == "__main__":
    unittest.main()
