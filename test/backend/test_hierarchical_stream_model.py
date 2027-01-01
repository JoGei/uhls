"""Proof entry validates saved control and reports the exact finite hierarchy."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_sched_to_bind
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.backend.hls.verify import export_hierarchical_stream_model
from uhls.frontend import lower_source_to_uir

from test.backend.test_local_streams import _compile, _FORK
from test.backend.test_modular_rtl import _library_and_graph


class HierarchicalStreamModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fsm, _, cls.library = _compile(_FORK)

    def export(self, design=None, **options):
        return export_hierarchical_stream_model(
            self.fsm if design is None else design, component_library=self.library, **options)

    def test_roundtrip_preserves_input_and_reports_finite_scope(self):
        before = format_uhir(self.fsm)
        library_before = deepcopy(self.library)
        model = self.export()
        repeated = self.export(parse_uhir(before))
        self.assertEqual(model, repeated)
        self.assertEqual(format_uhir(self.fsm), before)
        self.assertEqual(self.library, library_before)
        self.assertEqual(model.metadata["fsm_sha256"], hashlib.sha256(before.encode()).hexdigest())
        self.assertEqual(model.metadata["model_sha256"], hashlib.sha256(model.promela.encode()).hexdigest())
        self.assertEqual(json.loads(json.dumps(model.metadata)), model.metadata)
        self.assertIn("one reset-free top invocation", model.metadata["scope"])
        self.assertEqual([(fifo["owner"], fifo["name"], fifo["depth"], fifo["writes"], fifo["reads"])
                          for fifo in model.metadata["fifos"]], [("proc_top", "q", 2, 1, 1)])
        self.assertEqual({unit["function"]: unit["expected"] for unit in model.metadata["procedures"]},
                         {"top": 1, "child": 1})
        self.assertTrue(model.metadata["environment"]["fairness_samples"])
        eager = self.export(environment="eager")
        self.assertEqual(eager.metadata["environment"]["fairness_samples"], [])
        self.assertIn("ltl completion { <> done }", eager.promela)

    def test_wrong_stage_environment_and_missing_owned_fifo_reject(self):
        with self.assertRaisesRegex(ValueError, "environment must be"):
            self.export(environment="bounded")
        for stage, schedule in (("sched", self.fsm.schedule), ("fsm", None)):
            damaged = deepcopy(self.fsm)
            damaged.stage, damaged.schedule = stage, schedule
            with self.subTest(stage=stage, schedule=schedule), self.assertRaisesRegex(ValueError, "modular fsm-stage"):
                self.export(damaged)
        scalar, _, _ = _compile("func top(value:u8) -> u8\nblock entry:\n    ret value\n")
        with self.assertRaisesRegex(ValueError, "at least one owned local FIFO"):
            self.export(scalar)

    def test_stale_saved_controller_and_datapath_guard_reject(self):
        for mutation in ("offer", "datapath_guard"):
            changed = deepcopy(self.fsm)
            if mutation == "offer":
                emit = next(emit for controller in changed.controllers for emit in controller.emits
                            if "stream_node" in emit.attributes)
                emit.attributes["when"] = "true"
            else:
                changed.controllers[0].transitions[1].attributes["when"] = "value == 0"
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "stale modular controller"):
                self.export(changed)
        changed = deepcopy(self.fsm)
        source = next(node for node in changed.get_region("proc_top").nodes
                      if node.attributes.get("role") == "source")
        source.attributes["local_streams"] = '{"q":{"depth":0,"element_type":"u8"}}'
        with self.assertRaisesRegex(ValueError, "local.stream.*depth|positive"):
            self.export(changed)

    def test_generated_retained_branches_and_loops_are_outside_profile(self):
        _, graph = _library_and_graph()
        for body in ("if (x > 0) { x = x + 1; } return x;",
                     "int32_t sum = 0; int32_t i; for (i = 0; i < x; i = i + 1) { sum = sum + i; } return sum;"):
            module = lower_source_to_uir("int32_t top(int32_t x) { " + body + " }")
            seq = lower_module_to_seq(module, top="top")
            allocated = lower_seq_to_alloc(seq, executability_graph=graph)
            fsm = lower_bind_to_fsm(lower_sched_to_bind(lower_alloc_to_sched(allocated)))
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "straight-line procedures"):
                self.export(fsm)

    def test_synthesizable_local_arrays_are_outside_the_proof_profile(self):
        for external_memory in (False, True):
            parameters = "A:u8[1]" if external_memory else ""
            external_store = "    store A[0:u32], value\n" if external_memory else ""
            source = f"""func top({parameters}) -> u8
local scratch[1]:u8
local q:stream<u8> depth=1
block entry:
    store scratch[0:u32], 7:u8
    value:u8 = load scratch[0:u32]
{external_store}    push q, value
    result:u8 = pop q
    ret result
"""
            with self.subTest(external_memory=external_memory):
                fsm, hardware, library = _compile(source)
                self.assertEqual(sum(resource.kind == "port" and resource.value.startswith("local_array<")
                                     for resource in hardware.resources), 1)
                self.assertEqual(any(port.name == "mem_A_req_valid" for port in hardware.outputs), external_memory)
                for environment in ("fair", "eager"):
                    with self.subTest(environment=environment), self.assertRaisesRegex(
                            ValueError, "hierarchy proof does not yet support instance-owned local arrays"):
                        export_hierarchical_stream_model(fsm, component_library=library, environment=environment)

    def test_reused_fifo_owner_counts_each_sequential_activation(self):
        source = """func top(value:u8) -> u8
block entry:
    a:u8 = call owner(value)
    b:u8 = call owner(a)
    ret b
func owner(value:u8) -> u8
local q:stream<u8> depth=1
block entry:
    push q, value
    result:u8 = pop q
    ret result
"""
        fsm, _, _ = _compile(source)
        model = self.export(fsm)
        self.assertEqual({unit["function"]: unit["expected"] for unit in model.metadata["procedures"]},
                         {"top": 1, "owner": 2})
        self.assertEqual(len(model.metadata["calls"]), 2)
        self.assertEqual([unit["expected"] for unit in model.metadata["calls"]], [1, 1])
        self.assertEqual([(fifo["owner"], fifo["writes"], fifo["reads"])
                          for fifo in model.metadata["fifos"]], [("proc_owner", 2, 2)])

    def test_process_hash_seed_does_not_change_generated_model(self):
        program = """
import sys
from pathlib import Path
from uhls.backend.hls.uhir import parse_uhir
from uhls.backend.hls.verify import export_hierarchical_stream_model
from test.backend.test_modular_rtl import _library_and_graph
library, _ = _library_and_graph()
model = export_hierarchical_stream_model(parse_uhir(Path(sys.argv[1]).read_text()), component_library=library)
print(model.metadata['model_sha256'])
"""
        with tempfile.TemporaryDirectory(prefix="uhls-hierarchy-stability-") as temporary:
            path = Path(temporary) / "fsm.uhir"
            path.write_text(format_uhir(self.fsm))
            hashes = []
            for seed in ("7", "19"):
                result = subprocess.run([sys.executable, "-c", program, str(path)],
                                        env={**os.environ, "PYTHONHASHSEED": seed},
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                hashes.append(result.stdout.strip())
            self.assertEqual(hashes, [self.export().metadata["model_sha256"]] * 2)


if __name__ == "__main__":
    unittest.main()
