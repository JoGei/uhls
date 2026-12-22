from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from test.backend.legacy_uhir import lower_legacy_seq_fixture
from uhls.backend.hls import AnalyticalAreaReport, AreaEstimateReport
from uhls.backend.hls.uhir import format_uhir
from uhls.cli import _load_component_library, main
from uhls.middleend.uir import COMPACT_OPCODE_LABELS, parse_module


class CLITests(unittest.TestCase):
    """End-to-end coverage for the µhLS CLI surface."""

    def test_lib_command_imports_verilog_component_stub(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            library_path = root / "ressources.json"
            verilog_path = root / "fu.v"
            output_path = root / "updated.json"
            library_path.write_text('{"components": {}}', encoding="utf-8")
            verilog_path.write_text(
                """
                module ALU #(
                  parameter WIDTH = 32,
                  parameter string STYLE = "signed"
                ) (
                  input clk,
                  input signed [WIDTH-1:0] a,
                  input [31:0] b,
                  output [31:0] y
                );
                endmodule
                """,
                encoding="utf-8",
            )

            self.assertEqual(
                main(
                    [
                        "lib",
                        str(library_path),
                        "--import",
                        str(verilog_path),
                        "--module",
                        "ALU",
                        "--ops",
                        "add,sub",
                        "-o",
                        str(output_path),
                    ]
                ),
                0,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            component = payload["components"]["ALU"]
            self.assertEqual(component["hdl"]["language"], "verilog")
            self.assertEqual(component["hdl"]["module"], "ALU")
            self.assertEqual(component["hdl"]["source"], str(verilog_path))
            self.assertEqual(component["parameters"]["WIDTH"]["kind"], "int")
            self.assertEqual(component["parameters"]["STYLE"]["kind"], "string")
            self.assertEqual(component["ports"]["clk"], {"dir": "input", "type": "i1"})
            self.assertEqual(component["ports"]["a"], {"dir": "input", "type": "TODO"})
            self.assertEqual(component["ports"]["b"], {"dir": "input", "type": "u32"})
            self.assertEqual(component["supports"]["add"]["ii"], "TODO")
            self.assertEqual(component["supports"]["sub"]["bind"], "TODO")

    def test_component_library_loader_expands_environment_variables_in_json_strings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            library_path = root / "ressources.json"
            library_path.write_text(
                """
{
  "components": {
    "ALU": {
      "kind": "combinational",
      "hdl": {
        "language": "verilog",
        "module": "ALU",
        "source": "${UHLS_TMP_ROOT}/rtl/alu.v",
        "include_dirs": ["${UHLS_TMP_ROOT}/rtl/include"],
        "defines": ["USE_${UHLS_MODE}"]
      },
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {}
    }
  }
}
""",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"UHLS_TMP_ROOT": "/tmp/uhls_test_root", "UHLS_MODE": "FAST"}, clear=False):
                components = _load_component_library(library_path)

            self.assertEqual(components["ALU"]["hdl"]["source"], "/tmp/uhls_test_root/rtl/alu.v")
            self.assertEqual(components["ALU"]["hdl"]["include_dirs"], ["/tmp/uhls_test_root/rtl/include"])
            self.assertEqual(components["ALU"]["hdl"]["defines"], ["USE_FAST"])

    def test_component_library_loader_rejects_undefined_environment_variables(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            library_path = root / "ressources.json"
            library_path.write_text(
                """
{
  "components": {
    "ALU": {
      "kind": "combinational",
      "hdl": {
        "language": "verilog",
        "module": "ALU",
        "source": "${UNDEFINED_UHLS_VAR}/rtl/alu.v"
      },
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {}
    }
  }
}
""",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(Exception, "undefined environment variable"):
                    _load_component_library(library_path)

    def test_component_library_loader_preserves_hdl_bits_expressions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            library_path = root / "ressources.json"
            library_path.write_text(
                """
{
  "components": {
    "DIV": {
      "kind": "pipelined",
      "parameters": {
        "base_t": { "kind": "type", "required": true }
      },
      "hdl": {
        "language": "verilog",
        "module": "DIV",
        "source": "div.v",
        "parameters": {
          "W": "$bits(base_t)"
        }
      },
      "ports": {
        "a": { "dir": "input", "type": "base_t" },
        "y": { "dir": "output", "type": "base_t" }
      },
      "supports": {
        "div": { "ii": 1, "d": 3 }
      }
    }
  }
}
""",
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=True):
                components = _load_component_library(library_path)

            self.assertEqual(components["DIV"]["hdl"]["parameters"]["W"], "$bits(base_t)")

    def test_lib_command_accepts_explicit_component_kind(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            library_path = root / "ressources.json"
            verilog_path = root / "mem.v"
            output_path = root / "updated.json"
            library_path.write_text('{"components": {}}', encoding="utf-8")
            verilog_path.write_text(
                """
                module MEM (
                  input [5:0] addr,
                  input [31:0] wdata,
                  input we,
                  output [31:0] rdata
                );
                endmodule
                """,
                encoding="utf-8",
            )

            self.assertEqual(
                main(
                    [
                        "lib",
                        str(library_path),
                        "--import",
                        str(verilog_path),
                        "--module",
                        "MEM",
                        "--kind",
                        "memory",
                        "-o",
                        str(output_path),
                    ]
                ),
                0,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["components"]["MEM"]["kind"], "memory")

    def test_lib_command_collects_recursive_related_sources_from_multiple_imports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            library_path = root / "ressources.json"
            leaf_path = root / "leaf.v"
            mid_path = root / "mid.v"
            top_path = root / "top.v"
            output_path = root / "updated.json"
            library_path.write_text('{"components": {}}', encoding="utf-8")
            leaf_path.write_text(
                """
                module LEAF (
                  input [31:0] a,
                  output [31:0] y
                );
                endmodule
                """,
                encoding="utf-8",
            )
            mid_path.write_text(
                """
                module MID (
                  input [31:0] a,
                  output [31:0] y
                );
                  LEAF u_leaf (
                    .a(a),
                    .y(y)
                  );
                endmodule
                """,
                encoding="utf-8",
            )
            top_path.write_text(
                """
                module TOP (
                  input [31:0] a,
                  output [31:0] y
                );
                  MID u_mid (
                    .a(a),
                    .y(y)
                  );
                endmodule
                """,
                encoding="utf-8",
            )

            self.assertEqual(
                main(
                    [
                        "lib",
                        str(library_path),
                        "--import",
                        str(leaf_path),
                        "--import",
                        str(mid_path),
                        "--import",
                        str(top_path),
                        "--module",
                        "TOP",
                        "-o",
                        str(output_path),
                    ]
                ),
                0,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["components"]["TOP"]["hdl"]["sources"],
                [str(leaf_path), str(mid_path), str(top_path)],
            )

    def test_lib_command_accepts_shell_expanded_extra_import_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            library_path = root / "ressources.json"
            leaf_path = root / "leaf.v"
            mid_path = root / "mid.v"
            top_path = root / "top.v"
            output_path = root / "updated.json"
            library_path.write_text('{"components": {}}', encoding="utf-8")
            leaf_path.write_text(
                "module LEAF (input [31:0] a, output [31:0] y); endmodule\n",
                encoding="utf-8",
            )
            mid_path.write_text(
                "module MID (input [31:0] a, output [31:0] y); LEAF u_leaf (.a(a), .y(y)); endmodule\n",
                encoding="utf-8",
            )
            top_path.write_text(
                "module TOP (input [31:0] a, output [31:0] y); MID u_mid (.a(a), .y(y)); endmodule\n",
                encoding="utf-8",
            )

            self.assertEqual(
                main(
                    [
                        "lib",
                        str(library_path),
                        "--import",
                        str(leaf_path),
                        str(mid_path),
                        str(top_path),
                        "--module",
                        "TOP",
                        "-o",
                        str(output_path),
                    ]
                ),
                0,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["components"]["TOP"]["hdl"]["sources"],
                [str(leaf_path), str(mid_path), str(top_path)],
            )

    def test_lib_command_merges_component_libraries_and_rewrites_relative_hdl_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            base_root = root / "base"
            vendor_root = root / "vendor"
            out_root = root / "out"
            base_root.mkdir()
            vendor_root.mkdir()
            out_root.mkdir()
            base_path = base_root / "ressources.json"
            vendor_path = vendor_root / "ihp130.uhlslib.json"
            output_path = out_root / "merged.json"
            base_path.write_text(
                json.dumps(
                    {
                        "components": {
                            "GEN_ALU": {
                                "kind": "combinational",
                                "hdl": {"language": "verilog", "module": "GEN_ALU", "source": "rtl/gen_alu.v"},
                                "ports": {"a": {"dir": "input", "type": "i32"}, "y": {"dir": "output", "type": "i32"}},
                                "supports": {"add": {"ii": 1, "d": 1}},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            vendor_path.write_text(
                json.dumps(
                    {
                        "components": {
                            "IHP_MEM": {
                                "kind": "memory",
                                "hdl": {
                                    "language": "verilog",
                                    "module": "IHP_MEM",
                                    "sources": ["verilog/mem_top.v", "${IHP130_PDK_ROOT}/verilog/mem_dep.v"],
                                    "include_dirs": ["verilog/include"],
                                    "lef_files": ["lef/IHP_MEM.lef"],
                                    "liberty_files": ["lib/IHP_MEM_typ.lib"],
                                    "gds_files": ["gds/IHP_MEM.gds"],
                                },
                                "ports": {"A_CLK": {"dir": "input", "type": "clock"}, "A_DOUT": {"dir": "output", "type": "i32"}},
                                "supports": {"load": {"ii": 1, "d": 2}, "store": {"ii": 1, "d": 1}},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                main(["lib", str(base_path), "--merge", str(vendor_path), "-o", str(output_path)]),
                0,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertIn("GEN_ALU", payload["components"])
            self.assertIn("IHP_MEM", payload["components"])
            self.assertEqual(payload["components"]["GEN_ALU"]["hdl"]["source"], "../base/rtl/gen_alu.v")
            self.assertEqual(
                payload["components"]["IHP_MEM"]["hdl"]["sources"],
                ["../vendor/verilog/mem_top.v", "${IHP130_PDK_ROOT}/verilog/mem_dep.v"],
            )
            self.assertEqual(payload["components"]["IHP_MEM"]["hdl"]["include_dirs"], ["../vendor/verilog/include"])
            self.assertEqual(payload["components"]["IHP_MEM"]["hdl"]["lef_files"], ["../vendor/lef/IHP_MEM.lef"])
            self.assertEqual(payload["components"]["IHP_MEM"]["hdl"]["liberty_files"], ["../vendor/lib/IHP_MEM_typ.lib"])
            self.assertEqual(payload["components"]["IHP_MEM"]["hdl"]["gds_files"], ["../vendor/gds/IHP_MEM.gds"])

    def test_parse_lint_and_view_cfg_dfg_cdfg_round_trip(self) -> None:
        source = """
        int32_t add1(int32_t x) {
            return x + 1;
        }
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uc_path = root / "add1.uc"
            uir_path = root / "add1.uir"
            uc_path.write_text(source, encoding="utf-8")

            self.assertEqual(main(["parse", str(uc_path), "-o", str(uir_path)]), 0)
            self.assertTrue(uir_path.read_text(encoding="utf-8").startswith("func add1"))

            verify_out = io.StringIO()
            with redirect_stdout(verify_out):
                self.assertEqual(main(["lint", str(uir_path)]), 0)
            self.assertEqual(verify_out.getvalue().strip(), "ok")

            cfg_out = io.StringIO()
            with redirect_stdout(cfg_out):
                self.assertEqual(main(["view", str(uir_path), "--what", "cfg", "--dot"]), 0)
            self.assertIn('digraph "add1"', cfg_out.getvalue())

            dfg_out = io.StringIO()
            with redirect_stdout(dfg_out):
                self.assertEqual(main(["view", str(uir_path), "--what", "dfg", "--dot"]), 0)
            self.assertIn('digraph "add1.dfg"', dfg_out.getvalue())
            self.assertIn('"entry:0" [label="t0_0:i32 = add x_0, 1:i32"];', dfg_out.getvalue())

            compact_dfg_out = io.StringIO()
            with redirect_stdout(compact_dfg_out):
                self.assertEqual(main(["view", str(uir_path), "--what", "dfg", "--dot", "--compact"]), 0)
            self.assertIn('"entry:0" [label="+"];', compact_dfg_out.getvalue())
            self.assertIn('"entry:0" -> "entry:term" [label="t0_0"];', compact_dfg_out.getvalue())

            cdfg_out = io.StringIO()
            with redirect_stdout(cdfg_out):
                self.assertEqual(main(["view", str(uir_path), "--what", "cdfg"]), 0)
            self.assertIn("func add1: blocks=1 control_edges=0", cdfg_out.getvalue())
            self.assertIn("block entry: dfg_nodes=2 dfg_edges=1", cdfg_out.getvalue())

            cdfg_dot_out = io.StringIO()
            with redirect_stdout(cdfg_dot_out):
                self.assertEqual(main(["view", str(uir_path), "--what", "cdfg", "--dot"]), 0)
            self.assertIn('digraph "add1.cdfg"', cdfg_dot_out.getvalue())
            self.assertIn('subgraph "cluster_entry"', cdfg_dot_out.getvalue())

            compact_cdfg_dot_out = io.StringIO()
            with redirect_stdout(compact_cdfg_dot_out):
                self.assertEqual(main(["view", str(uir_path), "--what", "cdfg", "--dot", "--compact"]), 0)
            self.assertIn('"entry:0" [label="+"];', compact_cdfg_dot_out.getvalue())
            self.assertIn('"entry:0" -> "entry:term" [label="t0_0"', compact_cdfg_dot_out.getvalue())

    def test_seq_command_lowers_uir_and_view_renders_seq_dot(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "add1.uir"
            seq_path = root / "add1.seq.uhir"
            dot_path = root / "add1.dot"
            uir_path.write_text(uir, encoding="utf-8")

            self.assertEqual(main(["seq", str(uir_path), "-o", str(seq_path)]), 0)
            seq_text = seq_path.read_text(encoding="utf-8")
            self.assertIn("stage seq", seq_text)
            self.assertIn("region proc_add1 kind=procedure {", seq_text)
            self.assertIn("nop", seq_text)

            self.assertEqual(main(["view", str(seq_path), "--dot", "-o", str(dot_path)]), 0)
            dot_text = dot_path.read_text(encoding="utf-8")
            self.assertIn('digraph "add1.seq"', dot_text)
            self.assertIn('cluster_proc_add1', dot_text)

    def test_view_command_rejects_seq_view_for_uir(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "add1.uir"
            uir_path.write_text(uir, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["view", str(uir_path), "--what", "seq"]), 1)
            self.assertIn("supported --what values: uir, cfg, dfg, cdfg", stderr.getvalue())

    def test_view_command_missing_what_argument_prints_supported_values_hint(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "add1.uir"
            uir_path.write_text(uir, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["view", str(uir_path), "--what"]), 2)
            self.assertIn("Option '--what' requires an argument.", stderr.getvalue())
            self.assertIn("hint: supported --what values: uir, cfg, dfg, cdfg", stderr.getvalue())

    def test_gopt_command_runs_builtin_infer_static_on_seq_uhir(self) -> None:
        uir = """func dot4(A:i32[], B:i32[]) -> i32

block entry:
    br for_header_1

block for_header_1:
    i_1:i32 = phi(entry: 0:i32, for_body_2: t4_0)
    sum_1:i32 = phi(entry: 0:i32, for_body_2: inl_mac_0_t1_0)
    t0_0:i1 = lt i_1, 4:i32
    cbr t0_0, for_body_2, for_exit_4

block for_body_2:
    t1_0:i32 = load A[i_1]
    t2_0:i32 = load B[i_1]
    inl_mac_0_t0_0:i32 = mul t1_0, t2_0
    inl_mac_0_t1_0:i32 = add sum_1, inl_mac_0_t0_0
    t4_0:i32 = add i_1, 1:i32
    br for_header_1

block for_exit_4:
    ret sum_1
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "dot4.uir"
            seq_path = root / "dot4.seq.uhir"
            opt_path = root / "dot4.gopt.seq.uhir"
            uir_path.write_text(uir, encoding="utf-8")

            self.assertEqual(main(["seq", str(uir_path), "-o", str(seq_path)]), 0)
            # Keep the source CLI smoke above; these gopt passes consume the
            # historical loop dialect, not newly retained modular loop regions.
            seq_path.write_text(format_uhir(lower_legacy_seq_fixture(parse_module(uir))), encoding="utf-8")
            self.assertEqual(main(["gopt", str(seq_path), "-p", "infer_loops,translate_loop_dialect,infer_static", "-o", str(opt_path)]), 0)

            optimized_text = opt_path.read_text(encoding="utf-8")
            self.assertIn("static_trip_count=4", optimized_text)

    def test_gopt_command_runs_infer_loops_on_seq_uhir(self) -> None:
        uir = """func dot4(A:i32[], B:i32[]) -> i32

block entry:
    br for_header_1

block for_header_1:
    i_1:i32 = phi(entry: 0:i32, for_body_2: t4_0)
    sum_1:i32 = phi(entry: 0:i32, for_body_2: inl_mac_0_t1_0)
    t0_0:i1 = lt i_1, 4:i32
    cbr t0_0, for_body_2, for_exit_4

block for_body_2:
    t1_0:i32 = load A[i_1]
    t2_0:i32 = load B[i_1]
    inl_mac_0_t0_0:i32 = mul t1_0, t2_0
    inl_mac_0_t1_0:i32 = add sum_1, inl_mac_0_t0_0
    t4_0:i32 = add i_1, 1:i32
    br for_header_1

block for_exit_4:
    ret sum_1
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "dot4.uir"
            seq_path = root / "dot4.seq.uhir"
            opt_path = root / "dot4.loop.seq.uhir"
            uir_path.write_text(uir, encoding="utf-8")

            self.assertEqual(main(["seq", str(uir_path), "-o", str(seq_path)]), 0)
            # This command exercises compatibility with a saved legacy graph;
            # normal source lowering retains separate loop header/body regions.
            seq_path.write_text(format_uhir(lower_legacy_seq_fixture(parse_module(uir))), encoding="utf-8")
            self.assertEqual(main(["gopt", str(seq_path), "-p", "infer_loops,translate_loop_dialect", "-o", str(opt_path)]), 0)

            optimized_text = opt_path.read_text(encoding="utf-8")
            self.assertIn("loop_id=L0", optimized_text)
            self.assertIn("loop_header=true", optimized_text)
            self.assertIn("loop_backedge=true", optimized_text)

    def test_gopt_command_accepts_external_pass(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        plugin = """
from copy import deepcopy

class ExternalGOptPass:
    def __init__(self, pass_args=()):
        self.pass_args = tuple(pass_args)

    def run(self, ir):
        out = deepcopy(ir)
        out.regions[0].nodes[1].attributes["tag"] = self.pass_args[0] if self.pass_args else "external"
        return out
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "add1.seq.uhir"
            plugin_path = root / "external_gopt.py"
            out_path = root / "add1.gopt.uhir"
            seq_path.write_text(seq, encoding="utf-8")
            plugin_path.write_text(plugin, encoding="utf-8")

            self.assertEqual(
                main(
                    [
                        "gopt",
                        str(seq_path),
                        "-p",
                        f"{plugin_path}:ExternalGOptPass",
                        "--pass-arg",
                        "hello",
                        "-o",
                        str(out_path),
                    ]
                ),
                0,
            )

            optimized_text = out_path.read_text(encoding="utf-8")
            self.assertIn("tag=hello", optimized_text)

    def test_gopt_command_rejects_dot_input_with_clear_error(self) -> None:
        dot = 'digraph "dot4.seq" {\n}\n'
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dot_path = root / "dot4.seq.uhir.dot"
            dot_path.write_text(dot, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["gopt", str(dot_path), "-p", "infer_static"]), 1)
            self.assertIn("expects one µhIR input file, not Graphviz DOT", stderr.getvalue())

    def test_view_command_renders_gopt_dot(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "add1.seq.uhir"
            dot_path = root / "add1.gopt.dot"
            seq_path.write_text(seq, encoding="utf-8")

            self.assertEqual(main(["gopt", str(seq_path), "-p", "infer_loops,translate_loop_dialect,infer_static", "-o", str(root / "add1.gopt.seq.uhir")]), 0)
            self.assertEqual(main(["view", str(root / "add1.gopt.seq.uhir"), "--dot", "-o", str(dot_path)]), 0)

            dot_text = dot_path.read_text(encoding="utf-8")
            self.assertIn('digraph "add1.seq"', dot_text)
            self.assertIn('cluster_proc_add1', dot_text)

    def test_gopt_command_simplifies_static_loop_control(self) -> None:
        uir = """func dot4(A:i32[], B:i32[]) -> i32

block entry:
    br for_header_1

block for_header_1:
    i_1:i32 = phi(entry: 0:i32, for_body_2: t4_0)
    sum_1:i32 = phi(entry: 0:i32, for_body_2: inl_mac_0_t1_0)
    t0_0:i1 = lt i_1, 4:i32
    cbr t0_0, for_body_2, for_exit_4

block for_body_2:
    t1_0:i32 = load A[i_1]
    t2_0:i32 = load B[i_1]
    t3_0:i32 = mul t1_0, t2_0
    inl_mac_0_t1_0:i32 = add sum_1, t3_0
    t4_0:i32 = add i_1, 1:i32
    br for_header_1

block for_exit_4:
    ret sum_1
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "dot4.uir"
            seq_path = root / "dot4.seq.uhir"
            opt_path = root / "dot4.opt.seq.uhir"
            uir_path.write_text(uir, encoding="utf-8")

            self.assertEqual(main(["seq", str(uir_path), "-o", str(seq_path)]), 0)
            # Static-loop simplification remains coverage of the historical
            # dialect; the new modular source default must not fall back to it.
            seq_path.write_text(format_uhir(lower_legacy_seq_fixture(parse_module(uir))), encoding="utf-8")
            self.assertEqual(
                main(
                    [
                        "gopt",
                        str(seq_path),
                        "-p",
                        "infer_loops,translate_loop_dialect,infer_static,simplify_static_control",
                        "-o",
                        str(opt_path),
                    ]
                ),
                0,
            )

            optimized_text = opt_path.read_text(encoding="utf-8")
            self.assertIn("static_trip_count=4", optimized_text)
            self.assertNotIn("lt i_1, 4:i32", optimized_text)
            self.assertIn("node v", optimized_text)
            self.assertIn("true_child=", optimized_text)
            self.assertIn("false_child=", optimized_text)

    def test_gopt_command_projects_bind_input_back_to_seq(self) -> None:
        bind = """design add1
stage bind
schedule kind=control_steps

resources {
  fu ewms0 : EWMS
  reg r_i32_0 : i32
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add x, 1 : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3

  map v1 <- t0_0
  steps [0:1]
  latency 2
  value t0_0 -> r_i32_0 live=[1:1]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "add1.bind.uhir"
            out_path = root / "add1.gopt.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            self.assertEqual(main(["gopt", str(bind_path), "-p", "infer_static", "-o", str(out_path)]), 0)

            optimized_text = out_path.read_text(encoding="utf-8")
            self.assertIn("stage seq", optimized_text)
            self.assertNotIn("resources {", optimized_text)
            self.assertNotIn("class=EWMS", optimized_text)
            self.assertNotIn("start=0", optimized_text)
            self.assertNotIn("value t0_0 ->", optimized_text)

    def test_alloc_command_lowers_seq_to_alloc_uhir_and_view_renders_dot(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        graph = """
{
  "functional_units": ["fu_generic", "fu_fast_add"],
  "operations": ["add", "sub", "mul", "div", "mod", "and", "or", "xor", "shl", "shr", "eq", "ne", "lt", "le", "gt", "ge", "neg", "not", "mov", "const", "load", "store", "phi", "call", "print", "param", "br", "cbr", "ret"],
  "edges": [
    ["fu_generic", "add", {"ii": 2, "d": 2}],
    ["fu_generic", "sub", {"ii": 1, "d": 1}],
    ["fu_generic", "mul", {"ii": 1, "d": 1}],
    ["fu_generic", "div", {"ii": 1, "d": 1}],
    ["fu_generic", "mod", {"ii": 1, "d": 1}],
    ["fu_generic", "and", {"ii": 1, "d": 1}],
    ["fu_generic", "or", {"ii": 1, "d": 1}],
    ["fu_generic", "xor", {"ii": 1, "d": 1}],
    ["fu_generic", "shl", {"ii": 1, "d": 1}],
    ["fu_generic", "shr", {"ii": 1, "d": 1}],
    ["fu_generic", "eq", {"ii": 1, "d": 1}],
    ["fu_generic", "ne", {"ii": 1, "d": 1}],
    ["fu_generic", "lt", {"ii": 1, "d": 1}],
    ["fu_generic", "le", {"ii": 1, "d": 1}],
    ["fu_generic", "gt", {"ii": 1, "d": 1}],
    ["fu_generic", "ge", {"ii": 1, "d": 1}],
    ["fu_generic", "neg", {"ii": 1, "d": 1}],
    ["fu_generic", "not", {"ii": 1, "d": 1}],
    ["fu_generic", "mov", {"ii": 1, "d": 1}],
    ["fu_generic", "const", {"ii": 1, "d": 1}],
    ["fu_generic", "load", {"ii": 1, "d": 1}],
    ["fu_generic", "store", {"ii": 1, "d": 1}],
    ["fu_generic", "phi", {"ii": 1, "d": 1}],
    ["fu_generic", "call", {"ii": 1, "d": 1}],
    ["fu_generic", "print", {"ii": 1, "d": 1}],
    ["fu_generic", "param", {"ii": 1, "d": 1}],
    ["fu_generic", "br", {"ii": 1, "d": 1}],
    ["fu_generic", "cbr", {"ii": 1, "d": 1}],
    ["fu_generic", "ret", {"ii": 1, "d": 1}],
    ["fu_fast_add", "add", {"ii": 1, "d": 1}]
  ]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "add1.seq.uhir"
            graph_path = root / "exec.json"
            alloc_path = root / "add1.alloc.uhir"
            dot_path = root / "add1.alloc.dot"
            seq_path.write_text(seq, encoding="utf-8")
            graph_path.write_text(graph, encoding="utf-8")

            self.assertEqual(
                main(["alloc", str(seq_path), "-exg", str(graph_path), "-o", str(alloc_path)]),
                0,
            )
            alloc_text = alloc_path.read_text(encoding="utf-8")
            self.assertIn("stage alloc", alloc_text)
            self.assertIn("class=FU_FAST_ADD", alloc_text)
            self.assertIn("ii=1", alloc_text)
            self.assertIn("delay=1", alloc_text)
            self.assertIn("region executability_graph kind=executability {", alloc_text)
            self.assertIn("node FU_FAST_ADD = fu partition=fu", alloc_text)
            self.assertIn("node CTRL = fu partition=fu", alloc_text)
            self.assertIn("edge exg FU_FAST_ADD -- add ii=1 d=1", alloc_text)
            self.assertIn("edge exg CTRL -- nop ii=0 d=0", alloc_text)

            self.assertEqual(main(["view", str(alloc_path), "--dot", "-o", str(dot_path)]), 0)
            dot_text = dot_path.read_text(encoding="utf-8")
            self.assertIn('digraph "add1.alloc"', dot_text)
            self.assertIn('cluster_proc_add1', dot_text)

    def test_alloc_command_supports_min_ii_algorithm(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        graph = """
{
  "functional_units": ["fu_fast_ii", "fu_fast_delay"],
  "operations": ["add", "sub", "mul", "div", "mod", "and", "or", "xor", "shl", "shr", "eq", "ne", "lt", "le", "gt", "ge", "neg", "not", "mov", "const", "load", "store", "phi", "call", "print", "param", "br", "cbr", "ret"],
  "edges": [
    ["fu_fast_delay", "add", {"ii": 2, "d": 2}],
    ["fu_fast_ii", "add", {"ii": 1, "d": 3}],
    ["fu_fast_delay", "sub", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "mul", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "div", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "mod", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "and", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "or", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "xor", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "shl", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "shr", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "eq", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "ne", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "lt", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "le", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "gt", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "ge", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "neg", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "not", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "mov", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "const", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "load", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "store", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "phi", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "call", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "print", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "param", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "br", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "cbr", {"ii": 1, "d": 1}],
    ["fu_fast_delay", "ret", {"ii": 1, "d": 1}]
  ]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "add1.seq.uhir"
            graph_path = root / "exec.json"
            alloc_path = root / "add1.alloc.uhir"
            seq_path.write_text(seq, encoding="utf-8")
            graph_path.write_text(graph, encoding="utf-8")

            self.assertEqual(main(["alloc", str(seq_path), "-exg", str(graph_path), "--algo", "min_ii", "-o", str(alloc_path)]), 0)

            alloc_text = alloc_path.read_text(encoding="utf-8")
            self.assertIn("class=FU_FAST_II", alloc_text)
            self.assertIn("ii=1", alloc_text)
            self.assertIn("delay=3", alloc_text)

    def test_alloc_command_accepts_component_library_json(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        library = """
{
  "components": {
    "ALU": {
      "kind": "combinational",
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "b": { "dir": "input", "type": "i32" },
        "op": { "dir": "input", "type": "u4" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "add": { "ii": 1, "d": 1, "opcode": 0 },
        "and": { "ii": 1, "d": 1, "opcode": 1 },
        "eq": { "ii": 1, "d": 1, "opcode": 2 },
        "ge": { "ii": 1, "d": 1, "opcode": 3 },
        "gt": { "ii": 1, "d": 1, "opcode": 4 },
        "le": { "ii": 1, "d": 1, "opcode": 5 },
        "lt": { "ii": 1, "d": 1, "opcode": 6 },
        "mov": { "ii": 1, "d": 1, "opcode": 7 },
        "ne": { "ii": 1, "d": 1, "opcode": 8 },
        "neg": { "ii": 1, "d": 1, "opcode": 9 },
        "not": { "ii": 1, "d": 1, "opcode": 10 },
        "or": { "ii": 1, "d": 1, "opcode": 11 },
        "shl": { "ii": 1, "d": 1, "opcode": 12 },
        "shr": { "ii": 1, "d": 1, "opcode": 13 },
        "sub": { "ii": 1, "d": 1, "opcode": 14 },
        "xor": { "ii": 1, "d": 1, "opcode": 15 }
      }
    },
    "MUL": {
      "kind": "pipelined",
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "b": { "dir": "input", "type": "i32" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "mul": { "ii": 1, "d": 2 }
      }
    },
    "DIV": {
      "kind": "pipelined",
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "b": { "dir": "input", "type": "i32" },
        "op": { "dir": "input", "type": "u1" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "div": { "ii": 1, "d": 3, "opcode": 0 },
        "mod": { "ii": 1, "d": 3, "opcode": 1 }
      }
    },
    "MEM": {
      "kind": "memory",
      "ports": {
        "addr": { "dir": "input", "type": "i32" },
        "wdata": { "dir": "input", "type": "i32" },
        "we": { "dir": "input", "type": "i1" },
        "rdata": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "load": { "ii": 1, "d": 1, "mode": "read" },
        "store": { "ii": 1, "d": 1, "mode": "write" }
      }
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "add1.seq.uhir"
            library_path = root / "ressources.json"
            alloc_path = root / "add1.alloc.uhir"
            seq_path.write_text(seq, encoding="utf-8")
            library_path.write_text(library, encoding="utf-8")

            self.assertEqual(main(["alloc", str(seq_path), "-exg", str(library_path), "-o", str(alloc_path)]), 0)

            alloc_text = alloc_path.read_text(encoding="utf-8")
            self.assertIn("stage alloc", alloc_text)
            self.assertIn('component_library "ressources.json"', alloc_text)
            self.assertIn("node v1 = add x, 1 : i32 class=ALU ii=1 delay=1", alloc_text)
            self.assertIn("node v2 = ret v1 class=CTRL ii=0 delay=0", alloc_text)

    def test_alloc_command_records_component_library_relative_to_output_directory(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        library = """
{
  "components": {
    "ALU": {
      "kind": "combinational",
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "b": { "dir": "input", "type": "i32" },
        "op": { "dir": "input", "type": "u4" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "add": { "ii": 1, "d": 1, "opcode": 0 },
        "sub": { "ii": 1, "d": 1, "opcode": 1 },
        "mul": { "ii": 1, "d": 1, "opcode": 2 },
        "div": { "ii": 1, "d": 1, "opcode": 3 },
        "mod": { "ii": 1, "d": 1, "opcode": 4 },
        "and": { "ii": 1, "d": 1, "opcode": 5 },
        "or": { "ii": 1, "d": 1, "opcode": 6 },
        "xor": { "ii": 1, "d": 1, "opcode": 7 },
        "shl": { "ii": 1, "d": 1, "opcode": 8 },
        "shr": { "ii": 1, "d": 1, "opcode": 9 },
        "eq": { "ii": 1, "d": 1, "opcode": 10 },
        "ne": { "ii": 1, "d": 1, "opcode": 11 },
        "lt": { "ii": 1, "d": 1, "opcode": 12 },
        "le": { "ii": 1, "d": 1, "opcode": 13 },
        "gt": { "ii": 1, "d": 1, "opcode": 14 },
        "ge": { "ii": 1, "d": 1, "opcode": 15 },
        "neg": { "ii": 1, "d": 1, "opcode": 16 },
        "not": { "ii": 1, "d": 1, "opcode": 17 },
        "mov": { "ii": 1, "d": 1, "opcode": 18 },
        "const": { "ii": 1, "d": 1, "opcode": 19 },
        "load": { "ii": 1, "d": 1, "opcode": 20 },
        "store": { "ii": 1, "d": 1, "opcode": 21 },
        "phi": { "ii": 1, "d": 1, "opcode": 22 },
        "call": { "ii": 1, "d": 1, "opcode": 23 },
        "print": { "ii": 1, "d": 1, "opcode": 24 },
        "param": { "ii": 1, "d": 1, "opcode": 25 },
        "br": { "ii": 1, "d": 1, "opcode": 26 },
        "cbr": { "ii": 1, "d": 1, "opcode": 27 },
        "ret": { "ii": 1, "d": 1, "opcode": 28 }
      }
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            build_dir = root / "build"
            build_dir.mkdir()
            seq_path = build_dir / "add1.seq.uhir"
            library_path = root / "ressources.json"
            alloc_path = build_dir / "add1.alloc.uhir"
            seq_path.write_text(seq, encoding="utf-8")
            library_path.write_text(library, encoding="utf-8")

            self.assertEqual(main(["alloc", str(seq_path), "-exg", str(library_path), "-o", str(alloc_path)]), 0)

            alloc_text = alloc_path.read_text(encoding="utf-8")
            self.assertIn('component_library "../ressources.json"', alloc_text)

    def test_alloc_command_infers_base_type_parameter_from_component_library_support_types(self) -> None:
        seq = """design typed_div
stage seq
input  ai : i8
input  bi : i8
input  ax : i32
input  bx : i32
output result : i32

region proc_typed_div kind=procedure {
  node v0 = nop role=source
  node v1 = div ai, bi : i8
  node v2 = div ax, bx : i32
  node v3 = ret v2
  node v4 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  edge data v3 -> v4
}
"""
        library = """
{
  "components": {
    "GENERIC": {
      "kind": "combinational",
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "b": { "dir": "input", "type": "i32" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "add": { "ii": 1, "d": 1 },
        "and": { "ii": 1, "d": 1 },
        "eq": { "ii": 1, "d": 1 },
        "ge": { "ii": 1, "d": 1 },
        "gt": { "ii": 1, "d": 1 },
        "le": { "ii": 1, "d": 1 },
        "lt": { "ii": 1, "d": 1 },
        "mov": { "ii": 1, "d": 1 },
        "mul": { "ii": 1, "d": 2 },
        "ne": { "ii": 1, "d": 1 },
        "neg": { "ii": 1, "d": 1 },
        "not": { "ii": 1, "d": 1 },
        "or": { "ii": 1, "d": 1 },
        "shl": { "ii": 1, "d": 1 },
        "shr": { "ii": 1, "d": 1 },
        "load": { "ii": 1, "d": 1 },
        "store": { "ii": 1, "d": 1 },
        "mod": { "ii": 1, "d": 1 },
        "sub": { "ii": 1, "d": 1 },
        "xor": { "ii": 1, "d": 1 }
      }
    },
    "DIV": {
      "kind": "pipelined",
      "parameters": {
        "base_t": { "kind": "type", "required": true }
      },
      "ports": {
        "a": { "dir": "input", "type": "base_t" },
        "b": { "dir": "input", "type": "base_t" },
        "div": { "dir": "output", "type": "base_t" }
      },
      "supports": {
        "div": {
          "ii": 1,
          "d": 3,
          "types": { "operand0": "base_t", "operand1": "base_t", "result": "base_t" },
          "bind": { "a": "operand0", "b": "operand1", "div": "result" }
        }
      }
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "typed_div.seq.uhir"
            library_path = root / "ressources.json"
            alloc_path = root / "typed_div.alloc.uhir"
            seq_path.write_text(seq, encoding="utf-8")
            library_path.write_text(library, encoding="utf-8")

            self.assertEqual(main(["alloc", str(seq_path), "-exg", str(library_path), "-o", str(alloc_path)]), 0)

            alloc_text = alloc_path.read_text(encoding="utf-8")
            self.assertIn("node v1 = div ai, bi : i8 class=DIV<base_t=i8> ii=1 delay=3", alloc_text)
            self.assertIn("node v2 = div ax, bx : i32 class=DIV<base_t=i32> ii=1 delay=3", alloc_text)

    def test_alloc_command_rejects_invalid_component_parameter_schema(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        library = """
{
  "components": {
    "MEM": {
      "kind": "memory",
      "parameters": {
        "word_len": { "kind": "integer" }
      },
      "ports": {
        "addr": { "dir": "input", "type": "i32" },
        "rdata": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "load": { "ii": 1, "d": 1 }
      }
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "add1.seq.uhir"
            library_path = root / "ressources.json"
            seq_path.write_text(seq, encoding="utf-8")
            library_path.write_text(library, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["alloc", str(seq_path), "-exg", str(library_path)]), 1)
            self.assertIn("parameter 'word_len' must use kind=type|int|bool|string", stderr.getvalue())

    def test_alloc_command_requires_vendor_for_autoram_memory_policy(self) -> None:
        seq = """design memdemo
stage seq
input  A : memref<i64, 64>
input  i : i32
output result : i64

region proc_memdemo kind=procedure {
  node v0 = nop role=source
  node v1 = load A, i : i64
  node v2 = ret v1
  node v3 = nop role=sink
  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        library = """
{
  "components": {
    "GENERIC": {
      "kind": "combinational",
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "b": { "dir": "input", "type": "i32" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "add": { "ii": 1, "d": 1 },
        "and": { "ii": 1, "d": 1 },
        "div": { "ii": 1, "d": 1 },
        "eq": { "ii": 1, "d": 1 },
        "ge": { "ii": 1, "d": 1 },
        "gt": { "ii": 1, "d": 1 },
        "le": { "ii": 1, "d": 1 },
        "lt": { "ii": 1, "d": 1 },
        "mod": { "ii": 1, "d": 1 },
        "mov": { "ii": 1, "d": 1 },
        "mul": { "ii": 1, "d": 1 },
        "ne": { "ii": 1, "d": 1 },
        "neg": { "ii": 1, "d": 1 },
        "not": { "ii": 1, "d": 1 },
        "or": { "ii": 1, "d": 1 },
        "shl": { "ii": 1, "d": 1 },
        "shr": { "ii": 1, "d": 1 },
        "sub": { "ii": 1, "d": 1 },
        "xor": { "ii": 1, "d": 1 }
      }
    },
    "MEM": {
      "kind": "memory",
      "parameters": {
        "word_t": { "kind": "type", "required": true },
        "word_len": { "kind": "int", "required": true },
        "impl": { "kind": "string" }
      },
      "ports": {
        "addr": { "dir": "input", "type": "i32" },
        "wdata": { "dir": "input", "type": "word_t" },
        "we": { "dir": "input", "type": "i1" },
        "rdata": { "dir": "output", "type": "word_t" }
      },
      "supports": {
        "load": { "ii": 1, "d": 1 },
        "store": { "ii": 1, "d": 1 }
      }
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "mem.seq.uhir"
            library_path = root / "ressources.json"
            seq_path.write_text(seq, encoding="utf-8")
            library_path.write_text(library, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["alloc", str(seq_path), "-exg", str(library_path), "--mem", "autoram"]), 1)
            self.assertIn("requires --vendor", stderr.getvalue())

    def test_alloc_command_autoram_selects_vendor_memory_impl(self) -> None:
        seq = """design memdemo
stage seq
input  A : memref<i64, 64>
input  i : i32
output result : i64

region proc_memdemo kind=procedure {
  node v0 = nop role=source
  node v1 = load A, i : i64
  node v2 = ret v1
  node v3 = nop role=sink
  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        library = """
{
  "components": {
    "GENERIC": {
      "kind": "combinational",
      "ports": {
        "a": { "dir": "input", "type": "i32" },
        "b": { "dir": "input", "type": "i32" },
        "y": { "dir": "output", "type": "i32" }
      },
      "supports": {
        "add": { "ii": 1, "d": 1 },
        "and": { "ii": 1, "d": 1 },
        "div": { "ii": 1, "d": 1 },
        "eq": { "ii": 1, "d": 1 },
        "ge": { "ii": 1, "d": 1 },
        "gt": { "ii": 1, "d": 1 },
        "le": { "ii": 1, "d": 1 },
        "lt": { "ii": 1, "d": 1 },
        "mod": { "ii": 1, "d": 1 },
        "mov": { "ii": 1, "d": 1 },
        "mul": { "ii": 1, "d": 1 },
        "ne": { "ii": 1, "d": 1 },
        "neg": { "ii": 1, "d": 1 },
        "not": { "ii": 1, "d": 1 },
        "or": { "ii": 1, "d": 1 },
        "shl": { "ii": 1, "d": 1 },
        "shr": { "ii": 1, "d": 1 },
        "sub": { "ii": 1, "d": 1 },
        "xor": { "ii": 1, "d": 1 }
      }
    },
    "MEM": {
      "kind": "memory",
      "parameters": {
        "word_t": { "kind": "type", "required": true },
        "word_len": { "kind": "int", "required": true },
        "impl": { "kind": "string" }
      },
      "ports": {
        "addr": { "dir": "input", "type": "i32" },
        "wdata": { "dir": "input", "type": "word_t" },
        "we": { "dir": "input", "type": "i1" },
        "rdata": { "dir": "output", "type": "word_t" }
      },
      "supports": {
        "load": { "ii": 1, "d": 1 },
        "store": { "ii": 1, "d": 1 }
      }
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "mem.seq.uhir"
            library_path = root / "ressources.json"
            vendor_path = root / "vendor_res.json"
            alloc_path = root / "mem.alloc.uhir"
            seq_path.write_text(seq, encoding="utf-8")
            library_path.write_text(library, encoding="utf-8")
            vendor_path.write_text(
                """
{
  "components": {
    "RM_IHPSG13_1P_64x64_c2_bm_bist": {
      "kind": "memory",
      "memory": {
        "word_t": "i64",
        "word_len": 64
      },
      "ports": {
        "addr": { "dir": "input", "type": "i32" },
        "wdata": { "dir": "input", "type": "i64" },
        "we": { "dir": "input", "type": "i1" },
        "rdata": { "dir": "output", "type": "i64" }
      },
      "supports": {
        "load": { "ii": 1, "d": 2 },
        "store": { "ii": 1, "d": 1 }
      }
    }
  }
}
""",
                encoding="utf-8",
            )

            self.assertEqual(
                main(
                    [
                        "alloc",
                        str(seq_path),
                        "-exg",
                        str(library_path),
                        "--mem",
                        "autoram",
                        "--vendor",
                        str(vendor_path),
                        "-o",
                        str(alloc_path),
                    ]
                ),
                0,
            )

            alloc_text = alloc_path.read_text(encoding="utf-8")
            self.assertIn(
                "node v1 = load A, i : i64 class=RM_IHPSG13_1P_64x64_c2_bm_bist<word_t=i64,word_len=64> ii=1 delay=2",
                alloc_text,
            )

    def test_sched_command_lowers_alloc_to_sched_with_builtin_asap(self) -> None:
        alloc = """design add1
stage alloc

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0
  node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1
  node v2 = ret v1 class=CTRL ii=0 delay=0
  node v3 = nop role=sink class=CTRL ii=0 delay=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alloc_path = root / "add1.alloc.uhir"
            sched_path = root / "add1.sched.uhir"
            alloc_path.write_text(alloc, encoding="utf-8")

            self.assertEqual(main(["sched", str(alloc_path), "--algo", "asap", "-o", str(sched_path)]), 0)

            sched_text = sched_path.read_text(encoding="utf-8")
            self.assertIn("stage sched", sched_text)
            self.assertIn("schedule kind=hierarchical", sched_text)
            self.assertIn("node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1 start=0 end=0", sched_text)
            self.assertIn("node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1", sched_text)
            self.assertIn("steps [0:1]", sched_text)
            self.assertIn("latency 2", sched_text)

    def test_sched_command_requires_algo(self) -> None:
        alloc = """design add1
stage alloc

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0
  node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1
  node v2 = ret v1 class=CTRL ii=0 delay=0
  node v3 = nop role=sink class=CTRL ii=0 delay=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alloc_path = root / "add1.alloc.uhir"
            alloc_path.write_text(alloc, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["sched", str(alloc_path)]), 2)
            self.assertIn("Missing option '--algo'", stderr.getvalue())

    def test_sched_command_accepts_external_flat_sgu_scheduler(self) -> None:
        alloc = """design add1
stage alloc

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0
  node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1
  node v2 = ret v1 class=CTRL ii=0 delay=0
  node v3 = nop role=sink class=CTRL ii=0 delay=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        plugin = """
from uhls.backend.hls import SGUScheduleResult

def external_sched(region):
    starts = {}
    for node in region.nodes:
        if node.opcode == "add":
            starts[node.id] = (4, 4)
        elif node.opcode == "ret":
            starts[node.id] = (6, 6)
        else:
            starts[node.id] = (0, 0)
    return SGUScheduleResult(region.id, starts, latency=7)
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alloc_path = root / "add1.alloc.uhir"
            plugin_path = root / "external_sched.py"
            sched_path = root / "add1.sched.uhir"
            alloc_path.write_text(alloc, encoding="utf-8")
            plugin_path.write_text(plugin, encoding="utf-8")

            self.assertEqual(main(["sched", str(alloc_path), "--algo", f"{plugin_path}:external_sched", "-o", str(sched_path)]), 0)

            sched_text = sched_path.read_text(encoding="utf-8")
            self.assertIn("stage sched", sched_text)
            self.assertIn("node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1 start=4 end=4", sched_text)
            self.assertIn("node v2 = ret v1 class=CTRL ii=0 delay=0 start=6 end=6", sched_text)
            self.assertIn("steps [4:6]", sched_text)
            self.assertIn("latency 7", sched_text)

    @staticmethod
    def _write_external_alap_scheduler(root: Path) -> Path:
        plugin = """from __future__ import annotations

from dataclasses import dataclass

from uhls.backend.hls import ASAPScheduler, SGUScheduleResult, SGUSchedulerBase
from uhls.utils.graph import topological_sort


@dataclass(slots=True)
class ALAPScheduler(SGUSchedulerBase):
    sgu_latency_max: dict[str, object] | None = None

    def __post_init__(self) -> None:
        if self.sgu_latency_max is None:
            raise ValueError("ALAPScheduler requires --sgu_latency_max")
        if not isinstance(self.sgu_latency_max, dict):
            raise ValueError("ALAPScheduler requires parsed sgu_latency_max scheduler arguments")

    def schedule_sgu(self, region) -> SGUScheduleResult:
        self.validate_sgu_region(region)
        sink = self.get_sink(region)
        max_latency = _resolve_region_latency_max(region, self.sgu_latency_max)
        asap_latency = ASAPScheduler().schedule_sgu(region).latency
        if max_latency < asap_latency:
            raise ValueError(
                f"ALAPScheduler cannot schedule region '{region.id}' with latency {max_latency}; "
                f"minimum feasible latency is {asap_latency}"
            )

        node_by_id = {node.id: node for node in region.nodes}
        outgoing: dict[str, list[str]] = {node.id: [] for node in region.nodes}

        for edge in self.get_data_edges(region):
            outgoing[edge.source].append(edge.target)
        topo_order = topological_sort(
            region.nodes,
            lambda current: (node_by_id[succ_id] for succ_id in outgoing[current.id]),
            key=lambda current: current.id,
            cycle_error=lambda _: ValueError(f"region '{region.id}' is cyclic and cannot be ALAP-scheduled"),
        )

        latest_starts: dict[str, int] = {}
        for node in reversed(topo_order):
            node_id = node.id
            successors = outgoing[node_id]
            if not successors:
                start = max_latency if node_id == sink.id else max_latency - _occupied_steps(node)
            else:
                start = min(latest_starts[succ_id] - _completion_delay(node) for succ_id in successors)
            if start < 0:
                raise ValueError(
                    f"ALAPScheduler cannot schedule region '{region.id}' with latency {max_latency}; "
                    f"node '{node_id}' would start at {start}"
                )
            latest_starts[node_id] = start

        starts = {node_id: (start, _scheduled_end(node_by_id[node_id], start)) for node_id, start in latest_starts.items()}
        return SGUScheduleResult(region.id, starts, latency=max_latency)


def _resolve_region_latency_max(region, spec: dict[str, object]) -> int:
    mode = spec.get("mode")
    if mode == "asap":
        slack = spec.get("slack", 0)
        if not isinstance(slack, int) or slack < 0:
            raise ValueError("ALAPScheduler asap latency mode requires non-negative integer slack")
        return ASAPScheduler().schedule_sgu(region).latency + slack
    if mode == "explicit":
        values = spec.get("values")
        if not isinstance(values, dict) or region.id not in values:
            raise ValueError(f"ALAPScheduler requires one latency max for region '{region.id}'")
        value = values[region.id]
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"ALAPScheduler requires non-negative integer latency max for region '{region.id}'")
        return value
    raise ValueError("ALAPScheduler received unsupported sgu_latency_max mode")


def _completion_delay(node) -> int:
    delay = getattr(node, "attributes", {}).get("delay")
    if not isinstance(delay, int) or delay < 0:
        raise ValueError(f"node '{node.id}' must declare one non-negative integer delay")
    return delay


def _occupied_steps(node) -> int:
    delay = _completion_delay(node)
    if delay == 0:
        return 1
    return delay


def _scheduled_end(node, start: int) -> int:
    delay = _completion_delay(node)
    if delay == 0:
        return start
    return start + delay - 1
"""
        plugin_path = root / "alap_scheduler.py"
        plugin_path.write_text(plugin, encoding="utf-8")
        return plugin_path

    def test_sched_command_accepts_external_alap_scheduler_with_asap_slack(self) -> None:
        alloc = """design add1
stage alloc

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0
  node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1
  node v2 = ret v1 class=CTRL ii=0 delay=0
  node v3 = nop role=sink class=CTRL ii=0 delay=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alloc_path = root / "add1.alloc.uhir"
            sched_path = root / "add1.sched.uhir"
            alloc_path.write_text(alloc, encoding="utf-8")

            alap_module = self._write_external_alap_scheduler(root)
            self.assertEqual(
                main(
                    [
                        "sched",
                        str(alloc_path),
                        "--algo",
                        f"{alap_module}:ALAPScheduler",
                        "--sgu_latency_max",
                        "asap+1",
                        "-o",
                        str(sched_path),
                    ]
                ),
                0,
            )

            sched_text = sched_path.read_text(encoding="utf-8")
            self.assertIn("stage sched", sched_text)
            self.assertIn("node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1 start=2 end=2", sched_text)
            self.assertIn("node v2 = ret v1 class=CTRL ii=0 delay=0 start=3 end=3", sched_text)
            self.assertIn("latency 3", sched_text)

    def test_sched_command_accepts_builtin_alap_scheduler_with_asap_slack(self) -> None:
        alloc = """design add1
stage alloc

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0
  node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1
  node v2 = ret v1 class=CTRL ii=0 delay=0
  node v3 = nop role=sink class=CTRL ii=0 delay=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alloc_path = root / "add1.alloc.uhir"
            sched_path = root / "add1.sched.uhir"
            alloc_path.write_text(alloc, encoding="utf-8")

            self.assertEqual(
                main(
                    [
                        "sched",
                        str(alloc_path),
                        "--algo",
                        "alap",
                        "--sgu_latency_max",
                        "asap+1",
                        "-o",
                        str(sched_path),
                    ]
                ),
                0,
            )

            sched_text = sched_path.read_text(encoding="utf-8")
            self.assertIn("stage sched", sched_text)
            self.assertIn("node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1 start=2 end=2", sched_text)
            self.assertIn("node v2 = ret v1 class=CTRL ii=0 delay=0 start=3 end=3", sched_text)
            self.assertIn("latency 3", sched_text)

    def test_sched_command_external_alap_requires_sgu_latency_max(self) -> None:
        alloc = """design add1
stage alloc

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0
  node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1
  node v2 = ret v1 class=CTRL ii=0 delay=0
  node v3 = nop role=sink class=CTRL ii=0 delay=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alloc_path = root / "add1.alloc.uhir"
            alloc_path.write_text(alloc, encoding="utf-8")

            alap_module = self._write_external_alap_scheduler(root)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["sched", str(alloc_path), "--algo", f"{alap_module}:ALAPScheduler"]), 1)
            self.assertIn("ALAPScheduler requires --sgu_latency_max", stderr.getvalue())

    def test_sched_command_external_alap_rejects_infeasible_latency_max(self) -> None:
        alloc = """design add1
stage alloc

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0
  node v1 = add x, 1 : i32 class=FU_FAST_ADD ii=1 delay=1
  node v2 = ret v1 class=CTRL ii=0 delay=0
  node v3 = nop role=sink class=CTRL ii=0 delay=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alloc_path = root / "add1.alloc.uhir"
            alloc_path.write_text(alloc, encoding="utf-8")

            alap_module = self._write_external_alap_scheduler(root)
            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(
                    main(
                        [
                            "sched",
                            str(alloc_path),
                            "--algo",
                            f"{alap_module}:ALAPScheduler",
                            "--sgu_latency_max",
                            "proc_add1:1",
                        ]
                    ),
                    1,
                )
            self.assertIn("minimum feasible latency is 2", stderr.getvalue())

    def test_sched_command_external_alap_handles_longer_dependency_chain_with_asap_latency(self) -> None:
        alloc = """design chain
stage alloc

region proc_chain kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0
  node v1 = load A, i : i32 class=FU_GENERIC ii=1 delay=1
  node v2 = mul v1, c : i32 class=FU_GENERIC ii=1 delay=1
  node v3 = add acc, v2 : i32 class=FU_GENERIC ii=1 delay=1
  node v4 = nop role=sink class=CTRL ii=0 delay=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  edge data v3 -> v4
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            alloc_path = root / "chain.alloc.uhir"
            sched_path = root / "chain.sched.uhir"
            alloc_path.write_text(alloc, encoding="utf-8")

            alap_module = self._write_external_alap_scheduler(root)
            self.assertEqual(
                main(
                    [
                        "sched",
                        str(alloc_path),
                        "--algo",
                        f"{alap_module}:ALAPScheduler",
                        "--sgu_latency_max",
                        "asap",
                        "-o",
                        str(sched_path),
                    ]
                ),
                0,
            )

            sched_text = sched_path.read_text(encoding="utf-8")
            self.assertIn("node v1 = load A, i : i32 class=FU_GENERIC ii=1 delay=1 start=0 end=0", sched_text)
            self.assertIn("node v2 = mul v1, c : i32 class=FU_GENERIC ii=1 delay=1 start=1 end=1", sched_text)
            self.assertIn("node v3 = add acc, v2 : i32 class=FU_GENERIC ii=1 delay=1 start=2 end=2", sched_text)
            self.assertIn("latency 3", sched_text)

    def test_alloc_command_can_emit_dummy_executability_graph(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dummy_path = root / "exec.json"

            self.assertEqual(main(["alloc", "--gen_dummy_exg", "-o", str(dummy_path)]), 0)

            dummy_text = dummy_path.read_text(encoding="utf-8")
            self.assertIn('"functional_units": [', dummy_text)
            self.assertIn('"EWMS"', dummy_text)
            self.assertIn('"edges": [', dummy_text)
            self.assertIn('"add"', dummy_text)
            self.assertIn('"ii": 1', dummy_text)
            self.assertIn('"d": 1', dummy_text)

    def test_view_command_can_pretty_print_executability_graph_without_input(self) -> None:
        graph = """
{
  "functional_units": ["fu_generic"],
  "operations": ["add"],
  "edges": [
    ["fu_generic", "add", {"ii": 1, "d": 1}]
  ]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_path = root / "exec.json"
            graph_path.write_text(graph, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(graph_path)]), 0)

            rendered = stdout.getvalue()
            self.assertIn("executability_graph {", rendered)
            self.assertIn("fu FU_GENERIC", rendered)
            self.assertIn("op add", rendered)
            self.assertIn("edge FU_GENERIC -- add ii=1 d=1", rendered)

    def test_alloc_command_accepts_exg_uhir_collateral(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node src = nop role=source
  node y = add x, 1 : i32
  node ret0 = ret y

  edge data y -> ret0
}
"""
        graph = (
            """
design demo_exg
stage exg

region G0 kind=executability {
  node FU_GENERIC = fu partition=fu
  node FU_FAST_ADD = fu partition=fu
"""
            + "\n".join(f"  node {operation} = op partition=op" for operation in sorted(COMPACT_OPCODE_LABELS))
            + "\n"
            + "\n".join(
                f"  edge exg FU_GENERIC -- {operation} ii=1 d=1"
                for operation in sorted(COMPACT_OPCODE_LABELS)
                if operation != "add"
            )
            + "\n"
            + "  edge exg FU_GENERIC -- add ii=2 d=2\n"
            + "  edge exg FU_FAST_ADD -- add ii=1 d=1\n"
            + "}\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq_path = root / "add1.seq.uhir"
            graph_path = root / "exec.uhir"
            alloc_path = root / "add1.alloc.uhir"
            seq_path.write_text(seq, encoding="utf-8")
            graph_path.write_text(graph, encoding="utf-8")

            self.assertEqual(main(["alloc", str(seq_path), "-exg", str(graph_path), "-o", str(alloc_path)]), 0)

            alloc_text = alloc_path.read_text(encoding="utf-8")
            self.assertIn("stage alloc", alloc_text)
            self.assertIn("class=FU_FAST_ADD", alloc_text)
            self.assertIn("ii=1", alloc_text)
            self.assertIn("delay=1", alloc_text)
            self.assertIn("region executability_graph kind=executability {", alloc_text)

    def test_view_command_can_render_executability_graph_dot_from_json(self) -> None:
        graph = """
{
  "functional_units": ["fu_generic"],
  "operations": ["add"],
  "edges": [
    ["fu_generic", "add", {"ii": 1, "d": 1}]
  ]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            graph_path = root / "exec.json"
            graph_path.write_text(graph, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(graph_path), "--dot"]), 0)

            rendered = stdout.getvalue()
            self.assertIn('graph "executability_graph"', rendered)
            self.assertIn('"fu:FU_GENERIC"', rendered)
            self.assertIn('"op:add"', rendered)
            self.assertIn('label="ii=1, d=1"', rendered)

    def test_seq_command_accepts_top_for_multi_function_modules(self) -> None:
        uir = """func helper(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y

func top(x:i32) -> i32

block entry:
    z:i32 = call helper(x)
    ret z
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multi.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["seq", str(path), "--top", "top"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("design top", rendered)
            self.assertIn("region proc_top kind=procedure {", rendered)
            self.assertIn("region proc_helper kind=procedure {", rendered)

    def test_view_command_can_render_seq_dot_from_seq_uhir_input(self) -> None:
        uir = """func dot4(A:i32[], B:i32[]) -> i32

block entry:
    sum_0:i32 = const 0:i32
    ret sum_0
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "dot4.uir"
            seq_path = root / "dot4.seq.uhir"
            uir_path.write_text(uir, encoding="utf-8")

            self.assertEqual(main(["seq", str(uir_path), "-o", str(seq_path)]), 0)

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(seq_path), "--dot"]), 0)

            rendered = stdout.getvalue()
            self.assertIn('digraph "dot4.seq"', rendered)
            self.assertIn('cluster_proc_dot4', rendered)

    def test_view_command_supports_compact_seq_dot_labels(self) -> None:
        uir = """func dot4(A:i32[], B:i32[]) -> i32

block entry:
    sum_0:i32 = const 0:i32
    ret sum_0
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "dot4.uir"
            seq_path = root / "dot4.seq.uhir"
            uir_path.write_text(uir, encoding="utf-8")

            self.assertEqual(main(["seq", str(uir_path), "-o", str(seq_path)]), 0)

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(seq_path), "--dot", "--compact"]), 0)

            rendered = stdout.getvalue()
            self.assertIn('"v0" [label="v0: nop"', rendered)
            self.assertIn('"v1" [label="v1: const"', rendered)
            self.assertIn('"v2" [label="v2: ret"', rendered)
            self.assertNotIn("ret sum_0", rendered)

    def test_dfg_command_can_select_one_block(self) -> None:
        uir = """func select(sel:i1, a:i32, b:i32) -> i32

block entry:
    cbr sel, then_blk, else_blk

block then_blk:
    x:i32 = add a, 1
    ret x

block else_blk:
    y:i32 = sub b, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "select.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(path), "--what", "dfg", "--block", "then_blk", "--dot"]), 0)

            rendered = stdout.getvalue()
            self.assertIn('digraph "select.then_blk.dfg"', rendered)
            self.assertIn("node [shape=ellipse];", rendered)
            self.assertNotIn('cluster_else_blk', rendered)

    def test_view_dfg_dot_without_function_merges_multiple_function_graphs(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y

func sub1(x:i32) -> i32

block entry:
    y:i32 = sub x, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multi.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(path), "--what", "dfg", "--dot"]), 0)

            rendered = stdout.getvalue()
            self.assertEqual(rendered.count("digraph "), 1)
            self.assertIn('digraph "module.dfg"', rendered)
            self.assertIn('subgraph "cluster_add1_dfg"', rendered)
            self.assertIn('subgraph "cluster_sub1_dfg"', rendered)
            self.assertIn('"add1:entry:0"', rendered)
            self.assertIn('"sub1:entry:0"', rendered)
            self.assertIn("node [shape=ellipse];", rendered)

    def test_view_cfg_dot_without_function_merges_multiple_function_cfgs(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y

func sub1(x:i32) -> i32

block entry:
    y:i32 = sub x, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multi.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(path), "--what", "cfg", "--dot"]), 0)

            rendered = stdout.getvalue()
            self.assertEqual(rendered.count("digraph "), 1)
            self.assertIn('digraph "module.cfg"', rendered)
            self.assertIn('subgraph "cluster_add1"', rendered)
            self.assertIn('subgraph "cluster_sub1"', rendered)
            self.assertIn('"add1:entry"', rendered)
            self.assertIn('"sub1:entry"', rendered)

    def test_view_cdfg_without_function_merges_multiple_function_graphs(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y

func sub1(x:i32) -> i32

block entry:
    y:i32 = sub x, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "multi.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(path), "--what", "cdfg", "--dot"]), 0)

            rendered = stdout.getvalue()
            self.assertEqual(rendered.count("digraph "), 1)
            self.assertIn('digraph "module.cdfg"', rendered)
            self.assertIn('subgraph "cluster_add1_cdfg"', rendered)
            self.assertIn('subgraph "cluster_sub1_cdfg"', rendered)
            self.assertIn('"add1:entry:0"', rendered)
            self.assertIn('"sub1:entry:0"', rendered)

    def test_run_command_executes_uir_and_prints_return_value(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    t0:i32 = add x, 1
    ret t0
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["run", str(path), "--arg", "x=7"]), 0)
            self.assertEqual(stdout.getvalue().strip(), "8")

    def test_run_command_accepts_array_parameters_via_arg(self) -> None:
        uir = """func first_sum(A:i32[], B:i32[]) -> i32

block entry:
    idx:i32 = const 0:i32
    a0:i32 = load A[idx]
    b0:i32 = load B[idx]
    s0:i32 = add a0, b0
    ret s0
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "first_sum.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(
                    main(["run", str(path), "--arg", "A=[1,2,3,4]", "--arg", "B=[4,3,2,1]"]),
                    0,
                )
            self.assertEqual(stdout.getvalue().strip(), "5")

    def test_run_command_executes_uhir_and_prints_return_value(self) -> None:
        uhir = """design add1
stage seq
input  x : i32
output result : i32

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.seq.uhir"
            path.write_text(uhir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["run", str(path), "--arg", "x=7"]), 0)
            self.assertEqual(stdout.getvalue().strip(), "8")

    def test_run_command_executes_attached_uhir_from_uir_entrypoint(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    t0:i32 = add x, 1
    ret t0
"""
        uhir = """design add1
stage seq
input  x : i32
output result : i32

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "add1.uir"
            uhir_path = root / "add1.seq.uhir"
            uir_path.write_text(uir, encoding="utf-8")
            uhir_path.write_text(uhir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["run", str(uir_path), "--uhir", str(uhir_path), "--arg", "x=7"]), 0)
            self.assertEqual(stdout.getvalue().strip(), "8")

    def test_run_command_executes_attached_uhir_via_uir_call_from_main(self) -> None:
        uir = """func dot4_relu(A:i32[], B:i32[]) -> i32

block entry:
    ret 123:i32

func main() -> i32

local main$A[4]:i32
local main$B[4]:i32

block entry:
    store main$A[0:i32], 1:i32
    store main$A[1:i32], 2:i32
    store main$A[2:i32], 3:i32
    store main$A[3:i32], 4:i32
    store main$B[0:i32], 4:i32
    store main$B[1:i32], 3:i32
    store main$B[2:i32], 2:i32
    store main$B[3:i32], 1:i32
    res_0:i32 = call dot4_relu(main$A, main$B)
    ret res_0
"""
        uhir = """design dot4_relu
stage seq
input  A : memref<i32, 4>
input  B : memref<i32, 4>
output result : i32

region proc_dot4_relu kind=procedure {
  node v0 = nop role=source
  node v1 = load A[0:i32] : i32
  node v2 = load B[0:i32] : i32
  node v3 = mul v1, v2 : i32
  node v4 = load A[1:i32] : i32
  node v5 = load B[1:i32] : i32
  node v6 = mul v4, v5 : i32
  node v7 = add v3, v6 : i32
  node v8 = load A[2:i32] : i32
  node v9 = load B[2:i32] : i32
  node v10 = mul v8, v9 : i32
  node v11 = add v7, v10 : i32
  node v12 = load A[3:i32] : i32
  node v13 = load B[3:i32] : i32
  node v14 = mul v12, v13 : i32
  node v15 = add v11, v14 : i32
  node v16 = ret v15
  node v17 = nop role=sink

  edge data v0 -> v1
  edge data v0 -> v2
  edge data v1 -> v3
  edge data v2 -> v3
  edge data v0 -> v4
  edge data v0 -> v5
  edge data v4 -> v6
  edge data v5 -> v6
  edge data v3 -> v7
  edge data v6 -> v7
  edge data v0 -> v8
  edge data v0 -> v9
  edge data v8 -> v10
  edge data v9 -> v10
  edge data v7 -> v11
  edge data v10 -> v11
  edge data v0 -> v12
  edge data v0 -> v13
  edge data v12 -> v14
  edge data v13 -> v14
  edge data v11 -> v15
  edge data v14 -> v15
  edge data v15 -> v16
  edge data v16 -> v17
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "prog.uir"
            uhir_path = root / "dot4_relu.seq.uhir"
            uir_path.write_text(uir, encoding="utf-8")
            uhir_path.write_text(uhir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["run", str(uir_path), "--uhir", str(uhir_path)]), 0)
            self.assertEqual(stdout.getvalue().strip(), "20")

    def test_run_command_reports_missing_array_arguments_cleanly(self) -> None:
        uir = """func dot4(A:i32[], B:i32[]) -> i32

block entry:
    x:i32 = const 0:i32
    ret x
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "dot4.uir"
            path.write_text(uir, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["run", str(path), "--function", "dot4"]), 1)

            rendered = stderr.getvalue()
            self.assertIn("missing array arguments for function 'dot4': A, B", rendered)
            self.assertIn("pass --arg name=[v1,v2,...][:type]", rendered)
            self.assertNotIn("Traceback", rendered)

    def test_run_command_reports_invalid_call_targets_cleanly(self) -> None:
        uir = """func caller(x:i32) -> i32

block entry:
    y:i32 = call missing(x)
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "caller.uir"
            path.write_text(uir, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["run", str(path), "--function", "caller", "--arg", "x=7"]), 1)

            rendered = stderr.getvalue()
            self.assertIn("call to unknown function 'missing'", rendered)
            self.assertNotIn("Traceback", rendered)

    def test_lint_accepts_local_arrays_and_print(self) -> None:
        uir = """func dot4(A:i32[], B:i32[]) -> i32

block entry:
    x:i32 = const 0:i32
    ret x

func main() -> i32

local main$A[4]:i32
local main$B[4]:i32

block entry:
    store main$A[0:i32], 1:i32
    store main$B[0:i32], 2:i32
    res_0:i32 = call dot4(main$A, main$B)
    print "res=%d", res_0
    ret 0:i32
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tb.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["lint", str(path)]), 0)
            self.assertEqual(stdout.getvalue().strip(), "ok")

    def test_lint_accepts_uhir(self) -> None:
        uhir = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.seq.uhir"
            path.write_text(uhir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["lint", str(path)]), 0)
            self.assertEqual(stdout.getvalue().strip(), "ok")

    def test_lint_accepts_uglir(self) -> None:
        uglir = """design add1
stage uglir
input  clk : clock
input  rst : i1
output req_ready : i1
resources {
  reg state_q : u1
  net next_state_n : u1
}
assign req_ready = true
seq clk {
  state_q <= next_state_n
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.uglir"
            path.write_text(uglir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["lint", str(path)]), 0)
            self.assertEqual(stdout.getvalue().strip(), "ok")

    def test_view_command_renders_uglir_mmio_pretty(self) -> None:
        uglir = """design wrapped
stage uglir
component_library "gen.uhlslib.json"
component_library "ihp130.uhlslib.json"
input  clk : clock
input  rst : i1
input  obi_req_i : i1
input  obi_addr_i : u32
output obi_gnt_o : i1
output obi_rvalid_o : i1
output obi_rdata_o : u32
address_map obi {
  register control_status offset=32'h0000_0000 access=rw symbol=OBI_REG_CONTROL_STATUS
  register x offset=32'h0000_0100 access=rw symbol=OBI_REG_IN_X type=i32
  register result offset=32'h0000_0200 access=ro symbol=OBI_REG_OUT_RESULT type=i32
  memory A offset=32'h0000_1000 span=32'h0000_0010 access=rw symbol=OBI_MEM_A_BASE word_t=i32 depth=4
}
resources {
  reg x_q : i32
  reg result_q : i32
  mem A_mem_q : i32[4]
}
assign obi_gnt_o = true
assign obi_rvalid_o = false
assign obi_rdata_o = 0:u32
seq clk {
  if rst {
    x_q <= 0:i32
  } else {
    x_q <= x_q
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wrapped.uglir"
            path.write_text(uglir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(path), "--what", "mmio"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("design wrapped mmio", rendered)
            self.assertIn('component_library "gen.uhlslib.json"', rendered)
            self.assertIn('component_library "ihp130.uhlslib.json"', rendered)
            self.assertIn("map obi", rendered)
            self.assertIn("register control_status range=[0x0 : 0x3] access=rw", rendered)
            self.assertIn("bit[0] done: read-only completion-latched status; write 1 starts execution and clears done", rendered)
            self.assertIn("bit[3] req_ready: core can accept a new request", rendered)
            self.assertIn("register x range=[0x100 : 0x103] access=rw symbol=OBI_REG_IN_X type=i32", rendered)
            self.assertIn("register result range=[0x200 : 0x203] access=ro symbol=OBI_REG_OUT_RESULT type=i32", rendered)
            self.assertIn("bits[31:0] data: software-programmable scalar input", rendered)
            self.assertIn("memory A range=[0x1000 : 0x100f] access=rw", rendered)

    def test_view_command_renders_uglir_mmio_dot(self) -> None:
        uglir = """design wrapped
stage uglir
component_library "gen.uhlslib.json"
input  clk : clock
input  rst : i1
input  wb_cyc_i : i1
input  wb_stb_i : i1
output wb_ack_o : i1
output wb_dat_o : u32
address_map wishbone {
  register control_status offset=32'h0000_0000 access=rw symbol=WB_REG_CONTROL_STATUS
  register x offset=32'h0000_0100 access=rw symbol=WB_REG_IN_X type=i32
  memory A offset=32'h0000_1000 span=32'h0000_0010 access=rw symbol=WB_MEM_A_BASE word_t=i32 depth=4
}
resources {
  reg x_q : i32
  mem A_mem_q : i32[4]
}
assign wb_ack_o = true
assign wb_dat_o = 0:u32
seq clk {
  if rst {
    x_q <= 0:i32
  } else {
    x_q <= x_q
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wrapped.uglir"
            path.write_text(uglir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(path), "--what", "mmio", "--dot"]), 0)

            rendered = stdout.getvalue()
            self.assertIn('digraph "wrapped.mmio"', rendered)
            self.assertIn('label="wrapper wrapped";', rendered)
            self.assertIn('bus [label="WISHBONE interface"];', rendered)
            self.assertIn('mmio_map [shape=plain, label=<', rendered)
            self.assertIn('<B>WISHBONE MMIO</B>', rendered)
            self.assertIn("<B>rel. address range</B>", rendered)
            self.assertIn("<TD>reg</TD><TD>control_status</TD><TD>[0x0 : 0x3]</TD><TD>rw</TD>", rendered)
            self.assertIn("<TD>mem</TD><TD>A</TD><TD>[0x1000 : 0x100f]</TD><TD>rw</TD>", rendered)
            self.assertIn('bus -> mmio_map [label="address map"];', rendered)
            self.assertIn('provenance [shape=note, label="component libraries\\ngen.uhlslib.json"];', rendered)
            self.assertIn('core [label="HLS core\\nwrapped_core"];', rendered)
            self.assertIn('label="memory A', rendered)
            self.assertNotIn('label="external ports', rendered)

    def test_view_command_renders_uglir_area_pretty(self) -> None:
        uglir = """design wrapped
stage uglir
input  clk : clock
input  rst : i1
output y : i1
resources {
  reg state_q : i1
}
assign y = state_q
seq clk {
  if rst {
    state_q <= false
  } else {
    state_q <= true
  }
}
"""
        report = AnalyticalAreaReport(
            design_name="wrapped",
            stage="uglir",
            total_area_um2=123.0,
            items=(),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wrapped.uglir"
            path.write_text(uglir, encoding="utf-8")

            stdout = io.StringIO()
            with patch("uhls.cli.estimate_analytical_area", return_value=report):
                with redirect_stdout(stdout):
                    self.assertEqual(main(["view", str(path), "--what", "area"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("analytical area estimate for design 'wrapped' (uglir)", rendered)
            self.assertIn("total estimated area: 123.000 um^2", rendered)

    def test_view_command_renders_fsm_area_pretty(self) -> None:
        fsm = """design add1
stage fsm
schedule kind=control_steps
input  x : i32
output result : i32
resources {
  fu ewms0 : EWMS
  reg r_i32_0 : i32
}
controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {
  input  req_valid : i1
  input  resp_ready : i1
  output req_ready : i1
  output resp_valid : i1
  state IDLE code=1
  state T0 code=2
  state T1 code=4
  state T2 code=8
  state DONE code=16
  transition IDLE -> T0 when=req_valid && req_ready
  transition T0 -> T1
  transition T1 -> T2
  transition T2 -> DONE
  transition DONE -> IDLE when=resp_valid && resp_ready
  emit IDLE req_ready=true
  emit T0 issue=[ewms0<-v1]
  emit T1 latch=[r_i32_0]
  emit DONE resp_valid=true
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add x, 1:i32 : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2
  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  steps [0:1]
  latency 2
  value v1 -> r_i32_0 live=[1:1]
}
"""
        report = AnalyticalAreaReport(
            design_name="add1",
            stage="fsm",
            total_area_um2=55.0,
            items=(),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.fsm.uhir"
            path.write_text(fsm, encoding="utf-8")

            stdout = io.StringIO()
            with patch("uhls.cli.estimate_analytical_area", return_value=report):
                with redirect_stdout(stdout):
                    self.assertEqual(main(["view", str(path), "--what", "area"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("analytical area estimate for design 'add1' (fsm)", rendered)
            self.assertIn("total estimated area: 55.000 um^2", rendered)

    def test_view_command_renders_uglir_area_synth_pretty(self) -> None:
        uglir = """design wrapped
stage uglir
input  clk : clock
output y : i1
resources {
  reg state_q : i1
}
assign y = state_q
seq clk {
  state_q <= true
}
"""
        report = AreaEstimateReport(
            target="ihp130",
            module_name="wrapped",
            report_path=Path("reports/synth_stat.txt"),
            total_cells=42,
            total_area_um2=123.0,
            sequential_area_um2=10.0,
            sequential_percent=8.1,
            macro_cells=0,
            macro_area_um2=0.0,
            stdcell_cells=42,
            stdcell_area_um2=123.0,
            estimated_core_area_um2=351.4,
            utilization_percent=35.0,
            num_wires=4,
            num_wire_bits=8,
            num_public_wires=2,
            num_public_wire_bits=2,
            num_ports=3,
            num_port_bits=3,
            cell_stats=(),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wrapped.uglir"
            path.write_text(uglir, encoding="utf-8")

            stdout = io.StringIO()
            with patch("uhls.cli._estimate_area_for_uglir_design", return_value=report):
                with redirect_stdout(stdout):
                    self.assertEqual(main(["view", str(path), "--what", "area_synth", "--target", "ihp130"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("area estimate for module 'wrapped' (ihp130)", rendered)
            self.assertIn("total mapped area: 123.000 um^2", rendered)

    def test_drv_command_emits_c_driver_from_wrapped_uglir(self) -> None:
        uglir = """design wrapped
stage uglir
input  clk : clock
input  rst : i1
input  wb_cyc_i : i1
input  wb_stb_i : i1
output wb_ack_o : i1
output wb_dat_o : u32
address_map wishbone {
  register control_status offset=32'h0000_0000 access=rw symbol=WB_REG_CONTROL_STATUS
  register x offset=32'h0000_0100 access=rw symbol=WB_REG_IN_X type=i32
  register result offset=32'h0000_0200 access=ro symbol=WB_REG_OUT_RESULT type=i32
  memory A offset=32'h0000_1000 span=32'h0000_0010 access=rw symbol=WB_MEM_A_BASE word_t=i32 depth=4
}
resources {
  reg x_q : i32
  reg result_q : i32
  mem A_mem_q : i32[4]
}
assign wb_ack_o = true
assign wb_dat_o = 0:u32
seq clk {
  if rst {
    x_q <= 0:i32
  } else {
    x_q <= x_q
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wrapped.uglir"
            path.write_text(uglir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["drv", str(path), "--lang", "c"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("WRAPPED_DRV_REG_CONTROL_STATUS_RANGE_START", rendered)
            self.assertIn("wrapped_drv_init(wrapped_drv_t *inst, uintptr_t base_addr)", rendered)
            self.assertIn("wrapped_drv_start_nonblocking(wrapped_drv_t *inst)", rendered)
            self.assertIn("wrapped_drv_start_blocking(wrapped_drv_t *inst, int32_t value_x)", rendered)

    def test_run_command_supports_verilator_backed_function_call(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y

func main() -> i32

block entry:
    t0_0:i32 = call add1(7:i32)
    ret t0_0
"""
        uglir = """design add1
stage uglir
input  clk : clock
input  rst : i1
input  wb_cyc_i : i1
input  wb_stb_i : i1
input  wb_we_i : i1
input  wb_adr_i : u32
input  wb_dat_i : u32
input  wb_sel_i : u4
output wb_dat_o : u32
output wb_ack_o : i1
address_map wishbone {
  register control_status offset=32'h0000_0000 access=rw symbol=WB_REG_CONTROL_STATUS
  register x offset=32'h0000_0100 access=rw symbol=WB_REG_IN_X type=i32
  register result offset=32'h0000_0200 access=ro symbol=WB_REG_OUT_RESULT type=i32
}
resources {
  reg start_pending_q : i1
  reg busy_q : i1
  reg done_q : i1
  reg x_q : i32
  reg result_q : i32
}
assign wb_ack_o = wb_cyc_i & wb_stb_i
assign wb_dat_o = (
  (wb_adr_i == 32'h0000_0000) ? {0:u28, true, start_pending_q, busy_q, done_q} :
  ((wb_adr_i == 32'h0000_0100) ? x_q :
   ((wb_adr_i == 32'h0000_0200) ? result_q : 0:u32))
)
seq clk {
  if rst {
    start_pending_q <= false
    busy_q <= false
    done_q <= false
    x_q <= 0:i32
    result_q <= 0:i32
  } else {
    x_q <= ((wb_cyc_i & wb_stb_i) && wb_we_i && (wb_adr_i == 32'h0000_0100)) ? wb_dat_i : x_q
    start_pending_q <= false
    busy_q <= false
    done_q <= ((wb_cyc_i & wb_stb_i) && wb_we_i && (wb_adr_i == 32'h0000_0000) && wb_dat_i[0]) ? true : done_q
    result_q <= ((wb_cyc_i & wb_stb_i) && wb_we_i && (wb_adr_i == 32'h0000_0000) && wb_dat_i[0]) ? (x_q + 1:i32) : result_q
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "prog.uir"
            uglir_path = root / "add1.uglir"
            uir_path.write_text(uir, encoding="utf-8")
            uglir_path.write_text(uglir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(
                    main(["run", str(uir_path), "--function", "main", "--backend", "verilator", "--uglir", str(uglir_path)]),
                    0,
                )

            rendered = stdout.getvalue().strip().splitlines()
            self.assertEqual(rendered[0], "8")
            self.assertEqual(rendered[1], "verilator invocation report:")
            self.assertIn("1. add1 in: x=7 out: return=8", rendered[2])
            self.assertIn("latency=", rendered[2])
            self.assertIn("ii=", rendered[2])

    def test_run_command_supports_verilator_vcd_output(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y

func main() -> i32

block entry:
    t0_0:i32 = call add1(7:i32)
    t0_1:i32 = call add1(8:i32)
    t0_2:i32 = add t0_0, t0_1
    ret t0_2
"""
        uglir = """design add1
stage uglir
input  clk : clock
input  rst : i1
input  wb_cyc_i : i1
input  wb_stb_i : i1
input  wb_we_i : i1
input  wb_adr_i : u32
input  wb_dat_i : u32
input  wb_sel_i : u4
output wb_dat_o : u32
output wb_ack_o : i1
address_map wishbone {
  register control_status offset=32'h0000_0000 access=rw symbol=WB_REG_CONTROL_STATUS
  register x offset=32'h0000_0100 access=rw symbol=WB_REG_IN_X type=i32
  register result offset=32'h0000_0200 access=ro symbol=WB_REG_OUT_RESULT type=i32
}
resources {
  reg start_pending_q : i1
  reg busy_q : i1
  reg done_q : i1
  reg x_q : i32
  reg result_q : i32
}
assign wb_ack_o = wb_cyc_i & wb_stb_i
assign wb_dat_o = (
  (wb_adr_i == 32'h0000_0000) ? {0:u28, true, start_pending_q, busy_q, done_q} :
  ((wb_adr_i == 32'h0000_0100) ? x_q :
   ((wb_adr_i == 32'h0000_0200) ? result_q : 0:u32))
)
seq clk {
  if rst {
    start_pending_q <= false
    busy_q <= false
    done_q <= false
    x_q <= 0:i32
    result_q <= 0:i32
  } else {
    x_q <= ((wb_cyc_i & wb_stb_i) && wb_we_i && (wb_adr_i == 32'h0000_0100)) ? wb_dat_i : x_q
    start_pending_q <= false
    busy_q <= false
    done_q <= ((wb_cyc_i & wb_stb_i) && wb_we_i && (wb_adr_i == 32'h0000_0000) && wb_dat_i[0]) ? true : done_q
    result_q <= ((wb_cyc_i & wb_stb_i) && wb_we_i && (wb_adr_i == 32'h0000_0000) && wb_dat_i[0]) ? (x_q + 1:i32) : result_q
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uir_path = root / "prog.uir"
            uglir_path = root / "add1.uglir"
            vcd_path = root / "trace.vcd"
            uir_path.write_text(uir, encoding="utf-8")
            uglir_path.write_text(uglir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(
                    main(
                        [
                            "run",
                            str(uir_path),
                            "--function",
                            "main",
                            "--backend",
                            "verilator",
                            "--uglir",
                            str(uglir_path),
                            "--vcd",
                            str(vcd_path),
                        ]
                    ),
                    0,
                )

            rendered = stdout.getvalue().strip().splitlines()
            self.assertEqual(rendered[0], "17")
            self.assertEqual(rendered[1], "verilator invocation report:")
            self.assertIn("1. add1 in: x=7 out: return=8", rendered[2])
            self.assertIn(f"vcd={vcd_path}", rendered[2])
            self.assertIn("2. add1 in: x=8 out: return=9", rendered[3])
            self.assertIn(f"vcd={root / 'trace_2.vcd'}", rendered[3])
            self.assertTrue(vcd_path.is_file())
            self.assertTrue((root / "trace_2.vcd").is_file())
            self.assertGreater(vcd_path.stat().st_size, 0)
            self.assertGreater((root / "trace_2.vcd").stat().st_size, 0)

    def test_lint_accepts_component_library_json(self) -> None:
        library = {
            "components": {
                "MEM": {
                    "kind": "memory",
                    "parameters": {
                        "word_t": {"kind": "type"},
                        "word_len": {"kind": "int"},
                    },
                    "ports": {
                        "addr": {"dir": "input", "type": "i32"},
                        "rdata": {"dir": "output", "type": "i32"},
                    },
                    "supports": {
                        "load": {"ii": 1, "d": 1},
                    },
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "ressources.json"
            path.write_text(json.dumps(library), encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["lint", str(path)]), 0)
            self.assertEqual(stdout.getvalue().strip(), "ok")

    def test_view_command_renders_cfg_dot_for_uir(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(path), "--what", "cfg", "--dot"]), 0)
            self.assertIn('digraph "add1"', stdout.getvalue())

    def test_asic_command_emits_ihp130_flow_bundle(self) -> None:
        uglir = """design add1
stage uglir
input  clk : clock
input  rst : i1
input  x : i32
output y : i32
resources {
  inst gen_alu0 : GEN_ALU
}
assign y = x
"""
        library = {
            "components": {
                "GEN_ALU": {
                    "kind": "combinational",
                    "hdl": {
                        "language": "verilog",
                        "module": "GEN_ALU",
                        "source": "rtl/gen_alu.v",
                    },
                    "ports": {
                        "a": {"dir": "input", "type": "i32"},
                        "y": {"dir": "output", "type": "i32"},
                    },
                    "supports": {"add": {"ii": 1, "d": 1}},
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uglir_path = root / "add1.uglir"
            lib_path = root / "gen.uhlslib.json"
            outdir = root / "asic"
            uglir_path.write_text(uglir, encoding="utf-8")
            lib_path.write_text(json.dumps(library), encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(
                    main(
                        [
                            "asic",
                            str(uglir_path),
                            "--target",
                            "ihp130",
                            "--resources",
                            str(lib_path),
                            "--outdir",
                            str(outdir),
                            "--clock-period",
                            "5.0",
                        ]
                    ),
                    0,
                )

            self.assertEqual(stdout.getvalue().strip(), str(outdir.resolve()))
            self.assertTrue((outdir / "add1.v").is_file())
            self.assertTrue((outdir / "constraints.sdc").is_file())
            self.assertTrue((outdir / "orfs.mk").is_file())
            self.assertTrue((outdir / "macros.json").is_file())
            self.assertTrue((outdir / "floorplan_hints.tcl").is_file())
            self.assertTrue((outdir / "macro_place.tcl").is_file())
            self.assertTrue((outdir / "orfs" / "config.mk").is_file())
            self.assertTrue((outdir / "orfs" / "run_orfs.sh").is_file())
            self.assertTrue((outdir / "orfs" / "rtl" / "add1.v").is_file())
            self.assertTrue((outdir / "orfs" / "constraints.sdc").is_file())
            self.assertTrue((outdir / "orfs" / "floorplan_hints.tcl").is_file())
            self.assertTrue((outdir / "orfs" / "macro_place.tcl").is_file())
            self.assertTrue((outdir / "orfs" / "macros.json").is_file())
            self.assertIn("create_clock [get_ports {clk}] -name clk -period 5", (outdir / "constraints.sdc").read_text(encoding="utf-8"))
            self.assertIn("export PLATFORM = ihp-sg13g2", (outdir / "orfs.mk").read_text(encoding="utf-8"))
            self.assertIn("export MACRO_PLACEMENT_TCL = macro_place.tcl", (outdir / "orfs.mk").read_text(encoding="utf-8"))
            self.assertIn(
                "export VERILOG_FILES = rtl/add1.v ../../rtl/gen_alu.v",
                (outdir / "orfs" / "config.mk").read_text(encoding="utf-8"),
            )
            self.assertIn("export CORE_UTILIZATION ?= 35", (outdir / "orfs" / "config.mk").read_text(encoding="utf-8"))
            self.assertIn("export MACRO_PLACE_HALO ?= 10 10", (outdir / "orfs" / "config.mk").read_text(encoding="utf-8"))
            self.assertIn('DESIGN_CONFIG="${SCRIPT_DIR}/config.mk"', (outdir / "orfs" / "run_orfs.sh").read_text(encoding="utf-8"))

    def test_asic_command_uses_embedded_component_library_provenance(self) -> None:
        uglir = """design add1
stage uglir
component_library "gen.uhlslib.json"
input  clk : clock
input  rst : i1
input  x : i32
output y : i32
resources {
  inst gen_alu0 : GEN_ALU
}
assign y = x
"""
        library = {
            "components": {
                "GEN_ALU": {
                    "kind": "combinational",
                    "hdl": {
                        "language": "verilog",
                        "module": "GEN_ALU",
                        "source": "rtl/gen_alu.v",
                    },
                    "ports": {
                        "a": {"dir": "input", "type": "i32"},
                        "y": {"dir": "output", "type": "i32"},
                    },
                    "supports": {"add": {"ii": 1, "d": 1}},
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uglir_path = root / "add1.uglir"
            lib_path = root / "gen.uhlslib.json"
            outdir = root / "asic"
            uglir_path.write_text(uglir, encoding="utf-8")
            lib_path.write_text(json.dumps(library), encoding="utf-8")

            self.assertEqual(
                main(
                    [
                        "asic",
                        str(uglir_path),
                        "--target",
                        "ihp130",
                        "--outdir",
                        str(outdir),
                    ]
                ),
                0,
            )

            self.assertTrue((outdir / "add1.v").is_file())
            self.assertTrue((outdir / "constraints.sdc").is_file())
            self.assertTrue((outdir / "orfs.mk").is_file())
            self.assertTrue((outdir / "macros.json").is_file())
            self.assertTrue((outdir / "floorplan_hints.tcl").is_file())
            self.assertTrue((outdir / "macro_place.tcl").is_file())
            self.assertTrue((outdir / "orfs" / "config.mk").is_file())
            self.assertTrue((outdir / "orfs" / "run_orfs.sh").is_file())

    def test_view_command_infers_seq_dot_for_seq_uhir(self) -> None:
        seq = """design add1
stage seq

region proc_add1 kind=procedure {
  node v0 = nop role=source
  node v1 = add x, 1 : i32
  node v2 = ret v1
  node v3 = nop role=sink

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.seq.uhir"
            path.write_text(seq, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(path), "--dot"]), 0)
            self.assertIn('digraph "add1.seq"', stdout.getvalue())

    def test_view_command_lists_supported_whats_for_invalid_request(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.uir"
            path.write_text(uir, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["view", str(path), "--what", "sched", "--dot"]), 1)
            self.assertIn("supported --what values: uir, cfg, dfg, cdfg", stderr.getvalue())

    def test_opt_command_runs_constprop_pipeline(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    t0:i32 = const 1:i32
    t1:i32 = add t0, 1
    ret t1
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.uir"
            out_path = Path(tmpdir) / "add1_opt.uir"
            path.write_text(uir, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["opt", str(path), "-p", "constprop,dce", "-o", str(out_path)]), 0)
            self.assertEqual(stderr.getvalue(), "")
            self.assertIn("ret 2:i32", out_path.read_text(encoding="utf-8"))

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["opt", str(path), "-p", "constprop,dce"]), 0)
            self.assertIn("ret 2:i32", stdout.getvalue())

    def test_opt_command_runs_implemented_cfg_transform_passes(self) -> None:
        uir = """func cleanup() -> i32

block entry:
    br jump

block jump:
    br exit

block exit:
    x:i32 = const 7:i32
    ret x
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cleanup.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["opt", str(path), "-p", "simplify_cfg"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("func cleanup", rendered)
            self.assertNotIn("block jump:", rendered)

    def test_opt_command_expands_canonicalize_pipeline_alias(self) -> None:
        uir = """func unused() -> i32

block entry:
    ret 0:i32

func sum_to_8() -> i32

block entry:
    acc_0:i32 = const 0:i32
    i_0:i32 = const 0:i32
    br for_header_1

block for_header_1:
    acc_1:i32 = phi(entry: acc_0, for_body_2: acc_2, for_body_2_unroll_1: acc_2__u1)
    i_1:i32 = phi(entry: i_0, for_body_2: i_2, for_body_2_unroll_1: i_2__u1)
    t0_0:i1 = lt i_1, 8:i32
    cbr t0_0, for_body_2, for_exit_4

block for_body_2:
    t1_0:i32 = add acc_1, i_1
    acc_2:i32 = mov t1_0
    t2_0:i32 = add i_1, 1:i32
    i_2:i32 = mov t2_0
    t0_0__u1:i1 = lt i_2, 8:i32
    cbr t0_0__u1, for_body_2_unroll_1, for_header_1

block for_body_2_unroll_1:
    t1_0__u1:i32 = add acc_2, i_2
    acc_2__u1:i32 = mov t1_0__u1
    t2_0__u1:i32 = add i_2, 1:i32
    i_2__u1:i32 = mov t2_0__u1
    br for_header_1

block for_exit_4:
    ret acc_1
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sum_to_8.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["opt", str(path), "-p", "canonicalize"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("block for_header_1_latch:", rendered)
            self.assertIn("for_header_1_latch:", rendered)
            self.assertIn("func sum_to_8", rendered)
            self.assertIn("func unused", rendered)

    def test_opt_command_inline_calls_warns_for_missing_requested_caller(self) -> None:
        uir = """func foo(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y

func caller(x:i32) -> i32

block entry:
    y:i32 = call foo(x)
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "caller.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(main(["opt", str(path), "-p", "inline_calls", "--pass-arg", "missing"]), 0)

            self.assertIn("func caller", stdout.getvalue())
            self.assertIn(
                "warning: inline_calls: requested caller 'missing' was not found in the translation unit",
                stderr.getvalue(),
            )

    def test_opt_command_inline_calls_warns_for_missing_requested_callee_selector(self) -> None:
        uir = """func foo(x:i32) -> i32

block entry:
    y:i32 = add x, 1
    ret y

func caller(x:i32) -> i32

block entry:
    y:i32 = call foo(x)
    ret y
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "caller.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            stderr = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                self.assertEqual(main(["opt", str(path), "-p", "inline_calls", "--pass-arg", "callee:missing"]), 0)

            self.assertIn("func caller", stdout.getvalue())
            self.assertIn(
                "warning: inline_calls: requested callee 'missing' was not found in the translation unit",
                stderr.getvalue(),
            )

    def test_opt_command_loads_external_pass_from_python_file(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    t0:i32 = add x, 1
    ret t0
"""
        plugin = """
from copy import deepcopy

def external_mark(ir):
    result = deepcopy(ir)
    result.name = "external_opt_ran"
    return result
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = root / "add1.uir"
            plugin_path = root / "external_pass.py"
            path.write_text(uir, encoding="utf-8")
            plugin_path.write_text(plugin, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["opt", str(path), "-p", f"{plugin_path}:external_mark"]), 0)

            rendered = stdout.getvalue()
            self.assertIn("module external_opt_ran", rendered)
            self.assertIn("func add1", rendered)

    def test_opt_command_loads_external_pass_module_that_uses_dataclass(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    t0:i32 = add x, 1
    ret t0
"""
        plugin = """
from dataclasses import dataclass
from copy import deepcopy

@dataclass(frozen=True)
class Marker:
    name: str = "external_dataclass_opt"

def external_mark(ir):
    result = deepcopy(ir)
    result.name = Marker().name
    return result
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = root / "add1.uir"
            plugin_path = root / "external_pass.py"
            path.write_text(uir, encoding="utf-8")
            plugin_path.write_text(plugin, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["opt", str(path), "-p", f"{plugin_path}:external_mark"]), 0)

            self.assertIn("module external_dataclass_opt", stdout.getvalue())

    def test_opt_command_forwards_shared_pass_args_to_external_callable(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    t0:i32 = add x, 1
    ret t0
"""
        plugin = """
from copy import deepcopy

def external_mark(ir, context, pass_args):
    result = deepcopy(ir)
    result.name = ",".join(pass_args)
    context.data["seen_pass_args"] = list(pass_args)
    return result
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = root / "add1.uir"
            plugin_path = root / "external_pass.py"
            path.write_text(uir, encoding="utf-8")
            plugin_path.write_text(plugin, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(
                    main(
                        [
                            "opt",
                            str(path),
                            "-p",
                            f"{plugin_path}:external_mark",
                            "--pass-arg",
                            "caller",
                            "--pass-arg",
                            "4",
                        ]
                    ),
                    0,
                )

            self.assertIn("module caller,4", stdout.getvalue())

    def test_opt_command_forwards_shared_pass_args_to_external_pass_class_constructor(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    t0:i32 = add x, 1
    ret t0
"""
        plugin = """
from copy import deepcopy

class ExternalPass:
    def __init__(self, pass_args):
        self.name = "external_ctor"
        self._pass_args = pass_args

    def run(self, ir, context):
        result = deepcopy(ir)
        result.name = ":".join(self._pass_args)
        return result
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            path = root / "add1.uir"
            plugin_path = root / "external_pass.py"
            path.write_text(uir, encoding="utf-8")
            plugin_path.write_text(plugin, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(
                    main(
                        [
                            "opt",
                            str(path),
                            "-p",
                            f"{plugin_path}:ExternalPass",
                            "--pass-arg",
                            "accum",
                            "--pass-arg",
                            "8",
                        ]
                    ),
                    0,
                )

            self.assertIn("module accum:8", stdout.getvalue())

    def test_opt_command_loads_external_zero_arg_pass_factory(self) -> None:
        uir = """func cleanup() -> i32

block entry:
    br jump

block jump:
    br exit

block exit:
    x:i32 = const 7:i32
    ret x
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cleanup.uir"
            path.write_text(uir, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(
                    main(
                        [
                            "opt",
                            str(path),
                            "-p",
                            "./src/uhls/passes/opt/simplify_cfg.py:SimplifyCFGPass",
                        ]
                    ),
                    0,
                )

            rendered = stdout.getvalue()
            self.assertIn("func cleanup", rendered)
            self.assertNotIn("block jump:", rendered)

    def test_opt_command_reports_external_analysis_helpers_cleanly(self) -> None:
        uir = """func add1(x:i32) -> i32

block entry:
    t0:i32 = add x, 1
    ret t0
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "add1.uir"
            path.write_text(uir, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(
                    main(["opt", str(path), "-p", "./src/uhls/passes/analyze/cfg.py:control_flow"]),
                    1,
                )

            rendered = stderr.getvalue()
            self.assertIn("optimization pipeline failed", rendered)
            self.assertIn("has no attribute 'blocks'", rendered)
            self.assertNotIn("Traceback", rendered)

    def test_bind_command_lowers_sched_to_bind(self) -> None:
        sched = """design add_pair
stage sched
schedule kind=control_steps

region proc_add_pair kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add a, b : i32 class=FU_ADD ii=1 delay=1 start=0 end=0
  node v2 = add c, d : i32 class=FU_ADD ii=1 delay=1 start=0 end=0
  node v3 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v4 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v0 -> v2
  edge data v1 -> v3
  edge data v2 -> v3
  edge data v3 -> v4

  steps [0:1]
  latency 2
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "add_pair.sched.uhir"
            bind_path = root / "add_pair.bind.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            self.assertEqual(main(["bind", str(sched_path), "--algo", "left_edge", "-o", str(bind_path)]), 0)

            bind_text = bind_path.read_text(encoding="utf-8")
            self.assertIn("stage bind", bind_text)
            self.assertIn("fu fu_add0 : FU_ADD", bind_text)
            self.assertIn("fu fu_add1 : FU_ADD", bind_text)
            self.assertIn("reg r_i32_0 : i32", bind_text)
            self.assertIn("reg r_i32_1 : i32", bind_text)
            self.assertIn("value v1 -> r_i32_0 live=[1:1]", bind_text)
            self.assertIn("node v1 = add a, b : i32 class=FU_ADD ii=1 delay=1 start=0 end=0 bind=fu_add0", bind_text)

    def test_bind_command_prefers_mapped_value_ids_in_emitted_bindings(self) -> None:
        sched = """design mapped_values
stage sched
schedule kind=control_steps

region proc_mapped_values kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add a, b : i32 class=FU_ADD ii=1 delay=1 start=0 end=0
  node v2 = add v1, c : i32 class=FU_ADD ii=1 delay=1 start=1 end=1
  node v3 = ret v2 class=CTRL ii=0 delay=0 start=2 end=2
  node v4 = nop role=sink class=CTRL ii=0 delay=0 start=3 end=3

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  edge data v3 -> v4

  map v1 <- t1_0
  map v2 <- t2_0
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "mapped_values.sched.uhir"
            bind_path = root / "mapped_values.bind.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            self.assertEqual(main(["bind", str(sched_path), "--algo", "left_edge", "-o", str(bind_path)]), 0)

            bind_text = bind_path.read_text(encoding="utf-8")
            self.assertIn("value t1_0 -> r_i32_0 live=[1:1]", bind_text)
            self.assertIn("value t2_0 -> r_i32_0 live=[2:2]", bind_text)

    def test_bind_command_supports_compat_for_symbolic_sched(self) -> None:
        sched = """design dyn_compat
stage sched
schedule kind=hierarchical

region proc_dyn_compat kind=procedure {
  region_ref proc_callee
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = call x child=proc_callee class=CTRL ii=II delay=symb_delay_v1 start=0 end=symb_delay_v1 - 1 timing=symbolic completion=symb_done_v1 ready=symb_ready_v1 handshake=ready_done
  node v2 = add a, b : i32 class=FU_ADD ii=1 delay=1 start=max(0, symb_delay_v1) end=max(0, symb_delay_v1) + 1 - 1
  node v3 = add v2, c : i32 class=FU_ADD ii=1 delay=1 start=max(0, max(0, symb_delay_v1) + 1) end=max(0, max(0, symb_delay_v1) + 1) + 1 - 1
  node v4 = nop role=sink class=CTRL ii=0 delay=0 start=0 end=0

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  edge data v3 -> v4
}

region proc_callee kind=procedure {
  node c0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node c1 = nop role=sink class=CTRL ii=0 delay=0 start=0 end=0
  edge data c0 -> c1
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "dyn_compat.sched.uhir"
            bind_path = root / "dyn_compat.bind.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            self.assertEqual(main(["bind", str(sched_path), "--algo", "compat", "-o", str(bind_path)]), 0)

            bind_text = bind_path.read_text(encoding="utf-8")
            self.assertIn("stage bind", bind_text)
            self.assertIn("fu fu_add0 : FU_ADD", bind_text)
            self.assertNotIn("reg ", bind_text)
            self.assertIn("node v2 = add a, b : i32 class=FU_ADD ii=1 delay=1 start=symb_delay_v1 end=symb_delay_v1 bind=fu_add0", bind_text)
            self.assertIn("node v3 = add v2, c : i32 class=FU_ADD ii=1 delay=1 start=symb_delay_v1 + 1 end=symb_delay_v1 + 1 bind=fu_add0", bind_text)

    def test_bind_command_rejects_flatten_with_compat(self) -> None:
        sched = """design dyn_compat
stage sched
schedule kind=hierarchical

region proc_dyn_compat kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add x, y : i32 class=FU_ADD ii=1 delay=1 start=max(0, symb_delay_v4) end=max(0, symb_delay_v4) + 1 - 1
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=0 end=0
  edge data v0 -> v1
  edge data v1 -> v2
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "dyn_compat.sched.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["bind", str(sched_path), "--algo", "compat", "--flatten"]), 1)
            self.assertIn("does not support --flatten", stderr.getvalue())

    def test_fsm_command_lowers_bind_to_fsm(self) -> None:
        bind = """design add1
stage bind
schedule kind=control_steps
resources {
  fu ewms0 : EWMS
  reg r_i32_0 : i32
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add x, 1:i32 : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3

  steps [0:1]
  latency 2
  value v1 -> r_i32_0 live=[1:1]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "add1.bind.uhir"
            fsm_path = root / "add1.fsm.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            self.assertEqual(main(["fsm", str(bind_path), "--encoding", "one_hot", "-o", str(fsm_path)]), 0)

            fsm_text = fsm_path.read_text(encoding="utf-8")
            self.assertIn("stage fsm", fsm_text)
            self.assertIn("controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {", fsm_text)
            self.assertIn("input  req_valid : i1", fsm_text)
            self.assertIn("output resp_valid : i1", fsm_text)
            self.assertIn("state IDLE code=1", fsm_text)
            self.assertIn("transition IDLE -> T0 when=req_valid && req_ready", fsm_text)
            self.assertIn("emit T0 issue=[ewms0<-v1]", fsm_text)
            self.assertIn("emit T1 latch=[r_i32_0]", fsm_text)

    def test_view_command_supports_fsm_dot_output(self) -> None:
        bind = """design add1
stage bind
schedule kind=control_steps
resources {
  fu ewms0 : EWMS
  reg r_i32_0 : i32
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add x, 1:i32 : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3

  steps [0:1]
  latency 2
  value v1 -> r_i32_0 live=[1:1]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "add1.bind.uhir"
            fsm_path = root / "add1.fsm.uhir"
            dot_path = root / "add1.fsm.dot"
            bind_path.write_text(bind, encoding="utf-8")

            self.assertEqual(main(["fsm", str(bind_path), "--encoding", "one_hot", "-o", str(fsm_path)]), 0)
            self.assertEqual(main(["view", str(fsm_path), "--dot", "-o", str(dot_path)]), 0)

            dot_text = dot_path.read_text(encoding="utf-8")
            self.assertIn('digraph "add1.fsm"', dot_text)
            self.assertIn('"C0:IDLE"', dot_text)
            self.assertIn('"C0:IDLE" -> "C0:T0"', dot_text)
            self.assertIn('"C0:IDLE" [label="IDLE\ncode=1\nreq_ready=true"', dot_text)
            self.assertIn('"C0:T0" [label="T0\ncode=2\nissue=[ewms0<-v1]"', dot_text)

    def test_fsm_command_emits_mux_select_actions(self) -> None:
        bind = """design acc
stage bind
schedule kind=control_steps
resources {
  fu ewms0 : EWMS
  reg r_acc : i32
}

region proc_acc kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add acc, x : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3

  steps [0:1]
  latency 2
  value v1 -> r_acc live=[1:1]
  mux mx0 : input=[r_acc, r_next] output=r_acc sel=state
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "acc.bind.uhir"
            fsm_path = root / "acc.fsm.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            self.assertEqual(main(["fsm", str(bind_path), "--encoding", "binary", "-o", str(fsm_path)]), 0)

            fsm_text = fsm_path.read_text(encoding="utf-8")
            self.assertIn("emit T1 latch=[r_acc] select=[mx0<-state]", fsm_text)

    def test_fsm_command_lowers_fu_only_symbolic_bind_to_dynamic_controller(self) -> None:
        bind = """design dyn
stage bind
schedule kind=hierarchical
resources {
  fu fu_add0 : FU_ADD
}

region proc_dyn kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = call child=callee class=CTRL ii=symb_ii_v1 delay=symb_delay_v1 start=0 end=symb_delay_v1 timing=symbolic completion=symb_done_v1 ready=symb_ready_v1 handshake=ready_done
  node v2 = add x, y : i32 class=FU_ADD ii=1 delay=1 start=symb_delay_v1 end=symb_delay_v1 + 1 - 1 bind=fu_add0
  node v3 = ret v2 class=CTRL ii=0 delay=0 start=symb_delay_v1 + 1 end=symb_delay_v1 + 1
  node v4 = nop role=sink class=CTRL ii=0 delay=0 start=symb_delay_v1 + 1 end=symb_delay_v1 + 1
  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  edge data v3 -> v4
  edge seq v1 -> callee hierarchy=true
  edge seq callee -> v1 hierarchy=true
}

region callee kind=procedure parent=proc_dyn {
  node c0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node c1 = nop role=sink class=CTRL ii=0 delay=0 start=0 end=0
  edge data c0 -> c1
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "dyn.bind.uhir"
            fsm_path = root / "dyn.fsm.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            self.assertEqual(main(["fsm", str(bind_path), "--encoding", "binary", "-o", str(fsm_path)]), 0)

            fsm_text = fsm_path.read_text(encoding="utf-8")
            self.assertIn("stage fsm", fsm_text)
            self.assertIn("state WAIT_v1 code=2", fsm_text)
            self.assertIn("transition IDLE -> P0 when=req_valid && req_ready && symb_ready_v1", fsm_text)
            self.assertIn("transition WAIT_v1 -> P1 when=symb_done_v1", fsm_text)
            self.assertIn("emit P0 activate=[v1]", fsm_text)
            self.assertIn("emit P1 issue=[fu_add0<-v2]", fsm_text)

    def test_fsm_command_adds_recursive_loop_child_controller(self) -> None:
        bind = """design dyn_loop
stage bind
schedule kind=hierarchical
resources {
  fu fu_hdr0 : FU_HDR
  fu fu_body0 : FU_BODY
  reg r_acc : i32
}

region proc_dyn_loop kind=procedure {
  region_ref loop_hdr
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = loop child=loop_hdr class=CTRL ii=symb_ii_v1 delay=symb_delay_v1 start=0 end=symb_delay_v1 - 1 timing=symbolic completion=symb_done_v1 ready=symb_ready_v1 handshake=ready_done continue_condition=c iterate_when=c exit_when=!c
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=symb_delay_v1 end=symb_delay_v1
  edge data v0 -> v1
  edge data v1 -> v2
  edge seq v1 -> loop_hdr hierarchy=true
  edge seq loop_hdr -> v1 hierarchy=true
}

region loop_hdr kind=loop parent=proc_dyn_loop {
  region_ref loop_body
  region_ref loop_exit
  node h0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node h1 = add i, 1:i32 : i32 class=FU_HDR ii=1 delay=1 start=0 end=0 bind=fu_hdr0
  node h2 = branch c true_child=loop_body false_child=loop_exit class=CTRL ii=0 delay=2 timing=static start=1 end=2
  node h3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2
  edge data h0 -> h1
  edge data h1 -> h2
  edge data h2 -> h3
  steps [0:2]
  latency 3
}

region loop_body kind=body parent=loop_hdr {
  node b0 = nop role=source class=CTRL ii=0 delay=0 start=1 end=1
  node b1 = mul x, y : i32 class=FU_BODY ii=1 delay=1 start=1 end=1 bind=fu_body0
  node b2 = add b1, z : i32 class=FU_BODY ii=1 delay=1 start=2 end=2 bind=fu_body0
  node b3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2
  edge data b0 -> b1
  edge data b1 -> b2
  edge data b2 -> b3
  steps [1:2]
  latency 2
  value b1 -> r_acc live=[2:2]
  mux mx_body : input=[r_acc, r_next] output=r_acc sel=body_state
}

region loop_exit kind=empty parent=loop_hdr {
  node e0 = nop role=source class=CTRL ii=0 delay=0 start=1 end=1
  node e1 = nop role=sink class=CTRL ii=0 delay=0 start=1 end=1
  edge data e0 -> e1
  steps [1:1]
  latency 0
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "dyn_loop.bind.uhir"
            fsm_path = root / "dyn_loop.fsm.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            self.assertEqual(main(["fsm", str(bind_path), "--encoding", "binary", "-o", str(fsm_path)]), 0)

            fsm_text = fsm_path.read_text(encoding="utf-8")
            self.assertIn("controller C_loop_hdr encoding=binary protocol=act_done completion_order=in_order overlap=true region=loop_hdr parent_node=v1 {", fsm_text)
            self.assertIn("link C_loop_hdr via=v1 act=[activate, act_valid] ready=[ready, act_ready] done=[completion, done_valid] done_ready=[resp_ready, done_ready]", fsm_text)
            self.assertIn("input  act_valid : i1", fsm_text)
            self.assertIn("output done_valid : i1", fsm_text)
            self.assertIn("transition IDLE -> T0 when=act_valid && act_ready", fsm_text)
            self.assertIn("transition T0 -> T1 when=c", fsm_text)
            self.assertIn("transition T0 -> DONE when=!c", fsm_text)
            self.assertIn("emit IDLE act_ready=true", fsm_text)
            self.assertIn("emit DONE done_valid=true", fsm_text)
            self.assertIn("emit T2 issue=[fu_body0<-b2] latch=[r_acc] select=[mx_body<-body_state]", fsm_text)

    def test_fsm_command_adds_recursive_call_child_controller(self) -> None:
        bind = """design dyn_call
stage bind
schedule kind=hierarchical
resources {
  fu fu_add0 : FU_ADD
  reg r_acc : i32
}

region proc_dyn_call kind=procedure {
  region_ref callee
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = call child=callee class=CTRL ii=symb_ii_v1 delay=symb_delay_v1 start=0 end=symb_delay_v1 timing=symbolic completion=symb_done_v1 ready=symb_ready_v1 handshake=ready_done
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=symb_delay_v1 end=symb_delay_v1
  edge data v0 -> v1
  edge data v1 -> v2
  edge seq v1 -> callee hierarchy=true
  edge seq callee -> v1 hierarchy=true
}

region callee kind=procedure parent=proc_dyn_call {
  node c0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node c1 = add x, y : i32 class=FU_ADD ii=1 delay=1 start=0 end=0 bind=fu_add0
  node c2 = ret c1 class=CTRL ii=0 delay=0 start=1 end=1
  node c3 = nop role=sink class=CTRL ii=0 delay=0 start=1 end=1
  edge data c0 -> c1
  edge data c1 -> c2
  edge data c2 -> c3
  steps [0:1]
  latency 2
  value c1 -> r_acc live=[1:1]
  mux mx_call : input=[r_acc, r_next] output=r_acc sel=call_state
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "dyn_call.bind.uhir"
            fsm_path = root / "dyn_call.fsm.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            self.assertEqual(main(["fsm", str(bind_path), "--encoding", "binary", "-o", str(fsm_path)]), 0)

            fsm_text = fsm_path.read_text(encoding="utf-8")
            self.assertIn("controller C_callee encoding=binary protocol=act_done completion_order=in_order overlap=true region=callee parent_node=v1 {", fsm_text)
            self.assertIn("link C_callee via=v1 act=[activate, act_valid] ready=[ready, act_ready] done=[completion, done_valid] done_ready=[resp_ready, done_ready]", fsm_text)
            self.assertIn("transition IDLE -> T0 when=act_valid && act_ready", fsm_text)
            self.assertIn("transition T0 -> T1", fsm_text)
            self.assertIn("transition T1 -> DONE", fsm_text)
            self.assertIn("emit T0 issue=[fu_add0<-c1]", fsm_text)
            self.assertIn("emit T1 latch=[r_acc] select=[mx_call<-call_state]", fsm_text)

    def test_fsm_command_adds_recursive_branch_child_controller(self) -> None:
        bind = """design dyn_branch
stage bind
schedule kind=hierarchical
resources {
  fu fu_true0 : FU_TRUE
  fu fu_false0 : FU_FALSE
}

region proc_dyn_branch kind=procedure {
  region_ref bb_true
  region_ref bb_false
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = branch c true_child=bb_true false_child=bb_false class=CTRL ii=0 delay=symb_delay_v1 start=0 end=symb_delay_v1 timing=symbolic completion=symb_done_v1 branch_condition=c
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=symb_delay_v1 end=symb_delay_v1
  edge data v0 -> v1
  edge data v1 -> v2
  edge seq v1 -> bb_true hierarchy=true when=true
  edge seq v1 -> bb_false hierarchy=true when=false
  edge seq bb_true -> v1 hierarchy=true when=true
  edge seq bb_false -> v1 hierarchy=true when=false
}

region bb_true kind=basic_block parent=proc_dyn_branch {
  node t0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node t1 = add x, y : i32 class=FU_TRUE ii=1 delay=1 start=0 end=0 bind=fu_true0
  node t2 = nop role=sink class=CTRL ii=0 delay=0 start=1 end=1
  edge data t0 -> t1
  edge data t1 -> t2
  steps [0:1]
  latency 2
}

region bb_false kind=basic_block parent=proc_dyn_branch {
  node f0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node f1 = mul a, b : i32 class=FU_FALSE ii=1 delay=1 start=0 end=0 bind=fu_false0
  node f2 = nop role=sink class=CTRL ii=0 delay=0 start=0 end=0
  edge data f0 -> f1
  edge data f1 -> f2
  steps [0:0]
  latency 1
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "dyn_branch.bind.uhir"
            fsm_path = root / "dyn_branch.fsm.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            self.assertEqual(main(["fsm", str(bind_path), "--encoding", "binary", "-o", str(fsm_path)]), 0)

            fsm_text = fsm_path.read_text(encoding="utf-8")
            self.assertIn("controller C_v1 encoding=binary protocol=act_done completion_order=in_order overlap=true region=bb_true false_region=bb_false parent_node=v1 branch_condition=c {", fsm_text)
            self.assertIn("link C_v1 via=v1 act=[activate, act_valid] ready=[ready, act_ready] done=[completion, done_valid] done_ready=[resp_ready, done_ready]", fsm_text)
            self.assertIn("transition IDLE -> TRUE_T0 when=act_valid && act_ready && c", fsm_text)
            self.assertIn("transition IDLE -> FALSE_T0 when=act_valid && act_ready && !c", fsm_text)
            self.assertIn("emit TRUE_T0 issue=[fu_true0<-t1]", fsm_text)
            self.assertIn("emit FALSE_T0 issue=[fu_false0<-f1]", fsm_text)

    def test_bind_then_fsm_preserves_dynamic_branch_register_latches(self) -> None:
        sched = """design dyn_branch_e2e
stage sched
schedule kind=hierarchical

region proc kind=procedure {
  region_ref bb_true
  region_ref bb_false
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = branch c true_child=bb_true false_child=bb_false class=CTRL ii=0 delay=symb_delay_v1 start=0 end=symb_delay_v1 timing=symbolic completion=symb_done_v1 branch_condition=c
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=symb_delay_v1 end=symb_delay_v1
  edge data v0 -> v1
  edge data v1 -> v2
  edge seq v1 -> bb_true hierarchy=true when=true
  edge seq v1 -> bb_false hierarchy=true when=false
  edge seq bb_true -> v1 hierarchy=true when=true
  edge seq bb_false -> v1 hierarchy=true when=false
}

region bb_true kind=basic parent=proc {
  node t0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node t1 = add a, b : i32 class=EWMS ii=1 delay=1 start=1 end=1
  node t2 = add t1, k : i32 class=EWMS ii=1 delay=1 start=2 end=2
  node t3 = nop role=sink class=CTRL ii=0 delay=0 start=3 end=3
  edge data t0 -> t1
  edge data t1 -> t2
  edge data t2 -> t3
  steps [0:3]
  latency 4
}

region bb_false kind=basic parent=proc {
  node f0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node f1 = add c, d : i32 class=EWMS ii=1 delay=1 start=1 end=1
  node f2 = add f1, m : i32 class=EWMS ii=1 delay=1 start=2 end=2
  node f3 = nop role=sink class=CTRL ii=0 delay=0 start=3 end=3
  edge data f0 -> f1
  edge data f1 -> f2
  edge data f2 -> f3
  steps [0:3]
  latency 4
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "dyn_branch_e2e.sched.uhir"
            bind_path = root / "dyn_branch_e2e.bind.uhir"
            fsm_path = root / "dyn_branch_e2e.fsm.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            self.assertEqual(main(["bind", str(sched_path), "--algo", "compat", "-o", str(bind_path)]), 0)
            self.assertEqual(main(["fsm", str(bind_path), "--encoding", "binary", "-o", str(fsm_path)]), 0)

            bind_text = bind_path.read_text(encoding="utf-8")
            self.assertIn("value t1 -> r_i32_0 live=[2:2]", bind_text)
            self.assertIn("value f1 -> r_i32_0 live=[2:2]", bind_text)

            fsm_text = fsm_path.read_text(encoding="utf-8")
            self.assertIn("emit TRUE_T2 issue=[ewms0<-t2] latch=[r_i32_0]", fsm_text)
            self.assertIn("emit FALSE_T2 issue=[ewms0<-f2] latch=[r_i32_0]", fsm_text)

    def test_uglir_command_lowers_static_fsm(self) -> None:
        fsm = """design add1
stage fsm
schedule kind=control_steps
input  x : i32
output result : i32
resources {
  fu ewms0 : EWMS
  reg r_i32_0 : i32
}
controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {
  input  req_valid : i1
  input  resp_ready : i1
  output req_ready : i1
  output resp_valid : i1
  state IDLE code=1
  state T0 code=2
  state T1 code=4
  state T2 code=8
  state DONE code=16
  transition IDLE -> T0 when=req_valid && req_ready
  transition T0 -> T1
  transition T1 -> T2
  transition T2 -> DONE
  transition DONE -> IDLE when=resp_valid && resp_ready
  emit IDLE req_ready=true
  emit T0 issue=[ewms0<-v1]
  emit T1 latch=[r_i32_0]
  emit DONE resp_valid=true
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add x, 1:i32 : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2
  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  steps [0:1]
  latency 2
  value v1 -> r_i32_0 live=[1:1]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fsm_path = root / "add1.fsm.uhir"
            uglir_path = root / "add1.uglir"
            fsm_path.write_text(fsm, encoding="utf-8")

            self.assertEqual(main(["glue", str(fsm_path), "-o", str(uglir_path)]), 0)

            uglir_text = uglir_path.read_text(encoding="utf-8")
            self.assertIn("stage uglir", uglir_text)
            self.assertIn("input  clk : clock", uglir_text)
            self.assertIn("input  req_valid : i1", uglir_text)
            self.assertIn("output req_ready : i1", uglir_text)
            self.assertIn("inst ewms0 : EWMS", uglir_text)
            self.assertIn("assign req_ready = state_q == 1", uglir_text)
            self.assertIn("ewms0.go(ewms0_go_n)", uglir_text)
            self.assertIn("mux mx_r_i32_0_n : i32 sel=sel_r_i32_0_n {", uglir_text)
            self.assertIn("seq clk {", uglir_text)

    def test_uglir_command_accepts_component_library_json(self) -> None:
        fsm = """design add1
stage fsm
schedule kind=control_steps
input  x : i32
output result : i32
resources {
  fu ewms0 : ALU
  reg r_i32_0 : i32
}
controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {
  input  req_valid : i1
  input  resp_ready : i1
  output req_ready : i1
  output resp_valid : i1
  state IDLE code=1
  state T0 code=2
  state T1 code=4
  state T2 code=8
  state DONE code=16
  transition IDLE -> T0 when=req_valid && req_ready
  transition T0 -> T1
  transition T1 -> T2
  transition T2 -> DONE
  transition DONE -> IDLE when=resp_valid && resp_ready
  emit IDLE req_ready=true
  emit T0 issue=[ewms0<-v1]
  emit T1 latch=[r_i32_0]
  emit DONE resp_valid=true
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add x, 1:i32 : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2
  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  steps [0:1]
  latency 2
  value v1 -> r_i32_0 live=[1:1]
}
"""
        component_library = {
            "components": {
                "ALU": {
                    "kind": "combinational",
                    "ports": {
                        "a": {"dir": "input", "type": "i32"},
                        "b": {"dir": "input", "type": "i32"},
                        "op": {"dir": "input", "type": "u5"},
                        "y": {"dir": "output", "type": "i32"},
                    },
                    "supports": {
                        "add": {
                            "ii": 1,
                            "d": 1,
                            "opcode": 0,
                            "bind": {"a": "operand0", "b": "operand1", "y": "result"},
                        },
                    },
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fsm_path = root / "add1.fsm.uhir"
            library_path = root / "ressources.json"
            uglir_path = root / "add1.uglir"
            fsm_path.write_text(fsm, encoding="utf-8")
            library_path.write_text(json.dumps(component_library), encoding="utf-8")

            self.assertEqual(main(["glue", str(fsm_path), "--resources", str(library_path), "-o", str(uglir_path)]), 0)

            uglir_text = uglir_path.read_text(encoding="utf-8")
            self.assertIn("ewms0.a(ewms0_a_q)", uglir_text)
            self.assertIn("ewms0.b(ewms0_b_q)", uglir_text)
            self.assertIn("mux mx_ewms0_a_n : i32 sel=sel_ewms0_a_n {", uglir_text)
            self.assertIn("ewms0.op(ewms0_op_q)", uglir_text)
            self.assertIn("assign sel_ewms0_op_n = state_q == 2 ? SRC_0 : ZERO", uglir_text)
            self.assertNotIn("ewms0.go(", uglir_text)

    def test_glue_command_uses_embedded_component_library_provenance(self) -> None:
        fsm = """design add1
stage fsm
component_library "ressources.json"
schedule kind=control_steps
input  x : i32
output result : i32
resources {
  fu ewms0 : ALU
  reg r_i32_0 : i32
}
controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {
  input  req_valid : i1
  input  resp_ready : i1
  output req_ready : i1
  output resp_valid : i1
  state IDLE code=1
  state T0 code=2
  state T1 code=4
  state T2 code=8
  state DONE code=16
  transition IDLE -> T0 when=req_valid && req_ready
  transition T0 -> T1
  transition T1 -> T2
  transition T2 -> DONE
  transition DONE -> IDLE when=resp_valid && resp_ready
  emit IDLE req_ready=true
  emit T0 issue=[ewms0<-v1]
  emit T1 latch=[r_i32_0]
  emit DONE resp_valid=true
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add x, 1:i32 : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2
  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  steps [0:1]
  latency 2
  value v1 -> r_i32_0 live=[1:1]
}
"""
        component_library = {
            "components": {
                "ALU": {
                    "kind": "combinational",
                    "ports": {
                        "a": {"dir": "input", "type": "i32"},
                        "b": {"dir": "input", "type": "i32"},
                        "op": {"dir": "input", "type": "u5"},
                        "y": {"dir": "output", "type": "i32"},
                    },
                    "supports": {
                        "add": {
                            "ii": 1,
                            "d": 1,
                            "opcode": 0,
                            "bind": {"a": "operand0", "b": "operand1", "y": "result"},
                        },
                    },
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fsm_path = root / "add1.fsm.uhir"
            library_path = root / "ressources.json"
            uglir_path = root / "add1.uglir"
            fsm_path.write_text(fsm, encoding="utf-8")
            library_path.write_text(json.dumps(component_library), encoding="utf-8")

            self.assertEqual(main(["glue", str(fsm_path), "-o", str(uglir_path)]), 0)

            uglir_text = uglir_path.read_text(encoding="utf-8")
            self.assertIn('component_library "ressources.json"', uglir_text)
            self.assertIn("ewms0.a(ewms0_a_q)", uglir_text)
            self.assertIn("ewms0.b(ewms0_b_q)", uglir_text)
            self.assertIn("ewms0.op(ewms0_op_q)", uglir_text)

    def test_rtl_command_lowers_uglir_to_verilog(self) -> None:
        uglir = """design add1
stage uglir
input  clk : clock
input  rst : i1
input  req_valid : i1
input  resp_ready : i1
input  x : i32
output req_ready : i1
output resp_valid : i1
output result : i32
resources {
  reg state : u5
  net next_state : u5
  net req_fire : i1
  net resp_fire : i1
  inst ewms0 : EWMS
  net ewms0_go : i1
  net ewms0_y : i32
  reg r_i32_0 : i32
  net latch_r_i32_0 : i1
  net sel_r_i32_0 : ctrl
  mux mx_r_i32_0 : i32
}

assign req_fire = req_valid & req_ready

assign resp_fire = resp_valid & resp_ready

assign req_ready = state == 1

assign resp_valid = state == 16

assign next_state = (state == 1 && req_fire) ? 2 : state == 2 ? 4 : state == 4 ? 8 : state == 8 ? 16 : (state == 16 && resp_fire) ? 1 : 1

assign ewms0_go = state == 2

assign latch_r_i32_0 = state == 4

assign sel_r_i32_0 = (state == 4) ? ewms0_y : hold

assign result = r_i32_0

ewms0.go(ewms0_go)

ewms0.y(ewms0_y)

mux mx_r_i32_0 : i32 sel=sel_r_i32_0 {
  hold -> r_i32_0
  ewms0_y -> ewms0_y
}

seq clk {
  if rst {
    state <= 1
  } else {
    state <= next_state
    if latch_r_i32_0 {
      r_i32_0 <= mx_r_i32_0
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uglir_path = root / "add1.uglir"
            rtl_path = root / "add1.v"
            uglir_path.write_text(uglir, encoding="utf-8")

            self.assertEqual(main(["rtl", str(uglir_path), "--hdl", "verilog", "-o", str(rtl_path)]), 0)

            verilog_text = rtl_path.read_text(encoding="utf-8")
            self.assertIn("module add1 (", verilog_text)
            self.assertIn("assign req_ready = state == 1;", verilog_text)
            self.assertIn("EWMS ewms0 (", verilog_text)
            self.assertIn("always @(posedge clk) begin", verilog_text)
            self.assertIn("endmodule", verilog_text)

    def test_glue_command_accepts_wishbone_slave_wrapper(self) -> None:
        fsm = """design add1
stage fsm
schedule kind=control_steps
input  x : i32
output result : i32
resources {
  fu ewms0 : EWMS
}
controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {
  input  req_valid : i1
  input  resp_ready : i1
  output req_ready : i1
  output resp_valid : i1
  state IDLE code=1
  state DONE code=2
  transition IDLE -> DONE when=req_valid && req_ready
  transition DONE -> IDLE when=resp_valid && resp_ready
  emit IDLE req_ready=true
  emit DONE resp_valid=true
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = ret x class=CTRL ii=0 delay=0 start=0 end=0
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=1 end=1
  edge data v0 -> v1
  edge data v1 -> v2
  steps [0:0]
  latency 1
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fsm_path = root / "add1.fsm.uhir"
            uglir_path = root / "add1_wrap.uglir"
            fsm_path.write_text(fsm, encoding="utf-8")

            self.assertEqual(
                main(
                    [
                        "glue",
                        str(fsm_path),
                        "--wrap",
                        "slave",
                        "--protocol",
                        "wishbone",
                        "-o",
                        str(uglir_path),
                    ]
                ),
                0,
            )

            uglir_text = uglir_path.read_text(encoding="utf-8")
            self.assertIn("address_map wishbone {", uglir_text)
            self.assertIn("register control_status offset=32'h0000_0000 access=rw symbol=WB_REG_CONTROL_STATUS", uglir_text)
            self.assertIn("input  wb_adr_i : u32", uglir_text)
            self.assertIn("output wb_dat_o : u32", uglir_text)
            self.assertIn("WB_REG_CONTROL_STATUS =", uglir_text)
            self.assertIn("reg start_pending_q : i1", uglir_text)
            self.assertIn("assign req_valid = start_pending_q", uglir_text)
            self.assertIn("assign wb_ack_o = wb_req_n", uglir_text)

    def test_glue_command_accepts_wishbone_err_slave_wrapper(self) -> None:
        fsm = """design add1
stage fsm
schedule kind=control_steps
input  x : i32
output result : i32
resources {
  fu ewms0 : EWMS
}
controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {
  input  req_valid : i1
  input  resp_ready : i1
  output req_ready : i1
  output resp_valid : i1
  state IDLE code=1
  state DONE code=2
  transition IDLE -> DONE when=req_valid && req_ready
  transition DONE -> IDLE when=resp_valid && resp_ready
  emit IDLE req_ready=true
  emit DONE resp_valid=true
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = ret x class=CTRL ii=0 delay=0 start=0 end=0
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=1 end=1
  edge data v0 -> v1
  edge data v1 -> v2
  steps [0:0]
  latency 1
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fsm_path = root / "add1.fsm.uhir"
            uglir_path = root / "add1_wrap.uglir"
            fsm_path.write_text(fsm, encoding="utf-8")

            self.assertEqual(
                main(
                    [
                        "glue",
                        str(fsm_path),
                        "--wrap",
                        "slave",
                        "--protocol",
                        "wishbone+err",
                        "-o",
                        str(uglir_path),
                    ]
                ),
                0,
            )

            uglir_text = uglir_path.read_text(encoding="utf-8")
            self.assertIn("address_map wishbone {", uglir_text)
            self.assertIn("output wb_err_o : i1", uglir_text)
            self.assertIn("net wb_hit_n : i1", uglir_text)
            self.assertIn("assign wb_ack_o = wb_req_n & wb_hit_n", uglir_text)
            self.assertIn("assign wb_err_o = wb_req_n & !wb_hit_n", uglir_text)

    def test_glue_command_accepts_obi_slave_wrapper(self) -> None:
        fsm = """design add1
stage fsm
schedule kind=control_steps
input  x : i32
output result : i32
resources {
  fu ewms0 : EWMS
}
controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {
  input  req_valid : i1
  input  resp_ready : i1
  output req_ready : i1
  output resp_valid : i1
  state IDLE code=1
  state DONE code=2
  transition IDLE -> DONE when=req_valid && req_ready
  transition DONE -> IDLE when=resp_valid && resp_ready
  emit IDLE req_ready=true
  emit DONE resp_valid=true
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = ret x class=CTRL ii=0 delay=0 start=0 end=0
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=1 end=1
  edge data v0 -> v1
  edge data v1 -> v2
  steps [0:0]
  latency 1
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fsm_path = root / "add1.fsm.uhir"
            uglir_path = root / "add1_obi.uglir"
            fsm_path.write_text(fsm, encoding="utf-8")

            self.assertEqual(
                main(
                    [
                        "glue",
                        str(fsm_path),
                        "--wrap",
                        "slave",
                        "--protocol",
                        "obi",
                        "-o",
                        str(uglir_path),
                    ]
                ),
                0,
            )

            uglir_text = uglir_path.read_text(encoding="utf-8")
            self.assertIn("address_map obi {", uglir_text)
            self.assertIn("register control_status offset=32'h0000_0000 access=rw symbol=OBI_REG_CONTROL_STATUS", uglir_text)
            self.assertIn("input  obi_addr_i : u32", uglir_text)
            self.assertIn("output obi_rdata_o : u32", uglir_text)
            self.assertIn("OBI_REG_CONTROL_STATUS =", uglir_text)
            self.assertIn("reg obi_rsp_pending_q : i1", uglir_text)
            self.assertIn("assign obi_gnt_o = obi_req_i & !obi_rsp_pending_q", uglir_text)
            self.assertIn("assign obi_rvalid_o = obi_rsp_pending_q", uglir_text)

    def test_glue_command_accepts_obi_burst_slave_wrapper(self) -> None:
        fsm = """design add1
stage fsm
schedule kind=control_steps
input  x : i32
output result : i32
resources {
  fu ewms0 : EWMS
}
controller C0 encoding=one_hot protocol=req_resp completion_order=in_order overlap=true region=proc_add1 {
  input  req_valid : i1
  input  resp_ready : i1
  output req_ready : i1
  output resp_valid : i1
  state IDLE code=1
  state DONE code=2
  transition IDLE -> DONE when=req_valid && req_ready
  transition DONE -> IDLE when=resp_valid && resp_ready
  emit IDLE req_ready=true
  emit DONE resp_valid=true
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = ret x class=CTRL ii=0 delay=0 start=0 end=0
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=1 end=1
  edge data v0 -> v1
  edge data v1 -> v2
  steps [0:0]
  latency 1
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fsm_path = root / "add1.fsm.uhir"
            uglir_path = root / "add1_obi_burst.uglir"
            fsm_path.write_text(fsm, encoding="utf-8")

            self.assertEqual(
                main(
                    [
                        "glue",
                        str(fsm_path),
                        "--wrap",
                        "slave",
                        "--protocol",
                        "obi+burst",
                        "-o",
                        str(uglir_path),
                    ]
                ),
                0,
            )

            uglir_text = uglir_path.read_text(encoding="utf-8")
            self.assertIn("address_map obi {", uglir_text)
            self.assertIn("mem obi_rsp_fifo_q : u32[2]", uglir_text)
            self.assertIn("reg obi_rsp_count_q : u2", uglir_text)
            self.assertIn("assign obi_gnt_o = obi_req_i & !(obi_rsp_count_q == 2:u2)", uglir_text)

    def test_rtl_command_accepts_reset_style(self) -> None:
        uglir = """design add1
stage uglir
input  clk : clock
input  rst : i1
output y : i1
resources {
  reg state_q : i1
}

assign y = state_q

seq clk {
  if rst {
    state_q <= false
  } else {
    state_q <= true
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uglir_path = root / "add1.uglir"
            rtl_path = root / "add1.v"
            uglir_path.write_text(uglir, encoding="utf-8")

            self.assertEqual(
                main(["rtl", str(uglir_path), "--hdl", "verilog", "--reset", "async+active_lo", "-o", str(rtl_path)]),
                0,
            )

            verilog = rtl_path.read_text(encoding="utf-8")
            self.assertIn("always @(posedge clk or negedge rst) begin", verilog)

    def test_glue_command_accepts_none_memory_wrapper_pair(self) -> None:
        uglir = """design add1
stage uglir
input  clk : clock
input  rst : i1
input  req_valid : i1
input  resp_ready : i1
input  x : i32
output req_ready : i1
output resp_valid : i1
output result : i32
resources {
  reg state : u1
  net next_state : u1
}

assign req_ready = 1:i1

assign resp_valid = 1:i1

assign next_state = 0:u1

assign result = x

seq clk {
  if rst {
    state <= 0:u1
  } else {
    state <= next_state
  }
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            uglir_path = root / "add1.uglir"
            rtl_path = root / "add1_none.v"
            uglir_path.write_text(uglir, encoding="utf-8")

            self.assertEqual(
                main(
                    [
                        "glue",
                        str(uglir_path),
                        "--wrap",
                        "none",
                        "--protocol",
                        "memory",
                        "-o",
                        str(rtl_path),
                    ]
                ),
                0,
            )

            uglir_text = rtl_path.read_text(encoding="utf-8")
            self.assertIn("stage uglir", uglir_text)
            self.assertIn("input  req_valid : i1", uglir_text)
            self.assertIn("output resp_valid : i1", uglir_text)

    def test_view_command_can_render_bind_conflict_dot(self) -> None:
        sched = """design add_pair
stage sched
schedule kind=control_steps

region proc_add_pair kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add a, b : i32 class=EWMS ii=1 delay=1 start=0 end=0
  node v2 = add c, d : i32 class=EWMS ii=1 delay=1 start=0 end=0
  node v3 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v4 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v0 -> v2
  edge data v1 -> v3
  edge data v2 -> v3
  edge data v3 -> v4
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "add_pair.sched.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            bind_path = root / "add_pair.bind.uhir"
            self.assertEqual(main(["bind", str(sched_path), "--algo", "left_edge", "-o", str(bind_path)]), 0)

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(bind_path), "--what", "conflict", "--dot"]), 0)

            rendered = stdout.getvalue()
            self.assertIn('digraph "add_pair.bind.dump"', rendered)
            self.assertIn('subgraph "cluster_conflict_operation_ewms"', rendered)
            self.assertIn('label="EWMS operation conflict graph"', rendered)
            self.assertIn('subgraph "cluster_conflict_register_i32"', rendered)
            self.assertIn('"v1" -> "v2" [label="proc_add_pair"', rendered)
            self.assertIn('"v1" [label="v1 add ewms0"', rendered)
            self.assertIn('"reg_v1" [label="val=v1 bind=r_i32_0"', rendered)

    def test_view_command_supports_compact_bind_conflict_dot_labels(self) -> None:
        sched = """design add1
stage sched
schedule kind=control_steps

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add a, b : i32 class=EWMS ii=1 delay=1 start=0 end=0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "add1.sched.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            bind_path = root / "add1.bind.uhir"
            self.assertEqual(main(["bind", str(sched_path), "--algo", "left_edge", "-o", str(bind_path)]), 0)

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(bind_path), "--what", "conflict", "--dot", "--compact"]), 0)

            rendered = stdout.getvalue()
            self.assertIn('"v1" [label="v1 + ewms0"', rendered)

    def test_bind_command_defaults_to_left_edge_when_algo_is_omitted(self) -> None:
        sched = """design add1
stage sched
schedule kind=control_steps

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add a, b : i32 class=EWMS ii=1 delay=1 start=0 end=0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "add1.sched.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["bind", str(sched_path)]), 0)
            self.assertIn("stage bind", stdout.getvalue())

    def test_view_command_can_dump_trp_from_bind_input(self) -> None:
        bind = """design add1
stage bind
schedule kind=control_steps

resources {
  fu ewms0 : EWMS
  reg r_i32_0 : i32
}

region proc_add1 kind=procedure {
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add a, b : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3

  value v1 -> r_i32_0 live=[1:1]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "add1.bind.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(bind_path), "--what", "trp"]), 0)
            rendered = stdout.getvalue()
            self.assertIn("bind_dump trp", rendered)
            self.assertIn("region proc_add1 (time-resource plane)", rendered)
            self.assertIn("r_i32_0", rendered)

    def test_view_command_can_dump_dfgsb_unroll(self) -> None:
        bind = """design add1
stage bind
schedule kind=control_steps

resources {
  fu ewms0 : EWMS
  reg r_i32_0 : i32
}

region proc_add1 kind=procedure {
  map v1 <- t1_0
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = add a, b : i32 class=EWMS ii=1 delay=1 start=0 end=0 bind=ewms0
  node v2 = ret v1 class=CTRL ii=0 delay=0 start=1 end=1
  node v3 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3

  value t1_0 -> r_i32_0 live=[1:1]
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bind_path = root / "add1.bind.uhir"
            bind_path.write_text(bind, encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                self.assertEqual(main(["view", str(bind_path), "--what", "dfgsb_unroll"]), 0)
            rendered = stdout.getvalue()
            self.assertIn("bind_dump dfgsb_unroll", rendered)
            self.assertIn("global (dataflow graph with schedule and binding, unrolled)", rendered)
            self.assertIn("reg 1", rendered)

    def test_bind_command_reuses_resources_across_mutually_exclusive_branch_sgus(self) -> None:
        sched = """design branch_share
stage sched
schedule kind=hierarchical

region proc_branch_share kind=procedure {
  region_ref bb_true
  region_ref bb_false
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = lt a, b : i1 class=EWMS ii=1 delay=1 start=0 end=0
  node v2 = branch v1 true_child=bb_true false_child=bb_false class=CTRL ii=0 delay=1 start=1 end=1
  node v3 = ret x class=CTRL ii=0 delay=0 start=3 end=3
  node v4 = nop role=sink class=CTRL ii=0 delay=0 start=4 end=4

  edge data v0 -> v1
  edge data v1 -> v2
  edge data v2 -> v3
  edge data v3 -> v4
}

region bb_true kind=basic parent=proc_branch_share {
  node t0 = nop role=source class=CTRL ii=0 delay=0 start=1 end=1
  node t1 = add a, b : i32 class=EWMS ii=1 delay=1 start=2 end=2
  node t2 = nop role=sink class=CTRL ii=0 delay=0 start=3 end=3

  edge data t0 -> t1
  edge data t1 -> t2
}

region bb_false kind=basic parent=proc_branch_share {
  node f0 = nop role=source class=CTRL ii=0 delay=0 start=1 end=1
  node f1 = add c, d : i32 class=EWMS ii=1 delay=1 start=2 end=2
  node f2 = nop role=sink class=CTRL ii=0 delay=0 start=3 end=3

  edge data f0 -> f1
  edge data f1 -> f2
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "branch_share.sched.uhir"
            bind_path = root / "branch_share.bind.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            self.assertEqual(main(["bind", str(sched_path), "--algo", "left_edge", "-o", str(bind_path)]), 0)

            bind_text = bind_path.read_text(encoding="utf-8")
            self.assertIn("fu ewms0 : EWMS", bind_text)
            self.assertNotIn("fu ewms1 : EWMS", bind_text)
            self.assertIn("node t1 = add a, b : i32 class=EWMS ii=1 delay=1 start=2 end=2 bind=ewms0", bind_text)
            self.assertIn("node f1 = add c, d : i32 class=EWMS ii=1 delay=1 start=2 end=2 bind=ewms0", bind_text)

    def test_bind_command_flatten_rejects_non_static_loop_design(self) -> None:
        sched = """design dynamic_loop
stage sched
schedule kind=hierarchical

region proc_dynamic_loop kind=procedure {
  region_ref loop_header_1
  node v0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node v1 = loop child=loop_header_1 class=CTRL ii=0 delay=4 start=0 end=4
  node v2 = nop role=sink class=CTRL ii=0 delay=0 start=5 end=5

  edge data v0 -> v1
  edge data v1 -> v2
}

region loop_header_1 kind=loop parent=proc_dynamic_loop {
  node h0 = nop role=source class=CTRL ii=0 delay=0 start=0 end=0
  node h1 = branch c true_child=loop_body_1 false_child=loop_exit_1 class=CTRL ii=0 delay=1 start=1 end=1
  node h2 = nop role=sink class=CTRL ii=0 delay=0 start=2 end=2

  edge data h0 -> h1
  edge data h1 -> h2
}

region loop_body_1 kind=basic parent=loop_header_1 {
  node b0 = nop role=source class=CTRL ii=0 delay=0 start=1 end=1
  node b1 = add a, b : i32 class=EWMS ii=1 delay=1 start=2 end=2
  node b2 = nop role=sink class=CTRL ii=0 delay=0 start=3 end=3

  edge data b0 -> b1
  edge data b1 -> b2
}

region loop_exit_1 kind=basic parent=loop_header_1 {
  node e0 = nop role=source class=CTRL ii=0 delay=0 start=1 end=1
  node e1 = nop role=sink class=CTRL ii=0 delay=0 start=1 end=1

  edge data e0 -> e1
}
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sched_path = root / "dynamic_loop.sched.uhir"
            sched_path.write_text(sched, encoding="utf-8")

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(main(["bind", str(sched_path), "--algo", "left_edge", "--flatten"]), 1)
            self.assertIn("fully static design", stderr.getvalue())
