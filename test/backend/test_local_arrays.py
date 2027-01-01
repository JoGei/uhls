"""Local storage, hierarchy borrowing, and registered memory RTL acceptance."""

from __future__ import annotations

from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from uhls.backend.hls import lower_alloc_to_sched, lower_bind_to_fsm, lower_fsm_to_uglir, lower_sched_to_bind, wrap_uglir_design
from uhls.backend.hls.lib.callable import export_callable_library
from uhls.backend.hls.rtl import lower_uglir_to_rtl
from uhls.backend.hls.rtl.verilator import VerilatorWrappedRunner, _collect_verilog_support_assets
from uhls.backend.hls.sched.builtin.alap import ALAPScheduler
from uhls.backend.hls.uglir import format_uglir, parse_uglir
from uhls.backend.hls.uglir.local_memory import build_local_memory
from uhls.backend.hls.uhir import format_uhir, lower_module_to_seq, lower_seq_to_alloc, parse_uhir
from uhls.frontend import lower_source_to_uir
from test.backend.test_callable_linking import _export, _load_package, _only
from test.backend.test_modular_rtl import _GENERIC, _library_and_graph
from test.regression.test_local_arrays import FIXTURE, VECTORS, reference

_YOSYS = os.environ.get("YOSYS_EXE") or "yosys"


def _compile(testcase, module, library, top="local_arrays", bindings=None, algorithm="asap", encoding="binary"):
    _, graph = _library_and_graph()

    def saved(design):
        text = format_uhir(design)
        result = parse_uhir(text)
        testcase.assertEqual(format_uhir(result), text)
        return result

    design = saved(lower_module_to_seq(module, top=top, component_library=library, call_bindings=bindings))
    design = saved(lower_seq_to_alloc(design, executability_graph=graph))
    scheduler = None if algorithm == "asap" else ALAPScheduler(sgu_latency_max={"mode": "asap", "slack": 2})
    design = saved(lower_alloc_to_sched(design, scheduler=scheduler))
    return saved(lower_bind_to_fsm(saved(lower_sched_to_bind(design)), encoding=encoding))


def _simulate(testcase, design, library, harness, reset="sync+active_hi"):
    assets = _collect_verilog_support_assets(design, library, _GENERIC.parent)
    with tempfile.TemporaryDirectory(prefix="uhls-local-arrays-") as temporary:
        root = Path(temporary)
        rtl, cpp = root / "design.v", root / "testbench.cpp"
        rtl.write_text(lower_uglir_to_rtl(design, "verilog", reset=reset))
        cpp.write_text(harness)
        command = ["verilator", "--cc", "--exe", "--build", "--top-module", design.name,
                   "--Mdir", str(root / "obj_dir"), "-Wno-WIDTHEXPAND", "-Wno-WIDTHTRUNC",
                   "-CFLAGS", "-std=c++17", str(rtl), *map(str, assets.sources), str(cpp),
                   *[f"-I{path}" for path in assets.include_dirs], *[f"-D{value}" for value in assets.defines]]
        compiled = subprocess.run(command, capture_output=True, text=True, timeout=120)
        testcase.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
        result = subprocess.run([str(root / "obj_dir" / f"V{design.name}")], capture_output=True, text=True, timeout=30)
        testcase.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        testcase.assertIn("local array checks passed", result.stdout)


_HIERARCHY_BENCH = r'''
#include "Vlocal_arrays.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
int main() {
    Vlocal_arrays d;
    auto check=[](bool ok){if(!ok) throw std::runtime_error("local hierarchy mismatch");};
    auto tick=[&](){d.clk=0;d.eval();d.clk=1;d.eval();d.clk=0;d.eval();};
    auto reset=[&](){d.rst=_ASSERT_;d.req_valid=0;d.resp_ready=0;tick();tick();
                    check(!d.req_ready && !d.resp_valid);d.rst=_RELEASE_;tick();};
    auto start=[&](uint32_t seed,uint32_t index){
        d.seed_0=seed;d.index_0=index;d.req_valid=1;d.eval();check(d.req_ready);tick();d.req_valid=0;
        // Arguments are captured; changing them cannot affect a pending call.
        d.seed_0=0xdeadbeef;d.index_0=99;
    };
    auto finish=[&](uint32_t expected){
        bool done=false;
        for(int n=0;n<20000;n++){d.eval();if(d.resp_valid){done=true;break;}tick();}
        check(done && d.result==expected);
        for(int n=0;n<13;n++){check(d.resp_valid && d.result==expected && !d.req_ready);tick();}
        d.resp_ready=1;tick();d.resp_ready=0;check(!d.resp_valid);
    };
    d.clk=0;d.seed_0=0;d.index_0=0;reset();
    const uint32_t cases[][3]={_CASES_};
    for(int repeat=0;repeat<3;repeat++) for(auto &c:cases){start(c[0],c[1]);finish(c[2]);}
    // Abort at different stages, including local writes and helper execution.
    for(int delay: {1,7,23,61,113}) {
        start(71,2);for(int n=0;n<delay;n++)tick();reset();
        for(int n=0;n<8;n++){check(!d.resp_valid);tick();}
        start(cases[1][0],cases[1][1]);finish(cases[1][2]);
    }
    start(cases[0][0],cases[0][1]);
    for(int n=0;n<20000 && !d.resp_valid;n++)tick();check(d.resp_valid);
    reset();start(cases[2][0],cases[2][1]);finish(cases[2][2]);
    std::cout << "local array checks passed\n";
}
'''


class LocalArraysHardwareTests(unittest.TestCase):
    def test_internal_objects_roundtrip_and_export_diagnostic(self):
        library, _ = _library_and_graph()
        fsm = _compile(self, lower_source_to_uir(FIXTURE.read_text()), library)
        design = parse_uglir(format_uglir(lower_fsm_to_uglir(fsm, component_library=library)))
        self.assertEqual(parse_uglir(format_uglir(design)), design)
        self.assertFalse(any(port.name.startswith("mem_") for port in (*design.inputs, *design.outputs)))
        memories = [module for module in design.modules if any(r.kind == "mem" for r in module.resources)]
        self.assertEqual(len(memories), 4)
        self.assertEqual(sum(m.name == "uhls_fn_local_touch" for m in design.modules), 1)
        for memory in memories:
            self.assertFalse(any(update.target.startswith("words")
                                 for block in memory.seq_blocks for update in block.reset_updates))
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "owner.uhlslib"
            with self.assertRaisesRegex(ValueError, "owned local arrays.*unsupported"):
                export_callable_library(fsm, target, library, _GENERIC.parent)
            self.assertFalse(target.exists())

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_shared_source_and_imported_helpers_repeated_calls_and_reset(self):
        original = lower_source_to_uir(FIXTURE.read_text())
        generic, _ = _library_and_graph()
        cases = ",".join("{%du,%du,%du}" % (seed,index,reference(seed,index)) for seed,index in VECTORS)
        with tempfile.TemporaryDirectory() as temporary:
            package = _export(self, Path(temporary), original, "local_touch", generic)
            imported_library = _load_package(package)
            for imported, algorithm, encoding, polarity in (
                (False, "asap", "binary", "hi"),
                (True, "alap", "one_hot", "lo"),
            ):
                with self.subTest(imported=imported, algorithm=algorithm, encoding=encoding, reset=polarity):
                    module = _only(original, "local_arrays", "local_left", "local_right") if imported else original
                    library = imported_library if imported else generic
                    bindings = {"local_touch": "callable_local_touch"} if imported else None
                    fsm = _compile(self, module, library, bindings=bindings, algorithm=algorithm, encoding=encoding)
                    design = lower_fsm_to_uglir(fsm, component_library=library, buffer_calls=imported)
                    design = parse_uglir(format_uglir(design))
                    harness = _HIERARCHY_BENCH.replace("_CASES_", cases).replace("_ASSERT_", "1" if polarity == "hi" else "0").replace("_RELEASE_", "0" if polarity == "hi" else "1")
                    _simulate(self, design, library, harness, reset=f"sync+active_{polarity}")

    @unittest.skipUnless(shutil.which(_YOSYS), "yosys is not available")
    def test_registered_storage_survives_synthesis_without_word_reset(self):
        design = build_local_memory("local_ram", "u32", 4)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "design.v").write_text(lower_uglir_to_rtl(design, "verilog"))
            result = subprocess.run([_YOSYS, "-Q", "-T", "-p",
                "read_verilog design.v; hierarchy -check -top local_ram; proc; opt; memory_dff; memory_collect; check -assert; write_json design.json"],
                cwd=root, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            cells = json.loads((root / "design.json").read_text())["modules"]["local_ram"]["cells"]
            memories = [cell for cell in cells.values() if cell["type"] == "$mem_v2"]
            self.assertEqual(len(memories), 1)
            self.assertEqual(int(memories[0]["parameters"]["SIZE"], 2), 4)
            self.assertEqual(set(memories[0]["parameters"]["INIT"]), {"x"})

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_memory_response_stalls_byte_enables_and_reset_abort(self):
        design = parse_uglir(format_uglir(build_local_memory("local_ram", "u32", 4)))
        harness = r'''
#include "Vlocal_ram.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
int main() {
    Vlocal_ram d; std::array<uint32_t,4> memory{};
    auto check=[](bool ok){if(!ok)throw std::runtime_error("local RAM protocol mismatch");};
    auto tick=[&](){d.clk=0;d.eval();d.clk=1;d.eval();d.clk=0;d.eval();};
    d.rst=1;d.req_valid=0;d.resp_ready=0;d.addr=0;d.write=0;d.wdata=0;d.be=15;tick();d.rst=0;tick();
    auto access=[&](unsigned address,bool write,uint32_t data,unsigned mask,int stall){
        d.addr=address;d.write=write;d.wdata=data;d.be=mask;d.req_valid=1;d.eval();
        check(d.req_ready && !d.resp_valid);tick();d.req_valid=0;
        check(d.resp_valid && !d.req_ready);
        if(write){uint32_t bits=0;for(int b=0;b<4;b++)if(mask&(1u<<b))bits|=255u<<(8*b);
                  memory[address]=(memory[address]&~bits)|(data&bits);}
        else check(d.rdata==memory[address]);
        uint32_t held=d.rdata;
        // A later request cannot be accepted while the response is held.
        d.req_valid=1;d.addr=3-address;d.wdata=~data;
        for(int n=0;n<stall;n++){check(d.resp_valid && !d.req_ready && d.rdata==held);tick();}
        d.resp_ready=1;d.eval();check(!d.req_ready);tick();d.req_valid=0;d.resp_ready=0;
        check(!d.resp_valid && d.req_ready);
    };
    for(unsigned a=0;a<4;a++)access(a,true,0x12345678u+a,15,2);
    uint32_t random=0x10ca1;
    for(int n=0;n<200;n++){
        random=random*1664525u+1013904223u;
        unsigned a=(random>>28)&3,mask=(random>>20)&15;
        access(a,true,random,mask,n%11);access(a,false,0,15,n%7);
    }
    // Write commits at acceptance; reset aborts only its unconsumed response.
    d.addr=1;d.write=1;d.wdata=99;d.be=15;d.req_valid=1;tick();d.req_valid=0;check(d.resp_valid);
    memory[1]=99;d.rst=1;d.eval();check(!d.resp_valid && !d.req_ready);tick();d.rst=0;tick();
    check(!d.resp_valid);access(1,false,0,15,9);
    // A request presented during reset must never commit or reappear later.
    d.rst=1;d.req_valid=1;d.write=1;d.wdata=999;tick();d.req_valid=0;d.rst=0;tick();
    access(1,false,0,15,1);
    std::cout<<"local array checks passed\n";
}
'''
        _simulate(self, design, {}, harness)

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_external_and_local_objects_share_one_helper(self):
        source = """
        uint32_t change(uint32_t P[4], uint32_t index, uint32_t amount) {
            P[index] = P[index] + amount;
            return P[index];
        }
        uint32_t mixed_arrays(uint32_t ext[4], uint32_t index, uint32_t x) {
            uint32_t scratch[4] = {x, 2, 3, 4};
            uint32_t first = change(ext, index, 5);
            uint32_t second = change(scratch, index, first);
            uint32_t third = change(ext, index, second);
            return scratch[index] + third;
        }"""
        library, _ = _library_and_graph()
        fsm = _compile(self, lower_source_to_uir(source), library, top="mixed_arrays")
        design = lower_fsm_to_uglir(fsm, component_library=library)
        self.assertEqual([r.target for r in design.resources if r.kind == "port" and r.value.startswith("handshaked_memory")], ["ext"])
        for protocol in ("obi", "wishbone"):
            wrapped = wrap_uglir_design(design, "slave", protocol, component_library=library)
            self.assertEqual([entry.name for entry in wrapped.address_maps[0].entries if entry.kind == "memory"], ["ext"])
            runner = VerilatorWrappedRunner(wrapped, component_library=library, library_root=_GENERIC.parent)
            try:
                for index in range(4):
                    before = [11, 17, 23, 31]
                    first = before[index] + 5
                    second = [41, 2, 3, 4][index] + first
                    after = before.copy()
                    after[index] = first + second
                    result = runner.invoke({"index_0": index, "x_0": 41}, {"ext": before})
                    self.assertEqual(result.return_value, second + after[index])
                    self.assertEqual(result.updated_arrays["ext"], after)
            finally:
                runner.close()

    @unittest.skipUnless(shutil.which("verilator"), "verilator is not available")
    def test_small_widths_and_initializers_repeat_in_branches_and_loops(self):
        source = """uint32_t initialize_loop(uint32_t seed, uint32_t n, uint32_t choose) {
            uint16_t single[1] = {seed};
            uint32_t total = 0;
            uint32_t i;
            for (i = 0; i < n; i = i + 1) {
                uint8_t scratch[3] = {seed + i};
                total = total + scratch[0] + scratch[1] + scratch[2];
                scratch[1] = 99;
                if (choose) {
                    uint16_t conditional[2] = {seed};
                    total = total + conditional[0] + conditional[1];
                    conditional[1] = 17;
                }
            }
            return total + single[0];
        }"""
        library, _ = _library_and_graph()
        fsm = _compile(self, lower_source_to_uir(source), library, top="initialize_loop", algorithm="alap", encoding="one_hot")
        design = lower_fsm_to_uglir(fsm, component_library=library)
        wrapped = wrap_uglir_design(design, "slave", "obi", component_library=library)
        runner = VerilatorWrappedRunner(wrapped, component_library=library, library_root=_GENERIC.parent)
        try:
            for seed in (0, 255, 65535):
                for n in (0, 1, 4):
                    for choose in (0, 1):
                        expected = (seed & 65535) + sum((seed+i) & 255 for i in range(n)) + n*choose*(seed & 65535)
                        result = runner.invoke({"seed_0": seed, "n_0": n, "choose_0": choose}, {})
                        self.assertEqual(result.return_value, expected)
        finally:
            runner.close()


if __name__ == "__main__":
    unittest.main()
