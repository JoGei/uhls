<img align="right" src="doc/figs/uhls_logo_white.svg" alt="µhLS logo">

# µhLS - the micro high-level synthesis tool

[![License](https://img.shields.io/badge/license-Unlicense-blue.svg)](LICENSE)
[![CI](https://github.com/JoGei/uhls/actions/workflows/ci.yml/badge.svg)](https://github.com/JoGei/uhls/actions/workflows/ci.yml)
[![Pages](https://github.com/JoGei/uhls/actions/workflows/uhls-lite-pages.yml/badge.svg)](https://jogei.github.io/uhls/)

## tldr

> µhLS is a compact, hackable HLS toolchain that lowers C through explicit IRs to software drivers, RTL, and ASIC flows.
> µhLS stays intentionally small, explicit, and easy to modify for simplicity.
> µhLS uses a typed, block-based Three-Address-Code IR, µIR, with explicit control-flow edges and no implicit fallthrough and scalar SSA form for easy middle-end analyses and optimizations. Memory accesses are explicit through load/store operations.

**Try it:** Explore µhLS in the [interactive browser labs](https://jogei.github.io/uhls/)—powered by JupyterLite and Pyodide/WebAssembly, with no local setup required.

## µhLS flow diagram

```mermaid
flowchart LR
    C["C"]
    PARSE["parse"]
    OPT["opt"]
    SEQ["seq"]
    GOPT["gopt"]
    ALLOC["alloc"]
    ALLOC --> SCHED
    SCHED["sched"]
    SCHED --> BIND
    BIND["bind"]
    BIND --> FSM
    FSM["fsm"]
    FSM --> GLUE
    GLUE["glue"]
    GLUE --> DRV
    GLUE --> RTL
    DRV["drv"]
    RTL["rtl"]
    RTL --> ASIC
    ASIC["asic"]

    C --> PARSE
    PARSE --> OPT
    OPT --> SEQ
    SEQ --> GOPT
    GOPT --> ALLOC
```

<details>
<summary>Detailed µhLS flow diagram</summary>

```mermaid
flowchart LR
    UC["C"]
    EXT_V["3rd party\ncomponents\nVerilog"]

    subgraph FRONTEND[frontend]
        direction LR
        PARSE["parse"]
        UIR["µIR"]
        OPT["opt"]
        PARSE --> UIR
        UIR --> OPT
        OPT -->|IR passes| OPT
    end

    UIR_OPT["opt µIR"]

    subgraph MIDDLEEND[middleend]
        direction RL
        FSM["fsm"]
        BIND["bind"]
        SCHED["sched"]
        ALLOC["alloc"]
        GOPT["gopt"]
        UHIR_GOPT["opt µhIR"]
        SEQ["seq"]
        UHIR_SEQ["µhIR"]
        SEQ --> UHIR_SEQ
        UHIR_SEQ --> GOPT
        GOPT --> UHIR_GOPT
        GOPT -->|graph passes| GOPT
        UHIR_GOPT --> ALLOC
        ALLOC --> SCHED
        SCHED --> BIND
        BIND --> FSM
    end

    UHIR_FSM["fsm µhIR"]

    subgraph BACKEND[backend]
        direction LR
        WRAPCFG["wrapper\n(obi, wb,\ncv-x-if, none)"]
        PROTCFG["protocol\n(slave, master)"]
        GLUE["glue"]
        UGLIR["µglIR"]
        DRV["drv"]
        CDRV["C drivers"]
        RTL["rtl"]
        VERILOG["Verilog"]
        ASIC["asic\n(Yosys+\nOpenROAD)"]
        GLUE --> UGLIR
        UGLIR --> DRV
        DRV --> CDRV
        UGLIR --> RTL
        RTL --> VERILOG
        VERILOG --> ASIC
        WRAPCFG --> GLUE
        PROTCFG --> GLUE
    end

    subgraph SUPPORT[support]
        direction TB
        LIB["lib"]
        LINT["lint"]
        RUN["run"]
        VIEW["view"]
    end

    COMPLIB["components\nlib JSON"]

    UC --> PARSE
    OPT --> UIR_OPT
    UIR_OPT --> SEQ
    FSM --> UHIR_FSM
    UHIR_FSM --> GLUE

    LINT -.-> UIR
    LINT -.-> UIR_OPT
    LINT -.-> UHIR_SEQ
    LINT -.-> UHIR_GOPT
    LINT -.-> UHIR_FSM
    LINT -.-> UGLIR
    EXT_V --> LIB
    LIB --> COMPLIB
    COMPLIB -.->|"available ressources (FU, MEM)"| ALLOC
    COMPLIB -.->|"rtl sources (.v)"| RTL
    COMPLIB -.->|"macro sources (.lef, ...)"| ASIC
    RUN -.->|interpreter| UIR
    RUN -.->|interpreter/co-verilator| UGLIR
    VIEW -.->|dfg,cfg,cdfg| UIR_OPT
    VIEW -.->|sequencing graph| UHIR_GOPT
    VIEW -.->|conflict, compatibiltiy, time-ressource plane, DFG with schedule and binding| UHIR_FSM
    VIEW -.->|block diagram| UGLIR
```

</details>

## prerequisites

µhLS currently runs directly from this repository through the local `./uhls` launcher.

Required:

- `python3`
- `python3 -m pip install -r requirements.txt`

Helpful for common workflows:

- `dot` from Graphviz for `uhls view --dot` and the `make views` targets
- `verilator` for `uhls run --backend=verilator`
- SPIN 6.5.2+ in the 6.x series and a GCC/Clang-compatible C compiler for `uhls verify`
- `yosys` plus an OpenROAD Flow setup for the ASIC-oriented `make asic` flow

## usage

The [modular synthesis quickstart](doc/uhls_modular_quickstart.adoc) covers the
v0.1.0 scope, C-to-RTL execution, callable packages, and checked stream designs.
See the specifications for [scope and limitations](doc/uhls_modular_synth_spec.adoc)
and the [stream proof boundary](doc/uhls_stream_io_spec.adoc).

The fastest way to explore the tool is to run the repository-local CLI:

```bash
./uhls --help
```

A minimal C-to-RTL flow preserves callable function units. The
[modular_calls regression case](test/regression/modular_calls/README.adoc)
has two different callers sharing one `helper` instance. Run this from the repository root:

```bash
export UHLS_ROOT="$PWD"
mkdir -p modular_calls_build
./uhls parse test/regression/modular_calls/modular_calls.c -o modular_calls_build/input.uir
./uhls run modular_calls_build/input.uir --function modular_calls --arg x_0=3
./uhls seq modular_calls_build/input.uir --top modular_calls -o modular_calls_build/seq.uhir
./uhls alloc modular_calls_build/seq.uhir -exg src/uhls/backend/hls/impl/generic/gen.uhlslib.json -o modular_calls_build/alloc.uhir
./uhls sched modular_calls_build/alloc.uhir --algo asap -o modular_calls_build/sched.uhir
./uhls bind modular_calls_build/sched.uhir -o modular_calls_build/bind.uhir
./uhls fsm modular_calls_build/bind.uhir -o modular_calls_build/fsm.uhir
./uhls glue modular_calls_build/fsm.uhir -o modular_calls_build/design.uglir
./uhls rtl modular_calls_build/design.uglir --hdl verilog -o modular_calls_build/design.v
```

The interpreter returns `26` for `x=3`; the frontend names that parameter `x_0`
in µIR. The RTL contains four callable function
definitions and a composition module; each function accepts one invocation at
a time through `req_valid/req_ready` and `resp_valid/resp_ready`. The generic
component library supplies the arithmetic HDL dependencies.

The modular profile supports scalar procedures with nested and
sequential branches and loops, scalar merges, and acyclic direct calls. Each branch runs
only its selected arm, including calls to shared helpers. See the runnable
[modular branches regression case](test/regression/modular_branches/README.adoc).
The [modular loops regression case](test/regression/modular_loops/README.adoc)
adds retained loops with atomic carried-value updates and one active iteration at a time.
Canonical control is required: loops exit through their header condition and
functions have one final return. Early returns and other noncanonical control
are rejected. The [modular memory regression case](test/regression/modular_memory/README.adoc)
adds addressed loads/stores, aliased array arguments, and shared helpers with
separate memory request/response handshakes, including same-cycle completion.
The [modular library regression case](test/regression/modular_library/README.adoc)
exports a loop-and-memory helper, compiles callers without its body, and links independently
exported callers to one shared helper. Run its build and software/RTL checks with
`./test/regression/modular_library/run.sh`. The
[local arrays regression](test/regression/local_arrays/README.adoc) adds fixed
one-dimensional instance-owned storage, explicit initialization, runtime indexing,
and borrowing by ordinary source-built or imported helpers. The
[multidimensional arrays regression](test/regression/multidim_arrays/README.adoc)
covers fixed source shapes such as `uint16_t A[2][3]`, full-rank indexing, and
positional initializers. Dimensions may use compile-time expressions; local
initializers may infer the outermost extent, and `sizeof` produces a compile-time
byte count. Runtime variable-length arrays remain unsupported.
These lower row-major into the same flat µIR and memory
ABI; source calls require matching shapes and host arrays remain flat.
Exporting functions that own local arrays and pipelined invocation remain
unsupported. Scheduling diagnoses unsupported constructs. Inlining and unrolling
are explicit source transformations, and `bind --flatten` is reserved for old
static artifacts. See the [modular synthesis specification](doc/uhls_modular_synth_spec.adoc)
for the broader requirements and acceptance goals.

The [stream ordering regression](test/regression/stream_ordering/README.adoc)
synthesizes straight-line C stages with typed blocking stream ports, connects
them through registered FIFOs, and extracts their controller behavior for SPIN.
It detects an ordering deadlock and verifies repairs by FIFO depth or source
access order. Its runner saves the generated models, reports, and passing RTL;
the tests also compare model and RTL transfers. See the
[stream I/O specification](doc/uhls_stream_io_spec.adoc) for the current limits.
The [local stream regression](test/regression/local_streams/README.adoc) uses
µIR local FIFO declarations and explicit `fork`/`join` to overlap a memory
producer with a stream consumer. The µIR interpreter provides a functional
reference. Its SPIN profile extracts the composed µglIR communication control,
including FIFO lifetime and call/memory routers. Safety covers arbitrary stalls;
completion assumes explicitly fair external stream and memory service for one
reset-free activation. Payload correctness and reset/restart use separate RTL
checks.

The [bounded stream-loop regression](test/regression/stream_loops/README.adoc)
adds a retained canonical consumer loop behind a local FIFO: one blocking pop
and scalar accumulation per iteration, with a literal trip count. It covers
zero/one/four tokens, underfeeding, and joining before production. RTL checks
exercise stalls and reset; generated SPIN models retain loop control and derive
transfer counts from iterations. General stream loops remain outside this
bounded profile. The [memory/stream-loop regression](test/regression/stream_memory_loops/README.adoc)
adds a retained parent loop loading memory into that FIFO while the child runs.
It checks immediate and delayed memory responses, preservation of loaded values
under FIFO backpressure, and a fork/join lifetime spanning the producer loop.

The [stream library regression](test/regression/stream_library/README.adoc)
exports that bounded consumer as a relocatable `.uhlslib` package and builds the
parent without the child's source. RTL uses the packaged module directly; SPIN
includes its validated generated control model. Source-built and imported
compositions are compared under stalls, reset, and deliberate deadlocks.

The [two-input stream regression](test/regression/stream_join/README.adoc)
adds a bounded read/read/compute/write stage with two readers and one writer.
It covers source-built and separately packaged children, including access-order
and output-backpressure deadlocks and their FIFO-depth or ordering repairs.
The generated SPIN model keeps the joint order across all three endpoints;
arithmetic payload values remain covered by interpreter and RTL checks.

Optional outer bus adapters use the existing commands:

```bash
./uhls glue modular_calls_build/fsm.uhir --wrap=slave --protocol=obi -o modular_calls_build/obi.uglir
./uhls rtl modular_calls_build/obi.uglir --hdl verilog -o modular_calls_build/obi.v
./uhls drv modular_calls_build/obi.uglir --lang=c -o modular_calls_build/obi.h
```

Calls between function units use their handshake directly; the bus adapter
surrounds the composition. Source and graph inspection remain available through
`uhls view`:

```bash
./uhls view modular_calls_build/input.uir --what cdfg --dot -o modular_calls_build/source.dot
dot -Tsvg modular_calls_build/source.dot > modular_calls_build/source.svg
```

For supported local FIFO/fork hierarchies, `uhls verify saved.fsm.uhir
--resources library.json -o proof_build` checks safety and conditional completion
with SPIN. Add `--rtl checked.v` to generate RTL only after both checks pass.
Checked output accepts `--reset=sync+active_hi` (default) or `sync+active_lo`.
Each attempt retains fresh evidence and assumptions; the proof covers one
reset-free invocation's communication control. See the
[local stream regression guide](test/regression/local_streams/README.adoc) for
a runnable example and the supported scope.

## release verification

With SPIN, Verilator, Yosys, GNU Make and C/C++ tools available, run:

```bash
python3 scripts/release_check.py
```

The v0.1.0 gate discovers all Python tests, rejects skipped checks, and executes
the modular CLI workflows with ASAP and ALAP. It retains a coverage inventory,
tool versions, results and logs under `release_check_build/`. Physical ASIC and
the existing example matrix run in separate CI jobs. See the
[regression guide](test/regression/README.adoc) for coverage and tool selection.

<details>
<summary>Example builds and ASIC flow</summary>

The example Makefile uses the modular synthesis flow by default. It preserves
retained control through the graph stage and binds without flattening. Source
inlining and unrolling remain explicit `OPT_PASSES` and `OPT2_PASSES` choices.
`GOPT_PASSES` and `BIND_FLATTEN=1` are explicit controls for compatible legacy
artifacts; applying legacy predication or flattening to modular IR is unsupported.

Build and run the reference and RTL testbenches with generic storage:

```bash
export UHLS_ROOT="$PWD"
make -C examples STEM=dot4_relu VENDOR_RES= ALLOC_MEM=ffonly
```

Artifacts are written under `build/` in the directory from which Make was
invoked; `BUILD_DIR` selects another directory. `STEM=dot4_i8_i32_relu_packed`
selects the packed-input example. The build retains the IR stages, generated
RTL, and selected OBI or Wishbone adapter for inspection.

For the IHP130 ASIC flow, provide the vendor PDK, Yosys, and OpenROAD Flow
installation and use the default vendor resource library:

```bash
export IHP130_PDK_ROOT=/path/to/IHP-Open-PDK
export ORFS_ROOT=/path/to/OpenROAD-flow-scripts
export YOSYS_EXE=/path/to/yosys
make -C examples STEM=dot4_relu asic
```

The [regression guide](test/regression/README.adoc) distinguishes compiler/RTL
checks from the separate physical ASIC CI job and its external tool requirements.

</details>

## quick start with Docker:

> Alternatively to installing OpenROAD manually, you can use this docker image (used by CI) which provides uhLS dependencies: [tumeda/eda-osic-tools](https://github.com/tum-ei-eda/eda-osic-tools/)

```bash
cd path/to/local/uhls/repo
docker pull tumeda/eda-osic-tools:latest-default-ubuntu-latest
docker run --rm -it --network host \
  -v "$(pwd)":/uhls-work \
  -w /uhls-work \
  tumeda/eda-osic-tools:latest-default-ubuntu-latest \
  bash
. /eda-osic-tools/env.sh
pip install -r requirements.txt
make -C examples STEM=dot4_relu asic
```

## quick start with Dev Containers / Codespaces:

> This repository also ships a devcontainer configuration in `.devcontainer/` based on [tumeda/eda-osic-tools](https://github.com/tum-ei-eda/eda-osic-tools/). It is intended to work in both local VS Code Dev Containers and GitHub Codespaces.

### local VS Code

1. Install the `Dev Containers` extension in VS Code.
2. Open the repository root in VS Code.
3. Run (`Ctrl+Shift+P >`) `Dev Containers: Reopen in Container`.
4. Wait for the container build and the post-create setup to finish.

### GitHub Codespaces

1. Open the repository on GitHub.
2. Create a new Codespace from the branch you want to work on.
3. Wait for the Codespace setup to finish.

After startup, the container should already have the EDA tool environment loaded plus Python/Jupyter support for the cookbook notebooks. A quick smoke test is:

```bash
python3 -c "import uhls; print('ok')"
which yosys
which openroad
python3 -m unittest discover -s test -v
```

To try the notebook workflow, open `doc/notebooks/frontend_lab.ipynb` and run the setup cell.
