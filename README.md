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
- `yosys` plus an OpenROAD Flow setup for the ASIC-oriented `make asic` flow

## usage

The fastest way to explore the tool is to run the repository-local CLI:

```bash
./uhls --help
```

A minimal C-to-RTL flow now preserves callable function units. The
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

The current executable increment supports scalar procedures with nested and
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
`./test/regression/modular_library/run.sh`. Local arrays and pipelined invocation
remain subsequent increments. Scheduling diagnoses unsupported constructs. Inlining and unrolling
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

<details>
<summary>Historical flat dot4 pipeline and ASIC flow</summary>

The commands below document the former flattened memory/loop workflow. They
are retained as historical guidance for compatible saved artifacts and earlier
revisions; they are **not a working source-to-RTL quick start on this branch**.
Fresh `seq` output selects the modular profile and its handshaked memory
contract. The existing example Makefile still describes
this historical pipeline. The frontend and µIR interpreter remain usable for
these source examples.

**frontend**

```bash
./uhls parse examples/dot4_relu/dot4_relu.c -o dot4_relu.uir
./uhls opt dot4_relu.uir -p inline,prune,dce,cse,copy_prop,const_prop,dce -o dot4_relu.opt.uir
./uhls run dot4_relu.opt.uir
```

**midend**

```bash
./uhls seq dot4_relu.opt.uir --top dot4_relu -o dot4_relu.uhir
./uhls gopt dot4_relu.uhir -p infer_loops,translate_loop_dialect,infer_static,simplify_static_control,predicate,fold_predicates -o dot4_relu.opt.uhir
./uhls alloc dot4_relu.opt.uhir -exg src/uhls/backend/hls/impl/generic/gen.uhlslib.json --mem=autoram+1024 --vendor=src/uhls/backend/hls/impl/vendor/ihp130/ihp130.uhlslib.json -o dot4_relu.alloc.uhir
./uhls sched --algo asap dot4_relu.alloc.uhir -o dot4_relu.sched.uhir
./uhls bind dot4_relu.sched.uhir --algo left_edge --flatten -o dot4_relu.bind.uhir
./uhls fsm dot4_relu.bind.uhir --encoding=binary -o dot4_relu.fsm.uhir
```

**backend**

```bash
./uhls glue --wrap=slave --protocol=obi dot4_relu.fsm.uhir -o dot4_relu.obi_slave.uglir
./uhls rtl dot4_relu.obi_slave.uglir --hdl=verilog -o dot4_relu.obi_slave.v
./uhls drv dot4_relu.obi_slave.uglir --lang=c -o dot4_relu.obi_slave.h
# to ASIC handoff:
mkdir -p build/asic
./uhls asic dot4_relu.obi_slave.uglir --target=ihp130 --outdir build/asic
# for yosys openroad see examples/Makefile
```

The historical example Makefile ran this pipeline and emitted artifacts under
`./build/` in the directory where `make` was invoked:

```bash
make -C examples [STEM=dot4_relu]
```

To additionally render the standard graphs and wrapped backend artifact (e.g., SoC interconnect WB/OBI):

```bash
make -C examples [STEM=dot4_relu] views wrapped
```

To try full ASIC synthesis with [OpenROAD](https://github.com/the-openroad-project/openroad-flow-scripts) and [Yosys](https://github.com/yosyshq/yosys) using [IHP's 130nm BiCMOS open PDK](https://github.com/IHP-GmbH/IHP-Open-PDK):

> **Note**
> Please install [OpenROAD](https://github.com/the-openroad-project/openroad-flow-scripts) according to their user guide.

```bash
export ORFS_ROOT=/path/to/OpenROAD-flow-scripts/
export YOSYS_EXE=$ORFS_ROOT/dependencies/bin/yosys
make -C examples [STEM=dot4_relu] asic
```

To inspect artifacts directly from the CLI:

```bash
./uhls view dot4_relu.opt.uir --what cdfg --dot -o dot4_relu.cdfg.dot
dot -Tsvg dot4_relu.cdfg.dot > dot4_relu.cdfg.svg
```

To run artifacts directly from the CLI with the interpreter. `--uhir/--uglir` hooks hardware IRs into the µIR interpreter for co-simulation:

```bash
./uhls run build/dot4_relu.uir
./uhls run build/dot4_relu.uir --uhir dot4_relu.seq.uhir
./uhls run dot4_relu.opt.uir --backend=verilator --uglir dot4_relu.obi_slave.uglir
```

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
# done - run a full asic flow (takes a while... grab your/pref/beverage ☕️):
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

> **Warning**
> This project started as a baseline project to teach university-level courses on HLS algorithms and hardware compilers and heavily relied on LLM-based coding agents to "glue" together the different tools, abstraction levels, and rapidly building the µhLS framework. As such many design decisions, such as "*why python only?*" might seem off, but µhLS *tries* to keep it simple.
> More detailed specifications and reasonings can be found in `doc/*spec.adoc`.
