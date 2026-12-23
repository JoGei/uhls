#!/usr/bin/env bash
# Build separately compiled callables and check software and RTL behavior.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"
export UHLS_ROOT="$repo_root"

build_dir=modular_library_build
library=src/uhls/backend/hls/impl/generic/gen.uhlslib.json
mkdir -p "$build_dir/packages"

build_fsm() {
    local unit="$1"
    ./uhls alloc "$build_dir/$unit.seq.uhir" -exg "$library" -o "$build_dir/$unit.alloc.uhir"
    ./uhls sched "$build_dir/$unit.alloc.uhir" --algo asap -o "$build_dir/$unit.sched.uhir"
    ./uhls bind "$build_dir/$unit.sched.uhir" -o "$build_dir/$unit.bind.uhir"
    ./uhls fsm "$build_dir/$unit.bind.uhir" -o "$build_dir/$unit.fsm.uhir"
}

run_testbench() {
    local label="$1"
    shift
    local log="$build_dir/$label.log"
    ./uhls run "$build_dir/reference.uir" --function main "$@" | tee "$log"
    # The CLI prints main's return value but does not use it as its exit status.
    # RTL timing reports can follow the return value, so it need not be last.
    if ! awk '
        $0 == "modular_library: all 6 cases passed" {
            if (getline > 0 && $0 == "0") passed = 1
        }
        END { exit !passed }
    ' "$log"; then
        printf 'The %s testbench failed; see %s\n' "$label" "$log" >&2
        exit 1
    fi
}

./uhls parse test/regression/modular_library/helper.c -o "$build_dir/helper.uir"
./uhls seq "$build_dir/helper.uir" --top helper -o "$build_dir/helper.seq.uhir"
build_fsm helper
./uhls lib "$build_dir/helper.fsm.uhir" --export-callable -o "$build_dir/packages/helper.uhlslib"

for unit in left right; do
    ./uhls seq "test/regression/modular_library/$unit.uir" --top "$unit" \
        --resources "$build_dir/packages/helper.uhlslib" --bind-call helper=callable_helper \
        -o "$build_dir/$unit.seq.uhir"
    build_fsm "$unit"
    ./uhls lib "$build_dir/$unit.fsm.uhir" --export-callable -o "$build_dir/packages/$unit.uhlslib"
done

./uhls lib "$build_dir/packages/left.uhlslib" --merge "$build_dir/packages/right.uhlslib" \
    -o "$build_dir/packages/library.uhlslib"
./uhls seq test/regression/modular_library/top.uir --top modular_library \
    --resources "$build_dir/packages/library.uhlslib" \
    --bind-call left=callable_left --bind-call right=callable_right -o "$build_dir/top.seq.uhir"
build_fsm top
./uhls glue "$build_dir/top.fsm.uhir" --link-report "$build_dir/link.json" -o "$build_dir/design.uglir"
./uhls rtl "$build_dir/design.uglir" --hdl verilog -o "$build_dir/design.v"

./uhls parse test/regression/modular_library/reference.c -o "$build_dir/reference.uir"
run_testbench interpreter
./uhls glue "$build_dir/top.fsm.uhir" --wrap=slave --protocol=obi -o "$build_dir/obi.uglir"
run_testbench rtl --backend=verilator --uglir "$build_dir/obi.uglir"

printf 'Software and RTL checks passed. Outputs: %s/design.v and %s/link.json\n' "$build_dir" "$build_dir"
