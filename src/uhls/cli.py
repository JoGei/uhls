"""Command-line interface for the µhLS toolkit."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass, replace
from inspect import Parameter as InspectParameter
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import click

from uhls.backend.hls import (
    AnalyticalAreaReport,
    AreaEstimateReport,
    BIND_DUMP_KINDS,
    CallableSGUScheduler,
    DRV_LANGS,
    FSM_ENCODINGS,
    GLUE_PROTOCOLS,
    GLUE_WRAPS,
    MEM_POLICIES,
    collect_flow_macros,
    estimate_analytical_area,
    estimate_area_from_orfs_bundle,
    emit_floorplan_hints_tcl,
    emit_macro_placement_tcl,
    emit_orfs_config,
    emit_orfs_run_script,
    emit_pdn_tcl,
    emit_sdc,
    RTL_HDLS,
    VerilatorWrappedRunner,
    bind_dump_to_dot,
    binding_to_dot,
    builtin_binder_names,
    builtin_scheduler_names,
    create_builtin_binder,
    create_builtin_scheduler,
    emit_uglir_driver,
    fsm_to_dot,
    format_bind_dump,
    lower_bind_to_fsm,
    lower_fsm_to_uglir,
    lower_uglir_to_rtl,
    parse_memory_policy,
    protocol_spec_help,
    parse_bind_dump_spec,
    validate_uglir_for_rtl,
    wrap_uglir_design,
)
from uhls.backend.hls.lib import (
    import_verilog_component_stub_from_files,
    merged_component_library_payload,
    validate_component_library,
)
from uhls.backend.hls.uglir import (
    UGLIRParseError,
    format_uglir,
    parse_uglir_file,
    render_uglir_view,
    supported_uglir_view_values,
)
from uhls.backend.hls.uhir import (
    ExecutabilityGraph,
    GOptPassSpec,
    UHIRParseError,
    builtin_gopt_pass_names,
    builtin_gopt_specs,
    create_builtin_gopt_pass,
    dummy_executability_graph,
    executability_graph_from_uhir,
    format_uhir,
    lower_alloc_to_sched,
    lower_seq_to_alloc,
    lower_sched_to_bind,
    lower_module_to_seq,
    parse_uhir_file,
    run_gopt_passes,
    to_dot as to_uhir_dot,
)
from uhls.backend.hls.alloc import executability_graph_to_dot, format_executability_graph
from uhls.frontend import lower_source_to_uir
from uhls.interpreter import CallHookResult, ExecutionState, InterpreterError, run_uhir, run_uir
from uhls.middleend.uir import ArrayType, IRParseError, format_module, normalize_type, parse_module, verify_module
from uhls.middleend.passes.analyze import build_cfg, build_dfg, control_flow
from uhls.middleend.passes.opt import (
    CanonicalizeLoopsPass,
    CSEPass,
    ConstPropPass,
    CopyPropPass,
    DCEPass,
    InlineCallsPass,
    MovToAddZeroPass,
    PruneFunctionsPass,
    SimplifyCFGPass,
    UnrollLoopsPass,
)
from uhls.middleend.passes.util import PassContext, PassManager
from uhls.middleend.passes.util.dot import (
    to_basic_block_dfg_dot,
    to_cdfg_dot,
    to_dfg_dot,
    to_dot,
    to_module_cdfg_dot,
    to_module_dfg_dot,
)


class CLIError(RuntimeError):
    """Raised for user-facing command-line failures."""


@dataclass(frozen=True)
class _NamedPassAdapter:
    """Adapter for external pass objects that provide ``run`` but no ``name``."""

    name: str
    delegate: object

    def run(self, ir: object, context: PassContext) -> object:
        return _invoke_external_pass_run(self.delegate, ir, context)


@dataclass(frozen=True)
class OptPassSpec:
    """Metadata for one pass exposed through ``uhls opt``."""

    name: str
    factory: Callable[[], object]
    description: str
    example: str
    aliases: tuple[str, ...] = ()


_OPT_PASS_SPECS: tuple[OptPassSpec, ...] = (
    OptPassSpec(
        name="canonicalize_loops",
        factory=CanonicalizeLoopsPass,
        description="Canonicalize detected loops into a simpler normalized form, including single-latch cleanup for staged unrolled loops.",
        example="uhls opt input.uir -p canonicalize_loops -o output.uir",
        aliases=("canon_loops",),
    ),
    OptPassSpec(
        name="simplify_cfg",
        factory=SimplifyCFGPass,
        description="Clean up CFG structure by pruning unreachable blocks, collapsing trivial jumps, and normalizing block order.",
        example="uhls opt input.uir -p simplify_cfg -o output.uir",
        aliases=("simplify",),
    ),
    OptPassSpec(
        name="inline_calls",
        factory=InlineCallsPass,
        description=(
            "Inline direct module-local calls into their callers and then simplify the resulting CFG. "
            "Calls made directly from 'main' are left intact. "
            "Repeat --pass-arg with caller names to restrict which callers are rewritten. "
            "Use caller:<name> or callee:<name> to select explicitly."
        ),
        example="uhls opt input.uir -p inline_calls -o output.uir",
        aliases=("inline",),
    ),
    OptPassSpec(
        name="constprop",
        factory=ConstPropPass,
        description="Propagate constant values through the IR to simplify computations and expose dead code.",
        example="uhls opt input.uir -p constprop -o output.uir",
        aliases=("const_prop",),
    ),
    OptPassSpec(
        name="copyprop",
        factory=CopyPropPass,
        description="Replace copied temporaries with their original values when it is safe to do so.",
        example="uhls opt input.uir -p copyprop -o output.uir",
        aliases=("copy_prop",),
    ),
    OptPassSpec(
        name="cse",
        factory=CSEPass,
        description="Eliminate repeated equivalent computations by reusing previously computed values.",
        example="uhls opt input.uir -p cse -o output.uir",
    ),
    OptPassSpec(
        name="dce",
        factory=DCEPass,
        description="Remove operations whose results are unused and that have no required side effects.",
        example="uhls opt input.uir -p dce -o output.uir",
    ),
    OptPassSpec(
        name="mov_to_add_zero",
        factory=MovToAddZeroPass,
        description="Rewrite mov aliases into explicit add-with-zero operations.",
        example="uhls opt input.uir -p mov_to_add_zero -o output.uir",
        aliases=("mov_add0",),
    ),
    OptPassSpec(
        name="prune_functions",
        factory=PruneFunctionsPass,
        description="Remove functions that are unreachable from module entry roots such as 'main'.",
        example="uhls opt input.uir -p prune_functions -o output.uir",
        aliases=("prune",),
    ),
    OptPassSpec(
        name="unroll_loops",
        factory=UnrollLoopsPass,
        description=(
            "Unroll one canonical counted loop by a requested factor. "
            "Pass two --pass-arg values: the target loop header name or suffix, then the factor."
        ),
        example="uhls opt input.uir -p unroll_loops --pass-arg 1 --pass-arg 2 -o output.uir",
        aliases=("unroll",),
    ),
)

_OPT_PIPELINE_ALIASES: dict[str, tuple[str, ...]] = {
    "canonicalize": ("canonicalize_loops",),
}


def _implemented_opt_help() -> str:
    implemented = _implemented_opt_pass_names()
    return ", ".join(implemented) if implemented else "none"


def _registered_opt_help() -> str:
    return ", ".join(spec.name for spec in _OPT_PASS_SPECS) if _OPT_PASS_SPECS else "none"


def _opt_pipeline_alias_help() -> str:
    if not _OPT_PIPELINE_ALIASES:
        return "none"
    return ", ".join(
        f"{name}={','.join(passes)}"
        for name, passes in sorted(_OPT_PIPELINE_ALIASES.items())
    )


def _implemented_opt_pass_names() -> list[str]:
    return [spec.name for spec in _OPT_PASS_SPECS if _is_implemented_opt_pass(spec)]


def _callable_is_placeholder(callback: object) -> bool:
    if callback is None:
        return False
    code = getattr(callback, "__code__", None)
    if code is None:
        return False
    names = set(code.co_names)
    constants = set(item for item in code.co_consts if isinstance(item, str))
    return "NotImplementedError" in names or any("implement " in item for item in constants)


def _is_implemented_opt_pass(spec: OptPassSpec) -> bool:
    try:
        pass_like = spec.factory()
    except NotImplementedError:
        return False

    run = getattr(pass_like, "run", None)
    if run is None:
        return True

    transform = getattr(pass_like, "transform", None)
    function_transform = getattr(pass_like, "function_transform", None)
    module_transform = getattr(pass_like, "module_transform", None)
    return not any(
        _callable_is_placeholder(callback)
        for callback in (transform, function_transform, module_transform)
    )


def _opt_specs_by_name() -> dict[str, OptPassSpec]:
    return {spec.name: spec for spec in _OPT_PASS_SPECS}


def _opt_specs_by_cli_name() -> dict[str, OptPassSpec]:
    by_name: dict[str, OptPassSpec] = {}
    for spec in _OPT_PASS_SPECS:
        by_name[spec.name] = spec
        for alias in spec.aliases:
            by_name[alias] = spec
    return by_name


def _opt_pass_canonical_name(name: str) -> str | None:
    spec = _opt_specs_by_cli_name().get(name)
    return None if spec is None else spec.name


def _implemented_gopt_help() -> str:
    implemented = _implemented_gopt_pass_names()
    return ", ".join(implemented) if implemented else "none"


def _registered_gopt_help() -> str:
    specs = builtin_gopt_specs()
    return ", ".join(spec.name for spec in specs) if specs else "none"


def _implemented_gopt_pass_names() -> list[str]:
    return [spec.name for spec in builtin_gopt_specs() if _is_implemented_gopt_pass(spec)]


def _is_implemented_gopt_pass(spec: GOptPassSpec) -> bool:
    try:
        pass_like = spec.factory()
    except NotImplementedError:
        return False

    run = getattr(pass_like, "run", None)
    if run is None:
        return True
    return not _callable_is_placeholder(run)


def _gopt_specs_by_name() -> dict[str, GOptPassSpec]:
    return {spec.name: spec for spec in builtin_gopt_specs()}


def _gopt_specs_by_cli_name() -> dict[str, GOptPassSpec]:
    by_name: dict[str, GOptPassSpec] = {}
    for spec in builtin_gopt_specs():
        by_name[spec.name] = spec
        for alias in spec.aliases:
            by_name[alias] = spec
    return by_name


def _gopt_pass_canonical_name(name: str) -> str | None:
    spec = _gopt_specs_by_cli_name().get(name)
    return None if spec is None else spec.name


def _maybe_handle_opt_pass_help(argv: list[str]) -> int | None:
    if len(argv) != 3 or argv[0] != "opt" or argv[1] not in {"-h", "--help"}:
        return None

    normalized = argv[2].strip().lower().replace("-", "_")
    alias_pipeline = _OPT_PIPELINE_ALIASES.get(normalized)
    if alias_pipeline is not None:
        click.echo(f"{normalized}: pipeline alias for {','.join(alias_pipeline)}")
        click.echo("status: implemented")
        click.echo(f"example: uhls opt input.uir -p {normalized} --pass-arg TOP -o output.uir")
        return 0

    canonical = _opt_pass_canonical_name(normalized)
    if canonical is None:
        click.echo(f"error: unknown optimization pass '{argv[2]}'", err=True)
        return 1

    spec = _opt_specs_by_name()[canonical]
    implemented = _is_implemented_opt_pass(spec)
    click.echo(f"{canonical}: {spec.description}")
    click.echo(f"status: {'implemented' if implemented else 'registered but not implemented yet'}")
    click.echo(f"example: {spec.example}")

    if spec.aliases:
        click.echo(f"aliases: {', '.join(sorted(spec.aliases))}")
    return 0


def _maybe_handle_gopt_pass_help(argv: list[str]) -> int | None:
    if len(argv) != 3 or argv[0] != "gopt" or argv[1] not in {"-h", "--help"}:
        return None

    canonical = _gopt_pass_canonical_name(argv[2].strip().lower().replace("-", "_"))
    if canonical is None:
        click.echo(f"error: unknown graph optimization pass '{argv[2]}'", err=True)
        return 1

    spec = _gopt_specs_by_name()[canonical]
    implemented = _is_implemented_gopt_pass(spec)
    click.echo(f"{canonical}: {spec.description}")
    click.echo(f"status: {'implemented' if implemented else 'registered but not implemented yet'}")
    click.echo(f"example: {spec.example}")
    if spec.aliases:
        click.echo(f"aliases: {', '.join(sorted(spec.aliases))}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the µhLS CLI and return a process exit code."""
    active_argv = list(sys.argv[1:] if argv is None else argv)
    opt_help_exit = _maybe_handle_opt_pass_help(active_argv)
    if opt_help_exit is not None:
        return opt_help_exit
    gopt_help_exit = _maybe_handle_gopt_pass_help(active_argv)
    if gopt_help_exit is not None:
        return gopt_help_exit

    try:
        cli.main(args=active_argv, prog_name="uhls", standalone_mode=False)
        return 0
    except click.ClickException as exc:
        exc.show(file=sys.stderr)
        hint = _view_missing_what_hint(active_argv, exc)
        if hint is not None:
            click.echo(hint, err=True)
        return int(exc.exit_code)
    except click.Abort:
        click.echo("Aborted!", err=True)
        return 1
    except KeyError as exc:
        message = exc.args[0] if exc.args else str(exc)
        click.echo(f"error: {message}", err=True)
        return 1
    except (CLIError, IRParseError, UHIRParseError, InterpreterError, NotImplementedError, ValueError) as exc:
        click.echo(f"error: {exc}", err=True)
        return 1


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def cli() -> None:
    """µhLS command-line toolkit."""


@cli.command("parse")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def parse_cmd(source: Path, output: Path | None) -> None:
    """Lower µC source to canonical µIR."""
    module = lower_source_to_uir(source.read_text(encoding="utf-8"))
    _write_or_print_text(format_module(module), output)


@cli.command("lint")
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def lint_cmd(input_path: Path) -> None:
    """Lint µIR, µhIR, µglIR, and res.json exchange artifacts."""
    _lint_exchange_file(input_path)
    click.echo("ok")


@cli.command(
    "lib",
    context_settings={"allow_extra_args": True},
    help=(
        "Export callable RTL packages, import foreign HDL interfaces, and merge component libraries.\n"
        "\n"
        "Examples:\n"
        "\n"
        "\b\n"
        "  uhls lib resources.json --import fu.v --module ALU\n"
        "\n"
        "\b\n"
        "  uhls lib resources.json --import fu.v --module ALU --ops add,sub,lt -o updated.json\n"
        "\n"
        "\b\n"
        "  uhls lib resources.json --merge vendor.json -o merged.json\n"
        "\n"
        "\b\n"
        "  uhls lib kernel.fsm.uhir --export-callable -o kernel.uhlslib\n"
    ),
)
@click.pass_context
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--export-callable", is_flag=True, help="Export fsm-stage modular µhIR as a portable callable library and HDL assets; requires -o.")
@click.option("--resources", "resources_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Component library for callable export; otherwise use the input artifact's library provenance.")
@click.option("--reset", "reset_name", type=click.Choice(["sync+active_hi", "sync+active_lo"]),
              help="Reset convention for exported callable definitions; defaults to sync+active_hi. Requires --export-callable.")
@click.option(
    "--import",
    "import_paths",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Foreign HDL source file to inspect. Pass multiple times to include related submodule files.",
)
@click.option(
    "--merge",
    "merge_paths",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Additional component-library JSON to merge. Conflicting callable definitions are rejected; later primitive definitions win.",
)
@click.option(
    "--module",
    "module_name",
    help="Verilog module name to import from the HDL source.",
)
@click.option(
    "--ops",
    default="",
    help="Optional comma-separated list of canonical µIR ops to pre-seed in the supports table.",
)
@click.option(
    "--kind",
    "component_kind",
    type=click.Choice(["combinational", "sequential", "pipelined", "memory", "fifo", "stream"], case_sensitive=False),
    default="combinational",
    show_default=True,
    help="Component kind to assign to the imported HDL stub.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def lib_cmd(
    ctx: click.Context,
    input_path: Path,
    export_callable: bool,
    resources_path: Path | None,
    reset_name: str | None,
    import_paths: tuple[Path, ...],
    merge_paths: tuple[Path, ...],
    module_name: str,
    ops: str,
    component_kind: str,
    output: Path | None,
) -> None:
    """Export generated callables, merge libraries, or import foreign HDL stubs."""
    if export_callable:
        if output is None:
            raise CLIError("'lib --export-callable' requires -o <package.uhlslib>")
        if import_paths or merge_paths or module_name or ops or ctx.args:
            raise CLIError("'lib --export-callable' cannot be combined with HDL-stub import or library merge options")
        from uhls.backend.hls.lib.callable import export_callable_library
        design = parse_uhir_file(input_path)
        library, library_root = _resolve_component_library_for_design(
            design, explicit_path=resources_path, artifact_path=input_path,
        )
        export_callable_library(design, output, library or {}, library_root, reset=reset_name or "sync+active_hi")
        return
    if resources_path is not None:
        raise CLIError("'lib --resources' requires --export-callable")
    if reset_name is not None:
        raise CLIError("'lib --reset' requires --export-callable")
    if not import_paths and not merge_paths:
        raise CLIError("'lib' requires at least one --import <hdl.v> or --merge <library.json>")
    if import_paths and not module_name:
        raise CLIError("'lib' with --import requires --module <module_name>")
    if module_name and not import_paths:
        raise CLIError("'lib' only accepts --module when --import is used")
    target_output = output if output is not None else input_path
    if merge_paths:
        payload = merged_component_library_payload([input_path, *merge_paths], target_output)
    else:
        try:
            payload = _load_json_with_env(input_path)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise CLIError(f"failed to load component library '{input_path}': {exc}") from exc
    if not isinstance(payload, dict):
        raise CLIError(f"component library '{input_path}' must be a JSON object")
    components = payload.get("components")
    if components is None:
        components = {}
        payload["components"] = components
    if not isinstance(components, dict):
        raise CLIError(f"component library '{input_path}' must define object-valued 'components'")
    extra_imports: list[Path] = []
    for extra_arg in ctx.args:
        extra_path = Path(extra_arg)
        if not extra_path.is_file():
            raise CLIError(f"'lib' extra import path '{extra_arg}' does not exist or is not one file")
        extra_imports.append(extra_path)
    requested_ops = tuple(op.strip() for op in ops.split(",") if op.strip())
    if import_paths:
        if module_name in components:
            raise CLIError(f"component library '{input_path}' already defines component '{module_name}'")
        try:
            source_files = tuple(
                (import_path, import_path.read_text(encoding="utf-8"))
                for import_path in (*import_paths, *extra_imports)
            )
            imported = import_verilog_component_stub_from_files(
                source_files=source_files,
                module_name=module_name,
                ops=requested_ops,
                kind=component_kind,
            )
            components[module_name] = imported
        except OSError as exc:
            raise CLIError(f"failed to read HDL source '{exc.filename}': {exc}") from exc
        except ValueError as exc:
            raise CLIError(str(exc)) from exc
    try:
        payload["components"] = validate_component_library(components)
    except ValueError as exc:
        raise CLIError(str(exc)) from exc
    _write_or_print_text(json.dumps(payload, indent=2), output)


@cli.command("view")
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--what", "what_name", help="Optional view kind. Inferred when the input artifact has one obvious view.")
@click.option("--pretty", "emit_pretty", is_flag=True, help="Render a textual view.")
@click.option("--dot", "emit_dot", is_flag=True, help="Render a Graphviz DOT view.")
@click.option("--compact", is_flag=True, help="Use compact labels when the selected view supports them.")
@click.option("--function", "function_name", help="Restrict canonical-µIR views to one function.")
@click.option("--block", "block_name", help="Restrict canonical-µIR DFG views to one basic block.")
@click.option(
    "--resources",
    "-res",
    "resources_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional component-library JSON used to resolve analytical metadata or synth collateral for area views.",
)
@click.option(
    "--wrap",
    type=click.Choice(GLUE_WRAPS, case_sensitive=False),
    help="Reserved for wrapped synth-backed area flows; analytical --what=area does not accept it.",
)
@click.option(
    "--protocol",
    type=str,
    help=(
        "Reserved for wrapped synth-backed area flows. "
        f"Supported forms: {protocol_spec_help()}."
    ),
)
@click.option(
    "--target",
    "target_name",
    type=click.Choice(["ihp130"], case_sensitive=False),
    help="Implementation target used for --what=area_synth.",
)
@click.option(
    "--clock-period",
    "clock_period_ns",
    type=float,
    default=10.0,
    show_default=True,
    help="Clock period in ns used for --what=area_synth.",
)
@click.option(
    "--reset",
    "reset_name",
    default="sync+active_hi",
    show_default=True,
    help="Reset style used for --what=area_synth.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def view_cmd(
    input_path: Path,
    what_name: str | None,
    emit_pretty: bool,
    emit_dot: bool,
    compact: bool,
    function_name: str | None,
    block_name: str | None,
    resources_path: Path | None,
    wrap: str | None,
    protocol: str | None,
    target_name: str | None,
    clock_period_ns: float,
    reset_name: str,
    output: Path | None,
) -> None:
    """Render views over µIR, µhIR, µglIR, and res.json exchange artifacts."""
    backend = _resolve_view_backend(emit_pretty=emit_pretty, emit_dot=emit_dot)
    rendered = _render_view(
        input_path,
        backend=backend,
        what_name=what_name,
        compact=compact,
        function_name=function_name,
        block_name=block_name,
        resources_path=resources_path,
        wrap=wrap,
        protocol=protocol,
        target_name=target_name,
        clock_period_ns=clock_period_ns,
        reset_name=reset_name,
    )
    _write_or_print_text(rendered, output)

@cli.command("seq")
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--top", "top_name", help="Entry function to synthesize with its reachable procedures retained as callable units.")
@click.option("--resources", "resources_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Callable library used by explicit --bind-call selections.")
@click.option("--bind-call", "call_binding_specs", multiple=True, help="Select symbol=component from --resources, overriding a matching source body. Repeat for multiple symbols.")
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def seq_cmd(
    input_path: Path,
    top_name: str | None,
    resources_path: Path | None,
    call_binding_specs: tuple[str, ...],
    output: Path | None,
) -> None:
    """Lower canonical µIR to modular seq-stage µhIR.

    Functions remain shared across calls. The executable backend currently
    supports structured branches, retained loops, and handshaked memory through
    whole-array parameters. Use explicit source inline/unroll transforms
    when those hierarchy changes are desired.
    """
    module = _load_ir_file(input_path)
    if not hasattr(module, "functions"):
        raise CLIError(f"'seq' expects canonical µIR input, got {type(module).__name__}")
    bindings = {}
    for spec in call_binding_specs:
        symbol, separator, component = spec.partition("=")
        if not separator or not symbol.strip() or not component.strip():
            raise CLIError("'seq --bind-call' expects <symbol>=<component>")
        symbol, component = symbol.strip(), component.strip()
        if symbol in bindings:
            raise CLIError(f"duplicate callable binding for '{symbol}'")
        bindings[symbol] = component
    if bindings and resources_path is None:
        raise CLIError("'seq --bind-call' requires --resources <package.uhlslib>")
    library = None if resources_path is None else _load_component_library(resources_path)
    design = lower_module_to_seq(module, top=top_name, call_bindings=bindings, component_library=library)
    if resources_path is not None:
        design.component_libraries = _record_component_library_provenance([str(resources_path)], output)
    _write_or_print_text(format_uhir(design), output)


@cli.command(
    "alloc",
    help=(
        "Lower seq-stage µhIR to alloc-stage µhIR with -exg, or emit a starter graph with "
        "--gen_dummy_exg.\n"
        "\n"
        "Examples:\n"
        "\n"
        "\b\n"
        "  uhls alloc input.seq.uhir -exg graph.json\n"
        "\n"
        "\b\n"
        "  uhls alloc input.seq.uhir -exg graph.uhir\n"
        "\n"
        "\b\n"
        "  uhls alloc --gen_dummy_exg\n"
    ),
)
@click.argument("input_path", metavar="input", required=False, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-exg",
    "--executability-graph",
    "executability_graph_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Executability graph in JSON or exg-stage µhIR form, used for alloc lowering.",
)
@click.option(
    "-dummy_exg",
    "--gen_dummy_exg",
    "gen_dummy_exg",
    is_flag=True,
    help="Emit a starter executability graph and exit.",
)
@click.option(
    "--algo",
    "allocation_algorithm",
    type=click.Choice(["min_delay", "min_ii"], case_sensitive=False),
    default="min_delay",
    show_default=True,
    help="Allocation strategy used when choosing one FU candidate per opcode.",
)
@click.option(
    "--mem",
    "memory_policy_spec",
    default="ffonly",
    show_default=True,
    help=(
        "Memory implementation policy. "
        "Use ffonly or autoram[+<bits>] (threshold in total memory bits, default 1024)."
    ),
)
@click.option(
    "--vendor",
    "memory_vendor",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Vendor component library used by --mem=autoram.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def alloc_cmd(
    input_path: Path | None,
    executability_graph_path: Path | None,
    gen_dummy_exg: bool,
    allocation_algorithm: str,
    memory_policy_spec: str,
    memory_vendor: Path | None,
    output: Path | None,
) -> None:
    """Lower seq-stage µhIR to alloc-stage µhIR."""
    if gen_dummy_exg:
        graph = dummy_executability_graph()
        _write_or_print_text(_format_executability_graph_json(graph), output)
        return

    if executability_graph_path is None:
        raise CLIError("'alloc' requires -exg/--executability-graph unless -dummy_exg/--gen_dummy_exg is used")
    if input_path is None:
        raise CLIError("'alloc' expects seq-stage µhIR input; use 'uhls view' to inspect executability graphs")

    design = parse_uhir_file(input_path)
    if design.stage != "seq":
        raise CLIError(f"'alloc' expects seq-stage µhIR input, got stage '{design.stage}'")
    try:
        memory_policy = parse_memory_policy(memory_policy_spec)
    except ValueError as exc:
        raise CLIError(str(exc)) from exc
    if memory_policy.mode == "autoram" and memory_vendor is None:
        raise CLIError("'alloc' with --mem=autoram requires --vendor=<vendor_res.json>")
    vendor_components = _load_component_library(memory_vendor) if memory_vendor is not None else None
    allocated = lower_seq_to_alloc(
        design,
        executability_graph=_load_executability_graph(executability_graph_path),
        algorithm=allocation_algorithm,
        memory_policy=memory_policy,
        memory_vendor_components=vendor_components,
    )
    allocated.component_libraries = list(
        dict.fromkeys(
            [
                *_record_component_library_provenance(
                    design.component_libraries,
                    output,
                    artifact_path=input_path,
                ),
                *(
                    _record_component_library_provenance(
                        [str(executability_graph_path)],
                        output,
                    )
                    if _path_is_component_library(executability_graph_path)
                    else []
                ),
                *(
                    []
                    if memory_vendor is None
                    else _record_component_library_provenance(
                        [str(memory_vendor)],
                        output,
                    )
                ),
            ]
        )
    )
    _write_or_print_text(format_uhir(allocated), output)


@cli.command(
    "opt",
    help=(
        "Run optimization pass pipelines.\n"
        "\n"
        f"Implemented passes: {_implemented_opt_help()}.\n"
        f"Registered passes: {_registered_opt_help()}.\n"
        f"Pipeline aliases: {_opt_pipeline_alias_help()}.\n"
        "External pass syntax: /path/to/pass.py:Symbol\n"
        "\n"
        "Example: uhls opt input.uir -p simplify_cfg,inline_calls --pass-arg dot4 -o output.uir\n"
        "\n"
        "More examples:\n"
        "\n"
        "\b\n"
        "  uhls opt input.uir -p simplify_cfg,constprop -o output.uir\n"
        "\n"
        "\b\n"
        "  uhls opt input.uir -p simplify_cfg,inline_calls --pass-arg dot4 -o output.uir\n"
        "\n"
        "\b\n"
        "  uhls opt input.uir -p /path/to/pass.py:Symbol -o output.uir\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-p",
    "--passes",
    required=True,
    help=(
        "Comma-separated optimization passes. "
        "Use registered pass names or external /path/to/pass.py:Symbol values."
    ),
)
@click.option(
    "--pass-arg",
    "pass_args",
    multiple=True,
    help="Shared pass argument forwarded to every pass in the pipeline. Repeat to pass multiple values.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def opt_cmd(input_path: Path, passes: str, pass_args: tuple[str, ...], output: Path | None) -> None:
    """Run canonical µIR optimization pass pipelines."""
    module = _load_ir_file(input_path)
    pipeline = [_lookup_opt_pass(name, pass_args) for name in _expand_opt_pipeline_names(passes)]
    if not pipeline:
        raise CLIError("no optimization passes were selected")
    context = PassContext(pass_args=tuple(pass_args))
    context.data["pass_args"] = list(pass_args)
    try:
        optimized = PassManager(pipeline).run(module, context)
    except (CLIError, NotImplementedError, ValueError):
        raise
    except Exception as exc:
        raise CLIError(f"optimization pipeline failed: {exc}") from exc
    if not hasattr(optimized, "functions"):
        raise CLIError(
            f"optimization pipeline must return a module-like IR object, got {type(optimized).__name__}"
        )
    for warning in context.data.get("warnings", []):
        click.echo(f"warning: {warning}", err=True)
    _write_or_print_text(format_module(optimized), output)


@cli.command(
    "gopt",
    help=(
        "Run µhIR graph-optimization pass pipelines.\n"
        "\n"
        f"Implemented passes: {_implemented_gopt_help()}.\n"
        f"Registered passes: {_registered_gopt_help()}.\n"
        "External pass syntax: /path/to/pass.py:Symbol\n"
        "\n"
        "Example: uhls gopt input.seq.uhir -p infer_loops,translate_loop_dialect -o output.seq.uhir\n"
        "\n"
        "More examples:\n"
        "\n"
        "\b\n"
        "  uhls gopt input.seq.uhir -p infer_loops,translate_loop_dialect -o output.seq.uhir\n"
        "\n"
        "\b\n"
        "  uhls gopt input.seq.uhir -p infer_loops,translate_loop_dialect,infer_static -o output.seq.uhir\n"
        "\n"
        "\b\n"
        "  uhls gopt input.seq.uhir -p infer_loops,translate_loop_dialect,infer_static,simplify_static_control -o output.seq.uhir\n"
        "\n"
        "\b\n"
        "  uhls gopt input.seq.uhir -p /path/to/pass.py:Symbol -o output.seq.uhir\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-p",
    "--passes",
    required=True,
    help=(
        "Comma-separated µhIR graph-optimization passes. "
        "Use registered pass names or external /path/to/pass.py:Symbol values. "
        "Use 'uhls gopt -h <pass>' for pass-specific help."
    ),
)
@click.option(
    "--pass-arg",
    "pass_args",
    multiple=True,
    help="Shared pass argument forwarded to every pass in the pipeline. Repeat to pass multiple values.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def gopt_cmd(
    input_path: Path,
    passes: str,
    pass_args: tuple[str, ...],
    output: Path | None,
) -> None:
    """Run µhIR graph-optimization pass pipelines."""
    if input_path.suffix == ".dot":
        raise CLIError(
            f"'gopt' expects one µhIR input file, not Graphviz DOT: '{input_path}'. "
            "Pass the underlying .uhir artifact instead."
        )
    try:
        design = parse_uhir_file(input_path)
    except UHIRParseError as exc:
        raise CLIError(f"'gopt' expects one µhIR input file; failed to parse '{input_path}': {exc}") from exc
    pipeline = [_lookup_gopt_pass(name, pass_args) for name in passes.split(",") if name.strip()]
    if not pipeline:
        raise CLIError("no graph optimization passes were selected")
    try:
        optimized = run_gopt_passes(design, pipeline, pass_args=pass_args)
    except (CLIError, NotImplementedError, ValueError):
        raise
    except Exception as exc:
        raise CLIError(f"graph optimization pipeline failed: {exc}") from exc
    _write_or_print_text(format_uhir(optimized), output)


@cli.command(
    "run",
    help=(
        "Execute IR with one selected execution backend.\n"
        "\n"
        "Examples:\n"
        "\n"
        "\b\n"
        "  uhls run input.uir --function add1 --arg x=7\n"
        "\n"
        "\b\n"
        "  uhls run input.uir --function dot4 --arg A=[1,2,3,4] --arg B=[4,3,2,1]\n"
        "\n"
        "\b\n"
        "  uhls run input.uir --backend=verilator --uglir wrapped.uglir\n"
        "\n"
        "\b\n"
        "  uhls run input.uir --uhir lowered.seq.uhir\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--function", "function_name")
@click.option(
    "--backend",
    "backend_name",
    type=click.Choice(["interp", "verilator"], case_sensitive=False),
    default="interp",
    show_default=True,
    help="Execution backend.",
)
@click.option(
    "--uglir",
    "uglir_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Wrapped µglIR artifact used by hardware-backed execution backends.",
)
@click.option(
    "--uhir",
    "uhir_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional µhIR artifact used by the interpreter backend while keeping the input .uir as the CLI contract.",
)
@click.option(
    "--resources",
    "-res",
    "resources_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional component-library JSON used to resolve foreign Verilog modules for hardware-backed execution.",
)
@click.option(
    "--arg",
    "arguments",
    multiple=True,
    help="Function input. Scalar: name=7. Array: name=[1,2,3,4]:i32.",
)
@click.option("--array", "legacy_arrays", multiple=True, hidden=True)
@click.option("--trace", is_flag=True)
@click.option(
    "--vcd",
    "vcd_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Optional VCD dump path for verilator-backed execution. Multiple hardware-backed calls append _2, _3, ...",
)
def run_cmd(
    input_path: Path,
    function_name: str | None,
    backend_name: str,
    uglir_path: Path | None,
    uhir_path: Path | None,
    resources_path: Path | None,
    arguments: tuple[str, ...],
    legacy_arrays: tuple[str, ...],
    trace: bool,
    vcd_path: Path | None,
) -> None:
    """Execute canonical µIR or seq-style µhIR with the selected backend."""
    raw_arguments = _parse_run_argument_items(list(legacy_arrays))
    raw_arguments.update(_parse_run_argument_items(list(arguments)))

    if input_path.suffix.lower() == ".uhir":
        if backend_name != "interp":
            raise CLIError("'run' only supports --backend=interp for µhIR inputs")
        if uhir_path is not None:
            raise CLIError("'run' does not accept --uhir when the primary input is already µhIR")
        if uglir_path is not None:
            raise CLIError("'run' does not accept --uglir for µhIR inputs")
        if resources_path is not None:
            raise CLIError("'run' does not accept --resources for µhIR inputs")
        if vcd_path is not None:
            raise CLIError("'run' does not accept --vcd for µhIR inputs")

        design = parse_uhir_file(input_path)
        scalar_arguments, array_arguments = _parse_uhir_run_arguments(design, raw_arguments)
        _validate_uhir_run_invocation(design, scalar_arguments, array_arguments)
        result = run_uhir(
            design,
            arguments=scalar_arguments,
            arrays=array_arguments,
            function_name=function_name,
            trace=trace,
        )
        _emit_run_result(result)
        return

    module = _load_ir_file(input_path)
    function = _select_function_for_run(module, function_name)
    scalar_arguments, array_arguments = _parse_run_arguments(function, raw_arguments)
    _validate_run_invocation(function, scalar_arguments, array_arguments)

    if uhir_path is not None:
        if backend_name != "interp":
            raise CLIError("'run --uhir=...' only supports --backend=interp")
        if uglir_path is not None:
            raise CLIError("'run' does not accept --uhir together with --uglir")
        if resources_path is not None:
            raise CLIError("'run' does not accept --resources for µhIR-backed interpretation")
        if vcd_path is not None:
            raise CLIError("'run' does not accept --vcd for µhIR-backed interpretation")
        design = parse_uhir_file(uhir_path)
        _validate_uhir_run_target(module, design.name)
        if getattr(function, "name", None) == design.name:
            result = run_uhir(
                design,
                arguments=scalar_arguments,
                arrays=array_arguments,
                function_name=design.name,
                trace=trace,
            )
            _emit_run_result(result)
            return
        call_hook = _make_uhir_run_call_hook(design)
    else:
        call_hook = None

    if backend_name == "verilator":
        if uglir_path is None:
            raise CLIError("'run --backend=verilator' requires --uglir <wrapped.uglir>")
        if vcd_path is not None:
            vcd_path = vcd_path.resolve()
        uglir_design = parse_uglir_file(uglir_path)
        if uglir_design.stage != "uglir":
            raise CLIError(f"'run --backend=verilator' expects µglIR input, got stage '{uglir_design.stage}'")
        if not uglir_design.address_maps:
            raise CLIError("'run --backend=verilator' currently requires wrapped µglIR with one address_map")
        _validate_verilog_run_target(module, uglir_design.name)
        component_library, library_root = _resolve_component_library_for_design(
            uglir_design,
            explicit_path=resources_path,
            artifact_path=uglir_path,
        )
        call_hook = _make_verilog_run_call_hook(
            uglir_design,
            component_library=component_library,
            library_root=library_root,
            vcd_path=vcd_path,
        )
    cleanup = getattr(call_hook, "_uhls_cleanup", None) if call_hook is not None else None
    try:
        result = run_uir(function, arguments=scalar_arguments, arrays=array_arguments, module=module, trace=trace, call_hook=call_hook)
    finally:
        if callable(cleanup):
            cleanup()

    _emit_run_result(result)
    if backend_name == "verilator":
        reports = getattr(call_hook, "_uhls_reports", None) if call_hook is not None else None
        if reports:
            click.echo("verilator invocation report:")
            for index, report in enumerate(reports, start=1):
                click.echo(f"{index}. {_format_verilator_invocation_report(report)}")


@cli.command(
    "asic",
    help=(
        "Emit one small ASIC handoff bundle from µglIR.\n"
        "\n"
        "Outputs:\n"
        "  top.v\n"
        "  constraints.sdc\n"
        "  floorplan_hints.tcl\n"
        "  macro_place.tcl\n"
        "  orfs.mk\n"
        "  macros.json\n"
        "  orfs/config.mk\n"
        "  orfs/run_orfs.sh\n"
    ),
)
@click.argument("input_path", metavar="input.uglir", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--target",
    "target_name",
    type=click.Choice(["ihp130"], case_sensitive=False),
    required=True,
    help="ASIC implementation target.",
)
@click.option(
    "--resources",
    "-res",
    "resources_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional component-library JSON used to resolve macro collateral. Defaults to any component_library entries embedded in the input µglIR.",
)
@click.option(
    "--outdir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Output directory for emitted ASIC collateral.",
)
@click.option(
    "--clock-period",
    "clock_period_ns",
    type=float,
    default=10.0,
    show_default=True,
    help="Clock period in ns for emitted SDC skeleton.",
)
@click.option(
    "--reset",
    "reset_name",
    default="sync+active_hi",
    show_default=True,
    help="Reset style for emitted top Verilog.",
)
@click.option(
    "--estimate-area",
    is_flag=True,
    help="Run synth-only ORFS area estimation and print mapped-area stats. If --outdir is omitted, a temporary bundle is used.",
)
def asic_cmd(
    input_path: Path,
    target_name: str,
    resources_path: Path | None,
    outdir: Path | None,
    clock_period_ns: float,
    reset_name: str,
    estimate_area: bool,
) -> None:
    """Emit one target-specific ASIC flow bundle from µglIR."""
    design = parse_uglir_file(input_path)
    if design.stage != "uglir":
        raise CLIError(f"'asic' expects µglIR input, got stage '{design.stage}'")
    component_library, _library_root = _resolve_component_library_for_design(
        design,
        explicit_path=resources_path,
        artifact_path=input_path,
    )
    target = target_name.strip().lower()
    if outdir is None and not estimate_area:
        raise CLIError("'asic' requires --outdir unless --estimate-area is used")
    if estimate_area:
        report = _estimate_area_for_uglir_design(
            design,
            target=target,
            component_library=component_library,
            library_root=_library_root,
            clock_period_ns=clock_period_ns,
            reset_name=reset_name,
            outdir=outdir,
        )
        click.echo(_format_area_estimate_report(report))
        if outdir is not None:
            click.echo(str(outdir.resolve()))
        return
    assert outdir is not None
    _emit_asic_bundle(
        design,
        target=target,
        component_library=component_library,
        library_root=_library_root,
        outdir=outdir,
        clock_period_ns=clock_period_ns,
        reset_name=reset_name,
    )
    click.echo(str(outdir.resolve()))


def _emit_asic_bundle(
    design: object,
    *,
    target: str,
    component_library: dict[str, dict[str, object]] | None,
    library_root: Path,
    outdir: Path,
    clock_period_ns: float,
    reset_name: str,
) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    top_name = f"{design.name}.v"
    sdc_name = "constraints.sdc"
    orfs_name = "orfs.mk"
    macros_name = "macros.json"
    floorplan_hints_name = "floorplan_hints.tcl"
    macro_place_name = "macro_place.tcl"
    pdn_name = "pdn.tcl"
    orfs_dir_name = "orfs"
    orfs_config_name = "config.mk"
    orfs_run_name = "run_orfs.sh"
    top_path = outdir / top_name
    sdc_path = outdir / sdc_name
    orfs_path = outdir / orfs_name
    macros_path = outdir / macros_name
    floorplan_hints_path = outdir / floorplan_hints_name
    macro_place_path = outdir / macro_place_name
    pdn_path = outdir / pdn_name
    orfs_dir = outdir / orfs_dir_name
    orfs_rtl_dir = orfs_dir / "rtl"
    orfs_config_path = orfs_dir / orfs_config_name
    orfs_run_path = orfs_dir / orfs_run_name
    orfs_sdc_path = orfs_dir / sdc_name
    orfs_floorplan_hints_path = orfs_dir / floorplan_hints_name
    orfs_macro_place_path = orfs_dir / macro_place_name
    orfs_pdn_path = orfs_dir / pdn_name
    orfs_macros_path = orfs_dir / macros_name
    orfs_top_path = orfs_rtl_dir / top_name

    top_path.write_text(lower_uglir_to_rtl(design, hdl="verilog", reset=reset_name), encoding="utf-8")
    sdc_path.write_text(emit_sdc(target, clock_port="clk", clock_name="clk", clock_period_ns=clock_period_ns), encoding="utf-8")

    macro_collaterals = collect_flow_macros(target, design, {} if component_library is None else component_library)
    from uhls.backend.hls.uglir.model import generated_module_catalog
    if any(resource.kind == "port" and resource.value.startswith("callable_import<")
           for module in generated_module_catalog(design).values() for resource in module.resources):
        from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets

        support = _collect_verilog_support_assets(design, component_library, library_root)
        canonical_sources = {source.read_bytes(): str(source.resolve()) for source in support.sources}
        normalized_collaterals = []
        for collateral in macro_collaterals:
            sources = []
            for source in collateral.verilog_sources:
                path = Path(source)
                path = (path if path.is_absolute() else library_root / path).resolve()
                sources.append(canonical_sources.get(path.read_bytes(), str(path)))
            normalized_collaterals.append(replace(collateral, verilog_sources=tuple(dict.fromkeys(sources))))
        # Preserve physical instance collateral while making copied package
        # dependencies converge to one path for ORFS's global source dedup.
        macro_collaterals = tuple(normalized_collaterals)
    macro_collaterals_outdir = _rebase_macro_collaterals(macro_collaterals, base_root=library_root, out_root=outdir.resolve())
    macro_collaterals_orfs = _rebase_macro_collaterals(macro_collaterals, base_root=library_root, out_root=orfs_dir.resolve())
    macros_payload = [
        {
            "instance": collateral.instance_name,
            "component": collateral.component_name,
            "module": collateral.module_name,
            "verilog_sources": list(collateral.verilog_sources),
            "include_dirs": list(collateral.include_dirs),
            "defines": list(collateral.defines),
            "lef_files": list(collateral.lef_files),
            "liberty_files": list(collateral.liberty_files),
            "gds_files": list(collateral.gds_files),
        }
        for collateral in macro_collaterals_outdir
    ]
    macros_path.write_text(json.dumps(macros_payload, indent=2) + "\n", encoding="utf-8")
    floorplan_hints_path.write_text(
        emit_floorplan_hints_tcl(
            target,
            design_name=design.name,
            top_module=design.name,
            macros=macro_collaterals_outdir,
        ),
        encoding="utf-8",
    )
    macro_place_path.write_text(
        emit_macro_placement_tcl(
            target,
            design_name=design.name,
            top_module=design.name,
            macros=macro_collaterals_outdir,
        ),
        encoding="utf-8",
    )
    pdn_path.write_text(
        emit_pdn_tcl(
            target,
            design_name=design.name,
            top_module=design.name,
            macros=macro_collaterals_outdir,
        ),
        encoding="utf-8",
    )
    orfs_dir.mkdir(parents=True, exist_ok=True)
    orfs_rtl_dir.mkdir(parents=True, exist_ok=True)
    orfs_top_path.write_text(top_path.read_text(encoding="utf-8"), encoding="utf-8")
    orfs_sdc_path.write_text(sdc_path.read_text(encoding="utf-8"), encoding="utf-8")
    orfs_floorplan_hints_path.write_text(floorplan_hints_path.read_text(encoding="utf-8"), encoding="utf-8")
    orfs_macro_place_path.write_text(macro_place_path.read_text(encoding="utf-8"), encoding="utf-8")
    orfs_pdn_path.write_text(pdn_path.read_text(encoding="utf-8"), encoding="utf-8")
    orfs_macros_path.write_text(macros_path.read_text(encoding="utf-8"), encoding="utf-8")
    orfs_path.write_text(
        emit_orfs_config(
            target,
            design_name=design.name,
            top_module=design.name,
            rtl_files=(top_name,),
            sdc_file=sdc_name,
            macro_placement_tcl=macro_place_name,
            pdn_tcl=pdn_name,
            macros=macro_collaterals_outdir,
        ),
        encoding="utf-8",
    )
    orfs_config_path.write_text(
        emit_orfs_config(
            target,
            design_name=design.name,
            top_module=design.name,
            rtl_files=(f"rtl/{top_name}",),
            sdc_file=sdc_name,
            macro_placement_tcl=macro_place_name,
            pdn_tcl=pdn_name,
            macros=macro_collaterals_orfs,
        ),
        encoding="utf-8",
    )
    orfs_run_path.write_text(emit_orfs_run_script(target, design_config=orfs_config_name), encoding="utf-8")
    orfs_run_path.chmod(0o755)
    return outdir.resolve()


@cli.command("sched")
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--algo",
    required=True,
    help="Flat SGU scheduler name or external /path/to/scheduler.py:Symbol. Modular designs schedule each local static phase separately.",
)
@click.option(
    "--sgu_latency_max",
    help="Scheduler latency target map: region:value,... or asap[+slack]. In modular designs the bound applies to each static phase, excluding call, branch, loop and memory waits.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def sched_cmd(input_path: Path, algo: str | None, sgu_latency_max: str | None, output: Path | None) -> None:
    """Lower alloc-stage µhIR to sched-stage µhIR."""
    design = parse_uhir_file(input_path)
    if design.stage != "alloc":
        raise CLIError(f"'sched' expects alloc-stage µhIR input, got stage '{design.stage}'")
    scheduler_kwargs = _parse_scheduler_cli_kwargs(sgu_latency_max=sgu_latency_max)
    scheduled = lower_alloc_to_sched(design, scheduler=_lookup_flat_sgu_scheduler(algo, scheduler_kwargs=scheduler_kwargs))
    scheduled.component_libraries = _record_component_library_provenance(design.component_libraries, output, artifact_path=input_path)
    _write_or_print_text(format_uhir(scheduled), output)


@cli.command(
    "bind",
    help=(
        "Bind sched-stage µhIR operations to concrete resource instances.\n"
        "\n"
        "Modular schedules: both built-in binders allocate dedicated procedure-owned\n"
        "FUs and result registers, preserving shared callees and call waits.\n"
        "\n"
        "Legacy schedule binders:\n"
        "  left_edge  concrete interval-based FU+register binding for fully scheduled static designs\n"
        "  compat     hierarchy/control compatibility-based FU-only binding for symbolic schedules\n"
        "\n"
        "Note: --flatten applies only to legacy static artifacts. Modular hierarchy\n"
        "changes require explicit source inline/unroll transforms. Timing-based bind\n"
        "analysis dumps do not provide a global timeline for modular phases.\n"
        "\n"
        "Examples:\n"
        "\n"
        "\b\n"
        "  uhls bind input.sched.uhir\n"
        "\n"
        "\b\n"
        "  uhls bind input.sched.uhir --algo left_edge -o output.bind.uhir\n"
        "\n"
        "\b\n"
        "  uhls bind legacy.sched.uhir --algo left_edge --flatten -o legacy.bind.uhir\n"
        "\n"
        "\b\n"
        "  uhls bind input.sched.uhir --algo compat -o output.bind.uhir\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--algo",
    help=(
        "Operation binder name. "
        "Both built-ins preserve modular procedure ownership. For legacy schedules, "
        "use 'left_edge' for interval-based FU+register binding or 'compat' for symbolic FU binding."
    ),
)
@click.option(
    "--flatten",
    is_flag=True,
    help="Legacy artifacts only: flatten fully static hierarchical schedules into one occurrence space. Rejects modular schedules and non-static loop timing.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def bind_cmd(
    input_path: Path,
    algo: str | None,
    flatten: bool,
    output: Path | None,
) -> None:
    """Lower sched-stage µhIR to bind-stage µhIR."""
    design = parse_uhir_file(input_path)
    if flatten and algo is not None and algo.strip().lower().replace("-", "_") == "compat":
        raise CLIError("'compat' does not support --flatten; use 'left_edge' for fully static flattened binding")

    if design.stage != "sched":
        raise CLIError(f"'bind' expects sched-stage µhIR input, got stage '{design.stage}'")
    bound = lower_sched_to_bind(design, binder=_lookup_operation_binder(algo, binder_kwargs={"flatten": flatten}))
    bound.component_libraries = _record_component_library_provenance(design.component_libraries, output, artifact_path=input_path)
    rendered = format_uhir(bound)
    _write_or_print_text(rendered, output)


@cli.command(
    "fsm",
    help=(
        "Lower bind-stage µhIR to the fsm/FSMD stage.\n"
        "\n"
        "Examples:\n"
        "\n"
        "\b\n"
        "  uhls fsm input.bind.uhir\n"
        "\n"
        "\b\n"
        "  uhls fsm input.bind.uhir --encoding=binary -o output.fsm.uhir\n"
        "\n"
        "\b\n"
        "  uhls fsm input.bind.uhir --encoding=one_hot -o output.fsm.uhir\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--encoding",
    type=click.Choice(FSM_ENCODINGS, case_sensitive=False),
    default="binary",
    show_default=True,
    help="Controller-state encoding.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def fsm_cmd(input_path: Path, encoding: str, output: Path | None) -> None:
    """Lower bind-stage µhIR to fsm-stage µhIR."""
    design = parse_uhir_file(input_path)
    if design.stage != "bind":
        raise CLIError(f"'fsm' expects bind-stage µhIR input, got stage '{design.stage}'")
    lowered = lower_bind_to_fsm(design, encoding=encoding)
    lowered.component_libraries = _record_component_library_provenance(design.component_libraries, output, artifact_path=input_path)
    _write_or_print_text(format_uhir(lowered), output)


@cli.command(
    "glue",
    help=(
        "Lower fsm-stage µhIR to the µglIR hardware-glue stage.\n"
        "\n"
        "Examples:\n"
        "\n"
        "\b\n"
        "  uhls glue input.fsm.uhir\n"
        "\n"
        "\b\n"
        "  uhls glue input.fsm.uhir -o output.uglir\n"
        "\n"
        "  uhls glue input.fsm.uhir --wrap=slave --protocol=wishbone -o output.uglir\n"
        "\n"
        "\b\n"
        "  uhls glue input.fsm.uhir --wrap=slave --protocol=wishbone+err -o output.uglir\n"
        "\n"
        "\b\n"
        "  uhls glue input.fsm.uhir --wrap=slave --protocol=obi -o output.uglir\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--resources",
    "-res",
    "resources_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Optional component-library JSON used to drive µglIR instance-port attachment/signature handling.",
)
@click.option(
    "--wrap",
    type=click.Choice(GLUE_WRAPS, case_sensitive=False),
    help="Optional structural wrapping style applied while building µglIR.",
)
@click.option(
    "--protocol",
    type=str,
    help=(
        f"Optional interface/bus protocol used for wrapped µglIR generation. Supported forms: {protocol_spec_help()}. "
        "Current Wishbone support is Classic B3 slave only. Current OBI support is a minimal non-sideband subordinate profile."
    ),
)
@click.option(
    "--target",
    "target_name",
    type=click.Choice(["ihp130"], case_sensitive=False),
    help="Implementation target used for --estimate-area.",
)
@click.option(
    "--estimate-area",
    is_flag=True,
    help="Run synth-only ASIC area estimation on the wrapped µglIR. If -o is omitted, only the area report is printed.",
)
@click.option("--link-report", type=click.Path(dir_okay=False, path_type=Path), help="Write callable implementation and physical-instance selection as JSON (fsm input).")
@click.option("--buffer-calls", is_flag=True, help="Register internal callable requests and responses with end-to-end capacity one (modular fsm input).")
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def glue_cmd(
    input_path: Path,
    resources_path: Path | None,
    wrap: str | None,
    protocol: str | None,
    target_name: str | None,
    estimate_area: bool,
    link_report: Path | None,
    buffer_calls: bool,
    output: Path | None,
) -> None:
    """Lower fsm-stage µhIR to µglIR and optionally apply wrapper composition."""
    design = _load_hls_exchange_design(input_path)
    if buffer_calls and (design.stage != "fsm" or design.schedule is None or design.schedule.kind != "modular"):
        raise CLIError("'glue --buffer-calls' requires modular fsm-stage µhIR input")
    component_library, _library_root = _resolve_component_library_for_design(
        design,
        explicit_path=resources_path,
        artifact_path=input_path,
    )
    if design.stage == "fsm":
        lowered = lower_fsm_to_uglir(design, component_library=component_library, buffer_calls=buffer_calls)
    elif design.stage == "uglir":
        lowered = design
    else:
        raise CLIError(f"'glue' expects fsm-stage µhIR or µglIR input, got stage '{design.stage}'")
    report = None
    if link_report is not None:
        if design.stage != "fsm" or design.schedule is None or design.schedule.kind != "modular":
            raise CLIError("'glue --link-report' requires modular fsm-stage µhIR input")
        from uhls.backend.hls.uglir.composition import callable_link_report
        report = callable_link_report(design, component_library, buffer_calls=buffer_calls)
    try:
        lowered = wrap_uglir_design(
            lowered,
            wrap=wrap,
            protocol=protocol,
            component_library=component_library,
        )
    except (NotImplementedError, ValueError) as exc:
        raise CLIError(str(exc)) from exc
    from uhls.backend.hls.uglir.model import generated_module_catalog
    if any(resource.kind == "port" and resource.value.startswith("callable_import<")
           for module in generated_module_catalog(lowered).values() for resource in module.resources):
        # Fail at linking when a selected package has lost its HDL dependencies.
        from uhls.backend.hls.rtl.verilator import _collect_verilog_support_assets
        _collect_verilog_support_assets(lowered, component_library, _library_root)
    lowered.component_libraries = _record_component_library_provenance(
        [str(resources_path)] if resources_path is not None else design.component_libraries,
        output, artifact_path=None if resources_path is not None else input_path,
    )
    if not estimate_area or output is not None:
        _write_or_print_text(_format_hls_exchange_design(lowered), output)
    if report is not None:
        _write_or_print_text(json.dumps(report, indent=2), link_report)
    if estimate_area:
        if target_name is None:
            raise CLIError("'glue --estimate-area' requires --target")
        report = _estimate_area_for_uglir_design(
            lowered,
            target=target_name.strip().lower(),
            component_library=component_library,
            library_root=_library_root,
            clock_period_ns=10.0,
            reset_name="sync+active_hi",
            outdir=None,
        )
        click.echo(_format_area_estimate_report(report))


@cli.command(
    "drv",
    help=(
        "Emit one software driver/HAL from wrapped µglIR.\n"
        "\n"
        "Examples:\n"
        "\n"
        "\b\n"
        "  uhls drv input.uglir --lang=c\n"
        "\n"
        "\b\n"
        "  uhls drv input.uglir --lang=c -o output.h\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--lang",
    required=True,
    type=click.Choice(DRV_LANGS, case_sensitive=False),
    help="Target driver language.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def drv_cmd(input_path: Path, lang: str, output: Path | None) -> None:
    """Emit one software driver/HAL from wrapped µglIR."""
    design = parse_uglir_file(input_path)
    if design.stage != "uglir":
        raise CLIError(f"'drv' expects µglIR input, got stage '{design.stage}'")
    try:
        rendered = emit_uglir_driver(design, lang=lang)
    except (NotImplementedError, ValueError) as exc:
        raise CLIError(str(exc)) from exc
    _write_or_print_text(rendered, output)


@cli.command(
    "verify",
    help=(
        "Check safety and conditional completion of a saved modular FSM with local FIFOs.\n\n"
        "The supported profile is one reset-free invocation of generated procedures "
        "with local FIFOs and call/fork/join, including bounded canonical producer/consumer loops. "
        "Completion assumes fair external "
        "stream, memory and response service. Both exact SPIN searches must pass.\n\n"
        "Each invocation retains fresh evidence below --output. Optional --rtl publishes "
        "generated RTL only after both checks pass; failed or incomplete checks preserve existing output. "
        "This checks the finite communication model, not datapath arithmetic or RTL equivalence.\n\n"
        "Examples:\n\n\b\n"
        "  uhls verify input.fsm.uhir --resources library.json -o proof_build\n"
        "  uhls verify input.fsm.uhir -o proof_build --rtl design.v\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--resources", "-res", "resources_path",
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Component library; otherwise use the input artifact's recorded libraries.")
@click.option("-o", "--output", required=True, type=click.Path(file_okay=False, path_type=Path),
              help="Parent directory for fresh verification runs and retained evidence.")
@click.option("--rtl", "rtl_output", type=click.Path(dir_okay=False, path_type=Path),
              help="Publish this RTL file only after safety and conditional completion are proved.")
@click.option("--hdl", default="verilog", type=click.Choice(RTL_HDLS, case_sensitive=False), show_default=True,
              help="Language for optional --rtl output.")
@click.option("--reset", default="sync+active_hi", type=click.Choice(["sync+active_hi", "sync+active_lo"]), show_default=True,
              help="Synchronous reset polarity for checked RTL; communication control uses the normalized asserted reset.")
@click.option("--spin", default="spin", envvar="UHLS_SPIN", show_envvar=True, show_default=True,
              help="External SPIN executable name or path.")
@click.option("--cc", default="cc", envvar="UHLS_CC", show_envvar=True, show_default=True,
              help="External GCC/Clang-compatible C compiler name or path.")
@click.option("--timeout", default=30.0, type=click.FloatRange(min=0, min_open=True), show_default=True,
              help="Timeout in seconds for each verifier tool subprocess.")
@click.option("--max-depth", default=100000, type=click.IntRange(1, 2**31 - 1), show_default=True,
              help="Maximum exact-search depth; reaching it yields unknown.")
@click.option("--memory-mb", default=256, type=click.IntRange(1, 2**31 - 1), show_default=True,
              help="Verifier memory limit in MiB; exhaustion yields unknown.")
def verify_cmd(
    input_path: Path, resources_path: Path | None, output: Path, rtl_output: Path | None,
    hdl: str, reset: str, spin: str, cc: str, timeout: float, max_depth: int, memory_mb: int,
) -> None:
    """Verify the existing local FIFO hierarchy profile through the normal CLI."""
    from uhls.backend.hls.verify.workflow import verify_hierarchy

    try:
        design = parse_uhir_file(input_path)
        component_library, library_root = _resolve_component_library_for_design(
            design, explicit_path=resources_path, artifact_path=input_path,
        )
        # A retained library is loaded from its evidence directory on replay.
        # Preserve the selected external HDL resolution when that base changes.
        for component in (component_library or {}).values():
            linkage = component.get("hdl", {})
            if linkage.get("source"):
                path = Path(linkage["source"])
                linkage["source"] = str((path if path.is_absolute() else library_root / path).resolve())
            for key in ("sources", "include_dirs"):
                if key in linkage:
                    linkage[key] = [str((Path(path) if Path(path).is_absolute() else library_root / path).resolve())
                                    for path in linkage[key]]
        if rtl_output is not None:
            protected = [input_path]
            if resources_path is not None:
                protected.append(resources_path)
            else:
                protected.extend(Path(entry) if Path(entry).is_absolute() else input_path.parent / entry
                                 for entry in design.component_libraries)
            # Generated RTL must not replace the implementation it references.
            for component in (component_library or {}).values():
                linkage = component.get("hdl", {})
                sources = list(linkage.get("sources", ()))
                if linkage.get("source"):
                    sources.append(linkage["source"])
                protected.extend(Path(path) if Path(path).is_absolute() else library_root / path
                                 for path in sources)
            for source in protected:
                if (rtl_output.resolve() == source.resolve()
                        or (rtl_output.exists() and source.exists() and rtl_output.samefile(source))):
                    raise CLIError(f"'verify --rtl' output must not overwrite an input or library source: {source}")
            if output.resolve() == rtl_output.resolve() or output.resolve().is_relative_to(rtl_output.resolve()):
                raise CLIError("'verify --rtl' output must not replace the proof directory or its parents")
        result = verify_hierarchy(
            design, component_library=component_library, output_dir=output,
            spin=spin, cc=cc, timeout=timeout, max_depth=max_depth, memory_mb=memory_mb,
            rtl_output=rtl_output, hdl=hdl, reset=reset,
        )
    except OSError as exc:
        raise CLIError(f"verification I/O error: {exc}") from exc

    for name, check in result.report.get("checks", {}).items():
        if check is not None:
            click.echo(f"{name}: {check['status']} — {check['reason']}")
    click.echo(f"verification: {result.status} — {result.reason}")
    click.echo(f"evidence: {result.directory}")
    if result.status != "proved":
        failure = click.ClickException(f"verification {result.status}; see {result.directory / 'report.json'}")
        failure.exit_code = {"counterexample": 2, "unknown": 3, "unsupported": 4, "error": 1}[result.status]
        raise failure
    click.echo("scope: one reset-free invocation; completion assumes fair external service; "
               "datapath arithmetic and RTL equivalence are outside this proof")
    if rtl_output is not None:
        click.echo(f"RTL: {rtl_output}")


@cli.command(
    "rtl",
    help=(
        "Lower µglIR to one concrete RTL language.\n"
        "\n"
        "Examples:\n"
        "\n"
        "\b\n"
        "  uhls rtl input.uglir --hdl=verilog\n"
        "\n"
        "\b\n"
        "  uhls rtl input.uglir --hdl=verilog --reset=async+active_lo -o output.v\n"
    ),
)
@click.argument("input_path", metavar="input", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--hdl",
    required=True,
    type=click.Choice(RTL_HDLS, case_sensitive=False),
    help="Target RTL language.",
)
@click.option(
    "--reset",
    default="sync+active_hi",
    type=str,
    show_default=True,
    help="Reset style for emitted RTL: <sync|async>+<active_hi|active_lo>.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def rtl_cmd(input_path: Path, hdl: str, reset: str, output: Path | None) -> None:
    """Lower µglIR to one textual RTL artifact."""
    design = parse_uglir_file(input_path)
    if design.stage != "uglir":
        raise CLIError(f"'rtl' expects µglIR input, got stage '{design.stage}'")
    try:
        lowered = lower_uglir_to_rtl(design, hdl=hdl, reset=reset)
    except (NotImplementedError, ValueError) as exc:
        raise CLIError(str(exc)) from exc
    _write_or_print_text(lowered, output)


def _load_ir_file(path: Path) -> object:
    return parse_module(path.read_text(encoding="utf-8"))


def _load_hls_exchange_design(path: Path):
    if path.suffix.lower() == ".uglir":
        return parse_uglir_file(path)
    return parse_uhir_file(path)


def _format_hls_exchange_design(design) -> str:
    if design.stage == "uglir":
        return format_uglir(design)
    return format_uhir(design)


def _resolve_view_backend(*, emit_pretty: bool, emit_dot: bool) -> str:
    if emit_pretty and emit_dot:
        raise CLIError("'view' accepts only one backend at a time; choose one of --pretty or --dot")
    if emit_dot:
        return "dot"
    return "pretty"


def _view_missing_what_hint(argv: list[str], exc: click.ClickException) -> str | None:
    if not argv or argv[0] != "view":
        return None
    if "requires an argument" not in str(exc) or "--what" not in str(exc):
        return None
    input_path = _extract_view_input_path(argv[1:])
    if input_path is None:
        return None
    supported = _supported_view_values_for_input(input_path)
    if supported is None:
        return None
    return f"hint: supported --what values: {', '.join(supported)}"


def _extract_view_input_path(argv: list[str]) -> Path | None:
    option_names_with_values = {
        "--what",
        "--function",
        "--block",
        "--resources",
        "-res",
        "--wrap",
        "--protocol",
        "--target",
        "--clock-period",
        "--reset",
        "-o",
        "--output",
    }
    skip_next = False
    candidates: list[Path] = []
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token in option_names_with_values:
            skip_next = True
            continue
        if token.startswith("-"):
            continue
        candidates.append(Path(token))
    return candidates[-1] if candidates else None


def _supported_view_values_for_input(input_path: Path) -> tuple[str, ...] | None:
    suffix = input_path.suffix.lower()
    if suffix == ".uir":
        return ("uir", "cfg", "dfg", "cdfg")
    if suffix == ".json":
        return ("exg",)
    if suffix == ".uglir":
        try:
            design = parse_uglir_file(input_path)
        except (OSError, UGLIRParseError, ValueError):
            return None
        return (*supported_uglir_view_values(design), "area", "area_synth")
    if suffix == ".uhir":
        try:
            design = parse_uhir_file(input_path)
        except (OSError, UHIRParseError, ValueError):
            return None
        if design.stage == "bind":
            return ("bind", *BIND_DUMP_KINDS, "area")
        if design.stage == "fsm":
            return ("fsm", "area")
        if design.stage == "exg":
            return ("exg",)
        return (design.stage,)
    return None


def _render_view(
    input_path: Path,
    *,
    backend: str,
    what_name: str | None,
    compact: bool,
    function_name: str | None,
    block_name: str | None,
    resources_path: Path | None,
    wrap: str | None,
    protocol: str | None,
    target_name: str | None,
    clock_period_ns: float,
    reset_name: str,
) -> str:
    normalized_what = None if what_name is None else what_name.strip().lower().replace("-", "_")
    if normalized_what == "area":
        return _render_area_view(
            input_path,
            backend=backend,
            resources_path=resources_path,
            wrap=wrap,
            protocol=protocol,
            target_name=target_name,
            clock_period_ns=clock_period_ns,
            reset_name=reset_name,
        )
    if normalized_what == "area_synth":
        return _render_area_synth_view(
            input_path,
            backend=backend,
            resources_path=resources_path,
            target_name=target_name,
            clock_period_ns=clock_period_ns,
            reset_name=reset_name,
        )
    suffix = input_path.suffix.lower()
    if suffix == ".uir":
        return _render_uir_view(
            _load_ir_file(input_path),
            backend=backend,
            what_name=what_name,
            compact=compact,
            function_name=function_name,
            block_name=block_name,
        )
    if suffix == ".uhir":
        return _render_uhir_view(
            parse_uhir_file(input_path),
            backend=backend,
            what_name=what_name,
            compact=compact,
            function_name=function_name,
            block_name=block_name,
        )
    if suffix == ".uglir":
        return _render_uglir_view(
            parse_uglir_file(input_path),
            backend=backend,
            what_name=what_name,
            compact=compact,
            function_name=function_name,
            block_name=block_name,
        )
    if suffix == ".json":
        return _render_json_view(input_path, backend=backend, what_name=what_name)
    raise CLIError(
        f"'view' does not support '{input_path.suffix or '<no suffix>'}'; expected one of: .uir, .uhir, .uglir, .json"
    )


def _render_area_view(
    input_path: Path,
    *,
    backend: str,
    resources_path: Path | None,
    wrap: str | None,
    protocol: str | None,
    target_name: str | None,
    clock_period_ns: float,
    reset_name: str,
) -> str:
    if backend != "pretty":
        raise _unsupported_view_backend("area estimate", "area", backend, ("pretty",))
    if input_path.suffix.lower() not in {".uhir", ".uglir"}:
        raise CLIError("'view --what=area' expects bind/fsm-stage µhIR or µglIR input")

    design = _load_hls_exchange_design(input_path)
    component_library, library_root = _resolve_component_library_for_design(
        design,
        explicit_path=resources_path,
        artifact_path=input_path,
    )
    if design.stage not in {"bind", "fsm", "uglir"}:
        raise CLIError(f"'view --what=area' expects bind/fsm-stage µhIR or µglIR input, got stage '{design.stage}'")
    if wrap is not None or protocol is not None:
        raise CLIError("'view --what=area' is structural/analytical and does not accept --wrap/--protocol")
    del target_name, clock_period_ns, reset_name
    report = estimate_analytical_area(
        design,
        component_library=component_library,
        library_root=library_root,
    )
    return _format_analytical_area_report(report)


def _render_area_synth_view(
    input_path: Path,
    *,
    backend: str,
    resources_path: Path | None,
    target_name: str | None,
    clock_period_ns: float,
    reset_name: str,
) -> str:
    if backend != "pretty":
        raise _unsupported_view_backend("synth area estimate", "area_synth", backend, ("pretty",))
    if target_name is None:
        raise CLIError("'view --what=area_synth' requires --target")
    if input_path.suffix.lower() != ".uglir":
        raise CLIError("'view --what=area_synth' expects µglIR input")
    design = parse_uglir_file(input_path)
    component_library, library_root = _resolve_component_library_for_design(
        design,
        explicit_path=resources_path,
        artifact_path=input_path,
    )
    report = _estimate_area_for_uglir_design(
        design,
        target=target_name.strip().lower(),
        component_library=component_library,
        library_root=library_root,
        clock_period_ns=clock_period_ns,
        reset_name=reset_name,
        outdir=None,
    )
    return _format_area_estimate_report(report)


def _render_uir_view(
    module: object,
    *,
    backend: str,
    what_name: str | None,
    compact: bool,
    function_name: str | None,
    block_name: str | None,
) -> str:
    supported = ("uir", "cfg", "dfg", "cdfg")
    view_name = _select_view_name("µIR", backend, what_name, supported, default_pretty="uir")
    functions = _selected_functions(module, function_name)
    if view_name == "uir":
        if backend != "pretty":
            raise _unsupported_view_backend("µIR", view_name, backend, ("pretty",))
        if block_name is not None:
            raise CLIError("'view --what=uir' does not support --block")
        return format_module(module)
    if view_name == "cfg":
        if block_name is not None:
            raise CLIError("'view --what=cfg' does not support --block")
        if backend == "dot":
            if function_name is None and len(functions) > 1:
                return to_dot(module)
            return "\n\n".join(to_dot(function) for function in functions)
        return "\n\n".join(_format_cfg_summary(function) for function in functions)
    if view_name == "dfg":
        if backend == "dot":
            if function_name is None and block_name is None and len(functions) > 1:
                return to_module_dfg_dot(module, compact=compact)
            return "\n\n".join(_render_dfg_dot(function, block_name, compact=compact) for function in functions)
        return "\n\n".join(_format_dfg_summary(function, block_name) for function in functions)
    if view_name == "cdfg":
        if block_name is not None:
            raise CLIError("'view --what=cdfg' does not support --block")
        if backend == "dot":
            if function_name is None and len(functions) > 1:
                return to_module_cdfg_dot(module, compact=compact)
            return "\n\n".join(to_cdfg_dot(function, compact=compact) for function in functions)
        return "\n\n".join(_format_cdfg_summary(function) for function in functions)
    raise CLIError(f"internal error: unhandled µIR view '{view_name}'")


def _render_uhir_view(
    design,
    *,
    backend: str,
    what_name: str | None,
    compact: bool,
    function_name: str | None,
    block_name: str | None,
) -> str:
    if function_name is not None or block_name is not None:
        raise CLIError("'view' only supports --function/--block for canonical µIR inputs")
    stage = design.stage
    if stage == "bind":
        supported = ("bind", *BIND_DUMP_KINDS)
        view_name = _select_view_name("bind µhIR", backend, what_name, supported, default_pretty="bind", default_dot="bind")
        if view_name == "bind":
            if backend == "pretty":
                return format_uhir(design)
            return binding_to_dot(design, compact=compact)
        dump_kinds = (view_name,)
        return bind_dump_to_dot(design, dump_kinds, compact=compact) if backend == "dot" else format_bind_dump(design, dump_kinds, compact=compact)
    if stage == "fsm":
        supported = ("fsm",)
        view_name = _select_view_name("fsm µhIR", backend, what_name, supported, default_pretty="fsm", default_dot="fsm")
        if backend == "dot":
            return fsm_to_dot(design)
        return format_uhir(design)
    if stage == "uglir":
        supported = ("uglir",)
        view_name = _select_view_name("µglIR", backend, what_name, supported, default_pretty="uglir")
        if backend != "pretty":
            raise _unsupported_view_backend("µglIR", view_name, backend, ("pretty",))
        return format_uhir(design)
    if stage == "exg":
        supported = ("exg",)
        view_name = _select_view_name("exg µhIR", backend, what_name, supported, default_pretty="exg", default_dot="exg")
        graph = executability_graph_from_uhir(design)
        return executability_graph_to_dot(graph) if backend == "dot" else format_executability_graph(graph)
    supported = (stage,)
    view_name = _select_view_name(f"{stage} µhIR", backend, what_name, supported, default_pretty=stage, default_dot=stage)
    if view_name != stage:
        raise CLIError(f"internal error: unhandled µhIR view '{view_name}'")
    return to_uhir_dot(design, compact=compact) if backend == "dot" else format_uhir(design)


def _render_uglir_view(
    design,
    *,
    backend: str,
    what_name: str | None,
    compact: bool,
    function_name: str | None,
    block_name: str | None,
) -> str:
    del compact
    if function_name is not None or block_name is not None:
        raise CLIError("'view' only supports --function/--block for canonical µIR inputs")
    supported = supported_uglir_view_values(design)
    view_name = _select_view_name("µglIR", backend, what_name, supported, default_pretty="uglir", default_dot="mmio" if design.address_maps else None)
    try:
        return render_uglir_view(design, backend=backend, view_name=view_name)
    except ValueError as exc:
        message = str(exc)
        if "only supports --pretty" in message:
            raise _unsupported_view_backend("µglIR", view_name, backend, ("pretty",))
        raise CLIError(message) from exc


def _render_json_view(input_path: Path, *, backend: str, what_name: str | None) -> str:
    supported = ("exg",)
    view_name = _select_view_name("JSON exchange artifact", backend, what_name, supported, default_pretty="exg", default_dot="exg")
    if view_name != "exg":
        raise CLIError(f"internal error: unhandled JSON view '{view_name}'")
    graph = _load_executability_graph(input_path)
    return executability_graph_to_dot(graph) if backend == "dot" else format_executability_graph(graph)


def _select_view_name(
    artifact_label: str,
    backend: str,
    requested: str | None,
    supported: tuple[str, ...],
    *,
    default_pretty: str | None = None,
    default_dot: str | None = None,
) -> str:
    normalized_supported = tuple(dict.fromkeys(item for item in supported if item))
    if requested is not None:
        normalized = requested.strip().lower().replace("-", "_")
        if normalized not in normalized_supported:
            supported_text = ", ".join(normalized_supported)
            raise CLIError(
                f"unsupported --what='{requested}' for {artifact_label}; supported --what values: {supported_text}"
            )
        return normalized
    default = default_dot if backend == "dot" else default_pretty
    if default is not None:
        return default
    supported_text = ", ".join(normalized_supported)
    raise CLIError(
        f"{artifact_label} supports multiple {backend} views; pass --what={{" + supported_text + "}}"
    )


def _unsupported_view_backend(
    artifact_label: str,
    view_name: str,
    backend: str,
    supported_backends: tuple[str, ...],
) -> CLIError:
    supported = ", ".join(f"--{item}" for item in supported_backends)
    return CLIError(
        f"{artifact_label} view '{view_name}' does not support --{backend}; supported backends: {supported}"
    )


def _lint_exchange_file(path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".uir":
        module = _load_ir_file(path)
        verify_module(module, require_ssa=True, allow_calls=True)
        return
    if suffix in {".uhir", ".uglir"}:
        design = _load_hls_exchange_design(path)
        if design.stage == "exg":
            executability_graph_from_uhir(design)
        elif design.stage == "uglir":
            validate_uglir_for_rtl(design)
        return
    if suffix == ".json":
        _load_executability_graph(path)
        return
    raise CLIError(
        f"don't know how to lint '{path}'; expected one of: .uir, .uhir, .uglir, .json"
    )


def _load_executability_graph(path: Path) -> ExecutabilityGraph:
    if path.suffix == ".uhir":
        try:
            return executability_graph_from_uhir(parse_uhir_file(path))
        except (OSError, UHIRParseError, ValueError) as exc:
            raise CLIError(f"failed to load executability graph '{path}': {exc}") from exc

    try:
        payload = _load_json_with_env(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise CLIError(f"failed to load executability graph '{path}': {exc}") from exc

    if not isinstance(payload, dict):
        raise CLIError(f"executability graph '{path}' must be a JSON object")

    if "edges" in payload:
        functional_units = payload.get("functional_units", payload.get("fus"))
        operations = payload.get("operations", payload.get("ops"))
        edges = payload.get("edges")
        if not isinstance(functional_units, list) or not isinstance(operations, list) or not isinstance(edges, list):
            raise CLIError(
                f"executability graph '{path}' must define list-valued 'functional_units'/'fus', 'operations'/'ops', and 'edges'"
            )

        normalized_edges: list[tuple[str, str, int, int]] = []
        for edge in edges:
            if not isinstance(edge, list | tuple) or len(edge) not in {2, 3, 4}:
                raise CLIError(
                    f"executability graph '{path}' has invalid edge {edge!r}; expected [fu, op], [fu, op, weight], or [fu, op, ii, d]"
                )
            if len(edge) == 2:
                ii = 1
                delay = 1
            elif len(edge) == 3:
                weight = edge[2]
                if isinstance(weight, dict):
                    ii = weight.get("ii")
                    delay = weight.get("d")
                    if not isinstance(ii, int) or not isinstance(delay, int):
                        raise CLIError(
                            f"executability graph '{path}' has invalid weight {weight!r}; expected integer ii/d fields"
                        )
                else:
                    ii = 1
                    delay = weight
            else:
                ii = edge[2]
                delay = edge[3]
            if not isinstance(ii, int) or not isinstance(delay, int):
                raise CLIError(f"executability graph '{path}' has non-integer ii/d values {(ii, delay)!r}")
            normalized_edges.append((str(edge[0]), str(edge[1]), ii, delay))

        return ExecutabilityGraph(
            functional_units=tuple(str(vertex) for vertex in functional_units),
            operations=tuple(str(vertex) for vertex in operations),
            edges=tuple(normalized_edges),
        )

    if "functional_units" in payload or "fus" in payload:
        adjacency = payload.get("functional_units", payload.get("fus"))
        if not isinstance(adjacency, dict):
            raise CLIError(f"executability graph '{path}' must use an object for 'functional_units'/'fus' adjacency")
        return ExecutabilityGraph.from_mapping(adjacency)

    if "components" in payload:
        components = _load_component_library(path)

        functional_units: list[str] = []
        operation_order: dict[str, None] = {}
        normalized_edges: list[tuple[str, str, int, int]] = []
        support_types: list[tuple[str, str, tuple[tuple[str, str], ...]]] = []

        for component_name, component_payload in components.items():
            if not isinstance(component_payload, dict):
                raise CLIError(
                    f"executability graph '{path}' component '{component_name}' must be a JSON object"
                )
            supports = component_payload.get("supports")
            if not isinstance(supports, dict):
                raise CLIError(
                    f"executability graph '{path}' component '{component_name}' must define object-valued 'supports'"
                )

            functional_units.append(str(component_name))
            for operation, weight in supports.items():
                operation_name = str(operation)
                operation_order.setdefault(operation_name, None)
                if not isinstance(weight, dict):
                    raise CLIError(
                        f"executability graph '{path}' component '{component_name}' support '{operation_name}' must be an object"
                    )
                ii = weight.get("ii")
                delay = weight.get("d")
                if not isinstance(ii, int) or not isinstance(delay, int):
                    raise CLIError(
                        f"executability graph '{path}' component '{component_name}' support '{operation_name}' must define integer ii/d"
                    )
                normalized_edges.append((str(component_name), operation_name, ii, delay))
                typed_bindings = weight.get("types")
                if typed_bindings is not None:
                    if not isinstance(typed_bindings, dict):
                        raise CLIError(
                            f"executability graph '{path}' component '{component_name}' support '{operation_name}' must use object-valued 'types'"
                        )
                    support_types.append(
                        (
                            str(component_name),
                            operation_name,
                            tuple((str(binding_name), str(binding_type)) for binding_name, binding_type in typed_bindings.items()),
                        )
                    )

        return ExecutabilityGraph(
            functional_units=tuple(functional_units),
            operations=tuple(operation_order),
            edges=tuple(normalized_edges),
            support_types=tuple(support_types),
        )

    raise CLIError(
        f"executability graph '{path}' must define either explicit vertices+edges, a FU adjacency object, or a component library"
    )


def _load_component_library(path: Path) -> dict[str, dict[str, object]]:
    try:
        payload = _load_json_with_env(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise CLIError(f"failed to load component library '{path}': {exc}") from exc

    if not isinstance(payload, dict):
        raise CLIError(f"component library '{path}' must be a JSON object")
    components = payload.get("components")
    if not isinstance(components, dict):
        raise CLIError(f"component library '{path}' must define object-valued 'components'")
    for component_name, component_payload in components.items():
        if not isinstance(component_payload, dict):
            raise CLIError(f"component library '{path}' component '{component_name}' must be a JSON object")
    try:
        return validate_component_library(components)
    except ValueError as exc:
        raise CLIError(f"component library '{path}' is invalid: {exc}") from exc


def _path_is_component_library(path: Path) -> bool:
    try:
        payload = _load_json_with_env(path)
    except (OSError, json.JSONDecodeError, ValueError):
        return False
    return isinstance(payload, dict) and isinstance(payload.get("components"), dict)


def _record_component_library_provenance(
    paths: list[str],
    output: Path | None,
    *,
    artifact_path: Path | None = None,
) -> list[str]:
    out_root = None if output is None else output.resolve().parent
    recorded: list[str] = []
    seen: set[str] = set()
    for text in paths:
        candidate = Path(text)
        if artifact_path is not None and not candidate.is_absolute():
            candidate = artifact_path.parent / candidate
        resolved = candidate.resolve()
        try:
            normalized = str(resolved) if out_root is None else os.path.relpath(resolved, out_root)
        except ValueError:
            normalized = str(resolved)
        if normalized not in seen:
            seen.add(normalized)
            recorded.append(normalized)
    return recorded


def _resolve_component_library_for_design(
    design,
    *,
    explicit_path: Path | None,
    artifact_path: Path,
) -> tuple[dict[str, dict[str, object]] | None, Path]:
    if explicit_path is not None:
        return _load_component_library(explicit_path), explicit_path.parent.resolve()
    component_library_paths = list(getattr(design, "component_libraries", ()))
    if not component_library_paths:
        return None, artifact_path.parent.resolve()

    resolved_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for entry in component_library_paths:
        path = Path(entry)
        if not path.is_absolute():
            path = artifact_path.parent / path
        path = path.resolve()
        if not path.exists():
            raise CLIError(
                f"input artifact '{artifact_path}' references missing component library '{entry}'"
            )
        if path not in seen_paths:
            seen_paths.add(path)
            resolved_paths.append(path)

    merged_path = artifact_path.parent / ".uhls_component_library.merge.json"
    try:
        payload = _expand_env_in_json(merged_component_library_payload(resolved_paths, merged_path))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise CLIError(f"failed to load component libraries referenced by '{artifact_path}': {exc}") from exc
    if not isinstance(payload, dict):
        raise CLIError(f"component libraries referenced by '{artifact_path}' must merge to a JSON object")
    components = payload.get("components")
    if not isinstance(components, dict):
        raise CLIError(f"component libraries referenced by '{artifact_path}' must define object-valued 'components'")
    for component_name, component_payload in components.items():
        if not isinstance(component_payload, dict):
            raise CLIError(
                f"component libraries referenced by '{artifact_path}' component '{component_name}' must be a JSON object"
            )
    try:
        return validate_component_library(components), artifact_path.parent.resolve()
    except ValueError as exc:
        raise CLIError(f"component libraries referenced by '{artifact_path}' are invalid: {exc}") from exc


def _rebase_macro_collaterals(
    collaterals,
    *,
    base_root: Path,
    out_root: Path,
):
    rebased = []
    for collateral in collaterals:
        rebased.append(
            replace(
                collateral,
                verilog_sources=_rebase_path_tuple(collateral.verilog_sources, base_root=base_root, out_root=out_root),
                include_dirs=_rebase_path_tuple(collateral.include_dirs, base_root=base_root, out_root=out_root),
                lef_files=_rebase_path_tuple(collateral.lef_files, base_root=base_root, out_root=out_root),
                liberty_files=_rebase_path_tuple(collateral.liberty_files, base_root=base_root, out_root=out_root),
                gds_files=_rebase_path_tuple(collateral.gds_files, base_root=base_root, out_root=out_root),
            )
        )
    return tuple(rebased)


def _estimate_area_for_uglir_design(
    design,
    *,
    target: str,
    component_library: dict[str, dict[str, object]] | None,
    library_root: Path,
    clock_period_ns: float,
    reset_name: str,
    outdir: Path | None,
) -> AreaEstimateReport:
    if outdir is not None:
        bundle_dir = _emit_asic_bundle(
            design,
            target=target,
            component_library=component_library,
            library_root=library_root,
            outdir=outdir,
            clock_period_ns=clock_period_ns,
            reset_name=reset_name,
        )
        return estimate_area_from_orfs_bundle(target, bundle_dir)
    with TemporaryDirectory(prefix="uhls_area_") as temp_root:
        bundle_dir = Path(temp_root) / "asic"
        _emit_asic_bundle(
            design,
            target=target,
            component_library=component_library,
            library_root=library_root,
            outdir=bundle_dir,
            clock_period_ns=clock_period_ns,
            reset_name=reset_name,
        )
        report = estimate_area_from_orfs_bundle(target, bundle_dir)
        return replace(report, report_path=Path("<temporary>/synth_stat.txt"))


def _format_area_estimate_report(report: AreaEstimateReport) -> str:
    lines = [
        f"area estimate for module '{report.module_name}' ({report.target})",
        "  source: ORFS synth-report / Yosys mapped cell area",
    ]
    if report.num_wires is not None or report.num_wire_bits is not None:
        lines.append(
            "  wires: "
            f"{_format_optional_int(report.num_wires)}"
            f" ({_format_optional_int(report.num_wire_bits)} bits)"
        )
    if report.num_public_wires is not None or report.num_public_wire_bits is not None:
        lines.append(
            "  public wires: "
            f"{_format_optional_int(report.num_public_wires)}"
            f" ({_format_optional_int(report.num_public_wire_bits)} bits)"
        )
    if report.num_ports is not None or report.num_port_bits is not None:
        lines.append(
            "  ports: "
            f"{_format_optional_int(report.num_ports)}"
            f" ({_format_optional_int(report.num_port_bits)} bits)"
        )
    lines.extend(
        [
            f"  cells: {report.total_cells}",
            f"  total mapped area: {report.total_area_um2:.3f} um^2",
        ]
    )
    if report.sequential_area_um2 is not None:
        suffix = "" if report.sequential_percent is None else f" ({report.sequential_percent:.2f}%)"
        lines.append(f"  sequential area: {report.sequential_area_um2:.3f} um^2{suffix}")
    lines.append(f"  macro area: {report.macro_area_um2:.3f} um^2 across {report.macro_cells} cells")
    lines.append(f"  stdcell area: {report.stdcell_area_um2:.3f} um^2 across {report.stdcell_cells} cells")
    if report.estimated_core_area_um2 is not None and report.utilization_percent is not None:
        lines.append(
            f"  estimated core area @ {report.utilization_percent:.2f}% util: {report.estimated_core_area_um2:.3f} um^2"
        )
    if report.cell_stats:
        lines.append("  top cell areas:")
        for cell in report.cell_stats[:8]:
            lines.append(f"    {cell.cell_type}: count={cell.count} area={cell.area_um2:.3f} um^2")
    return "\n".join(lines)


def _format_analytical_area_report(report: AnalyticalAreaReport) -> str:
    lines = [
        f"analytical area estimate for design '{report.design_name}' ({report.stage})",
        "  source: structural estimate from IR resources and component-library metadata",
        f"  total estimated area: {report.total_area_um2:.3f} um^2",
    ]
    for item in report.items:
        detail_bits: list[str] = []
        if item.count is not None:
            detail_bits.append(f"count={item.count}")
        if item.unit_area_um2 is not None:
            detail_bits.append(f"unit={item.unit_area_um2:.3f} um^2")
        detail_bits.append(f"total={item.total_area_um2:.3f} um^2")
        if item.source:
            detail_bits.append(f"source={item.source}")
        if item.detail:
            detail_bits.append(item.detail)
        lines.append(f"  {item.category} {item.label}: {', '.join(detail_bits)}")
    if report.warnings:
        lines.append("  warnings:")
        for warning in report.warnings:
            lines.append(f"    {warning}")
    return "\n".join(lines)


def _format_optional_int(value: int | None) -> str:
    return "?" if value is None else str(value)


def _rebase_path_tuple(values: tuple[str, ...], *, base_root: Path, out_root: Path) -> tuple[str, ...]:
    return tuple(_rebase_path_text(value, base_root=base_root, out_root=out_root) for value in values)


def _rebase_path_text(value: str, *, base_root: Path, out_root: Path) -> str:
    if not value or "$" in value:
        return value
    path = Path(value)
    if path.is_absolute():
        resolved = path.resolve()
    else:
        resolved = (base_root / path).resolve()
    try:
        return os.path.relpath(resolved, out_root)
    except ValueError:
        return str(resolved)


def _load_json_with_env(path: Path) -> object:
    return _expand_env_in_json(json.loads(path.read_text(encoding="utf-8")))


def _expand_env_in_json(value: object) -> object:
    if isinstance(value, str):
        return _expand_env_string(value)
    if isinstance(value, list):
        return [_expand_env_in_json(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env_in_json(item) for key, item in value.items()}
    return value


_ENV_REF_RE = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<plain>[A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_(]))"
)


def _expand_env_string(text: str) -> str:
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        name = match.group("braced") or match.group("plain")
        assert name is not None
        value = os.environ.get(name)
        if value is None:
            missing.append(name)
            return match.group(0)
        return value

    expanded = _ENV_REF_RE.sub(_replace, text)
    if missing:
        missing_text = ", ".join(sorted(dict.fromkeys(missing)))
        raise ValueError(f"undefined environment variable(s): {missing_text}")
    return expanded


def _format_executability_graph_json(graph: ExecutabilityGraph) -> str:
    payload = {
        "functional_units": list(graph.functional_units),
        "operations": list(graph.operations),
        "edges": [[source, target, {"ii": ii, "d": delay}] for source, target, ii, delay in graph.edges],
    }
    return json.dumps(payload, indent=2)


def _write_or_print_text(text: str, output_path: Path | None) -> None:
    rendered = f"{text}\n" if text and not text.endswith("\n") else text
    if output_path is None:
        if rendered:
            click.echo(rendered, nl=False)
        return
    output_path.write_text(rendered, encoding="utf-8")


def _selected_functions(module: object, requested: str | None) -> list[object]:
    functions = list(getattr(module, "functions", []))
    if requested is None:
        return functions
    selected = getattr(module, "get_function")(requested)
    if selected is None:
        raise CLIError(f"unknown function '{requested}'")
    return [selected]


def _select_function_for_run(module: object, requested: str | None) -> object:
    if requested is not None:
        selected = getattr(module, "get_function")(requested)
        if selected is None:
            raise CLIError(f"unknown function '{requested}'")
        return selected

    functions = list(getattr(module, "functions", []))
    if len(functions) == 1:
        return functions[0]
    main_function = getattr(module, "get_function")("main")
    if main_function is not None:
        return main_function
    raise CLIError("module contains multiple functions; pass --function")


def _format_cfg_summary(function: object) -> str:
    cfg = build_cfg(function)
    flow = control_flow(function)
    lines = [f"func {getattr(function, 'name')}"]
    for label in cfg.order:
        preds = ", ".join(sorted(flow.predecessors[label])) or "-"
        succs = ", ".join(sorted(flow.successors[label])) or "-"
        lines.append(f"  {label}: preds=[{preds}] succs=[{succs}]")
    return "\n".join(lines)


def _render_dfg_dot(function: object, requested_block: str | None, compact: bool = False) -> str:
    info = build_dfg(function)
    if requested_block is None:
        return to_dfg_dot(info, compact=compact)
    graph = info.blocks.get(requested_block)
    if graph is None:
        raise CLIError(f"unknown block '{requested_block}' in function '{getattr(function, 'name')}'")
    return to_basic_block_dfg_dot(graph, compact=compact)


def _format_dfg_summary(function: object, requested_block: str | None) -> str:
    info = build_dfg(function)
    lines = [f"func {getattr(function, 'name')}"]
    block_labels = [requested_block] if requested_block is not None else [block.label for block in function.blocks]
    for label in block_labels:
        graph = info.blocks.get(label)
        if graph is None:
            raise CLIError(f"unknown block '{label}' in function '{getattr(function, 'name')}'")
        lines.append(f"  block {label}: nodes={len(graph.nodes)} edges={len(graph.edges)}")
        for edge in graph.edges:
            lines.append(f"    {edge.source} -> {edge.target} [{edge.kind}:{edge.label}]")
    return "\n".join(lines)


def _format_cdfg_summary(function: object) -> str:
    cfg = build_cfg(function)
    dfg = build_dfg(function)
    control_edges = sum(len(cfg.successors[label]) for label in cfg.order)
    lines = [f"func {getattr(function, 'name')}: blocks={len(cfg.order)} control_edges={control_edges}"]
    for block in function.blocks:
        graph = dfg.blocks[block.label]
        lines.append(f"  block {block.label}: dfg_nodes={len(graph.nodes)} dfg_edges={len(graph.edges)}")
    return "\n".join(lines)


def _parse_run_argument_items(items: list[str]) -> dict[str, str]:
    arguments: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise CLIError(f"invalid --arg value {item!r}; expected name=value")
        name, value_text = item.split("=", 1)
        arguments[name.strip()] = value_text.strip()
    return arguments


def _parse_run_arguments(
    function: object,
    raw_arguments: dict[str, str],
) -> tuple[dict[str, int], dict[str, dict[str, object]]]:
    parameter_types = {
        getattr(parameter, "name"): normalize_type(getattr(parameter, "type", None))
        for parameter in getattr(function, "params", [])
    }
    scalar_arguments: dict[str, int] = {}
    array_arguments: dict[str, dict[str, object]] = {}

    for name, payload in raw_arguments.items():
        parameter_type = parameter_types.get(name)
        if isinstance(parameter_type, ArrayType):
            array_arguments[name] = _parse_array_argument(name, payload)
            continue
        scalar_arguments[name] = _parse_scalar_argument(name, payload)

    return scalar_arguments, array_arguments


def _parse_uhir_run_arguments(
    design: object,
    raw_arguments: dict[str, str],
) -> tuple[dict[str, int], dict[str, dict[str, object]]]:
    scalar_arguments: dict[str, int] = {}
    array_arguments: dict[str, dict[str, object]] = {}
    port_types = {
        getattr(port, "name"): _parse_uhir_port_type(getattr(port, "type"))
        for port in getattr(design, "inputs", [])
    }

    for name, payload in raw_arguments.items():
        parameter_type = port_types.get(name)
        if isinstance(parameter_type, ArrayType):
            array_arguments[name] = _parse_array_argument(name, payload)
            continue
        scalar_arguments[name] = _parse_scalar_argument(name, payload)

    return scalar_arguments, array_arguments


def _parse_scalar_argument(name: str, payload: str) -> int:
    try:
        return int(payload)
    except ValueError as exc:
        raise CLIError(
            f"invalid scalar argument for '{name}': {payload!r}; expected integer like --arg {name}=7"
        ) from exc


def _parse_array_argument(name: str, payload: str) -> dict[str, object]:
    element_type = "i32"
    values_text = payload

    if payload.startswith("["):
        close_index = payload.find("]")
        if close_index == -1:
            raise CLIError(
                f"invalid array argument for '{name}': {payload!r}; expected --arg {name}=[v1,v2,...][:type]"
            )
        values_text = payload[1:close_index]
        remainder = payload[close_index + 1 :].strip()
        if remainder:
            if not remainder.startswith(":"):
                raise CLIError(
                    f"invalid array argument for '{name}': {payload!r}; expected --arg {name}=[v1,v2,...][:type]"
                )
            element_type = remainder[1:].strip() or "i32"
    elif ":" in payload:
        values_text, element_type = payload.rsplit(":", 1)

    try:
        data = [] if not values_text.strip() else [int(part.strip()) for part in values_text.split(",")]
    except ValueError as exc:
        raise CLIError(
            f"invalid array argument for '{name}': {payload!r}; expected integers like --arg {name}=[1,2,3]:i32"
        ) from exc
    return {"data": data, "element_type": element_type.strip() or "i32"}


def _parse_uhir_port_type(type_text: str) -> object | None:
    text = str(type_text).strip()
    match = re.fullmatch(r"memref<\s*([^,\s>]+)\s*(?:,\s*(\d+)\s*)?>", text)
    if match is not None:
        element_text, extent_text = match.groups()
        return ArrayType(normalize_type(element_text), None if extent_text is None else int(extent_text))
    return normalize_type(text)


def _parse_scheduler_cli_kwargs(*, sgu_latency_max: str | None) -> dict[str, object]:
    scheduler_kwargs: dict[str, object] = {}
    if sgu_latency_max is not None:
        scheduler_kwargs["sgu_latency_max"] = _parse_sgu_latency_max_spec(sgu_latency_max)
    return scheduler_kwargs


def _parse_sgu_latency_max_spec(spec_text: str) -> dict[str, object]:
    text = spec_text.strip()
    if not text:
        raise CLIError("--sgu_latency_max must not be empty")
    if text.startswith("asap"):
        slack = 0
        remainder = text[4:]
        if remainder:
            if not remainder.startswith("+"):
                raise CLIError("--sgu_latency_max=asap only supports an optional non-negative '+slack' suffix")
            try:
                slack = int(remainder[1:])
            except ValueError as exc:
                raise CLIError("--sgu_latency_max=asap+<slack> requires one integer slack value") from exc
            if slack < 0:
                raise CLIError("--sgu_latency_max=asap+<slack> requires slack >= 0")
        return {"mode": "asap", "slack": slack}

    values: dict[str, int] = {}
    for item in text.split(","):
        entry = item.strip()
        if not entry:
            raise CLIError("--sgu_latency_max region list must not contain empty entries")
        if ":" not in entry:
            raise CLIError("--sgu_latency_max region list must use region:value entries")
        region_name, value_text = entry.split(":", 1)
        region_name = region_name.strip()
        value_text = value_text.strip()
        if not region_name:
            raise CLIError("--sgu_latency_max region list must use non-empty region names")
        try:
            value = int(value_text)
        except ValueError as exc:
            raise CLIError(f"--sgu_latency_max region '{region_name}' must map to an integer latency") from exc
        if value < 0:
            raise CLIError(f"--sgu_latency_max region '{region_name}' must use latency >= 0")
        values[region_name] = value
    return {"mode": "explicit", "values": values}


def _validate_run_invocation(
    function: object,
    scalar_arguments: dict[str, int],
    array_arguments: dict[str, dict[str, object]],
) -> None:
    function_name = getattr(function, "name", "<anon>")
    scalar_parameters: set[str] = set()
    array_parameters: set[str] = set()

    for parameter in getattr(function, "params", []):
        name = getattr(parameter, "name")
        parameter_type = normalize_type(getattr(parameter, "type", None))
        if isinstance(parameter_type, ArrayType):
            array_parameters.add(name)
        else:
            scalar_parameters.add(name)

    unexpected_scalars = sorted(name for name in scalar_arguments if name not in scalar_parameters | array_parameters)
    unexpected_arrays = sorted(name for name in array_arguments if name not in scalar_parameters | array_parameters)
    unexpected_arguments = sorted(set(unexpected_scalars) | set(unexpected_arrays))
    if unexpected_arguments:
        raise CLIError(f"unknown arguments for function '{function_name}': {', '.join(unexpected_arguments)}")

    missing_scalars = sorted(name for name in scalar_parameters if name not in scalar_arguments)
    if missing_scalars:
        raise CLIError(
            f"missing scalar arguments for function '{function_name}': "
            f"{', '.join(missing_scalars)}; pass --arg name=value"
        )

    missing_arrays = sorted(name for name in array_parameters if name not in array_arguments)
    if missing_arrays:
        raise CLIError(
            f"missing array arguments for function '{function_name}': "
            f"{', '.join(missing_arrays)}; pass --arg name=[v1,v2,...][:type]"
        )


def _validate_uhir_run_invocation(
    design: object,
    scalar_arguments: dict[str, int],
    array_arguments: dict[str, dict[str, object]],
) -> None:
    design_name = getattr(design, "name", "<anon>")
    scalar_parameters: set[str] = set()
    array_parameters: set[str] = set()

    for port in getattr(design, "inputs", []):
        name = getattr(port, "name")
        parameter_type = _parse_uhir_port_type(getattr(port, "type"))
        if isinstance(parameter_type, ArrayType):
            array_parameters.add(name)
        else:
            scalar_parameters.add(name)

    unexpected_scalars = sorted(name for name in scalar_arguments if name not in scalar_parameters | array_parameters)
    unexpected_arrays = sorted(name for name in array_arguments if name not in scalar_parameters | array_parameters)
    unexpected_arguments = sorted(set(unexpected_scalars) | set(unexpected_arrays))
    if unexpected_arguments:
        raise CLIError(f"unknown arguments for µhIR design '{design_name}': {', '.join(unexpected_arguments)}")

    missing_scalars = sorted(name for name in scalar_parameters if name not in scalar_arguments)
    if missing_scalars:
        raise CLIError(
            f"missing scalar arguments for µhIR design '{design_name}': "
            f"{', '.join(missing_scalars)}; pass --arg name=value"
        )

    missing_arrays = sorted(name for name in array_parameters if name not in array_arguments)
    if missing_arrays:
        raise CLIError(
            f"missing array arguments for µhIR design '{design_name}': "
            f"{', '.join(missing_arrays)}; pass --arg name=[v1,v2,...][:type]"
        )


def _emit_run_result(result: object) -> None:
    if getattr(result.state, "trace", None):
        for event in result.state.trace:
            block = "" if event.block is None else f"[{event.block}] "
            opcode = "" if event.opcode is None else f"{event.opcode} "
            detail = "" if event.detail is None else event.detail
            click.echo(f"{event.step}: {block}{opcode}{detail}".rstrip())
    for line in result.state.stdout:
        click.echo(line)
    if result.return_value is not None:
        click.echo(result.return_value)


def _validate_verilog_run_target(module: object, design_name: str) -> None:
    getter = getattr(module, "get_function", None)
    if callable(getter):
        if getter(design_name) is not None:
            return
    functions = getattr(module, "functions", None)
    if functions is not None:
        if any(getattr(function, "name", None) == design_name for function in functions):
            return
    raise CLIError(
        f"'run --backend=verilog' requires wrapped µglIR design '{design_name}' to match one callable µIR function"
    )


def _validate_uhir_run_target(module: object, design_name: str) -> None:
    getter = getattr(module, "get_function", None)
    if callable(getter):
        if getter(design_name) is not None:
            return
    functions = getattr(module, "functions", None)
    if functions is not None:
        if any(getattr(function, "name", None) == design_name for function in functions):
            return
    raise CLIError(
        f"'run --uhir=...' requires µhIR design '{design_name}' to match one callable µIR function"
    )


def _make_uhir_run_call_hook(design):
    design_name = getattr(design, "name", None)

    def call_hook(callee_name, callee, scalar_arguments, array_arguments, state):
        if callee_name != design_name:
            return None
        child_state = ExecutionState(
            memory=state.memory.borrow({name: str(spec["alias"]) for name, spec in array_arguments.items()}),
            trace_enabled=state.trace_enabled,
            trace=state.trace,
            stdout=state.stdout,
            steps=state.steps,
        )
        child_result = run_uhir(
            design,
            arguments=scalar_arguments,
            function_name=callee_name,
            trace=state.trace_enabled,
            state=child_state,
        )
        state.steps = child_state.steps
        return CallHookResult(return_value=child_result.return_value)

    return call_hook


def _make_verilog_run_call_hook(
    uglir_design,
    *,
    component_library=None,
    library_root: Path | None = None,
    vcd_path: Path | None = None,
):
    runner = VerilatorWrappedRunner(
        uglir_design,
        component_library=component_library,
        library_root=library_root,
        vcd_path=vcd_path,
    )
    target_name = uglir_design.name
    reports: list[dict[str, object]] = []

    def _hook(callee_name: str, callee: object, scalar_arguments: dict[str, int], array_arguments: dict[str, dict[str, object]], state) -> object | None:
        del callee
        if callee_name != target_name:
            return None
        arrays_by_alias: dict[str, list[int]] = {}
        supplied_slots: dict[int, str] = {}
        snapshot = state.memory.snapshot()
        for parameter_name, spec in array_arguments.items():
            alias = str(spec["alias"])
            if alias not in snapshot:
                raise CLIError(f"call argument '{alias}' for hardware-backed function '{callee_name}' is not bound in memory")
            slot_identity = id(state.memory.arrays[alias])
            previous = supplied_slots.get(slot_identity)
            if previous is not None:
                raise CLIError(
                    f"hardware-backed function '{callee_name}' arguments '{previous}' and '{parameter_name}' "
                    "alias the same host array, but its top-level wrapper uses separate memory windows"
                )
            supplied_slots[slot_identity] = parameter_name
            arrays_by_alias[parameter_name] = snapshot[alias]
        hook_result = runner.invoke(scalar_arguments, arrays_by_alias)
        report_outputs: dict[str, object] = {}
        if hook_result.return_value is not None:
            report_outputs["return"] = int(hook_result.return_value)
        for parameter_name, values in sorted(hook_result.updated_arrays.items()):
            report_outputs[parameter_name] = list(values)
        report: dict[str, object] = {
            "function": callee_name,
            "inputs": {name: int(value) for name, value in sorted(scalar_arguments.items())},
            "outputs": report_outputs,
        }
        if arrays_by_alias:
            report["inputs"] = {
                **report["inputs"],
                **{name: list(values) for name, values in sorted(arrays_by_alias.items())},
            }
        if hook_result.metadata:
            report.update(hook_result.metadata)
        reports.append(report)
        if hook_result.updated_arrays:
            alias_updates: dict[str, list[int]] = {}
            for parameter_name, values in hook_result.updated_arrays.items():
                spec = array_arguments.get(parameter_name)
                if spec is None:
                    continue
                alias_updates[str(spec["alias"])] = list(values)
            return type(hook_result)(
                return_value=hook_result.return_value,
                updated_arrays=alias_updates,
                stdout=hook_result.stdout,
                metadata=hook_result.metadata,
            )
        return hook_result

    setattr(_hook, "_uhls_cleanup", runner.close)
    setattr(_hook, "_uhls_reports", reports)
    return _hook


def _format_verilator_invocation_report(report: dict[str, object]) -> str:
    function_name = str(report.get("function", "<unknown>"))
    inputs = _format_report_mapping(report.get("inputs"))
    outputs = _format_report_mapping(report.get("outputs"))
    latency = report.get("latency_cycles")
    ii_cycles = report.get("ii_cycles")
    fragments = [f"{function_name} in: {inputs}", f"out: {outputs}"]
    if latency is not None:
        fragments.append(f"latency={latency}")
    if ii_cycles is not None:
        fragments.append(f"ii={ii_cycles}")
    vcd = report.get("vcd")
    if vcd:
        fragments.append(f"vcd={vcd}")
    return " ".join(fragments)


def _format_report_mapping(value: object) -> str:
    if not isinstance(value, dict) or not value:
        return "-"
    return ", ".join(f"{key}={_format_report_value(entry)}" for key, entry in sorted(value.items()))


def _format_report_value(value: object) -> str:
    if isinstance(value, list):
        return "[" + ",".join(str(item) for item in value) + "]"
    return str(value)


def _lookup_flat_sgu_scheduler(name: str | None, scheduler_kwargs: dict[str, object] | None = None) -> object:
    spec_text = "asap" if name is None else name.strip()
    effective_scheduler_kwargs = {} if scheduler_kwargs is None else dict(scheduler_kwargs)
    if _looks_like_external_python_symbol_spec(spec_text):
        return _load_external_flat_sgu_scheduler(spec_text, effective_scheduler_kwargs)
    try:
        return create_builtin_scheduler(spec_text, **effective_scheduler_kwargs)
    except ValueError as exc:
        supported = ", ".join(builtin_scheduler_names())
        raise CLIError(f"unknown flat SGU scheduler '{spec_text}'; expected one of: {supported} or /path/to/scheduler.py:Symbol") from exc


def _lookup_operation_binder(name: str | None, binder_kwargs: dict[str, object] | None = None) -> object:
    spec_text = "left_edge" if name is None else name.strip()
    effective_binder_kwargs = {} if binder_kwargs is None else dict(binder_kwargs)
    try:
        return create_builtin_binder(spec_text, **effective_binder_kwargs)
    except ValueError as exc:
        supported = ", ".join(builtin_binder_names())
        raise CLIError(f"unknown operation binder '{spec_text}'; expected one of: {supported}") from exc


def _lookup_gopt_pass(name: str, pass_args: tuple[str, ...] = ()) -> object:
    if _looks_like_external_python_symbol_spec(name):
        return _load_external_gopt_pass(name, pass_args)
    normalized = name.strip().lower().replace("-", "_")
    try:
        return _gopt_specs_by_cli_name()[normalized].factory()
    except KeyError as exc:
        supported = ", ".join(builtin_gopt_pass_names())
        raise CLIError(f"unknown graph optimization pass '{name}'; expected one of: {supported}") from exc


def _lookup_opt_pass(name: str, pass_args: tuple[str, ...] = ()) -> object:
    if _looks_like_external_python_symbol_spec(name):
        return _load_external_opt_pass(name, pass_args)
    normalized = name.strip().lower().replace("-", "_")
    try:
        return _opt_specs_by_cli_name()[normalized].factory()
    except KeyError as exc:
        supported = sorted(set(_opt_specs_by_cli_name()) | set(_OPT_PIPELINE_ALIASES))
        raise CLIError(f"unknown optimization pass '{name}'; expected one of: {', '.join(supported)}") from exc


def _expand_opt_pipeline_names(passes: str) -> list[str]:
    expanded: list[str] = []
    for name in passes.split(","):
        stripped = name.strip()
        if not stripped:
            continue
        expanded.extend(_expand_opt_pipeline_name(stripped, seen=()))
    return expanded


def _expand_opt_pipeline_name(name: str, *, seen: tuple[str, ...]) -> list[str]:
    if _looks_like_external_python_symbol_spec(name):
        return [name]
    normalized = name.strip().lower().replace("-", "_")
    alias_pipeline = _OPT_PIPELINE_ALIASES.get(normalized)
    if alias_pipeline is None:
        return [name]
    if normalized in seen:
        cycle = " -> ".join((*seen, normalized))
        raise CLIError(f"optimization pipeline alias cycle detected: {cycle}")
    expanded: list[str] = []
    for alias_name in alias_pipeline:
        expanded.extend(_expand_opt_pipeline_name(alias_name, seen=(*seen, normalized)))
    return expanded


def _looks_like_external_python_symbol_spec(name: str) -> bool:
    head = name.strip().split(":", 1)[0].strip()
    return head.endswith(".py")


def _load_external_flat_sgu_scheduler(spec_text: str, scheduler_kwargs: dict[str, object] | None = None) -> object:
    path_text, symbol_name = _split_external_symbol_spec(
        spec_text,
        kind="flat SGU scheduler",
        syntax="/path/to/scheduler.py:Symbol",
    )
    module_path = Path(path_text).expanduser()
    if not module_path.is_absolute():
        module_path = Path.cwd() / module_path
    module_path = module_path.resolve()
    if not module_path.is_file():
        raise CLIError(f"external flat SGU scheduler file does not exist: '{module_path}'")

    module = _load_external_python_module(module_path, _external_python_module_name("sched", module_path), "flat SGU scheduler")
    try:
        target = getattr(module, symbol_name)
    except AttributeError as exc:
        raise CLIError(f"external flat SGU scheduler '{spec_text}' is missing symbol '{symbol_name}'") from exc
    return _materialize_external_flat_sgu_scheduler(target, spec_text, {} if scheduler_kwargs is None else scheduler_kwargs)


def _load_external_opt_pass(spec_text: str, pass_args: tuple[str, ...] = ()) -> object:
    path_text, symbol_name = _split_external_symbol_spec(
        spec_text,
        kind="external optimization pass",
        syntax="/path/to/pass.py:Symbol",
    )
    module_path = Path(path_text).expanduser()
    if not module_path.is_absolute():
        module_path = Path.cwd() / module_path
    module_path = module_path.resolve()
    if not module_path.is_file():
        module_path = _remap_legacy_external_opt_path(module_path)
    if not module_path.is_file():
        raise CLIError(f"external optimization pass file does not exist: '{module_path}'")

    module = _load_external_python_module(
        module_path,
        _external_python_module_name("opt", module_path),
        "optimization pass",
    )
    try:
        target = getattr(module, symbol_name)
    except AttributeError as exc:
        raise CLIError(
            f"external optimization pass '{spec_text}' is missing symbol '{symbol_name}'"
        ) from exc
    return _materialize_external_opt_pass(target, spec_text, pass_args)


def _load_external_gopt_pass(spec_text: str, pass_args: tuple[str, ...] = ()) -> object:
    path_text, symbol_name = _split_external_symbol_spec(
        spec_text,
        kind="external graph optimization pass",
        syntax="/path/to/pass.py:Symbol",
    )
    module_path = Path(path_text).expanduser()
    if not module_path.is_absolute():
        module_path = Path.cwd() / module_path
    module_path = module_path.resolve()
    if not module_path.is_file():
        raise CLIError(f"external graph optimization pass file does not exist: '{module_path}'")

    module = _load_external_python_module(
        module_path,
        _external_python_module_name("gopt", module_path),
        "graph optimization pass",
    )
    try:
        target = getattr(module, symbol_name)
    except AttributeError as exc:
        raise CLIError(
            f"external graph optimization pass '{spec_text}' is missing symbol '{symbol_name}'"
        ) from exc
    return _materialize_external_gopt_pass(target, spec_text, pass_args)


def _split_external_symbol_spec(spec_text: str, *, kind: str, syntax: str) -> tuple[str, str]:
    raw = spec_text.strip()
    if ":" not in raw:
        raise CLIError(f"{kind} '{spec_text}' must use '{syntax}'")
    path_text, symbol_name = raw.rsplit(":", 1)
    if not path_text.strip() or not symbol_name.strip():
        raise CLIError(f"{kind} '{spec_text}' must use '{syntax}'")
    return path_text.strip(), symbol_name.strip()


def _remap_legacy_external_opt_path(module_path: Path) -> Path:
    path_text = str(module_path)
    legacy_rewrites = (
        ("/src/uhls/passes/", "/src/uhls/middleend/passes/"),
        ("/src/uhls/ir/", "/src/uhls/middleend/uir/"),
    )
    for old, new in legacy_rewrites:
        if old in path_text:
            return Path(path_text.replace(old, new))
    return module_path


def _external_python_module_name(kind: str, path: Path) -> str:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:12]
    stem = "".join(char if char.isalnum() or char == "_" else "_" for char in path.stem)
    return f"uhls_external_{kind}_{stem}_{digest}"


def _load_external_python_module(module_path: Path, module_name: str, kind: str) -> object:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise CLIError(f"could not load external {kind} module from '{module_path}'")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise CLIError(f"failed to import external {kind} module '{module_path}': {exc}") from exc
    return module


def _materialize_external_flat_sgu_scheduler(target: object, spec_text: str, scheduler_kwargs: dict[str, object]) -> object:
    if isinstance(target, type):
        return _instantiate_external_flat_sgu_scheduler_class(target, spec_text, scheduler_kwargs)
    if hasattr(target, "schedule_sgu"):
        if scheduler_kwargs:
            raise CLIError(
                f"external flat SGU scheduler '{spec_text}' is already instantiated and cannot consume scheduler arguments"
            )
        return target
    if callable(target):
        return _materialize_external_flat_sgu_scheduler_callable(target, spec_text, scheduler_kwargs)
    raise CLIError(
        f"external flat SGU scheduler '{spec_text}' must resolve to a scheduler object, callable, or no-arg scheduler class"
    )


def _instantiate_external_flat_sgu_scheduler_class(target: type, spec_text: str, scheduler_kwargs: dict[str, object]) -> object:
    try:
        params = list(signature(target).parameters.values())
    except (TypeError, ValueError):
        params = []

    positional = [
        param
        for param in params
        if param.kind in {InspectParameter.POSITIONAL_ONLY, InspectParameter.POSITIONAL_OR_KEYWORD}
    ]
    required = [param for param in positional if param.default is InspectParameter.empty]
    try:
        if scheduler_kwargs:
            try:
                instance = target(**scheduler_kwargs)
            except TypeError:
                if len(required) <= 1 and len(positional) <= 1:
                    instance = target(scheduler_kwargs)
                else:
                    raise
        elif not required:
            instance = target()
        elif len(required) <= 1 and len(positional) <= 1:
            instance = target(())
        else:
            raise CLIError(
                f"external flat SGU scheduler '{spec_text}' must be instantiable with no arguments, one scheduler_args tuple/dict, or keyword scheduler arguments"
            )
    except TypeError as exc:
        raise CLIError(
            f"external flat SGU scheduler '{spec_text}' must be instantiable with no arguments, one scheduler_args tuple/dict, or keyword scheduler arguments"
        ) from exc
    if hasattr(instance, "schedule_sgu"):
        return instance
    raise CLIError(f"external flat SGU scheduler '{spec_text}' class must provide schedule_sgu(region)")


def _materialize_external_flat_sgu_scheduler_callable(
    target: Callable[..., object],
    spec_text: str,
    scheduler_kwargs: dict[str, object],
) -> object:
    try:
        params = list(signature(target).parameters.values())
    except (TypeError, ValueError):
        if scheduler_kwargs:
            raise CLIError(
                f"external flat SGU scheduler '{spec_text}' with scheduler arguments must be a class or keyword-accepting factory"
            )
        return CallableSGUScheduler(target)  # type: ignore[arg-type]

    positional = [
        param
        for param in params
        if param.kind in {InspectParameter.POSITIONAL_ONLY, InspectParameter.POSITIONAL_OR_KEYWORD}
    ]
    required = [param for param in positional if param.default is InspectParameter.empty]
    if scheduler_kwargs:
        keyword_capable = any(param.kind == InspectParameter.VAR_KEYWORD for param in params) or all(
            key in {param.name for param in params if param.kind in {InspectParameter.KEYWORD_ONLY, InspectParameter.POSITIONAL_OR_KEYWORD}}
            for key in scheduler_kwargs
        )
        if keyword_capable:
            try:
                produced = target(**scheduler_kwargs)
            except TypeError as exc:
                raise CLIError(
                    f"external flat SGU scheduler factory '{spec_text}' could not be called with scheduler arguments"
                ) from exc
            return _materialize_external_flat_sgu_scheduler(produced, spec_text, {})
        raise CLIError(
            f"external flat SGU scheduler '{spec_text}' with scheduler arguments must be a class or keyword-accepting factory"
        )
    if len(required) <= 1 and len(positional) <= 1:
        if len(positional) == 1:
            return CallableSGUScheduler(target)  # type: ignore[arg-type]
        try:
            produced = target()
        except TypeError as exc:
            raise CLIError(
                f"external flat SGU scheduler factory '{spec_text}' could not be called with no arguments"
            ) from exc
        return _materialize_external_flat_sgu_scheduler(produced, spec_text)
    raise CLIError(
        f"external flat SGU scheduler '{spec_text}' must be a schedule_sgu(region) callable or no-arg factory"
    )


def _materialize_external_opt_pass(target: object, spec_text: str, pass_args: tuple[str, ...]) -> object:
    if isinstance(target, type):
        return _instantiate_external_pass_class(target, spec_text, pass_args)
    if hasattr(target, "run"):
        return target if hasattr(target, "name") else _NamedPassAdapter(spec_text, target)
    if callable(target):
        materialized = _maybe_call_external_pass_factory(target, spec_text, pass_args)
        return materialized
    raise CLIError(
        f"external optimization pass '{spec_text}' must resolve to a pass object, callable, or no-arg pass class"
    )


def _materialize_external_gopt_pass(target: object, spec_text: str, pass_args: tuple[str, ...]) -> object:
    if isinstance(target, type):
        return _instantiate_external_gopt_pass_class(target, spec_text, pass_args)
    if hasattr(target, "run"):
        return target if hasattr(target, "name") else _NamedPassAdapter(spec_text, target)
    if callable(target):
        return _maybe_call_external_gopt_pass_factory(target, spec_text, pass_args)
    raise CLIError(
        f"external graph optimization pass '{spec_text}' must resolve to a pass object, callable, or no-arg pass class"
    )


def _instantiate_external_pass_class(target: type, spec_text: str, pass_args: tuple[str, ...]) -> object:
    try:
        params = list(signature(target).parameters.values())
    except (TypeError, ValueError):
        params = []

    positional = [
        param
        for param in params
        if param.kind in {InspectParameter.POSITIONAL_ONLY, InspectParameter.POSITIONAL_OR_KEYWORD}
    ]
    required = [param for param in positional if param.default is InspectParameter.empty]
    try:
        if not required and not positional:
            instance = target()
            return instance if hasattr(instance, "name") else _NamedPassAdapter(spec_text, instance)
        if len(required) <= 1 and len(positional) <= 1:
            instance = target(tuple(pass_args))
            return instance if hasattr(instance, "name") else _NamedPassAdapter(spec_text, instance)
    except TypeError as exc:
        raise CLIError(
            f"external optimization pass '{spec_text}' must be instantiable with no arguments or one pass_args tuple"
        ) from exc
    raise CLIError(
        f"external optimization pass '{spec_text}' must be instantiable with no arguments or one pass_args tuple"
    )


def _instantiate_external_gopt_pass_class(target: type, spec_text: str, pass_args: tuple[str, ...]) -> object:
    try:
        params = list(signature(target).parameters.values())
    except (TypeError, ValueError):
        params = []

    positional = [
        param
        for param in params
        if param.kind in {InspectParameter.POSITIONAL_ONLY, InspectParameter.POSITIONAL_OR_KEYWORD}
    ]
    required = [param for param in positional if param.default is InspectParameter.empty]
    try:
        if not required and not positional:
            instance = target()
            return instance if hasattr(instance, "name") else _NamedPassAdapter(spec_text, instance)
        if len(required) <= 1 and len(positional) <= 1:
            instance = target(tuple(pass_args))
            return instance if hasattr(instance, "name") else _NamedPassAdapter(spec_text, instance)
    except TypeError as exc:
        raise CLIError(
            f"external graph optimization pass '{spec_text}' must be instantiable with no arguments or one pass_args tuple"
        ) from exc
    raise CLIError(
        f"external graph optimization pass '{spec_text}' must be instantiable with no arguments or one pass_args tuple"
    )


def _maybe_call_external_pass_factory(
    target: Callable[..., object], spec_text: str, pass_args: tuple[str, ...]
) -> object:
    try:
        params = list(signature(target).parameters.values())
    except (TypeError, ValueError):
        return target

    positional = [
        param
        for param in params
        if param.kind in {InspectParameter.POSITIONAL_ONLY, InspectParameter.POSITIONAL_OR_KEYWORD}
    ]
    required = [param for param in positional if param.default is InspectParameter.empty]
    if required or positional:
        return target

    try:
        produced = target()
    except TypeError as exc:
        raise CLIError(
            f"external optimization pass factory '{spec_text}' could not be called with no arguments"
        ) from exc
    if callable(produced) or hasattr(produced, "run"):
        return produced
    raise CLIError(
        f"external optimization pass factory '{spec_text}' must return a pass object or callable"
    )


def _maybe_call_external_gopt_pass_factory(
    target: Callable[..., object], spec_text: str, pass_args: tuple[str, ...]
) -> object:
    try:
        params = list(signature(target).parameters.values())
    except (TypeError, ValueError):
        return target

    positional = [
        param
        for param in params
        if param.kind in {InspectParameter.POSITIONAL_ONLY, InspectParameter.POSITIONAL_OR_KEYWORD}
    ]
    required = [param for param in positional if param.default is InspectParameter.empty]
    if required or positional:
        return target

    try:
        produced = target()
    except TypeError as exc:
        raise CLIError(
            f"external graph optimization pass factory '{spec_text}' could not be called with no arguments"
        ) from exc
    if callable(produced) or hasattr(produced, "run"):
        return produced
    raise CLIError(
        f"external graph optimization pass factory '{spec_text}' must return a pass object or callable"
    )


def _invoke_external_pass_run(delegate: object, ir: object, context: PassContext) -> object:
    run = getattr(delegate, "run", None)
    if not callable(run):
        raise TypeError(f"unsupported external pass object {delegate!r}")
    params = list(signature(run).parameters.values())
    positional = [
        param
        for param in params
        if param.kind in {InspectParameter.POSITIONAL_ONLY, InspectParameter.POSITIONAL_OR_KEYWORD}
    ]
    required = [param for param in positional if param.default is InspectParameter.empty]
    if len(required) <= 1 and len(positional) <= 1:
        return run(ir)
    if len(required) <= 2 and len(positional) <= 2:
        return run(ir, context)
    if len(required) <= 3 and len(positional) <= 3:
        return run(ir, context, context.pass_args)
    raise TypeError(
        f"external pass object '{type(delegate).__name__}' must expose run(ir), run(ir, context), or run(ir, context, pass_args)"
    )
