"""Physical instance traversal for implementation-side structural consumers."""

from __future__ import annotations

from dataclasses import replace

from uhls.backend.hls.lib import parse_component_spec
from uhls.backend.hls.uglir.model import UGLIRDesign, UGLIRMux, UGLIRResource, generated_module_catalog


def collect_physical_uglir_contents(
    design: UGLIRDesign,
) -> tuple[tuple[UGLIRResource, ...], tuple[UGLIRMux, ...]]:
    """Expand generated instances into reachable physical resources and muxes.

    Definitions are not hardware on their own. Each generated instantiation
    contributes its own contents, including when a definition is reused. Leaf
    resource names use HDL hierarchy paths so macro placement retains distinct
    physical identities. The input designs and their wiring remain unchanged.
    """
    catalog = generated_module_catalog(design)
    resources: list[UGLIRResource] = []
    muxes: list[UGLIRMux] = []

    def visit(module: UGLIRDesign, prefix: str, active: tuple[str, ...]) -> None:
        if module.name in active:
            raise ValueError(f"cyclic generated module instantiation: {' -> '.join((*active, module.name))}")
        active = (*active, module.name)
        muxes.extend(module.muxes)
        for resource in module.resources:
            path = f"{prefix}{resource.id}"
            if resource.kind == "inst":
                module_name, parameters = parse_component_spec(resource.value)
                child = catalog.get(module_name)
                if child is not None:
                    if parameters:
                        raise ValueError(f"generated instance '{path}' cannot override parameters of module '{module_name}'")
                    visit(child, f"{path}/", active)
                    continue
            resources.append(resource if not prefix else replace(resource, id=path))

    visit(design, "", ())
    return tuple(resources), tuple(muxes)
