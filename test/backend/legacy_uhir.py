"""Fixtures for compatibility with pre-modular sequencing artifacts."""

from uhls.backend.hls.uhir import UHIRDesign
from uhls.backend.hls import seq
from uhls.middleend.passes.analyze import detect_loops


def lower_legacy_seq_fixture(module, top=None) -> UHIRDesign:
    """Build historical loop artifacts explicitly for compatibility tests.

    Retained loops have different activation/state semantics, so removing an
    interface marker cannot turn their new regions into an old static graph.
    Only these fixture builders select the preserved historical construction;
    normal source compilation always uses the modular representation.
    """
    class LegacyLoopFixtureLowerer(seq._SeqLowerer):
        def _lower_function(self, function):
            if detect_loops(function):
                return self._lower_function_legacy(function)
            return super()._lower_function(function)

    root = seq._select_top_function(module, top)
    reachable = seq._reachable_functions(module, root)
    graph = LegacyLoopFixtureLowerer(
        module=module, reachable=reachable,
        external_callees=seq._reachable_external_callees(module, reachable), top=root,
    ).lower()
    return as_legacy_seq_artifact(seq._sequencing_graph_to_uhir(graph))


def as_legacy_seq_artifact(design: UHIRDesign) -> UHIRDesign:
    """Represent an old artifact without the new callable-interface marker.

    Historical scheduler/binder/glue tests intentionally exercise static loop,
    memory and flattening behavior. Their source snippets are compact fixture
    builders, not tests of the new source-compilation default. Remove the source
    marker and call-barrier control edges that old saved artifacts lack, while
    retaining every operation, data/memory dependency and assertion. New source
    designs must retain those interfaces and ordering barriers, and diagnose
    constructs outside the modular profile; product code must never use this
    compatibility conversion as a fallback.
    """
    if design.stage != "seq":
        raise ValueError("legacy fixture conversion requires seq-stage input")
    for region in design.regions:
        calls = {node.id for node in region.nodes if node.opcode == "call"}
        region.edges = [
            edge for edge in region.edges
            if not (edge.kind == "control" and (edge.source in calls or edge.target in calls))
        ]
        for node in region.nodes:
            if node.opcode == "nop" and node.attributes.get("role") == "source":
                node.attributes.pop("interface", None)
    return design
