"""Finite two-input/output acceptance cases, independent of interpreter results.

Parent actions are unrolled; only the child retains a loop. Counts below describe
accepted prefixes, not eventual operation totals in the written program. The
interpreter executes committed IR operations, so none of these are clock traces.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


FIXTURE = Path(__file__).with_name("joiner.uir")
MASK = 0xFFFFFFFF
SENTINELS = (0xC0FFEE00, 0xC0FFEE01, 0xC0FFEE02, 0xC0FFEE03)
PAYLOADS = (
    ((7, 3, 11, 5), (2, 13, 17, 19)),
    ((0xFFFFFFFF, 0, 0xFFFFFFF0, 0x80000000), (2, 1, 0x30, 0x80000001)),
    ((23, 5, 89, 11), (11, 89, 5, 23)),
)
Action = tuple[str, int]


def paired(count: int, *, reverse: bool = False) -> tuple[Action, ...]:
    inputs = ("B", "A") if reverse else ("A", "B")
    return tuple((port, index) for index in range(count) for port in (*inputs, "C"))


@dataclass(frozen=True)
class AcceptedPrefix:
    """Pushes/pops are ordered A/B/C; loads are ordered left/right."""

    pushes: tuple[int, int, int]
    pops: tuple[int, int, int]
    loads: tuple[int, int]

    @property
    def stores(self) -> int:
        return self.pops[2]

    @property
    def occupancy(self) -> tuple[int, int, int]:
        return tuple(push - pop for push, pop in zip(self.pushes, self.pops))


@dataclass(frozen=True)
class JoinCase:
    name: str
    bound: int
    actions: tuple[Action, ...]
    depths: tuple[int, int, int]
    accepted: AcceptedPrefix
    failure: str | None = None
    arithmetic: str = "add"

    @property
    def expected_completion(self) -> bool:
        return self.failure is None

    @property
    def intended_counts(self) -> tuple[int, int, int]:
        return tuple(sum(port == name for port, _ in self.actions) for name in ("A", "B", "C"))

    @property
    def source(self) -> str:
        child = FIXTURE.read_text(encoding="utf-8")
        for marker in ("lt index, 4:u32", "ret 4:u32", "value:u32 = add a, b"):
            if child.count(marker) != 1:
                raise ValueError(f"joiner fixture no longer has canonical marker {marker!r}")
        child = child.replace("lt index, 4:u32", f"lt index, {self.bound}:u32")
        child = child.replace("ret 4:u32", f"ret {self.bound}:u32")
        child = child.replace("value:u32 = add a, b", f"value:u32 = {self.arithmetic} a, b")
        lines = ["func stream_join(left:u32[4], right:u32[4], destination:u32[4]) -> u32"]
        lines.extend(f"local {port}:stream<u32> depth={depth}"
                     for port, depth in zip(("A", "B", "C"), self.depths))
        lines.extend(("", "block entry:", "    worker:task<u32> = fork joiner(A, B, C)"))
        for port, index in self.actions:
            if port in {"A", "B"}:
                array = "left" if port == "A" else "right"
                lines.extend((f"    {port}{index}:u32 = load {array}[{index}:u32]",
                              f"    push {port}, {port}{index}"))
            else:
                lines.extend((f"    C{index}:u32 = pop C",
                              f"    store destination[{index}:u32], C{index}"))
        lines.extend(("    result:u32 = join worker", "    ret result", "", child))
        return "\n".join(lines)

    def output_values(self, left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
        if len(left) != 4 or len(right) != 4:
            raise ValueError("stream_join uses two four-word input arrays")
        return tuple(((a + b) if self.arithmetic == "add" else (a - b)) & MASK
                     for a, b in zip(left[:self.bound], right[:self.bound]))


def cases() -> dict[str, JoinCase]:
    complete = lambda n: AcceptedPrefix((n, n, n), (n, n, n), (n, n))
    result = {
        name: JoinCase(name, n, paired(n), (1, 1, 1), complete(n))
        for name, n in (("zero", 0), ("one", 1), ("four", 4))
    }
    result["reversed"] = JoinCase("reversed", 4, paired(4, reverse=True), (1, 1, 1), complete(4))
    result["underfed_b"] = JoinCase(
        "underfed_b", 4, paired(3) + (("A", 3), ("C", 3)), (1, 1, 1),
        AcceptedPrefix((4, 3, 3), (4, 3, 3), (4, 3)), "underfed_b")
    # B1 cannot be accepted until the child gets A0; A0 is later in this
    # parent's source order. Raising B alone to depth two removes that cycle.
    ordered = (("B", 0), ("B", 1), ("A", 0), ("A", 1), ("C", 0), ("C", 1)) + paired(4)[6:]
    result["input_order"] = JoinCase(
        "input_order", 4, ordered, (1, 1, 1),
        AcceptedPrefix((0, 1, 0), (0, 0, 0), (0, 2)), "input_order")
    result["input_depth_repair"] = JoinCase("input_depth_repair", 4, ordered, (1, 2, 1), complete(4))
    # The second child output cannot retire while this parent keeps feeding.
    # A2/B2 remain queued; A3 was loaded but its push cannot be accepted.
    batched = tuple((port, index) for index in range(4) for port in ("A", "B"))
    batched += tuple(("C", index) for index in range(4))
    result["output_full"] = JoinCase(
        "output_full", 4, batched, (1, 1, 1),
        AcceptedPrefix((3, 3, 1), (2, 2, 0), (4, 3)), "output_full")
    result["output_depth_repair"] = JoinCase("output_depth_repair", 4, batched, (1, 1, 4), complete(4))
    # Same communication, asymmetric arithmetic: endpoint swaps must change
    # the observed words even when addition would hide such a wiring defect.
    result["subtract"] = JoinCase("subtract", 4, paired(4), (1, 1, 1), complete(4), arithmetic="sub")
    return result
