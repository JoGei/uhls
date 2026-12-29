"""Bounded stream-loop regression definitions, independent of synthesis support.

All variants retain the same canonical child loop and four scalar parameters.
They vary its literal bound, the number of parent pushes, or join placement.
Expected values describe accepted FIFO payloads, not hardware edge timing or
a proof result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


FIXTURE = Path(__file__).with_name("consumer_loop.uir")
PARAMETERS = ("a", "b", "c", "d")


@dataclass(frozen=True)
class LoopCase:
    name: str
    source: str
    bound: int
    push_count: int
    failure: str | None = None

    @property
    def expected_completion(self) -> bool:
        return self.failure is None and self.push_count == self.bound

    @property
    def expected_push_count(self) -> int:
        return 0 if self.failure == "early_join" else self.push_count

    @property
    def expected_pop_count(self) -> int:
        # The underfed case accepts every provided token, then blocks on pop.
        return min(self.expected_push_count, self.bound)

    def expected_values(self, values: Sequence[int]) -> tuple[int, ...]:
        if len(values) != len(PARAMETERS):
            raise ValueError("consumer_loop requires four scalar payload arguments")
        return tuple(int(value) & 0xFFFFFFFF for value in values[:self.expected_push_count])

    def expected_result(self, values: Sequence[int]) -> int | None:
        payloads = self.expected_values(values)
        return sum(payloads) & 0xFFFFFFFF if self.expected_completion else None


def cases() -> dict[str, LoopCase]:
    """Return 0/1/4-token successes plus underfed and early-join deadlocks."""
    original = FIXTURE.read_text(encoding="utf-8")
    bound_line = "    keep:i1 = lt index, 4:u32\n"
    pushes = [f"    push q, {parameter}\n" for parameter in PARAMETERS]
    fork_line = "    worker:task<u32> = fork consume(q)\n"
    join_line = "    result:u32 = join worker\n"
    # Fail explicitly if the canonical source changes rather than silently
    # deriving a variant with the wrong number of communication operations.
    if any(original.count(line) != 1 for line in (bound_line, fork_line, join_line, *pushes)):
        raise ValueError("consumer_loop fixture no longer matches its bounded variant definitions")
    variants = {}
    for name, bound, push_count, failure in (
        ("zero", 0, 0, None), ("one", 1, 1, None), ("four", 4, 4, None),
        ("underfed", 4, 3, "underfed"), ("early_join", 4, 4, "early_join"),
    ):
        source = original.replace(bound_line, f"    keep:i1 = lt index, {bound}:u32\n")
        for line in pushes[push_count:]:
            source = source.replace(line, "")
        if failure == "early_join":
            source = source.replace(join_line, "").replace(fork_line, fork_line + join_line)
        variants[name] = LoopCase(name, source, bound, push_count, failure)
    return variants
