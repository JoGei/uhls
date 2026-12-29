"""Independent expectations for concurrent retained memory/stream loops."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


FIXTURE = Path(__file__).with_name("memory_loop.uir")
PAYLOADS = ((7, 3, 11, 5), (5, 11, 3, 7),
            (0xFFFFFFFF, 2, 0xFFFFFFF0, 17), (0, 0, 0, 0))


@dataclass(frozen=True)
class MemoryLoopCase:
    name: str
    source: str
    producer_bound: int
    bound: int
    failure: str | None = None

    @property
    def push_count(self) -> int:
        return self.producer_bound

    @property
    def expected_completion(self) -> bool:
        return self.failure is None and self.producer_bound == self.bound

    @property
    def expected_push_count(self) -> int:
        return 0 if self.failure == "early_join" else self.producer_bound

    @property
    def expected_pop_count(self) -> int:
        return min(self.expected_push_count, self.bound)

    @property
    def expected_load_count(self) -> int:
        return self.expected_push_count

    def expected_values(self, values: Sequence[int]) -> tuple[int, ...]:
        if len(values) != 4:
            raise ValueError("memory_loop requires four memory words")
        return tuple(int(value) & 0xFFFFFFFF for value in values[:self.expected_push_count])

    def expected_result(self, values: Sequence[int]) -> int | None:
        return sum(self.expected_values(values)) & 0xFFFFFFFF if self.expected_completion else None


def cases() -> dict[str, MemoryLoopCase]:
    original = FIXTURE.read_text(encoding="utf-8")
    bound_line = "    keep:i1 = lt index, 4:u32\n"
    fork_line = "    worker:task<u32> = fork consume(q)\n"
    join_line = "    result:u32 = join worker\n"
    if original.count(bound_line) != 2 or any(original.count(line) != 1 for line in (fork_line, join_line)):
        raise ValueError("memory_loop fixture no longer matches its bounded variants")
    variants = {}
    for name, producer_bound, bound, failure in (
        ("zero", 0, 0, None), ("one", 1, 1, None), ("four", 4, 4, None),
        ("underfed", 3, 4, "underfed"), ("early_join", 4, 4, "early_join"),
    ):
        parent, child = original.split("func consume", 1)
        parent = parent.replace(bound_line, f"    keep:i1 = lt index, {producer_bound}:u32\n")
        child = child.replace(bound_line, f"    keep:i1 = lt index, {bound}:u32\n")
        if failure == "early_join":
            parent = parent.replace(join_line, "").replace(fork_line, fork_line + join_line)
        variants[name] = MemoryLoopCase(name, parent + "func consume" + child,
                                       producer_bound, bound, failure)
    return variants
