"""Stable source edits and bounded exact-scalar comparison summaries."""

from __future__ import annotations

import hashlib
import math
import operator
from dataclasses import dataclass, field
from typing import Optional

Op = str
Scalar = int | float | str | bytes | bool
Sample = tuple[Scalar, Scalar, Optional[str]]

OPERATORS = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
    "==": operator.eq, "!=": operator.ne,
}
ORDERED = frozenset({"<", "<=", ">", ">="})


def stable_id(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        data = part.encode("utf-8", "surrogatepass")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()[:32]


@dataclass(frozen=True)
class Bounds:
    lower: int | None
    upper: int | None

    def contains(self, value: int) -> bool:
        return (self.lower is None or self.lower <= value) and (
            self.upper is None or value <= self.upper
        )


@dataclass
class Observation:
    hits: int = 0
    unknown: bool = False
    integers: bool = True
    nearest_below: int | None = None
    nearest_above: int | None = None
    samples: dict[int, Sample] = field(default_factory=dict)

    def add(self, left: object, right: object, test: str | None) -> None:
        self.hits += 1
        kind = type(left)
        if kind is not type(right) or kind not in (int, float, str, bytes):
            self.unknown = True
            return
        if kind is float and not (math.isfinite(left) and math.isfinite(right)):
            self.unknown = True
            return
        if kind is not int:
            self.integers = False
        relation = (left > right) - (left < right)
        if kind is int:
            delta = left - right
            if delta < 0 and (self.nearest_below is None or delta > self.nearest_below):
                self.nearest_below = delta
            if delta > 0 and (self.nearest_above is None or delta < self.nearest_above):
                self.nearest_above = delta
        current = self.samples.get(relation)
        if current is None or (current[2] is None and test is not None):
            self.samples[relation] = (left, right, test)

    def infection(self, old: Op, new: Op, shift: int = 0) -> Sample | None:
        for left, right, test in self.samples.values():
            if shift and (type(left) is not int or type(right) is not int):
                continue
            effective_right = right + shift if shift else right
            if OPERATORS[old](left, right) != OPERATORS[new](left, effective_right):
                return left, right, test
        return None


def interval(summary: Observation, op: Op, boundary: int) -> Bounds | None:
    if not summary.hits or summary.unknown or not summary.integers or op not in ORDERED:
        return None
    below, above = summary.nearest_below, summary.nearest_above
    if op in {"<=", ">"}:
        lower = 0 if 0 in summary.samples else below
        upper = None if above is None else above - 1
    else:
        lower = None if below is None else below + 1
        upper = 0 if 0 in summary.samples else above
    return Bounds(
        None if lower is None else boundary + lower,
        None if upper is None else boundary + upper,
    )


def step(value: int | float, shift: int) -> int | float | None:
    if type(value) is int:
        return value + shift
    if not math.isfinite(value):
        return None
    candidate = math.nextafter(value, math.copysign(math.inf, shift))
    return candidate if math.isfinite(candidate) else None


def difference_input(op: Op, original: int, mutant: int) -> int:
    return min(original, mutant) + (op in {"<=", ">"})


@dataclass(frozen=True)
class Edit:
    id: str
    path: str
    line: int
    column: int
    end_line: int
    end_column: int
    start: int
    end: int
    expression: str
    replacement: str
    rule: str
    site_id: str | None = None
    old_op: Op | None = None
    new_op: Op | None = None
    shift: int = 0
    bounds: Bounds | None = None
    missing: int | None = None
    ignore: str | None = None
    is_expression: bool = True

    def apply(self, text: str) -> str:
        if text[self.start:self.end] != self.expression:
            raise ValueError(f"source changed at {self.path}:{self.line}")
        return text[:self.start] + self.replacement + text[self.end:]
