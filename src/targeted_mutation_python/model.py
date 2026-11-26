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
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
ORDERED = frozenset({"<", "<=", ">", ">="})
# Bits 0, 1, and 2 encode less, equal, and greater. See verification/lean/Observation.lean.
OUTCOME_MASKS = {"<": 1, "<=": 3, ">": 4, ">=": 6, "==": 2, "!=": 5}


def is_observable_type(kind: type) -> bool:
    return kind is int or kind is float or kind is str or kind is bytes


def stable_id(*parts: str) -> str:
    digest = hashlib.sha256()
    for part in parts:
        data = part.encode("utf-8", "surrogatepass")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()[:32]


@dataclass(frozen=True)
class Bounds:
    lower: int | float | None
    upper: int | float | None

    def contains(self, value: int | float) -> bool:
        return (self.lower is None or self.lower <= value) and (
            self.upper is None or value <= self.upper
        )


@dataclass
class Observation:
    hits: int = 0
    unknown: bool = False
    integers: bool = True
    floats: bool = True
    float_below: float | None = None
    float_above: float | None = None
    float_right_below: float | None = None
    float_right_above: float | None = None
    nearest_below: int | None = None
    nearest_above: int | None = None
    samples: dict[int, Sample] = field(default_factory=dict)

    def add(self, left: object, right: object, test: str | None) -> None:
        self.hits += 1
        kind = type(left)
        if kind is not type(right):
            self.unknown = True
            return
        if kind is int:
            self.floats = False
            delta = left - right
            if delta < 0:
                relation = -1
                if self.nearest_below is None or delta > self.nearest_below:
                    self.nearest_below = delta
            elif delta > 0:
                relation = 1
                if self.nearest_above is None or delta < self.nearest_above:
                    self.nearest_above = delta
            else:
                relation = 0
        elif kind is float and math.isfinite(left) and math.isfinite(right):
            self.integers = False
            relation = (left > right) - (left < right)
            if relation < 0:
                if self.float_below is None or left > self.float_below:
                    self.float_below = left
                if self.float_right_above is None or right < self.float_right_above:
                    self.float_right_above = right
            elif relation > 0:
                if self.float_above is None or left < self.float_above:
                    self.float_above = left
                if self.float_right_below is None or right > self.float_right_below:
                    self.float_right_below = right
        elif (kind is str or kind is bytes) and max(len(left), len(right)) <= 4096:
            self.integers = self.floats = False
            relation = (left > right) - (left < right)
        else:
            self.unknown = True
            return
        current = self.samples.get(relation)
        if current is None or (current[2] is None and test is not None):
            self.samples[relation] = (left, right, test)

    def mirror(self) -> Observation:
        return Observation(
            hits=self.hits,
            unknown=self.unknown,
            integers=self.integers,
            floats=self.floats,
            float_below=self.float_right_below,
            float_above=self.float_right_above,
            float_right_below=self.float_below,
            float_right_above=self.float_above,
            nearest_below=None if self.nearest_above is None else -self.nearest_above,
            nearest_above=None if self.nearest_below is None else -self.nearest_below,
            samples={
                -rel: (right, left, test)
                for rel, (left, right, test) in self.samples.items()
            },
        )

    def infection(
        self, old: Op, new: Op, shift: int = 0, shift_left: bool = False
    ) -> Sample | None:
        if not shift:
            changes = OUTCOME_MASKS[old] ^ OUTCOME_MASKS[new]
            for relation, sample in self.samples.items():
                if changes & (1 << (relation + 1)):
                    return sample
            return None
        for left, right, test in self.samples.values():
            if type(left) is not int or type(right) is not int:
                continue
            mutated = (
                OPERATORS[new](left + shift, right)
                if shift_left
                else OPERATORS[new](left, right + shift)
            )
            if OPERATORS[old](left, right) != mutated:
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


def float_interval(summary: Observation, op: Op, boundary: float) -> Bounds | None:
    if not summary.hits or summary.unknown or not summary.floats or op not in ORDERED:
        return None
    below, above = summary.float_below, summary.float_above
    if op in {"<=", ">"}:
        return Bounds(
            boundary if 0 in summary.samples else below,
            None if above is None else step(above, -1),
        )
    return Bounds(
        None if below is None else step(below, 1),
        boundary if 0 in summary.samples else above,
    )


def step(value: int | float, shift: int) -> int | float | None:
    if type(value) is int:
        return value + shift
    if not math.isfinite(value):
        return None
    candidate = math.nextafter(value, math.copysign(math.inf, shift))
    return candidate if math.isfinite(candidate) else None


def difference_input(op: Op, original: int | float, mutant: int | float) -> int | float:
    return max(original, mutant) if op in {"<=", ">"} else min(original, mutant)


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
    shift_left: bool = False
    bounds: Bounds | None = None
    missing: int | float | None = None
    threshold: float | None = None
    ignore: str | None = None
    is_expression: bool = True

    def apply(self, text: str) -> str:
        if text[self.start : self.end] != self.expression:
            raise ValueError(f"source changed at {self.path}:{self.line}")
        return text[: self.start] + self.replacement + text[self.end :]


def number_text(value: int | float | None) -> str | None:
    if value is None:
        return None
    try:
        return str(value)
    except ValueError:
        from decimal import Decimal

        return str(Decimal(value))
