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
MIRROR_OP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
# Bits 0, 1, and 2 encode less, equal, and greater. See verification/lean/Observation.lean.
OUTCOME_MASKS = {"<": 1, "<=": 3, ">": 4, ">=": 6, "==": 2, "!=": 5}
OP_BITS = {"<": 1, "<=": 2, ">": 4, ">=": 8, "==": 16, "!=": 32}
PURE_SCALAR_TYPES = (bool, int, float, str, bytes, type(None))
PURE_TRUTHY_TYPES = (
    bool,
    int,
    float,
    str,
    bytes,
    type(None),
    tuple,
    list,
    dict,
    set,
    frozenset,
)
MAX_SAFE_SHIFT = 4096
MAX_SAFE_POW_EXP = 64
MAX_SAFE_POW_BITS = 1024


def is_observable_type(kind: type) -> bool:
    return kind is int or kind is float or kind is str or kind is bytes


def is_pure_scalar_type(kind: type) -> bool:
    return (
        kind is bool
        or kind is int
        or kind is float
        or kind is str
        or kind is bytes
        or kind is type(None)
    )


def is_pure_truthy_type(kind: type) -> bool:
    return (
        kind is bool
        or kind is int
        or kind is float
        or kind is str
        or kind is bytes
        or kind is type(None)
        or kind is tuple
        or kind is list
        or kind is dict
        or kind is set
        or kind is frozenset
    )


def alt_string_literal(value: str | bytes) -> str | bytes:
    if value:
        return type(value)()
    return b"mutated" if type(value) is bytes else "mutated"


def eval_int_binop(op_name: str, left: int, right: int) -> tuple[str, int | float | None]:
    """Evaluate a builtin-int binary op safely.

    Returns ("ok", value), ("error", None) when the mutated op would raise
    a deterministic arithmetic error, or ("unknown", None) when evaluation
    could be too expensive or unsupported.
    """
    if op_name == "Add":
        return "ok", left + right
    if op_name == "Sub":
        return "ok", left - right
    if op_name == "Mult":
        return "ok", left * right
    if op_name == "Div":
        if right == 0:
            return "error", None
        try:
            return "ok", left / right
        except OverflowError:
            return "error", None
    if op_name == "FloorDiv":
        if right == 0:
            return "error", None
        return "ok", left // right
    if op_name == "Mod":
        if right == 0:
            return "error", None
        return "ok", left % right
    if op_name == "Pow":
        if right < 0:
            if left == 0:
                return "error", None
            try:
                return "ok", left**right
            except OverflowError:
                return "error", None
        if right > MAX_SAFE_POW_EXP or (
            abs(left) > 1 and left.bit_length() * right > MAX_SAFE_POW_BITS
        ):
            return "unknown", None
        return "ok", left**right
    if op_name == "BitAnd":
        return "ok", left & right
    if op_name == "BitOr":
        return "ok", left | right
    if op_name == "BitXor":
        return "ok", left ^ right
    if op_name == "LShift":
        if right < 0:
            return "error", None
        if right > MAX_SAFE_SHIFT:
            return "unknown", None
        return "ok", left << right
    if op_name == "RShift":
        if right < 0:
            return "error", None
        return "ok", left >> right
    return "unknown", None


def eval_int_unaryop(op_name: str, operand: int) -> int | None:
    if op_name == "UAdd":
        return +operand
    if op_name == "USub":
        return -operand
    if op_name == "Invert":
        return ~operand
    if op_name == "Identity":
        return operand
    return None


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
    nearest_below_test: str | None = None
    nearest_above_test: str | None = None
    float_below_test: str | None = None
    float_above_test: str | None = None
    float_right_below_test: str | None = None
    float_right_above_test: str | None = None
    str_alt_right_mask: int = 0
    str_alt_left_mask: int = 0
    str_alt_right_tests: dict[str, str | None] = field(default_factory=dict)
    str_alt_left_tests: dict[str, str | None] = field(default_factory=dict)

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
                    self.nearest_below_test = test
                elif delta == self.nearest_below and self.nearest_below_test is None:
                    self.nearest_below_test = test
            elif delta > 0:
                relation = 1
                if self.nearest_above is None or delta < self.nearest_above:
                    self.nearest_above = delta
                    self.nearest_above_test = test
                elif delta == self.nearest_above and self.nearest_above_test is None:
                    self.nearest_above_test = test
            else:
                relation = 0
        elif kind is float and math.isfinite(left) and math.isfinite(right):
            self.integers = False
            relation = (left > right) - (left < right)
            if relation < 0:
                if self.float_below is None or left > self.float_below:
                    self.float_below = left
                    self.float_below_test = test
                elif left == self.float_below and self.float_below_test is None:
                    self.float_below_test = test
                if self.float_right_above is None or right < self.float_right_above:
                    self.float_right_above = right
                    self.float_right_above_test = test
                elif (
                    right == self.float_right_above
                    and self.float_right_above_test is None
                ):
                    self.float_right_above_test = test
            elif relation > 0:
                if self.float_above is None or left < self.float_above:
                    self.float_above = left
                    self.float_above_test = test
                elif left == self.float_above and self.float_above_test is None:
                    self.float_above_test = test
                if self.float_right_below is None or right > self.float_right_below:
                    self.float_right_below = right
                    self.float_right_below_test = test
                elif (
                    right == self.float_right_below
                    and self.float_right_below_test is None
                ):
                    self.float_right_below_test = test
        elif (kind is str or kind is bytes) and max(len(left), len(right)) <= 4096:
            self.integers = self.floats = False
            relation = (left > right) - (left < right)
            alt_right = alt_string_literal(right)
            alt_left = alt_string_literal(left)
            for op_name, fn in OPERATORS.items():
                if fn(left, right) != fn(left, alt_right):
                    self.str_alt_right_mask |= OP_BITS[op_name]
                    if (
                        op_name not in self.str_alt_right_tests
                        or (
                            self.str_alt_right_tests[op_name] is None
                            and test is not None
                        )
                    ):
                        self.str_alt_right_tests[op_name] = test
                if fn(left, right) != fn(alt_left, right):
                    self.str_alt_left_mask |= OP_BITS[op_name]
                    if (
                        op_name not in self.str_alt_left_tests
                        or (
                            self.str_alt_left_tests[op_name] is None
                            and test is not None
                        )
                    ):
                        self.str_alt_left_tests[op_name] = test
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
            nearest_below_test=self.nearest_above_test,
            nearest_above_test=self.nearest_below_test,
            float_below_test=self.float_right_below_test,
            float_above_test=self.float_right_above_test,
            float_right_below_test=self.float_below_test,
            float_right_above_test=self.float_above_test,
            str_alt_right_mask=self.str_alt_left_mask,
            str_alt_left_mask=self.str_alt_right_mask,
            str_alt_right_tests=dict(self.str_alt_left_tests),
            str_alt_left_tests=dict(self.str_alt_right_tests),
        )

    def literal_change(
        self,
        op: Op,
        origin: int | float | str | bytes,
        mutated: int | float | str | bytes,
        *,
        shift_left: bool = False,
    ) -> tuple[str, str | None]:
        """Decide if replacing a constant operand in `op` changes any observed outcome."""
        if not self.hits or self.unknown:
            return "unknown", None
        eff = self.mirror() if shift_left else self
        eff_op = MIRROR_OP[op] if shift_left else op
        if type(origin) is int and type(mutated) is int:
            if not eff.integers:
                return "unknown", None
            if eff_op in ORDERED:
                bounds = interval(eff, eff_op, origin)
                if bounds is None:
                    return "unknown", None
                if bounds.contains(mutated):
                    return "same", None
                if 0 in eff.samples and (
                    (eff_op in {"<=", ">"} and mutated < origin)
                    or (eff_op in {"<", ">="} and mutated > origin)
                ):
                    return "changed", eff.samples[0][2]
                test = (
                    eff.nearest_below_test
                    if mutated < origin
                    else eff.nearest_above_test
                )
                return "changed", test
            if eff_op in {"==", "!="}:
                if origin == mutated:
                    return "same", None
                if 0 in eff.samples:
                    return "changed", eff.samples[0][2]
                diff = mutated - origin
                if diff < 0:
                    if eff.nearest_below is None or eff.nearest_below < diff:
                        return "same", None
                    if eff.nearest_below == diff:
                        return "changed", eff.nearest_below_test
                    return "unknown", None
                if eff.nearest_above is None or eff.nearest_above > diff:
                    return "same", None
                if eff.nearest_above == diff:
                    return "changed", eff.nearest_above_test
                return "unknown", None
            return "unknown", None
        if type(origin) is float and type(mutated) is float:
            if (
                not eff.floats
                or not math.isfinite(origin)
                or not math.isfinite(mutated)
            ):
                return "unknown", None
            if eff_op in ORDERED:
                bounds = float_interval(eff, eff_op, origin)
                if bounds is None:
                    return "unknown", None
                if bounds.contains(mutated):
                    return "same", None
                if 0 in eff.samples and (
                    (eff_op in {"<=", ">"} and mutated < origin)
                    or (eff_op in {"<", ">="} and mutated > origin)
                ):
                    return "changed", eff.samples[0][2]
                test = (
                    eff.float_below_test if mutated < origin else eff.float_above_test
                )
                return "changed", test
            if eff_op in {"==", "!="}:
                if origin == mutated:
                    return "same", None
                if 0 in eff.samples:
                    return "changed", eff.samples[0][2]
                if mutated < origin:
                    if eff.float_below is None or eff.float_below < mutated:
                        return "same", None
                    if eff.float_below == mutated:
                        return "changed", eff.float_below_test
                    return "unknown", None
                if eff.float_above is None or eff.float_above > mutated:
                    return "same", None
                if eff.float_above == mutated:
                    return "changed", eff.float_above_test
                return "unknown", None
            return "unknown", None
        if type(origin) in (str, bytes) and type(mutated) is type(origin):
            if (
                self.integers
                or self.floats
                or mutated != alt_string_literal(origin)
            ):
                return "unknown", None
            mask = self.str_alt_left_mask if shift_left else self.str_alt_right_mask
            tests = self.str_alt_left_tests if shift_left else self.str_alt_right_tests
            if mask & OP_BITS[op]:
                return "changed", tests.get(op)
            return "same", None
        return "unknown", None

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


@dataclass
class ConditionObservation:
    hits: int = 0
    unknown: bool = False
    seen_true: bool = False
    seen_false: bool = False
    true_test: str | None = None
    false_test: str | None = None

    def record(self, value: object, test: str | None) -> None:
        self.hits += 1
        if not is_pure_truthy_type(type(value)):
            self.unknown = True
            return
        if bool(value):
            self.seen_true = True
            if self.true_test is None and test is not None:
                self.true_test = test
        else:
            self.seen_false = True
            if self.false_test is None and test is not None:
                self.false_test = test

    def evaluate_constant(self, value: bool) -> tuple[str, str | None]:
        if self.unknown or self.hits <= 0:
            return "unknown", None
        if value is True:
            return ("changed", self.false_test) if self.seen_false else ("same", None)
        return ("changed", self.true_test) if self.seen_true else ("same", None)


@dataclass
class BoolOpObservation:
    arity: int
    hits: int = 0
    unknown: bool = False
    term_hits: list[int] = field(default_factory=list)
    term_true: list[bool] = field(default_factory=list)
    term_false: list[bool] = field(default_factory=list)
    term_true_count: list[int] = field(default_factory=list)
    term_false_count: list[int] = field(default_factory=list)
    term_pure_type: list[bool] = field(default_factory=list)
    term_true_test: list[str | None] = field(default_factory=list)
    term_false_test: list[str | None] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.term_hits:
            self.term_hits = [0] * self.arity
        if not self.term_true:
            self.term_true = [False] * self.arity
        if not self.term_false:
            self.term_false = [False] * self.arity
        if not self.term_true_count:
            self.term_true_count = [0] * self.arity
        if not self.term_false_count:
            self.term_false_count = [0] * self.arity
        if not self.term_pure_type:
            self.term_pure_type = [True] * self.arity
        if not self.term_true_test:
            self.term_true_test = [None] * self.arity
        if not self.term_false_test:
            self.term_false_test = [None] * self.arity

    def record_term(self, index: int, value: object, test: str | None) -> None:
        if index < 0 or index >= self.arity:
            self.unknown = True
            return
        self.term_hits[index] += 1
        if not is_pure_truthy_type(type(value)):
            self.term_pure_type[index] = False
            return
        if bool(value):
            self.term_true[index] = True
            self.term_true_count[index] += 1
            if self.term_true_test[index] is None and test is not None:
                self.term_true_test[index] = test
        else:
            self.term_false[index] = True
            self.term_false_count[index] += 1
            if self.term_false_test[index] is None and test is not None:
                self.term_false_test[index] = test

    def evaluate_operand_drop(
        self,
        is_and: bool,
        index: int,
        term_pure_ast: bool,
        in_bool_context: bool,
    ) -> tuple[str, str | None]:
        if self.unknown or self.hits <= 0 or index < 0 or index >= self.arity:
            return "unknown", None
        if self.term_hits[index] == 0:
            # Never evaluated because an earlier operand always short-circuited.
            # Require earlier operands to have pure truthiness so dropping the
            # trailing operand cannot change __bool__ call counts in `not (x and y)`.
            if all(self.term_pure_type[i] for i in range(index)):
                return "same", None
            return "unknown", None
        if not self.term_pure_type[index]:
            return "unknown", None
        if is_and:
            if self.term_false[index]:
                if index == self.arity - 1:
                    return "changed", self.term_false_test[index]
                return "unknown", None
            if (
                term_pure_ast
                and (index < self.arity - 1 or in_bool_context)
                and (
                    index < self.arity - 1
                    or all(self.term_pure_type[i] for i in range(index))
                )
            ):
                return "same", None
            return "unknown", None
        if self.term_true[index]:
            if index == self.arity - 1:
                return "changed", self.term_true_test[index]
            return "unknown", None
        if (
            term_pure_ast
            and (index < self.arity - 1 or in_bool_context)
            and (
                index < self.arity - 1
                or all(self.term_pure_type[i] for i in range(index))
            )
        ):
            return "same", None
        return "unknown", None

    def evaluate_operator_swap(
        self, is_and: bool, tail_pure_ast: bool, in_bool_context: bool
    ) -> tuple[str, str | None]:
        if self.unknown or self.hits <= 0:
            return "unknown", None
        if (
            in_bool_context
            and tail_pure_ast
            and all(self.term_pure_type[i] for i in range(self.arity))
            and all(h == self.hits for h in self.term_hits)
        ):
            if is_and and not any(self.term_false):
                return "same", None
            if not is_and and not any(self.term_true):
                return "same", None
        return "unknown", None


@dataclass
class ArithCompareObservation:
    hits: int = 0
    unknown: bool = False
    changed_ops: dict[str, str | None] = field(default_factory=dict)

    def evaluate_op(self, alt_op_name: str) -> tuple[str, str | None]:
        if self.unknown or self.hits <= 0:
            return "unknown", None
        if alt_op_name in self.changed_ops:
            return "changed", self.changed_ops[alt_op_name]
        return "same", None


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
    message_literal: bool = False
    obs_site_id: str | None = None
    obs_kind: str | None = None
    obs_payload: tuple = ()
    ignore_form: str | None = None
    ignore_aliases: tuple[str, ...] = ()
    likely_equivalent: dict | None = None
    added_only: bool = False
    # An operator edit that the default profile runs through the import overlay.
    broad: bool = False
    # Observation key that records whether the mutated expression was evaluated.
    reach_id: str | None = None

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
