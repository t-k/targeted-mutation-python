import operator
from itertools import combinations, product

import pytest

from targeted_mutation_python.model import (
    Observation,
    difference_input,
    float_interval,
    interval,
    step,
)

OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


@pytest.mark.parametrize("symbol", OPS)
def test_interval_matches_brute_force(symbol):
    compare = OPS[symbol]
    for n in range(1, 5):
        for observations, boundary in product(
            combinations(range(-3, 4), n), range(-3, 4)
        ):
            summary = Observation()
            for value in observations:
                summary.add(value, boundary, "test")
            bounds = interval(summary, symbol, boundary)
            for mutant in range(-5, 6):
                expected = all(
                    compare(value, boundary) == compare(value, mutant)
                    for value in observations
                )
                assert bounds.contains(mutant) == expected


@pytest.mark.parametrize(
    ("symbol", "initial", "next_value", "example"),
    [
        (">=", 5000, 4999, 4999),
        ("<", 5000, 4999, 4999),
        (">", 5000, 4999, 5000),
        ("<=", 5000, 4999, 5000),
    ],
)
def test_witness_and_adjacent_step(symbol, initial, next_value, example):
    assert step(initial, -1) == next_value
    assert difference_input(symbol, initial, next_value) == example


def test_exact_integer_margin_and_infection():
    summary = Observation()
    summary.add(10**70, 10**70, "at_boundary")
    summary.add(10**70 - 100, 10**70, "below")
    assert interval(summary, ">=", 0).lower == -99
    assert summary.infection(">=", ">")[2] == "at_boundary"
    assert summary.infection(">=", ">=", -1) is None
    assert summary.infection(">=", ">=", 1)[2] == "at_boundary"
    summary.add(True, False, None)
    assert summary.unknown
    assert interval(summary, ">=", 0) is None


def test_finite_float_steps_have_no_overflow_or_zero_distance():
    assert step(0.0, 1) > 0
    assert step(-0.0, -1) < 0
    assert step(float("inf"), 1) is None
    assert step(float.fromhex("0x1.fffffffffffffp1023"), 1) is None


def test_observation_extrema_updates_float_relations_and_length_boundary():
    # Integer nearest_below / nearest_above tight updates (both directions)
    ints = Observation()
    for left in (0, 3, 2, 1, 2, 5, 8, 7, 6, 7):
        ints.add(left, 5, "t")
    assert ints.nearest_below == -2
    assert ints.nearest_above == 1

    # Float all three relations (<, ==, >) and mirror() bounds
    flts = Observation()
    flts.add(2.0, 5.0, "lt1")
    flts.add(4.0, 5.0, "lt2")
    flts.add(3.0, 5.0, "lt3")
    flts.add(5.0, 5.0, "eq")
    flts.add(9.0, 5.0, "gt1")
    flts.add(6.0, 5.0, "gt2")
    flts.add(8.0, 5.0, "gt3")
    assert flts.float_below == 4.0
    assert flts.float_above == 6.0
    assert set(flts.samples) == {-1, 0, 1}
    assert float_interval(flts, ">=", 5.0).contains(step(5.0, -1))
    assert not float_interval(flts, ">=", 5.0).contains(step(5.0, 1))

    # Float LHS-constant mirror tracking
    lhs_flts = Observation()
    lhs_flts.add(5.0, 3.0, "gt1")
    lhs_flts.add(5.0, 4.0, "gt2")
    lhs_flts.add(5.0, 8.0, "lt1")
    lhs_flts.add(5.0, 6.0, "lt2")
    mirrored = lhs_flts.mirror()
    assert mirrored.float_below == 4.0
    assert mirrored.float_above == 6.0

    # String & bytes exact 4096-unit boundary and all three relations
    exact = Observation()
    exact.add("a" * 4096, "b" * 4096, "lt")
    exact.add("b" * 4096, "b" * 4096, "eq")
    exact.add("c" * 4096, "b" * 4096, "gt")
    assert not exact.unknown
    assert set(exact.samples) == {-1, 0, 1}
    assert exact.infection("<", "<=")[2] == "eq"
    assert exact.infection("==", "!=")[2] in {"lt", "eq", "gt"}

    over = Observation()
    over.add("a" * 4097, "b" * 4097, "too_long")
    assert over.unknown
    over_bytes = Observation()
    over_bytes.add(b"a" * 4096, b"b" * 4096, "ok")
    assert not over_bytes.unknown
    over_bytes.add(b"a" * 4097, b"b" * 4097, "too_long")
    assert over_bytes.unknown
