import operator
from itertools import combinations, product

import pytest

from targeted_mutation_python.model import Observation, difference_input, interval, step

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
