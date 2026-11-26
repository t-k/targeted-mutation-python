import ast
import csv
import itertools
from pathlib import Path

import pytest

from targeted_mutation_python.model import OPERATORS, Observation
from targeted_mutation_python.worker import Instrument, Taps, project_location


@pytest.mark.parametrize(
    ("expression", "value", "expected"),
    [
        ("next_value() > -7", 8, True),
        ("0 < next_value()", -1, False),
        ("next_value() <= -0.0", -0.0, True),
        ('next_value() == "κ"', "κ", True),
        ("b'k' != next_value()", b"l", True),
        ("next_value() >= 2**80", 2**80, True),
        ("next_value() <= right_value()", 2, False),
    ],
)
def test_comparison_callback_preserves_values_and_order(expression, value, expected):
    tree = ast.parse(f"def compare(): return {expression}")
    comparison = next(node for node in ast.walk(tree) if isinstance(node, ast.Compare))
    route = Instrument("taps", {project_location(comparison): "site"}, None)
    instrumented = ast.fix_missing_locations(route.visit(tree))

    calls = []

    class Spy:
        def constant_rhs(self, site, value, constant):
            calls.append("constant")
            return value

        def left(self, site, value):
            calls.append("left")
            return value

        def right(self, site, value):
            calls.append("right")
            return value

    def next_value():
        calls.append("lhs-or-rhs")
        return value

    def right_value():
        calls.append("dynamic-rhs")
        return 1

    taps = Spy()
    namespace = {"taps": taps, "next_value": next_value, "right_value": right_value}
    exec(compile(instrumented, "test_probe.py", "exec"), namespace)
    assert namespace["compare"]() is expected
    if "right_value" in expression:
        assert calls == ["lhs-or-rhs", "left", "dynamic-rhs", "right"]
    elif "2**80" in expression:
        assert calls == ["lhs-or-rhs", "left", "right"]
    elif not expression.startswith("next_value()"):
        assert calls == ["left", "lhs-or-rhs", "right"]
    else:
        assert calls == ["lhs-or-rhs", "constant"]
    namespace["taps"] = Taps()
    assert namespace["compare"]() is expected
    assert namespace["taps"].observations["site"].hits == 1


def test_custom_metaclass_is_untouched_by_observation():
    class Meta(type):
        def __eq__(self, other):
            pytest.fail("observation compared a user-defined type")

    class Number(metaclass=Meta):
        pass

    summary = Observation()
    value = Number()
    summary.add(value, value, None)
    assert summary.unknown


def test_operator_masks_preserve_infection_and_attribution():
    samples = [(-7, 1, "lt"), (5, 5, "eq"), (2**480, 2**479, "gt")]
    for mask, old, new in itertools.product(range(8), OPERATORS, OPERATORS):
        observation = Observation()
        chosen = [sample for index, sample in enumerate(samples) if mask & (1 << index)]
        for sample in chosen:
            observation.add(*sample)
        first = next(
            (
                sample
                for sample in chosen
                if OPERATORS[old](*sample[:2]) != OPERATORS[new](*sample[:2])
            ),
            None,
        )
        assert observation.infection(old, new) == first


def test_dynamic_rhs_failure_leaves_conservative_observation():
    tree = ast.parse("def compare(): return 0 < broken()")
    comparison = next(node for node in ast.walk(tree) if isinstance(node, ast.Compare))
    taps = Taps()
    route = Instrument("taps", {project_location(comparison): "site"}, None)

    def broken():
        raise ValueError("broken RHS")

    namespace = {"taps": taps, "broken": broken}
    exec(
        compile(ast.fix_missing_locations(route.visit(tree)), "test_probe.py", "exec"),
        namespace,
    )
    with pytest.raises(ValueError, match="broken RHS"):
        namespace["compare"]()
    assert taps.output()["site"]["unknown"] is True


def pict_rows():
    path = Path(__file__).parents[1] / "verification" / "pict" / "probe-paths.tsv"
    with path.open() as handle:
        return tuple(
            tuple(row.values()) for row in csv.DictReader(handle, delimiter="\t")
        )


@pytest.mark.parametrize(("route", "scalar", "operation"), pict_rows())
def test_pict_probe_matches_pair_recording(route, scalar, operation):
    left, right = {
        "integer": (9, -7),
        "float": (-0.0, 0.0),
        "text": ("α", "β"),
        "bytes": (b"a", b"b"),
    }[scalar]
    op = "<=" if operation == "ordered" else "=="
    rhs = repr(right) if route == "literal" else "rhs()"
    tree = ast.parse(f"def compare(left): return left {op} {rhs}")
    comparison = next(node for node in ast.walk(tree) if isinstance(node, ast.Compare))
    taps = Taps()
    instrument = Instrument("taps", {project_location(comparison): "site"}, None)
    namespace = {"taps": taps, "rhs": lambda: right}
    exec(
        compile(
            ast.fix_missing_locations(instrument.visit(tree)), "test_probe.py", "exec"
        ),
        namespace,
    )
    assert namespace["compare"](left) is OPERATORS[op](left, right)
    expected = Observation()
    expected.add(left, right, None)
    assert taps.observations["site"] == expected
