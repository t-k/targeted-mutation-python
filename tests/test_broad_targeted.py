"""Operator edits of the default profile: catalogue, noise filters, reach and overlay runs."""

import ast
import importlib.util
import json
import operator
import os
import site as site_module
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import pytest
from test_integration import project
from test_strict_config_and_gap_gate import _pict_rows

from targeted_mutation_python import broad, cli
from targeted_mutation_python import campaign as campaign_module
from targeted_mutation_python.campaign import GAPS, Campaign, Options
from targeted_mutation_python.discovery import (
    KNOWN_RULES,
    PROFILE_RULES,
    discover,
    is_pure_condition_ast,
    load_source,
    proposals,
)
from targeted_mutation_python.runner import Trial
from targeted_mutation_python.scope import select
from targeted_mutation_python.worker import (
    Instrument,
    Taps,
    _is_resource_tracker,
    project_location,
)


def edits(tmp_path, source, profile="targeted"):
    path = tmp_path / "module.py"
    path.write_text(source)
    loaded = load_source(path, tmp_path)
    return [edit for site in discover(loaded, profile) for edit in proposals(site)]


def shown(tmp_path, source, profile="targeted", rules=None):
    return {
        f"{edit.rule}: {edit.replacement}"
        for edit in edits(tmp_path, source, profile)
        if rules is None or edit.rule in rules
    }


# --- Catalogue ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("a and b", {"boolean-operator: (a or b)", "boolean-operand: (a)", "boolean-operand: (b)"}),
        ("not a", {"unary-operator: (a)"}),
        ("-a", {"unary-operator: (+a)"}),
        ("a is None", {"comparison-operator: (a is not None)"}),
        ("a is not None", {"comparison-operator: (a is None)"}),
        ("a in b", {"comparison-operator: (a not in b)"}),
        (
            "0 < a <= b",
            {
                f"comparison-operator: ({text})"
                for text in ("0 <= a <= b", "0 >= a <= b", "0 < a < b", "0 < a > b")
            },
        ),
        ("a + b", {"arithmetic-operator: (a - b)"}),
        ("a - b", {"arithmetic-operator: (a + b)"}),
        ("a * b", {"arithmetic-operator: (a / b)"}),
        ("a / b", {"arithmetic-operator: (a * b)", "arithmetic-operator: (a // b)"}),
        ("a // b", {"arithmetic-operator: (a / b)", "arithmetic-operator: (a * b)"}),
        ("a % b", {"arithmetic-operator: (a * b)"}),
        ("a ** b", {"arithmetic-operator: (a * b)"}),
        ("min(a)", {"call-substitution: (max(a))"}),
        ("any(a)", {"call-substitution: (all(a))"}),
        ("sorted(a)", {"sort-order: (sorted(a, reverse=True))"}),
        ("sorted(a, key=b, reverse=False)", {"sort-order: (sorted(a, key=b, reverse=True))"}),
        ("sorted(a, reverse=True)", {"sort-order: (sorted(a))"}),
        ("a.sort(reverse=b)", {"sort-order: (a.sort(reverse=not b))"}),
        ("reversed(a)", {"sort-order: (iter(a))"}),
        ("a[::-1]", {"unary-operator: (+1)"}),
        ("a[b:]", {"slice-boundary: (b + 1)"}),
        ("a[:b]", {"slice-boundary: (b + 1)", "slice-boundary: (b - 1)"}),
        ("a[: b - 1]", {"arithmetic-operator: (b + 1)"}),
        (
            "a[: b + c]",
            {
                "arithmetic-operator: (b - c)",
                "slice-boundary: (b + c + 1)",
                "slice-boundary: (b + c - 1)",
            },
        ),
        ("a[0:]", {"integer-step: (1)"}),
        ("a[1:]", {"integer-step: (0)", "integer-step: (2)"}),
        ("a[:-1]", {"integer-step: (2)"}),
        ("a[:-2]", {"integer-step: (1)", "integer-step: (3)"}),
        ("a[::2]", {"integer-step: (1)", "integer-step: (3)"}),
        ("a[: b - 1]", {"arithmetic-operator: (b + 1)"}),
        ("1 if a else 2", {"condition-negation: (not a)"}),
        ("[i for i in a if i]", {"condition-negation: (not i)"}),
        ("a.get(b, 0)", {"fallback-removal: (a.get(b))"}),
        ("a.pop(b, None)", {"fallback-removal: (a.pop(b))"}),
        ("getattr(a, b, None)", {"fallback-removal: (getattr(a, b))"}),
        ("next(a, None)", {"fallback-removal: (next(a))"}),
        ("os.getenv('A', b)", {"fallback-removal: (os.getenv('A'))"}),
        ("getenv('A', b)", {"fallback-removal: (getenv('A'))"}),
        ("a[-b:]", {"unary-operator: (+b)", "slice-boundary: (-b + 1)"}),
        ("a[1 - b :]", {"arithmetic-operator: (1 + b)"}),
        ("a[b * 2 :]", {"arithmetic-operator: (b / 2)", "slice-boundary: (b * 2 + 1)"}),
        ("a[::-2]", {"unary-operator: (+2)"}),
        ("3 * a", {"arithmetic-operator: (3 / a)"}),
        ("60 * a * 2", {"arithmetic-operator: (60 / a)", "arithmetic-operator: (60 * a / 2)"}),
        ("a * ~1", {"arithmetic-operator: (a / ~1)"}),
        ("a ** -1", {"arithmetic-operator: (a * -1)"}),
        ("a * True", {"arithmetic-operator: (a / True)"}),
        ("a[0]() + b", {"arithmetic-operator: (a[0]() - b)"}),
        ("a.total() + b", {"arithmetic-operator: (a.total() - b)"}),
        ("('a' if a else b) + b", {"condition-negation: (not a)"}),
        ("(b if a else 'a') + b", {"condition-negation: (not a)"}),
        ("a * b // 1", {
            "arithmetic-operator: (a / b)",
            "arithmetic-operator: (a * b / 1)",
            "arithmetic-operator: (a * b * 1)",
        }),
        ("a * 1 // b", {
            "arithmetic-operator: (a / 1)",
            "arithmetic-operator: (a * 1 / b)",
            "arithmetic-operator: (a * 1 * b)",
        }),
        ("a * 1", {"arithmetic-operator: (a / 1)"}),
        ("a * -1", {"arithmetic-operator: (a / -1)"}),
        ("a / 1", {"arithmetic-operator: (a * 1)", "arithmetic-operator: (a // 1)"}),
        ("1 if -a else 2", {"condition-negation: (not -a)", "unary-operator: (+a)"}),
        # Only the first argument is what the call consumes in any order.
        ("sum(a, sorted(b))", {"sort-order: (sorted(b, reverse=True))"}),
        ("not (a is b is None)", {
            "unary-operator: (a is b is None)",
            "comparison-operator: (a is not b is None)",
            "comparison-operator: (a is b is not None)",
        }),
    ],
)
def test_default_profile_edits(expression, expected, tmp_path):
    assert shown(tmp_path, f"def f(a, b):\n    return {expression}\n") == expected


def test_statement_and_exception_edits(tmp_path):
    source = (
        "def f(a, b):\n"
        "    try:\n"
        "        b += a\n"
        "    except (KeyError, IndexError):\n"
        "        raise\n"
        "    except errors.Failure as error:\n"
        "        raise ValueError('x') from error\n"
        "    except:\n"
        "        b = 0\n"
        "    return a * b // 3\n"
    )
    assert shown(tmp_path, source) == {
        "augassign-operator: b -= a",
        "exception-handler: ((IndexError,))",
        "exception-handler: ((KeyError,))",
        "exception-handler: (())",
        "exception-raise: pass",
        "rounding-order: (a // 3 * b)",
        "rounding-order: (b // 3 * a)",
        "arithmetic-operator: (a * b / 3)",
        "arithmetic-operator: (a * b * 3)",
        "arithmetic-operator: (a / b)",
    }


@pytest.mark.parametrize(
    "body",
    [
        "return 'a' + b",
        "return [0] * b",
        "return f'{a}' + b",
        "return str(a) + b",
        "return ','.join(b) + a",
        "return a[None:] + a[:None]",
        "return '%s' % a",
        "return a / 'name'",
        "return a % (b, 1)",
        "return a % (b, 1) + b",
        "return a + 'b' + b",
        "return 'a' + b + a",
        "return True + 1",
        "return -60 * 2",
        "return 2 * 3 // 4",
        "logger.info(a * b // 3)",
        "logger.info(a[1:])",
        "logger.info(f'{a - b}')",
        "raise ValueError(f'{a * b // 3}')",
        "raise ValueError('at %d' % (a + b))",
        "raise ValueError('at {}'.format(a[1:]))",
        "x: a or b = 1",
        "return a[::1]",
        "return reversed(*a)",
        "return reversed(a, b)",
        "return reversed(a, key=b)",
        "return sorted(a, b)",
        "return a.sort(b)",
        "return a.close()",
        "return a.get(b, 0, timeout=1)",
        "return a.get(*b, 0)",
        "return get(a, 0)",
        "return a.next(b, 0)",
        "return a.put(b, 0)",
        "return call(a, 0)",
        "return call(a, b, 0)",
        "try:\n        pass\n    except (*a, b):\n        pass",
        "return 60 * 60",
        "return a + 0",
        "return a - 0",
        "return len(sorted(a))",
        "return 1 if not TYPE_CHECKING else 2",
        "return 1 if not typing.TYPE_CHECKING else 2",
        "return a ** 1",
        "return a & b",
        "return ~a",
        "return -1",
        "return set(sorted(a))",
        "return a.get(b, None)",
        "return requests.get(a, params=b)",
        "return a.startswith(b)",
        "return sorted(a, **b)",
        "return a[None:]",
        "raise ValueError(a + b)",
        "logger.info(a - b)",
        "assert a, a + b",
        "x: a + b = 1",
        "return 1 if TYPE_CHECKING else 2",
        "return 1 if typing.TYPE_CHECKING else 2",
        "try:\n        pass\n    except* a:\n        pass",
        "return 'text'",
        "return a",
    ],
)
def test_noise_is_left_out_of_the_default_profile(body, tmp_path):
    found = shown(tmp_path, f"def f(a, b):\n    {body}\n") - {"exception-raise: pass"}
    assert found == set()


@pytest.mark.skipif(not hasattr(ast, "TypeAlias"), reason="needs Python 3.12")
def test_type_aliases_are_left_out(tmp_path):
    assert shown(tmp_path, "type Row = tuple[a + b, not c]\n") == set()


def test_negated_comparison_has_no_duplicate(tmp_path):
    source = "def f(a, b):\n    return not a in b\n"
    assert shown(tmp_path, source) == {"comparison-operator: (a not in b)"}


def test_edits_that_make_while_loops_endless_are_left_to_full(tmp_path):
    source = (
        "def f(a, b, n):\n"
        "    while a and b and not n:\n"
        "        a -= 1\n"
        "        b = b - 1\n"
        "        if n:\n"
        "            break\n"
        "        if a is None:\n"
        "            raise ValueError\n"
        "    while a or b:\n"
        "        n += 1\n"
        "        a = next(b, 0)\n"
        "    return n\n"
    )
    assert shown(tmp_path, source) == {
        # Only edits that make a loop condition stricter, and work that is not loop control.
        "boolean-operator: (a and b)",
        "boolean-operand: (a)",
        "boolean-operand: (b)",
        "augassign-operator: n -= 1",
    }
    everything = shown(tmp_path, source, "full")
    assert {"augassign-operator: a += 1", "exception-raise: pass"} <= everything


def test_conditions_inside_while_loops_depend_on_what_they_control(tmp_path):
    source = (
        "def f(a, b, c, d, e):\n"
        "    while a and (b or c):\n"
        "        if b:\n"
        "            c()\n"
        "        if d:\n"
        "            b()\n"
        "            break\n"
        "        if d or e:\n"
        "            break\n"
        "    if e:\n"
        "        return 1\n"
    )
    assert shown(tmp_path, source) == {
        "boolean-operator: (b and c)",
        "boolean-operand: (b)",
        "boolean-operand: (c)",
        "condition-negation: (not b)",
        "condition-negation: (not e)",
    }


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def test_identities_are_exactly_the_swaps_that_keep_values():
    def value(kind, left, right):
        try:
            return OPERATORS[kind](left, right)
        except (ZeroDivisionError, OverflowError) as error:
            return type(error)

    for old, replacements in broad.TARGETED_BINARY.items():
        for new in replacements:
            for right in (-2, -1, 0, 1, 2):
                literal = ast.parse(str(right), mode="eval").body
                numbers = (*range(1, 9), 2.5, -2.5, 10**400)
                results = [(value(old, n, right), value(new, n, right)) for n in numbers]
                if results[0] == (ZeroDivisionError, ZeroDivisionError):
                    continue  # division by zero either way
                same = all(before == after for before, after in results)
                assert (broad.identity_reason(old, new, literal) is not None) == same


@pytest.mark.parametrize("divisor", ["1", "-1"])
def test_floor_division_by_one_is_not_an_identity(divisor, tmp_path):
    source = f"def f(a):\n    a //= {divisor}\n    return a // {divisor}\n"
    found = {edit.replacement: edit for edit in edits(tmp_path, source)}
    expected = {f"(a {op} {divisor})" for op in "/*"} | {f"a {op}= {divisor}" for op in "/*"}
    assert found.keys() == expected
    everything = edits(tmp_path, source, "full")
    assert not any(edit.likely_equivalent for edit in everything if edit.replacement in expected)


def _outcome(expression, **names):
    try:
        return repr(eval(expression, names))
    except OverflowError as error:
        return type(error).__name__


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("min(reversed(a))", [float("nan"), 1.0]),
        ("max(reversed(a))", [float("nan"), 1.0]),
        ("sum(reversed(a))", [1e308, 1e308, -1e308]),
        ("a * 1", 10**400),
        ("a * -1", 10**400),
    ],
    ids=["min-nan", "max-nan", "sum-overflow", "times-one", "times-minus-one"],
)
def test_edits_that_change_a_value_are_not_called_equivalent(expression, value, tmp_path):
    source = f"def f(a):\n    return {expression}\n"
    rules = {"sort-order", "arithmetic-operator"}
    for profile in ("targeted", "full"):
        found = [e for e in edits(tmp_path, source, profile) if e.rule in rules]
        (default,) = [e for e in found if e.broad]
        assert _outcome(expression, a=value) != _outcome(default.replacement, a=value)
        assert not any(e.likely_equivalent for e in found)


@pytest.mark.parametrize(
    "call",
    [
        "min(sorted(a))",
        "max(sorted(a), default=b)",
        "sum(sorted(a))",
        "any(sorted(a))",
        "all(sorted(a))",
        "max(sorted(a), key=a.get)",
        "min(sorted(a), **b)",
        "Counter(sorted(a)).most_common(1)",
        "min(sorted(a), b)",
        "sum(sorted(a), [])",
        "sum(sorted(a), start=b)",
        "cache.set(sorted(b))",
        "a.all(sorted(b))",
    ],
)
def test_order_matters_unless_a_builtin_ignores_it(call, tmp_path):
    source = f"def f(a, b):\n    return {call}\n"
    for profile in ("targeted", "full"):
        (found,) = [e for e in edits(tmp_path, source, profile) if e.rule == "sort-order"]
        assert found.broad and not found.likely_equivalent


@pytest.mark.parametrize(
    "source",
    [
        "def f(a, NAME):\n    return NAME(sorted(a))\n",
        "def f(a, *, NAME=list):\n    return NAME(sorted(a))\n",
        "def f(a, *NAME):\n    return NAME(sorted(a))\n",
        "def f(a):\n    NAME = list\n    return NAME(sorted(a))\n",
        "def f(a):\n    for NAME in a:\n        NAME(sorted(a))\n",
        "def f(a, g):\n    with g as NAME:\n        return NAME(sorted(a))\n",
        "def f(a, NAME):\n    def g():\n        return NAME(sorted(a))\n    return g\n",
        "f = lambda a, NAME: NAME(sorted(a))\n",
        "def NAME(a):\n    return a[0]\ndef f(a):\n    return NAME(sorted(a))\n",
        "class NAME(list):\n    pass\ndef f(a):\n    return NAME(sorted(a))\n",
        "from numbers import NAME\ndef f(a):\n    return NAME(sorted(a))\n",
        "import other as NAME\ndef f(a):\n    return NAME(sorted(a))\n",
        "import NAME.other\ndef f(a):\n    return NAME(sorted(a))\n",
        "from other import *\ndef f(a):\n    return NAME(sorted(a))\n",
        "def f(a):\n    try:\n        a()\n    except E as NAME:\n        NAME(sorted(a))\n",
        "def f(a):\n    match a:\n        case [NAME]:\n            NAME(sorted(a))\n",
        "def f(a):\n    match a:\n        case [*NAME]:\n            NAME(sorted(a))\n",
        "def f(a):\n    match a:\n        case {**NAME}:\n            NAME(sorted(a))\n",
    ],
)
@pytest.mark.parametrize("name", ["min", "sum", "set", "len"])
def test_order_may_matter_to_a_function_that_hides_a_builtin(source, name, tmp_path):
    text = source.replace("NAME", name)
    for profile in ("targeted", "full"):
        (found,) = [e for e in edits(tmp_path, text, profile) if e.rule == "sort-order"]
        assert found.broad and not found.likely_equivalent


@pytest.mark.parametrize(
    "call", ["set(sorted(a))", "frozenset(sorted(a))", "len(sorted(a))", "bool(sorted(a))"]
)
def test_order_does_not_matter_to_builtins_that_ignore_it(call, tmp_path):
    source = f"def f(a, b):\n    return {call}\n"
    assert shown(tmp_path, source, "targeted", {"sort-order"}) == set()
    (found,) = [e for e in edits(tmp_path, source, "full") if e.rule == "sort-order"]
    assert found.likely_equivalent


@pytest.mark.parametrize("arguments", ["reverse=f(), key=g()", "key=g(), reverse=f()"])
@pytest.mark.parametrize("call", ["sorted(a, {})", "a.sort({})"])
def test_reversing_keeps_the_evaluation_order_of_keywords(call, arguments, tmp_path):
    original = call.format(arguments)
    (found,) = [e for e in edits(tmp_path, original + "\n") if e.rule == "sort-order"]
    logs = []
    for text in (original, found.replacement):
        log = []
        names = {
            "a": [1, 2],
            "f": lambda log=log: log.append("reverse") or False,
            "g": lambda log=log: log.append("key"),
        }
        result = eval(text, names)
        logs.append(log)
    assert logs[0] == logs[1] and sorted(logs[0]) == ["key", "reverse"]
    assert (result or names["a"]) == [2, 1]


def test_none_truthiness_is_only_in_full(tmp_path):
    source = "def f(a):\n    if a is not None:\n        return 1\n    return a is None or 2\n"
    rule = {"none-truthiness"}
    assert shown(tmp_path, source, "targeted", rule) == set()
    # `a is None or 2` is a value, where `not a` would change more than the check.
    assert shown(tmp_path, source, "full", rule) == {"none-truthiness: (a)"}


SAMPLES = sorted(Path(broad.__file__).parent.glob("*.py"))


@pytest.mark.parametrize("path", SAMPLES, ids=lambda path: path.stem)
def test_profiles_share_ids_and_nest(path):
    source = load_source(path, path.parent)
    found = {}
    for profile, allowed in PROFILE_RULES.items():
        items = [edit for site in discover(source, profile) for edit in proposals(site)]
        found[profile] = {edit.id: (edit.rule, edit.start, edit.replacement) for edit in items}
        assert len(found[profile]) == len(items)
        assert {edit.rule for edit in items} <= allowed
        assert len({(edit.start, edit.end, edit.replacement) for edit in items}) == len(items)
    assert found["conventional"].items() <= found["targeted"].items() <= found["full"].items()
    assert found["full"] == found["source-only"]


def test_profile_rules_cover_every_known_rule():
    assert PROFILE_RULES["full"] | {"git-revert"} == KNOWN_RULES
    assert PROFILE_RULES["conventional"] < PROFILE_RULES["targeted"] < PROFILE_RULES["full"]


def test_identities_are_annotated_in_full(tmp_path):
    source = "def f(a, b):\n    a += 0\n    b = set(sorted(b))\n    return a**1 + b * 1\n"
    noted = {
        (edit.rule, edit.replacement)
        for edit in edits(tmp_path, source, "full")
        if edit.likely_equivalent
    }
    assert noted == {
        ("augassign-operator", "a -= 0"),
        ("sort-order", "(sorted(b, reverse=True))"),
        ("arithmetic-operator", "(a * 1)"),
    }


@pytest.mark.parametrize(
    ("line", "directive", "left"),
    [
        ("if a:", "condition-negation:not", 0),
        ("if sorted(a):", "sort-order:reverse", 1),
        ("if a.get(b, 0):", "fallback-removal:fallback", 1),
        ("if a[:b]:", "slice-boundary:b + 1", 2),
        ("if a:", "sort-order", 1),
    ],
)
def test_new_rules_can_be_suppressed_one_by_one(line, directive, left, tmp_path):
    found = edits(tmp_path, f"def f(a, b):\n    {line}  # tmt:ignore[{directive}] known\n        b()\n")
    assert sum(edit.ignore is None for edit in found) == left


# --- Instrumentation ---------------------------------------------------------------------


@pytest.mark.parametrize("name", ["heapq", "textwrap", "shlex", "fractions"])
def test_reach_taps_keep_the_behavior_of_real_modules(name):
    path = Path(importlib.util.find_spec(name).origin)
    source = load_source(path, path.parent)
    sites = [site for site in discover(source, "targeted") if not site.probe]
    specs = [
        {"kind": "reach", "loc": project_location(site.node), "site": site.reach_id}
        for site in sites
    ]
    instrument = Instrument("_taps", {}, None, specs)
    tree = ast.fix_missing_locations(instrument.visit(ast.parse(source.text)))
    assert instrument.reach_by_loc == {}  # every site was found exactly once
    taps = Taps()
    module = {"_taps": taps, "__name__": name}
    exec(compile(tree, str(path), "exec"), module)
    original = importlib.import_module(name)
    calls = {
        "heapq": lambda m: (list(m["merge"]([1, 4], [2, 3])), m["nsmallest"](2, [3, 1, 2])),
        "textwrap": lambda m: m["wrap"]("a quick  brown-fox jumps" * 4, 11, initial_indent="> "),
        "shlex": lambda m: (m["split"]("a 'b c' \"d\\\"e\" # f", comments=True), m["quote"]("a b")),
        "fractions": lambda m: repr(m["Fraction"]("3/9") ** -2 + m["Fraction"](1.25) % 1),
    }[name]
    assert calls(module) == calls(vars(original))
    assert taps.output_extra() == {site: {"kind": "reach"} for site in sorted(taps.reached)}
    assert 0 < len(taps.reached) < len(sites)


class Truth:
    """A value that logs when its truth is tested."""

    def __init__(self, name, value, log):
        self.name, self.value, self.log = name, value, log
        self.flips = False  # whether the answer differs from call to call

    def __bool__(self):
        self.log.append(self.name)
        value = self.value
        self.value = value != self.flips
        return value

    def __lt__(self, other):
        return Truth(f"{self.name}<{other.name}", self.value, self.log)


CONTEXTS = (
    "1 if {} else 2",
    "1 if not ({}) else 2",
    "1 if ({}) or c else 2",
    "1 if (c if {} else ({})) else 2",
    "[i for i in (1,) if {}]",
    "not ({})",
    "[{}]",
)
CONDITIONS = ("a and b", "a or b", "not a", "a < b < c", "a and b or c", "not (a and b)", "a")


@pytest.mark.parametrize("context", CONTEXTS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_taps_do_not_test_a_value_again(context, condition):
    text = context.replace("{}", condition)
    plain = ast.parse(text, mode="eval")
    nodes = {
        project_location(node)
        for node in ast.walk(plain)
        if isinstance(node, ast.expr) and not isinstance(getattr(node, "ctx", None), ast.Store)
    }
    reach = [{"kind": "reach", "loc": loc, "site": str(loc)} for loc in nodes]
    variants = [(location, ()) for location in nodes] + [(None, reach)]

    def run(tree, values):
        log, taps = [], Taps()
        names = {
            name: Truth(name, value, log) for name, value in zip("abc", values, strict=True)
        }
        code = compile(ast.fix_missing_locations(tree), "x.py", "eval")
        result = eval(code, {"_taps": taps, **names})
        return log, getattr(result, "name", result)

    for values in product((False, True), repeat=3):
        expected = run(ast.parse(text, mode="eval"), values)
        for target, specs in variants:
            # A new one each time, because an instrument uses up its reach taps.
            instrument = Instrument("_taps", {}, target, specs)
            tree = instrument.visit(ast.parse(text, mode="eval"))
            assert instrument.found == (target is not None) and not instrument.reach_by_loc
            log, result = run(tree, values)
            assert log == expected[0], ast.unparse(tree)
            if context != "[{}]":
                assert result == expected[1]


DETERMINISTIC_TESTS = (
    "a < b < c and d",
    "d or a < b < c",
    "not (a < b < c) and d",
    "(a or b if c else d) and b",
    "b or (a if c else d)",
    "not (a if b else c) or d",
    "not (a or b) and c",
    "a and not b",
    "not (a < b < c)",
    "not (a and b)",
    "(a or b) is c and d",
    "d and (not a or b) is not c",
    "((a or b) is c or d) is b or a",
    "not a",
    "a",
)


@pytest.mark.parametrize("profile", ["targeted", "full"])
@pytest.mark.parametrize("condition", DETERMINISTIC_TESTS)
@pytest.mark.parametrize("context", ["if {}:\n    x = 1\n", "x = 1 if {} else 2\n", "x = {}\n"])
def test_deterministic_observation_does_not_test_a_value_again(
    context, condition, profile, tmp_path
):
    """The specs are those that the campaign sends, including the ones discovery leaves out."""
    text = context.format(condition)
    path = tmp_path / "module.py"
    path.write_text(text)
    specs = []
    for site in discover(load_source(path, tmp_path), profile):
        spec = {"loc": project_location(site.node), "site": site.id}
        if not site.probe:
            specs.append(spec | {"kind": "reach", "site": site.reach_id})
        if site.pure_condition:
            specs.append(spec | {"kind": "condition"})
        if site.chain_probe:
            specs.append(spec | {"kind": "chain", "op_names": ["<"] * len(site.node.ops)})
        if site.bool_probe:
            specs.append(
                spec
                | {
                    "kind": "boolop",
                    "arity": len(site.node.values),
                    "is_and": isinstance(site.node.op, ast.And),
                    "pure_terms": [is_pure_condition_ast(term) for term in site.node.values],
                }
            )

    def run(tree, values, flaky):
        log = []
        names = {n: Truth(n, v, log) for n, v in zip("abcd", values, strict=True)}
        if flaky:  # an object whose truth differs from call to call
            names["a"].flips = True
        exec(compile(ast.fix_missing_locations(tree), "x.py", "exec"), names | {"_taps": Taps()})
        return log

    for *values, flaky in product((False, True), repeat=5):
        instrument = Instrument("_taps", {}, None, specs)
        tree = instrument.visit(ast.parse(text))
        assert run(tree, values, flaky) == run(ast.parse(text), values, flaky), ast.unparse(tree)


def test_statement_taps_run_in_nested_blocks_before_the_statement():
    text = (
        "def f(log, x):\n"
        "    while x:\n"
        "        if x > 1:\n"
        "            x -= 1\n"
        "        else:\n"
        "            x -= 1; log.append(x)\n"
        "    else:\n"
        "        raise KeyError(log)\n"
    )
    tree = ast.parse(text)
    nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.AugAssign, ast.Raise))]
    specs = [
        {"kind": "reach", "loc": project_location(n), "site": f"{n.lineno}:{n.col_offset}"}
        for n in nodes
    ]
    taps = Taps()
    module = {"taps": taps}
    instrumented = Instrument("taps", {}, None, specs).visit(tree)
    exec(compile(ast.fix_missing_locations(instrumented), "x.py", "exec"), module)
    with pytest.raises(KeyError, match=r"\[0\]"):
        module["f"]([], 1)
    assert taps.reached == {"6:12", "8:8"}
    with pytest.raises(KeyError):
        module["f"]([], 2)
    assert taps.reached == {"4:12", "6:12", "8:8"}


# --- Verdicts ----------------------------------------------------------------------------

# rule: (known rule, mutated expression, replacement, arguments, arguments that skip it)
RULES = {
    "logical_operator": ("boolean-operator", "x and y", "(x or y)", "1, 0"),
    "logical_operand": ("boolean-operand", "x and y", "(x)", "1, 0"),
    "remove_not": ("unary-operator", "not x", "(x)", "1, 0"),
    "none_check": ("comparison-operator", "x is None", "(x is not None)", "None, 0"),
    "membership": ("comparison-operator", "x in y", "(x not in y)", "1, [1]"),
    "chained": ("comparison-operator", "0 < x <= y", "(0 <= x <= y)", "0, 5"),
    "arithmetic": ("arithmetic-operator", "x - y", "(x + y)", "5, 2"),
    "rounding": ("rounding-order", "x * y // 100", "(x // 100 * y)", "150, 3"),
    "minmax": ("call-substitution", "min(x, y)", "(max(x, y))", "1, 2"),
    "sort_order": ("sort-order", "sorted(x)", "(sorted(x, reverse=True))", "[2, 1], 0"),
    "slice_name": ("slice-boundary", "x[:y]", "(y + 1)", "[1, 2, 3], 1"),
    "slice_literal": ("integer-step", "x[1:]", "(2)", "[1, 2, 3], 0"),
    "condition_negation": ("condition-negation", "1 if x else 2", "(not x)", "1, 0"),
    "fallback": ("fallback-removal", "x.get('k', y)", "(x.get('k'))", "{}, 3"),
}
STATEMENTS = {
    "augassign": (
        "augassign-operator", "x -= y",
        "    if flag:\n        x += y\n    return x\n", "1, 2", "1, 2",
    ),
    "raise": (
        "exception-raise", "pass",
        "    if flag:\n        raise ValueError(x)\n    return y\n", "1, 2", "1, 2",
    ),
    "handler": (
        "exception-handler", "(())",
        "    try:\n        return x[y]\n    except KeyError:\n        return 'missing'\n",
        "{}, 1", "{1: 2}, 1",
    ),
}
MODES = {
    "default": {},
    "deterministic": {"deterministic": True},
    "audit": {"deterministic": True, "audit": True},
    "verify_survivors": {"verify_survivors": True},
}


def _function(rule, name):
    if rule in RULES:
        return f"def {name}(flag, x, y):\n    return flag and ({RULES[rule][1]})\n"
    return f"def {name}(flag, x, y):\n{STATEMENTS[rule][2]}"


def _test(row, name):
    rule, reach = row["Rule"], row["Reach"]
    if reach == "never":
        return f"def test_{name}():\n    assert callable({name})\n"
    arguments = RULES[rule][3] if rule in RULES else STATEMENTS[rule][3]
    skipped = arguments if rule in RULES else STATEMENTS[rule][4]
    call = f"{name}(1, {arguments})" if reach == "evaluated" else f"{name}(0, {skipped})"
    outcome = (
        f"    try:\n        result = {call}\n"
        "    except Exception as error:\n        result = type(error).__name__\n"
    )
    checked = "    assert result == EXPECTED[%r], result\n" % name if row["Assertion"] == "strong" else ""
    return f"def test_{name}():\n{outcome}{checked}"


def _expected_values(rows, namespace):
    """Record what the original functions return, which strong tests then require."""
    values = {}
    for name, row in rows:
        test = _test({**row, "Assertion": "weak"}, name).replace(
            f"def test_{name}():\n", "def run():\n"
        )
        exec(test + "    return locals().get('result')\n", namespace)
        values[name] = namespace["run"]()
    return values


@lru_cache(maxsize=None)
def _campaign(mode, base):
    """Run all rows of one mode in a single campaign, one function and test per row."""
    rows = [(f"f{i}", dict(p.values[0])) for i, p in enumerate(_pict_rows("broad-targeted"))]
    rows = [(name, row) for name, row in rows if mode == "source-only" or row["Mode"] == mode]
    source = "\n".join(_function(row["Rule"], name) for name, row in rows)
    namespace = {}
    exec(source, namespace)
    expected = _expected_values(rows, namespace)
    tests = "from shipping import *\nEXPECTED = %r\n" % expected
    directory = base / mode
    directory.mkdir()
    root = project(directory, source, tests + "\n".join(_test(row, name) for name, row in rows))
    loaded = load_source(root / "src" / "shipping.py", root)
    wanted = {}
    lines = source.splitlines()
    for edit in (e for site in discover(loaded, "targeted") for e in proposals(site)):
        name = next(
            line[4:].partition("(")[0]
            for line in reversed(lines[: edit.line])
            if line.startswith("def ")
        )
        rule = dict(rows)[name]["Rule"]
        spec = RULES[rule][:1] + RULES[rule][2:3] if rule in RULES else STATEMENTS[rule][:2]
        if (edit.rule, edit.replacement) == spec:
            assert name not in wanted
            wanted[name] = edit.id
    assert wanted.keys() == dict(rows).keys()
    options = {"profile": "source-only"} if mode == "source-only" else MODES[mode]
    report = Campaign(
        root,
        select(root, [], []),
        Options(jobs=4, timeout=60, only_ids=tuple(wanted.values()), **options),
    ).run()
    results = {result.edit.id: result for result in report.results}
    return {name: results[identity] for name, identity in wanted.items()}, report


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    base = tmp_path_factory.mktemp("broad")
    return lambda mode: _campaign(mode, base)


@pytest.mark.parametrize("mode", [*MODES, "source-only"])
def test_verdicts_follow_reach_and_assertions(mode, campaign):
    """Every PICT row, in every mode, and again with physical edits as the reference."""
    rows = {f"f{i}": p.values[0] for i, p in enumerate(_pict_rows("broad-targeted"))}
    results, report = campaign(mode)
    assert report.tests == len(results)
    problems = []
    for name, result in results.items():
        row = rows[name]
        if row["Reach"] != "evaluated":
            expected = {"unreached"}
        else:
            expected = {"killed"} if row["Assertion"] == "strong" else GAPS
        if mode == "source-only":
            evidence = {"source-replay"}
        elif row["Reach"] == "evaluated":
            evidence = {"replayed"}
        else:
            # Asking for every survivor to be run also runs the edits that no test reaches.
            evidence = {"source-replay"} if mode == "verify_survivors" else {"observed"}
        if result.status not in expected or result.evidence not in evidence:
            problems.append((row, result.status, result.evidence, result.detail))
    assert problems == []
    reached = sum(rows[name]["Reach"] == "evaluated" for name in results)
    if mode == "default":
        assert (report.probe_replays, report.source_runs) == (reached, 0)
    elif mode == "deterministic":
        # Survivors of the selected tests are confirmed once more on the whole suite.
        assert reached <= report.probe_replays <= 2 * reached
        assert report.source_runs == 0


SPAWNING_TEST = (
    "import subprocess, sys\n"
    "from shipping import total\n"
    "def test_total():\n"
    "    code = 'import sys; sys.path.insert(0, \"src\"); import shipping; print(shipping.total(3, 1))'\n"
    "    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)\n"
    "    assert out.stdout.strip() == '2'\n"
)


def test_reach_is_not_trusted_when_subprocesses_run_the_code(tmp_path):
    root = project(tmp_path, "def total(a, b):\n    return a - b\n", SPAWNING_TEST)
    report = Campaign(root, select(root, [], []), Options()).run()
    (result,) = report.results
    assert (result.status, result.evidence) == ("error", "source-replay")
    assert "--trace-subprocesses" in result.detail
    traced = Campaign(root, select(root, [], []), Options(trace_subprocesses=True)).run()
    assert [r.status for r in traced.results] == ["killed"]


@pytest.mark.parametrize("start", ["spawn", "forkserver", "preload", "interpreter"])
def test_reach_is_not_trusted_when_other_interpreters_run_the_code(start, tmp_path):
    if start == "interpreter":
        if sys.version_info < (3, 14):
            pytest.skip("needs InterpreterPoolExecutor")
        pool = "InterpreterPoolExecutor(1)"
    else:
        method = "forkserver" if start == "preload" else start
        pool = f"ProcessPoolExecutor(1, multiprocessing.get_context({method!r}))"
    # The arguments of the fork server then contain the name of the resource tracker.
    preload = "['multiprocessing.resource_tracker']" if start == "preload" else "['__main__']"
    # At the root, because a new interpreter does not know pytest's `pythonpath`.
    (tmp_path / "shipping.py").write_text("def total(a, b):\n    return a * b\n")
    (tmp_path / "test_shipping.py").write_text(
        "import multiprocessing\n"
        "import concurrent.futures as futures\n"
        "import shipping\n"
        "def test_total():\n"
        f"    multiprocessing.set_forkserver_preload({preload})\n"
        f"    with futures.{pool} as pool:\n"
        "        assert pool.submit(shipping.total, 3, 4).result() == 12\n"
    )
    report = Campaign(tmp_path, select(tmp_path, ["shipping.py"], []), Options()).run()
    # The failure happens where activation is not observed, which must stay visible.
    assert [item.status for item in report.results] == ["error"]
    assert report.exit_code == 3


def _tracker_command(monkeypatch):
    """The arguments with which this Python version starts its resource tracker."""
    import _posixsubprocess
    from multiprocessing.resource_tracker import ResourceTracker

    commands = []

    def record(argv, *_):
        commands.append(argv)
        raise OSError("not started")

    monkeypatch.setattr(_posixsubprocess, "fork_exec", record)
    with pytest.raises(OSError, match="not started"):
        ResourceTracker().ensure_running()
    return commands[0]


@pytest.fixture
def no_startup_modules(monkeypatch):
    """Some Python distributions come with a `sitecustomize` of their own."""
    monkeypatch.delenv("PYTHONPATH", raising=False)
    names = ("sitecustomize.py", "usercustomize.py")
    kept = [e for e in sys.path if not any(Path(e, name).exists() for name in names)]
    monkeypatch.setattr(sys, "path", kept)
    monkeypatch.setattr(site_module, "getsitepackages", list)
    monkeypatch.setattr(site_module, "ENABLE_USER_SITE", False)


def test_only_the_resource_tracker_itself_is_no_child(monkeypatch, no_startup_modules):
    command = _tracker_command(monkeypatch)
    assert _is_resource_tracker(command)
    assert _is_resource_tracker([os.fsencode(item) for item in command])
    code = command[-1]
    for other in (
        [*command[:-1], f"{code};import shipping"],
        [*command[:-1], f"import shipping;{code}"],
        [*command[:-1], "from multiprocessing.forkserver import main; "
         "main(3, 4, ['multiprocessing.resource_tracker'])"],
        [*command[:-2], "-m", "multiprocessing.resource_tracker"],
        ["/venv/multiprocessing.resource_tracker/python", *command[1:]],
        [command[0], "-i", *command[1:]],
        [*command, "x"],
        [code],
        [],
    ):
        assert not _is_resource_tracker(other), other


@pytest.mark.parametrize("name", ["sitecustomize", "usercustomize"])
@pytest.mark.parametrize("place", ["PYTHONPATH", "sys.path", "site-packages", "user site"])
def test_resource_tracker_that_runs_a_startup_module_is_a_child(
    name, place, monkeypatch, no_startup_modules, tmp_path
):
    command = _tracker_command(monkeypatch)
    if place == "PYTHONPATH":
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/nowhere", str(tmp_path)]))
    elif place == "sys.path":
        monkeypatch.setattr(sys, "path", [*sys.path, str(tmp_path)])
    elif place == "site-packages":
        monkeypatch.setattr(site_module, "getsitepackages", lambda: [str(tmp_path)])
    else:
        monkeypatch.setattr(site_module, "getusersitepackages", lambda: str(tmp_path))
        monkeypatch.setattr(site_module, "ENABLE_USER_SITE", True)
    assert _is_resource_tracker(command)
    (tmp_path / f"{name}.py").write_text("import shipping\n")
    importlib.invalidate_caches()
    assert not _is_resource_tracker(command)
    assert _is_resource_tracker(command, str(tmp_path))  # our own tracing hook
    monkeypatch.setattr(site_module, "ENABLE_USER_SITE", False)
    assert _is_resource_tracker(command) == (place == "user site")


@pytest.mark.parametrize("flags", [[], ["-S"]])
def test_startup_modules_do_not_matter_to_a_child_without_site(flags, tmp_path):
    (tmp_path / "sitecustomize.py").write_text("")
    code = (
        "import sys\n"
        f"sys.path[:0] = [{str(Path(broad.__file__).parents[1])!r}, {str(tmp_path)!r}]\n"
        "from subprocess import _args_from_interpreter_flags as flags\n"
        "from targeted_mutation_python.worker import _is_resource_tracker\n"
        "main = 'from multiprocessing.resource_tracker import main;main(3)'\n"
        "print(_is_resource_tracker([sys.executable, *flags(), '-c', main]))\n"
    )
    out = subprocess.run(
        [sys.executable, *flags, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == str(bool(flags))


def test_code_in_threads_that_tracing_misses_is_not_unreached(tmp_path):
    """Before Python 3.12, coverage does not see threads started with `_thread`."""
    root = project(
        tmp_path,
        "def total(a, b):\n    return a + b\ndef less(a, b):\n    return a < b\n",
        "import _thread\n"
        "from shipping import less, total\n"
        "def test_thread():\n"
        "    done, out = _thread.allocate_lock(), []\n"
        "    done.acquire()\n"
        "    def work():\n"
        "        try:\n"
        "            out.extend([total(1, 2), less((1,), (2,))])\n"
        "        finally:\n"
        "            done.release()\n"
        "    _thread.start_new_thread(work, ())\n"
        "    assert done.acquire(timeout=30)\n"
        "    assert out == [3, True]\n",
    )
    report = Campaign(root, select(root, [], []), Options(deterministic=True)).run()
    assert {r.edit.replacement: r.status for r in report.results} == {
        "(a - b)": "killed",
        "(a <= b)": "source-survivor",
        "(a >= b)": "killed",
    }


@pytest.mark.parametrize("profile", ["targeted", "full"])
@pytest.mark.parametrize("blind", ["thread", "coverage"])
def test_every_edit_of_observed_arithmetic_counts_as_evaluated(
    blind, profile, tmp_path, monkeypatch
):
    """`rounding-order` has no use for the operands, but it needs to know they were there."""
    start = "_thread.start_new_thread(work, ())"
    if blind == "coverage":  # what `_thread` does to coverage before Python 3.12
        monkeypatch.setattr(campaign_module, "_affected_tests", lambda *_: ())
        start = "work()"
    # `full` edits the file. The tracing that then notices the edit misses such threads
    # before Python 3.12 as well, which has to stay visible.
    traced = blind == "coverage" or profile == "targeted" or sys.version_info >= (3, 12)
    reached = "killed" if traced else "error"
    root = project(
        tmp_path,
        "def enough(a, b):\n    return a * b // 3 >= 1\n"
        "def flipped(a, b):\n    return 1 <= a * b // 3\n"
        "def unused(a, b):\n    return a * b // 3 >= 1\n",
        "import _thread\n"
        "from shipping import enough, flipped\n"
        "def test_thread():\n"
        "    done, out = _thread.allocate_lock(), []\n"
        "    done.acquire()\n"
        "    def work():\n"
        "        try:\n"
        "            out.extend([enough(2, 2), flipped(2, 2)])\n"
        "        finally:\n"
        "            done.release()\n"
        f"    {start}\n"
        "    assert done.acquire(timeout=30)\n"
        "    assert out == [True, True]\n",
    )
    options = Options(deterministic=True, profile=profile, rules=("rounding-order",))
    report = Campaign(root, select(root, [], []), options).run()
    assert sorted((r.edit.line, r.status) for r in report.results) == [
        (2, reached),
        (2, reached),
        (4, reached),
        (4, reached),
        (6, "unreached"),
        (6, "unreached"),
    ]


@pytest.mark.parametrize("profile", ["targeted", "full"])
@pytest.mark.parametrize(
    ("condition", "answer", "replacements"),
    [
        (
            "enabled and (value or default) is default",
            False,
            {"(enabled)", "(enabled or (value or default) is default)"},
        ),
        ("enabled and default is not (value or default)", True, {"(enabled)"}),
        # The checks of the outer and the inner operator are both needed.
        ("enabled and (not value or enabled) is enabled", True, {"(enabled)"}),
        ("enabled and (not value or enabled) == enabled", True, {"(enabled)"}),
        ("(value or default) is default", False, {"(True)"}),
        ("(not value or enabled) is enabled", True, {"(True)", "(enabled)"}),
    ],
)
def test_truth_tests_inside_identity_checks_are_side_effects(
    condition, answer, replacements, profile, tmp_path
):
    """These edits keep every result, but no longer ask ``value`` for its truth."""
    root = project(
        tmp_path,
        "def pick(enabled, value, default):\n"
        f"    if {condition}:\n"
        "        return True\n",
        "from shipping import pick\n"
        "class Value:\n"
        "    asked = 0\n"
        "    def __bool__(self):\n"
        "        self.asked += 1\n"
        f"        return {answer}\n"
        "def test_pick():\n"
        "    value = Value()\n"
        "    assert pick(True, value, object())\n"
        "    assert value.asked == 1\n",
    )
    if profile == "targeted":
        replacements = replacements - {"(True)"}  # `condition-constant` is only in `full`
    source = load_source(root / "src" / "shipping.py", root)
    chosen = {
        edit.id: edit.replacement
        for site in discover(source, profile)
        for edit in proposals(site)
        if edit.replacement in replacements
    }
    assert set(chosen.values()) == replacements
    if chosen:
        options = Options(deterministic=True, profile=profile, only_ids=tuple(chosen))
        report = Campaign(root, select(root, [], []), options).run()
        found = {(r.edit.replacement, r.status) for r in report.results}
        assert found == {(replacement, "killed") for replacement in replacements}


@pytest.mark.parametrize(
    ("text", "evidence"),
    [
        ("inspect.getsource(shipping.total)", "replayed"),
        ("inspect.getsource(shipping)", "replayed"),
        ("shipping.__loader__.get_source('shipping')", "replayed"),
        ("linecache.clearcache() or inspect.getsource(shipping.total)", "source-replay"),
        ("open(shipping.__file__).read()", "source-replay"),
        ("Path(shipping.__file__).read_text()", "source-replay"),
        ("os.fdopen(os.open(shipping.__file__, os.O_RDONLY)).read()", "source-replay"),
        ("pkgutil.get_data('shipping', 'shipping.py').decode()", "source-replay"),
        ("TEXT", "source-replay"),
    ],
)
def test_source_inspection_sees_the_edit(text, evidence, tmp_path):
    """The test passes whenever the source text and the behavior belong together."""
    root = project(
        tmp_path,
        "def total(a, b):\n    return a - b\n",
        "import inspect, linecache, os, pkgutil\n"
        "from pathlib import Path\n"
        "import shipping\n"
        + ("TEXT = Path(shipping.__file__).read_text()\n" if text == "TEXT" else "")
        + "def test_total():\n"
        f"    text = {text}\n"
        "    assert (shipping.total(3, 1) == 2) == ('a - b' in text)\n",
    )
    selection = select(root, [], [])
    (result,) = (report := Campaign(root, selection, Options()).run()).results
    assert (result.status, result.evidence) == ("source-survivor", evidence)
    assert (report.probe_replays, report.source_runs) == (1, evidence == "source-replay")
    (physical,) = Campaign(root, selection, Options(profile="source-only", rules=(
        "arithmetic-operator",
    ))).run().results
    assert physical.status == result.status


def test_only_reading_the_edited_file_during_tests_needs_a_physical_edit(tmp_path):
    """A report such as that of pytest-cov reads every source file after the tests."""
    root = project(
        tmp_path,
        "def total(a, b):\n    return a - b\n",
        "from pathlib import Path\n"
        "from shipping import total\n"
        "def test_total():\n"
        "    Path(__file__).read_text()\n"
        "    assert total(3, 1)\n",
    )
    (root / "conftest.py").write_text(
        "from pathlib import Path\n"
        "import shipping\n"
        "def pytest_sessionfinish():\n"
        "    assert 'a - b' in Path(shipping.__file__).read_text()\n"
    )
    (result,) = (report := Campaign(root, select(root, [], []), Options()).run()).results
    assert (result.status, result.evidence) == ("source-survivor", "replayed")
    assert (report.probe_replays, report.source_runs) == (1, 0)


@pytest.mark.parametrize(
    "condition", ["(a or b if flag else c)", "not (a or b)", "a < b < c", "not (a < b < c)"]
)
@pytest.mark.parametrize("profile", ["targeted", "full"])
def test_deterministic_reaches_what_the_plain_run_reaches(condition, profile, tmp_path):
    truth = "or" if condition.startswith("not") else "and"
    root = project(
        tmp_path,
        "def pick(a, b, c, flag, x, y):\n"
        f"    if {condition} {truth} (x - y):\n"
        "        return 1\n"
        "    return 0\n",
        "from shipping import pick\n"
        "class Once:\n"
        "    'True when it is asked first, then False.'\n"
        "    asked = False\n"
        "    def __bool__(self):\n"
        "        self.asked, before = True, self.asked\n"
        "        return not before\n"
        "    def __lt__(self, other):\n"
        "        return self\n"
        "class Yes:\n"
        "    def __lt__(self, other):\n"
        "        return True\n"
        "def test_pick():\n"
        f"    b = Yes() if '<' in {condition!r} else False\n"
        "    assert pick(Once(), b, 0, True, 2, 2) == 0\n",
    )
    report = Campaign(
        root,
        select(root, [], []),
        Options(deterministic=True, profile=profile, rules=("arithmetic-operator",)),
    ).run()
    assert ("(x + y)", "killed") in {(r.edit.replacement, r.status) for r in report.results}


def test_modules_run_by_runpy_are_observed(tmp_path):
    root = project(
        tmp_path,
        "def total(a, b):\n    return a * b\n"
        "def rest(a, b):\n    return a % b\n"
        "def unused(a, b):\n    return a ** b\n",
        "import runpy, types\n"
        "def test_total():\n"
        "    names = runpy.run_module('shipping')\n"
        "    assert names['total'](4, 2) == 8\n"
        "    names['rest'](4, 2)\n"
        "def test_other_globals():\n"
        "    import shipping\n"
        "    assert types.FunctionType(shipping.total.__code__, {})(4, 2) == 8\n",
    )
    found = {}
    for profile in ("targeted", "source-only"):
        options = Options(profile=profile, rules=("arithmetic-operator",))
        report = Campaign(root, select(root, [], []), options).run()
        assert report.tests == 2
        found[profile] = {
            (r.edit.expression, r.edit.replacement): r.status for r in report.results
        }
    assert found["targeted"] == {
        ("a * b", "(a / b)"): "killed",
        ("a % b", "(a * b)"): "source-survivor",
        ("a ** b", "(a * b)"): "unreached",
    }
    assert found["targeted"].items() <= found["source-only"].items()


def test_child_that_only_the_full_rerun_starts_gets_the_edit(tmp_path):
    """The selected test passes. The other one starts a child, which must run the edit."""
    child = "import sys; sys.path.insert(0, 'src'); import shipping; print(shipping.total(3, 1))"
    root = project(
        tmp_path,
        "def total(a, b):\n    return a - b\n",
        "import subprocess, sys\n"
        "from shipping import total\n"
        "SEEN = []\n"
        "def test_first():\n"
        "    SEEN.append(total(3, 1))\n"
        "def test_second():\n"
        "    if SEEN != [2]:\n"
        f"        command = [sys.executable, '-c', {child!r}]\n"
        "        assert subprocess.check_output(command).strip() == b'2'\n",
    )
    options = Options(deterministic=True, trace_subprocesses=True)
    (result,) = (report := Campaign(root, select(root, [], []), options).run()).results
    assert (result.status, result.evidence) == ("killed", "source-replay")
    assert (report.probe_replays, report.source_runs) == (2, 1)


@pytest.mark.parametrize("start", ["subprocess", "spawn"])
def test_child_that_hangs_only_with_the_original_code_is_no_timeout(start, tmp_path):
    """The edited parent waits for a child that never agrees, unless it runs the edit too."""
    (tmp_path / "shipping.py").write_text("def total(a, b):\n    return a - b\n")
    (tmp_path / "helper.py").write_text(
        "import sys, time\nimport shipping\n"
        "def agree(expected):\n"
        "    for _ in range(600):\n"
        "        if shipping.total(3, 1) == expected:\n"
        "            return\n"
        "        time.sleep(0.1)\n"
        "if __name__ == '__main__':\n"
        "    agree(int(sys.argv[1]))\n"
    )
    wait = (
        "subprocess.run([sys.executable, 'helper.py', str(result)], check=True)"
        if start == "subprocess"
        else "child = multiprocessing.get_context('spawn').Process(target=helper.agree, "
        "args=(result,)); child.start(); child.join()"
    )
    (tmp_path / "test_shipping.py").write_text(
        "import multiprocessing, subprocess, sys\nimport helper, shipping\n"
        "def test_total():\n"
        "    result = shipping.total(3, 1)\n"
        f"    if result != 2:\n        {wait}\n"
    )
    options = Options(timeout=15, baseline_timeout=120, timeout_as_killed=True)
    report = Campaign(tmp_path, select(tmp_path, ["shipping.py"], []), options).run()
    (result,) = report.results
    assert (result.status, result.evidence) == ("source-survivor", "source-replay"), result.detail
    assert (report.probe_replays, report.source_runs) == (1, 1)


@pytest.mark.parametrize("as_killed", [False, True])
@pytest.mark.parametrize("timed_out", [False, True])
@pytest.mark.parametrize("doubt", ["none", "spawned", "bypassed", "inactive"])
@pytest.mark.parametrize("stage", ["whole", "narrowed", "rerun"])
def test_every_doubtful_overlay_trial_is_replayed_on_disk(
    stage, doubt, timed_out, as_killed, tmp_path
):
    root = project(tmp_path, "def total(a, b):\n    return a + b\n", "")
    source = load_source(root / "src" / "shipping.py", root)
    (edit,) = [e for site in discover(source, "targeted") for e in proposals(site)]
    tests = ("test_a", "test_b")

    def passed(names):
        return Trial(
            code=0,
            collected=names,
            started=names,
            outcomes=tuple((name, "call", "passed") for name in names),
            active=True,
        )

    whole = passed(tests)
    if stage != "whole":
        whole.coverage = {"lines": {edit.path: {"2": ["test_a"]}}, "module_lines": {}}
    doubtful = {
        "none": {},
        "spawned": {"spawned": True},
        "bypassed": {"bypassed": True},
        "inactive": {"active": False},
    }[doubt]
    calls = []

    class FakeRunner:
        class workspace:
            seed = root

        def execute(self, storage, *, edit, args=()):
            narrowed = "test_a" in args
            calls.append((storage, narrowed))
            names = ("test_a",) if narrowed else tests
            trial = passed(names)
            if storage == "overlay" and narrowed == (stage == "narrowed"):
                if timed_out:
                    trial = Trial(active=True, timed_out=True)
                for name, value in doubtful.items():
                    setattr(trial, name, value)
            return trial

    campaign = Campaign(
        root, None, Options(deterministic=stage != "whole", timeout_as_killed=as_killed)
    )
    reached = {edit.reach_id: True}
    result, probe_runs, source_runs, *_ = campaign._evaluate(
        edit, None, FakeRunner(), whole, {}, reached
    )
    first = [("overlay", False)] if stage == "whole" else [("overlay", True)]
    replayed = doubt in {"spawned", "bypassed"} or doubt == "inactive" and not timed_out
    if stage == "rerun":
        expected = [*first, ("overlay", False)] + [("physical", False)] * replayed
    elif stage == "narrowed":
        expected = first + (
            [("physical", True), ("physical", False)]
            if replayed
            else [("overlay", False)] * (not timed_out)
        )
    else:
        expected = first + [("physical", False)] * replayed
    assert calls == expected
    assert (probe_runs, source_runs) == tuple(
        sum(storage == name for storage, _ in calls) for name in ("overlay", "physical")
    )
    if timed_out and not replayed:
        expected_status = "killed" if as_killed and doubt == "none" else "timeout"
    else:
        expected_status = "source-survivor"
    assert result.status == expected_status


def test_import_time_edits_count_as_reached(tmp_path):
    root = project(
        tmp_path,
        "import os\nBASE = len(os.sep)\nLIMIT = BASE + BASE\ndef f():\n    return LIMIT\n",
        "from shipping import f\ndef test_f():\n    assert f() == 2\n",
    )
    report = Campaign(root, select(root, [], []), Options(deterministic=True)).run()
    assert [(r.edit.replacement, r.status, r.evidence) for r in report.results] == [
        ("(BASE - BASE)", "killed", "replayed")
    ]


# --- Selecting rules ---------------------------------------------------------------------

MIXED = "def f(a, b):\n    if a < b and a in (1, 2):\n        return a + b\n    return 'x'\n"


def listed(root, capsys, *arguments):
    code = cli.main(["analyze", "--root", str(root), "--list", "--format", "json", *arguments])
    out, err = capsys.readouterr()
    return code, Counter(r["rule"] for r in json.loads(out)["results"]) if code == 0 else err


def test_rule_selects_first_and_exclude_rule_then_removes(tmp_path, capsys):
    root = project(tmp_path, MIXED, "def test_x(): pass\n")
    everything = listed(root, capsys)[1]
    assert everything == {
        "comparison-operator": 3, "boolean-operator": 1, "boolean-operand": 2, "arithmetic-operator": 1,
    }
    comparisons = ["--rule", "comparison-operator", "--rule", "comparison-threshold"]
    assert listed(root, capsys, *comparisons) == (0, {"comparison-operator": 3})
    assert listed(root, capsys, *comparisons, "--exclude-rule", "comparison-operator") == (0, {})
    assert listed(root, capsys, "--rule", "string-literal", "--full") == (0, {"string-literal": 1})
    assert listed(root, capsys, "--conventional") == (0, {"comparison-operator": 2})


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--rule", "arithmetic"], "Unknown rule 'arithmetic'"),
        (["--rule", "string-literal:messages"], "Did you mean 'string-literal'?"),
        (["--rule", "string-literal"], "use --mutators full or --mutators source-only"),
        (["--rule", "comparison-threshold", "--source-only"], "use --mutators targeted or --mutators full"),
        (["--rule", "git-revert"], "requires --since and --undo-changes"),
        (["--rule", ""], "Unknown rule ''"),
    ],
)
def test_rule_without_candidates_is_a_usage_error(arguments, message, tmp_path, capsys):
    root = project(tmp_path, MIXED, "def test_x(): pass\n")
    code, err = listed(root, capsys, *arguments)
    assert code == 1
    assert message in err


def test_directives_of_unselected_rules_are_not_reported_as_unused(tmp_path, capsys):
    source = "def f(a, b):\n    return a + b  # tmt:ignore[arithmetic-operator] fine\n"
    root = project(tmp_path, source, "def test_x(): pass\n")
    arguments = ["analyze", "--root", str(root), "--list"]
    assert cli.main([*arguments, "--rule", "comparison-operator"]) == 0
    assert "tmt:ignore" not in capsys.readouterr().err
    assert cli.main([*arguments, "--exclude-rule", "arithmetic-operator"]) == 0
    assert "Redundant tmt:ignore" in capsys.readouterr().err


def test_help_explains_the_profiles_and_names_every_rule(capsys):
    assert cli.main(["analyze", "--help"]) == 0
    out = capsys.readouterr().out
    assert all(rule in out for rule in KNOWN_RULES)
    assert "--rule comparison-operator --rule comparison-threshold --rule comparison-margin" in out
