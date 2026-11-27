"""Tests for targeted observation reuse in --full mutation campaigns."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from targeted_mutation_python.campaign import Campaign, Options
from targeted_mutation_python.model import (
    ArithCompareObservation,
    BoolOpObservation,
    ConditionObservation,
    Edit,
    Observation,
    eval_int_binop,
    eval_int_unaryop,
    is_pure_scalar_type,
    is_pure_truthy_type,
)
from targeted_mutation_python.runner import Trial
from targeted_mutation_python.scope import select


def _make_project(tmp_path: Path, src: str, tests: str, name: str = "app.py") -> Path:
    (tmp_path / name).write_text(src, encoding="utf-8")
    (tmp_path / "test_app.py").write_text(tests, encoding="utf-8")
    return tmp_path


def _run_campaign(
    root: Path,
    *,
    profile: str = "full",
    deterministic: bool = True,
    audit: bool = True,
    verify_survivors: bool = False,
    paths: list[str] | None = None,
):
    selection = select(root, paths or ["app.py"], [], None, ())
    options = Options(
        profile=profile,
        deterministic=deterministic,
        audit=audit,
        verify_survivors=verify_survivors,
        test_args=("-p", "no:cacheprovider"),
    )
    return Campaign(root, selection, options).run()


# ---------------------------------------------------------------------------
# Unit tests for model.py observation evaluators
# ---------------------------------------------------------------------------


def test_observation_literal_change_nearest_prevents_representative_miss():
    """Observing 4800 then 4999 must detect change for threshold 4999."""
    obs = Observation()
    obs.add(4800, 5000, "t::first")
    obs.add(4999, 5000, "t::second")
    obs.add(5000, 5000, "t::third")
    # 4999 was observed, so changing 5000 -> 4999 flips 4999 >= 5000 (False -> True).
    verdict, test = obs.literal_change(">=", 5000, 4999)
    assert verdict == "changed"
    assert test == "t::second"
    # Changing 5000 -> 5001 flips 5000 >= 5000 (True -> False).
    verdict2, test2 = obs.literal_change(">=", 5000, 5001)
    assert verdict2 == "changed"
    assert test2 == "t::third"

    # Without 4999, 5000 -> 4999 is provably same across {4800, 5000}.
    obs_gap = Observation()
    obs_gap.add(4800, 5000, "t::first")
    obs_gap.add(5000, 5000, "t::third")
    assert obs_gap.literal_change(">=", 5000, 4999) == ("same", None)


def test_observation_literal_change_equality_and_float_and_str():
    obs_int = Observation()
    obs_int.add(0, 200, "t::zero")
    obs_int.add(404, 200, "t::nf")
    assert obs_int.literal_change("==", 200, 199) == ("same", None)
    assert obs_int.literal_change("==", 200, 201) == ("same", None)
    obs_int.add(199, 200, "t::near")
    assert obs_int.literal_change("==", 200, 199) == ("changed", "t::near")
    # Diff -10 is beyond nearest_below (-1), so exact equality is unknown.
    assert obs_int.literal_change("==", 200, 190) == ("unknown", None)

    obs_float = Observation()
    obs_float.add(0.0, 0.5, "t::lo")
    obs_float.add(2.0, 0.5, "t::hi")
    assert obs_float.literal_change(">=", 0.5, 1.5) == ("same", None)
    assert obs_float.literal_change(">=", 0.5, -0.5) == ("changed", "t::lo")
    assert obs_float.literal_change("==", 0.5, -0.5) == ("unknown", None)
    assert obs_float.literal_change("==", 0.5, 1.5) == ("same", None)

    obs_str = Observation()
    obs_str.add("fp32", "fp16", "t::s1")
    assert obs_str.literal_change("==", "fp16", "") == ("same", None)
    assert obs_str.literal_change("!=", "fp16", "") == ("same", None)
    # "fp32" > "fp16" (True) and "fp32" > "" (True) -> same;
    # "<" also False vs False -> same.
    assert obs_str.literal_change("<", "fp16", "") == ("same", None)
    obs_str.add("", "fp16", "t::empty")
    assert obs_str.literal_change("==", "fp16", "") == ("changed", "t::empty")


def test_condition_and_boolop_and_arith_unit_models():
    cond = ConditionObservation()
    cond.record(True, "t::1")
    assert cond.evaluate_constant(True) == ("same", None)
    assert cond.evaluate_constant(False) == ("changed", "t::1")
    cond.record(False, "t::2")
    assert cond.evaluate_constant(True) == ("changed", "t::2")
    assert cond.evaluate_constant(False) == ("changed", "t::1")

    class CustomBool:
        def __bool__(self):
            return True

    cond_bad = ConditionObservation()
    cond_bad.record(CustomBool(), "t::c")
    assert cond_bad.unknown is True
    assert cond_bad.evaluate_constant(True) == ("unknown", None)

    bop = BoolOpObservation(arity=2)
    bop.hits = 2
    bop.record_term(0, False, "t::b")
    # Term 1 was never evaluated (short-circuited) -> dropping it is always same
    # even when term 1 is syntactically impure.
    assert bop.evaluate_operand_drop(True, 1, False, False) == ("same", None)
    assert bop.evaluate_operand_drop(True, 0, True, True) == ("unknown", None)

    bop_all_true = BoolOpObservation(arity=2)
    bop_all_true.hits = 1
    bop_all_true.record_term(0, 1, "t::v")
    bop_all_true.record_term(1, 2, "t::v")
    # Dropping first truthy term in value context preserves return value (2).
    assert bop_all_true.evaluate_operand_drop(True, 0, True, False) == ("same", None)
    # Dropping last term in value context changes 2 -> 1, so unknown; in bool context same.
    assert bop_all_true.evaluate_operand_drop(True, 1, True, False) == ("unknown", None)
    assert bop_all_true.evaluate_operand_drop(True, 1, True, True) == ("same", None)
    # Operator swap and -> or is same only in bool context with pure tail.
    assert bop_all_true.evaluate_operator_swap(True, True, True) == ("same", None)
    assert bop_all_true.evaluate_operator_swap(True, True, False) == ("unknown", None)
    assert bop_all_true.evaluate_operator_swap(True, False, True) == ("unknown", None)

    assert eval_int_binop("Div", 5, 0) == ("error", None)
    assert eval_int_binop("LShift", 1, -1) == ("error", None)
    assert eval_int_binop("LShift", 1, 5000) == ("unknown", None)
    assert eval_int_binop("Pow", 2, 100) == ("unknown", None)
    assert eval_int_binop("Add", 3, 4) == ("ok", 7)
    assert eval_int_unaryop("USub", 5) == -5
    assert eval_int_unaryop("Invert", 0) == -1
    assert eval_int_unaryop("Identity", 5) == 5

    arith = ArithCompareObservation(hits=1, changed_ops={"Sub": "t::a"})
    assert arith.evaluate_op("Sub") == ("changed", "t::a")
    assert arith.evaluate_op("Mult") == ("same", None)


# ---------------------------------------------------------------------------
# E2E tests with --full --deterministic --audit
# ---------------------------------------------------------------------------


def test_e2e_compare_literals_int_float_str_and_signed(tmp_path: Path):
    src = """\
def qualifies(price):
    return price >= 5000

def left_bound(price):
    return 5000 <= price

def negative_limit(x):
    return x >= -5

def score_ok(score):
    return score >= 0.5

def is_ok_status(code):
    return code == 200

def is_fp16(dtype):
    return dtype == "fp16"

def is_fp16_left(dtype):
    return "fp16" == dtype
"""
    tests = """\
from app import (
    is_fp16,
    is_fp16_left,
    is_ok_status,
    left_bound,
    negative_limit,
    qualifies,
    score_ok,
)

def test_all():
    assert not qualifies(4800)
    assert qualifies(5000)
    assert not left_bound(4800)
    assert left_bound(5000)
    assert not negative_limit(-10)
    assert negative_limit(10)
    assert not score_ok(0.0)
    assert score_ok(2.0)
    assert not is_ok_status(0)
    assert not is_ok_status(404)
    assert not is_fp16("fp32")
    assert not is_fp16_left("fp32")
"""
    root = _make_project(tmp_path, src, tests)
    report = _run_campaign(root, profile="full", deterministic=True, audit=True)
    assert not any(r.status == "audit-disagreement" for r in report.results)
    assert not any(r.status == "error" for r in report.results)

    observed_rules = {
        (r.edit.rule, r.edit.expression, r.edit.replacement)
        for r in report.results
        if r.status == "input-gap" and r.evidence == "observed"
    }
    # integer-step on cost >= 5000 (4999) and 5000 <= cost (4999)
    assert ("integer-step", "5000", "(4999)") in observed_rules
    # signed negative constant -5 -> -4, -6, +5 all undistinguished across {-10, 10}
    assert ("integer-step", "5", "(4)") in observed_rules
    assert ("integer-step", "5", "(6)") in observed_rules
    assert ("unary-operator", "-5", "(+5)") in observed_rules
    # float-step 0.5 -> 1.5 undistinguished across {0.0, 2.0}
    assert ("float-step", "0.5", "(1.5)") in observed_rules
    # equality integer-step 200 -> 199 and 201 undistinguished across {0, 404}
    assert ("integer-step", "200", "(199)") in observed_rules
    assert ("integer-step", "200", "(201)") in observed_rules
    # string-literal "fp16" -> "" undistinguished when only "fp32" observed
    assert ("string-literal", '"fp16"', "('')") in observed_rules
    assert report.avoided >= 10


def test_e2e_pure_condition_constant_and_side_effect_counterexamples(tmp_path: Path):
    src = """\
EVENTS = []

def record_side_effect():
    EVENTS.append("called")
    return True

class PropFlag:
    def __init__(self):
        self.reads = 0

    @property
    def active(self):
        self.reads += 1
        return True

class CustomTruthy:
    def __init__(self):
        self.checked = 0

    def __bool__(self):
        self.checked += 1
        return True

class OpaqueTensor:
    pass

def pure_grad(grad):
    if grad is None:
        return 0
    return 1

def pure_ifexp(flag):
    return 10 if flag else 20

def pure_while(flag):
    out = 0
    while flag:
        out += 1
    return out

def pure_in(mode):
    if mode in ("a", "b"):
        return 1
    return 0

def impure_call():
    if record_side_effect():
        return 1
    return 0

def impure_prop(obj):
    if obj.active:
        return 1
    return 0

def impure_custom_bool(obj):
    if obj:
        return 1
    return 0

def try_unbound(flag):
    if flag:
        local_x = True
    try:
        if local_x:
            return 1
    except UnboundLocalError:
        return -1
    return 0
"""
    tests = """\
from app import (
    CustomTruthy,
    EVENTS,
    OpaqueTensor,
    PropFlag,
    impure_call,
    impure_custom_bool,
    impure_prop,
    pure_grad,
    pure_ifexp,
    pure_in,
    pure_while,
    try_unbound,
)

def test_conditions():
    assert pure_grad(OpaqueTensor()) == 1
    assert pure_ifexp(True) == 10
    assert pure_while(False) == 0
    assert pure_in("a") == 1

    EVENTS.clear()
    assert impure_call() == 1
    assert EVENTS == ["called"]

    p = PropFlag()
    assert impure_prop(p) == 1
    assert p.reads == 1

    c = CustomTruthy()
    assert impure_custom_bool(c) == 1
    assert c.checked == 1

    assert try_unbound(True) == 1
    assert try_unbound(False) == -1
"""
    root = _make_project(tmp_path, src, tests)
    report = _run_campaign(root, profile="full", deterministic=True, audit=True)
    assert not any(r.status == "audit-disagreement" for r in report.results)
    assert not any(r.status == "error" for r in report.results)

    by_expr = {
        (r.edit.rule, r.edit.expression, r.edit.replacement): r
        for r in report.results
    }
    # Pure conditions pruned by observation
    assert by_expr[("condition-constant", "grad is None", "(False)")].evidence == "observed"
    assert by_expr[("condition-constant", "grad is None", "(False)")].status == "input-gap"
    ifexp_res = [
        r
        for r in report.results
        if r.edit.rule == "condition-constant"
        and r.edit.expression == "flag"
        and r.edit.replacement == "(True)"
        and r.edit.line == 33
    ]
    assert len(ifexp_res) == 1
    assert ifexp_res[0].status == "input-gap"
    assert ifexp_res[0].evidence == "observed"
    assert by_expr[("condition-constant", 'mode in ("a", "b")', "(True)")].evidence == "observed"
    # while False folded constant also matches --audit!
    while_res = [
        r
        for r in report.results
        if r.edit.rule == "condition-constant"
        and r.edit.expression == "flag"
        and r.edit.replacement == "(False)"
        and r.edit.line == 37
    ]
    assert len(while_res) == 1
    assert while_res[0].status == "input-gap"
    assert while_res[0].evidence == "observed"

    # Impure counterexamples MUST be killed, never pruned!
    assert by_expr[("condition-constant", "record_side_effect()", "(True)")].status == "killed"
    assert by_expr[("condition-constant", "obj.active", "(True)")].status == "killed"
    assert by_expr[("condition-constant", "obj", "(True)")].status == "killed"
    assert by_expr[("condition-constant", "local_x", "(True)")].status == "killed"


def test_e2e_boolop_short_circuit_and_value_context(tmp_path: Path):
    src = """\
LOG = []

def side_effect():
    LOG.append("hit")
    return True

def short_circuit_and(flag):
    if flag and side_effect():
        return 1
    return 0

def pure_bool_context(a, b):
    if a and b:
        return 1
    return 0

def value_context(a, b):
    return a and b
"""
    tests = """\
from app import LOG, pure_bool_context, short_circuit_and, value_context

def test_boolops():
    LOG.clear()
    assert short_circuit_and(False) == 0
    assert LOG == []
    assert pure_bool_context(True, True) == 1
    assert value_context(1, 2) == 2
"""
    root = _make_project(tmp_path, src, tests)
    report = _run_campaign(root, profile="full", deterministic=True, audit=True)
    assert not any(r.status == "audit-disagreement" for r in report.results)
    assert not any(r.status == "error" for r in report.results)

    by_key = {
        (r.edit.rule, r.edit.expression, r.edit.replacement): r
        for r in report.results
    }
    # Short-circuited impure second operand can still be safely pruned!
    sc_drop = by_key[("boolean-operand", "flag and side_effect()", "(flag)")]
    assert sc_drop.status == "input-gap"
    assert sc_drop.evidence == "observed"

    # Pure bool context: dropping a, dropping b, swapping and->or all pruned.
    for key in [
        ("boolean-operand", "a and b", "(b)"),
        ("boolean-operand", "a and b", "(a)"),
        ("boolean-operator", "a and b", "(a or b)"),
    ]:
        matched = [
            r
            for r in report.results
            if (r.edit.rule, r.edit.expression, r.edit.replacement) == key
            and r.edit.line == 13
        ]
        assert len(matched) == 1
        assert matched[0].status == "input-gap"
        assert matched[0].evidence == "observed"

    # Value context (line 18): dropping `a` preserves 2 -> pruned;
    # dropping `b` returns 1 != 2 -> killed; swapping `and`->`or` returns 1 != 2 -> killed.
    val_drop_a = [
        r
        for r in report.results
        if r.edit.line == 18
        and r.edit.rule == "boolean-operand"
        and r.edit.replacement == "(b)"
    ][0]
    val_drop_b = [
        r
        for r in report.results
        if r.edit.line == 18
        and r.edit.rule == "boolean-operand"
        and r.edit.replacement == "(a)"
    ][0]
    val_swap = [
        r
        for r in report.results
        if r.edit.line == 18 and r.edit.rule == "boolean-operator"
    ][0]
    assert val_drop_a.status == "input-gap" and val_drop_a.evidence == "observed"
    assert val_drop_b.status == "killed"
    assert val_swap.status == "killed"


def test_e2e_chained_compare_eval_once_and_short_circuit(tmp_path: Path):
    src = """\
CALLS = []

def bump(x):
    CALLS.append(x)
    return x

def in_range(x):
    return 0 <= bump(x) <= 10

def always_short(x):
    return 0 <= x <= 10
"""
    tests = """\
from app import CALLS, always_short, in_range

def test_chains():
    CALLS.clear()
    assert in_range(5) is True
    assert CALLS == [5]
    assert always_short(-3) is False
"""
    root = _make_project(tmp_path, src, tests)
    report = _run_campaign(root, profile="full", deterministic=True, audit=True)
    assert not any(r.status == "audit-disagreement" for r in report.results)
    assert not any(r.status == "error" for r in report.results)

    # In in_range (line 8), x=5 -> 0 <= 5 <= 10: changing <= to < or 0->1 or 10->9 is observed same.
    in_range_obs = {
        (r.edit.rule, r.edit.expression, r.edit.replacement)
        for r in report.results
        if r.edit.line == 8 and r.status == "input-gap" and r.evidence == "observed"
    }
    assert ("comparison-operator", "0 <= bump(x) <= 10", "(0 < bump(x) <= 10)") in in_range_obs
    assert ("comparison-operator", "0 <= bump(x) <= 10", "(0 <= bump(x) < 10)") in in_range_obs
    assert ("integer-step", "0", "(1)") in in_range_obs
    assert ("integer-step", "10", "(9)") in in_range_obs

    # In always_short (line 11), x=-3 -> 0 <= -3 is False so pair 1 is never evaluated:
    # pair 1 op change is observed input-gap, while literal 10 is unreached.
    short_pair1_op = [
        r
        for r in report.results
        if r.edit.line == 11
        and r.edit.rule == "comparison-operator"
        and r.edit.replacement == "(0 <= x > 10)"
    ][0]
    assert short_pair1_op.status == "input-gap"
    assert short_pair1_op.evidence == "observed"

    short_lit10 = [
        r
        for r in report.results
        if r.edit.line == 11
        and r.edit.rule == "integer-step"
        and r.edit.expression == "10"
    ]
    assert short_lit10
    assert all(r.status == "unreached" for r in short_lit10)


def test_e2e_arith_and_unary_in_compare(tmp_path: Path):
    src = """\
def sum_check(a, b):
    return a + b >= 10

def sum_killed(a, b):
    return a + b >= 10

def mul_zero(a, b):
    return a * b >= 0

def neg_zero(x):
    return -x >= 0

def float_sum(a, b):
    return a + b >= 10.0
"""
    tests = """\
from app import float_sum, mul_zero, neg_zero, sum_check, sum_killed

def test_arith():
    assert sum_check(10, 0) is True
    assert sum_killed(8, 3) is True
    assert mul_zero(5, 0) is True
    assert neg_zero(0) is True
    assert float_sum(10.0, 0.0) is True
"""
    root = _make_project(tmp_path, src, tests)
    report = _run_campaign(root, profile="full", deterministic=True, audit=True)
    assert not any(r.status == "audit-disagreement" for r in report.results)
    assert not any(r.status == "error" for r in report.results)

    # sum_check(10, 0): 10+0>=10 (True) == 10-0>=10 (True) -> pruned!
    sc = [
        r
        for r in report.results
        if r.edit.line == 2 and r.edit.rule == "arithmetic-operator"
    ][0]
    assert sc.status == "input-gap"
    assert sc.evidence == "observed"

    # sum_killed(8, 3): 8+3>=10 (True) != 8-3>=10 (False) -> killed!
    sk = [
        r
        for r in report.results
        if r.edit.line == 5 and r.edit.rule == "arithmetic-operator"
    ][0]
    assert sk.status == "killed"

    # mul_zero(5, 0): 5/0 and 5//0 raise ZeroDivisionError -> killed!
    mz = [
        r
        for r in report.results
        if r.edit.line == 8 and r.edit.rule == "arithmetic-operator"
    ]
    assert len(mz) == 2
    assert all(r.status == "killed" for r in mz)

    # neg_zero(0): -0 >= 0 == +0 >= 0 -> pruned!
    nz = [
        r
        for r in report.results
        if r.edit.line == 11 and r.edit.rule == "unary-operator"
    ][0]
    assert nz.status == "input-gap"
    assert nz.evidence == "observed"

    # float_sum(10.0, 0.0): non-int -> NOT pruned by arith-compare (replayed).
    fs = [
        r
        for r in report.results
        if r.edit.line == 14 and r.edit.rule == "arithmetic-operator"
    ][0]
    assert fs.evidence != "observed"


def test_review_regressions_soundness_and_audit(tmp_path: Path):
    """Regressions from Codex 6.2 Sol and 6.1 Terra reviews."""
    # 1. Metaclass __eq__ must never be invoked by pure-type guards.
    meta_eq_calls = []

    class TrickMeta(type):
        def __eq__(cls, other):
            meta_eq_calls.append(other)
            return True

    class TrickObj(metaclass=TrickMeta):
        pass

    assert is_pure_scalar_type(TrickObj) is False
    assert is_pure_truthy_type(TrickObj) is False
    assert meta_eq_calls == []

    # 2. Per-operator test attribution for string/bytes literal changes.
    obs_str = Observation()
    obs_str.add("a", "z", "t::first")
    obs_str.add("z", "z", "t::second")
    assert obs_str.literal_change("==", "z", "") == ("changed", "t::second")
    assert obs_str.literal_change("<", "z", "") == ("changed", "t::first")

    # 3. E2E soundness regressions with --full --deterministic --audit.
    src = """\
EVENTS = []

class SideEffectEq:
    def __eq__(self, other):
        EVENTS.append("eq")
        return True

class CountedFalse:
    def __init__(self):
        self.calls = 0

    def __bool__(self):
        self.calls += 1
        return False

class TempAdd:
    def __add__(self, other):
        return 1

    def __del__(self):
        EVENTS.append("del")

class CustomLt:
    def __lt__(self, other):
        return False

def eq_in_boolop(x):
    if (x == 1) and True:
        return 1
    return 0

def bool_count_if(x):
    if x and True:
        return 1
    return 0

def bool_count_not(x):
    return not (x and True)

def temp_lifetime(rhs):
    return TempAdd() + 1 < rhs()

def div_raises(a, b):
    return (a // b) < 0

def custom_chain(x):
    return x < 4 < 9

def nested_ifexp(flag):
    return 0 if (1 if flag else False) else 1
"""
    tests = """\
import pytest
from app import (
    CountedFalse,
    CustomLt,
    EVENTS,
    SideEffectEq,
    bool_count_if,
    bool_count_not,
    custom_chain,
    div_raises,
    eq_in_boolop,
    nested_ifexp,
    temp_lifetime,
)

def test_regressions():
    EVENTS.clear()
    assert eq_in_boolop(SideEffectEq()) == 1
    assert EVENTS == ["eq"]

    cf = CountedFalse()
    assert bool_count_if(cf) == 0
    assert cf.calls == 1

    cf2 = CountedFalse()
    assert bool_count_not(cf2) is True
    assert cf2.calls == 2

    EVENTS.clear()
    def rhs():
        EVENTS.append("rhs")
        return 5
    assert temp_lifetime(rhs) is True
    assert EVENTS == ["del", "rhs"]

    with pytest.raises(ZeroDivisionError):
        div_raises(1, 0)

    assert custom_chain(CustomLt()) is False
    assert nested_ifexp(True) == 0
"""
    root = _make_project(tmp_path, src, tests)
    report = _run_campaign(root, profile="full", deterministic=True, audit=True)
    assert not any(r.status == "audit-disagreement" for r in report.results)
    # CPython elides constant-only branch loads inside an IfExp-in-IfExp test
    # (`1` and `False` on line 50); every other mutant must complete without error.
    assert not any(
        r.status == "error"
        and not (
            r.edit.line == 50
            and r.edit.rule in {"integer-step", "boolean-literal"}
        )
        for r in report.results
    )

    # eq_in_boolop: dropping (x == 1) loses side effect -> must be killed, never pruned.
    eq_drop = [
        r
        for r in report.results
        if r.edit.line == 28
        and r.edit.rule == "boolean-operand"
        and r.edit.replacement == "(True)"
    ][0]
    assert eq_drop.status == "killed"

    # bool_count_not: dropping True reduces __bool__ calls 2 -> 1 -> must be killed.
    not_drop = [
        r
        for r in report.results
        if r.edit.line == 38
        and r.edit.rule == "boolean-operand"
        and r.edit.replacement == "(x)"
    ][0]
    assert not_drop.status == "killed"

    # div_raises: // -> * removes ZeroDivisionError -> must be killed, not unreached.
    div_mul = [
        r
        for r in report.results
        if r.edit.line == 44
        and r.edit.rule == "arithmetic-operator"
        and "*" in r.edit.replacement
    ][0]
    assert div_mul.status == "killed"

    # custom_chain: custom __lt__ makes pair 0 unknown -> neither op nor 4 pruned/unreached.
    chain_ops = [
        r
        for r in report.results
        if r.edit.line == 47 and r.edit.rule == "comparison-operator"
    ]
    assert all(r.evidence != "observed" for r in chain_ops)

    # nested_ifexp: inner `flag -> (True)` pruned and matches --audit!
    nested = [
        r
        for r in report.results
        if r.edit.line == 50
        and r.edit.rule == "condition-constant"
        and r.edit.expression == "flag"
        and r.edit.replacement == "(True)"
    ][0]
    assert nested.status == "input-gap"
    assert nested.evidence == "observed"


def test_review_r2_regressions(tmp_path: Path):
    """Regressions from Codex 6.2 Sol round 2 review."""
    src = """\
EVENTS = []

class FlipBool:
    def __init__(self):
        self.calls = 0

    def __bool__(self):
        self.calls += 1
        return self.calls > 1

class SideEffectItem:
    def __eq__(self, other):
        EVENTS.append("item_eq")
        return True

class CountedConst:
    def __init__(self, val):
        self.val = val
        self.calls = 0

    def __bool__(self):
        self.calls += 1
        return self.val

def nested_boolop_flip(x, y):
    if (x and True) or y:
        return 1
    return 0

def nested_boolop_eq(x, y):
    if (x == 1 and True) or y:
        return 1
    return 0

def list_eq_in_boolop(x, y):
    if (x or False) == (y or False):
        return 1
    return 0

def mixed_short_circuit_not(x):
    return not (x and True)

def multiline_neg_literal(x):
    return x < -(
        5
    )

def branch_nested_ifexp(flag, x):
    return x if ((2 if flag else 0) if True else 0) else 0
"""
    tests = """\
from app import (
    CountedConst,
    EVENTS,
    FlipBool,
    SideEffectItem,
    branch_nested_ifexp,
    list_eq_in_boolop,
    mixed_short_circuit_not,
    multiline_neg_literal,
    nested_boolop_eq,
    nested_boolop_flip,
)

def test_r2():
    fb = FlipBool()
    assert nested_boolop_flip(fb, False) == 0
    assert fb.calls == 1

    EVENTS.clear()
    assert nested_boolop_eq(SideEffectItem(), False) == 1
    assert EVENTS == ["item_eq"]

    EVENTS.clear()
    assert list_eq_in_boolop([SideEffectItem()], [SideEffectItem()]) == 1
    assert EVENTS == ["item_eq"]

    c_false = CountedConst(False)
    c_true = CountedConst(True)
    assert mixed_short_circuit_not(c_false) is True
    assert c_false.calls == 2
    assert mixed_short_circuit_not(c_true) is False
    assert c_true.calls == 1

    assert multiline_neg_literal(-5) is False
    assert branch_nested_ifexp(False, 42) == 0
"""
    root = _make_project(tmp_path, src, tests)
    report = _run_campaign(root, profile="full", deterministic=True, audit=True)
    assert not any(r.status == "audit-disagreement" for r in report.results)

    # nested_boolop_eq: dropping `x == 1` loses side effect -> killed.
    nested_eq = [
        r
        for r in report.results
        if r.edit.line == 31
        and r.edit.rule == "boolean-operand"
        and r.edit.replacement == "(True)"
    ][0]
    assert nested_eq.status == "killed"

    # list_eq_in_boolop: replacing condition with (True) loses item __eq__ -> killed.
    list_eq = [
        r
        for r in report.results
        if r.edit.line == 36
        and r.edit.rule == "condition-constant"
        and r.edit.replacement == "(True)"
    ][0]
    assert list_eq.status == "killed"

    # mixed_short_circuit_not: dropping True reduces c_false.calls 2->1 -> killed.
    mixed_drop = [
        r
        for r in report.results
        if r.edit.line == 41
        and r.edit.rule == "boolean-operand"
        and r.edit.replacement == "(x)"
    ][0]
    assert mixed_drop.status == "killed"

    # multiline_neg_literal: 5 -> 4 flips -5 < -5 (False) to -5 < -4 (True) -> killed, not unreached!
    ml_step = [
        r
        for r in report.results
        if r.edit.line == 45
        and r.edit.rule == "integer-step"
        and r.edit.replacement == "(4)"
    ][0]
    assert ml_step.status == "killed"

    # branch_nested_ifexp: flag -> (True) flips 0 -> 42 -> killed with active=True!
    br_ifexp = [
        r
        for r in report.results
        if r.edit.line == 49
        and r.edit.rule == "condition-constant"
        and r.edit.expression == "flag"
        and r.edit.replacement == "(True)"
    ][0]
    assert br_ifexp.status == "killed"


def test_checkpoint_preserves_test_name_for_extra_observations(tmp_path: Path):
    src = """\
def is_fp16(dtype):
    return dtype == "fp16"
"""
    tests = """\
from app import is_fp16

def test_weak():
    is_fp16("fp16")
"""
    root = _make_project(tmp_path, src, tests)
    ckpt = tmp_path / "ckpt.jsonl"
    sel = select(root, ["app.py"], [], None, ())
    opts = Options(
        profile="full",
        deterministic=True,
        checkpoint=ckpt,
        output_files=(ckpt,),
        test_args=("-p", "no:cacheprovider"),
    )
    first = Campaign(root, sel, opts).run()
    second = Campaign(root, sel, opts).run()
    assert second.resumed == len(first.results)
    first_str = [r for r in first.results if r.edit.rule == "string-literal"][0]
    second_str = [r for r in second.results if r.edit.rule == "string-literal"][0]
    assert first_str.status == "assertion-gap"
    assert first_str.test == "test_app.py::test_weak"
    assert second_str.test == first_str.test


# ---------------------------------------------------------------------------
# PICT matrix verification (verification/pict/full-targeted.tsv)
# ---------------------------------------------------------------------------


def _pict_rows():
    path = Path(__file__).resolve().parents[1] / "verification/pict/full-targeted.tsv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader)


class _FakeRunner:
    def __init__(self, tmp_path: Path, should_fail: bool = False):
        self.workspace = type("WS", (), {"seed": tmp_path})()
        self.should_fail = should_fail
        self.calls: list[str] = []

    def execute(self, route="baseline", **kwargs):
        self.calls.append(route)
        if self.should_fail:
            return Trial(
                code=1,
                collected=("t::a",),
                started=("t::a",),
                outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "failed")),
                active=True,
                failure_after_activation=True,
            )
        return Trial(
            code=0,
            collected=("t::a",),
            started=("t::a",),
            outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "passed")),
            active=not kwargs.get("_unreached", False),
        )


def _build_pict_case(category: str, state: str):
    obs_map: dict[str, Observation] = {}
    extra_map: dict[str, object] = {}
    chain_hits: dict[str, tuple[int, bool]] = {}

    if category == "compare_int_literal":
        edit = Edit(
            "e1", "a.py", 1, 1, 1, 5, 0, 4, "5000", "(4999)", "integer-step",
            obs_site_id="s1", obs_kind="compare-literal", obs_payload=(">=", 5000, 4999, False),
        )
        if state == "same_prunable":
            o = Observation()
            o.add(4800, 5000, "t::a")
            o.add(5000, 5000, "t::a")
            obs_map["s1"] = o
        elif state == "changed_infection":
            o = Observation()
            o.add(4999, 5000, "t::a")
            obs_map["s1"] = o
        elif state == "unknown_impure":
            o = Observation(hits=1, unknown=True)
            obs_map["s1"] = o
    elif category == "compare_float_literal":
        edit = Edit(
            "e2", "a.py", 1, 1, 1, 4, 0, 3, "0.5", "(1.5)", "float-step",
            obs_site_id="s2", obs_kind="compare-literal", obs_payload=(">=", 0.5, 1.5, False),
        )
        if state == "same_prunable":
            o = Observation()
            o.add(0.0, 0.5, "t::a")
            o.add(2.0, 0.5, "t::a")
            obs_map["s2"] = o
        elif state == "changed_infection":
            o = Observation()
            o.add(1.0, 0.5, "t::a")
            obs_map["s2"] = o
        elif state == "unknown_impure":
            obs_map["s2"] = Observation(hits=1, unknown=True)
    elif category == "compare_str_literal":
        edit = Edit(
            "e3", "a.py", 1, 1, 1, 7, 0, 6, '"fp16"', "('')", "string-literal",
            obs_site_id="s3", obs_kind="compare-literal", obs_payload=("==", "fp16", "", False),
        )
        if state == "same_prunable":
            o = Observation()
            o.add("fp32", "fp16", "t::a")
            obs_map["s3"] = o
        elif state == "changed_infection":
            o = Observation()
            o.add("fp16", "fp16", "t::a")
            obs_map["s3"] = o
        elif state == "unknown_impure":
            obs_map["s3"] = Observation(hits=1, unknown=True)
    elif category == "compare_eq_literal":
        edit = Edit(
            "e4", "a.py", 1, 1, 1, 4, 0, 3, "200", "(199)", "integer-step",
            obs_site_id="s4", obs_kind="compare-literal", obs_payload=("==", 200, 199, False),
        )
        if state == "same_prunable":
            o = Observation()
            o.add(0, 200, "t::a")
            o.add(404, 200, "t::a")
            obs_map["s4"] = o
        elif state == "changed_infection":
            o = Observation()
            o.add(199, 200, "t::a")
            obs_map["s4"] = o
        elif state == "unknown_impure":
            obs_map["s4"] = Observation(hits=1, unknown=True)
    elif category == "condition_const":
        edit = Edit(
            "e5", "a.py", 1, 1, 1, 13, 0, 12, "grad is None", "(True)", "condition-constant",
            obs_site_id="s5:cond", obs_kind="condition-const", obs_payload=(True,),
        )
        if state == "same_prunable":
            c = ConditionObservation()
            c.record(True, "t::a")
            extra_map["s5:cond"] = c
        elif state == "changed_infection":
            c = ConditionObservation()
            c.record(False, "t::a")
            extra_map["s5:cond"] = c
        elif state == "unknown_impure":
            extra_map["s5:cond"] = ConditionObservation(hits=1, unknown=True)
    elif category == "boolop_term":
        edit = Edit(
            "e6", "a.py", 1, 1, 1, 8, 0, 7, "a and b", "(a)", "boolean-operand",
            obs_site_id="s6:bool", obs_kind="bool-operand", obs_payload=(True, 1, True, True),
        )
        if state == "same_prunable":
            b = BoolOpObservation(arity=2, hits=1)
            b.record_term(0, False, "t::a")
            extra_map["s6:bool"] = b
        elif state == "changed_infection":
            b = BoolOpObservation(arity=2, hits=1)
            b.record_term(0, True, "t::a")
            b.record_term(1, False, "t::a")
            extra_map["s6:bool"] = b
        elif state == "unknown_impure":
            extra_map["s6:bool"] = BoolOpObservation(arity=2, hits=1, unknown=True)
    elif category == "boolop_swap":
        edit = Edit(
            "e7", "a.py", 1, 1, 1, 8, 0, 7, "a and b", "(a or b)", "boolean-operator",
            obs_site_id="s7:bool", obs_kind="bool-operator", obs_payload=(True, True, True),
        )
        if state == "same_prunable":
            b = BoolOpObservation(arity=2, hits=1)
            b.record_term(0, True, "t::a")
            b.record_term(1, True, "t::a")
            extra_map["s7:bool"] = b
        elif state == "changed_infection":
            b = BoolOpObservation(arity=2, hits=1)
            b.record_term(0, False, "t::a")
            extra_map["s7:bool"] = b
        elif state == "unknown_impure":
            extra_map["s7:bool"] = BoolOpObservation(arity=2, hits=1, unknown=True)
    elif category == "chained_compare":
        edit = Edit(
            "e8", "a.py", 1, 1, 1, 11, 0, 10, "0 <= x <= 10", "(0 < x <= 10)", "comparison-operator",
            obs_site_id="s8:chain:0", obs_kind="chain-op", obs_payload=("s8", "<=", "<"),
        )
        if state == "same_prunable":
            chain_hits["s8"] = (1, False)
            o = Observation()
            o.add(0, 5, "t::a")
            obs_map["s8:chain:0"] = o
        elif state == "changed_infection":
            chain_hits["s8"] = (1, False)
            o = Observation()
            o.add(0, 0, "t::a")
            obs_map["s8:chain:0"] = o
        elif state == "unknown_impure":
            chain_hits["s8"] = (1, True)
    elif category == "arith_in_compare":
        edit = Edit(
            "e9", "a.py", 1, 1, 1, 6, 0, 5, "a + b", "(a - b)", "arithmetic-operator",
            obs_site_id="s9:arith", obs_kind="arith-compare", obs_payload=("Sub",),
        )
        if state == "same_prunable":
            extra_map["s9:arith"] = ArithCompareObservation(hits=1, changed_ops={})
        elif state == "changed_infection":
            extra_map["s9:arith"] = ArithCompareObservation(hits=1, changed_ops={"Sub": "t::a"})
        elif state == "unknown_impure":
            extra_map["s9:arith"] = ArithCompareObservation(hits=1, unknown=True)
    elif category == "unary_in_compare":
        edit = Edit(
            "e10", "a.py", 1, 1, 1, 3, 0, 2, "-x", "(+x)", "unary-operator",
            obs_site_id="s10:arith", obs_kind="arith-compare", obs_payload=("UAdd",),
        )
        if state == "same_prunable":
            extra_map["s10:arith"] = ArithCompareObservation(hits=1, changed_ops={})
        elif state == "changed_infection":
            extra_map["s10:arith"] = ArithCompareObservation(hits=1, changed_ops={"UAdd": "t::a"})
        elif state == "unknown_impure":
            extra_map["s10:arith"] = ArithCompareObservation(hits=1, unknown=True)
    else:
        raise AssertionError(f"unexpected category: {category}")
    return edit, obs_map, extra_map, chain_hits


@pytest.mark.parametrize("row", _pict_rows())
def test_pict_full_targeted_matrix(row, tmp_path: Path):
    category = row["Category"]
    state = row["ObservationState"]
    mode = row["Mode"]

    edit, obs_map, extra_map, chain_hits = _build_pict_case(category, state)
    deterministic = mode in {"full_deterministic", "full_deterministic_audit", "full_verify_survivors"}
    audit = mode == "full_deterministic_audit"
    verify_survivors = mode == "full_verify_survivors"

    options = Options(
        profile="full",
        deterministic=deterministic,
        audit=audit,
        verify_survivors=verify_survivors,
    )
    campaign = Campaign(tmp_path, select(tmp_path, [], [], None, ()), options)
    baseline = Trial(
        code=0,
        collected=("t::a",),
        started=("t::a",),
        outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "passed")),
    )
    should_fail = state == "changed_infection"
    runner = _FakeRunner(tmp_path, should_fail=should_fail)
    # For unreached + audit, physical replay should also report active=False.
    if state == "unreached":
        orig_execute = runner.execute

        def unreached_exec(route="baseline", **kwargs):
            return orig_execute(route, _unreached=True, **kwargs)

        runner.execute = unreached_exec

    outcome, probe_runs, source_runs, pruned, audited = campaign._evaluate(
        edit,
        obs_map.get(edit.site_id),
        runner,
        baseline,
        obs_map,
        extra_map,
        chain_hits,
    )

    if state == "same_prunable" and deterministic and not verify_survivors:
        assert pruned is True
        assert outcome.status == "input-gap"
        assert outcome.evidence == "observed"
        assert probe_runs == 0 and source_runs == 0
        assert bool(audited) is audit
    elif state == "unreached" and deterministic and not verify_survivors:
        assert outcome.status == "unreached"
        assert outcome.evidence == "observed"
        assert probe_runs == 0 and source_runs == 0
    elif state == "changed_infection":
        assert pruned is False
        assert outcome.status == "killed"
        assert probe_runs + source_runs >= 1
    elif state == "unknown_impure":
        assert pruned is False
        assert outcome.status == "source-survivor"
        assert probe_runs + source_runs >= 1
    else:
        assert pruned is False
        assert probe_runs + source_runs >= 1
