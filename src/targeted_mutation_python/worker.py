"""Private pytest subprocess entry point and observation instrumentation."""

from __future__ import annotations

import argparse
import ast
import builtins
import contextvars
import dis
import functools
import importlib.abc
import importlib.machinery
import io
import json
import linecache
import os
import re
import sys
import threading
import time
import types
import weakref
from pathlib import Path

from .discovery import load_source
from .model import (
    OPERATORS,
    ArithCompareObservation,
    BoolOpObservation,
    ConditionObservation,
    Observation,
    eval_int_binop,
    eval_int_unaryop,
    is_observable_type,
    is_pure_scalar_type,
    is_pure_truthy_type,
    stable_id,
)


def pack(value):
    if type(value) is int:
        return ["int", hex(value)]
    if type(value) is bytes:
        return ["bytes", value.hex()]
    return [type(value).__name__, value]


class Taps:
    def __init__(self):
        self.pending = {}
        self.pending_by_site = {}
        self.observations = {}
        self.chain_pending = {}
        self.chain_pending_by_site = {}
        self.chain_started = {}
        self.chain_ops_count = {}
        self.chain_pair_true = {}
        self.chain_unknown = set()
        self.cond_observations = {}
        self.cond_entered = {}
        self.cond_ended = {}
        self.bool_observations = {}
        self.bool_entered = {}
        self.bool_is_and = {}
        self.arith_observations = {}
        self.arith_pending = {}
        self.arith_pending_by_site = {}
        self.reached = set()
        self.active = False
        self.activation_kind = None
        self.on_activate = None
        self.instrumented_codes = weakref.WeakValueDictionary()
        self.activated_tests = set()
        self.activated_scopes = set()
        self.activated_globally = False
        self.current_test = None
        self.active_fixture_scope = None
        self.phase = contextvars.ContextVar("phase", default=None)
        self.context = contextvars.ContextVar("test", default=None)
        # Reentrant: a finalizer that runs instrumented code while a tap holds
        # the lock must not deadlock the test (which would look like a kill).
        self.lock = threading.RLock()

    def constant_rhs(self, site, value, literal):
        with self.lock:
            obs = self.observations.get(site)
            if obs is None:
                obs = self.observations[site] = Observation()
            if is_observable_type(type(value)):
                obs.add(value, literal, self.context.get() or self.current_test)
            else:
                obs.unknown = True
        return value

    def left(self, site, value):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.observations.get(site)
            if obs is None:
                obs = self.observations[site] = Observation()
            count = self.pending_by_site.get(site, 0)
            if key in self.pending or count >= 256:
                obs.unknown = True
            if count < 256:
                if is_observable_type(type(value)):
                    if key not in self.pending:
                        self.pending_by_site[site] = count + 1
                    self.pending[key] = value
                else:
                    if key in self.pending:
                        del self.pending[key]
                        self.pending_by_site[site] = max(0, count - 1)
                    obs.unknown = True
        return value

    def right(self, site, value):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.observations[site]
            if key in self.pending:
                left_value = self.pending.pop(key)
                self.pending_by_site[site] = max(
                    0, self.pending_by_site.get(site, 1) - 1
                )
                obs.add(left_value, value, self.context.get() or self.current_test)
            else:
                obs.unknown = True
        return value

    def chain_start(self, site, ops_count, value):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            self.chain_started[site] = self.chain_started.get(site, 0) + 1
            self.chain_ops_count[site] = ops_count
            count = self.chain_pending_by_site.get(site, 0)
            if key in self.chain_pending or count >= 256:
                self.chain_unknown.add(site)
                if key in self.chain_pending:
                    del self.chain_pending[key]
                    self.chain_pending_by_site[site] = max(0, count - 1)
                    count = self.chain_pending_by_site[site]
            if count < 256:
                if is_observable_type(type(value)):
                    self.chain_pending[key] = value
                    self.chain_pending_by_site[site] = count + 1
                else:
                    self.chain_unknown.add(site)
        return value

    def chain_step(self, site, index, op_name, is_last, value):
        key = (id(sys._getframe(1)), site)
        pair_key = f"{site}:chain:{index}"
        with self.lock:
            obs = self.observations.get(pair_key)
            if obs is None:
                obs = self.observations[pair_key] = Observation()
            if key in self.chain_pending:
                prev = self.chain_pending.pop(key)
                self.chain_pending_by_site[site] = max(
                    0, self.chain_pending_by_site.get(site, 1) - 1
                )
                if is_observable_type(type(value)):
                    obs.add(prev, value, self.context.get() or self.current_test)
                    if obs.unknown:
                        self.chain_unknown.add(site)
                    elif not is_last:
                        if OPERATORS[op_name](prev, value):
                            self.chain_pair_true[(site, index)] = (
                                self.chain_pair_true.get((site, index), 0) + 1
                            )
                            count = self.chain_pending_by_site.get(site, 0)
                            if count < 256:
                                self.chain_pending[key] = value
                                self.chain_pending_by_site[site] = count + 1
                            else:
                                self.chain_unknown.add(site)
                else:
                    obs.unknown = True
                    self.chain_unknown.add(site)
            else:
                obs.unknown = True
                self.chain_unknown.add(site)
        return value

    def cond_enter(self, site):
        with self.lock:
            self.cond_entered[site] = self.cond_entered.get(site, 0) + 1
            if site not in self.cond_observations:
                self.cond_observations[site] = ConditionObservation()
        return None

    def cond_check_scalar(self, site, value):
        if not is_pure_scalar_type(type(value)):
            with self.lock:
                obs = self.cond_observations.get(site)
                if obs is None:
                    obs = self.cond_observations[site] = ConditionObservation()
                obs.unknown = True
        return value

    def cond_check_truthy(self, site, value):
        if not is_pure_truthy_type(type(value)):
            with self.lock:
                obs = self.cond_observations.get(site)
                if obs is None:
                    obs = self.cond_observations[site] = ConditionObservation()
                obs.unknown = True
        return value

    def cond_check_obs(self, site, value):
        if not is_observable_type(type(value)):
            with self.lock:
                obs = self.cond_observations.get(site)
                if obs is None:
                    obs = self.cond_observations[site] = ConditionObservation()
                obs.unknown = True
        return value

    def cond_exit(self, site, result):
        with self.lock:
            self.cond_ended[site] = self.cond_ended.get(site, 0) + 1
            obs = self.cond_observations.get(site)
            if obs is None:
                obs = self.cond_observations[site] = ConditionObservation()
            obs.record(result, self.context.get() or self.current_test)
        return result

    def bool_enter(self, site, arity, is_and):
        with self.lock:
            self.bool_entered[site] = self.bool_entered.get(site, 0) + 1
            self.bool_is_and[site] = is_and
            if site not in self.bool_observations:
                self.bool_observations[site] = BoolOpObservation(arity)
        return None

    def bool_check_scalar(self, site, index, arity, value):
        if not is_pure_scalar_type(type(value)):
            with self.lock:
                obs = self.bool_observations.get(site)
                if obs is None:
                    obs = self.bool_observations[site] = BoolOpObservation(arity)
                obs.term_pure_type[index] = False
        return value

    def bool_check_truthy(self, site, index, arity, value):
        if not is_pure_truthy_type(type(value)):
            with self.lock:
                obs = self.bool_observations.get(site)
                if obs is None:
                    obs = self.bool_observations[site] = BoolOpObservation(arity)
                obs.term_pure_type[index] = False
        return value

    def bool_check_obs(self, site, index, arity, value):
        if not is_observable_type(type(value)):
            with self.lock:
                obs = self.bool_observations.get(site)
                if obs is None:
                    obs = self.bool_observations[site] = BoolOpObservation(arity)
                obs.term_pure_type[index] = False
        return value

    def bool_term(self, site, index, arity, value):
        with self.lock:
            obs = self.bool_observations.get(site)
            if obs is None:
                obs = self.bool_observations[site] = BoolOpObservation(arity)
            obs.record_term(index, value, self.context.get() or self.current_test)
        return value

    def _arith_eval_binop(
        self, obs, left, right, other, op_name, alt_ops, cmp_op, is_left, test
    ):
        obs.hits += 1
        if type(left) is not int or type(right) is not int or type(other) is not int:
            obs.unknown = True
            return
        orig_status, orig_val = eval_int_binop(op_name, left, right)
        if orig_status != "ok":
            obs.unknown = True
            return
        cmp_fn = OPERATORS[cmp_op]
        orig_cmp = cmp_fn(orig_val, other) if is_left else cmp_fn(other, orig_val)
        for alt in alt_ops:
            if alt in obs.changed_ops and obs.changed_ops[alt] is not None:
                continue
            alt_status, alt_val = eval_int_binop(alt, left, right)
            if alt_status == "unknown":
                obs.unknown = True
                return
            if alt_status == "error":
                if alt not in obs.changed_ops or (
                    obs.changed_ops[alt] is None and test is not None
                ):
                    obs.changed_ops[alt] = test
                continue
            alt_cmp = cmp_fn(alt_val, other) if is_left else cmp_fn(other, alt_val)
            if alt_cmp != orig_cmp:
                if alt not in obs.changed_ops or (
                    obs.changed_ops[alt] is None and test is not None
                ):
                    obs.changed_ops[alt] = test

    def _arith_eval_unaryop(
        self, obs, operand, other, op_name, alt_ops, cmp_op, is_left, test
    ):
        obs.hits += 1
        if type(operand) is not int or type(other) is not int:
            obs.unknown = True
            return
        orig_val = eval_int_unaryop(op_name, operand)
        if orig_val is None:
            obs.unknown = True
            return
        cmp_fn = OPERATORS[cmp_op]
        orig_cmp = cmp_fn(orig_val, other) if is_left else cmp_fn(other, orig_val)
        for alt in alt_ops:
            alt_val = eval_int_unaryop(alt, operand)
            if alt_val is None:
                obs.unknown = True
                return
            alt_cmp = cmp_fn(alt_val, other) if is_left else cmp_fn(other, alt_val)
            if alt_cmp != orig_cmp:
                if alt not in obs.changed_ops or (
                    obs.changed_ops[alt] is None and test is not None
                ):
                    obs.changed_ops[alt] = test

    def arith_push(self, site, slot, value):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.arith_observations.get(site)
            if obs is None:
                obs = self.arith_observations[site] = ArithCompareObservation()
            if type(value) is not int:
                obs.unknown = True
                if key in self.arith_pending:
                    del self.arith_pending[key]
                    self.arith_pending_by_site[site] = max(
                        0, self.arith_pending_by_site.get(site, 1) - 1
                    )
                return value
            count = self.arith_pending_by_site.get(site, 0)
            entry = self.arith_pending.get(key)
            if entry is None:
                if count >= 256:
                    obs.unknown = True
                    return value
                entry = {}
                self.arith_pending[key] = entry
                self.arith_pending_by_site[site] = count + 1
            if slot in entry:
                obs.unknown = True
            entry[slot] = value
        return value

    def arith_finish_binop(self, site, slot, value, op_name, alt_ops, cmp_op, is_left):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.arith_observations.get(site)
            if obs is None:
                obs = self.arith_observations[site] = ArithCompareObservation()
            entry = self.arith_pending.pop(key, None)
            if entry is not None:
                self.arith_pending_by_site[site] = max(
                    0, self.arith_pending_by_site.get(site, 1) - 1
                )
                entry[slot] = value
                if "l" in entry and "r" in entry and "o" in entry:
                    self._arith_eval_binop(
                        obs,
                        entry["l"],
                        entry["r"],
                        entry["o"],
                        op_name,
                        alt_ops,
                        cmp_op,
                        is_left,
                        self.context.get() or self.current_test,
                    )
                else:
                    obs.unknown = True
            else:
                obs.unknown = True
        return value

    def arith_finish_unaryop(
        self, site, slot, value, op_name, alt_ops, cmp_op, is_left
    ):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.arith_observations.get(site)
            if obs is None:
                obs = self.arith_observations[site] = ArithCompareObservation()
            entry = self.arith_pending.pop(key, None)
            if entry is not None:
                self.arith_pending_by_site[site] = max(
                    0, self.arith_pending_by_site.get(site, 1) - 1
                )
                entry[slot] = value
                if "u" in entry and "o" in entry:
                    self._arith_eval_unaryop(
                        obs,
                        entry["u"],
                        entry["o"],
                        op_name,
                        alt_ops,
                        cmp_op,
                        is_left,
                        self.context.get() or self.current_test,
                    )
                else:
                    obs.unknown = True
            else:
                obs.unknown = True
        return value

    def reach(self, site):
        # Adding to a set is atomic, and only whether the site ran at all matters.
        self.reached.add(site)

    def hit(self):
        notify = None
        with self.lock:
            if not self.active:
                notify = self.on_activate
            self.active = True
            node = self.context.get() or self.current_test
            if self.active_fixture_scope is not None:
                self.activated_scopes.add(self.active_fixture_scope)
            if node is not None:
                self.activated_tests.add((node, self.phase.get()))
            else:
                self.activated_globally = True
        if notify is not None:
            notify()

    def is_activated_for(self, nodeid: str) -> bool:
        with self.lock:
            if self.activated_globally:
                return True
            if any(node == nodeid for node, _ in self.activated_tests):
                return True
            for scope_kind, scope_id in self.activated_scopes:
                if scope_kind == "session":
                    return True
                if scope_kind == "module" and nodeid.startswith(scope_id + "::"):
                    return True
                if scope_kind == "class" and nodeid.startswith(scope_id + "::"):
                    return True
                if scope_kind == "package" and (
                    not scope_id or nodeid.startswith(scope_id + "/")
                ):
                    return True
            return False

    def output(self):
        with self.lock:
            for _, site in self.pending:
                self.observations[site].unknown = True
            for _, site in self.chain_pending:
                self.chain_unknown.add(site)
            for site, started in self.chain_started.items():
                ops_count = self.chain_ops_count.get(site, 0)
                first_obs = self.observations.get(f"{site}:chain:0")
                if first_obs is None or first_obs.hits != started:
                    self.chain_unknown.add(site)
                for idx in range(max(0, ops_count - 1)):
                    expected_next = self.chain_pair_true.get((site, idx), 0)
                    next_obs = self.observations.get(f"{site}:chain:{idx + 1}")
                    actual_next = next_obs.hits if next_obs is not None else 0
                    if expected_next != actual_next:
                        self.chain_unknown.add(site)
            for key, obs in self.observations.items():
                if ":chain:" in key:
                    base = key.split(":chain:", 1)[0]
                    if base in self.chain_unknown:
                        obs.unknown = True
            return {
                key: {
                    "hits": obs.hits,
                    "unknown": obs.unknown,
                    "integers": obs.integers,
                    "floats": obs.floats,
                    "float_below": obs.float_below,
                    "float_above": obs.float_above,
                    "float_right_below": obs.float_right_below,
                    "float_right_above": obs.float_right_above,
                    "nearest_below": pack(obs.nearest_below),
                    "nearest_above": pack(obs.nearest_above),
                    "samples": {
                        rel: [pack(a), pack(b), test]
                        for rel, (a, b, test) in obs.samples.items()
                    },
                    "nearest_below_test": obs.nearest_below_test,
                    "nearest_above_test": obs.nearest_above_test,
                    "float_below_test": obs.float_below_test,
                    "float_above_test": obs.float_above_test,
                    "float_right_below_test": obs.float_right_below_test,
                    "float_right_above_test": obs.float_right_above_test,
                    "str_alt_right_mask": obs.str_alt_right_mask,
                    "str_alt_left_mask": obs.str_alt_left_mask,
                    "str_alt_right_tests": obs.str_alt_right_tests,
                    "str_alt_left_tests": obs.str_alt_left_tests,
                }
                for key, obs in self.observations.items()
            }

    def output_extra(self):
        with self.lock:
            for site, entered in self.cond_entered.items():
                if self.cond_ended.get(site, 0) != entered:
                    self.cond_observations[site].unknown = True
            for site, entered in self.bool_entered.items():
                obs = self.bool_observations[site]
                obs.hits = obs.term_hits[0] if obs.term_hits else 0
                if obs.hits != entered:
                    obs.unknown = True
                is_and = self.bool_is_and.get(site, True)
                for idx in range(obs.arity - 1):
                    if obs.term_pure_type[idx]:
                        expected = (
                            obs.term_true_count[idx]
                            if is_and
                            else obs.term_false_count[idx]
                        )
                        if expected != obs.term_hits[idx + 1]:
                            obs.unknown = True
            for _, site in self.arith_pending:
                if site in self.arith_observations:
                    self.arith_observations[site].unknown = True
            extra = {}
            for key, obs in self.cond_observations.items():
                extra[key] = {
                    "kind": "condition",
                    "hits": obs.hits,
                    "unknown": obs.unknown,
                    "seen_true": obs.seen_true,
                    "seen_false": obs.seen_false,
                    "true_test": obs.true_test,
                    "false_test": obs.false_test,
                }
            for key, obs in self.bool_observations.items():
                extra[key] = {
                    "kind": "boolop",
                    "arity": obs.arity,
                    "hits": obs.hits,
                    "unknown": obs.unknown,
                    "term_hits": obs.term_hits,
                    "term_true": obs.term_true,
                    "term_false": obs.term_false,
                    "term_true_count": obs.term_true_count,
                    "term_false_count": obs.term_false_count,
                    "term_pure_type": obs.term_pure_type,
                    "term_true_test": obs.term_true_test,
                    "term_false_test": obs.term_false_test,
                }
            for key, obs in self.arith_observations.items():
                extra[key] = {
                    "kind": "arith",
                    "hits": obs.hits,
                    "unknown": obs.unknown,
                    "changed_ops": obs.changed_ops,
                }
            for key in sorted(self.reached):
                extra[key] = {"kind": "reach"}
            return extra

    def output_chain_hits(self):
        with self.lock:
            result = {}
            for site, started in self.chain_started.items():
                unknown = site in self.chain_unknown
                result[site] = [started, unknown]
            return result


def project_location(node):
    return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset


def scalar_literal(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return is_observable_type(type(node.value))
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and (type(node.operand.value) is int or type(node.operand.value) is float)
    )


class Instrument(ast.NodeTransformer):
    """Wrap observed and mutated nodes in taps.

    ``target`` is the span of a replaced expression. ``statement`` is the start of a
    replaced statement, whose tap runs right before it.
    """

    def __init__(
        self, name, observations, target, extra_observations=None, statement=None
    ):
        self.name = name
        self.observations = observations
        self.target = target
        self.statement = statement
        self.reach_by_loc = {}
        self.found = False
        self.cond_by_loc = {}
        self.bool_by_loc = {}
        self.chain_by_loc = {}
        self.arith_by_compare_loc = {}
        for spec in extra_observations or ():
            kind = spec["kind"]
            loc = tuple(spec["loc"])
            if kind == "condition":
                self.cond_by_loc[loc] = spec["site"]
            elif kind == "boolop":
                self.bool_by_loc[loc] = (
                    spec["site"],
                    spec["arity"],
                    spec.get("is_and", True),
                    tuple(spec.get("pure_terms", ())),
                )
            elif kind == "chain":
                self.chain_by_loc[loc] = (spec["site"], tuple(spec.get("op_names", ())))
            elif kind == "arith":
                self.arith_by_compare_loc.setdefault(
                    tuple(spec["compare_loc"]), []
                ).append(spec)
            elif kind == "reach":
                self.reach_by_loc[loc] = spec["site"]

    def callback(self, method, *args):
        return ast.Call(
            func=ast.Attribute(
                value=ast.Name(id=self.name, ctx=ast.Load()),
                attr=method,
                ctx=ast.Load(),
            ),
            args=list(args),
            keywords=[],
        )

    def _is_check(self, node: ast.expr) -> bool:
        """Whether ``node`` is a check that an enclosing expression added to an operand."""
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == self.name
            and node.func.attr.startswith(("cond_check_", "bool_check_"))
        )

    def _wrap_condition_checks(self, node: ast.expr, site: str, mode: str) -> ast.expr:
        """Check the operands whose use could run code, depending on how they are used.

        In the mode ``identity`` only the object itself matters, but the parts of a
        compound operand such as ``(a or b) is c`` are still tested or compared.
        """
        if self._is_check(node):
            node.args[-1] = self._wrap_condition_checks(node.args[-1], site, mode)
            return node
        if isinstance(node, ast.Constant):
            return node
        if isinstance(node, ast.Name):
            if mode == "identity":
                return node
            method = (
                "cond_check_truthy"
                if mode == "truthy"
                else "cond_check_obs"
                if mode == "ordered"
                else "cond_check_scalar"
            )
            return ast.copy_location(
                self.callback(method, ast.Constant(site), node), node
            )
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                node.operand = self._wrap_condition_checks(node.operand, site, "truthy")
            return node
        if isinstance(node, ast.BoolOp):
            child_mode = mode if mode in {"scalar", "ordered"} else "truthy"
            *tested, last = node.values
            node.values = [
                *(self._wrap_condition_checks(value, site, child_mode) for value in tested),
                # The truth of the last operand is not tested here, only by the consumer.
                self._wrap_condition_checks(last, site, mode),
            ]
            return node
        if isinstance(node, ast.Compare):
            ops = node.ops
            if all(isinstance(op, (ast.Is, ast.IsNot)) for op in ops):
                operand_mode = "identity"
            elif any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in ops):
                operand_mode = "ordered"
            else:
                operand_mode = "scalar"
            node.left = self._wrap_condition_checks(node.left, site, operand_mode)
            new_comps = []
            for op, comp in zip(ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)):
                    new_comps.append(comp)
                else:
                    new_comps.append(
                        self._wrap_condition_checks(comp, site, operand_mode)
                    )
            node.comparators = new_comps
            return node
        return node

    def _wrap_bool_term_checks(
        self, node: ast.expr, site: str, index: int, arity: int, mode: str
    ) -> ast.expr:
        """Like ``_wrap_condition_checks``, for operand ``index`` of an and/or."""
        if self._is_check(node):
            node.args[-1] = self._wrap_bool_term_checks(
                node.args[-1], site, index, arity, mode
            )
            return node
        if isinstance(node, ast.Constant):
            return node
        if isinstance(node, ast.Name):
            if mode == "identity":
                return node
            method = (
                "bool_check_truthy"
                if mode == "truthy"
                else "bool_check_obs"
                if mode == "ordered"
                else "bool_check_scalar"
            )
            return ast.copy_location(
                self.callback(
                    method,
                    ast.Constant(site),
                    ast.Constant(index),
                    ast.Constant(arity),
                    node,
                ),
                node,
            )
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                node.operand = self._wrap_bool_term_checks(
                    node.operand, site, index, arity, "truthy"
                )
            return node
        if isinstance(node, ast.BoolOp):
            child_mode = mode if mode in {"scalar", "ordered"} else "truthy"
            *tested, last = node.values
            node.values = [
                *(
                    self._wrap_bool_term_checks(v, site, index, arity, child_mode)
                    for v in tested
                ),
                self._wrap_bool_term_checks(last, site, index, arity, mode),
            ]
            return node
        if isinstance(node, ast.Compare):
            ops = node.ops
            operand_mode = (
                "identity"
                if all(isinstance(op, (ast.Is, ast.IsNot)) for op in ops)
                else "ordered"
                if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in ops)
                else "scalar"
            )
            node.left = self._wrap_bool_term_checks(
                node.left, site, index, arity, operand_mode
            )
            new_comps = []
            for op, comp in zip(ops, node.comparators, strict=True):
                if isinstance(op, (ast.In, ast.NotIn)):
                    new_comps.append(comp)
                else:
                    new_comps.append(
                        self._wrap_bool_term_checks(
                            comp, site, index, arity, operand_mode
                        )
                    )
            node.comparators = new_comps
            return node
        return node

    def _wrap_condition_test(self, test: ast.expr) -> ast.expr:
        site = self.cond_by_loc.get(project_location(test))
        if site is None:
            return self.visit(test)
        checked = self._wrap_condition_checks(test, site, "truthy")
        visited = self.visit(checked)
        seq = ast.Tuple(
            elts=[self.callback("cond_enter", ast.Constant(site)), visited],
            ctx=ast.Load(),
        )
        inner = ast.Subscript(value=seq, slice=ast.Constant(1), ctx=ast.Load())
        return ast.copy_location(
            self.callback("cond_exit", ast.Constant(site), inner), test
        )

    def _visit_block(self, block):
        visited = []
        for statement in block:
            result = self.visit(statement)
            visited.extend(result if isinstance(result, list) else [result])
        return visited

    def visit_If(self, node):
        node.test = self._wrap_condition_test(node.test)
        node.body = self._visit_block(node.body)
        node.orelse = self._visit_block(node.orelse)
        return node

    def visit_IfExp(self, node):
        node.test = self._wrap_condition_test(node.test)
        node.body = self.visit(node.body)
        node.orelse = self.visit(node.orelse)
        return node

    def visit_While(self, node):
        node.test = self._wrap_condition_test(node.test)
        node.body = self._visit_block(node.body)
        node.orelse = self._visit_block(node.orelse)
        return node

    def visit_BoolOp(self, node):
        spec = self.bool_by_loc.get(project_location(node))
        if spec is not None:
            site, arity, is_and, pure_terms = spec
            checked_values = []
            for index, value in enumerate(node.values):
                if index < len(pure_terms) and pure_terms[index]:
                    value = self._wrap_bool_term_checks(
                        value, site, index, arity, "truthy"
                    )
                checked_values.append(self.visit(value))
            wrapped = []
            for index, value in enumerate(checked_values):
                if index == 0:
                    seq = ast.Tuple(
                        elts=[
                            self.callback(
                                "bool_enter",
                                ast.Constant(site),
                                ast.Constant(arity),
                                ast.Constant(is_and),
                            ),
                            value,
                        ],
                        ctx=ast.Load(),
                    )
                    value = ast.copy_location(
                        ast.Subscript(
                            value=seq, slice=ast.Constant(1), ctx=ast.Load()
                        ),
                        value,
                    )
                wrapped.append(
                    ast.copy_location(
                        self.callback(
                            "bool_term",
                            ast.Constant(site),
                            ast.Constant(index),
                            ast.Constant(arity),
                            value,
                        ),
                        value,
                    )
                )
            node.values = wrapped
            return node
        self.generic_visit(node)
        return node

    def _apply_arith_specs(
        self, node: ast.Compare, specs: list[dict], orig_left: ast.expr, orig_right: ast.expr
    ) -> None:
        for spec in specs:
            site = spec["site"]
            arith_kind = spec["arith_kind"]
            op_name = spec["op"]
            alt_ops = ast.Tuple(
                elts=[ast.Constant(alt) for alt in spec["alt_ops"]], ctx=ast.Load()
            )
            cmp_op = spec["cmp_op"]
            is_left = spec["is_left"]
            target_node = orig_left if is_left else orig_right
            if arith_kind == "binop" and isinstance(target_node, ast.BinOp):
                if is_left:
                    target_node.left = ast.copy_location(
                        self.callback(
                            "arith_push",
                            ast.Constant(site),
                            ast.Constant("l"),
                            target_node.left,
                        ),
                        target_node.left,
                    )
                    target_node.right = ast.copy_location(
                        self.callback(
                            "arith_push",
                            ast.Constant(site),
                            ast.Constant("r"),
                            target_node.right,
                        ),
                        target_node.right,
                    )
                    node.comparators[0] = ast.copy_location(
                        self.callback(
                            "arith_finish_binop",
                            ast.Constant(site),
                            ast.Constant("o"),
                            node.comparators[0],
                            ast.Constant(op_name),
                            alt_ops,
                            ast.Constant(cmp_op),
                            ast.Constant(True),
                        ),
                        node.comparators[0],
                    )
                else:
                    node.left = ast.copy_location(
                        self.callback(
                            "arith_push",
                            ast.Constant(site),
                            ast.Constant("o"),
                            node.left,
                        ),
                        node.left,
                    )
                    target_node.left = ast.copy_location(
                        self.callback(
                            "arith_push",
                            ast.Constant(site),
                            ast.Constant("l"),
                            target_node.left,
                        ),
                        target_node.left,
                    )
                    target_node.right = ast.copy_location(
                        self.callback(
                            "arith_finish_binop",
                            ast.Constant(site),
                            ast.Constant("r"),
                            target_node.right,
                            ast.Constant(op_name),
                            alt_ops,
                            ast.Constant(cmp_op),
                            ast.Constant(False),
                        ),
                        target_node.right,
                    )
            elif arith_kind == "unaryop" and isinstance(target_node, ast.UnaryOp):
                if is_left:
                    target_node.operand = ast.copy_location(
                        self.callback(
                            "arith_push",
                            ast.Constant(site),
                            ast.Constant("u"),
                            target_node.operand,
                        ),
                        target_node.operand,
                    )
                    node.comparators[0] = ast.copy_location(
                        self.callback(
                            "arith_finish_unaryop",
                            ast.Constant(site),
                            ast.Constant("o"),
                            node.comparators[0],
                            ast.Constant(op_name),
                            alt_ops,
                            ast.Constant(cmp_op),
                            ast.Constant(True),
                        ),
                        node.comparators[0],
                    )
                else:
                    node.left = ast.copy_location(
                        self.callback(
                            "arith_push",
                            ast.Constant(site),
                            ast.Constant("o"),
                            node.left,
                        ),
                        node.left,
                    )
                    target_node.operand = ast.copy_location(
                        self.callback(
                            "arith_finish_unaryop",
                            ast.Constant(site),
                            ast.Constant("u"),
                            target_node.operand,
                            ast.Constant(op_name),
                            alt_ops,
                            ast.Constant(cmp_op),
                            ast.Constant(False),
                        ),
                        target_node.operand,
                    )

    def visit_Compare(self, node):
        loc = project_location(node)
        site = self.observations.get(loc)
        chain_spec = self.chain_by_loc.get(loc)
        arith_specs = self.arith_by_compare_loc.get(loc)
        orig_right_scalar = (
            len(node.comparators) == 1 and scalar_literal(node.comparators[0])
        )
        self.generic_visit(node)
        if arith_specs:
            self._apply_arith_specs(node, arith_specs, node.left, node.comparators[0])
        if site is not None:
            left, right = node.left, node.comparators[0]
            if orig_right_scalar and not arith_specs:
                node.left = ast.copy_location(
                    self.callback("constant_rhs", ast.Constant(site), left, right),
                    left,
                )
            else:
                node.left = ast.copy_location(
                    self.callback("left", ast.Constant(site), left), left
                )
                node.comparators[0] = ast.copy_location(
                    self.callback("right", ast.Constant(site), right), right
                )
            return node
        if chain_spec is not None:
            chain_site, op_names = chain_spec
            ops_count = len(node.comparators)
            node.left = ast.copy_location(
                self.callback(
                    "chain_start",
                    ast.Constant(chain_site),
                    ast.Constant(ops_count),
                    node.left,
                ),
                node.left,
            )
            new_comps = []
            for idx, comp in enumerate(node.comparators):
                op_name = op_names[idx] if idx < len(op_names) else ""
                is_last = idx == ops_count - 1
                new_comps.append(
                    ast.copy_location(
                        self.callback(
                            "chain_step",
                            ast.Constant(chain_site),
                            ast.Constant(idx),
                            ast.Constant(op_name),
                            ast.Constant(is_last),
                            comp,
                        ),
                        comp,
                    )
                )
            node.comparators = new_comps
            return node
        return node

    def _tapped(self, node, replacement, callback):
        """Run ``callback`` right before the expression or statement ``replacement``."""
        if isinstance(node, ast.stmt):
            return [ast.copy_location(ast.Expr(callback), node), replacement]

        def wrapped(expression):
            sequence = ast.Tuple(elts=[callback, expression], ctx=ast.Load())
            return ast.copy_location(
                ast.Subscript(value=sequence, slice=ast.Constant(1), ctx=ast.Load()),
                node,
            )

        # `if a and b:` tests each operand once, but testing `(tap(), a and b)[1]` would
        # test the operand that decides twice. Such an expression is evaluated exactly
        # when its first operand is, so the tap goes there.
        inner, attach = replacement, None
        while True:
            if isinstance(inner, ast.BoolOp):
                parent, inner = inner, inner.values[0]
                attach = functools.partial(parent.values.__setitem__, 0)
            elif isinstance(inner, ast.UnaryOp) and isinstance(inner.op, ast.Not):
                parent, inner = inner, inner.operand
                attach = functools.partial(setattr, parent, "operand")
            elif isinstance(inner, ast.IfExp):
                parent, inner = inner, inner.test
                attach = functools.partial(setattr, parent, "test")
            elif isinstance(inner, ast.Compare) and len(inner.ops) > 1:
                parent, inner = inner, inner.left
                attach = functools.partial(setattr, parent, "left")
            else:
                break
        if attach is None:
            return wrapped(replacement)
        attach(wrapped(inner))
        return replacement

    def visit(self, node):
        replacement = super().visit(node)
        if not hasattr(node, "lineno"):  # a tap, or a node without a position
            return replacement
        if isinstance(node, ast.stmt):
            tapped = (
                self.statement is not None
                and (node.lineno, node.col_offset) == self.statement
            )
        else:
            tapped = (
                self.target is not None
                and isinstance(node, ast.expr)
                and project_location(node) == self.target
            )
        if tapped:
            self.found = True
            return self._tapped(node, replacement, self.callback("hit"))
        if self.reach_by_loc and isinstance(node, (ast.stmt, ast.expr)):
            # A site is tapped once, although wrappers around it share its location.
            site = self.reach_by_loc.pop(project_location(node), None)
            if site is not None:
                return self._tapped(
                    node, replacement, self.callback("reach", ast.Constant(site))
                )
        return replacement


def expression_span(edit, source):
    outer = ast.parse(edit["replacement"], mode="eval").body
    first_line = edit["line"]
    column = len(source.lines[first_line - 1][: edit["column"] - 1].encode())
    return (
        first_line + outer.lineno - 1,
        outer.col_offset + (column if outer.lineno == 1 else 0),
        first_line + outer.end_lineno - 1,
        outer.end_col_offset + (column if outer.end_lineno == 1 else 0),
    )


SAFE_NON_PYTHON_BINARIES = frozenset(
    {"git", "hg", "svn", "cp", "mv", "rm", "ls", "cat", "diff", "echo", "true", "false"}
)
SAFE_GIT_SUBCOMMANDS = frozenset(
    {"init", "add", "commit", "status", "diff", "rev-parse", "ls-files", "show", "log"}
)


_RESOURCE_TRACKER = re.compile(
    r"from multiprocessing\.resource_tracker import main;main\(\d+\)"
)


def _is_resource_tracker(argv, tracing_hook: str | None = None) -> bool:
    """Whether ``argv`` starts the resource tracker, which only runs the standard library.

    Everything has to be as the standard library writes it. The module name alone also
    appears in a fork server that preloads the module, and in paths. ``tracing_hook`` is
    the directory of our own startup module, which runs no project code.
    """
    import site
    from subprocess import _args_from_interpreter_flags

    command = [os.fsdecode(item) for item in argv]
    expected = [sys.executable, *_args_from_interpreter_flags(), "-c"]
    if command[:-1] != expected or not _RESOURCE_TRACKER.fullmatch(command[-1]):
        return False
    if sys.flags.no_site:  # the child gets -S as well and runs no startup module
        return True
    # Python runs these modules at startup, from PYTHONPATH, which includes the project,
    # or from the directories that the child finds by itself.
    raw = os.environ.get("PYTHONPATH")
    entries = [*(raw.split(os.pathsep) if raw else ()), *sys.path, *site.getsitepackages()]
    if site.ENABLE_USER_SITE:
        entries.append(site.getusersitepackages())
    entries = [item for item in dict.fromkeys(entries) if item != tracing_hook]
    return not any(
        importlib.machinery.PathFinder.find_spec(name, entries)
        for name in ("sitecustomize", "usercustomize")
    )


def report_unaudited_children(record_spawn, tracing_hook: str | None = None):
    """Report child processes and interpreters that raise no audit event.

    The `spawn` and `forkserver` start methods of multiprocessing call ``fork_exec``
    directly. From Python 3.13 on, creating a subinterpreter is not audited either.
    """
    import _posixsubprocess
    import subprocess  # noqa: F401 - keeps the original function, as Popen is audited

    fork_exec = _posixsubprocess.fork_exec

    @functools.wraps(fork_exec)
    def reported_fork_exec(*args):
        if not _is_resource_tracker(args[0], tracing_hook):
            record_spawn("multiprocessing")
        return fork_exec(*args)

    _posixsubprocess.fork_exec = reported_fork_exec
    if sys.version_info < (3, 13):
        return
    try:
        import _interpreters
    except ImportError:
        return
    create = _interpreters.create

    @functools.wraps(create)
    def reported_create(*args, **kwargs):
        record_spawn("subinterpreter")
        return create(*args, **kwargs)

    _interpreters.create = reported_create


def _is_benign_non_python_popen(audit_args, project_root: Path) -> bool:
    if not audit_args or len(audit_args) < 2:
        return False
    executable, argv = audit_args[0], audit_args[1]
    if not isinstance(argv, (list, tuple)) or not argv:
        return False
    first = argv[0]
    if not isinstance(first, str):
        return False
    exe_str = executable if isinstance(executable, str) else first
    try:
        if os.path.sep in exe_str:
            resolved_exe = Path(exe_str).resolve()
        else:
            found = __import__("shutil").which(exe_str)
            if not found:
                return False
            resolved_exe = Path(found).resolve()
        if resolved_exe.is_relative_to(project_root.resolve()):
            return False
    except (OSError, RuntimeError, ValueError):
        # An audit hook must never raise into the test's own Popen call.
        return False
    cmd = resolved_exe.name
    if cmd not in SAFE_NON_PYTHON_BINARIES:
        return False
    if cmd == "git":
        args = argv[1:]
        index = 0
        subcommand = None
        while index < len(args):
            token = args[index]
            if not isinstance(token, str):
                return False
            if token == "-C":
                index += 2
                continue
            if token == "-c":
                if index + 1 >= len(args) or not isinstance(args[index + 1], str):
                    return False
                kv = args[index + 1]
                if not kv.startswith(("user.name=", "user.email=")):
                    return False
                index += 2
                continue
            if token.startswith("-"):
                if token in {"--no-pager", "--literal-pathspecs"}:
                    index += 1
                    continue
                return False
            subcommand = token
            break
        if subcommand not in SAFE_GIT_SUBCOMMANDS:
            return False
    return True


# Native tools that never load project code. Unlike SAFE_NON_PYTHON_BINARIES they still
# count as spawned subprocesses; they only stop candidates unrelated to the spawning
# test from losing their observations.
INERT_BINARIES = frozenset(
    {"file", "hostname", "ldconfig", "less", "more", "sleep", "stty", "tput", "uname"}
)
_INERT_PYTHON_FLAGS = re.compile(r"-[bBdEIOqsSuvx]+")
_INERT_PYTHON_NAMES = frozenset({"SystemExit", "int", "len", "print", "range", "str"})
_INERT_PYTHON_ATTRS = frozenset(
    {"argv", "executable", "exit", "flush", "read", "sleep", "stderr", "stdin"}
    | {"stdout", "version", "version_info", "write"}
)
_INERT_PYTHON_NODES = (
    ast.Module,
    ast.alias,
    ast.Expr,
    ast.Pass,
    ast.Raise,
    ast.Constant,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.operator,
    ast.UnaryOp,
    ast.unaryop,
    ast.Load,
)


def _is_inert_python_code(code: object) -> bool:
    """Whether ``python -c`` code provably cannot import or run project code."""
    if not isinstance(code, str) or len(code) > 4096:
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    # Built-in modules take precedence over any file on sys.path.
    modules = {"sys", "time"} & set(sys.builtin_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(item.name not in modules or item.asname for item in node.names):
                return False
        elif isinstance(node, ast.Name):
            if node.id not in _INERT_PYTHON_NAMES | modules:
                return False
        elif isinstance(node, ast.Attribute):
            if node.attr not in _INERT_PYTHON_ATTRS:
                return False
        elif not isinstance(node, _INERT_PYTHON_NODES):
            return False
    return True


def _is_inert_popen(audit_args, project_root: Path) -> bool:
    """Whether a child process provably cannot execute project code.

    Anything not recognized, including shells, scripts and ``python -m``, may
    import a mutated file and is therefore not inert.
    """
    try:
        executable, argv, _cwd, env = audit_args
        first = argv[0]
        exe = executable if isinstance(executable, str) else first
        if not isinstance(exe, str) or not all(isinstance(a, str) for a in argv):
            return False
        child_env = os.environ if env is None else env
        if child_env.get("PYTHONPATH") != os.environ.get("PYTHONPATH"):
            return False
        if os.path.sep not in exe:
            search = child_env.get("PATH", os.defpath)
            if not all(os.path.isabs(entry) for entry in search.split(os.pathsep)):
                return False
            found = __import__("shutil").which(exe, path=search)
            if found is None:
                # Nothing to execute: the Popen call itself fails.
                return True
            exe = found
        resolved = Path(exe).resolve()
        if resolved == Path(sys.executable).resolve():
            index = 1
            while index < len(argv) and _INERT_PYTHON_FLAGS.fullmatch(argv[index]):
                index += 1
            # Before running the code, an ordinary child executes sitecustomize,
            # usercustomize and .pth files, possibly from the snapshot. -S skips them.
            # -I still runs those of site-packages, but it ignores PYTHONPATH, through
            # which the snapshot is exported to children.
            isolated = any("S" in flag or "I" in flag for flag in argv[1:index])
            return (
                isolated
                and index + 1 < len(argv)
                and argv[index] == "-c"
                and _is_inert_python_code(argv[index + 1])
            )
        return resolved.name in INERT_BINARIES and not any(
            resolved.is_relative_to(base)
            for base in (project_root.resolve(), Path(sys.prefix).resolve())
        )
    except Exception:
        # An audit hook must never raise into the test's own Popen call.
        return False


def _describe_popen(audit_args) -> str:
    """Name a spawned command without arguments that could carry secrets."""
    try:
        executable, argv = audit_args[0], audit_args[1]
        first = os.path.basename(os.fsdecode(argv[0] or executable))
        if re.fullmatch(r"python[\d.]*", first) and len(argv) > 1:
            flag = os.fsdecode(argv[1])
            if flag == "-m" and len(argv) > 2:
                return f"{first} -m {os.fsdecode(argv[2])}"[:80]
            if flag == "-c":
                return f"{first} -c"
            if not flag.startswith("-"):
                return f"{first} {os.path.basename(flag)}"[:80]
        return first[:80] or "subprocess"
    except Exception:
        return "subprocess"


def coverage_tracker(root: Path, target_paths: list[str], taps: Taps):
    resolved_map = {str((root / rel).resolve()): rel for rel in target_paths}
    if not resolved_map:
        return None, None, None
    filename_cache = {}
    line_tests: dict[str, dict[int, set[str]]] = {}
    code_lines: dict[str, set[int]] = {}
    module_lines: dict[str, set[int]] = {}
    shared_scope_files: dict[str, set[tuple[str, str]]] = {}

    def lookup(co_filename):
        rel = filename_cache.get(co_filename)
        if rel is None:
            if co_filename in resolved_map:
                rel = resolved_map[co_filename]
            elif co_filename.startswith("<"):
                rel = ""
            else:
                try:
                    rel = resolved_map.get(
                        os.path.realpath(os.path.abspath(co_filename)), ""
                    )
                except OSError:
                    rel = ""
            filename_cache[co_filename] = rel
        return rel

    def record(rel: str, lineno: int, code: types.CodeType):
        node = taps.context.get() or taps.current_test
        if taps.active_fixture_scope is not None:
            shared_scope_files.setdefault(rel, set()).add(taps.active_fixture_scope)
        if code.co_firstlineno:
            code_lines.setdefault(rel, set()).add(code.co_firstlineno)
        if node is None:
            module_lines.setdefault(rel, set()).add(lineno)
            return
        line_tests.setdefault(rel, {}).setdefault(lineno, set()).add(node)

    def dump_coverage():
        return {
            "lines": {
                rel: {str(ln): sorted(nodes) for ln, nodes in mapping.items()}
                for rel, mapping in line_tests.items()
            },
            "code_starts": {
                rel: sorted(starts) for rel, starts in code_lines.items()
            },
            "module_lines": {
                rel: sorted(lines) for rel, lines in module_lines.items()
            },
            "shared_scopes": {
                rel: [list(item) for item in sorted(scopes)]
                for rel, scopes in shared_scope_files.items()
            },
        }

    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None:
        tool_id = next(
            (slot for slot in (4, 3, 2, 1, 0) if monitoring.get_tool(slot) is None),
            None,
        )
        if tool_id is not None:
            events = monitoring.events
            monitoring.use_tool_id(tool_id, "targeted-mutation-coverage")

            def on_start(code, _offset):
                rel = lookup(code.co_filename)
                if not rel:
                    return monitoring.DISABLE
                monitoring.set_local_events(tool_id, code, events.LINE)
                return monitoring.DISABLE

            def on_line(code, lineno):
                rel = lookup(code.co_filename)
                if rel:
                    record(rel, lineno, code)

            monitoring.register_callback(tool_id, events.PY_START, on_start)
            monitoring.register_callback(tool_id, events.LINE, on_line)
            monitoring.set_events(tool_id, events.PY_START)

            def is_active():
                return monitoring.get_tool(tool_id) == "targeted-mutation-coverage"

            def export():
                if monitoring.get_tool(tool_id) == "targeted-mutation-coverage":
                    monitoring.set_events(tool_id, 0)
                    monitoring.free_tool_id(tool_id)
                return dump_coverage()

            return export, None, is_active

    def trace(frame, event, arg):
        if event == "call":
            rel = lookup(frame.f_code.co_filename)
            if not rel:
                return None
            return trace
        if event == "line":
            rel = lookup(frame.f_code.co_filename)
            if rel:
                record(rel, frame.f_lineno, frame.f_code)
        return trace

    threading.settrace(trace)
    sys.settrace(trace)

    def export_trace():
        sys.settrace(None)
        threading.settrace(None)
        return dump_coverage()

    return export_trace, trace, None


def _folded_constant_spans(source_text: str, target: tuple[int, int, int, int]):
    """Return AST spans of constant-foldable ancestors enclosing target.

    Stops at any scope or control-flow boundary so folded constants can never
    attribute execution to an unvisited branch or uncalled function.
    """
    foldable = (
        ast.Tuple,
        ast.List,
        ast.Set,
        ast.UnaryOp,
        ast.BinOp,
        ast.Subscript,
        ast.Slice,  # CPython 3.14 folds constant slices
    )
    tree = ast.parse(source_text)
    spans: set[tuple[int, int, int, int]] = set()

    def walk(node, chain):
        if isinstance(node, ast.expr):
            loc = project_location(node)
            if loc == target:
                spans.update(chain)
                return True
            if isinstance(node, ast.Dict):
                # CPython folds constant dict keys into a tuple LOAD_CONST
                # spanning the dict literal for BUILD_CONST_KEY_MAP; values
                # are evaluated separately.
                key_chain = (*chain, loc)
                for key in node.keys:
                    if key is not None and walk(key, key_chain):
                        return True
                for value in node.values:
                    if walk(value, ()):
                        return True
                return False
            next_chain = (*chain, loc) if isinstance(node, foldable) else ()
        else:
            next_chain = ()
        for child in ast.iter_child_nodes(node):
            if walk(child, next_chain):
                return True
        return False

    walk(tree, ())
    return frozenset(spans)


def _folded_ifexp_branch_span(
    source_text: str, target: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    """Return the active branch span when `target` is a folded constant IfExp test.

    Follows nested constant-folded IfExp chains upward (e.g.
    `0 if (1 if (True) else False) else 1` -> `0`).
    """
    tree = ast.parse(source_text)
    parents: dict[int, ast.AST] = {}
    target_ifexp: ast.IfExp | None = None
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
        if (
            isinstance(parent, ast.IfExp)
            and project_location(parent.test) == target
            and isinstance(parent.test, ast.Constant)
            and type(parent.test.value) is bool
        ):
            target_ifexp = parent
    if target_ifexp is None:
        return None
    current: ast.AST = target_ifexp
    branch: ast.expr = (
        target_ifexp.body if target_ifexp.test.value else target_ifexp.orelse
    )
    while True:
        parent = parents.get(id(current))
        if isinstance(parent, ast.IfExp):
            if parent.test is current and isinstance(branch, ast.Constant):
                current = parent
                branch = parent.body if bool(branch.value) else parent.orelse
                continue
            if isinstance(parent.test, ast.Constant) and (
                (parent.body is current and bool(parent.test.value))
                or (parent.orelse is current and not bool(parent.test.value))
            ):
                current = parent
                continue
        break
    return project_location(branch)


def _enclosing_nop_spans(source_text: str, target: tuple[int, int, int, int]):
    """Return spans of the nodes enclosing target within target's own scope.

    A ``NOP`` left by a folded condition carries the span of an enclosing expression
    or statement. Multi-line ``def`` statements also leave a ``NOP`` covering their
    whole body in the *outer* code object, which runs at definition time. Stopping at
    scope boundaries, and never accepting a definition's own span, keeps an uncalled
    body from being reported as reached.
    """
    first, last = target[:2], target[2:]
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    comprehensions = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def encloses(node):
        span = project_location(node)
        return span[:2] <= first and last <= span[2:]

    def enters_scope(node):
        # Defaults, decorators and the first iterable are evaluated outside.
        if isinstance(node, definitions):
            return any(encloses(statement) for statement in node.body)
        if isinstance(node, ast.Lambda):
            return encloses(node.body)
        return isinstance(node, comprehensions) and not encloses(
            node.generators[0].iter
        )

    spans: set[tuple[int, int, int, int]] = set()

    def walk(node):
        if isinstance(node, (ast.expr, ast.stmt)):
            if not encloses(node):
                # Decorators precede the span of the definition they belong to.
                for decorator in getattr(node, "decorator_list", ()):
                    walk(decorator)
                return
            if enters_scope(node):
                spans.clear()
            elif not isinstance(node, definitions):
                spans.add(project_location(node))
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(ast.parse(source_text))
    return frozenset(spans)


def _folded_boolop_prev_span(
    source_text: str, target: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    """Return the preceding operand span for a constant folded inside a test BoolOp.

    CPython 3.11 folds constant trailing operands of `if`/`while`/`IfExp` BoolOps
    into a fallthrough `NOP`/`JUMP_FORWARD` carrying the preceding operand's span.
    """
    tree = ast.parse(source_text)

    def walk_test(node: ast.AST) -> tuple[int, int, int, int] | None:
        if isinstance(node, ast.BoolOp):
            for idx in range(1, len(node.values)):
                val = node.values[idx]
                if (
                    isinstance(val, ast.Constant)
                    and project_location(val) == target
                ):
                    return project_location(node.values[idx - 1])
            for val in node.values:
                found = walk_test(val)
                if found is not None:
                    return found
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return walk_test(node.operand)
        return None

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            found = walk_test(node.test)
            if found is not None:
                return found
    return None


def _default_argument_context(
    source_text: str, target: tuple[int, int, int, int]
) -> tuple[
    tuple[int, int, int, int],
    str,
    frozenset[int],
    bool,
    tuple[int, int, int, int] | None,
] | None:
    """Return ``(def_span, func_name, firstlinenos, is_folded_positional, lambda_body_span)`` for a default-arg target.

    Only matches targets directly evaluated as part of a function's default
    expression (stopping at any nested scope or control-flow boundary such as
    ``lambda``, ``IfExp``, ``BoolOp``, or ``Call``). ``is_folded_positional`` is
    True only when ``target`` is inside ``args.defaults`` (positional defaults
    that CPython may fold into a tuple ``LOAD_CONST`` spanning the ``def``).
    """
    foldable = (
        ast.Tuple,
        ast.List,
        ast.Set,
        ast.Dict,
        ast.UnaryOp,
        ast.BinOp,
        ast.Subscript,
    )

    def _in_default_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.expr) and project_location(expr) == target:
            return True
        if isinstance(expr, foldable):
            return any(_in_default_expr(child) for child in ast.iter_child_nodes(expr))
        return False

    tree = ast.parse(source_text)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        for is_pos, default_list in (
            (True, node.args.defaults),
            (False, [d for d in node.args.kw_defaults if d is not None]),
        ):
            for default_expr in default_list:
                if _in_default_expr(default_expr):
                    def_span = project_location(node)
                    if def_span is None:
                        continue
                    is_lambda = isinstance(node, ast.Lambda)
                    func_name = "<lambda>" if is_lambda else node.name
                    linenos = {node.lineno}
                    if not is_lambda and node.decorator_list:
                        linenos.add(node.decorator_list[0].lineno)
                    lambda_body_span = project_location(node.body) if is_lambda else None
                    return (
                        def_span,
                        func_name,
                        frozenset(linenos),
                        is_pos,
                        lambda_body_span,
                    )
    return None


def _code_matches_def(
    code: types.CodeType,
    def_span: tuple[int, int, int, int],
    func_name: str,
    firstlinenos: frozenset[int],
    lambda_body_span: tuple[int, int, int, int] | None = None,
) -> bool:
    if code.co_name != func_name or code.co_firstlineno not in firstlinenos:
        return False
    if func_name != "<lambda>":
        return True
    # Disambiguate sibling and nested lambdas on the same line via body span.
    span = lambda_body_span or def_span
    d_first, d_last = span[:2], span[2:]
    for ins in dis.get_instructions(code):
        if ins.opname in {"RESUME", "COPY_FREE_VARS"}:
            continue
        pos = ins.positions
        if pos.lineno is not None and pos.col_offset is not None:
            return (
                d_first <= (pos.lineno, pos.col_offset)
                and (pos.end_lineno, pos.end_col_offset) <= d_last
            )
    return True


def physical_tracer(root, edit, taps):
    path = (root / edit["path"]).resolve()
    filename = str(path)
    start = edit["line"]
    end = start + edit["replacement"].count("\n")
    is_deletion = (not edit["is_expression"]) and edit["replacement"] == ""
    source = load_source(path, root) if edit["is_expression"] else None
    target = expression_span(edit, source) if source is not None else None
    folded_spans = (
        _folded_constant_spans(source.text, target) if target is not None else frozenset()
    )
    ifexp_branch = (
        _folded_ifexp_branch_span(source.text, target) if target is not None else None
    )
    nop_spans = (
        _enclosing_nop_spans(source.text, target)
        if target is not None
        else frozenset()
    )
    boolop_prev = (
        _folded_boolop_prev_span(source.text, target) if target is not None else None
    )
    default_ctx = (
        _default_argument_context(source.text, target) if target is not None else None
    )
    default_state = {"defined": False, "called": False}
    cache = {}
    filename_cache = {}

    def _hit_default_def():
        default_state["defined"] = True
        if taps.activation_kind is None:
            taps.activation_kind = "default-defined-not-called"
        taps.hit()

    def _is_default_func_code(code) -> bool:
        return default_ctx is not None and _code_matches_def(
            code, default_ctx[0], default_ctx[1], default_ctx[2], default_ctx[4]
        )

    def matches_file(co_filename):
        matched = filename_cache.get(co_filename)
        if matched is None:
            if co_filename == filename:
                matched = True
            elif co_filename.startswith("<"):
                matched = False
            else:
                try:
                    matched = os.path.realpath(os.path.abspath(co_filename)) == filename
                except OSError:
                    matched = False
            filename_cache[co_filename] = matched
        return matched

    def offsets(code):
        if code not in cache:
            first, last = target[:2], target[2:]
            matched = {
                ins.offset
                for ins in dis.get_instructions(code)
                if ins.opname not in {"RESUME", "RETURN_GENERATOR", "COPY_FREE_VARS"}
                and ins.positions.lineno is not None
                and ins.positions.col_offset is not None
                and first <= (ins.positions.lineno, ins.positions.col_offset)
                and (ins.positions.end_lineno, ins.positions.end_col_offset) <= last
            }
            if not matched and folded_spans:
                # CPython folds constant tuples/frozensets/arithmetic into a single
                # constant-loading instruction spanning the enclosing expression.
                matched = {
                    ins.offset
                    for ins in dis.get_instructions(code)
                    if ins.opname in {"LOAD_CONST", "RETURN_CONST", "LOAD_SMALL_INT"}
                    and not isinstance(ins.argval, types.CodeType)
                    and ins.positions.lineno is not None
                    and ins.positions.col_offset is not None
                    and (
                        ins.positions.lineno,
                        ins.positions.col_offset,
                        ins.positions.end_lineno,
                        ins.positions.end_col_offset,
                    )
                    in folded_spans
                }
            if not matched and nop_spans:
                # CPython 3.11+ folds constant `if`/`while` conditions into a NOP
                # whose source span encloses the folded condition expression.
                # NOPs of enclosing definitions run without entering their body.
                matched = {
                    ins.offset
                    for ins in dis.get_instructions(code)
                    if ins.opname == "NOP"
                    and ins.positions.lineno is not None
                    and ins.positions.col_offset is not None
                    and (
                        ins.positions.lineno,
                        ins.positions.col_offset,
                        ins.positions.end_lineno,
                        ins.positions.end_col_offset,
                    )
                    in nop_spans
                }
            if not matched and ifexp_branch is not None:
                # CPython folds constant `a if True else b` directly to the active branch.
                b_first, b_last = ifexp_branch[:2], ifexp_branch[2:]
                matched = {
                    ins.offset
                    for ins in dis.get_instructions(code)
                    if ins.opname not in {"RESUME", "RETURN_GENERATOR", "COPY_FREE_VARS"}
                    and ins.positions.lineno is not None
                    and ins.positions.col_offset is not None
                    and b_first <= (ins.positions.lineno, ins.positions.col_offset)
                    and (ins.positions.end_lineno, ins.positions.end_col_offset) <= b_last
                }
            if not matched and boolop_prev is not None:
                # CPython 3.11 folds constant BoolOp test operands into a fallthrough
                # NOP or JUMP_FORWARD attributed to the preceding operand's span.
                matched = {
                    ins.offset
                    for ins in dis.get_instructions(code)
                    if ins.opname in {"NOP", "JUMP_FORWARD", "JUMP_BACKWARD"}
                    and ins.positions.lineno is not None
                    and ins.positions.col_offset is not None
                    and (
                        ins.positions.lineno,
                        ins.positions.col_offset,
                        ins.positions.end_lineno,
                        ins.positions.end_col_offset,
                    )
                    == boolop_prev
                }
            if not matched and default_ctx is not None and default_ctx[3]:
                # CPython folds constant positional defaults into a tuple LOAD_CONST
                # carrying the enclosing def/lambda span.
                def_span = default_ctx[0]
                matched = {
                    ins.offset
                    for ins in dis.get_instructions(code)
                    if ins.opname == "LOAD_CONST"
                    and isinstance(ins.argval, tuple)
                    and ins.positions.lineno is not None
                    and ins.positions.col_offset is not None
                    and (
                        ins.positions.lineno,
                        ins.positions.col_offset,
                        ins.positions.end_lineno,
                        ins.positions.end_col_offset,
                    )
                    == def_span
                }
            cache[code] = matched
        return cache[code]

    def trace(frame, event, arg):
        if event == "call":
            if not matches_file(frame.f_code.co_filename):
                return None
            if is_deletion:
                taps.hit()
                return None
            if _is_default_func_code(frame.f_code) and default_state["defined"]:
                default_state["called"] = True
                taps.activation_kind = "default-defined-and-called"
                taps.hit()
            if target is not None:
                if not offsets(frame.f_code):
                    return None
                frame.f_trace_lines = False
                frame.f_trace_opcodes = True
            return trace
        if target is None and event == "line" and start <= frame.f_lineno <= end:
            taps.hit()
        elif event == "opcode" and frame.f_lasti in cache[frame.f_code]:
            if default_ctx is not None:
                _hit_default_def()
            else:
                taps.hit()
        return trace

    def has_position():
        if target is None or any(cache.values()):
            return True

        def walk(code):
            return bool(offsets(code)) or any(
                walk(item)
                for item in code.co_consts
                if isinstance(item, types.CodeType)
            )

        return walk(compile(path.read_bytes(), filename, "exec", dont_inherit=True))

    def install_monitoring():
        monitoring = getattr(sys, "monitoring", None)
        if monitoring is None:
            return None
        tool_id = next(
            (slot for slot in (4, 3, 2, 1, 0) if monitoring.get_tool(slot) is None),
            None,
        )
        if tool_id is None:
            return None
        events = monitoring.events
        monitoring.use_tool_id(tool_id, "targeted-mutation-python")

        def on_start(code, _offset):
            if not matches_file(code.co_filename):
                return monitoring.DISABLE
            if is_deletion:
                taps.hit()
                return None
            is_def_func = _is_default_func_code(code)
            if is_def_func and default_state["defined"]:
                default_state["called"] = True
                taps.activation_kind = "default-defined-and-called"
                taps.hit()
            if target is not None:
                if not offsets(code):
                    return None if is_def_func else monitoring.DISABLE
                monitoring.set_local_events(tool_id, code, events.INSTRUCTION)
                return None if is_def_func else monitoring.DISABLE
            monitoring.set_local_events(tool_id, code, events.LINE)
            return monitoring.DISABLE

        def on_instruction(code, offset):
            if offset in cache.get(code, ()):
                if default_ctx is not None:
                    _hit_default_def()
                else:
                    taps.hit()

        def on_line(_code, lineno):
            if start <= lineno <= end:
                taps.hit()

        monitoring.register_callback(tool_id, events.PY_START, on_start)
        if target is not None:
            monitoring.register_callback(tool_id, events.INSTRUCTION, on_instruction)
        elif not is_deletion:
            monitoring.register_callback(tool_id, events.LINE, on_line)
        monitoring.set_events(tool_id, events.PY_START)

        def is_active():
            return monitoring.get_tool(tool_id) == "targeted-mutation-python"

        def cleanup():
            if monitoring.get_tool(tool_id) == "targeted-mutation-python":
                monitoring.set_events(tool_id, 0)
                monitoring.free_tool_id(tool_id)

        return is_active, cleanup

    trace.install_monitoring = install_monitoring
    return trace, has_position


class Loader(importlib.machinery.SourceFileLoader):
    def __init__(
        self, fullname, path, root, taps, observations, edit, extra_observations=None
    ):
        super().__init__(fullname, str(path))
        self.taps = taps
        self.source = load_source(path, root)
        self.observations = observations
        self.extra_observations = extra_observations or ()
        self.edit = edit
        self.runtime_name = "_tmt_observe_" + stable_id(self.source.path)
        while self.runtime_name in self.source.text:
            self.runtime_name += "_"

    def exec_module(self, module):
        module.__dict__[self.runtime_name] = self.taps
        super().exec_module(module)

    def _text(self):
        """Return the source text with the edit, as a physical edit leaves it on disk."""
        text = self.source.text
        if not self.edit:
            return text
        start, end = self.edit["start"], self.edit["end"]
        if text[start:end] != self.edit["expression"]:
            raise ValueError("mutation source does not match snapshot")
        return text[:start] + self.edit["replacement"] + text[end:]

    def get_source(self, fullname):
        self.get_filename(fullname)  # refuses other modules, like the original method
        return self._text()

    def _show_edit_in_linecache(self, text):
        """Make `inspect.getsource` and tracebacks show the code that runs.

        They look at the disk only when the size or time of the file changes. Everything
        else that opens the file is noticed by the audit hook.
        """
        lines = io.StringIO(text).readlines() or ["\n"]
        if not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        status = os.stat(self.path)
        linecache.cache[self.path] = (status.st_size, status.st_mtime, lines, self.path)

    def get_code(self, fullname):
        text = self._text()
        target = statement = None
        if self.edit:
            self._show_edit_in_linecache(text)
            if self.edit["is_expression"]:
                target = expression_span(self.edit, self.source)
            else:
                line = self.source.lines[self.edit["line"] - 1]
                statement = (
                    self.edit["line"],
                    len(line[: self.edit["column"] - 1].encode()),
                )
        tree = ast.parse(text, filename=self.path)
        instrument = Instrument(
            self.runtime_name,
            self.observations,
            target,
            extra_observations=self.extra_observations,
            statement=statement,
        )
        tree = ast.fix_missing_locations(instrument.visit(tree))
        if self.edit and not instrument.found:
            raise ValueError("could not locate the mutated code")
        code = compile(tree, self.path, "exec", dont_inherit=True)
        self.taps.instrumented_codes[id(code)] = code
        # `runpy.run_module` and others run the code in a namespace that `exec_module`
        # did not prepare. Names that are missing there are looked up in the built-ins.
        setattr(builtins, self.runtime_name, self.taps)
        return code


class Overlay(importlib.abc.MetaPathFinder):
    def __init__(self, root, taps, observations, edit, extra_observations=None):
        self.root = root
        self.taps = taps
        self.observations = observations
        self.extra_observations = extra_observations or {}
        self.edit = edit

    def find_spec(self, fullname, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(
            spec.loader, importlib.machinery.SourceFileLoader
        ):
            return spec
        candidate = Path(spec.origin)
        try:
            relative = candidate.relative_to(self.root).as_posix()
        except ValueError:
            return spec
        active = self.edit if self.edit and self.edit["path"] == relative else None
        if (
            relative not in self.observations
            and relative not in self.extra_observations
            and active is None
        ):
            return spec
        spec.loader = Loader(
            fullname,
            candidate,
            self.root,
            self.taps,
            self.observations.get(relative, {}),
            active,
            extra_observations=self.extra_observations.get(relative, ()),
        )
        return spec

    def find_distributions(self, *args, **kwargs):
        if any(
            "importlib_metadata" in (getattr(finder, "__module__", None) or "").split(".")
            and hasattr(finder, "find_distributions")
            for finder in sys.meta_path
        ):
            return ()
        finder = getattr(importlib.machinery.PathFinder, "find_distributions", None)
        if finder is None:
            return ()
        return finder(*args, **kwargs)

    def invalidate_caches(self):
        importlib.machinery.PathFinder.invalidate_caches()


def remap_paths(root, original):
    updated = []
    for entry in sys.path:
        path = Path(entry).resolve()
        if path.is_relative_to(original) and not path.is_relative_to(
            Path(sys.prefix).resolve()
        ):
            entry = str(root / path.relative_to(original))
        updated.append(entry)
    sys.path[:] = [str(root), str(root / "src"), *updated]


def export_import_paths(root, original, keep_first):
    """Make Python children started by tests import the snapshot as well.

    Editable installs put the original tree on a child's ``sys.path``, which would
    silently run unmutated code there. PYTHONPATH precedes site-packages, so append
    this worker's project entries to it. Inherited entries keep their order, with
    those in the original tree replaced in place, so user overrides still win.
    ``keep_first`` preserves the leading entry that holds the subprocess tracing hook.
    """
    prefix = Path(sys.prefix).resolve()

    def snapshot_path(entry):
        path = Path(entry).resolve()
        if path.is_relative_to(prefix):
            return None
        if path.is_relative_to(root):
            return path
        if path.is_relative_to(original):
            return root / path.relative_to(original)
        return None

    raw = os.environ.get("PYTHONPATH")
    inherited = raw.split(os.pathsep) if raw else []
    head = inherited[:1] if keep_first else []
    project = [
        str(path)
        for path in map(snapshot_path, sys.path)
        if path is not None and path.exists()
    ]
    remapped = [
        # An empty entry means the child's own working directory.
        str(snapshot_path(entry) or entry) if entry else entry
        for entry in inherited[len(head) :]
    ]
    os.environ["PYTHONPATH"] = os.pathsep.join(
        dict.fromkeys([*head, *remapped, *project])
    )


def _exception_lines(longrepr):
    # pytest marks the raised exception with "E   " lines. The message is cut
    # at 4000 characters, and long tracebacks (subprocess, deep helpers)
    # lose exactly those lines, so keep the last block separately.
    lines = longrepr.splitlines()
    end = None
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].startswith("E "):
            end = index
            break
    if end is None:
        return []
    start = end
    while start > 0 and lines[start - 1].startswith("E "):
        start -= 1
    block = lines[start : end + 1]
    if len(block) > 20:
        block = [*block[:19], "E   ..."]
    return [line[:500] for line in block]


def _output_relative(path: Path, parent: Path) -> Path | None:
    """Find a resolved ancestor even if the volume preserves different spellings."""
    if path.is_relative_to(parent):
        return path.relative_to(parent)
    # Either output can be missing. Compare the existing prefix by identity,
    # then check the remaining components relative to that common directory.
    prefix = parent
    while not prefix.exists() and prefix != prefix.parent:
        prefix = prefix.parent
    suffix = parent.relative_to(prefix)
    for ancestor in (path, *path.parents):
        if ancestor.exists() and prefix.samefile(ancestor):
            relative = path.relative_to(ancestor)
            if relative.is_relative_to(suffix):
                return relative.relative_to(suffix)
            # Missing components have no inode. Only fold their spelling
            # when the existing directory also accepts a case alias.
            size = len(suffix.parts)
            head = Path(*relative.parts[:size])
            if str(head).casefold() == str(suffix).casefold():
                for directory in (prefix, *prefix.parents):
                    swapped = directory.name.swapcase()
                    if swapped != directory.name:
                        alias = directory.with_name(swapped)
                        if alias.exists() and directory.samefile(alias):
                            return Path(*relative.parts[size:])
                        break
            break
    return None


def main():
    os.environ.pop("TMT_IN_WORKER", None)
    startup_hooks = bool({"sitecustomize", "usercustomize"} & sys.modules.keys())
    request_path, response_path = map(Path, sys.argv[1:])
    request = json.loads(request_path.read_text())
    subproc_hits_raw = request.get("subproc_hits")
    subproc_hits_path = Path(subproc_hits_raw) if subproc_hits_raw else None
    progress_raw = request.get("progress_path")
    progress_path = Path(progress_raw) if progress_raw else None
    if subproc_hits_path is not None:
        startup_hooks = False
    root = Path.cwd()
    remap_paths(root, Path(request["original"]))
    export_import_paths(
        root, Path(request["original"]), keep_first=subproc_hits_path is not None
    )
    taps = Taps()
    observations = {
        path: {tuple(loc): site for loc, site in sites}
        for path, sites in request.get("observations", {}).items()
    }
    extra_observations = request.get("extra_observations", {})
    edit = request.get("edit")
    if observations or extra_observations or request["route"] == "overlay":
        overlay = Overlay(
            root,
            taps,
            observations,
            edit if request["route"] == "overlay" else None,
            extra_observations=extra_observations,
        )
        # Keep pytest's assertion rewriting and installed custom import hooks in charge.
        index = sys.meta_path.index(importlib.machinery.PathFinder)
        sys.meta_path[index] = overlay

    progress_handle = (
        progress_path.open("a", encoding="utf-8") if progress_path is not None else None
    )
    # Reentrant, because an audit hook may report from within any other code.
    progress_lock = threading.RLock()

    def _emit_progress_event(payload):
        if progress_handle is None:
            return
        with progress_lock:
            if progress_handle.closed:
                return
            try:
                progress_handle.write(json.dumps(payload) + "\n")
                progress_handle.flush()
            except (OSError, RuntimeError):
                pass

    spawned = False
    spawned_globally = False
    spawned_tests = set()
    spawns_inert = True
    spawned_commands: dict[tuple[str, str | None], None] = {}
    spawn_count = 0
    all_spawns_direct_python = True
    traced_child_inits = set()
    traced_child_exits = set()
    subproc_child_spawn = False
    subproc_init_failed = False
    worker_pid = os.getpid()
    worker_python = Path(sys.executable).resolve()
    orig_monotonic = time.monotonic
    bypassed = False
    observed_paths = {
        str((root / name).resolve())
        for name in set(observations) | set(extra_observations)
    }
    edited_path = None
    if request["route"] == "overlay":
        edited_path = str((root / edit["path"]).resolve())
        observed_paths.add(edited_path)
    collecting = True

    def _is_direct_traced_python_popen(audit_args) -> bool:
        if not audit_args or len(audit_args) < 2:
            return False
        executable, argv = audit_args[0], audit_args[1]
        if not isinstance(argv, (list, tuple)) or not argv:
            return False
        first = argv[0]
        if not isinstance(first, str):
            return False
        exe_str = executable if isinstance(executable, str) else first
        try:
            if os.path.sep in exe_str:
                resolved_exe = Path(exe_str).resolve()
            else:
                found = __import__("shutil").which(exe_str)
                if not found:
                    return False
                resolved_exe = Path(found).resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        if resolved_exe != worker_python:
            return False
        for token in argv[1:]:
            if not isinstance(token, str):
                return False
            if token in {"-c", "-m", "--"} or not token.startswith("-"):
                break
            if token == "-X":
                continue
            if not token.startswith("--") and any(ch in token[1:] for ch in "SIE"):
                return False
        return True

    def record_spawn(
        command: str, *, direct_python: bool = False, inert: bool = False
    ):
        nonlocal spawned, spawned_globally, spawn_count, all_spawns_direct_python
        nonlocal spawns_inert
        if not spawned:
            # Before the child starts: a trial that hangs on it writes no response.
            _emit_progress_event({"e": "spawned"})
        spawned = True
        spawns_inert = spawns_inert and inert
        spawn_count += 1
        if not direct_python:
            all_spawns_direct_python = False
        node = taps.context.get() or taps.current_test
        if node is None or taps.active_fixture_scope is not None:
            spawned_globally = True
        else:
            spawned_tests.add(node)
        if len(spawned_commands) < 10:
            spawned_commands.setdefault((command, node))

    def _from_subprocess_popen() -> bool:
        try:
            frame = sys._getframe(2)
        except ValueError:
            return False
        for _ in range(4):
            if frame is None:
                return False
            if (
                frame.f_code.co_name == "_execute_child"
                and frame.f_globals.get("__name__") == "subprocess"
            ):
                return True
            frame = frame.f_back
        return False

    def _reads_edited_file(name) -> bool:
        """Whether project code opens the edited file, which has the original text on disk.

        Between and after the tests only pytest and its plugins run, such as pytest-cov,
        whose report needs the source of every file.
        """
        if not (collecting or taps.current_test or taps.context.get()):
            return False
        try:
            name = os.fsdecode(name)
            if os.path.realpath(name) != edited_path:
                return False
        except (OSError, TypeError, ValueError):  # for example a file descriptor
            return False
        frame = sys._getframe(2)
        for _ in range(6):
            if frame is None:
                break
            if frame.f_code is load_source.__code__:  # our own import hook
                return False
            frame = frame.f_back
        return True

    def audit(event, args):
        nonlocal bypassed
        if event == "open" and edited_path is not None and not bypassed:
            if _reads_edited_file(args[0]):
                _emit_progress_event({"e": "bypassed"})
                bypassed = True
        if event == "exec" and observed_paths:
            code = args[0]
            co_name = code.co_filename
            matched = co_name in observed_paths
            if not matched and isinstance(co_name, str) and not co_name.startswith("<"):
                try:
                    matched = (
                        os.path.realpath(os.path.abspath(co_name)) in observed_paths
                    )
                except OSError:
                    matched = False
            if matched and taps.instrumented_codes.get(id(code)) is not code:
                if not bypassed:
                    _emit_progress_event({"e": "bypassed"})
                bypassed = True
        if event == "subprocess.Popen":
            if not _is_benign_non_python_popen(args, root):
                record_spawn(
                    _describe_popen(args),
                    direct_python=_is_direct_traced_python_popen(args),
                    inert=_is_inert_popen(args, root),
                )
        elif event == "os.posix_spawn":
            if not _from_subprocess_popen():
                record_spawn(event)
        elif event in {
            "os.fork",
            "os.forkpty",
            "os.system",
            "os.exec",
            "cpython.PyInterpreterState_New",
        }:
            record_spawn(event)

    sys.addaudithook(audit)
    report_unaudited_children(
        record_spawn,
        os.environ["PYTHONPATH"].split(os.pathsep)[0] if subproc_hits_path else None,
    )

    import pytest

    trace, has_position = None, None
    monitor_check, monitor_cleanup = None, None
    coverage_export = None
    if request["route"] == "physical" and edit:
        trace, has_position = physical_tracer(root, edit, taps)
        installed = trace.install_monitoring()
        if installed is not None:
            monitor_check, monitor_cleanup = installed
        else:
            threading.settrace(trace)
            if sys.version_info < (3, 13):
                sys._getframe().f_trace_opcodes = True
            sys.settrace(trace)
    elif request["route"] == "baseline" and request.get("coverage_paths"):
        coverage_export, trace, monitor_check = coverage_tracker(
            root, request["coverage_paths"], taps
        )

    def _ingest_subproc_hits():
        nonlocal subproc_child_spawn, subproc_init_failed
        if subproc_hits_path is None or not subproc_hits_path.exists():
            return
        try:
            lines = subproc_hits_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        with taps.lock:
            for line in lines:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                event = entry.get("event")
                if event == "init":
                    pid = entry.get("pid")
                    ppid = entry.get("ppid")
                    if ppid == worker_pid and isinstance(pid, int):
                        traced_child_inits.add((pid, entry.get("t")))
                    continue
                if event == "exit_ok":
                    pid = entry.get("pid")
                    ppid = entry.get("ppid")
                    if ppid == worker_pid and isinstance(pid, int):
                        traced_child_exits.add((pid, entry.get("t")))
                    continue
                if event == "init_failed":
                    subproc_init_failed = True
                    continue
                if event == "child_spawn":
                    subproc_child_spawn = True
                    continue
                if event != "hit" and not (
                    event is None and ("test" in entry or "scope" in entry)
                ):
                    continue
                taps.active = True
                scope = entry.get("scope")
                if (
                    isinstance(scope, list)
                    and len(scope) == 2
                    and isinstance(scope[0], str)
                    and isinstance(scope[1], str)
                ):
                    taps.activated_scopes.add((scope[0], scope[1]))
                node = entry.get("test")
                if isinstance(node, str) and node:
                    taps.activated_tests.add((node, "call"))
                elif scope is None:
                    taps.activated_globally = True

    if progress_handle is not None:
        taps.on_activate = lambda: _emit_progress_event(
            {"e": "activated", "mono": orig_monotonic()}
        )

    output_flags = {"basetemp": "--basetemp", "xmlpath": "--junitxml", "log_file": "--log-file"}

    class Plugin:
        def __init__(self):
            self.collected = ()
            self.started = []
            self.outcomes = []
            self.failure_after_activation = False
            self.collection_failed_after_activation = False
            self.tracing_lost = False
            self.first_failure = None
            self.first_activated_failure = None
            self.basetemp = None
            self.output_conflict = None
            self.explicit_maxfail = False

        def _reject(self, message):
            self.output_conflict = message
            raise pytest.UsageError(message)

        def _check_output(self, attr, value, config):
            flag = output_flags[attr]
            if attr == "log_file" and value is None and config and hasattr(config.option, attr):
                value = config.getini("log_file") or None
            if not value:
                return value
            original = Path(request["original"]).resolve()
            expanded = os.path.expanduser(os.path.expandvars(value)) if attr == "xmlpath" else value
            # Pytest uses abspath, deliberately preserving the last symlink.
            # Only compare resolved paths. Never hand a link's target to rmtree.
            raw = Path(os.path.abspath(expanded))
            path = raw.resolve()
            if attr == "basetemp":
                if _output_relative(original, path) is not None:
                    self._reject(f"pytest {flag}={raw} contains the original project {original}")
                if _output_relative(root, path) is not None:
                    self._reject(f"pytest {flag}={raw} contains the trial project {root}")
            # TMPDIR may put the trial itself inside the original project.
            relative = None if path.is_relative_to(root) else _output_relative(path, original)
            destination = raw
            if relative is not None:
                destination = root / relative
                path = destination.resolve()
                if not path.is_relative_to(root) or path == root:
                    self._reject(f"invalid project {flag}={raw}")
                if attr == "xmlpath" and os.path.expandvars(str(destination)) != str(destination):
                    self._reject("ambiguous project --junitxml expansion")
                value = str(destination)
            for name in request.get("protected_paths", ()):
                protected = Path(name)
                if (
                    _output_relative(path, protected) is not None
                    or _output_relative(protected, path) is not None
                ):
                    self._reject(f"pytest {flag}={path} conflicts with protected path {protected}")
            if attr == "basetemp":
                if raw.is_symlink() or destination.is_symlink():
                    self._reject(f"pytest {flag}={raw} is a symlink")
                self.basetemp = str(path)
                if config and path.is_relative_to(root):
                    path.parent.mkdir(parents=True, exist_ok=True)
            return value

        def _check_outputs(self, options, config=None):
            for attr in output_flags:
                if hasattr(options, attr):
                    value = getattr(options, attr)
                    checked = self._check_output(attr, value, config)
                    if checked != value:
                        setattr(options, attr, checked)

        @pytest.hookimpl(wrapper=True)
        def pytest_cmdline_parse(self):
            try:
                config = yield
            except pytest.UsageError as error:
                # pytest 8/9 reject a JUnit directory during argument parsing,
                # before initial conftests. Protect reports inside it too.
                prefix = "--junitxml must be a filename, given: "
                if str(error).startswith(prefix):
                    self._check_outputs(types.SimpleNamespace(xmlpath=str(error)[len(prefix):]))
                raise

            # pytest_configure is historic and cannot be wrapped. A later
            # configure hook can change a path immediately before logging opens
            # it or JUnit captures it. Validate writes throughout configuration.
            class CheckedOptions(argparse.Namespace):
                def __setattr__(options, name, value):
                    if name in output_flags:
                        value = self._check_output(name, value, config)
                    super().__setattr__(name, value)

            config.option = CheckedOptions(**vars(config.option))
            return config

        @pytest.hookimpl(tryfirst=True)
        def pytest_load_initial_conftests(self, early_config, args):
            # The merged argument list distinguishes explicit --maxfail=0
            # from pytest's default, including ini and PYTEST_ADDOPTS.
            self.explicit_maxfail = any(
                token in {"-x", "--exitfirst", "--maxfail"} or token.startswith("--maxfail=")
                for token in args
            )
            self._check_outputs(early_config.known_args_namespace, early_config)

        @pytest.hookimpl(tryfirst=True)
        def pytest_configure(self, config):
            self._check_outputs(config.option, config)
            self.explicit_maxfail |= bool(config.option.maxfail)

        @pytest.hookimpl(tryfirst=True)
        def pytest_sessionstart(self, session):
            # A later option assignment may postdate creation of the factory.
            factory = getattr(session.config, "_tmp_path_factory", None)
            if factory is not None:
                actual = factory._given_basetemp
                self.basetemp = str(actual.resolve()) if actual is not None else None

        def _make_failure(self, report, default_when):
            longrepr = getattr(report, "longreprtext", "") or str(
                getattr(report, "longrepr", "") or ""
            )
            limit = 4000
            return {
                "nodeid": getattr(report, "nodeid", "") or "",
                "when": getattr(report, "when", default_when) or default_when,
                "message": longrepr[:limit],
                "exception": _exception_lines(longrepr),
                "truncated": len(longrepr) > limit,
            }

        def _record_failure(self, report, default_when):
            if not getattr(report, "failed", False) or self.first_failure is not None:
                return
            self.first_failure = self._make_failure(report, default_when)

        def pytest_collectreport(self, report):
            self._record_failure(report, "collect")
            if report.failed:
                _ingest_subproc_hits()
                if taps.active:
                    self.collection_failed_after_activation = True

        def pytest_collection_finish(self, session):
            nonlocal collecting
            collecting = False
            self.collected = [item.nodeid for item in session.items]
            _emit_progress_event({"e": "collected", "n": len(self.collected)})

        @pytest.hookimpl(wrapper=True)
        def pytest_fixture_setup(self, fixturedef, request):
            scope = fixturedef.scope
            previous = taps.active_fixture_scope
            prev_env_scope = os.environ.get("TMT_SUBPROC_SCOPE")
            if scope != "function":
                nodeid = getattr(request.node, "nodeid", "")
                if scope == "package":
                    scope_id = nodeid.rsplit("/", 1)[0] if "/" in nodeid else ""
                else:
                    scope_id = nodeid
                taps.active_fixture_scope = (scope, scope_id)
                if subproc_hits_path is not None:
                    os.environ["TMT_SUBPROC_SCOPE"] = json.dumps([scope, scope_id])
            try:
                return (yield)
            finally:
                taps.active_fixture_scope = previous
                if subproc_hits_path is not None:
                    if prev_env_scope is None:
                        os.environ.pop("TMT_SUBPROC_SCOPE", None)
                    else:
                        os.environ["TMT_SUBPROC_SCOPE"] = prev_env_scope

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_protocol(self, item, nextitem):
            self.started.append(item.nodeid)
            if monitor_check is not None:
                if not monitor_check():
                    self.tracing_lost = True
            elif trace is not None and sys.gettrace() is not trace:
                self.tracing_lost = True
            token = taps.context.set(item.nodeid)
            taps.current_test = item.nodeid
            if subproc_hits_path is not None:
                os.environ["TMT_SUBPROC_TEST"] = item.nodeid
            start_mono = time.monotonic() if progress_handle is not None else 0.0
            if progress_handle is not None:
                _emit_progress_event(
                    {"e": "start", "nodeid": item.nodeid, "wall": time.time()}
                )
            completed_normally = False
            try:
                result = yield
                completed_normally = True
                return result
            finally:
                if progress_handle is not None and completed_normally:
                    _emit_progress_event(
                        {
                            "e": "end",
                            "nodeid": item.nodeid,
                            "d": max(0.0, time.monotonic() - start_mono),
                            "wall": time.time(),
                        }
                    )
                if subproc_hits_path is not None:
                    os.environ.pop("TMT_SUBPROC_TEST", None)
                taps.current_test = None
                taps.context.reset(token)

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_setup(self, item):
            token = taps.phase.set("setup")
            try:
                return (yield)
            finally:
                taps.phase.reset(token)

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_call(self, item):
            token = taps.phase.set("call")
            try:
                return (yield)
            finally:
                taps.phase.reset(token)

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_teardown(self, item):
            token = taps.phase.set("teardown")
            try:
                return (yield)
            finally:
                taps.phase.reset(token)

        def pytest_runtest_logreport(self, report):
            self.outcomes.append([report.nodeid, report.when, report.outcome])
            self._record_failure(report, "call")
            if report.failed:
                _ingest_subproc_hits()
                if taps.is_activated_for(report.nodeid):
                    self.failure_after_activation = True
                    if self.first_activated_failure is None:
                        self.first_activated_failure = self._make_failure(report, "call")

    plugin = Plugin()
    coverage = {}
    try:
        status = pytest.main(["-q", *request["args"]], plugins=[plugin])
    finally:
        if progress_handle is not None:
            with progress_lock:
                try:
                    progress_handle.close()
                except OSError:
                    pass
        _ingest_subproc_hits()
        if monitor_cleanup is not None:
            monitor_cleanup()
        if coverage_export is not None:
            exported = coverage_export()
            coverage = {} if plugin.tracing_lost else exported
    outside = []
    original = Path(request["original"])
    prefix = Path(sys.prefix)
    for key, module in tuple(sys.modules.items()):
        if key == __package__ or key.startswith(__package__ + "."):
            continue
        name = getattr(module, "__file__", None)
        if isinstance(name, str) and os.path.isabs(name):
            candidate = Path(name)
            if (
                candidate.is_relative_to(original)
                and not candidate.is_relative_to(prefix)
                and not candidate.is_relative_to(root)
            ):
                outside.append(name)
    response = {
        "code": int(status),
        "collected": plugin.collected,
        "basetemp": plugin.basetemp,
        "explicit_maxfail": plugin.explicit_maxfail,
        "output_conflict": plugin.output_conflict,
        "started": plugin.started,
        "outcomes": plugin.outcomes,
        "active": taps.active,
        "activation_kind": taps.activation_kind,
        "failure_after_activation": plugin.failure_after_activation,
        "collection_failed_after_activation": plugin.collection_failed_after_activation,
        "first_failure": plugin.first_failure,
        "first_activated_failure": plugin.first_activated_failure,
        "outside": sorted(set(outside)),
        "observations": taps.output(),
        "extra_observations": taps.output_extra(),
        "chain_hits": taps.output_chain_hits(),
        "startup_hooks": startup_hooks,
        "pytest_origin": str(Path(pytest.__file__).resolve()),
        "spawned": spawned,
        "spawned_globally": spawned_globally,
        "spawned_tests": sorted(spawned_tests),
        "spawns_inert": spawned and spawns_inert,
        "spawned_commands": [list(item) for item in spawned_commands],
        "all_subprocesses_traced": (
            subproc_hits_path is not None
            and spawn_count > 0
            and all_spawns_direct_python
            and len(traced_child_inits) == spawn_count
            and traced_child_exits == traced_child_inits
            and not subproc_child_spawn
            and not subproc_init_failed
        ),
        "bypassed": bypassed,
        "coverage": coverage,
        "activation_known": (
            taps.active
            or has_position is None
            or (not plugin.tracing_lost and has_position())
        ),
    }
    response_path.write_text(json.dumps(response), encoding="utf-8")
