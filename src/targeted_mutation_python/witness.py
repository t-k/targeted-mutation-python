"""Build concrete witnesses for directly callable comparison returns."""

from __future__ import annotations

import ast
from pathlib import PurePosixPath

from .discovery import load_source, numeric_literal
from .model import OPERATORS


def literal(value):
    if type(value) is int:
        try:
            return str(value)
        except ValueError:
            return hex(value)
    return repr(value)


def suggestion(root, result):
    edit = result.edit
    if result.status not in {"input-gap", "assertion-gap"} or not edit.old_op:
        return None
    parts = list(PurePosixPath(edit.path).with_suffix("").parts)
    if parts[0] == "src":
        parts.pop(0)
    if parts and parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(p.isidentifier() for p in parts):
        return None
    module = ".".join(parts)
    tree = ast.parse(load_source(root / edit.path, root).text)
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.decorator_list:
            continue
        body = function.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body = body[1:]
        if len(body) != 1 or not isinstance(body[0], ast.Return):
            continue
        comparison = body[0].value
        if not isinstance(comparison, ast.Compare) or comparison.lineno != edit.line:
            continue
        if len(comparison.comparators) != 1:
            continue
        lhs = comparison.left
        rhs = comparison.comparators[0]
        if not (isinstance(lhs, ast.Name) or isinstance(rhs, ast.Name)):
            continue
        args = function.args
        if args.kwonlyargs or args.vararg or args.kwarg:
            continue
        observed = result.observed_operands
        if observed:
            left, right, _ = observed
        elif edit.missing is not None:
            if edit.rule == "comparison-threshold":
                if numeric_literal(rhs) is not None:
                    left, right = edit.missing, numeric_literal(rhs)
                else:
                    left, right = numeric_literal(lhs), edit.missing
            else:
                left, right = edit.missing, 0
        else:
            continue
        parameters = {}
        if isinstance(lhs, ast.Name):
            parameters[lhs.id] = left
        elif numeric_literal(lhs) != left and not (
            isinstance(lhs, ast.Constant)
            and type(lhs.value) is type(left)
            and lhs.value == left
        ):
            continue
        if isinstance(rhs, ast.Name):
            if rhs.id in parameters and parameters[rhs.id] != right:
                continue
            parameters[rhs.id] = right
        elif numeric_literal(rhs) != right and not (
            isinstance(rhs, ast.Constant)
            and type(rhs.value) is type(right)
            and rhs.value == right
        ):
            continue
        named = [arg.arg for arg in (*args.posonlyargs, *args.args)]
        if set(named) != set(parameters) or None in parameters.values():
            continue
        expected = OPERATORS[edit.old_op](left, right)
        if isinstance(rhs, ast.Name) and not isinstance(lhs, ast.Name):
            boundary = edit.threshold if edit.threshold is not None else left
            if edit.shift:
                boundary += edit.shift
            mutated = OPERATORS[edit.new_op](boundary, right)
        else:
            boundary = edit.threshold if edit.threshold is not None else right
            if edit.shift:
                boundary += edit.shift
            mutated = OPERATORS[edit.new_op](left, boundary)
        if expected == mutated:
            continue
        values = ", ".join(literal(parameters[name]) for name in named)
        return {
            "status": "candidate",
            "import": f"from {module} import {function.name}",
            "assertion": f"assert {function.name}({values}) is {expected}",
            "original": expected,
            "mutant": mutated,
        }
    return None


def verify(runner, result, witness):
    identifier = result.edit.id
    marker = f"TMT_WITNESS_{identifier}"
    name = f"tmt_witness_{identifier}.py"
    text = (
        f"{witness['import']}\n\ndef test_tmt_witness():\n"
        f"    {witness['assertion']}, {marker!r}\n"
    )
    extra = (name, text)
    arguments = (name, "-o", "addopts=", "--tb=short")
    original = runner.execute(extra_file=extra, args=arguments)
    if original.timed_out or original.code not in (0, 1):
        return {
            **witness,
            "status": "error",
            "detail": original.detail or "witness original run did not complete",
        }
    if (
        not original.passed
        or len(original.started) != 1
        or original.called_outcome(original.started[0]) != "passed"
    ):
        return {**witness, "status": "unverified"}
    mutant = runner.execute(
        "physical", edit=result.edit, extra_file=extra, args=arguments
    )
    if mutant.timed_out or mutant.code not in (0, 1):
        return {
            **witness,
            "status": "error",
            "detail": mutant.detail or "witness mutant run did not complete",
        }
    if (
        mutant.code != 1
        or mutant.collected != original.collected
        or mutant.started != original.started
        or mutant.called_outcome(original.started[0]) != "failed"
        or not mutant.failure_after_activation
        or f"AssertionError: {marker}" not in mutant.detail
    ):
        return {**witness, "status": "unverified"}
    return {**witness, "status": "verified"}
