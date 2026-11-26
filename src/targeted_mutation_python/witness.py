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


def _find_test_function(tree: ast.Module, func_parts: list[str]) -> ast.FunctionDef | None:
    nodes = tree.body
    for index, part in enumerate(func_parts):
        name = part.partition("[")[0]
        is_last = index == len(func_parts) - 1
        found = None
        for node in nodes:
            if is_last and isinstance(node, ast.FunctionDef) and node.name == name:
                return node
            if not is_last and isinstance(node, ast.ClassDef) and node.name == name:
                found = node.body
                break
        if found is None:
            return None
        nodes = found
    return None


def _is_safe_literal_value(value: object) -> bool:
    if value is None or type(value) in (bool, int, float, str, bytes):
        return True
    if isinstance(value, (list, tuple)) and len(value) <= 16:
        return all(_is_safe_literal_value(item) for item in value)
    if isinstance(value, dict) and len(value) <= 16:
        return all(
            _is_safe_literal_value(k) and _is_safe_literal_value(v)
            for k, v in value.items()
        )
    return False


def synthesize_in_test_assertion(runner, result, nodeid: str) -> dict | None:
    """Synthesize and verify an in-place assertion for a bare call in an existing test."""
    test_rel, sep, func_spec = nodeid.partition("::")
    if not sep or not test_rel.endswith(".py"):
        return None
    test_path = (runner.workspace.seed / test_rel).resolve()
    if not test_path.is_file() or not test_path.is_relative_to(
        runner.workspace.seed.resolve()
    ):
        return None
    source = load_source(test_path, runner.workspace.seed)
    try:
        tree = ast.parse(source.text, filename=test_rel)
    except SyntaxError:
        return None
    func = _find_test_function(tree, func_spec.split("::"))
    if func is None:
        return None
    bare_calls = [
        stmt
        for stmt in func.body
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and stmt.lineno == stmt.end_lineno
    ][:4]
    if not bare_calls:
        return None
    identifier = result.edit.id
    capture_tag = f"TMT_CAPTURE_{identifier}="
    marker = f"TMT_WITNESS_{identifier}"
    arguments = (nodeid, "-s", "-o", "addopts=", "--tb=short")
    for stmt in bare_calls:
        start, _ = source.location(stmt.lineno, stmt.col_offset)
        end, _ = source.location(stmt.end_lineno, stmt.end_col_offset)
        call_src = source.text[start:end].strip()
        if not call_src:
            continue
        capture_stmt = f"print({capture_tag!r} + repr({call_src}))"
        captured_bytes = (
            (source.text[:start] + capture_stmt + source.text[end:])
            .replace("\n", source.newline)
            .encode(source.encoding)
        )
        cap_trial = runner.execute(
            override_file=(test_rel, captured_bytes),
            args=arguments,
            use_forkserver=False,
        )
        if not cap_trial.passed or cap_trial.called_outcome(nodeid) != "passed":
            continue
        raw_repr = None
        for line in cap_trial.detail.splitlines():
            if capture_tag in line:
                raw_repr = line.split(capture_tag, 1)[1].strip()
                break
        if not raw_repr or len(raw_repr) > 256:
            continue
        try:
            value = ast.literal_eval(raw_repr)
        except (SyntaxError, ValueError):
            continue
        if not _is_safe_literal_value(value):
            continue
        op = "is" if value is None or type(value) is bool else "=="
        val_text = literal(value) if type(value) is int else repr(value)
        assertion = f"assert {call_src} {op} {val_text}"
        checked_bytes = (
            (source.text[:start] + f"{assertion}, {marker!r}" + source.text[end:])
            .replace("\n", source.newline)
            .encode(source.encoding)
        )
        orig_check = runner.execute(
            override_file=(test_rel, checked_bytes),
            args=(nodeid, "-o", "addopts=", "--tb=short"),
            use_forkserver=False,
        )
        if not orig_check.passed or orig_check.called_outcome(nodeid) != "passed":
            continue
        mut_check = runner.execute(
            "physical",
            edit=result.edit,
            override_file=(test_rel, checked_bytes),
            args=(nodeid, "-o", "addopts=", "--tb=short"),
            use_forkserver=False,
        )
        if (
            mut_check.code == 1
            and mut_check.collected == orig_check.collected
            and mut_check.started == orig_check.started
            and mut_check.called_outcome(nodeid) == "failed"
            and mut_check.failure_after_activation
            and f"AssertionError: {marker}" in mut_check.detail
        ):
            return {
                "status": "verified",
                "in_test": nodeid,
                "in_test_line": stmt.lineno,
                "assertion": assertion,
            }
    return None
