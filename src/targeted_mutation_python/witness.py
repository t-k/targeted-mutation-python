"""Build concrete witnesses for directly callable comparison returns."""

from __future__ import annotations

import ast
from pathlib import PurePosixPath

from .discovery import load_source, numeric_literal
from .model import OPERATORS

# Each execution gets a fresh snapshot. Override PYTEST_ADDOPTS even when
# building a new argument list without the campaign's CLI options.
_WITNESS_ARGS = ("-o", "addopts=", "--tb=short", "--basetemp=.tmt-witness-tmp")


def literal(value):
    if type(value) is int:
        try:
            return str(value)
        except ValueError:
            return hex(value)
    return repr(value)


def _first_failure_summary(trial) -> str:
    if trial.first_failure:
        for line in reversed(trial.first_failure.get("exception") or ()):
            stripped = line.strip()
            if stripped.startswith("E "):
                return stripped[2:].strip()[:160]
        message = (trial.first_failure.get("message") or "").strip()
        for line in reversed(message.splitlines()):
            stripped = line.strip()
            if stripped.startswith("E "):
                return stripped[2:].strip()[:160]
        if message:
            return message.splitlines()[-1].strip()[:160]
    if trial.detail:
        for line in reversed(trial.detail.splitlines()):
            stripped = line.strip()
            if stripped.startswith("E "):
                return stripped[2:].strip()[:160]
    return ""


def _candidate_operand_pairs(result, lhs, rhs, observation=None):
    edit = result.edit
    pairs: list[tuple[object, object]] = []
    seen: set[tuple[type, object, type, object]] = set()

    def push(left, right):
        key = (type(left), left, type(right), right)
        if key not in seen:
            seen.add(key)
            pairs.append((left, right))

    observed = result.observed_operands
    if observed:
        push(observed[0], observed[1])
        return pairs
    if edit.missing is not None:
        if edit.rule == "comparison-threshold":
            if numeric_literal(rhs) is not None:
                push(edit.missing, numeric_literal(rhs))
            else:
                push(numeric_literal(lhs), edit.missing)
            return pairs
        # comparison-margin: left - right == edit.missing distinguishes the margin.
        if observation is not None and getattr(observation, "samples", None):
            for sample in observation.samples.values():
                obs_left, obs_right, _ = sample
                if type(obs_right) is int and type(edit.missing) is int:
                    push(obs_right + edit.missing, obs_right)
                if type(obs_left) is int and type(edit.missing) is int:
                    push(obs_left, obs_left - edit.missing)
        push(edit.missing, 0)
        return pairs
    # Boundary operator input-gap on variable-vs-variable comparison (e.g. a <= b -> a < b):
    # equal operands (x, x) distinguish <= vs < and >= vs >.
    if (
        edit.rule == "comparison-operator"
        and result.status == "input-gap"
        and isinstance(lhs, ast.Name)
        and isinstance(rhs, ast.Name)
        and {edit.old_op, edit.new_op} in ({"<", "<="}, {">", ">="})
    ):
        if observation is not None and getattr(observation, "samples", None):
            for sample in observation.samples.values():
                obs_left, obs_right, _ = sample
                if type(obs_right) in (int, float):
                    push(obs_right, obs_right)
                if type(obs_left) in (int, float):
                    push(obs_left, obs_left)
        push(0, 0)
    return pairs


def _assigns_any_param(stmts: list[ast.stmt], param_names: set[str]) -> bool:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and node.id in param_names
            ):
                return True
    return False


def _matching_return_compare(
    function: ast.FunctionDef, line: int, param_names: set[str]
) -> ast.Compare | None:
    body = function.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if not body:
        return None
    for idx, stmt in enumerate(body):
        if (
            isinstance(stmt, ast.Return)
            and isinstance(stmt.value, ast.Compare)
            and stmt.value.lineno == line
        ):
            if _assigns_any_param(body[:idx], param_names):
                return None
            return stmt.value
    return None


def suggestions(root, result, observation=None) -> list[dict]:
    edit = result.edit
    if result.status not in {"input-gap", "assertion-gap"} or not edit.old_op:
        return []
    parts = list(PurePosixPath(edit.path).with_suffix("").parts)
    if parts[0] == "src":
        parts.pop(0)
    if parts and parts[-1] == "__init__":
        parts.pop()
    if not parts or not all(p.isidentifier() for p in parts):
        return []
    module = ".".join(parts)
    tree = ast.parse(load_source(root / edit.path, root).text)
    candidates: list[dict] = []
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.decorator_list:
            continue
        args = function.args
        if args.kwonlyargs or args.vararg or args.kwarg:
            continue
        named = [arg.arg for arg in (*args.posonlyargs, *args.args)]
        comparison = _matching_return_compare(function, edit.line, set(named))
        if comparison is None or len(comparison.comparators) != 1:
            continue
        lhs = comparison.left
        rhs = comparison.comparators[0]
        if not (isinstance(lhs, ast.Name) or isinstance(rhs, ast.Name)):
            continue
        for left, right in _candidate_operand_pairs(result, lhs, rhs, observation):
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
            candidates.append(
                {
                    "status": "candidate",
                    "import": f"from {module} import {function.name}",
                    "assertion": f"assert {function.name}({values}) is {expected}",
                    "original": expected,
                    "mutant": mutated,
                }
            )
    return candidates


def suggestion(root, result, observation=None):
    items = suggestions(root, result, observation)
    return items[0] if items else None


def verify(runner, result, witness):
    identifier = result.edit.id
    marker = f"TMT_WITNESS_{identifier}"
    name = f"tmt_witness_{identifier}.py"
    text = (
        f"{witness['import']}\n\ndef test_tmt_witness():\n"
        f"    {witness['assertion']}, {marker!r}\n"
    )
    extra = (name, text)
    arguments = (name, *_WITNESS_ARGS)
    original = runner.execute(extra_file=extra, args=arguments)
    if getattr(original, "cancelled", False):
        return {
            **witness,
            "status": "cancelled",
            "detail": "interrupted during witness verification",
        }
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
        summary = _first_failure_summary(original)
        out = {**witness, "status": "unverified"}
        if summary:
            out["detail"] = f"original raised/failed: {summary}"
        return out
    mutant = runner.execute(
        "physical", edit=result.edit, extra_file=extra, args=arguments
    )
    if getattr(mutant, "cancelled", False):
        return {
            **witness,
            "status": "cancelled",
            "detail": "interrupted during witness verification",
        }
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
        out = {**witness, "status": "unverified"}
        summary = _first_failure_summary(mutant)
        if summary:
            out["detail"] = f"mutant did not fail at witness assertion: {summary}"
        return out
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
    arguments = (nodeid, "-s", *_WITNESS_ARGS)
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
        if cap_trial.blocked:
            return {"status": "error", "detail": cap_trial.detail}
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
            args=(nodeid, *_WITNESS_ARGS),
            use_forkserver=False,
        )
        if orig_check.blocked:
            return {"status": "error", "detail": orig_check.detail}
        if not orig_check.passed or orig_check.called_outcome(nodeid) != "passed":
            continue
        mut_check = runner.execute(
            "physical",
            edit=result.edit,
            override_file=(test_rel, checked_bytes),
            args=(nodeid, *_WITNESS_ARGS),
            use_forkserver=False,
        )
        if mut_check.blocked:
            return {"status": "error", "detail": mut_check.detail}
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
