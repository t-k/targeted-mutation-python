"""Regression and PICT matrix tests for the v0.9.0 full-project review fixes."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import re
import signal
import subprocess
import sys
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import (
    Report,
    Result,
    validate_checkpoint_result,
)
from targeted_mutation_python.checkpoint import VOLATILE_ENV, Checkpoint, identity
from targeted_mutation_python.discovery import discover, load_source, proposals
from targeted_mutation_python.model import Edit
from targeted_mutation_python.report import render
from targeted_mutation_python.runner import _remap_test_args
from targeted_mutation_python.scope import changed
from targeted_mutation_python.worker import Taps, _is_benign_non_python_popen
from targeted_mutation_python.workspace import Workspace

REPO = Path(__file__).resolve().parents[1]
PICT_TSV = REPO / "verification" / "pict" / "full-review-v090.tsv"


def _load_pict_rows() -> list[dict[str, str]]:
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    )


def _init_repo(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "baseline")


# --- R-1: tmt:ignore must not leak across rules when candidates are merged ---

IGNORE_SOURCES = {
    "none": "def f(a):\n    return a and None\n",
    "same_rule_duplicate": (
        "def f(a):\n"
        "    return (\n"
        "        a\n"
        "        and a  # tmt:ignore[boolean-operand] dup\n"
        "    )\n"
    ),
    "other_rule_ignored": (
        "def f(a):\n    return a and None  # tmt:ignore[return-value] why\n"
    ),
    "first_rule_ignored": (
        "def f(a):\n    return a and None  # tmt:ignore[boolean-operand] why\n"
    ),
    "all_rules_ignored": (
        "def f(a):\n"
        "    return a and None  # tmt:ignore[boolean-operand, return-value] why\n"
    ),
}


def _edits(root: Path, body: str) -> list[Edit]:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "m.py"
    path.write_text(body, encoding="utf-8")
    source = load_source(path, root)
    return [edit for site in discover(source, "full") for edit in proposals(site)]


def check_ignore_dedupe(case: str, tmp: Path) -> None:
    edits = _edits(tmp, IGNORE_SOURCES[case])
    replacements = [edit.replacement for edit in edits]
    assert len(replacements) == len(set(replacements))
    by_replacement = {edit.replacement: edit for edit in edits}
    if case == "same_rule_duplicate":
        dropped = by_replacement["(a)"]
        assert dropped.rule == "boolean-operand"
        assert dropped.ignore == "dup"
        return
    shared = by_replacement["(None)"]
    if case == "none":
        assert shared.ignore is None
        assert shared.rule == "boolean-operand"
    elif case == "other_rule_ignored":
        assert shared.ignore is None
        assert shared.rule == "boolean-operand"
        assert by_replacement["(True)"].ignore == "why"
    elif case == "first_rule_ignored":
        assert shared.ignore is None
        assert shared.rule == "return-value"
        assert by_replacement["(a)"].ignore == "why"
    else:
        assert case == "all_rules_ignored"
        assert shared.ignore == "why"
        assert shared.rule == "boolean-operand"


@pytest.mark.parametrize("case", sorted(IGNORE_SOURCES))
def test_ignore_is_scoped_to_its_own_rule_when_candidates_merge(tmp_path, case):
    check_ignore_dedupe(case, tmp_path)


# --- R-2: --since scopes a renamed file to its changed lines only ---

BODY = "".join(f"def f{n}(x):\n    return x >= {n}\n" for n in range(20))


def check_since_change(case: str, tmp: Path) -> None:
    root = tmp / "repo"
    _init_repo(root, {"a.py": BODY})
    edited = BODY.replace("return x >= 10\n", "return x >= 1000\n")
    edited_line = BODY[: BODY.index("return x >= 10\n")].count("\n") + 1
    if case == "modified":
        (root / "a.py").write_text(edited, encoding="utf-8")
        lines, _ = changed(root, "HEAD")
        assert lines == {"a.py": [(edited_line, edited_line)]}
    elif case == "renamed_with_edit":
        _git(root, "mv", "a.py", "b.py")
        (root / "b.py").write_text(edited, encoding="utf-8")
        lines, _ = changed(root, "HEAD")
        assert lines == {"b.py": [(edited_line, edited_line)]}
    elif case == "renamed_only":
        _git(root, "mv", "a.py", "b.py")
        lines, _ = changed(root, "HEAD")
        assert lines == {"b.py": []}
    else:
        assert case == "added"
        (root / "new.py").write_text("def g(x):\n    return x > 1\n", encoding="utf-8")
        _git(root, "add", "new.py")
        lines, _ = changed(root, "HEAD")
        assert lines == {"new.py": [(1, 2)]}


@pytest.mark.parametrize(
    "case", ["modified", "renamed_with_edit", "renamed_only", "added"]
)
def test_since_scopes_renamed_file_to_changed_lines(tmp_path, case):
    check_since_change(case, tmp_path)


def test_since_keeps_committed_rename_scoped_to_changed_lines(tmp_path):
    root = tmp_path / "repo"
    _init_repo(root, {"a.py": BODY})
    _git(root, "mv", "a.py", "b.py")
    (root / "b.py").write_text(
        BODY.replace("return x >= 3\n", "return x >= 300\n"), encoding="utf-8"
    )
    _git(root, "commit", "-q", "-am", "rename")
    lines, _ = changed(root, "HEAD~1")
    assert lines == {"b.py": [(8, 8)]}


# --- R-3 / R-4: checkpoint recovery and record validation ---

GOOD_RESULT = {
    "status": "killed",
    "evidence": "source-replay",
    "detail": "",
    "witness": None,
    "has_sample": False,
    "test": None,
}


def check_checkpoint_file(case: str, tmp: Path) -> None:
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "journal.jsonl"
    header = json.dumps({"schema": 1, "identity": "abc"}, separators=(",", ":"))
    good = json.dumps({"id": "m1", "result": GOOD_RESULT}, separators=(",", ":"))

    def opened():
        return Checkpoint(path, "abc", validate=validate_checkpoint_result)

    if case == "absent":
        with opened() as journal:
            assert journal.records == {}
            journal.store("m1", GOOD_RESULT)
    elif case == "valid":
        path.write_text(f"{header}\n{good}\n", encoding="utf-8")
        with opened() as journal:
            assert journal.records == {"m1": GOOD_RESULT}
        return
    elif case == "torn_header":
        path.write_text(header[:9], encoding="utf-8")
        with opened() as journal:
            assert journal.records == {}
            assert journal.reset is False
            journal.store("m1", GOOD_RESULT)
    elif case == "torn_tail":
        path.write_text(f"{header}\n{good}\n{good[:11]}", encoding="utf-8")
        with opened() as journal:
            assert journal.records == {"m1": GOOD_RESULT}
        assert path.read_text(encoding="utf-8") == f"{header}\n{good}\n"
        return
    else:
        broken = dict(GOOD_RESULT)
        if case == "bad_status":
            broken["status"] = "bogus"
        else:
            assert case == "missing_evidence"
            del broken["evidence"]
        row = json.dumps({"id": "m1", "result": broken}, separators=(",", ":"))
        path.write_text(f"{header}\n{row}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="corrupt checkpoint record"):
            with opened():
                pass
        return
    with opened() as journal:
        assert journal.records == {"m1": GOOD_RESULT}


@pytest.mark.parametrize(
    "case",
    ["absent", "valid", "torn_header", "torn_tail", "bad_status", "missing_evidence"],
)
def test_checkpoint_recovers_torn_header_and_rejects_bad_records(tmp_path, case):
    check_checkpoint_file(case, tmp_path)


def test_checkpoint_complete_garbage_header_is_still_corrupt(tmp_path):
    path = tmp_path / "journal.jsonl"
    path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt checkpoint"):
        with Checkpoint(path, "abc"):
            pass


@pytest.mark.parametrize(
    "result",
    [
        {**GOOD_RESULT, "status": "not-evaluated"},
        {**GOOD_RESULT, "status": 1},
        {**GOOD_RESULT, "evidence": None},
        {**GOOD_RESULT, "detail": 3},
        {**GOOD_RESULT, "has_sample": "yes"},
        {**GOOD_RESULT, "test": 5},
        {**GOOD_RESULT, "witness": "text"},
    ],
)
def test_validate_checkpoint_result_rejects_malformed_fields(result):
    assert validate_checkpoint_result(GOOD_RESULT)
    assert validate_checkpoint_result({"status": "unreached", "evidence": "static"})
    assert validate_checkpoint_result(
        {**GOOD_RESULT, "witness": {"status": "candidate", "assertion": "x"}}
    )
    assert validate_checkpoint_result({**GOOD_RESULT, "test": "tests/t.py::test_x"})
    assert not validate_checkpoint_result(result)


@pytest.mark.parametrize(
    "row",
    [
        "[1]",
        "5",
        '"text"',
        '{"id":"a"}',
        '{"id":"a","result":{},"extra":1}',
        '{"id":1,"result":{}}',
        '{"id":"a","result":[]}',
    ],
)
def test_checkpoint_rejects_malformed_rows_without_a_validator(tmp_path, row):
    path = tmp_path / "journal.jsonl"
    header = '{"schema":1,"identity":"abc"}'
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt checkpoint record"):
        with Checkpoint(path, "abc"):
            pass


def test_checkpoint_without_validator_accepts_any_result_and_rejects_duplicates(
    tmp_path,
):
    path = tmp_path / "journal.jsonl"
    header = '{"schema":1,"identity":"abc"}'
    row = '{"id":"a","result":{"anything":1}}'
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with Checkpoint(path, "abc") as journal:
        assert journal.records == {"a": {"anything": 1}}
    path.write_text(f"{header}\n{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt checkpoint record"):
        with Checkpoint(path, "abc"):
            pass


def test_validate_checkpoint_result_never_raises_on_unhashable_status():
    assert not validate_checkpoint_result({**GOOD_RESULT, "status": ["killed"]})


def test_identity_tolerates_distributions_without_name_or_version(
    tmp_path, monkeypatch
):
    import importlib.metadata
    import types

    def fake(name, version):
        return types.SimpleNamespace(
            name=name, version=version, read_text=lambda _name: None
        )

    dists = [fake(None, "1"), fake("a", "1"), fake("a", None), fake("b", "2")]
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: iter(dists))
    first = identity(tmp_path, {}, [])
    dists[1] = fake("a", "9")
    assert identity(tmp_path, {}, []) != first
    dists[1] = fake("a", "1")
    dists[0] = fake("named", "1")
    assert identity(tmp_path, {}, []) != first


# --- R-5: identity ignores per-session environment variables only ---


def check_env_change(case: str, tmp: Path, monkeypatch) -> None:
    project = tmp / "identity-project"
    project.mkdir(parents=True, exist_ok=True)
    (project / "m.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("TERM_SESSION_ID", "session-1")
    monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent.1")
    before = identity(project, {"mode": "test"}, [])
    if case == "volatile_var":
        monkeypatch.setenv("TERM_SESSION_ID", "session-2")
    elif case == "stable_var":
        monkeypatch.setenv("SSH_AUTH_SOCK", "/tmp/agent.2")
    after = identity(project, {"mode": "test"}, [])
    assert (before == after) is (case != "stable_var")


@pytest.mark.parametrize("case", ["none", "volatile_var", "stable_var"])
def test_identity_ignores_only_session_environment(tmp_path, monkeypatch, case):
    check_env_change(case, tmp_path, monkeypatch)


def test_identity_ignores_exactly_what_workers_do_not_receive():
    """A name may be left out of the identity only if workers never see it."""
    source = (REPO / "src" / "targeted_mutation_python" / "runner.py").read_text(
        encoding="utf-8"
    )
    assert source.count("if k not in VOLATILE_ENV") == 2
    for name in ("SSH_AUTH_SOCK", "COLUMNS", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"):
        assert name not in VOLATILE_ENV


@pytest.mark.parametrize(
    "line",
    [
        b"",
        b"{",
        b'{"schema":1,"identity":"',
        b'{"schema":1,"identity":"0a1f',
        b'{"schema":1,"identity":"0a1f"',
        b'{"schema":1,"identity":"0a1f"}',
    ],
)
def test_torn_header_prefixes_are_recovered(tmp_path, line):
    path = tmp_path / "journal.jsonl"
    path.write_bytes(line)
    with Checkpoint(path, "0a1f") as journal:
        assert journal.records == {}
    assert path.read_bytes() == b'{"schema":1,"identity":"0a1f"}\n'


@pytest.mark.parametrize(
    "line",
    [
        b"my notes",
        b'{"schema": 1, "identity": "0a1f"}',
        b'{"schema":1,"identity":"0a1f"} trailing',
        b'{"schema":2',
        b'{"name": "package"',
    ],
)
def test_unterminated_foreign_file_is_never_overwritten(tmp_path, line):
    path = tmp_path / "other.txt"
    path.write_bytes(line)
    with pytest.raises(ValueError, match="corrupt checkpoint"):
        with Checkpoint(path, "0a1f", reset_on_mismatch=True):
            pass
    assert path.read_bytes() == line


# --- R-6: reports are strict JSON without terminal escapes ---

ESC_LITERAL = "x == '\x1b]0;evil\x07\x1b[31mred'"


def _reject_constant(token):
    raise AssertionError(f"non-strict JSON token: {token}")


def _strict_loads(text: str):
    return json.loads(text, parse_constant=_reject_constant)


def check_report(value: str, fmt: str, tmp: Path) -> None:
    expression = ESC_LITERAL if value == "esc_in_literal" else "x >= 5000"
    replacement = (
        "(x != '\x1b]0;evil\x07')" if value == "esc_in_literal" else "(x > 5000)"
    )
    edit = Edit(
        "id1", "src/m.py", 2, 5, 2, 15, 0, 10, expression, replacement,
        "comparison-operator",
    )
    operands = {
        "plain": (1.5, 2.0, "tests/t.py::test_x"),
        "esc_in_literal": (1.5, 2.0, "tests/t.py::test_x"),
        "nan_operand": (float("nan"), 2.0, "tests/t.py::test_x"),
        "inf_operand": (float("inf"), float("-inf"), "tests/t.py::test_x"),
    }[value]
    report = Report(
        results=[Result(
                edit, "source-survivor", "source-replay", observed_operands=operands
            )],
        sites=1,
        tests=1,
    )
    text = render(report, fmt, tmp)
    assert "\x1b" not in text and "\x07" not in text
    if fmt in ("json", "sarif"):
        assert text == json.dumps(_strict_loads(text), indent=2, ensure_ascii=True)
    else:
        first = text.splitlines()[0]
        assert first == json.dumps(_strict_loads(first))
    if fmt == "jsonl":
        rows = [_strict_loads(line) for line in text.splitlines()]
        record = rows[0]
    elif fmt == "json":
        record = _strict_loads(text)["results"][0]
    else:
        sarif_result = _strict_loads(text)["runs"][0]["results"][0]
        message = sarif_result["message"]["text"]
        assert not any(ord(char) < 0x20 or ord(char) == 0x7F for char in message)
        if value == "esc_in_literal":
            assert "evil" not in message
            assert "red" in message
        else:
            assert "x >= 5000 → (x > 5000)" in message
        return
    if value == "nan_operand":
        assert record["operands"] == [["float", "nan"], ["float", 2.0]]
    elif value == "inf_operand":
        assert record["operands"] == [["float", "inf"], ["float", "-inf"]]
    else:
        assert record["operands"] == [["float", 1.5], ["float", 2.0]]


@pytest.mark.parametrize("fmt", ["json", "jsonl", "sarif"])
@pytest.mark.parametrize(
    "value", ["plain", "esc_in_literal", "nan_operand", "inf_operand"]
)
def test_reports_are_strict_json_without_escapes(tmp_path, value, fmt):
    check_report(value, fmt, tmp_path)


# --- R-7: absolute paths in pytest arguments ---


def check_pytest_arg(case: str, tmp: Path) -> None:
    root = tmp / "real"
    snap = tmp / "snap"
    outside = tmp / "elsewhere"
    for directory in (root / "tests", snap, outside):
        directory.mkdir(parents=True, exist_ok=True)
    (root / "tests" / "test_a.py").write_text("", encoding="utf-8")
    (outside / "test_b.py").write_text("", encoding="utf-8")
    real = root.resolve()

    def remap(*args: str) -> list[str]:
        return _remap_test_args(args, root, snap)

    if case == "relative":
        assert remap("tests/test_a.py", "-x") == ["tests/test_a.py", "-x"]
    elif case == "eq_inside_root":
        assert remap(f"--junitxml={real}/out.xml", f"--ignore={real}/tests") == [
            f"--junitxml={snap}/out.xml",
            f"--ignore={snap}/tests",
        ]
    elif case == "eq_outside_root":
        assert remap("--junitxml=/dev/null", f"--rootdir={outside}") == [
            "--junitxml=/dev/null",
            f"--rootdir={outside}",
        ]
    elif case == "value_outside_root":
        assert remap("--junitxml", "/dev/null", "-c", "/etc/hosts") == [
            "--junitxml",
            "/dev/null",
            "-c",
            "/etc/hosts",
        ]
        assert remap("--junitxml", f"{real}/out.xml") == [
            "--junitxml",
            f"{snap}/out.xml",
        ]
    elif case == "selector_inside_root":
        assert remap(f"{real}/tests/test_a.py::test_x") == [
            f"{snap}/tests/test_a.py::test_x"
        ]
    else:
        assert case == "selector_outside_root"
        with pytest.raises(ValueError, match="outside project"):
            remap(f"{outside}/test_b.py")
        with pytest.raises(ValueError, match="outside project"):
            remap("-x", f"{outside}/test_b.py")


@pytest.mark.parametrize(
    "case",
    [
        "relative",
        "eq_inside_root",
        "eq_outside_root",
        "value_outside_root",
        "selector_inside_root",
        "selector_outside_root",
    ],
)
def test_remap_handles_absolute_option_values(tmp_path, case):
    check_pytest_arg(case, tmp_path)


@pytest.mark.parametrize(
    "option",
    [
        "-c", "-k", "-m", "-o", "-p", "-r", "-W", "--basetemp", "--confcutdir",
        "--deselect", "--ignore", "--ignore-glob", "--junit-xml", "--junitxml",
        "--log-file", "--override-ini", "--pythonwarnings", "--rootdir",
    ],
)
def test_remap_treats_next_argument_as_option_value(tmp_path, option):
    root = tmp_path / "real"
    outside = tmp_path / "elsewhere"
    root.mkdir()
    outside.mkdir()
    (outside / "f").write_text("", encoding="utf-8")
    snap = tmp_path / "snap"
    real = root.resolve()
    assert _remap_test_args((option, f"{real}/x"), root, snap) == [
        option,
        f"{snap}/x",
    ]
    assert _remap_test_args((option, f"{outside}/f"), root, snap) == [
        option,
        f"{outside}/f",
    ]
    # Only one argument is consumed as the value.
    with pytest.raises(ValueError, match="outside project"):
        _remap_test_args((option, "value", f"{outside}/f"), root, snap)


def test_remap_keeps_relative_option_values(tmp_path, monkeypatch):
    root = tmp_path / "real"
    root.mkdir()
    monkeypatch.chdir(root)
    args = ("--junitxml=out.xml", "--junitxml", "out.xml", "-c=x.ini")
    assert _remap_test_args(args, root, tmp_path / "snap") == list(args)
    real = root.resolve()
    assert _remap_test_args((f"-c={real}/x.ini",), root, tmp_path / "snap") == [
        f"-c={tmp_path / 'snap'}/x.ini"
    ]


@pytest.mark.parametrize("form", ["separate", "equals"])
def test_remap_keeps_node_ids_in_option_values(tmp_path, form):
    root = tmp_path / "real"
    (root / "tests").mkdir(parents=True)
    snap = tmp_path / "snap"
    real = root.resolve()
    node = "tests/test_a.py::test_x[a/../b]"
    args = (
        ("--deselect", f"{real}/{node}")
        if form == "separate"
        else (f"--deselect={real}/{node}",)
    )
    expected = (
        ["--deselect", f"{snap}/{node}"]
        if form == "separate"
        else [f"--deselect={snap}/{node}"]
    )
    assert _remap_test_args(args, root, snap) == expected


def test_remap_keeps_relative_selectors_relative(tmp_path, monkeypatch):
    root = tmp_path / "real"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_a.py").write_text("", encoding="utf-8")
    monkeypatch.chdir(root)
    args = ("tests/test_a.py", "tests/test_a.py::test_x", "-x")
    assert _remap_test_args(args, root, tmp_path / "snap") == list(args)


def test_remap_leaves_non_path_option_values_alone(tmp_path):
    root = tmp_path / "real"
    root.mkdir()
    args = ("-k", "a=/b", "--opt=value", "-o", "cache_dir=/x", "--tb=short")
    assert _remap_test_args(args, root, tmp_path / "snap") == list(args)


# --- R-8: special entries are skipped instead of aborting the snapshot ---


def check_tree_entry(case: str, tmp: Path) -> None:
    root = tmp / "tree"
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "src" / "m.py").write_text("x = 1\n", encoding="utf-8")
    special = root / "src" / "special"
    if case == "self_symlink":
        special.symlink_to("special")
    elif case == "fifo":
        os.mkfifo(special)
    elif case == "unreadable_file":
        if os.geteuid() == 0:
            return
        special.write_text("secret\n", encoding="utf-8")
        special.chmod(0)
    storage = tmp / "storage"
    storage.mkdir(parents=True, exist_ok=True)
    workspace = Workspace(root, storage)
    try:
        workspace.prepare()
    finally:
        if case == "unreadable_file":
            special.chmod(0o600)
    assert (workspace.seed / "src" / "m.py").read_text(encoding="utf-8") == "x = 1\n"
    if case == "regular":
        assert workspace.auto_excluded == []
    else:
        assert not os.path.lexists(workspace.seed / "src" / "special")
        assert workspace.auto_excluded == ["src/special"]


@pytest.mark.parametrize(
    "case", ["regular", "self_symlink", "fifo", "unreadable_file"]
)
def test_snapshot_skips_special_entries(tmp_path, case):
    check_tree_entry(case, tmp_path)


def test_snapshot_keeps_internal_symlinks_and_drops_external_ones(tmp_path):
    root = tmp_path / "t"
    root.mkdir()
    (root / "m.py").write_text("x = 1\n", encoding="utf-8")
    (root / "alias.py").symlink_to("m.py")
    (tmp_path / "outside.txt").write_text("o\n", encoding="utf-8")
    (root / "external").symlink_to(tmp_path / "outside.txt")
    storage = tmp_path / "storage"
    storage.mkdir()
    workspace = Workspace(root.resolve(), storage)
    workspace.prepare()
    assert (workspace.seed / "alias.py").is_symlink()
    assert (workspace.seed / "alias.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not os.path.lexists(workspace.seed / "external")
    assert workspace.auto_excluded == []


def test_snapshot_skips_loops_through_outside_and_keeps_inside_dangling_links(
    tmp_path,
):
    base = tmp_path.resolve()
    root = base / "t"
    outside = base / "outside"
    (root / "src").mkdir(parents=True)
    outside.mkdir()
    (root / "src" / "m.py").write_text("x = 1\n", encoding="utf-8")
    (root / "src" / "a").symlink_to(outside / "b")
    (outside / "b").symlink_to(root / "src" / "a")
    (root / "src" / "dangling").symlink_to("missing.py")
    (root / "src" / "dangling_out").symlink_to(outside / "missing.py")
    storage = base / "storage"
    storage.mkdir()
    workspace = Workspace(root, storage)
    workspace.prepare()
    assert workspace.auto_excluded == ["src/a"]
    assert not os.path.lexists(workspace.seed / "src" / "a")
    assert not os.path.lexists(workspace.seed / "src" / "dangling_out")
    assert os.readlink(workspace.seed / "src" / "dangling") == "missing.py"


def test_snapshot_skips_unix_socket_and_unreadable_directory(tmp_path):
    import socket

    root = tmp_path / "t"
    (root / "locked").mkdir(parents=True)
    (root / "m.py").write_text("x = 1\n", encoding="utf-8")
    server = socket.socket(socket.AF_UNIX)
    previous = os.getcwd()
    os.chdir(root)
    try:
        server.bind("s.sock")
    finally:
        os.chdir(previous)
    storage = tmp_path / "storage"
    storage.mkdir()
    workspace = Workspace(root, storage)
    unreadable = os.geteuid() != 0
    if unreadable:
        (root / "locked").chmod(0)
    try:
        workspace.prepare()
    finally:
        server.close()
        (root / "locked").chmod(0o700)
    expected = ["locked", "s.sock"] if unreadable else ["s.sock"]
    assert workspace.auto_excluded == expected
    assert (workspace.seed / "m.py").is_file()


# --- PICT matrix: every generated row runs all eight factors ---


@pytest.mark.parametrize("row", _load_pict_rows())
def test_pict_matrix_full_review(tmp_path, monkeypatch, row):
    check_ignore_dedupe(row["IgnoreDedupe"], tmp_path / "ignore")
    check_since_change(row["SinceChange"], tmp_path / "since")
    check_checkpoint_file(row["CheckpointFile"], tmp_path / "checkpoint")
    check_env_change(row["EnvChange"], tmp_path, monkeypatch)
    check_report(row["ReportValue"], row["ReportFormat"], tmp_path)
    check_pytest_arg(row["PytestArg"], tmp_path / "args")
    check_tree_entry(row["TreeEntry"], tmp_path / "entries")


# --- R-9: CLI contract ---

PROJECT = {
    "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
    "src/calc.py": "def ok(x: int) -> bool:\n    return x >= 10\n",
    "tests/test_calc.py": (
        "from calc import ok\n\n"
        "def test_ok():\n"
        "    assert ok(10)\n"
        "    assert not ok(9)\n"
    ),
}


def _write_project(root: Path) -> None:
    for rel, content in PROJECT.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


@pytest.mark.parametrize("extra", [[], ["--list"]])
def test_unmatched_id_exits_one(tmp_path, capsys, extra):
    _write_project(tmp_path)
    code = cli.main(
        ["analyze", "--root", str(tmp_path), "--id", "deadbeef", "--format", "json"]
        + extra
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "no mutation candidates matched --id" in captured.err
    assert json.loads(captured.out)["results"] == []


def test_matched_id_keeps_normal_exit_code(tmp_path, capsys):
    _write_project(tmp_path)
    assert cli.main(
        ["analyze", "--root", str(tmp_path), "--list", "--format", "json"]
    ) == 0
    listed = json.loads(capsys.readouterr().out)["results"]
    code = cli.main(
        [
            "analyze", "--root", str(tmp_path), "--list", "--format", "json",
            "--id", listed[0]["id"],
        ]
    )
    assert code == 0
    assert len(json.loads(capsys.readouterr().out)["results"]) == 1


def test_sample_prior_killed_requires_skip_killed_from(tmp_path, capsys):
    _write_project(tmp_path)
    code = cli.main(
        ["analyze", "--root", str(tmp_path), "--sample-prior-killed", "2"]
    )
    assert code == 1
    assert "--sample-prior-killed requires --skip-killed-from" in capsys.readouterr().err
    assert cli.main(
        ["analyze", "--root", str(tmp_path), "--sample-prior-killed", "1"]
    ) == 1
    assert "requires --skip-killed-from" in capsys.readouterr().err
    assert cli.main(
        ["analyze", "--root", str(tmp_path), "--list", "--sample-prior-killed", "0"]
    ) == 0
    capsys.readouterr()
    # With --skip-killed-from the option is valid.
    prior = tmp_path / "prior.json"
    prior.write_text(
        json.dumps({"schema": 1, "exit_code": 0, "counts": {}, "results": []}),
        encoding="utf-8",
    )
    assert cli.main(
        [
            "analyze", "--root", str(tmp_path), "--list",
            "--skip-killed-from", str(prior), "--sample-prior-killed", "2",
        ]
    ) == 0
    capsys.readouterr()
    # A value from [tool.tmt] applies only to runs that pass --skip-killed-from.
    (tmp_path / "pyproject.toml").write_text(
        PROJECT["pyproject.toml"] + "\n[tool.tmt]\nsample_prior_killed = 2\n",
        encoding="utf-8",
    )
    assert cli.main(["analyze", "--root", str(tmp_path), "--list"]) == 0


# --- R-10: worker instrumentation robustness ---


def test_taps_lock_is_reentrant():
    taps = Taps()
    finished = []

    def reenter():
        with taps.lock:
            taps.constant_rhs("site", 1, 1)
        finished.append(True)

    thread = threading.Thread(target=reenter, daemon=True)
    thread.start()
    thread.join(5)
    assert finished == [True]
    assert taps.observations["site"].hits == 1


def test_benign_popen_check_survives_symlink_loop(tmp_path):
    loop = tmp_path / "loop"
    loop.symlink_to("loop")
    assert _is_benign_non_python_popen((str(loop), [str(loop)], None, None), tmp_path) is False
    assert _is_benign_non_python_popen((None, ["bad\0name/x"], None, None), tmp_path) is False


def test_benign_popen_check_resolves_bare_and_path_commands(tmp_path, monkeypatch):
    root = tmp_path / "project"
    outside = tmp_path / "tools"
    root.mkdir()
    outside.mkdir()
    monkeypatch.chdir(root)
    # A bare command is looked up on PATH, not relative to the working directory.
    assert _is_benign_non_python_popen((None, ["git", "status"], None, None), root)
    assert not _is_benign_non_python_popen((None, ["git", "push"], None, None), root)
    # A path is taken as given, even when it is not executable.
    plain = outside / "git"
    plain.write_text("", encoding="utf-8")
    assert _is_benign_non_python_popen((str(plain), ["git", "status"], None, None), root)
    inside = root / "git"
    inside.write_text("", encoding="utf-8")
    assert not _is_benign_non_python_popen(
        (str(inside), ["git", "status"], None, None), root
    )


def test_benign_popen_check_rejects_commands_missing_from_path(tmp_path):
    assert not _is_benign_non_python_popen(
        (None, ["tmt-definitely-not-a-command"], None, None), tmp_path
    )


def test_fstrings_are_not_mutation_sites(tmp_path):
    edits = _edits(
        tmp_path, "def f(x):\n    y = f'{x >= 10} and {x + 1}'\n    return x > 3\n"
    )
    assert edits
    assert all(edit.line == 3 for edit in edits)


def test_popen_of_symlink_loop_behaves_like_plain_pytest(tmp_path):
    _write_project(tmp_path)
    (tmp_path / "tests" / "test_spawn.py").write_text(
        "import subprocess\n"
        "import pytest\n\n"
        "def test_loop(tmp_path):\n"
        "    loop = tmp_path / 'loop'\n"
        "    loop.symlink_to('loop')\n"
        "    with pytest.raises(OSError):\n"
        "        subprocess.Popen([str(loop)])\n",
        encoding="utf-8",
    )
    code = cli.main(
        ["analyze", "--root", str(tmp_path), "--format", "json", "--quiet"]
    )
    assert code in (0, 2)


@pytest.mark.skipif(sys.version_info < (3, 14), reason="t-strings need Python 3.14")
def test_template_strings_are_not_mutation_sites(tmp_path):
    edits = _edits(
        tmp_path, "def f(x):\n    y = t'{x >= 10} and {x + 1}'\n    return x > 3\n"
    )
    assert edits
    assert all(edit.line == 3 for edit in edits)


# --- R-11 / R-12: release hygiene ---


@pytest.mark.parametrize("installed", [None, "99.1.2"])
def test_version_matches_cli_and_reports(monkeypatch, capsys, installed):
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    expected = installed or project["project"]["version"]

    def distribution(name):
        assert name == project["project"]["name"]
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return SimpleNamespace(version=installed)

    monkeypatch.setattr(importlib.metadata, "distribution", distribution)
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == expected
    for fmt in ("json", "jsonl"):
        payload = json.loads(render(Report(), fmt, REPO))
        assert payload["capabilities"]["tool_version"] == expected


def test_readme_does_not_hard_code_the_pict_model_count():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert not re.search(r"\d+ (PICT )?models? under verification/pict", readme)
    assert "verification/pict/*.seed.tsv" in readme


def test_uv_lock_is_ignored():
    ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "uv.lock" in ignored


def test_publish_workflow_checks_tag_and_isolates_oidc():
    text = (REPO / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    build, publish = text.split("\n  publish:\n")
    assert "\n  build:\n" in build
    assert "id-token: write" not in build
    assert "id-token: write" in publish
    assert "python -m build" in build
    assert "python -m build" not in publish
    assert "pip install" not in publish
    assert "twine check" in build
    assert "GITHUB_REF_NAME" in build and "refs/tags/v" in build
    assert "needs: [verify, build]" in publish


def test_ci_tests_the_oldest_supported_pytest_and_pins_ruff():
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    pytest_spec = next(
        dep for dep in project["project"]["dependencies"] if dep.startswith("pytest")
    )
    floor = re.search(r">=(\d+)", pytest_spec)[1]
    assert f'"pytest=={floor}.0.0"' in ci
    assert re.search(r"pip install --disable-pip-version-check ruff==\d+\.\d+\.\d+", ci)


def test_trial_cleanup_failure_keeps_the_computed_result(tmp_path, monkeypatch):
    """A sandbox that cannot be fully removed must not turn a finished trial into an error."""
    import errno
    import shutil

    root = tmp_path / "t"
    root.mkdir()
    (root / "m.py").write_text("x = 1\n", encoding="utf-8")
    storage = tmp_path / "storage"
    storage.mkdir()
    workspace = Workspace(root, storage)
    workspace.prepare()
    real_rmtree = shutil.rmtree

    def busy_rmtree(path, ignore_errors=False, onerror=None, *, onexc=None, **kwargs):
        # Simulate a grandchild that keeps writing while the sandbox is removed.
        real_rmtree(path, ignore_errors=True)
        if ignore_errors:
            return
        try:
            raise OSError(errno.ENOTEMPTY, "Directory not empty", str(path))
        except OSError as error:
            # CPython's handlers re-raise with a bare ``raise``.
            if onexc is not None:
                onexc(os.rmdir, path, error)
            elif onerror is not None:
                onerror(os.rmdir, path, sys.exc_info())
            else:
                raise

    monkeypatch.setattr(shutil, "rmtree", busy_rmtree)
    finished = False
    with workspace.trial() as (_sandbox, project):
        assert (project / "m.py").is_file()
        finished = True
    assert finished


# --- Repeated SIGTERM while the process shuts down ---


def _interrupt_by_sigterm(_arguments):
    cli._terminate(signal.SIGTERM, None)


@pytest.mark.parametrize("entry", ["main", "console_main"])
def test_sigterm_disposition_after_interrupt(monkeypatch, entry):
    """The process entry keeps ignoring SIGTERM after an interrupt; library calls restore it."""
    previous = signal.getsignal(signal.SIGTERM)
    marker = signal.SIG_DFL if previous is not signal.SIG_DFL else signal.default_int_handler
    signal.signal(signal.SIGTERM, marker)
    monkeypatch.setattr(cli, "run_analyze", _interrupt_by_sigterm)
    monkeypatch.setattr(sys, "argv", ["tmtpy", "analyze"])
    try:
        if entry == "main":
            assert cli.main(["analyze"]) == 130
            assert signal.getsignal(signal.SIGTERM) is marker
        else:
            assert cli.console_main() == 130
            assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_console_main_restores_handler_when_not_interrupted(monkeypatch):
    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(cli, "run_analyze", lambda _arguments: 0)
    monkeypatch.setattr(sys, "argv", ["tmtpy", "analyze"])
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        assert cli.console_main() == 0
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        # A later library call starts clean even after an earlier interrupt.
        monkeypatch.setattr(cli, "run_analyze", _interrupt_by_sigterm)
        assert cli.console_main() == 130
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        monkeypatch.setattr(cli, "run_analyze", lambda _arguments: 0)
        assert cli.main(["analyze"]) == 0
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_installed_scripts_and_module_use_console_main():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = project["project"]["scripts"]
    assert set(scripts.values()) == {"targeted_mutation_python.cli:console_main"}
    module = (REPO / "src" / "targeted_mutation_python" / "__main__.py").read_text(
        encoding="utf-8"
    )
    assert "console_main()" in module
