"""Regression and PICT matrix tests for v0.6.0 (cross-language TS v0.11.0 dogfooding)."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from targeted_mutation_python.campaign import Campaign, Options, Report, Result
from targeted_mutation_python.cli import main
from targeted_mutation_python.discovery import (
    collect_ignore_warnings,
    discover,
    load_source,
    proposals,
)
from targeted_mutation_python.model import Edit
from targeted_mutation_python.report import counts, render
from targeted_mutation_python.scope import select

PICT_TSV = Path(__file__).resolve().parents[1] / "verification" / "pict" / "v060-dogfood.tsv"


def _load_pict_rows() -> list[dict[str, str]]:
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _make_project(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    return tmp_path


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


# ---------------------------------------------------------------------------
# DF60-1: Natural aliases in tmt:ignore
# ---------------------------------------------------------------------------


def test_tmt_ignore_natural_aliases_match_only_targeted_mutations(tmp_path: Path):
    code = """\
import math

def compute(a, b, flag, x):
    v1 = a + b  # tmt:ignore[arithmetic-operator:-] keep sub
    v1 += 1  # tmt:ignore[augassign-operator:-=] keep augsub
    v2 = flag and bool(a)  # tmt:ignore[boolean-operator:or] keep or
    v3 = -x  # tmt:ignore[unary-operator:+] keep uadd
    v4 = math.ceil(x)  # tmt:ignore[call-substitution:math.floor] keep floor
    v5 = math.floor(x)  # tmt:ignore[call-substitution:ceil] keep short name
    v6 = a is None  # tmt:ignore[comparison-operator:is not None] keep is not none
    v7 = b == None  # tmt:ignore[comparison-operator:!= None] keep neq none
    return v1, v2, v3, v4, v5, v6, v7
"""
    path = tmp_path / "app.py"
    path.write_text(code, encoding="utf-8")
    source = load_source(path, tmp_path)
    sites = discover(source, "full")
    all_edits = [e for s in sites for e in proposals(s)]

    ignored_by_rule = {(e.rule, e.ignore_form) for e in all_edits if e.ignore}
    assert ("arithmetic-operator", "-") in ignored_by_rule
    assert ("augassign-operator", "-=") in ignored_by_rule
    assert ("boolean-operator", "or") in ignored_by_rule
    assert ("unary-operator", "+") in ignored_by_rule
    assert ("call-substitution", "math.floor") in ignored_by_rule
    assert ("call-substitution", "math.ceil") in ignored_by_rule
    assert ("comparison-operator", "is not") in ignored_by_rule
    assert ("comparison-operator", "!=") in ignored_by_rule

    # Ensure no false unused warnings when natural aliases matched.
    warnings = collect_ignore_warnings(source, sites, all_edits)
    assert warnings == []


def test_tmt_ignore_none_alias_respects_operator_boundaries(tmp_path: Path):
    code = """\
def check(x):
    return x == None  # tmt:ignore[comparison-operator:== None] should not match != None
"""
    path = tmp_path / "app.py"
    path.write_text(code, encoding="utf-8")
    source = load_source(path, tmp_path)
    sites = discover(source, "full")
    all_edits = [e for s in sites for e in proposals(s)]

    cmp_edits = [e for e in all_edits if e.rule == "comparison-operator"]
    assert len(cmp_edits) == 1
    assert cmp_edits[0].new_op == "!="
    assert cmp_edits[0].ignore is None

    warnings = collect_ignore_warnings(source, sites, all_edits)
    assert len(warnings) == 1
    assert "matched no mutations" in warnings[0]
    assert "available on line 2:" in warnings[0]
    assert "comparison-operator@" in warnings[0]


# ---------------------------------------------------------------------------
# DF60-2: Unused warning available selectors & redundant warning for excluded rules
# ---------------------------------------------------------------------------


def test_unused_ignore_lists_available_selectors_and_redundant_excluded_warning(tmp_path: Path):
    root = _make_project(
        tmp_path,
        {
            "app.py": (
                "def f(x):\n"
                "    msg = 'hello'  # tmt:ignore[string-literal] excluded by cli\n"
                "    return x >= 10  # tmt:ignore[comparison-operator:==] wrong form\n"
            ),
            "test_app.py": "from app import f\ndef test_f():\n    assert f(10) is True\n",
        },
    )
    sel = select(root, ["app.py"], [], None, ())
    report = Campaign(
        root,
        sel,
        Options(profile="full", excluded_rules=("string-literal",)),
    ).list()

    assert any(
        "Redundant tmt:ignore[string-literal] already excluded (safe to remove)" in w
        for w in report.ignore_warnings
    )
    assert any(
        "tmt:ignore[comparison-operator:==] matched no mutations; available on line 3:" in w
        for w in report.ignore_warnings
    )
    # Excluded rule should NOT appear in available selectors on line 2.
    assert not any("available on line 2:" in w for w in report.ignore_warnings)


# ---------------------------------------------------------------------------
# DF60-3: likely_equivalent annotations & non-equivalent guard
# ---------------------------------------------------------------------------


def test_likely_equivalent_zero_diff_clamp_and_half_step(tmp_path: Path):
    code = """\
import math

def zero_diff_if(days, grace):
    if days <= grace:
        return 0
    return days - grace

def zero_diff_assign(days, grace):
    if days <= grace:
        return 0
    billable = days - grace
    return billable

def non_equiv_plus_one(days, grace):
    if days <= grace:
        return 0
    billable = days - grace
    return billable + 1

def zero_clamp_ifexp(x):
    return 0 if x <= 0 else x

def half_round(fee):
    return math.floor(fee * 0.5)
"""
    path = tmp_path / "pricing.py"
    path.write_text(code, encoding="utf-8")
    source = load_source(path, tmp_path)
    sites = discover(source, "full")
    all_edits = [e for s in sites for e in proposals(s)]

    def eq_for_line(line: int, rule: str):
        return [
            e
            for e in all_edits
            if e.line == line and e.rule == rule and e.likely_equivalent is not None
        ]

    # zero_diff_if: line 4 `days <= grace` -> `days < grace`
    eq4 = eq_for_line(4, "comparison-operator")
    assert len(eq4) == 1
    assert eq4[0].new_op == "<"
    assert "zero-difference boundary" in eq4[0].likely_equivalent["reason"]
    assert f"@{eq4[0].column}:" in eq4[0].likely_equivalent["ignore_hint"]

    # zero_diff_assign: line 9
    eq9 = eq_for_line(9, "comparison-operator")
    assert len(eq9) == 1
    assert "zero-difference boundary" in eq9[0].likely_equivalent["reason"]

    # non_equiv_plus_one: line 15 MUST NOT be flagged as likely_equivalent
    assert eq_for_line(15, "comparison-operator") == []

    # zero_clamp_ifexp: line 21
    eq21 = eq_for_line(21, "comparison-operator")
    assert len(eq21) == 1
    assert "zero-clamp boundary" in eq21[0].likely_equivalent["reason"]

    # half_round: line 24
    eq24 = eq_for_line(24, "call-substitution")
    assert len(eq24) == 1
    assert eq24[0].likely_equivalent.get("counterexample")
    assert "math.ceil" in eq24[0].likely_equivalent["ignore_hint"]


def test_review_fixes_none_chain_unary_alias_half_step_and_safety(tmp_path: Path, capsys):
    # 1. Chained None comparison must not suppress unrelated comparison op; remove-not must not warn unused.
    code = """\
def f(a, c, x):
    v1 = a == None == c  # tmt:ignore[comparison-operator:== None]
    v2 = not x  # tmt:ignore[unary-operator:remove-not]
    return v1, v2
"""
    p = tmp_path / "chain.py"
    p.write_text(code, encoding="utf-8")
    src = load_source(p, tmp_path)
    sites = discover(src, "full")
    edits = [e for s in sites for e in proposals(s)]
    # `a == None != c` must NOT be suppressed by `== None`
    second_op_edits = [
        e for e in edits if e.rule == "comparison-operator" and "a == None != c" in e.replacement
    ]
    assert second_op_edits and second_op_edits[0].ignore is None
    # `not x` -> `(x)` MUST be suppressed and produce no unused warning
    not_edits = [e for e in edits if e.rule == "unary-operator" and e.replacement == "(x)"]
    assert not_edits and not_edits[0].ignore is not None
    warnings = collect_ignore_warnings(src, sites, edits)
    assert not any("remove-not" in w for w in warnings)

    # 2. Constant half-step (3 * 0.5), compound const ((1 + 2) * 0.5), shadowed math, and custom floor must NOT get likely_equivalent.
    code2 = """\
import math

def floor(v):
    return int(v)

def g(x):
    a = math.floor(3 * 0.5)
    b = math.floor((1 + 2) * 0.5)
    c = floor(x * 0.5)
    return a + b + c

def shadowed(math, x):
    return math.floor(x * 0.5)
"""
    p2 = tmp_path / "nomath.py"
    p2.write_text(code2, encoding="utf-8")
    src2 = load_source(p2, tmp_path)
    edits2 = [e for s in discover(src2, "full") for e in proposals(s)]
    assert all(e.likely_equivalent is None for e in edits2)

    # 2b. Chained compare and threshold hints uniquely identify a single mutation.
    code_chain = "def h(a, b, c):\n    return a < b < c\n"
    pc = tmp_path / "chain_uniq.py"
    pc.write_text(code_chain, encoding="utf-8")
    sc = load_source(pc, tmp_path)
    ec = [e for s in discover(sc, "full") for e in proposals(s) if e.rule == "comparison-operator"]
    forms = [e.ignore_form for e in ec]
    assert len(forms) == len(set(forms)), f"duplicate ignore_form in chained compare: {forms}"

    # 3. Markdown code spans handle backticks safely.
    e_bt = Edit("1234567890ab", "a.py", 1, 1, 1, 10, 0, 9, "s == '`x`'", "(s != '`x`')", "comparison-operator")
    md = render(Report(results=[Result(e_bt, "input-gap", "exact")], sites=1, tests=1), "markdown", tmp_path)
    assert "``s == '`x`'``" in md

    # 4. explain rejects malformed nested witness cleanly (no traceback).
    bad_rep = tmp_path / "bad.json"
    bad_rep.write_text(
        json.dumps({"schema": 1, "results": [{"id": "bad1", "status": "input-gap", "witness": "not-a-dict"}]}),
        encoding="utf-8",
    )
    assert main(["explain", "bad1", "--from", str(bad_rep)]) == 1
    assert "witness must be an object" in capsys.readouterr().err

    # 5. --emit-todos colliding with --write-baseline lock file is rejected upfront.
    baseline_path = tmp_path / "base.json"
    lock_path = tmp_path / ".base.json.lock"
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--write-baseline",
                str(baseline_path),
                "--emit-todos",
                str(lock_path),
            ]
        )
        == 1
    )
    assert "must be distinct" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# DF60-4 & DF60-5: Markdown format, unloaded aggregation, skipped_killed, added_only, CLI typo
# ---------------------------------------------------------------------------


def test_markdown_and_text_reports_counts_match_and_cover_all_states(tmp_path: Path):
    e1 = Edit("aaaa1111bbbb2222", "a.py", 2, 5, 2, 11, 10, 16, "x <= 0", "(x < 0)", "comparison-operator", ignore_form="<", likely_equivalent={"reason": "zero-clamp boundary", "ignore_hint": "# tmt:ignore[comparison-operator@5:<] equivalent boundary"})
    e2 = Edit("cccc3333dddd4444", "a.py", 5, 5, 5, 11, 20, 26, "x > 1", "(x >= 1)", "comparison-operator", ignore_form=">=")
    e3 = Edit("eeee5555ffff6666", "unloaded.py", 1, 1, 1, 5, 0, 4, "a < b", "(a <= b)", "comparison-operator")
    e4 = Edit("1111777722228888", "unloaded.py", 2, 1, 2, 5, 6, 10, "c > d", "(c >= d)", "comparison-operator")
    e5 = Edit("9999aaaa0000bbbb", "added.py", 1, 1, 1, 8, 0, 7, "x = 1\n", "", "git-revert", added_only=True)

    report = Report(
        results=[
            Result(e1, "input-gap", "exact"),
            Result(e2, "killed", "physical"),
            Result(e3, "unreached", "probe"),
            Result(e4, "unreached", "probe"),
            Result(e5, "untested-change", "physical"),
        ],
        sites=5,
        tests=3,
        skipped_killed=2,
        interrupted=True,
        empty_reason="partial scope note",
    )

    text_default = render(report, "text", tmp_path, show_unreached=False)
    text_unreached = render(report, "text", tmp_path, show_unreached=True)
    md = render(report, "markdown", tmp_path, show_unreached=False)
    c = counts(report)

    assert c["killed"] == 1
    assert c["survived"] == 2
    assert c["unreached"] == 2
    assert c["skipped_killed"] == 2

    # Text checks: default aggregates all-unreached file; --show-unreached shows individual edits
    assert "All mutations unreached: unloaded.py (2 unreached edits; consider --exclude)" in text_default
    assert "UNREACHED unloaded.py" not in text_default
    assert "UNREACHED unloaded.py:1:1" in text_unreached
    assert "UNREACHED unloaded.py:2:1" in text_unreached
    assert "likely-equivalent: zero-clamp boundary" in text_default
    assert "suppress: # tmt:ignore[comparison-operator@5:<] equivalent boundary" in text_default
    assert "<removed (added-only hunk)>" in text_default
    assert "2 skipped (prior report)" in text_default

    # Markdown checks
    assert "# Targeted Mutation Report" in md
    assert "Analysis was interrupted; results are incomplete." in md
    assert "Skipped: partial scope note" in md
    assert "| Killed | 1 |" in md
    assert "| Survived (reported) | 2 |" in md
    assert "| Skipped (prior report) | 2 |" in md
    assert "## Files" in md
    assert "## All mutations unreached" in md
    assert "## Findings (2)" in md
    assert "(removed: added-only hunk)" in md
    assert "likely-equivalent: zero-clamp boundary" in md

    # --list mode in markdown
    list_report = Report(results=[Result(e1, "listed", "static")], sites=1)
    list_md = render(list_report, "markdown", tmp_path)
    assert "## Listed Mutations (1)" in list_md
    assert "| File | Listed |" in list_md


def test_cli_flag_typo_did_you_mean(capsys):
    code = main(["analyze", "--formta", "json"])
    assert code == 1
    err = capsys.readouterr().err
    assert "Did you mean '--format'" in err


def test_pyproject_markdown_format_allowed(tmp_path: Path, capsys):
    root = _make_project(
        tmp_path,
        {
            "pyproject.toml": '[tool.tmt]\nformat = "markdown"\n',
            "app.py": "def f(x):\n    return x > 0\n",
        },
    )
    code = main(["analyze", "--root", str(root), "--list", "app.py"])
    assert code == 0
    out = capsys.readouterr().out
    assert "# Targeted Mutation Report" in out
    assert "## Listed Mutations" in out


# ---------------------------------------------------------------------------
# DF60-6: explain subcommand (JSON, JSONL, stdin pipe, errors)
# ---------------------------------------------------------------------------


def test_explain_from_json_jsonl_and_stdin_pipe(tmp_path: Path, capsys, monkeypatch):
    root = _make_project(
        tmp_path,
        {
            "app.py": (
                "def clamp(x):\n"
                "    if x <= 0:\n"
                "        return 0\n"
                "    return x\n"
            ),
            "test_app.py": (
                "from app import clamp\n"
                "def test_clamp():\n"
                "    assert clamp(-1) == 0\n"
                "    assert clamp(5) == 5\n"
            ),
        },
    )
    json_out = tmp_path / "report.json"
    jsonl_out = tmp_path / "report.jsonl"

    rc = main(["analyze", "--root", str(root), "--format", "json", "--output", str(json_out), "-q", "app.py"])
    assert rc == 2
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    gaps = [r for r in payload["results"] if r["status"] in {"input-gap", "assertion-gap", "survived"}]
    assert gaps
    target = gaps[0]
    target_id = target["id"]

    # 1. Exact ID from JSON file
    assert main(["explain", target_id, "--from", str(json_out)]) == 0
    out = capsys.readouterr().out
    assert target_id in out
    assert "suppress: # tmt:ignore[" in out
    assert "likely-equivalent:" in out

    # 2. Unique prefix from JSONL file
    jsonl_lines = [json.dumps({"schema": 1, "type": "result", **r}) for r in payload["results"]]
    jsonl_out.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    assert main(["explain", target_id[:8], "--from", str(jsonl_out)]) == 0
    out2 = capsys.readouterr().out
    assert target_id in out2

    # 3. Stdin pipe
    class _FakeStdin(io.StringIO):
        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(sys, "stdin", _FakeStdin(json_out.read_text(encoding="utf-8")))
    assert main(["explain", target_id[:10]]) == 0
    out3 = capsys.readouterr().out
    assert target_id in out3

    # 4. Not found
    assert main(["explain", "deadbeef0000", "--from", str(json_out)]) == 1
    assert "no mutation matched" in capsys.readouterr().err

    # 5. Ambiguous prefix (create two entries sharing prefix)
    ambig = tmp_path / "ambig.json"
    ambig.write_text(
        json.dumps(
            {
                "schema": 1,
                "results": [
                    {**target, "id": "abc11111"},
                    {**target, "id": "abc22222"},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert main(["explain", "abc", "--from", str(ambig)]) == 1
    assert "ambiguous mutation ID prefix" in capsys.readouterr().err

    # 6. TTY without --from
    class _FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(sys, "stdin", _FakeTty(""))
    assert main(["explain", target_id]) == 1
    assert "provide --from FILE" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# DF60-7: --emit-todos safety and generation
# ---------------------------------------------------------------------------


def test_emit_todos_creates_pytest_skeleton_and_refuses_overwrite(tmp_path: Path, capsys):
    root = _make_project(
        tmp_path,
        {
            "app.py": "def f(x):\n    return x >= 10\n",
            "test_app.py": "from app import f\ndef test_f():\n    assert f(20) is True\n    assert f(0) is False\n",
        },
    )
    todo_file = tmp_path / "tests_generated" / "test_tmt_todos.py"
    rc = main(["analyze", "--root", str(root), "--emit-todos", str(todo_file), "app.py"])
    assert rc == 2
    assert todo_file.is_file()
    content = todo_file.read_text(encoding="utf-8")
    assert "@pytest.mark.skip(reason=" in content
    assert "def test_todo_001_" in content

    # Generated file is valid pytest and skips cleanly
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(todo_file)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "skipped" in proc.stdout

    # Refuses to overwrite existing file
    rc2 = main(["analyze", "--root", str(root), "--emit-todos", str(todo_file), "app.py"])
    assert rc2 == 1
    assert "refuses to overwrite existing path" in capsys.readouterr().err

    # Refuses to overwrite symlink (even dangling)
    symlink_path = tmp_path / "dangling_link.py"
    symlink_path.symlink_to(tmp_path / "does_not_exist.py")
    rc3 = main(["analyze", "--root", str(root), "--emit-todos", str(symlink_path), "app.py"])
    assert rc3 == 1
    assert "refuses to overwrite existing path" in capsys.readouterr().err


def test_emit_todos_skips_file_creation_when_zero_gaps(tmp_path: Path, capsys):
    root = _make_project(
        tmp_path,
        {
            "app.py": "def f(x):\n    return x >= 10\n",
            "test_app.py": (
                "from app import f\n"
                "def test_f():\n"
                "    assert f(9) is False\n"
                "    assert f(10) is True\n"
                "    assert f(11) is True\n"
            ),
        },
    )
    todo_file = tmp_path / "test_empty_todos.py"
    rc = main(["analyze", "--root", str(root), "--emit-todos", str(todo_file), "app.py"])
    assert rc == 0
    assert not todo_file.exists()
    assert "no unreported gaps; skipped creating" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# DF60-8: _weakened parallel execution & changed-test narrowing + fallback
# ---------------------------------------------------------------------------


def test_weakened_parallel_and_narrowed_test_detection(tmp_path: Path):
    root = _make_project(
        tmp_path,
        {
            "app.py": (
                "def check_a(x):\n"
                "    return x >= 10\n"
                "def check_b(y):\n"
                "    return y >= 20\n"
            ),
            "test_a.py": (
                "from app import check_a\n"
                "def test_a():\n"
                "    assert check_a(9) is False\n"
                "    assert check_a(10) is True\n"
                "    assert check_a(11) is True\n"
            ),
            "test_b.py": (
                "from app import check_b\n"
                "def test_b():\n"
                "    assert check_b(19) is False\n"
                "    assert check_b(20) is True\n"
                "    assert check_b(21) is True\n"
            ),
        },
    )
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "init")

    # Weaken only test_a.py (remove boundary check at 10)
    (root / "test_a.py").write_text(
        "from app import check_a\n"
        "def test_a():\n"
        "    assert check_a(5) is False\n"
        "    assert check_a(15) is True\n",
        encoding="utf-8",
    )
    sel = select(root, ["app.py"], [], "HEAD", ())
    report = Campaign(
        root,
        sel,
        Options(since="HEAD", jobs=2, check_weakened=True, test_args=("-p", "no:cacheprovider")),
    ).run()
    weakened = [r for r in report.results if r.status == "weakened-test"]
    assert weakened
    assert all(r.edit.line == 2 for r in weakened)

    # Also verify -k=test_b excludes test_a so weakened test_a does not trigger weakened-test,
    # and --basetemp with jobs=2 serializes safely without temp dir collision.
    basetemp = tmp_path / "shared_basetemp"
    rep_k = Campaign(
        root,
        sel,
        Options(
            since="HEAD",
            jobs=2,
            check_weakened=True,
            test_args=("-k=test_b", f"--basetemp={basetemp}", "-p", "no:cacheprovider"),
        ),
    ).run()
    assert not any(r.status == "weakened-test" for r in rep_k.results)


# ---------------------------------------------------------------------------
# PICT matrix: verification/pict/v060-dogfood.tsv (all 25 rows)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "row",
    _load_pict_rows(),
    ids=lambda r: f"{r['Feature']}-{r['InputShape']}-{r['Outcome']}",
)
def test_v060_pict_matrix(row: dict[str, str], tmp_path: Path):
    feature = row["Feature"]
    shape = row["InputShape"]
    outcome = row["Outcome"]

    if feature == "ignore_alias":
        if outcome == "ok":
            code = "def f(a, b):\n    return a + b  # tmt:ignore[arithmetic-operator:-]\n"
            if shape == "multi_site":
                code = "def f(a, b):\n    return (a + b) * 2  # tmt:ignore[arithmetic-operator:-]\n"
            p = tmp_path / "m.py"
            p.write_text(code, encoding="utf-8")
            src = load_source(p, tmp_path)
            sites = discover(src, "full")
            edits = [e for s in sites for e in proposals(s)]
            assert any(e.ignore for e in edits)
            assert collect_ignore_warnings(src, sites, edits) == []
        else:
            code = "def f(x):\n    return x == None  # tmt:ignore[comparison-operator:== None]\n"
            if shape == "edge_empty":
                code = "# tmt:ignore[comparison-operator:<=]\nx = 1\n"
            p = tmp_path / "m.py"
            p.write_text(code, encoding="utf-8")
            src = load_source(p, tmp_path)
            sites = discover(src, "full")
            edits = [e for s in sites for e in proposals(s)]
            warnings = collect_ignore_warnings(src, sites, edits)
            assert warnings and "matched no mutations" in warnings[0]
    elif feature == "likely_equiv":
        if outcome == "warning_or_note":
            code = "def f(a, b):\n    return 0 if a <= b else a - b\n"
            p = tmp_path / "m.py"
            p.write_text(code, encoding="utf-8")
            src = load_source(p, tmp_path)
            edits = [e for s in discover(src, "full") for e in proposals(s)]
            assert any(e.likely_equivalent is not None for e in edits)
        else:
            code = "def f(a, b):\n    if a <= b:\n        return 0\n    d = a - b\n    return d + 1\n"
            p = tmp_path / "m.py"
            p.write_text(code, encoding="utf-8")
            src = load_source(p, tmp_path)
            edits = [e for s in discover(src, "full") for e in proposals(s)]
            assert all(e.likely_equivalent is None for e in edits)
    elif feature == "markdown_report":
        e1 = Edit("id1", "a.py", 1, 1, 1, 5, 0, 4, "x < 1", "(x <= 1)", "comparison-operator")
        if outcome == "warning_or_note":
            rep = Report(results=[], empty_reason="no candidates", interrupted=(shape == "edge_conflict"))
            md = render(rep, "markdown", tmp_path)
            assert "Skipped: no candidates" in md
        else:
            res = [Result(e1, "input-gap", "exact")]
            if shape == "multi_site":
                e2 = Edit("id2", "b.py", 2, 1, 2, 5, 0, 4, "y > 2", "(y >= 2)", "comparison-operator")
                res.append(Result(e2, "killed", "physical"))
            rep = Report(results=res, sites=len(res), tests=1)
            md = render(rep, "markdown", tmp_path)
            assert "## Summary" in md
            assert "## Findings (1)" in md
    elif feature == "explain_cmd":
        rep_file = tmp_path / "rep.json"
        if outcome == "ok":
            entries = [{"id": "abcd1234", "path": "a.py", "line": 1, "column": 1, "rule": "comparison-operator", "expression": "x < 1", "mutation": "(x <= 1)", "status": "input-gap", "evidence": "exact"}]
            if shape == "multi_site":
                entries.append({"id": "efgh5678", "path": "b.py", "line": 2, "column": 1, "rule": "comparison-operator", "expression": "y > 2", "mutation": "(y >= 2)", "status": "killed", "evidence": "physical"})
            rep_file.write_text(json.dumps({"schema": 1, "results": entries}), encoding="utf-8")
            assert main(["explain", "abcd", "--from", str(rep_file)]) == 0
        else:
            if shape == "edge_conflict":
                entries = [
                    {"id": "dup111", "path": "a.py", "line": 1, "column": 1, "rule": "r", "expression": "a", "mutation": "b", "status": "survived", "evidence": "physical"},
                    {"id": "dup222", "path": "a.py", "line": 2, "column": 1, "rule": "r", "expression": "a", "mutation": "b", "status": "survived", "evidence": "physical"},
                ]
                rep_file.write_text(json.dumps({"schema": 1, "results": entries}), encoding="utf-8")
                assert main(["explain", "dup", "--from", str(rep_file)]) == 1
            else:
                rep_file.write_text(json.dumps({"schema": 1, "results": []}), encoding="utf-8")
                assert main(["explain", "missing", "--from", str(rep_file)]) == 1
    elif feature == "emit_todos":
        todo_path = tmp_path / "test_out.py"
        if outcome == "ok":
            root = _make_project(
                tmp_path / "proj",
                {
                    "app.py": "def f(x):\n    return x >= 5\n",
                    "test_app.py": "from app import f\ndef test_f():\n    assert f(10) is True\n    assert f(0) is False\n",
                },
            )
            rc = main(["analyze", "--root", str(root), "--emit-todos", str(todo_path), "-q", "app.py"])
            assert rc == 2
            assert todo_path.is_file()
        elif shape == "edge_conflict":
            todo_path.write_text("# existing\n", encoding="utf-8")
            rc = main(["analyze", "--root", str(tmp_path), "--emit-todos", str(todo_path)])
            assert rc == 1
        else:
            root = _make_project(
                tmp_path / "proj_empty",
                {
                    "app.py": "def f(x):\n    return x >= 5\n",
                    "test_app.py": "from app import f\ndef test_f():\n    assert f(4) is False\n    assert f(5) is True\n    assert f(6) is True\n",
                },
            )
            rc = main(["analyze", "--root", str(root), "--emit-todos", str(todo_path), "-q", "app.py"])
            assert rc == 0
            assert not todo_path.exists()
    elif feature == "weakened_fast":
        root = _make_project(
            tmp_path / "gitproj",
            {
                "app.py": "def f(x):\n    return x >= 10\n",
                "test_app.py": "from app import f\ndef test_f():\n    assert f(9) is False\n    assert f(10) is True\n    assert f(11) is True\n",
            },
        )
        _git(root, "init", "-q")
        _git(root, "add", ".")
        _git(root, "commit", "-q", "-m", "init")
        if outcome == "ok":
            (root / "test_app.py").write_text(
                "from app import f\ndef test_f():\n    assert f(5) is False\n    assert f(15) is True\n",
                encoding="utf-8",
            )
            sel = select(root, ["app.py"], [], "HEAD", ())
            rep = Campaign(root, sel, Options(since="HEAD", jobs=2, test_args=("-p", "no:cacheprovider"))).run()
            assert any(r.status == "weakened-test" for r in rep.results)
        else:
            sel = select(root, ["app.py"], [], "HEAD", ())
            rep = Campaign(root, sel, Options(since="HEAD", jobs=2, test_args=("-p", "no:cacheprovider"))).run()
            assert rep.exit_code == 0
