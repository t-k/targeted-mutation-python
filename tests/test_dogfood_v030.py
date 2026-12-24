"""Tests for v0.3.0 cross-language dogfooding feedback improvements."""

from __future__ import annotations

import csv
import json
import signal
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import Campaign, Options, Report, Result
from targeted_mutation_python.discovery import (
    collect_ignore_warnings,
    discover,
    load_source,
    proposals,
)
from targeted_mutation_python.model import Edit
from targeted_mutation_python.report import counts, render
from targeted_mutation_python.runner import Runner
from targeted_mutation_python.scope import select
from targeted_mutation_python.workspace import Workspace


def _write_project(root: Path, src_code: str, test_code: str, extra_toml: str = "") -> None:
    (root / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\npythonpath = ['src']\n" + extra_toml,
        encoding="utf-8",
    )
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "app.py").write_text(src_code, encoding="utf-8")
    (root / "test_app.py").write_text(test_code, encoding="utf-8")


# DF30-1: Unknown [tool.tmt] config keys fail with the tool version, even under --quiet.
def test_unknown_config_key_fails_with_version_and_suggestion(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
        extra_toml="\n[tool.tmt]\nexclude_rules = ['return-value']\nfuture_knob = true\n",
    )
    code = cli.main(["analyze", "--root", str(tmp_path), "--list"])
    assert code == 1
    captured = capsys.readouterr()
    assert f"version {cli._version()}" in captured.err
    assert "unknown key 'exclude_rules' in [tool.tmt]" in captured.err
    assert "did you mean 'exclude_rule'?" in captured.err
    assert "unknown key 'future_knob' in [tool.tmt]" in captured.err

    # --quiet does not hide the error or let the run continue
    code_q = cli.main(["analyze", "--root", str(tmp_path), "--list", "--quiet"])
    assert code_q == 1
    captured_q = capsys.readouterr()
    assert "unknown key 'exclude_rules' in [tool.tmt]" in captured_q.err


# DF30-2: --baseline-timeout and [tool.tmt].baseline_timeout
def test_baseline_timeout_flag_and_diagnostic(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "import time\nfrom app import f\ndef test_slow():\n    time.sleep(3)\n    assert f(5)\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--baseline-timeout",
            "0.2",
            "--kill-grace",
            "0",
            "--format",
            "json",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "--baseline-timeout" in captured.err
    assert "timed out after 0.2s" in captured.err
    payload = json.loads(captured.out)
    assert payload["exit_code"] == 1
    assert "--baseline-timeout" in payload["error"]["message"]


def test_baseline_timeout_config_and_validation(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
        extra_toml="\n[tool.tmt]\nbaseline_timeout = 120\n",
    )
    code = cli.main(["analyze", "--root", str(tmp_path), "--list"])
    assert code == 0

    bad = cli.main(
        ["analyze", "--root", str(tmp_path), "--baseline-timeout", "0", "--list"]
    )
    assert bad == 1
    assert "--baseline-timeout must be positive" in capsys.readouterr().err


# DF30-3: --kill-grace graceful_timeouts vs forced_kills visibility
def test_kill_grace_tracks_graceful_vs_forced_kills(tmp_path, capsys):
    # Case A: test handles SIGTERM and exits quickly -> graceful timeout
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        (
            "import signal, sys, time\n"
            "from app import f\n"
            "def test_f():\n"
            "    if f(4):\n"
            "        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "        time.sleep(5)\n"
            "    assert f(5)\n"
        ),
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--timeout",
            "1.5",
            "--baseline-timeout",
            "15",
            "--kill-grace",
            "2.0",
            "--format",
            "json",
        ]
    )
    assert code == 3
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["counts"]["graceful_timeouts"] >= 1
    assert data["counts"]["forced_kills"] == 0
    assert "terminated with SIGKILL" not in captured.err

    # Case B: test ignores SIGTERM -> forced_kills >= 1 and stderr hint
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        (
            "import signal, time\n"
            "from app import f\n"
            "def test_f():\n"
            "    if f(4):\n"
            "        signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "        time.sleep(5)\n"
            "    assert f(5)\n"
        ),
    )
    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--timeout",
            "1.5",
            "--baseline-timeout",
            "15",
            "--kill-grace",
            "0.2",
            "--format",
            "json",
        ]
    )
    assert code2 == 3
    captured2 = capsys.readouterr()
    data2 = json.loads(captured2.out)
    assert data2["counts"]["forced_kills"] >= 1
    assert "terminated with SIGKILL" in captured2.err
    assert "--kill-grace" in captured2.err


# DF30-4 & DF30-9: Partial report on KeyboardInterrupt + checkpoint resume
def test_interrupted_run_emits_partial_json_and_resumes_from_checkpoint(
    tmp_path, monkeypatch, capsys
):
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_project(
        proj,
        "def f(x):\n    if x >= 5:\n        return 1\n    return 0\n",
        "from app import f\ndef test_f():\n    assert f(5) == 1\n    assert f(3) == 0\n",
    )
    out_file = tmp_path / "partial.json"
    ckpt_file = tmp_path / "run.ckpt.jsonl"
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_text(
        json.dumps({"schema": 2, "findings": [{"id": "keep-me", "reason": "kept"}]}),
        encoding="utf-8",
    )

    orig_eval = Campaign._evaluate
    calls = 0

    def interrupt_after_one(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return orig_eval(self, *args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(Campaign, "_evaluate", interrupt_after_one)
    code = cli.main(
        [
            "analyze",
            "--root",
            str(proj),
            "--jobs",
            "1",
            "--checkpoint",
            str(ckpt_file),
            "--write-baseline",
            str(baseline_file),
            "--format",
            "json",
            "--output",
            str(out_file),
        ]
    )
    assert code == 130
    captured = capsys.readouterr()
    assert "analysis interrupted" in captured.err
    assert "--checkpoint" in captured.err

    # Partial JSON written atomically to --output
    partial = json.loads(out_file.read_text(encoding="utf-8"))
    assert partial["exit_code"] == 130
    assert partial["incomplete"] is True
    assert partial["interrupted"] is True
    statuses = [r["status"] for r in partial["results"]]
    assert "not-evaluated" in statuses
    assert any(s != "not-evaluated" for s in statuses)
    assert partial["counts"]["incomplete"] >= 1
    # --write-baseline was NOT overwritten on exit 130
    saved_baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    assert [f["id"] for f in saved_baseline["findings"]] == ["keep-me"]

    # Resume with the same checkpoint without interruption
    monkeypatch.setattr(Campaign, "_evaluate", orig_eval)
    code_resume = cli.main(
        [
            "analyze",
            "--root",
            str(proj),
            "--jobs",
            "1",
            "--checkpoint",
            str(ckpt_file),
            "--output",
            str(out_file),
            "--format",
            "json",
        ]
    )
    assert code_resume in (0, 2)
    resumed_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert "interrupted" not in resumed_data
    assert resumed_data["counts"]["resumed"] >= 1
    assert resumed_data["counts"]["incomplete"] == 0


# DF30-5: Fine-grained tmt:ignore[rule:mutation] and tmt:ignore[rule@col]
def test_fine_grained_ignore_rule_mutation_and_column(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text(
        (
            "def check(a, b):\n"
            "    if a:  # tmt:ignore[condition-constant:True] always truthy in prod\n"
            "        return 10 + 20  # tmt:ignore[integer-step@21] second literal only\n"
            "    return b >= 5  # tmt:ignore[comparison-operator:>, comparison-threshold] eqv\n"
        ),
        encoding="utf-8",
    )
    source = load_source(src, tmp_path)
    sites = discover(source, "full")
    all_edits = [e for s in sites for e in proposals(s)]

    cond_edits = [e for e in all_edits if e.rule == "condition-constant" and e.line == 2]
    assert len(cond_edits) == 2
    by_repl = {e.replacement: e.ignore for e in cond_edits}
    assert by_repl["(True)"] == "always truthy in prod"
    assert by_repl["(False)"] is None

    int_edits = [e for e in all_edits if e.rule == "integer-step" and e.line == 3]
    assert any(e.expression == "10" and e.ignore is None for e in int_edits)
    assert all(e.ignore == "second literal only" for e in int_edits if e.expression == "20")

    cmp_edits = [e for e in all_edits if e.rule == "comparison-operator" and e.line == 4]
    assert any(e.replacement == "(b > 5)" and e.ignore == "eqv" for e in cmp_edits)
    assert any(e.replacement == "(b < 5)" and e.ignore is None for e in cmp_edits)


def test_comparison_threshold_ignore_applies(tmp_path):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 10  # tmt:ignore[comparison-threshold] ok\n",
        "from app import f\ndef test_f():\n    assert f(10)\n    assert not f(5)\n",
    )
    selection = select(tmp_path, [], [], None, ())
    report = Campaign(
        tmp_path,
        selection,
        Options(deterministic=True),
    ).run()
    threshold_results = [r for r in report.results if r.edit.rule == "comparison-threshold"]
    assert threshold_results
    assert all(r.suppression == "ok" for r in threshold_results)


# DF30-6: Multi-line boolean-operand scoping
def test_multiline_boolop_ignore_targets_specific_term(tmp_path):
    src = tmp_path / "mask.py"
    src.write_text(
        (
            "def is_pii(a, b, c, d):\n"
            "    return (\n"
            "        a\n"
            "        or b\n"
            "        or c  # tmt:ignore[boolean-operand] subsumed by d\n"
            "        or d\n"
            "    )\n"
        ),
        encoding="utf-8",
    )
    source = load_source(src, tmp_path)
    sites = discover(source, "full")
    bool_edits = [
        e
        for s in sites
        for e in proposals(s)
        if e.rule == "boolean-operand"
    ]
    assert len(bool_edits) == 4
    suppressed = [e for e in bool_edits if e.ignore is not None]
    unsuppressed = [e for e in bool_edits if e.ignore is None]
    assert len(suppressed) == 1
    assert suppressed[0].replacement == "(a or b or d)"
    assert suppressed[0].ignore == "subsumed by d"
    assert len(unsuppressed) == 3

    # Leading line ignore still applies to all operands
    src2 = tmp_path / "mask_all.py"
    src2.write_text(
        (
            "def is_pii(a, b, c):\n"
            "    # tmt:ignore[boolean-operand] all\n"
            "    return (\n"
            "        a\n"
            "        or b\n"
            "        or c\n"
            "    )\n"
        ),
        encoding="utf-8",
    )
    s2 = load_source(src2, tmp_path)
    edits2 = [e for s in discover(s2, "full") for e in proposals(s) if e.rule == "boolean-operand"]
    assert len(edits2) == 3
    assert all(e.ignore == "all" for e in edits2)


# DF30-7: Warnings for unknown rule, unused ignore, and ignore hiding killed mutations
def test_ignore_warnings_for_unknown_unused_and_suppressed_killed(tmp_path, capsys):
    _write_project(
        tmp_path,
        (
            "def f(x):\n"
            "    # tmt:ignore[condition-constnt] typo\n"
            "    # tmt:ignore[return-value] wrong line\n"
            "    pass\n"
            "    return x >= 5  # tmt:ignore[comparison-operator] too broad\n"
        ),
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
    )
    code = cli.main(
        ["analyze", "--root", str(tmp_path), "--format", "json"]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "unknown rule 'condition-constnt' in tmt:ignore" in captured.err
    assert "did you mean 'condition-constant'?" in captured.err
    assert "matched no mutations" in captured.err
    assert "inline tmt:ignore matched" in captured.err
    assert "killed mutation(s)" in captured.err

    data = json.loads(captured.out)
    c = data["counts"]
    assert c["suppressed_killed"] >= 1
    # Accounting identities remain exact
    assert c["mutants_run"] == c["killed"] + c["survived"]
    assert (
        c["survived"]
        == c["survivor_breakdown"]["reported"] + c["survivor_breakdown"]["suppressed"]
    )


# DF30-8: Signal name in worker crash detail (both empty and non-empty logs)
def test_worker_signal_exit_includes_signal_name(tmp_path, monkeypatch):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
    )
    ws = Workspace(tmp_path, tmp_path / ".ws")
    ws.prepare()
    runner = Runner(ws, timeout=5.0, args=())

    def fake_spawned(sandbox, project, request, response, log, extra_env=None):
        log.write_text("partial stderr before crash\n", encoding="utf-8")
        return -int(signal.SIGSEGV), False

    monkeypatch.setattr(runner, "_run_spawned", fake_spawned)
    trial = runner.execute()
    assert "SIGSEGV" in trial.detail
    assert str(-int(signal.SIGSEGV)) in trial.detail
    assert "partial stderr before crash" in trial.detail


def test_review_fixes_duplicate_boolop_invalid_col_and_git_revert_ignore(tmp_path):
    # Duplicate boolean operand: ignore on second `b` suppresses merged edit without unused warning
    src = tmp_path / "dup.py"
    src.write_text(
        (
            "def f(a, b):\n"
            "    return (\n"
            "        a\n"
            "        or b\n"
            "        or b  # tmt:ignore[boolean-operand] dup\n"
            "    )\n"
        ),
        encoding="utf-8",
    )
    source = load_source(src, tmp_path)
    sites = discover(source, "full")
    all_edits = [e for s in sites for e in proposals(s)]
    dup_edit = next(e for e in all_edits if e.rule == "boolean-operand" and e.replacement == "(a or b)")
    assert dup_edit.ignore == "dup"
    warns = collect_ignore_warnings(source, sites, all_edits)
    assert not any("matched no mutations" in w for w in warns)

    # Unicode digits / huge integer in @col do not crash discovery
    bad_col = tmp_path / "bad_col.py"
    bad_col.write_text(
        (
            "def g(x):\n"
            "    return x >= 5  # tmt:ignore[comparison-operator@²] unicode\n"
        ),
        encoding="utf-8",
    )
    bad_src = load_source(bad_col, tmp_path)
    bad_sites = discover(bad_src, "targeted")
    bad_warns = collect_ignore_warnings(
        bad_src, bad_sites, [e for s in bad_sites for e in proposals(s)]
    )
    assert any("invalid tmt:ignore specification" in w for w in bad_warns)

    # git-revert respects column specification
    from targeted_mutation_python.revert import reversions

    rev_file = tmp_path / "rev.py"
    rev_file.write_text(
        "def h(x):\n    return x + 2  # tmt:ignore[git-revert@2] wrong col\n",
        encoding="utf-8",
    )
    sel = select(tmp_path, ["rev.py"], [], None, ())
    prev = {"rev.py": b"def h(x):\n    return x + 1\n"}
    rev_edits = reversions(tmp_path, sel, prev)
    assert rev_edits and rev_edits[0].ignore is None

    rev_file.write_text(
        "def h(x):\n    return x + 2  # tmt:ignore[git-revert@1] right col\n",
        encoding="utf-8",
    )
    rev_edits2 = reversions(tmp_path, sel, prev)
    assert rev_edits2 and rev_edits2[0].ignore == "right col"
    rev_src = load_source(rev_file, tmp_path)
    rev_warns = collect_ignore_warnings(rev_src, [], rev_edits2)
    assert not any("matched no mutations" in w for w in rev_warns)

    # git-revert with rule:mutation matches indented hunk with trailing newline
    rev_file.write_text(
        "def h(x):\n    return x + 2  # tmt:ignore[git-revert:return x + 1] exact\n",
        encoding="utf-8",
    )
    rev_edits3 = reversions(tmp_path, sel, prev)
    assert rev_edits3 and rev_edits3[0].ignore == "exact"
    rev_src3 = load_source(rev_file, tmp_path)
    rev_warns3 = collect_ignore_warnings(rev_src3, [], rev_edits3)
    assert not any("matched no mutations" in w for w in rev_warns3)


def test_interrupted_during_baseline_emits_partial_json(tmp_path, monkeypatch, capsys):
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_project(
        proj,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
    )
    out_file = tmp_path / "base_interrupted.json"

    def raise_interrupt(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(Runner, "execute", raise_interrupt)
    code = cli.main(
        [
            "analyze",
            "--root",
            str(proj),
            "--format",
            "json",
            "--output",
            str(out_file),
        ]
    )
    assert code == 130
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["exit_code"] == 130
    assert data["incomplete"] is True
    assert data["interrupted"] is True


# PICT matrix verification (verification/pict/v030-dogfood.tsv)
def _load_pict_rows():
    pict_path = Path(__file__).resolve().parents[1] / "verification" / "pict" / "v030-dogfood.tsv"
    with pict_path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.mark.parametrize("row", _load_pict_rows())
def test_v030_pict_matrix(row, tmp_path):
    ignore_spec = row["IgnoreSpec"]
    outcome = row["Outcome"]
    fmt = row["Format"]

    edit = Edit(
        id="0123456789abcdef",
        path="src/app.py",
        line=2,
        column=12,
        end_line=2,
        end_column=18,
        start=10,
        end=16,
        expression="x >= 5",
        replacement="(x > 5)",
        rule="comparison-operator",
        ignore="reason" if ignore_spec not in {"none", "unknown_rule"} else None,
    )
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "app.py").write_text("def f(x):\n    return x >= 5\n", encoding="utf-8")

    status_map = {
        "killed": ("killed", "source-replay"),
        "survived": ("source-survivor", "source-replay"),
        "timeout_graceful": ("timeout", "source-replay"),
        "timeout_forced": ("timeout", "source-replay"),
        "interrupted": ("not-evaluated", "interrupted"),
    }
    status, evidence = status_map[outcome]
    report = Report(
        results=[Result(edit, status, evidence, suppression=edit.ignore)],
        sites=1,
        tests=1,
        graceful_timeouts=1 if outcome == "timeout_graceful" else 0,
        forced_kills=1 if outcome == "timeout_forced" else 0,
        interrupted=(outcome == "interrupted"),
        suppressed_killed=1 if (outcome == "killed" and edit.ignore) else 0,
    )
    rendered = render(report, fmt, tmp_path)
    c = counts(report)
    assert c["mutants_run"] == c["killed"] + c["survived"]
    assert c["survived"] == c["survivor_breakdown"]["reported"] + c["survivor_breakdown"]["suppressed"]

    if fmt == "json":
        payload = json.loads(rendered)
        if outcome == "interrupted":
            assert payload["exit_code"] == 130
            assert payload["incomplete"] is True
            assert payload["interrupted"] is True
        elif outcome == "timeout_graceful":
            assert payload["counts"]["graceful_timeouts"] == 1
            assert payload["counts"]["forced_kills"] == 0
        elif outcome == "timeout_forced":
            assert payload["counts"]["forced_kills"] == 1
    elif fmt == "jsonl":
        summary = json.loads(rendered.splitlines()[-1])
        if outcome == "interrupted":
            assert summary["incomplete"] is True
            assert summary["interrupted"] is True
    elif fmt == "sarif":
        sarif_doc = json.loads(rendered)
        expected_ok = report.exit_code not in {3, 130}
        assert sarif_doc["runs"][0]["invocations"][0]["executionSuccessful"] is expected_ok

    if ignore_spec == "unknown_rule":
        (tmp_path / "src" / "u.py").write_text(
            "def f(x):\n    return x >= 5  # tmt:ignore[unknown-xyz] bad\n",
            encoding="utf-8",
        )
        src = load_source(tmp_path / "src" / "u.py", tmp_path)
        sites = discover(src, "targeted")
        warns = collect_ignore_warnings(src, sites, [e for s in sites for e in proposals(s)])
        assert any("unknown rule 'unknown-xyz'" in w for w in warns)
