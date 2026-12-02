"""Regression and PICT combinatorial tests for v0.8.2 cross-TMT dogfooding fixes."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from targeted_mutation_python.campaign import (
    BaselineError,
    Campaign,
    Options,
    Report,
    Result,
)
from targeted_mutation_python.cli import load_report_results, main
from targeted_mutation_python.discovery import discover, load_source, proposals
from targeted_mutation_python.model import Edit, Observation
from targeted_mutation_python.report import (
    render,
    render_baseline_error_markdown,
    render_baseline_error_sarif,
)
from targeted_mutation_python.runner import Trial
from targeted_mutation_python.scope import Selection, changed, select

PICT_TABLE = Path(__file__).resolve().parent.parent / "verification" / "pict" / "v082-dogfood.tsv"


def _load_pict_rows() -> list[dict[str, str]]:
    with PICT_TABLE.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _init_git_project(root: Path, gitattributes: str | None = None) -> None:
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "config", "user.name", "Test")
    if gitattributes is not None:
        (root / ".gitattributes").write_text(gitattributes, encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n', encoding="utf-8"
    )
    (root / "src" / "pricing.py").write_text(
        "def qualifies(price: int) -> bool:\n    return price >= 5000\n",
        encoding="utf-8",
    )
    (root / "test_pricing.py").write_text(
        "from pricing import qualifies\n\n"
        "def test_qualifies():\n"
        "    assert not qualifies(4800)\n"
        "    assert qualifies(5000)\n",
        encoding="utf-8",
    )
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "initial")


def test_df82_1_since_detects_changes_under_gitattributes_binary(tmp_path: Path):
    _init_git_project(tmp_path, gitattributes="*.py binary\n")
    (tmp_path / "src" / "pricing.py").write_text(
        "def qualifies(price: int) -> bool:\n    return price >= 5001\n",
        encoding="utf-8",
    )
    (tmp_path / "test_pricing.py").write_text(
        "from pricing import qualifies\n\n"
        "def test_qualifies():\n"
        "    assert not qualifies(4800)\n"
        "    assert qualifies(5001)\n",
        encoding="utf-8",
    )
    ranges, _ = changed(tmp_path, "HEAD")
    assert ranges.get("src/pricing.py") == [(2, 2)]

    out = tmp_path / "report.json"
    code = main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--since",
            "HEAD",
            "--deterministic",
            "--no-weakened-tests",
            "--format",
            "json",
            "--output",
            str(out),
        ]
    )
    assert code == 2
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["counts"]["survived"] >= 1


def test_df82_1_since_detects_changes_under_gitattributes_minus_diff(tmp_path: Path):
    _init_git_project(tmp_path, gitattributes="*.py -diff\n")
    (tmp_path / "src" / "pricing.py").write_text(
        "def qualifies(price: int) -> bool:\n    return price >= 5001\n",
        encoding="utf-8",
    )
    ranges, _ = changed(tmp_path, "HEAD")
    assert ranges.get("src/pricing.py") == [(2, 2)]


def test_df82_2_cancelled_trial_counts_recorded(tmp_path: Path):
    edit = Edit(
        id="a" * 32,
        path="src/app.py",
        line=2,
        column=12,
        end_line=2,
        end_column=22,
        start=0,
        end=10,
        expression="x >= 5",
        replacement="(x > 5)",
        rule="comparison-operator",
        site_id="site1",
        old_op=">=",
        new_op=">",
    )
    baseline = Trial(
        code=0,
        collected=("test_app.py::test_ok",),
        started=("test_app.py::test_ok",),
        outcomes=(("test_app.py::test_ok", "setup", "passed"),),
    )

    class CancelledRunner:
        cancelled = False
        failed_trial_hook_error = None
        workspace = SimpleNamespace(seed=tmp_path)

        def __init__(self, responses):
            self._responses = list(responses)

        def execute(self, *args, **kwargs):
            return self._responses.pop(0)

    campaign_phys = Campaign(
        tmp_path,
        Selection(("src/app.py",), None),
        Options(deterministic=False),
    )
    # Cancelled BEFORE launching worker process -> 0 runs recorded.
    outcome_pre, probe_pre, source_pre, _, _ = campaign_phys._evaluate(
        edit, None, CancelledRunner([Trial(cancelled=True, launched=False)]), baseline
    )
    assert outcome_pre.status == "not-evaluated"
    assert probe_pre == 0
    assert source_pre == 0

    # Cancelled AFTER launching worker process -> 1 run recorded.
    outcome, probe_runs, source_runs, pruned, audited = campaign_phys._evaluate(
        edit, None, CancelledRunner([Trial(cancelled=True, launched=True)]), baseline
    )
    assert outcome.status == "not-evaluated"
    assert probe_runs == 0
    assert source_runs == 1
    assert pruned is False
    assert audited is False

    obs_changed = Observation()
    obs_changed.add(5, 5, "test_app.py::test_ok")

    campaign_det = Campaign(
        tmp_path,
        Selection(("src/app.py",), None),
        Options(deterministic=True),
    )
    outcome2, probe_runs2, source_runs2, _, _ = campaign_det._evaluate(
        edit, obs_changed, CancelledRunner([Trial(cancelled=True, launched=True)]), baseline
    )
    assert outcome2.status == "not-evaluated"
    assert probe_runs2 == 1
    assert source_runs2 == 0

    # Overlay runs and spawns subprocess -> falls back to physical -> cancelled mid-physical
    outcome3, probe_runs3, source_runs3, _, _ = campaign_det._evaluate(
        edit,
        obs_changed,
        CancelledRunner([Trial(code=0, spawned=True), Trial(cancelled=True, launched=True)]),
        baseline,
    )
    assert outcome3.status == "not-evaluated"
    assert probe_runs3 == 1
    assert source_runs3 == 1

    # Audit cancelled mid-audit (launched=True vs launched=False)
    campaign_audit = Campaign(
        tmp_path,
        Selection(("src/app.py",), None),
        Options(deterministic=True, audit=True),
    )
    ok_overlay = Trial(
        code=0,
        collected=("test_app.py::test_ok",),
        started=("test_app.py::test_ok",),
        outcomes=(("test_app.py::test_ok", "setup", "passed"),),
        active=True,
    )
    outcome4, probe_runs4, source_runs4, _, audited4 = campaign_audit._evaluate(
        edit,
        obs_changed,
        CancelledRunner([ok_overlay, Trial(cancelled=True, launched=True)]),
        baseline,
    )
    assert outcome4.status == "not-evaluated"
    assert probe_runs4 == 1
    assert source_runs4 == 0
    assert audited4 is True

    outcome4_pre, _, _, _, audited4_pre = campaign_audit._evaluate(
        edit,
        obs_changed,
        CancelledRunner([ok_overlay, Trial(cancelled=True, launched=False)]),
        baseline,
    )
    assert outcome4_pre.status == "not-evaluated"
    assert audited4_pre is False

    # Audit completed, then witness verification cancelled -> audited remains True.
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "app.py").write_text(
        "def check(x):\n    return x >= 5\n", encoding="utf-8"
    )
    campaign_witness = Campaign(
        tmp_path,
        Selection(("src/app.py",), None),
        Options(deterministic=True, audit=True, verify_witnesses=True),
    )
    with patch(
        "targeted_mutation_python.campaign.verify",
        return_value={"status": "cancelled", "assertion": "assert check(5) is True"},
    ):
        outcome5, probe_runs5, source_runs5, _, audited5 = campaign_witness._evaluate(
            edit,
            obs_changed,
            CancelledRunner([ok_overlay, ok_overlay]),
            baseline,
        )
    assert outcome5.status == "not-evaluated"
    assert probe_runs5 == 1
    assert source_runs5 == 0
    assert audited5 is True


def test_df82_3_baseline_error_emits_sarif_and_markdown(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n', encoding="utf-8"
    )
    (tmp_path / "src" / "app.py").write_text(
        "def ok(x: int) -> bool:\n    return x >= 1\n", encoding="utf-8"
    )
    (tmp_path / "test_app.py").write_text(
        "from app import ok\n\ndef test_broken():\n    assert ok(0)\n",
        encoding="utf-8",
    )

    sarif_out = tmp_path / "baseline.sarif"
    code_sarif = main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--format",
            "sarif",
            "--output",
            str(sarif_out),
        ]
    )
    assert code_sarif == 1
    assert sarif_out.is_file()
    sarif_data = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif_data["version"] == "2.1.0"
    invocation = sarif_data["runs"][0]["invocations"][0]
    assert invocation["executionSuccessful"] is False
    notifications = invocation["toolExecutionNotifications"]
    assert len(notifications) >= 1
    assert notifications[0]["level"] == "error"
    assert "ordinary pytest baseline did not pass" in notifications[0]["message"]["text"]

    md_out = tmp_path / "baseline.md"
    code_md = main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--format",
            "markdown",
            "--output",
            str(md_out),
        ]
    )
    assert code_md == 1
    assert md_out.is_file()
    md_text = md_out.read_text(encoding="utf-8")
    assert "# Targeted Mutation Report" in md_text
    assert "ordinary pytest baseline did not pass" in md_text
    assert "test_broken" in md_text


def test_df82_4_json_and_jsonl_include_ignore_likely_equivalent_policy(tmp_path: Path):
    edit = Edit(
        id="b" * 32,
        path="src/clamp.py",
        line=2,
        column=12,
        end_line=2,
        end_column=18,
        start=0,
        end=6,
        expression="x <= 0",
        replacement="(x < 0)",
        rule="comparison-operator",
        likely_equivalent={
            "reason": "zero-clamp boundary",
            "ignore_hint": "# tmt:ignore[comparison-operator@12:<] equivalent boundary",
        },
    )
    for flag, expected_exit in ((False, 2), (True, 0)):
        report = Report(
            results=[Result(edit, "input-gap", "observed")],
            sites=1,
            tests=1,
            avoided=1,
            ignore_likely_equivalent=flag,
        )
        assert report.exit_code == expected_exit
        j = json.loads(render(report, "json", tmp_path))
        assert j["exit_code"] == expected_exit
        assert j["capabilities"]["ignore_likely_equivalent"] is flag

        jl_rows = [json.loads(line) for line in render(report, "jsonl", tmp_path).splitlines()]
        summary = jl_rows[-1]
        assert summary["type"] == "summary"
        assert summary["exit_code"] == expected_exit
        assert summary["capabilities"]["ignore_likely_equivalent"] is flag


def test_df82_3_baseline_error_escapes_sarif_braces_and_markdown_fences():
    trial = Trial(
        code=1,
        first_failure={
            "nodeid": "test_x.py::test_weird",
            "when": "call",
            "message": "Expected {0} got {name}\n```\n# Injected Heading\n```",
        },
    )
    err = BaselineError(
        "instrumented",
        "instrumented pytest baseline differed (added test_x.py::test_[example](https://example.org))",
        trial,
    )

    sarif_data = json.loads(render_baseline_error_sarif(err))
    notif_text = sarif_data["runs"][0]["invocations"][0]["toolExecutionNotifications"][0][
        "message"
    ]["text"]
    assert "{{0}}" in notif_text
    assert "{{name}}" in notif_text

    md_text = render_baseline_error_markdown(err)
    header_part, fence_part = md_text.split("## Details", 1)
    assert "[example](https://example.org)" not in header_part
    assert "[example](https://example.org)" in fence_part
    assert "````text" in fence_part
    assert md_text.endswith("\n````")


def test_df82_2_runner_execute_resets_launched_flag_before_trial_prepare(tmp_path: Path):
    from targeted_mutation_python.runner import Runner
    from targeted_mutation_python.workspace import Workspace

    storage = tmp_path / "storage"
    storage.mkdir()
    ws = Workspace(tmp_path, storage)
    ws.seed.mkdir()
    runner = Runner(ws, 5.0, ())
    # Simulate a previous trial on the same thread having set launched=True.
    runner._thread_local.launched = True
    runner.cancelled = True

    with patch.object(ws, "trial", side_effect=OSError("cancelled during snapshot")):
        trial = runner.execute()
    assert trial.cancelled is True
    assert trial.launched is False


def test_df82_1_since_ignores_custom_textconv(tmp_path: Path):
    _init_git_project(tmp_path, gitattributes="*.py diff=fakeconv\n")
    _git(tmp_path, "config", "diff.fakeconv.textconv", "echo ONLY_ONE_LINE")
    (tmp_path / "src" / "pricing.py").write_text(
        "def qualifies(price: int) -> bool:\n    return price >= 5001\n",
        encoding="utf-8",
    )
    ranges, _ = changed(tmp_path, "HEAD")
    assert ranges.get("src/pricing.py") == [(2, 2)]


def test_df82_4_early_interrupt_preserves_ignore_likely_equivalent(tmp_path: Path):
    campaign = Campaign(
        tmp_path,
        Selection(("src/app.py",), None),
        Options(ignore_likely_equivalent=True),
    )
    with patch("targeted_mutation_python.campaign.Workspace.prepare", side_effect=KeyboardInterrupt):
        report = campaign.run()
    assert report.interrupted is True
    assert report.ignore_likely_equivalent is True
    payload = json.loads(render(report, "json", tmp_path))
    assert payload["capabilities"]["ignore_likely_equivalent"] is True
    jsonl_summary = json.loads(render(report, "jsonl", tmp_path).splitlines()[-1])
    assert jsonl_summary["capabilities"]["ignore_likely_equivalent"] is True


def test_df82_5_explain_accepts_single_json_result_object(tmp_path: Path, capsys):
    single_obj = {
        "id": "deadbeef" * 4,
        "path": "src/app.py",
        "line": 4,
        "column": 12,
        "end_line": 4,
        "end_column": 20,
        "rule": "comparison-operator",
        "expression": "x >= 10",
        "mutation": "(x > 10)",
        "status": "input-gap",
        "evidence": "observed",
    }
    entries = load_report_results(json.dumps(single_obj), "single.json")
    assert len(entries) == 1
    assert entries[0]["id"] == single_obj["id"]

    report_path = tmp_path / "one.json"
    report_path.write_text(json.dumps(single_obj), encoding="utf-8")
    code = main(["explain", "deadbeef", "--from", str(report_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "INPUT GAP src/app.py:4:12" in out

    # Blank/whitespace ID or status must be rejected across all 3 formats.
    bad_entries = [
        {"id": "abc", "status": ""},
        {"id": "abc", "status": "   "},
        {"id": "   ", "status": "killed"},
    ]
    for bad in bad_entries:
        with pytest.raises(ValueError):
            load_report_results(json.dumps(bad), "single.json")
        with pytest.raises(ValueError):
            load_report_results(json.dumps({"results": [bad]}), "report.json")
        with pytest.raises(ValueError):
            load_report_results(json.dumps({"type": "result", **bad}), "report.jsonl")


def test_df82_6_broken_pipe_clean_exit_without_traceback():
    for cli_args in (["version"], ["--help"], ["analyze", "--help"], ["explain", "--help"]):
        r_fd, w_fd = os.pipe()
        os.close(r_fd)
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "targeted_mutation_python", *cli_args],
                stdout=w_fd,
                stderr=subprocess.PIPE,
            )
        finally:
            os.close(w_fd)
        _, stderr = proc.communicate(timeout=10)
        stderr_text = stderr.decode("utf-8", errors="replace")
        assert "Traceback" not in stderr_text
        assert "BrokenPipeError" not in stderr_text
        assert proc.returncode == 1


def test_df82_7_constant_vs_constant_comparison_has_no_threshold_proposal(tmp_path: Path):
    src_file = tmp_path / "const_cmp.py"
    src_file.write_text(
        "def always_true() -> bool:\n    return 1 >= 0\n\n"
        "def rhs_const(x: int) -> bool:\n    return x >= 5\n\n"
        "def lhs_const(x: int) -> bool:\n    return 5 <= x\n",
        encoding="utf-8",
    )
    source = load_source(src_file, tmp_path)
    sites = discover(source, "targeted")
    assert len(sites) == 3

    obs_const = Observation()
    obs_const.add(1, 0, "test_const.py::test_always_true")
    edits_const = proposals(sites[0], obs_const)
    assert not any(e.rule == "comparison-threshold" for e in edits_const)
    assert not any(e.rule == "comparison-margin" for e in edits_const)

    obs_rhs = Observation()
    obs_rhs.add(2, 5, "test_const.py::test_rhs")
    obs_rhs.add(5, 5, "test_const.py::test_rhs")
    assert any(e.rule == "comparison-threshold" for e in proposals(sites[1], obs_rhs))

    obs_lhs = Observation()
    obs_lhs.add(5, 2, "test_const.py::test_lhs")
    obs_lhs.add(5, 5, "test_const.py::test_lhs")
    assert any(e.rule == "comparison-threshold" for e in proposals(sites[2], obs_lhs))


@pytest.mark.parametrize("row", _load_pict_rows(), ids=lambda r: "|".join(r.values()))
def test_v082_pict_matrix(row: dict[str, str], tmp_path: Path):
    git_attr = row["GitAttr"]
    baseline_state = row["BaselineState"]
    fmt = row["ReportFormat"]
    gate = row["GatePolicy"]
    event = row["ExecutionEvent"]

    if baseline_state != "pass":
        trial = Trial(
            code=1,
            detail="AssertionError: boom",
            first_failure={"nodeid": "test_x.py::test_fail", "when": "call", "message": "assert False"},
        )
        kind = "ordinary" if baseline_state == "fail_ordinary" else "instrumented"
        err = BaselineError(kind, f"{kind} pytest baseline did not pass", trial)
        if fmt == "sarif":
            data = json.loads(render_baseline_error_sarif(err))
            assert data["version"] == "2.1.0"
            assert data["runs"][0]["invocations"][0]["executionSuccessful"] is False
            assert data["runs"][0]["invocations"][0]["toolExecutionNotifications"]
        elif fmt == "markdown":
            md = render_baseline_error_markdown(err)
            assert "# Targeted Mutation Report" in md
            assert f"{kind} pytest baseline did not pass" in md
        elif fmt == "json":
            data = err.to_dict()
            assert data["exit_code"] == 1
            assert data["error"]["kind"] == f"{kind}-baseline-failed"
        elif fmt == "jsonl":
            payload = {"schema": 1, "type": "error", **err.to_dict()["error"]}
            assert payload["kind"] == f"{kind}-baseline-failed"
        else:
            lines = err.format_lines()
            assert any(f"{kind} pytest baseline did not pass" in line for line in lines)
        return

    if git_attr != "normal":
        attr_line = "*.py binary\n" if git_attr == "binary_attr" else "*.py -diff\n"
        _init_git_project(tmp_path, gitattributes=attr_line)
        (tmp_path / "src" / "pricing.py").write_text(
            "def qualifies(price: int) -> bool:\n    return price >= 5001\n",
            encoding="utf-8",
        )
        sel = select(tmp_path, [], [], since="HEAD")
        assert "src/pricing.py" in sel.paths
        assert sel.includes("src/pricing.py", 2, 2)

    if event == "const_compare":
        src_file = tmp_path / "c.py"
        src_file.write_text("def f():\n    return 2 >= 1\n", encoding="utf-8")
        sites = discover(load_source(src_file, tmp_path), "targeted")
        obs = Observation()
        obs.add(2, 1, "test_c.py::test_f")
        edits = proposals(sites[0], obs)
        assert not any(e.rule == "comparison-threshold" for e in edits)

    ignore_le = gate == "ignore_likely_equivalent"
    edit = Edit(
        id="c" * 32,
        path="src/clamp.py",
        line=2,
        column=12,
        end_line=2,
        end_column=18,
        start=0,
        end=6,
        expression="x <= 0",
        replacement="(x < 0)",
        rule="comparison-operator",
        likely_equivalent=(
            {
                "reason": "zero-clamp boundary",
                "ignore_hint": "# tmt:ignore[comparison-operator@12:<] equivalent boundary",
            }
            if ignore_le
            else None
        ),
    )
    if event == "cancelled_mid_trial":
        report = Report(
            results=[Result(edit, "not-evaluated", "interrupted")],
            sites=1,
            tests=1,
            source_runs=1,
            interrupted=True,
            ignore_likely_equivalent=ignore_le,
        )
        expected_exit = 130
    else:
        report = Report(
            results=[Result(edit, "input-gap", "observed")],
            sites=1,
            tests=1,
            avoided=1,
            ignore_likely_equivalent=ignore_le,
        )
        expected_exit = 0 if ignore_le else 2

    assert report.exit_code == expected_exit
    rendered = render(report, fmt, tmp_path)
    if fmt == "json":
        parsed = json.loads(rendered)
        assert parsed["exit_code"] == expected_exit
        assert parsed["capabilities"]["ignore_likely_equivalent"] is ignore_le
        if event == "cancelled_mid_trial":
            assert parsed["counts"]["source_runs"] == 1
    elif fmt == "jsonl":
        summary = json.loads(rendered.splitlines()[-1])
        assert summary["exit_code"] == expected_exit
        assert summary["capabilities"]["ignore_likely_equivalent"] is ignore_le
    elif fmt == "sarif":
        parsed = json.loads(rendered)
        assert parsed["version"] == "2.1.0"
    elif fmt == "markdown":
        assert "# Targeted Mutation Report" in rendered
    else:
        assert "sites," in rendered
