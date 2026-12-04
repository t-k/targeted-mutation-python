"""Tests for --since weakened-test precheck, interruption, incomplete accounting, and summary."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import Campaign, Options, Report, Result
from targeted_mutation_python.cli import format_progress_line
from targeted_mutation_python.model import Edit
from targeted_mutation_python.report import counts, render

PICT_TSV = (
    Path(__file__).resolve().parents[1]
    / "verification"
    / "pict"
    / "weakened-summary.tsv"
)


def _load_pict_rows() -> list[dict[str, str]]:
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "Test")
    _git(root, "config", "user.email", "test@example.com")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "baseline")


def test_incompatible_old_tests_and_outside_path_source_diff_skip_before_dispatch(
    tmp_path: Path, capsys
):
    """Incompatible old tests (including API removal outside positional path) skip unchanged trials and record skipped_reason."""
    sub_in_path = tmp_path / "in_path"
    sub_in_path.mkdir()
    _init_repo(
        sub_in_path,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/shards.py": (
                "def old_gate(a: int) -> bool:\n"
                "    return a >= 10\n\n"
                "def changed_fn(x: int) -> bool:\n"
                "    return x >= 100\n"
            ),
            "tests/test_shards.py": (
                "from shards import changed_fn, old_gate\n\n"
                "def test_all():\n"
                "    assert old_gate(10) and not old_gate(9)\n"
                "    assert changed_fn(100)\n"
            ),
        },
    )
    (sub_in_path / "src" / "shards.py").write_text(
        "def old_gate(a: int) -> bool:\n"
        "    return a >= 10\n\n"
        "def changed_fn(x: int, extra: int) -> bool:\n"
        "    return (x + extra) >= 100\n",
        encoding="utf-8",
    )
    (sub_in_path / "tests" / "test_shards.py").write_text(
        "from shards import changed_fn, old_gate\n\n"
        "def test_all():\n"
        "    assert old_gate(10) and not old_gate(9)\n"
        "    assert changed_fn(100, 0)\n"
        "    assert not changed_fn(50, 0)\n",
        encoding="utf-8",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(sub_in_path),
            "src/shards.py",
            "--since",
            "HEAD",
            "--deterministic",
            "--format",
            "json",
        ]
    )
    io = capsys.readouterr()
    assert code == 2
    payload = json.loads(io.out)
    assert all(r["line"] == 5 for r in payload["results"])
    assert payload["counts"]["weakened_checks"] == {
        "evaluated": 0,
        "weakened": 0,
        "incomplete": 0,
        "skipped_reason": "incompatible_previous_tests",
    }
    assert "skipped weakened-test checks" in io.err

    # API removed in src/service.py while positional argument targets unchanged src/rules.py with --quiet
    sub_outside = tmp_path / "outside_path"
    sub_outside.mkdir()
    _init_repo(
        sub_outside,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/service.py": "def legacy_api() -> int:\n    return 1\n",
            "src/rules.py": "def check_rule(v: int) -> bool:\n    return v >= 10\n",
            "tests/test_suite.py": (
                "from rules import check_rule\n"
                "from service import legacy_api\n\n"
                "def test_suite():\n"
                "    assert legacy_api() == 1\n"
                "    assert check_rule(10) and not check_rule(9)\n"
            ),
        },
    )
    (sub_outside / "src" / "service.py").write_text(
        "def replacement_api() -> int:\n    return 2\n",
        encoding="utf-8",
    )
    (sub_outside / "tests" / "test_suite.py").write_text(
        "from rules import check_rule\n"
        "from service import replacement_api\n\n"
        "def test_suite():\n"
        "    assert replacement_api() == 2\n"
        "    assert check_rule(10) and not check_rule(9)\n",
        encoding="utf-8",
    )
    code_out = cli.main(
        [
            "analyze",
            "--root",
            str(sub_outside),
            "src/rules.py",
            "--since",
            "HEAD",
            "--quiet",
            "--format",
            "json",
        ]
    )
    io_out = capsys.readouterr()
    assert code_out == 0
    assert io_out.err == ""
    payload_out = json.loads(io_out.out)
    assert payload_out["results"] == []
    assert payload_out["counts"]["weakened_checks"] == {
        "evaluated": 0,
        "weakened": 0,
        "incomplete": 0,
        "skipped_reason": "incompatible_previous_tests",
    }


def test_new_test_file_side_effect_weakening_is_still_detected(
    tmp_path: Path, capsys
):
    """A newly added test_*.py that weakens existing tests via import/plugin side effects must be caught."""
    _init_repo(
        tmp_path,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/config_state.py": "STRICT = True\n",
            "src/shards.py": (
                "def untouched(a: int) -> bool:\n"
                "    return a >= 10\n"
            ),
            "tests/test_existing.py": (
                "import config_state\n"
                "from shards import untouched\n\n"
                "def test_existing():\n"
                "    if config_state.STRICT:\n"
                "        assert untouched(10) and not untouched(9)\n"
                "    else:\n"
                "        assert untouched(15) and not untouched(5)\n"
            ),
        },
    )
    # Only add a brand-new test file whose module import flips STRICT = False
    (tmp_path / "tests" / "test_extra.py").write_text(
        "import config_state\n"
        "config_state.STRICT = False\n\n"
        "def test_extra():\n"
        "    assert not config_state.STRICT\n",
        encoding="utf-8",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "src/shards.py",
            "--since",
            "HEAD",
            "--deterministic",
            "--format",
            "json",
        ]
    )
    io = capsys.readouterr()
    assert code == 2
    payload = json.loads(io.out)
    assert any(r["status"] == "weakened-test" for r in payload["results"])
    assert payload["counts"]["weakened_checks"]["weakened"] >= 1


def test_progress_line_boundaries_and_summary_reconciliation():
    # Boundary: breakdown=None and weakened_total=0 both use plain format
    assert (
        format_progress_line(5, 7, 3, 2, 0)
        == "targeted-mutation-python: 5/7 evaluated (3 killed, 2 gaps, 0 incomplete)"
    )
    assert (
        format_progress_line(
            5,
            7,
            3,
            2,
            0,
            breakdown={
                "scoped_done": 5,
                "scoped_total": 7,
                "scoped_killed": 3,
                "scoped_gaps": 2,
                "scoped_incomplete": 0,
                "weakened_done": 0,
                "weakened_total": 0,
                "weakened_killed": 0,
                "weakened_gaps": 0,
                "weakened_incomplete": 0,
            },
        )
        == "targeted-mutation-python: 5/7 evaluated (3 killed, 2 gaps, 0 incomplete)"
    )

    # Boundary: weakened_total=1 uses split format
    assert (
        format_progress_line(
            2,
            2,
            1,
            1,
            0,
            breakdown={
                "scoped_done": 1,
                "scoped_total": 1,
                "scoped_killed": 1,
                "scoped_gaps": 0,
                "scoped_incomplete": 0,
                "weakened_done": 1,
                "weakened_total": 1,
                "weakened_killed": 0,
                "weakened_gaps": 1,
                "weakened_incomplete": 0,
            },
        )
        == "targeted-mutation-python: 2/2 evaluated "
        "(scoped 1/1: 1 killed, 0 gaps, 0 incomplete; "
        "weakened-test checks 1/1: 0 killed, 1 survived, 0 incomplete)"
    )

    scoped_edit = Edit(
        "e1", "src/a.py", 10, 4, 10, 10, 0, 6, "x >= 5", "(x > 5)", "comparison-operator"
    )
    unch_inc = Edit(
        "e2", "src/a.py", 2, 4, 2, 10, 0, 6, "a >= 1", "(a > 1)", "comparison-operator"
    )
    rep = Campaign._finalize_unchanged_results(
        Report(
            results=[
                Result(scoped_edit, "killed", "replayed"),
                Result(scoped_edit, "input-gap", "observed"),
                Result(unch_inc, "timeout", "timeout", detail="timed out"),
            ],
            sites=1,
            tests=4,
        ),
        {"e2"},
    )
    assert rep.exit_code == 3
    text_out = render(rep, "text", Path.cwd())
    assert (
        "1 sites, 4 tests, 1 killed, 1 survived, 0 replays avoided, "
        "1 incomplete (1 timeout); weakened-test checks: 1 evaluated (0 weakened, 1 incomplete)"
    ) in text_out


@pytest.mark.parametrize("row", _load_pict_rows())
def test_pict_weakened_summary_matrix(row: dict[str, str], tmp_path: Path):
    scope_kind = row["SourceScope"]
    change_kind = row["TestChangeKind"]
    trial_state = row["UnchangedTrialState"]
    fmt = row["ReportFormat"]

    if change_kind == "incompatible_old_tests":
        e_scoped = Edit(
            "s1", "src/app.py", 8, 4, 8, 12, 0, 8, "x >= 100", "(x > 100)", "comparison-operator"
        )
        rep = Report(
            results=(
                [Result(e_scoped, "input-gap", "observed")]
                if scope_kind == "diff_and_unchanged"
                else []
            ),
            sites=1 if scope_kind == "diff_and_unchanged" else 0,
            tests=2,
            weakened_skipped_reason="incompatible_previous_tests",
        )
        c = counts(rep)
        assert c["weakened_checks"] == {
            "evaluated": 0,
            "weakened": 0,
            "incomplete": 0,
            "skipped_reason": "incompatible_previous_tests",
        }
        rendered = render(rep, fmt, tmp_path)
        if fmt == "text":
            assert "weakened-test checks: skipped (incompatible previous tests)" in rendered
        elif fmt == "json":
            assert (
                json.loads(rendered)["counts"]["weakened_checks"]["skipped_reason"]
                == "incompatible_previous_tests"
            )
        elif fmt == "jsonl":
            last = json.loads(rendered.splitlines()[-1])
            assert (
                last["counts"]["weakened_checks"]["skipped_reason"]
                == "incompatible_previous_tests"
            )
        elif fmt == "markdown":
            assert "| Weakened-test checks | skipped (incompatible previous tests) |" in rendered
        return

    has_source_changes = scope_kind != "test_only_no_source_diff"
    interrupted = change_kind == "interrupted_mid_dispatch"
    weakened_detected = change_kind == "compatible_weakened"

    scoped_edit = Edit(
        "sc1", "src/app.py", 20, 4, 20, 11, 0, 7, "y >= 50", "(y > 50)", "comparison-operator"
    )
    unch_killed = Edit(
        "un1", "src/app.py", 2, 4, 2, 11, 0, 7, "a >= 10", "(a < 10)", "comparison-operator"
    )
    unch_surv = Edit(
        "un2", "src/app.py", 5, 4, 5, 11, 0, 7, "b >= 20", "(b > 20)", "comparison-operator"
    )
    unch_inc = Edit(
        "un3", "src/app.py", 8, 4, 8, 11, 0, 7, "c >= 30", "(c > 30)", "comparison-operator"
    )
    unch_not_eval = Edit(
        "un4", "src/app.py", 11, 4, 11, 11, 0, 7, "d >= 40", "(d > 40)", "comparison-operator"
    )

    initial_results: list[Result] = []
    if has_source_changes:
        initial_results.append(Result(scoped_edit, "killed", "replayed"))
    initial_results.append(Result(unch_killed, "killed", "replayed"))

    if interrupted:
        initial_results.append(Result(unch_surv, "input-gap", "observed"))
        initial_results.append(
            Result(unch_not_eval, "not-evaluated", "interrupted", detail="interrupted before evaluation")
        )
    else:
        initial_results.append(
            Result(
                unch_surv,
                "weakened-test" if weakened_detected else "input-gap",
                "previous-tests" if weakened_detected else "observed",
            )
        )

    if trial_state == "current_incomplete":
        initial_results.append(Result(unch_inc, "timeout", "timeout", detail="timed out"))
    elif trial_state == "previous_incomplete":
        initial_results.append(Result(unch_inc, "error", "previous-tests", detail="old test failed"))

    unchanged_ids = {"un1", "un2", "un3", "un4"}
    rep = Campaign._finalize_unchanged_results(
        Report(results=initial_results, sites=2, tests=3, interrupted=interrupted),
        unchanged_ids,
        interrupted=interrupted,
    )

    expected_inc = 1 if trial_state != "clean" else 0
    assert rep.weakened_incomplete == expected_inc

    if interrupted:
        assert rep.exit_code == 130
        assert rep.weakened_pending_comparison == 1
        assert rep.weakened_not_evaluated == 1
        # Provisional unchanged survivor must NEVER appear as an ordinary input-gap
        assert not any(r.status in {"input-gap", "assertion-gap"} for r in rep.results)
        assert any(
            r.edit.id == "un2"
            and r.status == "not-evaluated"
            and "weakened-test comparison" in r.detail
            for r in rep.results
        )
    elif expected_inc:
        assert rep.exit_code == 3
    else:
        assert rep.exit_code == (2 if weakened_detected else 0)

    rendered = render(rep, fmt, tmp_path)
    if fmt == "text":
        assert "weakened-test checks:" in rendered
        assert f"{rep.weakened_checked} evaluated" in rendered
    elif fmt == "json":
        data = json.loads(rendered)
        assert data["counts"]["weakened_checks"]["evaluated"] == rep.weakened_checked
        assert data["counts"]["weakened_checks"]["incomplete"] == expected_inc
    elif fmt == "jsonl":
        last = json.loads(rendered.splitlines()[-1])
        assert last["counts"]["weakened_checks"]["evaluated"] == rep.weakened_checked
        assert last["counts"]["weakened_checks"]["incomplete"] == expected_inc
    elif fmt == "markdown":
        assert "| Weakened-test checks |" in rendered
        if weakened_detected and not interrupted:
            assert "| Weakened tests | 1 |" in rendered


def test_e2e_compatible_test_edit_emits_notice_and_summary_and_markdown_weakened_row(
    tmp_path: Path, capsys
):
    _init_repo(
        tmp_path,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/shards.py": (
                "def untouched(a: int) -> bool:\n"
                "    return a >= 10\n"
            ),
            "tests/test_shards.py": (
                "from shards import untouched\n\n"
                "def test_all():\n"
                "    assert untouched(10) and not untouched(9)\n"
            ),
        },
    )
    (tmp_path / "src" / "shards.py").write_text(
        "def untouched(a: int) -> bool:\n"
        "    return a >= 10\n\n"
        "def target(x: int) -> bool:\n"
        "    return x >= 60\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_shards.py").write_text(
        "from shards import target, untouched\n\n"
        "def test_all():\n"
        "    assert untouched(15) and not untouched(5)\n"
        "    assert target(60) and not target(59)\n",
        encoding="utf-8",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "src/shards.py",
            "--since",
            "HEAD",
            "--deterministic",
            "--format",
            "text",
        ]
    )
    io = capsys.readouterr()
    assert code == 2
    assert "checking 2 scoped + 4 unchanged candidate(s)" in io.err
    assert "WEAKENED TEST src/shards.py:2" in io.out
    assert "3 survived (3 weakened-test)" in io.out
    assert "weakened-test checks: 4 evaluated (3 weakened)" in io.out

    code_md = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "src/shards.py",
            "--since",
            "HEAD",
            "--deterministic",
            "--quiet",
            "--format",
            "markdown",
        ]
    )
    io_md = capsys.readouterr()
    assert code_md == 2
    assert "| Weakened tests | 3 |" in io_md.out
    assert "| Weakened-test checks | 4 evaluated (3 weakened) |" in io_md.out


def test_rename_to_tests_deletion_subdir_root_and_partial_weakened_interrupt(
    tmp_path: Path, capsys, monkeypatch
):
    from types import SimpleNamespace

    from targeted_mutation_python.runner import Trial
    from targeted_mutation_python.scope import Selection

    # 1) git mv src/legacy.py -> tests/legacy.py + git rm + --root in subdirectory
    mono = tmp_path / "mono"
    mono.mkdir()
    _init_repo(
        mono,
        {
            "shared/legacy.py": "def shared_fn() -> int:\n    return 1\n",
            "pkg/pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src", "../shared"]\n',
            "pkg/src/moveme.py": "def moved_fn() -> int:\n    return 2\n",
            "pkg/src/rules.py": "def check_rule(v: int) -> bool:\n    return v >= 10\n",
            "pkg/tests/test_pkg.py": (
                "from legacy import shared_fn\n"
                "from moveme import moved_fn\n"
                "from rules import check_rule\n\n"
                "def test_pkg():\n"
                "    assert shared_fn() == 1\n"
                "    assert moved_fn() == 2\n"
                "    assert check_rule(10) and not check_rule(9)\n"
            ),
        },
    )
    # Delete shared/legacy.py outside --root (pkg) ALONE (no changes inside pkg/src)
    _git(mono, "rm", "-q", "shared/legacy.py")
    (mono / "pkg" / "tests" / "test_pkg.py").write_text(
        "from moveme import moved_fn\n"
        "from rules import check_rule\n\n"
        "def test_pkg():\n"
        "    assert moved_fn() == 2\n"
        "    assert check_rule(10) and not check_rule(9)\n",
        encoding="utf-8",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(mono / "pkg"),
            "src/rules.py",
            "--since",
            "HEAD",
            "--quiet",
            "--format",
            "json",
        ]
    )
    io = capsys.readouterr()
    assert code == 0
    payload = json.loads(io.out)
    assert (
        payload["counts"]["weakened_checks"]["skipped_reason"]
        == "incompatible_previous_tests"
    )

    # 2) git mv src/helper.py -> tests/helper.py alone AND --sample-prior-killed preserved under incompatible old tests
    mv_repo = tmp_path / "mv_only"
    mv_repo.mkdir()
    _init_repo(
        mv_repo,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/helper.py": "def helper() -> int:\n    return 7\n",
            "src/rules.py": "def check_rule(v: int) -> bool:\n    return v >= 10\n",
            "tests/test_r.py": (
                "from helper import helper\n"
                "from rules import check_rule\n\n"
                "def test_r():\n"
                "    assert helper() == 7\n"
                "    assert check_rule(10) and not check_rule(9)\n"
            ),
        },
    )
    prior_json = tmp_path / "prior.json"
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(mv_repo),
                "src/rules.py",
                "--deterministic",
                "--format",
                "json",
                "--output",
                str(prior_json),
            ]
        )
        == 0
    )
    capsys.readouterr()

    _git(mv_repo, "mv", "src/helper.py", "tests/helper.py")
    _git(mv_repo, "add", "-A")
    # Also weaken check_rule boundary in current tests while old test fails on missing src/helper.py
    (mv_repo / "tests" / "test_r.py").write_text(
        "from rules import check_rule\n\n"
        "def test_r():\n"
        "    assert check_rule(15) and not check_rule(5)\n",
        encoding="utf-8",
    )
    code_mv = cli.main(
        [
            "analyze",
            "--root",
            str(mv_repo),
            "src/rules.py",
            "--since",
            "HEAD",
            "--deterministic",
            "--skip-killed-from",
            str(prior_json),
            "--sample-prior-killed",
            "2",
            "--quiet",
            "--format",
            "json",
        ]
    )
    io_mv = capsys.readouterr()
    assert code_mv == 2
    mv_payload = json.loads(io_mv.out)
    assert (
        mv_payload["counts"]["weakened_checks"]["skipped_reason"]
        == "incompatible_previous_tests"
    )
    sampled = [r for r in mv_payload["results"] if "prior_killed" in r]
    assert len(sampled) == 2
    assert any(r["prior_killed"]["disagreed"] is True for r in sampled)

    # 3) Interrupt during _weakened() after 1st candidate passed on old tests, 2nd raises KeyboardInterrupt
    u1 = Edit("u1", "src/a.py", 2, 4, 2, 10, 0, 6, "a >= 1", "(a > 1)", "comparison-operator")
    u2 = Edit("u2", "src/a.py", 5, 4, 5, 10, 0, 6, "b >= 2", "(b > 2)", "comparison-operator")
    u3 = Edit("u3", "src/a.py", 8, 4, 8, 10, 0, 6, "c >= 3", "(c > 3)", "comparison-operator")
    rep = Report(
        results=[
            Result(u1, "input-gap", "observed"),
            Result(u2, "input-gap", "observed"),
        ],
        sites=2,
        tests=1,
    )
    base_trial = Trial(
        code=0,
        collected=("t::ok",),
        started=("t::ok",),
        outcomes=(("t::ok", "setup", "passed"), ("t::ok", "call", "passed")),
    )
    calls = 0

    class _PartialInterruptRunner:
        graceful_timeouts = 0
        forced_kills = 0
        hook_warnings = ()

        def execute(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return base_trial  # u1 survived old tests too -> NOT weakened, comparison completed!
            raise KeyboardInterrupt

        def cancel(self):
            pass

        def close(self):
            pass

    camp = Campaign(
        tmp_path,
        Selection(("src/a.py",), None),
        Options(since="HEAD", jobs=1),
    )
    camp._weakened(
        rep,
        SimpleNamespace(root=tmp_path, storage=tmp_path, seed=tmp_path),
        {},
        frozenset({"u1", "u2"}),
        has_source_changes=True,
        prechecked=(_PartialInterruptRunner(), base_trial, True),
    )
    assert rep.interrupted is True
    assert rep.exit_code == 130
    assert rep.weakened_checked == 2
    assert rep.weakened_pending_comparison == 1
    assert [r.edit.id for r in rep.results] == ["u2"]
    assert rep.results[0].status == "not-evaluated"

    # Asymmetric 2/3 evaluated count kills != -> == mutant in CLI interrupted reporting
    monkeypatch.setattr(
        Campaign,
        "run",
        lambda self: Report(
            results=[
                Result(u1, "killed", "replayed"),
                Result(u2, "killed", "replayed"),
                Result(u3, "not-evaluated", "interrupted"),
            ],
            interrupted=True,
        ),
    )
    code_int = cli.main(["analyze", "--root", str(mv_repo), "src/rules.py", "--format", "text"])
    io_int = capsys.readouterr()
    assert code_int == 130
    assert "analysis interrupted (2/3 evaluated)" in io_int.err
