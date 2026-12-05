"""Tests for initial ETA notices and unmatched --lines scope diagnostics."""

from __future__ import annotations

import csv
import json
import math
import subprocess
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import (
    Campaign,
    Options,
    format_duration,
    format_initial_eta_notice,
)
from targeted_mutation_python.scope import select

PICT_TSV = (
    Path(__file__).resolve().parent.parent
    / "verification"
    / "pict"
    / "initial-eta-and-scope.tsv"
)


def _pict_rows() -> list[dict[str, str]]:
    with PICT_TSV.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _make_project(tmp_path: Path, *, git_init: bool = False) -> Path:
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "src" / "a.py").write_text(
        "def qualifies(x: int) -> bool:\n"
        "    return x >= 5\n",
        encoding="utf-8",
    )
    (root / "src" / "b.py").write_text(
        "def limit(y: int) -> bool:\n"
        "    return y <= 10\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# demo\nline 2\n", encoding="utf-8")
    (root / "tests" / "test_app.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))\n"
        "from a import qualifies\n"
        "from b import limit\n"
        "\n"
        "def test_a():\n"
        "    assert qualifies(5)\n"
        "    assert not qualifies(4)\n"
        "\n"
        "def test_b():\n"
        "    assert limit(10)\n"
        "    assert not limit(11)\n",
        encoding="utf-8",
    )
    if git_init:
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"], cwd=root, check=True
        )
        subprocess.run(
            ["git", "config", "user.name", "Test User"], cwd=root, check=True
        )
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)
    return root


# ETA-1: format_duration boundaries and monotonicity
@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (-5.0, "0.00s"),
        (-0.0, "0.00s"),
        (math.nan, "0.00s"),
        (math.inf, "0.00s"),
        (-math.inf, "0.00s"),
        (0.0, "0.00s"),
        (0.04, "0.04s"),
        (2.5, "2.50s"),
        (9.994, "9.99s"),
        (9.995, "10.0s"),
        (59.94, "59.9s"),
        (59.95, "1m 00s"),
        (125.0, "2m 05s"),
        (3599.4, "59m 59s"),
        (3599.5, "1h 00m 00s"),
        (3661.0, "1h 01m 01s"),
    ],
)
def test_format_duration_boundaries(seconds: float, expected: str):
    assert format_duration(seconds) == expected


# ETA-2: format_initial_eta_notice formula and edge cases
def test_format_initial_eta_notice_calculations():
    assert format_initial_eta_notice(0, 2.0, 1) is None
    assert format_initial_eta_notice(-3, 2.0, 2) is None

    # 1 candidate with 4 jobs still takes 1 wave (= 1 * baseline, not 0.25 * baseline)
    one_msg = format_initial_eta_notice(1, 10.0, 4)
    assert one_msg == (
        "evaluating 1 candidate(s) (baseline 10.0s, jobs 4; est. ~10.0s)"
    )
    assert "up to" not in one_msg

    # 5 candidates with 4 jobs => ceil(5 / 4) = 2 waves => 20.0s
    multi_msg = format_initial_eta_notice(5, 10.0, 4)
    assert multi_msg == (
        "evaluating 5 candidate(s) (baseline 10.0s, jobs 4; est. ~20.0s)"
    )

    # Resumed count included when > 0
    resumed_msg = format_initial_eta_notice(3, 25.0, 2, resumed=4)
    assert resumed_msg == (
        "evaluating 3 candidate(s) "
        "(baseline 25.0s, jobs 2, 4 resumed from checkpoint; est. ~50.0s)"
    )

    # Defensive clamping for non-positive jobs and non-finite baseline
    clamped = format_initial_eta_notice(2, math.nan, 0)
    assert clamped == (
        "evaluating 2 candidate(s) (baseline 0.00s, jobs 1; est. ~0.00s)"
    )


# ETA-3: CLI and Campaign emit initial ETA notice (respecting --quiet, --list, checkpoint)
def test_cli_emits_initial_eta_and_respects_quiet_and_list(tmp_path: Path, capsys):
    root = _make_project(tmp_path)

    # --list must NOT emit ETA
    code_list = cli.main(["analyze", "--root", str(root), "src/a.py", "--list"])
    assert code_list == 0
    err_list = capsys.readouterr().err
    assert "evaluating " not in err_list

    # Normal run emits ETA to stderr
    code_run = cli.main(
        ["analyze", "--root", str(root), "src/a.py", "-j", "2", "--format", "json"]
    )
    assert code_run == 0
    captured = capsys.readouterr()
    assert "targeted-mutation-python: evaluating " in captured.err
    assert "jobs 2; est. ~" in captured.err
    assert "up to" not in captured.err
    payload = json.loads(captured.out)
    assert len(payload["results"]) > 0

    # Quiet run suppresses ETA
    code_quiet = cli.main(
        ["analyze", "--root", str(root), "src/a.py", "-q", "--format", "json"]
    )
    assert code_quiet == 0
    err_quiet = capsys.readouterr().err
    assert "evaluating " not in err_quiet


def test_checkpoint_full_resume_omits_eta_and_partial_resume_reports_pending(
    tmp_path: Path, capsys
):
    root = _make_project(tmp_path)
    ckpt = tmp_path / "ckpt.jsonl"

    # First run populates checkpoint
    code1 = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "src/a.py",
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
        ]
    )
    assert code1 == 0
    err1 = capsys.readouterr().err
    assert "evaluating " in err1

    # Full resume: 0 pending candidates -> no ETA notice
    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "src/a.py",
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
        ]
    )
    assert code2 == 0
    err2 = capsys.readouterr().err
    assert "evaluating " not in err2

    # Partial resume: remove last record line from checkpoint
    lines = ckpt.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 3  # header + >=2 records
    ckpt.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    code3 = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "src/a.py",
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
        ]
    )
    assert code3 == 0
    err3 = capsys.readouterr().err
    assert "evaluating 1 candidate(s)" in err3
    assert "resumed from checkpoint" in err3


def test_eta_emitted_before_first_candidate_evaluation(tmp_path: Path, monkeypatch):
    root = _make_project(tmp_path)
    events: list[str] = []
    original_evaluate = Campaign._evaluate

    def _spy_evaluate(self, *args, **kwargs):
        events.append("evaluate")
        return original_evaluate(self, *args, **kwargs)

    monkeypatch.setattr(Campaign, "_evaluate", _spy_evaluate)
    selection = select(root, ["src/a.py"], [])
    campaign = Campaign(
        root,
        selection,
        Options(jobs=1, quiet=False),
        notice=lambda msg: events.append(f"notice:{msg}"),
    )
    report = campaign.run()
    assert report.exit_code == 0
    eta_indices = [
        idx for idx, ev in enumerate(events) if ev.startswith("notice:evaluating ")
    ]
    eval_indices = [idx for idx, ev in enumerate(events) if ev == "evaluate"]
    assert len(eta_indices) == 1
    assert eval_indices
    assert eta_indices[0] < eval_indices[0]


def test_sampled_prior_killed_bypassing_checkpoint_counted_as_pending(
    tmp_path: Path, capsys
):
    root = _make_project(tmp_path)
    prior_report = tmp_path / "prior.json"
    ckpt = tmp_path / "ckpt.jsonl"

    # First run generates prior killed report for src/a.py only
    code1 = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "src/a.py",
            "--format",
            "json",
            "--output",
            str(prior_report),
        ]
    )
    assert code1 == 0
    capsys.readouterr()

    # Second run analyzes both src/a.py and src/b.py with --skip-killed-from + --sample-prior-killed 1 + --checkpoint:
    # src/b.py candidates get stored in checkpoint; the 1 sampled src/a.py candidate bypasses checkpoint.
    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "src",
            "--checkpoint",
            str(ckpt),
            "--skip-killed-from",
            str(prior_report),
            "--sample-prior-killed",
            "1",
            "--format",
            "json",
        ]
    )
    assert code2 == 0
    out2 = json.loads(capsys.readouterr().out)
    sampled_ids = [r["id"] for r in out2["results"] if r.get("prior_killed")]
    assert len(sampled_ids) == 1
    expected_resumed = len(out2["results"]) - len(sampled_ids)
    assert expected_resumed > 0

    # Even if the sampled ID is present in checkpoint.records, it must still bypass
    # checkpoint and be counted as pending (not resumed) in the initial ETA notice.
    with ckpt.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": sampled_ids[0],
                    "result": {
                        "status": "killed",
                        "evidence": "source-replay",
                        "detail": "",
                        "witness": None,
                        "has_sample": False,
                        "test": None,
                    },
                }
            )
            + "\n"
        )

    code3 = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "src",
            "--checkpoint",
            str(ckpt),
            "--skip-killed-from",
            str(prior_report),
            "--sample-prior-killed",
            "1",
            "--format",
            "json",
        ]
    )
    assert code3 == 0
    err3 = capsys.readouterr().err
    assert "targeted-mutation-python: evaluating 1 candidate(s)" in err3
    assert f", {expected_resumed} resumed from checkpoint" in err3


# SCOPE-1: --lines non-.py file fails even when positional paths are supplied
def test_lines_non_py_file_with_positional_paths_raises(tmp_path: Path, capsys):
    root = _make_project(tmp_path)

    with pytest.raises(ValueError, match=r"expected a \.py file: README\.md"):
        select(root, ["src"], ["README.md:1"])

    code = cli.main(["analyze", "--root", str(root), "src", "--lines", "README.md:1"])
    assert code == 1
    assert "expected a .py file: README.md" in capsys.readouterr().err


# SCOPE-2: unmatched --lines paths raise ValueError and exit 1 regardless of --fail-on-empty
def test_unmatched_lines_paths_error_immediately(tmp_path: Path, capsys):
    root = _make_project(tmp_path)

    # Disjoint positional path and --lines
    with pytest.raises(
        ValueError,
        match=r"--lines path\(s\) did not match any selected source file: src/b\.py",
    ):
        select(root, ["src/a.py"], ["src/b.py:2"])

    code_disjoint = cli.main(
        ["analyze", "--root", str(root), "src/a.py", "--lines", "src/b.py:2"]
    )
    assert code_disjoint == 1
    assert "did not match any selected source file: src/b.py" in capsys.readouterr().err

    # --lines excluded by --exclude
    with pytest.raises(
        ValueError,
        match=r"--lines path\(s\) did not match any selected source file: src/a\.py",
    ):
        select(root, [], ["src/a.py:2"], exclude=("src/a.py",))

    code_excl = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "--lines",
            "src/a.py:2",
            "--exclude",
            "src/a.py",
        ]
    )
    assert code_excl == 1
    assert "did not match any selected source file: src/a.py" in capsys.readouterr().err

    # Partial mismatch: one --lines matches, another is excluded -> still errors
    with pytest.raises(
        ValueError,
        match=r"--lines path\(s\) did not match any selected source file: src/b\.py",
    ):
        select(root, ["src"], ["src/a.py:2", "src/b.py:2"], exclude=("*b.py",))

    # --lines targeting a test file while positional path is project root
    with pytest.raises(
        ValueError,
        match=r"--lines path\(s\) did not match any selected source file: tests/test_app\.py",
    ):
        select(root, ["."], ["tests/test_app.py:1"])


# SCOPE-3: --since empty diff with valid --lines stays exit 0 (exit 1 only with --fail-on-empty)
def test_since_empty_diff_with_valid_lines_remains_zero_exit(tmp_path: Path, capsys):
    root = _make_project(tmp_path, git_init=True)

    selection = select(root, ["src"], ["src/a.py:2"], since="HEAD")
    assert selection.lines == {"src/a.py": ()}
    assert "src/a.py" in (selection.all_paths or ())

    code_ok = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "src",
            "--lines",
            "src/a.py:2",
            "--since",
            "HEAD",
            "--format",
            "json",
        ]
    )
    assert code_ok == 0
    out_ok = json.loads(capsys.readouterr().out)
    assert out_ok["results"] == []

    code_fail = cli.main(
        [
            "analyze",
            "--root",
            str(root),
            "src",
            "--lines",
            "src/a.py:2",
            "--since",
            "HEAD",
            "--fail-on-empty",
            "--format",
            "json",
        ]
    )
    assert code_fail == 1
    capsys.readouterr()


# PICT-1: Execute all 16 generated PICT rows
@pytest.mark.parametrize("row", _pict_rows())
def test_pict_initial_eta_and_scope_matrix(row: dict[str, str], tmp_path: Path, capsys):
    feature = row["Feature"]
    quiet = row["Quiet"] == "true"
    parallelism = row["Parallelism"]
    ckpt_state = row["CheckpointState"]
    scope_cond = row["ScopeCondition"]

    if feature == "initial_eta":
        root = _make_project(tmp_path)
        jobs = 2 if parallelism == "multi" else 1
        ckpt = tmp_path / "pict-ckpt.jsonl"
        if ckpt_state in {"partial_resume", "all_resumed"}:
            code_seed = cli.main(
                [
                    "analyze",
                    "--root",
                    str(root),
                    "src/a.py",
                    "--checkpoint",
                    str(ckpt),
                    "-q",
                ]
            )
            assert code_seed == 0
            capsys.readouterr()
            if ckpt_state == "partial_resume":
                lines = ckpt.read_text(encoding="utf-8").splitlines()
                ckpt.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

        notices: list[str] = []
        selection = select(root, ["src/a.py"], [])
        campaign = Campaign(
            root,
            selection,
            Options(
                jobs=jobs,
                quiet=quiet,
                checkpoint=ckpt if ckpt_state != "none" else None,
            ),
            notice=notices.append,
        )
        report = campaign.run()
        assert report.exit_code == 0
        eta_notices = [n for n in notices if n.startswith("evaluating ")]
        if quiet or ckpt_state == "all_resumed":
            assert eta_notices == []
        else:
            assert len(eta_notices) == 1
            assert f"jobs {jobs}" in eta_notices[0]
            if ckpt_state == "partial_resume":
                assert "resumed from checkpoint" in eta_notices[0]
    else:
        root = _make_project(tmp_path, git_init=(scope_cond == "since_empty_diff"))
        args = ["analyze", "--root", str(root)]
        if quiet:
            args.append("-q")
        if scope_cond == "matched":
            args.extend(["src", "--lines", "src/a.py:2", "--list"])
            code = cli.main(args)
            assert code == 0
            capsys.readouterr()
        elif scope_cond == "unmatched_entries_disjoint":
            args.extend(["src/a.py", "--lines", "src/b.py:2", "--list"])
            code = cli.main(args)
            assert code == 1
            assert "did not match any selected source file" in capsys.readouterr().err
        elif scope_cond == "unmatched_excluded":
            args.extend(["--lines", "src/a.py:2", "--exclude", "src/a.py", "--list"])
            code = cli.main(args)
            assert code == 1
            assert "did not match any selected source file" in capsys.readouterr().err
        elif scope_cond == "non_py_with_entries":
            args.extend(["src", "--lines", "README.md:1", "--list"])
            code = cli.main(args)
            assert code == 1
            assert "expected a .py file" in capsys.readouterr().err
        elif scope_cond == "since_empty_diff":
            args.extend(["src", "--lines", "src/a.py:2", "--since", "HEAD", "--list"])
            code = cli.main(args)
            assert code == 0
            capsys.readouterr()
        else:
            pytest.fail(f"unexpected scope condition: {scope_cond}")
