"""Tests for v0.5.0 cross-language dogfooding feedback improvements."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import BaselineError, Campaign, Options
from targeted_mutation_python.runner import Trial, describe_signature_diff
from targeted_mutation_python.scope import select


def _write_project(
    root: Path, src_code: str, test_code: str, extra_toml: str = ""
) -> None:
    (root / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\npythonpath = ['src']\n" + extra_toml,
        encoding="utf-8",
    )
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "app.py").write_text(src_code, encoding="utf-8")
    (root / "test_app.py").write_text(test_code, encoding="utf-8")


# DF50-1: instrumented baseline diagnostics (signature diff + timing)
def test_describe_signature_diff_covers_collected_order_and_outcomes():
    base = Trial(
        code=0,
        collected=("t.py::a", "t.py::b", "t.py::c"),
        started=("t.py::a", "t.py::b", "t.py::c"),
        outcomes=(
            ("t.py::a", "setup", "passed"),
            ("t.py::a", "call", "passed"),
            ("t.py::b", "setup", "passed"),
            ("t.py::b", "call", "passed"),
            ("t.py::c", "setup", "passed"),
            ("t.py::c", "call", "passed"),
        ),
    )
    # Collected set difference with overflow (+N more)
    extra = Trial(
        code=0,
        collected=("t.py::a", "t.py::x1", "t.py::x2", "t.py::x3"),
        started=("t.py::a", "t.py::x1", "t.py::x2", "t.py::x3"),
        outcomes=(),
    )
    diff = describe_signature_diff(extra, base, limit=2)
    assert diff is not None
    assert diff["kind"] == "collected"
    assert diff["added"] == ["t.py::x1", "t.py::x2"]
    assert diff["added_total"] == 3
    assert diff["missing"] == ["t.py::b", "t.py::c"]
    assert diff["missing_total"] == 2
    assert "(+1 more)" in diff["summary"]

    # Execution order divergence
    reordered = Trial(
        code=0,
        collected=base.collected,
        started=("t.py::a", "t.py::c", "t.py::b"),
        outcomes=base.outcomes,
    )
    order_diff = describe_signature_diff(reordered, base)
    assert order_diff is not None
    assert order_diff["kind"] == "started-order"
    assert order_diff["position"] == 2
    assert order_diff["expected"] == "t.py::b"
    assert order_diff["got"] == "t.py::c"

    # Outcomes difference
    outcome_changed = Trial(
        code=0,
        collected=base.collected,
        started=base.started,
        outcomes=(
            ("t.py::a", "setup", "passed"),
            ("t.py::a", "call", "passed"),
            ("t.py::b", "setup", "passed"),
            ("t.py::b", "call", "skipped"),
            ("t.py::c", "setup", "passed"),
            ("t.py::c", "call", "passed"),
        ),
    )
    out_diff = describe_signature_diff(outcome_changed, base)
    assert out_diff is not None
    assert out_diff["kind"] == "outcomes"
    assert out_diff["differences"][0]["nodeid"] == "t.py::b"
    assert out_diff["differences"][0]["trial"] == "skipped"

    # Outcomes reordered with identical (nodeid, phase) -> outcome map
    reordered_outcomes = Trial(
        code=0,
        collected=base.collected,
        started=base.started,
        outcomes=(
            ("t.py::b", "setup", "passed"),
            ("t.py::a", "setup", "passed"),
            ("t.py::a", "call", "passed"),
            ("t.py::b", "call", "passed"),
            ("t.py::c", "setup", "passed"),
            ("t.py::c", "call", "passed"),
        ),
    )
    out_order_diff = describe_signature_diff(reordered_outcomes, base)
    assert out_order_diff is not None
    assert out_order_diff["kind"] == "outcomes-order"
    assert out_order_diff["position"] == 1

    # Collected duplicates difference
    dup_collected = Trial(
        code=0,
        collected=("t.py::a", "t.py::a", "t.py::b", "t.py::c"),
        started=("t.py::a", "t.py::a", "t.py::b", "t.py::c"),
        outcomes=base.outcomes,
    )
    dup_diff = describe_signature_diff(dup_collected, base)
    assert dup_diff is not None
    assert dup_diff["kind"] == "collected-duplicates"
    assert dup_diff["differences"] == [{"nodeid": "t.py::a", "baseline": 1, "trial": 2}]
    assert "t.py::a: 1 -> 2" in dup_diff["summary"]


def test_baseline_error_preserves_raw_signature_diff_in_json_but_cleans_text():
    raw_id = "t.py::test_\x1b[31mred\x1b[0m"
    base = Trial(code=0, collected=(raw_id,), started=(raw_id,), outcomes=())
    probe = Trial(code=0, collected=(), started=(), outcomes=())
    sig_diff = describe_signature_diff(probe, base)
    err = BaselineError(
        "instrumented",
        f"instrumented pytest baseline differed ({sig_diff['summary']})",
        probe,
        signature_diff=sig_diff,
    )
    payload = err.to_dict()["error"]
    assert payload["signature_diff"]["missing"] == [raw_id]
    text = "\n".join(err.format_lines())
    assert "\x1b" not in text
    assert "t.py::test_red" in text


def test_baseline_error_includes_signature_diff_and_timing_in_json_and_text():
    base = Trial(
        code=0,
        collected=("t.py::test_a", "t.py::test_b"),
        started=("t.py::test_a", "t.py::test_b"),
        outcomes=(),
    )
    probe = Trial(
        code=0,
        collected=("t.py::test_a",),
        started=("t.py::test_a",),
        outcomes=(),
    )
    sig_diff = describe_signature_diff(probe, base)
    err = BaselineError(
        "instrumented",
        f"instrumented pytest baseline differed ({sig_diff['summary']})",
        probe,
        signature_diff=sig_diff,
        elapsed_seconds=12.345,
        timeout_seconds=30.0,
        ordinary_elapsed_seconds=10.5,
    )
    payload = err.to_dict()["error"]
    assert payload["kind"] == "instrumented-baseline-failed"
    assert payload["elapsed_seconds"] == 12.345
    assert payload["timeout_seconds"] == 30.0
    assert payload["ordinary_elapsed_seconds"] == 10.5
    assert payload["signature_diff"]["kind"] == "collected"
    assert payload["signature_diff"]["missing"] == ["t.py::test_b"]

    text = "\n".join(err.format_lines())
    assert "test difference: missing t.py::test_b" in text
    assert "timing: instrumented 12.35s (ordinary 10.50s, timeout 30s)" in text


def test_instrumented_baseline_mismatch_emits_json_and_diff_via_cli(
    tmp_path, capsys, monkeypatch
):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_a():\n    assert f(5)\ndef test_b():\n    assert not f(4)\n",
    )
    from targeted_mutation_python.runner import Runner

    real_execute = Runner.execute

    def _patched_execute(self, *args, **kwargs):
        trial = real_execute(self, *args, **kwargs)
        if kwargs.get("observations"):
            return Trial(
                code=0,
                collected=("test_app.py::test_a",),
                started=("test_app.py::test_a",),
                outcomes=(
                    ("test_app.py::test_a", "setup", "passed"),
                    ("test_app.py::test_a", "call", "passed"),
                ),
            )
        return trial

    monkeypatch.setattr(Runner, "execute", _patched_execute)
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--baseline-timeout",
            "45",
            "--format",
            "json",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["exit_code"] == 1
    assert payload["error"]["kind"] == "instrumented-baseline-failed"
    assert payload["error"]["signature_diff"]["missing"] == ["test_app.py::test_b"]
    assert payload["error"]["timeout_seconds"] == 45.0
    assert payload["error"]["elapsed_seconds"] >= 0.0
    assert payload["error"]["ordinary_elapsed_seconds"] >= 0.0
    assert "missing test_app.py::test_b" in captured.err
    assert "timing: instrumented" in captured.err


# DF50-2: runner-specific [tool.tmt.<runner>] tables & non-Linux forkserver fallback
def test_runner_specific_config_table_and_cli_override(tmp_path, monkeypatch):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
        extra_toml=(
            "\n[tool.tmt]\n"
            "exclude = ['ignored.py']\n"
            "jobs = 1\n"
            "timeout = 15\n"
            "\n[tool.tmt.spawn]\n"
            "jobs = 2\n"
            "timeout = 25\n"
            "\n[tool.tmt.forkserver]\n"
            "jobs = 4\n"
            "timeout = 10\n"
        ),
    )
    parser = cli.analysis_parser()
    cfg = cli.load_project_config(tmp_path)

    # Default runner is spawn -> [tool.tmt.spawn] overrides common jobs/timeout, preserves exclude
    opts = parser.parse_intermixed_args([])
    cli.apply_project_config(opts, cfg, [])
    assert opts.runner == "spawn"
    assert opts.exclude == ["ignored.py"]
    assert opts.jobs == 2
    assert opts.timeout == 25.0

    # CLI explicit flag overrides runner-specific table (both --jobs and -j3)
    opts_cli = parser.parse_intermixed_args(["--jobs", "3"])
    cli.apply_project_config(opts_cli, cfg, ["--jobs", "3"])
    assert opts_cli.jobs == 3
    assert opts_cli.timeout == 25.0

    opts_short = parser.parse_intermixed_args(["-j3"])
    cli.apply_project_config(opts_short, cfg, ["-j3"])
    assert opts_short.jobs == 3
    assert opts_short.timeout == 25.0

    opts_bundled = parser.parse_intermixed_args(["-qj3"])
    cli.apply_project_config(opts_bundled, cfg, ["-qj3"])
    assert opts_bundled.quiet is True
    assert opts_bundled.jobs == 3

    # Abbreviated long options like --job=3 must be rejected at parse time
    with pytest.raises(SystemExit):
        parser.parse_intermixed_args(["--job=3"])

    # Simulated Linux with --runner forkserver -> [tool.tmt.forkserver] applies
    monkeypatch.setattr(cli, "forkserver_supported", lambda: True)
    opts_fs = parser.parse_intermixed_args(["--runner", "forkserver"])
    cli.apply_project_config(opts_fs, cfg, ["--runner", "forkserver"])
    assert opts_fs.runner == "forkserver"
    assert opts_fs.jobs == 4
    assert opts_fs.timeout == 10.0


def test_config_forkserver_falls_back_on_non_linux_but_cli_errors(
    tmp_path, capsys, monkeypatch
):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
        extra_toml=(
            "\n[tool.tmt]\n"
            "runner = 'forkserver'\n"
            "jobs = 4\n"
            "\n[tool.tmt.spawn]\n"
            "jobs = 2\n"
        ),
    )
    monkeypatch.setattr(cli, "forkserver_supported", lambda: False)

    # From pyproject.toml: warns and falls back to spawn (and runs successfully)
    code = cli.main(["analyze", "--root", str(tmp_path), "--format", "json"])
    assert code == 0
    captured = capsys.readouterr()
    assert "falling back to 'spawn'" in captured.err
    payload = json.loads(captured.out)
    assert payload["counts"]["killed"] >= 1

    # Explicit CLI --runner forkserver on non-Linux: still errors with exit 1
    code_err = cli.main(
        ["analyze", "--root", str(tmp_path), "--runner", "forkserver"]
    )
    assert code_err == 1
    assert "supported on Linux only" in capsys.readouterr().err


# DF50-3: --after-failed-trial hook
def test_after_failed_trial_runs_on_killed_and_not_survived(tmp_path, capsys):
    marker = tmp_path / "failed_hook.log"
    hook_script = tmp_path / "reset_db.py"
    hook_script.write_text(
        "import os\n"
        "print('RESET_STDOUT_NOISE')\n"
        f"with open({str(marker)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(f\"{os.environ.get('TMT_FAILED_TRIAL_REASON', '')}:{os.environ.get('TMT_FAILED_TRIAL_STATUS', '')}\\n\")\n",
        encoding="utf-8",
    )
    # Survivor-only test: x >= 5 with only test f(10) -> mutant x >= 4 survives, x < 5 is killed
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--after-failed-trial",
            f"{sys.executable} {hook_script}",
            "--format",
            "json",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    killed_count = payload["counts"]["killed"]
    assert killed_count >= 1
    lines = marker.read_text(encoding="utf-8").splitlines()
    assert len(lines) == killed_count
    assert all(line == "failed:1" for line in lines)


def test_after_failed_trial_does_not_run_when_all_trials_pass(tmp_path, capsys):
    marker = tmp_path / "should_not_exist.log"
    hook_script = tmp_path / "reset_db.py"
    hook_script.write_text(
        f"open({str(marker)!r}, 'a', encoding='utf-8').write('ran\\n')\n",
        encoding="utf-8",
    )
    # Weak test: calls f(5) without asserting anything -> all mutations survive (code 0)
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    f(5)\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--after-failed-trial",
            f"{sys.executable} {hook_script}",
            "--format",
            "json",
        ]
    )
    assert code == 2
    _ = json.loads(capsys.readouterr().out)
    assert not marker.exists()


def test_after_failed_trial_does_not_run_on_baseline_failure(tmp_path, capsys):
    marker = tmp_path / "baseline_hook.log"
    hook_script = tmp_path / "reset_db.py"
    hook_script.write_text(
        f"open({str(marker)!r}, 'a', encoding='utf-8').write('ran\\n')\n",
        encoding="utf-8",
    )
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(4)\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--after-failed-trial",
            f"{sys.executable} {hook_script}",
            "--format",
            "json",
        ]
    )
    assert code == 1
    _ = capsys.readouterr()
    assert not marker.exists()


def test_after_failed_trial_failure_aborts_remaining_and_affects_checkpoint(
    tmp_path, capsys
):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
        extra_toml="\n[tool.tmt]\nafter_failed_trial = ['false']\n",
    )
    ckpt = tmp_path / "ckpt.jsonl"
    # First mutant is killed, hook fails -> remaining mutant is aborted as error (exit 3)
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
        ]
    )
    assert code == 3
    captured = capsys.readouterr()
    assert "after_failed_trial hook exited with code 1" in captured.err
    payload = json.loads(captured.out)
    assert payload["counts"]["killed"] == 1
    assert payload["counts"]["incomplete"] == 1
    assert any(
        r["status"] == "error" and "aborted after --after-failed-trial hook failed" in r.get("detail", "")
        for r in payload["results"]
    )

    # Re-run with the SAME hook reuses only the 1 completed verdict (not the aborted error)
    code_same = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
        ]
    )
    assert code_same == 0
    payload_same = json.loads(capsys.readouterr().out)
    assert payload_same["counts"]["resumed"] == 1

    # Re-run with a DIFFERENT --after-failed-trial must reject checkpoint identity
    code_diff = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--checkpoint",
            str(ckpt),
            "--after-failed-trial",
            "true",
            "--format",
            "json",
        ]
    )
    assert code_diff == 1
    assert "checkpoint" in capsys.readouterr().err.lower()


def test_after_failed_trial_rejects_empty_and_nul(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
    )
    assert (
        cli.main(["analyze", "--root", str(tmp_path), "--after-failed-trial", "   "])
        == 1
    )
    assert (
        cli.main(["analyze", "--root", str(tmp_path), "--after-failed-trial", "echo\x00x"])
        == 1
    )
    _ = capsys.readouterr()


# DF50-4: mutation trial timeout detail includes running test and completed count
def test_mutation_trial_timeout_reports_running_test_and_completed(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        (
            "import time\n"
            "from app import f\n"
            "def test_fast():\n"
            "    assert 1 + 1 == 2\n"
            "def test_slow_on_mutant():\n"
            "    if f(4):\n"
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
            "0.8",
            "--baseline-timeout",
            "30",
            "--kill-grace",
            "0.2",
            "--format",
            "json",
        ]
    )
    assert code == 3
    payload = json.loads(capsys.readouterr().out)
    timeouts = [r for r in payload["results"] if r["status"] == "timeout"]
    assert timeouts
    assert any("test_app.py::test_slow_on_mutant" in r.get("detail", "") for r in timeouts)
    assert any("completed 1/2 tests before timeout" in r.get("detail", "") for r in timeouts)


# DF50-5: --skip-killed-from (JSON and JSONL)
def test_skip_killed_from_json_and_jsonl_preserves_identities(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_unit():\n    assert f(5)\n",
    )
    unit_json = tmp_path / "unit.json"
    code1 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--format",
            "json",
            "--output",
            str(unit_json),
        ]
    )
    assert code1 == 2
    unit_payload = json.loads(unit_json.read_text(encoding="utf-8"))
    killed_in_unit = [r["id"] for r in unit_payload["results"] if r["status"] == "killed"]
    survived_in_unit = [
        r["id"] for r in unit_payload["results"] if r["status"] != "killed"
    ]
    assert killed_in_unit
    assert survived_in_unit

    # Second run skips killed IDs from JSON report
    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--skip-killed-from",
            str(unit_json),
            "--format",
            "json",
        ]
    )
    assert code2 == 2
    payload2 = json.loads(capsys.readouterr().out)
    counts2 = payload2["counts"]
    assert counts2["skipped_killed"] == len(killed_in_unit)
    assert counts2["mutants_run"] == counts2["killed"] + counts2["survived"]
    assert (
        counts2["survived"]
        == counts2["survivor_breakdown"]["reported"]
        + counts2["survivor_breakdown"]["suppressed"]
    )
    evaluated_ids = {r["id"] for r in payload2["results"]}
    assert evaluated_ids.isdisjoint(set(killed_in_unit))
    assert set(survived_in_unit).issubset(evaluated_ids)

    # Also test JSONL input format
    unit_jsonl = tmp_path / "unit.jsonl"
    code3 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--format",
            "jsonl",
            "--output",
            str(unit_jsonl),
        ]
    )
    assert code3 == 2
    code4 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--skip-killed-from",
            str(unit_jsonl),
            "--format",
            "json",
        ]
    )
    assert code4 == 2
    payload4 = json.loads(capsys.readouterr().out)
    assert payload4["counts"]["skipped_killed"] == len(killed_in_unit)


def test_skip_killed_from_all_killed_sets_empty_reason(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_all():\n    assert f(5)\n    assert not f(4)\n",
    )
    prior = tmp_path / "prior.json"
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--format",
                "json",
                "--output",
                str(prior),
            ]
        )
        == 0
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--skip-killed-from",
            str(prior),
            "--format",
            "json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["candidates"] == 0
    assert payload["counts"]["skipped_killed"] >= 1
    assert "already killed in --skip-killed-from" in payload["empty_reason"]


def test_skip_killed_from_rejects_invalid_file_and_path_collision(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
    )
    bad = tmp_path / "bad.json"
    bad.write_text("not json at all", encoding="utf-8")
    assert (
        cli.main(["analyze", "--root", str(tmp_path), "--skip-killed-from", str(bad)])
        == 1
    )
    bad_type_single = tmp_path / "bad_type_single.jsonl"
    bad_type_single.write_text('\n{"type": []}\n', encoding="utf-8")
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--skip-killed-from",
                str(bad_type_single),
            ]
        )
        == 1
    )
    assert f"{bad_type_single}:2" in capsys.readouterr().err
    bad_type_multi = tmp_path / "bad_type_multi.jsonl"
    bad_type_multi.write_text(
        '{"type": "summary"}\n{"type": {}}\n', encoding="utf-8"
    )
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--skip-killed-from",
                str(bad_type_multi),
            ]
        )
        == 1
    )
    assert f"{bad_type_multi}:2" in capsys.readouterr().err
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--skip-killed-from",
                str(bad),
                "--output",
                str(bad),
            ]
        )
        == 1
    )
    _ = capsys.readouterr()


# PICT combinatorial matrix for v0.5.0
PICT_PATH = (
    Path(__file__).resolve().parent.parent
    / "verification"
    / "pict"
    / "v050-dogfood.tsv"
)


def _load_pict_rows():
    with PICT_PATH.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


@pytest.mark.parametrize("row", _load_pict_rows())
def test_v050_pict_matrix(row, tmp_path, capsys, monkeypatch):
    baseline_diag = row["BaselineDiag"]
    config_runner = row["ConfigRunner"]
    failed_hook = row["FailedHook"]
    skip_killed = row["SkipKilled"]
    trial_result = row["TrialResult"]

    # 1. ConfigRunner verification
    parser = cli.analysis_parser()
    if config_runner == "default_spawn":
        opts = parser.parse_intermixed_args([])
        cli.apply_project_config(opts, {}, [])
        assert opts.runner == "spawn"
    elif config_runner == "toml_runner_table":
        opts = parser.parse_intermixed_args([])
        cli.apply_project_config(
            opts, {"jobs": 1, "spawn": {"jobs": 2, "timeout": 12}}, []
        )
        assert opts.runner == "spawn"
        assert opts.jobs == 2
        assert opts.timeout == 12.0
    elif config_runner == "toml_forkserver_nonlinux":
        monkeypatch.setattr(cli, "forkserver_supported", lambda: False)
        opts = parser.parse_intermixed_args([])
        cli.apply_project_config(
            opts, {"runner": "forkserver", "spawn": {"jobs": 2}}, []
        )
        assert opts.runner == "spawn"
        assert opts.jobs == 2
        assert "falling back to 'spawn'" in capsys.readouterr().err
    elif config_runner == "cli_override":
        opts = parser.parse_intermixed_args(["--jobs", "5"])
        cli.apply_project_config(opts, {"spawn": {"jobs": 2}}, ["--jobs", "5"])
        assert opts.jobs == 5

    # 2. BaselineDiag verification
    if baseline_diag != "pass":
        base = Trial(
            code=0,
            collected=("t.py::a", "t.py::b"),
            started=("t.py::a", "t.py::b"),
            outcomes=(
                ("t.py::a", "setup", "passed"),
                ("t.py::a", "call", "passed"),
                ("t.py::b", "setup", "passed"),
                ("t.py::b", "call", "passed"),
            ),
        )
        if baseline_diag == "instrumented_diff_tests":
            probe = Trial(code=0, collected=("t.py::a",), started=("t.py::a",))
            diff = describe_signature_diff(probe, base)
            err = BaselineError(
                "instrumented",
                f"instrumented pytest baseline differed ({diff['summary']})",
                probe,
                signature_diff=diff,
                elapsed_seconds=1.5,
                timeout_seconds=10.0,
                ordinary_elapsed_seconds=1.0,
            )
            d = err.to_dict()["error"]
            assert d["signature_diff"]["missing"] == ["t.py::b"]
            assert d["elapsed_seconds"] == 1.5
        elif baseline_diag == "instrumented_diff_order":
            probe = Trial(
                code=0,
                collected=base.collected,
                started=("t.py::b", "t.py::a"),
                outcomes=base.outcomes,
            )
            diff = describe_signature_diff(probe, base)
            err = BaselineError(
                "instrumented",
                f"instrumented pytest baseline differed ({diff['summary']})",
                probe,
                signature_diff=diff,
                elapsed_seconds=2.0,
                timeout_seconds=10.0,
                ordinary_elapsed_seconds=1.2,
            )
            assert err.to_dict()["error"]["signature_diff"]["kind"] == "started-order"
        elif baseline_diag == "instrumented_failed":
            probe = Trial(code=1, detail="boom")
            err = BaselineError(
                "instrumented",
                "instrumented pytest baseline did not pass",
                probe,
                elapsed_seconds=0.8,
                timeout_seconds=10.0,
                ordinary_elapsed_seconds=0.5,
            )
            assert err.to_dict()["error"]["message"] == "instrumented pytest baseline did not pass"
        elif baseline_diag == "instrumented_timeout":
            probe = Trial(
                timed_out=True,
                detail="timed out",
                baseline_progress={
                    "collected": 2,
                    "completed": 1,
                    "running": {"nodeid": "t.py::b", "elapsed_seconds": 9.5},
                    "file_timings": [],
                },
            )
            err = BaselineError(
                "instrumented",
                "instrumented pytest baseline timed out after 10s (increase with --baseline-timeout)",
                probe,
                elapsed_seconds=10.1,
                timeout_seconds=10.0,
                ordinary_elapsed_seconds=4.0,
            )
            assert err.to_dict()["error"]["timed_out_test"]["nodeid"] == "t.py::b"
        return

    # 3. SkipKilled verification (fast unit check via Campaign.list)
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
    )
    sel = select(tmp_path, [], [], None, ())
    all_listed = Campaign(tmp_path, sel, Options()).list()
    all_ids = [r.edit.id for r in all_listed.results]
    assert len(all_ids) >= 2
    if skip_killed == "json_partial":
        prior = tmp_path / "p.json"
        prior.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "results": [
                        {"id": all_ids[0], "status": "killed"},
                        {"id": all_ids[1], "status": "input-gap"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        skipped = cli.load_killed_ids([prior])
        assert skipped == frozenset({all_ids[0]})
        rep = Campaign(tmp_path, sel, Options(skip_killed_ids=skipped)).list()
        assert rep.skipped_killed == 1
        assert len(rep.results) == len(all_ids) - 1
    elif skip_killed == "jsonl_partial":
        prior = tmp_path / "p.jsonl"
        prior.write_text(
            json.dumps({"schema": 1, "type": "result", "id": all_ids[0], "status": "killed"})
            + "\n"
            + json.dumps({"schema": 1, "type": "summary", "exit_code": 0})
            + "\n",
            encoding="utf-8",
        )
        skipped = cli.load_killed_ids([prior])
        assert skipped == frozenset({all_ids[0]})
    elif skip_killed == "all_killed":
        prior = tmp_path / "p.json"
        prior.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "results": [{"id": fid, "status": "killed"} for fid in all_ids],
                }
            ),
            encoding="utf-8",
        )
        skipped = cli.load_killed_ids([prior])
        rep = Campaign(tmp_path, sel, Options(skip_killed_ids=skipped)).list()
        assert rep.skipped_killed == len(all_ids)
        assert not rep.results
        assert "already killed in --skip-killed-from" in (rep.empty_reason or "")
        return

    # 4. FailedHook + TrialResult verification
    if failed_hook != "none":
        from targeted_mutation_python.runner import Runner
        from targeted_mutation_python.workspace import Workspace

        ws = Workspace(tmp_path, tmp_path / ".ws")
        ws.prepare()
        marker = tmp_path / "hook_out.txt"
        if failed_hook == "cli_ok":
            cmd = f"{sys.executable} -c \"import os; open({str(marker)!r}, 'a').write(os.environ['TMT_FAILED_TRIAL_REASON'] + '\\n')\""
        elif failed_hook == "toml_list_ok":
            cmd = (
                sys.executable,
                "-c",
                f"import os; open({str(marker)!r}, 'a').write(os.environ['TMT_FAILED_TRIAL_REASON'] + '\\n')",
            )
        else:
            cmd = (sys.executable, "-c", "import sys; sys.exit(3)")
        runner = Runner(ws, 5.0, (), after_failed_trial=cmd)
        if trial_result == "killed":
            runner._run_failed_trial_hook("failed", 1)
        elif trial_result == "timeout_mid_test":
            runner._run_failed_trial_hook("timeout", -9)
        elif trial_result == "signal_crash":
            runner._run_failed_trial_hook("signal", -9)
        if trial_result == "survived":
            assert runner.failed_trial_hooks_run == 0
            assert not marker.exists()
        elif failed_hook == "hook_fail":
            assert runner.failed_trial_hooks_failed == 1
            assert any("after_failed_trial hook exited with code 3" in w for w in runner.hook_warnings)
        else:
            assert runner.failed_trial_hooks_run == 1
            assert marker.read_text(encoding="utf-8").strip() in {
                "failed",
                "timeout",
                "signal",
            }
