"""Tests for v0.4.0 cross-language dogfooding feedback improvements."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import BaselineError, Report, error_reason
from targeted_mutation_python.discovery import discover, load_source, proposals
from targeted_mutation_python.report import counts, render
from targeted_mutation_python.runner import (
    Trial,
    _parse_baseline_progress,
    warm_mismatch_reason,
)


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


# DF40-1: graceful_timeouts and forced_kills are always present in JSON/JSONL counts (even when 0)
def test_kill_grace_counters_always_present_when_zero(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
    )
    code = cli.main(["analyze", "--root", str(tmp_path), "--format", "json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["graceful_timeouts"] == 0
    assert payload["counts"]["forced_kills"] == 0

    code_jsonl = cli.main(["analyze", "--root", str(tmp_path), "--format", "jsonl"])
    assert code_jsonl == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    summary = next(row for row in rows if row["type"] == "summary")
    assert summary["counts"]["graceful_timeouts"] == 0
    assert summary["counts"]["forced_kills"] == 0


# DF40-2: --after-abnormal-exit / [tool.tmt].after_abnormal_exit
def test_after_abnormal_exit_runs_on_timeout_and_crash_not_normal(tmp_path, capsys):
    marker = tmp_path / "hook.log"
    hook_script = tmp_path / "reap.py"
    hook_script.write_text(
        "import os, pathlib\n"
        "print('HOOK_STDOUT_NOISE')\n"
        f"with open({str(marker)!r}, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(os.environ.get('TMT_ABNORMAL_EXIT_REASON', '') + '\\n')\n",
        encoding="utf-8",
    )

    # Normal run (killed + passed): hook must NOT run
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
    )
    code_ok = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--after-abnormal-exit",
            f"{sys.executable} {hook_script}",
            "--format",
            "json",
        ]
    )
    assert code_ok == 0
    _ = json.loads(capsys.readouterr().out)
    assert not marker.exists()

    # Timeout run: hook MUST run, and hook stdout must NOT corrupt JSON
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        (
            "import time\n"
            "from app import f\n"
            "def test_f():\n"
            "    if f(4):\n"
            "        time.sleep(5)\n"
            "    assert f(5)\n"
        ),
    )
    code_to = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--baseline-timeout",
            "30",
            "--timeout",
            "0.8",
            "--kill-grace",
            "0",
            "--after-abnormal-exit",
            f"{sys.executable} {hook_script}",
            "--format",
            "json",
        ]
    )
    assert code_to == 3
    out_to = capsys.readouterr().out
    assert "HOOK_STDOUT_NOISE" not in out_to
    payload = json.loads(out_to)
    assert payload["counts"]["forced_kills"] >= 1
    assert marker.exists()
    reasons = marker.read_text(encoding="utf-8").splitlines()
    assert "timeout" in reasons

    # Crash via os._exit(2) with [tool.tmt].after_abnormal_exit list form
    marker.unlink()
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        (
            "import os\n"
            "from app import f\n"
            "def test_f():\n"
            "    if f(4):\n"
            "        os._exit(2)\n"
            "    assert f(5)\n"
        ),
        extra_toml=(
            "\n[tool.tmt]\n"
            f"after_abnormal_exit = [{sys.executable!r}, {str(hook_script)!r}]\n"
        ),
    )
    code_crash = cli.main(
        ["analyze", "--root", str(tmp_path), "--format", "json"]
    )
    assert code_crash == 3
    _ = json.loads(capsys.readouterr().out)
    assert marker.exists()
    assert "exit" in marker.read_text(encoding="utf-8").splitlines()


# DF40-3: Hook failure warns without aborting, invalid config rejected, checkpoint unaffected
def test_after_abnormal_exit_failure_warns_and_validation(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        (
            "import os\n"
            "from app import f\n"
            "def test_f():\n"
            "    if f(4):\n"
            "        os._exit(2)\n"
            "    assert f(5)\n"
        ),
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--after-abnormal-exit",
            f"{sys.executable} -c 'import sys; sys.exit(7)'",
            "--format",
            "json",
        ]
    )
    assert code == 3
    captured = capsys.readouterr()
    _ = json.loads(captured.out)
    assert "after_abnormal_exit" in captured.err
    assert "7" in captured.err

    # Empty CLI value rejected
    bad_cli = cli.main(
        ["analyze", "--root", str(tmp_path), "--after-abnormal-exit", "   ", "--list"]
    )
    assert bad_cli == 1
    assert "--after-abnormal-exit" in capsys.readouterr().err

    # Invalid TOML value rejected
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
        extra_toml="\n[tool.tmt]\nafter_abnormal_exit = []\n",
    )
    bad_toml = cli.main(["analyze", "--root", str(tmp_path), "--list"])
    assert bad_toml == 1
    assert "after_abnormal_exit" in capsys.readouterr().err


# DF40-4: Baseline timeout progress diagnostic (timed_out_test and file_timings)
def test_baseline_timeout_reports_running_test_and_file_timings(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        (
            "import time\n"
            "from app import f\n"
            "def test_fast():\n"
            "    assert f(5)\n"
            "def test_hang():\n"
            "    time.sleep(10)\n"
            "    assert f(5)\n"
        ),
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--baseline-timeout",
            "1.5",
            "--kill-grace",
            "0",
            "--format",
            "json",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "timed out during: test_app.py::test_hang" in captured.err
    assert "completed 1/2 tests before timeout" in captured.err
    assert "test_app.py" in captured.err

    payload = json.loads(captured.out)
    err = payload["error"]
    assert err["collected_tests"] == 2
    assert err["completed_tests"] == 1
    assert err["timed_out_test"]["nodeid"] == "test_app.py::test_hang"
    assert err["timed_out_test"]["elapsed_seconds"] >= 0.0
    assert len(err["file_timings"]) == 1
    assert err["file_timings"][0]["file"] == "test_app.py"
    assert err["file_timings"][0]["tests"] == 1


# DF40-5: Structured logging extra={...} keys in string-literal:messages
def test_logging_extra_dict_keys_marked_as_message_literals(tmp_path):
    src_file = tmp_path / "mod.py"
    src_file.write_text(
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def run(err):\n"
        "    logger.error('failed', extra={'error': err, 'code': 'E001'})\n"
        "    other('keep', extra={'not_log_key': 'val'})\n",
        encoding="utf-8",
    )
    source = load_source(src_file, tmp_path)
    sites = discover(source, "full")
    edits = [e for s in sites for e in proposals(s)]
    msg_exprs = {e.expression for e in edits if e.rule == "string-literal" and e.message_literal}
    non_msg_exprs = {e.expression for e in edits if e.rule == "string-literal" and not e.message_literal}

    assert "'failed'" in msg_exprs
    assert "'error'" in msg_exprs
    assert "'code'" in msg_exprs
    assert "'E001'" in non_msg_exprs
    assert "'E001'" not in msg_exprs
    assert "'not_log_key'" in non_msg_exprs
    assert "'not_log_key'" not in msg_exprs

    # End-to-end --list --exclude-rule string-literal:messages
    _write_project(
        tmp_path,
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def run(err):\n"
        "    logger.error('failed', extra={'error': err, 'code': 'E001'})\n",
        "def test_noop():\n    assert True\n",
    )
    from targeted_mutation_python.campaign import Campaign, Options
    from targeted_mutation_python.scope import select

    sel = select(tmp_path, ["src/app.py"], [], None, ())
    rep = Campaign(
        tmp_path,
        sel,
        Options(profile="full", excluded_rules=("string-literal:messages",)),
    ).list()
    remaining_strings = {
        r.edit.expression for r in rep.results if r.edit.rule == "string-literal"
    }
    assert "'E001'" in remaining_strings
    assert "'failed'" not in remaining_strings
    assert "'error'" not in remaining_strings
    assert "'code'" not in remaining_strings


def test_parse_baseline_progress_handles_truncated_line(tmp_path):
    prog = tmp_path / "baseline_progress.jsonl"
    prog.write_text(
        '{"e": "collected", "n": 3}\n'
        '{"e": "start", "nodeid": "tests/test_a.py::test_1", "wall": 100.0}\n'
        '{"e": "end", "nodeid": "tests/test_a.py::test_1", "d": 0.25}\n'
        '{"e": "start", "nodeid": "tests/test_b.py::test_2", "wall": 100.25}\n'
        '{"e": "end", "nodeid": "tests/test_b.py::te',
        encoding="utf-8",
    )
    parsed = _parse_baseline_progress(prog, now_wall=105.25)
    assert parsed is not None
    assert parsed["collected"] == 3
    assert parsed["completed"] == 1
    assert parsed["running"]["nodeid"] == "tests/test_b.py::test_2"
    assert parsed["running"]["elapsed_seconds"] == pytest.approx(5.0, abs=0.01)
    assert parsed["file_timings"] == [
        {"file": "tests/test_a.py", "tests": 1, "duration_seconds": 0.25}
    ]


def test_after_abnormal_exit_does_not_invalidate_checkpoint(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
    )
    ckpt = tmp_path / "ckpt.jsonl"
    code1 = cli.main(
        ["analyze", "--root", str(tmp_path), "--checkpoint", str(ckpt), "--format", "json"]
    )
    assert code1 == 0
    _ = json.loads(capsys.readouterr().out)

    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--checkpoint",
            str(ckpt),
            "--after-abnormal-exit",
            f"{sys.executable} -c 'pass'",
            "--format",
            "json",
        ]
    )
    assert code2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["counts"]["resumed"] > 0


# Codex review additions: cancel stops hook, detached child stdout no hang,
# baseline timeout propagates hook_warnings/counts, SIGTERM unwind keeps timed_out_test,
# extra={**{...}} dict unpack keys.
def test_after_abnormal_exit_cancel_stops_running_hook(tmp_path):
    import threading
    import time

    from targeted_mutation_python.runner import Runner
    from targeted_mutation_python.workspace import Workspace

    _write_project(tmp_path, "def f(x):\n    return x >= 5\n", "def test_a():\n    assert True\n")
    started_flag = tmp_path / "started"
    ws = Workspace(tmp_path, tmp_path / "ws")
    ws.prepare()
    hook_cmd = (
        f"{sys.executable} -c "
        f"\"import pathlib, time; pathlib.Path({str(started_flag)!r}).write_text('1'); time.sleep(30)\""
    )
    runner = Runner(ws, 10.0, (), after_abnormal_exit=hook_cmd, abnormal_exit_hook_timeout=30.0)
    t = threading.Thread(target=runner._run_abnormal_exit_hook, args=("timeout", -9))
    t.start()
    deadline = time.monotonic() + 5.0
    while not started_flag.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert started_flag.exists()
    t0 = time.monotonic()
    runner.cancel()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert time.monotonic() - t0 < 3.0
    # After cancel, subsequent hook calls are skipped
    before = runner.abnormal_exit_hooks_run
    runner._run_abnormal_exit_hook("timeout", -9)
    assert runner.abnormal_exit_hooks_run == before


def test_after_abnormal_exit_timeout_does_not_hang_on_detached_child_stdout(tmp_path):
    import time

    from targeted_mutation_python.runner import Runner
    from targeted_mutation_python.workspace import Workspace

    _write_project(tmp_path, "def f(x):\n    return x >= 5\n", "def test_a():\n    assert True\n")
    ws = Workspace(tmp_path, tmp_path / "ws")
    ws.prepare()
    # Hook spawns a detached child in a new session that keeps stdout open for 2s, then sleeps.
    hook_cmd = (
        f"{sys.executable} -c "
        "\"import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2)'], start_new_session=True); "
        "time.sleep(10)\""
    )
    runner = Runner(ws, 10.0, (), after_abnormal_exit=hook_cmd, abnormal_exit_hook_timeout=0.3)
    t0 = time.monotonic()
    runner._run_abnormal_exit_hook("timeout", -9)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5
    assert any("timed out" in w for w in runner.hook_warnings)


def test_baseline_timeout_propagates_hook_warnings_and_counts(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        (
            "import signal, sys, time\n"
            "from app import f\n"
            "def test_sigterm_unwind():\n"
            "    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "    time.sleep(10)\n"
            "    assert f(5)\n"
        ),
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--baseline-timeout",
            "1.2",
            "--kill-grace",
            "2.0",
            "--after-abnormal-exit",
            f"{sys.executable} -c 'import sys; sys.exit(9)'",
            "--format",
            "json",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "after_abnormal_exit" in captured.err
    assert "timed out during: test_app.py::test_sigterm_unwind" in captured.err
    payload = json.loads(captured.out)
    err = payload["error"]
    assert err["graceful_timeouts"] == 1
    assert err["forced_kills"] == 0
    assert err["completed_tests"] == 0
    assert err["timed_out_test"]["nodeid"] == "test_app.py::test_sigterm_unwind"
    assert any("9" in w for w in err["hook_warnings"])


def test_logging_extra_dict_unpack_keys_marked_as_message_literals(tmp_path):
    src_file = tmp_path / "mod.py"
    src_file.write_text(
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def run(rid):\n"
        "    logger.info('ok', extra={**{'request_id': rid, 'code': 'E1'}})\n",
        encoding="utf-8",
    )
    source = load_source(src_file, tmp_path)
    sites = discover(source, "full")
    edits = [e for s in sites for e in proposals(s)]
    msg_exprs = {e.expression for e in edits if e.rule == "string-literal" and e.message_literal}
    non_msg_exprs = {e.expression for e in edits if e.rule == "string-literal" and not e.message_literal}
    assert "'request_id'" in msg_exprs
    assert "'code'" in msg_exprs
    assert "'E1'" in non_msg_exprs
    assert "'E1'" not in msg_exprs


# DF40-6: Detailed test-name diagnostics in error_reason and warm_mismatch_reason
def test_error_reason_and_warm_mismatch_include_specific_test_names():
    baseline = Trial(
        code=0,
        collected=("test_a.py::test_1", "test_a.py::test_2"),
        started=("test_a.py::test_1", "test_a.py::test_2"),
        outcomes=(
            ("test_a.py::test_1", "setup", "passed"),
            ("test_a.py::test_1", "call", "passed"),
            ("test_a.py::test_2", "setup", "passed"),
            ("test_a.py::test_2", "call", "passed"),
        ),
        observation_digest="abc",
    )

    # Outcomes differed while exit code 0 (e.g. skipped)
    diff_outcomes = Trial(
        code=0,
        collected=baseline.collected,
        started=baseline.started,
        outcomes=(
            ("test_a.py::test_1", "setup", "passed"),
            ("test_a.py::test_1", "call", "passed"),
            ("test_a.py::test_2", "setup", "passed"),
            ("test_a.py::test_2", "call", "skipped"),
        ),
        active=True,
    )
    msg_out = error_reason(diff_outcomes, baseline, "invalid")
    assert "test_a.py::test_2" in msg_out
    assert "passed -> skipped" in msg_out

    # Failed without activation includes failing nodeid
    unactivated_fail = Trial(
        code=1,
        collected=baseline.collected,
        started=("test_a.py::test_1",),
        outcomes=(("test_a.py::test_1", "call", "failed"),),
        active=False,
        failure_after_activation=False,
        first_failure={"nodeid": "test_a.py::test_1", "when": "call", "message": "boom"},
    )
    msg_fail = error_reason(unactivated_fail, baseline, "invalid")
    assert "test_a.py::test_1" in msg_fail

    # Execution order differed includes expected vs got
    reordered = Trial(
        code=1,
        collected=baseline.collected,
        started=("test_a.py::test_2",),
        outcomes=(("test_a.py::test_2", "call", "failed"),),
        active=True,
        failure_after_activation=True,
    )
    msg_order = error_reason(reordered, baseline, "invalid")
    assert "test_a.py::test_1" in msg_order
    assert "test_a.py::test_2" in msg_order

    # Warm baseline mismatch includes specific cause
    warm_obs = Trial(
        code=0,
        collected=baseline.collected,
        started=baseline.started,
        outcomes=baseline.outcomes,
        observation_digest="xyz",
    )
    assert "observation digest differed" in warm_mismatch_reason(baseline, warm_obs)

    warm_diff = Trial(
        code=0,
        collected=baseline.collected,
        started=baseline.started,
        outcomes=diff_outcomes.outcomes,
        observation_digest="abc",
    )
    reason_diff = warm_mismatch_reason(baseline, warm_diff)
    assert "test_a.py::test_2" in reason_diff


# PICT matrix verification for v0.4.0
PICT_PATH = Path(__file__).resolve().parents[1] / "verification" / "pict" / "v040-dogfood.tsv"


def _load_pict_rows():
    with PICT_PATH.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


@pytest.mark.parametrize("row", _load_pict_rows())
def test_v040_pict_matrix(row, tmp_path):
    outcome = row["TrialOutcome"]
    hook_mode = row["AbnormalHook"]
    bstate = row["BaselineState"]
    log_extra = row["LogExtra"]
    fmt = row["Format"]

    if bstate != "pass":
        bp = (
            {
                "collected": 2,
                "completed": 1,
                "running": {"nodeid": "test_a.py::test_slow", "elapsed_seconds": 1.2},
                "file_timings": [{"file": "test_a.py", "tests": 1, "duration_seconds": 0.1}],
            }
            if bstate == "timeout_mid_test"
            else None
        )
        hook_warnings = ("after_abnormal_exit hook exited with code 7",) if hook_mode == "hook_fail" else ()
        trial = Trial(timed_out=True, detail="raw log", baseline_progress=bp)
        err = BaselineError(
            "ordinary",
            "ordinary pytest baseline timed out",
            trial,
            hook_warnings=hook_warnings,
            forced_kills=1,
        )
        data = err.to_dict()
        lines = "\n".join(err.format_lines())
        if fmt in ("json", "jsonl"):
            assert data["error"]["forced_kills"] == 1
            if bstate == "timeout_mid_test":
                assert data["error"]["timed_out_test"]["nodeid"] == "test_a.py::test_slow"
            else:
                assert "timed_out_test" not in data["error"]
            if hook_mode == "hook_fail":
                assert data["error"]["hook_warnings"]
        else:
            if bstate == "timeout_mid_test":
                assert "test_a.py::test_slow" in lines
            else:
                assert "raw log" in lines
            if hook_mode == "hook_fail":
                assert "after_abnormal_exit" in lines
        return

    if log_extra != "none":
        src_file = tmp_path / "extra_mod.py"
        if log_extra == "key_only":
            src_file.write_text(
                "import logging\nlogger = logging.getLogger(__name__)\n"
                "def f(e):\n    logger.error('m', extra={'k': e})\n",
                encoding="utf-8",
            )
        else:
            src_file.write_text(
                "import logging\nlogger = logging.getLogger(__name__)\n"
                "def f(e):\n    logger.error('m', extra={'k': 'VAL'})\n",
                encoding="utf-8",
            )
        edits = [e for s in discover(load_source(src_file, tmp_path), "full") for e in proposals(s)]
        msg_exprs = {e.expression for e in edits if e.rule == "string-literal" and e.message_literal}
        non_msg = {e.expression for e in edits if e.rule == "string-literal" and not e.message_literal}
        assert "'k'" in msg_exprs
        if log_extra == "key_and_value":
            assert "'VAL'" in non_msg

    hook_warnings = ("after_abnormal_exit hook exited with code 7",) if hook_mode == "hook_fail" else ()
    report = Report(
        graceful_timeouts=1 if outcome == "timeout_graceful" else 0,
        forced_kills=1 if outcome == "timeout_forced" else 0,
        hook_warnings=hook_warnings,
    )
    c = counts(report)
    assert "graceful_timeouts" in c
    assert "forced_kills" in c
    rendered = render(report, fmt, tmp_path)
    if fmt == "json":
        parsed = json.loads(rendered)
        assert parsed["counts"]["graceful_timeouts"] == report.graceful_timeouts
        assert parsed["counts"]["forced_kills"] == report.forced_kills
    elif fmt == "jsonl":
        summary = json.loads(rendered.splitlines()[-1])
        assert summary["counts"]["graceful_timeouts"] == report.graceful_timeouts
        assert summary["counts"]["forced_kills"] == report.forced_kills


def test_parse_baseline_progress_ignores_start_after_timeout_wall(tmp_path):
    prog = tmp_path / "baseline_progress.jsonl"
    prog.write_text(
        '{"e": "collected", "n": 2}\n'
        '{"e": "start", "nodeid": "tests/test_a.py::test_1", "wall": 100.0}\n'
        '{"e": "end", "nodeid": "tests/test_a.py::test_1", "d": 0.5, "wall": 100.5}\n'
        '{"e": "start", "nodeid": "tests/test_a.py::test_2", "wall": 101.2}\n',
        encoding="utf-8",
    )
    parsed = _parse_baseline_progress(prog, now_wall=102.0, timeout_wall=101.0)
    assert parsed is not None
    assert parsed["completed"] == 1
    assert parsed["running"] is None


def test_after_abnormal_exit_rejects_nul_byte_and_preserves_trial_on_value_error(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
        extra_toml='\n[tool.tmt]\nafter_abnormal_exit = "echo \\u0000bad"\n',
    )
    bad = cli.main(["analyze", "--root", str(tmp_path), "--list"])
    assert bad == 1
    assert "NUL" in capsys.readouterr().err

    from targeted_mutation_python.runner import Runner
    from targeted_mutation_python.workspace import Workspace

    ws = Workspace(tmp_path, tmp_path / "ws")
    ws.prepare()
    runner = Runner(ws, 10.0, (), after_abnormal_exit="echo \x00bad")
    runner._run_abnormal_exit_hook("timeout", -9)
    assert any("could not start" in w for w in runner.hook_warnings)
