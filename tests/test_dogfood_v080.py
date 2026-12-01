"""Regression and PICT matrix tests for v0.8.0 dogfooding fixes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import Campaign, Options, Report
from targeted_mutation_python.model import Edit
from targeted_mutation_python.report import counts, render
from targeted_mutation_python.runner import Trial
from targeted_mutation_python.scope import select

PICT_TSV = (
    Path(__file__).resolve().parent.parent
    / "verification"
    / "pict"
    / "v080-dogfood.tsv"
)


def _pict_rows() -> list[dict[str, str]]:
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _write_project(root: Path, src_code: str, test_code: str, extra: dict[str, str] | None = None) -> None:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "src" / "app.py").write_text(src_code, encoding="utf-8")
    (root / "tests" / "test_app.py").write_text(test_code, encoding="utf-8")
    if extra:
        for rel, content in extra.items():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")


# DF80-1 & DF80-2: Subprocess unreached diagnostics and full-tree --trace-subprocesses
def test_subprocess_unreached_default_hint_and_traced_unreached(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def reached(x):\n"
        "    return x >= 1\n\n"
        "def unused(x):\n"
        "    return x == 42\n",
        "import subprocess, sys\n"
        "from app import reached\n\n"
        "def test_spawns_helper_and_checks_reached():\n"
        "    out = subprocess.check_output([sys.executable, '-c', 'print(1)'], text=True).strip()\n"
        "    assert out == '1'\n"
        "    assert reached(1)\n"
        "    assert not reached(0)\n",
    )

    # Default mode: unreached site reports error with baseline-hits context and --trace-subprocesses hint
    code_default = cli.main(
        ["analyze", "--root", str(tmp_path), "--lines", "src/app.py:5", "--format", "json"]
    )
    assert code_default == 3
    payload_default = json.loads(capsys.readouterr().out)
    assert payload_default["results"]
    assert all(r["status"] == "error" for r in payload_default["results"])
    assert all(
        "0 main-process baseline hits" in r.get("detail", "")
        and "--trace-subprocesses" in r.get("detail", "")
        for r in payload_default["results"]
    )

    # With --trace-subprocesses: all direct Python children are traced with no grandchildren -> unreached (exit 0)
    code_traced = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:5",
            "--trace-subprocesses",
            "--format",
            "json",
        ]
    )
    assert code_traced == 0
    payload_traced = json.loads(capsys.readouterr().out)
    assert payload_traced["results"]
    assert all(r["status"] == "unreached" for r in payload_traced["results"])
    assert payload_traced["counts"]["unreached"] == len(payload_traced["results"])
    assert payload_traced["counts"]["incomplete"] == 0


def test_trace_subprocesses_rejects_grandchild_spawn_as_error(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def unused(x):\n    return x == 42\n",
        "import subprocess, sys\n"
        "def test_grandchild():\n"
        "    cmd = 'import subprocess, sys; subprocess.check_call([sys.executable, \"-S\", \"-c\", \"pass\"])'\n"
        "    subprocess.check_call([sys.executable, '-c', cmd])\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:2",
            "--trace-subprocesses",
            "--format",
            "json",
        ]
    )
    assert code == 3
    payload = json.loads(capsys.readouterr().out)
    assert all(r["status"] == "error" for r in payload["results"])
    assert all("untraced subprocess" in r.get("detail", "") for r in payload["results"])


# DF80-3 & DF80-4: Timeout classification, summary breakdown, and --timeout-as-killed
def test_timeout_default_breakdown_and_timeout_as_killed(tmp_path, capsys):
    _write_project(
        tmp_path,
        "import time\n"
        "def wait_ready(schema):\n"
        "    while schema != 1:\n"
        "        time.sleep(0.05)\n"
        "    return True\n",
        "from app import wait_ready\n"
        "def test_ready():\n"
        "    assert wait_ready(1)\n",
    )

    # Default mode: activated timeout is still timeout (exit 3), with timed_out count and --timeout-as-killed hint
    code_default = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:3",
            "--timeout",
            "1.0",
            "--baseline-timeout",
            "30",
            "--kill-grace",
            "0.2",
            "--format",
            "json",
        ]
    )
    assert code_default == 3
    payload_default = json.loads(capsys.readouterr().out)
    assert payload_default["counts"]["timed_out"] == 1
    assert payload_default["counts"]["incomplete"] == 1
    timeouts = [r for r in payload_default["results"] if r["status"] == "timeout"]
    assert len(timeouts) == 1
    assert "--timeout-as-killed" in timeouts[0]["detail"]

    # Text and markdown summaries show timeout breakdown
    code_text = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:3",
            "--timeout",
            "1.0",
            "--baseline-timeout",
            "30",
            "--kill-grace",
            "0.2",
            "--format",
            "text",
        ]
    )
    assert code_text == 3
    text_out = capsys.readouterr().out
    assert "1 incomplete (1 timeout)" in text_out

    # --timeout-as-killed: activated timeout becomes killed with evidence="timeout" and exits 0
    ckpt = tmp_path / "ckpt.jsonl"
    code_killed = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:3",
            "--timeout",
            "1.0",
            "--baseline-timeout",
            "30",
            "--kill-grace",
            "0.2",
            "--timeout-as-killed",
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
        ]
    )
    assert code_killed == 0
    payload_killed = json.loads(capsys.readouterr().out)
    assert payload_killed["counts"]["killed"] == 1
    assert payload_killed["counts"]["killed_by_timeout"] == 1
    assert payload_killed["counts"]["incomplete"] == 0
    assert payload_killed["results"][0]["status"] == "killed"
    assert payload_killed["results"][0]["evidence"] == "timeout"

    # Toggling --timeout-as-killed off must invalidate the checkpoint identity
    code_mismatch = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:3",
            "--timeout",
            "1.0",
            "--baseline-timeout",
            "30",
            "--kill-grace",
            "0.2",
            "--checkpoint",
            str(ckpt),
        ]
    )
    assert code_mismatch == 1
    assert "checkpoint" in capsys.readouterr().err.lower()


def test_timeout_as_killed_does_not_promote_unactivated_timeout(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def check(x):\n    return x >= 5\n",
        "import os, time\n"
        "from app import check\n"
        "def test_a_hangs_before_mutant():\n"
        "    # Only hang when a file marker exists? Use a slow test that times out before reaching check()\n"
        "    assert True\n"
        "def test_b_check():\n"
        "    assert check(5)\n",
    )
    # Unit-test the exact Campaign._evaluate behavior for unactivated timeout with timeout_as_killed=True
    edit = Edit(
        "e1", "src/app.py", 2, 12, 2, 18, 0, 6, "x >= 5", "(x > 5)", "comparison-operator"
    )
    baseline = Trial(
        code=0,
        collected=("tests/test_app.py::test_a", "tests/test_app.py::test_b"),
        started=("tests/test_app.py::test_a", "tests/test_app.py::test_b"),
        outcomes=(
            ("tests/test_app.py::test_a", "setup", "passed"),
            ("tests/test_app.py::test_a", "call", "passed"),
            ("tests/test_app.py::test_b", "setup", "passed"),
            ("tests/test_app.py::test_b", "call", "passed"),
        ),
    )

    class _FakeRunner:
        cancelled = False
        failed_trial_hook_error = None

        class workspace:
            seed = tmp_path

        def execute(self, *args, **kwargs):
            return Trial(active=False, timed_out=True, detail="trial timed out after 1s")

    result, *_ = Campaign(
        tmp_path, None, Options(timeout_as_killed=True)
    )._evaluate(edit, None, _FakeRunner(), baseline)
    assert result.status == "timeout"
    assert "not activated before timeout" in result.detail


def test_timeout_as_killed_via_pyproject_config_and_markdown_rendering(tmp_path, capsys):
    _write_project(
        tmp_path,
        "import time\n"
        "def wait_ready(schema):\n"
        "    while schema != 1:\n"
        "        time.sleep(0.05)\n"
        "    return True\n",
        "from app import wait_ready\n"
        "def test_ready():\n"
        "    assert wait_ready(1)\n",
        extra={
            "pyproject.toml": (
                "[tool.tmt]\n"
                "timeout_as_killed = true\n"
                "timeout = 1.0\n"
                "baseline_timeout = 30.0\n"
                "kill_grace = 0.2\n"
            )
        },
    )
    code = cli.main(
        ["analyze", "--root", str(tmp_path), "--lines", "src/app.py:3", "--format", "markdown"]
    )
    assert code == 0
    md = capsys.readouterr().out
    assert "| Killed (by timeout) | 1 |" in md


# DF80-5: Outside-root positional path and --lines diagnostics
def test_outside_root_path_suggests_root_option(tmp_path):
    cwd_root = tmp_path / "cwd"
    other_proj = tmp_path / "other_proj"
    cwd_root.mkdir()
    other_proj.mkdir()
    other_file = other_proj / "mod.py"
    other_file.write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"did you mean --root"):
        select(cwd_root, [str(other_proj)], [])

    with pytest.raises(ValueError, match=r"pass --root <project-dir>"):
        select(cwd_root, [str(other_file)], [])

    missing = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match=r"outside --root.*does not exist"):
        select(cwd_root, [str(missing)], [])

    with pytest.raises(ValueError, match=r"line selector path.*outside --root"):
        select(cwd_root, [], [f"{other_file}:1"])


# DF80-6: Empty Python source scope diagnostic
def test_empty_python_source_scope_message(tmp_path, capsys):
    (tmp_path / "Main.java").write_text("class Main {}\n", encoding="utf-8")
    code = cli.main(["analyze", "--root", str(tmp_path), "--list", "--format", "json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["empty_reason"] == "no Python (.py) source files matched the selected scope"


# PICT matrix test covering all 15 generated rows in verification/pict/v080-dogfood.tsv
@pytest.mark.parametrize("row", _pict_rows())
def test_v080_pict_matrix(row, tmp_path):
    feature = row["Feature"]
    mode = row["Mode"]
    condition = row["Condition"]

    edit = Edit(
        "e1", "src/app.py", 2, 12, 2, 18, 0, 6, "x >= 5", "(x > 5)", "comparison-operator"
    )
    baseline = Trial(
        code=0,
        collected=("tests/test_app.py::test_a",),
        started=("tests/test_app.py::test_a",),
        outcomes=(
            ("tests/test_app.py::test_a", "setup", "passed"),
            ("tests/test_app.py::test_a", "call", "passed"),
        ),
        spawned=(feature == "subproc_unreached"),
        coverage={"lines": {"src/app.py": {}}, "module_lines": {}},
    )

    class _StubRunner:
        cancelled = False
        failed_trial_hook_error = None

        class workspace:
            seed = tmp_path

        def __init__(self, trial):
            self._trial = trial

        def execute(self, *args, **kwargs):
            return self._trial

    if feature == "subproc_unreached":
        trace_flag = mode == "opt_in"
        all_traced = trace_flag and condition == "happy"
        trial = Trial(
            code=0,
            collected=baseline.collected,
            started=baseline.started,
            outcomes=baseline.outcomes,
            active=False,
            spawned=True,
            all_subprocesses_traced=all_traced,
        )
        res, *_ = Campaign(
            tmp_path, None, Options(trace_subprocesses=trace_flag)
        )._evaluate(edit, None, _StubRunner(trial), baseline)
        if trace_flag and condition == "happy":
            assert res.status == "unreached"
        else:
            assert res.status == "error"
            if trace_flag:
                assert "untraced subprocess" in res.detail
            else:
                assert "--trace-subprocesses" in res.detail
    elif feature == "timeout_classify":
        opt = mode in {"opt_in", "config_or_edge"}
        active = condition == "happy"
        trial = Trial(
            active=active,
            timed_out=True,
            detail="trial timed out after 1s",
        )
        res, *_ = Campaign(
            tmp_path, None, Options(timeout_as_killed=opt)
        )._evaluate(edit, None, _StubRunner(trial), baseline)
        rep = Report([res], sites=1, tests=1)
        summary = counts(rep)
        text = render(rep, "text", tmp_path)
        md = render(rep, "markdown", tmp_path)
        if opt and active:
            assert res.status == "killed"
            assert res.evidence == "timeout"
            assert summary["killed_by_timeout"] == 1
            assert "1 killed (1 by timeout)" in text
            assert "| Killed (by timeout) | 1 |" in md
        else:
            assert res.status == "timeout"
            assert summary["timed_out"] == 1
            assert "1 incomplete (1 timeout)" in text
            assert "| Timed out | 1 |" in md
    elif feature == "outside_root_path":
        cwd_root = tmp_path / "cwd"
        other = tmp_path / "other"
        cwd_root.mkdir()
        other.mkdir()
        if condition == "happy":
            with pytest.raises(ValueError, match="did you mean --root"):
                select(cwd_root, [str(other)], [])
        elif condition == "bypass_or_unactivated":
            f = other / "a.py"
            f.write_text("x = 1\n", encoding="utf-8")
            if mode == "config_or_edge":
                with pytest.raises(ValueError, match="line selector path"):
                    select(cwd_root, [], [f"{f}:1"])
            else:
                with pytest.raises(ValueError, match="pass --root <project-dir>"):
                    select(cwd_root, [str(f)], [])
        else:
            with pytest.raises(ValueError, match="does not exist"):
                select(cwd_root, [str(tmp_path / "missing")], [])
    elif feature == "empty_py_scope":
        if condition == "happy":
            (tmp_path / "Main.java").write_text("class Main {}\n", encoding="utf-8")
        else:
            (tmp_path / "tests").mkdir()
            (tmp_path / "tests" / "test_only.py").write_text("def test_x(): pass\n", encoding="utf-8")
        sel = select(tmp_path, [], [])
        rep = Campaign(tmp_path, sel, Options()).list()
        assert rep.empty_reason == "no Python (.py) source files matched the selected scope"


# Round-1 Codex review regressions (Sol / Terra / Astra)
def test_trace_subprocesses_rejects_no_debug_ranges_child(tmp_path, capsys):
    _write_project(
        tmp_path,
        "import sys\n"
        "def qualifies(x):\n"
        "    return x >= 5000\n"
        "if __name__ == '__main__':\n"
        "    print('ok' if qualifies(int(sys.argv[1])) else 'no')\n",
        "import subprocess, sys\n"
        "def test_no_debug_ranges():\n"
        "    out = subprocess.check_output(\n"
        "        [sys.executable, '-X', 'no_debug_ranges', 'src/app.py', '5000'], text=True\n"
        "    ).strip()\n"
        "    assert out in {'ok', 'no'}\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:3",
            "--trace-subprocesses",
            "--format",
            "json",
        ]
    )
    assert code == 3
    payload = json.loads(capsys.readouterr().out)
    assert all(r["status"] == "error" for r in payload["results"])


def test_trace_subprocesses_rejects_child_disabling_tracer(tmp_path, capsys):
    _write_project(
        tmp_path,
        "import sys\n"
        "def qualifies(x):\n"
        "    return x >= 5000\n"
        "def disable_tracer():\n"
        "    mon = getattr(sys, 'monitoring', None)\n"
        "    if mon is not None:\n"
        "        for slot in range(6):\n"
        "            if mon.get_tool(slot) == 'targeted-mutation-python-subproc':\n"
        "                mon.set_events(slot, 0)\n"
        "    sys.settrace(None)\n"
        "if __name__ == '__main__':\n"
        "    disable_tracer()\n"
        "    print('ok' if qualifies(int(sys.argv[1])) else 'no')\n",
        "import subprocess, sys\n"
        "def test_disable_tracer():\n"
        "    out = subprocess.check_output([sys.executable, 'src/app.py', '5000'], text=True).strip()\n"
        "    assert out in {'ok', 'no'}\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:3",
            "--trace-subprocesses",
            "--format",
            "json",
        ]
    )
    assert code == 3
    payload = json.loads(capsys.readouterr().out)
    assert all(r["status"] == "error" for r in payload["results"])


def test_trace_subprocesses_popen_posix_spawn_not_double_counted(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def unused(x):\n    return x == 42\n",
        "import subprocess, sys\n"
        "def test_close_fds_false():\n"
        "    proc = subprocess.Popen([sys.executable, '-c', 'print(1)'], close_fds=False)\n"
        "    assert proc.wait() == 0\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:2",
            "--trace-subprocesses",
            "--format",
            "json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["results"]
    assert all(r["status"] == "unreached" for r in payload["results"])


def test_monotonic_activation_rejects_missing_nan_and_post_deadline_events(tmp_path):
    from targeted_mutation_python.runner import (
        _parse_baseline_progress,
        _subproc_hits_activated,
    )

    progress = tmp_path / "progress.jsonl"
    progress.write_text(
        json.dumps({"e": "activated"}) + "\n"
        + json.dumps({"e": "activated", "mono": float("nan")}) + "\n"
        + json.dumps({"e": "activated", "mono": 100.0}) + "\n",
        encoding="utf-8",
    )
    parsed = _parse_baseline_progress(progress, now_wall=10.0, timeout_wall=10.0, timeout_mono=100.0)
    assert parsed is None or not parsed["activated"]

    progress.write_text(json.dumps({"e": "activated", "mono": 99.5}) + "\n", encoding="utf-8")
    parsed_ok = _parse_baseline_progress(progress, now_wall=10.0, timeout_wall=10.0, timeout_mono=100.0)
    assert parsed_ok is not None and parsed_ok["activated"] is True

    hits = tmp_path / "subproc_hits.jsonl"
    hits.write_text(
        "{}\n"
        + json.dumps({"event": "unknown_future", "mono": 1.0}) + "\n"
        + json.dumps({"event": "hit"}) + "\n"
        + json.dumps({"event": "hit", "mono": float("nan")}) + "\n"
        + json.dumps({"event": "hit", "mono": 100.0}) + "\n",
        encoding="utf-8",
    )
    assert not _subproc_hits_activated(hits, timeout_mono=100.0)

    hits.write_text(json.dumps({"event": "hit", "mono": 50.0}) + "\n", encoding="utf-8")
    assert _subproc_hits_activated(hits, timeout_mono=100.0)


def test_skip_killed_from_respects_timeout_as_killed_policy(tmp_path):
    from targeted_mutation_python.campaign import load_killed_entries

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    from targeted_mutation_python.campaign import compute_file_digests

    digests = compute_file_digests(tmp_path, ["src/app.py"])
    json_report = tmp_path / "prior.json"
    json_report.write_text(
        json.dumps(
            {
                "schema": 1,
                "file_digests": digests,
                "results": [
                    {"id": "k_normal", "path": "src/app.py", "status": "killed", "evidence": "source-replay"},
                    {"id": "k_timeout", "path": "src/app.py", "status": "killed", "evidence": "timeout"},
                ],
            }
        ),
        encoding="utf-8",
    )
    entries_default, warnings_default = load_killed_entries(
        [json_report], root=tmp_path, include_timeout_killed=False
    )
    assert ("src/app.py", "k_normal") in entries_default
    assert ("src/app.py", "k_timeout") not in entries_default
    assert any("timeout-killed" in w for w in warnings_default)

    entries_opt, warnings_opt = load_killed_entries(
        [json_report], root=tmp_path, include_timeout_killed=True
    )
    assert ("src/app.py", "k_normal") in entries_opt
    assert ("src/app.py", "k_timeout") in entries_opt
    assert not warnings_opt

    jsonl_report = tmp_path / "prior.jsonl"
    jsonl_report.write_text(
        json.dumps({"schema": 1, "type": "result", "id": "k_timeout", "path": "src/app.py", "status": "killed", "evidence": "timeout"})
        + "\n"
        + json.dumps({"schema": 1, "type": "summary", "file_digests": digests})
        + "\n",
        encoding="utf-8",
    )
    entries_jl, warnings_jl = load_killed_entries(
        [jsonl_report], root=tmp_path, include_timeout_killed=False
    )
    assert ("src/app.py", "k_timeout") not in entries_jl
    assert any("timeout-killed" in w for w in warnings_jl)


def test_outside_root_directory_hint_uses_resolved_quoted_path_and_error_reason_distinctions(tmp_path):
    from targeted_mutation_python.campaign import error_reason

    sub_root = tmp_path / "sub root"
    other_dir = tmp_path / "other project"
    sub_root.mkdir()
    other_dir.mkdir()
    with pytest.raises(ValueError) as exc_info:
        select(sub_root, ["../other project"], [])
    assert f"--root '{other_dir.resolve()}'" in str(exc_info.value)

    baseline = Trial(
        code=0,
        collected=("t::a",),
        started=("t::a",),
        outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "passed")),
        spawned=True,
    )
    # Parent activation_known=False with all children traced reports tracer lost, not untraced subprocess
    trial_parent_lost = Trial(
        code=0,
        collected=baseline.collected,
        started=baseline.started,
        outcomes=baseline.outcomes,
        active=False,
        activation_known=False,
        spawned=True,
        all_subprocesses_traced=True,
    )
    reason_lost = error_reason(trial_parent_lost, baseline, "passed", trace_subprocesses=True)
    assert "activation could not be verified" in reason_lost

    # Failure without activation when --trace-subprocesses is already enabled does not suggest passing it again
    trial_fail = Trial(
        code=1,
        collected=baseline.collected,
        started=baseline.started,
        outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "failed")),
        active=False,
        failure_after_activation=False,
        spawned=True,
    )
    reason_fail = error_reason(trial_fail, baseline, "invalid", trace_subprocesses=True)
    assert "pass --trace-subprocesses" not in reason_fail


# Round-2 Codex review regressions (Sol / Terra / Astra)
def test_trace_subprocesses_rejects_removed_monitoring_callback_and_shell_exec_bypass(tmp_path, capsys):
    # 1. Removing PY_START callback in child must not emit exit_ok -> stays error (exit 3)
    cb_root = tmp_path / "cb"
    _write_project(
        cb_root,
        "import sys\n"
        "def qualifies(x):\n"
        "    return x >= 5000\n"
        "def clear_cb():\n"
        "    mon = getattr(sys, 'monitoring', None)\n"
        "    if mon is not None:\n"
        "        for slot in range(6):\n"
        "            if mon.get_tool(slot) == 'targeted-mutation-python-subproc':\n"
        "                mon.register_callback(slot, mon.events.PY_START, None)\n"
        "    sys.settrace(None)\n"
        "if __name__ == '__main__':\n"
        "    clear_cb()\n"
        "    print('ok' if qualifies(int(sys.argv[1])) else 'no')\n",
        "import subprocess, sys\n"
        "def test_clear_cb():\n"
        "    out = subprocess.check_output([sys.executable, 'src/app.py', '5000'], text=True).strip()\n"
        "    assert out in {'ok', 'no'}\n",
    )
    code_cb = cli.main(
        [
            "analyze",
            "--root",
            str(cb_root),
            "--lines",
            "src/app.py:3",
            "--trace-subprocesses",
            "--format",
            "json",
        ]
    )
    assert code_cb == 3
    assert all(r["status"] == "error" for r in json.loads(capsys.readouterr().out)["results"])

    # 2. Shell spawning python -S then exec-ing normal python must not classify as unreached
    sh_root = tmp_path / "sh_exec"
    _write_project(
        sh_root,
        "import sys\n"
        "def qualifies(x):\n"
        "    return x >= 5000\n"
        "if __name__ == '__main__':\n"
        "    print('ok' if qualifies(int(sys.argv[1])) else 'no')\n",
        "import shlex, subprocess, sys\n"
        "def test_sh_exec():\n"
        "    py = shlex.quote(sys.executable)\n"
        "    cmd = f'{py} -S src/app.py 5000 >/dev/null && exec {py} -c pass'\n"
        "    subprocess.check_call(['/bin/sh', '-c', cmd])\n",
    )
    code_sh = cli.main(
        [
            "analyze",
            "--root",
            str(sh_root),
            "--lines",
            "src/app.py:3",
            "--trace-subprocesses",
            "--format",
            "json",
        ]
    )
    assert code_sh == 3
    assert all(r["status"] == "error" for r in json.loads(capsys.readouterr().out)["results"])


def test_trace_subprocesses_one_line_uncalled_function_is_unreached(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def unused(x): return x > 42\n"
        "def used(): return 1\n",
        "import subprocess, sys\n"
        "def test_import_only():\n"
        "    out = subprocess.check_output(\n"
        "        [sys.executable, '-c', 'import sys; sys.path.insert(0, \"src\"); import app; print(app.used())'],\n"
        "        text=True,\n"
        "    ).strip()\n"
        "    assert out == '1'\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--lines",
            "src/app.py:1",
            "--trace-subprocesses",
            "--format",
            "json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["results"]
    assert all(r["status"] == "unreached" for r in payload["results"])


def test_progress_wall_clock_rollback_and_huge_int_mono(tmp_path):
    from targeted_mutation_python.runner import (
        _parse_baseline_progress,
        _subproc_hits_activated,
    )

    progress = tmp_path / "progress.jsonl"
    huge = "1" + ("0" * 400)
    progress.write_text(
        json.dumps({"e": "start", "nodeid": "t::a", "wall": 110.0}) + "\n"
        + f'{{"e": "activated", "mono": {huge}}}\n'
        + json.dumps({"e": "activated", "mono": 9.0}) + "\n",
        encoding="utf-8",
    )
    parsed = _parse_baseline_progress(
        progress, now_wall=100.0, timeout_wall=100.0, timeout_mono=10.0
    )
    assert parsed is not None
    assert parsed["activated"] is True

    hits = tmp_path / "hits.jsonl"
    hits.write_text(f'{{"event": "hit", "mono": {huge}}}\n', encoding="utf-8")
    assert not _subproc_hits_activated(hits, timeout_mono=10.0)
