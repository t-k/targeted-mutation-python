"""Regression tests for v0.5.1 cross-language dogfooding feedback (Go v0.8.1 / npm 0.10.5)."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import BaselineError, error_reason
from targeted_mutation_python.runner import Trial, describe_signature_diff
from targeted_mutation_python.workspace import Workspace


def _write_project(root: Path, app_code: str, test_code: str) -> None:
    (root / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
        encoding="utf-8",
    )
    src = root / "src"
    src.mkdir(exist_ok=True)
    (src / "app.py").write_text(app_code, encoding="utf-8")
    (root / "test_app.py").write_text(test_code, encoding="utf-8")


def _wait_for_file_lines(path: Path, min_lines: int, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) >= min_lines:
                return True
        time.sleep(0.05)
    return False


# DF51-1: Real subprocess SIGTERM mid-campaign -> non-empty JSON, no SIGKILL error, incremental checkpoint + resume
def test_real_sigterm_mid_campaign_flushes_json_and_preserves_incremental_checkpoint(
    tmp_path: Path,
):
    proj = tmp_path / "proj"
    proj.mkdir()
    trial_counter = tmp_path / "trial_starts.log"
    _write_project(
        proj,
        (
            "def f(a, b):\n"
            "    x = 1 if a >= 5 else 0\n"
            "    y = 1 if b >= 10 else 0\n"
            "    return x + y\n"
        ),
        (
            "import time\n"
            "from pathlib import Path\n"
            "from app import f\n"
            "def test_f():\n"
            f"    with Path({str(trial_counter)!r}).open('a', encoding='utf-8') as fh:\n"
            "        fh.write('start\\n')\n"
            "    time.sleep(0.35)\n"
            "    assert f(5, 10) == 2\n"
            "    assert f(4, 9) == 0\n"
        ),
    )
    ckpt_file = tmp_path / "run.ckpt.jsonl"
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "targeted_mutation_python",
            "analyze",
            "--root",
            str(proj),
            "--jobs",
            "1",
            "--checkpoint",
            str(ckpt_file),
            "--format",
            "json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        # Wait until checkpoint has header + at least 1 incrementally stored trial result.
        assert _wait_for_file_lines(ckpt_file, 2, timeout=25.0), (
            "checkpoint did not record first trial incrementally before timeout"
        )
        # Wait until the next trial has actually started (ordinary + probe + 1st trial = 3, 2nd trial = 4).
        assert _wait_for_file_lines(trial_counter, 4, timeout=25.0), (
            "subsequent trial did not start before timeout"
        )
        # Send real SIGTERM (twice) while subsequent trial is in flight to verify duplicate-signal safety.
        proc.send_signal(signal.SIGTERM)
        time.sleep(0.05)
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=25.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert proc.returncode == 130
    assert "analysis interrupted" in stderr
    assert stdout.strip(), "stdout JSON must not be empty on SIGTERM"
    payload = json.loads(stdout)
    assert payload["exit_code"] == 130
    assert payload["incomplete"] is True
    assert payload["interrupted"] is True
    statuses = [r["status"] for r in payload["results"]]
    assert "not-evaluated" in statuses
    assert any(s != "not-evaluated" for s in statuses)
    # In-flight trial killed by runner.cancel() must NOT be misclassified as error/SIGKILL.
    assert "error" not in statuses
    assert all(
        "SIGKILL" not in (r.get("detail") or "") for r in payload["results"]
    )
    # Distinguish in-flight vs not-yet-started interrupted mutations.
    not_eval_details = {
        r.get("detail") for r in payload["results"] if r["status"] == "not-evaluated"
    }
    assert "interrupted during evaluation" in not_eval_details
    assert "interrupted before evaluation" in not_eval_details
    # Incremental checkpoint already has completed record(s).
    ckpt_lines = ckpt_file.read_text(encoding="utf-8").splitlines()
    assert len(ckpt_lines) >= 2

    # Resume with the same checkpoint and confirm completion.
    resumed = subprocess.run(
        [
            sys.executable,
            "-m",
            "targeted_mutation_python",
            "analyze",
            "--root",
            str(proj),
            "--jobs",
            "1",
            "--checkpoint",
            str(ckpt_file),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=30.0,
    )
    assert resumed.returncode in (0, 2)
    resumed_data = json.loads(resumed.stdout)
    assert "interrupted" not in resumed_data
    assert resumed_data["counts"]["resumed"] >= 1
    assert resumed_data["counts"]["incomplete"] == 0


# DF51-2: Real subprocess SIGTERM during baseline still emits valid JSON (non-zero bytes)
def test_real_sigterm_during_baseline_emits_valid_json(tmp_path: Path):
    proj = tmp_path / "proj"
    proj.mkdir()
    marker = tmp_path / "baseline_started"
    _write_project(
        proj,
        "def f(x):\n    return x >= 5\n",
        (
            "import time\n"
            "from pathlib import Path\n"
            "from app import f\n"
            "def test_slow():\n"
            f"    Path({str(marker)!r}).write_text('1', encoding='utf-8')\n"
            "    time.sleep(10.0)\n"
            "    assert f(5)\n"
        ),
    )
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    )

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "targeted_mutation_python",
            "analyze",
            "--root",
            str(proj),
            "--format",
            "json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists(), "baseline test did not start in time"
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=15.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert proc.returncode == 130
    assert "analysis interrupted" in stderr
    assert stdout.strip(), "stdout JSON must not be empty when interrupted during baseline"
    payload = json.loads(stdout)
    assert payload["exit_code"] == 130
    assert payload["incomplete"] is True
    assert payload["interrupted"] is True


# DF51-2: Interrupt during setup (workspace.prepare / select) still emits JSON/JSONL
@pytest.mark.parametrize("fmt", ["json", "jsonl"])
def test_interrupt_during_workspace_prepare_emits_structured_output(
    tmp_path: Path, monkeypatch, capsys, fmt: str
):
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_project(
        proj,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
    )

    def interrupt_prepare(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(Workspace, "prepare", interrupt_prepare)
    code = cli.main(["analyze", "--root", str(proj), "--format", fmt])
    assert code == 130
    captured = capsys.readouterr()
    assert "analysis interrupted" in captured.err
    assert captured.out.strip()
    if fmt == "json":
        data = json.loads(captured.out)
    else:
        rows = [json.loads(line) for line in captured.out.splitlines() if line.strip()]
        data = next(r for r in rows if r["type"] == "summary")
    assert data["exit_code"] == 130
    assert data["incomplete"] is True
    assert data["interrupted"] is True


def test_interrupt_during_select_emits_json(tmp_path: Path, monkeypatch, capsys):
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_project(
        proj,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n",
    )

    def interrupt_select(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "select", interrupt_select)
    code = cli.main(["analyze", "--root", str(proj), "--format", "json"])
    assert code == 130
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["exit_code"] == 130
    assert data["interrupted"] is True


def test_write_report_protected_ignores_sigterm_during_write_and_restores_handler(
    tmp_path: Path,
):
    out_file = tmp_path / "out.json"
    observed_handlers = []
    orig_atomic = cli.atomic_text

    def spy_atomic(path, text):
        observed_handlers.append(signal.getsignal(signal.SIGTERM))
        orig_atomic(path, text)

    prev = signal.getsignal(signal.SIGTERM)
    try:
        cli.atomic_text = spy_atomic
        cli._write_report_protected('{"ok": true}', out_file)
    finally:
        cli.atomic_text = orig_atomic

    assert observed_handlers == [signal.SIG_IGN]
    assert signal.getsignal(signal.SIGTERM) == prev
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"ok": True}


def test_sigterm_during_render_does_not_lose_output(tmp_path: Path, monkeypatch, capsys):
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_project(
        proj,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
    )
    orig_render = cli.render
    rendered_with_sigterm = []

    def render_sending_sigterm(*args, **kwargs):
        rendered_with_sigterm.append(signal.getsignal(signal.SIGTERM))
        os.kill(os.getpid(), signal.SIGTERM)
        return orig_render(*args, **kwargs)

    monkeypatch.setattr(cli, "render", render_sending_sigterm)
    code = cli.main(["analyze", "--root", str(proj), "--format", "json"])
    assert code == 0
    assert rendered_with_sigterm == [signal.SIG_IGN]
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["exit_code"] == 0


def test_cancel_during_after_failed_trial_hook_marks_not_evaluated_and_skips_checkpoint(
    tmp_path: Path,
):
    proj = tmp_path / "proj"
    proj.mkdir()
    hook_marker = tmp_path / "hook_started"
    _write_project(
        proj,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(4)\n",
    )
    ckpt_file = tmp_path / "hook.ckpt.jsonl"
    hook_cmd = (
        f"{sys.executable} -c "
        f"\"import pathlib, time; pathlib.Path({str(hook_marker)!r}).write_text('1'); time.sleep(10)\""
    )
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "targeted_mutation_python",
            "analyze",
            "--root",
            str(proj),
            "--jobs",
            "1",
            "--after-failed-trial",
            hook_cmd,
            "--checkpoint",
            str(ckpt_file),
            "--format",
            "json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        deadline = time.monotonic() + 20.0
        while not hook_marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert hook_marker.exists(), "--after-failed-trial hook did not start"
        proc.send_signal(signal.SIGTERM)
        stdout, _stderr = proc.communicate(timeout=20.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert proc.returncode == 130
    payload = json.loads(stdout)
    assert payload["interrupted"] is True
    # The trial whose cleanup hook was interrupted must NOT be recorded as killed or checkpointed.
    assert all(r["status"] == "not-evaluated" for r in payload["results"])
    ckpt_lines = ckpt_file.read_text(encoding="utf-8").splitlines()
    assert len(ckpt_lines) == 1  # header only


def test_witness_verify_propagates_cancelled_trial():
    from targeted_mutation_python.campaign import Result
    from targeted_mutation_python.model import Edit
    from targeted_mutation_python.witness import verify

    edit = Edit(
        id="deadbeef",
        path="src/app.py",
        line=2,
        end_line=2,
        column=12,
        end_column=18,
        start=10,
        end=16,
        rule="comparison-operator",
        expression="x >= 5",
        replacement="(x > 5)",
    )
    res = Result(edit, "assertion-gap", "replayed")
    witness = {"import": "from app import f", "assertion": "assert f(5) is True"}

    class _CancelOriginalRunner:
        def execute(self, *args, **kwargs):
            return Trial(detail="interrupted", cancelled=True)

    checked1 = verify(_CancelOriginalRunner(), res, witness)
    assert checked1["status"] == "cancelled"

    class _CancelMutantRunner:
        def __init__(self):
            self.calls = 0

        def execute(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return Trial(
                    code=0,
                    collected=("tmt_witness_deadbeef.py::test_tmt_witness",),
                    started=("tmt_witness_deadbeef.py::test_tmt_witness",),
                    outcomes=(
                        ("tmt_witness_deadbeef.py::test_tmt_witness", "setup", "passed"),
                        ("tmt_witness_deadbeef.py::test_tmt_witness", "call", "passed"),
                    ),
                )
            return Trial(detail="interrupted", cancelled=True)

    checked2 = verify(_CancelMutantRunner(), res, witness)
    assert checked2["status"] == "cancelled"


# DF51-3: Volatile test name detection in describe_signature_diff
@pytest.mark.parametrize(
    ("missing_id", "added_id", "expected_kind"),
    [
        (
            "tests/test_api.py::test_delete[6059dae8-1234-4abc-9def-0123456789ab]",
            "tests/test_api.py::test_delete[a1b2c3d4-5678-4def-8abc-fedcba987654]",
            "UUID",
        ),
        (
            "tests/test_obj.py::test_repr[<Obj object at 0x104a3b2c0>]",
            "tests/test_obj.py::test_repr[<Obj object at 0x108f9e100>]",
            "memory address",
        ),
        (
            "tests/test_tok.py::test_token[9a8b7c6d5e4f3a2b]",
            "tests/test_tok.py::test_token[1f2e3d4c5b6a7980]",
            "hex token",
        ),
        (
            "tests/test_ts.py::test_at[2026-11-30T09:45:21.123456Z]",
            "tests/test_ts.py::test_at[2026-11-30T09:45:23.987654Z]",
            "timestamp",
        ),
        (
            "tests/test_num.py::test_epoch[1732927521]",
            "tests/test_num.py::test_epoch[1732927529]",
            "numeric ID",
        ),
    ],
)
def test_describe_signature_diff_detects_volatile_test_names(
    missing_id: str, added_id: str, expected_kind: str
):
    base = Trial(code=0, collected=(missing_id,), started=(missing_id,))
    probe = Trial(code=0, collected=(added_id,), started=(added_id,))
    diff = describe_signature_diff(probe, base)
    assert diff is not None
    assert diff["kind"] == "collected"
    assert expected_kind in diff["volatile_kinds"]
    assert diff["volatile_matches"] == 1
    assert expected_kind in diff["hint"]
    assert "ids=" in diff["hint"]


def test_describe_signature_diff_does_not_false_positive_on_fixed_names():
    base = Trial(
        code=0,
        collected=("tests/test_app.py::test_alpha[case1]", "tests/test_app.py::test_only_base"),
        started=("tests/test_app.py::test_alpha[case1]", "tests/test_app.py::test_only_base"),
    )
    probe = Trial(
        code=0,
        collected=("tests/test_app.py::test_alpha[case2]", "tests/test_app.py::test_only_probe"),
        started=("tests/test_app.py::test_alpha[case2]", "tests/test_app.py::test_only_probe"),
    )
    diff = describe_signature_diff(probe, base)
    assert diff is not None
    assert diff["kind"] == "collected"
    assert "hint" not in diff
    assert "volatile_kinds" not in diff


def test_describe_signature_diff_does_not_false_positive_when_templates_differ():
    base = Trial(
        code=0,
        collected=("tests/test_a.py::test_one[6059dae8-1234-4abc-9def-0123456789ab]",),
        started=("tests/test_a.py::test_one[6059dae8-1234-4abc-9def-0123456789ab]",),
    )
    probe = Trial(
        code=0,
        collected=("tests/test_b.py::test_two[a1b2c3d4-5678-4def-8abc-fedcba987654]",),
        started=("tests/test_b.py::test_two[a1b2c3d4-5678-4def-8abc-fedcba987654]",),
    )
    diff = describe_signature_diff(probe, base)
    assert diff is not None
    assert "hint" not in diff


def test_describe_signature_diff_ignores_numbers_in_filenames_and_reports_only_changed_kinds():
    # File/function name numeric differences must not trigger parametrize ID hint.
    base_file = Trial(
        code=0,
        collected=("tests/test_release_123456.py::test_smoke",),
        started=("tests/test_release_123456.py::test_smoke",),
    )
    probe_file = Trial(
        code=0,
        collected=("tests/test_release_234567.py::test_smoke",),
        started=("tests/test_release_234567.py::test_smoke",),
    )
    file_diff = describe_signature_diff(probe_file, base_file)
    assert file_diff is not None
    assert "hint" not in file_diff

    # Composite parametrize ID where only timestamp changed (numeric suffix unchanged).
    base_comp = Trial(
        code=0,
        collected=("tests/test_ts.py::test_x[2026-11-30T09:45:21Z-123456]",),
        started=("tests/test_ts.py::test_x[2026-11-30T09:45:21Z-123456]",),
    )
    probe_comp = Trial(
        code=0,
        collected=("tests/test_ts.py::test_x[2026-11-30T09:45:29Z-123456]",),
        started=("tests/test_ts.py::test_x[2026-11-30T09:45:29Z-123456]",),
    )
    comp_diff = describe_signature_diff(probe_comp, base_comp)
    assert comp_diff is not None
    assert comp_diff["volatile_kinds"] == ["timestamp"]
    assert "numeric ID" not in comp_diff["hint"]

    # Multiple cases sharing the same template where only timestamps changed (fixed numeric IDs preserved).
    base_multi = Trial(
        code=0,
        collected=(
            "tests/test_ts.py::test_x[123456-2026-11-30T09:45:21Z]",
            "tests/test_ts.py::test_x[654321-2026-11-30T09:45:22Z]",
        ),
        started=(
            "tests/test_ts.py::test_x[123456-2026-11-30T09:45:21Z]",
            "tests/test_ts.py::test_x[654321-2026-11-30T09:45:22Z]",
        ),
    )
    probe_multi = Trial(
        code=0,
        collected=(
            "tests/test_ts.py::test_x[123456-2026-11-30T09:45:31Z]",
            "tests/test_ts.py::test_x[654321-2026-11-30T09:45:32Z]",
        ),
        started=(
            "tests/test_ts.py::test_x[123456-2026-11-30T09:45:31Z]",
            "tests/test_ts.py::test_x[654321-2026-11-30T09:45:32Z]",
        ),
    )
    multi_diff = describe_signature_diff(probe_multi, base_multi)
    assert multi_diff is not None
    assert multi_diff["volatile_kinds"] == ["timestamp"]
    assert "numeric ID" not in multi_diff["hint"]

    # Parametrize ID containing "::" inside brackets still detects volatile UUID.
    base_ns = Trial(
        code=0,
        collected=("tests/test_ns.py::test_x[ns::6059dae8-1234-4abc-9def-0123456789ab]",),
        started=("tests/test_ns.py::test_x[ns::6059dae8-1234-4abc-9def-0123456789ab]",),
    )
    probe_ns = Trial(
        code=0,
        collected=("tests/test_ns.py::test_x[ns::a1b2c3d4-5678-4def-8abc-fedcba987654]",),
        started=("tests/test_ns.py::test_x[ns::a1b2c3d4-5678-4def-8abc-fedcba987654]",),
    )
    ns_diff = describe_signature_diff(probe_ns, base_ns)
    assert ns_diff is not None
    assert ns_diff["volatile_kinds"] == ["UUID"]


@pytest.mark.parametrize("fmt", ["json", "jsonl"])
def test_sigterm_during_baseline_error_formatting_still_emits_structured_output(
    tmp_path: Path, monkeypatch, capsys, fmt: str
):
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_project(
        proj,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_fail():\n    assert f(5) is False\n",
    )
    orig_to_dict = BaselineError.to_dict
    seen_handlers = []

    def to_dict_sending_sigterm(self):
        seen_handlers.append(signal.getsignal(signal.SIGTERM))
        os.kill(os.getpid(), signal.SIGTERM)
        return orig_to_dict(self)

    monkeypatch.setattr(BaselineError, "to_dict", to_dict_sending_sigterm)
    code = cli.main(["analyze", "--root", str(proj), "--format", fmt])
    assert code == 1
    assert seen_handlers == [signal.SIG_IGN]
    captured = capsys.readouterr()
    assert captured.out.strip()
    if fmt == "json":
        payload = json.loads(captured.out)
        assert payload["error"]["kind"] == "ordinary-baseline-failed"
    else:
        payload = json.loads(captured.out.splitlines()[0])
        assert payload["type"] == "error"
        assert payload["kind"] == "ordinary-baseline-failed"


# DF51-4: Real pytest parametrize with uuid4() -> instrumented baseline error includes hint in stderr and JSON
def test_instrumented_baseline_uuid_parametrize_reports_volatile_hint(
    tmp_path: Path, capsys
):
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_project(
        proj,
        "def qualifies(x):\n    return x >= 5\n",
        (
            "import uuid\n"
            "import pytest\n"
            "from app import qualifies\n"
            "@pytest.mark.parametrize('req_id', [str(uuid.uuid4())])\n"
            "def test_qualifies(req_id):\n"
            "    assert req_id\n"
            "    assert qualifies(5)\n"
        ),
    )
    code = cli.main(["analyze", "--root", str(proj), "--format", "json"])
    assert code == 1
    captured = capsys.readouterr()
    assert "hint: test node IDs appear to contain run-specific values (UUID)" in captured.err
    payload = json.loads(captured.out)
    sig_diff = payload["error"]["signature_diff"]
    assert sig_diff["kind"] == "collected"
    assert sig_diff["volatile_kinds"] == ["UUID"]
    assert sig_diff["volatile_matches"] == 1
    assert "UUID" in sig_diff["hint"]


def test_error_reason_includes_volatile_hint_for_trial_inventory_mismatch():
    base = Trial(
        code=0,
        collected=("tests/test_api.py::test_req[6059dae8-1234-4abc-9def-0123456789ab]",),
        started=("tests/test_api.py::test_req[6059dae8-1234-4abc-9def-0123456789ab]",),
    )
    trial = Trial(
        code=0,
        collected=("tests/test_api.py::test_req[a1b2c3d4-5678-4def-8abc-fedcba987654]",),
        started=("tests/test_api.py::test_req[a1b2c3d4-5678-4def-8abc-fedcba987654]",),
    )
    reason = error_reason(trial, base, "invalid")
    assert "run-specific values (UUID)" in reason


# PICT matrix verification (verification/pict/v051-dogfood.tsv)
def _load_pict_rows():
    pict_path = (
        Path(__file__).resolve().parents[1]
        / "verification"
        / "pict"
        / "v051-dogfood.tsv"
    )
    with pict_path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.mark.parametrize("row", _load_pict_rows())
def test_v051_pict_matrix(row, tmp_path: Path, monkeypatch, capsys):
    feature = row["Feature"]
    phase = row["Phase"]
    volatile_kind = row["VolatileKind"]
    output_mode = row["OutputMode"]
    checkpoint_mode = row["Checkpoint"]

    if feature == "volatile_names":
        samples = {
            "uuid": (
                "t.py::test_x[6059dae8-1234-4abc-9def-0123456789ab]",
                "t.py::test_x[a1b2c3d4-5678-4def-8abc-fedcba987654]",
                "UUID",
            ),
            "mem_addr": (
                "t.py::test_x[<X at 0x104a3b2c0>]",
                "t.py::test_x[<X at 0x108f9e100>]",
                "memory address",
            ),
            "hex_token": (
                "t.py::test_x[9a8b7c6d5e4f3a2b]",
                "t.py::test_x[1f2e3d4c5b6a7980]",
                "hex token",
            ),
            "timestamp": (
                "t.py::test_x[2026-11-30T09:45:21Z]",
                "t.py::test_x[2026-11-30T09:45:29Z]",
                "timestamp",
            ),
            "numeric_id": (
                "t.py::test_x[1732927521]",
                "t.py::test_x[1732927529]",
                "numeric ID",
            ),
            "fixed_diff": (
                "t.py::test_alpha",
                "t.py::test_beta",
                None,
            ),
        }
        missing_id, added_id, expected = samples[volatile_kind]
        base = Trial(code=0, collected=(missing_id,), started=(missing_id,))
        probe = Trial(code=0, collected=(added_id,), started=(added_id,))
        diff = describe_signature_diff(probe, base)
        assert diff is not None
        if expected is None:
            assert "hint" not in diff
        else:
            assert expected in diff["volatile_kinds"]
            assert expected in diff["hint"]
        if phase == "baseline_mismatch":
            err = BaselineError("instrumented", "differed", probe, signature_diff=diff)
            payload = err.to_dict()["error"]["signature_diff"]
            lines = "\n".join(err.format_lines())
            if expected is None:
                assert "hint" not in payload
                assert "hint:" not in lines
            else:
                assert expected in payload["hint"]
                assert "hint:" in lines
        else:
            reason = error_reason(probe, base, "invalid")
            if expected is None:
                assert "run-specific values" not in reason
            else:
                assert expected in reason
        return

    # feature == "sigterm_interrupt"
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_project(
        proj,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_f():\n    assert f(5)\n    assert not f(3)\n",
    )
    fmt_map = {
        "stdout_json": ("json", None),
        "stdout_jsonl": ("jsonl", None),
        "file_json": ("json", tmp_path / "out.json"),
        "text": ("text", None),
    }
    fmt, out_file = fmt_map[output_mode]
    args = ["analyze", "--root", str(proj), "--format", fmt]
    if out_file is not None:
        args.extend(["--output", str(out_file)])
    if checkpoint_mode == "on":
        args.extend(["--checkpoint", str(tmp_path / "ckpt.jsonl")])

    if phase == "setup":
        monkeypatch.setattr(Workspace, "prepare", lambda self: (_ for _ in ()).throw(KeyboardInterrupt()))
    elif phase == "baseline":
        from targeted_mutation_python.runner import Runner

        monkeypatch.setattr(Runner, "execute", lambda self, *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    else:
        from targeted_mutation_python.campaign import Campaign

        orig_eval = Campaign._evaluate
        calls = 0

        def _stop_second(self, *a, **k):
            nonlocal calls
            calls += 1
            if calls == 1:
                return orig_eval(self, *a, **k)
            raise KeyboardInterrupt

        monkeypatch.setattr(Campaign, "_evaluate", _stop_second)

    code = cli.main(args)
    assert code == 130
    captured = capsys.readouterr()
    assert "analysis interrupted" in captured.err
    raw = out_file.read_text(encoding="utf-8") if out_file is not None else captured.out
    assert raw.strip()
    if fmt == "json":
        parsed = json.loads(raw)
        assert parsed["interrupted"] is True
        assert parsed["exit_code"] == 130
    elif fmt == "jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        summary = next(r for r in rows if r["type"] == "summary")
        assert summary["interrupted"] is True
        assert summary["exit_code"] == 130
