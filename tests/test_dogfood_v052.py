"""Tests for v0.5.2 cross-language dogfooding feedback fixes."""

from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import Campaign, Options
from targeted_mutation_python.checkpoint import identity
from targeted_mutation_python.runner import (
    Runner,
    Trial,
    describe_signature_diff,
)
from targeted_mutation_python.scope import OMIT, select
from targeted_mutation_python.workspace import Workspace


def _write_project(root: Path, src_code: str, test_code: str, extra_toml: str = "") -> None:
    pyproject = "[project]\nname = 'demo'\nversion = '0.1.0'\n"
    if extra_toml:
        pyproject += "\n" + textwrap.dedent(extra_toml).lstrip()
    (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "app.py").write_text(textwrap.dedent(src_code), encoding="utf-8")
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_app.py").write_text(textwrap.dedent(test_code), encoding="utf-8")


# DF52-1: .hypothesis/ excluded from snapshot, checkpoint identity, and working tree
def test_hypothesis_dir_omitted_from_snapshot_and_checkpoint_identity(tmp_path):
    _write_project(
        tmp_path,
        """
        def clamp(x):
            return x if x >= 0 else 0
        """,
        """
        from pathlib import Path
        from app import clamp

        def test_clamp():
            # Simulate Hypothesis writing failure cache relative to cwd.
            cache = Path(".hypothesis") / "examples"
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "abc123").write_text("example-data", encoding="utf-8")
            assert clamp(1) == 1
            assert clamp(-1) == 0
        """,
    )
    assert ".hypothesis" in OMIT

    # Pre-existing .hypothesis/ in working tree must not be copied into seed.
    hyp_dir = tmp_path / ".hypothesis" / "examples"
    hyp_dir.mkdir(parents=True)
    (hyp_dir / "old").write_text("v1", encoding="utf-8")

    storage1 = tmp_path / "_storage1"
    storage1.mkdir()
    ws1 = Workspace(tmp_path, storage1, excluded=(storage1,))
    ws1.prepare()
    assert not (ws1.seed / ".hypothesis").exists()
    id1 = identity(ws1.seed, {"profile": "targeted"}, [])

    # Mutating .hypothesis/ in working tree must not change checkpoint identity by default.
    (hyp_dir / "old").write_text("v2-changed", encoding="utf-8")
    (hyp_dir / "new").write_text("extra", encoding="utf-8")
    storage2 = tmp_path / "_storage2"
    storage2.mkdir()
    ws2 = Workspace(tmp_path, storage2, excluded=(storage1, storage2))
    ws2.prepare()
    assert not (ws2.seed / ".hypothesis").exists()
    id2 = identity(ws2.seed, {"profile": "targeted"}, [])
    assert id1 == id2

    # Explicitly opting in via copy_include copies .hypothesis/ and reflects it in checkpoint identity.
    storage3 = tmp_path / "_storage3"
    storage3.mkdir()
    ws3 = Workspace(
        tmp_path,
        storage3,
        excluded=(storage1, storage2, storage3),
        include_patterns=(".hypothesis",),
    )
    ws3.prepare()
    assert (ws3.seed / ".hypothesis" / "examples" / "old").read_text(encoding="utf-8") == "v2-changed"
    id3 = identity(ws3.seed, {"profile": "targeted"}, [])
    assert id3 != id2

    (hyp_dir / "old").write_text("v3-changed", encoding="utf-8")
    storage4 = tmp_path / "_storage4"
    storage4.mkdir()
    ws4 = Workspace(
        tmp_path,
        storage4,
        excluded=(storage1, storage2, storage3, storage4),
        include_patterns=(".hypothesis",),
    )
    ws4.prepare()
    id4 = identity(ws4.seed, {"profile": "targeted"}, [])
    assert id4 != id3


def test_copy_include_hypothesis_enables_saved_counterexample_in_trials(tmp_path, capsys):
    _write_project(
        tmp_path,
        """
        def check(x):
            return x >= 10
        """,
        """
        from pathlib import Path
        from app import check

        def test_with_saved_example():
            assert check(15)
            assert not check(9)
            example_file = Path(".hypothesis") / "examples" / "boundary"
            if example_file.is_file():
                val = int(example_file.read_text(encoding="utf-8").strip())
                assert check(val)
        """,
    )
    hyp_dir = tmp_path / ".hypothesis" / "examples"
    hyp_dir.mkdir(parents=True)
    (hyp_dir / "boundary").write_text("10\n", encoding="utf-8")

    # By default .hypothesis is excluded, so x >= 10 -> x > 10 survives (val=10 not loaded).
    code_default = cli.main(["analyze", "--root", str(tmp_path), "--format", "json"])
    assert code_default == 2
    payload_default = json.loads(capsys.readouterr().out)
    assert payload_default["counts"]["survived"] >= 1

    # With --copy-include .hypothesis, the saved example is copied into snapshots and kills the mutant.
    code_included = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--copy-include",
            ".hypothesis",
            "--format",
            "json",
        ]
    )
    assert code_included == 0
    payload_included = json.loads(capsys.readouterr().out)
    assert payload_included["counts"]["survived"] == 0
    assert payload_included["counts"]["killed"] >= 1


def test_copy_include_hypothesis_symlink_target_and_copy_exclude_precedence(tmp_path, capsys):
    _write_project(
        tmp_path,
        """
        def check(x):
            return x >= 10
        """,
        """
        from pathlib import Path
        from app import check

        def test_with_saved_example():
            assert check(15)
            assert not check(9)
            example_file = Path(".hypothesis") / "examples" / "boundary"
            if example_file.is_file():
                val = int(example_file.read_text(encoding="utf-8").strip())
                assert check(val)
        """,
    )
    target_dir = tmp_path / "fixtures" / ".hypothesis" / "examples"
    target_dir.mkdir(parents=True)
    (target_dir / "boundary").write_text("10\n", encoding="utf-8")
    (tmp_path / ".hypothesis").symlink_to(Path("fixtures") / ".hypothesis")

    # --copy-include .hypothesis also copies its in-repo symlink target fixtures/.hypothesis.
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--copy-include",
            ".hypothesis",
            "--format",
            "json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["survived"] == 0

    # Explicit --copy-exclude on the target still takes precedence over --copy-include.
    storage = tmp_path / "_storage_excl"
    storage.mkdir()
    ws = Workspace(
        tmp_path,
        storage,
        excluded=(storage,),
        patterns=("fixtures/.hypothesis",),
        include_patterns=(".hypothesis",),
    )
    ws.prepare()
    assert not (ws.seed / "fixtures" / ".hypothesis").exists()


def test_trial_writes_to_hypothesis_do_not_dirty_working_tree(tmp_path, capsys):
    _write_project(
        tmp_path,
        """
        def clamp(x):
            return x if x >= 0 else 0
        """,
        """
        from pathlib import Path
        from app import clamp

        def test_clamp():
            cache = Path(".hypothesis") / "examples"
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "trial.fail").write_text("repro", encoding="utf-8")
            assert clamp(0) == 0
            assert clamp(1) == 1
            assert clamp(-1) == 0
        """,
    )
    assert not (tmp_path / ".hypothesis").exists()
    code = cli.main(["analyze", "--root", str(tmp_path), "--format", "json"])
    assert code in (0, 2)
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["killed"] >= 1
    assert not (tmp_path / ".hypothesis").exists()


# DF52-2: [tool.tmt].pytest_args and runner-specific override + CLI override
def test_pyproject_pytest_args_applied_and_overridden_by_runner_and_cli(tmp_path):
    parser = cli.analysis_parser()

    # 1. Base [tool.tmt].pytest_args
    opts = parser.parse_intermixed_args(["--root", str(tmp_path)])
    cli.apply_project_config(
        opts,
        {"pytest_args": ["-o", "addopts=", "--tb=short"]},
        ["--root", str(tmp_path)],
    )
    assert opts.pytest_args == ["-o", "addopts=", "--tb=short"]

    # 2. Runner-specific [tool.tmt.spawn].pytest_args overrides base
    opts2 = parser.parse_intermixed_args(["--root", str(tmp_path)])
    cli.apply_project_config(
        opts2,
        {
            "pytest_args": ["-q"],
            "spawn": {"pytest_args": ["-o", "timeout=30"]},
        },
        ["--root", str(tmp_path)],
    )
    assert opts2.pytest_args == ["-o", "timeout=30"]

    # 3. Invalid type raises ValueError
    opts3 = parser.parse_intermixed_args(["--root", str(tmp_path)])
    with pytest.raises(ValueError, match="pytest_args must be a list of strings"):
        cli.apply_project_config(
            opts3,
            {"pytest_args": "-q"},
            ["--root", str(tmp_path)],
        )


def test_pyproject_pytest_args_e2e_and_cli_override(tmp_path, capsys):
    _write_project(
        tmp_path,
        """
        def check(x):
            return x >= 5
        """,
        """
        import pytest
        from app import check

        @pytest.mark.slow
        def test_slow_one():
            assert check(5)

        @pytest.mark.slow
        def test_slow_two():
            assert check(6)

        def test_fast():
            assert check(5)
            assert not check(4)
        """,
        extra_toml="""
        [tool.pytest.ini_options]
        markers = ["slow: slow test"]

        [tool.tmt]
        pytest_args = ["-m", "not slow"]
        """,
    )
    # Without CLI --, [tool.tmt].pytest_args = ["-m", "not slow"] runs only test_fast (1 test).
    ckpt = tmp_path / "run.ckpt"
    code = cli.main(
        ["analyze", "--root", str(tmp_path), "--checkpoint", str(ckpt), "--format", "json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["tests"] == 1
    assert all(r.get("test") == "tests/test_app.py::test_fast" for r in payload["results"] if r.get("test"))

    # Re-running with identical CLI pytest_args reuses the checkpoint.
    code_reuse = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
            "--",
            "-m",
            "not slow",
        ]
    )
    assert code_reuse == 0
    payload_reuse = json.loads(capsys.readouterr().out)
    assert payload_reuse["counts"]["resumed"] == payload["counts"]["candidates"]

    # Changing effective pytest_args rejects the checkpoint as identity mismatch.
    code_mismatch = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
            "--",
            "-m",
            "slow",
        ]
    )
    assert code_mismatch == 1
    assert "checkpoint identity changed" in capsys.readouterr().err

    # Explicit empty CLI -- overrides [tool.tmt].pytest_args and runs all 3 tests.
    code2 = cli.main(["analyze", "--root", str(tmp_path), "--format", "json", "--"])
    assert code2 == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert payload2["counts"]["tests"] == 3

    # Explicit CLI -- -m slow overrides [tool.tmt].pytest_args and runs only the 2 slow tests.
    code3 = cli.main(
        ["analyze", "--root", str(tmp_path), "--format", "json", "--", "-m", "slow"]
    )
    assert code3 in (0, 2)
    payload3 = json.loads(capsys.readouterr().out)
    assert payload3["counts"]["tests"] == 2
    observed_tests3 = {r["test"] for r in payload3["results"] if r.get("test")}
    assert observed_tests3
    assert observed_tests3 <= {
        "tests/test_app.py::test_slow_one",
        "tests/test_app.py::test_slow_two",
    }

    # --no-config ignores [tool.tmt].pytest_args and runs all 3 tests.
    code4 = cli.main(["analyze", "--root", str(tmp_path), "--no-config", "--format", "json"])
    assert code4 == 0
    payload4 = json.loads(capsys.readouterr().out)
    assert payload4["counts"]["tests"] == 3


# DF52-3: Trial timeout detail leads with effective trial timeout limit
def test_trial_timeout_detail_leads_with_effective_limit(tmp_path, capsys):
    _write_project(
        tmp_path,
        """
        def f(x):
            return x >= 5
        """,
        """
        import time
        from app import f

        def test_fast():
            assert True

        def test_slow_on_mutant():
            if f(4):
                time.sleep(5)
            assert f(5)
        """,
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
    for item in timeouts:
        assert item["detail"].startswith("trial timed out after 0.8s")


def test_trial_timeout_detail_variants(tmp_path, monkeypatch):
    _write_project(
        tmp_path,
        "def f(x):\n    return x >= 5\n",
        "from app import f\ndef test_a():\n    assert f(5)\n",
    )
    storage = tmp_path / "_storage"
    storage.mkdir()
    ws = Workspace(tmp_path, storage, excluded=(storage,))
    ws.prepare()
    sel = select(tmp_path, [], [], None, ())
    campaign = Campaign(tmp_path, sel, Options())
    sites = campaign._sites(ws.seed)
    edit = campaign._edits(sites, {}, ws.seed, {})[0]

    # Case 1: no progress file, empty log
    runner = Runner(ws, timeout=12.5, args=())
    monkeypatch.setattr(runner, "_run_spawned", lambda *a, **kw: (None, True))
    trial_empty = runner.execute("physical", edit=edit)
    assert trial_empty.timed_out
    assert trial_empty.detail == "trial timed out after 12.5s"

    # Case 2: progress file with completed only (no currently running test)
    def _fake_completed_only(sandbox, project, request, response, log, extra_env=None):
        progress = sandbox / "baseline_progress.jsonl"
        progress.write_text(
            json.dumps({"e": "collected", "n": 2})
            + "\n"
            + json.dumps({"e": "start", "nodeid": "tests/test_app.py::test_a", "wall": 1.0})
            + "\n"
            + json.dumps({"e": "end", "nodeid": "tests/test_app.py::test_a", "wall": 1.1, "d": 0.1})
            + "\n",
            encoding="utf-8",
        )
        log.write_text("some pytest log\n", encoding="utf-8")
        return None, True

    monkeypatch.setattr(runner, "_run_spawned", _fake_completed_only)
    trial_completed = runner.execute("physical", edit=edit)
    assert trial_completed.timed_out
    assert trial_completed.detail.startswith(
        "trial timed out after 12.5s; completed 1/2 tests before timeout"
    )
    assert "some pytest log" in trial_completed.detail


# DF52-4: Volatile test name hint includes redacted example nodeid
def test_volatile_test_name_hint_includes_redacted_example():
    base = Trial(
        code=0,
        collected=("tests/test_route.py::test_req[route-11111111-2222-3333-4444-555555555555]",),
        started=("tests/test_route.py::test_req[route-11111111-2222-3333-4444-555555555555]",),
        outcomes=(
            ("tests/test_route.py::test_req[route-11111111-2222-3333-4444-555555555555]", "setup", "passed"),
            ("tests/test_route.py::test_req[route-11111111-2222-3333-4444-555555555555]", "call", "passed"),
        ),
    )
    probe = Trial(
        code=0,
        collected=("tests/test_route.py::test_req[route-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]",),
        started=("tests/test_route.py::test_req[route-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]",),
        outcomes=(
            ("tests/test_route.py::test_req[route-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]", "setup", "passed"),
            ("tests/test_route.py::test_req[route-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]", "call", "passed"),
        ),
    )
    diff = describe_signature_diff(probe, base)
    assert diff is not None
    assert "tests/test_route.py::test_req[route-<uuid>]" in diff["hint"]

    # Multiple matches select deterministically (sorted first).
    base_multi = Trial(
        code=0,
        collected=(
            "tests/test_z.py::test_z[11111111-2222-3333-4444-555555555555]",
            "tests/test_a.py::test_a[0x7f000001]",
        ),
    )
    probe_multi = Trial(
        code=0,
        collected=(
            "tests/test_z.py::test_z[aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]",
            "tests/test_a.py::test_a[0x7f000099]",
        ),
    )
    diff_multi = describe_signature_diff(probe_multi, base_multi)
    assert diff_multi is not None
    assert diff_multi["volatile_matches"] == 2
    assert "tests/test_a.py::test_a[<addr>]" in diff_multi["hint"]


# PICT matrix test covering verification/pict/v052-dogfood.tsv
def _load_pict_rows():
    tsv = Path(__file__).resolve().parents[1] / "verification" / "pict" / "v052-dogfood.tsv"
    with tsv.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.mark.parametrize("row", _load_pict_rows())
def test_v052_pict_matrix(row, tmp_path, monkeypatch, capsys):
    feature = row["Feature"]
    if feature == "hypothesis_omit":
        assert ".hypothesis" in OMIT
    elif feature == "pytest_args":
        source = row["ConfigSource"]
        extra_toml = ""
        cli_args = ["analyze", "--root", str(tmp_path), "--format", "json"]
        expected_tests = 3
        if source == "base_table":
            extra_toml = '[tool.tmt]\npytest_args = ["-k", "test_one"]\n'
            expected_tests = 1
        elif source == "runner_table":
            extra_toml = (
                '[tool.tmt]\npytest_args = ["-k", "test_one"]\n'
                '[tool.tmt.spawn]\npytest_args = ["-k", "test_one or test_two"]\n'
            )
            expected_tests = 2
        elif source == "cli_override":
            extra_toml = '[tool.tmt]\npytest_args = ["-k", "test_one"]\n'
            cli_args.extend(["--", "-k", "test_two or test_three"])
            expected_tests = 2
        elif source == "cli_empty_override":
            extra_toml = '[tool.tmt]\npytest_args = ["-k", "test_one"]\n'
            cli_args.append("--")
            expected_tests = 3
        _write_project(
            tmp_path,
            "def f(x):\n    return x >= 5\n",
            """
            from app import f
            def test_one():
                assert f(5)
            def test_two():
                assert not f(4)
            def test_three():
                assert f(6)
            """,
            extra_toml=extra_toml,
        )
        code = cli.main(cli_args)
        assert code in (0, 2)
        payload = json.loads(capsys.readouterr().out)
        assert payload["counts"]["tests"] == expected_tests
    elif feature == "trial_timeout_detail":
        _write_project(
            tmp_path,
            "def f(x):\n    return x >= 5\n",
            "from app import f\ndef test_a():\n    assert f(5)\n",
        )
        storage = tmp_path / "_storage"
        storage.mkdir()
        ws = Workspace(tmp_path, storage, excluded=(storage,))
        ws.prepare()
        sel = select(tmp_path, [], [], None, ())
        campaign = Campaign(tmp_path, sel, Options())
        sites = campaign._sites(ws.seed)
        edit = campaign._edits(sites, {}, ws.seed, {})[0]
        runner = Runner(ws, timeout=7.5, args=())
        progress_kind = row["TimeoutProgress"]

        def _fake(sandbox, project, request, response, log, extra_env=None):
            if progress_kind == "running_and_completed":
                (sandbox / "baseline_progress.jsonl").write_text(
                    json.dumps({"e": "collected", "n": 2})
                    + "\n"
                    + json.dumps({"e": "start", "nodeid": "tests/test_app.py::test_a", "wall": 1.0})
                    + "\n"
                    + json.dumps({"e": "end", "nodeid": "tests/test_app.py::test_a", "wall": 1.1, "d": 0.1})
                    + "\n"
                    + json.dumps({"e": "start", "nodeid": "tests/test_app.py::test_b", "wall": 1.2})
                    + "\n",
                    encoding="utf-8",
                )
            elif progress_kind == "completed_only":
                (sandbox / "baseline_progress.jsonl").write_text(
                    json.dumps({"e": "collected", "n": 2})
                    + "\n"
                    + json.dumps({"e": "start", "nodeid": "tests/test_app.py::test_a", "wall": 1.0})
                    + "\n"
                    + json.dumps({"e": "end", "nodeid": "tests/test_app.py::test_a", "wall": 1.1, "d": 0.1})
                    + "\n",
                    encoding="utf-8",
                )
            return None, True

        monkeypatch.setattr(runner, "_run_spawned", _fake)
        trial = runner.execute("physical", edit=edit)
        assert trial.timed_out
        assert trial.detail.startswith("trial timed out after 7.5s")
    elif feature == "volatile_hint_example":
        count = row["VolatileCount"]
        if count == "single":
            base = Trial(collected=("t.py::test_x[11111111-2222-3333-4444-555555555555]",))
            probe = Trial(collected=("t.py::test_x[aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]",))
            diff = describe_signature_diff(probe, base)
            assert "t.py::test_x[<uuid>]" in diff["hint"]
        else:
            base = Trial(
                collected=(
                    "t.py::test_b[11111111-2222-3333-4444-555555555555]",
                    "t.py::test_a[0x12345678]",
                )
            )
            probe = Trial(
                collected=(
                    "t.py::test_b[aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee]",
                    "t.py::test_a[0x87654321]",
                )
            )
            diff = describe_signature_diff(probe, base)
            assert "t.py::test_a[<addr>]" in diff["hint"]
