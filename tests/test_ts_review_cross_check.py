"""Regression and PICT matrix tests for TS review cross-check items (A, B, C, E, F, H, I, K, M)."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import types
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.checkpoint import identity
from targeted_mutation_python.revert import reversions
from targeted_mutation_python.runner import Runner
from targeted_mutation_python.scope import select
from targeted_mutation_python.workspace import Workspace

PICT_TSV = (
    Path(__file__).resolve().parents[1]
    / "verification"
    / "pict"
    / "ts-review-cross-check.tsv"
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


def test_a_directory_exclusion_respects_package_and_project_root(tmp_path: Path):
    """A: src/build/rules.py and src/docs.local/helper.py are discovered and snapshotted, while root build/dist/docs.local and package-root build/dist are omitted."""
    (tmp_path / "src" / "build").mkdir(parents=True)
    (tmp_path / "src" / "build" / "rules.py").write_text(
        "def ok(x):\n    return x >= 5\n", encoding="utf-8"
    )
    (tmp_path / "src" / "dist").mkdir(parents=True)
    (tmp_path / "src" / "dist" / "calc.py").write_text(
        "def calc(x):\n    return x > 1\n", encoding="utf-8"
    )
    (tmp_path / "src" / "docs.local").mkdir(parents=True)
    (tmp_path / "src" / "docs.local" / "helper.py").write_text(
        "def helper(x):\n    return x < 3\n", encoding="utf-8"
    )
    # Root build/dist/docs.local should be omitted
    for name in ("build", "dist", "docs.local"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "ignored.py").write_text("x = 1\n", encoding="utf-8")
    # Subpackage with pyproject.toml: its build/dist should be omitted
    (tmp_path / "src" / "subpkg").mkdir(parents=True)
    (tmp_path / "src" / "subpkg" / "pyproject.toml").write_text(
        "[project]\nname='subpkg'\n", encoding="utf-8"
    )
    (tmp_path / "src" / "subpkg" / "build").mkdir(parents=True)
    (tmp_path / "src" / "subpkg" / "build" / "gen.py").write_text(
        "y = 2\n", encoding="utf-8"
    )

    sel = select(tmp_path, [], [])
    assert "src/build/rules.py" in sel.paths
    assert "src/dist/calc.py" in sel.paths
    assert "src/docs.local/helper.py" in sel.paths
    assert "src/subpkg/build/gen.py" not in sel.paths

    storage = tmp_path / ".storage"
    storage.mkdir()
    ws = Workspace(tmp_path, storage)
    ws.prepare()
    assert (ws.seed / "src" / "build" / "rules.py").is_file()
    assert (ws.seed / "src" / "dist" / "calc.py").is_file()
    assert (ws.seed / "src" / "docs.local" / "helper.py").is_file()
    assert not (ws.seed / "build").exists()
    assert not (ws.seed / "dist").exists()
    assert not (ws.seed / "docs.local").exists()
    assert not (ws.seed / "src" / "subpkg" / "build").exists()


def test_b_checkpoint_identity_tracks_editable_nested_build_and_hidden_dirs(
    tmp_path: Path, monkeypatch
):
    """B: Changes in editable dependency src/build/helper.py or .internal/helper.py invalidate checkpoint identity."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "app.py").write_text("x = 1\n", encoding="utf-8")

    editable = tmp_path / "editable_dep"
    (editable / "src" / "build").mkdir(parents=True)
    build_helper = editable / "src" / "build" / "helper.py"
    build_helper.write_text("VAL = 1\n", encoding="utf-8")
    (editable / ".internal").mkdir(parents=True)
    hidden_helper = editable / ".internal" / "helper.py"
    hidden_helper.write_text("H = 1\n", encoding="utf-8")

    fake_dist = types.SimpleNamespace(
        name="editable-dep",
        version="0.1.0",
        read_text=lambda filename: json.dumps(
            {"url": editable.as_uri(), "dir_info": {"editable": True}}
        )
        if filename == "direct_url.json"
        else None,
    )
    monkeypatch.setattr(
        "targeted_mutation_python.checkpoint.importlib.metadata.distributions",
        lambda: [fake_dist],
    )

    id1 = identity(project, {"mode": "test"}, [])
    build_helper.write_text("VAL = 2\n", encoding="utf-8")
    id2 = identity(project, {"mode": "test"}, [])
    assert id1 != id2

    hidden_helper.write_text("H = 2\n", encoding="utf-8")
    id3 = identity(project, {"mode": "test"}, [])
    assert id2 != id3


def test_c_git_revert_occurrence_counted_before_line_filtering(tmp_path: Path):
    """C: Partial --lines selection of a second identical hunk keeps occurrence 1 instead of colliding with occurrence 0."""
    src = tmp_path / "src"
    src.mkdir()
    target = src / "dup.py"
    old_text = (
        "def first():\n"
        "    return 5\n"
        "\n"
        "def second():\n"
        "    return 5\n"
    )
    new_text = (
        "def first():\n"
        "    return 4\n"
        "\n"
        "def second():\n"
        "    return 4\n"
    )
    target.write_text(new_text, encoding="utf-8")
    previous = {"src/dup.py": old_text.encode("utf-8")}

    full_sel = select(tmp_path, ["src/dup.py"], [])
    full_edits = reversions(tmp_path, full_sel, previous)
    assert len(full_edits) == 2
    assert full_edits[0].id != full_edits[1].id

    second_only_sel = select(tmp_path, ["src/dup.py"], ["src/dup.py:5"])
    second_only_edits = reversions(tmp_path, second_only_sel, previous)
    assert len(second_only_edits) == 1
    assert second_only_edits[0].id == full_edits[1].id
    assert second_only_edits[0].id != full_edits[0].id


def test_e_literal_existing_exclude_path_with_brackets(tmp_path: Path):
    """E: --exclude on an existing path containing brackets excludes that file literally without globbing siblings."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "rules[1].py").write_text("def a(x):\n    return x >= 1\n", encoding="utf-8")
    (src / "rules1.py").write_text("def b(x):\n    return x >= 2\n", encoding="utf-8")

    sel = select(tmp_path, [], [], exclude=("src/rules[1].py",))
    assert "src/rules[1].py" not in sel.paths
    assert "src/rules1.py" in sel.paths

    storage = tmp_path / ".storage"
    storage.mkdir()
    ws = Workspace(tmp_path, storage, patterns=("src/rules[1].py",))
    ws.prepare()
    assert not (ws.seed / "src" / "rules[1].py").exists()
    assert (ws.seed / "src" / "rules1.py").is_file()

    # Symlink exclusion must exclude the symlink itself, not its target directory
    sym_root = tmp_path / "sym"
    (sym_root / "assets").mkdir(parents=True)
    (sym_root / "assets" / "data.txt").write_text("ok", encoding="utf-8")
    (sym_root / "alias").symlink_to(sym_root / "assets")
    sym_storage = tmp_path / ".sym_storage"
    sym_storage.mkdir()
    ws_sym = Workspace(sym_root, sym_storage, patterns=("alias",))
    ws_sym.prepare()
    assert not (ws_sym.seed / "alias").exists()
    assert not (ws_sym.seed / "alias").is_symlink()
    assert (ws_sym.seed / "assets" / "data.txt").is_file()

    # Backslash in filename on POSIX must not be treated as path separator
    if os.sep == "/":
        bs_root = tmp_path / "bs"
        (bs_root / "src" / "a").mkdir(parents=True)
        (bs_root / "src" / "a\\b.py").write_text("x = 1\n", encoding="utf-8")
        (bs_root / "src" / "a" / "b.py").write_text("y = 2\n", encoding="utf-8")
        sel_bs = select(bs_root, [], [], exclude=("src/a\\b.py",))
        assert "src/a\\b.py" not in sel_bs.paths
        assert "src/a/b.py" in sel_bs.paths


def test_f_kqueue_error_falls_back_instead_of_immediate_timeout(
    tmp_path: Path, monkeypatch
):
    """F: A kqueue failure (e.g. EMFILE) falls back to wait_for_exit instead of triggering an immediate timeout."""
    events: list[str] = []

    class FakeProc:
        def __init__(self, pid: int):
            self.pid = pid
            self.returncode: int | None = None

        def wait(self, timeout=None):
            events.append("wait")
            self.returncode = 0
            return 0

    fake_proc = FakeProc(515151)
    monkeypatch.setattr(
        "targeted_mutation_python.runner.subprocess.Popen",
        lambda *args, **kwargs: fake_proc,
    )
    monkeypatch.setattr(
        "targeted_mutation_python.runner._can_wait_nowait", lambda: True
    )
    monkeypatch.setattr(
        "targeted_mutation_python.runner._wait_exited_nowait",
        lambda pid, timeout: None,
    )
    monkeypatch.setattr(
        "targeted_mutation_python.runner.wait_for_exit",
        lambda proc, timeout: proc.wait(timeout=timeout),
    )
    monkeypatch.setattr(
        "targeted_mutation_python.runner.signal_group",
        lambda pid, sig: events.append(f"signal:{sig.name}"),
    )

    storage = tmp_path / ".storage"
    storage.mkdir()
    ws = Workspace(tmp_path, storage)
    ws.seed.mkdir(parents=True, exist_ok=True)
    runner = Runner(ws, 60.0, (), kill_grace=2.0)
    code, timed_out = runner._run_spawned(
        tmp_path, tmp_path, tmp_path / "req.json", tmp_path / "res.json", tmp_path / "w.log"
    )
    assert code == 0
    assert timed_out is False
    assert runner.forced_kills == 0
    assert not any(e.startswith("signal:") for e in events), events


def test_f_no_signal_after_process_reaped(tmp_path: Path, monkeypatch):
    """F: _run_spawned must never call signal_group or os.killpg after process.wait() has reaped the worker."""
    events: list[str] = []

    class FakeProc:
        def __init__(self, pid: int):
            self.pid = pid
            self.returncode: int | None = None

        def wait(self, timeout=None):
            events.append("wait")
            self.returncode = -signal.SIGTERM
            return self.returncode

    fake_proc = FakeProc(424242)

    monkeypatch.setattr(
        "targeted_mutation_python.runner.subprocess.Popen",
        lambda *args, **kwargs: fake_proc,
    )
    # Simulate timeout then exit during SIGTERM grace period
    wait_calls = {"n": 0}

    def fake_wait_nowait(pid, timeout):
        wait_calls["n"] += 1
        return wait_calls["n"] >= 2

    monkeypatch.setattr(
        "targeted_mutation_python.runner._wait_exited_nowait",
        fake_wait_nowait,
    )
    monkeypatch.setattr(
        "targeted_mutation_python.runner.signal_group",
        lambda pid, sig: events.append(f"signal:{sig.name}:reaped={fake_proc.returncode is not None}"),
    )
    monkeypatch.setattr(
        os,
        "killpg",
        lambda pid, sig: events.append(f"killpg:{sig}:reaped={fake_proc.returncode is not None}"),
    )

    storage = tmp_path / ".storage"
    storage.mkdir()
    ws = Workspace(tmp_path, storage)
    ws.seed.mkdir(parents=True, exist_ok=True)
    runner = Runner(ws, 0.1, (), kill_grace=1.0)
    log = tmp_path / "worker.log"
    runner._run_spawned(tmp_path, tmp_path, tmp_path / "req.json", tmp_path / "res.json", log)

    assert "wait" in events
    wait_idx = events.index("wait")
    after_wait = events[wait_idx + 1 :]
    assert not any(e.startswith(("signal:", "killpg:")) for e in after_wait), events
    assert all("reaped=False" in e for e in events if e.startswith(("signal:", "killpg:"))), events


def test_h_fail_on_empty_triggers_for_unreached_weakened_baselined(
    tmp_path: Path, capsys
):
    """H: When current tests never reach a function, a baselined weakened-test finding must not satisfy --fail-on-empty."""
    _init_repo(
        tmp_path,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/calc.py": "def untouched(x: int) -> bool:\n    return x >= 10\n",
            "tests/test_calc.py": (
                "from calc import untouched\n\n"
                "def test_old():\n"
                "    assert untouched(10)\n"
                "    assert not untouched(9)\n"
            ),
        },
    )
    # Current tests no longer call untouched()
    (tmp_path / "tests" / "test_calc.py").write_text(
        "def test_noop():\n    assert True\n", encoding="utf-8"
    )

    baseline_file = tmp_path / "baseline.json"
    code1 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--since",
            "HEAD",
            "--deterministic",
            "--write-baseline",
            str(baseline_file),
            "--format",
            "json",
        ]
    )
    out1 = json.loads(capsys.readouterr().out)
    assert code1 == 2
    assert any(r["status"] == "weakened-test" for r in out1["results"])

    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--since",
            "HEAD",
            "--deterministic",
            "--baseline",
            str(baseline_file),
            "--fail-on-empty",
            "--format",
            "json",
        ]
    )
    io2 = capsys.readouterr()
    assert code2 == 1, io2.out + io2.err
    assert "--fail-on-empty triggered" in io2.err

    # Conversely, when current tests DO reach the function (survived -> weakened-test -> baselined),
    # --fail-on-empty must NOT trigger.
    reached_dir = tmp_path / "reached"
    reached_dir.mkdir()
    _init_repo(
        reached_dir,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/calc.py": "def touched(x: int) -> bool:\n    return x >= 10\n",
            "tests/test_calc.py": (
                "from calc import touched\n\n"
                "def test_old():\n"
                "    assert touched(10)\n"
                "    assert not touched(9)\n"
            ),
        },
    )
    # Current test still reaches touched(10) but drops boundary check -> survived -> weakened-test
    (reached_dir / "tests" / "test_calc.py").write_text(
        "from calc import touched\n\ndef test_weak():\n    assert touched(20)\n",
        encoding="utf-8",
    )
    bl2 = reached_dir / "baseline.json"
    code3 = cli.main(
        [
            "analyze",
            "--root",
            str(reached_dir),
            "--since",
            "HEAD",
            "--deterministic",
            "--write-baseline",
            str(bl2),
            "--format",
            "json",
        ]
    )
    _ = capsys.readouterr()
    assert code3 == 2
    code4 = cli.main(
        [
            "analyze",
            "--root",
            str(reached_dir),
            "--since",
            "HEAD",
            "--deterministic",
            "--baseline",
            str(bl2),
            "--fail-on-empty",
            "--format",
            "json",
        ]
    )
    io4 = capsys.readouterr()
    assert code4 == 0, io4.out + io4.err


def test_i_external_signal_preserves_activation_evidence(tmp_path: Path, monkeypatch):
    """I: When a worker flushes activation evidence and then dies from an external signal, Trial.active is preserved."""
    storage = tmp_path / ".storage"
    storage.mkdir()
    ws = Workspace(tmp_path, storage)
    ws.seed.mkdir(parents=True, exist_ok=True)
    runner = Runner(ws, 5.0, ())

    def fake_run_spawned(sandbox, project, request, response, log, extra_env=None):
        req = json.loads(Path(request).read_text(encoding="utf-8"))
        progress_file = Path(req["progress_path"])
        progress_file.write_text(
            json.dumps({"e": "activated", "mono": 1.0}) + "\n", encoding="utf-8"
        )
        return -int(signal.SIGTERM), False

    monkeypatch.setattr(runner, "_run_spawned", fake_run_spawned)
    trial = runner.execute(
        route="physical",
        edit=None,
        use_forkserver=False,
        track_progress=True,
    )
    assert trial.active is True
    assert "SIGTERM" in trial.detail


def test_k_readme_pr_example_uses_merge_base():
    """K: README PR gate recipe uses git merge-base instead of bare origin/main."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
        encoding="utf-8"
    )
    assert 'tmtpy analyze --since "$(git merge-base origin/main HEAD)"' in readme


def test_m_workflows_run_formal_verification_and_gate_publish():
    """M: CI runs TLC/PICT verification and Publish gates on CI."""
    root = Path(__file__).resolve().parents[1]
    ci = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    publish = (root / ".github" / "workflows" / "publish.yml").read_text(
        encoding="utf-8"
    )
    assert "workflow_call:" in ci
    assert "WorkerWait" in ci
    assert "pict-check" in ci
    assert "uses: ./.github/workflows/ci.yml" in publish
    assert "needs:" in publish


@pytest.mark.parametrize("row", _load_pict_rows())
def test_pict_matrix_cross_check(tmp_path: Path, monkeypatch, row: dict[str, str]):
    """Execute every row (all 5 factors) of verification/pict/ts-review-cross-check.tsv."""
    dir_mode = row["DirExclusion"]
    exclude_mode = row["ExcludeArg"]
    revert_mode = row["RevertScope"]
    worker_mode = row["WorkerExit"]
    fail_empty_mode = row["FailOnEmptyWeakened"]

    # Directory exclusion check
    if dir_mode == "root_build":
        (tmp_path / "build").mkdir(parents=True)
        (tmp_path / "build" / "a.py").write_text("x = 1\n", encoding="utf-8")
        sel = select(tmp_path, [], [])
        assert "build/a.py" not in sel.paths
    elif dir_mode == "pkg_root_build":
        (tmp_path / "src" / "pkg" / "build").mkdir(parents=True)
        (tmp_path / "src" / "pkg" / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        (tmp_path / "src" / "pkg" / "build" / "a.py").write_text("x = 1\n", encoding="utf-8")
        sel = select(tmp_path, [], [])
        assert "src/pkg/build/a.py" not in sel.paths
    elif dir_mode == "nested_src_build":
        (tmp_path / "src" / "build").mkdir(parents=True)
        (tmp_path / "src" / "build" / "a.py").write_text("x = 1\n", encoding="utf-8")
        sel = select(tmp_path, [], [])
        assert "src/build/a.py" in sel.paths
    elif dir_mode == "root_docs_local":
        (tmp_path / "docs.local").mkdir(parents=True)
        (tmp_path / "docs.local" / "a.py").write_text("x = 1\n", encoding="utf-8")
        sel = select(tmp_path, [], [])
        assert "docs.local/a.py" not in sel.paths
    elif dir_mode == "nested_src_docs_local":
        (tmp_path / "src" / "docs.local").mkdir(parents=True)
        (tmp_path / "src" / "docs.local" / "a.py").write_text("x = 1\n", encoding="utf-8")
        sel = select(tmp_path, [], [])
        assert "src/docs.local/a.py" in sel.paths

    # ExcludeArg check
    sub_e = tmp_path / "excl"
    (sub_e / "src").mkdir(parents=True)
    (sub_e / "src" / "rules[1].py").write_text("a = 1\n", encoding="utf-8")
    (sub_e / "src" / "rules1.py").write_text("b = 1\n", encoding="utf-8")
    if exclude_mode == "literal_bracket_exists":
        sel_e = select(sub_e, [], [], exclude=("src/rules[1].py",))
        assert sel_e.paths == ("src/rules1.py",)
    elif exclude_mode == "glob_pattern":
        sel_e = select(sub_e, [], [], exclude=("src/rules*.py",))
        assert sel_e.paths == ()
    else:
        sel_e = select(sub_e, [], [])
        assert set(sel_e.paths) == {"src/rules[1].py", "src/rules1.py"}

    # RevertScope check
    if revert_mode != "none":
        sub_r = tmp_path / "rev"
        (sub_r / "src").mkdir(parents=True)
        (sub_r / "src" / "m.py").write_text(
            "def f():\n    return 4\n\ndef g():\n    return 4\n", encoding="utf-8"
        )
        prev = {
            "src/m.py": b"def f():\n    return 5\n\ndef g():\n    return 5\n"
        }
        full_ids = [e.id for e in reversions(sub_r, select(sub_r, ["src/m.py"], []), prev)]
        if revert_mode == "full_file":
            assert len(full_ids) == 2
        else:
            part_ids = [
                e.id
                for e in reversions(
                    sub_r, select(sub_r, ["src/m.py"], ["src/m.py:5"]), prev
                )
            ]
            assert part_ids == [full_ids[1]]

    # WorkerExit check
    w_storage = tmp_path / "w_storage"
    w_storage.mkdir()
    ws_w = Workspace(tmp_path, w_storage)
    ws_w.seed.mkdir(parents=True, exist_ok=True)
    runner = Runner(ws_w, 0.5, (), kill_grace=0.5)
    if worker_mode == "external_signal_after_hit":
        def fake_sig(sandbox, project, request, response, log, extra_env=None):
            req = json.loads(Path(request).read_text(encoding="utf-8"))
            Path(req["progress_path"]).write_text(
                json.dumps({"e": "activated", "mono": 1.0}) + "\n", encoding="utf-8"
            )
            return -int(signal.SIGTERM), False

        monkeypatch.setattr(runner, "_run_spawned", fake_sig)
        trial = runner.execute(
            route="physical", edit=None, use_forkserver=False, track_progress=True
        )
        assert trial.active is True
    else:
        events: list[str] = []

        class FakeProc:
            def __init__(self):
                self.pid = 777777
                self.returncode: int | None = None

            def wait(self, timeout=None):
                events.append("wait")
                self.returncode = 0 if worker_mode == "normal" else -signal.SIGTERM
                return self.returncode

        fp = FakeProc()
        monkeypatch.setattr(
            "targeted_mutation_python.runner.subprocess.Popen",
            lambda *a, **kw: fp,
        )
        monkeypatch.setattr(
            "targeted_mutation_python.runner._can_wait_nowait", lambda: True
        )
        seq = (
            [True]
            if worker_mode == "normal"
            else [False, True]
            if worker_mode == "timeout_grace_exit"
            else [False, False]
        )
        it = iter(seq)
        monkeypatch.setattr(
            "targeted_mutation_python.runner._wait_exited_nowait",
            lambda pid, timeout: next(it),
        )
        monkeypatch.setattr(
            "targeted_mutation_python.runner.signal_group",
            lambda pid, sig: events.append(
                f"signal:{sig.name}:reaped={fp.returncode is not None}"
            ),
        )
        _, timed_out = runner._run_spawned(
            tmp_path, tmp_path, tmp_path / "r.json", tmp_path / "o.json", tmp_path / "l.log"
        )
        assert timed_out is (worker_mode != "normal")
        assert all("reaped=False" in e for e in events if e.startswith("signal:"))

    # FailOnEmptyWeakened check (exercises production cli._has_current_evaluation)
    from targeted_mutation_python.campaign import Result
    from targeted_mutation_python.model import Edit

    dummy_edit = Edit("e1", "src/a.py", 1, 1, 1, 10, 0, 9, "x >= 1", "x > 1", "comparison-operator")
    if fail_empty_mode == "unreached_weakened_baselined":
        res = Result(dummy_edit, "weakened-test", "previous-tests", suppression="baseline", reached_by_current=False)
        assert not cli._has_current_evaluation([res])
    elif fail_empty_mode == "reached_weakened_baselined":
        res = Result(dummy_edit, "weakened-test", "previous-tests", suppression="baseline", reached_by_current=True)
        assert cli._has_current_evaluation([res])
    else:
        res = Result(dummy_edit, "killed", "physical")
        assert cli._has_current_evaluation([res])
