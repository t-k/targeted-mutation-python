"""Regression tests for trial safety and parallel campaign progress."""

import csv
import json
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from targeted_mutation_python import campaign, cli
from targeted_mutation_python.campaign import (
    Campaign,
    Options,
    Report,
    Result,
    validate_checkpoint_result,
)
from targeted_mutation_python.checkpoint import Checkpoint
from targeted_mutation_python.model import Edit
from targeted_mutation_python.runner import Runner, Trial
from targeted_mutation_python.scope import Selection
from targeted_mutation_python.workspace import Workspace

SCOPE = Selection(("app.py",), None)
PICT = Path(__file__).resolve().parents[1] / "verification/pict/cross-lang.tsv"


def _edit(i):
    return Edit(str(i), "app.py", 1, 0, 1, 1, 0, 1, "1", "0", "integer-step")


def test_subset_failure_after_activation_needs_preceding_test(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("def limit(x):\n    return x >= 10\n")
    (tmp_path / "test_app.py").write_text(
        "from app import limit\n"
        "ready = False\n"
        "def test_prepare():\n"
        "    global ready\n"
        "    ready = True\n"
        "def test_use():\n"
        "    limit(10)\n"
        "    assert ready\n"
        "    assert not limit(9)\n"
    )
    full = Campaign(tmp_path, SCOPE, Options()).run()
    calls = []
    execute = Runner.execute

    def record(self, *args, **kwargs):
        if "test_app.py::test_use" in kwargs.get("args", ()):
            calls.append(kwargs.get("edit"))
        return execute(self, *args, **kwargs)

    monkeypatch.setattr(Runner, "execute", record)
    narrowed = Campaign(tmp_path, SCOPE, Options(deterministic=True)).run()
    assert not calls  # No unmutated subset can pollute the next trial.
    expected = {r.edit.id: r.status for r in full.results}
    assert set(expected.values()) == {"assertion-gap", "killed"}
    assert {r.edit.id: r.status for r in narrowed.results} == expected


@pytest.mark.parametrize("as_killed", [False, True])
def test_subset_timeout_requires_full_suite(tmp_path, as_killed):
    (tmp_path / "app.py").write_text("def total(a, b):\n    return a + b\n")
    (tmp_path / "test_app.py").write_text(
        "from threading import Event\n"
        "from app import total\n"
        "ready = Event()\n"
        "def test_prepare(): ready.set()\n"
        "def test_use():\n"
        "    if total(3, 1) != 4:\n"
        "        ready.wait()\n"
    )
    opts = Options(timeout=2, baseline_timeout=30, timeout_as_killed=as_killed)
    full = Campaign(tmp_path, SCOPE, opts).run()
    narrowed = Campaign(tmp_path, SCOPE, replace(opts, deterministic=True)).run()
    assert [r.status for r in full.results] == ["source-survivor"]
    assert [r.status for r in narrowed.results] == ["source-survivor"]
    assert narrowed.probe_replays == 1


def test_independent_kills_run_once_in_full_context(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("def limit(x):\n    return x >= 10\n")
    (tmp_path / "test_app.py").write_text(
        "from app import limit\n"
        "def test_other(): pass\n"
        "def test_use(): assert limit(10) and not limit(9)\n"
    )
    calls = []
    execute = Runner.execute

    def record(self, *args, **kwargs):
        narrowed = "test_app.py::test_use" in kwargs.get("args", ())
        if narrowed or kwargs.get("edit"):
            calls.append((kwargs.get("edit"), narrowed))
        return execute(self, *args, **kwargs)

    monkeypatch.setattr(Runner, "execute", record)
    report = Campaign(tmp_path, SCOPE, Options(deterministic=True, jobs=3)).run()
    assert len(report.results) >= 2 and all(
        r.status == "killed" for r in report.results
    )
    assert not any(narrowed for _, narrowed in calls)
    assert sorted(e.id for e, _ in calls) == sorted(
        r.edit.id for r in report.results
    )


def test_different_coverage_sets_keep_user_selection(tmp_path, monkeypatch):
    names = ("test_a", "test_b")
    baseline = Trial(
        code=0,
        collected=names,
        started=names,
        outcomes=tuple((name, "setup", "passed") for name in names),
    )
    runner = Runner(SimpleNamespace(seed=tmp_path), 1, ())
    calls = []

    def execute(route="baseline", *, args=None, edit=None):
        calls.append((edit.id if edit else None, args))
        return replace(baseline, active=True)

    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(
        campaign,
        "_affected_tests",
        lambda edit, *_: names[1:] if edit.id == "2" else names[:1],
    )
    selectors = ("tests", "-k", "not slow")
    run = Campaign(tmp_path, SCOPE, Options(deterministic=True, test_args=selectors))
    report = Report()
    run._dispatch([_edit(i) for i in range(3)], {}, runner, baseline, report, None)
    assert calls == [(str(i), ("-x", *selectors)) for i in range(3)]
    assert [r.status for r in report.results] == ["source-survivor"] * 3


@pytest.mark.parametrize("mutant_only", [False, True])
def test_shared_state_survivor_and_checkpoint(tmp_path, mutant_only):
    root = tmp_path / "project"
    root.mkdir()
    dirty = tmp_path / "dirty"
    (root / "app.py").write_text("def total(a, b):\n    return a + b\n")
    (root / "test_app.py").write_text(
        "from pathlib import Path\n"
        "from app import total\n"
        f"dirty = Path({str(dirty)!r})\n"
        "ready = False\n"
        "def test_prepare():\n"
        "    global ready\n"
        "    ready = True\n"
        "def test_use():\n"
        "    value = total(3, 1)\n"
        f"    if not ready and (value != 4 or {not mutant_only}):\n"
        "        dirty.touch()\n"
        "    assert not dirty.exists()\n"
    )
    opts = Options(
        deterministic=True,
        checkpoint=tmp_path / "journal",
        after_failed_trial="exit 1",
    )
    for resumed in (0, 1):
        report = Campaign(root, SCOPE, opts).run()
        assert [r.status for r in report.results] == ["source-survivor"]
        assert report.resumed == resumed
        assert report.probe_replays == 1 - resumed
        assert not dirty.exists() and not report.hook_warnings


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("known", [False, True])
def test_incompatible_previous_id(tmp_path, monkeypatch, known, changed):
    (tmp_path / "app.py").write_text(
        "def limit(x):\n    return x >= 10\ndef other(x): return x > 2\n"
    )
    (tmp_path / "test_app.py").write_text(
        "from app import limit\ndef test_use(): assert limit(10)\n"
    )
    edit = next(
        r.edit for r in Campaign(tmp_path, SCOPE, Options()).list().results
        if r.edit.line == 2 and r.edit.replacement == "(x > 10)"
    )
    opts = Options(since="HEAD", only_ids=(edit.id if known else "deadbeef",))
    lines = {"app.py": ((3, 3),)} if changed else {}
    run = Campaign(tmp_path, Selection(("app.py",), lines), opts)
    monkeypatch.setattr(run, "_has_any_production_changes", lambda: True)
    monkeypatch.setattr(
        run,
        "_previous",
        lambda **kw: {"test_app.py": b"def test_old(): assert False\n"},
    )
    report = run.run()
    assert report.weakened_skipped_reason == "incompatible_previous_tests"
    assert report.exit_code == (0 if known else 1)
    assert (report.empty_reason == campaign.NO_ID_MATCH) != known
    if known:
        assert [(r.edit.id, r.status) for r in report.results] == [(edit.id, "killed")]
        assert report.source_runs == 1


@pytest.mark.parametrize("extra", [[], ["--list"]])
def test_zero_sites_unknown_id(tmp_path, capsys, extra):
    (tmp_path / "app.py").write_text("pass\n")
    args = ["analyze", "--root", str(tmp_path), "--format", "json", *extra]
    assert cli.main(args) == 0
    capsys.readouterr()
    assert cli.main([*args, "--id", "deadbeef"]) == 1
    output = capsys.readouterr()
    assert campaign.NO_ID_MATCH in output.err
    assert json.loads(output.out)["exit_code"] == 1


@pytest.mark.parametrize("method", ["list", "run"])
def test_matched_prior_kill_is_not_unknown(tmp_path, method):
    (tmp_path / "app.py").write_text("def limit(x):\n    return x >= 10\n")
    (tmp_path / "test_app.py").write_text(
        "from app import limit\ndef test_x(): assert limit(10)\n"
    )
    edit = Campaign(tmp_path, SCOPE, Options()).list().results[0].edit
    opts = Options(only_ids=(edit.id,), skip_killed_ids=frozenset({edit.id}))
    report = getattr(Campaign(tmp_path, SCOPE, opts), method)()
    assert report.skipped_killed == 1
    assert report.exit_code == 0
    assert "already killed" in report.empty_reason


@pytest.mark.parametrize("route", ["baseline", "overlay", "physical"])
def test_hook_failure_blocks_every_execute_before_snapshot(route):
    runner = Runner(
        SimpleNamespace(trial=lambda: pytest.fail("snapshot started")), 1, ()
    )
    runner._record_hook_warning("cleanup failed", failed_trial=True)
    trial = runner.execute(route)
    assert not trial.launched and not trial.cancelled and trial.code is None
    assert "cleanup failed" in trial.detail


def test_hook_failure_during_preparation_blocks_spawn(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "storage")
    workspace.prepare()
    runner = Runner(workspace, 1, ())
    spawn = runner._run_spawned

    def fail_before_spawn(*args, **kwargs):
        runner._record_hook_warning("cleanup failed", failed_trial=True)
        # Linux snapshots use cp before reaching the worker launch.
        with monkeypatch.context() as guard:
            guard.setattr("subprocess.Popen", lambda *a, **kw: pytest.fail("spawned"))
            return spawn(*args, **kwargs)

    monkeypatch.setattr(runner, "_run_spawned", fail_before_spawn)
    assert "cleanup failed" in runner.execute().detail


def test_hook_failure_during_fork_preparation_blocks_go(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    workspace = Workspace(root, tmp_path / "storage")
    workspace.prepare()
    runner = Runner(workspace, 1, ())

    class Server:
        def prepare(self, *args):
            runner._record_hook_warning("cleanup failed", failed_trial=True)

        def go(self):
            pytest.fail("forked worker started")

    runner.forkservers = SimpleNamespace(lane=lambda: nullcontext(Server()))
    assert "cleanup failed" in runner.execute().detail
    assert runner.forkserver_runs == 0


@pytest.mark.parametrize("next_trial", ["physical", "audit", "weakened"])
def test_failed_cleanup_blocks_followup_and_excludes_it_from_counts(
    tmp_path, monkeypatch, next_trial
):
    runner = Runner(
        SimpleNamespace(seed=tmp_path, trial=lambda: pytest.fail("new snapshot")), 1, ()
    )
    names = ("test_a", "test_b")
    baseline = Trial(
        code=0,
        collected=names,
        started=names,
        outcomes=tuple((name, "setup", "passed") for name in names),
    )
    edit = replace(_edit(1), broad=True)
    run = Campaign(
        tmp_path,
        SCOPE,
        Options(audit=next_trial == "audit"),
    )
    execute = runner.execute

    def first_failure(route="baseline", **kwargs):
        monkeypatch.setattr(runner, "execute", execute)
        runner._record_hook_warning("cleanup failed", failed_trial=True)
        return Trial(
            code=1,
            outcomes=baseline.outcomes[:1],
            active=True,
            failure_after_activation=True,
            started=names[:1],
            collected=names,
            bypassed=next_trial == "physical",
        )

    monkeypatch.setattr(runner, "execute", first_failure)
    if next_trial == "weakened":
        report = Report(
            results=[
                Result(_edit(i), "source-survivor", "source-replay") for i in (1, 2)
            ]
        )
        run._weakened(report, None, {}, prechecked=(runner, baseline, False))
        assert report.source_runs == 1
        first, outcome = report.results
        assert first.status == "weakened-test"
    else:
        outcome, probes, sources, _, audited = run._evaluate(
            edit, None, runner, baseline
        )
        assert (probes, sources, audited) == (1, 0, False)
    assert outcome.status == "error"
    assert "cleanup failed" in outcome.detail


def test_failed_hook_blocks_previous_tests(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("def limit(x):\n    return x >= 10\n")
    (tmp_path / "test_app.py").write_text(
        "from app import limit\ndef test_x(): limit(10)\n"
    )
    run = Campaign(tmp_path, SCOPE, Options())
    monkeypatch.setattr(run, "_previous", lambda **kw: {"test_app.py": b""})

    def dispatch(edits, observations, runner, baseline, report, *args, **kwargs):
        report.results = [Result(edits[0], "assertion-gap", "replayed")]
        runner._record_hook_warning("cleanup failed", failed_trial=True)

    monkeypatch.setattr(run, "_dispatch", dispatch)
    monkeypatch.setattr(
        run, "_prepare_previous_runner", lambda *a, **kw: pytest.fail("started")
    )
    report = run.run()
    assert report.exit_code == 3
    assert not report.interrupted


@pytest.mark.parametrize("blocked_at", [1, 2, 3])
def test_blocked_in_test_witness_not_checkpointed(tmp_path, blocked_at):
    node = "test_app.py::test_use"
    (tmp_path / "test_app.py").write_text("def test_use():\n    total(1, 2)\n")
    baseline = Trial(
        code=0,
        collected=(node,),
        started=(node,),
        outcomes=((node, "setup", "passed"), (node, "call", "passed")),
    )
    runner = Runner(SimpleNamespace(seed=tmp_path), 1, ())
    attempts = 0

    def execute(*args, **kwargs):
        nonlocal attempts
        if "override_file" not in kwargs:
            return replace(baseline, active=True)
        attempts += 1
        if attempts == blocked_at:
            return Trial(blocked=True, detail="cleanup failed")
        return replace(baseline, detail="TMT_CAPTURE_1=3")

    runner.execute = execute
    report = Report()
    journal = SimpleNamespace(records={}, store=lambda *a: pytest.fail("stored gap"))
    run = Campaign(tmp_path, SCOPE, Options(verify_witnesses=True))
    run._dispatch([_edit(1)], {}, runner, baseline, report, journal)
    assert attempts == blocked_at
    assert report.results[0].status == "witness-error"
    assert "cleanup failed" in report.results[0].detail


def test_failed_hook_preserves_prior_killed(tmp_path):
    prior = {"status": "killed", "disagreed": True}
    result = Result(_edit(1), "assertion-gap", "replayed", prior_killed=prior)
    report = Report(results=[result])
    Campaign(tmp_path, SCOPE, Options())._weakened(
        report, None, {}, hook_error="failed"
    )
    assert report.results[0].status == "error"
    assert report.results[0].prior_killed == {
        **prior,
        "current_status": "assertion-gap",
        "current_evidence": "replayed",
    }


def test_weakened_dispatch_window(tmp_path, monkeypatch):
    outstanding = set()

    class Tracked(Future):
        def result(self):
            outstanding.remove(self)
            return super().result()

    class Pool:
        def __init__(self, max_workers):
            assert max_workers == 3

        def submit(self, fn, current):
            future = Tracked()
            outstanding.add(future)
            assert len(outstanding) <= 12
            future.set_result(fn(current))
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(campaign, "ThreadPoolExecutor", Pool)
    baseline = Trial(0, ("t",), ("t",), (("t", "setup", "passed"),))
    runner = Runner(None, 1, ())
    runner.execute = lambda *a, **kw: replace(
        baseline, code=1, active=True, failure_after_activation=True
    )
    edits = [_edit(i) for i in range(40)]
    report = Report(results=[Result(e, "input-gap", "observed") for e in edits])
    run = Campaign(tmp_path, SCOPE, Options(jobs=3))
    run._weakened(report, None, {}, prechecked=(runner, baseline, False))
    assert not outstanding and report.source_runs == len(edits)
    assert [r.edit for r in report.results if r.status == "weakened-test"] == edits


@pytest.mark.parametrize(
    "witness",
    [
        {},
        {"assertion": "x"},
        {"status": "candidate"},
        {"status": [], "assertion": "x"},
        {"status": "unknown", "assertion": "x"},
        {"status": "verified", "assertion": 1},
        {"status": "unverified", "assertion": "x", "detail": []},
        {"status": "verified", "assertion": "x", "in_test_line": True},
        {"status": "candidate", "assertion": "x", "original": "yes"},
    ],
)
def test_corrupt_witness_rejected_on_recovery(tmp_path, witness):
    path = tmp_path / "checkpoint"
    with Checkpoint(path, "abc") as journal:
        journal.store(
            "id", {"status": "input-gap", "evidence": "observed", "witness": witness}
        )
    with (
        pytest.raises(ValueError, match="corrupt checkpoint record"),
        Checkpoint(path, "abc", validate=validate_checkpoint_result),
    ):
        pass


@pytest.mark.parametrize(
    "witness",
    [
        {
            "status": "verified",
            "assertion": "assert x",
            "in_test": "node",
            "in_test_line": 1,
        },
        {
            "status": "unverified",
            "assertion": "assert x",
            "detail": "why",
            "import": "import x",
            "original": True,
            "mutant": False,
        },
    ],
)
def test_valid_checkpoint_witness(witness):
    assert validate_checkpoint_result(
        {"status": "input-gap", "evidence": "observed", "witness": witness}
    )


@pytest.mark.parametrize(
    "row", list(csv.DictReader(PICT.read_text().splitlines(), delimiter="\t"))
)
def test_dispatch_window_resume_and_interrupt(tmp_path, monkeypatch, row):
    jobs = int(row["Jobs"])
    mode = row["Basetemp"]
    root = tmp_path / "project"
    root.mkdir()
    external = tmp_path / "external"
    internal = root / ".tmp"
    (root / "test_a.py").write_text(
        "def test_use(tmp_path): assert tmp_path.is_dir()\n"
    )
    args = {
        "separate": ("--basetemp", str(external)),
        "equals": (f"--basetemp={external}",),
        "relative": ("--basetemp=.tmp",),
        "nestedtmp": ("--basetemp=.tmp",),
        "internal": (f"--basetemp={internal}",),
        "custom": ("-c", "ci.ini"),
        "longconfig": ("--config-file", "ci.ini"),
        "override": ("-o", f"addopts=--basetemp={external}"),
        "longoverride": ("--override-ini", f"addopts=--basetemp={external}"),
    }.get(mode, ())
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    if mode in {"env", "internalenv"}:
        path = external if mode == "env" else internal
        monkeypatch.setenv("PYTEST_ADDOPTS", f"--basetemp={path}")
    if mode in {"config", "custom", "longconfig", "comment"}:
        name = "ci.ini" if mode in {"custom", "longconfig"} else "pytest.ini"
        prefix = "# " if mode == "comment" else ""
        (root / name).write_text(f"[pytest]\n{prefix}addopts = --basetemp={external}\n")
    if mode == "plugin":
        (root / "conftest.py").write_text(
            f"def pytest_configure(config): config.option.basetemp = {str(external)!r}\n"
        )
    if mode == "excludedparent":
        (root / "build").mkdir()
        monkeypatch.setenv("PYTEST_ADDOPTS", f"--basetemp={root / 'build/pytest'}")
    shared = mode not in {
        "none", "relative", "internal", "internalenv", "comment", "nestedtmp", "excludedparent"
    }
    workers = 1 if shared else jobs
    storage = (root if mode == "nestedtmp" else tmp_path) / "storage"
    workspace = Workspace(root, storage)
    workspace.prepare()
    baseline = Runner(workspace, 30, args).execute()
    assert baseline.passed, baseline.detail
    assert baseline.shared_basetemp == (str(external.resolve()) if shared else None)
    assert not internal.exists()
    edits = [_edit(i) for i in range(40)]
    cached = edits[1::2] if row["Resume"] == "partial" else []
    journal = SimpleNamespace(
        records={
            e.id: {"status": "killed", "evidence": "replayed", "has_sample": False}
            for e in cached
        },
        store=lambda *args: None,
    )
    submitted = []
    outstanding = set()
    observed = []
    interrupted = row["Interrupt"] == "yes"

    class Tracked(Future):
        def result(self):
            outstanding.discard(self)
            return super().result()

    class Pool:
        def __init__(self, max_workers):
            assert max_workers == workers

        def submit(self, fn, edit, *args, **kwargs):
            future = Tracked()
            submitted.append(edit)
            outstanding.add(future)
            assert len(outstanding) <= workers * 4
            future.set_result((Result(edit, "killed", "replayed"), 1, 0, False, False))
            return future

        def shutdown(self, **kwargs):
            pass

    def progress(done, total, killed, gaps, incomplete):
        observed.append((done, total, killed))
        if interrupted:
            raise KeyboardInterrupt

    monkeypatch.setattr(campaign, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(campaign, "monotonic", iter(range(0, 1000, 3)).__next__)
    notices = []
    run = Campaign(
        root,
        SCOPE,
        Options(jobs=jobs, test_args=args),
        progress=progress,
        notice=notices.append,
    )
    report = Report()
    run._dispatch(
        edits, {}, SimpleNamespace(cancel=lambda: None), baseline, report, journal
    )
    assert any("--basetemp" in n and "jobs 1" in n for n in notices) == (
        shared and jobs > 1
    )
    assert report.interrupted == interrupted
    assert report.resumed == len(cached)
    assert [r.edit for r in report.results] == edits
    assert all(e not in cached for e in submitted)
    assert observed and observed[0][0] == observed[0][2] > len(cached)
    if interrupted:
        assert len(submitted) <= workers * 4
        assert sum(r.status == "not-evaluated" for r in report.results) == len(
            edits
        ) - len(cached) - len(submitted)
    else:
        assert len(submitted) == len(edits) - len(cached)
        assert all(r.status == "killed" for r in report.results)


def test_progress_ema_ignores_resumed_results(tmp_path, monkeypatch):
    run = Campaign(tmp_path, SCOPE, Options(jobs=2))
    samples = []
    run.progress = lambda *args, eta_seconds=None: samples.append(
        (args[0], eta_seconds)
    )
    edits = [_edit(i) for i in range(8)]
    journal = SimpleNamespace(
        records={
            e.id: {"status": "killed", "evidence": "replayed", "has_sample": False}
            for e in edits[4:]
        },
        store=lambda *args: None,
    )
    monkeypatch.setattr(
        run,
        "_evaluate",
        lambda edit, *a, **kw: (Result(edit, "killed", "replayed"), 1, 0, False, False),
    )
    monkeypatch.setattr(campaign, "monotonic", iter([0, 2, 6, 8, 10]).__next__)
    run._dispatch(
        edits, {}, SimpleNamespace(cancel=lambda: None), Trial(), Report(), journal
    )
    assert samples[0] == (5, 6.0)
    assert samples[1][0] == 6
    assert samples[1][1] == pytest.approx(2 / (0.7 * 0.5 + 0.3 * 0.25))
    assert "ETA ~6.00s" in cli.format_progress_line(5, 8, 5, 0, 0, eta_seconds=6.0)


def test_progress_with_breakdown_and_eta(tmp_path, monkeypatch):
    lines = []

    def progress(*args, **kwargs):
        lines.append(cli.format_progress_line(*args, **kwargs))

    run = Campaign(tmp_path, SCOPE, Options(jobs=2), progress=progress)
    monkeypatch.setattr(
        run,
        "_evaluate",
        lambda edit, *a, **kw: (Result(edit, "killed", "replayed"), 1, 0, False, False),
    )
    monkeypatch.setattr(campaign, "monotonic", iter([0, 2, 4]).__next__)
    run._dispatch(
        [_edit(1), _edit(2)],
        {},
        SimpleNamespace(cancel=lambda: None),
        Trial(),
        Report(),
        None,
        unchanged_edit_ids=frozenset({"2"}),
    )
    assert "weakened-test checks" in lines[0] and "ETA ~2.00s" in lines[0]
    assert "ETA" not in lines[1]


def test_parallel_basetemp_serialized_in_campaign(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    (root / "app.py").write_text("def limit(x):\n    return x >= 10\n")
    (root / "test_app.py").write_text(
        "from app import limit\n"
        "def test_use(tmp_path):\n"
        "    assert tmp_path.is_dir()\n"
        "    assert limit(10) and not limit(9)\n"
    )
    notices = []
    opts = Options(jobs=3, test_args=(f"--basetemp={tmp_path / 'shared'}",))
    report = Campaign(root, SCOPE, opts, notice=notices.append).run()
    assert any(
        "jobs 1" in line and "--basetemp=" in line and "shared" in line
        for line in notices
    )
    assert len(report.results) >= 2 and all(
        r.status == "killed" for r in report.results
    )


@pytest.mark.parametrize(
    "row",
    list(csv.DictReader(PICT.with_name("pytest-outputs.tsv").read_text().splitlines(), delimiter="\t")),
)
def test_pytest_outputs_rejected_before_baseline(tmp_path, monkeypatch, capsys, row):
    root = tmp_path / "box/project"
    root.mkdir(parents=True)
    marker = tmp_path / "started"
    (root / "app.py").write_text("def f(x): return x + 1\n")
    (root / "test_app.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        "def test_use(tmp_path): pass\n"
    )
    target = tmp_path / "artifact"
    protected = target
    sentinel = None
    if row["Relation"] in {"ancestor", "external-link"}:
        target = root.parent
        if row["Relation"] == "external-link":
            target = tmp_path / "link"
            external = tmp_path / "external"
            external.mkdir()
            target.symlink_to(external, target_is_directory=True)
        sentinel = target / "sentinel"
        sentinel.write_text("keep")
    elif row["Relation"] == "parent":
        protected = target / "report"
    elif row["Relation"] == "child":
        target = protected / "pytest"
    elif row["Relation"] == "symlink":
        target = tmp_path / "alias"
        target.symlink_to(protected)
    if row["Relation"] != "child":
        protected.parent.mkdir(exist_ok=True)
        protected.write_bytes(b"preserve")
    flag = "--" + row["Option"]
    arg = f"{flag}={target}"
    args = []
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    if row["Source"] == "cli":
        args = [flag, str(target)]
    elif row["Source"] == "env":
        monkeypatch.setenv("PYTEST_ADDOPTS", arg)
    elif row["Source"] == "plugin":
        attr = {"log-file": "log_file", "basetemp": "basetemp"}.get(row["Option"], "xmlpath")
        (root / "conftest.py").write_text(
            f"def pytest_configure(config): config.option.{attr} = {str(target)!r}\n"
        )
    elif row["Source"] == "ini" and flag == "--log-file":
        (root / "pytest.ini").write_text(f"[pytest]\nlog_file = {target}\n")
    elif row["Source"] == "override":
        args = ["-o", f"addopts={arg}"]
    else:
        (root / "pytest.ini").write_text(f"[pytest]\naddopts = {arg}\n")
    rc = cli.main([
        "analyze", "--root", str(root), "--format", "json",
        "--" + row["Protected"], str(protected), "--", *args,
    ])
    if sentinel:
        assert sentinel.read_text() == "keep"
        assert (root / "app.py").is_file()
    assert not marker.exists()
    assert rc == 1
    error = capsys.readouterr().err
    assert flag.replace("junit-xml", "junitxml") in error
    if sentinel:
        assert ("symlink" if row["Relation"] == "external-link" else "original") in error
    else:
        assert "conflict" in error and str(protected.resolve()) in error
    if row["Relation"] == "child":
        assert not protected.exists()
    else:
        assert protected.read_bytes() == b"preserve"


def test_junit_alias_preserves_valid_checkpoint(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "app.py").write_text("def total(a, b):\n    return a + b\n")
    (root / "test_app.py").write_text(
        "from app import total\ndef test_use(): assert total(1, 2) == 3\n"
    )
    journal = tmp_path / "checkpoint"
    opts = Options(checkpoint=journal)
    assert Campaign(root, SCOPE, opts).run().exit_code == 0
    original = journal.read_bytes()
    alias = tmp_path / "alias"
    alias.hardlink_to(journal)
    with monkeypatch.context() as env:
        env.setenv("TMT_XML", str(alias))
        env.setenv("PYTEST_ADDOPTS", "--junitxml=$TMT_XML")
        with pytest.raises(RuntimeError, match="--junitxml=.*conflicts"):
            Campaign(root, SCOPE, opts).run()
    assert journal.read_bytes() == original
    assert Campaign(root, SCOPE, opts).run().resumed == 1


def test_overridden_pytest_paths_are_not_conflicts(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "test_app.py").write_text("def test_use(tmp_path): assert tmp_path.exists()\n")
    output = tmp_path / "report"
    output.write_text("preserve")
    monkeypatch.setenv("PYTEST_ADDOPTS", f"--junitxml={output} --basetemp={output}")
    workspace = Workspace(root, tmp_path / "storage", excluded=(output,))
    workspace.prepare()
    args = (f"--junit-xml={root / 'report'}", "--basetemp=build/temp")
    trial = Runner(workspace, 30, args).execute()
    assert trial.passed, trial.detail
    assert not trial.shared_basetemp
    assert output.read_text() == "preserve"
    assert not (root / "report").exists()


def test_project_tmpdir_and_relative_basetemp(tmp_path, monkeypatch):
    import tempfile

    storage = tmp_path / "tmp"
    storage.mkdir()
    monkeypatch.setenv("TMPDIR", str(storage))
    monkeypatch.setattr(tempfile, "tempdir", None)
    assert Path(tempfile.gettempdir()).resolve() == storage.resolve()
    (tmp_path / "app.py").write_text("def total(a, b):\n    return a + b\n")
    (tmp_path / "test_app.py").write_text(
        "from pathlib import Path\n"
        "from app import total\n"
        "def test_use(tmp_path):\n"
        "    assert tmp_path.parent == Path.cwd() / '.tmp'\n"
        "    assert total(1, 2) == 3\n"
    )
    opts = Options(test_args=("--basetemp=.tmp",))
    assert Campaign(tmp_path, SCOPE, opts).run().exit_code == 0
    assert not (tmp_path / ".tmp").exists()


def test_junit_path_is_expanded_once(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "test_app.py").write_text("def test_ok(): pass\n")
    protected = tmp_path / "report"
    protected.write_text("preserve")
    monkeypatch.setenv("TMT_OUTPUT", str(tmp_path / "$TMT_NAME"))
    monkeypatch.setenv("TMT_NAME", "report")
    workspace = Workspace(root, tmp_path / "storage", excluded=(protected,))
    workspace.prepare()
    trial = Runner(workspace, 30, ("--junitxml=$TMT_OUTPUT",)).execute()
    assert trial.passed, trial.detail
    assert protected.read_text() == "preserve"
    assert (tmp_path / "$TMT_NAME").is_file()


@pytest.mark.parametrize("existing", ["file", "directory", "ancestor", "missing"])
def test_basetemp_case_alias_of_protected_parent(tmp_path, existing):
    root = tmp_path / "project"
    root.mkdir()
    (root / "test_app.py").write_text("def test_use(tmp_path): pass\n")
    directory = tmp_path / "out"
    directory.mkdir()
    alias = tmp_path / "OUT"
    if not alias.exists():
        pytest.skip("requires a case-insensitive volume")
    assert directory.samefile(alias)
    if existing in {"ancestor", "missing"}:
        alias /= "new" if existing == "ancestor" else "NEW"
        directory /= "new"
    protected = directory / "nested/journal"
    if existing == "file":
        protected.parent.mkdir()
        protected.write_text("keep")
    workspace = Workspace(root, tmp_path / "storage", excluded=(protected,))
    workspace.prepare()
    with pytest.raises(RuntimeError, match="--basetemp=.*conflicts"):
        Runner(workspace, 30, (f"--basetemp={alias}",)).execute()
    if existing == "file":
        assert protected.read_text() == "keep"


@pytest.mark.parametrize("source", ["ini", "env"])
@pytest.mark.parametrize("limit", [0, 5])
def test_preserve_configured_maxfail(tmp_path, monkeypatch, source, limit):
    arg = f"--maxfail={limit}"
    if source == "env":
        monkeypatch.setenv("PYTEST_ADDOPTS", arg)
    else:
        (tmp_path / "pytest.ini").write_text(f"[pytest]\naddopts = {arg}\n")
    (tmp_path / "app.py").write_text("def total(a, b): return a + b\n")
    (tmp_path / "test_app.py").write_text(
        "from app import total\ndef test_use(pytestconfig):\n"
        "    total(1, 2)\n"
        f"    assert pytestconfig.option.maxfail == {limit}\n"
    )
    report = Campaign(tmp_path, SCOPE, Options()).run()
    assert [r.status for r in report.results] == ["source-survivor"]


def test_audit_skips_already_physical_full_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "_affected_tests", lambda *_: ("test_b",))
    baseline = Trial(code=0, collected=("test_a", "test_b"))
    runner = Runner(SimpleNamespace(seed=tmp_path), 1, ())
    calls = []

    def execute(storage, **kwargs):
        calls.append(storage)
        return replace(baseline, active=True)

    monkeypatch.setattr(runner, "execute", execute)
    run = Campaign(tmp_path, SCOPE, Options(deterministic=True, audit=True))
    report = Report()
    run._dispatch([_edit(1)], {}, runner, baseline, report, None)
    assert calls == ["physical"]
    assert report.audit_runs == 0


@pytest.mark.parametrize("in_test", [True, False])
def test_parallel_witnesses_override_env_basetemp(tmp_path, monkeypatch, in_test):
    root = tmp_path / "project"
    root.mkdir()
    shared = tmp_path / "shared"
    shared.mkdir()
    sentinel = shared / "sentinel"
    sentinel.touch()
    monkeypatch.setenv("PYTEST_ADDOPTS", f"--basetemp={shared}")
    expression = "x + x - x" if in_test else "x >= 10"
    (root / "app.py").write_text(f"def limit(x): return {expression}\n")
    (root / "test_app.py").write_text("from app import limit\ndef test_use(): limit(10)\n")
    (root / "conftest.py").write_text(
        "import pytest\nfrom pathlib import Path\n"
        "@pytest.fixture(autouse=True)\ndef check(tmp_path):\n"
        "    assert tmp_path.is_relative_to(Path.cwd())\n"
    )
    options = Options(jobs=3, verify_witnesses=True, test_args=("--basetemp=.tmp",))
    report = Campaign(root, SCOPE, options).run()
    assert sentinel.exists()
    assert len(report.results) >= 2
    assert all(r.witness and r.witness["status"] == "verified" for r in report.results)
    assert all(("in_test" in r.witness) == in_test for r in report.results)


@pytest.mark.parametrize("fails", [True, False])
@pytest.mark.parametrize("peer_fails", [True, False])
def test_hook_gates_launch_and_parallel_checkpoint(tmp_path, monkeypatch, fails, peer_fails):
    root = tmp_path / "project"
    root.mkdir()
    (root / "app.py").write_text("1\n")
    workspace = Workspace(root, tmp_path / "storage")
    workspace.prepare()
    runner = Runner(workspace, 10, (), after_failed_trial="true")
    peer_started, hooking, peer_done, release, late = (Event() for _ in range(5))
    edits = [replace(_edit(i), replacement=str(i + 2)) for i in range(3)]
    baseline = Trial(code=0, collected=("a",), started=("a",))
    journal = SimpleNamespace(records={})
    journal.store = journal.records.__setitem__

    def spawn(sandbox, project, request, response, log, **kwargs):
        runner._thread_local.launched = True
        idx = int(json.loads(request.read_text())["edit"]["replacement"]) - 2
        if idx == 0:
            assert peer_started.wait(5)
        elif idx == 1:
            peer_started.set()
            assert hooking.wait(5)
        else:
            late.set()
        log.touch()
        failed = idx == 0 or (idx == 1 and peer_fails)
        response.write_text(json.dumps(dict(
            code=int(failed), collected=["a"], started=["a"], outcomes=[],
            active=True, failure_after_activation=failed, outside=[], observations={},
            spawned=False, bypassed=False, activation_known=True, startup_hooks=False,
            pytest_origin="pytest",
        )))
        if idx == 1:
            peer_done.set()
        return 0, False

    def hook(*args, **kwargs):
        hooking.set()
        assert release.wait(5)
        if fails:
            runner._record_hook_warning("reset failed", failed_trial=True)

    monkeypatch.setattr(runner, "_run_spawned", spawn)
    monkeypatch.setattr(runner, "_run_hook", hook)
    run = Campaign(root, SCOPE, Options(jobs=2))
    report = Report()
    with ThreadPoolExecutor(max_workers=2) as pool:
        dispatch = pool.submit(run._dispatch, edits, {}, runner, baseline, report, journal)
        try:
            assert peer_done.wait(5)
            probe = pool.submit(runner.execute, "physical", edit=edits[2])
            assert not late.wait(0.2)
            assert not probe.done()
            assert not journal.records
        finally:
            release.set()
        dispatch.result(timeout=5)
        assert probe.result().blocked == fails
    assert late.is_set() != fails
    assert report.source_runs == (2 if fails else 3)
    assert [r.status for r in report.results] == (
        ["killed", "error", "error"] if fails else
        ["killed", "killed" if peer_fails else "source-survivor", "source-survivor"]
    )
    assert set(journal.records) == ({"0"} if fails else {"0", "1", "2"})
    if fails:
        replayed = []

        def replay(edit, *args, **kwargs):
            replayed.append(edit.id)
            return Result(edit, "killed", "source-replay"), 0, 1, False, False

        monkeypatch.setattr(run, "_evaluate", replay)
        resumed = Report()
        run._dispatch(edits, {}, Runner(workspace, 10, ()), baseline, resumed, journal)
        assert resumed.resumed == 1 and sorted(replayed) == ["1", "2"]


def test_interrupt_drains_real_pool_and_running_hook(tmp_path, monkeypatch):
    runner = Runner(SimpleNamespace(root=tmp_path), 10, (), after_failed_trial="exec sleep 30")
    run = Campaign(tmp_path, SCOPE, Options(jobs=2))
    edits = [_edit(i) for i in range(12)]
    stored, threads = [], []
    report = Report()
    hook_started, cancelled = Event(), Event()
    cancel = runner.cancel
    import threading

    def evaluate(edit, *args, **kwargs):
        threads.append(threading.current_thread())
        if edit.id == "0":
            return Result(edit, "killed", "source-replay"), 0, 1, False, False
        if edit.id == "1":
            runner._run_failed_trial_hook("failed", 1)
        else:
            assert cancelled.wait(5)
        return Result(edit, "not-evaluated", "interrupted"), 0, 0, False, False

    def interrupt(jobs, **kwargs):
        assert len(jobs) == 8
        assert hook_started.wait(5)
        assert any(f.done() for f in jobs)
        assert any(f.running() for f in jobs)
        assert any(not f.running() and not f.done() for f in jobs)
        raise KeyboardInterrupt

    def stop():
        cancel()
        cancelled.set()

    class Running(set):
        def add(self, pid):
            super().add(pid)
            hook_started.set()

    runner.running = Running()
    monkeypatch.setattr(runner, "cancel", stop)
    monkeypatch.setattr(run, "_evaluate", evaluate)
    monkeypatch.setattr(campaign, "wait", interrupt)
    journal = SimpleNamespace(records={}, store=lambda key, _: stored.append(key))
    run._dispatch(edits, {}, runner, Trial(), report, journal)
    assert report.interrupted and stored == ["0"]
    assert [r.edit for r in report.results] == edits
    assert [r.status for r in report.results] == ["killed"] + ["not-evaluated"] * 11
    assert not runner.running and all(not thread.is_alive() for thread in threads)


@pytest.mark.parametrize("target", ["original", "link", "parent-link"])
def test_basetemp_keeps_lexical_path_until_validation(tmp_path, target):
    root = tmp_path / "project"
    root.mkdir()
    (root / "subdir").mkdir()
    path = root
    if target == "link":
        path = tmp_path / "alias"
        path.symlink_to(root / "subdir", target_is_directory=True)
    elif target == "parent-link":
        path = tmp_path / "alias/temp"
        (tmp_path / "out").mkdir()
        path.parent.symlink_to(tmp_path / "out", target_is_directory=True)
    (root / "test_app.py").write_text(
        "def test_use(pytestconfig, tmp_path):\n"
        f"    assert pytestconfig.option.basetemp == {str(path)!r}\n"
    )
    workspace = Workspace(root, tmp_path / "storage")
    workspace.prepare()
    runner = Runner(workspace, 30, ("--basetemp", str(path)))
    if target == "parent-link":
        trial = runner.execute()
        assert trial.passed, trial.detail
        assert trial.shared_basetemp == str(path.resolve())
    else:
        with pytest.raises(RuntimeError, match="original" if target == "original" else "symlink"):
            runner.execute()
