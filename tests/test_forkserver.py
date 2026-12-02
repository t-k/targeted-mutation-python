import csv
import os
import signal
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from test_cli import run_cli
from test_integration import project

from targeted_mutation_python.runner import Trial, warm_matches


def rows():
    path = Path(__file__).parents[1] / "verification" / "pict" / "forkserver.tsv"
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.mark.parametrize("case", rows())
def test_warm_baseline_requires_exact_parity(case):
    cold = Trial(
        0,
        ("test",),
        ("test",),
        (("test", "setup", "passed"),),
        observation_digest="expected",
    )
    test = "different" if case["Signature"] == "differ" else "test"
    warm = replace(
        cold,
        code=0 if case["Execution"] == "passed" else 1,
        collected=(test,),
        started=(test,),
        outcomes=((test, "setup", "passed"),),
        observation_digest="different" if case["Digest"] == "differ" else "expected",
        spawned=case["Audit"] == "differ",
    )
    assert warm_matches(cold, warm) == (
        case
        == {
            "Signature": "match",
            "Digest": "match",
            "Audit": "match",
            "Execution": "passed",
        }
    )


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="supported on Linux")
def test_non_linux_rejects_explicit_forkserver(tmp_path):
    result = run_cli(tmp_path, "--runner", "forkserver")
    assert result.returncode == 1
    assert "Linux" in result.stderr


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux forkserver")
@pytest.mark.parametrize("jobs", [1, 2])
def test_forkserver_preserves_campaign_report_and_workspace(
    tmp_path, jobs, monkeypatch
):
    import json

    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    work = project(
        tmp_path,
        "def qualifies(x): return x >= 5000\n",
        "import atexit, os\n"
        "from pathlib import Path\nfrom shipping import qualifies\n"
        "def test_shipping():\n"
        "    assert os.getsid(0) == os.getpid()\n"
        "    assert not Path('test-marker').exists()\n"
        "    Path('test-marker').touch()\n"
        "    atexit.register(lambda: Path('exited').touch())\n"
        "    assert not qualifies(4800)\n"
        "    assert qualifies(5000)\n",
    )
    (work / "pytest.ini").write_text("[pytest]\n")
    args = ("--format", "json", "--deterministic", "--audit", "--jobs", str(jobs))
    cold = run_cli(work, *args)
    warm = run_cli(work, *args, "--runner", "forkserver")
    assert cold.returncode == warm.returncode == 2, (cold.stderr, warm.stderr)
    old, new = json.loads(cold.stdout), json.loads(warm.stdout)
    assert new["counts"].pop("forkserver_runs") > 0, warm.stderr
    assert old["capabilities"].pop("runner") == "spawn"
    assert new["capabilities"].pop("runner") == "forkserver"
    assert new == old
    assert not (work / "test-marker").exists()
    assert not (work / "exited").exists()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux forkserver")
@pytest.mark.parametrize("action", ["before-go", "disconnect", "timeout"])
def test_broker_stops_and_reaps_worker(tmp_path, action, monkeypatch):
    import json
    import time

    from targeted_mutation_python import runner
    from targeted_mutation_python.forkserver import ForkServer

    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    marker = tmp_path / "began"
    project_path = project(
        tmp_path,
        "x = 1\n",
        "import signal, time\nfrom pathlib import Path\n"
        f"def test_wait():\n    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"    Path({str(marker)!r}).touch()\n    time.sleep(10)\n",
    )
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps({"original": str(project_path), "args": [], "route": "baseline"})
    )
    entry = Path(runner.__file__).with_name("__init__.py")
    broker = ForkServer(runner.BOOTSTRAP, entry, project_path, tmp_path, os.environ, 3)
    try:
        pid = broker.prepare(
            project_path, request, tmp_path / "reply", tmp_path / "log"
        )
        if action != "before-go":
            broker.go()
            until = time.monotonic() + 3
            while not marker.exists() and time.monotonic() < until:
                time.sleep(0.01)
            assert marker.exists()
            with pytest.raises(TimeoutError):
                broker.wait(0.02)
            if action == "timeout":
                broker.timeout()
                assert broker.wait(4) == -signal.SIGKILL
        else:
            assert not marker.exists()
    finally:
        broker.close()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux forkserver")
def test_warm_workers_run_interpreter_exit_handlers(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    marker = tmp_path / "exits.txt"
    work = project(
        tmp_path,
        "def qualifies(x): return x >= 5000\n",
        "import atexit\nfrom pathlib import Path\nfrom shipping import qualifies\n"
        f"def done():\n    with Path({str(marker)!r}).open('a') as file:\n"
        "        file.write('exit\\n')\n"
        "def test_shipping():\n"
        "    atexit.register(done)\n"
        "    assert not qualifies(4800)\n    assert qualifies(5000)\n",
    )
    result = run_cli(
        work, "--format", "json", "--deterministic", "--runner", "forkserver"
    )
    assert result.returncode == 2, result.stderr
    warm = json.loads(result.stdout)["counts"]["forkserver_runs"]
    assert warm > 0
    assert marker.read_text().splitlines() == ["exit"] * (3 + warm)


@pytest.mark.parametrize("failure", ["transport", "timeout"])
def test_failed_warm_trial_is_never_replayed(failure):
    from targeted_mutation_python.campaign import Campaign, Options
    from targeted_mutation_python.model import Edit

    calls = []

    def execute(route, *, edit):
        calls.append(route)
        return Trial(
            transport_error=failure == "transport", timed_out=failure == "timeout"
        )

    engine = type("FakeRunner", (), {"execute": staticmethod(execute)})()
    edit = Edit(
        "id",
        "subject.py",
        1,
        1,
        1,
        4,
        0,
        3,
        "x>0",
        "(x<0)",
        "comparison-operator",
        site_id="site",
        old_op=">",
        new_op="<",
    )
    result, *_ = Campaign(Path.cwd(), None, Options(deterministic=True))._evaluate(
        edit, None, engine, Trial()
    )
    assert result.status == ("error" if failure == "transport" else "timeout")
    assert calls == ["overlay"]


def test_warm_control_failure_is_not_counted_as_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from targeted_mutation_python.runner import Runner

    engine = Runner(SimpleNamespace(root=tmp_path, storage=tmp_path), 3, ())

    def failed_control(**kwargs):
        engine.forkserver_runs += 1
        return Trial(detail="warm control failed")

    monkeypatch.setattr(engine, "execute", failed_control)
    assert engine.enable_forkserver(Trial(), {}) == "warm control failed"
    assert engine.forkserver_runs == 0
    assert engine.forkservers is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux forkserver")
@pytest.mark.parametrize("location", ["src", "tests"])
def test_preloaded_broker_module_collision_uses_fresh_runner(
    tmp_path, monkeypatch, location
):
    import json

    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    root = project(
        tmp_path,
        "def qualifies(x):\n    if x >= 5000:\n        return True\n"
        "    import queue\n    return queue.qualifies()\n",
        "from shipping import qualifies\ndef test_price(): assert qualifies(5000)\n",
    )
    if location == "tests":
        (root / "tests").mkdir()
        (root / "test_demo.py").rename(root / "tests" / "test_demo.py")
    (root / location / "queue.py").write_text("def qualifies(): return True\n")
    args = ("--format", "json", "--deterministic")
    cold = run_cli(root, *args)
    warm = run_cli(root, *args, "--runner", "forkserver")
    assert cold.returncode == warm.returncode == 2, (cold.stderr, warm.stderr)
    assert "can shadow a preloaded module" in warm.stderr
    cold_json, warm_json = json.loads(cold.stdout), json.loads(warm.stdout)
    assert warm_json["capabilities"]["runner"] == "spawn"
    assert warm_json["capabilities"].pop("configured_runner") == "forkserver"
    assert cold_json == warm_json


def test_nested_test_directories_are_checked_for_import_collisions(tmp_path):
    from targeted_mutation_python.forkserver import suite_import_roots

    paths = suite_import_roots(tmp_path, ("tests/unit/test_case.py::test_example",))
    assert paths == (tmp_path, tmp_path / "tests", tmp_path / "tests" / "unit")
