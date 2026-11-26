import csv
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from targeted_mutation_python import runner, workspace
from targeted_mutation_python.runner import wait_for_exit

CASES = Path(__file__).parents[1] / "verification" / "pict" / "fast-paths.tsv"


def profiles(path=CASES):
    with path.open() as handle:
        return tuple(
            tuple(row.values()) for row in csv.DictReader(handle, delimiter="\t")
        )


@pytest.mark.parametrize(("backend", "notice", "child", "timeout"), profiles())
def test_wait_uses_real_status_and_remaining_budget(
    monkeypatch, backend, notice, child, timeout
):
    length = 0.01 if timeout == "short" else 5.0
    times = iter([10.0, 10.002])
    observed = []
    monkeypatch.setattr(runner, "monotonic", lambda: next(times))
    monkeypatch.setattr(
        runner,
        "_event_wait",
        lambda pid, duration: None if backend == "unavailable" else notice == "exit",
    )

    def fallback(timeout):
        observed.append(timeout)
        if child == "running":
            raise subprocess.TimeoutExpired("worker", timeout)
        return 7

    process = SimpleNamespace(
        pid=123,
        wait=fallback,
        poll=lambda: 7 if child == "exited" else None,
        returncode=None,
    )
    if child == "running":
        with pytest.raises(subprocess.TimeoutExpired):
            wait_for_exit(process, length)
    else:
        assert wait_for_exit(process, length) == 7
    if backend == "event" and notice == "exit" and child == "exited":
        assert observed == []
    else:
        assert observed == [pytest.approx(length - 0.002)]


def test_wait_reaps_real_child_and_does_not_reap_a_timeout():
    with subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"]) as child:
        assert wait_for_exit(child, 5) == 7
        assert child.returncode == 7
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(2)"]
    ) as child:
        try:
            with pytest.raises(subprocess.TimeoutExpired):
                wait_for_exit(child, 0.02)
            assert child.poll() is None
        finally:
            child.kill()
            assert wait_for_exit(child, 5) == -signal.SIGKILL


def snapshot(tmp_path):
    root = tmp_path / "original"
    root.mkdir()
    (root / "pkg").mkdir()
    (root / "pkg" / "input.txt").write_text("original")
    (root / "ref").symlink_to("pkg/input.txt")
    storage = tmp_path / "storage"
    storage.mkdir()
    work = workspace.Workspace(root, storage)
    work.prepare()
    return work


def verify_snapshot(work):
    with work.trial() as (_, project):
        assert (project / "ref").is_symlink()
        assert os.readlink(project / "ref") == "pkg/input.txt"
        (project / "ref").write_text("changed")
    with work.trial() as (_, project):
        assert (project / "ref").read_text() == "original"
    assert (work.seed / "ref").read_text() == "original"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS copyfile")
def test_macos_uses_native_copy_without_launching_a_command(tmp_path, monkeypatch):
    work = snapshot(tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("native copyfile unexpectedly fell back to cp")

    monkeypatch.setattr(workspace.subprocess, "run", unexpected)
    verify_snapshot(work)


@pytest.mark.parametrize(
    ("native", "fallback", "resource"), profiles(CASES.with_name("copy-paths.tsv"))
)
def test_snapshot_copy_fallbacks(tmp_path, monkeypatch, native, fallback, resource):
    work = snapshot(tmp_path)
    monkeypatch.setattr(workspace, "sys", SimpleNamespace(platform="darwin"))
    expected_name = "ref" if resource == "link" else "pkg/input.txt"

    def simulated_native(source, destination):
        if native == "success":
            shutil.copytree(source, destination, symlinks=True)
        elif native == "partial":
            destination.mkdir()
            (destination / "partial").touch()
        return native == "success"

    def simulated_command(command, **kwargs):
        assert fallback != "none"
        assert not Path(command[-1]).exists()
        if fallback == "command":
            shutil.copytree(command[-2], command[-1], symlinks=True)
        return SimpleNamespace(returncode=int(fallback == "python"))

    monkeypatch.setattr(workspace, "_mac_clone", simulated_native)
    monkeypatch.setattr(workspace.subprocess, "run", simulated_command)
    with work.trial() as (_, project):
        destination = project / expected_name
        assert destination.is_symlink() == (resource == "link")
        assert destination.read_text() == "original"
        assert not (project / "partial").exists()
        destination.write_text("updated")
    assert (work.seed / expected_name).read_text() == "original"


@pytest.mark.parametrize("error", [False, True])
def test_pidfd_is_closed_on_event_and_fallback(monkeypatch, error):
    calls = []

    def register(fd, flags):
        calls.append((fd, flags))
        if error:
            raise OSError("unavailable")

    poller = SimpleNamespace(register=register, poll=lambda timeout: [(7, 1)])
    monkeypatch.setattr(runner, "sys", SimpleNamespace(version_info=(3, 12)))
    monkeypatch.setattr(
        runner, "os", SimpleNamespace(pidfd_open=lambda pid: 7, close=calls.append)
    )
    monkeypatch.setattr(
        runner, "select", SimpleNamespace(poll=lambda: poller, POLLIN=1)
    )
    assert runner._event_wait(123, 0.5) is (None if error else True)
    assert calls == [(7, 1), 7]


@pytest.mark.parametrize("timeout", [0, -1])
def test_nonpositive_budget_performs_one_nonblocking_wait(monkeypatch, timeout):
    def unexpected(*args):
        pytest.fail("an exhausted budget must not reach the kernel wait")

    monkeypatch.setattr(runner, "_event_wait", unexpected)

    def nonblocking(timeout):
        assert timeout == 0
        raise subprocess.TimeoutExpired("worker", timeout)

    process = SimpleNamespace(returncode=None, pid=123, wait=nonblocking)
    with pytest.raises(subprocess.TimeoutExpired):
        wait_for_exit(process, timeout)


def test_optional_ctypes_import_can_fall_back(monkeypatch):
    import builtins

    original = builtins.__import__

    def no_ctypes(name, *args, **kwargs):
        if name == "ctypes":
            raise ModuleNotFoundError("_ctypes was omitted")
        return original(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", no_ctypes)
        assert workspace._mac_copyfile.__wrapped__() is None
