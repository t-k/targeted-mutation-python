"""Run pytest in independent process groups with a structured worker protocol."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import threading
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

from .discovery import load_source
from .forkserver import ForkServer, ForkServers, suite_import_roots
from .model import Edit, Observation
from .workspace import Workspace

BOOTSTRAP = """
import importlib.util
import sys
from pathlib import Path
entry = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location(
    '_targeted_mutation_worker', entry, submodule_search_locations=[str(entry.parent)]
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
"""
LAUNCH = BOOTSTRAP + "from _targeted_mutation_worker.worker import main\nmain()\n"


def unpack(value):
    kind, payload = value
    if kind == "int":
        return int(payload, 16)
    if kind == "bytes":
        return bytes.fromhex(payload)
    return payload


@dataclass
class Trial:
    code: int | None = None
    collected: tuple[str, ...] = ()
    started: tuple[str, ...] = ()
    outcomes: tuple[tuple[str, ...], ...] = ()
    active: bool = False
    failure_after_activation: bool = False
    detail: str = ""
    timed_out: bool = False
    observations: dict[str, Observation] = field(default_factory=dict)
    spawned: bool = False
    bypassed: bool = False
    activation_known: bool = True
    observation_digest: str = ""
    startup_hooks: bool = False
    pytest_origin: str = ""
    transport_error: bool = False

    @property
    def signature(self):
        return self.collected, self.started, self.outcomes

    @property
    def passed(self):
        return (
            self.code == 0
            and bool(self.collected)
            and self.started == self.collected
            and Counter(self.collected)
            == Counter(node for node, phase, _ in self.outcomes if phase == "setup")
        )


def warm_matches(cold: Trial, warm: Trial) -> bool:
    return (
        warm.passed
        and cold.signature == warm.signature
        and cold.observation_digest == warm.observation_digest
        and cold.spawned == warm.spawned
        and cold.bypassed == warm.bypassed
        and cold.pytest_origin == warm.pytest_origin
        and not cold.startup_hooks
        and not warm.startup_hooks
    )


def signal_group(pid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass
    except OSError as error:
        if error.errno != errno.ESRCH:
            raise


def _event_wait(pid: int, timeout: float) -> bool | None:
    # CPython 3.15 handles exit events in subprocess.wait itself.
    if sys.version_info >= (3, 15) or timeout > 86_400:
        return None
    try:
        if hasattr(os, "pidfd_open"):
            descriptor = os.pidfd_open(pid)
            try:
                poller = select.poll()
                poller.register(descriptor, select.POLLIN)
                return any(
                    events & select.POLLIN for _, events in poller.poll(timeout * 1000)
                )
            finally:
                os.close(descriptor)
        if hasattr(select, "kqueue"):
            with closing(select.kqueue()) as queue:
                watch = select.kevent(
                    pid,
                    filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                    fflags=select.KQ_NOTE_EXIT,
                )
                return any(
                    event.fflags & select.KQ_NOTE_EXIT
                    and not event.flags & select.KQ_EV_ERROR
                    for event in queue.control([watch], 1, timeout)
                )
    except OSError:
        # The kernel may lack support, deny access, or observe an already-exited PID.
        pass
    return None


def wait_for_exit(process: subprocess.Popen, timeout: float) -> int:
    if process.returncode is not None:
        return process.returncode
    if timeout <= 0:
        return process.wait(timeout=0)
    deadline = monotonic() + timeout
    if _event_wait(process.pid, timeout) and (status := process.poll()) is not None:
        return status
    return process.wait(timeout=max(0.0, deadline - monotonic()))


class Runner:
    def __init__(self, workspace: Workspace, timeout: float, args: tuple[str, ...]):
        self.workspace = workspace
        self.timeout = timeout
        self.args = args
        self.running = set()
        self.lock = threading.Lock()
        self.cancelled = False
        self.forkservers = None
        self.active_forkservers = set()
        self.forkserver_runs = 0

    def close(self):
        if self.forkservers is not None:
            self.forkservers.close()
            self.forkservers = None

    def enable_forkserver(self, baseline, observations):
        if baseline.startup_hooks:
            return "custom Python startup hooks"
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        entry = Path(__file__).with_name("__init__.py").resolve()
        self.forkservers = ForkServers(
            lambda: ForkServer(
                BOOTSTRAP,
                entry,
                self.workspace.root,
                self.workspace.storage,
                environment,
                max(1.0, min(10.0, self.timeout)),
                suite_import_roots(self.workspace.root, baseline.collected),
            )
        )
        warm = self.execute(observations=observations, use_forkserver=True)
        self.forkserver_runs = 0
        if not warm_matches(baseline, warm):
            self.close()
            return (
                warm.detail
                if warm.code is None
                else "warm baseline did not match the fresh baseline"
            )
        return None

    def _run_forked(self, project, request, response, log):
        with self.forkservers.lane() as server:
            server.prepare(project, request, response, log)
            try:
                with self.lock:
                    if self.cancelled:
                        raise OSError("cancelled before worker execution")
                    self.active_forkservers.add(server)
                    server.go()
                    self.forkserver_runs += 1
                try:
                    return server.wait(self.timeout), False
                except TimeoutError:
                    server.timeout()
                    return server.wait(2), True
            finally:
                with self.lock:
                    self.active_forkservers.discard(server)

    def _run_spawned(self, sandbox, project, request, response, log):
        environment = os.environ.copy()
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTEST_DEBUG_TEMPROOT"] = str(sandbox)
        entry = Path(__file__).with_name("__init__.py").resolve()
        with log.open("wb") as stream:
            with self.lock:
                if self.cancelled:
                    raise OSError("cancelled before worker execution")
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        LAUNCH,
                        str(entry),
                        str(request),
                        str(response),
                    ],
                    cwd=project,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self.running.add(process.pid)
            timed_out = False
            try:
                wait_for_exit(process, self.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                signal_group(process.pid, signal.SIGTERM)
                try:
                    wait_for_exit(process, 0.4)
                except subprocess.TimeoutExpired:
                    signal_group(process.pid, signal.SIGKILL)
                    process.wait()
            finally:
                signal_group(process.pid, signal.SIGKILL)
                process.wait()
                with self.lock:
                    self.running.discard(process.pid)
        return process.returncode, timed_out

    def cancel(self):
        with self.lock:
            self.cancelled = True
            for server in self.active_forkservers:
                server.interrupt()
            for pid in self.running:
                signal_group(pid, signal.SIGKILL)

    def execute(
        self,
        route="baseline",
        observations=None,
        edit: Edit | None = None,
        extra_file=None,
        args=None,
        use_forkserver=True,
    ):
        forked = self.forkservers is not None and use_forkserver
        try:
            with self.workspace.trial() as (sandbox, project):
                source_path = project / edit.path if edit else None
                if route == "physical" and edit:
                    source = load_source(source_path, project)
                    edited = edit.apply(source.text)
                    compile(edited, str(source_path), "exec", dont_inherit=True)
                    source_path.write_bytes(source.encoded_edit(edit))
                if extra_file:
                    path, text = extra_file
                    with (project / path).open("x", encoding="utf-8") as handle:
                        handle.write(text)
                request = sandbox / "request.json"
                response = sandbox / "response.json"
                log = sandbox / "pytest.log"
                data = (
                    {
                        name: getattr(edit, name)
                        for name in (
                            "path",
                            "start",
                            "end",
                            "expression",
                            "replacement",
                            "line",
                            "column",
                            "is_expression",
                        )
                    }
                    if edit
                    else None
                )
                request.write_text(
                    json.dumps(
                        {
                            "original": str(self.workspace.root),
                            "observations": observations or {},
                            "edit": data,
                            "route": route,
                            "args": self.args if args is None else args,
                        }
                    )
                )
                if forked:
                    status, timed_out = self._run_forked(
                        project, request, response, log
                    )
                else:
                    status, timed_out = self._run_spawned(
                        sandbox, project, request, response, log
                    )
                if not log.exists():
                    detail = ""
                else:
                    with log.open("rb") as stream:
                        stream.seek(max(0, log.stat().st_size - 6000))
                        detail = stream.read().decode(errors="replace").strip()
                if timed_out:
                    return Trial(detail=detail or "pytest timed out", timed_out=True)
                if status or not response.exists():
                    return Trial(detail=detail or f"worker exited with status {status}")
                result = json.loads(response.read_text())
                if result["outside"]:
                    return Trial(
                        detail=f"project modules imported outside the snapshot: {result['outside']}",
                        transport_error=forked,
                    )
                observed = {}
                digest = hashlib.sha256(
                    json.dumps(result["observations"], sort_keys=True).encode()
                ).hexdigest()
                for key, summary in result["observations"].items():
                    summary["nearest_below"] = unpack(summary["nearest_below"])
                    summary["nearest_above"] = unpack(summary["nearest_above"])
                    summary["samples"] = {
                        int(rel): (unpack(a), unpack(b), test)
                        for rel, (a, b, test) in summary["samples"].items()
                    }
                    observed[key] = Observation(**summary)
                return Trial(
                    result["code"],
                    tuple(result["collected"]),
                    tuple(result["started"]),
                    tuple(map(tuple, result["outcomes"])),
                    result["active"],
                    result["failure_after_activation"],
                    detail,
                    False,
                    observed,
                    result["spawned"],
                    result["bypassed"],
                    result["activation_known"],
                    digest,
                    result["startup_hooks"],
                    result["pytest_origin"],
                )
        except (OSError, SyntaxError, UnicodeError, ValueError) as error:
            return Trial(detail=str(error), transport_error=forked)
