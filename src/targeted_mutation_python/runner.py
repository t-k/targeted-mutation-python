"""Run pytest in independent process groups with a structured worker protocol."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

from .checkpoint import VOLATILE_ENV
from .discovery import load_source
from .forkserver import ForkServer, ForkServers, suite_import_roots
from .model import (
    ArithCompareObservation,
    BoolOpObservation,
    ConditionObservation,
    Edit,
    Observation,
)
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
    spawned_globally: bool = False
    spawned_tests: tuple[str, ...] = ()
    bypassed: bool = False
    coverage: dict = field(default_factory=dict)
    activation_known: bool = True
    observation_digest: str = ""
    startup_hooks: bool = False
    pytest_origin: str = ""
    transport_error: bool = False
    first_failure: dict | None = None
    log_truncated: bool = False
    log_saved: bool = False
    log_save_error: str | None = None
    extra_observations: dict[str, object] = field(default_factory=dict)
    chain_hits: dict[str, tuple[int, bool]] = field(default_factory=dict)
    kill_grace_expired: bool = False

    @property
    def signature(self):
        return self.collected, self.started, self.outcomes

    @property
    def called_count(self) -> int:
        return sum(
            1
            for _, phase, outcome in self.outcomes
            if phase == "call" and outcome != "skipped"
        )

    @property
    def skipped_count(self) -> int:
        skipped_nodes = {
            node
            for node, phase, outcome in self.outcomes
            if phase in {"setup", "call"} and outcome == "skipped"
        }
        return len(skipped_nodes)

    @property
    def passed(self):
        return (
            self.code == 0
            and bool(self.collected)
            and self.started == self.collected
            and Counter(self.collected)
            == Counter(node for node, phase, _ in self.outcomes if phase == "setup")
            and not (self.called_count == 0 and self.skipped_count == len(self.collected))
        )

    def called_outcome(self, nodeid: str) -> str | None:
        return next(
            (
                outcome
                for node, phase, outcome in self.outcomes
                if node == nodeid and phase == "call"
            ),
            None,
        )


def _remap_test_args(
    args: tuple[str, ...], original_root: Path, snapshot_project: Path
) -> list[str]:
    original = original_root.resolve()
    remapped = []
    for arg in args:
        head, sep, tail = arg.partition("::")
        if head and os.path.isabs(head) and not head.startswith("-"):
            candidate = Path(head).resolve()
            if candidate.is_relative_to(original):
                rel = candidate.relative_to(original)
                remapped.append(f"{snapshot_project / rel}{sep}{tail}")
                continue
            if candidate.exists() or sep:
                raise ValueError(f"pytest selector points outside project: {arg}")
        remapped.append(arg)
    return remapped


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
    except PermissionError:
        # macOS can return EPERM when signaling an already-exited session leader.
        if sys.platform != "darwin":
            raise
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


def _wait_exited_nowait(pid: int, timeout: float) -> bool:
    """Wait until pid exits without reaping it (keeps PID owned for killpg)."""
    if timeout <= 0:
        return bool(os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT))
    deadline = monotonic() + timeout
    if _event_wait(pid, timeout) is True:
        if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
            return True
    while True:
        if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
            return True
        remaining = deadline - monotonic()
        if remaining <= 0:
            return False
        select.select([], [], [], min(0.02, remaining))


def wait_for_exit(process: subprocess.Popen, timeout: float) -> int:
    if process.returncode is not None:
        return process.returncode
    if timeout <= 0:
        return process.wait(timeout=0)
    deadline = monotonic() + timeout
    if _event_wait(process.pid, timeout) and (status := process.poll()) is not None:
        return status
    return process.wait(timeout=max(0.0, deadline - monotonic()))


def _atomic_copy_log(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        prefix=f".{destination.name}-",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            with source.open("rb") as src:
                shutil.copyfileobj(src, handle)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def _read_log_excerpt(log: Path, limit: int = 6000) -> tuple[str, bool]:
    if not log.exists():
        return "", False
    size = log.stat().st_size
    if size <= limit:
        return log.read_bytes().decode(errors="replace").strip(), False
    head_len = limit // 2
    tail_len = limit - head_len
    with log.open("rb") as stream:
        head_raw = stream.read(head_len)
        stream.seek(size - tail_len)
        tail_raw = stream.read(tail_len)
    head = head_raw.decode(errors="replace")
    tail = tail_raw.decode(errors="replace")
    if "\n" in head and not head.endswith("\n"):
        head = head.rsplit("\n", 1)[0]
    if "\n" in tail:
        tail = tail.split("\n", 1)[1]
    omitted = max(0, size - len(head.encode("utf-8")) - len(tail.encode("utf-8")))
    excerpt = f"{head}\n... [truncated {omitted} bytes of {size} total] ...\n{tail}"
    return excerpt.strip(), True


SUBPROCESS_SITECUSTOMIZE = """\
import dis
import importlib.util
import json
import os
import sys

_tmt_dir = os.path.dirname(os.path.abspath(__file__))
_tmt_target = os.environ.get("TMT_SUBPROC_TARGET", "")
_tmt_hits = os.environ.get("TMT_SUBPROC_HITS", "")
_tmt_start = int(os.environ.get("TMT_SUBPROC_START", "0") or "0")
_tmt_end = int(os.environ.get("TMT_SUBPROC_END", "0") or "0")
_tmt_span_raw = os.environ.get("TMT_SUBPROC_SPAN", "")
_tmt_span = tuple(json.loads(_tmt_span_raw)) if _tmt_span_raw else None
_tmt_spawn_test = os.environ.get("TMT_SUBPROC_TEST", "") or None
_tmt_spawn_scope_raw = os.environ.get("TMT_SUBPROC_SCOPE", "")
_tmt_spawn_scope = json.loads(_tmt_spawn_scope_raw) if _tmt_spawn_scope_raw else None

def _tmt_chain_sitecustomize():
    found = None
    for entry in list(sys.path):
        if not entry or os.path.abspath(entry) == _tmt_dir:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate):
            found = candidate
            break
    if found is not None:
        spec = importlib.util.spec_from_file_location("sitecustomize", found)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            sys.modules["sitecustomize"] = mod
            spec.loader.exec_module(mod)
    else:
        sys.modules.pop("sitecustomize", None)

_tmt_chain_sitecustomize()

if _tmt_target and _tmt_hits and _tmt_start > 0 and os.environ.get("TMT_IN_WORKER") != "1":
    _tmt_done = False
    _tmt_cache = {}

    def _tmt_matches(filename):
        if not filename or filename.startswith("<"):
            return False
        if filename == _tmt_target:
            return True
        try:
            return os.path.realpath(os.path.abspath(filename)) == _tmt_target
        except OSError:
            return False

    def _tmt_offsets(code):
        if code not in _tmt_cache:
            first, last = _tmt_span[:2], _tmt_span[2:]
            matched = {
                ins.offset
                for ins in dis.get_instructions(code)
                if ins.opname not in {"RESUME", "RETURN_GENERATOR", "COPY_FREE_VARS"}
                and ins.positions.lineno is not None
                and ins.positions.col_offset is not None
                and first <= (ins.positions.lineno, ins.positions.col_offset)
                and (ins.positions.end_lineno, ins.positions.end_col_offset) <= last
            }
            _tmt_cache[code] = matched
        return _tmt_cache[code]

    def _tmt_record():
        global _tmt_done
        if _tmt_done:
            return
        _tmt_done = True
        try:
            with open(_tmt_hits, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps({"test": _tmt_spawn_test, "scope": _tmt_spawn_scope}) + "\\n"
                )
                fh.flush()
        except OSError:
            pass

    _tmt_mon = getattr(sys, "monitoring", None)
    _tmt_installed = False
    if _tmt_mon is not None:
        _tmt_slot = next((s for s in (4, 3, 2, 1, 0) if _tmt_mon.get_tool(s) is None), None)
        if _tmt_slot is not None:
            _tmt_ev = _tmt_mon.events
            _tmt_mon.use_tool_id(_tmt_slot, "targeted-mutation-python-subproc")

            def _tmt_on_start(code, _offset):
                if not _tmt_matches(code.co_filename):
                    return _tmt_mon.DISABLE
                if _tmt_span is not None:
                    if not _tmt_offsets(code):
                        return _tmt_mon.DISABLE
                    _tmt_mon.set_local_events(_tmt_slot, code, _tmt_ev.INSTRUCTION)
                    return _tmt_mon.DISABLE
                _tmt_mon.set_local_events(_tmt_slot, code, _tmt_ev.LINE)
                return _tmt_mon.DISABLE

            def _tmt_on_instruction(code, offset):
                if offset in _tmt_cache.get(code, ()):
                    _tmt_record()

            def _tmt_on_line(_code, lineno):
                if _tmt_start <= lineno <= _tmt_end:
                    _tmt_record()

            _tmt_mon.register_callback(_tmt_slot, _tmt_ev.PY_START, _tmt_on_start)
            if _tmt_span is not None:
                _tmt_mon.register_callback(_tmt_slot, _tmt_ev.INSTRUCTION, _tmt_on_instruction)
            else:
                _tmt_mon.register_callback(_tmt_slot, _tmt_ev.LINE, _tmt_on_line)
            _tmt_mon.set_events(_tmt_slot, _tmt_ev.PY_START)
            _tmt_installed = True

    if not _tmt_installed:
        def _tmt_trace(frame, event, _arg):
            if event == "call":
                if not _tmt_matches(frame.f_code.co_filename):
                    return None
                if _tmt_span is not None:
                    if not _tmt_offsets(frame.f_code):
                        return None
                    frame.f_trace_lines = False
                    frame.f_trace_opcodes = True
                return _tmt_trace
            if _tmt_span is None and event == "line" and _tmt_start <= frame.f_lineno <= _tmt_end:
                _tmt_record()
            elif _tmt_span is not None and event == "opcode" and frame.f_lasti in _tmt_cache.get(frame.f_code, ()):
                _tmt_record()
            return _tmt_trace

        import threading

        threading.settrace(_tmt_trace)
        sys.settrace(_tmt_trace)
"""


def _run_spawned_env(sandbox, extra_env=None):
    environment = {
        k: v for k, v in os.environ.items() if k not in VOLATILE_ENV
    }
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTEST_DEBUG_TEMPROOT"] = str(sandbox)
    if extra_env:
        environment.update(extra_env)
    return environment


class Runner:
    def __init__(
        self,
        workspace: Workspace,
        timeout: float,
        args: tuple[str, ...],
        kill_grace: float = 2.0,
    ):
        self.workspace = workspace
        self.timeout = timeout
        self.args = args
        self.kill_grace = kill_grace
        self.running = set()
        self.lock = threading.Lock()
        self.cancelled = False
        self.forkservers = None
        self.active_forkservers = set()
        self.forkserver_runs = 0
        self.graceful_timeouts = 0
        self.forced_kills = 0

    def _record_timeout(self, grace_expired: bool) -> None:
        with self.lock:
            if grace_expired:
                self.forced_kills += 1
            else:
                self.graceful_timeouts += 1

    def close(self):
        if self.forkservers is not None:
            self.forkservers.close()
            self.forkservers = None

    def enable_forkserver(self, baseline, observations, extra_observations=None):
        if baseline.startup_hooks:
            return "custom Python startup hooks"
        environment = {
            k: v for k, v in os.environ.items() if k not in VOLATILE_ENV
        }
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
                kill_grace=self.kill_grace,
            )
        )
        warm = self.execute(
            observations=observations,
            extra_observations=extra_observations,
            use_forkserver=True,
            forkserver_fallback=False,
        )
        self.forkserver_runs = 0
        if not warm_matches(baseline, warm):
            self.close()
            return (
                warm.detail
                if warm.code is None
                else "warm baseline did not match the fresh baseline"
            )
        return None

    def _run_forked(
        self, sandbox, project, request, response, log, *, allow_fallback=True
    ):
        dispatched = False
        try:
            with self.forkservers.lane() as server:
                server.prepare(project, request, response, log)
                try:
                    with self.lock:
                        if self.cancelled:
                            raise OSError("cancelled before worker execution")
                        self.active_forkservers.add(server)
                        server.go()
                        dispatched = True
                        self.forkserver_runs += 1
                    try:
                        return server.wait(self.timeout), False
                    except TimeoutError:
                        server.timeout()
                        status = server.wait(self.kill_grace + 2.0)
                        grace_expired = self.kill_grace <= 0 or status == -int(
                            signal.SIGKILL
                        )
                        self._record_timeout(grace_expired)
                        return status, True
                finally:
                    with self.lock:
                        self.active_forkservers.discard(server)
        except (OSError, ValueError):
            if dispatched or not allow_fallback:
                raise
            return self._run_spawned(sandbox, project, request, response, log)

    def _run_spawned(self, sandbox, project, request, response, log, extra_env=None):
        environment = _run_spawned_env(sandbox, extra_env=extra_env)
        entry = Path(__file__).with_name("__init__.py").resolve()
        process = None
        timed_out = False
        kill_grace_expired = False
        with log.open("wb") as stream:
            try:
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
                if hasattr(os, "waitid"):
                    if not _wait_exited_nowait(process.pid, self.timeout):
                        timed_out = True
                        if self.kill_grace > 0:
                            signal_group(process.pid, signal.SIGTERM)
                            if not _wait_exited_nowait(process.pid, self.kill_grace):
                                kill_grace_expired = True
                                signal_group(process.pid, signal.SIGKILL)
                        else:
                            kill_grace_expired = True
                            signal_group(process.pid, signal.SIGKILL)
                else:
                    try:
                        wait_for_exit(process, self.timeout)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        if self.kill_grace > 0:
                            signal_group(process.pid, signal.SIGTERM)
                            try:
                                wait_for_exit(process, self.kill_grace)
                            except subprocess.TimeoutExpired:
                                kill_grace_expired = True
                                signal_group(process.pid, signal.SIGKILL)
                                process.wait()
                        else:
                            kill_grace_expired = True
                            signal_group(process.pid, signal.SIGKILL)
                            process.wait()
            finally:
                if process is not None:
                    with self.lock:
                        self.running.discard(process.pid)
                    if timed_out and not kill_grace_expired:
                        if process.returncode is None:
                            process.wait()
                        try:
                            os.killpg(process.pid, 0)
                            # Child processes remained in the process group after parent exited.
                            kill_grace_expired = True
                        except (ProcessLookupError, PermissionError):
                            pass
                    signal_group(process.pid, signal.SIGKILL)
                    if process.returncode is None:
                        process.wait()
        if timed_out:
            self._record_timeout(kill_grace_expired)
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
        override_file=None,
        args=None,
        use_forkserver=True,
        forkserver_fallback=True,
        coverage_paths=None,
        save_log: Path | None = None,
        extra_observations=None,
        trace_subprocesses: bool = False,
    ):
        forked = (
            self.forkservers is not None
            and use_forkserver
            and not trace_subprocesses
        )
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
                if override_file:
                    path, payload = override_file
                    target_override = (project / path).resolve()
                    if not target_override.is_relative_to(project.resolve()):
                        raise ValueError(f"override file escapes snapshot: {path}")
                    if isinstance(payload, bytes):
                        target_override.write_bytes(payload)
                    else:
                        target_override.write_text(payload, encoding="utf-8")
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
                effective_args = _remap_test_args(
                    tuple(self.args if args is None else args),
                    self.workspace.root,
                    project,
                )
                extra_env = None
                subproc_hits_path = None
                if route == "physical" and edit and trace_subprocesses:
                    from .worker import expression_span

                    subproc_dir = sandbox / "tmt_subproc"
                    subproc_dir.mkdir(exist_ok=True)
                    (subproc_dir / "sitecustomize.py").write_text(
                        SUBPROCESS_SITECUSTOMIZE, encoding="utf-8"
                    )
                    subproc_hits_path = sandbox / "subproc_hits.jsonl"
                    existing_pypath = os.environ.get("PYTHONPATH", "")
                    pypath = (
                        f"{subproc_dir}{os.pathsep}{existing_pypath}"
                        if existing_pypath
                        else str(subproc_dir)
                    )
                    span_json = ""
                    if edit.is_expression:
                        orig_source = load_source(self.workspace.seed / edit.path, self.workspace.seed)
                        span_json = json.dumps(list(expression_span(data, orig_source)))
                    extra_env = {
                        "PYTHONPATH": pypath,
                        "TMT_IN_WORKER": "1",
                        "TMT_SUBPROC_TARGET": str((project / edit.path).resolve()),
                        "TMT_SUBPROC_START": str(edit.line),
                        "TMT_SUBPROC_END": str(edit.end_line),
                        "TMT_SUBPROC_SPAN": span_json,
                        "TMT_SUBPROC_HITS": str(subproc_hits_path),
                    }
                request.write_text(
                    json.dumps(
                        {
                            "original": str(self.workspace.root),
                            "observations": observations or {},
                            "extra_observations": extra_observations or {},
                            "edit": data,
                            "route": route,
                            "args": effective_args,
                            "coverage_paths": list(coverage_paths or ()),
                            "subproc_hits": str(subproc_hits_path)
                            if subproc_hits_path
                            else None,
                        }
                    )
                )
                if forked:
                    status, timed_out = self._run_forked(
                        sandbox,
                        project,
                        request,
                        response,
                        log,
                        allow_fallback=forkserver_fallback,
                    )
                else:
                    status, timed_out = self._run_spawned(
                        sandbox, project, request, response, log, extra_env=extra_env
                    )
                log_saved = False
                log_save_error = None
                if save_log is not None and log.exists():
                    try:
                        _atomic_copy_log(log, save_log)
                        log_saved = True
                    except OSError as error:
                        log_save_error = str(error)
                detail, log_truncated = _read_log_excerpt(log)
                if timed_out:
                    return Trial(
                        detail=detail or "pytest timed out",
                        timed_out=True,
                        log_truncated=log_truncated,
                        log_saved=log_saved,
                        log_save_error=log_save_error,
                    )
                if status or not response.exists():
                    if status is not None and status < 0:
                        try:
                            sig_name = signal.Signals(-status).name
                        except ValueError:
                            sig_name = f"signal {-status}"
                        sig_detail = f"worker terminated by {sig_name} (status {status})"
                        merged_detail = (
                            f"{sig_detail}\n{detail}" if detail else sig_detail
                        )
                    else:
                        merged_detail = detail or f"worker exited with status {status}"
                    return Trial(
                        detail=merged_detail,
                        log_truncated=log_truncated,
                        log_saved=log_saved,
                        log_save_error=log_save_error,
                    )
                result = json.loads(response.read_text())
                if result["outside"]:
                    return Trial(
                        detail=f"project modules imported outside the snapshot: {result['outside']}",
                        transport_error=forked,
                        log_saved=log_saved,
                        log_save_error=log_save_error,
                    )
                observed = {}
                raw_extra = result.get("extra_observations", {})
                raw_chain_hits = result.get("chain_hits", {})
                digest_payload = (
                    result["observations"]
                    if not raw_extra and not raw_chain_hits
                    else {
                        "observations": result["observations"],
                        "extra_observations": raw_extra,
                        "chain_hits": raw_chain_hits,
                    }
                )
                digest = hashlib.sha256(
                    json.dumps(digest_payload, sort_keys=True).encode()
                ).hexdigest()
                for key, summary in result["observations"].items():
                    summary["nearest_below"] = unpack(summary["nearest_below"])
                    summary["nearest_above"] = unpack(summary["nearest_above"])
                    summary["samples"] = {
                        int(rel): (unpack(a), unpack(b), test)
                        for rel, (a, b, test) in summary["samples"].items()
                    }
                    observed[key] = Observation(**summary)
                extra_obs = {}
                for key, payload in raw_extra.items():
                    kind = payload.get("kind")
                    if kind == "condition":
                        extra_obs[key] = ConditionObservation(
                            hits=payload["hits"],
                            unknown=payload["unknown"],
                            seen_true=payload["seen_true"],
                            seen_false=payload["seen_false"],
                            true_test=payload["true_test"],
                            false_test=payload["false_test"],
                        )
                    elif kind == "boolop":
                        extra_obs[key] = BoolOpObservation(
                            arity=payload["arity"],
                            hits=payload["hits"],
                            unknown=payload["unknown"],
                            term_hits=payload["term_hits"],
                            term_true=payload["term_true"],
                            term_false=payload["term_false"],
                            term_true_count=payload.get("term_true_count", []),
                            term_false_count=payload.get("term_false_count", []),
                            term_pure_type=payload["term_pure_type"],
                            term_true_test=payload["term_true_test"],
                            term_false_test=payload["term_false_test"],
                        )
                    elif kind == "arith":
                        extra_obs[key] = ArithCompareObservation(
                            hits=payload["hits"],
                            unknown=payload["unknown"],
                            changed_ops=payload["changed_ops"],
                        )
                chain_hits = {
                    key: (int(val[0]), bool(val[1]))
                    for key, val in raw_chain_hits.items()
                }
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
                    result.get("spawned_globally", False),
                    tuple(result.get("spawned_tests", ())),
                    result["bypassed"],
                    result.get("coverage", {}),
                    result["activation_known"],
                    digest,
                    result["startup_hooks"],
                    result["pytest_origin"],
                    False,
                    result.get("first_failure"),
                    log_truncated,
                    log_saved,
                    log_save_error,
                    extra_obs,
                    chain_hits,
                )
        except (OSError, SyntaxError, UnicodeError, ValueError) as error:
            return Trial(detail=str(error), transport_error=forked)
