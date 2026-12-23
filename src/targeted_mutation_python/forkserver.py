"""A Linux broker that imports pytest once and owns each forked worker."""

from __future__ import annotations

import ctypes
import errno
import importlib.machinery
import json
import math
import os
import select
import signal
import site
import socket
import subprocess
import sys
from contextlib import contextmanager, suppress
from pathlib import Path
from queue import Empty, LifoQueue
from threading import Lock
from time import monotonic

FRAME_SIZE = 65_536


def supported():
    return sys.platform.startswith("linux") and hasattr(os, "waitid")


def _set_pdeathsig_sigkill(broker_pid: int) -> bool:
    """Bind worker lifetime to its broker on Linux via PR_SET_PDEATHSIG."""
    if not sys.platform.startswith("linux"):
        return True
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.restype = ctypes.c_int
        if libc.prctl(1, int(signal.SIGKILL), 0, 0, 0) != 0:
            return False
    except OSError:
        return False
    return os.getppid() == broker_pid


def _worker_owned_by_broker(worker_pid: int, broker_pid: int) -> bool:
    """Verify via /proc that worker_pid is still a direct child session of broker_pid."""
    try:
        stat = Path(f"/proc/{worker_pid}/stat").read_bytes()
    except OSError:
        return False
    rparen = stat.rfind(b")")
    if rparen == -1:
        return False
    fields = stat[rparen + 2 :].split()
    if len(fields) < 4:
        return False
    try:
        ppid = int(fields[1])
        pgid = int(fields[2])
    except ValueError:
        return False
    return ppid == broker_pid and pgid == worker_pid


def _send(connection, data):
    message = json.dumps(data).encode()
    if len(message) > FRAME_SIZE or connection.send(message) != len(message):
        raise OSError("forkserver message could not be sent")


def _receive(connection):
    message, _, flags, _ = connection.recvmsg(FRAME_SIZE)
    if flags & socket.MSG_TRUNC:
        raise OSError("forkserver message was truncated")
    return json.loads(message) if message else None


def suite_import_roots(root, node_ids):
    directories = {root}
    for node in node_ids:
        test = (root / node.partition("::")[0]).resolve()
        if not test.is_relative_to(root):
            raise ValueError("pytest collected tests outside the project")
        for parent in test.parents:
            if parent == root:
                break
            directories.add(parent)
    return tuple(sorted(directories))


def _executable_startup_file():
    directories = site.getsitepackages()
    if site.ENABLE_USER_SITE:
        directories.append(site.getusersitepackages())
    normal_setuptools = (
        "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = "
        "os.environ.get(var, 'local') == 'local'; enabled and "
        "__import__('_distutils_hack').add_shim();"
    )
    for directory in directories:
        for path in Path(directory).glob("*.pth"):
            for line in path.read_text(errors="replace").splitlines():
                if not line.startswith(("import ", "import\t")):
                    continue
                if (
                    path.name == "distutils-precedence.pth"
                    and line.strip() == normal_setuptools
                ):
                    continue
                return path
    return None


class ForkServer:
    def __init__(
        self,
        bootstrap,
        entry,
        root,
        storage,
        environment,
        deadline,
        test_paths=(),
        kill_grace: float = 2.0,
    ):
        if startup := _executable_startup_file():
            raise ValueError(
                f"forkserver cannot preload with executable startup file: {startup}"
            )
        self.connection, remote = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.process = None
        self.startup_timeout = deadline
        self.active = False
        self.closed = False
        self.worker_pid = None
        self.last_timed_out = False
        try:
            with remote:
                inherited = dict(environment)
                paths = inherited.pop("PYTHONPATH", None)
                if paths and any(
                    not Path(path).is_absolute() for path in paths.split(os.pathsep)
                ):
                    raise ValueError("forkserver needs absolute PYTHONPATH entries")
                self.process = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        bootstrap
                        + "from _targeted_mutation_worker.forkserver import serve\nraise SystemExit(serve())\n",
                        str(entry),
                        str(remote.fileno()),
                        str(root),
                        json.dumps(paths),
                        json.dumps(list(map(str, test_paths))),
                        str(kill_grace),
                    ],
                    cwd=storage,
                    env=inherited,
                    pass_fds=(remote.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            kind, detail = self._reply(deadline)
            if kind != "ready":
                raise ValueError(str(detail))
        except BaseException:
            self.close()
            raise

    def _reply(self, timeout):
        self.connection.settimeout(timeout)
        reply = _receive(self.connection)
        if not isinstance(reply, list) or len(reply) != 2:
            raise OSError("forkserver exited or sent an invalid response")
        return reply

    def prepare(self, project, request, response, log):
        self.connection.settimeout(self.startup_timeout)
        _send(self.connection, list(map(str, (project, request, response, log))))
        kind, value = self._reply(self.startup_timeout)
        if kind != "pid" or type(value) is not int or value <= 1:
            raise OSError(f"forkserver failed to prepare trial: {value}")
        self.active = True
        self.worker_pid = value
        self.last_timed_out = False
        return value

    def go(self):
        _send(self.connection, "go")

    def timeout(self):
        self.connection.settimeout(1)
        _send(self.connection, "timeout")

    def interrupt(self):
        with suppress(OSError):
            self.connection.shutdown(socket.SHUT_RDWR)

    def wait(self, timeout):
        kind, value = self._reply(timeout)
        self.active = False
        self.worker_pid = None
        if kind not in {"exit", "timeout"} or type(value) is not int:
            raise OSError(f"forkserver failed to finish trial: {value}")
        self.last_timed_out = kind == "timeout"
        return value

    def close(self):
        if self.closed:
            return
        self.closed = True
        worker_pid = self.worker_pid
        self.worker_pid = None
        self.connection.close()
        if self.process is not None:
            broker_pid = self.process.pid
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    if worker_pid is not None:
                        # Pause broker before inspecting /proc so it cannot reap
                        # worker_pid and allow PID reuse before killpg runs.
                        with suppress(ProcessLookupError, PermissionError, OSError):
                            os.kill(broker_pid, signal.SIGSTOP)
                        if _worker_owned_by_broker(worker_pid, broker_pid):
                            with suppress(ProcessLookupError, PermissionError, OSError):
                                os.killpg(worker_pid, signal.SIGKILL)
                finally:
                    self.process.kill()
                    self.process.wait()


class ForkServers:
    def __init__(self, factory):
        self.factory = factory
        self.available = LifoQueue()
        self.servers = []
        self.lock = Lock()

    @contextmanager
    def lane(self):
        try:
            server = self.available.get_nowait()
        except Empty:
            server = self.factory()
            with self.lock:
                self.servers.append(server)
        try:
            yield server
        except BaseException:
            server.close()
            raise
        finally:
            if not server.closed and not server.active:
                self.available.put(server)

    def close(self):
        for server in self.servers:
            server.close()


def _origin_in_project(module, root, prefix):
    origin = vars(module).get("__file__") if isinstance(module, type(sys)) else None
    if not isinstance(origin, str):
        return False
    path = Path(origin).resolve()
    return path.is_relative_to(root) and not path.is_relative_to(prefix)


def _shadowing_entry(root, paths, test_paths, names):
    """Return a project entry that hides a preloaded top-level module, if any."""
    search = {root, root / "src", *map(Path, paths)}
    # pytest puts the first directory without __init__.py on sys.path, so files in a
    # package directory are submodules and cannot hide a top-level module.
    search.update(
        path for path in map(Path, test_paths) if not (path / "__init__.py").is_file()
    )
    suffixes = tuple(importlib.machinery.all_suffixes())
    for directory in sorted(search):
        if directory.is_file():
            raise ValueError(
                f"forkserver does not preload with archive import paths: {directory}"
            )
        if not directory.is_dir():
            continue
        for found in directory.iterdir():
            if found.is_dir():
                # A namespace directory never wins over a regular module.
                shadows = found.name in names and any(
                    (found / f"__init__{suffix}").is_file() for suffix in suffixes
                )
            else:
                shadows = found.name.partition(".")[
                    0
                ] in names and found.name.endswith(suffixes)
            if shadows:
                return found
    return None


def _preload(root, paths, test_paths):
    from .worker import main

    if {"sitecustomize", "usercustomize"} & sys.modules.keys():
        raise ValueError("custom Python startup prevents safe pytest preloading")
    if len(os.listdir("/proc/self/task")) != 1:
        raise ValueError("forkserver startup created native threads")
    prefix = Path(sys.prefix).resolve()
    if any(
        _origin_in_project(module, root, prefix)
        for name, module in tuple(sys.modules.items())
        if name != __package__ and not name.startswith(__package__ + ".")
    ):
        raise ValueError("project code was imported during Python startup")
    for entry in sys.path:
        path = Path(entry).resolve()
        if path.is_relative_to(root) and not path.is_relative_to(prefix):
            raise ValueError("project code is on the broker startup path")
    import pytest  # noqa: F401 - inherited by the forked worker

    if len(os.listdir("/proc/self/task")) != 1:
        raise ValueError("preloading pytest created native threads")

    names = {name.partition(".")[0] for name in sys.modules}
    if found := _shadowing_entry(root, paths, test_paths, names):
        raise ValueError(
            f"project or PYTHONPATH entry can shadow a preloaded module: {found}"
        )
    return main


def _wait_or_disconnect(connection, pid, kill_grace: float = 2.0):
    watch = select.poll()
    watch.register(connection, select.POLLIN | select.POLLHUP | select.POLLERR)
    pidfd = None
    deadline = None
    timed_out = False
    try:
        if hasattr(os, "pidfd_open"):
            try:
                pidfd = os.pidfd_open(pid)
                watch.register(pidfd, select.POLLIN)
            except OSError:
                if pidfd is not None:
                    os.close(pidfd)
                pidfd = None
        while not os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
            interval = -1 if pidfd is not None else 25
            if deadline is not None:
                delay = math.ceil((deadline - monotonic()) * 1000)
                if delay <= 0:
                    break
                delay = min(delay, 60_000)
                interval = delay if interval < 0 else min(interval, delay)
            events = watch.poll(interval)
            if any(fd == connection.fileno() for fd, _ in events):
                if _receive(connection) != "timeout" or deadline is not None:
                    return False, timed_out
                if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                    return True, False
                timed_out = True
                if kill_grace <= 0:
                    break
                with suppress(ProcessLookupError):
                    os.killpg(pid, signal.SIGTERM)
                deadline = monotonic() + kill_grace
        return True, timed_out
    finally:
        if pidfd is not None:
            os.close(pidfd)


def _kill_and_reap(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        # Prior to the readiness byte the child may still be in the broker's group.
        with suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def _child(gate, pythonpath, paths, args, main, broker_pid):
    project, request, response, log = map(Path, args)
    with gate:
        if not _set_pdeathsig_sigkill(broker_pid):
            return 1
        os.setsid()
        gate.sendall(b"r")
        if gate.recv(1) != b"g":
            return 1
    os.chdir(project)
    os.environ["PYTEST_DEBUG_TEMPROOT"] = str(request.parent)
    if pythonpath is not None:
        os.environ["PYTHONPATH"] = pythonpath
    if paths:
        position = 1 if sys.path and sys.path[0] == "" else 0
        sys.path[position:position] = paths
    sys.argv[:] = ["-c", str(request), str(response)]
    with log.open("wb") as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
    main()
    return 0


def serve():
    descriptor, project, serialized_path, serialized_test_paths, *rest = sys.argv[1:]
    kill_grace = float(rest[0]) if rest else 2.0
    pythonpath = json.loads(serialized_path)
    test_paths = json.loads(serialized_test_paths)
    paths = pythonpath.split(os.pathsep) if pythonpath else []
    with socket.socket(fileno=int(descriptor)) as connection:
        try:
            if not supported():
                raise ValueError("forkserver is supported on Linux only")
            main = _preload(Path(project), paths, test_paths)
        except (OSError, ValueError, ImportError) as error:
            _send(connection, ["error", str(error)])
            return 1
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        _send(connection, ["ready", None])
        while (request := _receive(connection)) is not None:
            if request == "timeout":
                # The child can exit just before the deadline packet reaches the broker.
                continue
            if not isinstance(request, list) or len(request) != 4:
                return 1
            gate, child_gate = socket.socketpair()
            broker_pid = os.getpid()
            try:
                pid = os.fork()
            except OSError as error:
                gate.close()
                child_gate.close()
                if error.errno != errno.EINTR:
                    _send(connection, ["error", str(error)])
                return 1
            if pid == 0:
                gate.close()
                connection.close()
                return _child(child_gate, pythonpath, paths, request, main, broker_pid)
            child_gate.close()
            finished = False
            timed_out = False
            try:
                with gate:
                    if gate.recv(1) != b"r":
                        _send(
                            connection, ["error", "worker could not create a session"]
                        )
                        return 1
                    _send(connection, ["pid", pid])
                    if _receive(connection) != "go":
                        return 1
                    gate.sendall(b"g")
                finished, timed_out = _wait_or_disconnect(connection, pid, kill_grace)
            finally:
                status = _kill_and_reap(pid)
            if not finished:
                return 1
            _send(connection, ["timeout" if timed_out else "exit", status])
    return 0
