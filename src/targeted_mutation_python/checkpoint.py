"""Locked, crash-recoverable JSONL checkpoints bound to a complete campaign identity."""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None
import hashlib
import importlib.metadata
import json
import os
import re
import stat
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

from .scope import is_cargo_target_dir, is_omitted_dir

EDITABLE_DOT_OMIT = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        ".tox",
        ".nox",
        ".worktree",
        ".worktrees",
        ".pytest_cache",
        ".hypothesis",
        ".ruff_cache",
        ".mypy_cache",
        ".claude",
        ".vscode",
        ".idea",
        ".eggs",
        ".cache",
    }
)

# Variables left out of the campaign identity. The runner removes exactly the
# same names from every worker's environment, so a test can never observe a
# value the identity ignores. Do not add a name here that tests may rely on
# (for example SSH_AUTH_SOCK or CI variables): it would vanish from the tests.
VOLATILE_ENV = frozenset(
    {
        "SHLVL",
        "OLDPWD",
        "_",
        "TERM_SESSION_ID",
        "TERM_PROGRAM",
        "TERM_PROGRAM_VERSION",
        "SSH_CONNECTION",
        "SSH_CLIENT",
        "SSH_TTY",
        "TMUX",
        "TMUX_PANE",
        "ITERM_SESSION_ID",
    }
)


def _editable_roots(project_root: Path) -> list[Path]:
    roots = []
    resolved_project = project_root.resolve()
    for dist in importlib.metadata.distributions():
        raw = dist.read_text("direct_url.json")
        if not raw:
            continue
        try:
            info = json.loads(raw)
        except ValueError:
            continue
        if not info.get("dir_info", {}).get("editable"):
            continue
        url = info.get("url", "")
        if not url.startswith("file://"):
            continue
        target = Path(unquote(urlparse(url).path)).resolve()
        if target.is_dir() and not target.is_relative_to(resolved_project):
            roots.append(target)
    return sorted(set(roots))


def identity(root, configuration, edits):
    digest = hashlib.sha256()

    def update(data):
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)

    def text(value):
        update(value.encode("utf-8", errors="surrogateescape"))

    def file(path):
        with path.open("rb") as handle:
            update(
                hashlib.file_digest(handle, "sha256").digest()
                if hasattr(hashlib, "file_digest")
                else chunks(handle)
            )

    def chunks(handle):
        content = hashlib.sha256()
        for data in iter(lambda: handle.read(128 * 1024), b""):
            content.update(data)
        return content.digest()

    text(json.dumps(configuration, sort_keys=True))
    stable_env = sorted(
        (key, value) for key, value in os.environ.items() if key not in VOLATILE_ENV
    )
    text(json.dumps(stable_env))
    text(sys.version)
    text(sys.executable)
    file(Path(sys.executable).resolve())
    distributions = sorted(
        (dist.name or "", dist.version or "")
        for dist in importlib.metadata.distributions()
    )
    text(json.dumps(distributions))
    for editable in _editable_roots(root):
        text(f"editable:{editable}")
        for directory, dirs, files in os.walk(editable):
            current_dir = Path(directory)
            dirs[:] = sorted(
                d
                for d in dirs
                if not is_omitted_dir(editable, current_dir, d)
                and d not in EDITABLE_DOT_OMIT
                and not is_cargo_target_dir(current_dir, d)
            )
            for name in sorted(files):
                if name.endswith(".py"):
                    source = Path(directory, name)
                    text(source.relative_to(editable).as_posix())
                    file(source)
    for engine in sorted(Path(__file__).parent.glob("*.py")):
        text(engine.name)
        file(engine)
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if (
            rel == ".claude"
            and path.is_dir()
            and not path.is_symlink()
            and not any(path.iterdir())
        ):
            continue
        text(rel)
        status = path.lstat()
        text(str(stat.S_IMODE(status.st_mode)))
        if path.is_symlink():
            text("link")
            text(os.readlink(path))
        elif path.is_file():
            text("file")
            file(path)
        else:
            text("directory")
    for edit in edits:
        text(edit.id)
        text(edit.expression)
        text(edit.replacement)
    return digest.hexdigest()


_HEADER_LEAD = b'{"schema":1,"identity":"'
_HEADER_REST = re.compile(rb'[0-9a-f]*(?:"}?)?')


def valid_witness(witness: object) -> bool:
    """Accept both standalone suggestions and verified in-test assertions."""
    if witness is None:
        return True
    return (
        isinstance(witness, dict)
        and witness.get("status") in ("candidate", "verified", "unverified")
        and isinstance(witness.get("assertion"), str)
        and bool(witness["assertion"].strip())
        and all(
            isinstance(witness.get(key, ""), str)
            for key in ("detail", "import", "in_test")
        )
        and all(type(witness.get(key, False)) is bool for key in ("original", "mutant"))
        and type(witness.get("in_test_line", 1)) is int
        and witness.get("in_test_line", 1) > 0
    )


def _is_torn_header(line: bytes) -> bool:
    """Return whether an unterminated line is a cut-off checkpoint header."""
    if _HEADER_LEAD.startswith(line):
        return True
    return line.startswith(_HEADER_LEAD) and bool(
        _HEADER_REST.fullmatch(line[len(_HEADER_LEAD) :])
    )


class Checkpoint:
    def __init__(
        self,
        path: Path,
        campaign_identity: str,
        *,
        reset_on_mismatch: bool = False,
        validate=None,
    ):
        self.path = path
        self.identity = campaign_identity
        self.reset_on_mismatch = reset_on_mismatch
        self.validate = validate
        self.reset = False
        self.records = {}
        self.handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        try:
            try:
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"checkpoint is locked: {self.path}") from error
            self._recover()
        except BaseException:
            self.handle.close()
            raise
        return self

    def __exit__(self, *exc):
        self.handle.close()

    def _recover(self):
        handle = self.handle
        handle.seek(0)
        header = {"schema": 1, "identity": self.identity}
        first = handle.readline()
        if not first:
            handle.truncate(0)
            self._append(header)
            return
        if not first.endswith(b"\n"):
            # A crash while writing the header leaves an unterminated prefix of
            # it and no record, so nothing is lost by starting over. Anything
            # else is some other file and must not be overwritten.
            if not _is_torn_header(first):
                raise ValueError(f"corrupt checkpoint: {self.path}")
            handle.truncate(0)
            self._append(header)
            return
        decoded = self._decode(first)
        if decoded != header:
            is_valid_header = (
                isinstance(decoded, dict)
                and set(decoded) == {"schema", "identity"}
                and type(decoded.get("schema")) is int
                and decoded.get("schema") == 1
                and isinstance(decoded.get("identity"), str)
                and bool(decoded.get("identity"))
            )
            if not is_valid_header:
                raise ValueError(f"corrupt checkpoint: {self.path}")
            if self.reset_on_mismatch:
                handle.seek(0)
                handle.truncate(0)
                self._append(header)
                self.reset = True
                return
            raise ValueError(f"checkpoint identity changed: {self.path}")
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                handle.truncate(start)
                break
            row = self._decode(line)
            if (
                not isinstance(row, dict)
                or set(row) != {"id", "result"}
                or not isinstance(row["id"], str)
                or not isinstance(row["result"], dict)
                or row["id"] in self.records
                or (self.validate is not None and not self.validate(row["result"]))
            ):
                raise ValueError(f"corrupt checkpoint record: {self.path}")
            self.records[row["id"]] = row["result"]

    def _decode(self, line):
        try:
            return json.loads(line)
        except (UnicodeError, ValueError) as error:
            raise ValueError(f"corrupt checkpoint: {self.path}") from error

    def _append(self, data):
        self.handle.write(json.dumps(data, separators=(",", ":")).encode() + b"\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def store(self, edit_id, result):
        self._append({"id": edit_id, "result": result})
        self.records[edit_id] = result
