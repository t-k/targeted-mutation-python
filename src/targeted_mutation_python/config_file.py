"""Find and read project configuration: ``tmt.toml`` or ``[tool.tmt]`` in ``pyproject.toml``.

``tmt.toml`` is shared by all Targeted Mutation Testing tools. Each tool reads the table
named after its language and ignores the tables of the others.
"""

from __future__ import annotations

import os
import re
import stat
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

SECTION = "python"
TOOL_SECTIONS = ("rust", "c", "go", "kotlin", "swift", "python", "ts", "fstar")
FILE_NAMES = ("tmt.toml", ".config/tmt.toml")
MAX_BYTES = 1024 * 1024
# Control characters other than tab, line feed and carriage return, and bidirectional
# controls, which can make a file read differently from what it means.
_UNSAFE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)


@dataclass(frozen=True)
class ProjectConfig:
    """The settings of one project and where they came from."""

    values: dict = field(default_factory=dict)
    section: str = "[tool.tmt]"
    path: Path | None = None
    # Directory that file-valued settings are relative to; None keeps them as written.
    base: Path | None = None


def _exists(path: Path) -> bool:
    return os.path.lexists(path)


def find_tmt_toml(root: Path) -> tuple[Path, str] | None:
    """Return the directory nearest to ``root`` with a ``tmt.toml``, and the file's name there.

    The search looks no higher than the repository.
    """
    directories = [root, *root.parents]
    repository = next(
        (index for index, item in enumerate(directories) if _exists(item / ".git")), 0
    )
    for directory in directories[: repository + 1]:
        found = [name for name in FILE_NAMES if _exists(directory / name)]
        if len(found) > 1:
            raise ValueError(
                f"both {directory / found[0]} and {directory / found[1]} exist; "
                "keep one of them, they are not merged"
            )
        if found:
            return directory, found[0]
    return None


def _check_inherited_dir(path: Path, status: os.stat_result) -> None:
    if status.st_uid not in {0, os.geteuid()}:
        raise ValueError(
            f"{path} belongs to another user (uid {status.st_uid}) and is above the project; "
            "pass --no-config to ignore it"
        )
    if status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ValueError(
            f"{path} can be changed by other users (mode {stat.S_IMODE(status.st_mode):04o}) and is "
            "above the project; run `chmod go-w` on it, or pass --no-config to ignore it"
        )


def _open(directory: Path, name: str, *, inherited: bool = False) -> int:
    """Open ``name`` below ``directory`` without following links in any part of ``name``."""
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK | os.O_CLOEXEC
    descriptor = os.open(directory, dir_flags)
    if inherited:
        try:
            _check_inherited_dir(directory, os.fstat(descriptor))
        except Exception:
            os.close(descriptor)
            raise
    path = directory
    parts = Path(name).parts
    for part in parts:
        path /= part
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        if part != parts[-1]:
            flags |= os.O_DIRECTORY
        try:
            opened = os.open(part, flags, dir_fd=descriptor)
            if inherited and part != parts[-1]:
                try:
                    _check_inherited_dir(path, os.fstat(opened))
                except Exception:
                    os.close(opened)
                    raise
        except OSError as error:
            # The error number for a link depends on the system and on O_DIRECTORY.
            if path.is_symlink():
                raise ValueError(f"{path} must not be a symbolic link") from error
            raise
        finally:
            if descriptor is not None:
                os.close(descriptor)
        descriptor = opened
    return descriptor


def _read_text(directory: Path, name: str, *, inherited: bool) -> str:
    """Read a file once, checking the opened file rather than its name.

    An ``inherited`` file comes from above the project. The settings can name commands to
    run, so in a shared directory such as ``/tmp`` it must not be another user's file, or
    one that other users can change.
    """
    path = directory / name
    descriptor = _open(directory, name, inherited=inherited)
    status = os.fstat(descriptor)
    problem = None
    if not stat.S_ISREG(status.st_mode):
        problem = "must be a regular file"
    elif inherited and status.st_uid not in {0, os.geteuid()}:
        problem = (
            f"belongs to another user (uid {status.st_uid}) and is above the project; "
            "pass --no-config to ignore it"
        )
    elif inherited and status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        problem = (
            f"can be changed by other users (mode {stat.S_IMODE(status.st_mode):04o}) and is "
            "above the project; run `chmod go-w` on it, or pass --no-config to ignore it"
        )
    if problem:
        os.close(descriptor)
        raise ValueError(f"{path} {problem}")
    with os.fdopen(descriptor, "rb") as handle:
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"{path} is larger than 1 MiB")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not valid UTF-8: {error}") from error
    if match := _UNSAFE.search(text):
        line = text.count("\n", 0, match.start()) + 1
        raise ValueError(
            f"{path}:{line} contains the disallowed character U+{ord(match[0]):04X}"
        )
    return text


def _unsafe_strings(value: object) -> bool:
    """Whether a decoded value holds a character that an escape such as ``\\u0000`` hid."""
    if isinstance(value, str):
        return _UNSAFE.search(value) is not None
    if isinstance(value, dict):
        return any(_unsafe_strings(key) or _unsafe_strings(item) for key, item in value.items())
    return isinstance(value, list) and any(map(_unsafe_strings, value))


def read_tmt_toml(directory: Path, name: str, *, inherited: bool) -> dict | None:
    """Return the ``[python]`` table of a ``tmt.toml``, or None when the file has none."""
    path = directory / name
    text = _read_text(directory, name, inherited=inherited)
    try:
        data = tomllib.loads(text)
    except ValueError as error:
        raise ValueError(f"cannot parse {path}: {error}") from error
    known = ", ".join(f"[{name}]" for name in TOOL_SECTIONS)
    problems = []
    for name, value in data.items():
        if name in TOOL_SECTIONS:
            if not isinstance(value, dict):
                problems.append(f"[{name}] must be a table")
        elif isinstance(value, dict):
            problems.append(f"unknown section [{name}]; expected one of {known}")
        else:
            problems.append(f"key {name!r} is outside a section; expected it below [{SECTION}]")
    if problems:
        raise ValueError(f"invalid {path}: " + "; ".join(problems))
    section = data.get(SECTION)
    if _unsafe_strings(section):
        raise ValueError(
            f"invalid {path}: [{SECTION}] contains a control or bidirectional character"
        )
    return section


def read_pyproject(root: Path) -> dict:
    """Return ``[tool.tmt]`` of ``root``'s ``pyproject.toml``, or an empty table."""
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return {}
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except ValueError as error:  # invalid TOML or UTF-8; neither message names the file
        raise ValueError(f"cannot parse {pyproject}: {error}") from error
    tool = data.get("tool", {})
    if not isinstance(tool, dict):
        raise ValueError(f"[tool] in {pyproject} must be a table")
    section = tool.get("tmt", {})
    if not isinstance(section, dict):
        raise ValueError(f"[tool.tmt] in {pyproject} must be a table")
    return section


def load(root: Path) -> ProjectConfig:
    """Return the settings for ``root``. Two sources with settings are an error."""
    legacy = read_pyproject(root)
    found = find_tmt_toml(root)
    if found is None:
        return ProjectConfig(legacy)
    directory, name = found
    shared = read_tmt_toml(directory, name, inherited=directory != root)
    if shared and legacy:
        raise ValueError(
            f"settings exist in both [{SECTION}] of {directory / name} and [tool.tmt] of "
            f"{root / 'pyproject.toml'}; keep one of them, they are not merged"
        )
    if shared:
        return ProjectConfig(shared, f"[{SECTION}]", directory / name, directory)
    return ProjectConfig(legacy)
