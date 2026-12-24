"""Project-relative source selection and Git line scope."""

from __future__ import annotations

import fnmatch
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

OMIT = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        ".tox",
        ".nox",
        ".worktree",
        ".worktrees",
        "__pycache__",
        ".pytest_cache",
        ".hypothesis",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
    }
)
PACKAGE_ROOT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg")
PACKAGE_BUILD_DIRS = frozenset({"build", "dist"})
TEST_DIRS = frozenset({"test", "tests", "testdata", "testing"})


def is_package_root(parent: Path, root: Path) -> bool:
    if parent == root:
        return True
    return any((parent / marker).is_file() for marker in PACKAGE_ROOT_MARKERS)


def is_omitted_dir(root: Path, parent: Path, name: str) -> bool:
    if name in OMIT:
        return True
    if name == "docs.local":
        return parent == root
    if name in PACKAGE_BUILD_DIRS:
        return is_package_root(parent, root)
    return False


def compile_exclude_matcher(root: Path, patterns: tuple[str, ...] | list[str]):
    """Return a predicate matching project-relative POSIX paths against exclude patterns.

    Patterns that match an existing path (including symlinks) under ``root`` are
    treated literally using their lexical project-relative path so paths
    containing glob metacharacters like ``[1]`` are not misinterpreted as globs
    and symlink exclusions match the symlink itself rather than its target.
    """
    resolved_root = root.resolve()
    literals: set[str] = set()
    globs: list[str] = []
    for pattern in patterns:
        if not pattern or os.path.isabs(pattern):
            globs.append(pattern)
            continue
        normalized = pattern.rstrip("/")
        if not normalized:
            continue
        if os.sep != "/":
            normalized = normalized.replace(os.sep, "/")
        lexical = os.path.normpath(normalized)
        if os.sep != "/":
            lexical = lexical.replace(os.sep, "/")
        if lexical in {".", ".."} or lexical.startswith("../"):
            globs.append(pattern)
            continue
        candidate = resolved_root / lexical
        if candidate.is_symlink() or candidate.exists():
            literals.add(lexical)
        else:
            globs.append(pattern)

    def matches(rel: str) -> bool:
        if any(rel == lit or rel.startswith(lit + "/") for lit in literals):
            return True
        return any(fnmatch.fnmatchcase(rel, pattern) for pattern in globs)

    return matches


def _has_cargo_cachedir_tag(path: Path) -> bool:
    tag = path / "CACHEDIR.TAG"
    try:
        if tag.is_symlink() or not tag.is_file():
            return False
        with tag.open("rb") as handle:
            head = handle.read(512)
        return b"Signature: 8a477f597d28d172789f06886806bc55" in head and (
            b"cargo" in head.lower()
        )
    except OSError:
        return False


def is_cargo_target_dir(parent: Path, name: str) -> bool:
    if name != "target":
        return False
    candidate = parent / name
    if not candidate.is_dir() or candidate.is_symlink():
        return False
    return (parent / "Cargo.toml").is_file() or _has_cargo_cachedir_tag(candidate)


@dataclass(frozen=True)
class Selection:
    paths: tuple[str, ...]
    lines: dict[str, tuple[tuple[int, int], ...]] | None
    deletion_anchors: dict[str, tuple[int, ...]] | None = None
    all_paths: tuple[str, ...] | None = None
    requested_lines: dict[str, tuple[tuple[int, int], ...]] | None = None

    def includes_requested(self, path: str, first: int, last: int) -> bool:
        return self.requested_lines is None or any(
            first <= high and last >= low
            for low, high in self.requested_lines.get(path, ())
        )

    def reverts(self, path: str, first: int, last: int) -> bool:
        anchors = (self.deletion_anchors or {}).get(path, ())
        return self.includes(path, first, last) or any(
            first <= line <= last for line in anchors
        )

    def includes(self, path: str, first: int, last: int) -> bool:
        return self.lines is None or any(
            first <= high and last >= low for low, high in self.lines.get(path, ())
        )


def git(root: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    if result.returncode:
        raise ValueError(
            result.stderr.decode(errors="replace").strip() or "Git command failed"
        )
    return result.stdout


def changed(root: Path, revision: str):
    commit = git(
        root, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"
    ).strip()
    fields = git(
        root,
        "diff",
        "--relative",
        "--name-status",
        "--find-renames",
        "-z",
        "--diff-filter=ACMR",
        commit.decode(),
        "--",
        ".",
    ).split(b"\0")
    result, deletions = {}, {}
    remaining = iter(fields)
    for status in remaining:
        if not status:
            break
        # Renames and copies carry the previous path before the current one.
        previous = next(remaining) if status[:1] in b"RC" else None
        name = next(remaining)
        if not name.endswith(b".py"):
            continue
        path = os.fsdecode(name)
        # Diffing a renamed file by its new path alone reports every line as
        # added, so pair it with the previous path to keep the real hunks.
        pathspecs = [path] if previous is None else [os.fsdecode(previous), path]
        diff = git(
            root,
            "--literal-pathspecs",
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "--text",
            "--no-color",
            "--unified=0",
            "--find-renames",
            "--relative",
            commit.decode(),
            "--",
            *pathspecs,
        )
        result[path] = []
        for match in re.finditer(rb"(?m)^@@ .*? \+(\d+)(?:,(\d+))? @@", diff):
            line = int(match[1])
            count = int(match[2] or b"1")
            if count:
                result[path].append((line, line + count - 1))
            else:
                deletions.setdefault(path, []).append(line + 1)
    for name in git(root, "ls-files", "-z", "--others", "--exclude-standard").split(
        b"\0"
    ):
        if name:
            result[os.fsdecode(name)] = [(1, 2**63 - 1)]
    return result, deletions


def _relative_to_root(
    path: Path, root: Path, raw_entry: str, *, kind: str = "source path"
) -> str:
    if path.is_relative_to(root):
        return path.relative_to(root).as_posix()
    if path.is_dir():
        raise ValueError(
            f"{kind} {raw_entry!r} is outside --root ({root}); did you mean --root {shlex.quote(str(path))}?"
        )
    if path.is_file():
        raise ValueError(
            f"{kind} {raw_entry!r} is outside --root ({root}); pass --root <project-dir> to analyze another project"
        )
    raise ValueError(f"{kind} {raw_entry!r} is outside --root ({root}) and does not exist")


def parse_line_selector(selector: str) -> tuple[str, int, int]:
    """Split FILE:LINE[-END] and check the range, without looking at the file."""
    match = re.fullmatch(r"(.+):(\d+)(?:-(\d+))?", selector)
    if not match or not match[1].strip():
        raise ValueError(f"expected FILE:LINE[-END], got {selector!r}")
    name, low, high = match.groups()
    first, last = int(low), int(high or low)
    if not 1 <= first <= last:
        raise ValueError(f"invalid line range: {selector!r}")
    return name, first, last


def select(
    root: Path,
    entries: list[str],
    lines: list[str],
    since: str | None = None,
    exclude: tuple[str, ...] = (),
) -> Selection:
    root = root.resolve()
    requested: dict[str, list[tuple[int, int]]] = {}
    for selector in lines:
        name, first, last = parse_line_selector(selector)
        target = (root / name).resolve()
        rel = _relative_to_root(target, root, name, kind="line selector path")
        if not target.is_file():
            raise ValueError(f"no such source file: {name}")
        if target.suffix != ".py":
            raise ValueError(f"expected a .py file: {name}")
        normalized = (
            target.read_bytes()
            .decode("utf-8", errors="replace")
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )
        line_count = (
            0
            if not normalized
            else len(normalized.split("\n")) - (1 if normalized.endswith("\n") else 0)
        )
        if line_count == 0 or first > line_count or last > line_count:
            raise ValueError(
                f"line range {selector!r} exceeds {name} ({line_count} lines)"
            )
        requested.setdefault(rel, []).append((first, last))
    paths = set()
    default = ["src"] if (root / "src").is_dir() else ["."]
    for entry in entries or list(requested) or default:
        path = (root / entry).resolve()
        _relative_to_root(path, root, entry)
        if path.is_file():
            if path.suffix != ".py":
                raise ValueError(f"expected a .py file: {entry}")
            paths.add(path.relative_to(root).as_posix())
        elif path.is_dir():
            for directory, dirs, files in os.walk(path):
                current_dir = Path(directory)
                dirs[:] = [
                    d
                    for d in dirs
                    if not is_omitted_dir(root, current_dir, d)
                    and d not in TEST_DIRS
                    and not d.startswith(".")
                    and not is_cargo_target_dir(current_dir, d)
                ]
                for file in files:
                    current = Path(directory, file)
                    if (
                        file.endswith(".py")
                        and file != "conftest.py"
                        and not file.startswith("test_")
                        and not file.endswith("_test.py")
                        and not current.is_symlink()
                    ):
                        paths.add(current.relative_to(root).as_posix())
        else:
            raise ValueError(f"source path does not exist: {entry}")
    matches_exclude = compile_exclude_matcher(root, exclude)
    paths = {p for p in paths if not matches_exclude(p)}
    unmatched_lines = sorted(set(requested) - paths)
    if unmatched_lines:
        joined = ", ".join(unmatched_lines)
        raise ValueError(
            f"--lines path(s) did not match any selected source file: {joined}"
        )
    revision, deletions = changed(root, since) if since else (None, {})
    ranges = requested if requested else revision
    if requested:
        deletions = {
            path: [
                line
                for line in anchors
                if any(a <= line <= b for a, b in requested.get(path, ()))
            ]
            for path, anchors in deletions.items()
        }
    if requested and revision is not None:
        ranges = {
            path: [
                (max(a, c), min(b, d))
                for a, b in spans
                for c, d in revision.get(path, [])
                if max(a, c) <= min(b, d)
            ]
            for path, spans in requested.items()
        }
    all_candidates = tuple(sorted(paths))
    if ranges is not None:
        paths &= ranges.keys() | deletions.keys()
    return Selection(
        tuple(sorted(paths)),
        None if ranges is None else {p: tuple(ranges.get(p, ())) for p in paths},
        {p: tuple(deletions[p]) for p in paths if p in deletions},
        all_paths=all_candidates,
        requested_lines={p: tuple(spans) for p, spans in requested.items()}
        if requested
        else None,
    )


def previous_files(
    root: Path, revision: str, sources=None, include_tests=False
) -> dict[str, bytes | None]:
    def needed(name):
        return sources is None or name in sources or (include_tests and test_file(name))

    commit = (
        git(root, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
        .decode()
        .strip()
    )
    prefix = os.fsdecode(git(root, "rev-parse", "--show-prefix")).removesuffix("\n")
    names = git(
        root,
        "diff",
        "--no-renames",
        "--relative",
        "--name-status",
        "-z",
        commit,
        "--",
        ".",
    ).split(b"\0")
    files = {}
    for status, filename in zip(names[::2], names[1::2], strict=False):
        name = os.fsdecode(filename)
        if not needed(name):
            continue
        files[name] = (
            None if status == b"A" else git(root, "show", f"{commit}:{prefix}{name}")
        )
    for name in git(root, "ls-files", "-z", "--others", "--exclude-standard").split(
        b"\0"
    ):
        if name and needed(os.fsdecode(name)):
            files.setdefault(os.fsdecode(name), None)
    return files


def test_file(filename: str) -> bool:
    path = Path(filename)
    return path.suffix == ".py" and (
        any(part in TEST_DIRS for part in path.parts[:-1])
        or path.name.startswith("test_")
        or path.name.endswith("_test.py")
        or path.name == "conftest.py"
    )
