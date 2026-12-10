"""Isolated working copies, with copy-on-write cloning where available."""

from __future__ import annotations

import fnmatch
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from .scope import (
    PACKAGE_BUILD_DIRS,
    compile_exclude_matcher,
    is_cargo_target_dir,
    is_omitted_dir,
    is_package_root,
)


@cache
def _mac_copyfile():
    try:
        import ctypes

        copyfile = ctypes.CDLL("/usr/lib/libSystem.B.dylib").copyfile
    except (AttributeError, ImportError, OSError):
        return None
    copyfile.argtypes = (
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )
    copyfile.restype = ctypes.c_int
    return copyfile


def _mac_clone(source: Path, destination: Path) -> bool:
    copyfile = _mac_copyfile()
    # COPYFILE_RECURSIVE | COPYFILE_CLONE preserves symlinks and tries CoW per file.
    return (
        copyfile is not None
        and copyfile(
            os.fsencode(source), os.fsencode(destination), None, (1 << 15) | (1 << 24)
        )
        == 0
    )


def _copyable(path: Path) -> bool:
    """Return whether copytree can copy this non-symlink entry.

    FIFOs, sockets and devices are not files to copy, and an unreadable file
    or directory would abort the whole snapshot.
    """
    try:
        mode = path.lstat().st_mode
    except OSError:
        return False
    if stat.S_ISDIR(mode):
        return os.access(path, os.R_OK | os.X_OK)
    return stat.S_ISREG(mode) and os.access(path, os.R_OK)


class Workspace:
    def __init__(
        self,
        root: Path,
        storage: Path,
        excluded=(),
        patterns=(),
        include_patterns=(),
    ):
        self.root = root
        self.storage = storage.resolve()
        self.seed = self.storage / "seed"
        self.excluded = frozenset(excluded)
        self.patterns = patterns
        self.include_patterns = tuple(include_patterns)
        self.auto_excluded: list[str] = []

    def _matches_include_directly(self, rel: str, patterns: tuple[str, ...] | None = None) -> bool:
        rel_parts = rel.split("/")
        for pattern in self.include_patterns if patterns is None else patterns:
            normalized = pattern.strip("/")
            if not normalized:
                continue
            if fnmatch.fnmatchcase(rel, normalized):
                return True
            pat_parts = normalized.split("/")
            if len(rel_parts) >= len(pat_parts) and fnmatch.fnmatchcase(
                "/".join(rel_parts[: len(pat_parts)]), normalized
            ):
                return True
        return False

    def _could_match_include_descendant(self, rel: str, patterns: tuple[str, ...] | None = None) -> bool:
        for pattern in self.include_patterns if patterns is None else patterns:
            normalized = pattern.strip("/")
            if not normalized:
                continue
            start = 0
            while (slash := normalized.find("/", start)) != -1:
                prefix = normalized[:slash]
                if prefix not in {"*", "**"} and fnmatch.fnmatchcase(rel, prefix):
                    return True
                start = slash + 1
        return False

    def _effective_include_patterns(self) -> tuple[str, ...]:
        if not self.include_patterns:
            return ()
        patterns = list(self.include_patterns)
        seen = set(patterns)
        root_resolved = self.root.resolve()
        for raw in self.include_patterns:
            normalized = raw.strip("/")
            if not normalized or any(ch in normalized for ch in "*?["):
                continue
            candidate = self.root / normalized
            if not candidate.is_symlink():
                continue
            try:
                target = candidate.resolve(strict=False)
                if not target.is_relative_to(root_resolved):
                    continue
                target_rel = target.relative_to(root_resolved).as_posix()
            except (OSError, ValueError):
                continue
            if target_rel and target_rel != "." and target_rel not in seen:
                seen.add(target_rel)
                patterns.append(target_rel)
        return tuple(patterns)

    def prepare(self) -> None:
        prefix = Path(sys.prefix).resolve()
        self.auto_excluded = []
        partial_include_roots: set[str] = set()
        effective_includes = self._effective_include_patterns()
        matches_exclude = compile_exclude_matcher(self.root, self.patterns)

        def ignore(directory: str, names: list[str]) -> set[str]:
            parent = Path(directory)
            ignored: set[str] = set()
            parent_rel = (
                ""
                if parent == self.root
                else parent.relative_to(self.root).as_posix()
            )
            in_partial_include = bool(parent_rel) and any(
                parent_rel == root or parent_rel.startswith(root + "/")
                for root in partial_include_roots
            )
            for name in names:
                child = parent / name
                if (
                    child in self.excluded
                    or child == self.storage
                    or (child == prefix and prefix != self.root)
                ):
                    ignored.add(name)
                    continue
                rel = child.relative_to(self.root).as_posix()
                if matches_exclude(rel):
                    ignored.add(name)
                    continue
                if child.is_symlink():
                    # Path.resolve() treats loops differently across Python
                    # versions (RuntimeError before 3.13, a partial path after),
                    # so follow the chain with realpath, which reports a loop as
                    # ELOOP everywhere. A loop that passes outside the project
                    # must not be copied: it would lead back into the real tree.
                    try:
                        target = Path(os.path.realpath(child, strict=True))
                    except FileNotFoundError:
                        target = Path(os.path.realpath(child))
                    except OSError:
                        self.auto_excluded.append(rel)
                        ignored.add(name)
                        continue
                    if not target.is_relative_to(self.root):
                        ignored.add(name)
                        continue
                elif not _copyable(child):
                    self.auto_excluded.append(rel)
                    ignored.add(name)
                    continue
                if name == ".hypothesis":
                    if self._matches_include_directly(rel, effective_includes):
                        continue
                    if self._could_match_include_descendant(rel, effective_includes):
                        partial_include_roots.add(rel)
                        continue
                    ignored.add(name)
                    continue
                if name in PACKAGE_BUILD_DIRS and is_package_root(parent, self.root):
                    # Package build output stays out by default, but tests that run a
                    # built CLI or read built data can bring back just what they need.
                    if self._matches_include_directly(rel, effective_includes):
                        continue
                    if self._could_match_include_descendant(rel, effective_includes):
                        partial_include_roots.add(rel)
                        continue
                    ignored.add(name)
                    continue
                if (
                    is_omitted_dir(self.root, parent, name)
                    or rel == ".claude/worktrees"
                    or name.endswith((".pyc", ".pyo"))
                ):
                    ignored.add(name)
                    continue
                if in_partial_include:
                    is_dir = child.is_dir() and not child.is_symlink()
                    if self._matches_include_directly(rel, effective_includes) or (
                        is_dir
                        and self._could_match_include_descendant(rel, effective_includes)
                    ):
                        continue
                    ignored.add(name)
                    continue
                if is_cargo_target_dir(parent, name):
                    if self._matches_include_directly(rel, effective_includes):
                        continue
                    if self._could_match_include_descendant(rel, effective_includes):
                        partial_include_roots.add(rel)
                        continue
                    self.auto_excluded.append(rel)
                    ignored.add(name)
            return ignored

        shutil.copytree(self.root, self.seed, symlinks=True, ignore=ignore)
        self.auto_excluded.sort()
        for directory, dirs, files in os.walk(self.seed):
            for name in (*dirs, *files):
                path = Path(directory, name)
                if path.is_symlink() and os.path.isabs(link := os.readlink(path)):
                    relative = Path(link).resolve().relative_to(self.root)
                    path.unlink()
                    path.symlink_to(os.path.relpath(self.seed / relative, path.parent))

    def snapshot_omission(self, rel: str) -> tuple[str, bool] | None:
        """Return why a project-relative path is left out of the snapshot.

        The result is the excluded ancestor (or the path itself) and whether
        ``--copy-include`` can bring it back. ``None`` means no snapshot rule
        excludes the path.
        """
        matches_exclude = compile_exclude_matcher(self.root, self.patterns)
        parts = [part for part in rel.split("/") if part and part != "."]
        parent = self.root
        overridable: str | None = None
        for index, name in enumerate(parts):
            current = "/".join(parts[: index + 1])
            child = parent / name
            # Fixed omits still apply below an included build/ or target/, so
            # keep walking: only report a restorable path when no fixed rule
            # removes it again.
            if matches_exclude(current) or child in self.excluded:
                return current, False
            if name == ".hypothesis" or (
                name in PACKAGE_BUILD_DIRS and is_package_root(parent, self.root)
            ) or is_cargo_target_dir(parent, name):
                overridable = overridable or current
                parent = child
                continue
            if is_omitted_dir(self.root, parent, name):
                return current, False
            if current == ".claude/worktrees" or name.endswith((".pyc", ".pyo")):
                return current, False
            parent = child
        return None if overridable is None else (overridable, True)

    @contextmanager
    def trial(self):
        # A grandchild that is still writing can keep the sandbox from being
        # removed. That must not discard the trial's result: the leftover lives
        # under the campaign's own storage directory.
        with tempfile.TemporaryDirectory(
            prefix="trial-", dir=self.storage, ignore_cleanup_errors=True
        ) as temp:
            sandbox = Path(temp)
            project = sandbox / "project"
            self._copy_to(project)
            yield sandbox, project

    def _copy_to(self, project: Path) -> None:
        if sys.platform == "darwin":
            if _mac_clone(self.seed, project):
                return
            if project.exists():
                shutil.rmtree(project)
            command = ["/bin/cp", "-cRP", str(self.seed), str(project)]
        elif sys.platform.startswith("linux") and shutil.which("cp"):
            command = ["cp", "-a", "--reflink=auto", str(self.seed), str(project)]
        else:
            command = []
        if not command or subprocess.run(command, capture_output=True).returncode:
            if project.exists():
                shutil.rmtree(project)
            shutil.copytree(self.seed, project, symlinks=True)
