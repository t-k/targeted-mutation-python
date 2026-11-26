"""Isolated working copies, with copy-on-write cloning where available."""

from __future__ import annotations

import fnmatch
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from functools import cache
from pathlib import Path

from .scope import OMIT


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


class Workspace:
    def __init__(self, root: Path, storage: Path, excluded=(), patterns=()):
        self.root = root
        self.storage = storage.resolve()
        self.seed = self.storage / "seed"
        self.excluded = frozenset(excluded)
        self.patterns = patterns

    def prepare(self) -> None:
        prefix = Path(sys.prefix).resolve()

        def ignore(directory: str, names: list[str]) -> set[str]:
            parent = Path(directory)
            return {
                name
                for name in names
                if name in OMIT
                or name.endswith((".pyc", ".pyo"))
                or (parent / name) in self.excluded
                or (parent / name) == self.storage
                or any(
                    fnmatch.fnmatchcase(
                        (parent / name).relative_to(self.root).as_posix(), pattern
                    )
                    for pattern in self.patterns
                )
                or (parent / name == prefix and prefix != self.root)
                or (parent / name).is_symlink()
                and not (parent / name).resolve().is_relative_to(self.root)
            }

        shutil.copytree(self.root, self.seed, symlinks=True, ignore=ignore)
        for directory, dirs, files in os.walk(self.seed):
            for name in (*dirs, *files):
                path = Path(directory, name)
                if path.is_symlink() and os.path.isabs(link := os.readlink(path)):
                    relative = Path(link).resolve().relative_to(self.root)
                    path.unlink()
                    path.symlink_to(os.path.relpath(self.seed / relative, path.parent))

    @contextmanager
    def trial(self):
        with tempfile.TemporaryDirectory(prefix="trial-", dir=self.storage) as temp:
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
