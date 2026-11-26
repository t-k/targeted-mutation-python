"""Isolated working copies, with copy-on-write cloning where available."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .scope import OMIT


class Workspace:
    def __init__(self, root: Path, storage: Path):
        self.root = root
        self.storage = storage
        self.seed = storage / "seed"

    def prepare(self) -> None:
        prefix = Path(sys.prefix).resolve()

        def ignore(directory: str, names: list[str]) -> set[str]:
            parent = Path(directory)
            return {name for name in names if name in OMIT or
                    (parent / name == prefix and prefix != self.root) or
                    (parent / name).is_symlink() and not (parent / name).resolve().is_relative_to(self.root)}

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
            if sys.platform == "darwin":
                command = ["/bin/cp", "-cRP", str(self.seed), str(project)]
            elif sys.platform.startswith("linux") and shutil.which("cp"):
                command = ["cp", "-a", "--reflink=auto", str(self.seed), str(project)]
            else:
                command = []
            if not command or subprocess.run(command, capture_output=True).returncode:
                if project.exists():
                    shutil.rmtree(project)
                shutil.copytree(self.seed, project, symlinks=True)
            yield sandbox, project
