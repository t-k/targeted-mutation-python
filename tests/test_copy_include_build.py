"""``--copy-include`` for package ``build/`` and ``dist/``, and baseline diagnostics for snapshot-missing paths.

A project whose tests read native artifacts from ``build/`` (a CLI, a compiled extension, a
vocabulary file) fails its baseline in the snapshot because ``build/`` is omitted by default.
``--copy-include build/<path>`` brings back just what the tests need, and when the baseline
fails on a path that exists in the original tree but not in the snapshot, the error says so.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from targeted_mutation_python.campaign import BaselineError
from targeted_mutation_python.runner import Trial
from targeted_mutation_python.workspace import Workspace

PICT_DIR = Path(__file__).resolve().parents[1] / "verification" / "pict"


def _load_pict(name: str):
    with (PICT_DIR / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.mark.parametrize("row", _load_pict("snapshot-build.tsv"))
def test_snapshot_build_dir_pict_matrix(tmp_path, row):
    name = row["DirName"]
    location = row["Location"]
    include = row["CopyInclude"]
    exclude = row["CopyExclude"]

    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "m.py").write_text("x = 1\n", encoding="utf-8")
    if location == "root":
        parent = root
    else:
        parent = root / "sub"
        parent.mkdir()
        if location == "nested_package":
            (parent / "pyproject.toml").write_text("[project]\nname='s'\n", encoding="utf-8")
    rel = (parent / name).relative_to(root).as_posix()
    (parent / name / "lib").mkdir(parents=True)
    (parent / name / "tool").write_bytes(b"tool")
    (parent / name / "lib" / "ext.so").write_bytes(b"so")
    (parent / name / "huge.bin").write_bytes(b"huge")

    include_patterns = {
        "none": (),
        "exact_dir": (rel,),
        "subpath_file": (f"{rel}/tool",),
        "glob": (f"{rel}/lib/*.so",),
    }[include]
    exclude_patterns = (rel,) if exclude == "dir" else ()

    storage = tmp_path / "storage"
    storage.mkdir()
    ws = Workspace(root, storage, patterns=exclude_patterns, include_patterns=include_patterns)
    ws.prepare()
    seed_dir = ws.seed / rel
    copied = {
        p.relative_to(seed_dir).as_posix() for p in seed_dir.rglob("*") if p.is_file()
    } if seed_dir.exists() else set()

    if exclude == "dir":
        assert not seed_dir.exists()
    elif location == "nested_plain":
        assert copied == {"tool", "lib/ext.so", "huge.bin"}
    elif include == "none":
        assert not seed_dir.exists()
    elif include == "exact_dir":
        assert copied == {"tool", "lib/ext.so", "huge.bin"}
    elif include == "subpath_file":
        assert copied == {"tool"}
    else:
        assert copied == {"lib/ext.so"}
    # build/ and dist/ are not Cargo output: they never appear in the Cargo advisory.
    assert ws.auto_excluded == []


def test_snapshot_omission_classifies_overridable_and_fixed_exclusions(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n", encoding="utf-8")
    for rel in ("build/tool", ".git/HEAD", "secrets/key", "dist/x/y.whl", "data/a.txt"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x", encoding="utf-8")
    ws = Workspace(root, tmp_path / "st", patterns=("secrets",))
    assert ws.snapshot_omission("build/tool") == ("build", True)
    assert ws.snapshot_omission("dist/x/y.whl") == ("dist", True)
    assert ws.snapshot_omission(".git/HEAD") == (".git", False)
    assert ws.snapshot_omission("secrets/key") == ("secrets", False)
    assert ws.snapshot_omission("data/a.txt") is None
    # Fixed omits below an overridable directory cannot be restored.
    assert ws.snapshot_omission("build/__pycache__/m.pyc") == ("build/__pycache__", False)
    assert ws.snapshot_omission("build/lib/m.pyc") == ("build/lib/m.pyc", False)
    assert ws.snapshot_omission("build/node_modules/x") == ("build/node_modules", False)
    # A nested build/ under an included build/ is an ordinary directory.
    assert ws.snapshot_omission("build/dist/x") == ("build", True)
    (root / "build" / "sub").mkdir(parents=True, exist_ok=True)
    (root / "build" / "sub" / "pyproject.toml").write_text("", encoding="utf-8")
    assert ws.snapshot_omission("build/sub/dist/w.whl") == ("build", True)


def test_restorable_hint_escapes_glob_characters_and_round_trips(tmp_path):
    import shlex

    from targeted_mutation_python.campaign import _snapshot_missing_hint

    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n", encoding="utf-8")
    (root / "build").mkdir()
    (root / "build" / "data[1]").write_text("x", encoding="utf-8")
    (root / "build" / "data1").write_text("y", encoding="utf-8")
    hint = _snapshot_missing_hint(
        {"path": "build/data[1]", "excluded_by": "build", "copy_include": True}
    )
    pattern = shlex.split(hint.split("--copy-include ", 1)[1])[0]
    (tmp_path / "st").mkdir()
    ws = Workspace(root, tmp_path / "st", include_patterns=(pattern,))
    ws.prepare()
    assert (ws.seed / "build" / "data[1]").is_file()
    assert not (ws.seed / "build" / "data1").exists()


ORACLE_TEST = """\
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_cli_and_vocab():
    out = subprocess.run([str(ROOT / "build" / "tool")], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "ok"
    assert (ROOT / "build" / "vocab" / "a.ptok").read_text() == "v"
    from pkg import qualifies
    assert qualifies(5000)
"""


def _native_project(root: Path) -> Path:
    (root / "pyproject.toml").write_text("[project]\nname='pkg'\n", encoding="utf-8")
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text(
        "def qualifies(price):\n    return price >= 5000\n", encoding="utf-8"
    )
    (root / "tests").mkdir()
    (root / "tests" / "test_oracle.py").write_text(ORACLE_TEST, encoding="utf-8")
    (root / "build" / "vocab").mkdir(parents=True)
    tool = root / "build" / "tool"
    tool.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    tool.chmod(0o755)
    (root / "build" / "vocab" / "a.ptok").write_text("v", encoding="utf-8")
    (root / "build" / "huge.o").write_bytes(b"o")
    return root


def _analyze(root: Path, *args: str, fmt: str = "json") -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "targeted_mutation_python",
            "analyze",
            "--root",
            str(root),
            "--format",
            fmt,
            "--no-config",
            "-q",
            "pkg",
            "--test",
            "tests/test_oracle.py",
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def test_copy_include_build_paths_lets_the_baseline_pass(tmp_path):
    root = _native_project(tmp_path)
    completed = _analyze(root, "--copy-include", "build/tool", "--copy-include", "build/vocab")
    payload = json.loads(completed.stdout)
    assert "error" not in payload, completed.stdout
    assert payload["counts"]["tests"] == 1


def test_baseline_missing_build_path_hints_copy_include_and_shows_exception_first(tmp_path):
    root = _native_project(tmp_path)
    completed = _analyze(root, fmt="text")
    assert completed.returncode == 1
    lines = completed.stderr.splitlines()
    exception_index = next(i for i, line in enumerate(lines) if "FileNotFoundError" in line)
    source_index = next(i for i, line in enumerate(lines) if "def test_cli_and_vocab" in line)
    assert exception_index < source_index
    hint = [line for line in lines if " hint: " in line]
    assert len(hint) == 1
    assert "build/tool" in hint[0]
    assert "--copy-include build/tool" in hint[0]

    payload = json.loads(_analyze(root).stdout)
    error = payload["error"]
    assert any("FileNotFoundError" in line for line in error["first_failure"]["exception"])
    assert error["snapshot_missing"] == [
        {"path": "build/tool", "excluded_by": "build", "copy_include": True}
    ]
    assert "--copy-include build/tool" in error["hint"]


def _trial(message: str) -> Trial:
    return Trial(
        code=1,
        collected=("t.py::test_x",),
        started=("t.py::test_x",),
        outcomes=(("t.py::test_x", "failed"),),
        first_failure={"nodeid": "t.py::test_x", "when": "call", "message": message,
                       "exception": [], "truncated": False},
    )


def _snapshot_project(tmp_path: Path) -> tuple[Path, Workspace]:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("x", encoding="utf-8")
    (root / "secrets").mkdir()
    (root / "secrets" / "key").write_text("x", encoding="utf-8")
    ws = Workspace(root, tmp_path / "st", patterns=("secrets",))
    (tmp_path / "st").mkdir()
    ws.prepare()
    return root, ws


@pytest.mark.parametrize(
    ("missing", "expected"),
    [
        (".git/HEAD", {"path": ".git/HEAD", "excluded_by": ".git", "copy_include": False}),
        ("secrets/key", {"path": "secrets/key", "excluded_by": "secrets", "copy_include": False}),
        ("nowhere/file", None),
    ],
)
def test_snapshot_missing_hint_branches(tmp_path, missing, expected):
    from targeted_mutation_python.campaign import snapshot_missing_paths

    root, ws = _snapshot_project(tmp_path)
    trial_path = f"{tmp_path}/st/trial-abc123/project/{missing}"
    message = f"E   FileNotFoundError: [Errno 2] No such file or directory: '{trial_path}'"
    found = snapshot_missing_paths(_trial(message), ws)
    error = BaselineError("ordinary", "ordinary pytest baseline did not pass", _trial(message),
                          snapshot_missing=found)
    if expected is None:
        assert found == ()
        assert error.hint is None
    else:
        assert found == (expected,)
        assert "pass --copy-include" not in error.hint
        assert "cannot restore" in error.hint
        assert missing in error.hint
        assert error.to_dict()["error"]["snapshot_missing"] == [expected]


def test_exception_lines_survive_a_truncated_longrepr(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "test_long.py").write_text(
        "def helper():\n"
        + "".join(f"    x{i} = {i}  # padding line to make the traceback long\n" for i in range(200))
        + "    raise FileNotFoundError(2, 'No such file or directory', '/nope/build/tool')\n"
        "\n"
        "def test_long():\n"
        "    helper()\n",
        encoding="utf-8",
    )
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("def f(x):\n    return x > 1\n", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-m", "targeted_mutation_python", "analyze", "--root", str(root),
         "--format", "json", "--no-config", "-q", "pkg", "--test", "test_long.py",
         "--", "--tb=long"],
        capture_output=True, text=True, timeout=300, check=False,
    )
    payload = json.loads(completed.stdout)
    first = payload["error"]["first_failure"]
    assert first["truncated"] is True
    assert any("FileNotFoundError" in line for line in first["exception"])
    assert "FileNotFoundError" not in first["message"]


def test_exception_lines_takes_the_last_block_capped_and_clipped():
    from targeted_mutation_python.worker import _exception_lines

    assert _exception_lines("") == []
    assert _exception_lines("def f():\n    pass") == []
    text = "E   first\nsrc\nE   second\nE   third\ntrailer"
    assert _exception_lines(text) == ["E   second", "E   third"]
    # A block at the very start keeps its first line.
    assert _exception_lines("E   a\nE   b") == ["E   a", "E   b"]
    long = "\n".join(f"E   line{i}" for i in range(25))
    capped = _exception_lines(long)
    assert len(capped) == 20
    assert capped[0] == "E   line0"
    assert capped[18] == "E   line18"
    assert capped[19] == "E   ..."
    exact = "\n".join(f"E   line{i}" for i in range(20))
    assert _exception_lines(exact) == exact.splitlines()
    wide = "E   " + "x" * 600
    assert _exception_lines(wide) == [wide[:500]]
    # "E" must be followed by a space: other lines starting with E are source.
    assert _exception_lines("Error: x\nEOF") == []


def _baseline_error(exception, message="src line"):
    trial = _trial(message)
    trial.first_failure["exception"] = exception
    return BaselineError("ordinary", "ordinary pytest baseline did not pass", trial)


def test_baseline_error_lists_exception_before_traceback():
    error = _baseline_error(["E   FileNotFoundError: x"], "def test_x():\n    boom()")
    lines = error.format_lines()
    index = lines.index("  E   FileNotFoundError: x")
    assert lines[index - 1] == "first failure: t.py::test_x (call)"
    assert lines[index + 1] == "  traceback:"
    assert lines[index + 2] == "  def test_x():"
    first = error.to_dict()["error"]["first_failure"]
    assert first["exception"] == ["E   FileNotFoundError: x"]
    assert first["message"] == "def test_x():\n    boom()"

    plain = _baseline_error([], "def test_x():")
    assert "  traceback:" not in plain.format_lines()
    assert plain.to_dict()["error"]["first_failure"]["exception"] == []
    legacy = _trial("m")
    del legacy.first_failure["exception"]
    legacy_error = BaselineError("ordinary", "s", legacy)
    assert legacy_error.to_dict()["error"]["first_failure"]["exception"] == []
    assert "  traceback:" not in legacy_error.format_lines()


def _build_workspace(tmp_path: Path, **kwargs) -> tuple[Path, Workspace]:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n", encoding="utf-8")
    (root / "build").mkdir()
    (root / "build" / "tool").write_text("t", encoding="utf-8")
    for index in range(7):
        (root / "build" / f"f{index}").write_text("x", encoding="utf-8")
    (root / "secrets").write_text("s", encoding="utf-8")
    (tmp_path / "st").mkdir()
    ws = Workspace(root, tmp_path / "st", **kwargs)
    ws.prepare()
    return root, ws


def _missing(ws: Workspace, *texts: str, exception=()) -> tuple[dict, ...]:
    from targeted_mutation_python.campaign import snapshot_missing_paths

    trial = _trial("\n".join(texts))
    trial.first_failure["exception"] = list(exception)
    return snapshot_missing_paths(trial, ws)


def test_snapshot_missing_paths_edge_cases(tmp_path):
    root, ws = _build_workspace(tmp_path, patterns=("secrets",))
    base = f"{tmp_path}/st/trial-q1/project"
    build_tool = {"path": "build/tool", "excluded_by": "build", "copy_include": True}
    # Repeated mentions are reported once; trailing slashes and sentence dots are dropped.
    assert _missing(ws, f"'{base}/build/tool'", f"{base}/build/tool/", f"{base}/build/tool.") == (
        build_tool,
    )
    # Paths only in the exception block are found too.
    assert _missing(ws, "nothing here", exception=[f"E   FileNotFoundError: '{base}/build/tool'"]) == (
        build_tool,
    )
    # Excluded but absent from the original tree: no hint.
    assert _missing(ws, f"'{base}/build/missing'") == ()
    # Parent traversal is never followed.
    assert _missing(ws, f"'{base}/build/../build/tool'") == ()
    # At most five paths are reported.
    many = _missing(ws, *(f"'{base}/build/f{i}'" for i in range(7)))
    assert [item["path"] for item in many] == [f"build/f{i}" for i in range(5)]
    # A file excluded by itself is named as "it".
    (secret,) = _missing(ws, f"'{base}/secrets'")
    assert secret == {"path": "secrets", "excluded_by": "secrets", "copy_include": False}
    error = BaselineError("ordinary", "s", _trial("m"), snapshot_missing=(secret,))
    assert "(it is excluded and --copy-include cannot restore it)" in error.hint
    build_error = BaselineError("ordinary", "s", _trial("m"), snapshot_missing=(build_tool,))
    assert build_error.hint == (
        "build/tool exists in the project but not in the snapshot (build/ is excluded "
        "by default); pass --copy-include build/tool"
    )


def test_snapshot_missing_paths_ignores_paths_present_in_the_snapshot(tmp_path):
    _, ws = _build_workspace(tmp_path, include_patterns=("build/tool",))
    base = f"{tmp_path}/st/trial-q1/project"
    assert _missing(ws, f"'{base}/build/tool'") == ()
    assert _missing(ws, f"'{base}/build/f1'") == (
        {"path": "build/f1", "excluded_by": "build", "copy_include": True},
    )


def test_snapshot_omission_covers_every_rule(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n", encoding="utf-8")
    (root / "rust" / "target").mkdir(parents=True)
    (root / "rust" / "Cargo.toml").write_text("", encoding="utf-8")
    (root / "plain" / "build").mkdir(parents=True)
    out = root / "out.json"
    ws = Workspace(root, tmp_path / "st", excluded=(out,))
    assert ws.snapshot_omission("./build//tool") == ("build", True)
    assert ws.snapshot_omission(".hypothesis/examples/x") == (".hypothesis", True)
    assert ws.snapshot_omission("rust/target/debug/x.so") == ("rust/target", True)
    assert ws.snapshot_omission("plain/build/x") is None
    assert ws.snapshot_omission("plain/dist/x") is None
    assert ws.snapshot_omission("out.json") == ("out.json", False)
    assert ws.snapshot_omission(".claude/worktrees/a/b") == (".claude/worktrees", False)
    assert ws.snapshot_omission(".claude/settings.json") is None
    assert ws.snapshot_omission("pkg/m.pyo") == ("pkg/m.pyo", False)
    assert ws.snapshot_omission("docs.local/x") == ("docs.local", False)
    assert ws.snapshot_omission("pkg/docs.local/x") is None


def test_snapshot_missing_paths_reads_detail_and_tolerates_sparse_failures(tmp_path):
    from targeted_mutation_python.campaign import snapshot_missing_paths

    _, ws = _build_workspace(tmp_path)
    base = f"{tmp_path}/st/trial-q1/project"
    build_tool = ({"path": "build/tool", "excluded_by": "build", "copy_include": True},)
    no_failure = _trial("m")
    no_failure.first_failure = None
    no_failure.detail = f"FileNotFoundError: '{base}/build/tool'"
    assert snapshot_missing_paths(no_failure, ws) == build_tool
    legacy = _trial(f"'{base}/build/tool'")
    del legacy.first_failure["exception"]
    assert snapshot_missing_paths(legacy, ws) == build_tool
    # A sentence dot after an unquoted path is not part of it.
    assert _missing(ws, f"No such file: {base}/build/tool.") == build_tool
    # The project root itself is never reported.
    assert _missing(ws, f"'{base}/'", f"'{base}/.'") == ()


def test_snapshot_missing_paths_keeps_existing_dotted_names(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n", encoding="utf-8")
    (root / "build").mkdir()
    (root / "build" / "v1.").write_text("x", encoding="utf-8")
    (root / "build" / "v1").write_text("y", encoding="utf-8")
    (tmp_path / "st").mkdir()
    ws = Workspace(root, tmp_path / "st")
    ws.prepare()
    base = f"{tmp_path}/st/trial-q1/project"
    assert [item["path"] for item in _missing(ws, f"'{base}/build/v1.'")] == ["build/v1."]


def test_snapshot_missing_paths_skips_paths_no_rule_excludes(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='p'\n", encoding="utf-8")
    (root / "link").symlink_to(outside)
    (tmp_path / "st").mkdir()
    ws = Workspace(root, tmp_path / "st")
    ws.prepare()
    assert not os.path.lexists(ws.seed / "link")
    base = f"{tmp_path}/st/trial-q1/project"
    assert _missing(ws, f"'{base}/link'") == ()


def test_baseline_error_json_omits_snapshot_missing_when_empty():
    error = BaselineError("ordinary", "s", _trial("m"))
    assert "snapshot_missing" not in error.to_dict()["error"]
    assert error.hint is None


def test_exception_lines_caps_a_block_of_twenty_one():
    from targeted_mutation_python.worker import _exception_lines

    block = "\n".join(f"E   line{i}" for i in range(21))
    capped = _exception_lines(block)
    assert len(capped) == 20
    assert capped[-1] == "E   ..."


def test_witness_failure_summary_prefers_exception_lines():
    from targeted_mutation_python.witness import _first_failure_summary

    trial = _trial("def test_x():\n    boom()")
    trial.first_failure["exception"] = ["E   ValueError: first", "E       detail", "E   " + "z" * 200]
    assert _first_failure_summary(trial) == "z" * 160
    trial.first_failure["exception"] = ["E   ValueError: bad", "not an E line"]
    assert _first_failure_summary(trial) == "ValueError: bad"
    trial.first_failure["exception"] = []
    trial.first_failure["message"] = "src\nE   KeyError: k\nmore"
    assert _first_failure_summary(trial) == "KeyError: k"
    del trial.first_failure["exception"]
    assert _first_failure_summary(trial) == "KeyError: k"
