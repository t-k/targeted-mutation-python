"""Regression tests for the 2026-12-23 OSS dogfooding findings (batch A)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import venv
from pathlib import Path

import pytest

from targeted_mutation_python import campaign, worker
from targeted_mutation_python.campaign import (
    Campaign,
    Options,
    error_reason,
    trial_status,
)
from targeted_mutation_python.runner import Runner, Trial
from targeted_mutation_python.scope import select

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
SITE_PACKAGES = Path(pytest.__file__).resolve().parent.parent

MODES = {
    "default": {},
    "deterministic": {"deterministic": True},
    "audit": {"deterministic": True, "audit": True},
}
modes = pytest.mark.parametrize("mode", MODES)


def _project(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "proj"
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _run(root: Path, mode: str = "default", target: str = "app.py", **options):
    opts = Options(jobs=4, **MODES[mode], **options)
    return Campaign(root, select(root, [target], []), opts).run()


def _statuses(report, rule: str | None = None) -> dict[tuple[int, str, str], str]:
    return {
        (r.edit.line, r.edit.expression, r.edit.replacement): r.status
        for r in report.results
        if rule is None or r.edit.rule == rule
    }


# ---------------------------------------------------------------------------
# P0-1: multi-line constants folded at import time
# ---------------------------------------------------------------------------


@modes
def test_multiline_module_constants_agree_across_modes(tmp_path: Path, mode: str):
    root = _project(
        tmp_path,
        {
            "app.py": (
                "__all__ = [\n"
                '    "allowed",\n'
                '    "never_called",\n'
                "]\n"
                "ALLOWED = (\n"
                '    "alpha",\n'
                '    "beta",\n'
                '    "gamma",\n'
                ")\n"
                "class Config:\n"
                "    NAMES = (\n"
                '        "first",\n'
                '        "second",\n'
                "    )\n"
                "def allowed(name):\n"
                "    return name in ALLOWED\n"
                "def never_called(name):\n"
                "    return name in (\n"
                '        "delta",\n'
                '        "epsilon",\n'
                "    )\n"
                "def last_statement():\n"
                "    return (\n"
                '        "one",\n'
                '        "two",\n'
                "    )\n"
            ),
            "test_app.py": (
                "import app\n"
                "def test_allowed():\n"
                '    assert app.allowed("alpha")\n'
                '    assert app.allowed("beta")\n'
                "def test_exports():\n"
                '    assert app.__all__[0] == "allowed"\n'
                "def test_config():\n"
                '    assert app.Config.NAMES[1] == "second"\n'
                "def test_last_statement():\n"
                '    assert app.last_statement()[0] == "one"\n'
            ),
        },
    )
    report = _run(root, mode, profile="full")
    by_line: dict[int, set[str]] = {}
    for result in report.results:
        if result.edit.rule == "string-literal":
            by_line.setdefault(result.edit.line, set()).add(result.status)
    assert by_line == {
        2: {"killed"},
        3: {"source-survivor"},
        6: {"killed"},
        7: {"killed"},
        8: {"source-survivor"},
        12: {"source-survivor"},
        13: {"killed"},
        19: {"unreached"},
        20: {"unreached"},
        24: {"killed"},
        25: {"source-survivor"},
    }
    assert report.exit_code == 2


def test_uncalled_function_is_still_pruned_without_a_trial(tmp_path: Path):
    root = _project(
        tmp_path,
        {
            "app.py": (
                "def used():\n"
                "    return 1\n"
                "def unused(\n"
                "    name,\n"
                "):\n"
                "    return name + (\n"
                '        "suffix"\n'
                "    )\n"
            ),
            "test_app.py": (
                "import app\n"
                "def test_used():\n"
                "    assert app.used() == 1\n"
            ),
        },
    )
    report = _run(root, "deterministic", profile="full")
    unused = [r for r in report.results if 3 <= r.edit.line <= 8]
    assert unused
    assert {(r.status, r.evidence) for r in unused} == {("unreached", "observed")}


# ---------------------------------------------------------------------------
# P0-2: child processes must import the snapshot, not an editable install
# ---------------------------------------------------------------------------


@pytest.fixture
def editable_project(tmp_path: Path):
    """A src-layout project installed through a ``.pth`` file in its own venv."""
    root = _project(
        tmp_path,
        {
            "src/shop.py": "def qualifies(total):\n    return total >= 50\n",
            "tests/test_shop.py": (
                "import subprocess\n"
                "import sys\n"
                "from shop import qualifies\n"
                "def child(value):\n"
                "    code = f'from shop import qualifies; print(qualifies({value}))'\n"
                "    return subprocess.run(\n"
                "        [sys.executable, '-c', code],\n"
                "        cwd='/', check=True, capture_output=True, text=True,\n"
                "    ).stdout.strip()\n"
                "def test_child():\n"
                "    qualifies(50)\n"
                "    assert child(50) == 'True'\n"
                "    assert child(49) == 'False'\n"
            ),
        },
    )
    env_dir = tmp_path / "venv"
    venv.create(env_dir, with_pip=False, symlinks=True)
    site = next((env_dir / "lib").glob("python*/site-packages"))
    (site / "tools.pth").write_text(f"{SITE_PACKAGES}\n{SRC_DIR}\n", encoding="utf-8")
    (site / "_editable_shop.pth").write_text(f"{root / 'src'}\n", encoding="utf-8")
    return root, env_dir / "bin" / "python"


@pytest.mark.parametrize("trace", [False, True], ids=["plain", "trace"])
def test_child_process_imports_snapshot_despite_editable_install(
    editable_project, trace: bool
):
    root, python = editable_project
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    # The precondition: an ordinary child resolves to the original tree.
    origin = subprocess.run(
        [python, "-c", "import shop; print(shop.__file__)"],
        cwd="/", env=env, check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert Path(origin).resolve() == (root / "src/shop.py").resolve()

    command = [
        python, "-m", "targeted_mutation_python", "analyze",
        "--root", str(root), "src/shop.py", "--format", "json",
    ]
    if trace:
        command.append("--trace-subprocesses")
    proc = subprocess.run(command, cwd="/", env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = json.loads(proc.stdout)["results"]
    assert results
    assert {r["status"] for r in results} == {"killed"}


@pytest.mark.parametrize("trace", [False, True], ids=["plain", "trace"])
def test_child_process_prefers_external_pythonpath_over_snapshot(
    editable_project, tmp_path: Path, trace: bool
):
    """Search order in a child: user PYTHONPATH, snapshot, editable ``.pth``."""
    root, python = editable_project
    (root / "src/settings.py").write_text("NAME = 'project'\n", encoding="utf-8")
    override = tmp_path / "override"
    override.mkdir()
    (override / "settings.py").write_text("NAME = 'override'\n", encoding="utf-8")
    test_file = root / "tests/test_shop.py"
    test_file.write_text(
        test_file.read_text(encoding="utf-8")
        + "def test_override():\n"
        "    code = 'import settings; print(settings.NAME)'\n"
        "    out = subprocess.run(\n"
        "        [sys.executable, '-c', code],\n"
        "        cwd='/', check=True, capture_output=True, text=True,\n"
        "    ).stdout.strip()\n"
        "    assert out == 'override'\n",
        encoding="utf-8",
    )
    command = [
        python, "-m", "targeted_mutation_python", "analyze",
        "--root", str(root), "src/shop.py", "--format", "json",
    ]
    if trace:
        command.append("--trace-subprocesses")
    env = {**os.environ, "PYTHONPATH": str(override)}
    proc = subprocess.run(command, cwd="/", env=env, capture_output=True, text=True)
    # The baseline passes only with the override; mutants die only in the snapshot.
    assert proc.returncode == 0, proc.stdout + proc.stderr
    results = json.loads(proc.stdout)["results"]
    assert results
    assert {r["status"] for r in results} == {"killed"}


def test_export_import_paths_order_and_remapping(tmp_path: Path, monkeypatch):
    original = (tmp_path / "original").resolve()
    snapshot = (tmp_path / "snapshot").resolve()
    for base in (original, snapshot):
        (base / "src").mkdir(parents=True)
        (base / "lib").mkdir()
    hook, other = str(tmp_path / "hook"), str(tmp_path / "other")
    monkeypatch.chdir(snapshot)
    monkeypatch.setattr(
        sys, "path", [str(snapshot), str(snapshot / "src"), "", str(snapshot / "lib")]
    )
    project = [str(snapshot), str(snapshot / "src"), str(snapshot / "lib")]

    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([hook, str(original / "src"), other])
    )
    worker.export_import_paths(snapshot, original, keep_first=True)
    assert os.environ["PYTHONPATH"].split(os.pathsep) == [
        hook, str(snapshot / "src"), other, str(snapshot), str(snapshot / "lib"),
    ]

    # Overrides listed before (or without) a project entry stay in front of it.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([other, "", str(original / "lib")]))
    worker.export_import_paths(snapshot, original, keep_first=False)
    assert os.environ["PYTHONPATH"].split(os.pathsep) == [
        other, "", str(snapshot / "lib"), str(snapshot), str(snapshot / "src"),
    ]

    monkeypatch.delenv("PYTHONPATH")
    worker.export_import_paths(snapshot, original, keep_first=False)
    assert os.environ["PYTHONPATH"].split(os.pathsep) == project


# ---------------------------------------------------------------------------
# P1-1: NOPs of multi-line definitions are not evidence that a body ran
# ---------------------------------------------------------------------------


@modes
@pytest.mark.parametrize("future", [False, True], ids=["plain", "future"])
def test_uncalled_multiline_signature_is_unreached(
    tmp_path: Path, mode: str, future: bool
):
    header = "from __future__ import annotations\n" if future else ""
    root = _project(
        tmp_path,
        {
            "app.py": header
            + (
                "def used(x):\n"
                "    return x\n"
                "def module_level(\n"
                "    value: int,\n"
                "    limit: int = 3,\n"
                ") -> bool:\n"
                "    return value > limit\n"
                "class Box:\n"
                "    def method(\n"
                "        self,\n"
                "        value: int = 1,\n"
                "    ) -> bool:\n"
                "        return value > 3\n"
            ),
            "test_app.py": (
                "import app\ndef test_used():\n    assert app.used(1) == 1\n"
            ),
        },
    )
    report = _run(root, mode)
    compared = {
        r.edit.line: r.status for r in report.results if ">" in r.edit.expression
    }
    shift = int(future)
    assert compared == {7 + shift: "unreached", 13 + shift: "unreached"}
    assert report.exit_code == 0


@modes
def test_folded_conditions_inside_try_stay_activated(tmp_path: Path, mode: str):
    root = _project(
        tmp_path,
        {
            "app.py": (
                "def pick(flag):\n"
                "    try:\n"
                "        if flag:\n"
                "            return 'yes'\n"
                "        return 'no'\n"
                "    finally:\n"
                "        pass\n"
            ),
            "test_app.py": (
                "import app\n"
                "def test_pick():\n"
                "    assert app.pick(True) == 'yes'\n"
                "    assert app.pick(False) == 'no'\n"
            ),
        },
    )
    statuses = _statuses(_run(root, mode, profile="full"), "condition-constant")
    assert statuses == {
        (3, "flag", "(True)"): "killed",
        (3, "flag", "(False)"): "killed",
    }


# ---------------------------------------------------------------------------
# P1-2: collection failures caused by an executed mutation
# ---------------------------------------------------------------------------


@modes
def test_collection_failure_after_activation_is_killed(tmp_path: Path, mode: str):
    root = _project(
        tmp_path,
        {
            "app.py": (
                "def deco(*args):\n"
                "    if len(args) == 1:\n"
                "        return args[0]\n"
                "    raise TypeError('usage')\n"
            ),
            "test_app.py": (
                "from app import deco\n"
                "@deco\n"
                "def helper():\n"
                "    return 1\n"
                "def test_helper():\n"
                "    assert helper() == 1\n"
            ),
        },
    )
    report = _run(root, mode)
    # No test uses the decorator incorrectly, so its `raise` is never reached.
    statuses = _statuses(report)
    raised = statuses.pop((4, "raise TypeError('usage')", "pass"))
    assert raised == "unreached"
    assert statuses
    assert set(statuses.values()) == {"killed"}
    comparisons = ("comparison-operator", "comparison-threshold")
    report = _run(root, mode, rules=comparisons)
    assert {r.status for r in report.results} == {"killed"}
    assert report.exit_code == 0


def test_collection_failure_without_activation_stays_error(tmp_path: Path):
    # Only the changed source text breaks collection; the function never runs.
    root = _project(
        tmp_path,
        {
            "app.py": "def limit(x):\n    return x > 3\n",
            "test_app.py": (
                "from pathlib import Path\n"
                "import app\n"
                "if 'x > 3' not in Path(app.__file__).read_text():\n"
                "    raise RuntimeError('unexpected source')\n"
                "def test_ok():\n"
                "    assert app.limit\n"
            ),
        },
    )
    report = _run(root)
    assert report.results
    assert {r.status for r in report.results} == {"error"}
    assert report.exit_code == 3


def _record_trial_args(monkeypatch) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []
    execute = Runner.execute

    def recorded(self, *args, **kwargs):
        if kwargs.get("edit") is not None:
            calls.append(tuple(kwargs.get("args") or ()))
        return execute(self, *args, **kwargs)

    monkeypatch.setattr(Runner, "execute", recorded)
    return calls


# A selected node ID in a module that fails to import is "not found", so pytest exits
# with 4. When whole files are requested instead, the same failure exits with 1.
WHOLE_FILES = (
    "def pytest_configure(config):\n"
    "    config.args[:] = [arg.partition('::')[0] for arg in config.args]\n"
)
exit_codes = pytest.mark.parametrize(
    "plugin", [{}, {"conftest.py": WHOLE_FILES}], ids=["exit-4", "exit-1"]
)


@exit_codes
@pytest.mark.parametrize("mode", ["deterministic", "audit"])
def test_subset_only_collection_failure_is_not_killed(
    tmp_path: Path, monkeypatch, mode: str, plugin: dict[str, str]
):
    # test_b.py calls the target at import time only when test_a.py is left out.
    root = _project(
        tmp_path,
        {
            "app.py": "def limit(x):\n    return x >= 10\n",
            "state.py": "ready = False\n",
            "test_a.py": (
                "import state\nstate.ready = True\ndef test_other():\n    pass\n"
            ),
            "test_b.py": (
                "import state\n"
                "from app import limit\n"
                "if not state.ready and not limit(10):\n"
                "    raise RuntimeError('not ready')\n"
                "def test_limit():\n"
                "    assert limit(20) and not limit(1)\n"
                "    limit(10)\n"
            ),
            **plugin,
        },
    )
    calls = _record_trial_args(monkeypatch)
    report = _run(root, mode)
    # The boundary value is reached but never asserted by the full suite.
    assert _statuses(report)[(2, "x >= 10", "(x > 10)")] == "assertion-gap"
    assert report.exit_code == 2
    assert any("test_b.py::test_limit" in args for args in calls)


@exit_codes
def test_collection_failure_confirmed_on_full_suite_is_killed(
    tmp_path: Path, monkeypatch, plugin: dict[str, str]
):
    root = _project(
        tmp_path,
        {
            "app.py": "def limit(x):\n    return x >= 10\n",
            "test_a.py": "def test_other():\n    pass\n",
            "test_b.py": (
                "from app import limit\n"
                "if not limit(10) or limit(9):\n"
                "    raise RuntimeError('wrong limit')\n"
                "def test_limit():\n"
                "    assert limit(10)\n"
            ),
            **plugin,
        },
    )
    # Import-time coverage normally disables narrowing here, so force the subset.
    subset = ("test_b.py::test_limit",)
    monkeypatch.setattr(campaign, "_affected_tests", lambda *args: subset)
    calls = _record_trial_args(monkeypatch)
    report = _run(root, "deterministic")
    assert report.results
    assert {r.status for r in report.results} == {"killed"}
    assert report.exit_code == 0
    narrowed = [args for args in calls if subset[0] in args]
    assert len(narrowed) == len(report.results)
    assert len(calls) == 2 * len(narrowed)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"code": 2}, "failed"),
        ({"code": 1}, "failed"),
        ({"active": False}, "invalid"),
        ({"collection_failed_after_activation": False}, "invalid"),
        ({"code": 0}, "invalid"),
        ({"code": 3}, "invalid"),
        ({"code": 4}, "invalid"),
        ({"code": None, "transport_error": True}, "invalid"),
        ({"transport_error": True}, "invalid"),
        ({"timed_out": True}, "timeout"),
        ({"detail": "TypeError: __slots__ must be identifiers"}, "invalid"),
    ],
)
def test_collection_failure_status_boundaries(changes: dict, expected: str):
    baseline = Trial(code=0, collected=("test_a.py::test_ok",))
    fields = {"code": 2, "active": True, "collection_failed_after_activation": True}
    assert trial_status(Trial(**{**fields, **changes}), baseline) == expected


@pytest.mark.parametrize("code", [1, 2])
def test_invalid_slots_keep_their_diagnostic_under_failfast(code: int):
    baseline = Trial(code=0, collected=("test_a.py::test_ok",))
    trial = Trial(
        code=code,
        active=True,
        collection_failed_after_activation=True,
        detail="TypeError: __slots__ must be identifiers",
    )
    assert trial_status(trial, baseline) == "invalid"
    assert "non-viable mutant" in error_reason(trial, baseline, "invalid")
