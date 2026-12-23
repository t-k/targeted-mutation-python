"""Regression tests for the 2026-12-23 OSS dogfooding findings (batch B)."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from test_cli import run_cli

from targeted_mutation_python import cli, forkserver, worker
from targeted_mutation_python.campaign import (
    Campaign,
    Options,
    Report,
    Result,
    _inert_trial_spawns,
)
from targeted_mutation_python.discovery import (
    collect_ignore_warnings,
    discover,
    format_ignore_hint,
    load_source,
    proposals,
    suppressions_detailed,
)
from targeted_mutation_python.model import Edit
from targeted_mutation_python.report import render
from targeted_mutation_python.runner import (
    Runner,
    Trial,
    warm_failure_reason,
)
from targeted_mutation_python.scope import select

MODES = {"default": {}, "deterministic": {"deterministic": True}}
modes = pytest.mark.parametrize("mode", MODES)

EVALUATED = "<evaluated>"

APP = "def qualifies(price):\n    return price >= 5000\n"
APP_TESTS = (
    "import subprocess, sys\n"
    "from app import qualifies\n"
    "def test_low(): assert not qualifies(4800)\n"
    "def test_high(): assert qualifies(5000)\n"
)


def _project(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "proj"
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _run(
    root: Path,
    mode: str,
    notices: list[str] | None = None,
    target: str = "app.py",
    **options,
):
    events = notices if notices is not None else []

    class Recorded(Campaign):
        def _evaluate(self, *args, **kwargs):
            events.append(EVALUATED)
            return super()._evaluate(*args, **kwargs)

    return Recorded(
        root,
        select(root, [target], []),
        Options(jobs=2, **MODES[mode], **options),
        notice=events.append,
    ).run()


def _spawner(code: str, *flags: str) -> str:
    argv = ", ".join(map(repr, (*flags, "-c", code)))
    return (
        "def test_child():\n"
        f"    subprocess.run([sys.executable, {argv}], check=True)\n"
    )


def _gap(report) -> Result:
    (gap,) = [r for r in report.results if r.edit.rule == "comparison-threshold"]
    return gap


# ---------------------------------------------------------------------------
# P1-3: subprocesses started by the baseline
# ---------------------------------------------------------------------------


@modes
def test_unrelated_inert_subprocess_keeps_observations(tmp_path: Path, mode: str):
    root = _project(
        tmp_path, {"app.py": APP, "test_app.py": APP_TESTS + _spawner("pass", "-S")}
    )
    notices: list[str] = []
    report = _run(root, mode, notices, audit=mode == "deterministic")
    gap = _gap(report)
    assert (gap.status, gap.edit.missing) == ("input-gap", 4999)
    assert {r.status for r in report.results} == {"killed", "input-gap"}
    assert (report.avoided > 0) == (mode == "deterministic")
    assert report.observation_warning is None
    assert report.pruning_warning is None
    assert not any("observation-based" in line for line in notices)


@modes
@pytest.mark.parametrize(
    "case, tests, where",
    [
        pytest.param(
            "covers",
            APP_TESTS + _spawner("pass", "-S") + "    qualifies(4000)\n",
            "test_app.py::test_child",
            id="spawning-test-reaches-comparison",
        ),
        pytest.param(
            "child-imports",
            APP_TESTS + _spawner("import app; app.qualifies(4999)"),
            "test_app.py::test_child",
            id="child-may-run-target",
        ),
        pytest.param(
            "global",
            APP_TESTS + "subprocess.run([sys.executable, '-S', '-c', 'pass'], check=True)\n",
            "outside any test",
            id="spawned-at-import",
        ),
        pytest.param(
            "global-and-test",
            APP_TESTS
            + "subprocess.run([sys.executable, '-S', '-c', 'pass'], check=True)\n"
            + _spawner("pass", "-S"),
            "outside any test",
            id="spawned-at-import-and-in-test",
        ),
        pytest.param(
            "fixture",
            "import pytest\n"
            + APP_TESTS
            + "@pytest.fixture(scope='module')\n"
            + "def child(): subprocess.run([sys.executable, '-S', '-c', 'pass'], check=True)\n"
            + "def test_child(child): pass\n",
            None,
            id="spawned-in-module-fixture",
        ),
    ],
)
def test_related_or_unknown_subprocess_stays_conservative(
    tmp_path: Path, mode: str, case: str, tests: str, where: str | None
):
    root = _project(tmp_path, {"app.py": APP, "test_app.py": tests})
    notices: list[str] = []
    report = _run(root, mode, notices)
    assert _gap(report).status == "source-survivor"
    assert report.avoided == 0
    warnings = [line for line in notices if "observation-based" in line]
    assert warnings == [report.observation_warning]
    assert "disabled" in warnings[0]
    assert Path(sys.executable).name in warnings[0]
    if where is not None:
        assert where in warnings[0]
    # Reported before the first mutation is evaluated.
    assert notices.index(warnings[0]) < notices.index(EVALUATED)


@modes
def test_child_that_would_kill_the_mutant_is_not_pruned(tmp_path: Path, mode: str):
    """Main-process values alone say `same`, but the child notices the mutation."""
    root = _project(
        tmp_path,
        {
            "app.py": APP,
            "test_app.py": APP_TESTS
            + _spawner("import app; assert not app.qualifies(4999)"),
        },
    )
    report = _run(root, mode)
    # The failure happens outside the main process, so it is inconclusive without
    # --trace-subprocesses; it must never become a proven gap.
    assert _gap(report).status == "error"
    traced = _run(root, mode, trace_subprocesses=True)
    assert _gap(traced).status == "killed"


@modes
def test_child_startup_hook_that_kills_the_mutant_is_not_pruned(
    tmp_path: Path, mode: str
):
    """`python -c pass` still imports the snapshot's sitecustomize."""
    root = _project(
        tmp_path,
        {
            "src/app.py": APP,
            "src/sitecustomize.py": "from app import qualifies\n"
            "if qualifies(4999):\n    raise SystemExit(1)\n",
            "test_app.py": APP_TESTS + _spawner("pass"),
        },
    )
    report = _run(root, mode, target="src/app.py")
    # Inconclusive without tracing, but never a proven gap.
    assert _gap(report).status == "error"
    assert report.avoided == 0
    traced = _run(root, mode, target="src/app.py", trace_subprocesses=True)
    assert _gap(traced).status == "killed"


@modes
def test_only_candidates_reached_by_the_spawning_test_are_degraded(
    tmp_path: Path, mode: str
):
    root = _project(
        tmp_path,
        {
            "app.py": APP + "def adult(age):\n    return age >= 20\n"
            "def unused(n):\n    return n >= 7\n",
            "test_app.py": APP_TESTS.replace("qualifies\n", "qualifies, adult\n", 1)
            + _spawner("pass", "-S")
            + "    assert adult(20) and not adult(10)\n",
        },
    )
    notices: list[str] = []
    report = _run(root, mode, notices)
    by_line: dict[int, set[str]] = {}
    for result in report.results:
        by_line.setdefault(result.edit.line, set()).add(result.status)
    assert by_line == {
        2: {"killed", "input-gap"},
        4: {"killed", "source-survivor"},
        # Reachability inside children keeps requiring --trace-subprocesses.
        6: {"error"},
    }
    total = len(report.results)
    degraded = sum(r.edit.line == 4 for r in report.results)
    assert (
        f"limited, unavailable for {degraded} of {total} candidates"
        in report.observation_warning
    )


def test_trial_with_new_subprocesses_loses_observations():
    baseline = Trial(spawned=True, spawned_tests=("t::a",), spawns_inert=True)
    same = replace(baseline)
    assert _inert_trial_spawns(same, baseline)
    assert not _inert_trial_spawns(replace(same, spawns_inert=False), baseline)
    assert not _inert_trial_spawns(replace(same, spawned_globally=True), baseline)
    assert not _inert_trial_spawns(
        replace(same, spawned_tests=("t::a", "t::b")), baseline
    )


@modes
def test_observation_warning_in_cli_and_json(tmp_path: Path, mode: str):
    root = _project(
        tmp_path,
        {
            "app.py": APP,
            "test_app.py": APP_TESTS + _spawner("import app") + "\n",
        },
    )
    flags = ["--deterministic"] if mode == "deterministic" else []
    noisy = run_cli(root, *flags, "--format", "json", "app.py")
    assert noisy.returncode == 2, noisy.stderr
    assert noisy.stderr.count("observation-based") == 1
    assert noisy.stderr.index("observation-based") < noisy.stderr.index("evaluating")
    warning = json.loads(noisy.stdout)["observation_warning"]
    assert warning in noisy.stderr
    assert "test_app.py::test_child" in warning
    assert "import app" not in warning  # arguments may carry secrets

    quiet = run_cli(root, *flags, "--quiet", "--format", "jsonl", "app.py")
    assert "observation-based" not in quiet.stderr
    summary = json.loads(quiet.stdout.splitlines()[-1])
    assert summary["observation_warning"] == warning


def test_json_has_no_observation_warning_without_subprocesses(tmp_path: Path):
    root = _project(tmp_path, {"app.py": APP, "test_app.py": APP_TESTS})
    assert "observation_warning" not in json.loads(
        render(_run(root, "default"), "json", root)
    )


@pytest.mark.parametrize(
    "code, inert",
    [
        ("pass", True),
        ("print('x' * 3)", True),
        ("import sys; sys.exit(0)", True),
        ("import time; time.sleep(0.1)", True),
        ("raise SystemExit(3)", True),
        ("import app", False),
        ("import json", False),
        ("from sys import modules", False),
        ("import sys; sys.modules['app']", False),
        ("import sys; sys.path.append('.')", False),
        ("import time as sys", False),
        ("exec('import app')", False),
        ("__import__('app')", False),
        ("print.__self__.eval('1')", False),
        ("open('x.py')", False),
        ("not python", False),
    ],
)
def test_inert_python_code(code: str, inert: bool):
    assert worker._is_inert_python_code(code) is inert


def test_inert_popen_requires_proof(tmp_path: Path):
    def check(argv, executable=None, env=None):
        return worker._is_inert_popen(
            (executable or argv[0], argv, None, env), tmp_path
        )

    python = sys.executable
    assert check([python, "-S", "-c", "pass"])
    assert check([python, "-I", "-c", "pass"])
    assert check([python, "-B", "-qS", "-c", "pass"])
    # Startup hooks may run project code before the harmless `-c` code.
    assert not check([python, "-c", "pass"])
    assert not check([python, "-E", "-s", "-c", "pass"])
    assert not check([python, "-c", "pass", "-S"])
    assert not check([python, "-S", "-c", "import app"])
    assert not check([python, "-m", "app"])
    assert not check([python, "script.py"])
    assert not check([python, "-c"])
    assert not check([python])
    assert not check(["sh", "-c", "true"], executable="/bin/sh")
    assert not check([python, "-S", "-c", "pass"], env={"PYTHONPATH": str(tmp_path)})
    # A command that does not exist runs nothing.
    assert check(["tmt-no-such-command"])
    tools = tmp_path / "bin"
    tools.mkdir()
    fake = tools / "ldconfig"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    assert not check(["ldconfig"], env={**os.environ, "PATH": str(tools)})
    assert not check(["tmt-no-such-command"], env={**os.environ, "PATH": "bin"})
    # Malformed audit arguments are never trusted and never raise.
    for args in ((), ("x",), (None, None, None, None), ("x", [], None, None)):
        assert not worker._is_inert_popen(args, tmp_path)


def test_described_command_leaves_out_arguments():
    def describe(*argv):
        return worker._describe_popen((argv[0], list(argv), None, None))

    assert describe("/usr/bin/python3.13", "-c", "token='s3cret'") == "python3.13 -c"
    assert describe("/usr/bin/python3", "-m", "pkg.cli", "s3cret") == "python3 -m pkg.cli"
    assert describe("python", "/tmp/run.py", "s3cret") == "python run.py"
    assert describe("/usr/bin/curl", "-H", "Authorization: s3cret") == "curl"
    assert worker._describe_popen(()) == "subprocess"


# ---------------------------------------------------------------------------
# P1-4: directives after other comments
# ---------------------------------------------------------------------------


def _source(tmp_path: Path, text: str):
    path = tmp_path / "app.py"
    path.write_text(text, encoding="utf-8")
    return load_source(path, tmp_path)


@pytest.mark.parametrize(
    "comment, reason, rules",
    [
        ("# tmt:ignore compat", "compat", None),
        ("# tmt:ignore compat  # noqa", "compat  # noqa", None),
        ("# pragma: no mutate", "pragma: no mutate", None),
        ("# pragma: no cover  # tmt:ignore compat", "compat", None),
        (
            "# type: ignore  # tmt:ignore[comparison-operator] why",
            "why",
            "comparison-operator",
        ),
        ("# noqa: E501 # pragma: no mutate", "pragma: no mutate", None),
        ("# type: ignore[operator]  # noqa  #tmt:ignore", "inline directive", None),
    ],
)
def test_directive_is_recognized_after_other_comments(
    tmp_path: Path, comment: str, reason: str, rules: str | None
):
    source = _source(tmp_path, f"def f(x):\n    return x > 3  {comment}\n")
    _, (directive,) = suppressions_detailed(source)
    assert (directive.target_line, directive.reason, directive.raw_rules) == (
        2,
        reason,
        rules,
    )
    (site,) = discover(source, "targeted")
    edits = proposals(site, None)
    assert edits
    assert all(edit.ignore == reason for edit in edits)


@pytest.mark.parametrize(
    "comment",
    [
        "# see `# tmt:ignore` in the docs",
        "# issue#tmt:ignore",
        "# noqa  # tmt:ignored",
        "# noqa  tmt:ignore",
        "# pragma: no cover",
    ],
)
def test_comments_that_only_mention_a_directive_do_not_suppress(
    tmp_path: Path, comment: str
):
    source = _source(tmp_path, f"def f(x):\n    return x > 3  {comment}\n")
    assert suppressions_detailed(source) == ({}, [])


def test_trailing_directives_keep_their_warnings(tmp_path: Path):
    source = _source(
        tmp_path,
        "def f(x):\n"
        "    y = x  # noqa  # tmt:ignore unused\n"
        "    return y > 3  # noqa  # tmt:ignore[no-such-rule]\n",
    )
    sites = discover(source, "targeted")
    edits = [edit for site in sites for edit in proposals(site, None)]
    warnings = "\n".join(collect_ignore_warnings(source, sites, edits))
    assert "app.py:2" in warnings
    assert "no-such-rule" in warnings


# ---------------------------------------------------------------------------
# P1-5: forkserver shadow check and fallback reason
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "files, tests, shadow",
    [
        (["src/pkg/__init__.py", "src/pkg/time.py"], ["src/pkg"], None),
        (["tests/typing/test_x.py"], ["tests", "tests/typing"], None),
        (["tests/unit/__init__.py", "tests/unit/queue.py"], ["tests/unit"], None),
        (["src/time.py"], [], "src/time.py"),
        (["time.py"], [], "time.py"),
        (["src/typing/__init__.py"], [], "src/typing"),
        (["tests/typing/__init__.py"], ["tests"], "tests/typing"),
        (["tests/queue.py"], ["tests"], "tests/queue.py"),
        (["src/time.txt", "src/timer.py"], [], None),
    ],
)
def test_shadow_check_considers_import_roots_only(
    tmp_path: Path, files: list[str], tests: list[str], shadow: str | None
):
    for rel in files:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    found = forkserver._shadowing_entry(
        tmp_path, (), [tmp_path / rel for rel in tests], {"time", "typing", "queue"}
    )
    assert found == (tmp_path / shadow if shadow else None)


def test_shadow_check_always_covers_pythonpath_entries(tmp_path: Path):
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "time.py").touch()
    check = forkserver._shadowing_entry
    assert check(tmp_path, (), (package,), {"time"}) is None
    assert check(tmp_path, (str(package),), (), {"time"}) == package / "time.py"
    archive = tmp_path / "lib.zip"
    archive.touch()
    with pytest.raises(ValueError, match="archive"):
        check(tmp_path, (str(archive),), (), {"time"})


@pytest.mark.parametrize(
    "warm, reason",
    [
        (Trial(detail="...F.. [ 50%]\n......", timed_out=True), "warm run timed out after 3s"),
        (Trial(detail="....... [ 10%]\n.....sx [100%]"), "warm run did not complete"),
        (Trial(detail="tests/test_a.py ..... [ 10%]\n..."), "warm run did not complete"),
        (Trial(detail=""), "warm run did not complete"),
        (
            Trial(detail="worker terminated by SIGSEGV (status -11)\n....  [ 9%]\n..."),
            "worker terminated by SIGSEGV (status -11)",
        ),
        (Trial(detail="...Fatal Python error: Aborted"), "Fatal Python error: Aborted"),
        (
            Trial(detail="cannot preload: .../a1_coverage.pth"),
            "cannot preload: .../a1_coverage.pth",
        ),
        (
            Trial(detail="..\nTraceback (most recent call last):\n  File\nOSError: no"),
            "Traceback (most recent call last):; OSError: no",
        ),
    ],
)
def test_fallback_reason_has_no_progress_output(warm: Trial, reason: str):
    assert warm_failure_reason(warm, 3) == reason


def test_forkserver_fallback_is_announced_before_evaluation(tmp_path: Path, monkeypatch):
    root = _project(tmp_path, {"app.py": APP, "test_app.py": APP_TESTS})
    monkeypatch.setattr(
        Runner, "enable_forkserver", lambda self, *args: "warm run did not complete"
    )
    notices: list[str] = []
    report = _run(root, "default", notices, runner="forkserver")
    message = "using fresh subprocesses (warm run did not complete)"
    assert notices.count(message) == 1
    assert notices.index(message) < notices.index(EVALUATED)
    assert report.forkserver_warning == "warm run did not complete"
    quiet: list[str] = []
    _run(root, "default", quiet, runner="forkserver", quiet=True)
    assert message not in quiet


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux forkserver")
@pytest.mark.parametrize("shadow", [False, True])
def test_forkserver_runs_with_package_modules_named_like_stdlib(
    tmp_path: Path, monkeypatch, shadow: bool
):
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    files = {
        "app.py": APP,
        "src/pkg/__init__.py": "",
        "src/pkg/time.py": "def test_inner(): pass\n",
        "tests/typing/test_app.py": APP_TESTS,
        "pytest.ini": "[pytest]\npython_files = test_*.py time.py\npythonpath = . src\n",
    }
    if shadow:
        files["src/queue.py"] = ""
    root = _project(tmp_path, files)
    result = run_cli(
        root, "--deterministic", "--runner", "forkserver", "--format", "json", "app.py"
    )
    assert result.returncode == 2, result.stderr
    payload = json.loads(result.stdout)
    assert ("using fresh subprocesses" in result.stderr) == shadow, result.stderr
    assert payload["capabilities"]["runner"] == ("spawn" if shadow else "forkserver")
    if shadow:
        assert "src/queue.py" in result.stderr
        assert result.stderr.index("using fresh") < result.stderr.index("evaluating")


# ---------------------------------------------------------------------------
# P2-1: operand named for constant-left comparisons
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expression, operand, missing",
    [("5000 <= price", "right operand", 4999), ("price >= 5000", "left operand", 4999)],
)
def test_distinguishing_operand_side(
    tmp_path: Path, expression: str, operand: str, missing: int
):
    root = _project(
        tmp_path,
        {
            "app.py": f"def qualifies(price):\n    return {expression}\n",
            "test_app.py": APP_TESTS,
        },
    )
    report = _run(root, "deterministic")
    assert _gap(report).status == "input-gap"
    other = {"right operand": "left operand", "left operand": "right operand"}[operand]
    expected = {
        "text": f"distinguishing {operand}: {missing}",
        "markdown": f"distinguishing {operand}: `{missing}`",
        "sarif": f"distinguishing {operand}: {missing}",
    }
    for format, line in expected.items():
        output = render(report, format, root)
        assert line in output
        assert f"distinguishing {other}" not in output


def test_margin_between_two_variables_is_still_a_margin(tmp_path: Path):
    root = _project(
        tmp_path,
        {
            "app.py": "def over(a, b):\n    return a > b\n",
            "test_app.py": "from app import over\n"
            "def test_over(): assert over(9, 1) and not over(1, 9)\n",
        },
    )
    assert "distinguishing operand margin:" in render(
        _run(root, "deterministic"), "text", root
    )


# ---------------------------------------------------------------------------
# P2-2: explain by location
# ---------------------------------------------------------------------------


def _entry(ident: str, status: str, **extra) -> dict:
    return {"id": ident, "path": "a.py", "line": 3, "column": 8, "status": status, **extra}


@pytest.mark.parametrize("query", ["a.py:3:8", "a.py:3"])
@pytest.mark.parametrize(
    "entries, chosen",
    [
        ([("k1", "killed"), ("k2", "killed"), ("g", "input-gap")], "g"),
        ([("k1", "killed"), ("e", "error"), ("g", "input-gap")], "g"),
        ([("k1", "killed"), ("e", "timeout")], "e"),
        ([("k1", "killed"), ("s", "input-gap", "why"), ("g", "assertion-gap")], "g"),
        ([("k1", "killed"), ("s", "input-gap", "why")], "s"),
        ([("g1", "input-gap"), ("g2", "source-survivor"), ("k", "killed")], None),
        ([("k1", "killed"), ("k2", "killed")], None),
        ([("k1", "killed"), ("e1", "error"), ("u", "unreached")], None),
    ],
)
def test_explain_location_prefers_the_only_gap(query: str, entries, chosen: str | None):
    rows = [
        _entry(ident, status, **({"suppression": why[0]} if why else {}))
        for ident, status, *why in entries
    ]
    if chosen is None:
        with pytest.raises(ValueError, match=f"matched {len(rows)} entries"):
            cli.resolve_explain_entry(rows, query)
    else:
        assert cli.resolve_explain_entry(rows, query)["id"] == chosen


# ---------------------------------------------------------------------------
# P2-3: skipped --write-baseline
# ---------------------------------------------------------------------------


def _edit(ident: str = "tmt-1", **fields) -> Edit:
    return Edit(
        ident, "app.py", 2, 12, 2, 25, 0, 13, "price >= 5000", "(price > 5000)",
        "comparison-operator", ignore_form=">", **fields,
    )  # fmt: skip


@pytest.mark.parametrize(
    "report, code, reason",
    [
        (
            Report([Result(_edit(), "error", "source-replay")]),
            3,
            "1 finding(s) are incomplete",
        ),
        (Report(interrupted=True), 130, "the analysis was interrupted"),
        (Report(empty_reason="nothing to do", exit_code_override=1), 1, "nothing to do"),
        (Report([Result(_edit(), "input-gap", "observed")]), 2, None),
    ],
)
def test_skipped_baseline_write_is_reported(
    tmp_path: Path, monkeypatch, capsys, report: Report, code: int, reason: str | None
):
    root = _project(tmp_path, {"app.py": APP, "test_app.py": APP_TESTS})
    monkeypatch.setattr(Campaign, "run", lambda self: report)
    target = tmp_path / "baseline.json"
    args = ["analyze", "--root", str(root), "--write-baseline", str(target)]
    assert cli.main(args) == code
    err = capsys.readouterr().err
    assert target.exists() == (reason is None)
    if reason is None:
        assert "did not write baseline" not in err
        return
    assert f"did not write baseline {target}: {reason}" in err
    assert cli.main([*args, "--quiet"]) == code
    assert "did not write baseline" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# P2-4: ignore hint placeholder
# ---------------------------------------------------------------------------


def test_ignore_hint_does_not_claim_equivalence(tmp_path: Path):
    plain = _edit()
    assert format_ignore_hint(plain) == "# tmt:ignore[comparison-operator@12:>] <reason>"
    assert format_ignore_hint(plain, "checked").endswith("] checked")
    known = _edit(
        "tmt-2",
        likely_equivalent={
            "reason": "boundary",
            "ignore_hint": format_ignore_hint(plain, "equivalent boundary"),
        },
    )
    root = _project(tmp_path, {"app.py": APP})
    report = Report([Result(edit, "input-gap", "observed") for edit in (plain, known)])
    rows = json.loads(render(report, "json", root))["results"]
    assert [row["ignore_hint"].partition("] ")[2] for row in rows] == [
        "<reason>",
        "equivalent boundary",
    ]
    results = json.loads(render(report, "sarif", root))["runs"][0]["results"]
    assert [r["properties"]["ignore_hint"] for r in results] == [
        row["ignore_hint"] for row in rows
    ]


# ---------------------------------------------------------------------------
# P2-5: suppressed findings in the text summary
# ---------------------------------------------------------------------------


def test_text_summary_counts_suppressed_findings(tmp_path: Path):
    def summary(*suppressions):
        results = [
            Result(_edit(f"tmt-{i}"), "input-gap", "observed", suppression=reason)
            for i, reason in enumerate(suppressions)
        ]
        return render(Report(results, sites=1, tests=2), "text", tmp_path).splitlines()[-1]

    plain = "1 sites, 2 tests, 0 killed, 2 survived, 0 replays avoided, 0 incomplete"
    assert summary(None, None) == plain
    assert summary("known", None) == f"{plain}, 1 suppressed"
    assert summary("known", "known") == f"{plain}, 2 suppressed"


def test_baseline_suppression_is_visible_in_cli_summary(tmp_path: Path):
    root = _project(tmp_path, {"app.py": APP, "test_app.py": APP_TESTS})
    baseline = tmp_path / "baseline.json"
    first = run_cli(root, "--write-baseline", str(baseline), "app.py")
    assert first.returncode == 2, first.stderr
    assert "suppressed" not in first.stdout
    second = run_cli(root, "--baseline", str(baseline), "app.py")
    assert second.returncode == 0, second.stderr
    assert second.stdout.splitlines()[-1].endswith(", 1 suppressed")


def test_worker_reports_spawn_evidence(tmp_path: Path):
    """An audited child is described and classified in the worker response."""
    root = _project(
        tmp_path,
        {"app.py": APP, "test_app.py": APP_TESTS + _spawner("pass", "-S")},
    )
    from targeted_mutation_python.workspace import Workspace

    storage = tmp_path / "storage"
    storage.mkdir()
    workspace = Workspace(root, storage, (), (), ())
    workspace.prepare()
    trial = Runner(workspace, 60, ()).execute()
    assert trial.passed, trial.detail
    assert trial.spawns_inert
    assert not trial.spawned_globally
    ((command, test),) = trial.spawned_commands
    assert command == Path(sys.executable).name
    assert test == "test_app.py::test_child"
