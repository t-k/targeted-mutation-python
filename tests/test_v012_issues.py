"""Regression tests for v0.12.0 open issue resolutions."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import pytest

from targeted_mutation_python.campaign import Campaign, Options, error_reason
from targeted_mutation_python.cli import main
from targeted_mutation_python.discovery import discover, load_source
from targeted_mutation_python.forkserver import ForkServer
from targeted_mutation_python.runner import SUBPROCESS_SITECUSTOMIZE, Runner, Trial
from targeted_mutation_python.scope import select

REPO_ROOT = Path(__file__).resolve().parent.parent
PICT_TSV = REPO_ROOT / "verification" / "pict" / "default-activation.tsv"


def _load_pict_rows():
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _make_project(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "proj"
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# O1 & O2: CLI prog name and --target / target-like flag hints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv0, expected_prog",
    [
        ("/usr/local/bin/tmtpy", "tmtpy"),
        ("/opt/venv/bin/targeted-mutation", "targeted-mutation"),
        ("/opt/venv/bin/targeted-mutation-python", "targeted-mutation-python"),
        ("tmtpy.exe", "tmtpy"),
        ("/usr/bin/pytest", "targeted-mutation-python"),
    ],
)
def test_cli_prog_matches_invoked_command(monkeypatch, capsys, argv0, expected_prog):
    monkeypatch.setattr(sys, "argv", [argv0, "--help"])
    rc = main()
    assert rc == 0
    out = capsys.readouterr().out
    assert f"Usage: {expected_prog} {{analyze,explain,version}}" in out
    assert f"Run {expected_prog} analyze --help" in out
    assert f"Run {expected_prog} explain --help" in out


def test_cli_subcommand_help_and_error_use_invoked_prog(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["/bin/tmtpy", "analyze", "--help"])
    assert main() == 0
    out = capsys.readouterr().out
    assert "usage: tmtpy analyze" in out

    monkeypatch.setattr(sys, "argv", ["/bin/tmtpy", "explain", "--help"])
    assert main() == 0
    out = capsys.readouterr().out
    assert "usage: tmtpy explain" in out

    monkeypatch.setattr(sys, "argv", ["/bin/tmtpy", "bogus"])
    assert main() == 1
    err = capsys.readouterr().err
    assert err.startswith("tmtpy: expected analyze, explain, or version")


@pytest.mark.parametrize(
    "flag",
    [
        "--target",
        "--targets",
        "--source",
        "--sources",
        "--src",
        "--file",
        "--files",
        "--path",
        "--paths",
    ],
)
def test_target_like_unknown_flags_hint_positional_paths_not_test(
    monkeypatch, capsys, flag
):
    monkeypatch.setattr(sys, "argv", ["tmtpy", "analyze", flag, "pkg/mod.py"])
    rc = main()
    assert rc == 1
    err = capsys.readouterr().err
    assert "tmtpy analyze: error:" in err
    assert "positional arguments [paths ...]" in err
    assert f"instead of {flag!r}" in err
    assert "Did you mean '--test'" not in err


def test_target_flag_equals_syntax_and_regular_typo(capsys):
    rc = main(["analyze", "--target=pkg/mod.py", "--tsst", "tests/test_a.py"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "positional arguments [paths ...] instead of '--target'" in err
    assert "Did you mean '--test' for '--tsst'?" in err


# ---------------------------------------------------------------------------
# O3 & O4: sitecustomize.py KeyError fix & untraced subprocess diagnostics
# ---------------------------------------------------------------------------


def test_sitecustomize_hook_does_not_emit_keyerror_on_stderr(tmp_path: Path):
    hook_dir = tmp_path / "hook"
    hook_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(SUBPROCESS_SITECUSTOMIZE, encoding="utf-8")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(hook_dir),
    }
    proc = subprocess.run(
        [sys.executable, "-c", "print('clean-ok')"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "clean-ok"
    assert proc.stderr == ""


def test_sitecustomize_hook_still_chains_existing_sitecustomize(tmp_path: Path):
    hook_dir = tmp_path / "hook"
    other_dir = tmp_path / "other"
    hook_dir.mkdir()
    other_dir.mkdir()
    (hook_dir / "sitecustomize.py").write_text(SUBPROCESS_SITECUSTOMIZE, encoding="utf-8")
    (other_dir / "sitecustomize.py").write_text(
        "import os\nos.environ['TMT_CHAINED_MARKER'] = 'yes'\n",
        encoding="utf-8",
    )
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": f"{hook_dir}{os.pathsep}{other_dir}",
    }
    proc = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ.get('TMT_CHAINED_MARKER'))"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "yes"
    assert proc.stderr == ""


def test_unreached_untraced_subprocess_error_reason_is_single_line_without_pytest_log():
    baseline = Trial(
        code=0,
        collected=("tests/test_a.py::test_sub",),
        started=("tests/test_a.py::test_sub",),
        outcomes=(("tests/test_a.py::test_sub", "passed"),),
        spawned=True,
        coverage={"lines": {"app.py": {"1": ["tests/test_a.py::test_sub"]}}, "module_lines": {}},
    )
    trial = Trial(
        code=0,
        collected=("tests/test_a.py::test_sub",),
        started=("tests/test_a.py::test_sub",),
        outcomes=(("tests/test_a.py::test_sub", "passed"),),
        active=False,
        activation_known=True,
        spawned=True,
        all_subprocesses_traced=False,
        detail=".... [100%] 1 passed in 0.12s\n" + ("x" * 2000),
    )

    class _DummyEdit:
        path = "app.py"
        line = 50
        end_line = 50

    reason = error_reason(
        trial, baseline, "passed", edit=_DummyEdit(), trace_subprocesses=True
    )
    assert "\n" not in reason
    assert "0 main-process baseline hits" in reason
    assert "1 passed" not in reason
    assert "xxx" not in reason


# ---------------------------------------------------------------------------
# O5: Folded conditional expression regression (killed, survived, unreached)
# ---------------------------------------------------------------------------


def test_folded_conditional_expression_killed_survived_and_unreached(tmp_path: Path):
    root = _make_project(
        tmp_path,
        {
            "src/rules.py": (
                "def route(enabled):\n"
                "    return 'native' if enabled else 'fallback'\n"
                "\n"
                "def reached_only_true(flag):\n"
                "    return 'yes' if flag else 'no'\n"
                "\n"
                "def gated(run, flag):\n"
                "    if run:\n"
                "        return 'a' if flag else 'b'\n"
                "    return 'off'\n"
            ),
            "test_rules.py": (
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).parent / 'src'))\n"
                "from rules import gated, reached_only_true, route\n"
                "\n"
                "def test_enabled():\n"
                "    assert route(True) == 'native'\n"
                "\n"
                "def test_disabled():\n"
                "    assert route(False) == 'fallback'\n"
                "\n"
                "def test_reached_true_only():\n"
                "    assert reached_only_true(True) == 'yes'\n"
                "\n"
                "def test_gated_off():\n"
                "    assert gated(False, True) == 'off'\n"
            ),
        },
    )
    opts = Options(
        profile="full",
        excluded_rules=frozenset({"string-literal", "return-value"}),
    )
    report = Campaign(root, select(root, ["src/rules.py"], []), opts).run()
    by_line = {}
    for r in report.results:
        if r.edit.rule == "condition-constant":
            by_line.setdefault(r.edit.line, []).append(r)

    assert len(by_line[2]) == 2
    assert all(r.status == "killed" for r in by_line[2])

    line5 = {r.edit.replacement: r.status for r in by_line[5]}
    assert line5["(False)"] == "killed"
    assert line5["(True)"] in {"source-survivor", "input-gap"}

    assert len(by_line[9]) == 2
    assert all(r.status == "unreached" for r in by_line[9])


# ---------------------------------------------------------------------------
# O6: Default argument activation (PICT 24-case matrix)
# ---------------------------------------------------------------------------


def _build_default_case(row: dict[str, str]) -> tuple[dict[str, str], int]:
    kind = row["DefaultKind"]
    site = row["DefSite"]
    timing = row["ImportTiming"]
    call_pattern = row["CallPattern"]

    if kind == "positional_const":
        sig = "enabled=True"
        body = "enabled"
        explicit_call = "fn(True)"
        default_call = "fn()"
    elif kind == "positional_mixed":
        sig = "tag=object(), enabled=True"
        body = "enabled"
        explicit_call = "fn(None, True)"
        default_call = "fn()"
    elif kind == "kwonly_const":
        sig = "*, enabled=True"
        body = "enabled"
        explicit_call = "fn(enabled=True)"
        default_call = "fn()"
    else:  # lambda_const
        sig = "enabled=True"
        body = "enabled"
        explicit_call = "fn(True)"
        default_call = "fn()"

    if site == "module_top":
        if kind == "lambda_const":
            src = f"target = lambda {sig}: {body}\n"
            target_line = 1
        else:
            src = f"def target({sig}):\n    return {body}\n"
            target_line = 1
        get_fn = "fn = mod.target"
    elif site == "class_method":
        src = (
            "class Holder:\n"
            f"    def target(self, {sig}):\n"
            f"        return {body}\n"
        )
        target_line = 2
        get_fn = "fn = mod.Holder().target"
    elif site == "nested_executed":
        if kind == "lambda_const":
            src = (
                "def outer(make):\n"
                "    if make:\n"
                f"        inner = lambda {sig}: {body}\n"
                "        return inner\n"
                "    return None\n"
            )
            target_line = 3
        else:
            src = (
                "def outer(make):\n"
                "    if make:\n"
                f"        def inner({sig}):\n"
                f"            return {body}\n"
                "        return inner\n"
                "    return None\n"
            )
            target_line = 3
        get_fn = "fn = mod.outer(True)"
    else:  # nested_unexecuted
        if kind == "lambda_const":
            src = (
                "def outer(make):\n"
                "    if make:\n"
                f"        inner = lambda {sig}: {body}\n"
                "        return inner\n"
                "    return None\n"
            )
            target_line = 3
        else:
            src = (
                "def outer(make):\n"
                "    if make:\n"
                f"        def inner({sig}):\n"
                f"            return {body}\n"
                "        return inner\n"
                "    return None\n"
            )
            target_line = 3
        get_fn = "assert mod.outer(False) is None"

    header = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).parent / 'src'))\n"
    )
    if timing == "collection":
        header += "import mod\n"
        import_in_test = ""
        first_test = ""
    else:
        import_in_test = "    import mod\n"
        first_test = "def test_00_first_import():\n    import mod\n    assert mod is not None\n\n"

    if site == "nested_unexecuted":
        body_test = f"{import_in_test}    {get_fn}\n"
    elif call_pattern == "uses_default_fails":
        body_test = f"{import_in_test}    {get_fn}\n    assert {default_call} is True\n"
    elif call_pattern == "uses_default_passes":
        body_test = f"{import_in_test}    {get_fn}\n    assert {default_call} in (True, False)\n"
    elif call_pattern == "explicit_arg_passes":
        body_test = f"{import_in_test}    {get_fn}\n    assert {explicit_call} is True\n"
    else:  # never_called_passes
        body_test = f"{import_in_test}    {get_fn}\n    assert fn is not None\n"

    test_src = f"{header}\n{first_test}def test_case():\n{body_test}"
    return {"src/mod.py": src, "test_mod.py": test_src}, target_line


@pytest.mark.parametrize("row", _load_pict_rows())
def test_default_argument_activation_pict_matrix(tmp_path: Path, row: dict[str, str]):
    files, target_line = _build_default_case(row)
    root = _make_project(tmp_path, files)
    sel = select(root, ["src/mod.py"], lines=[f"src/mod.py:{target_line}"])
    opts = Options(profile="full")
    report = Campaign(root, sel, opts).run()

    bool_results = [r for r in report.results if r.edit.rule == "boolean-literal"]
    assert len(bool_results) == 1
    res = bool_results[0]

    if row["DefSite"] == "nested_unexecuted":
        assert res.status == "unreached", f"row={row}, res={res}"
    elif row["CallPattern"] == "uses_default_fails":
        assert res.status == "killed", f"row={row}, res={res}"
    else:
        assert res.status == "source-survivor", f"row={row}, res={res}"
        assert "tracer lost" not in res.detail
        if row["CallPattern"] == "never_called_passes":
            assert "not called" in res.detail
        else:
            assert "definition time" in res.detail


# ---------------------------------------------------------------------------
# O7: __slots__ exclusion & invalid __slots__ collection diagnostic
# ---------------------------------------------------------------------------


def test_slots_string_literals_excluded_from_discovery(tmp_path: Path):
    root = _make_project(
        tmp_path,
        {
            "src/box.py": (
                "MODE = 'fast'\n"
                "class Box:\n"
                "    __slots__ = ('x', 'y')\n"
                "    label = 'keep'\n"
                "\n"
                "class ConditionalSlots:\n"
                "    if MODE == 'fast':\n"
                "        __slots__ = ('fast_slot',)\n"
                "    else:\n"
                "        __slots__ = ('slow_slot',)\n"
                "\n"
                "class InlineIfExpSlots:\n"
                "    __slots__ = ('a',) if MODE == 'check' else ('b',)\n"
                "\n"
                "class AnnotatedBox:\n"
                "    __slots__: tuple[str, ...] = ('ann_slot',)\n"
                "\n"
                "class StarredSlots:\n"
                "    __slots__ = (*('star_slot',),)\n"
                "\n"
                "class DictSlots:\n"
                "    __slots__ = {'dict_slot': 'slot_doc'}\n"
            ),
        },
    )
    sites = discover(load_source(root / "src/box.py", root), profile="full")
    exprs = [s.expression for s in sites]
    for slot_lit in (
        "'x'",
        "'y'",
        "'fast_slot'",
        "'slow_slot'",
        "'a'",
        "'b'",
        "'ann_slot'",
        "'star_slot'",
        "'dict_slot'",
    ):
        assert slot_lit not in exprs
    assert "'keep'" in exprs
    assert "'fast'" in exprs
    assert "'check'" in exprs
    assert "'slot_doc'" in exprs


def test_default_arg_does_not_overattribute_uncalled_lambda_or_unvisited_branch(
    tmp_path: Path,
):
    root = _make_project(
        tmp_path,
        {
            "src/mod.py": (
                "FLAG = True\n"
                "def with_cb(cb=lambda: False):\n"
                "    return cb\n"
                "\n"
                "def with_ifexp(x=1 if True else False):\n"
                "    return x\n"
                "\n"
                "def with_ifexp_runtime(x=1 if FLAG else False):\n"
                "    return x\n"
                "\n"
                "pair = (lambda x=True: x, lambda y: y)\n"
                "nested_lam = lambda x=(False, lambda: 1): x\n"
            ),
            "test_mod.py": (
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).parent / 'src'))\n"
                "from mod import nested_lam, pair, with_cb, with_ifexp, with_ifexp_runtime\n"
                "\n"
                "def test_all():\n"
                "    assert callable(with_cb())\n"
                "    assert with_ifexp() == 1\n"
                "    assert with_ifexp_runtime() == 1\n"
                "    assert pair[1](7) == 7\n"
                "    assert nested_lam.__defaults__[0][1]() == 1\n"
            ),
        },
    )
    report = Campaign(root, select(root, ["src/mod.py"], []), Options(profile="full")).run()
    cb_false = [
        r
        for r in report.results
        if r.edit.line == 2 and r.edit.rule == "boolean-literal"
    ]
    assert len(cb_false) == 1
    assert cb_false[0].status == "unreached"

    ifexp_const_false = [
        r
        for r in report.results
        if r.edit.line == 5
        and r.edit.rule == "boolean-literal"
        and r.edit.expression == "False"
    ]
    assert len(ifexp_const_false) == 1
    assert ifexp_const_false[0].status != "source-survivor"

    ifexp_runtime_false = [
        r
        for r in report.results
        if r.edit.line == 8
        and r.edit.rule == "boolean-literal"
        and r.edit.expression == "False"
    ]
    assert len(ifexp_runtime_false) == 1
    assert ifexp_runtime_false[0].status == "unreached"

    same_line_lambda = [
        r
        for r in report.results
        if r.edit.line == 11 and r.edit.rule == "boolean-literal"
    ]
    assert len(same_line_lambda) == 1
    assert same_line_lambda[0].status == "source-survivor"
    assert "not called" in same_line_lambda[0].detail

    nested_lam_false = [
        r
        for r in report.results
        if r.edit.line == 12 and r.edit.rule == "boolean-literal"
    ]
    assert len(nested_lam_false) == 1
    assert nested_lam_false[0].status == "source-survivor"
    assert "not called" in nested_lam_false[0].detail


def test_indirect_invalid_slots_collection_error_has_clear_diagnostic():
    baseline = Trial(code=0, collected=("test_a.py::test_ok",))
    trial = Trial(
        code=2,
        collected=(),
        active=True,
        first_failure={
            "nodeid": "test_a.py",
            "when": "collect",
            "message": "TypeError: __slots__ must be identifiers",
        },
        detail="ERROR test_a.py - TypeError: __slots__ must be identifiers",
    )
    reason = error_reason(trial, baseline, "invalid")
    assert "invalid __slots__ name" in reason
    assert "non-viable mutant" in reason


# ---------------------------------------------------------------------------
# O8: Report selected files with zero candidates
# ---------------------------------------------------------------------------


def test_selected_files_with_zero_candidates_in_list_and_run(tmp_path: Path, capsys):
    root = _make_project(
        tmp_path,
        {
            "src/dispatch.py": "def check(x):\n    return x > 0\n",
            "src/statistics.py": "def wrap(x):\n    return x\n",
            "test_pkg.py": (
                "import sys\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path(__file__).parent / 'src'))\n"
                "from dispatch import check\n"
                "from statistics import wrap\n"
                "def test_all():\n"
                "    assert check(1) is True\n"
                "    assert check(0) is False\n"
                "    assert wrap(3) == 3\n"
            ),
        },
    )
    rc = main(
        [
            "analyze",
            "--root",
            str(root),
            "src/dispatch.py",
            "src/statistics.py",
            "--list",
            "--format",
            "json",
            "-q",
        ]
    )
    assert rc == 0
    targeted_json = json.loads(capsys.readouterr().out)
    assert targeted_json["capabilities"]["profile"] == "targeted"
    by_path = {e["path"]: e["candidates"] for e in targeted_json["selected_files"]}
    assert by_path["src/dispatch.py"] > 0
    assert by_path["src/statistics.py"] == 0

    rc = main(
        [
            "analyze",
            "--root",
            str(root),
            "src/dispatch.py",
            "src/statistics.py",
            "--list",
            "--format",
            "text",
            "-q",
        ]
    )
    assert rc == 0
    text_out = capsys.readouterr().out
    assert "0 candidates in targeted profile: src/statistics.py" in text_out

    rc = main(
        [
            "analyze",
            "--root",
            str(root),
            "src/dispatch.py",
            "src/statistics.py",
            "--list",
            "--full",
            "--format",
            "json",
            "-q",
        ]
    )
    assert rc == 0
    full_json = json.loads(capsys.readouterr().out)
    assert full_json["capabilities"]["profile"] == "full"
    full_by_path = {e["path"]: e["candidates"] for e in full_json["selected_files"]}
    assert full_by_path["src/statistics.py"] > 0


# ---------------------------------------------------------------------------
# O9: ForkServer close() worker pgid kill & timeout vs natural exit race
# ---------------------------------------------------------------------------


def test_selected_files_preserves_discovered_counts_when_results_filtered(tmp_path: Path):
    from targeted_mutation_python.campaign import Report
    from targeted_mutation_python.report import render

    rep = Report(
        results=[],
        selected_files=("src/a.py", "src/b.py"),
        file_candidates={"src/a.py": 3, "src/b.py": 0},
        profile="targeted",
    )
    doc = json.loads(render(rep, "json", tmp_path))
    assert doc["selected_files"] == [
        {"path": "src/a.py", "candidates": 3},
        {"path": "src/b.py", "candidates": 0},
    ]
    text = render(rep, "text", tmp_path)
    assert "0 candidates in targeted profile: src/b.py" in text
    assert "src/a.py" not in text


def test_forkserver_close_kills_worker_process_group_only_when_owned_by_broker():
    server = object.__new__(ForkServer)
    server.closed = False
    server.worker_pid = 42424
    server.connection = mock.MagicMock()
    server.process = mock.MagicMock()
    server.process.pid = 10101
    server.process.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="broker", timeout=1),
        0,
    ]
    with (
        mock.patch("targeted_mutation_python.forkserver.os.kill") as kill_broker,
        mock.patch(
            "targeted_mutation_python.forkserver._worker_owned_by_broker",
            return_value=True,
        ) as owned,
        mock.patch("targeted_mutation_python.forkserver.os.killpg") as killpg,
    ):
        server.close()
    kill_broker.assert_called_once_with(10101, signal.SIGSTOP)
    owned.assert_called_once_with(42424, 10101)
    killpg.assert_called_once_with(42424, signal.SIGKILL)
    server.process.kill.assert_called_once_with()
    assert server.worker_pid is None

    # When PID is no longer owned by broker (already reaped / reused), do NOT killpg.
    server2 = object.__new__(ForkServer)
    server2.closed = False
    server2.worker_pid = 42425
    server2.connection = mock.MagicMock()
    server2.process = mock.MagicMock()
    server2.process.pid = 10102
    server2.process.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="broker", timeout=1),
        0,
    ]
    with (
        mock.patch("targeted_mutation_python.forkserver.os.kill") as kill_broker2,
        mock.patch(
            "targeted_mutation_python.forkserver._worker_owned_by_broker",
            return_value=False,
        ) as owned2,
        mock.patch("targeted_mutation_python.forkserver.os.killpg") as killpg2,
    ):
        server2.close()
    kill_broker2.assert_called_once_with(10102, signal.SIGSTOP)
    owned2.assert_called_once_with(42425, 10102)
    killpg2.assert_not_called()
    server2.process.kill.assert_called_once_with()


def test_pdeathsig_failure_returns_false_on_linux(monkeypatch):
    from targeted_mutation_python import forkserver

    monkeypatch.setattr(forkserver.sys, "platform", "linux")
    fake_libc = mock.MagicMock()
    fake_libc.prctl.return_value = -1
    with mock.patch("targeted_mutation_python.forkserver.ctypes.CDLL", return_value=fake_libc):
        assert forkserver._set_pdeathsig_sigkill(os.getppid()) is False


def test_worker_owned_by_broker_parses_proc_stat_bytes(monkeypatch):
    from targeted_mutation_python import forkserver

    def _run_with_stat(raw: bytes | None, worker_pid: int, broker_pid: int) -> bool:
        def fake_read_bytes(self):
            if raw is None:
                raise OSError("missing")
            return raw

        monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
        return forkserver._worker_owned_by_broker(worker_pid, broker_pid)

    assert _run_with_stat(b"4242 (py\xff) S 1010 4242 4242 0\n", 4242, 1010) is True
    assert _run_with_stat(b"4242 (py) S 9999 4242 4242 0\n", 4242, 1010) is False
    assert _run_with_stat(b"4242 (py) S 1010 1010 1010 0\n", 4242, 1010) is False
    assert _run_with_stat(b"malformed", 4242, 1010) is False
    assert _run_with_stat(b"4242 (py) S 1010\n", 4242, 1010) is False
    assert _run_with_stat(None, 4242, 1010) is False


def test_skip_killed_from_preserves_profile_candidate_counts_in_list(tmp_path: Path, capsys):
    root = _make_project(
        tmp_path,
        {
            "src/a.py": "def check(x):\n    return x > 0\n",
            "src/b.py": "def wrap(x):\n    return x\n",
        },
    )
    rc = main(
        ["analyze", "--root", str(root), "src/a.py", "src/b.py", "--list", "--format", "json", "-q"]
    )
    assert rc == 0
    initial = json.loads(capsys.readouterr().out)
    prior_path = tmp_path / "prior.json"
    prior_payload = dict(initial)
    prior_payload["results"] = [
        {**entry, "status": "killed"} for entry in initial["results"]
    ]
    prior_path.write_text(json.dumps(prior_payload), encoding="utf-8")

    rc = main(
        [
            "analyze",
            "--root",
            str(root),
            "src/a.py",
            "src/b.py",
            "--list",
            "--skip-killed-from",
            str(prior_path),
            "--format",
            "json",
            "-q",
        ]
    )
    assert rc == 0
    skipped = json.loads(capsys.readouterr().out)
    by_path = {e["path"]: e["candidates"] for e in skipped["selected_files"]}
    assert by_path["src/a.py"] > 0
    assert by_path["src/b.py"] == 0


def test_run_forked_treats_natural_exit_during_timeout_race_as_not_timed_out():
    class _RacyServer:
        def __init__(self):
            self.last_timed_out = False
            self.wait_calls = 0
            self.timeout_called = False

        def prepare(self, project, request, response, log):
            return 9999

        def go(self):
            pass

        def timeout(self):
            self.timeout_called = True

        def wait(self, timeout):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise TimeoutError("deadline")
            # Worker exited naturally right before timeout took effect.
            self.last_timed_out = False
            return 0

    class _FakePool:
        def __init__(self, srv):
            self._srv = srv

        @contextmanager
        def lane(self):
            yield self._srv

    srv = _RacyServer()
    runner = object.__new__(Runner)
    runner.forkservers = _FakePool(srv)
    runner.lock = __import__("threading").Lock()
    runner.cancelled = False
    runner.active_forkservers = set()
    runner._thread_local = __import__("threading").local()
    runner.forkserver_runs = 0
    runner.timeout = 1.0
    runner.kill_grace = 2.0
    runner._record_timeout = mock.MagicMock()

    status, timed_out = runner._run_forked(
        Path("/tmp"), Path("/tmp"), Path("/tmp/req"), Path("/tmp/res"), Path("/tmp/log")
    )
    assert srv.timeout_called is True
    assert status == 0
    assert timed_out is False
    runner._record_timeout.assert_not_called()
