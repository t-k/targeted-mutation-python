"""Script-style test suites (no pytest test files).

Projects whose checks live in plain ``verify_*`` functions called from a script can expose those
functions to pytest with ``-o python_files=... -o python_functions=...`` (or a thin wrapper), and
``tmtpy`` then keeps its per-function node IDs, threshold synthesis, and gap classification.
When no tests are collected at all, the baseline error points at that recipe.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from targeted_mutation_python.campaign import BaselineError
from targeted_mutation_python.runner import Trial

PRODUCTION = """\
def qualifies(price):
    return price >= 5000


def clamp(n, lo, hi):
    if n < lo:
        return lo
    if n > hi:
        return hi
    return n
"""

ORACLE = """\
import sys

from pkg import clamp, qualifies


def verify_qualifies():
    assert not qualifies(4800)
    assert qualifies(5000)
    return 2


def verify_clamp():
    clamp(5, 0, 10)
    assert clamp(-1, 0, 10) == 0
    return 1


def main():
    verify_qualifies()
    verify_clamp()
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""


def _project(root: Path) -> Path:
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text(PRODUCTION, encoding="utf-8")
    (root / "tools").mkdir()
    (root / "tools" / "oracle.py").write_text(ORACLE, encoding="utf-8")
    return root


def _analyze(root: Path, *args: str) -> tuple[int, dict]:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "targeted_mutation_python",
            "analyze",
            "--root",
            str(root),
            "--format",
            "json",
            "--no-config",
            "-q",
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    return completed.returncode, json.loads(completed.stdout)


def _gaps(payload: dict) -> dict[tuple[int, str], dict]:
    return {
        (item["line"], item["mutation"]): item
        for item in payload["results"]
        if item["status"] in {"input-gap", "assertion-gap"}
    }


def test_verify_functions_collected_by_pytest_options_keep_targeted_findings(tmp_path):
    root = _project(tmp_path)
    code, payload = _analyze(
        root,
        "pkg",
        "--test",
        "tools/oracle.py",
        "--",
        "-o",
        "python_files=oracle.py",
        "-o",
        "python_functions=verify_*",
    )
    assert code == 2
    assert payload["counts"]["tests"] == 2
    gaps = _gaps(payload)
    threshold = gaps[(2, "(price >= 4999)")]
    assert threshold["status"] == "input-gap"
    assert threshold["threshold_interval"] == {"lower": "4801", "upper": "5000"}
    negation = gaps[(8, "(n <= hi)")]
    assert negation["status"] == "assertion-gap"
    assert negation["test"] == "tools/oracle.py::verify_clamp"


def test_verify_functions_with_arguments_run_through_a_pytest_wrapper(tmp_path):
    root = _project(tmp_path)
    (root / "tools" / "oracle.py").write_text(
        ORACLE.replace("def verify_clamp():", "def verify_clamp(hi, step=1, *, lo=0, label='clamp'):").replace(
            "clamp(5, 0, 10)", "clamp(5, 0, hi)"
        ),
        encoding="utf-8",
    )
    (root / "tests").mkdir()
    (root / "tests" / "test_oracle.py").write_text(
        "import inspect\n"
        "\n"
        "import pytest\n"
        "\n"
        "import oracle\n"
        "\n"
        "\n"
        "@pytest.fixture(scope='session')\n"
        "def hi():\n"
        "    return 10\n"
        "\n"
        "\n"
        "@pytest.mark.parametrize('name', ['verify_qualifies', 'verify_clamp'])\n"
        "def test_oracle(name, request):\n"
        "    function = getattr(oracle, name)\n"
        "    parameters = inspect.signature(function).parameters.values()\n"
        "    function(**{p.name: request.getfixturevalue(p.name)\n"
        "                for p in parameters if p.default is inspect.Parameter.empty})\n",
        encoding="utf-8",
    )
    (root / "tests" / "conftest.py").write_text(
        "import sys\nfrom pathlib import Path\n\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))\n",
        encoding="utf-8",
    )
    code, payload = _analyze(root, "pkg", "--test", "tests/test_oracle.py")
    assert code == 2
    assert payload["counts"]["tests"] == 2
    gaps = _gaps(payload)
    assert gaps[(2, "(price >= 4999)")]["threshold_interval"] == {
        "lower": "4801",
        "upper": "5000",
    }
    assert (
        gaps[(8, "(n <= hi)")]["test"] == "tests/test_oracle.py::test_oracle[verify_clamp]"
    )


def test_no_collected_tests_end_to_end_points_at_script_style_recipe(tmp_path):
    root = _project(tmp_path)
    code, payload = _analyze(root, "pkg", "--test", "tools/oracle.py")
    assert code == 1
    assert payload["error"]["pytest_exit_code"] == 5
    assert "python_functions=" in payload["error"]["hint"]


def test_deselecting_every_test_does_not_point_at_script_style_recipe(tmp_path):
    root = _project(tmp_path)
    (root / "tests").mkdir()
    (root / "tests" / "test_pkg.py").write_text(
        "from pkg import qualifies\n\n\ndef test_qualifies():\n    assert qualifies(5000)\n",
        encoding="utf-8",
    )
    code, payload = _analyze(root, "pkg", "--test", "tests/test_pkg.py", "--", "-k", "nomatch")
    assert code == 1
    assert payload["error"]["pytest_exit_code"] == 5
    assert "hint" not in payload["error"]


def _trial(code: int, *, collected=(), outcomes=(), detail=None) -> Trial:
    return Trial(
        code=code,
        collected=tuple(collected),
        started=tuple(collected),
        outcomes=tuple(outcomes),
        active=False,
        failure_after_activation=False,
        observations={},
        detail=(
            detail
            if detail is not None
            else ("no tests ran in 0.01s" if code == 5 else "")
        ),
    )


@pytest.mark.parametrize(
    "detail",
    ["1 deselected in 0.01s", "=== 12 deselected in 0.20s ===", "3 skipped, 2 deselected in 0.1s"],
)
def test_baseline_error_hint_suppressed_when_tests_were_deselected(detail):
    err = BaselineError(
        "ordinary", "ordinary pytest baseline did not pass", _trial(5, detail=detail)
    )
    assert err.hint is None
    assert "hint" not in err.to_dict()["error"]


@pytest.mark.parametrize("kind", ["ordinary", "instrumented"])
@pytest.mark.parametrize(
    ("code", "expects_hint"),
    [(5, True), (1, False), (0, False), (2, False)],
)
def test_baseline_error_hint_only_when_no_tests_collected(kind, code, expects_hint):
    # Exit code 2 (interrupted by a collection error) also collects nothing, but needs no hint.
    collected = () if code in {5, 2} else ("test_x.py::test_a",)
    outcomes = (
        ()
        if code in {5, 2}
        else (("test_x.py::test_a", "call", "failed" if code else "skipped"),)
    )
    err = BaselineError(
        kind,
        f"{kind} pytest baseline did not pass",
        _trial(code, collected=collected, outcomes=outcomes),
    )
    text = err.format_lines()
    payload = err.to_dict()["error"]
    hint_lines = [line for line in text if line.startswith("hint: ")]
    if expects_hint:
        assert len(hint_lines) == 1
        assert "-o python_files=" in hint_lines[0]
        assert "python_functions=" in hint_lines[0]
        assert payload["hint"] == hint_lines[0].removeprefix("hint: ")
        assert text.index(hint_lines[0]) == 1
    else:
        assert hint_lines == []
        assert "hint" not in payload
