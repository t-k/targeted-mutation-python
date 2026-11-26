"""Run small, serial, cold mutation campaigns and compare matching edits."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(sys.executable).parent
CODE = """def shipping(cost):
    return cost >= 5000


def rebate(age):
    return age >= 18
"""
TESTS = """from pricing import rebate, shipping

def test_shipping():
    assert not shipping(4800)
    assert shipping(5000)

def test_rebate():
    assert not rebate(16)
    rebate(18)
"""

REPLACEMENT = re.compile(r"(cost|age)\s*(>=|<=|>|<|==|!=)\s*(\d+)")
OPERAND = {2: "cost", 6: "age"}
BOUNDARY = {"cost": "5000", "age": "18"}


def matching_edit(text):
    match = REPLACEMENT.search(text)
    return f"{match[1]} {match[2]} {match[3]}" if match else None


def diff_edit(diff):
    for line in diff.splitlines() if isinstance(diff, str) else diff:
        if line.startswith("+") and not line.startswith("+++"):
            if edit := matching_edit(line):
                return edit
    return None


def timed(root, command, *, accepted=(0,)):
    start = time.monotonic()
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        cwd=root,
        timeout=20,
        check=False,
        env={
            **os.environ,
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONPATH": str(ROOT / "src"),
            "NO_COLOR": "1",
        },
    )
    elapsed = time.monotonic() - start
    if result.returncode not in accepted:
        raise RuntimeError(
            f"{command} ({result.returncode})\n{result.stdout}\n{result.stderr}"
        )
    return elapsed, result.stdout


def fixture(root):
    root.mkdir()
    (root / "pricing.py").write_text(CODE, encoding="utf-8")
    (root / "test_pricing.py").write_text(TESTS, encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[tool.mutmut]\npaths_to_mutate = ["pricing.py"]\n'
        'pytest_add_cli_args_test_selection = ["test_pricing.py"]\n'
        '[tool.pytest.ini_options]\npythonpath = ["."]\n',
        encoding="utf-8",
    )


def tmt(root, deterministic):
    command = [
        sys.executable,
        "-m",
        "targeted_mutation_python",
        "analyze",
        "pricing.py",
        "--format",
        "json",
        "--jobs",
        "1",
    ]
    command.append("--deterministic" if deterministic else "--conventional")
    wall, output = timed(root, command, accepted=(0, 2))
    report = json.loads(output)
    edits = {
        matching_edit(row["mutation"]): "killed"
        if row["status"] == "killed"
        else "survived"
        for row in report["results"]
    }
    return {
        "seconds": wall,
        "candidates": len(report["results"]),
        "edits": edits,
        "avoided": report["counts"]["avoided"],
    }


def mutmut(root):
    wall, _ = timed(root, [BIN / "mutmut", "run", "--max-children", "1"])
    _, output = timed(root, [BIN / "mutmut", "results", "--all", "true"])
    edits = {}
    rows = [line.strip().split(": ", 1) for line in output.splitlines() if ": " in line]
    for name, status in rows:
        _, diff = timed(root, [BIN / "mutmut", "show", name])
        if edit := diff_edit(diff.splitlines()):
            edits[edit] = status
    return {"seconds": wall, "candidates": len(rows), "edits": edits}


def gremlins(root):
    wall, _ = timed(
        root,
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "pytest_gremlins.plugin",
            "--gremlins",
            "--gremlin-targets=pricing.py",
            "--gremlin-report=json",
        ],
    )
    report = json.loads((root / "coverage/gremlins/gremlins.json").read_text())
    edits = {}
    for row in report["results"]:
        left = OPERAND.get(row["line_number"])
        match = re.search(
            r"(?:>=|GtE)\s*(?:->|→|to)\s*(<=|>=|<|>|==|!=|Gt|Lt|LtE|Eq|NotEq)(?!\w)",
            row["description"],
        )
        if left and match:
            symbol = dict(Gt=">", Lt="<", LtE="<=", Eq="==", NotEq="!=").get(
                match[1], match[1]
            )
            edits[f"{left} {symbol} {BOUNDARY[left]}"] = (
                "killed" if row["status"] == "zapped" else row["status"]
            )
    return {
        "seconds": wall,
        "candidates": report["summary"]["total"],
        "edits": edits,
        "descriptions": sorted({row["description"] for row in report["results"]}),
    }


def cosmic(root):
    config = root / "cosmic.toml"
    config.write_text(
        '[cosmic-ray]\nmodule-path = "pricing.py"\ntimeout = 5.0\n'
        "excluded-modules = []\n"
        f'test-command = "{sys.executable} -m pytest -q test_pricing.py"\n'
        '[cosmic-ray.distributor]\nname = "local"\n'
    )
    binary = BIN / "cosmic-ray"
    wall = 0.0
    for operation in ("init", "baseline", "exec"):
        command = [binary, operation, config.name]
        if operation != "baseline":
            command.append("session.sqlite")
        elapsed, _ = timed(root, command)
        wall += elapsed
    _, output = timed(root, [binary, "dump", "session.sqlite"])
    rows = [
        value
        for line in output.splitlines()
        if line.strip().startswith("[")
        for _, value in (json.loads(line),)
        if value is not None
    ]
    edits = {}
    for row in rows:
        if edit := diff_edit(row.get("diff", [])):
            edits[edit] = row["test_outcome"]
    return {"seconds": wall, "candidates": len(rows), "edits": edits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engines = {
        "tmt-deterministic": lambda root: tmt(root, True),
        "tmt-conventional": lambda root: tmt(root, False),
        "mutmut": mutmut,
        "pytest-gremlins": gremlins,
        "cosmic-ray": cosmic,
    }
    samples = []
    with tempfile.TemporaryDirectory(prefix="tmt-python-bench-") as temporary:
        for i in range(args.rounds):
            root = Path(temporary) / str(i)
            root.mkdir()
            sample = {}
            control = root / "control"
            fixture(control)
            sample["pytest_seconds"], _ = timed(
                control, [sys.executable, "-m", "pytest", "-q"]
            )
            names = list(engines)
            for name in names[i:] + names[:i]:
                case = root / name
                fixture(case)
                sample[name] = engines[name](case)
            expected = sample["tmt-conventional"]["edits"]
            for name, _ in engines.items():
                rows = sample[name]["edits"]
                overlap = sorted(expected.keys() & rows.keys())
                sample[name]["common_edits"] = {key: rows[key] for key in overlap}
                sample[name]["disagreements"] = [
                    key for key in overlap if expected[key] != rows[key]
                ]
            samples.append(sample)
    result = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "versions": {
            name: version(name)
            for name in ("pytest", "mutmut", "pytest-gremlins", "cosmic-ray")
        },
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
