"""Compare one-worker replay and probe timings against a Git revision."""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from time import perf_counter

from compare import ROOT, fixture

PROBE = """
import ast
import json
from statistics import median
from time import perf_counter_ns
from targeted_mutation_python.worker import Instrument, Taps, project_location

source = "def compare(left): return left >= 5000"
tree = ast.parse(source)
compare = next(node for node in ast.walk(tree) if isinstance(node, ast.Compare))
instrumented = Instrument("taps", {project_location(compare): "site"}, None).visit(tree)
code = compile(ast.fix_missing_locations(instrumented), "probe_benchmark.py", "exec")
samples = []
for sample in range(6):
    taps = Taps()
    namespace = {"taps": taps}
    exec(code, namespace)
    compare = namespace["compare"]
    start = perf_counter_ns()
    for i in range(50000):
        compare(5000 if i % 2 else 4800)
    elapsed = perf_counter_ns() - start
    assert taps.observations["site"].hits == 50000
    if sample:
        samples.append(elapsed / 50000)
print(json.dumps({"ns_per_comparison": samples, "median_ns": median(samples)}))
"""

LOOP = """
def test_repeated_comparison():
    assert sum(shipping(4800 if i % 2 else 5000) for i in range(50000)) == 25000
"""


def reference_tree(revision, target):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        cwd=ROOT,
        text=True,
    ).strip()
    archive = subprocess.check_output(
        ["git", "archive", "--format=tar", commit, "src/targeted_mutation_python"],
        cwd=ROOT,
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        for member in files:
            destination = (target / member.name).resolve()
            if (
                member.isfile()
                and destination.is_relative_to(target.resolve())
                and destination.suffix == ".py"
            ):
                destination.parent.mkdir(parents=True, exist_ok=True)
                with files.extractfile(member) as source:
                    destination.write_bytes(source.read())
    return commit, target / "src"


def run(arguments, path, source, expected):
    env = {
        **os.environ,
        "PYTHONPATH": str(source),
        "PYTHONHASHSEED": "0",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    before = perf_counter()
    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )
    elapsed = perf_counter() - before
    if result.returncode != expected:
        raise RuntimeError(
            f"exit {result.returncode}: {result.stderr}\n{result.stdout}"
        )
    return elapsed, json.loads(result.stdout)


def campaign(root, paths, workload, rounds):
    command = (
        "-m",
        "targeted_mutation_python",
        "analyze",
        "--deterministic",
        "--jobs",
        "1",
        "--format",
        "json",
    )
    times = {name: [] for name in paths}
    expected = None
    names = list(paths)
    for step in range(rounds + 1):
        for name in names[step % 2 :] + names[: step % 2]:
            path = root / f"{workload}-{step}-{name}"
            fixture(path)
            if workload == "comparison-loop":
                with (path / "test_pricing.py").open("a") as handle:
                    handle.write(LOOP)
            elapsed, report = run(command, path, paths[name], expected=2)
            if expected is None:
                expected = report
            elif report != expected:
                raise RuntimeError(f"{workload} changed its JSON report for {name}")
            if step:
                times[name].append(elapsed)
    return {
        "seconds": times,
        "median_seconds": {
            name: statistics.median(values) for name, values in times.items()
        },
        "counts": expected["counts"],
        "reports_match": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="Git revision to compare")
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tmt-replay-performance-") as directory:
        root = Path(directory)
        reference, source = reference_tree(options.reference, root / "reference-code")
        paths = {"reference": source, "working": ROOT / "src"}
        results = {
            "reference": reference,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "rounds": options.rounds,
            "probe": {
                name: run(["-c", PROBE], root, tree, expected=0)[1]
                for name, tree in paths.items()
            },
            "campaign": {
                workload: campaign(root, paths, workload, options.rounds)
                for workload in ("two-comparisons", "comparison-loop")
            },
        }
    output = json.dumps(results, indent=2) + "\n"
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
