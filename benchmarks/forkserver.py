"""Measure fresh and forkserver replay with identical test verdicts."""

import argparse
import json
import platform
import statistics
import sys
import tempfile
from pathlib import Path

from compare import ROOT, fixture
from replay_performance import LOOP, run


def workload(root, name, rounds):
    timings = {"spawn": [], "forkserver": []}
    expected = None
    for step in range(rounds + 1):
        labels = list(timings)
        for mode in labels[step % 2 :] + labels[: step % 2]:
            directory = root / f"{name}-{step}-{mode}"
            fixture(directory)
            if name == "comparison-loop":
                with (directory / "test_pricing.py").open("a") as tests:
                    tests.write(LOOP)
            seconds, report = run(
                [
                    "-m",
                    "targeted_mutation_python",
                    "analyze",
                    "--deterministic",
                    "--runner",
                    mode,
                    "--format",
                    "json",
                ],
                directory,
                ROOT / "src",
                expected=2,
            )
            replays = report["counts"].pop("forkserver_runs", 0)
            if mode == "forkserver" and not replays:
                raise RuntimeError("forkserver did not run any mutants")
            if expected is None:
                expected = report
            elif expected != report:
                raise RuntimeError(f"{name}: {mode} differs from the reference report")
            if step:
                timings[mode].append(seconds)
    return {
        "seconds": timings,
        "median_seconds": {
            mode: statistics.median(samples) for mode, samples in timings.items()
        },
        "reports_match": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 6))
    options = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("run the forkserver benchmark on Linux")
    with tempfile.TemporaryDirectory(prefix="tmt-forkserver-bench-") as directory:
        result = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "rounds": options.rounds,
            "campaigns": {
                name: workload(Path(directory), name, options.rounds)
                for name in ("two-comparisons", "comparison-loop")
            },
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
