import json
import os
import subprocess
import sys
from pathlib import Path

from test_integration import project

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


def run_cli(root, *args):
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else SRC_DIR
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "targeted_mutation_python",
            "analyze",
            "--root",
            str(root),
            *args,
        ],
        text=True,
        capture_output=True,
        check=False,
        env=env,
    )


def demo(tmp_path):
    return project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 5000\n",
        "from shipping import qualifies\n"
        "def test_low(): assert not qualifies(4800)\n"
        "def test_high(): assert qualifies(5000)\n",
    )


def test_cli_codes_reports_and_baseline(tmp_path):
    root = demo(tmp_path)
    baseline = tmp_path / "baseline.json"
    result = run_cli(
        root, "--deterministic", "--format", "json", "--write-baseline", str(baseline)
    )
    assert result.returncode == 2, result.stderr
    payload = json.loads(result.stdout)
    assert payload["schema"] == 1
    assert payload["counts"]["avoided"] == 1
    assert (
        payload["counts"]["mutants_run"]
        == payload["counts"]["killed"] + payload["counts"]["survived"]
    )
    findings = [r for r in payload["results"] if r["status"] == "input-gap"]
    assert findings[0]["distinguishing_input"] == "4999"
    result = run_cli(
        root, "--deterministic", "--format", "sarif", "--baseline", str(baseline)
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["version"] == "2.1.0"


def test_cli_verified_comparison_witness(tmp_path):
    root = demo(tmp_path)
    result = run_cli(root, "--deterministic", "--format", "json", "--verify-witnesses")
    assert result.returncode == 2, result.stderr
    gap = next(
        r for r in json.loads(result.stdout)["results"] if r["status"] == "input-gap"
    )
    assert gap["witness"]["status"] == "verified"
    assert "qualifies(4999)" in gap["witness"]["assertion"]


def test_cli_list_and_shards(tmp_path):
    root = demo(tmp_path)

    def ids(*args):
        result = run_cli(root, "--list", "--format", "json", *args)
        assert result.returncode == 0, result.stderr
        return {r["id"] for r in json.loads(result.stdout)["results"]}

    combined = ids()
    first = ids("--shard", "0/2")
    second = ids("--shard", "1/2")
    assert len(combined) == 2 and combined == first | second and not first & second


def test_pr_hunk_and_weakened_tests(tmp_path):
    root = demo(tmp_path)

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
        ).stdout

    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "-qm",
        "baseline",
    )
    source = root / "src" / "shipping.py"
    source.write_text("def qualifies(cost):\n    return (cost >= 5000)\n")
    test = root / "test_demo.py"
    test.write_text(
        test.read_text().replace("assert qualifies(5000)", "qualifies(5000)")
    )
    result = run_cli(root, "--since", "HEAD", "--undo-changes", "--format", "json")
    assert result.returncode == 2, result.stderr
    statuses = {r["status"] for r in json.loads(result.stdout)["results"]}
    assert {"untested-change", "weakened-test"} <= statuses


def test_resume_campaign_and_reject_changed_fixture(tmp_path):
    root = demo(tmp_path)
    checkpoint = root / "campaign.jsonl"
    fixture = root / "values.json"
    fixture.write_text('{"threshold": 5000}')
    args = ("--checkpoint", str(checkpoint), "--deterministic", "--format", "json")
    first = run_cli(root, *args)
    assert first.returncode == 2, first.stderr
    second = run_cli(root, *args)
    assert second.returncode == 2, second.stderr
    assert json.loads(second.stdout)["counts"]["resumed"] == 3
    fixture.write_text('{"threshold": 4999}')
    third = run_cli(root, *args)
    assert third.returncode == 1 and "identity changed" in third.stderr


def test_checkpoint_detects_changed_runtime_observations(tmp_path):
    sample = tmp_path / "external.txt"
    sample.write_text("0")
    root = project(
        tmp_path,
        "def qualifies(cost): return cost < 0\n",
        "from pathlib import Path\nfrom shipping import qualifies\n"
        f"def test_price():\n    cost = int(Path({str(sample)!r}).read_text())\n"
        "    assert qualifies(cost) is (cost < 0)\n",
    )
    state = tmp_path / "checkpoint.jsonl"
    args = ("--checkpoint", str(state), "--exclude-rule", "comparison-threshold")
    initial = run_cli(root, *args)
    assert initial.returncode == 0, initial.stderr
    sample.write_text("1")
    updated = run_cli(root, *args)
    assert updated.returncode == 1 and "identity changed" in updated.stderr
