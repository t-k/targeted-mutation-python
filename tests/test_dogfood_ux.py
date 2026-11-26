import json

from test_cli import run_cli
from test_integration import project


def test_pyproject_tool_tmt_config_cli_override_and_no_config(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(price):\n    return price >= 5000\n",
        "from shipping import qualifies\n"
        "def test_q():\n    assert not qualifies(4800)\n    assert qualifies(5000)\n",
    )
    (root / "pyproject.toml").write_text(
        "[tool.tmt]\n"
        "deterministic = true\n"
        'format = "json"\n'
        "verify_witnesses = true\n"
        "quiet = true\n",
        encoding="utf-8",
    )
    # Config automatically applied
    res = run_cli(root)
    assert res.returncode == 2, res.stderr
    payload = json.loads(res.stdout)
    assert payload["counts"]["avoided"] == 1
    gap = next(r for r in payload["results"] if r["status"] == "input-gap")
    assert gap["witness"]["status"] == "verified"

    # Explicit CLI flag overrides [tool.tmt]
    res_text = run_cli(root, "--format", "text")
    assert res_text.returncode == 2, res_text.stderr
    assert "INPUT GAP" in res_text.stdout

    # --no-config ignores [tool.tmt]
    res_noconf = run_cli(root, "--no-config")
    assert res_noconf.returncode == 2, res_noconf.stderr
    assert "INPUT GAP" in res_noconf.stdout
    assert "0 replays avoided" in res_noconf.stdout

    # List config overridden (not appended) by explicit CLI --exclude-rule, and invalid bool rejected
    (root / "pyproject.toml").write_text(
        '[tool.tmt]\nexclude_rule = ["comparison-threshold"]\n',
        encoding="utf-8",
    )
    res_override = run_cli(root, "--exclude-rule", "return-value", "--format", "json")
    assert res_override.returncode == 2, res_override.stderr
    assert any(
        r["rule"] == "comparison-threshold"
        for r in json.loads(res_override.stdout)["results"]
    )

    (root / "pyproject.toml").write_text(
        '[tool.tmt]\ndeterministic = "false"\n',
        encoding="utf-8",
    )
    res_bad = run_cli(root)
    assert res_bad.returncode == 1
    assert "boolean" in res_bad.stderr

    # Checkpoint resume works across --quiet toggle
    (root / "pyproject.toml").unlink()
    ckpt = tmp_path / "quiet-ckpt.jsonl"
    first = run_cli(root, "--deterministic", "--checkpoint", str(ckpt), "--format", "json")
    assert first.returncode == 2, first.stderr
    second = run_cli(
        root, "--deterministic", "--checkpoint", str(ckpt), "--quiet", "--format", "json"
    )
    assert second.returncode == 2, second.stderr
    assert json.loads(second.stdout)["counts"]["resumed"] == 3


def test_pruning_warning_and_quiet_suppression(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(price):\n    return price >= 5000\n",
        "import subprocess, sys\nfrom shipping import qualifies\n"
        "def test_q():\n"
        "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n"
        "    assert not qualifies(4800)\n"
        "    assert qualifies(5000)\n",
    )
    noisy = run_cli(root, "--deterministic", "--format", "json")
    assert "observation-based pruning disabled" in noisy.stderr

    silent = run_cli(root, "--deterministic", "--format", "json", "--quiet")
    assert "observation-based pruning disabled" not in silent.stderr
