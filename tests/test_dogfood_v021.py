import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_cli import demo, run_cli
from test_integration import project

from targeted_mutation_python.cli import load_baseline_entries, validate_rule_filters


def _booking_project(tmp_path: Path, *, with_guard: bool = False) -> Path:
    guard = (
        "    if requested < 1 or available < 0:\n"
        "        raise ValueError('invalid reservation quantity')\n"
        if with_guard
        else ""
    )
    return project(
        tmp_path,
        "def free_shipping(subtotal_cents: int) -> bool:\n"
        "    return subtotal_cents >= 5000\n"
        "\n"
        "def can_reserve(requested: int, available: int) -> bool:\n"
        f"{guard}"
        "    return requested <= available\n"
        "\n"
        "def discount(subtotal_cents: int, percent: int) -> int:\n"
        "    return (subtotal_cents * percent) // 100\n",
        "from shipping import can_reserve, discount, free_shipping\n"
        "\n"
        "def test_free_shipping():\n"
        "    assert not free_shipping(4800)\n"
        "    assert free_shipping(5000)\n"
        "\n"
        "def test_can_reserve():\n"
        "    assert can_reserve(2, 5)\n"
        "    assert not can_reserve(8, 5)\n"
        "\n"
        "def test_discount():\n"
        "    assert discount(200, 15) == 30\n",
    )


def _cli_subprocess_project(tmp_path: Path, *, smoke_only: bool = False) -> Path:
    root = tmp_path / "cli_subproc"
    (root / "src").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "src" / "quote.py").write_text(
        "import sys\n"
        "\n"
        "def qualifies(subtotal_cents: int) -> bool:\n"
        "    return subtotal_cents >= 5000\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    amount = int(sys.argv[1])\n"
        "    print('free' if qualifies(amount) else 'paid')\n",
        encoding="utf-8",
    )
    if smoke_only:
        test_code = (
            "import subprocess, sys\n"
            "def test_smoke():\n"
            "    out = subprocess.check_output([sys.executable, 'src/quote.py', '5000'], text=True).strip()\n"
            "    assert out in {'free', 'paid'}\n"
        )
    else:
        test_code = (
            "import subprocess, sys\n"
            "def test_quote_cli():\n"
            "    out_low = subprocess.check_output([sys.executable, 'src/quote.py', '4800'], text=True).strip()\n"
            "    out_at = subprocess.check_output([sys.executable, 'src/quote.py', '5000'], text=True).strip()\n"
            "    assert out_low == 'paid'\n"
            "    assert out_at == 'free'\n"
        )
    (root / "tests" / "test_cli.py").write_text(test_code, encoding="utf-8")
    return root


def test_exclude_rule_typo_rejected_with_suggestion(tmp_path):
    root = demo(tmp_path)
    res = run_cli(
        root,
        "--deterministic",
        "--exclude-rule",
        "comparison-threshhold",
    )
    assert res.returncode == 1
    assert "Unknown rule 'comparison-threshhold'" in res.stderr
    assert "Did you mean 'comparison-threshold'?" in res.stderr

    # Also validated when coming from pyproject.toml [tool.tmt].exclude_rule
    (root / "pyproject.toml").write_text(
        '[tool.tmt]\nexclude_rule = ["comparison-boundry"]\n',
        encoding="utf-8",
    )
    res_cfg = run_cli(root, "--deterministic")
    assert res_cfg.returncode == 1
    assert "Unknown rule 'comparison-boundry'" in res_cfg.stderr

    # Valid rules and special filter pass
    validate_rule_filters(["comparison-threshold", "string-literal:messages"])


def test_out_of_range_lines_and_absent_test_selector(tmp_path):
    root = _booking_project(tmp_path)
    res = run_cli(
        root,
        "--deterministic",
        "--lines",
        "src/shipping.py:200",
        "--test",
        "tests/absent.py",
    )
    assert res.returncode == 1
    assert "does not exist" in res.stderr or "exceeds" in res.stderr

    # Even with a valid line that has no sites (e.g. blank line), absent --test fails
    res_blank = run_cli(
        root,
        "--deterministic",
        "--lines",
        "src/shipping.py:3",
        "--test",
        "tests/absent.py",
    )
    assert res_blank.returncode == 1
    assert "test path does not exist: tests/absent.py" in res_blank.stderr

    # Out-of-range line alone fails with line count
    res_oor = run_cli(root, "--deterministic", "--lines", "src/shipping.py:200")
    assert res_oor.returncode == 1
    assert "exceeds src/shipping.py" in res_oor.stderr


def test_empty_scope_diagnostics_and_fail_on_empty(tmp_path):
    root = _booking_project(tmp_path)
    # Line 3 is blank: 0 sites -> exit 0 by default with explicit skipped reason
    empty = run_cli(root, "--deterministic", "--lines", "src/shipping.py:3")
    assert empty.returncode == 0, empty.stderr
    assert "skipped: no mutation sites in the selected scope" in empty.stdout

    empty_json = run_cli(
        root, "--deterministic", "--lines", "src/shipping.py:3", "--format", "json"
    )
    assert empty_json.returncode == 0
    assert json.loads(empty_json.stdout)["empty_reason"] == "no mutation sites in the selected scope"

    # --fail-on-empty turns empty scope into exit 1
    fail_empty = run_cli(
        root,
        "--deterministic",
        "--lines",
        "src/shipping.py:3",
        "--fail-on-empty",
    )
    assert fail_empty.returncode == 1
    assert "--fail-on-empty triggered" in fail_empty.stderr

    # Unreached-only scope also triggers --fail-on-empty
    unreached_dir = tmp_path / "unreached"
    unreached_dir.mkdir()
    unreached_root = project(
        unreached_dir,
        "def touched(x):\n    return x >= 5\n\ndef untouched(x):\n    return x >= 10\n",
        "from shipping import touched\ndef test_ok():\n    assert touched(5)\n    assert not touched(4)\n",
    )
    unreached_ok = run_cli(
        unreached_root, "--deterministic", "--lines", "src/shipping.py:5"
    )
    assert unreached_ok.returncode == 0
    unreached_fail = run_cli(
        unreached_root,
        "--deterministic",
        "--lines",
        "src/shipping.py:5",
        "--fail-on-empty",
    )
    assert unreached_fail.returncode == 1
    assert "no mutations were reached" in unreached_fail.stderr


def test_all_skipped_tests_baseline_error(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(x):\n    return x >= 5\n",
        "import pytest\nfrom shipping import qualifies\n"
        "@pytest.mark.skip(reason='disabled')\n"
        "def test_skipped():\n    assert qualifies(5)\n",
    )
    res = run_cli(root, "--deterministic")
    assert res.returncode == 1
    assert "0 runnable tests (1 skipped)" in res.stderr


def test_baseline_protection_and_partial_merge(tmp_path):
    root = _booking_project(tmp_path)
    baseline = tmp_path / "baseline.json"

    # 1. Full run writes all 4 gaps
    initial = run_cli(root, "--deterministic", "--write-baseline", str(baseline))
    assert initial.returncode == 2, initial.stderr
    entries_before = load_baseline_entries(baseline)
    assert len(entries_before) >= 3

    # Annotate reasons on every entry
    raw = json.loads(baseline.read_text(encoding="utf-8"))
    for idx, item in enumerate(raw["findings"]):
        item["reason"] = f"approved reason {idx}"
    baseline.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    expected_reasons = {item["id"]: item["reason"] for item in raw["findings"]}

    # 2. Partial scope (--lines src/shipping.py:2) preserves out-of-scope entries & reasons
    partial = run_cli(
        root,
        "--deterministic",
        "--lines",
        "src/shipping.py:2",
        "--baseline",
        str(baseline),
        "--write-baseline",
        str(baseline),
    )
    assert partial.returncode == 0, partial.stderr
    entries_after_partial = load_baseline_entries(baseline)
    assert set(entries_after_partial) == set(expected_reasons)
    for fid, reason in expected_reasons.items():
        assert entries_after_partial[fid]["reason"] == reason
    assert "preserved" in partial.stderr

    # 3. Empty scope (blank line 3) preserves existing non-empty baseline completely
    empty = run_cli(
        root,
        "--deterministic",
        "--lines",
        "src/shipping.py:3",
        "--baseline",
        str(baseline),
        "--write-baseline",
        str(baseline),
    )
    assert empty.returncode == 0, empty.stderr
    assert "preserved existing baseline" in empty.stderr
    assert load_baseline_entries(baseline) == entries_after_partial

    # 4. Explicit --replace-baseline overwrites even on empty scope
    replaced = run_cli(
        root,
        "--deterministic",
        "--lines",
        "src/shipping.py:3",
        "--write-baseline",
        str(baseline),
        "--replace-baseline",
    )
    assert replaced.returncode == 0, replaced.stderr
    assert load_baseline_entries(baseline) == {}


def test_constrained_function_witness_generation_and_unverified_detail(tmp_path):
    root = _booking_project(tmp_path, with_guard=True)
    # Line 7 is `return requested <= available` inside guarded can_reserve
    res = run_cli(
        root,
        "--deterministic",
        "--verify-witnesses",
        "--lines",
        "src/shipping.py:7",
        "--format",
        "json",
    )
    assert res.returncode == 2, res.stderr
    payload = json.loads(res.stdout)
    gaps = [r for r in payload["results"] if r["status"] == "input-gap"]
    assert len(gaps) == 3
    verified = [r for r in gaps if r.get("witness", {}).get("status") == "verified"]
    assert len(verified) == 3
    assertions = {r["witness"]["assertion"] for r in verified}
    assert "assert can_reserve(5, 5) is True" in assertions
    assert "assert can_reserve(6, 5) is False" in assertions

    # When a guard blocks all candidate inputs, witness records unverified + detail
    strict_dir = tmp_path / "strict_guard"
    strict_dir.mkdir()
    strict_root = project(
        strict_dir,
        "def strict_check(x: int) -> bool:\n"
        "    if x == 4999:\n"
        "        raise ValueError('forbidden input 4999')\n"
        "    return x >= 5000\n",
        "from shipping import strict_check\n"
        "def test_ok():\n"
        "    assert not strict_check(4800)\n"
        "    assert strict_check(5000)\n",
    )
    strict_res = run_cli(
        strict_root, "--deterministic", "--verify-witnesses", "--format", "json"
    )
    assert strict_res.returncode == 2, strict_res.stderr
    strict_gap = next(
        r
        for r in json.loads(strict_res.stdout)["results"]
        if r["rule"] == "comparison-threshold"
    )
    assert strict_gap["witness"]["status"] == "unverified"
    assert "ValueError" in strict_gap["witness"].get("detail", "")


def test_subprocess_diagnostic_and_trace_subprocesses(tmp_path):
    root = _cli_subprocess_project(tmp_path, smoke_only=False)

    # Default mode: reports error with explicit subprocess unobserved message
    default_res = run_cli(root, "--lines", "src/quote.py:4", "--format", "json")
    assert default_res.returncode == 3, default_res.stderr
    default_results = json.loads(default_res.stdout)["results"]
    assert all(r["status"] == "error" for r in default_results)
    assert all(
        "spawned subprocesses is not observed" in r.get("detail", "")
        for r in default_results
    )

    # Opt-in --trace-subprocesses: both operator mutations are killed cleanly (exit 0)
    traced_res = run_cli(
        root, "--lines", "src/quote.py:4", "--trace-subprocesses", "--format", "json"
    )
    assert traced_res.returncode == 0, traced_res.stderr
    traced_results = json.loads(traced_res.stdout)["results"]
    assert len(traced_results) == 2
    assert all(r["status"] == "killed" for r in traced_results)

    # Weak smoke test with --trace-subprocesses: survives and exits 2 (not 3)
    smoke_root = _cli_subprocess_project(tmp_path / "smoke", smoke_only=True)
    smoke_res = run_cli(
        smoke_root,
        "--lines",
        "src/quote.py:4",
        "--trace-subprocesses",
        "--format",
        "json",
    )
    assert smoke_res.returncode == 2, smoke_res.stderr
    smoke_results = json.loads(smoke_res.stdout)["results"]
    assert all(r["status"] == "source-survivor" for r in smoke_results)


def test_checkpoint_reused_across_jobs_and_only_id_rerun(tmp_path):
    root = _booking_project(tmp_path)
    ckpt = tmp_path / "campaign.jsonl"

    first = run_cli(
        root,
        "--deterministic",
        "-j",
        "2",
        "--checkpoint",
        str(ckpt),
        "--format",
        "json",
    )
    assert first.returncode == 2, first.stderr
    first_payload = json.loads(first.stdout)
    assert first_payload["counts"]["resumed"] == 0

    # Changing --jobs to 1 reuses all checkpoint entries
    second = run_cli(
        root,
        "--deterministic",
        "-j",
        "1",
        "--checkpoint",
        str(ckpt),
        "--format",
        "json",
    )
    assert second.returncode == 2, second.stderr
    second_payload = json.loads(second.stdout)
    assert second_payload["counts"]["resumed"] == len(first_payload["results"])

    # --id reruns a single selected mutation and shows killed details in text
    killed_entry = next(r for r in first_payload["results"] if r["status"] == "killed")
    rerun_single = run_cli(
        root,
        "--deterministic",
        "--id",
        killed_entry["id"],
    )
    assert rerun_single.returncode == 0, rerun_single.stderr
    assert "KILLED" in rerun_single.stdout
    assert "killed by" in rerun_single.stdout or "observed" in rerun_single.stdout


def test_readme_quickstart_pytest_and_tmtpy(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "shipping.py").write_text(
        "def qualifies(price):\n"
        "    return price >= 5000\n"
        "\n"
        "def discount(cents, pct):\n"
        "    return (cents * pct) // 100\n",
        encoding="utf-8",
    )
    (tmp_path / "test_shipping.py").write_text(
        "from shipping import discount, qualifies\n"
        "\n"
        "def test_qualifies():\n"
        "    assert not qualifies(4800)\n"
        "    assert qualifies(5000)\n"
        "\n"
        "def test_discount():\n"
        "    assert discount(200, 15) == 30\n",
        encoding="utf-8",
    )
    py = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert py.returncode == 0, py.stdout + py.stderr
    tmt = run_cli(tmp_path, "--deterministic", "--verify-witnesses")
    assert tmt.returncode == 2, tmt.stderr
    assert "INPUT GAP" in tmt.stdout
    assert "[verified] assert qualifies(4999) is False" in tmt.stdout


def _pict_rows():
    table = Path(__file__).resolve().parents[1] / "verification" / "pict" / "v021-dogfood.tsv"
    with table.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


@pytest.mark.parametrize("row", _pict_rows())
def test_v021_pict_matrix(tmp_path, row):
    if row["TestSuite"] == "subprocess_cli":
        root = _cli_subprocess_project(tmp_path, smoke_only=False)
        line_target = "src/quote.py:4"
        blank_line = "src/quote.py:2"
        oor_line = "src/quote.py:200"
    elif row["TestSuite"] == "all_skipped":
        root = project(
            tmp_path,
            "def qualifies(x):\n    return x >= 5000\n\n# blank\n",
            "import pytest\nfrom shipping import qualifies\n"
            "@pytest.mark.skip(reason='skip')\ndef test_s():\n    assert qualifies(5000)\n",
        )
        line_target = "src/shipping.py:2"
        blank_line = "src/shipping.py:3"
        oor_line = "src/shipping.py:200"
    else:
        root = _booking_project(tmp_path)
        line_target = "src/shipping.py:2"
        blank_line = "src/shipping.py:3"
        oor_line = "src/shipping.py:200"

    baseline = tmp_path / "baseline.json"
    if row["BaselineUpdate"] in {"merge_existing", "replace_existing"}:
        baseline.write_text(
            json.dumps(
                {
                    "schema": 2,
                    "findings": [
                        {
                            "id": "existing-out-of-scope-id",
                            "path": "src/other.py",
                            "line": 1,
                            "rule": "comparison-threshold",
                            "expression": "x >= 1",
                            "mutation": "(x >= 0)",
                            "reason": "keep-me",
                        }
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    args = ["--deterministic"]
    if row["ScopeMode"] == "partial_lines":
        args.extend(["--lines", line_target])
    elif row["ScopeMode"] == "out_of_range_lines":
        args.extend(["--lines", oor_line])
    elif row["ScopeMode"] == "empty_no_sites":
        args.extend(["--lines", blank_line])

    if row["BaselineUpdate"] == "write_new":
        args.extend(["--write-baseline", str(baseline)])
    elif row["BaselineUpdate"] == "merge_existing":
        args.extend(["--baseline", str(baseline), "--write-baseline", str(baseline)])
    elif row["BaselineUpdate"] == "replace_existing":
        args.extend(["--write-baseline", str(baseline), "--replace-baseline"])

    if row["FailOnEmpty"] == "true":
        args.append("--fail-on-empty")

    if row["RuleFilter"] == "valid":
        args.extend(["--exclude-rule", "comparison-threshold"])
    elif row["RuleFilter"] == "typo":
        args.extend(["--exclude-rule", "comparison-threshhold"])

    if row["TestSuite"] == "absent_selector":
        args.extend(["--test", "tests/does_not_exist.py"])

    if row["TraceSubprocesses"] == "true":
        args.append("--trace-subprocesses")

    res = run_cli(root, *args)

    # Validation errors always exit 1 and never destroy existing baseline
    if (
        row["RuleFilter"] == "typo"
        or row["TestSuite"] == "absent_selector"
        or row["ScopeMode"] == "out_of_range_lines"
    ):
        assert res.returncode == 1, res.stdout + res.stderr
        if row["BaselineUpdate"] == "merge_existing":
            assert "existing-out-of-scope-id" in load_baseline_entries(baseline)
        return

    if row["ScopeMode"] == "empty_no_sites":
        expected = 1 if row["FailOnEmpty"] == "true" else 0
        assert res.returncode == expected, res.stdout + res.stderr
        if row["BaselineUpdate"] == "merge_existing":
            assert "existing-out-of-scope-id" in load_baseline_entries(baseline)
        elif row["BaselineUpdate"] == "replace_existing":
            assert load_baseline_entries(baseline) == {}
        return

    if row["TestSuite"] == "all_skipped":
        assert res.returncode == 1, res.stdout + res.stderr
        assert "0 runnable tests" in res.stderr
        return

    if row["TestSuite"] == "subprocess_cli":
        if row["TraceSubprocesses"] == "true":
            assert res.returncode == 0, res.stdout + res.stderr
        else:
            assert res.returncode == 3, res.stdout + res.stderr
        return

    # Normal suite with full or partial_lines
    assert res.returncode in {0, 2}, res.stdout + res.stderr
    if row["BaselineUpdate"] == "merge_existing":
        entries = load_baseline_entries(baseline)
        if row["ScopeMode"] == "partial_lines":
            assert "existing-out-of-scope-id" in entries
            assert entries["existing-out-of-scope-id"]["reason"] == "keep-me"


def test_codex_review_regressions(tmp_path):
    # 1. --trace-subprocesses with `python -S` does not misclassify unobserved survivor as UNREACHED
    s_root = tmp_path / "subproc_isolated"
    (s_root / "src").mkdir(parents=True)
    (s_root / "tests").mkdir(parents=True)
    (s_root / "src" / "quote.py").write_text(
        "import sys\n"
        "def qualifies(x):\n"
        "    return x >= 5000\n"
        "if __name__ == '__main__':\n"
        "    print('free' if qualifies(int(sys.argv[1])) else 'paid')\n",
        encoding="utf-8",
    )
    (s_root / "tests" / "test_s.py").write_text(
        "import subprocess, sys\n"
        "def test_smoke():\n"
        "    out = subprocess.check_output([sys.executable, '-S', 'src/quote.py', '5000'], text=True).strip()\n"
        "    assert out in {'free', 'paid'}\n",
        encoding="utf-8",
    )
    res_s = run_cli(s_root, "--lines", "src/quote.py:3", "--trace-subprocesses", "--format", "json")
    assert res_s.returncode == 3, res_s.stdout + res_s.stderr
    assert all(r["status"] == "error" for r in json.loads(res_s.stdout)["results"])

    # 2. --trace-subprocesses does not treat short-circuited expression on same line as activated
    sc_root = tmp_path / "subproc_shortcircuit"
    (sc_root / "src").mkdir(parents=True)
    (sc_root / "tests").mkdir(parents=True)
    (sc_root / "src" / "quote.py").write_text(
        "import sys\n"
        "def check(enabled, x):\n"
        "    return enabled and x >= 5000\n"
        "if __name__ == '__main__':\n"
        "    print(check(False, int(sys.argv[1])))\n",
        encoding="utf-8",
    )
    (sc_root / "tests" / "test_sc.py").write_text(
        "import subprocess, sys\n"
        "def test_short_circuit():\n"
        "    out = subprocess.check_output([sys.executable, 'src/quote.py', '5000'], text=True).strip()\n"
        "    assert out == 'False'\n",
        encoding="utf-8",
    )
    res_sc = run_cli(
        sc_root,
        "--lines",
        "src/quote.py:3",
        "--trace-subprocesses",
        "--rule",
        "comparison-operator",
        "--format",
        "json",
    )
    # Short-circuited comparison never executed in the traced child -> accurately classified as unreached (never source-survivor)
    assert res_sc.returncode == 0, res_sc.stdout + res_sc.stderr
    sc_results = json.loads(res_sc.stdout)["results"]
    assert sc_results and all(r["status"] == "unreached" for r in sc_results)

    # 3. Partial test selection (-- -k ...) preserves unreached findings in baseline and passes -- --capture fd
    b_dir = tmp_path / "partial_test"
    b_dir.mkdir()
    b_root = _booking_project(b_dir)
    baseline = tmp_path / "partial_baseline.json"
    r_init = run_cli(b_root, "--deterministic", "--write-baseline", str(baseline))
    assert r_init.returncode == 2
    before = load_baseline_entries(baseline)
    assert len(before) >= 3
    raw = json.loads(baseline.read_text(encoding="utf-8"))
    for item in raw["findings"]:
        item["reason"] = "kept-reason"
    baseline.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    r_k = run_cli(
        b_root,
        "--deterministic",
        "--baseline",
        str(baseline),
        "--write-baseline",
        str(baseline),
        "--",
        "-k",
        "test_free_shipping",
        "--capture",
        "fd",
    )
    assert r_k.returncode == 0, r_k.stdout + r_k.stderr
    after = load_baseline_entries(baseline)
    assert set(after) == set(before)
    assert all(entry["reason"] == "kept-reason" for entry in after.values())

    # 4. --fail-on-empty matches JSON/JSONL exit_code and empty_reason, and does not touch baseline
    r_empty_json = run_cli(
        b_root,
        "--deterministic",
        "--lines",
        "src/shipping.py:3",
        "--fail-on-empty",
        "--write-baseline",
        str(baseline),
        "--replace-baseline",
        "--format",
        "json",
    )
    assert r_empty_json.returncode == 1, r_empty_json.stderr
    payload = json.loads(r_empty_json.stdout)
    assert payload["exit_code"] == 1
    assert payload["empty_reason"] == "no mutation sites in the selected scope"
    # Baseline was NOT replaced because --fail-on-empty exited 1
    assert set(load_baseline_entries(baseline)) == set(before)

    # 5. In-body pytest.skip() across all tests triggers 0 runnable tests diagnostic
    skip_dir = tmp_path / "body_skip"
    skip_dir.mkdir()
    skip_root = project(
        skip_dir,
        "def qualifies(x):\n    return x >= 5\n",
        "import pytest\nfrom shipping import qualifies\n"
        "def test_body_skip():\n    pytest.skip('runtime skip')\n",
    )
    r_skip = run_cli(skip_root, "--deterministic")
    assert r_skip.returncode == 1
    assert "0 runnable tests (1 skipped)" in r_skip.stderr

    # 6. Function mutating parameter before return does not propose wrong witness
    mut_dir = tmp_path / "mutated_param"
    mut_dir.mkdir()
    mut_root = project(
        mut_dir,
        "def shifted(x: int) -> bool:\n"
        "    x += 10\n"
        "    return x >= 50\n",
        "from shipping import shifted\n"
        "def test_shifted():\n"
        "    assert not shifted(30)\n"
        "    assert shifted(40)\n",
    )
    r_mut = run_cli(mut_root, "--deterministic", "--verify-witnesses", "--format", "json")
    assert r_mut.returncode == 2
    gaps = [r for r in json.loads(r_mut.stdout)["results"] if r["status"] == "input-gap"]
    assert gaps and all(r.get("witness") is None for r in gaps)


def test_codex_r2_regressions(tmp_path):
    # 1. --full baseline updated by default targeted profile preserves full-only findings
    root_dir = tmp_path / "profile_merge"
    root_dir.mkdir()
    root = _booking_project(root_dir)
    baseline = root / "baseline.json"
    ckpt = root / "campaign.jsonl"

    full_res = run_cli(
        root,
        "--full",
        "--deterministic",
        "--write-baseline",
        str(baseline),
        "--checkpoint",
        str(ckpt),
    )
    assert full_res.returncode == 2, full_res.stderr
    full_entries = load_baseline_entries(baseline)
    full_only_ids = {
        fid for fid, entry in full_entries.items() if entry.get("rule") != "comparison-threshold"
    }
    assert full_only_ids

    # Re-running the same command with in-project baseline & checkpoint reuses checkpoint entries
    # (verifies .baseline.json.lock is excluded from snapshot / checkpoint identity)
    reuse_res = run_cli(
        root,
        "--full",
        "--deterministic",
        "--write-baseline",
        str(baseline),
        "--checkpoint",
        str(ckpt),
        "--format",
        "json",
    )
    assert reuse_res.returncode == 2, reuse_res.stderr
    reuse_payload = json.loads(reuse_res.stdout)
    assert reuse_payload["counts"]["resumed"] == len(reuse_payload["results"])

    # Switching to default targeted profile preserves full-only entries and reasons
    raw = json.loads(baseline.read_text(encoding="utf-8"))
    for item in raw["findings"]:
        item["reason"] = "keep-full-reason"
    baseline.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    targeted_res = run_cli(
        root,
        "--deterministic",
        "--baseline",
        str(baseline),
        "--write-baseline",
        str(baseline),
    )
    assert targeted_res.returncode == 0, targeted_res.stderr
    after_targeted = load_baseline_entries(baseline)
    assert full_only_ids <= set(after_targeted)
    for fid in full_only_ids:
        assert after_targeted[fid]["reason"] == "keep-full-reason"

    # 2. --trace-subprocesses does not shadow `import sitecustomize` when no user sitecustomize exists
    sc_root = tmp_path / "sitecustomize_compat"
    (sc_root / "src").mkdir(parents=True)
    (sc_root / "tests").mkdir(parents=True)
    (sc_root / "src" / "quote.py").write_text(
        "import sys\n"
        "def qualifies(x):\n"
        "    ok = x >= 5000\n"
        "    try:\n"
        "        import sitecustomize\n"
        "        return bool(getattr(sitecustomize, 'EXPECTED_FLAG', False))\n"
        "    except ModuleNotFoundError:\n"
        "        return ok\n"
        "if __name__ == '__main__':\n"
        "    print('free' if qualifies(int(sys.argv[1])) else 'paid')\n",
        encoding="utf-8",
    )
    (sc_root / "tests" / "test_sc.py").write_text(
        "import subprocess, sys\n"
        "def test_quote():\n"
        "    assert subprocess.check_output([sys.executable, 'src/quote.py', '4800'], text=True).strip() == 'paid'\n"
        "    assert subprocess.check_output([sys.executable, 'src/quote.py', '5000'], text=True).strip() == 'free'\n",
        encoding="utf-8",
    )
    sc_res = run_cli(
        sc_root, "--lines", "src/quote.py:3", "--trace-subprocesses", "--format", "json"
    )
    assert sc_res.returncode == 0, sc_res.stdout + sc_res.stderr
    assert all(r["status"] == "killed" for r in json.loads(sc_res.stdout)["results"])
