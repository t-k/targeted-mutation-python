import json
from pathlib import Path

import pytest
from test_cli import demo, run_cli
from test_integration import project

from targeted_mutation_python.checkpoint import Checkpoint
from targeted_mutation_python.cli import (
    analysis_parser,
    apply_project_config,
    load_baseline,
)
from targeted_mutation_python.discovery import discover, load_source, proposals


def test_baseline_rich_format_reason_preservation_and_legacy_compat(tmp_path):
    root = demo(tmp_path)
    baseline = tmp_path / "baseline.json"
    first = run_cli(
        root, "--deterministic", "--format", "json", "--write-baseline", str(baseline)
    )
    assert first.returncode == 2, first.stderr
    written = json.loads(baseline.read_text(encoding="utf-8"))
    assert written["schema"] == 2
    assert len(written["findings"]) == 1
    entry = written["findings"][0]
    assert set(entry) == {
        "id",
        "path",
        "line",
        "rule",
        "expression",
        "mutation",
        "reason",
    }
    assert entry["path"] == "src/shipping.py"
    assert entry["rule"] == "comparison-threshold"
    assert entry["reason"] == ""

    # Annotate reason and verify --baseline suppresses with reason
    entry["reason"] = "equivalent threshold for business rule"
    baseline.write_text(json.dumps(written, indent=2) + "\n", encoding="utf-8")
    suppressed = run_cli(
        root, "--deterministic", "--format", "json", "--baseline", str(baseline)
    )
    assert suppressed.returncode == 0, suppressed.stderr
    payload = json.loads(suppressed.stdout)
    gap = next(r for r in payload["results"] if r["status"] == "input-gap")
    assert gap["suppression"] == "baseline: equivalent threshold for business rule"
    assert payload["counts"]["survivor_breakdown"] == {"reported": 0, "suppressed": 1}
    assert (
        payload["counts"]["mutants_run"]
        == payload["counts"]["killed"] + payload["counts"]["survived"]
    )

    # Rewriting the baseline preserves existing non-empty reasons
    rewritten = run_cli(
        root, "--deterministic", "--format", "json", "--write-baseline", str(baseline)
    )
    assert rewritten.returncode == 2, rewritten.stderr
    written_again = json.loads(baseline.read_text(encoding="utf-8"))
    assert (
        written_again["findings"][0]["reason"]
        == "equivalent threshold for business rule"
    )

    # Legacy string array and mixed array remain accepted
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps({"schema": 1, "findings": [entry["id"]]}), encoding="utf-8"
    )
    legacy_run = run_cli(
        root, "--deterministic", "--format", "json", "--baseline", str(legacy_path)
    )
    assert legacy_run.returncode == 0, legacy_run.stderr
    legacy_gap = next(
        r for r in json.loads(legacy_run.stdout)["results"] if r["status"] == "input-gap"
    )
    assert legacy_gap["suppression"] == "baseline"

    mixed_path = tmp_path / "mixed.json"
    mixed_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "findings": [
                    "other-id",
                    {"id": entry["id"], "reason": "kept reason"},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_baseline(mixed_path) == {
        "other-id": "",
        entry["id"]: "kept reason",
    }

    # Invalid entries (including boolean/float schema) are rejected with exit code 1
    for bad in (
        {"schema": True, "findings": []},
        {"schema": 1.0, "findings": []},
        {"schema": 1, "findings": [{"reason": "missing id"}]},
        {"schema": 1, "findings": [{"id": "", "reason": "empty id"}]},
        {"schema": 1, "findings": [{"id": entry["id"], "reason": 123}]},
        {"schema": 1, "findings": [42]},
    ):
        bad_path = tmp_path / "bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        bad_run = run_cli(root, "--deterministic", "--baseline", str(bad_path))
        assert bad_run.returncode == 1
        assert "invalid baseline file" in bad_run.stderr

    # Duplicate IDs preserve non-empty reason even if followed by empty entry
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(
        json.dumps(
            {
                "schema": 2,
                "findings": [
                    {"id": entry["id"], "reason": "keep this"},
                    {"id": entry["id"], "reason": ""},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_baseline(dup_path) == {entry["id"]: "keep this"}

    # Corrupt existing --write-baseline file is preserved rather than overwritten
    corrupt_target = tmp_path / "corrupt-baseline.json"
    corrupt_content = '{"schema": 2, "findings": [{"reason": "keep me"}]}'
    corrupt_target.write_text(corrupt_content, encoding="utf-8")
    corrupt_write = run_cli(
        root, "--deterministic", "--write-baseline", str(corrupt_target)
    )
    assert corrupt_write.returncode == 1
    assert corrupt_target.read_text(encoding="utf-8") == corrupt_content


def test_scoped_inline_ignore_rules(tmp_path):
    source_path = tmp_path / "m.py"
    source_path.write_text(
        "# tmt:ignore[comparison-threshold] eq threshold\n"
        "# tmt:ignore[integer-step] eq step\n"
        "def f(x):\n"
        "    return x >= 5000\n"
        "\n"
        "def g(x):\n"
        "    # tmt:ignore[comparison-threshold, integer-step] both\n"
        "    return x >= 10\n"
        "\n"
        "def h(x):\n"
        "    # tmt:ignore[] empty brackets should not suppress\n"
        "    return x >= 20\n"
        "\n"
        "def k(x):\n"
        "    return x >= 30  # tmt:ignore[comparison-operator] op only\n",
        encoding="utf-8",
    )
    src = load_source(source_path, tmp_path)
    sites = discover(src, "full")

    # Line 4 (inside f) has no comments attached directly (comment was above def f)
    # Line 8 (inside g) has multi-rule comment
    g_cmp = next(s for s in sites if s.line == 8 and s.expression == "x >= 10")
    assert g_cmp.ignore is None
    assert g_cmp.ignore_for("comparison-threshold") == "both"
    assert g_cmp.ignore_for("integer-step") == "both"
    assert g_cmp.ignore_for("comparison-operator") is None

    # Line 12 (inside h) has empty brackets -> no suppression
    h_cmp = next(s for s in sites if s.line == 12 and s.expression == "x >= 20")
    assert h_cmp.ignore_for("comparison-threshold") is None
    assert h_cmp.ignore_for("comparison-operator") is None

    # Line 15 (inside k) suppresses only comparison-operator
    k_cmp = next(s for s in sites if s.line == 15 and s.expression == "x >= 30")
    k_edits = proposals(k_cmp)
    assert all(
        e.ignore == "op only" for e in k_edits if e.rule == "comparison-operator"
    )
    assert all(e.ignore is None for e in k_edits if e.rule != "comparison-operator")

    # End-to-end CLI test: scoped ignore suppresses threshold but leaves operator gap
    cli_dir = tmp_path / "cli_proj"
    cli_dir.mkdir()
    root = project(
        cli_dir,
        "def qualifies(cost):\n"
        "    # tmt:ignore[comparison-threshold] ok threshold\n"
        "    return cost >= 5000\n",
        "from shipping import qualifies\n"
        "def test_low(): assert not qualifies(4800)\n"
        "def test_high(): qualifies(5000)\n",
    )
    res = run_cli(root, "--deterministic", "--format", "json")
    assert res.returncode == 2, res.stderr
    results = json.loads(res.stdout)["results"]
    threshold_res = [r for r in results if r["rule"] == "comparison-threshold"]
    assert threshold_res and all(
        r.get("suppression") == "ok threshold" for r in threshold_res
    )
    op_gaps = [
        r
        for r in results
        if r["rule"] == "comparison-operator" and r["status"] != "killed"
    ]
    assert op_gaps and all("suppression" not in r for r in op_gaps)


def test_exclude_string_literal_messages(tmp_path):
    code = (
        "import logging as lg\n"
        "import warnings as w\n"
        "\n"
        "logger = lg.getLogger('app')\n"
        "\n"
        "def warn(val):\n"
        "    return val\n"
        "\n"
        "def fetch(env):\n"
        "    return env\n"
        "\n"
        "def process(x, status):\n"
        "    assert x > 0, 'x must be positive'\n"
        "    if status == 'active':\n"
        "        logger.warning('warn: %s', 'biz-arg')\n"
        "        logger.warning('fmt: %s' % 'pct-arg')\n"
        "        logger.log(20, 'log-msg', 'extra-arg')\n"
        "        lg.error('failed: ' + 'detail')\n"
        "        w.warn('deprecated call')\n"
        "        warn('not-warnings-module')\n"
        "        return 'business-value'\n"
        "    if status == 'missing':\n"
        "        raise FileNotFoundError(2, 'missing file', '/etc/app.conf')\n"
        "    if status == 'key':\n"
        "        raise KeyError('account_id')\n"
        "    raise ValueError('invalid status')\n"
    )
    root = project(
        tmp_path,
        code,
        "from shipping import process\n"
        "def test_ok(): assert process(1, 'active') == 'business-value'\n",
    )
    all_list = run_cli(root, "--full", "--list", "--format", "json")
    assert all_list.returncode == 0, all_list.stderr
    all_str_exprs = {
        r["expression"]
        for r in json.loads(all_list.stdout)["results"]
        if r["rule"] == "string-literal"
    }
    assert {
        "'x must be positive'",
        "'active'",
        "'warn: %s'",
        "'biz-arg'",
        "'log-msg'",
        "'extra-arg'",
        "'failed: '",
        "'detail'",
        "'deprecated call'",
        "'not-warnings-module'",
        "'business-value'",
        "'missing file'",
        "'/etc/app.conf'",
        "'invalid status'",
    } <= all_str_exprs

    filtered = run_cli(
        root,
        "--full",
        "--list",
        "--exclude-rule",
        "string-literal:messages",
        "--format",
        "json",
    )
    assert filtered.returncode == 0, filtered.stderr
    filtered_str_exprs = {
        r["expression"]
        for r in json.loads(filtered.stdout)["results"]
        if r["rule"] == "string-literal"
    }
    # Error/log/warning/assert messages are excluded
    for msg in (
        "'x must be positive'",
        "'warn: %s'",
        "'fmt: %s'",
        "'log-msg'",
        "'failed: '",
        "'detail'",
        "'deprecated call'",
        "'missing file'",
        "'invalid status'",
    ):
        assert msg not in filtered_str_exprs
    # Business strings, non-message arguments, KeyError keys, and % RHS remain protected
    for kept in (
        "'app'",
        "'active'",
        "'biz-arg'",
        "'pct-arg'",
        "'extra-arg'",
        "'not-warnings-module'",
        "'/etc/app.conf'",
        "'account_id'",
        "'business-value'",
    ):
        assert kept in filtered_str_exprs


def test_kill_grace_allows_sigterm_cleanup_and_rejects_invalid(tmp_path):
    marker_grace = tmp_path / "grace_cleaned.txt"
    marker_zero = tmp_path / "zero_cleaned.txt"

    def make_slow_proj(subdir: Path, marker: Path) -> Path:
        subdir.mkdir()
        return project(
            subdir,
            "def slow(x):\n    return x >= 1\n",
            "import signal, sys, time\n"
            "from pathlib import Path\n"
            "from shipping import slow\n"
            "def test_slow():\n"
            "    def _on_term(_sig, _frame):\n"
            f"        Path({str(marker)!r}).write_text('cleaned')\n"
            "        sys.exit(0)\n"
            "    signal.signal(signal.SIGTERM, _on_term)\n"
            "    if not slow(1):\n"
            "        time.sleep(5)\n"
            "    assert slow(1)\n",
        )

    # With sufficient kill-grace, SIGTERM handler runs and writes marker
    root_grace = make_slow_proj(tmp_path / "grace", marker_grace)
    res_grace = run_cli(
        root_grace,
        "--timeout",
        "0.6",
        "--kill-grace",
        "2.0",
        "--format",
        "json",
    )
    assert res_grace.returncode == 3, res_grace.stderr
    assert marker_grace.is_file() and marker_grace.read_text() == "cleaned"

    # With --kill-grace 0, SIGKILL is sent immediately without SIGTERM cleanup
    root_zero = make_slow_proj(tmp_path / "zero", marker_zero)
    res_zero = run_cli(
        root_zero,
        "--timeout",
        "0.6",
        "--kill-grace",
        "0",
        "--format",
        "json",
    )
    assert res_zero.returncode == 3, res_zero.stderr
    assert not marker_zero.exists()

    # Invalid values rejected
    for bad in ("-1", "nan", "inf", "90000"):
        bad_res = run_cli(root_grace, "--kill-grace", bad)
        assert bad_res.returncode == 1
        assert "--kill-grace" in bad_res.stderr


def test_checkpoint_reset_on_mismatch_and_worktree_omission(tmp_path):
    # Unit-level Checkpoint test: valid mismatch resets, non-checkpoint JSON is never truncated
    cp_path = tmp_path / "unit.jsonl"
    with Checkpoint(cp_path, "id-a") as journal:
        journal.store("m1", {"status": "killed"})
        assert not journal.reset
    with Checkpoint(cp_path, "id-b", reset_on_mismatch=True) as journal:
        assert journal.reset
        assert journal.records == {}
        journal.store("m2", {"status": "input-gap"})
    with Checkpoint(cp_path, "id-b") as journal:
        assert not journal.reset
        assert journal.records == {"m2": {"status": "input-gap"}}

    for bad_content in (
        '{"name": "not-a-checkpoint"}\n',
        '{"schema": true, "identity": "id-a"}\n',
        '{"schema": 1.0, "identity": "id-a"}\n',
        '{"schema": 1, "identity": ""}\n',
        '{"schema": 1, "identity": "no-newline"}',
    ):
        other_json = tmp_path / "other.json"
        other_json.write_text(bad_content, encoding="utf-8")
        with pytest.raises(ValueError, match="corrupt checkpoint"):
            with Checkpoint(other_json, "id-b", reset_on_mismatch=True):
                pass
        assert other_json.read_text(encoding="utf-8") == bad_content

    # CLI end-to-end test: mismatch resets cleanly with warning, and worktrees are ignored
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    root = demo(proj_dir)
    checkpoint = root / "campaign.jsonl"
    fixture = root / "values.json"
    fixture.write_text('{"threshold": 5000}')
    args = ("--checkpoint", str(checkpoint), "--deterministic", "--format", "json")
    first = run_cli(root, *args)
    assert first.returncode == 2, first.stderr

    # Creating/modifying .worktrees and .claude/worktrees does not invalidate checkpoint
    (root / ".worktrees" / "wt1").mkdir(parents=True)
    (root / ".worktrees" / "wt1" / "scratch.py").write_text("x = 1\n")
    (root / ".claude" / "worktrees" / "wt2").mkdir(parents=True)
    (root / ".claude" / "worktrees" / "wt2" / "scratch.py").write_text("y = 2\n")
    resumed = run_cli(root, *args)
    assert resumed.returncode == 2, resumed.stderr
    assert json.loads(resumed.stdout)["counts"]["resumed"] == 3

    # Changing a real fixture causes mismatch -> reset with --checkpoint-reset-on-mismatch
    fixture.write_text('{"threshold": 4999}')
    reset_run = run_cli(root, *args, "--checkpoint-reset-on-mismatch")
    assert reset_run.returncode == 2, reset_run.stderr
    assert "checkpoint identity changed; reset" in reset_run.stderr
    assert json.loads(reset_run.stdout)["counts"]["resumed"] == 0

    # Subsequent run resumes from the reset checkpoint
    resumed_after = run_cli(root, *args)
    assert resumed_after.returncode == 2, resumed_after.stderr
    assert json.loads(resumed_after.stdout)["counts"]["resumed"] == 3

    # --quiet suppresses the reset warning
    fixture.write_text('{"threshold": 4998}')
    quiet_reset = run_cli(root, *args, "--checkpoint-reset-on-mismatch", "--quiet")
    assert quiet_reset.returncode == 2, quiet_reset.stderr
    assert "checkpoint identity changed" not in quiet_reset.stderr


def test_pyproject_config_kill_grace_and_checkpoint_reset():
    parser = analysis_parser()
    opts = parser.parse_intermixed_args([])
    apply_project_config(
        opts,
        {"kill_grace": 5, "checkpoint_reset_on_mismatch": True},
        [],
    )
    assert opts.kill_grace == 5.0
    assert opts.checkpoint_reset_on_mismatch is True

    # Explicit CLI overrides pyproject config
    opts2 = parser.parse_intermixed_args(["--kill-grace", "0.5"])
    apply_project_config(opts2, {"kill_grace": 5}, ["--kill-grace", "0.5"])
    assert opts2.kill_grace == 0.5

    # Invalid types in pyproject raise ValueError
    with pytest.raises(ValueError, match="kill_grace"):
        apply_project_config(parser.parse_intermixed_args([]), {"kill_grace": True}, [])
    with pytest.raises(ValueError, match="checkpoint_reset_on_mismatch"):
        apply_project_config(
            parser.parse_intermixed_args([]),
            {"checkpoint_reset_on_mismatch": "yes"},
            [],
        )


def test_git_revert_respects_scoped_ignore(tmp_path):
    import subprocess

    proj_dir = tmp_path / "git_proj"
    proj_dir.mkdir()
    root = project(
        proj_dir,
        "def f(x):\n    return x >= 5\n",
        "from shipping import f\ndef test_f(): assert f(5)\n",
    )

    def git(*args):
        subprocess.run(
            ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
        )

    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "-qm",
        "init",
    )

    # Scoped ignore for another rule must NOT suppress git-revert
    source = root / "src" / "shipping.py"
    source.write_text(
        "def f(x):\n    # tmt:ignore[integer-step] only step\n    return (x >= 5)\n"
    )
    res_other = run_cli(root, "--since", "HEAD", "--undo-changes", "--format", "json")
    assert res_other.returncode == 2, res_other.stderr
    reverts = [
        r for r in json.loads(res_other.stdout)["results"] if r["rule"] == "git-revert"
    ]
    assert reverts and all("suppression" not in r for r in reverts)

    # Scoped ignore for git-revert suppresses with string reason
    source.write_text(
        "def f(x):\n    # tmt:ignore[git-revert] refactor ok\n    return (x >= 5)\n"
    )
    res_scoped = run_cli(root, "--since", "HEAD", "--undo-changes", "--format", "json")
    reverts_scoped = [
        r for r in json.loads(res_scoped.stdout)["results"] if r["rule"] == "git-revert"
    ]
    assert reverts_scoped and all(
        r.get("suppression") == "refactor ok" for r in reverts_scoped
    )

    # Unscoped ignore suppresses git-revert with string reason (not a list)
    source.write_text(
        "def f(x):\n    # tmt:ignore general reason\n    return (x >= 5)\n"
    )
    res_unscoped = run_cli(
        root, "--since", "HEAD", "--undo-changes", "--format", "json"
    )
    reverts_unscoped = [
        r
        for r in json.loads(res_unscoped.stdout)["results"]
        if r["rule"] == "git-revert"
    ]
    assert reverts_unscoped and all(
        r.get("suppression") == "general reason" for r in reverts_unscoped
    )


def test_claude_non_worktree_files_preserved_while_worktrees_excluded(tmp_path):
    proj_dir = tmp_path / "claude_proj"
    proj_dir.mkdir()
    root = project(
        proj_dir,
        "def f(x):\n    return x >= 5\n",
        "from pathlib import Path\n"
        "from shipping import f\n"
        "def test_f():\n"
        "    assert Path('.claude/fixture.txt').read_text().strip() == 'keep'\n"
        "    assert f(5) and not f(4)\n",
    )
    (root / ".claude").mkdir()
    (root / ".claude" / "fixture.txt").write_text("keep\n")
    checkpoint = root / "cp.jsonl"
    first = run_cli(root, "--checkpoint", str(checkpoint), "--format", "json")
    assert first.returncode == 0, first.stderr
    (root / ".claude" / "worktrees" / "wt1").mkdir(parents=True)
    (root / ".claude" / "worktrees" / "wt1" / "temp.py").write_text("z = 1\n")
    second = run_cli(root, "--checkpoint", str(checkpoint), "--format", "json")
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["counts"]["resumed"] == 2


def _pict_rows():
    tsv = Path(__file__).resolve().parents[1] / "verification" / "pict" / "dogfood-fixes.tsv"
    lines = tsv.read_text(encoding="utf-8").splitlines()
    headers = lines[0].split("\t")
    return [dict(zip(headers, line.split("\t"), strict=True)) for line in lines[1:] if line]


@pytest.mark.parametrize("row", _pict_rows())
def test_pict_dogfood_fixes_matrix(tmp_path, row):
    # Baseline parsing / format check
    if row["BaselineFormat"] != "none":
        bp = tmp_path / "b.json"
        if row["BaselineFormat"] == "legacy_str":
            bp.write_text(json.dumps({"schema": 1, "findings": ["id1"]}))
            assert load_baseline(bp) == {"id1": ""}
        elif row["BaselineFormat"] == "rich_empty_reason":
            bp.write_text(
                json.dumps({"schema": 2, "findings": [{"id": "id1", "reason": ""}]})
            )
            assert load_baseline(bp) == {"id1": ""}
        elif row["BaselineFormat"] == "rich_with_reason":
            bp.write_text(
                json.dumps(
                    {"schema": 2, "findings": [{"id": "id1", "reason": "kept"}]}
                )
            )
            assert load_baseline(bp) == {"id1": "kept"}
        elif row["BaselineFormat"] == "mixed":
            bp.write_text(
                json.dumps(
                    {
                        "schema": 2,
                        "findings": ["id0", {"id": "id1", "reason": "kept"}],
                    }
                )
            )
            assert load_baseline(bp) == {"id0": "", "id1": "kept"}

    # Inline ignore check
    comment = {
        "none": "",
        "unscoped": "# tmt:ignore all\n",
        "scoped_match": "# tmt:ignore[comparison-operator] match\n",
        "scoped_other": "# tmt:ignore[integer-step] other\n",
        "multi_scoped": "# tmt:ignore[comparison-operator, integer-step] multi\n",
    }[row["InlineIgnore"]]
    msg_stmt = {
        "none": "",
        "raise_arg": "    if x < 5: raise ValueError('err')\n",
        "logger_arg": "    logger.info('msg')\n",
        "assert_msg": "    assert x >= 5, 'bad'\n",
        "business_str": "    s = 'biz'\n",
    }[row["MessageLiteral"]]
    comment_line = f"    {comment}" if comment else ""
    src_file = tmp_path / "sample.py"
    src_file.write_text(
        "import logging\nlogger = logging.getLogger('t')\n"
        f"def fn(x):\n{msg_stmt}{comment_line}    return x >= 5\n",
        encoding="utf-8",
    )
    sites = discover(load_source(src_file, tmp_path), "full")
    cmp_site = [s for s in sites if s.expression == "x >= 5"][-1]
    if row["InlineIgnore"] == "none":
        assert cmp_site.ignore_for("comparison-operator") is None
    elif row["InlineIgnore"] == "unscoped":
        assert cmp_site.ignore_for("comparison-operator") == "all"
    elif row["InlineIgnore"] == "scoped_match":
        assert cmp_site.ignore_for("comparison-operator") == "match"
        assert cmp_site.ignore_for("integer-step") is None
    elif row["InlineIgnore"] == "scoped_other":
        assert cmp_site.ignore_for("comparison-operator") is None
        assert cmp_site.ignore_for("integer-step") == "other"
    elif row["InlineIgnore"] == "multi_scoped":
        assert cmp_site.ignore_for("comparison-operator") == "multi"
        assert cmp_site.ignore_for("integer-step") == "multi"

    if row["MessageLiteral"] in {"raise_arg", "logger_arg", "assert_msg"}:
        assert any(s.message_literal for s in sites)
        msg_edits = [e for s in sites for e in proposals(s) if e.rule == "string-literal"]
        if row["ExcludeMessages"] == "true":
            kept = [e for e in msg_edits if not e.message_literal]
            assert len(kept) < len(msg_edits)
    elif row["MessageLiteral"] == "business_str":
        biz = next(s for s in sites if s.expression == "'biz'")
        assert not biz.message_literal

    # Checkpoint state check
    if row["CheckpointState"] != "none":
        cp = tmp_path / "cp.jsonl"
        with Checkpoint(cp, "id-1") as j:
            j.store("e1", {"status": "killed"})
        if row["CheckpointState"] == "match":
            with Checkpoint(cp, "id-1") as j:
                assert j.records == {"e1": {"status": "killed"}}
                assert not j.reset
        elif row["CheckpointState"] == "mismatch_fail":
            with pytest.raises(ValueError, match="identity changed"):
                with Checkpoint(cp, "id-2"):
                    pass
        elif row["CheckpointState"] == "mismatch_reset":
            with Checkpoint(cp, "id-2", reset_on_mismatch=True) as j:
                assert j.reset and j.records == {}

    # Kill grace CLI validation check
    parser = analysis_parser()
    grace_arg = {"default": [], "zero": ["--kill-grace", "0"], "custom": ["--kill-grace", "5"]}[
        row["KillGrace"]
    ]
    opts = parser.parse_intermixed_args(grace_arg)
    assert 0 <= opts.kill_grace <= 86_400
