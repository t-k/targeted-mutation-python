"""Tests for v0.7.0 cross-TMT v0.11.1 dogfooding improvements."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from targeted_mutation_python.campaign import Campaign, Options, Report, Result
from targeted_mutation_python.cli import load_killed_ids, main, resolve_explain_entry
from targeted_mutation_python.model import Edit
from targeted_mutation_python.report import _sarif_uri, counts, render, sarif
from targeted_mutation_python.scope import select


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def _sample_edit(
    *,
    edit_id: str = "1234567890abcdef1234567890abcdef",
    path: str = "src/app.py",
    line: int = 2,
    column: int = 12,
    rule: str = "comparison-operator",
    expression: str = "x >= 5",
    replacement: str = "(x > 5)",
    likely_equivalent: dict | None = None,
) -> Edit:
    return Edit(
        id=edit_id,
        path=path,
        line=line,
        column=column,
        end_line=line,
        end_column=column + len(expression),
        start=0,
        end=len(expression),
        expression=expression,
        replacement=replacement,
        rule=rule,
        likely_equivalent=likely_equivalent,
    )


# ---------------------------------------------------------------------------
# DF70-1: SARIF URI segment encoding and path validation
# ---------------------------------------------------------------------------


def test_sarif_uri_encodes_special_chars_and_rejects_unsafe_paths(tmp_path: Path):
    assert _sarif_uri("src/transfer #1.py") == "src/transfer%20%231.py"
    assert _sarif_uri("src/a%20b?v=1.py") == "src/a%2520b%3Fv%3D1.py"
    assert _sarif_uri("src/日本語.py") == "src/%E6%97%A5%E6%9C%AC%E8%AA%9E.py"

    for bad in (
        "",
        "/etc/passwd",
        "//server/share/a.py",
        "C:/repo/a.py",
        "c:a.py",
        "src\\a.py",
        "../outside.py",
        "src/../a.py",
        "./src/a.py",
        "src//a.py",
        "src/a\x00.py",
    ):
        with pytest.raises(ValueError, match="invalid relative SARIF path"):
            _sarif_uri(bad)

    edit = _sample_edit(path="src/transfer #1.py")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "transfer #1.py").write_text("x = 1\n", encoding="utf-8")
    out = sarif(Report(results=[Result(edit, "input-gap", "observed")]), tmp_path)
    uri = out["runs"][0]["results"][0]["locations"][0]["physicalLocation"][
        "artifactLocation"
    ]["uri"]
    assert uri == "src/transfer%20%231.py"


# ---------------------------------------------------------------------------
# DF70-2: Full stable ID in text/Markdown & explain location lookup
# ---------------------------------------------------------------------------


def test_text_and_markdown_include_full_stable_id_and_explain_supports_location(
    tmp_path: Path, capsys
):
    e1 = _sample_edit(
        edit_id="aaaa1111bbbb2222cccc3333dddd4444",
        path="src/app.py",
        line=10,
        column=12,
        rule="comparison-operator",
        replacement="(x > 5)",
    )
    e2 = _sample_edit(
        edit_id="aaaa1111eeee5555ffff666677778888",
        path="src/app.py",
        line=10,
        column=20,
        rule="arithmetic-operator",
        expression="a + b",
        replacement="(a - b)",
    )
    rep = Report(
        results=[
            Result(e1, "input-gap", "observed"),
            Result(e2, "source-survivor", "source-replay"),
        ],
        sites=2,
        tests=1,
    )
    text_out = render(rep, "text", tmp_path)
    assert f"[{e1.id}]" in text_out
    assert f"[{e2.id}]" in text_out
    md_out = render(rep, "markdown", tmp_path)
    assert f"`{e1.id}`" in md_out
    assert f"`{e2.id}`" in md_out

    json_file = tmp_path / "report.json"
    json_file.write_text(render(rep, "json", tmp_path), encoding="utf-8")

    # Location lookup with file:line:col (and ./ or \ normalization)
    assert main(["explain", "./src/app.py:10:12", "--from", str(json_file)]) == 0
    out1 = capsys.readouterr().out
    assert e1.id in out1

    assert main(["explain", "src\\app.py:10:20", "--from", str(json_file)]) == 0
    out2 = capsys.readouterr().out
    assert e2.id in out2

    # Ambiguous file:line lists both candidates with ID, rule, location, status
    assert main(["explain", "src/app.py:10", "--from", str(json_file)]) == 1
    err = capsys.readouterr().err
    assert "ambiguous location" in err
    assert e1.id[:16] in err
    assert e2.id[:16] in err
    assert "comparison-operator" in err
    assert "arithmetic-operator" in err

    # Ambiguous ID prefix also includes rule and location details
    with pytest.raises(ValueError) as exc_info:
        resolve_explain_entry(json.loads(json_file.read_text())["results"], "aaaa1111")
    assert "comparison-operator @ src/app.py:10:12" in str(exc_info.value)


# ---------------------------------------------------------------------------
# DF70-3: --skip-killed-from file_digests validation & --audit bypass
# ---------------------------------------------------------------------------


def test_skip_killed_from_verifies_file_digests_and_audit_bypasses(
    tmp_path: Path, capsys
):
    _write_files(
        tmp_path,
        {
            "src/app.py": "def f(x):\n    return x >= 5\n",
            "tests/test_app.py": "from app import f\ndef test_f():\n    assert f(5)\n",
        },
    )
    prior_json = tmp_path / "prior.json"
    prior_jsonl = tmp_path / "prior.jsonl"
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--format",
                "json",
                "--output",
                str(prior_json),
            ]
        )
        == 2
    )
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--format",
                "jsonl",
                "--output",
                str(prior_jsonl),
            ]
        )
        == 2
    )
    prior_data = json.loads(prior_json.read_text(encoding="utf-8"))
    assert "src/app.py" in prior_data.get("file_digests", {})
    killed_ids = [r["id"] for r in prior_data["results"] if r["status"] == "killed"]
    assert killed_ids

    # Matching digest -> skipped
    assert load_killed_ids([prior_json], root=tmp_path) == frozenset(killed_ids)
    assert load_killed_ids([prior_jsonl], root=tmp_path) == frozenset(killed_ids)

    # --audit bypasses --skip-killed-from
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--skip-killed-from",
                str(prior_json),
                "--audit",
                "--format",
                "json",
            ]
        )
        == 2
    )
    audit_payload = json.loads(capsys.readouterr().out)
    assert audit_payload["counts"].get("skipped_killed", 0) == 0
    assert set(killed_ids).issubset({r["id"] for r in audit_payload["results"]})

    # Missing file_digests when root is provided -> stale, rejected safely with stderr warning
    no_digest = tmp_path / "no_digest.json"
    stripped = dict(prior_data)
    stripped.pop("file_digests", None)
    no_digest.write_text(json.dumps(stripped), encoding="utf-8")
    assert load_killed_ids([no_digest], root=tmp_path) == frozenset()
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--list",
                "--skip-killed-from",
                str(no_digest),
            ]
        )
        == 0
    )
    assert "missing file_digests" in capsys.readouterr().err

    # --audit bypasses missing/unreadable --skip-killed-from files entirely
    missing_prior = tmp_path / "does-not-exist.json"
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--list",
                "--skip-killed-from",
                str(missing_prior),
            ]
        )
        == 1
    )
    _ = capsys.readouterr()
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--list",
                "--audit",
                "--skip-killed-from",
                str(missing_prior),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()

    # Source file modified -> stale prior report ignored, mutations re-evaluated
    (tmp_path / "src/app.py").write_text(
        "# comment changed\ndef f(x):\n    return x >= 5\n", encoding="utf-8"
    )
    assert load_killed_ids([prior_json], root=tmp_path) == frozenset()
    assert load_killed_ids([prior_jsonl], root=tmp_path) == frozenset()


def test_file_digests_captured_from_snapshot_not_post_run_working_tree(
    tmp_path: Path, monkeypatch
):
    _write_files(
        tmp_path,
        {
            "src/app.py": "def f(x):\n    return x >= 5\n",
            "tests/test_app.py": (
                "from app import f\n"
                "def test_all():\n"
                "    assert f(5)\n"
                "    assert not f(4)\n"
            ),
        },
    )
    original_src = tmp_path / "src/app.py"
    from targeted_mutation_python.workspace import Workspace

    real_prepare = Workspace.prepare

    def _mutate_host_after_snapshot(self):
        real_prepare(self)
        # Mutate the host working tree AFTER the snapshot is taken
        original_src.write_text(
            "# edited during campaign\ndef f(x):\n    return x >= 5\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(Workspace, "prepare", _mutate_host_after_snapshot)
    sel = select(tmp_path, ["src/app.py"], [], None, ())
    rep = Campaign(tmp_path, sel, Options()).run()
    prior_file = tmp_path / "prior.json"
    prior_file.write_text(render(rep, "json", tmp_path), encoding="utf-8")
    # Host file now differs from snapshot digest -> must NOT skip on next run
    assert load_killed_ids([prior_file], root=tmp_path) == frozenset()


def test_empty_precomputed_file_digests_does_not_fallback_to_working_tree(tmp_path: Path):
    _write_files(tmp_path, {"src/app.py": "def f(x):\n    return x >= 5\n"})
    rep = Report(
        results=[Result(_sample_edit(path="src/app.py"), "killed", "replayed")],
        file_digests={},
    )
    json_payload = json.loads(render(rep, "json", tmp_path))
    assert "file_digests" not in json_payload
    jsonl_lines = [
        json.loads(line) for line in render(rep, "jsonl", tmp_path).splitlines()
    ]
    assert "file_digests" not in jsonl_lines[-1]


def test_audit_bypasses_symlink_loop_in_skip_killed_from(tmp_path: Path, capsys):
    _write_files(
        tmp_path,
        {
            "src/app.py": "def f(x):\n    return x >= 5\n",
            "tests/test_app.py": "from app import f\ndef test_f():\n    assert f(5)\n",
        },
    )
    loop_a = tmp_path / "loop_a.json"
    loop_b = tmp_path / "loop_b.json"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    # Without --audit: symlink loop fails with exit 1
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--list",
                "--skip-killed-from",
                str(loop_a),
            ]
        )
        == 1
    )
    _ = capsys.readouterr()

    # With --audit: skips resolve() and succeeds
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--list",
                "--audit",
                "--skip-killed-from",
                str(loop_a),
            ]
        )
        == 0
    )
    _ = capsys.readouterr()


def test_sarif_validates_path_before_loading_source(tmp_path: Path, monkeypatch):
    from targeted_mutation_python import report as report_mod

    called = False

    def _boom(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("load_source should not be called for invalid SARIF path")

    monkeypatch.setattr(report_mod, "load_source", _boom)
    bad_edit = _sample_edit(path="../escape.py")
    with pytest.raises(ValueError, match="invalid relative SARIF path"):
        sarif(Report(results=[Result(bad_edit, "input-gap", "observed")]), tmp_path)
    assert not called


def test_list_zero_static_candidates_still_reports_dynamic_edits_possible(
    tmp_path: Path, capsys
):
    _write_files(
        tmp_path,
        {
            "src/app.py": "def f(x):\n    return x >= 10\n",
            "tests/test_app.py": "from app import f\ndef test_f():\n    assert f(10)\n",
        },
    )
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--list",
                "--exclude-rule",
                "comparison-operator",
                "--format",
                "json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["results"] == []
    assert payload["dynamic_edits_possible"] is True

    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--list",
                "--exclude-rule",
                "comparison-operator",
                "--format",
                "text",
            ]
        )
        == 0
    )
    assert "static seed edits" in capsys.readouterr().out

    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--list",
                "--exclude-rule",
                "comparison-operator",
                "--format",
                "markdown",
            ]
        )
        == 0
    )
    assert "static seed edits" in capsys.readouterr().out


def test_sample_prior_killed_forces_replay_under_deterministic(
    tmp_path: Path, capsys
):
    _write_files(
        tmp_path,
        {
            "src/app.py": "def f(x):\n    return x >= 5\n",
            "tests/test_app.py": (
                "from app import f\n"
                "def test_all():\n"
                "    assert f(5)\n"
                "    assert not f(4)\n"
            ),
        },
    )
    prior_json = tmp_path / "prior.json"
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--format",
                "json",
                "--output",
                str(prior_json),
            ]
        )
        == 0
    )
    # Remove the test that distinguishes the boundary so --deterministic would
    # normally prune it; sampled prior-killed must still actually replay it.
    (tmp_path / "tests/test_app.py").write_text(
        "from app import f\ndef test_weak():\n    assert f(10)\n",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--deterministic",
                "--exclude-rule",
                "comparison-threshold",
                "--exclude-rule",
                "comparison-margin",
                "--skip-killed-from",
                str(prior_json),
                "--sample-prior-killed",
                "1",
                "--format",
                "json",
            ]
        )
        in (0, 2)
    )
    p = json.loads(capsys.readouterr().out)
    assert p["counts"]["sampled_prior_killed"] == 1
    assert p["counts"]["candidates"] == 1
    assert p["counts"]["mutation_replays"] + p["counts"]["source_runs"] == 1
    assert p["counts"]["avoided"] == 0
    assert p["results"][0]["evidence"] in {"replayed", "source-replay"}


# ---------------------------------------------------------------------------
# DF70-4: --sample-prior-killed N (deterministic, bypasses prior + checkpoint)
# ---------------------------------------------------------------------------


def test_sample_prior_killed_reruns_deterministically_and_bypasses_checkpoint(
    tmp_path: Path, capsys
):
    _write_files(
        tmp_path,
        {
            "src/app.py": (
                "def f(x, y):\n"
                "    return (x >= 5) and (y >= 10)\n"
            ),
            "tests/test_app.py": (
                "from app import f\n"
                "def test_all():\n"
                "    assert f(5, 10)\n"
                "    assert not f(4, 10)\n"
                "    assert not f(5, 9)\n"
            ),
        },
    )
    prior_json = tmp_path / "prior.json"
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--format",
                "json",
                "--output",
                str(prior_json),
            ]
        )
        == 0
    )
    prior_data = json.loads(prior_json.read_text(encoding="utf-8"))
    total_killed = sum(1 for r in prior_data["results"] if r["status"] == "killed")
    assert total_killed >= 2

    ckpt = tmp_path / "run.ckpt"
    # Run 1 with --sample-prior-killed 1 and checkpoint
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--skip-killed-from",
                str(prior_json),
                "--sample-prior-killed",
                "1",
                "--checkpoint",
                str(ckpt),
                "--format",
                "json",
            ]
        )
        == 0
    )
    p1 = json.loads(capsys.readouterr().out)
    assert p1["counts"]["candidates"] == 1
    assert p1["counts"]["sampled_prior_killed"] == 1
    assert p1["counts"]["skipped_killed"] == total_killed - 1
    assert p1["counts"]["resumed"] == 0
    sampled_id_1 = p1["results"][0]["id"]

    # Run 2 with same args + same checkpoint -> deterministic same ID AND re-executed (resumed == 0)
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--skip-killed-from",
                str(prior_json),
                "--sample-prior-killed",
                "1",
                "--checkpoint",
                str(ckpt),
                "--format",
                "json",
            ]
        )
        == 0
    )
    p2 = json.loads(capsys.readouterr().out)
    assert p2["results"][0]["id"] == sampled_id_1
    assert p2["counts"]["resumed"] == 0

    # Negative value rejected
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--sample-prior-killed",
                "-1",
            ]
        )
        == 1
    )
    _ = capsys.readouterr()


# ---------------------------------------------------------------------------
# DF70-5: likely-equivalent distinct tally & --ignore-likely-equivalent
# ---------------------------------------------------------------------------


def test_likely_equivalent_tally_and_ignore_flag_never_ignores_weakened(
    tmp_path: Path, capsys
):
    eq_edit = _sample_edit(
        edit_id="1111" * 8,
        likely_equivalent={
            "reason": "zero-difference boundary",
            "ignore_hint": "# tmt:ignore[comparison-operator@12:<] equivalent boundary",
        },
    )
    normal_edit = _sample_edit(edit_id="2222" * 8, line=4)

    # Default strict mode: exit 2, distinct tally shown
    rep_strict = Report(
        results=[Result(eq_edit, "input-gap", "observed")],
        sites=1,
        tests=1,
        ignore_likely_equivalent=False,
    )
    assert rep_strict.exit_code == 2
    assert counts(rep_strict)["likely_equivalent"] == 1
    assert "1 survived (1 likely-equivalent)" in render(rep_strict, "text", tmp_path)
    assert "| Likely equivalent | 1 |" in render(rep_strict, "markdown", tmp_path)

    # --ignore-likely-equivalent: exit 0 when only likely-equivalent gap exists
    rep_ignored = Report(
        results=[Result(eq_edit, "input-gap", "observed")],
        sites=1,
        tests=1,
        ignore_likely_equivalent=True,
    )
    assert rep_ignored.exit_code == 0

    # Never ignores weakened-test even if likely_equivalent is set
    rep_weakened = Report(
        results=[Result(eq_edit, "weakened-test", "previous-tests")],
        sites=1,
        tests=1,
        ignore_likely_equivalent=True,
    )
    assert rep_weakened.exit_code == 2

    # Non-equivalent gap still exits 2
    rep_mixed = Report(
        results=[
            Result(eq_edit, "input-gap", "observed"),
            Result(normal_edit, "assertion-gap", "replayed"),
        ],
        sites=2,
        tests=1,
        ignore_likely_equivalent=True,
    )
    assert rep_mixed.exit_code == 2

    # End-to-end CLI with real zero-difference boundary
    _write_files(
        tmp_path,
        {
            "src/calc.py": "def diff(a, b):\n    if a <= b:\n        return 0\n    return a - b\n",
            "tests/test_calc.py": (
                "from calc import diff\n"
                "def test_diff():\n"
                "    assert diff(1, 5) == 0\n"
                "    assert diff(5, 5) == 0\n"
                "    assert diff(10, 5) == 5\n"
            ),
        },
    )
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--exclude-rule",
                "comparison-threshold",
                "--exclude-rule",
                "comparison-margin",
            ]
        )
        == 2
    )
    assert "likely-equivalent)" in capsys.readouterr().out
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--exclude-rule",
                "comparison-threshold",
                "--exclude-rule",
                "comparison-margin",
                "--ignore-likely-equivalent",
            ]
        )
        == 0
    )
    _ = capsys.readouterr()


# ---------------------------------------------------------------------------
# DF70-6: Checkpoint resumed count in text and Markdown summaries
# ---------------------------------------------------------------------------


def test_checkpoint_resumed_shown_in_text_and_markdown(tmp_path: Path):
    edit = _sample_edit()
    rep = Report(
        results=[Result(edit, "killed", "replayed")],
        sites=1,
        tests=2,
        resumed=1,
    )
    text_out = render(rep, "text", tmp_path)
    assert "1 resumed from checkpoint" in text_out
    md_out = render(rep, "markdown", tmp_path)
    assert "| Resumed (checkpoint) | 1 |" in md_out


# ---------------------------------------------------------------------------
# DF70-7: Shard x --exclude-rule & --list static seed disclosure
# ---------------------------------------------------------------------------


def test_shard_with_exclude_rule_preserves_derived_edits_and_list_marks_static_seed(
    tmp_path: Path, capsys
):
    _write_files(
        tmp_path,
        {
            "src/app.py": "def f(x):\n    return x >= 10\n",
            "tests/test_app.py": (
                "from app import f\n"
                "def test_f():\n"
                "    assert f(20)\n"
                "    assert not f(0)\n"
            ),
        },
    )
    # --list marks dynamic_edits_possible in JSON, text, and markdown
    assert main(["analyze", "--root", str(tmp_path), "--list", "--format", "json"]) == 0
    list_json = json.loads(capsys.readouterr().out)
    assert list_json["dynamic_edits_possible"] is True

    assert main(["analyze", "--root", str(tmp_path), "--list", "--format", "text"]) == 0
    assert "static seed edits" in capsys.readouterr().out

    assert (
        main(["analyze", "--root", str(tmp_path), "--list", "--format", "markdown"])
        == 0
    )
    assert "static seed edits" in capsys.readouterr().out

    # --exclude-rule comparison-operator x --shard 0/2 & 1/2:
    # derived comparison-threshold edits must appear in union across shards (exactly once each)
    seen_threshold_ids: list[str] = []
    for shard in ("0/2", "1/2"):
        code = main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--exclude-rule",
                "comparison-operator",
                "--shard",
                shard,
                "--format",
                "json",
            ]
        )
        assert code in (0, 2)
        payload = json.loads(capsys.readouterr().out)
        for item in payload["results"]:
            assert item["rule"] != "comparison-operator"
            if item["rule"] == "comparison-threshold":
                seen_threshold_ids.append(item["id"])
    assert len(seen_threshold_ids) >= 1
    assert len(seen_threshold_ids) == len(set(seen_threshold_ids))


# ---------------------------------------------------------------------------
# DF70-8: --markdown-summary compact PR report & format conflict validation
# ---------------------------------------------------------------------------


def test_markdown_summary_renders_collapsible_details_and_rejects_format_conflict(
    tmp_path: Path, capsys
):
    _write_files(
        tmp_path,
        {
            "src/app.py": "def f(x):\n    return x >= 5\n",
            "tests/test_app.py": "from app import f\ndef test_f():\n    assert f(5)\n",
        },
    )
    assert (
        main(["analyze", "--root", str(tmp_path), "--markdown-summary"]) == 2
    )
    out = capsys.readouterr().out
    assert "# Targeted Mutation Report" in out
    assert "<details><summary>Files (1)</summary>" in out
    assert "<details><summary>Findings (" in out
    assert "</details>" in out

    # Explicit non-markdown format conflicts with --markdown-summary
    assert (
        main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--format",
                "json",
                "--markdown-summary",
            ]
        )
        == 1
    )
    assert "--markdown-summary can only be used with --format markdown" in capsys.readouterr().err

    # [tool.tmt] markdown_summary = true works cleanly
    (tmp_path / "pyproject.toml").write_text(
        "[tool.tmt]\nmarkdown_summary = true\n", encoding="utf-8"
    )
    assert main(["analyze", "--root", str(tmp_path)]) == 2
    assert "<details><summary>Files (1)</summary>" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# PICT combinatorial matrix for v0.7.0
# ---------------------------------------------------------------------------


def _load_pict_rows() -> list[tuple[str, str, str]]:
    tsv = (
        Path(__file__).resolve().parent.parent
        / "verification"
        / "pict"
        / "v070-dogfood.tsv"
    )
    with tsv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return [(row["Feature"], row["InputShape"], row["Outcome"]) for row in reader]


@pytest.mark.parametrize(("feature", "input_shape", "outcome"), _load_pict_rows())
def test_v070_pict_matrix(
    feature: str, input_shape: str, outcome: str, tmp_path: Path, capsys
):
    if feature == "sarif_uri":
        if outcome == "ok":
            assert _sarif_uri("src/a b#1.py") == "src/a%20b%231.py"
        else:
            with pytest.raises(ValueError):
                _sarif_uri("../escape.py" if input_shape != "normal" else "/abs.py")
    elif feature == "explain_loc":
        entries = [
            {
                "id": "abcd1111" * 4,
                "path": "src/a.py",
                "line": 5,
                "column": 10,
                "rule": "comparison-operator",
                "status": "input-gap",
            },
            {
                "id": "abcd2222" * 4,
                "path": "src/a.py",
                "line": 5,
                "column": 18,
                "rule": "arithmetic-operator",
                "status": "source-survivor",
            },
        ]
        if outcome == "ok":
            found = resolve_explain_entry(entries, "./src/a.py:5:10")
            assert found["id"] == entries[0]["id"]
        else:
            with pytest.raises(ValueError):
                resolve_explain_entry(entries, "src/a.py:5")
    elif feature == "prior_digest":
        _write_files(tmp_path, {"src/a.py": "x = 1\n"})
        rep_file = tmp_path / "prior.json"
        rep = Report(results=[Result(_sample_edit(path="src/a.py"), "killed", "replayed")])
        rep_file.write_text(render(rep, "json", tmp_path), encoding="utf-8")
        if input_shape == "normal":
            assert len(load_killed_ids([rep_file], root=tmp_path)) == 1
        elif input_shape == "edge_stale_or_invalid":
            (tmp_path / "src/a.py").write_text("x = 2\n", encoding="utf-8")
            assert load_killed_ids([rep_file], root=tmp_path) == frozenset()
        else:
            _write_files(tmp_path, {"src/a.py": "def f(x):\n    return x >= 5\n"})
            sel = select(tmp_path, ["src/a.py"], [], None, ())
            base_list = Campaign(tmp_path, sel, Options()).list()
            real_id = base_list.results[0].edit.id
            without_audit = Campaign(
                tmp_path,
                sel,
                Options(audit=False, skip_killed_ids=frozenset({real_id})),
            ).list()
            with_audit = Campaign(
                tmp_path,
                sel,
                Options(audit=True, skip_killed_ids=frozenset({real_id})),
            ).list()
            assert without_audit.skipped_killed == 1
            assert with_audit.skipped_killed == 0
            assert real_id in {r.edit.id for r in with_audit.results}
    elif feature == "sample_prior":
        if outcome == "error_or_rejected":
            assert main(["analyze", "--root", str(tmp_path), "--sample-prior-killed", "-2"]) == 1
            _ = capsys.readouterr()
        else:
            _write_files(tmp_path, {"src/a.py": "def f(x):\n    return x >= 5\n"})
            sel = select(tmp_path, ["src/a.py"], [], None, ())
            base_list = Campaign(tmp_path, sel, Options()).list()
            all_ids = frozenset(r.edit.id for r in base_list.results)
            sampled = Campaign(
                tmp_path,
                sel,
                Options(skip_killed_ids=all_ids, sample_prior_killed=1),
            ).list()
            assert sampled.sampled_prior_killed == 1
            assert len(sampled.results) == 1
    elif feature == "ignore_likely_eq":
        eq = _sample_edit(
            likely_equivalent={"reason": "equiv", "ignore_hint": "# tmt:ignore eq"}
        )
        if input_shape == "edge_bypass_or_override":
            rep = Report(
                results=[Result(eq, "input-gap", "observed")],
                ignore_likely_equivalent=True,
            )
            assert rep.exit_code == 0
        else:
            rep = Report(
                results=[Result(eq, "input-gap", "observed")],
                ignore_likely_equivalent=False,
            )
            assert rep.exit_code == 2
            assert counts(rep)["likely_equivalent"] == 1
    elif feature == "checkpoint_summary":
        rep = Report(
            results=[Result(_sample_edit(), "killed", "replayed")],
            sites=1,
            tests=1,
            resumed=1,
        )
        assert "1 resumed from checkpoint" in render(rep, "text", tmp_path)
    elif feature == "list_shard":
        _write_files(tmp_path, {"src/a.py": "def f(x):\n    return x >= 5\n"})
        sel = select(tmp_path, ["src/a.py"], [], None, ())
        listed = Campaign(tmp_path, sel, Options()).list()
        assert listed.dynamic_edits_possible is True
        assert "static seed edits" in render(listed, "text", tmp_path)
    elif feature == "markdown_summary":
        if outcome == "error_or_rejected":
            assert (
                main(
                    [
                        "analyze",
                        "--root",
                        str(tmp_path),
                        "--format",
                        "sarif",
                        "--markdown-summary",
                    ]
                )
                == 1
            )
            _ = capsys.readouterr()
        else:
            rep = Report(
                results=[Result(_sample_edit(), "input-gap", "observed")],
                sites=1,
                tests=1,
            )
            out = render(rep, "markdown", tmp_path, markdown_summary=True)
            assert "<details><summary>Findings (1)</summary>" in out
