"""Regression and PICT matrix tests for v0.8.1 cross-TMT dogfooding fixes."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import Report, Result
from targeted_mutation_python.model import Bounds, Edit
from targeted_mutation_python.report import (
    render,
    render_explain,
    render_todo_tests,
    sarif,
)

PICT_TSV = (
    Path(__file__).resolve().parent.parent
    / "verification"
    / "pict"
    / "v081-dogfood.tsv"
)


def _pict_rows() -> list[dict[str, str]]:
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _write_project(
    root: Path,
    src_code: str,
    test_code: str,
    extra: dict[str, str] | None = None,
) -> None:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "src" / "app.py").write_text(src_code, encoding="utf-8")
    (root / "tests" / "test_app.py").write_text(test_code, encoding="utf-8")
    if extra:
        for rel, content in extra.items():
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")


_DEFAULT_BOUNDS = Bounds(10, 10)


def _sample_edit(
    *,
    edit_id: str = "abcd1234abcd1234abcd1234abcd1234",
    path: str = "src/app.py",
    line: int = 2,
    column: int | None = 12,
    end_line: int = 2,
    end_column: int | None = 22,
    rule: str = "comparison-operator",
    expression: str = "x >= 10",
    replacement: str = "x > 10",
    missing: int | None = 10,
    bounds: Bounds | None = _DEFAULT_BOUNDS,
) -> Edit:
    return Edit(
        id=edit_id,
        path=path,
        line=line,
        column=column,  # type: ignore[arg-type]
        end_line=end_line,
        end_column=end_column,  # type: ignore[arg-type]
        start=0,
        end=len(expression),
        expression=expression,
        replacement=replacement,
        rule=rule,
        missing=missing,
        bounds=bounds,
    )


# DF81-1: Baseline v2 metadata guard verification
@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("path", "src/other.py"),
        ("rule", "different-rule"),
        ("expression", "delay >= 30"),
        ("mutation", "weight < 2000"),
    ],
)
def test_baseline_v2_metadata_mismatch_does_not_suppress_and_warns(
    tmp_path, capsys, field, bad_value
):
    _write_project(
        tmp_path,
        "def heavy(weight):\n"
        "    return weight >= 2000\n",
        "from app import heavy\n\n"
        "def test_heavy():\n"
        "    assert heavy(2500)\n"
        "    assert not heavy(1000)\n",
    )
    baseline = tmp_path / "baseline.json"
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--write-baseline",
            str(baseline),
            "--format",
            "json",
        ]
    )
    assert code == 2
    capsys.readouterr()

    data = json.loads(baseline.read_text(encoding="utf-8"))
    assert data["schema"] == 2
    assert len(data["findings"]) >= 1
    # Tamper metadata on the first finding while keeping its ID intact
    data["findings"][0][field] = bad_value
    data["findings"][0]["reason"] = "stale reason"
    baseline.write_text(json.dumps(data, indent=2), encoding="utf-8")

    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--baseline",
            str(baseline),
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code2 == 2
    assert "baseline" in captured.err.lower()
    assert "mismatch" in captured.err.lower()
    payload = json.loads(captured.out)
    tampered_id = data["findings"][0]["id"]
    matching = [r for r in payload["results"] if r["id"] == tampered_id]
    assert len(matching) == 1
    assert "suppression" not in matching[0]


def test_baseline_v1_and_metadata_free_v2_remain_backward_compatible(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def heavy(weight):\n"
        "    return weight >= 2000\n",
        "from app import heavy\n\n"
        "def test_heavy():\n"
        "    assert heavy(2500)\n"
        "    assert not heavy(1000)\n",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--format",
            "json",
        ]
    )
    assert code == 2
    report = json.loads(capsys.readouterr().out)
    gap_ids = [r["id"] for r in report["results"] if r["status"] in {"input-gap", "assertion-gap"}]
    assert gap_ids

    # Schema 1 (bare string IDs)
    v1_path = tmp_path / "baseline-v1.json"
    v1_path.write_text(json.dumps({"schema": 1, "findings": gap_ids}), encoding="utf-8")
    code_v1 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--baseline",
            str(v1_path),
            "--format",
            "json",
        ]
    )
    capsys.readouterr()
    assert code_v1 == 0

    # Schema 2 with id + reason only (no metadata fields)
    v2_min = tmp_path / "baseline-v2-min.json"
    v2_min.write_text(
        json.dumps(
            {
                "schema": 2,
                "findings": [{"id": fid, "reason": "legacy"} for fid in gap_ids],
            }
        ),
        encoding="utf-8",
    )
    code_v2 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--baseline",
            str(v2_min),
            "--format",
            "json",
        ]
    )
    capsys.readouterr()
    assert code_v2 == 0


# DF81-2: Distinct comparisons and string literal whitespace are never conflated
def test_baseline_new_comparison_and_string_whitespace_not_suppressed(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def label(tag):\n"
        "    return tag == 'a b'\n",
        "from app import label\n\n"
        "def test_label():\n"
        "    label('other')\n",
    )
    baseline = tmp_path / "baseline.json"
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--write-baseline",
            str(baseline),
            "--format",
            "json",
        ]
    )
    assert code == 2
    capsys.readouterr()

    # Insert a new function at the top with a different comparison and a string with two spaces
    (tmp_path / "src" / "app.py").write_text(
        "def label_double(tag):\n"
        "    return tag == 'a  b'\n\n"
        "def label(tag):\n"
        "    return tag == 'a b'\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_app.py").write_text(
        "from app import label, label_double\n\n"
        "def test_label():\n"
        "    label('other')\n"
        "    label_double('other')\n",
        encoding="utf-8",
    )
    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--baseline",
            str(baseline),
            "--format",
            "json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code2 == 2
    unreported = [
        r
        for r in payload["results"]
        if r["status"] in {"input-gap", "assertion-gap"} and "suppression" not in r
    ]
    assert any("'a  b'" in r["expression"] for r in unreported)


def test_write_baseline_does_not_inherit_reason_from_mismatched_metadata(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def heavy(weight):\n"
        "    return weight >= 2000\n",
        "from app import heavy\n\n"
        "def test_heavy():\n"
        "    assert heavy(2500)\n"
        "    assert not heavy(1000)\n",
    )
    baseline = tmp_path / "baseline.json"
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--deterministic",
                "--write-baseline",
                str(baseline),
                "--format",
                "json",
            ]
        )
        == 2
    )
    capsys.readouterr()

    data = json.loads(baseline.read_text(encoding="utf-8"))
    data["findings"][0]["expression"] = "something_else >= 999"
    data["findings"][0]["reason"] = "must-not-carry-over"
    baseline.write_text(json.dumps(data, indent=2), encoding="utf-8")

    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--deterministic",
                "--baseline",
                str(baseline),
                "--write-baseline",
                str(baseline),
                "--format",
                "json",
            ]
        )
        == 2
    )
    capsys.readouterr()
    rewritten = json.loads(baseline.read_text(encoding="utf-8"))
    matching = [f for f in rewritten["findings"] if f["id"] == data["findings"][0]["id"]]
    assert len(matching) == 1
    assert matching[0]["reason"] == ""


# DF81-3: --sample-prior-killed preserves current verdict and reports prior_killed disagreement
def test_sample_prior_killed_reports_prior_killed_and_disagreement(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def check(x):\n"
        "    return x >= 10\n",
        "from app import check\n\n"
        "def test_strong():\n"
        "    assert check(10)\n"
        "    assert not check(9)\n",
    )
    prior_report = tmp_path / "unit-report.json"
    code1 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--format",
            "json",
            "--output",
            str(prior_report),
        ]
    )
    assert code1 == 0
    capsys.readouterr()

    # Now weaken the test so the previously killed mutation survives in the current runner
    (tmp_path / "tests" / "test_app.py").write_text(
        "from app import check\n\n"
        "def test_weak():\n"
        "    assert check(15)\n"
        "    assert not check(5)\n",
        encoding="utf-8",
    )
    code2 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--skip-killed-from",
            str(prior_report),
            "--sample-prior-killed",
            "1",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code2 == 2
    payload = json.loads(captured.out)
    assert payload["counts"]["sampled_prior_killed"] == 1
    sampled = [r for r in payload["results"] if "prior_killed" in r]
    assert len(sampled) == 1
    assert sampled[0]["status"] in {"input-gap", "assertion-gap"}
    assert sampled[0]["evidence"] != "prior-report"
    assert sampled[0]["prior_killed"] == {"status": "killed", "disagreed": True}

    # Check explain output includes disagreement
    explain_text = render_explain(sampled[0])
    assert "prior report: killed (disagreed with current runner)" in explain_text

    # Check text, markdown, and SARIF rendering
    code3 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--skip-killed-from",
            str(prior_report),
            "--sample-prior-killed",
            "1",
            "--format",
            "text",
        ]
    )
    text_out = capsys.readouterr().out
    assert code3 == 2
    assert "prior report: killed (disagreed with current runner)" in text_out

    code4 = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--skip-killed-from",
            str(prior_report),
            "--sample-prior-killed",
            "1",
            "--format",
            "sarif",
        ]
    )
    sarif_out = json.loads(capsys.readouterr().out)
    assert code4 == 2
    sarif_results = sarif_out["runs"][0]["results"]
    assert any(
        r["properties"].get("prior_killed") == {"status": "killed", "disagreed": True}
        for r in sarif_results
    )


# DF81-4: SARIF message/properties richness and missing column handling
def test_sarif_rich_message_properties_and_optional_columns(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def f(x):\n    return x >= 10\n", encoding="utf-8")

    edit_with_col = _sample_edit(column=12, end_column=19)
    res_with_col = Result(
        edit=edit_with_col,
        status="input-gap",
        evidence="observed",
        test="tests/test_app.py::test_f",
        witness={"status": "verified", "assertion": "assert f(10) is True"},
    )
    edit_no_col = _sample_edit(
        edit_id="ffff0000ffff0000ffff0000ffff0000",
        column=None,
        end_column=None,
    )
    res_no_col = Result(
        edit=edit_no_col,
        status="assertion-gap",
        evidence="replayed",
        test="tests/test_app.py::test_f",
    )
    report = Report(results=[res_with_col, res_no_col], sites=2, tests=1)

    sarif_doc = sarif(report, tmp_path)
    results = sarif_doc["runs"][0]["results"]
    assert len(results) == 2

    first = results[0]
    msg = first["message"]["text"]
    assert "x >= 10" in msg
    assert "x > 10" in msg
    assert "10" in msg
    assert "tests/test_app.py::test_f" in msg
    assert "assert f(10) is True" in msg
    props = first["properties"]
    assert props["id"] == edit_with_col.id
    assert props["status"] == "input-gap"
    assert props["evidence"] == "observed"
    assert props["distinguishing_input"] == "10"
    assert props["threshold_interval"] == {"lower": "10", "upper": "10"}
    assert props["test"] == "tests/test_app.py::test_f"
    assert props["witness"] == {"status": "verified", "assertion": "assert f(10) is True"}
    assert "ignore_hint" in props
    region0 = first["locations"][0]["physicalLocation"]["region"]
    assert region0["startColumn"] == 12
    assert region0["endColumn"] == 19

    # Missing column: omit startColumn/endColumn in SARIF and never emit ":None" in text/md/todo
    second = results[1]
    region1 = second["locations"][0]["physicalLocation"]["region"]
    assert "startColumn" not in region1
    assert "endColumn" not in region1

    text_out = render(report, "text", tmp_path)
    assert ":None" not in text_out
    assert "src/app.py:2 [" in text_out

    md_out = render(report, "markdown", tmp_path)
    assert ":None" not in md_out
    assert "`src/app.py:2`" in md_out

    todo_out, count = render_todo_tests(report)
    assert count == 2
    assert ":None" not in todo_out


# DF81-5: Empty non-source directory explicit targeting
def test_explicit_empty_non_source_directory_all_modes(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def heavy(weight):\n"
        "    return weight >= 2000\n",
        "from app import heavy\n\n"
        "def test_heavy():\n"
        "    assert heavy(2500)\n",
        extra={"notes/readme.txt": "not python\n"},
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    # Normal run on empty non-source dir: exit 0, no_sites/empty_reason, does NOT scan src/
    code_default = cli.main(
        ["analyze", "--root", str(tmp_path), "notes", "--format", "json"]
    )
    out_default = json.loads(capsys.readouterr().out)
    assert code_default == 0
    assert out_default["counts"]["sites"] == 0
    assert out_default["counts"]["tests"] == 0
    assert out_default["empty_reason"] == "no Python (.py) source files matched the selected scope"

    # --fail-on-empty on empty non-source dir: exit 1
    code_fail = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "notes",
            "--fail-on-empty",
            "--format",
            "json",
        ]
    )
    out_fail = json.loads(capsys.readouterr().out)
    assert code_fail == 1
    assert out_fail["empty_reason"] == "no Python (.py) source files matched the selected scope"

    # --since HEAD --undo-changes on empty non-source dir: early return without running pytest
    (tmp_path / "tests" / "test_app.py").write_text(
        "def test_broken():\n    assert False\n", encoding="utf-8"
    )
    code_undo = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "notes",
            "--since",
            "HEAD",
            "--undo-changes",
            "--format",
            "json",
        ]
    )
    out_undo = json.loads(capsys.readouterr().out)
    assert code_undo == 0
    assert out_undo["counts"]["tests"] == 0
    assert out_undo["empty_reason"] == "no Python (.py) source files matched the selected scope"


# DF81-6: Unified capabilities section and TODO finding ID traceability
def test_json_and_jsonl_include_capabilities_and_todo_includes_id(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def heavy(weight):\n"
        "    return weight >= 2000\n",
        "from app import heavy\n\n"
        "def test_heavy():\n"
        "    assert heavy(2500)\n"
        "    assert not heavy(1000)\n",
    )
    todo_file = tmp_path / "test_todos.py"
    code_json = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--format",
            "json",
            "--emit-todos",
            str(todo_file),
        ]
    )
    assert code_json == 2
    payload = json.loads(capsys.readouterr().out)
    caps = payload["capabilities"]
    assert isinstance(caps["tool_version"], str) and caps["tool_version"]
    assert caps["runner"] == "spawn"
    assert caps["profile"] == "targeted"
    assert caps["operand_recording"] is True
    assert caps["threshold_synthesis"] is True
    assert caps["reachability"] is True

    todo_text = todo_file.read_text(encoding="utf-8")
    first_gap_id = next(
        r["id"] for r in payload["results"] if r["status"] in {"input-gap", "assertion-gap"}
    )
    assert f"[{first_gap_id}]" in todo_text

    code_jsonl = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--source-only",
            "--format",
            "jsonl",
        ]
    )
    assert code_jsonl == 2
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    summary = rows[-1]
    assert summary["type"] == "summary"
    assert summary["capabilities"]["profile"] == "source-only"
    assert summary["capabilities"]["operand_recording"] is False
    assert summary["capabilities"]["threshold_synthesis"] is False
    assert summary["capabilities"]["reachability"] is True


# PICT combinatorial matrix coverage (53 generated combinations including all 17 seeds)
@pytest.mark.parametrize("row", _pict_rows())
def test_pict_v081_matrix(tmp_path, row):
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "app.py").write_text("def f(x):\n    return x >= 10\n", encoding="utf-8")

    empty_mode = row["EmptyDirMode"]
    fmt = row["ReportFormat"]

    if empty_mode != "normal_files":
        report = Report(
            results=[],
            sites=0,
            tests=0,
            empty_reason="no Python (.py) source files matched the selected scope",
            exit_code_override=1 if empty_mode == "empty_dir_fail_on_empty" else None,
        )
        rendered = render(report, fmt, tmp_path)
        if fmt == "json":
            data = json.loads(rendered)
            assert "capabilities" in data
            assert data["empty_reason"] == "no Python (.py) source files matched the selected scope"
            assert data["exit_code"] == (1 if empty_mode == "empty_dir_fail_on_empty" else 0)
        elif fmt == "jsonl":
            summary = json.loads(rendered.splitlines()[-1])
            assert "capabilities" in summary
        return

    col = 12 if row["ColumnState"] == "valid_1based" else None
    end_col = 19 if row["ColumnState"] == "valid_1based" else None
    edit = _sample_edit(column=col, end_column=end_col)

    prior_sample = row["PriorSample"]
    if prior_sample == "sampled_killed":
        status = "killed"
        prior_killed = {"status": "killed", "disagreed": False}
    elif prior_sample == "sampled_survived":
        status = "assertion-gap"
        prior_killed = {"status": "killed", "disagreed": True}
    else:
        status = "input-gap"
        prior_killed = None

    baseline_kind = row["BaselineEntry"]
    result = Result(
        edit=edit,
        status=status,
        evidence="replayed" if prior_sample != "none" else "observed",
        test="tests/test_app.py::test_f",
        prior_killed=prior_killed,
    )
    report = Report(
        results=[result],
        sites=1,
        tests=1,
        sampled_prior_killed=1 if prior_sample != "none" else 0,
    )

    if baseline_kind != "none":
        entry: dict = {"id": edit.id, "reason": "accepted"}
        if baseline_kind == "v1_id_only":
            entry = {"id": edit.id, "reason": ""}
        elif baseline_kind == "v2_match":
            entry.update(
                {
                    "path": edit.path,
                    "rule": edit.rule,
                    "expression": edit.expression,
                    "mutation": edit.replacement,
                }
            )
        elif baseline_kind == "v2_mismatch_expr":
            entry.update(
                {
                    "path": edit.path,
                    "rule": edit.rule,
                    "expression": "y >= 99",
                    "mutation": edit.replacement,
                }
            )
        elif baseline_kind == "v2_mismatch_rule":
            entry.update(
                {
                    "path": edit.path,
                    "rule": "comparison-threshold",
                    "expression": edit.expression,
                    "mutation": edit.replacement,
                }
            )
        elif baseline_kind == "v2_mismatch_path":
            entry.update(
                {
                    "path": "src/other.py",
                    "rule": edit.rule,
                    "expression": edit.expression,
                    "mutation": edit.replacement,
                }
            )
        elif baseline_kind == "v2_mismatch_mutation":
            entry.update(
                {
                    "path": edit.path,
                    "rule": edit.rule,
                    "expression": edit.expression,
                    "mutation": "x < 10",
                }
            )
        applied, warnings = cli.apply_baseline(report.results, {edit.id: entry})
        report.results = applied
        if baseline_kind.startswith("v2_mismatch_") and status != "killed":
            assert warnings
            assert report.results[0].suppression is None
        elif status != "killed":
            assert not warnings
            assert report.results[0].suppression is not None

    rendered = render(report, fmt, tmp_path)
    if fmt == "sarif":
        doc = json.loads(rendered)
        for item in doc["runs"][0]["results"]:
            region = item["locations"][0]["physicalLocation"]["region"]
            if col is None:
                assert "startColumn" not in region
                assert "endColumn" not in region
            else:
                assert region["startColumn"] == col
            if prior_sample == "sampled_survived":
                assert item["properties"]["prior_killed"] == {
                    "status": "killed",
                    "disagreed": True,
                }
    elif fmt == "json":
        doc = json.loads(rendered)
        assert "capabilities" in doc
        if prior_sample != "none":
            assert doc["results"][0]["prior_killed"] == prior_killed
    elif fmt == "jsonl":
        rows = [json.loads(line) for line in rendered.splitlines()]
        assert "capabilities" in rows[-1]
    elif fmt in {"text", "markdown"}:
        assert ":None" not in rendered
        if prior_sample == "sampled_survived" and not report.results[0].suppression:
            assert "prior report: killed (disagreed with current runner)" in rendered


# Round 1 review additions
def test_baseline_v2_tolerates_formatting_whitespace_and_rejects_conflicting_duplicates(
    tmp_path, capsys
):
    _write_project(
        tmp_path,
        "def heavy(weight):\n"
        "    return weight >= 2000\n",
        "from app import heavy\n\n"
        "def test_heavy():\n"
        "    assert heavy(2500)\n"
        "    assert not heavy(1000)\n",
    )
    baseline = tmp_path / "baseline.json"
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--deterministic",
                "--write-baseline",
                str(baseline),
                "--format",
                "json",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Add an approval reason and reformat source whitespace around operator
    data = json.loads(baseline.read_text(encoding="utf-8"))
    for item in data["findings"]:
        item["reason"] = "approved-threshold"
    baseline.write_text(json.dumps(data, indent=2), encoding="utf-8")

    (tmp_path / "src" / "app.py").write_text(
        "def heavy(weight):\n"
        "    return weight  >=  2000\n",
        encoding="utf-8",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--deterministic",
            "--baseline",
            str(baseline),
            "--write-baseline",
            str(baseline),
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    assert "mismatch" not in captured.err.lower()
    rewritten = json.loads(baseline.read_text(encoding="utf-8"))
    assert all(f["reason"] == "approved-threshold" for f in rewritten["findings"])

    # String literal whitespace difference must still mismatch
    assert cli._normalize_expr_whitespace("tag == 'a b'") != cli._normalize_expr_whitespace(
        "tag == 'a  b'"
    )
    assert cli._normalize_expr_whitespace("x >= 10") == cli._normalize_expr_whitespace(
        "x  >=  10"
    )

    # Conflicting duplicate IDs must be rejected regardless of order
    dup_a = {
        "schema": 2,
        "findings": [
            {"id": "dup1", "expression": "x >= 10", "reason": ""},
            {"id": "dup1", "expression": "y >= 20", "reason": "approved y"},
        ],
    }
    dup_path = tmp_path / "dup.json"
    dup_path.write_text(json.dumps(dup_a), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting duplicate"):
        cli.load_baseline_entries(dup_path)

    dup_b = {"schema": 2, "findings": list(reversed(dup_a["findings"]))}
    dup_path.write_text(json.dumps(dup_b), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting duplicate"):
        cli.load_baseline_entries(dup_path)


def test_prior_killed_unreached_is_shown_and_incomplete_is_inconclusive(tmp_path):
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "app.py").write_text("def f(x):\n    return x >= 10\n", encoding="utf-8")

    edit_u = _sample_edit(edit_id="11111111111111111111111111111111")
    res_unreached = Result(
        edit=edit_u,
        status="unreached",
        evidence="replayed",
        prior_killed={"status": "killed", "disagreed": True},
    )
    edit_e = _sample_edit(edit_id="22222222222222222222222222222222")
    res_error = Result(
        edit=edit_e,
        status="error",
        evidence="source-replay",
        detail="runner crashed",
        prior_killed={"status": "killed", "disagreed": False, "inconclusive": True},
    )
    report = Report(results=[res_unreached, res_error], sites=2, tests=1, sampled_prior_killed=2)

    text_out = render(report, "text", tmp_path)
    assert edit_u.id in text_out
    assert "UNREACHED" in text_out
    assert "prior report: killed (disagreed with current runner)" in text_out
    # Error result must NOT claim disagreement
    assert text_out.count("disagreed with current runner") == 1

    md_out = render(report, "markdown", tmp_path)
    assert edit_u.id in md_out
    assert md_out.count("disagreed with current runner") == 1

    sarif_doc = sarif(report, tmp_path)
    sarif_ids = {r["properties"]["id"] for r in sarif_doc["runs"][0]["results"]}
    assert edit_u.id in sarif_ids
    assert edit_e.id in sarif_ids
    err_entry = next(r for r in sarif_doc["runs"][0]["results"] if r["properties"]["id"] == edit_e.id)
    assert err_entry["properties"]["prior_killed"] == {
        "status": "killed",
        "disagreed": False,
        "inconclusive": True,
    }
    assert "disagreed with current runner" not in err_entry["message"]["text"]

    # explain renders inconclusive distinctly
    json_payload = json.loads(render(report, "json", tmp_path))
    err_json = next(r for r in json_payload["results"] if r["id"] == edit_e.id)
    explain_err = render_explain(err_json)
    assert "prior report: killed (inconclusive in current runner)" in explain_err
    assert "disagreed" not in explain_err


def test_sample_prior_killed_with_since_weakened_and_checkpoint_preserves_sampled_result(
    tmp_path, capsys
):
    _write_project(
        tmp_path,
        "def check(x):\n"
        "    return x >= 10\n",
        "from app import check\n\n"
        "def test_strong():\n"
        "    assert check(10)\n"
        "    assert not check(9)\n",
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    prior_report = tmp_path / "prior.json"
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--deterministic",
                "--format",
                "json",
                "--output",
                str(prior_report),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Modify only test file (still passes and kills the mutation) so --since triggers _weakened()
    (tmp_path / "tests" / "test_app.py").write_text(
        "from app import check\n\n"
        "def test_strong():\n"
        "    assert check(10) is True\n"
        "    assert check(9) is False\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "ckpt.jsonl"
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--since",
            "HEAD",
            "--deterministic",
            "--skip-killed-from",
            str(prior_report),
            "--sample-prior-killed",
            "1",
            "--checkpoint",
            str(ckpt),
            "--format",
            "json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["counts"]["sampled_prior_killed"] == 1
    sampled = [r for r in payload["results"] if "prior_killed" in r]
    assert len(sampled) == 1
    assert sampled[0]["status"] == "killed"
    assert sampled[0]["prior_killed"] == {"status": "killed", "disagreed": False}


def test_column_missing_explain_and_ignore_hint_parseable(tmp_path):
    from targeted_mutation_python.discovery import (
        format_ignore_hint,
        load_source,
        suppressions_detailed,
    )

    for bad_col in (None, 0):
        edit = _sample_edit(column=bad_col, end_column=bad_col)
        hint = format_ignore_hint(edit)
        assert "@None" not in hint
        assert "@0" not in hint
        assert hint.startswith("# tmt:ignore[comparison-operator")

        # Verify parser accepts the generated ignore hint without warnings
        src_file = tmp_path / f"sample_{bad_col}.py"
        src_file.write_text(f"def f(x):\n    return x >= 10  {hint}\n", encoding="utf-8")
        source = load_source(src_file, tmp_path)
        directives, all_directives = suppressions_detailed(source)
        assert len(all_directives) == 1
        assert all_directives[0].unknown_rules == ()
        assert all_directives[0].invalid_specs == ()
        assert 2 in directives

        # Verify render_explain does not emit :None or :0
        entry = {
            "id": edit.id,
            "path": edit.path,
            "line": edit.line,
            "column": bad_col,
            "rule": edit.rule,
            "evidence": "replayed",
            "expression": edit.expression,
            "mutation": edit.replacement,
            "status": "assertion-gap",
        }
        explained = render_explain(entry)
        assert ":None" not in explained
        assert ":0" not in explained
        assert "@None" not in explained
        assert "@0" not in explained
        assert "ASSERTION GAP src/app.py:2\n" in explained


def test_list_undo_changes_on_empty_non_source_dir_matches_run(tmp_path, capsys):
    _write_project(
        tmp_path,
        "def heavy(weight):\n"
        "    return weight >= 2000\n",
        "from app import heavy\n\n"
        "def test_heavy():\n"
        "    assert heavy(2500)\n",
        extra={"notes/readme.txt": "not python\n"},
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "notes",
            "--list",
            "--since",
            "HEAD",
            "--undo-changes",
            "--format",
            "json",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["empty_reason"] == "no Python (.py) source files matched the selected scope"


def test_capabilities_reports_effective_runner_on_forkserver_fallback(tmp_path):
    report = Report(
        results=[],
        runner="forkserver",
        forkserver_warning="unsupported platform",
    )
    payload = json.loads(render(report, "json", tmp_path))
    assert payload["capabilities"]["runner"] == "spawn"
    assert payload["capabilities"]["configured_runner"] == "forkserver"


# Round 2 review additions
def test_round2_baseline_block_indent_and_fstring_normalization():
    # Block boundary / indentation differences must remain distinct
    hunk_in = "if cond:\n    a()\n    b()\n"
    hunk_out = "if cond:\n    a()\nb()\n"
    assert cli._normalize_expr_whitespace(hunk_in) != cli._normalize_expr_whitespace(
        hunk_out
    )

    # f-string expression whitespace is normalized while literal whitespace is preserved
    assert cli._normalize_expr_whitespace('f"{x+1}" == s') == cli._normalize_expr_whitespace(
        'f"{x + 1}" == s'
    )
    assert cli._normalize_expr_whitespace('f"a {x}" == s') != cli._normalize_expr_whitespace(
        'f"a  {x}" == s'
    )


def test_round2_suppressed_unreached_disagreement_explain_form_and_runner_caps(tmp_path):
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "app.py").write_text("def f(x):\n    return x >= 10\n", encoding="utf-8")

    edit = _sample_edit(edit_id="33333333333333333333333333333333")
    res = Result(
        edit=edit,
        status="unreached",
        evidence="replayed",
        suppression="inline reason",
        prior_killed={"status": "killed", "disagreed": True},
    )
    report = Report(
        results=[res],
        sites=1,
        tests=1,
        runner="forkserver",
        forkserver_runs=0,
        source_runs=1,
    )
    assert edit.id in render(report, "text", tmp_path)
    assert edit.id in render(report, "markdown", tmp_path)
    sarif_doc = sarif(report, tmp_path)
    assert any(r["properties"]["id"] == edit.id for r in sarif_doc["runs"][0]["results"])

    # forkserver requested but all runs used spawn -> effective runner is spawn
    json_doc = json.loads(render(report, "json", tmp_path))
    assert json_doc["capabilities"]["runner"] == "spawn"
    assert json_doc["capabilities"]["configured_runner"] == "forkserver"

    # explain with invalid ignore_form characters (']' or ',') must omit the unsafe form
    explained = render_explain(
        {
            "id": edit.id,
            "path": edit.path,
            "line": edit.line,
            "column": None,
            "rule": "comparison-operator",
            "evidence": "replayed",
            "expression": "x >= y[0]",
            "mutation": "x > y[0]",
            "status": "assertion-gap",
            "ignore_form": "y[0]",
        }
    )
    assert "# tmt:ignore[comparison-operator] <reason>" in explained
    assert "y[0]]" not in explained


def test_round2_since_weakened_preserves_current_status_on_sampled_prior_killed(
    tmp_path, capsys
):
    _write_project(
        tmp_path,
        "def check(x):\n"
        "    return x >= 10\n",
        "from app import check\n\n"
        "def test_strong():\n"
        "    assert check(10)\n"
        "    assert not check(9)\n",
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    prior_report = tmp_path / "prior.json"
    assert (
        cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--deterministic",
                "--format",
                "json",
                "--output",
                str(prior_report),
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Weaken the test so the previously killed mutation survives now -> promoted to weakened-test
    (tmp_path / "tests" / "test_app.py").write_text(
        "from app import check\n\n"
        "def test_weak():\n"
        "    assert check(15)\n"
        "    assert not check(5)\n",
        encoding="utf-8",
    )
    code = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--since",
            "HEAD",
            "--deterministic",
            "--skip-killed-from",
            str(prior_report),
            "--sample-prior-killed",
            "1",
            "--format",
            "json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    sampled = [r for r in payload["results"] if "prior_killed" in r]
    assert len(sampled) == 1
    assert sampled[0]["status"] == "weakened-test"
    assert sampled[0]["prior_killed"]["disagreed"] is True
    assert sampled[0]["prior_killed"]["current_status"] in {"input-gap", "assertion-gap"}
    assert sampled[0]["prior_killed"]["current_evidence"] in {"observed", "replayed", "source-replay"}


def test_self_mutation_boundary_coverage_v081(tmp_path):
    from targeted_mutation_python.discovery import format_ignore_hint

    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "app.py").write_text("def f(x):\n    return x >= 10\n", encoding="utf-8")

    # Column boundary: 1 (valid lower bound) vs 0 (invalid)
    edit_col1 = _sample_edit(column=1, end_column=1)
    assert "@1" in format_ignore_hint(edit_col1)
    res_col1 = Result(edit=edit_col1, status="input-gap", evidence="observed")
    rep_col1 = Report(results=[res_col1], sites=1, tests=1)
    assert "src/app.py:2:1 [" in render(rep_col1, "text", tmp_path)
    reg_col1 = sarif(rep_col1, tmp_path)["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
    assert reg_col1["startColumn"] == 1
    assert reg_col1["endColumn"] == 1
    assert "INPUT GAP src/app.py:2:1\n" in render_explain(
        {
            "id": edit_col1.id,
            "path": edit_col1.path,
            "line": 2,
            "column": 1,
            "rule": edit_col1.rule,
            "evidence": "observed",
            "expression": edit_col1.expression,
            "mutation": edit_col1.replacement,
            "status": "input-gap",
        }
    )

    edit_col0 = _sample_edit(column=0, end_column=0)
    res_col0 = Result(edit=edit_col0, status="input-gap", evidence="observed")
    rep_col0 = Report(results=[res_col0], sites=1, tests=1)
    assert "src/app.py:2 [" in render(rep_col0, "text", tmp_path)
    reg_col0 = sarif(rep_col0, tmp_path)["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
    assert "startColumn" not in reg_col0
    assert "endColumn" not in reg_col0

    # SARIF comparison-margin vs comparison-operator wording
    edit_margin = _sample_edit(rule="comparison-margin", missing=3)
    msg_margin = sarif(
        Report(results=[Result(edit=edit_margin, status="input-gap", evidence="observed")]),
        tmp_path,
    )["runs"][0]["results"][0]["message"]["text"]
    assert "distinguishing operand margin: 3" in msg_margin
    msg_op = sarif(rep_col1, tmp_path)["runs"][0]["results"][0]["message"]["text"]
    assert "distinguishing left operand: 10" in msg_op

    # Capabilities runner/profile boundaries
    rep_idle_fork = Report(runner="forkserver", forkserver_runs=0, source_runs=0, probe_replays=0)
    caps_idle = json.loads(render(rep_idle_fork, "json", tmp_path))["capabilities"]
    assert caps_idle["runner"] == "forkserver"
    assert "configured_runner" not in caps_idle
    assert caps_idle["operand_recording"] is True

    rep_probe_only = Report(runner="forkserver", forkserver_runs=0, source_runs=0, probe_replays=1)
    caps_probe = json.loads(render(rep_probe_only, "json", tmp_path))["capabilities"]
    assert caps_probe["runner"] == "spawn"
    assert caps_probe["configured_runner"] == "forkserver"

    rep_src_only = Report(profile="source-only")
    assert json.loads(render(rep_src_only, "json", tmp_path))["capabilities"]["operand_recording"] is False
