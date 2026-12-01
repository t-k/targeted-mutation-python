"""Versioned text, JSON, JSONL and SARIF reports."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from urllib.parse import quote_from_bytes

from .campaign import GAPS, INCOMPLETE
from .discovery import format_ignore_hint, load_source
from .model import number_text
from .worker import pack

ESCAPES = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|(?:\x1b[P\]X^_]|[\x90\x98\x9d\x9e\x9f]).*?(?:\x07|\x1b\\|\x9c|$)"
    r"|\x1b[@-_]",
    re.DOTALL,
)


def clean(value):
    return "".join(
        " " if char in "\n\r\t" else char
        for char in ESCAPES.sub("", value)
        if char in "\n\r\t"
        or unicodedata.category(char) not in {"Cc", "Cf", "Zl", "Zp"}
    )


def clean_lines(value: str) -> list[str]:
    stripped = ESCAPES.sub("", value).replace("\r\n", "\n").replace("\r", "\n")
    return [
        "".join(
            " " if char == "\t" else char
            for char in line
            if char == "\t"
            or unicodedata.category(char) not in {"Cc", "Cf", "Zl", "Zp"}
        )
        for line in stripped.split("\n")
    ]


def counts(report):
    statuses = Counter(r.status for r in report.results)
    killed = statuses["killed"]
    survivors = [r for r in report.results if r.status in GAPS]
    suppressed = sum(bool(result.suppression) for result in survivors)
    result = {
        "sites": report.sites,
        "tests": report.tests,
        "candidates": len(report.results),
        "killed": killed,
        "survived": len(survivors),
        "mutants_run": killed + len(survivors),
        "unreached": statuses["unreached"],
        "incomplete": sum(statuses[status] for status in INCOMPLETE),
        "survivor_breakdown": {
            "reported": len(survivors) - suppressed,
            "suppressed": suppressed,
        },
        "mutation_replays": report.probe_replays,
        "source_runs": report.source_runs,
        "avoided": report.avoided,
        "audit_runs": report.audit_runs,
        "resumed": report.resumed,
        "graceful_timeouts": report.graceful_timeouts,
        "forced_kills": report.forced_kills,
    }

    if report.forkserver_runs:
        result["forkserver_runs"] = report.forkserver_runs
    if report.suppressed_killed:
        result["suppressed_killed"] = report.suppressed_killed
    if report.skipped_killed:
        result["skipped_killed"] = report.skipped_killed
    return result


def record(result):
    edit = result.edit
    result_json = {
        "id": edit.id,
        "path": edit.path,
        "line": edit.line,
        "column": edit.column,
        "end_line": edit.end_line,
        "end_column": edit.end_column,
        "rule": edit.rule,
        "expression": edit.expression,
        "mutation": edit.replacement,
        "status": result.status,
        "evidence": result.evidence,
    }
    if result.detail:
        result_json["detail"] = result.detail
    if result.suppression:
        result_json["suppression"] = result.suppression
    if result.test:
        result_json["test"] = result.test
    if edit.bounds is not None:
        result_json["threshold_interval"] = {
            "lower": number_text(edit.bounds.lower),
            "upper": number_text(edit.bounds.upper),
        }
    if edit.missing is not None:
        result_json["distinguishing_input"] = number_text(edit.missing)
    if result.observed_operands:
        result_json["operands"] = [
            pack(value) for value in result.observed_operands[:2]
        ]
    if result.witness is not None:
        result_json["witness"] = result.witness
    if edit.ignore_form:
        result_json["ignore_form"] = edit.ignore_form
    if edit.likely_equivalent is not None:
        result_json["likely_equivalent"] = edit.likely_equivalent
    if edit.added_only:
        result_json["added_only"] = True
    if result.status in GAPS:
        result_json["ignore_hint"] = format_ignore_hint(edit)
    return result_json


def sarif(report, root):
    rules = {}
    entries = []
    files = {}
    for result in report.results:
        if result.status not in GAPS | INCOMPLETE:
            continue
        if result.suppression and result.status not in INCOMPLETE:
            continue
        edit = result.edit
        rules.setdefault(edit.rule, {"id": edit.rule, "name": edit.rule})
        if edit.path not in files:
            try:
                files[edit.path] = load_source(root / edit.path, root).lines
            except (OSError, SyntaxError, UnicodeError):
                files[edit.path] = []
        lines = files[edit.path]

        def utf16(line, col, lines=lines):
            return (
                len(lines[line - 1][: col - 1].encode("utf-16-le")) // 2 + 1
                if 0 < line <= len(lines)
                else col
            )

        region = {
            "startLine": edit.line,
            "startColumn": utf16(edit.line, edit.column),
            "endLine": edit.end_line,
            "endColumn": utf16(edit.end_line, edit.end_column),
        }
        location = {
            "artifactLocation": {
                "uri": quote_from_bytes(
                    edit.path.encode("utf-8", errors="surrogateescape"), safe="/"
                ),
                "uriBaseId": "%SRCROOT%",
            },
            "region": region,
        }
        message = f"{result.status}: {edit.expression} → {edit.replacement}"
        if result.detail:
            message = f"{message} ({clean(result.detail)})"
        entries.append(
            {
                "ruleId": edit.rule,
                "level": "error" if result.status in INCOMPLETE else "warning",
                "message": {"text": message},
                "locations": [{"physicalLocation": location}],
                "partialFingerprints": {"targetedMutationId/v1": edit.id},
                "properties": {"status": result.status, "evidence": result.evidence},
            }
        )
    return {
        "$schema": "https://schemastore.azurewebsites.net/schemas/json/sarif-2.1.0-rtm.5.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "targeted-mutation-python",
                        "rules": list(rules.values()),
                    }
                },
                "invocations": [{"executionSuccessful": report.exit_code not in {3, 130}}],
                "columnKind": "utf16CodeUnits",
                "results": entries,
            }
        ],
    }


def _unloaded_files(report) -> dict[str, int]:
    """Return {path: count} for files where every result is unreached."""
    by_path: dict[str, list] = {}
    for result in report.results:
        by_path.setdefault(result.edit.path, []).append(result)
    unloaded: dict[str, int] = {}
    for path, items in by_path.items():
        if items and all(item.status == "unreached" for item in items):
            unloaded[path] = len(items)
    return unloaded


def _md_code(value: str) -> str:
    cleaned = clean(value)
    longest = max((len(m.group(0)) for m in re.finditer(r"`+", cleaned)), default=0)
    fence = "`" * (longest + 1)
    if cleaned.startswith("`") or cleaned.endswith("`") or (
        cleaned.startswith(" ") and cleaned.endswith(" ") and cleaned.strip()
    ):
        return f"{fence} {cleaned} {fence}"
    return f"{fence}{cleaned}{fence}"


def _md_table_code(value: str) -> str:
    return _md_code(value).replace("|", "\\|")


def _render_markdown(report, *, show_unreached=False, show_selected=False) -> str:
    summary = counts(report)
    lines = ["# Targeted Mutation Report", ""]
    if report.interrupted:
        lines.extend(
            [
                "> [!WARNING]",
                "> Analysis was interrupted; results are incomplete.",
                "",
            ]
        )
    if report.empty_reason:
        lines.extend(
            [
                "> [!NOTE]",
                f"> Skipped: {clean(report.empty_reason)}",
                "",
            ]
        )
    is_list = bool(report.results) and all(r.status == "listed" for r in report.results)
    lines.extend(
        [
            "## Summary",
            "",
            "| Metric | Count |",
            "| --- | ---: |",
            f"| Sites | {summary['sites']} |",
            f"| Tests | {summary['tests']} |",
            f"| Candidates | {summary['candidates']} |",
            f"| Killed | {summary['killed']} |",
            f"| Survived (reported) | {summary['survivor_breakdown']['reported']} |",
            f"| Survived (suppressed) | {summary['survivor_breakdown']['suppressed']} |",
            f"| Unreached | {summary['unreached']} |",
            f"| Incomplete | {summary['incomplete']} |",
            f"| Replays avoided | {summary['avoided']} |",
        ]
    )
    if summary.get("skipped_killed"):
        lines.append(f"| Skipped (prior report) | {summary['skipped_killed']} |")

    by_path: dict[str, Counter] = {}
    for result in report.results:
        by_path.setdefault(result.edit.path, Counter())[result.status] += 1
    if by_path:
        lines.extend(["", "## Files", ""])
        if is_list:
            lines.extend(["| File | Listed |", "| --- | ---: |"])
            for path, ctr in by_path.items():
                lines.append(f"| {_md_table_code(path)} | {ctr['listed']} |")
        else:
            lines.extend(
                [
                    "| File | Killed | Survived | Unreached | Incomplete |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for path, ctr in by_path.items():
                survived = sum(ctr[s] for s in GAPS)
                incomplete = sum(ctr[s] for s in INCOMPLETE)
                lines.append(
                    f"| {_md_table_code(path)} | {ctr['killed']} | {survived} "
                    f"| {ctr['unreached']} | {incomplete} |"
                )

    unloaded = _unloaded_files(report)
    if unloaded and not is_list:
        lines.extend(["", "## All mutations unreached", ""])
        for path, count in unloaded.items():
            lines.append(
                f"- {_md_code(path)} ({count} unreached edits; consider `--exclude`)"
            )

    shown = (
        GAPS
        | INCOMPLETE
        | {"listed"}
        | ({"unreached"} if show_unreached else set())
        | ({"killed", "unreached"} if show_selected else set())
    )
    visible = [
        result
        for result in report.results
        if result.status in shown
        and not (
            result.suppression and result.status not in INCOMPLETE and not show_selected
        )
    ]
    if visible:
        heading = "Listed Mutations" if is_list else "Findings"
        lines.extend(["", f"## {heading} ({len(visible)})", ""])
        for result in visible:
            edit = result.edit
            label = clean(result.status.upper().replace("-", " "))
            replacement_text = (
                "(removed: added-only hunk)"
                if edit.added_only
                else edit.replacement
            )
            lines.append(
                f"- **{label}** {_md_code(f'{edit.path}:{edit.line}:{edit.column}')} "
                f"({_md_code(edit.rule)}, {_md_code(edit.id[:12])})"
            )
            lines.append(
                f"  - {_md_code(edit.expression)} → {_md_code(replacement_text)} [{clean(result.evidence)}]"
            )
            if edit.missing is not None:
                operand = (
                    "operand margin"
                    if edit.rule == "comparison-margin"
                    else "left operand"
                )
                lines.append(
                    f"  - distinguishing {operand}: {_md_code(str(number_text(edit.missing)))}"
                )
            if edit.bounds:
                low = number_text(edit.bounds.lower) or "unbounded"
                high = number_text(edit.bounds.upper) or "unbounded"
                lines.append(
                    f"  - undistinguished interval: {_md_code(low)} through {_md_code(high)}"
                )
            if result.test:
                lines.append(f"  - observed in {_md_code(result.test)}")
            if result.witness:
                w = f"[{clean(str(result.witness['status']))}] {_md_code(str(result.witness['assertion']))}"
                if (
                    result.witness.get("detail")
                    and result.witness["status"] == "unverified"
                ):
                    w += f" ({clean(str(result.witness['detail']))})"
                lines.append(f"  - witness: {w}")
            if edit.likely_equivalent and result.status in GAPS:
                eq = edit.likely_equivalent
                lines.append(f"  - likely-equivalent: {clean(str(eq['reason']))}")
                if eq.get("counterexample"):
                    lines.append(
                        f"  - counterexample: {clean(str(eq['counterexample']))}"
                    )
                lines.append(f"  - suppress: {_md_code(str(eq['ignore_hint']))}")
            if result.detail:
                lines.append(f"  - detail: {clean(result.detail)}")
    return "\n".join(lines)


def render_explain(entry: dict) -> str:
    """Render a detailed explanation for a single JSON/JSONL result entry."""
    label = clean(str(entry.get("status", "unknown")).upper().replace("-", " "))
    path = clean(str(entry.get("path", "")))
    line = clean(str(entry.get("line", "?")))
    column = clean(str(entry.get("column", "?")))
    rule = clean(str(entry.get("rule", "")))
    evidence = clean(str(entry.get("evidence", "")))
    expr = clean(str(entry.get("expression", "")))
    replacement = (
        "(removed: added-only hunk)"
        if entry.get("added_only")
        else clean(str(entry.get("mutation", "")))
    )
    lines = [
        f"{label} {path}:{line}:{column}",
        f"  id: {clean(str(entry.get('id', '')))}",
        f"  rule: {rule}",
        f"  evidence: {evidence}",
        f"  change: {expr} → {replacement}",
    ]
    if entry.get("suppression"):
        lines.append(f"  suppression: {clean(str(entry['suppression']))}")
    if entry.get("test"):
        lines.append(f"  observed in: {clean(str(entry['test']))}")
    if entry.get("operands") is not None:
        lines.append(f"  observed operands: {clean(json.dumps(entry['operands']))}")
    if entry.get("distinguishing_input") is not None:
        lines.append(
            f"  distinguishing input: {clean(str(entry['distinguishing_input']))}"
        )
    if entry.get("threshold_interval") is not None:
        ti = entry["threshold_interval"]
        if not isinstance(ti, dict):
            raise ValueError("invalid report entry: threshold_interval must be an object")
        low = clean(str(ti.get("lower") or "unbounded"))
        high = clean(str(ti.get("upper") or "unbounded"))
        lines.append(f"  undistinguished interval: {low} through {high}")
    if entry.get("witness") is not None:
        w = entry["witness"]
        if not isinstance(w, dict):
            raise ValueError("invalid report entry: witness must be an object")
        w_line = f"  witness [{clean(str(w.get('status', '')))}]: {clean(str(w.get('assertion', '')))}"
        if w.get("detail"):
            w_line += f" ({clean(str(w['detail']))})"
        lines.append(w_line)
    if entry.get("detail"):
        lines.append(f"  detail: {clean(str(entry['detail']))}")
    eq = entry.get("likely_equivalent")
    if eq is not None:
        if not isinstance(eq, dict):
            raise ValueError("invalid report entry: likely_equivalent must be an object")
        lines.append(f"  likely-equivalent: {clean(str(eq.get('reason', '')))}")
        if eq.get("counterexample"):
            lines.append(f"  counterexample: {clean(str(eq['counterexample']))}")
    ignore_hint = entry.get("ignore_hint")
    if not ignore_hint and isinstance(eq, dict):
        ignore_hint = eq.get("ignore_hint")
    if not ignore_hint and rule and column != "?":
        form = entry.get("ignore_form")
        spec = f"{rule}@{column}:{form}" if form else f"{rule}@{column}"
        ignore_hint = f"# tmt:ignore[{spec}] <reason>"
    if ignore_hint:
        lines.append(f"  suppress: {clean(str(ignore_hint))}")
    return "\n".join(lines)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z]+", "_", value).strip("_").lower()
    if not slug or slug[0].isdigit():
        slug = f"m_{slug}"
    return slug[:40]


def render_todo_tests(report) -> tuple[str, int]:
    """Generate a pytest skeleton file for unreported surviving gaps."""
    gaps = [
        result
        for result in report.results
        if result.status in GAPS and not result.suppression
    ]
    if not gaps:
        return "", 0
    lines = [
        '"""TODO tests generated by targeted-mutation-python."""',
        "",
        "import pytest",
        "",
    ]
    for idx, result in enumerate(gaps, start=1):
        edit = result.edit
        stem = _slugify(f"{edit.path}_{edit.line}_{edit.rule}")
        replacement = (
            "<removed (added-only hunk)>"
            if edit.added_only
            else clean(edit.replacement)
        )
        reason = (
            f"TODO: kill {edit.rule} at {clean(edit.path)}:{edit.line}:{edit.column} "
            f"({clean(edit.expression)} -> {replacement})"
        )
        lines.append(f"@pytest.mark.skip(reason={reason!r})")
        lines.append(f"def test_todo_{idx:03d}_{stem}():")
        lines.append(f"    # Mutation ID: {edit.id}")
        lines.append(f"    # Status: {result.status} [{result.evidence}]")
        if result.test:
            lines.append(f"    # Reached by: {clean(result.test)}")
        if edit.missing is not None:
            lines.append(f"    # Distinguishing input: {number_text(edit.missing)}")
        if result.witness and result.witness.get("assertion"):
            lines.append(f"    # Suggested assertion: {clean(result.witness['assertion'])}")
        if edit.likely_equivalent:
            lines.append(
                f"    # Likely equivalent: {clean(edit.likely_equivalent['reason'])}"
            )
            lines.append(
                f"    # Or suppress: {clean(edit.likely_equivalent['ignore_hint'])}"
            )
        lines.append("    raise NotImplementedError")
        lines.append("")
    return "\n".join(lines), len(gaps)


def render(report, format, root, show_unreached=False, show_selected=False):
    if format == "json":
        payload = {
            "schema": 1,
            "exit_code": report.exit_code,
            "counts": counts(report),
            "results": [record(result) for result in report.results],
        }
        if report.interrupted:
            payload["incomplete"] = True
            payload["interrupted"] = True
        if report.auto_excluded:
            payload["snapshot_excluded"] = list(report.auto_excluded)
        if report.empty_reason:
            payload["empty_reason"] = report.empty_reason
        return json.dumps(payload, indent=2)
    if format == "jsonl":
        lines = [
            {"schema": 1, "type": "result", **record(result)}
            for result in report.results
        ]
        summary_row = {
            "schema": 1,
            "type": "summary",
            "exit_code": report.exit_code,
            "counts": counts(report),
        }
        if report.interrupted:
            summary_row["incomplete"] = True
            summary_row["interrupted"] = True
        if report.empty_reason:
            summary_row["empty_reason"] = report.empty_reason
        lines.append(summary_row)
        return "\n".join(json.dumps(row) for row in lines)
    if format == "sarif":
        return json.dumps(sarif(report, root), indent=2)
    if format == "markdown":
        return _render_markdown(
            report,
            show_unreached=show_unreached,
            show_selected=show_selected,
        )
    lines = []
    unloaded = _unloaded_files(report) if (not show_unreached and not show_selected) else {}
    for result in report.results:
        shown = (
            GAPS
            | INCOMPLETE
            | {"listed"}
            | ({"unreached"} if show_unreached else set())
            | ({"killed", "unreached"} if show_selected else set())
        )
        if result.status not in shown:
            continue
        if result.suppression and result.status not in INCOMPLETE and not show_selected:
            continue
        edit = result.edit
        label = result.status.upper().replace("-", " ")
        replacement_text = (
            "<removed (added-only hunk)>"
            if edit.added_only
            else clean(edit.replacement)
        )
        lines.extend(
            [
                f"{label} {clean(edit.path)}:{edit.line}:{edit.column}",
                f"  {clean(edit.expression)} → {replacement_text} [{result.evidence}]",
            ]
        )
        if edit.missing is not None:
            operand = (
                "operand margin" if edit.rule == "comparison-margin" else "left operand"
            )
            lines.append(f"  distinguishing {operand}: {number_text(edit.missing)}")
        if edit.bounds:
            low = number_text(edit.bounds.lower) or "unbounded"
            high = number_text(edit.bounds.upper) or "unbounded"
            lines.append(f"  undistinguished interval: {low} through {high}")
        if result.test:
            lines.append(f"  observed in {clean(result.test)}")
        if result.witness:
            witness_line = f"  [{result.witness['status']}] {clean(result.witness['assertion'])}"
            if result.witness.get("detail") and result.witness["status"] == "unverified":
                witness_line += f" ({clean(result.witness['detail'])})"
            lines.append(witness_line)
        if edit.likely_equivalent and result.status in GAPS:
            eq = edit.likely_equivalent
            lines.append(f"  likely-equivalent: {clean(eq['reason'])}")
            if eq.get("counterexample"):
                lines.append(f"  counterexample: {clean(eq['counterexample'])}")
            lines.append(f"  suppress: {clean(eq['ignore_hint'])}")
        if result.detail:
            lines.append(f"  {clean(result.detail)}")
    for path, count in unloaded.items():
        if count >= 2:
            lines.append(
                f"All mutations unreached: {clean(path)} "
                f"({count} unreached edits; consider --exclude)"
            )
    if report.empty_reason:
        lines.append(f"skipped: {clean(report.empty_reason)}")
    summary = counts(report)
    summary_line = (
        f"{report.sites} sites, {report.tests} tests, {summary['killed']} killed, "
        f"{summary['survived']} survived, {report.avoided} replays avoided, "
        f"{summary['incomplete']} incomplete"
    )
    if summary.get("skipped_killed"):
        summary_line += f", {summary['skipped_killed']} skipped (prior report)"
    lines.append(summary_line)
    return "\n".join(lines)
