"""Versioned text, JSON, JSONL and SARIF reports."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from urllib.parse import quote_from_bytes

from .campaign import GAPS, INCOMPLETE
from .discovery import load_source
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
    lines = []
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
        lines.extend(
            [
                f"{label} {clean(edit.path)}:{edit.line}:{edit.column}",
                f"  {clean(edit.expression)} → {clean(edit.replacement)} [{result.evidence}]",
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
        if result.detail:
            lines.append(f"  {clean(result.detail)}")
    if report.empty_reason:
        lines.append(f"skipped: {clean(report.empty_reason)}")
    summary = counts(report)
    lines.append(
        f"{report.sites} sites, {report.tests} tests, {summary['killed']} killed, "
        f"{summary['survived']} survived, {report.avoided} replays avoided, "
        f"{summary['incomplete']} incomplete"
    )
    return "\n".join(lines)
