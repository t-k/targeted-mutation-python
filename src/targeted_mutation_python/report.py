"""Versioned text, JSON, JSONL and SARIF reports."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import quote_from_bytes

from ._version import tool_version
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


def strict(value):
    """Replace non-finite floats so the document is valid for strict JSON parsers."""
    if type(value) is float and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {key: strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict(item) for item in value]
    return value


def dumps(value, **options) -> str:
    return json.dumps(strict(value), **options)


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
    likely_equivalent = sum(
        bool(result.edit.likely_equivalent) and not result.suppression
        for result in survivors
    )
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

    if likely_equivalent:
        result["likely_equivalent"] = likely_equivalent
    weakened_tests = statuses["weakened-test"]
    if weakened_tests:
        result["weakened_tests"] = weakened_tests
    timed_out = statuses["timeout"]
    if timed_out:
        result["timed_out"] = timed_out
    killed_by_timeout = sum(
        1 for r in report.results if r.status == "killed" and r.evidence == "timeout"
    )
    if killed_by_timeout:
        result["killed_by_timeout"] = killed_by_timeout
    if report.forkserver_runs:
        result["forkserver_runs"] = report.forkserver_runs
    if report.suppressed_killed:
        result["suppressed_killed"] = report.suppressed_killed
    if report.skipped_killed:
        result["skipped_killed"] = report.skipped_killed
    if report.sampled_prior_killed:
        result["sampled_prior_killed"] = report.sampled_prior_killed
    weakened_checked = getattr(report, "weakened_checked", 0)
    weakened_pending = getattr(report, "weakened_pending_comparison", 0)
    weakened_not_eval = getattr(report, "weakened_not_evaluated", 0)
    weakened_skipped = getattr(report, "weakened_skipped_reason", None)
    if weakened_checked or weakened_pending or weakened_not_eval or weakened_skipped:
        wc: dict[str, object] = {
            "evaluated": weakened_checked,
            "weakened": getattr(report, "weakened_found", 0),
            "incomplete": getattr(report, "weakened_incomplete", 0),
        }
        if weakened_pending:
            wc["pending_comparison"] = weakened_pending
        if weakened_not_eval:
            wc["not_evaluated"] = weakened_not_eval
        if weakened_skipped:
            wc["skipped_reason"] = weakened_skipped
        result["weakened_checks"] = wc
    return result


def _format_weakened_checks_summary(wc: dict[str, object]) -> str:
    skipped = wc.get("skipped_reason")
    if skipped and not wc.get("evaluated") and not wc.get("not_evaluated"):
        return f"skipped ({str(skipped).replace('_', ' ')})"
    parts = [f"{wc['weakened']} weakened"]
    if wc.get("incomplete"):
        parts.append(f"{wc['incomplete']} incomplete")
    if wc.get("pending_comparison"):
        parts.append(f"{wc['pending_comparison']} pending comparison")
    if wc.get("not_evaluated"):
        parts.append(f"{wc['not_evaluated']} not evaluated")
    return f"{wc['evaluated']} evaluated ({', '.join(parts)})"


def _capabilities(report) -> dict:
    configured_runner = getattr(report, "runner", "spawn") or "spawn"
    ran_without_forkserver = (
        getattr(report, "forkserver_runs", 0) == 0
        and (getattr(report, "source_runs", 0) > 0 or getattr(report, "probe_replays", 0) > 0)
    )
    effective_runner = (
        "spawn"
        if configured_runner == "forkserver"
        and (getattr(report, "forkserver_warning", None) or ran_without_forkserver)
        else configured_runner
    )
    profile = getattr(report, "profile", "targeted") or "targeted"
    caps = {
        "tool_version": tool_version(),
        "runner": effective_runner,
        "profile": profile,
        "operand_recording": profile != "source-only",
        "threshold_synthesis": profile in {"targeted", "full"},
        "reachability": True,
        "ignore_likely_equivalent": bool(
            getattr(report, "ignore_likely_equivalent", False)
        ),
    }
    if effective_runner != configured_runner:
        caps["configured_runner"] = configured_runner
    return caps


def _format_location(path: str, line: int, column: int | None) -> str:
    if type(column) is int and column >= 1:
        return f"{path}:{line}:{column}"
    return f"{path}:{line}"


def _operand_label(edit) -> str:
    """Name the operand whose value ``edit.missing`` describes."""
    if edit.rule == "comparison-margin":
        return "operand margin"
    # A threshold on a constant left side is distinguished by the right operand.
    return "right operand" if edit.shift_left else "left operand"


def _ignore_hint(edit) -> str:
    known = edit.likely_equivalent or {}
    return known.get("ignore_hint") or format_ignore_hint(edit)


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
    if result.prior_killed is not None:
        result_json["prior_killed"] = result.prior_killed
    if edit.ignore_form:
        result_json["ignore_form"] = edit.ignore_form
    if edit.likely_equivalent is not None:
        result_json["likely_equivalent"] = edit.likely_equivalent
    if edit.added_only:
        result_json["added_only"] = True
    if result.status in GAPS:
        result_json["ignore_hint"] = _ignore_hint(edit)
    return result_json


_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _sarif_uri(path: str) -> str:
    if not path or "\x00" in path or "\\" in path or path.startswith("/"):
        raise ValueError(f"invalid relative SARIF path: {path!r}")
    if _WIN_DRIVE_RE.match(path):
        raise ValueError(f"invalid relative SARIF path: {path!r}")
    segments = path.split("/")
    if any(seg in {"", ".", ".."} for seg in segments):
        raise ValueError(f"invalid relative SARIF path: {path!r}")
    return "/".join(
        quote_from_bytes(seg.encode("utf-8", errors="surrogateescape"), safe="")
        for seg in segments
    )


def _file_digests(report, root: Path | None) -> dict[str, str]:
    precomputed = getattr(report, "file_digests", None)
    if precomputed is not None:
        return dict(precomputed)
    if root is None:
        return {}
    resolved_root = Path(root).resolve()
    digests: dict[str, str] = {}
    for rel_path in sorted({result.edit.path for result in report.results}):
        if not rel_path or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
            continue
        candidate = (resolved_root / rel_path).resolve()
        if not candidate.is_relative_to(resolved_root) or not candidate.is_file():
            continue
        try:
            with candidate.open("rb") as handle:
                digests[rel_path] = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError:
            continue
    return digests


def sarif(report, root):
    rules = {}
    entries = []
    files = {}
    resolved_root = Path(root).resolve()
    for result in report.results:
        is_prior_disagreement = bool(
            result.prior_killed and result.prior_killed.get("disagreed")
        )
        if result.status not in GAPS | INCOMPLETE and not is_prior_disagreement:
            continue
        if (
            result.suppression
            and result.status not in INCOMPLETE
            and not (is_prior_disagreement and result.status == "unreached")
        ):
            continue
        edit = result.edit
        uri = _sarif_uri(edit.path)
        rules.setdefault(edit.rule, {"id": edit.rule, "name": edit.rule})
        if edit.path not in files:
            candidate = (resolved_root / edit.path).resolve()
            if not candidate.is_relative_to(resolved_root):
                files[edit.path] = []
            else:
                try:
                    files[edit.path] = load_source(candidate, resolved_root).lines
                except (OSError, SyntaxError, UnicodeError):
                    files[edit.path] = []
        lines = files[edit.path]

        def utf16(line, col, lines=lines):
            return (
                len(lines[line - 1][: col - 1].encode("utf-16-le")) // 2 + 1
                if 0 < line <= len(lines)
                else col
            )

        region: dict[str, int] = {
            "startLine": edit.line,
            "endLine": edit.end_line,
        }
        if type(edit.column) is int and edit.column >= 1:
            region["startColumn"] = utf16(edit.line, edit.column)
        if type(edit.end_column) is int and edit.end_column >= 1:
            region["endColumn"] = utf16(edit.end_line, edit.end_column)
        location = {
            "artifactLocation": {
                "uri": uri,
                "uriBaseId": "%SRCROOT%",
            },
            "region": region,
        }
        replacement_text = (
            "<removed (added-only hunk)>"
            if edit.added_only
            else edit.replacement
        )
        msg_parts = [
            f"{result.status}: {clean(edit.expression)} → {clean(replacement_text)}"
        ]
        if edit.missing is not None:
            msg_parts.append(f"distinguishing {_operand_label(edit)}: {number_text(edit.missing)}")
        if edit.bounds is not None:
            low = number_text(edit.bounds.lower) or "unbounded"
            high = number_text(edit.bounds.upper) or "unbounded"
            msg_parts.append(f"undistinguished interval: {low} through {high}")
        if result.test:
            msg_parts.append(f"observed in {clean(result.test)}")
        if result.witness and result.witness.get("assertion"):
            msg_parts.append(f"suggested: {clean(str(result.witness['assertion']))}")
        if result.prior_killed and result.prior_killed.get("disagreed"):
            msg_parts.append("prior report: killed (disagreed with current runner)")
        message = "; ".join(msg_parts)
        if result.detail:
            message = f"{message} ({clean(result.detail)})"
        properties: dict = {
            "id": edit.id,
            "status": result.status,
            "evidence": result.evidence,
            "expression": edit.expression,
            "mutation": edit.replacement,
        }
        if result.detail:
            properties["detail"] = clean(result.detail)
        if result.test:
            properties["test"] = result.test
        if edit.missing is not None:
            properties["distinguishing_input"] = number_text(edit.missing)
        if edit.bounds is not None:
            properties["threshold_interval"] = {
                "lower": number_text(edit.bounds.lower),
                "upper": number_text(edit.bounds.upper),
            }
        if result.witness is not None:
            properties["witness"] = result.witness
        if result.prior_killed is not None:
            properties["prior_killed"] = result.prior_killed
        if edit.likely_equivalent is not None:
            properties["likely_equivalent"] = edit.likely_equivalent
        if result.status in GAPS:
            properties["ignore_hint"] = _ignore_hint(edit)
        entries.append(
            {
                "ruleId": edit.rule,
                "level": "error" if result.status in INCOMPLETE else "warning",
                "message": {"text": message},
                "locations": [{"physicalLocation": location}],
                "partialFingerprints": {"targetedMutationId/v1": edit.id},
                "properties": properties,
            }
        )
    invocation: dict = {
        "executionSuccessful": report.exit_code not in {1, 3, 130}
    }
    if report.empty_reason:
        # Without this an empty run looks the same as one that found no gaps.
        invocation["toolExecutionNotifications"] = [
            {
                "level": "error" if report.exit_code else "note",
                "descriptor": {"id": "empty-run"},
                "message": {"text": _sarif_escape_message(clean(report.empty_reason))},
            }
        ]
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
                "invocations": [invocation],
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


def _render_markdown(
    report, *, show_unreached=False, show_selected=False, compact=False
) -> str:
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
    is_list = bool(getattr(report, "is_list", False)) or (
        bool(report.results) and all(r.status == "listed" for r in report.results)
    )
    if is_list and report.dynamic_edits_possible:
        lines.extend(
            [
                "> [!NOTE]",
                "> Listed counts reflect static seed edits only; dynamic threshold/margin edits may be added at runtime.",
                "",
            ]
        )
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
    if summary.get("weakened_tests"):
        lines.append(f"| Weakened tests | {summary['weakened_tests']} |")
    if summary.get("likely_equivalent"):
        lines.append(f"| Likely equivalent | {summary['likely_equivalent']} |")
    if summary.get("killed_by_timeout"):
        lines.append(f"| Killed (by timeout) | {summary['killed_by_timeout']} |")
    if summary.get("timed_out"):
        lines.append(f"| Timed out | {summary['timed_out']} |")
    if summary.get("resumed"):
        lines.append(f"| Resumed (checkpoint) | {summary['resumed']} |")
    if summary.get("skipped_killed"):
        lines.append(f"| Skipped (prior report) | {summary['skipped_killed']} |")
    if summary.get("sampled_prior_killed"):
        lines.append(f"| Sampled (prior killed) | {summary['sampled_prior_killed']} |")
    if wc := summary.get("weakened_checks"):
        lines.append(
            f"| Weakened-test checks | {_format_weakened_checks_summary(wc)} |"
        )

    by_path: dict[str, Counter] = {}
    for result in report.results:
        by_path.setdefault(result.edit.path, Counter())[result.status] += 1
    if by_path:
        if compact:
            lines.extend(
                [
                    "",
                    f"<details><summary>Files ({len(by_path)})</summary>",
                    "",
                ]
            )
        else:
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
        if compact:
            lines.extend(["", "</details>"])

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
        if (
            result.status in shown
            or bool(result.prior_killed and result.prior_killed.get("disagreed"))
        )
        and not (
            result.suppression
            and result.status not in INCOMPLETE
            and not show_selected
            and not (
                result.status == "unreached"
                and bool(result.prior_killed and result.prior_killed.get("disagreed"))
            )
        )
    ]
    if visible:
        heading = "Listed Mutations" if is_list else "Findings"
        if compact:
            lines.extend(
                [
                    "",
                    f"<details><summary>{heading} ({len(visible)})</summary>",
                    "",
                ]
            )
        else:
            lines.extend(["", f"## {heading} ({len(visible)})", ""])
        for result in visible:
            edit = result.edit
            label = clean(result.status.upper().replace("-", " "))
            replacement_text = (
                "(removed: added-only hunk)"
                if edit.added_only
                else edit.replacement
            )
            loc = _format_location(edit.path, edit.line, edit.column)
            lines.append(
                f"- **{label}** {_md_code(loc)} "
                f"({_md_code(edit.rule)}, {_md_code(edit.id)})"
            )
            lines.append(
                f"  - {_md_code(edit.expression)} → {_md_code(replacement_text)} [{clean(result.evidence)}]"
            )
            if edit.missing is not None:
                lines.append(
                    f"  - distinguishing {_operand_label(edit)}: {_md_code(str(number_text(edit.missing)))}"
                )
            if edit.bounds:
                low = number_text(edit.bounds.lower) or "unbounded"
                high = number_text(edit.bounds.upper) or "unbounded"
                lines.append(
                    f"  - undistinguished interval: {_md_code(low)} through {_md_code(high)}"
                )
            if result.test:
                lines.append(f"  - observed in {_md_code(result.test)}")
            if result.prior_killed and result.prior_killed.get("disagreed"):
                lines.append("  - prior report: killed (disagreed with current runner)")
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
        if compact:
            lines.extend(["", "</details>"])
    return "\n".join(lines)


def render_explain(entry: dict) -> str:
    """Render a detailed explanation for a single JSON/JSONL result entry."""
    label = clean(str(entry.get("status", "unknown")).upper().replace("-", " "))
    path = clean(str(entry.get("path", "")))
    line = clean(str(entry.get("line", "?")))
    raw_column = entry.get("column")
    has_column = type(raw_column) is int and raw_column >= 1
    loc = f"{path}:{line}:{raw_column}" if has_column else f"{path}:{line}"
    rule = clean(str(entry.get("rule", "")))
    evidence = clean(str(entry.get("evidence", "")))
    expr = clean(str(entry.get("expression", "")))
    replacement = (
        "(removed: added-only hunk)"
        if entry.get("added_only")
        else clean(str(entry.get("mutation", "")))
    )
    lines = [
        f"{label} {loc}",
        f"  id: {clean(str(entry.get('id', '')))}",
        f"  rule: {rule}",
        f"  evidence: {evidence}",
        f"  change: {expr} → {replacement}",
    ]
    if entry.get("suppression"):
        lines.append(f"  suppression: {clean(str(entry['suppression']))}")
    if entry.get("prior_killed") is not None:
        pk = entry["prior_killed"]
        if not isinstance(pk, dict):
            raise ValueError("invalid report entry: prior_killed must be an object")
        pk_status = clean(str(pk.get("status", "killed")))
        if pk.get("disagreed"):
            lines.append(f"  prior report: {pk_status} (disagreed with current runner)")
        elif pk.get("inconclusive"):
            lines.append(f"  prior report: {pk_status} (inconclusive in current runner)")
        else:
            lines.append(f"  prior report: {pk_status}")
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
    if not ignore_hint and rule:
        form = entry.get("ignore_form")
        loc_rule = f"{rule}@{raw_column}" if has_column else rule
        valid_form = (
            isinstance(form, str)
            and bool(form)
            and "\n" not in form
            and "," not in form
            and "]" not in form
        )
        spec = f"{loc_rule}:{form}" if valid_form else loc_rule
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
        loc = _format_location(clean(edit.path), edit.line, edit.column)
        reason = (
            f"TODO [{edit.id}]: kill {edit.rule} at {loc} "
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


def _sarif_escape_message(text: str) -> str:
    """Escape literal braces per SARIF 2.1.0 §3.11.5 so text is not parsed as placeholders."""
    return text.replace("{", "{{").replace("}", "}}")


def render_baseline_error_sarif(error) -> str:
    """Render a SARIF 2.1.0 report describing a failed or mismatched pytest baseline."""
    payload = error.to_dict()["error"]
    lines = error.format_lines()
    raw_text = "\n".join(lines) if lines else clean(str(payload.get("message", "")))
    message_text = _sarif_escape_message(raw_text)
    sarif_doc = {
        "$schema": "https://schemastore.azurewebsites.net/schemas/json/sarif-2.1.0-rtm.5.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "targeted-mutation-python",
                        "rules": [],
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": False,
                        "toolExecutionNotifications": [
                            {
                                "level": "error",
                                "descriptor": {"id": str(payload.get("kind", "baseline-failed"))},
                                "message": {"text": message_text},
                                "properties": payload,
                            }
                        ],
                    }
                ],
                "columnKind": "utf16CodeUnits",
                "results": [],
            }
        ],
    }
    return dumps(sarif_doc, indent=2)


def render_baseline_error_markdown(error) -> str:
    """Render a Markdown report describing a failed or mismatched pytest baseline."""
    formatted = error.format_lines()
    detail_lines = formatted if formatted else [clean(str(error))]
    longest = max(
        (len(m.group(0)) for line in detail_lines for m in re.finditer(r"`+", line)),
        default=0,
    )
    fence = "`" * max(3, longest + 1)
    lines = [
        "# Targeted Mutation Report",
        "",
        "> [!CAUTION]",
        "> Baseline pytest run failed; mutation analysis did not start.",
        "",
        "## Details",
        "",
        f"{fence}text",
        *detail_lines,
        fence,
    ]
    return "\n".join(lines)


def _selected_files_summary(report) -> list[dict]:
    selected = tuple(getattr(report, "selected_files", ()) or ())
    if not selected:
        return []
    file_candidates = getattr(report, "file_candidates", None)
    if file_candidates is not None:
        return [
            {"path": path, "candidates": int(file_candidates.get(path, 0))}
            for path in selected
        ]
    if not report.results:
        return []
    counts_by_path = Counter(result.edit.path for result in report.results)
    return [
        {"path": path, "candidates": counts_by_path.get(path, 0)}
        for path in selected
    ]


def render(
    report,
    format,
    root,
    show_unreached=False,
    show_selected=False,
    *,
    markdown_summary=False,
):
    is_list = bool(getattr(report, "is_list", False)) or (
        bool(report.results) and all(r.status == "listed" for r in report.results)
    )
    if format == "json":
        payload = {
            "schema": 1,
            "exit_code": report.exit_code,
            "capabilities": _capabilities(report),
            "counts": counts(report),
            "results": [record(result) for result in report.results],
        }
        digests = _file_digests(report, root)
        if digests:
            payload["file_digests"] = digests
        selected_files = _selected_files_summary(report)
        if selected_files:
            payload["selected_files"] = selected_files
        if report.interrupted:
            payload["incomplete"] = True
            payload["interrupted"] = True
        if report.auto_excluded:
            payload["snapshot_excluded"] = list(report.auto_excluded)
        if report.observation_warning:
            payload["observation_warning"] = report.observation_warning
        if report.empty_reason:
            payload["empty_reason"] = report.empty_reason
        if is_list and report.dynamic_edits_possible:
            payload["dynamic_edits_possible"] = True
        return dumps(payload, indent=2)
    if format == "jsonl":
        lines = [
            {"schema": 1, "type": "result", **record(result)}
            for result in report.results
        ]
        summary_row = {
            "schema": 1,
            "type": "summary",
            "exit_code": report.exit_code,
            "capabilities": _capabilities(report),
            "counts": counts(report),
        }
        digests = _file_digests(report, root)
        if digests:
            summary_row["file_digests"] = digests
        selected_files = _selected_files_summary(report)
        if selected_files:
            summary_row["selected_files"] = selected_files
        if report.interrupted:
            summary_row["incomplete"] = True
            summary_row["interrupted"] = True
        if report.observation_warning:
            summary_row["observation_warning"] = report.observation_warning
        if report.empty_reason:
            summary_row["empty_reason"] = report.empty_reason
        if is_list and report.dynamic_edits_possible:
            summary_row["dynamic_edits_possible"] = True
        lines.append(summary_row)
        return "\n".join(dumps(row) for row in lines)
    if format == "sarif":
        return dumps(sarif(report, root), indent=2)
    if format == "markdown":
        return _render_markdown(
            report,
            show_unreached=show_unreached,
            show_selected=show_selected,
            compact=markdown_summary,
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
        if result.status not in shown and not (
            result.prior_killed and result.prior_killed.get("disagreed")
        ):
            continue
        if (
            result.suppression
            and result.status not in INCOMPLETE
            and not show_selected
            and not (
                result.status == "unreached"
                and bool(result.prior_killed and result.prior_killed.get("disagreed"))
            )
        ):
            continue
        edit = result.edit
        label = result.status.upper().replace("-", " ")
        replacement_text = (
            "<removed (added-only hunk)>"
            if edit.added_only
            else clean(edit.replacement)
        )
        loc = _format_location(clean(edit.path), edit.line, edit.column)
        lines.extend(
            [
                f"{label} {loc} [{clean(edit.id)}]",
                f"  {clean(edit.expression)} → {replacement_text} [{result.evidence}]",
            ]
        )
        if edit.missing is not None:
            lines.append(
                f"  distinguishing {_operand_label(edit)}: {number_text(edit.missing)}"
            )
        if edit.bounds:
            low = number_text(edit.bounds.lower) or "unbounded"
            high = number_text(edit.bounds.upper) or "unbounded"
            lines.append(f"  undistinguished interval: {low} through {high}")
        if result.test:
            lines.append(f"  observed in {clean(result.test)}")
        if result.prior_killed and result.prior_killed.get("disagreed"):
            lines.append("  prior report: killed (disagreed with current runner)")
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
    selected_files = _selected_files_summary(report)
    zero_files = [entry["path"] for entry in selected_files if entry["candidates"] == 0]
    if zero_files:
        profile = getattr(report, "profile", "targeted") or "targeted"
        shown_zero = ", ".join(clean(p) for p in zero_files[:5])
        if len(zero_files) > 5:
            shown_zero += f", +{len(zero_files) - 5} more"
        lines.append(f"0 candidates in {clean(profile)} profile: {shown_zero}")
    if report.empty_reason:
        lines.append(f"skipped: {clean(report.empty_reason)}")
    summary = counts(report)
    killed_text = (
        f"{summary['killed']} killed ({summary['killed_by_timeout']} by timeout)"
        if summary.get("killed_by_timeout")
        else f"{summary['killed']} killed"
    )
    survived_notes: list[str] = []
    if summary.get("weakened_tests"):
        survived_notes.append(f"{summary['weakened_tests']} weakened-test")
    if summary.get("likely_equivalent"):
        survived_notes.append(f"{summary['likely_equivalent']} likely-equivalent")
    survived_text = (
        f"{summary['survived']} survived ({', '.join(survived_notes)})"
        if survived_notes
        else f"{summary['survived']} survived"
    )
    incomplete_text = (
        f"{summary['incomplete']} incomplete ({summary['timed_out']} timeout)"
        if summary.get("timed_out")
        else f"{summary['incomplete']} incomplete"
    )
    summary_line = (
        f"{report.sites} sites, {report.tests} tests, {killed_text}, "
        f"{survived_text}, {report.avoided} replays avoided, "
        f"{incomplete_text}"
    )
    if suppressed := summary["survivor_breakdown"]["suppressed"]:
        summary_line += f", {suppressed} suppressed"
    if summary.get("resumed"):
        summary_line += f", {summary['resumed']} resumed from checkpoint"
    if summary.get("skipped_killed"):
        summary_line += f", {summary['skipped_killed']} skipped (prior report)"
    if summary.get("sampled_prior_killed"):
        summary_line += (
            f", {summary['sampled_prior_killed']} sampled from prior killed"
        )
    if wc := summary.get("weakened_checks"):
        summary_line += (
            f"; weakened-test checks: {_format_weakened_checks_summary(wc)}"
        )
    if is_list and report.dynamic_edits_possible:
        summary_line += (
            " (static seed edits; dynamic threshold/margin edits may be added at runtime)"
        )
    lines.append(summary_line)
    return "\n".join(lines)
