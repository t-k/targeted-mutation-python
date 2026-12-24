"""Plan trials, gate decisions on baseline evidence, and evaluate campaigns."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import re
import shlex
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from time import monotonic

from .checkpoint import Checkpoint, identity
from .discovery import (
    BINARY,
    COMPARE,
    collect_ignore_warnings,
    discover,
    is_pure_condition_ast,
    load_source,
    proposals,
)
from .model import (
    ORDERED,
    ArithCompareObservation,
    BoolOpObservation,
    ConditionObservation,
    Edit,
    Observation,
    Sample,
    stable_id,
)
from .revert import reversions
from .runner import Runner, Trial, describe_signature_diff, summarize_signature_diff
from .scope import Selection, compile_exclude_matcher, git, previous_files, test_file
from .witness import suggestions, synthesize_in_test_assertion, verify
from .workspace import Workspace

GAPS = frozenset(
    {
        "input-gap",
        "assertion-gap",
        "source-survivor",
        "untested-change",
        "weakened-test",
    }
)
NO_ID_MATCH = "no mutation candidates matched --id"


def validate_checkpoint_result(result: dict) -> bool:
    """Return whether a journaled verdict can be replayed without re-running."""
    witness = result.get("witness")
    test = result.get("test")
    return (
        type(result.get("status")) is str
        and result["status"] in GAPS | {"killed", "unreached"}
        and type(result.get("evidence")) is str
        and type(result.get("detail", "")) is str
        and type(result.get("has_sample", True)) is bool
        and (test is None or type(test) is str)
        and (witness is None or type(witness) is dict)
    )


INCOMPLETE = frozenset(
    {
        "error",
        "timeout",
        "unstable",
        "audit-disagreement",
        "not-evaluated",
        "witness-error",
    }
)


@dataclass(frozen=True)
class Options:
    profile: str = "targeted"
    jobs: int = 1
    timeout: float | None = None
    baseline_timeout: float | None = None
    kill_grace: float = 2.0
    after_abnormal_exit: str | tuple[str, ...] | None = None
    after_failed_trial: str | tuple[str, ...] | None = None
    deterministic: bool = False
    verify_survivors: bool = False
    audit: bool = False
    test_args: tuple[str, ...] = ()
    shard: tuple[int, int] = (0, 1)
    rules: tuple[str, ...] = ()
    excluded_rules: tuple[str, ...] = ()
    only_ids: tuple[str, ...] = ()
    skip_killed_ids: frozenset[str] = frozenset()
    skip_killed_paths: tuple[Path, ...] = ()
    sample_prior_killed: int = 0
    ignore_likely_equivalent: bool = False
    checkpoint: Path | None = None
    checkpoint_reset_on_mismatch: bool = False
    output_files: tuple[Path, ...] = ()
    copy_exclude: tuple[str, ...] = ()
    copy_include: tuple[str, ...] = ()
    baseline_log: Path | None = None
    since: str | None = None
    undo_changes: bool = False
    check_weakened: bool = True
    verify_witnesses: bool = False
    trace_subprocesses: bool = False
    timeout_as_killed: bool = False
    runner: str = "spawn"
    quiet: bool = False


@dataclass(frozen=True)
class Result:
    edit: Edit
    status: str
    evidence: str
    detail: str = ""
    test: str | None = None
    observed_operands: Sample | None = None
    witness: dict | None = None
    suppression: str | None = None
    prior_killed: dict | None = None
    reached_by_current: bool = True


@dataclass
class Report:
    results: list[Result] = field(default_factory=list)
    sites: int = 0
    tests: int = 0
    probe_replays: int = 0
    source_runs: int = 0
    avoided: int = 0
    audit_runs: int = 0
    resumed: int = 0
    forkserver_runs: int = 0
    graceful_timeouts: int = 0
    forced_kills: int = 0
    interrupted: bool = False
    suppressed_killed: int = 0
    skipped_killed: int = 0
    sampled_prior_killed: int = 0
    ignore_warnings: tuple[str, ...] = ()
    hook_warnings: tuple[str, ...] = ()
    forkserver_warning: str | None = None
    pruning_warning: str | None = None
    observation_warning: str | None = None
    auto_excluded: tuple[str, ...] = ()
    checkpoint_reset: bool = False
    empty_reason: str | None = None
    list_note: str | None = None
    is_list: bool = False
    dynamic_edits_possible: bool = False
    ignore_likely_equivalent: bool = False
    file_digests: dict[str, str] | None = None
    prior_warnings: tuple[str, ...] = ()
    exit_code_override: int | None = None
    runner: str = "spawn"
    profile: str = "targeted"
    selected_files: tuple[str, ...] = ()
    file_candidates: dict[str, int] | None = None
    weakened_checked: int = 0
    weakened_found: int = 0
    weakened_incomplete: int = 0
    weakened_pending_comparison: int = 0
    weakened_not_evaluated: int = 0
    weakened_skipped_reason: str | None = None
    weakened_note: str | None = None
    dispatched_total: int = 0
    dispatched_evaluated: int = 0
    fail_on_gaps: bool = True

    @property
    def has_remaining_gaps(self) -> bool:
        """Whether any gap counts toward the gate, even when fail_on_gaps is off."""
        return any(
            result.status in GAPS
            and not result.suppression
            and not (
                self.ignore_likely_equivalent
                and result.edit.likely_equivalent is not None
                and result.status != "weakened-test"
            )
            for result in self.results
        )

    @property
    def exit_code(self):
        if self.exit_code_override is not None:
            return self.exit_code_override
        if self.interrupted:
            return 130
        if any(r.status in INCOMPLETE for r in self.results):
            return 3
        return 2 if self.fail_on_gaps and self.has_remaining_gaps else 0


NO_TESTS_COLLECTED_HINT = (
    "pytest ran no tests; if the checks are plain functions in a script "
    "(e.g. verify_* in tools/oracle.py), expose them to pytest with "
    "--test tools/oracle.py -- -o python_files=oracle.py -o 'python_functions=verify_*' "
    "or a thin pytest wrapper (see 'Script-style tests' in the README)"
)

# pytest.ExitCode.NO_TESTS_COLLECTED
_PYTEST_NO_TESTS_COLLECTED = 5
# pytest also exits 5 when -k/-m/--deselect filtered out every collected test; its summary
# line then reports "N deselected", and the project does have tests, so no recipe hint.
_PYTEST_DESELECTED = re.compile(r"\b\d+ deselected\b")


_TRIAL_PROJECT_PATH = re.compile(r"trial-[^/\s'\"]+/project/([^\s'\",:;)\]]+)")


def snapshot_missing_paths(trial: Trial, workspace) -> tuple[dict, ...]:
    """Find paths a failing baseline looked for that the snapshot left out.

    Only paths that exist in the original tree, are absent from the snapshot
    and fall under a snapshot exclusion are reported.
    """
    texts = [trial.detail]
    if isinstance(trial.first_failure, dict):
        texts.append(trial.first_failure.get("message") or "")
        texts.extend(trial.first_failure.get("exception") or ())
    found: list[dict] = []
    seen: set[str] = set()
    for text in texts:
        for match in _TRIAL_PROJECT_PATH.finditer(text):
            rel = match.group(1).rstrip("/")
            parts = rel.split("/")
            if ".." in parts:
                continue
            if not os.path.lexists(workspace.root / rel):
                # Sentence punctuation after an unquoted path.
                rel = rel.rstrip(".")
            # An empty rel names the project root, which the snapshot always has.
            if rel in seen or len(found) >= 5:
                continue
            seen.add(rel)
            if not os.path.lexists(workspace.root / rel) or os.path.lexists(
                workspace.seed / rel
            ):
                continue
            omission = workspace.snapshot_omission(rel)
            if omission is None:
                continue
            excluded_by, overridable = omission
            found.append(
                {"path": rel, "excluded_by": excluded_by, "copy_include": overridable}
            )
    return tuple(found)


def _snapshot_missing_hint(item: dict) -> str:
    path, excluded_by = item["path"], item["excluded_by"]
    where = "it" if excluded_by == path else f"{excluded_by}/"
    if item["copy_include"]:
        # --copy-include takes globs: escape metacharacters so the suggestion
        # matches exactly this path, and quote it for the shell.
        pattern = shlex.quote(re.sub(r"([*?[])", r"[\1]", path))
        return (
            f"{path} exists in the project but not in the snapshot ({where} is excluded "
            f"by default); pass --copy-include {pattern}"
        )
    return (
        f"{path} exists in the project but not in the snapshot ({where} is excluded and "
        "--copy-include cannot restore it); have the tests read it from the original tree, "
        "e.g. through an environment variable"
    )


class BaselineError(RuntimeError):
    """Structured diagnostic for a failing or mismatched pytest baseline."""

    def __init__(
        self,
        kind: str,
        summary: str,
        trial: Trial,
        log_path: Path | None = None,
        auto_excluded: tuple[str, ...] = (),
        hook_warnings: tuple[str, ...] = (),
        graceful_timeouts: int = 0,
        forced_kills: int = 0,
        signature_diff: dict | None = None,
        elapsed_seconds: float | None = None,
        timeout_seconds: float | None = None,
        ordinary_elapsed_seconds: float | None = None,
        snapshot_missing: tuple[dict, ...] = (),
    ):
        self.kind = kind
        self.snapshot_missing = tuple(snapshot_missing)
        self.summary = summary
        self.first_failure = trial.first_failure
        self.detail = trial.detail
        self.truncated = trial.log_truncated or bool(
            trial.first_failure and trial.first_failure.get("truncated")
        )
        self.log_path = log_path if trial.log_saved else None
        self.log_save_error = trial.log_save_error
        self.auto_excluded = auto_excluded
        self.hook_warnings = tuple(hook_warnings)
        self.graceful_timeouts = graceful_timeouts
        self.forced_kills = forced_kills
        self.exit_code = trial.code
        self.baseline_progress = trial.baseline_progress
        self.signature_diff = signature_diff
        self.elapsed_seconds = elapsed_seconds
        self.timeout_seconds = timeout_seconds
        self.ordinary_elapsed_seconds = ordinary_elapsed_seconds
        hints = [_snapshot_missing_hint(item) for item in self.snapshot_missing]
        if trial.code == _PYTEST_NO_TESTS_COLLECTED and not _PYTEST_DESELECTED.search(
            trial.detail
        ):
            hints.append(NO_TESTS_COLLECTED_HINT)
        self.hint = "; ".join(hints) if hints else None
        super().__init__("\n".join(self.format_lines()))

    def to_dict(self) -> dict:
        from .report import clean, clean_lines

        sanitized_first = None
        if self.first_failure is not None:
            sanitized_first = {
                "nodeid": "\n".join(clean_lines(self.first_failure.get("nodeid", ""))),
                "when": self.first_failure.get("when", ""),
                "message": "\n".join(
                    clean_lines(self.first_failure.get("message", ""))
                ),
                "exception": [
                    clean(line)
                    for line in self.first_failure.get("exception") or ()
                ],
                "truncated": bool(self.first_failure.get("truncated")),
            }
        error = {
            "kind": f"{self.kind}-baseline-failed",
            "message": self.summary,
            "pytest_exit_code": self.exit_code,
            "first_failure": sanitized_first,
            "detail": "\n".join(clean_lines(self.detail)) if self.detail else "",
            "truncated": self.truncated,
        }
        if self.hint is not None:
            error["hint"] = self.hint
        if self.snapshot_missing:
            error["snapshot_missing"] = [dict(item) for item in self.snapshot_missing]
        if self.elapsed_seconds is not None:
            error["elapsed_seconds"] = round(self.elapsed_seconds, 3)
        if self.timeout_seconds is not None:
            error["timeout_seconds"] = self.timeout_seconds
        if self.ordinary_elapsed_seconds is not None:
            error["ordinary_elapsed_seconds"] = round(self.ordinary_elapsed_seconds, 3)
        if self.signature_diff is not None:
            diff_out: dict[str, object] = {
                "kind": self.signature_diff["kind"],
                "summary": self.signature_diff["summary"],
            }
            if "added" in self.signature_diff:
                diff_out["added"] = list(self.signature_diff["added"])
                diff_out["added_total"] = self.signature_diff["added_total"]
                diff_out["missing"] = list(self.signature_diff["missing"])
                diff_out["missing_total"] = self.signature_diff["missing_total"]
            if "position" in self.signature_diff:
                diff_out["position"] = self.signature_diff["position"]
                diff_out["expected"] = self.signature_diff["expected"]
                diff_out["got"] = self.signature_diff["got"]
            if "trial_count" in self.signature_diff:
                diff_out["trial_count"] = self.signature_diff["trial_count"]
                diff_out["baseline_count"] = self.signature_diff["baseline_count"]
            if "differences" in self.signature_diff:
                diff_out["differences"] = [
                    dict(item) for item in self.signature_diff["differences"]
                ]
            if "hint" in self.signature_diff:
                diff_out["hint"] = self.signature_diff["hint"]
            if "volatile_kinds" in self.signature_diff:
                diff_out["volatile_kinds"] = list(self.signature_diff["volatile_kinds"])
            if "volatile_matches" in self.signature_diff:
                diff_out["volatile_matches"] = self.signature_diff["volatile_matches"]
            error["signature_diff"] = diff_out
        if self.baseline_progress is not None:
            bp = self.baseline_progress
            if bp.get("collected") is not None:
                error["collected_tests"] = bp["collected"]
            error["completed_tests"] = bp.get("completed", 0)
            running = bp.get("running")
            if running is not None:
                error["timed_out_test"] = {
                    "nodeid": clean(running["nodeid"]),
                    "elapsed_seconds": running["elapsed_seconds"],
                }
            file_timings = bp.get("file_timings") or []
            if file_timings:
                error["file_timings"] = [
                    {
                        "file": clean(item["file"]),
                        "tests": item["tests"],
                        "duration_seconds": item["duration_seconds"],
                    }
                    for item in file_timings
                ]
        if self.log_path is not None:
            error["baseline_log"] = str(self.log_path)
        if self.log_save_error is not None:
            error["baseline_log_error"] = clean(self.log_save_error)
        if self.auto_excluded:
            error["snapshot_excluded"] = list(self.auto_excluded)
        if self.hook_warnings:
            error["hook_warnings"] = [clean(w) for w in self.hook_warnings]
        error["graceful_timeouts"] = self.graceful_timeouts
        error["forced_kills"] = self.forced_kills
        return {"schema": 1, "exit_code": 1, "error": error}

    def format_lines(self) -> list[str]:
        from .report import clean, clean_lines

        header = clean(self.summary)
        if self.exit_code is not None:
            header = f"{header} (pytest exit code {self.exit_code})"
        lines = [header]
        if self.hint is not None:
            lines.append(f"hint: {self.hint}")
        if self.signature_diff is not None:
            lines.append(f"test difference: {clean(self.signature_diff['summary'])}")
            if self.signature_diff.get("hint"):
                lines.append(f"hint: {clean(self.signature_diff['hint'])}")
        if self.elapsed_seconds is not None:
            timeout_part = (
                f", timeout {self.timeout_seconds:g}s"
                if self.timeout_seconds is not None
                else ""
            )
            if self.ordinary_elapsed_seconds is not None:
                lines.append(
                    f"timing: instrumented {self.elapsed_seconds:.2f}s "
                    f"(ordinary {self.ordinary_elapsed_seconds:.2f}s{timeout_part})"
                )
            else:
                lines.append(f"timing: {self.elapsed_seconds:.2f}s{timeout_part}")
        has_progress_summary = False
        if self.baseline_progress is not None:
            bp = self.baseline_progress
            running = bp.get("running")
            completed = bp.get("completed", 0)
            collected = bp.get("collected")
            file_timings = bp.get("file_timings") or []
            if running is not None:
                has_progress_summary = True
                lines.append(
                    f"timed out during: {clean(running['nodeid'])} "
                    f"(>{running['elapsed_seconds']:.1f}s)"
                )
            if collected is not None:
                has_progress_summary = True
                lines.append(
                    f"completed {completed}/{collected} tests before timeout"
                )
            elif completed:
                has_progress_summary = True
                lines.append(f"completed {completed} tests before timeout")
            if file_timings:
                has_progress_summary = True
                lines.append("slowest completed test files:")
                for item in file_timings[:8]:
                    lines.append(
                        f"  {clean(item['file'])}: {item['duration_seconds']:.2f}s "
                        f"({item['tests']} tests)"
                    )
                if len(file_timings) > 8:
                    lines.append(f"  ... and {len(file_timings) - 8} more file(s)")
        if self.first_failure is not None:
            nodeid = "".join(clean_lines(self.first_failure.get("nodeid", "")))
            when = self.first_failure.get("when", "call")
            label = f"{nodeid} ({when})" if nodeid else when
            lines.append(f"first failure: {label}")
            exception = [
                clean(line)
                for line in self.first_failure.get("exception") or ()
            ]
            for line in exception:
                lines.append(f"  {line}")
            if exception:
                lines.append("  traceback:")
            for line in clean_lines(self.first_failure.get("message", "")):
                if line:
                    lines.append(f"  {line}")
            if self.first_failure.get("truncated"):
                lines.append("  ... [first failure message truncated]")
        elif self.detail and not has_progress_summary:
            for line in clean_lines(self.detail):
                if line:
                    lines.append(f"  {line}")
        if self.truncated or (has_progress_summary and self.detail and self.log_path is None):
            lines.append(
                "output truncated; rerun with -- -x or --baseline-log PATH for full output"
            )
        if self.log_path is not None:
            lines.append(f"full baseline log: {clean(str(self.log_path))}")
        if self.log_save_error is not None:
            lines.append(
                f"could not write baseline log: {clean(self.log_save_error)}"
            )
        if self.auto_excluded:
            skipped = ", ".join(clean(path) for path in self.auto_excluded)
            lines.append(
                f"skipped Cargo build output in snapshot: {skipped} "
                "(override with --copy-include)"
            )
        for warning in self.hook_warnings:
            lines.append(f"warning: {clean(warning)}")
        return lines


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as a compact human-readable string."""
    if not math.isfinite(seconds) or seconds <= 0:
        seconds = 0.0
    if seconds < 9.995:
        return f"{seconds:.2f}s"
    if seconds < 59.95:
        return f"{seconds:.1f}s"
    total_seconds = round(seconds)
    if total_seconds < 3600:
        minutes, secs = divmod(total_seconds, 60)
        return f"{minutes}m {secs:02d}s"
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s"


def format_initial_eta_notice(
    pending: int,
    baseline_seconds: float,
    jobs: int,
    *,
    resumed: int = 0,
) -> str | None:
    """Format a rough start-of-evaluation ETA notice, or None if nothing is pending."""
    if pending <= 0:
        return None
    safe_jobs = max(1, jobs)
    safe_baseline = (
        baseline_seconds
        if math.isfinite(baseline_seconds) and baseline_seconds > 0
        else 0.0
    )
    waves = math.ceil(pending / safe_jobs)
    estimated_seconds = waves * safe_baseline
    resumed_part = f", {resumed} resumed from checkpoint" if resumed > 0 else ""
    return (
        f"evaluating {pending} candidate(s) "
        f"(baseline {format_duration(safe_baseline)}, jobs {safe_jobs}"
        f"{resumed_part}; est. ~{format_duration(estimated_seconds)})"
    )


def classify(route, observation, run, applied):
    if run == "skipped":
        return "unreached" if observation == "unreached" else "input-gap"
    if run == "timeout":
        return "timeout"
    if run == "invalid" or not applied:
        return "error"
    if run == "failed":
        return "killed"
    if route == "probe" and observation == "same":
        return "input-gap"
    if route == "probe" and observation == "changed":
        return "assertion-gap"
    return "source-survivor"


def _invalid_slots_failure(trial: Trial) -> bool:
    message = (
        trial.first_failure.get("message", "")
        if isinstance(trial.first_failure, dict)
        else ""
    )
    return "__slots__ must be identifiers" in f"{message}\n{trial.detail}"


def _killed_during_collection(trial: Trial) -> bool:
    """Whether the executed mutation made pytest collection itself fail.

    pytest exits with 2 after a collection error, or with 1 under ``-x`` or
    ``--continue-on-collection-errors``. Exit codes alone are ambiguous (an
    interrupt is also 2), so a failed collection report that follows activation
    is required. Invalid ``__slots__`` names stay non-viable, not killed.
    """
    return (
        trial.code in (1, 2)
        and trial.active
        and trial.collection_failed_after_activation
        and not trial.transport_error
        and not _invalid_slots_failure(trial)
    )


def trial_status(trial: Trial, baseline: Trial) -> str:
    if trial.timed_out:
        return "timeout"
    if _killed_during_collection(trial):
        return "failed"
    if trial.code not in (0, 1) or trial.collected != baseline.collected:
        return "invalid"
    if trial.code == 0:
        return "passed" if trial.signature == baseline.signature else "invalid"
    if (
        not trial.failure_after_activation
        or trial.started != baseline.started[: len(trial.started)]
    ):
        return "invalid"
    return "failed"


def _filter_pytest_flags(args: tuple[str, ...]) -> list[str] | None:
    """Keep known pytest option flags while dropping positional test selectors and -k.

    Returns None when unknown option forms make safe reconstruction ambiguous.
    """
    flags: list[str] = []
    simple_flags = {"-q", "-v", "-vv", "-s", "-x", "--exitfirst", "--no-header", "--tb=short", "--tb=line", "--tb=no"}
    value_flags = {"-o", "-m", "-c", "-p", "--rootdir", "--confcutdir", "--basetemp", "--tb", "--maxfail"}
    drop_with_value = {"-k"}
    index = 0
    while index < len(args):
        token = args[index]
        if token in drop_with_value:
            index += 2
            continue
        if token.startswith("-k="):
            index += 1
            continue
        if token in simple_flags or (token.startswith("--") and "=" in token):
            flags.append(token)
            index += 1
            continue
        if token in value_flags:
            if index + 1 >= len(args):
                return None
            flags.extend([token, args[index + 1]])
            index += 2
            continue
        if token.startswith("-"):
            return None
        # Positional test selector; drop because selected node IDs replace it.
        index += 1
    return flags


def _with_failfast(args: tuple[str, ...]) -> tuple[str, ...]:
    if any(
        token in {"-x", "--exitfirst"} or token.startswith("--maxfail")
        for token in args
    ):
        return args
    return ("-x", *args)


@lru_cache(maxsize=16)
def _statement_spans(path: Path, root: Path):
    """Return (first, last) positions of all statements, outer ones first, and lines."""
    source = load_source(path, root)
    spans = []
    for node in ast.walk(ast.parse(source.text)):
        if isinstance(node, ast.stmt):
            first = min(
                (item.lineno, item.col_offset)
                for item in (node, *getattr(node, "decorator_list", ()))
            )
            spans.append((first, (node.end_lineno, node.end_col_offset)))
    return tuple(spans), tuple(source.lines)


def _statement_lines(edit: Edit, root: Path) -> range | None:
    """Return the lines of the innermost statement containing ``edit``.

    CPython folds multi-line constants and reports only some of the statement's
    lines, so a missing line event does not prove that the edit was not executed.
    An edit in a function body resolves to a statement of that body, never to the
    ``def`` executed at import, so uncalled functions remain unreached. Returns
    None when the statement cannot be determined.
    """
    try:
        spans, lines = _statement_spans(root / edit.path, root)
        start = (edit.line, len(lines[edit.line - 1][: edit.column - 1].encode()))
        end = (
            edit.end_line,
            len(lines[edit.end_line - 1][: edit.end_column - 1].encode()),
        )
    except (OSError, SyntaxError, ValueError, IndexError):
        return None
    innermost = None
    for first, last in spans:
        if first <= start and end <= last:
            innermost = range(first[0], last[0] + 1)
    return innermost


def _covering_tests(edit: Edit, baseline: Trial, lines) -> set[str]:
    """Return tests that ran ``lines`` or share a fixture that ran the edited file."""
    file_lines = baseline.coverage.get("lines", {}).get(edit.path, {})
    hits: set[str] = set()
    for lineno in lines:
        hits.update(file_lines.get(str(lineno), ()))
    for scope_kind, scope_id in baseline.coverage.get("shared_scopes", {}).get(
        edit.path, ()
    ):
        for nodeid in baseline.collected:
            if scope_kind == "session":
                hits.add(nodeid)
            elif scope_kind in {"module", "class"} and nodeid.startswith(
                scope_id + "::"
            ):
                hits.add(nodeid)
            elif scope_kind == "package" and (
                not scope_id or nodeid.startswith(scope_id + "/")
            ):
                hits.add(nodeid)
    return hits


def _spawns_unrelated(edit: Edit, baseline: Trial, root: Path) -> bool:
    """Whether the baseline's subprocesses provably cannot involve ``edit``.

    Requires that every subprocess was started inside a known test, that none of
    them can run project code, and that no such test reaches the edited statement.
    Main-process observations are then complete for this edit.
    """
    coverage = baseline.coverage
    if (
        not baseline.spawned_tests
        or not baseline.spawns_inert
        or baseline.spawned_globally
        or baseline.bypassed
        or baseline.startup_hooks
        or not coverage
        or edit.rule == "git-revert"
    ):
        return False
    statement = _statement_lines(edit, root)
    if statement is None:
        return False
    lines = set(statement) | set(range(edit.line, edit.end_line + 1))
    if not lines.isdisjoint(coverage.get("module_lines", {}).get(edit.path, ())):
        return False
    return _covering_tests(edit, baseline, lines).isdisjoint(baseline.spawned_tests)


def _inert_trial_spawns(trial: Trial, baseline: Trial) -> bool:
    """Whether a trial started only the kind of subprocesses its baseline did."""
    return (
        trial.spawns_inert
        and not trial.spawned_globally
        and set(trial.spawned_tests) <= set(baseline.spawned_tests)
    )


def observation_warnings(
    edits: list[Edit], baseline: Trial, root: Path, *, deterministic: bool
) -> tuple[str | None, str | None]:
    """Return (reason, message) when recorded values cannot be used for some edits."""
    if not (baseline.spawned or baseline.bypassed):
        return None, None
    edits = [edit for edit in edits if edit.rule != "git-revert"]
    affected = sum(not _spawns_unrelated(edit, baseline, root) for edit in edits)
    if not affected:
        return None, None
    reasons = []
    if baseline.spawned:
        reason = "subprocess spawned during baseline"
        shown = [
            f"{command} in {test}" if test else f"{command} outside any test"
            for command, test in baseline.spawned_commands[:3]
        ]
        if len(baseline.spawned_commands) > 3:
            shown.append("...")
        reasons.append(f"{reason}: {', '.join(shown)}" if shown else reason)
    if baseline.bypassed:
        reasons.append("observed file executed outside import hook")
    reason = "; ".join(reasons)
    feature = "pruning" if deterministic else "INPUT/ASSERTION GAP classification"
    scope = (
        "disabled"
        if affected == len(edits)
        else f"limited, unavailable for {affected} of {len(edits)} candidates"
    )
    return reason, f"observation-based {feature} {scope} ({reason})"


def _affected_tests(
    edit: Edit, baseline: Trial, runner: Runner
) -> tuple[str, ...] | None:
    coverage = baseline.coverage
    if (
        not coverage
        or baseline.bypassed
        or baseline.startup_hooks
        or baseline.spawned_globally
        or edit.rule == "git-revert"
        or not baseline.collected
    ):
        return None
    mod_lines = set(coverage.get("module_lines", {}).get(edit.path, ()))
    if any(lineno in mod_lines for lineno in range(edit.line, edit.end_line + 1)):
        return None
    file_lines = coverage.get("lines", {}).get(edit.path, {})
    statement = (
        _statement_lines(edit, runner.workspace.seed)
        if mod_lines or file_lines
        else ()
    )
    if statement is None or not mod_lines.isdisjoint(statement):
        return None
    hits = _covering_tests(edit, baseline, range(edit.line, edit.end_line + 1))
    if baseline.spawned and not _spawns_unrelated(edit, baseline, runner.workspace.seed):
        if not baseline.spawned_tests:
            return None
        hits.update(baseline.spawned_tests)
    if not hits:
        if any(str(lineno) in file_lines for lineno in statement):
            return None
        # Avoid false unreached from constant folding inside an executed function/file:
        # only report 0-hit unreached when the file itself had no test-time line hits
        # or no executed code object starts on/before edit.line.
        if file_lines:
            starts = coverage.get("code_starts", {}).get(edit.path, ())
            if any(start <= edit.line for start in starts):
                # Check if any executed line exists within the enclosing function;
                # if uncertain due to constant folding, fall back to full suite.
                if any(
                    int(ln) <= edit.line for ln in file_lines
                ) and any(int(ln) >= edit.end_line for ln in file_lines):
                    return None
    return tuple(node for node in baseline.collected if node in hits)


def _subset_baseline(baseline: Trial, selected: tuple[str, ...]) -> Trial:
    allowed = set(selected)
    return replace(
        baseline,
        collected=selected,
        started=tuple(n for n in baseline.started if n in allowed),
        outcomes=tuple(o for o in baseline.outcomes if o[0] in allowed),
    )


def _covered_in_baseline(edit: Edit | None, baseline: Trial) -> bool | None:
    if edit is None or not baseline.coverage:
        return None
    mod_lines = set(baseline.coverage.get("module_lines", {}).get(edit.path, ()))
    if any(lineno in mod_lines for lineno in range(edit.line, edit.end_line + 1)):
        return True
    file_lines = baseline.coverage.get("lines", {}).get(edit.path, {})
    return any(
        bool(file_lines.get(str(lineno)))
        for lineno in range(edit.line, edit.end_line + 1)
    )


def error_reason(
    trial: Trial,
    baseline: Trial,
    run: str,
    *,
    edit: Edit | None = None,
    trace_subprocesses: bool = False,
) -> str:
    if trial.transport_error:
        reason = "trial worker transport failed"
    elif _invalid_slots_failure(trial) and (
        trial.code == 2
        or (trial.code == 1 and trial.collection_failed_after_activation)
    ):
        reason = (
            "mutation produced an invalid __slots__ name during pytest "
            "collection (non-viable mutant)"
        )
    elif trial.code not in (0, 1):
        reason = f"pytest exited with code {trial.code}"
    elif trial.collected != baseline.collected:
        sig_diff = describe_signature_diff(trial, baseline, limit=3)
        diff = sig_diff["summary"] if sig_diff is not None else ""
        reason = (
            f"pytest collected test inventory differed from baseline ({diff})"
            if diff
            else "pytest collected test inventory differed from baseline"
        )
        if sig_diff is not None and sig_diff.get("hint"):
            reason = f"{reason}; {sig_diff['hint']}"
    elif trial.code == 0 and trial.signature != baseline.signature:
        diff = summarize_signature_diff(trial, baseline)
        reason = (
            f"pytest test outcomes differed from baseline ({diff})"
            if diff
            else "pytest test outcomes differed from baseline"
        )
    elif trial.code == 1 and not trial.failure_after_activation:
        failing = (
            trial.first_failure.get("nodeid", "")
            if isinstance(trial.first_failure, dict)
            else ""
        )
        where = f" in {failing}" if failing else ""
        if baseline.spawned or trial.spawned:
            if not trace_subprocesses:
                reason = (
                    f"pytest failed{where} without activating the mutation in the failing test "
                    "in the main process (execution inside spawned subprocesses is not observed; "
                    "pass --trace-subprocesses to track Python subprocesses)"
                )
            elif not trial.activation_known:
                reason = (
                    f"pytest failed{where} without verified activation in the failing test "
                    "(tracer lost or bytecode position unavailable)"
                )
            elif trial.spawned and not trial.all_subprocesses_traced:
                reason = (
                    f"pytest failed{where} without activating the mutation in the failing test "
                    "in the main process or traced Python subprocesses (an untraced subprocess was spawned)"
                )
            else:
                reason = (
                    f"pytest failed{where} without activating the mutation in the failing test "
                    "(all Python subprocesses were traced)"
                )
        else:
            reason = (
                f"pytest failed{where} without activating the mutation in the failing test"
            )
    elif trial.code == 1 and trial.started != baseline.started[: len(trial.started)]:
        mismatch = ""
        for idx, (exp, got) in enumerate(
            zip(baseline.started, trial.started, strict=False)
        ):
            if exp != got:
                mismatch = f" at #{idx + 1}: expected {exp}, got {got}"
                break
        reason = f"pytest test execution order differed from baseline{mismatch}"
    elif not trial.active and not trial.activation_known and (
        not (baseline.spawned or trial.spawned)
        or (trace_subprocesses and (not trial.spawned or trial.all_subprocesses_traced))
    ):
        reason = "mutation activation could not be verified (tracer lost or bytecode position unavailable)"
    elif not trial.active and (baseline.spawned or trial.spawned):
        if trace_subprocesses:
            if _covered_in_baseline(edit, baseline) is False:
                reason = (
                    "mutation was not reached in the main process or any traced Python "
                    "subprocess (0 main-process baseline hits; an untraced subprocess was spawned)"
                )
            else:
                reason = (
                    "mutation was not activated in the main process or any traced Python "
                    "subprocess (an untraced subprocess was spawned)"
                )
        elif _covered_in_baseline(edit, baseline) is False:
            reason = (
                "mutation was not reached in the main process "
                "(0 main-process baseline hits, but a subprocess was spawned; "
                "pass --trace-subprocesses to track Python subprocesses)"
            )
        else:
            reason = (
                "mutation was not activated in the main process "
                "(subprocess was spawned; pass --trace-subprocesses to track Python subprocesses)"
            )
    elif not trial.active and not trial.activation_known:
        reason = "mutation activation could not be verified (tracer lost or bytecode position unavailable)"
    elif not trial.active:
        reason = "mutation was not activated"
    else:
        reason = f"trial ended with {run}"
    if trial.code == 0 and not trial.active:
        return reason
    return f"{reason}: {trial.detail}" if trial.detail else reason


def _evaluate_observation(
    edit: Edit,
    observations: dict[str, Observation],
    extra_observations: dict[str, object] | None = None,
    chain_hits: dict[str, tuple[int, bool]] | None = None,
) -> tuple[str, Sample | None, str | None]:
    """Evaluate observation verdict for `edit`.

    Returns (verdict, sample, test_name) where verdict is one of
    "same", "changed", "unknown", or "unreached".
    """
    extra = extra_observations or {}
    chains = chain_hits or {}
    kind = edit.obs_kind
    if kind is None:
        if not edit.site_id:
            return "unknown", None, None
        obs = observations.get(edit.site_id)
        if obs is None:
            return "unreached", None, None
        if obs.unknown:
            return "unknown", None, None
        sample = obs.infection(edit.old_op, edit.new_op, edit.shift, edit.shift_left)
        return ("changed", sample, sample[2]) if sample else ("same", None, None)
    if kind == "compare-literal":
        obs = observations.get(edit.obs_site_id)
        if obs is None:
            return "unreached", None, None
        cmp_op, orig_val, mut_val, shift_left = edit.obs_payload
        verdict, test = obs.literal_change(
            cmp_op, orig_val, mut_val, shift_left=shift_left
        )
        return verdict, None, test
    if kind == "chain-op":
        chain_site_id, old_op, new_op = edit.obs_payload
        ch_hits, ch_unknown = chains.get(chain_site_id, (0, False))
        if ch_unknown:
            return "unknown", None, None
        if ch_hits == 0:
            return "unreached", None, None
        obs = observations.get(edit.obs_site_id)
        if obs is not None and obs.unknown:
            return "unknown", None, None
        if obs is None or obs.hits == 0:
            # Enclosing chained comparison executed, but this pair was always short-circuited.
            return "same", None, None
        sample = obs.infection(old_op, new_op)
        return ("changed", sample, sample[2]) if sample else ("same", None, None)
    if kind == "chain-literal":
        pairs_t, orig_val, mut_val = edit.obs_payload
        ch_hits, ch_unknown = chains.get(edit.obs_site_id, (0, False))
        if ch_unknown:
            return "unknown", None, None
        if ch_hits == 0:
            return "unreached", None, None
        any_reached = False
        saw_unknown = False
        for pair_idx, cmp_op, shift_left in pairs_t:
            obs = observations.get(f"{edit.obs_site_id}:chain:{pair_idx}")
            if obs is not None and obs.unknown:
                saw_unknown = True
                continue
            if obs is None or obs.hits == 0:
                continue
            any_reached = True
            verdict, test = obs.literal_change(
                cmp_op, orig_val, mut_val, shift_left=shift_left
            )
            if verdict == "changed":
                return "changed", None, test
            if verdict == "unknown":
                saw_unknown = True
        if saw_unknown:
            return "unknown", None, None
        if not any_reached:
            return "unreached", None, None
        return "same", None, None
    if kind == "condition-const":
        cond_obs = extra.get(edit.obs_site_id)
        if not isinstance(cond_obs, ConditionObservation):
            return "unreached", None, None
        if cond_obs.unknown:
            return "unknown", None, None
        if cond_obs.hits == 0:
            return "unreached", None, None
        (const_val,) = edit.obs_payload
        verdict, test = cond_obs.evaluate_constant(const_val)
        return verdict, None, test
    if kind == "bool-operand":
        bool_obs = extra.get(edit.obs_site_id)
        if not isinstance(bool_obs, BoolOpObservation):
            return "unreached", None, None
        if bool_obs.unknown:
            return "unknown", None, None
        if bool_obs.hits == 0:
            return "unreached", None, None
        is_and, index, term_pure_ast, in_bool_context = edit.obs_payload
        verdict, test = bool_obs.evaluate_operand_drop(
            is_and, index, term_pure_ast, in_bool_context
        )
        return verdict, None, test
    if kind == "bool-operator":
        bool_obs = extra.get(edit.obs_site_id)
        if not isinstance(bool_obs, BoolOpObservation):
            return "unreached", None, None
        if bool_obs.unknown:
            return "unknown", None, None
        if bool_obs.hits == 0:
            return "unreached", None, None
        is_and, tail_pure_ast, in_bool_context = edit.obs_payload
        verdict, test = bool_obs.evaluate_operator_swap(
            is_and, tail_pure_ast, in_bool_context
        )
        return verdict, None, test
    if kind == "arith-compare":
        arith_obs = extra.get(edit.obs_site_id)
        if not isinstance(arith_obs, ArithCompareObservation):
            return "unreached", None, None
        if arith_obs.unknown:
            return "unknown", None, None
        if arith_obs.hits == 0:
            return "unreached", None, None
        (alt_op_name,) = edit.obs_payload
        verdict, test = arith_obs.evaluate_op(alt_op_name)
        return verdict, None, test
    return "unknown", None, None


def sha256_project_file(root: Path, rel_path: str) -> str | None:
    if not rel_path or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        return None
    resolved_root = root.resolve()
    try:
        candidate = (resolved_root / rel_path).resolve()
    except OSError:
        return None
    if not candidate.is_relative_to(resolved_root) or not candidate.is_file():
        return None
    try:
        with candidate.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError:
        return None


def _count_file_candidates(
    selected_paths: tuple[str, ...] | list[str], edits
) -> dict[str, int]:
    counts = {path: 0 for path in selected_paths}
    for edit in edits:
        if edit.path in counts:
            counts[edit.path] += 1
    return counts


def compute_file_digests(root: Path, paths) -> dict[str, str]:
    digests: dict[str, str] = {}
    for rel_path in sorted(set(paths)):
        digest = sha256_project_file(root, rel_path)
        if digest is not None:
            digests[rel_path] = digest
    return digests


def load_killed_entries(
    paths: list[Path] | tuple[Path, ...],
    *,
    root: Path | None = None,
    include_timeout_killed: bool = False,
) -> tuple[frozenset[tuple[str | None, str]], tuple[str, ...]]:
    """Return (accepted (path_or_none, id) pairs, advisory warnings)."""
    accepted: set[tuple[str | None, str]] = set()
    warnings: list[str] = []
    digest_cache: dict[str, str | None] = {}

    def _current_digest(rel_path: str) -> str | None:
        if root is None:
            return None
        if rel_path not in digest_cache:
            digest_cache[rel_path] = sha256_project_file(root, rel_path)
        return digest_cache[rel_path]

    def _accept_report_items(
        report_path: Path,
        items: list[tuple[str, str | None]],
        prior_digests: object,
    ) -> None:
        if not items:
            return
        if root is None:
            for fid, rel_path in items:
                accepted.add((rel_path, fid))
            return
        if not isinstance(prior_digests, dict):
            warnings.append(
                f"ignored {len(items)} killed entry/entries from {report_path} "
                "(missing file_digests; regenerate the prior report to re-enable --skip-killed-from)"
            )
            return
        stale = 0
        for fid, rel_path in items:
            if not isinstance(rel_path, str) or not rel_path:
                stale += 1
                continue
            prior_hash = prior_digests.get(rel_path)
            if not isinstance(prior_hash, str) or not prior_hash:
                stale += 1
                continue
            now_hash = _current_digest(rel_path)
            if now_hash is not None and now_hash == prior_hash:
                accepted.add((rel_path, fid))
            else:
                stale += 1
        if stale:
            warnings.append(
                f"ignored {stale} stale killed entry/entries from {report_path} "
                "(source file changed or digest missing)"
            )

    for path in paths:
        raw = path.read_text(encoding="utf-8")
        stripped = raw.strip()
        if not stripped:
            raise ValueError(f"invalid report file for --skip-killed-from: {path}")
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
            report_items: list[tuple[str, str | None]] = []
            skipped_timeout_kills = 0
            for item in parsed["results"]:
                if not isinstance(item, dict):
                    raise ValueError(
                        f"invalid report entry in --skip-killed-from: {path}"
                    )
                if item.get("status") == "killed":
                    if item.get("evidence") == "timeout" and not include_timeout_killed:
                        skipped_timeout_kills += 1
                        continue
                    fid = item.get("id")
                    if not isinstance(fid, str) or not fid:
                        raise ValueError(
                            f"invalid killed ID in --skip-killed-from: {path}"
                        )
                    rel_path = item.get("path")
                    report_items.append(
                        (fid, rel_path if isinstance(rel_path, str) else None)
                    )
            if skipped_timeout_kills:
                warnings.append(
                    f"ignored {skipped_timeout_kills} timeout-killed entry/entries from {path} "
                    "(pass --timeout-as-killed to reuse timeout kills)"
                )
            _accept_report_items(path, report_items, parsed.get("file_digests"))
            continue
        saw_row = False
        jsonl_items: list[tuple[str, str | None]] = []
        jsonl_digests: object = None
        skipped_jsonl_timeout_kills = 0
        for lineno, line in enumerate(raw.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSONL report file for --skip-killed-from: {path}:{lineno}"
                ) from error
            row_type = row.get("type") if isinstance(row, dict) else None
            if (
                not isinstance(row, dict)
                or not isinstance(row_type, str)
                or row_type not in {"result", "summary", "error"}
            ):
                raise ValueError(
                    f"invalid JSONL row in --skip-killed-from: {path}:{lineno}"
                )
            saw_row = True
            if row_type == "summary" and "file_digests" in row:
                jsonl_digests = row["file_digests"]
            elif row_type == "result" and row.get("status") == "killed":
                if row.get("evidence") == "timeout" and not include_timeout_killed:
                    skipped_jsonl_timeout_kills += 1
                    continue
                fid = row.get("id")
                if not isinstance(fid, str) or not fid:
                    raise ValueError(
                        f"invalid killed ID in --skip-killed-from: {path}:{lineno}"
                    )
                rel_path = row.get("path")
                jsonl_items.append(
                    (fid, rel_path if isinstance(rel_path, str) else None)
                )
        if not saw_row:
            raise ValueError(f"invalid report file for --skip-killed-from: {path}")
        if skipped_jsonl_timeout_kills:
            warnings.append(
                f"ignored {skipped_jsonl_timeout_kills} timeout-killed entry/entries from {path} "
                "(pass --timeout-as-killed to reuse timeout kills)"
            )
        _accept_report_items(path, jsonl_items, jsonl_digests)
    return frozenset(accepted), tuple(warnings)


class Campaign:
    def __init__(
        self,
        root: Path,
        selection: Selection,
        options: Options,
        progress=None,
        notice=None,
    ):
        self.root = root.resolve()
        self.selection = selection
        self.options = options
        self.progress = progress
        self.notice = notice
        # Sites whose evaluation the instrumented baseline recorded.
        self._reach_probed: frozenset[str] = frozenset()

    def _rule_excluded(self, edit: Edit) -> bool:
        return edit.rule in self.options.excluded_rules or (
            edit.rule == "string-literal"
            and edit.message_literal
            and "string-literal:messages" in self.options.excluded_rules
        )

    def _rule_selected(self, edit: Edit) -> bool:
        """--rule selects first, then --exclude-rule removes."""
        return (
            not self.options.rules or edit.rule in self.options.rules
        ) and not self._rule_excluded(edit)

    def _observes_reach(self, site) -> bool:
        """Whether the baseline records if ``site`` was evaluated.

        The operands of arithmetic inside a comparison are observed by a tap that needs
        the bare expression in deterministic mode. What it records is copied to the reach
        observations after the baseline, for the edits that do not use the operands.
        """
        return (
            site.broad
            and not site.probe
            and not (self.options.deterministic and site.compare_arith_ctx is not None)
        )

    def _has_any_production_changes(self) -> bool:
        if not self.options.since:
            return bool(self.selection.paths)
        try:
            top_raw = git(self.root, "rev-parse", "--show-toplevel").rstrip(b"\r\n")
            git_top = Path(os.fsdecode(top_raw))
            commit = (
                git(
                    git_top,
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    f"{self.options.since}^{{commit}}",
                )
                .decode()
                .strip()
            )
            diff_names = git(
                git_top,
                "diff",
                "--no-renames",
                "--name-only",
                "-z",
                commit,
            ).split(b"\0")
            untracked_names = git(
                git_top,
                "ls-files",
                "-z",
                "--others",
                "--exclude-standard",
            ).split(b"\0")
        except ValueError:
            return False
        for raw in (*diff_names, *untracked_names):
            if not raw or not raw.endswith(b".py"):
                continue
            if not test_file(os.fsdecode(raw)):
                return True
        return False

    @staticmethod
    def _finalize_unchanged_results(
        report: Report,
        unchanged_edit_ids: set[str] | frozenset[str],
        *,
        interrupted: bool = False,
        compared_ids: set[str] | frozenset[str] = frozenset(),
    ) -> Report:
        if not unchanged_edit_ids:
            return report
        report.dispatched_total = len(report.results)
        report.dispatched_evaluated = sum(
            1 for r in report.results if r.status != "not-evaluated"
        )
        kept: list[Result] = []
        checked = 0
        weakened_found = 0
        weakened_inc = 0
        pending_cmp = 0
        not_eval = 0
        for item in report.results:
            if item.edit.id not in unchanged_edit_ids:
                kept.append(item)
                continue
            if item.status == "not-evaluated":
                not_eval += 1
                if item.prior_killed is not None:
                    kept.append(item)
                continue
            checked += 1
            if item.status == "weakened-test":
                weakened_found += 1
                kept.append(item)
            elif item.status in INCOMPLETE:
                weakened_inc += 1
                kept.append(item)
            elif (
                interrupted
                and item.status in GAPS | {"unreached"}
                and item.edit.rule != "git-revert"
                and not item.suppression
                and item.edit.id not in compared_ids
            ):
                pending_cmp += 1
                kept.append(
                    replace(
                        item,
                        status="not-evaluated",
                        evidence="interrupted",
                        detail="interrupted before weakened-test comparison",
                    )
                )
            elif item.prior_killed is not None:
                kept.append(item)
        report.results = kept
        report.weakened_checked = checked
        report.weakened_found = weakened_found
        report.weakened_incomplete = weakened_inc
        report.weakened_pending_comparison = pending_cmp
        report.weakened_not_evaluated = not_eval
        return report

    def _sites(self, root, *, include_unchanged=False):
        if not include_unchanged:
            return [
                site
                for path in self.selection.paths
                for site in discover(
                    load_source(root / path, root), self.options.profile
                )
                if self.selection.includes(path, site.line, site.end_line)
            ]
        paths = self.selection.all_paths or self.selection.paths
        return [
            site
            for path in paths
            for site in discover(load_source(root / path, root), self.options.profile)
            if self.selection.includes_requested(path, site.line, site.end_line)
        ]

    def _unfiltered_edits(self, sites, summaries, root, previous):
        edits = [
            edit
            for site in sites
            for edit in proposals(
                site,
                None
                if self.options.profile == "conventional"
                else summaries.get(site.id),
            )
        ]
        if self.options.undo_changes:
            edits.extend(reversions(root, self.selection, previous))
        return edits

    def _ignore_warnings(self, root, sites, all_edits) -> tuple[str, ...]:
        warnings: list[str] = []
        sites_by_path: dict[str, list] = {}
        for site in sites:
            sites_by_path.setdefault(site.source.path, []).append(site)
        active_by_path: dict[str, list] = {}
        excluded_by_path: dict[str, list] = {}
        for edit in all_edits:
            # A directive for a rule that --rule leaves out is still needed in other runs,
            # so its edits count as active here.
            if self._rule_excluded(edit):
                excluded_by_path.setdefault(edit.path, []).append(edit)
            else:
                active_by_path.setdefault(edit.path, []).append(edit)
        for path in self.selection.paths:
            source = load_source(root / path, root)
            warnings.extend(
                collect_ignore_warnings(
                    source,
                    sites_by_path.get(path, []),
                    active_by_path.get(path, []),
                    include_line=lambda src_ln, tgt_ln, p=path: (
                        self.selection.includes(p, tgt_ln, tgt_ln)
                        or self.selection.includes(p, src_ln, src_ln)
                    ),
                    excluded_edits=excluded_by_path.get(path, []),
                )
            )
        return tuple(warnings)

    def _resolve_skip_killed(
        self, snapshot_root: Path
    ) -> tuple[frozenset[tuple[str | None, str]], frozenset[str], tuple[str, ...]]:
        if self.options.audit:
            return frozenset(), frozenset(), ()
        entries: set[tuple[str | None, str]] = set()
        warnings: tuple[str, ...] = ()
        if self.options.skip_killed_paths:
            loaded, warnings = load_killed_entries(
                self.options.skip_killed_paths,
                root=snapshot_root,
                include_timeout_killed=self.options.timeout_as_killed,
            )
            entries.update(loaded)
        return frozenset(entries), self.options.skip_killed_ids, warnings

    def _profile_file_candidates(self, all_edits) -> dict[str, int]:
        active_edits = [edit for edit in all_edits if self._rule_selected(edit)]
        return _count_file_candidates(self.selection.paths, active_edits)

    def _edits_with_skipped(
        self,
        sites,
        summaries,
        root,
        previous,
        *,
        all_edits=None,
        skip_entries: frozenset[tuple[str | None, str]] = frozenset(),
        skip_ids: frozenset[str] | None = None,
    ):
        index, count = self.options.shard
        edits = (
            self._unfiltered_edits(sites, summaries, root, previous)
            if all_edits is None
            else all_edits
        )
        only_ids = frozenset(self.options.only_ids)
        eff_skip_ids = (
            frozenset()
            if self.options.audit
            else (self.options.skip_killed_ids if skip_ids is None else skip_ids)
        )
        eff_skip_entries = frozenset() if self.options.audit else skip_entries
        filtered = [
            edit
            for edit in edits
            if self._rule_selected(edit)
            and (not only_ids or edit.id in only_ids)
            and int(edit.id, 16) % count == index
        ]
        if not eff_skip_ids and not eff_skip_entries:
            return filtered, 0, frozenset()

        def _is_prior_killed(edit: Edit) -> bool:
            if edit.id in eff_skip_ids:
                return True
            return (edit.path, edit.id) in eff_skip_entries or (
                None,
                edit.id,
            ) in eff_skip_entries

        prior_matches = [edit for edit in filtered if _is_prior_killed(edit)]
        sampled_ids: frozenset[str] = frozenset()
        if self.options.sample_prior_killed > 0 and prior_matches:
            ordered = sorted(
                prior_matches,
                key=lambda edit: (stable_id("sample-prior-killed", edit.id), edit.id),
            )
            sampled_ids = frozenset(
                edit.id for edit in ordered[: self.options.sample_prior_killed]
            )
        kept = [
            edit
            for edit in filtered
            if not _is_prior_killed(edit) or edit.id in sampled_ids
        ]
        return kept, len(prior_matches) - len(sampled_ids), sampled_ids

    def _edits(self, sites, summaries, root, previous, *, all_edits=None):
        kept, _, _ = self._edits_with_skipped(
            sites, summaries, root, previous, all_edits=all_edits
        )
        return kept

    def _dynamic_edits_possible(self, sites) -> bool:
        if self.options.profile == "conventional":
            return False
        dynamic = {"comparison-threshold", "comparison-margin"}
        if self.options.rules:
            dynamic &= set(self.options.rules)
        if not dynamic - set(self.options.excluded_rules):
            return False
        return any(
            site.probe
            and isinstance(site.node, ast.Compare)
            and any(COMPARE[type(op)] in ORDERED for op in site.node.ops)
            for site in sites
        )

    def _previous(self, include_tests):
        if not self.options.since or not (self.options.undo_changes or include_tests):
            return {}
        sources = frozenset(self.selection.paths if self.options.undo_changes else ())
        return previous_files(self.root, self.options.since, sources, include_tests)

    def list(self):
        skip_entries, skip_ids, prior_warnings = self._resolve_skip_killed(self.root)
        sites = self._sites(self.root)
        previous = self._previous(include_tests=self.options.check_weakened)
        list_note = None
        if (
            self.options.since
            and self.options.check_weakened
            and any(test_file(name) for name in previous)
        ):
            list_note = (
                f"test files changed since {self.options.since}; running without --list "
                "will also check unchanged source files for weakened tests"
            )
        all_edits = self._unfiltered_edits(sites, {}, self.root, previous)
        ignore_warnings = self._ignore_warnings(self.root, sites, all_edits)
        edits, skipped_killed, sampled_ids = self._edits_with_skipped(
            sites,
            {},
            self.root,
            previous,
            all_edits=all_edits,
            skip_entries=skip_entries,
            skip_ids=skip_ids,
        )
        empty_reason = None
        if not edits:
            if not self.selection.paths:
                empty_reason = "no Python (.py) source files matched the selected scope"
            elif not sites and not self.options.undo_changes:
                empty_reason = "no mutation sites in the selected scope"
            elif skipped_killed:
                empty_reason = (
                    f"all {skipped_killed} mutation candidate(s) were already killed "
                    "in --skip-killed-from"
                )
            elif self.options.only_ids:
                empty_reason = NO_ID_MATCH
            else:
                empty_reason = "no mutation candidates matched after filtering"
        return Report(
            [
                Result(edit, "listed", "static", suppression=edit.ignore)
                for edit in edits
            ],
            sites=len(sites),
            skipped_killed=skipped_killed,
            sampled_prior_killed=len(sampled_ids),
            ignore_warnings=ignore_warnings,
            empty_reason=empty_reason,
            list_note=list_note,
            is_list=True,
            dynamic_edits_possible=self._dynamic_edits_possible(sites),
            ignore_likely_equivalent=self.options.ignore_likely_equivalent,
            file_digests=compute_file_digests(
                self.root, (edit.path for edit in edits)
            ),
            prior_warnings=prior_warnings,
            runner=self.options.runner,
            profile=self.options.profile,
            selected_files=tuple(self.selection.paths),
            file_candidates=self._profile_file_candidates(all_edits),
        )

    def run(self) -> Report:
        report = Report(
            ignore_likely_equivalent=self.options.ignore_likely_equivalent,
            runner=self.options.runner,
            profile=self.options.profile,
            selected_files=tuple(self.selection.paths),
        )
        runner: Runner | None = None
        mutants: list[Edit] | None = None
        try:
            with (
                tempfile.TemporaryDirectory(prefix="tmt-python-") as directory,
                ExitStack() as resources,
            ):
                workspace = Workspace(
                    self.root,
                    Path(directory),
                    self.options.output_files,
                    self.options.copy_exclude,
                    self.options.copy_include,
                )
                workspace.prepare()
                skip_entries, skip_ids, prior_warnings = self._resolve_skip_killed(
                    workspace.seed
                )
                previous = self._previous(include_tests=self.options.check_weakened)
                tests_changed = self.options.check_weakened and any(
                    test_file(name) for name in previous
                )
                changed_sites = self._sites(workspace.seed)
                changed_site_ids = {site.id for site in changed_sites}
                has_source_changes = bool(changed_sites) or self._has_any_production_changes()
                if tests_changed and self.options.since:
                    all_sites = self._sites(workspace.seed, include_unchanged=True)
                    sites = all_sites
                else:
                    sites = changed_sites
                unchanged_site_ids = {
                    site.id for site in sites if site.id not in changed_site_ids
                }
                report = Report(
                    sites=len(changed_sites) if changed_sites else len(sites),
                    auto_excluded=tuple(workspace.auto_excluded),
                    ignore_likely_equivalent=self.options.ignore_likely_equivalent,
                    prior_warnings=prior_warnings,
                    runner=self.options.runner,
                    profile=self.options.profile,
                    selected_files=tuple(self.selection.paths),
                )
                if not sites and (
                    not self.options.undo_changes or not self.selection.paths
                ):
                    report.ignore_warnings = self._ignore_warnings(
                        workspace.seed, sites, []
                    )
                    report.empty_reason = (
                        "no Python (.py) source files matched the selected scope"
                        if not self.selection.paths
                        else "no mutation sites in the selected scope"
                    )
                    report.file_candidates = _count_file_candidates(
                        self.selection.paths, ()
                    )
                    return report
                initial_timeout = (
                    self.options.baseline_timeout
                    if self.options.baseline_timeout is not None
                    else (300.0 if self.options.timeout is None else self.options.timeout)
                )
                runner = Runner(
                    workspace,
                    initial_timeout,
                    self.options.test_args,
                    kill_grace=self.options.kill_grace,
                    after_abnormal_exit=self.options.after_abnormal_exit,
                    after_failed_trial=self.options.after_failed_trial,
                )
                resources.callback(runner.close)
                started = monotonic()
                target_paths = sorted({site.source.path for site in sites})
                baseline = runner.execute(
                    coverage_paths=target_paths,
                    save_log=self.options.baseline_log,
                    track_progress=True,
                )
                baseline_elapsed = monotonic() - started
                if not baseline.passed:
                    if baseline.timed_out:
                        summary = (
                            f"ordinary pytest baseline timed out after {initial_timeout:g}s "
                            "(increase with --baseline-timeout)"
                        )
                    elif (
                        baseline.code == 0
                        and baseline.collected
                        and baseline.called_count == 0
                        and baseline.skipped_count > 0
                    ):
                        summary = (
                            f"ordinary pytest baseline had 0 runnable tests "
                            f"({baseline.skipped_count} skipped)"
                        )
                    else:
                        summary = "ordinary pytest baseline did not pass"
                    raise BaselineError(
                        "ordinary",
                        summary,
                        baseline,
                        self.options.baseline_log,
                        report.auto_excluded,
                        hook_warnings=tuple(runner.hook_warnings),
                        graceful_timeouts=runner.graceful_timeouts,
                        forced_kills=runner.forced_kills,
                        elapsed_seconds=baseline_elapsed,
                        timeout_seconds=initial_timeout,
                        snapshot_missing=snapshot_missing_paths(baseline, workspace),
                    )
                if baseline.log_save_error is not None:
                    raise OSError(
                        f"could not write baseline log {self.options.baseline_log}: "
                        f"{baseline.log_save_error}"
                    )
                report.tests = len(baseline.collected)
                trial_timeout = (
                    max(5.0, 5.0 + 5.0 * baseline_elapsed)
                    if self.options.timeout is None
                    else self.options.timeout
                )
                prechecked_older = None
                keep_only_sampled_unchanged = False
                if tests_changed and self.options.since and unchanged_site_ids:
                    older_runner, has_shared_basetemp = self._prepare_previous_runner(
                        workspace, previous, timeout=trial_timeout, resources=resources
                    )
                    older_baseline = older_runner.execute()
                    if (
                        not older_baseline.passed
                        and has_source_changes
                        and not older_baseline.timed_out
                        and older_baseline.code in (1, 2, 4, 5)
                    ):
                        report.graceful_timeouts += older_runner.graceful_timeouts
                        report.forced_kills += older_runner.forced_kills
                        report.hook_warnings = (
                            *report.hook_warnings,
                            *older_runner.hook_warnings,
                        )
                        older_runner.close()
                        tests_changed = False
                        report.weakened_skipped_reason = "incompatible_previous_tests"
                        report.weakened_note = (
                            f"skipped weakened-test checks (previous tests since "
                            f"{self.options.since} did not pass against current code)"
                        )
                        if self.options.sample_prior_killed > 0 and (
                            skip_ids or skip_entries
                        ):
                            keep_only_sampled_unchanged = True
                            report.sites = len(changed_sites)
                        else:
                            sites = changed_sites
                            unchanged_site_ids = set()
                            report.sites = len(sites)
                            if not sites and (
                                not self.options.undo_changes or not self.selection.paths
                            ):
                                report.empty_reason = (
                                    "no mutation sites in the selected scope"
                                )
                                return report
                    else:
                        prechecked_older = (
                            older_runner,
                            older_baseline,
                            has_shared_basetemp,
                        )
                observe = {}
                extra_observe = {}
                for site in sites:
                    node = site.node
                    loc = [
                        node.lineno,
                        node.col_offset,
                        node.end_lineno,
                        node.end_col_offset,
                    ]
                    if site.probe:
                        observe.setdefault(site.source.path, []).append((loc, site.id))
                    if self._observes_reach(site):
                        extra_observe.setdefault(site.source.path, []).append(
                            {"kind": "reach", "loc": loc, "site": site.reach_id}
                        )
                    if not self.options.deterministic:
                        continue
                    if site.pure_condition:
                        extra_observe.setdefault(site.source.path, []).append(
                            {
                                "kind": "condition",
                                "loc": loc,
                                "site": f"{site.id}:cond",
                            }
                        )
                    if site.bool_probe:
                        extra_observe.setdefault(site.source.path, []).append(
                            {
                                "kind": "boolop",
                                "loc": loc,
                                "site": f"{site.id}:bool",
                                "arity": len(node.values),
                                "is_and": isinstance(node.op, ast.And),
                                "pure_terms": [
                                    is_pure_condition_ast(v) for v in node.values
                                ],
                            }
                        )
                    if site.chain_probe:
                        extra_observe.setdefault(site.source.path, []).append(
                            {
                                "kind": "chain",
                                "loc": loc,
                                "site": site.id,
                                "ops": len(node.ops),
                                "op_names": [COMPARE[type(o)] for o in node.ops],
                            }
                        )
                    if site.compare_arith_ctx is not None:
                        arith_kind, _parent_id, cmp_op, is_left, cmp_node = (
                            site.compare_arith_ctx
                        )
                        cmp_loc = [
                            cmp_node.lineno,
                            cmp_node.col_offset,
                            cmp_node.end_lineno,
                            cmp_node.end_col_offset,
                        ]
                        if arith_kind == "binop":
                            alt_ops = [op.__name__ for op in BINARY.get(type(node.op), ())]
                        elif isinstance(node.op, ast.Invert):
                            alt_ops = ["Identity"]
                        elif isinstance(node.op, ast.UAdd):
                            alt_ops = ["USub"]
                        else:
                            alt_ops = ["UAdd"]
                        if alt_ops:
                            extra_observe.setdefault(site.source.path, []).append(
                                {
                                    "kind": "arith",
                                    "loc": loc,
                                    "compare_loc": cmp_loc,
                                    "site": f"{site.id}:arith",
                                    "arith_kind": arith_kind,
                                    "op": type(node.op).__name__,
                                    "alt_ops": alt_ops,
                                    "cmp_op": cmp_op,
                                    "is_left": is_left,
                                }
                            )
                self._reach_probed = frozenset(
                    site.reach_id for site in sites if self._observes_reach(site)
                )
                probe_timeout = initial_timeout
                runner.timeout = probe_timeout
                probe_started = monotonic()
                probe = (
                    runner.execute(
                        observations=observe,
                        extra_observations=extra_observe,
                        save_log=self.options.baseline_log,
                        track_progress=True,
                    )
                    if (observe or extra_observe)
                    else baseline
                )
                probe_elapsed = monotonic() - probe_started
                runner.timeout = trial_timeout
                if not probe.passed or probe.signature != baseline.signature:
                    sig_diff = (
                        describe_signature_diff(probe, baseline)
                        if not probe.timed_out and probe.signature != baseline.signature
                        else None
                    )
                    if probe.timed_out:
                        summary = (
                            f"instrumented pytest baseline timed out after {probe_timeout:g}s "
                            "(increase with --baseline-timeout)"
                        )
                    elif sig_diff is not None:
                        summary = (
                            f"instrumented pytest baseline differed ({sig_diff['summary']})"
                        )
                    else:
                        summary = "instrumented pytest baseline did not pass"
                    raise BaselineError(
                        "instrumented",
                        summary,
                        probe,
                        self.options.baseline_log,
                        report.auto_excluded,
                        hook_warnings=tuple(runner.hook_warnings),
                        graceful_timeouts=runner.graceful_timeouts,
                        forced_kills=runner.forced_kills,
                        signature_diff=sig_diff,
                        elapsed_seconds=probe_elapsed,
                        timeout_seconds=probe_timeout,
                        ordinary_elapsed_seconds=baseline_elapsed,
                        snapshot_missing=snapshot_missing_paths(probe, workspace),
                    )
                if probe.log_save_error is not None:
                    raise OSError(
                        f"could not write baseline log {self.options.baseline_log}: "
                        f"{probe.log_save_error}"
                    )
                baseline = replace(
                    baseline,
                    spawned=baseline.spawned or probe.spawned,
                    spawned_globally=baseline.spawned_globally or probe.spawned_globally,
                    spawned_tests=tuple(
                        sorted(set(baseline.spawned_tests) | set(probe.spawned_tests))
                    ),
                    bypassed=baseline.bypassed or probe.bypassed,
                    spawns_inert=all(
                        run.spawns_inert for run in (baseline, probe) if run.spawned
                    ),
                    spawned_commands=tuple(
                        dict.fromkeys(baseline.spawned_commands + probe.spawned_commands)
                    ),
                )
                # The tap that observes arithmetic replaces the reach tap of its expression, so
                # every edit of that expression counts as evaluated when it recorded one.
                probe.extra_observations.update(
                    (site.reach_id, True)
                    for site in sites
                    if site.compare_arith_ctx is not None
                    and f"{site.id}:arith" in probe.extra_observations
                )
                all_edits = self._unfiltered_edits(
                    sites, probe.observations, workspace.seed, previous
                )
                report.ignore_warnings = self._ignore_warnings(
                    workspace.seed, sites, all_edits
                )
                mutants, skipped_killed, sampled_prior_ids = self._edits_with_skipped(
                    sites,
                    probe.observations,
                    workspace.seed,
                    previous,
                    all_edits=all_edits,
                    skip_entries=skip_entries,
                    skip_ids=skip_ids,
                )
                report.skipped_killed = skipped_killed
                report.sampled_prior_killed = len(sampled_prior_ids)
                report.file_digests = compute_file_digests(
                    workspace.seed, (edit.path for edit in mutants)
                )
                report.file_candidates = self._profile_file_candidates(all_edits)
                if not mutants:
                    if skipped_killed:
                        report.empty_reason = (
                            f"all {skipped_killed} mutation candidate(s) were already killed "
                            "in --skip-killed-from"
                        )
                    elif self.options.only_ids:
                        report.empty_reason = NO_ID_MATCH
                    else:
                        report.empty_reason = "no mutation candidates matched after filtering"
                    return report
                unchanged_edit_ids = {
                    edit.id
                    for edit in mutants
                    if edit.rule != "git-revert"
                    and not self.selection.includes(edit.path, edit.line, edit.end_line)
                }
                if unchanged_site_ids:
                    unchanged_edit_ids |= {
                        edit.id for edit in mutants if edit.site_id in unchanged_site_ids
                    }
                if keep_only_sampled_unchanged and unchanged_edit_ids:
                    mutants = [
                        edit
                        for edit in mutants
                        if edit.id not in unchanged_edit_ids
                        or edit.id in sampled_prior_ids
                    ]
                    unchanged_edit_ids = set()
                    report.file_digests = compute_file_digests(
                        workspace.seed, (edit.path for edit in mutants)
                    )
                    if not mutants:
                        report.empty_reason = (
                            f"all {skipped_killed} mutation candidate(s) were already killed "
                            "in --skip-killed-from"
                            if skipped_killed
                            else "no mutation candidates matched after filtering"
                        )
                        return report
                reason, report.observation_warning = observation_warnings(
                    mutants,
                    baseline,
                    workspace.seed,
                    deterministic=self.options.deterministic,
                )
                if self.options.deterministic:
                    report.pruning_warning = reason
                if report.observation_warning is not None:
                    self._notify(report.observation_warning)
                checkpoint_path = self.options.checkpoint
                if checkpoint_path:
                    configuration = {
                        key: value
                        for key, value in asdict(self.options).items()
                        if key
                        not in {
                            "after_abnormal_exit",
                            "baseline_timeout",
                            "checkpoint",
                            "checkpoint_reset_on_mismatch",
                            "ignore_likely_equivalent",
                            "jobs",
                            "kill_grace",
                            "only_ids",
                            "output_files",
                            "quiet",
                            "baseline_log",
                            "skip_killed_ids",
                            "skip_killed_paths",
                        }
                    }
                    configuration["baseline"] = (
                        baseline.signature,
                        baseline.spawned,
                        baseline.bypassed,
                        baseline.spawned_globally,
                        baseline.spawned_tests,
                        baseline.spawns_inert,
                    )
                    configuration["observations"] = probe.observation_digest
                    configuration["sampled_prior_ids"] = sorted(sampled_prior_ids)
                    journal = Checkpoint(
                        checkpoint_path,
                        identity(workspace.seed, configuration, mutants),
                        reset_on_mismatch=self.options.checkpoint_reset_on_mismatch,
                        validate=validate_checkpoint_result,
                    )
                else:
                    journal = nullcontext()
                with journal as checkpoint:
                    if checkpoint and checkpoint.reset:
                        report.checkpoint_reset = True
                    if self.options.runner == "forkserver" and any(
                        not checkpoint
                        or edit.id not in checkpoint.records
                        or edit.id in sampled_prior_ids
                        for edit in mutants
                    ):
                        report.forkserver_warning = runner.enable_forkserver(
                            probe, observe, extra_observe
                        )
                        if report.forkserver_warning is not None:
                            self._notify(
                                f"using fresh subprocesses ({report.forkserver_warning})"
                            )
                    if (
                        unchanged_edit_ids
                        and self.notice is not None
                        and not self.options.quiet
                    ):
                        scoped_total = len(mutants) - len(unchanged_edit_ids)
                        self.notice(
                            f"checking {scoped_total} scoped + {len(unchanged_edit_ids)} "
                            f"unchanged candidate(s) for weakened tests since "
                            f"{self.options.since} (pass --no-weakened-tests to check "
                            "changed lines only)"
                        )
                    if self.notice is not None and not self.options.quiet:
                        resumed_count = (
                            sum(
                                1
                                for edit in mutants
                                if edit.id not in sampled_prior_ids
                                and edit.id in checkpoint.records
                            )
                            if checkpoint
                            else 0
                        )
                        pending_count = len(mutants) - resumed_count
                        eta_notice = format_initial_eta_notice(
                            pending_count,
                            baseline_elapsed,
                            self.options.jobs,
                            resumed=resumed_count,
                        )
                        if eta_notice is not None:
                            self.notice(eta_notice)
                    self._dispatch(
                        mutants,
                        probe.observations,
                        runner,
                        baseline,
                        report,
                        checkpoint,
                        probe.extra_observations,
                        probe.chain_hits,
                        bypass_checkpoint_ids=sampled_prior_ids,
                        unchanged_edit_ids=frozenset(unchanged_edit_ids),
                    )
                if tests_changed:
                    if not report.interrupted:
                        self._weakened(
                            report,
                            workspace,
                            previous,
                            unchanged_edit_ids,
                            has_source_changes=has_source_changes,
                            timeout=runner.timeout,
                            prechecked=prechecked_older,
                        )
                    else:
                        if prechecked_older is not None:
                            older_runner, _, _ = prechecked_older
                            report.graceful_timeouts += older_runner.graceful_timeouts
                            report.forced_kills += older_runner.forced_kills
                            report.hook_warnings = (
                                *report.hook_warnings,
                                *older_runner.hook_warnings,
                            )
                        self._finalize_unchanged_results(
                            report, unchanged_edit_ids, interrupted=True
                        )
                return report
        except KeyboardInterrupt:
            if runner is not None:
                runner.cancel()
            report.interrupted = True
            if mutants and not report.results:
                report.results = [
                    Result(
                        edit,
                        "not-evaluated",
                        "interrupted",
                        detail="interrupted before evaluation",
                        suppression=edit.ignore,
                    )
                    for edit in mutants
                ]
            return report
        finally:
            if report.results:
                report.suppressed_killed = sum(
                    1 for r in report.results if r.status == "killed" and r.edit.ignore
                )
            if runner is not None:
                report.graceful_timeouts += runner.graceful_timeouts
                report.forced_kills += runner.forced_kills
                report.forkserver_runs = runner.forkserver_runs
                report.hook_warnings = (*report.hook_warnings, *runner.hook_warnings)

    def _notify(self, message: str) -> None:
        if self.notice is not None and not self.options.quiet:
            self.notice(message)

    def _dispatch(
        self,
        mutants,
        observations,
        runner,
        baseline,
        report,
        checkpoint,
        extra_observations=None,
        chain_hits=None,
        *,
        bypass_checkpoint_ids: frozenset[str] = frozenset(),
        unchanged_edit_ids: frozenset[str] = frozenset(),
    ):
        pool = ThreadPoolExecutor(max_workers=self.options.jobs)
        pool_closed = False
        jobs = {}
        completed = {}
        done = 0
        killed_so_far = 0
        gaps_so_far = 0
        incomplete_so_far = 0
        scoped_total = sum(1 for e in mutants if e.id not in unchanged_edit_ids)
        weakened_total = len(mutants) - scoped_total
        scoped_done = 0
        scoped_killed = 0
        scoped_gaps = 0
        scoped_incomplete = 0
        weakened_done = 0
        weakened_killed = 0
        weakened_gaps = 0
        weakened_incomplete = 0
        progress_accepts_breakdown = False
        if self.progress is not None:
            try:
                sig = inspect.signature(self.progress)
                progress_accepts_breakdown = (
                    "breakdown" in sig.parameters
                    or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                )
            except (TypeError, ValueError):
                progress_accepts_breakdown = False

        def _record_outcome(idx, outcome, probe_runs, source_runs, pruned, audited):
            nonlocal done, killed_so_far, gaps_so_far, incomplete_so_far
            nonlocal scoped_done, scoped_killed, scoped_gaps, scoped_incomplete
            nonlocal weakened_done, weakened_killed, weakened_gaps, weakened_incomplete
            if (
                outcome.edit.id in bypass_checkpoint_ids
                and outcome.status != "not-evaluated"
            ):
                if outcome.status in INCOMPLETE:
                    pk_info = {
                        "status": "killed",
                        "disagreed": False,
                        "inconclusive": True,
                    }
                else:
                    pk_info = {
                        "status": "killed",
                        "disagreed": outcome.status != "killed",
                    }
                outcome = replace(outcome, prior_killed=pk_info)
            completed[idx] = outcome
            done += 1
            is_killed = outcome.status == "killed"
            is_gap = outcome.status in GAPS
            is_inc = outcome.status in INCOMPLETE
            killed_so_far += is_killed
            gaps_so_far += is_gap
            incomplete_so_far += is_inc
            if outcome.edit.id in unchanged_edit_ids:
                weakened_done += 1
                weakened_killed += is_killed
                weakened_gaps += is_gap
                weakened_incomplete += is_inc
            else:
                scoped_done += 1
                scoped_killed += is_killed
                scoped_gaps += is_gap
                scoped_incomplete += is_inc
            report.probe_replays += probe_runs
            report.source_runs += source_runs
            report.avoided += pruned and outcome.status == "input-gap"
            report.audit_runs += audited
            if (
                checkpoint
                and outcome.status not in INCOMPLETE
                and outcome.edit.id not in bypass_checkpoint_ids
            ):
                checkpoint.store(
                    outcome.edit.id,
                    {
                        "status": outcome.status,
                        "evidence": outcome.evidence,
                        "detail": outcome.detail,
                        "witness": outcome.witness,
                        "has_sample": outcome.observed_operands is not None,
                        "test": outcome.test,
                    },
                )

        try:
            for index, edit in enumerate(mutants):
                obs = observations.get(edit.site_id)
                cached = (
                    checkpoint.records.get(edit.id)
                    if checkpoint and edit.id not in bypass_checkpoint_ids
                    else None
                )
                if cached is not None:
                    if cached.get("status") not in GAPS | {"killed", "unreached"}:
                        raise ValueError(f"invalid checkpoint verdict for {edit.id}")
                    use_sample = cached.get("has_sample", True)
                    if use_sample:
                        _, sample, obs_test = _evaluate_observation(
                            edit, observations, extra_observations, chain_hits
                        )
                    else:
                        sample, obs_test = None, None
                    completed[index] = Result(
                        edit,
                        cached["status"],
                        cached["evidence"],
                        detail=cached.get("detail", ""),
                        test=sample[2] if sample else cached.get("test", obs_test),
                        observed_operands=sample,
                        witness=cached.get("witness"),
                        suppression=edit.ignore,
                    )
                    report.resumed += 1
                else:
                    jobs[
                        pool.submit(
                            self._evaluate,
                            edit,
                            obs,
                            runner,
                            baseline,
                            observations,
                            extra_observations,
                            chain_hits,
                            force_replay=edit.id in bypass_checkpoint_ids,
                        )
                    ] = index
            total = len(mutants)
            done = len(completed)
            killed_so_far = sum(r.status == "killed" for r in completed.values())
            gaps_so_far = sum(r.status in GAPS for r in completed.values())
            incomplete_so_far = sum(r.status in INCOMPLETE for r in completed.values())
            scoped_done = sum(
                1 for r in completed.values() if r.edit.id not in unchanged_edit_ids
            )
            scoped_killed = sum(
                r.status == "killed"
                for r in completed.values()
                if r.edit.id not in unchanged_edit_ids
            )
            scoped_gaps = sum(
                r.status in GAPS
                for r in completed.values()
                if r.edit.id not in unchanged_edit_ids
            )
            scoped_incomplete = sum(
                r.status in INCOMPLETE
                for r in completed.values()
                if r.edit.id not in unchanged_edit_ids
            )
            weakened_done = done - scoped_done
            weakened_killed = killed_so_far - scoped_killed
            weakened_gaps = gaps_so_far - scoped_gaps
            weakened_incomplete = incomplete_so_far - scoped_incomplete
            last_report = monotonic()
            for future in as_completed(jobs):
                outcome, probe_runs, source_runs, pruned, audited = future.result()
                _record_outcome(
                    jobs[future], outcome, probe_runs, source_runs, pruned, audited
                )
                now = monotonic()
                if (
                    self.progress is not None
                    and not self.options.quiet
                    and (now - last_report >= 2.0)
                ):
                    if weakened_total > 0 and progress_accepts_breakdown:
                        self.progress(
                            done,
                            total,
                            killed_so_far,
                            gaps_so_far,
                            incomplete_so_far,
                            breakdown={
                                "scoped_done": scoped_done,
                                "scoped_total": scoped_total,
                                "scoped_killed": scoped_killed,
                                "scoped_gaps": scoped_gaps,
                                "scoped_incomplete": scoped_incomplete,
                                "weakened_done": weakened_done,
                                "weakened_total": weakened_total,
                                "weakened_killed": weakened_killed,
                                "weakened_gaps": weakened_gaps,
                                "weakened_incomplete": weakened_incomplete,
                            },
                        )
                    else:
                        self.progress(
                            done, total, killed_so_far, gaps_so_far, incomplete_so_far
                        )
                    last_report = now
            report.results = [completed[i] for i in range(len(mutants))]
        except KeyboardInterrupt:
            runner.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            pool_closed = True
            interrupted_in_flight = {}
            for future, idx in jobs.items():
                if idx in completed or not future.done() or future.cancelled():
                    continue
                if future.exception() is not None:
                    continue
                outcome, probe_runs, source_runs, pruned, audited = future.result()
                if outcome.status == "not-evaluated":
                    report.probe_replays += probe_runs
                    report.source_runs += source_runs
                    report.audit_runs += audited
                    interrupted_in_flight[idx] = outcome
                    continue
                _record_outcome(
                    idx, outcome, probe_runs, source_runs, pruned, audited
                )
            report.interrupted = True
            report.results = [
                completed[i]
                if i in completed
                else interrupted_in_flight[i]
                if i in interrupted_in_flight
                else Result(
                    mutants[i],
                    "not-evaluated",
                    "interrupted",
                    detail="interrupted before evaluation",
                    suppression=mutants[i].ignore,
                )
                for i in range(len(mutants))
            ]
        except BaseException:
            runner.cancel()
            raise
        finally:
            if not pool_closed:
                pool.shutdown(wait=True, cancel_futures=True)

    def _prepare_previous_runner(
        self,
        workspace: Workspace,
        previous: dict[str, bytes | None],
        *,
        timeout: float,
        resources: ExitStack | None = None,
    ) -> tuple[Runner, bool]:
        storage = workspace.storage / "previous"
        storage.mkdir(exist_ok=True)
        older = Workspace(workspace.root, storage)
        if older.seed.exists():
            shutil.rmtree(older.seed)
        shutil.copytree(workspace.seed, older.seed, symlinks=True)
        matches_copy_exclude = compile_exclude_matcher(
            workspace.root, self.options.copy_exclude
        )
        for name, data in previous.items():
            if not test_file(name):
                continue
            rel_parts = Path(name)
            candidates_rel = [
                name,
                *(p.as_posix() for p in rel_parts.parents if p.as_posix() != "."),
            ]
            if any(matches_copy_exclude(part) for part in candidates_rel):
                continue
            path = older.seed / name
            if not path.resolve().is_relative_to(older.seed):
                raise ValueError(f"test path escapes snapshot: {name}")
            if path.is_symlink():
                path.unlink()
            if data is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            elif path.is_file():
                path.unlink()

        older_runner = Runner(
            older,
            timeout,
            self.options.test_args,
            kill_grace=self.options.kill_grace,
            after_abnormal_exit=self.options.after_abnormal_exit,
            after_failed_trial=self.options.after_failed_trial,
        )
        if resources is not None:
            resources.callback(older_runner.close)
        has_shared_basetemp = any(
            token == "--basetemp" or token.startswith("--basetemp=")
            for token in self.options.test_args
        ) or "--basetemp" in os.environ.get("PYTEST_ADDOPTS", "")
        if not has_shared_basetemp:
            for cfg_name in ("pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini"):
                cfg_path = workspace.root / cfg_name
                if cfg_path.is_file():
                    try:
                        if "--basetemp" in cfg_path.read_text(
                            encoding="utf-8", errors="ignore"
                        ):
                            has_shared_basetemp = True
                            break
                    except OSError:
                        pass
        return older_runner, has_shared_basetemp

    def _weakened(
        self,
        report,
        workspace,
        previous,
        unchanged_edit_ids=frozenset(),
        *,
        has_source_changes=True,
        timeout=30.0,
        prechecked=None,
    ):
        candidates = [
            r
            for r in report.results
            if r.status in GAPS | {"unreached"}
            and r.edit.rule != "git-revert"
            and not r.suppression
        ]
        if not candidates:
            if prechecked is not None:
                older_runner, _, _ = prechecked
                report.graceful_timeouts += older_runner.graceful_timeouts
                report.forced_kills += older_runner.forced_kills
                report.hook_warnings = (
                    *report.hook_warnings,
                    *older_runner.hook_warnings,
                )
            self._finalize_unchanged_results(report, unchanged_edit_ids)
            return

        owns_runner = prechecked is None
        if prechecked is None:
            runner, has_shared_basetemp = self._prepare_previous_runner(
                workspace, previous, timeout=timeout
            )
            baseline = None
        else:
            runner, baseline, has_shared_basetemp = prechecked

        replacements = {}
        compared_ids: set[str] = set()
        try:
            if baseline is None:
                baseline = runner.execute()
            if not baseline.passed:
                incompatible = (
                    has_source_changes
                    and not baseline.timed_out
                    and baseline.code in (1, 2, 4, 5)
                )
                if incompatible:
                    report.weakened_skipped_reason = "incompatible_previous_tests"
                    if not report.weakened_note and self.options.since:
                        report.weakened_note = (
                            f"skipped weakened-test checks (previous tests since "
                            f"{self.options.since} did not pass against current code)"
                        )
                    if unchanged_edit_ids:
                        report.results = [
                            r
                            for r in report.results
                            if r.edit.id not in unchanged_edit_ids
                            or r.prior_killed is not None
                        ]
                    return
                for current in candidates:
                    pk = (
                        {
                            **current.prior_killed,
                            "current_status": current.status,
                            "current_evidence": current.evidence,
                        }
                        if current.prior_killed is not None
                        else None
                    )
                    replacements[current.edit.id] = replace(
                        current,
                        status="error",
                        evidence="previous-tests",
                        detail=f"previous pytest baseline did not pass: {baseline.detail}",
                        prior_killed=pk,
                    )
                report.results = [replacements.get(r.edit.id, r) for r in report.results]
                self._finalize_unchanged_results(report, unchanged_edit_ids)
                return

            def _run_one(current):
                return current, runner.execute(
                    "physical",
                    edit=current.edit,
                    trace_subprocesses=self.options.trace_subprocesses,
                )

            def _record_weakened(current, trial):
                report.source_runs += 1
                verdict = trial_status(trial, baseline)
                if verdict == "failed":
                    pk = (
                        {
                            **current.prior_killed,
                            "current_status": current.status,
                            "current_evidence": current.evidence,
                        }
                        if current.prior_killed is not None
                        else None
                    )
                    replacements[current.edit.id] = replace(
                        current,
                        status="weakened-test",
                        evidence="previous-tests",
                        prior_killed=pk,
                        reached_by_current=(current.status != "unreached"),
                    )
                elif verdict != "passed":
                    pk = (
                        {
                            **current.prior_killed,
                            "current_status": current.status,
                            "current_evidence": current.evidence,
                        }
                        if current.prior_killed is not None
                        else None
                    )
                    replacements[current.edit.id] = replace(
                        current,
                        status="error",
                        evidence="previous-tests",
                        detail=trial.detail,
                        prior_killed=pk,
                    )
                compared_ids.add(current.edit.id)

            workers = (
                1
                if has_shared_basetemp
                else min(max(1, self.options.jobs), 4, len(candidates))
            )
            if workers <= 1:
                for current in candidates:
                    _, trial = _run_one(current)
                    _record_weakened(current, trial)
            else:
                pool = ThreadPoolExecutor(max_workers=workers)
                pool_closed = False
                try:
                    futures = [pool.submit(_run_one, current) for current in candidates]
                    for future in as_completed(futures):
                        current, trial = future.result()
                        _record_weakened(current, trial)
                    pool.shutdown(wait=True)
                    pool_closed = True
                finally:
                    if not pool_closed:
                        runner.cancel()
                        pool.shutdown(wait=True, cancel_futures=True)
            report.results = [replacements.get(r.edit.id, r) for r in report.results]
            self._finalize_unchanged_results(report, unchanged_edit_ids)
        except KeyboardInterrupt:
            runner.cancel()
            report.interrupted = True
            report.results = [replacements.get(r.edit.id, r) for r in report.results]
            self._finalize_unchanged_results(
                report,
                unchanged_edit_ids,
                interrupted=True,
                compared_ids=compared_ids,
            )
        finally:
            report.graceful_timeouts += runner.graceful_timeouts
            report.forced_kills += runner.forced_kills
            report.hook_warnings = (*report.hook_warnings, *runner.hook_warnings)
            if owns_runner:
                runner.close()

    def _evaluate(
        self,
        edit: Edit,
        obs: Observation | None,
        runner: Runner,
        baseline: Trial,
        observations: dict[str, Observation] | None = None,
        extra_observations: dict[str, object] | None = None,
        chain_hits: dict[str, tuple[int, bool]] | None = None,
        *,
        force_replay: bool = False,
    ):
        if getattr(runner, "cancelled", False):
            return (
                Result(
                    edit,
                    "not-evaluated",
                    "interrupted",
                    detail="interrupted before evaluation",
                    suppression=edit.ignore,
                ),
                0,
                0,
                False,
                False,
            )
        hook_error = getattr(runner, "failed_trial_hook_error", None)
        if hook_error is not None:
            return (
                Result(
                    edit,
                    "error",
                    "source-replay",
                    detail=(
                        "aborted after --after-failed-trial hook failed: "
                        f"{hook_error}"
                    ),
                    suppression=edit.ignore,
                ),
                0,
                0,
                False,
                False,
            )
        has_obs = bool(
            edit.site_id or (edit.obs_site_id and self.options.deterministic)
        )
        route = "probe" if has_obs else "source"
        sample = None
        obs_test = None
        observation = "unknown"
        all_obs = (
            observations
            if observations is not None
            else ({edit.site_id: obs} if edit.site_id and obs is not None else {})
        )
        spawns_clear = not baseline.spawned or _spawns_unrelated(
            edit, baseline, runner.workspace.seed
        )
        can_use_obs = has_obs and spawns_clear and not baseline.bypassed

        def observation_lost(trial: Trial) -> bool:
            return trial.bypassed or (
                trial.spawned
                and not (
                    baseline.spawned
                    and spawns_clear
                    and _inert_trial_spawns(trial, baseline)
                )
            )

        obs_verdict = "unknown"
        if can_use_obs:
            obs_verdict, sample, obs_test = _evaluate_observation(
                edit, all_obs, extra_observations, chain_hits
            )
            if obs_verdict in {"same", "changed"}:
                observation = obs_verdict
        selected = (
            _affected_tests(edit, baseline, runner)
            if self.options.deterministic and not self.options.verify_survivors
            else None
        )
        # A verdict other than `unreached` is based on a recorded evaluation, even when it
        # is `unknown`. Coverage misses code in threads that started without `threading`.
        evaluated = edit.reach_id in (extra_observations or {}) or (
            can_use_obs and obs_verdict != "unreached"
        )
        if evaluated and selected == ():
            selected = None
        line_covered = selected is not None and len(selected) > 0
        unreached_probe = (
            route == "probe"
            and obs_verdict == "unreached"
            and not evaluated
            and (not line_covered or edit.obs_kind == "chain-literal")
            and bool(baseline.collected)
            and not baseline.spawned
            and not baseline.bypassed
            and not baseline.startup_hooks
        )
        unreached_by_coverage = (
            selected is not None
            and len(selected) == 0
            and not baseline.spawned
        )
        # The default profile runs its operator edits through the overlay, and only where
        # the instrumented baseline evaluated the expression.
        broad = self.options.profile == "targeted" and edit.broad
        unevaluated = (
            broad
            and edit.reach_id in self._reach_probed
            and edit.reach_id not in (extra_observations or {})
            and bool(baseline.collected)
            and spawns_clear
            and not baseline.bypassed
            and not baseline.startup_hooks
        )
        pruned_unreached = (
            (
                unevaluated
                or (unreached_probe or unreached_by_coverage)
                and self.options.deterministic
            )
            and not self.options.verify_survivors
            and not force_replay
        )
        pruned = (
            self.options.profile != "conventional"
            and observation == "same"
            and self.options.deterministic
            and not self.options.verify_survivors
            and not force_replay
        )
        probe_runs = source_runs = 0
        storage = None
        if pruned_unreached:
            status, evidence, detail = "unreached", "observed", ""
        elif pruned:
            status, evidence, detail = "input-gap", "observed", ""
        else:
            overlay = broad or (
                self.options.deterministic
                and route == "probe"
                and self.options.profile != "source-only"
                and edit.is_expression
                and edit.obs_kind
                not in {"bool-operand", "bool-operator", "chain-op", "condition-const"}
            )
            storage = (
                "overlay"
                if overlay and not baseline.spawned and not baseline.bypassed
                else "physical"
            )
            filtered_flags = (
                _filter_pytest_flags(self.options.test_args)
                if selected is not None
                and 0 < len(selected) < len(baseline.collected)
                else None
            )
            use_subset = filtered_flags is not None
            if use_subset:
                trial_args = ("-x", *selected, *filtered_flags)
                expected_baseline = _subset_baseline(baseline, selected)
            elif baseline.collected:
                trial_args = _with_failfast(self.options.test_args)
                expected_baseline = baseline
            else:
                trial_args = self.options.test_args
                expected_baseline = baseline

            def run_trial(args: tuple[str, ...]) -> Trial:
                """Run the edit, on disk if the overlay cannot represent what happened.

                Children read the file on disk. With an overlay that is the original code,
                so neither a result nor a timeout says anything about the edit.
                """
                nonlocal storage, probe_runs, source_runs
                while True:
                    kwargs = {"edit": edit}
                    if args != self.options.test_args:
                        kwargs["args"] = args
                    if storage == "physical" and self.options.trace_subprocesses:
                        kwargs["trace_subprocesses"] = True
                    trial = runner.execute(storage, **kwargs)
                    cancelled = getattr(trial, "cancelled", False)
                    if not cancelled or getattr(trial, "launched", False):
                        probe_runs += storage == "overlay"
                        source_runs += storage == "physical"
                    if (
                        storage == "physical"
                        or cancelled
                        or trial.transport_error
                        or not (
                            trial.spawned
                            or trial.bypassed
                            or not trial.timed_out
                            and not trial.active
                            and trial.code in (0, 2, None)
                        )
                    ):
                        return trial
                    storage = "physical"

            trial = run_trial(trial_args)
            if getattr(trial, "cancelled", False):
                return (
                    Result(
                        edit,
                        "not-evaluated",
                        "interrupted",
                        detail="interrupted during evaluation",
                        suppression=edit.ignore,
                    ),
                    probe_runs,
                    source_runs,
                    False,
                    False,
                )
            if observation_lost(trial):
                observation = "unknown"
                sample = None
                obs_test = None
            run = trial_status(trial, expected_baseline)
            # If a narrowed subset run survived, confirm on the full suite so
            # cross-test shared-state assertions cannot be missed. A collection
            # failure is confirmed too: modules left out of the subset may set up
            # state that the selected ones need at import time. Its exit code is not
            # checked, as pytest exits with 4 when a selected node ID is not found.
            if use_subset and (
                run == "passed"
                or run != "timeout"
                and not trial.transport_error
                and trial.collection_failed_after_activation
            ):
                trial = run_trial(_with_failfast(self.options.test_args))
                if getattr(trial, "cancelled", False):
                    return (
                        Result(
                            edit,
                            "not-evaluated",
                            "interrupted",
                            detail="interrupted during evaluation",
                            suppression=edit.ignore,
                        ),
                        probe_runs,
                        source_runs,
                        False,
                        False,
                    )
                expected_baseline = baseline
                if observation_lost(trial):
                    observation = "unknown"
                    sample = None
                    obs_test = None
                run = trial_status(trial, expected_baseline)
            subprocs_clear = (not baseline.spawned and not trial.spawned) or (
                self.options.trace_subprocesses
                and storage == "physical"
                and (not trial.spawned or trial.all_subprocesses_traced)
            )
            if run == "timeout" and self.options.timeout_as_killed and trial.active:
                status = "killed"
                evidence = "timeout"
                detail = trial.detail
            else:
                if (
                    run == "passed"
                    and not trial.active
                    and trial.activation_known
                    and subprocs_clear
                ):
                    status = "unreached"
                elif run == "failed" and observation == "same":
                    status = "unstable"
                else:
                    status = classify(route, observation, run, trial.active)
                evidence = "source-replay" if storage == "physical" else "replayed"
                if status == "error":
                    detail = error_reason(
                        trial,
                        expected_baseline,
                        run,
                        edit=edit,
                        trace_subprocesses=self.options.trace_subprocesses,
                    )
                elif status == "timeout":
                    if self.options.timeout_as_killed and not trial.active:
                        note = "mutation was not activated before timeout; not counted as killed"
                        detail = f"{trial.detail}; {note}" if trial.detail else note
                    elif not self.options.timeout_as_killed and trial.active:
                        note = (
                            "mutation was activated before timeout; "
                            "pass --timeout-as-killed to count activated timeouts as killed"
                        )
                        detail = f"{trial.detail}; {note}" if trial.detail else note
                    else:
                        detail = trial.detail
                elif status == "unstable":
                    failure_info = trial.first_activated_failure or trial.first_failure
                    nodeid = (
                        failure_info.get("nodeid", "")
                        if isinstance(failure_info, dict)
                        else ""
                    )
                    if nodeid and not obs_test:
                        obs_test = nodeid
                    prefix = (
                        f"unexpected failure in {nodeid}"
                        if nodeid
                        else "unexpected test failure on observation-equivalent edit"
                    )
                    detail = f"{prefix}: {trial.detail}" if trial.detail else prefix
                elif status in INCOMPLETE:
                    detail = trial.detail
                elif status == "killed" and self.options.only_ids and (
                    trial.first_activated_failure or trial.first_failure
                ):
                    failure_info = trial.first_activated_failure or trial.first_failure
                    nodeid = failure_info.get("nodeid") or ""
                    if nodeid and not obs_test:
                        obs_test = nodeid
                    msg = (failure_info.get("message") or "").strip()
                    last_line = msg.splitlines()[-1].strip() if msg else ""
                    detail = (
                        f"killed by {nodeid}: {last_line}"
                        if nodeid and last_line
                        else (f"killed by {nodeid}" if nodeid else last_line)
                    )
                elif status in GAPS and trial.activation_kind == "default-defined-not-called":
                    detail = (
                        "default value was bound at definition time, "
                        "but the function was not called during tests"
                    )
                elif status in GAPS and trial.activation_kind == "default-defined-and-called":
                    detail = (
                        "default value was bound at definition time and the function was called, "
                        "but tests passed (calls may have passed explicit arguments)"
                    )
                else:
                    detail = ""
        audited = self.options.audit and (
            storage_needed(pruned, evidence, status)
            or (evidence == "timeout" and storage == "overlay")
            or (
                self.options.deterministic
                and selected is not None
                and len(selected) < len(baseline.collected)
                and status in GAPS | {"killed", "unreached"}
            )
        )
        if audited:
            audit_kwargs = {"edit": edit, "use_forkserver": False}
            if self.options.trace_subprocesses:
                audit_kwargs["trace_subprocesses"] = True
            physical = runner.execute("physical", **audit_kwargs)
            if getattr(physical, "cancelled", False):
                return (
                    Result(
                        edit,
                        "not-evaluated",
                        "interrupted",
                        detail="interrupted during evaluation",
                        suppression=edit.ignore,
                    ),
                    probe_runs,
                    source_runs,
                    False,
                    bool(getattr(physical, "launched", False)),
                )
            if status == "unreached":
                if trial_status(physical, baseline) != "passed" or physical.active:
                    status = "audit-disagreement"
                    detail = physical.detail or "independent source replay disagreed"
            elif evidence == "timeout":
                if not (
                    (physical.timed_out and physical.active)
                    or (trial_status(physical, baseline) == "failed" and physical.active)
                ):
                    status = "audit-disagreement"
                    detail = physical.detail or "independent source replay disagreed"
            else:
                expected = "failed" if status == "killed" else "passed"
                if trial_status(physical, baseline) != expected or not physical.active:
                    status = "audit-disagreement"
                    detail = physical.detail or "independent source replay disagreed"
        if status == "source-survivor" and edit.rule == "git-revert":
            status = "untested-change"
        outcome = Result(
            edit,
            status,
            evidence,
            detail,
            sample[2] if sample else obs_test,
            sample,
            suppression=edit.ignore,
        )
        witness_candidates = (
            suggestions(runner.workspace.seed, outcome, obs) if status in GAPS else []
        )
        witness = witness_candidates[0] if witness_candidates else None
        if witness_candidates and self.options.verify_witnesses and not outcome.suppression:
            first_unverified = None
            verified_witness = None
            error_witness = None
            for candidate in witness_candidates[:4]:
                checked = verify(runner, outcome, candidate)
                if checked["status"] == "cancelled":
                    return (
                        Result(
                            edit,
                            "not-evaluated",
                            "interrupted",
                            detail="interrupted during evaluation",
                            suppression=edit.ignore,
                        ),
                        probe_runs,
                        source_runs,
                        False,
                        audited,
                    )
                if checked["status"] == "verified":
                    verified_witness = checked
                    break
                if checked["status"] == "error":
                    error_witness = checked
                    break
                if first_unverified is None:
                    first_unverified = checked
            if verified_witness is not None:
                witness = verified_witness
            elif error_witness is not None:
                witness = error_witness
                outcome = replace(
                    outcome,
                    status="witness-error",
                    detail=error_witness.get("detail", "witness verification failed"),
                )
            else:
                witness = first_unverified
        elif (
            witness is None
            and self.options.verify_witnesses
            and not outcome.suppression
            and status in {"assertion-gap", "source-survivor"}
        ):
            candidate_nodes = (
                (outcome.test,)
                if outcome.test
                else (selected[:2] if selected else baseline.collected[:2])
            )
            for nodeid in candidate_nodes:
                in_place = synthesize_in_test_assertion(runner, outcome, nodeid)
                if getattr(runner, "cancelled", False):
                    return (
                        Result(
                            edit,
                            "not-evaluated",
                            "interrupted",
                            detail="interrupted during evaluation",
                            suppression=edit.ignore,
                        ),
                        probe_runs,
                        source_runs,
                        False,
                        audited,
                    )
                if in_place is not None:
                    witness = in_place
                    break
        return (
            replace(outcome, witness=witness),
            probe_runs,
            source_runs,
            pruned,
            audited,
        )


def storage_needed(pruned, evidence, status):
    return (
        (pruned or evidence == "replayed") and status in GAPS | {"killed"}
    ) or (evidence == "observed" and status == "unreached")
