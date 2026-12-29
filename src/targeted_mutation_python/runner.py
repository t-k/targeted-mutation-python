"""Run pytest in independent process groups with a structured worker protocol."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from time import time as wall_time

from .checkpoint import VOLATILE_ENV
from .discovery import load_source
from .forkserver import ForkServer, ForkServers, suite_import_roots
from .model import (
    ArithCompareObservation,
    BoolOpObservation,
    ConditionObservation,
    Edit,
    Observation,
)
from .workspace import Workspace

BOOTSTRAP = """
import importlib.util
import sys
from pathlib import Path
entry = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location(
    '_targeted_mutation_worker', entry, submodule_search_locations=[str(entry.parent)]
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
"""
LAUNCH = BOOTSTRAP + "from _targeted_mutation_worker.worker import main\nmain()\n"


def unpack(value):
    kind, payload = value
    if kind == "int":
        return int(payload, 16)
    if kind == "bytes":
        return bytes.fromhex(payload)
    return payload


@dataclass
class Trial:
    code: int | None = None
    collected: tuple[str, ...] = ()
    started: tuple[str, ...] = ()
    outcomes: tuple[tuple[str, ...], ...] = ()
    active: bool = False
    failure_after_activation: bool = False
    detail: str = ""
    timed_out: bool = False
    observations: dict[str, Observation] = field(default_factory=dict)
    spawned: bool = False
    spawned_globally: bool = False
    spawned_tests: tuple[str, ...] = ()
    all_subprocesses_traced: bool = False
    bypassed: bool = False
    coverage: dict = field(default_factory=dict)
    activation_known: bool = True
    observation_digest: str = ""
    startup_hooks: bool = False
    pytest_origin: str = ""
    transport_error: bool = False
    first_failure: dict | None = None
    log_truncated: bool = False
    log_saved: bool = False
    log_save_error: str | None = None
    extra_observations: dict[str, object] = field(default_factory=dict)
    chain_hits: dict[str, tuple[int, bool]] = field(default_factory=dict)
    kill_grace_expired: bool = False
    baseline_progress: dict | None = None
    first_activated_failure: dict | None = None
    cancelled: bool = False
    launched: bool = False
    activation_kind: str | None = None
    collection_failed_after_activation: bool = False
    # True only if every recorded subprocess provably cannot run project code.
    spawns_inert: bool = False
    spawned_commands: tuple[tuple[str, str | None], ...] = ()
    blocked: bool = False
    shared_basetemp: str | None = None
    explicit_maxfail: bool = False

    @property
    def signature(self):
        return self.collected, self.started, self.outcomes

    @property
    def called_count(self) -> int:
        return sum(
            1
            for _, phase, outcome in self.outcomes
            if phase == "call" and outcome != "skipped"
        )

    @property
    def skipped_count(self) -> int:
        skipped_nodes = {
            node
            for node, phase, outcome in self.outcomes
            if phase in {"setup", "call"} and outcome == "skipped"
        }
        return len(skipped_nodes)

    @property
    def passed(self):
        return (
            self.code == 0
            and bool(self.collected)
            and self.started == self.collected
            and Counter(self.collected)
            == Counter(node for node, phase, _ in self.outcomes if phase == "setup")
            and not (self.called_count == 0 and self.skipped_count == len(self.collected))
        )

    def called_outcome(self, nodeid: str) -> str | None:
        return next(
            (
                outcome
                for node, phase, outcome in self.outcomes
                if node == nodeid and phase == "call"
            ),
            None,
        )


# pytest options whose next argument is a value rather than a test selector.
_PYTEST_VALUE_OPTIONS = frozenset(
    {
        "-c",
        "-k",
        "-m",
        "-o",
        "-p",
        "-r",
        "-W",
        "--basetemp",
        "--confcutdir",
        "--config-file",
        "--deselect",
        "--ignore",
        "--ignore-glob",
        "--junit-xml",
        "--junitxml",
        "--log-file",
        "--override-ini",
        "--pythonwarnings",
        "--rootdir",
    }
)


def _remap_into_snapshot(value: str, original: Path, snapshot_project: Path):
    """Return the snapshot path for an absolute path inside the project.

    A pytest node ID suffix (``::test[param]``) is kept as written: only the
    file part is a path.
    """
    head, sep, tail = value.partition("::")
    if not os.path.isabs(head):
        return None
    try:
        candidate = Path(head).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if not candidate.is_relative_to(original):
        return None
    return f"{snapshot_project / candidate.relative_to(original)}{sep}{tail}"


def _remap_test_args(
    args: tuple[str, ...], original_root: Path, snapshot_project: Path
) -> list[str]:
    original = original_root.resolve()
    remapped = []

    def remap_option(option, value):
        if option == "--basetemp" and os.path.isabs(value):
            # Preserve unsafe spellings until the worker checks the effective
            # option, so an overridden value does not cause a false rejection.
            raw = Path(os.path.abspath(value))
            if raw.is_symlink() or raw == original:
                return value
        return _remap_into_snapshot(value, original, snapshot_project) or value

    value_expected = None
    for arg in args:
        if value_expected:
            # The value of an option such as ``--junitxml PATH``: keep trials
            # inside the snapshot, and pass paths outside the project through.
            remapped.append(remap_option(value_expected, arg))
            value_expected = None
            continue
        if arg.startswith("-"):
            name, eq, value = arg.partition("=")
            if eq:
                arg = f"{name}={remap_option(name, value)}"
            elif arg in _PYTEST_VALUE_OPTIONS:
                value_expected = arg
            remapped.append(arg)
            continue
        head, sep, tail = arg.partition("::")
        if os.path.isabs(head):
            candidate = Path(head).resolve()
            if candidate.is_relative_to(original):
                rel = candidate.relative_to(original)
                remapped.append(f"{snapshot_project / rel}{sep}{tail}")
                continue
            if candidate.exists() or sep:
                raise ValueError(f"pytest selector points outside project: {arg}")
        remapped.append(arg)
    return remapped


_VOLATILE_NAME_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "UUID",
        re.compile(
            r"(?i)(?<![0-9a-f])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![0-9a-f])"
        ),
        "<uuid>",
    ),
    (
        "timestamp",
        re.compile(
            r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
        ),
        "<timestamp>",
    ),
    (
        "memory address",
        re.compile(r"\b0x[0-9a-fA-F]{6,}\b"),
        "<addr>",
    ),
    (
        "hex token",
        re.compile(
            r"(?<![0-9a-zA-Z])(?:(?=[0-9a-fA-F]*[0-9])(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{8,}|[0-9a-fA-F]{16,})(?![0-9a-zA-Z])"
        ),
        "<hex>",
    ),
    (
        "numeric ID",
        re.compile(r"(?<![0-9a-zA-Z])\d{6,}(?![0-9a-zA-Z])"),
        "<num>",
    ),
)


def _split_parametrize_id(nodeid: str) -> tuple[str, str] | None:
    """Split a pytest parametrized node ID into (prefix, param_body), or None."""
    if not nodeid.endswith("]"):
        return None
    first_sep = nodeid.find("::")
    if first_sep == -1:
        return None
    bracket_idx = nodeid.find("[", first_sep + 2)
    if bracket_idx == -1:
        return None
    return nodeid[:bracket_idx], nodeid[bracket_idx + 1 : -1]


def _tokenize_volatile_param(
    param_body: str,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Replace volatile-looking spans in a parametrize ID body with indexed placeholders.

    Returns (template, ((kind, raw_value), ...)) so callers can compare templates
    and report only the kinds whose raw values actually changed between runs.
    """
    matches: list[tuple[int, int, str, str, str]] = []
    for kind, pattern, placeholder in _VOLATILE_NAME_PATTERNS:
        for match in pattern.finditer(param_body):
            start, end = match.span()
            if any(start < prev_end and end > prev_start for prev_start, prev_end, *_ in matches):
                continue
            matches.append((start, end, kind, placeholder, match.group(0)))
    if not matches:
        return param_body, ()
    matches.sort(key=lambda item: item[0])
    out_parts: list[str] = []
    tokens: list[tuple[str, str]] = []
    cursor = 0
    for start, end, kind, placeholder, raw in matches:
        out_parts.append(param_body[cursor:start])
        out_parts.append(placeholder)
        tokens.append((kind, raw))
        cursor = end
    out_parts.append(param_body[cursor:])
    return "".join(out_parts), tuple(tokens)


def _detect_volatile_test_names(added: list[str], missing: list[str]) -> dict | None:
    if not added or not missing:
        return None
    added_by_key: dict[tuple[str, str], list[tuple[tuple[str, str], ...]]] = {}
    for name in added:
        parts = _split_parametrize_id(name)
        if parts is None:
            continue
        prefix, param_body = parts
        template, tokens = _tokenize_volatile_param(param_body)
        if tokens:
            added_by_key.setdefault((prefix, template), []).append(tokens)
    if not added_by_key:
        return None
    matched_keys: set[tuple[str, str]] = set()
    changed_kinds: set[str] = set()
    missing_by_key: dict[tuple[str, str], list[tuple[tuple[str, str], ...]]] = {}
    for name in missing:
        parts = _split_parametrize_id(name)
        if parts is None:
            continue
        prefix, param_body = parts
        template, missing_tokens = _tokenize_volatile_param(param_body)
        key = (prefix, template)
        if missing_tokens and key in added_by_key:
            missing_by_key.setdefault(key, []).append(missing_tokens)
    for key, missing_token_lists in missing_by_key.items():
        remaining_added = list(added_by_key[key])
        for missing_tokens in missing_token_lists:
            candidates: list[tuple[int, int, list[str]]] = []
            for idx, added_tokens in enumerate(remaining_added):
                if len(added_tokens) != len(missing_tokens):
                    continue
                diffs = [
                    kind
                    for (kind, m_val), (_, a_val) in zip(
                        missing_tokens, added_tokens, strict=True
                    )
                    if m_val != a_val
                ]
                if diffs:
                    candidates.append((len(diffs), idx, diffs))
            if not candidates:
                continue
            min_dist = min(dist for dist, _, _ in candidates)
            best = [(idx, diffs) for dist, idx, diffs in candidates if dist == min_dist]
            if len(best) == 1:
                chosen_idx, chosen_diffs = best[0]
                remaining_added.pop(chosen_idx)
                matched_keys.add(key)
                changed_kinds.update(chosen_diffs)
            else:
                # Multiple equally close candidates: only report kinds guaranteed to differ
                # across all closest pairings, or fall back to the first pairing if disjoint.
                common_diffs = set(best[0][1])
                for _, diffs in best[1:]:
                    common_diffs &= set(diffs)
                chosen_idx, chosen_diffs = best[0]
                remaining_added.pop(chosen_idx)
                matched_keys.add(key)
                changed_kinds.update(common_diffs or chosen_diffs)
    if not matched_keys:
        return None
    ordered_kinds = [
        kind for kind, _, _ in _VOLATILE_NAME_PATTERNS if kind in changed_kinds
    ]
    kinds_text = ", ".join(ordered_kinds)
    example_prefix, example_template = sorted(matched_keys)[0]
    example_nodeid = f"{example_prefix}[{example_template}]"
    return {
        "hint": (
            f"test node IDs appear to contain run-specific values ({kinds_text}); "
            f"use stable pytest parametrize IDs (e.g. ids=... for {example_nodeid})"
        ),
        "volatile_kinds": ordered_kinds,
        "volatile_matches": len(matched_keys),
    }


def describe_signature_diff(
    trial: Trial, baseline: Trial, limit: int = 5
) -> dict | None:
    """Return structured details of the first differences between trial and baseline."""
    if trial.collected != baseline.collected:
        base_set = set(baseline.collected)
        trial_set = set(trial.collected)
        added = [n for n in trial.collected if n not in base_set]
        removed = [n for n in baseline.collected if n not in trial_set]
        parts = []
        if added:
            shown = ", ".join(added[:limit])
            if len(added) > limit:
                shown = f"{shown} (+{len(added) - limit} more)"
            parts.append(f"added {shown}")
        if removed:
            shown = ", ".join(removed[:limit])
            if len(removed) > limit:
                shown = f"{shown} (+{len(removed) - limit} more)"
            parts.append(f"missing {shown}")
        if not parts:
            trial_counts = Counter(trial.collected)
            base_counts = Counter(baseline.collected)
            if trial_counts != base_counts:
                dup_diffs = []
                dup_items = []
                for node in dict.fromkeys((*baseline.collected, *trial.collected)):
                    b_cnt = base_counts[node]
                    t_cnt = trial_counts[node]
                    if b_cnt != t_cnt:
                        dup_diffs.append(f"{node}: {b_cnt} -> {t_cnt}")
                        dup_items.append(
                            {"nodeid": node, "baseline": b_cnt, "trial": t_cnt}
                        )
                        if len(dup_diffs) >= limit:
                            break
                return {
                    "kind": "collected-duplicates",
                    "trial_count": len(trial.collected),
                    "baseline_count": len(baseline.collected),
                    "differences": dup_items,
                    "summary": (
                        f"duplicate test counts changed ({'; '.join(dup_diffs)})"
                        if dup_diffs
                        else f"duplicate test counts changed ({len(trial.collected)} vs {len(baseline.collected)} tests)"
                    ),
                }
            summary = f"order changed ({len(trial.collected)} vs {len(baseline.collected)} tests)"
            return {
                "kind": "collected-order",
                "trial_count": len(trial.collected),
                "baseline_count": len(baseline.collected),
                "summary": summary,
            }
        result: dict[str, object] = {
            "kind": "collected",
            "added": added[:limit],
            "added_total": len(added),
            "missing": removed[:limit],
            "missing_total": len(removed),
            "summary": "; ".join(parts),
        }
        volatile = _detect_volatile_test_names(added, removed)
        if volatile is not None:
            result.update(volatile)
        return result
    if trial.started != baseline.started:
        for idx, (exp, got) in enumerate(zip(baseline.started, trial.started, strict=False)):
            if exp != got:
                return {
                    "kind": "started-order",
                    "position": idx + 1,
                    "expected": exp,
                    "got": got,
                    "summary": f"execution order diverged at #{idx + 1}: expected {exp}, got {got}",
                }
        return {
            "kind": "started-count",
            "trial_count": len(trial.started),
            "baseline_count": len(baseline.started),
            "summary": f"started {len(trial.started)} tests vs baseline {len(baseline.started)}",
        }
    if trial.outcomes != baseline.outcomes:
        base_map = {(n, p): o for n, p, o in baseline.outcomes}
        trial_map = {(n, p): o for n, p, o in trial.outcomes}
        diffs = []
        items = []
        seen = set()
        for key in [*base_map, *trial_map]:
            if key in seen:
                continue
            seen.add(key)
            b_out = base_map.get(key)
            t_out = trial_map.get(key)
            if b_out != t_out:
                node, phase = key
                b_str = b_out or "missing"
                t_str = t_out or "missing"
                label = node if phase == "call" else f"{node} ({phase})"
                diffs.append(f"{label}: {b_str} -> {t_str}")
                items.append(
                    {
                        "nodeid": node,
                        "phase": phase,
                        "baseline": b_str,
                        "trial": t_str,
                    }
                )
                if len(diffs) >= limit:
                    break
        if diffs:
            return {
                "kind": "outcomes",
                "differences": items,
                "summary": "; ".join(diffs),
            }
        for idx, (exp, got) in enumerate(
            zip(baseline.outcomes, trial.outcomes, strict=False)
        ):
            if exp != got:
                exp_label = exp[0] if exp[1] == "call" else f"{exp[0]} ({exp[1]})"
                got_label = got[0] if got[1] == "call" else f"{got[0]} ({got[1]})"
                return {
                    "kind": "outcomes-order",
                    "position": idx + 1,
                    "expected": f"{exp_label}: {exp[2]}",
                    "got": f"{got_label}: {got[2]}",
                    "summary": (
                        f"outcome sequence diverged at #{idx + 1}: "
                        f"expected {exp_label}: {exp[2]}, got {got_label}: {got[2]}"
                    ),
                }
        return {
            "kind": "outcomes-count",
            "trial_count": len(trial.outcomes),
            "baseline_count": len(baseline.outcomes),
            "summary": (
                f"recorded {len(trial.outcomes)} outcomes vs "
                f"baseline {len(baseline.outcomes)}"
            ),
        }
    return None


def summarize_signature_diff(trial: Trial, baseline: Trial, limit: int = 3) -> str:
    """Return a concise description of the first differences between trial and baseline."""
    info = describe_signature_diff(trial, baseline, limit=limit)
    return info["summary"] if info is not None else ""


def warm_matches(cold: Trial, warm: Trial) -> bool:
    return (
        warm.passed
        and cold.signature == warm.signature
        and cold.observation_digest == warm.observation_digest
        and cold.spawned == warm.spawned
        and cold.bypassed == warm.bypassed
        and cold.pytest_origin == warm.pytest_origin
        and not cold.startup_hooks
        and not warm.startup_hooks
    )


def warm_mismatch_reason(cold: Trial, warm: Trial) -> str:
    reasons = []
    if not warm.passed:
        if warm.first_failure and warm.first_failure.get("nodeid"):
            reasons.append(f"warm run failed in {warm.first_failure['nodeid']}")
        else:
            reasons.append(f"warm run did not pass (code {warm.code})")
    elif cold.signature != warm.signature:
        diff = summarize_signature_diff(warm, cold)
        reasons.append(
            f"test outcomes differed ({diff})" if diff else "test outcomes differed"
        )
    if cold.observation_digest != warm.observation_digest:
        reasons.append("observation digest differed")
    if cold.spawned != warm.spawned:
        reasons.append("subprocess spawn detection differed")
    if cold.bypassed != warm.bypassed:
        reasons.append("import-hook bypass detection differed")
    if cold.pytest_origin != warm.pytest_origin:
        reasons.append("pytest module origin differed")
    if cold.startup_hooks or warm.startup_hooks:
        reasons.append("custom Python startup hooks detected")
    if not reasons:
        return "warm baseline did not match the fresh baseline"
    return f"warm baseline did not match the fresh baseline ({'; '.join(reasons)})"


_PROGRESS_LINE = re.compile(
    r"(?:\S+\.py\s+)?[.FEsxX]*\s*(?:\[\s*\d+%\])?"
    r"|\.\.\. \[truncated \d+ bytes of \d+ total\] \.\.\."
)
_PROGRESS_PREFIX = re.compile(r"\.[.FEsxX]*(?=\s|[A-Z][a-z])\s*")


def warm_failure_reason(warm: Trial, timeout: float) -> str:
    """Explain a warm run without a result, leaving out pytest's progress output."""
    if warm.timed_out:
        return f"warm run timed out after {timeout:g}s"
    lines = [
        _PROGRESS_PREFIX.sub("", line, count=1) if line.startswith(".") else line
        for line in map(str.strip, warm.detail.splitlines())
        if not _PROGRESS_LINE.fullmatch(line)
    ]
    if len(lines) > 2:
        lines = [lines[0], lines[-1]]
    return "; ".join(lines)[:500] or "warm run did not complete"


def _is_finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _reported_doubts(progress_path: Path | None) -> dict[str, bool]:
    """Whether a trial without a response started children or bypassed the import hook."""
    events = set()
    if progress_path is not None:
        try:
            lines = progress_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                events.add(entry.get("e"))
    return {name: name in events for name in ("spawned", "bypassed")}


def _parse_baseline_progress(
    progress_path: Path,
    now_wall: float,
    timeout_wall: float | None = None,
    timeout_mono: float | None = None,
) -> dict | None:
    if not progress_path.exists():
        return None
    try:
        raw_lines = progress_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    collected: int | None = None
    completed = 0
    activated = False
    progress_stopped = False
    running_node: str | None = None
    running_wall: float | None = None
    file_durations: dict[str, float] = {}
    file_counts: dict[str, int] = {}
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        event = entry.get("e")
        if event == "activated":
            act_mono = entry.get("mono")
            if _is_finite_number(act_mono) and (
                timeout_mono is None or float(act_mono) < timeout_mono
            ):
                activated = True
        elif progress_stopped:
            continue
        elif event == "collected" and isinstance(entry.get("n"), int):
            collected = entry["n"]
        elif event == "start" and isinstance(entry.get("nodeid"), str):
            wall = entry.get("wall")
            start_wall = float(wall) if _is_finite_number(wall) else None
            if (
                timeout_wall is not None
                and start_wall is not None
                and start_wall >= timeout_wall
            ):
                # Test started during kill-grace after timeout was triggered.
                progress_stopped = True
                continue
            running_node = entry["nodeid"]
            running_wall = start_wall
        elif event == "end" and isinstance(entry.get("nodeid"), str):
            end_wall = entry.get("wall")
            if (
                timeout_wall is not None
                and _is_finite_number(end_wall)
                and float(end_wall) >= timeout_wall
            ):
                # Test unwound after the timeout signal was sent; keep it as timed_out_test.
                progress_stopped = True
                continue
            nodeid = entry["nodeid"]
            dur = entry.get("d")
            duration = max(0.0, float(dur)) if isinstance(dur, (int, float)) else 0.0
            completed += 1
            file_key = nodeid.split("::", 1)[0]
            file_durations[file_key] = file_durations.get(file_key, 0.0) + duration
            file_counts[file_key] = file_counts.get(file_key, 0) + 1
            if running_node == nodeid:
                running_node = None
                running_wall = None
    if collected is None and completed == 0 and running_node is None and not activated:
        return None
    running = None
    if running_node is not None:
        ref_wall = timeout_wall if timeout_wall is not None else now_wall
        elapsed = (
            max(0.0, ref_wall - running_wall) if running_wall is not None else 0.0
        )
        running = {
            "nodeid": running_node,
            "elapsed_seconds": round(elapsed, 3),
        }
    file_timings = sorted(
        [
            {
                "file": fname,
                "tests": file_counts[fname],
                "duration_seconds": round(dur, 3),
            }
            for fname, dur in file_durations.items()
        ],
        key=lambda item: (-item["duration_seconds"], item["file"]),
    )
    return {
        "collected": collected,
        "completed": completed,
        "activated": activated,
        "running": running,
        "file_timings": file_timings,
    }


def _subproc_hits_activated(
    subproc_hits_path: Path | None, timeout_mono: float | None = None
) -> bool:
    if subproc_hits_path is None or not subproc_hits_path.exists():
        return False
    try:
        raw_lines = subproc_hits_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("event") != "hit":
            continue
        mono = entry.get("mono")
        if not _is_finite_number(mono):
            continue
        if timeout_mono is not None and float(mono) >= timeout_mono:
            continue
        return True
    return False


def signal_group(pid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        # macOS can return EPERM when signaling an already-exited session leader.
        if sys.platform != "darwin":
            raise
    except OSError as error:
        if error.errno != errno.ESRCH:
            raise


def _event_wait(pid: int, timeout: float) -> bool | None:
    # CPython 3.15 handles exit events in subprocess.wait itself.
    if sys.version_info >= (3, 15) or timeout > 86_400:
        return None
    try:
        if hasattr(os, "pidfd_open"):
            descriptor = os.pidfd_open(pid)
            try:
                poller = select.poll()
                poller.register(descriptor, select.POLLIN)
                return any(
                    events & select.POLLIN for _, events in poller.poll(timeout * 1000)
                )
            finally:
                os.close(descriptor)
        if hasattr(select, "kqueue"):
            with closing(select.kqueue()) as queue:
                watch = select.kevent(
                    pid,
                    filter=select.KQ_FILTER_PROC,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                    fflags=select.KQ_NOTE_EXIT,
                )
                return any(
                    event.fflags & select.KQ_NOTE_EXIT
                    and not event.flags & select.KQ_EV_ERROR
                    for event in queue.control([watch], 1, timeout)
                )
    except OSError:
        # The kernel may lack support, deny access, or observe an already-exited PID.
        pass
    return None


def _kqueue_wait_exited_nowait(pid: int, timeout: float) -> bool | None:
    """Wait until pid exits via kqueue NOTE_EXIT without reaping it."""
    if not hasattr(select, "kqueue") or timeout > 86_400:
        return None
    wait_timeout = max(0.0, timeout)
    try:
        with closing(select.kqueue()) as queue:
            watch = select.kevent(
                pid,
                filter=select.KQ_FILTER_PROC,
                flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                fflags=select.KQ_NOTE_EXIT,
            )
            events = queue.control([watch], 1, wait_timeout)
            for event in events:
                if event.flags & select.KQ_EV_ERROR:
                    if event.data == errno.ESRCH:
                        return True
                    return None
                if event.fflags & select.KQ_NOTE_EXIT:
                    return True
            return False
    except OSError as error:
        if error.errno == errno.ESRCH:
            return True
        return None


def _can_wait_nowait() -> bool:
    return hasattr(os, "waitid") or hasattr(select, "kqueue")


def _wait_exited_nowait(pid: int, timeout: float) -> bool | None:
    """Wait until pid exits without reaping it (keeps PID owned for killpg).

    Returns True when exited, False on timeout, or None when the non-reaping
    wait backend is unavailable or failed (caller should fall back to wait_for_exit).
    """
    if hasattr(os, "waitid"):
        if timeout <= 0:
            return bool(os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT))
        deadline = monotonic() + timeout
        if _event_wait(pid, timeout) is True:
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                return True
        while True:
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                return True
            remaining = deadline - monotonic()
            if remaining <= 0:
                return False
            select.select([], [], [], min(0.02, remaining))
    if hasattr(select, "kqueue"):
        deadline = monotonic() + max(0.0, timeout)
        while True:
            remaining = 0.0 if timeout <= 0 else max(0.0, deadline - monotonic())
            result = _kqueue_wait_exited_nowait(pid, min(remaining, 86_400.0))
            if result is True:
                return True
            if result is None:
                return None
            if timeout <= 0 or deadline - monotonic() <= 0:
                return False
    return None


def wait_for_exit(process: subprocess.Popen, timeout: float) -> int:
    if process.returncode is not None:
        return process.returncode
    if timeout <= 0:
        return process.wait(timeout=0)
    deadline = monotonic() + timeout
    if _event_wait(process.pid, timeout) and (status := process.poll()) is not None:
        return status
    return process.wait(timeout=max(0.0, deadline - monotonic()))


def _atomic_copy_log(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        prefix=f".{destination.name}-",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            with source.open("rb") as src:
                shutil.copyfileobj(src, handle)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def _read_log_excerpt(log: Path, limit: int = 6000) -> tuple[str, bool]:
    if not log.exists():
        return "", False
    size = log.stat().st_size
    if size <= limit:
        return log.read_bytes().decode(errors="replace").strip(), False
    head_len = limit // 2
    tail_len = limit - head_len
    with log.open("rb") as stream:
        head_raw = stream.read(head_len)
        stream.seek(size - tail_len)
        tail_raw = stream.read(tail_len)
    head = head_raw.decode(errors="replace")
    tail = tail_raw.decode(errors="replace")
    if "\n" in head and not head.endswith("\n"):
        head = head.rsplit("\n", 1)[0]
    if "\n" in tail:
        tail = tail.split("\n", 1)[1]
    omitted = max(0, size - len(head.encode("utf-8")) - len(tail.encode("utf-8")))
    excerpt = f"{head}\n... [truncated {omitted} bytes of {size} total] ...\n{tail}"
    return excerpt.strip(), True


SUBPROCESS_SITECUSTOMIZE = """\
import atexit
import dis
import importlib.util
import json
import os
import sys
import time

_tmt_dir = os.path.dirname(os.path.abspath(__file__))
_tmt_target = os.environ.get("TMT_SUBPROC_TARGET", "")
_tmt_hits = os.environ.get("TMT_SUBPROC_HITS", "")
_tmt_start = int(os.environ.get("TMT_SUBPROC_START", "0") or "0")
_tmt_end = int(os.environ.get("TMT_SUBPROC_END", "0") or "0")
_tmt_span_raw = os.environ.get("TMT_SUBPROC_SPAN", "")
_tmt_span = tuple(json.loads(_tmt_span_raw)) if _tmt_span_raw else None
_tmt_spawn_test = os.environ.get("TMT_SUBPROC_TEST", "") or None
_tmt_spawn_scope_raw = os.environ.get("TMT_SUBPROC_SCOPE", "")
_tmt_spawn_scope = json.loads(_tmt_spawn_scope_raw) if _tmt_spawn_scope_raw else None
_tmt_added_only = os.environ.get("TMT_SUBPROC_ADDED_ONLY") == "1"
_tmt_monotonic = time.monotonic
_tmt_monotonic_ns = time.monotonic_ns

if _tmt_target and _tmt_hits and _tmt_start > 0 and os.environ.get("TMT_IN_WORKER") != "1":
    _tmt_done = False
    _tmt_cache = {}
    _tmt_pos_unknown = False
    _tmt_tracer_tampered = False
    _tmt_audit_armed = False
    _tmt_init_t = _tmt_monotonic_ns()
    _tmt_pid = os.getpid()
    _tmt_ppid = os.getppid()

    def _tmt_matches(filename):
        if not filename or filename.startswith("<"):
            return False
        if filename == _tmt_target:
            return True
        try:
            return os.path.realpath(os.path.abspath(filename)) == _tmt_target
        except OSError:
            return False

    def _tmt_offsets(code):
        global _tmt_pos_unknown
        if code not in _tmt_cache:
            first, last = _tmt_span[:2], _tmt_span[2:]
            matched = set()
            saw_target_line = False
            saw_missing_col = False
            for ins in dis.get_instructions(code):
                if ins.opname in {"RESUME", "RETURN_GENERATOR", "COPY_FREE_VARS"}:
                    continue
                pos = ins.positions
                if pos is None or pos.lineno is None:
                    continue
                if first[0] <= pos.lineno <= last[0]:
                    saw_target_line = True
                    if (
                        pos.col_offset is None
                        or pos.end_lineno is None
                        or pos.end_col_offset is None
                    ):
                        saw_missing_col = True
                        continue
                    if (
                        first <= (pos.lineno, pos.col_offset)
                        and (pos.end_lineno, pos.end_col_offset) <= last
                    ):
                        matched.add(ins.offset)
            has_nested_code = any(
                isinstance(c, type(code)) and c.co_firstlineno <= last[0]
                for c in code.co_consts
            )
            if saw_missing_col or (saw_target_line and not matched and not has_nested_code):
                _tmt_pos_unknown = True
            _tmt_cache[code] = matched
        return _tmt_cache[code]

    def _tmt_write_event(payload):
        try:
            with open(_tmt_hits, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload) + "\\n")
                fh.flush()
        except OSError:
            pass

    def _tmt_record():
        global _tmt_done
        if _tmt_done:
            return
        _tmt_done = True
        _tmt_write_event(
            {
                "event": "hit",
                "test": _tmt_spawn_test,
                "scope": _tmt_spawn_scope,
                "mono": _tmt_monotonic(),
            }
        )

    _tmt_child_spawned = False

    def _tmt_child_audit(event, _args):
        global _tmt_child_spawned, _tmt_tracer_tampered
        if _tmt_audit_armed and event == "sys.settrace":
            _tmt_tracer_tampered = True
        if not _tmt_child_spawned and event in {
            "subprocess.Popen",
            "os.fork",
            "os.forkpty",
            "os.posix_spawn",
            "os.system",
            "os.exec",
        }:
            _tmt_child_spawned = True
            _tmt_write_event({"event": "child_spawn", "pid": _tmt_pid})

    sys.addaudithook(_tmt_child_audit)

    _tmt_mon = getattr(sys, "monitoring", None)
    _tmt_installed = False
    _tmt_mode = None
    _tmt_slot = None
    _tmt_ev = None
    _tmt_trace_fn = None
    _tmt_on_start_cb = None
    _tmt_inner_cb = None
    _tmt_inner_ev = None
    if _tmt_mon is not None:
        _tmt_slot = next((s for s in (4, 3, 2, 1, 0) if _tmt_mon.get_tool(s) is None), None)
        if _tmt_slot is not None:
            _tmt_ev = _tmt_mon.events
            _tmt_mon.use_tool_id(_tmt_slot, "targeted-mutation-python-subproc")

            def _tmt_on_start(code, _offset):
                if not _tmt_matches(code.co_filename):
                    return _tmt_mon.DISABLE
                if _tmt_added_only:
                    _tmt_record()
                    return _tmt_mon.DISABLE
                if _tmt_span is not None:
                    if not _tmt_offsets(code):
                        return _tmt_mon.DISABLE
                    _tmt_mon.set_local_events(_tmt_slot, code, _tmt_ev.INSTRUCTION)
                    return _tmt_mon.DISABLE
                _tmt_mon.set_local_events(_tmt_slot, code, _tmt_ev.LINE)
                return _tmt_mon.DISABLE

            def _tmt_on_instruction(code, offset):
                if offset in _tmt_cache.get(code, ()):
                    _tmt_record()

            def _tmt_on_line(_code, lineno):
                if _tmt_start <= lineno <= _tmt_end:
                    _tmt_record()

            _tmt_mon.register_callback(_tmt_slot, _tmt_ev.PY_START, _tmt_on_start)
            _tmt_on_start_cb = _tmt_on_start
            if not _tmt_added_only:
                if _tmt_span is not None:
                    _tmt_inner_ev = _tmt_ev.INSTRUCTION
                    _tmt_inner_cb = _tmt_on_instruction
                    _tmt_mon.register_callback(_tmt_slot, _tmt_inner_ev, _tmt_inner_cb)
                else:
                    _tmt_inner_ev = _tmt_ev.LINE
                    _tmt_inner_cb = _tmt_on_line
                    _tmt_mon.register_callback(_tmt_slot, _tmt_inner_ev, _tmt_inner_cb)
            _tmt_mon.set_events(_tmt_slot, _tmt_ev.PY_START)
            _tmt_installed = True
            _tmt_mode = "monitoring"

    if not _tmt_installed:
        def _tmt_trace(frame, event, _arg):
            if event == "call":
                if not _tmt_matches(frame.f_code.co_filename):
                    return None
                if _tmt_added_only:
                    _tmt_record()
                    return None
                if _tmt_span is not None:
                    if not _tmt_offsets(frame.f_code):
                        return None
                    frame.f_trace_lines = False
                    frame.f_trace_opcodes = True
                return _tmt_trace
            if _tmt_span is None and event == "line" and _tmt_start <= frame.f_lineno <= _tmt_end:
                _tmt_record()
            elif _tmt_span is not None and event == "opcode" and frame.f_lasti in _tmt_cache.get(frame.f_code, ()):
                _tmt_record()
            return _tmt_trace

        import threading

        threading.settrace(_tmt_trace)
        sys.settrace(_tmt_trace)
        _tmt_installed = True
        _tmt_mode = "settrace"
        _tmt_trace_fn = _tmt_trace
        _tmt_audit_armed = True

    _tmt_write_event(
        {
            "event": "init" if _tmt_installed else "init_failed",
            "pid": _tmt_pid,
            "ppid": _tmt_ppid,
            "t": _tmt_init_t,
        }
    )

    if _tmt_installed:
        def _tmt_on_exit():
            if _tmt_pos_unknown or _tmt_child_spawned or _tmt_tracer_tampered:
                return
            if _tmt_mode == "monitoring":
                if (
                    _tmt_mon.get_tool(_tmt_slot) != "targeted-mutation-python-subproc"
                    or not (_tmt_mon.get_events(_tmt_slot) & _tmt_ev.PY_START)
                ):
                    return
                prev_start = _tmt_mon.register_callback(_tmt_slot, _tmt_ev.PY_START, None)
                if prev_start is not _tmt_on_start_cb:
                    return
                if _tmt_inner_ev is not None:
                    prev_inner = _tmt_mon.register_callback(_tmt_slot, _tmt_inner_ev, None)
                    if prev_inner is not _tmt_inner_cb:
                        return
            elif _tmt_mode == "settrace":
                import threading

                if sys.gettrace() is not _tmt_trace_fn:
                    return
                get_thread_trace = getattr(threading, "gettrace", None)
                if get_thread_trace is not None and get_thread_trace() is not _tmt_trace_fn:
                    return
            else:
                return
            _tmt_write_event(
                {
                    "event": "exit_ok",
                    "pid": _tmt_pid,
                    "ppid": _tmt_ppid,
                    "t": _tmt_init_t,
                }
            )

        atexit.register(_tmt_on_exit)

def _tmt_chain_sitecustomize():
    found = None
    for entry in list(sys.path):
        if not entry or os.path.abspath(entry) == _tmt_dir:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate):
            found = candidate
            break
    if found is not None:
        spec = importlib.util.spec_from_file_location("sitecustomize", found)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            sys.modules["sitecustomize"] = mod
            spec.loader.exec_module(mod)

_tmt_chain_sitecustomize()
"""


def _run_spawned_env(sandbox, extra_env=None):
    environment = {
        k: v for k, v in os.environ.items() if k not in VOLATILE_ENV
    }
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTEST_DEBUG_TEMPROOT"] = str(sandbox)
    if extra_env:
        environment.update(extra_env)
    return environment


class _TrialBlocked(RuntimeError):
    """The previous failed trial's cleanup did not complete successfully."""


class Runner:
    def __init__(
        self,
        workspace: Workspace,
        timeout: float,
        args: tuple[str, ...],
        kill_grace: float = 2.0,
        after_abnormal_exit: str | tuple[str, ...] | None = None,
        after_failed_trial: str | tuple[str, ...] | None = None,
        abnormal_exit_hook_timeout: float = 60.0,
    ):
        self.workspace = workspace
        self.timeout = timeout
        self.args = args
        self.kill_grace = kill_grace
        self.after_abnormal_exit = after_abnormal_exit
        self.after_failed_trial = after_failed_trial
        self.abnormal_exit_hook_timeout = abnormal_exit_hook_timeout
        self.running = set()
        self.lock = threading.Lock()
        self._hook_lock = threading.Lock()
        self._cleanup = threading.Condition(self.lock)
        self._cleaning = False
        self._thread_local = threading.local()
        self.cancelled = False
        self.forkservers = None
        self.active_forkservers = set()
        self.forkserver_runs = 0
        self.graceful_timeouts = 0
        self.forced_kills = 0
        self.abnormal_exit_hooks_run = 0
        self.abnormal_exit_hooks_failed = 0
        self.failed_trial_hooks_run = 0
        self.failed_trial_hooks_failed = 0
        self.failed_trial_hook_error: str | None = None
        self.hook_warnings: list[str] = []

    def _record_hook_warning(self, message: str, *, failed_trial: bool = False) -> None:
        with self.lock:
            if failed_trial:
                self.failed_trial_hooks_failed += 1
                if self.failed_trial_hook_error is None:
                    self.failed_trial_hook_error = message
            else:
                self.abnormal_exit_hooks_failed += 1
            if len(self.hook_warnings) < 5:
                self.hook_warnings.append(message)

    def _check_start(self):
        """Gate launches and peer results on the same lock as cleanup and cancel."""
        while self._cleaning and not self.cancelled:
            self._cleanup.wait()
        if self.cancelled:
            raise OSError("cancelled before worker execution")
        if self.failed_trial_hook_error is not None:
            raise _TrialBlocked(
                f"aborted after --after-failed-trial hook failed: {self.failed_trial_hook_error}"
            )

    def _run_hook(
        self,
        command: str | tuple[str, ...] | None,
        hook_name: str,
        extra_env: dict[str, str],
        *,
        failed_trial: bool = False,
    ) -> None:
        if not command or self.cancelled:
            return
        argv = (
            ["/bin/sh", "-c", command]
            if isinstance(command, str)
            else list(command)
        )
        env = dict(os.environ)
        env.update(extra_env)
        with self._hook_lock:
            proc = None
            hook_timed_out = False
            try:
                with tempfile.TemporaryFile(mode="w+b") as out_file:
                    try:
                        with self.lock:
                            if self.cancelled:
                                return
                            if failed_trial:
                                self.failed_trial_hooks_run += 1
                            else:
                                self.abnormal_exit_hooks_run += 1
                            proc = subprocess.Popen(
                                argv,
                                cwd=self.workspace.root,
                                env=env,
                                stdin=subprocess.DEVNULL,
                                stdout=out_file,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                            self.running.add(proc.pid)
                        if hasattr(os, "waitid"):
                            if not _wait_exited_nowait(
                                proc.pid, self.abnormal_exit_hook_timeout
                            ):
                                hook_timed_out = True
                        else:
                            try:
                                wait_for_exit(proc, self.abnormal_exit_hook_timeout)
                            except subprocess.TimeoutExpired:
                                hook_timed_out = True
                    finally:
                        if proc is not None:
                            with self.lock:
                                self.running.discard(proc.pid)
                            # Signal process group while parent PID is still owned (before reaping).
                            if proc.returncode is None:
                                signal_group(proc.pid, signal.SIGKILL)
                                proc.wait()
                    if hook_timed_out:
                        if not self.cancelled:
                            self._record_hook_warning(
                                f"{hook_name} hook timed out after {self.abnormal_exit_hook_timeout:g}s",
                                failed_trial=failed_trial,
                            )
                        return
                    if proc.returncode != 0 and not self.cancelled:
                        out_file.seek(0, os.SEEK_END)
                        size = out_file.tell()
                        out_file.seek(max(0, size - 4096))
                        tail_raw = out_file.read(4096)
                        excerpt = tail_raw.decode(errors="replace").strip().splitlines()
                        tail = f": {excerpt[-1][:200]}" if excerpt else ""
                        self._record_hook_warning(
                            f"{hook_name} hook exited with code {proc.returncode}{tail}",
                            failed_trial=failed_trial,
                        )
            except (OSError, ValueError) as error:
                if not self.cancelled:
                    self._record_hook_warning(
                        f"{hook_name} hook could not start: {error}",
                        failed_trial=failed_trial,
                    )

    def _run_abnormal_exit_hook(self, reason: str, status: int | None) -> None:
        self._run_hook(
            self.after_abnormal_exit,
            "after_abnormal_exit",
            {
                "TMT_ABNORMAL_EXIT_REASON": reason,
                "TMT_ABNORMAL_EXIT_STATUS": "" if status is None else str(status),
            },
            failed_trial=False,
        )

    def _run_failed_trial_hook(self, reason: str, status: int | None) -> None:
        if not self.after_failed_trial:
            return
        # Claim the completed verdict before resetting external state. Peers
        # cannot launch or publish their results until the hook has settled.
        with self._cleanup:
            self._check_start()
            self._cleaning = True
        try:
            self._run_hook(
                self.after_failed_trial,
                "after_failed_trial",
                {
                    "TMT_FAILED_TRIAL_REASON": reason,
                    "TMT_FAILED_TRIAL_STATUS": "" if status is None else str(status),
                },
                failed_trial=True,
            )
        finally:
            with self._cleanup:
                self._cleaning = False
                self._cleanup.notify_all()

    def _record_timeout(self, grace_expired: bool) -> None:
        with self.lock:
            if grace_expired:
                self.forced_kills += 1
            else:
                self.graceful_timeouts += 1

    def close(self):
        if self.forkservers is not None:
            self.forkservers.close()
            self.forkservers = None

    def enable_forkserver(self, baseline, observations, extra_observations=None):
        if baseline.startup_hooks:
            return "custom Python startup hooks"
        environment = {
            k: v for k, v in os.environ.items() if k not in VOLATILE_ENV
        }
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        entry = Path(__file__).with_name("__init__.py").resolve()
        self.forkservers = ForkServers(
            lambda: ForkServer(
                BOOTSTRAP,
                entry,
                self.workspace.root,
                self.workspace.storage,
                environment,
                max(1.0, min(10.0, self.timeout)),
                suite_import_roots(self.workspace.root, baseline.collected),
                kill_grace=self.kill_grace,
            )
        )
        warm = self.execute(
            observations=observations,
            extra_observations=extra_observations,
            use_forkserver=True,
            forkserver_fallback=False,
        )
        self.forkserver_runs = 0
        if not warm_matches(baseline, warm):
            self.close()
            return (
                warm_failure_reason(warm, self.timeout)
                if warm.code is None
                else warm_mismatch_reason(baseline, warm)
            )
        return None

    def _run_forked(
        self, sandbox, project, request, response, log, *, allow_fallback=True
    ):
        dispatched = False
        try:
            with self.forkservers.lane() as server:
                server.prepare(project, request, response, log)
                try:
                    with self.lock:
                        self._check_start()
                        self.active_forkservers.add(server)
                        server.go()
                        dispatched = True
                        self._thread_local.launched = True
                        self.forkserver_runs += 1
                    try:
                        status = server.wait(self.timeout)
                        return status, bool(getattr(server, "last_timed_out", False))
                    except TimeoutError:
                        self._thread_local.timeout_wall = wall_time()
                        self._thread_local.timeout_mono = monotonic()
                        server.timeout()
                        status = server.wait(self.kill_grace + 2.0)
                        if not getattr(server, "last_timed_out", True):
                            return status, False
                        grace_expired = self.kill_grace <= 0 or status == -int(
                            signal.SIGKILL
                        )
                        if not self.cancelled:
                            self._record_timeout(grace_expired)
                        return status, True
                finally:
                    with self.lock:
                        self.active_forkservers.discard(server)
        except (OSError, ValueError):
            if dispatched or not allow_fallback:
                raise
            return self._run_spawned(sandbox, project, request, response, log)

    def _run_spawned(self, sandbox, project, request, response, log, extra_env=None):
        environment = _run_spawned_env(sandbox, extra_env=extra_env)
        entry = Path(__file__).with_name("__init__.py").resolve()
        process = None
        timed_out = False
        kill_grace_expired = False
        with log.open("wb") as stream:
            try:
                with self.lock:
                    self._check_start()
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            LAUNCH,
                            str(entry),
                            str(request),
                            str(response),
                        ],
                        cwd=project,
                        env=environment,
                        stdin=subprocess.DEVNULL,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    self.running.add(process.pid)
                    self._thread_local.launched = True
                wait_deadline = monotonic() + self.timeout
                nowait_result = (
                    _wait_exited_nowait(process.pid, self.timeout)
                    if _can_wait_nowait()
                    else None
                )
                if nowait_result is True:
                    pass
                elif nowait_result is False:
                    timed_out = True
                    self._thread_local.timeout_wall = wall_time()
                    self._thread_local.timeout_mono = monotonic()
                    if self.kill_grace > 0:
                        grace_deadline = monotonic() + self.kill_grace
                        signal_group(process.pid, signal.SIGTERM)
                        grace_result = _wait_exited_nowait(
                            process.pid, self.kill_grace
                        )
                        if grace_result is None:
                            try:
                                wait_for_exit(
                                    process, max(0.0, grace_deadline - monotonic())
                                )
                            except subprocess.TimeoutExpired:
                                kill_grace_expired = True
                                signal_group(process.pid, signal.SIGKILL)
                                process.wait()
                        elif not grace_result:
                            kill_grace_expired = True
                            signal_group(process.pid, signal.SIGKILL)
                    else:
                        kill_grace_expired = True
                        signal_group(process.pid, signal.SIGKILL)
                else:
                    try:
                        wait_for_exit(process, max(0.0, wait_deadline - monotonic()))
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        self._thread_local.timeout_wall = wall_time()
                        self._thread_local.timeout_mono = monotonic()
                        if self.kill_grace > 0:
                            signal_group(process.pid, signal.SIGTERM)
                            try:
                                wait_for_exit(process, self.kill_grace)
                            except subprocess.TimeoutExpired:
                                kill_grace_expired = True
                                signal_group(process.pid, signal.SIGKILL)
                                process.wait()
                        else:
                            kill_grace_expired = True
                            signal_group(process.pid, signal.SIGKILL)
                            process.wait()
            finally:
                if process is not None:
                    with self.lock:
                        self.running.discard(process.pid)
                    if process.returncode is None:
                        signal_group(process.pid, signal.SIGKILL)
                        process.wait()
        if timed_out and not self.cancelled:
            self._record_timeout(kill_grace_expired)
        return process.returncode, timed_out

    def cancel(self):
        with self.lock:
            self.cancelled = True
            self._cleanup.notify_all()
            for server in self.active_forkservers:
                server.interrupt()
            for pid in self.running:
                signal_group(pid, signal.SIGKILL)

    def execute(
        self,
        route="baseline",
        observations=None,
        edit: Edit | None = None,
        extra_file=None,
        override_file=None,
        args=None,
        use_forkserver=True,
        forkserver_fallback=True,
        coverage_paths=None,
        save_log: Path | None = None,
        extra_observations=None,
        trace_subprocesses: bool = False,
        track_progress: bool = False,
    ):
        self._thread_local.launched = False
        forked = (
            self.forkservers is not None
            and use_forkserver
            and not trace_subprocesses
        )
        try:
            with self.lock:
                self._check_start()
            with self.workspace.trial() as (sandbox, project):
                source_path = project / edit.path if edit else None
                if route == "physical" and edit:
                    source = load_source(source_path, project)
                    edited = edit.apply(source.text)
                    compile(edited, str(source_path), "exec", dont_inherit=True)
                    source_path.write_bytes(source.encoded_edit(edit))
                if extra_file:
                    path, text = extra_file
                    with (project / path).open("x", encoding="utf-8") as handle:
                        handle.write(text)
                if override_file:
                    path, payload = override_file
                    target_override = (project / path).resolve()
                    if not target_override.is_relative_to(project.resolve()):
                        raise ValueError(f"override file escapes snapshot: {path}")
                    if isinstance(payload, bytes):
                        target_override.write_bytes(payload)
                    else:
                        target_override.write_text(payload, encoding="utf-8")
                request = sandbox / "request.json"
                response = sandbox / "response.json"
                log = sandbox / "pytest.log"
                track_trial_progress = track_progress or route in {"physical", "overlay"}
                progress_path = (
                    sandbox / "baseline_progress.jsonl"
                    if track_trial_progress
                    else None
                )
                data = (
                    {
                        name: getattr(edit, name)
                        for name in (
                            "path",
                            "start",
                            "end",
                            "expression",
                            "replacement",
                            "line",
                            "column",
                            "is_expression",
                        )
                    }
                    if edit
                    else None
                )
                effective_args = _remap_test_args(
                    tuple(self.args if args is None else args),
                    self.workspace.root,
                    project,
                )
                extra_env = None
                subproc_hits_path = None
                if route == "physical" and edit and trace_subprocesses:
                    from .worker import expression_span

                    subproc_dir = sandbox / "tmt_subproc"
                    subproc_dir.mkdir(exist_ok=True)
                    (subproc_dir / "sitecustomize.py").write_text(
                        SUBPROCESS_SITECUSTOMIZE, encoding="utf-8"
                    )
                    subproc_hits_path = sandbox / "subproc_hits.jsonl"
                    existing_pypath = os.environ.get("PYTHONPATH", "")
                    pypath = (
                        f"{subproc_dir}{os.pathsep}{existing_pypath}"
                        if existing_pypath
                        else str(subproc_dir)
                    )
                    span_json = ""
                    if edit.is_expression:
                        orig_source = load_source(self.workspace.seed / edit.path, self.workspace.seed)
                        span_json = json.dumps(list(expression_span(data, orig_source)))
                    extra_env = {
                        "PYTHONPATH": pypath,
                        "TMT_IN_WORKER": "1",
                        "TMT_SUBPROC_TARGET": str((project / edit.path).resolve()),
                        "TMT_SUBPROC_START": str(edit.line),
                        "TMT_SUBPROC_END": str(edit.end_line),
                        "TMT_SUBPROC_SPAN": span_json,
                        "TMT_SUBPROC_ADDED_ONLY": "1" if edit.added_only else "",
                        "TMT_SUBPROC_HITS": str(subproc_hits_path),
                    }
                request.write_text(
                    json.dumps(
                        {
                            "original": str(self.workspace.root),
                            "protected_paths": sorted(map(str, self.workspace.excluded)),
                            "observations": observations or {},
                            "extra_observations": extra_observations or {},
                            "edit": data,
                            "route": route,
                            "args": effective_args,
                            "coverage_paths": list(coverage_paths or ()),
                            "subproc_hits": str(subproc_hits_path)
                            if subproc_hits_path
                            else None,
                            "progress_path": str(progress_path)
                            if progress_path
                            else None,
                        }
                    )
                )
                self._thread_local.timeout_wall = None
                self._thread_local.timeout_mono = None
                trial_start_wall = wall_time()
                trial_start_mono = monotonic()
                if forked:
                    status, timed_out = self._run_forked(
                        sandbox,
                        project,
                        request,
                        response,
                        log,
                        allow_fallback=forkserver_fallback,
                    )
                else:
                    status, timed_out = self._run_spawned(
                        sandbox, project, request, response, log, extra_env=extra_env
                    )
                # Reject option conflicts before saving even the baseline log.
                result = None
                if not timed_out and not status and response.exists():
                    result = json.loads(response.read_text())
                    if conflict := result.get("output_conflict"):
                        raise RuntimeError(conflict)
                log_saved = False
                log_save_error = None
                if save_log is not None and log.exists():
                    try:
                        _atomic_copy_log(log, save_log)
                        log_saved = True
                    except OSError as error:
                        log_save_error = str(error)
                detail, log_truncated = _read_log_excerpt(log)
                if timed_out:
                    if self.cancelled:
                        return Trial(
                            detail="interrupted",
                            cancelled=True,
                            launched=bool(getattr(self._thread_local, "launched", False)),
                        )
                    now = wall_time()
                    now_mono = monotonic()
                    recorded = getattr(self._thread_local, "timeout_wall", None)
                    recorded_mono = getattr(self._thread_local, "timeout_mono", None)
                    timeout_wall = (
                        recorded
                        if recorded is not None
                        else min(now, trial_start_wall + self.timeout)
                    )
                    timeout_mono = (
                        recorded_mono
                        if recorded_mono is not None
                        else min(now_mono, trial_start_mono + self.timeout)
                    )
                    baseline_progress = (
                        _parse_baseline_progress(
                            progress_path,
                            now,
                            timeout_wall=timeout_wall,
                            timeout_mono=timeout_mono,
                        )
                        if progress_path is not None
                        else None
                    )
                    self._run_abnormal_exit_hook("timeout", status)
                    if route in {"physical", "overlay"}:
                        self._run_failed_trial_hook("timeout", status)
                    if self.cancelled:
                        return Trial(
                            detail="interrupted",
                            cancelled=True,
                            launched=bool(getattr(self._thread_local, "launched", False)),
                        )
                    timeout_detail = detail or f"pytest timed out after {self.timeout:g}s"
                    if route in {"physical", "overlay"}:
                        parts = []
                        running = (
                            baseline_progress.get("running")
                            if baseline_progress is not None
                            else None
                        )
                        if running is not None:
                            parts.append(
                                f"trial timed out after {self.timeout:g}s "
                                f"during {running['nodeid']} "
                                f"(>{running['elapsed_seconds']:.1f}s)"
                            )
                        else:
                            parts.append(f"trial timed out after {self.timeout:g}s")
                        if baseline_progress is not None:
                            completed = baseline_progress.get("completed", 0)
                            collected = baseline_progress.get("collected")
                            if collected is not None:
                                parts.append(
                                    f"completed {completed}/{collected} tests before timeout"
                                )
                            elif completed:
                                parts.append(
                                    f"completed {completed} tests before timeout"
                                )
                        summary_prefix = "; ".join(parts)
                        timeout_detail = (
                            f"{summary_prefix}\n{detail}"
                            if detail
                            else summary_prefix
                        )
                    activated_before_timeout = bool(
                        baseline_progress and baseline_progress.get("activated")
                    ) or _subproc_hits_activated(
                        subproc_hits_path, timeout_mono=timeout_mono
                    )
                    return Trial(
                        active=activated_before_timeout,
                        detail=timeout_detail,
                        timed_out=True,
                        log_truncated=log_truncated,
                        log_saved=log_saved,
                        log_save_error=log_save_error,
                        baseline_progress=baseline_progress,
                        **_reported_doubts(progress_path),
                    )
                if result is None:
                    if self.cancelled:
                        return Trial(
                            detail="interrupted",
                            cancelled=True,
                            launched=bool(getattr(self._thread_local, "launched", False)),
                        )
                    if status is not None and status < 0:
                        hook_reason = "signal"
                        try:
                            sig_name = signal.Signals(-status).name
                        except ValueError:
                            sig_name = f"signal {-status}"
                        sig_detail = f"worker terminated by {sig_name} (status {status})"
                        merged_detail = (
                            f"{sig_detail}\n{detail}" if detail else sig_detail
                        )
                    else:
                        hook_reason = "exit" if status else "missing-response"
                        merged_detail = detail or f"worker exited with status {status}"
                    self._run_abnormal_exit_hook(hook_reason, status)
                    if route in {"physical", "overlay"}:
                        self._run_failed_trial_hook(hook_reason, status)
                    if self.cancelled:
                        return Trial(
                            detail="interrupted",
                            cancelled=True,
                            launched=bool(getattr(self._thread_local, "launched", False)),
                        )
                    exit_progress = (
                        _parse_baseline_progress(progress_path, wall_time())
                        if progress_path is not None
                        else None
                    )
                    activated_before_exit = bool(
                        exit_progress and exit_progress.get("activated")
                    ) or _subproc_hits_activated(subproc_hits_path)
                    return Trial(
                        active=activated_before_exit,
                        detail=merged_detail,
                        log_truncated=log_truncated,
                        log_saved=log_saved,
                        log_save_error=log_save_error,
                        **_reported_doubts(progress_path),
                    )
                if route in {"physical", "overlay"} and result.get("code") not in (0, None):
                    self._run_failed_trial_hook("failed", result.get("code"))
                    if self.cancelled:
                        return Trial(
                            detail="interrupted",
                            cancelled=True,
                            launched=bool(getattr(self._thread_local, "launched", False)),
                        )
                elif self.after_failed_trial:
                    # This also covers baseline-style witness checks running
                    # alongside a mutation whose cleanup may have failed.
                    with self.lock:
                        self._check_start()
                if result["outside"]:
                    return Trial(
                        detail=f"project modules imported outside the snapshot: {result['outside']}",
                        transport_error=forked,
                        log_saved=log_saved,
                        log_save_error=log_save_error,
                    )
                observed = {}
                raw_extra = result.get("extra_observations", {})
                raw_chain_hits = result.get("chain_hits", {})
                digest_payload = (
                    result["observations"]
                    if not raw_extra and not raw_chain_hits
                    else {
                        "observations": result["observations"],
                        "extra_observations": raw_extra,
                        "chain_hits": raw_chain_hits,
                    }
                )
                digest = hashlib.sha256(
                    json.dumps(digest_payload, sort_keys=True).encode()
                ).hexdigest()
                for key, summary in result["observations"].items():
                    summary["nearest_below"] = unpack(summary["nearest_below"])
                    summary["nearest_above"] = unpack(summary["nearest_above"])
                    summary["samples"] = {
                        int(rel): (unpack(a), unpack(b), test)
                        for rel, (a, b, test) in summary["samples"].items()
                    }
                    observed[key] = Observation(**summary)
                extra_obs = {}
                for key, payload in raw_extra.items():
                    kind = payload.get("kind")
                    if kind == "reach":
                        extra_obs[key] = True
                    elif kind == "condition":
                        extra_obs[key] = ConditionObservation(
                            hits=payload["hits"],
                            unknown=payload["unknown"],
                            seen_true=payload["seen_true"],
                            seen_false=payload["seen_false"],
                            true_test=payload["true_test"],
                            false_test=payload["false_test"],
                        )
                    elif kind == "boolop":
                        extra_obs[key] = BoolOpObservation(
                            arity=payload["arity"],
                            hits=payload["hits"],
                            unknown=payload["unknown"],
                            term_hits=payload["term_hits"],
                            term_true=payload["term_true"],
                            term_false=payload["term_false"],
                            term_true_count=payload.get("term_true_count", []),
                            term_false_count=payload.get("term_false_count", []),
                            term_pure_type=payload["term_pure_type"],
                            term_true_test=payload["term_true_test"],
                            term_false_test=payload["term_false_test"],
                        )
                    elif kind == "arith":
                        extra_obs[key] = ArithCompareObservation(
                            hits=payload["hits"],
                            unknown=payload["unknown"],
                            changed_ops=payload["changed_ops"],
                        )
                chain_hits = {
                    key: (int(val[0]), bool(val[1]))
                    for key, val in raw_chain_hits.items()
                }
                basetemp = result.get("basetemp")
                return Trial(
                    result["code"],
                    tuple(result["collected"]),
                    tuple(result["started"]),
                    tuple(map(tuple, result["outcomes"])),
                    result["active"],
                    result["failure_after_activation"],
                    detail,
                    False,
                    observed,
                    result["spawned"],
                    result.get("spawned_globally", False),
                    tuple(result.get("spawned_tests", ())),
                    bool(result.get("all_subprocesses_traced", False)),
                    result["bypassed"],
                    result.get("coverage", {}),
                    result["activation_known"],
                    digest,
                    result["startup_hooks"],
                    result["pytest_origin"],
                    False,
                    result.get("first_failure"),
                    log_truncated,
                    log_saved,
                    log_save_error,
                    extra_obs,
                    chain_hits,
                    first_activated_failure=result.get("first_activated_failure"),
                    activation_kind=result.get("activation_kind"),
                    explicit_maxfail=result.get("explicit_maxfail", False),
                    shared_basetemp=(
                        basetemp
                        if basetemp and not Path(basetemp).is_relative_to(sandbox)
                        else None
                    ),
                    collection_failed_after_activation=bool(
                        result.get("collection_failed_after_activation", False)
                    ),
                    spawns_inert=bool(result.get("spawns_inert", False)),
                    spawned_commands=tuple(
                        (command, test)
                        for command, test in result.get("spawned_commands", ())
                    ),
                )
        except _TrialBlocked as error:
            return Trial(detail=str(error), blocked=True, launched=self._thread_local.launched)
        except (OSError, SyntaxError, UnicodeError, ValueError) as error:
            if self.cancelled:
                return Trial(
                    detail="interrupted",
                    cancelled=True,
                    launched=bool(getattr(self._thread_local, "launched", False)),
                )
            return Trial(detail=str(error), transport_error=forked)
