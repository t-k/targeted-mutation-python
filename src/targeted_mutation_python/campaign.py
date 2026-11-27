"""Plan trials, gate decisions on baseline evidence, and evaluate campaigns."""

from __future__ import annotations

import fnmatch
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import monotonic

from .checkpoint import Checkpoint, identity
from .discovery import discover, load_source, proposals
from .model import Edit, Observation, Sample
from .revert import reversions
from .runner import Runner, Trial
from .scope import Selection, previous_files, test_file
from .witness import suggestion, synthesize_in_test_assertion, verify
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
    deterministic: bool = False
    verify_survivors: bool = False
    audit: bool = False
    test_args: tuple[str, ...] = ()
    shard: tuple[int, int] = (0, 1)
    excluded_rules: tuple[str, ...] = ()
    checkpoint: Path | None = None
    output_files: tuple[Path, ...] = ()
    copy_exclude: tuple[str, ...] = ()
    copy_include: tuple[str, ...] = ()
    baseline_log: Path | None = None
    since: str | None = None
    undo_changes: bool = False
    check_weakened: bool = True
    verify_witnesses: bool = False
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
    forkserver_warning: str | None = None
    pruning_warning: str | None = None
    auto_excluded: tuple[str, ...] = ()

    @property
    def exit_code(self):
        if any(r.status in INCOMPLETE for r in self.results):
            return 3
        return (
            2
            if any(r.status in GAPS and not r.suppression for r in self.results)
            else 0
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
    ):
        self.kind = kind
        self.summary = summary
        self.first_failure = trial.first_failure
        self.detail = trial.detail
        self.truncated = trial.log_truncated or bool(
            trial.first_failure and trial.first_failure.get("truncated")
        )
        self.log_path = log_path if trial.log_saved else None
        self.log_save_error = trial.log_save_error
        self.auto_excluded = auto_excluded
        self.exit_code = trial.code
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
        if self.log_path is not None:
            error["baseline_log"] = str(self.log_path)
        if self.log_save_error is not None:
            error["baseline_log_error"] = clean(self.log_save_error)
        if self.auto_excluded:
            error["snapshot_excluded"] = list(self.auto_excluded)
        return {"schema": 1, "exit_code": 1, "error": error}

    def format_lines(self) -> list[str]:
        from .report import clean, clean_lines

        header = self.summary
        if self.exit_code is not None:
            header = f"{header} (pytest exit code {self.exit_code})"
        lines = [header]
        if self.first_failure is not None:
            nodeid = "".join(clean_lines(self.first_failure.get("nodeid", "")))
            when = self.first_failure.get("when", "call")
            label = f"{nodeid} ({when})" if nodeid else when
            lines.append(f"first failure: {label}")
            for line in clean_lines(self.first_failure.get("message", "")):
                if line:
                    lines.append(f"  {line}")
            if self.first_failure.get("truncated"):
                lines.append("  ... [first failure message truncated]")
        elif self.detail:
            for line in clean_lines(self.detail):
                if line:
                    lines.append(f"  {line}")
        if self.truncated:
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
        return lines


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


def trial_status(trial: Trial, baseline: Trial) -> str:
    if trial.timed_out:
        return "timeout"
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


def _affected_tests(edit: Edit, baseline: Trial) -> tuple[str, ...] | None:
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
    hits: set[str] = set()
    for lineno in range(edit.line, edit.end_line + 1):
        hits.update(file_lines.get(str(lineno), ()))
    for scope_kind, scope_id in coverage.get("shared_scopes", {}).get(edit.path, ()):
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
    if baseline.spawned:
        if not baseline.spawned_tests:
            return None
        hits.update(baseline.spawned_tests)
    if not hits:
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


def error_reason(trial: Trial, baseline: Trial, run: str) -> str:
    if trial.transport_error:
        reason = "trial worker transport failed"
    elif trial.code not in (0, 1):
        reason = f"pytest exited with code {trial.code}"
    elif trial.collected != baseline.collected:
        reason = "pytest collected test inventory differed from baseline"
    elif trial.code == 0 and trial.signature != baseline.signature:
        reason = "pytest test outcomes differed from baseline"
    elif trial.code == 1 and not trial.failure_after_activation:
        reason = "pytest failed without activating the mutation in the failing test"
    elif trial.code == 1 and trial.started != baseline.started[: len(trial.started)]:
        reason = "pytest test execution order differed from baseline"
    elif not trial.active and (baseline.spawned or trial.spawned):
        reason = "mutation was not activated in the main process (subprocess was spawned)"
    elif not trial.active and not trial.activation_known:
        reason = "mutation activation could not be verified (tracer lost or bytecode position unavailable)"
    elif not trial.active:
        reason = "mutation was not activated"
    else:
        reason = f"trial ended with {run}"
    return f"{reason}: {trial.detail}" if trial.detail else reason


class Campaign:
    def __init__(
        self, root: Path, selection: Selection, options: Options, progress=None
    ):
        self.root = root.resolve()
        self.selection = selection
        self.options = options
        self.progress = progress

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

    def _edits(self, sites, summaries, root, previous):
        index, count = self.options.shard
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
        return [
            edit
            for edit in edits
            if edit.rule not in self.options.excluded_rules
            and int(edit.id, 16) % count == index
        ]

    def _previous(self, include_tests):
        if not self.options.since or not (self.options.undo_changes or include_tests):
            return {}
        sources = frozenset(self.selection.paths if self.options.undo_changes else ())
        return previous_files(self.root, self.options.since, sources, include_tests)

    def list(self):
        sites = self._sites(self.root)
        previous = self._previous(include_tests=False)
        return Report(
            [
                Result(edit, "listed", "static", suppression=edit.ignore)
                for edit in self._edits(sites, {}, self.root, previous)
            ],
            sites=len(sites),
        )

    def run(self) -> Report:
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
            previous = self._previous(include_tests=self.options.check_weakened)
            tests_changed = self.options.check_weakened and any(
                test_file(name) for name in previous
            )
            changed_sites = self._sites(workspace.seed)
            changed_site_ids = {site.id for site in changed_sites}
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
            )
            if not sites and not self.options.undo_changes:
                return report
            observe = {}
            for site in sites:
                if site.probe:
                    node = site.node
                    loc = [
                        node.lineno,
                        node.col_offset,
                        node.end_lineno,
                        node.end_col_offset,
                    ]
                    observe.setdefault(site.source.path, []).append((loc, site.id))
            initial_timeout = (
                300.0 if self.options.timeout is None else self.options.timeout
            )
            runner = Runner(workspace, initial_timeout, self.options.test_args)
            resources.callback(runner.close)
            started = monotonic()
            target_paths = sorted({site.source.path for site in sites})
            baseline = runner.execute(
                coverage_paths=target_paths, save_log=self.options.baseline_log
            )
            baseline_elapsed = monotonic() - started
            if not baseline.passed:
                raise BaselineError(
                    "ordinary",
                    "ordinary pytest baseline did not pass",
                    baseline,
                    self.options.baseline_log,
                    report.auto_excluded,
                )
            if baseline.log_save_error is not None:
                raise OSError(
                    f"could not write baseline log {self.options.baseline_log}: "
                    f"{baseline.log_save_error}"
                )
            if self.options.timeout is None:
                runner.timeout = max(5.0, 5.0 + 5.0 * baseline_elapsed)
            probe = (
                runner.execute(
                    observations=observe, save_log=self.options.baseline_log
                )
                if observe
                else baseline
            )
            if not probe.passed or probe.signature != baseline.signature:
                raise BaselineError(
                    "instrumented",
                    "instrumented pytest baseline differed",
                    probe,
                    self.options.baseline_log,
                    report.auto_excluded,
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
            )
            if self.options.deterministic and (baseline.spawned or baseline.bypassed):
                reasons = []
                if baseline.spawned:
                    reasons.append("subprocess spawned during baseline")
                if baseline.bypassed:
                    reasons.append("observed file executed outside import hook")
                report.pruning_warning = "; ".join(reasons)
            report.tests = len(baseline.collected)
            mutants = self._edits(sites, probe.observations, workspace.seed, previous)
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
            checkpoint_path = self.options.checkpoint
            if checkpoint_path:
                configuration = {
                    key: value
                    for key, value in asdict(self.options).items()
                    if key not in {"checkpoint", "output_files", "quiet", "baseline_log"}
                }
                configuration["baseline"] = (
                    baseline.signature,
                    baseline.spawned,
                    baseline.bypassed,
                )
                configuration["observations"] = probe.observation_digest
                journal = Checkpoint(
                    checkpoint_path, identity(workspace.seed, configuration, mutants)
                )
            else:
                journal = nullcontext()
            with journal as checkpoint:
                if self.options.runner == "forkserver" and any(
                    not checkpoint or edit.id not in checkpoint.records
                    for edit in mutants
                ):
                    report.forkserver_warning = runner.enable_forkserver(probe, observe)
                self._dispatch(
                    mutants, probe.observations, runner, baseline, report, checkpoint
                )
            if tests_changed:
                self._weakened(
                    report,
                    workspace,
                    previous,
                    unchanged_edit_ids,
                    has_source_changes=bool(changed_sites),
                    timeout=runner.timeout,
                )
            report.forkserver_runs = runner.forkserver_runs
            return report

    def _dispatch(self, mutants, observations, runner, baseline, report, checkpoint):
        pool = ThreadPoolExecutor(max_workers=self.options.jobs)
        try:
            jobs = {}
            completed = {}
            for index, edit in enumerate(mutants):
                obs = observations.get(edit.site_id)
                cached = checkpoint.records.get(edit.id) if checkpoint else None
                if cached is not None:
                    if cached.get("status") not in GAPS | {"killed", "unreached"}:
                        raise ValueError(f"invalid checkpoint verdict for {edit.id}")
                    use_sample = cached.get("has_sample", True)
                    sample = (
                        obs.infection(
                            edit.old_op, edit.new_op, edit.shift, edit.shift_left
                        )
                        if (obs and use_sample)
                        else None
                    )
                    completed[index] = Result(
                        edit,
                        cached["status"],
                        cached["evidence"],
                        test=sample[2] if sample else None,
                        observed_operands=sample,
                        witness=cached.get("witness"),
                        suppression=edit.ignore,
                    )
                    report.resumed += 1
                else:
                    jobs[pool.submit(self._evaluate, edit, obs, runner, baseline)] = (
                        index
                    )
            total = len(mutants)
            done = len(completed)
            killed_so_far = sum(r.status == "killed" for r in completed.values())
            gaps_so_far = sum(r.status in GAPS for r in completed.values())
            incomplete_so_far = sum(r.status in INCOMPLETE for r in completed.values())
            last_report = monotonic()
            for future in as_completed(jobs):
                outcome, probe_runs, source_runs, pruned, audited = future.result()
                completed[jobs[future]] = outcome
                done += 1
                killed_so_far += outcome.status == "killed"
                gaps_so_far += outcome.status in GAPS
                incomplete_so_far += outcome.status in INCOMPLETE
                report.probe_replays += probe_runs
                report.source_runs += source_runs
                report.avoided += pruned and outcome.status == "input-gap"
                report.audit_runs += audited
                if checkpoint and outcome.status not in INCOMPLETE:
                    checkpoint.store(
                        outcome.edit.id,
                        {
                            "status": outcome.status,
                            "evidence": outcome.evidence,
                            "witness": outcome.witness,
                            "has_sample": outcome.observed_operands is not None,
                        },
                    )
                now = monotonic()
                if (
                    self.progress is not None
                    and not self.options.quiet
                    and (now - last_report >= 2.0)
                ):
                    self.progress(
                        done, total, killed_so_far, gaps_so_far, incomplete_so_far
                    )
                    last_report = now
            report.results = [completed[i] for i in range(len(mutants))]
        except BaseException:
            runner.cancel()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    def _weakened(
        self,
        report,
        workspace,
        previous,
        unchanged_edit_ids=frozenset(),
        *,
        has_source_changes=True,
        timeout=30.0,
    ):
        candidates = [
            r
            for r in report.results
            if r.status in GAPS | {"unreached"}
            and r.edit.rule != "git-revert"
            and not r.suppression
        ]
        if not candidates:
            if unchanged_edit_ids:
                report.results = [
                    r for r in report.results if r.edit.id not in unchanged_edit_ids
                ]
            return
        storage = workspace.storage / "previous"
        storage.mkdir()
        older = Workspace(workspace.root, storage)
        shutil.copytree(workspace.seed, older.seed, symlinks=True)
        for name, data in previous.items():
            if not test_file(name):
                continue
            rel_parts = Path(name)
            candidates_rel = [name, *(p.as_posix() for p in rel_parts.parents if p.as_posix() != ".")]
            if any(
                fnmatch.fnmatchcase(part, pattern)
                for part in candidates_rel
                for pattern in self.options.copy_exclude
            ):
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
        runner = Runner(older, timeout, self.options.test_args)
        baseline = runner.execute()
        replacements = {}
        if not baseline.passed:
            incompatible = (
                has_source_changes
                and not baseline.timed_out
                and baseline.code in (1, 2)
            )
            if incompatible:
                # Production code changed incompatibly with previous tests;
                # preserve current changed-line findings and drop unchanged-only extras.
                if unchanged_edit_ids:
                    report.results = [
                        r for r in report.results if r.edit.id not in unchanged_edit_ids
                    ]
                return
            for current in candidates:
                replacements[current.edit.id] = replace(
                    current,
                    status="error",
                    evidence="previous-tests",
                    detail=f"previous pytest baseline did not pass: {baseline.detail}",
                )
            report.results = [replacements.get(r.edit.id, r) for r in report.results]
            return
        for current in candidates:
            trial = runner.execute("physical", edit=current.edit)
            report.source_runs += 1
            verdict = trial_status(trial, baseline)
            if verdict == "failed":
                replacements[current.edit.id] = replace(
                    current, status="weakened-test", evidence="previous-tests"
                )
            elif verdict != "passed":
                replacements[current.edit.id] = replace(
                    current,
                    status="error",
                    evidence="previous-tests",
                    detail=trial.detail,
                )
        updated = []
        for r in report.results:
            item = replacements.get(r.edit.id, r)
            if (
                r.edit.id in unchanged_edit_ids
                and item.status not in {"weakened-test"} | INCOMPLETE
            ):
                continue
            updated.append(item)
        report.results = updated

    def _evaluate(
        self, edit: Edit, obs: Observation | None, runner: Runner, baseline: Trial
    ):
        route = "probe" if edit.site_id else "source"
        sample = None
        observation = "unknown"
        unreached_probe = (
            route == "probe"
            and obs is None
            and bool(baseline.collected)
            and not baseline.spawned
            and not baseline.bypassed
            and not baseline.startup_hooks
        )
        if (
            edit.site_id
            and obs is not None
            and not obs.unknown
            and not baseline.spawned
            and not baseline.bypassed
        ):
            sample = obs.infection(
                edit.old_op, edit.new_op, edit.shift, edit.shift_left
            )
            observation = "changed" if sample else "same"
        selected = (
            _affected_tests(edit, baseline)
            if self.options.deterministic and not self.options.verify_survivors
            else None
        )
        unreached_by_coverage = (
            selected is not None and len(selected) == 0 and not baseline.spawned
        )
        pruned_unreached = (
            (unreached_probe or unreached_by_coverage)
            and self.options.deterministic
            and not self.options.verify_survivors
        )
        pruned = (
            self.options.profile != "conventional"
            and observation == "same"
            and self.options.deterministic
            and not self.options.verify_survivors
        )
        probe_runs = source_runs = 0
        if pruned_unreached:
            status, evidence, detail = "unreached", "observed", ""
        elif pruned:
            status, evidence, detail = "input-gap", "observed", ""
        else:
            storage = (
                "physical"
                if not self.options.deterministic
                or baseline.spawned
                or baseline.bypassed
                or route == "source"
                or self.options.profile == "source-only"
                or not edit.is_expression
                else "overlay"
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
            exec_kwargs = {"edit": edit}
            if trial_args != self.options.test_args:
                exec_kwargs["args"] = trial_args
            trial = runner.execute(storage, **exec_kwargs)
            probe_runs += storage == "overlay"
            source_runs += storage == "physical"
            if (
                storage == "overlay"
                and not trial.transport_error
                and not trial.timed_out
                and (
                    trial.spawned
                    or trial.bypassed
                    or not trial.active
                    and trial.code in (0, 2, None)
                )
            ):
                storage = "physical"
                trial = runner.execute(storage, **exec_kwargs)
                source_runs += 1
            if trial.spawned or trial.bypassed:
                observation = "unknown"
                sample = None
            run = trial_status(trial, expected_baseline)
            # If a narrowed subset run survived, confirm on the full suite so
            # cross-test shared-state assertions cannot be missed.
            if use_subset and run == "passed":
                full_args = _with_failfast(self.options.test_args)
                full_kwargs = {"edit": edit}
                if full_args != self.options.test_args:
                    full_kwargs["args"] = full_args
                trial = runner.execute(storage, **full_kwargs)
                probe_runs += storage == "overlay"
                source_runs += storage == "physical"
                expected_baseline = baseline
                if trial.spawned or trial.bypassed:
                    observation = "unknown"
                    sample = None
                run = trial_status(trial, expected_baseline)
            if (
                run == "passed"
                and not trial.active
                and trial.activation_known
                and not baseline.spawned
                and not trial.spawned
            ):
                status = "unreached"
            elif run == "failed" and observation == "same":
                status = "unstable"
            else:
                status = classify(route, observation, run, trial.active)
            evidence = "source-replay" if storage == "physical" else "replayed"
            if status == "error":
                detail = error_reason(trial, expected_baseline, run)
            elif status in INCOMPLETE:
                detail = trial.detail
            else:
                detail = ""
        audited = self.options.audit and (
            storage_needed(pruned, evidence, status)
            or (
                self.options.deterministic
                and selected is not None
                and len(selected) < len(baseline.collected)
                and status in GAPS | {"killed", "unreached"}
            )
        )
        if audited:
            physical = runner.execute("physical", edit=edit, use_forkserver=False)
            if status == "unreached":
                if trial_status(physical, baseline) != "passed" or physical.active:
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
            sample[2] if sample else None,
            sample,
            suppression=edit.ignore,
        )
        witness = suggestion(runner.workspace.seed, outcome) if status in GAPS else None
        if witness and self.options.verify_witnesses and not outcome.suppression:
            witness = verify(runner, outcome, witness)
            if witness["status"] == "error":
                outcome = replace(
                    outcome,
                    status="witness-error",
                    detail=witness.get("detail", "witness verification failed"),
                )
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
    return (pruned or evidence == "replayed") and status in GAPS | {"killed"}
