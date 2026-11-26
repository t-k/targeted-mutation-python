"""Plan trials, gate decisions on baseline evidence, and evaluate campaigns."""

from __future__ import annotations

import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from .discovery import discover, load_source, proposals
from .model import Edit, Observation, Sample
from .runner import Runner, Trial
from .scope import Selection
from .workspace import Workspace

GAPS = frozenset({"input-gap", "assertion-gap", "source-survivor", "untested-change",
                  "weakened-test"})
INCOMPLETE = frozenset({"error", "timeout", "unstable", "audit-disagreement",
                        "not-evaluated", "witness-error"})


@dataclass(frozen=True)
class Options:
    profile: str = "targeted"
    jobs: int = 1
    timeout: float = 30.0
    deterministic: bool = False
    verify_survivors: bool = False
    audit: bool = False
    test_args: tuple[str, ...] = ()
    shard: tuple[int, int] = (0, 1)
    excluded_rules: tuple[str, ...] = ()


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

    @property
    def exit_code(self):
        if any(r.status in INCOMPLETE for r in self.results):
            return 3
        return 2 if any(r.status in GAPS and not r.suppression for r in self.results) else 0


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
    if (not trial.failure_after_activation
            or trial.started != baseline.started[:len(trial.started)]):
        return "invalid"
    return "failed"


class Campaign:
    def __init__(self, root: Path, selection: Selection, options: Options):
        self.root = root.resolve()
        self.selection = selection
        self.options = options

    def _sites(self, root):
        return [site for path in self.selection.paths
                for site in discover(load_source(root / path, root), self.options.profile)
                if self.selection.includes(path, site.line, site.end_line)]

    def _edits(self, sites, summaries):
        index, count = self.options.shard
        return [
            edit for site in sites for edit in proposals(site, summaries.get(site.id))
            if edit.rule not in self.options.excluded_rules and int(edit.id, 16) % count == index
        ]

    def list(self):
        sites = self._sites(self.root)
        return Report([Result(edit, "listed", "static", suppression=edit.ignore)
                       for edit in self._edits(sites, {})], sites=len(sites))

    def run(self) -> Report:
        with tempfile.TemporaryDirectory(prefix="tmt-python-") as directory:
            workspace = Workspace(self.root, Path(directory))
            workspace.prepare()
            sites = self._sites(workspace.seed)
            report = Report(sites=len(sites))
            if not sites:
                return report
            observe = {}
            for site in sites:
                if site.probe:
                    node = site.node
                    loc = [node.lineno, node.col_offset, node.end_lineno, node.end_col_offset]
                    observe.setdefault(site.source.path, []).append((loc, site.id))
            runner = Runner(workspace, self.options.timeout, self.options.test_args)
            baseline = runner.execute()
            if not baseline.passed:
                raise RuntimeError(f"ordinary pytest baseline did not pass\n{baseline.detail}")
            probe = runner.execute(observations=observe) if observe else baseline
            if not probe.passed or probe.signature != baseline.signature:
                raise RuntimeError(f"instrumented pytest baseline differed\n{probe.detail}")
            report.tests = len(baseline.collected)
            mutants = self._edits(sites, probe.observations)
            pool = ThreadPoolExecutor(max_workers=self.options.jobs)
            try:
                jobs = {
                    pool.submit(self._evaluate, edit, probe.observations.get(edit.site_id),
                                runner, baseline): index
                    for index, edit in enumerate(mutants)
                }
                completed = {}
                for future in as_completed(jobs):
                    outcome, route, audited = future.result()
                    completed[jobs[future]] = outcome
                    report.probe_replays += route == "probe"
                    report.source_runs += route == "source"
                    report.avoided += route == "skipped" and outcome.status == "input-gap"
                    report.audit_runs += audited
                report.results = [completed[i] for i in range(len(mutants))]
            except BaseException:
                runner.cancel()
                raise
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
            return report

    def _evaluate(self, edit: Edit, obs: Observation | None, runner: Runner, baseline: Trial):
        route = "probe" if edit.site_id else "source"
        sample = None
        observation = "unknown"
        if edit.site_id and obs is not None and not obs.unknown:
            sample = obs.infection(edit.old_op, edit.new_op, edit.shift)
            observation = "changed" if sample else "same"
        pruned = (observation == "same" and self.options.deterministic
                  and not self.options.verify_survivors)
        if pruned:
            status, evidence, detail = "input-gap", "observed", ""
        else:
            storage = "physical" if self.options.profile == "source-only" or not edit.is_expression else "overlay"
            trial = runner.execute(storage, edit=edit)
            if storage == "overlay" and not trial.active and trial.code in (0, 2, None):
                storage = "physical"
                trial = runner.execute(storage, edit=edit)
            run = trial_status(trial, baseline)
            if run == "passed" and not trial.active and edit.site_id and obs is None:
                status = "unreached"
            elif run == "failed" and observation == "same":
                status = "unstable"
            else:
                status = classify(route, observation, run, trial.active)
            evidence = "source-replay" if storage == "physical" else "replayed"
            detail = trial.detail if status in INCOMPLETE else ""
        audited = self.options.audit and storage_needed(pruned, evidence, status)
        if audited:
            physical = runner.execute("physical", edit=edit)
            expected = "failed" if status == "killed" else "passed"
            if trial_status(physical, baseline) != expected or not physical.active:
                status = "audit-disagreement"
                detail = physical.detail or "independent source replay disagreed"
        return (Result(edit, status, evidence, detail, sample[2] if sample else None, sample,
                       suppression=edit.ignore), "skipped" if pruned else route, audited)


def storage_needed(pruned, evidence, status):
    return (pruned or evidence == "replayed") and status in GAPS | {"killed"}
