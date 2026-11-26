import csv
from pathlib import Path
from types import SimpleNamespace

import pytest

from targeted_mutation_python.campaign import Campaign, Options, classify, error_reason
from targeted_mutation_python.model import Edit, Observation
from targeted_mutation_python.runner import Trial

DIRECTORY = Path(__file__).parents[1] / "verification" / "pict"
FIELDS = ("Route", "Observation", "Run", "Deterministic", "Activation")


def rows(name):
    with (DIRECTORY / name).open() as handle:
        return [
            tuple(row[field] for field in FIELDS)
            for row in csv.DictReader(handle, delimiter="\t")
        ]


@pytest.mark.parametrize(FIELDS, rows("campaign.tsv"))
def test_pict_campaign_verdict(Route, Observation, Run, Deterministic, Activation):
    applied = Activation == "yes"
    status = classify(Route, Observation, Run, applied)
    if Run == "skipped":
        assert status == ("unreached" if Observation == "unreached" else "input-gap")
    elif Run == "timeout":
        assert status == "timeout"
    elif Run == "invalid" or not applied:
        assert status == "error"
    elif Run == "failed":
        assert status == "killed"
    elif Observation in {"same", "changed"}:
        assert status == ("input-gap" if Observation == "same" else "assertion-gap")
    else:
        assert status == "source-survivor"


def test_mandatory_pict_rows_are_generated():
    assert set(rows("campaign.seed.tsv")) <= set(rows("campaign.tsv"))


def test_evaluate_routes_counts_unstable_revert_and_error_reasons(tmp_path):
    (tmp_path / "m.py").write_text("x >= 5000\n")
    baseline = Trial(
        code=0,
        collected=("t::a",),
        started=("t::a",),
        outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "passed")),
    )
    obs = Observation()
    obs.add(4800, 5000, "t::a")
    obs.add(5000, 5000, "t::a")
    probe_edit = Edit(
        "e1", "m.py", 1, 1, 1, 10, 0, 9, "x >= 5000", "(x >= 4999)",
        "comparison-threshold", site_id="s1", old_op=">=", new_op=">=", shift=-1,
    )
    fake_ws = SimpleNamespace(seed=tmp_path)

    # 1) conventional mode does not prune same-observation comparison; counts probe vs source runs
    def make_runner(trial):
        return SimpleNamespace(
            workspace=fake_ws, execute=lambda route, **kw: trial
        )

    passed_active = Trial(
        code=0, collected=("t::a",), started=("t::a",),
        outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "passed")),
        active=True,
    )
    res, p_runs, s_runs, pruned, _ = Campaign(
        tmp_path, None, Options(profile="conventional", deterministic=True)
    )._evaluate(probe_edit, obs, make_runner(passed_active), baseline)
    assert res.status == "input-gap" and res.evidence == "replayed"
    assert (p_runs, s_runs, pruned) == (1, 0, False)

    # 2) unstable when failed despite identical recorded observations
    failed_active = Trial(
        code=1, collected=("t::a",), started=("t::a",),
        outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "failed")),
        active=True, failure_after_activation=True,
    )
    res2, p2, s2, _, _ = Campaign(
        tmp_path, None, Options(deterministic=False)
    )._evaluate(probe_edit, obs, make_runner(failed_active), baseline)
    assert res2.status == "unstable" and res2.evidence == "source-replay"
    assert (p2, s2) == (0, 1)

    # 3) git-revert survivor maps to untested-change
    rev_edit = Edit(
        "e2", "m.py", 1, 1, 1, 5, 0, 4, "a=1", "a=0", "git-revert", is_expression=False
    )
    res3, p3, s3, _, _ = Campaign(
        tmp_path, None, Options()
    )._evaluate(rev_edit, None, make_runner(passed_active), baseline)
    assert res3.status == "untested-change" and res3.evidence == "source-replay"
    assert (p3, s3) == (0, 1)

    # 4) error_reason explains subprocess, signature mismatch, and unactivated failure clearly
    spawned_trial = Trial(
        code=0, collected=("t::a",), started=("t::a",),
        outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "passed")),
        active=False, spawned=True, detail="1 passed",
    )
    res4, *_ = Campaign(tmp_path, None, Options())._evaluate(
        probe_edit, obs, make_runner(spawned_trial), baseline
    )
    assert res4.status == "error" and "subprocess" in res4.detail
    sig_mismatch = Trial(
        code=0, collected=("t::a",), started=("t::a",),
        outcomes=(("t::a", "setup", "skipped"),),
        active=True,
    )
    assert "outcomes differed" in error_reason(sig_mismatch, baseline, "invalid")
    unact_fail = Trial(
        code=1, collected=("t::a",), started=("t::a",),
        outcomes=(("t::a", "setup", "passed"), ("t::a", "call", "failed")),
        active=True, failure_after_activation=False,
    )
    assert "without activating" in error_reason(unact_fail, baseline, "invalid")
