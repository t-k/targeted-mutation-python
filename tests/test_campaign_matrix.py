import csv
from pathlib import Path

import pytest

from targeted_mutation_python.campaign import classify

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
