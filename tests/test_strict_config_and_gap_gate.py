"""Strict [tool.tmt] validation and the --fail-on-gaps / --no-fail-on-gaps exit-code gate."""

import csv
import json
from dataclasses import fields
from pathlib import Path

import pytest
from test_cli import run_cli
from test_integration import project
from test_ts_review_cross_check import _init_repo

from targeted_mutation_python import cli
from targeted_mutation_python.campaign import GAPS, Edit, Report, Result

PICT_DIR = Path(__file__).resolve().parents[1] / "verification" / "pict"
SOURCE = "def qualifies(price):\n    return price >= 5000\n"
GAP_TESTS = (
    "from shipping import qualifies\n"
    "def test_q():\n    assert not qualifies(4800)\n    assert qualifies(5000)\n"
)


def _pict_rows(name):
    with (PICT_DIR / f"{name}.tsv").open(encoding="utf-8", newline="") as handle:
        return [
            pytest.param(row, id="-".join(row.values()))
            for row in csv.DictReader(handle, delimiter="\t")
        ]


def _configured(tmp_path, text):
    root = project(tmp_path, SOURCE, GAP_TESTS)
    (root / "pyproject.toml").write_text(text, encoding="utf-8")
    return root


# Shared-table text, sub-table text, expected message, and the CLI flags overriding the bad key.
PROBLEMS = {
    "none": ("jobs = 1\n", "", None, ()),
    "unknown_shared": ("jbos = 1\n", "", "unknown key 'jbos' in [tool.tmt] — did you mean 'jobs'?", ()),
    "unknown_spawn": ("", "[tool.tmt.spawn]\njbos = 1\n", "unknown key 'jbos' in [tool.tmt.spawn]", ()),
    "unknown_forkserver": (
        "", "[tool.tmt.forkserver]\njbos = 1\n", "unknown key 'jbos' in [tool.tmt.forkserver]", (),
    ),
    "wrong_type": ('jobs = "1"\n', "", "[tool.tmt].jobs must be an integer", ("--jobs", "1")),
    "out_of_range": ("jobs = 0\n", "", "[tool.tmt].jobs must be positive", ("--jobs", "1")),
    "bad_choice": ('format = "xml"\n', "", "invalid [tool.tmt].format: 'xml'", ("--format", "json")),
    "bad_lines_shared": (
        'lines = ["src/shipping.py:0"]\n', "",
        "[tool.tmt].lines: invalid line range: 'src/shipping.py:0'", ("--lines", "src/shipping.py:2"),
    ),
    "bad_lines_spawn": (
        "", '[tool.tmt.spawn]\nlines = ["invalid"]\n',
        "[tool.tmt.spawn].lines: expected FILE:LINE[-END], got 'invalid'",
        ("--lines", "src/shipping.py:2"),
    ),
    "bad_lines_forkserver": (
        "", '[tool.tmt.forkserver]\nlines = ["src/shipping.py:10-2"]\n',
        "[tool.tmt.forkserver].lines: invalid line range: 'src/shipping.py:10-2'",
        ("--lines", "src/shipping.py:2"),
    ),
    "blank_lines_shared": (
        'lines = ["   :1"]\n', "",
        "[tool.tmt].lines: expected FILE:LINE[-END], got '   :1'", ("--lines", "src/shipping.py:2"),
    ),
    "blank_lines_spawn": (
        "", '[tool.tmt.spawn]\nlines = [" :1-2"]\n',
        "[tool.tmt.spawn].lines: expected FILE:LINE[-END], got ' :1-2'",
        ("--lines", "src/shipping.py:2"),
    ),
    "blank_lines_forkserver": (
        "", '[tool.tmt.forkserver]\nlines = ["   :1"]\n',
        "[tool.tmt.forkserver].lines: expected FILE:LINE[-END], got '   :1'",
        ("--lines", "src/shipping.py:2"),
    ),
    "mixed_types_forkserver": (
        "", '[tool.tmt.forkserver]\nexclude_rule = [1, "return-valu"]\n',
        "[tool.tmt.forkserver].exclude_rule must be a list of strings (item 1 is int); "
        "[tool.tmt.forkserver].exclude_rule: Unknown rule 'return-valu'. Did you mean 'return-value'?",
        ("--exclude-rule", "return-value"),
    ),
}


@pytest.mark.parametrize("row", _pict_rows("strict-config"))
def test_config_problems_always_fail(row, tmp_path, capsys):
    shared, sub_table, message, override = PROBLEMS[row["Problem"]]
    quiet = "quiet = true\n" if row["Quiet"] == "config" else ""
    root = _configured(tmp_path, f"[tool.tmt]\n{quiet}{shared}{sub_table}")
    arguments = ["analyze", "--root", str(root), "--list"]
    if row["Quiet"] == "cli":
        arguments.append("--quiet")
    if row["CliOverride"] == "yes":
        arguments.extend(override)
    if row["NoConfig"] == "yes":
        arguments.append("--no-config")
    code = cli.main(arguments)
    captured = capsys.readouterr()
    if message is None or row["NoConfig"] == "yes":
        assert code == 0, captured.err
        assert captured.out
        assert "configuration" not in captured.err
    else:
        assert code == 1
        assert captured.out == ""
        assert message in captured.err
        assert "(ignored)" not in captured.err


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ("jobs = true", "jobs must be an integer"),
        ("jobs = -1", "jobs must be positive"),
        ("sample_prior_killed = -1", "sample_prior_killed must be non-negative"),
        ("sample_prior_killed = 1.5", "sample_prior_killed must be an integer"),
        ("timeout = 0", "timeout must be positive and finite"),
        ("timeout = nan", "timeout must be positive and finite"),
        ("timeout = inf", "timeout must be positive and finite"),
        ("timeout = 1" + "0" * 400, "timeout must be positive and finite"),
        ("timeout = '5'", "timeout must be a number"),
        ("baseline_timeout = -1", "baseline_timeout must be positive and finite"),
        ("kill_grace = -0.1", "kill_grace must be between 0 and 86400 seconds"),
        ("kill_grace = 86401", "kill_grace must be between 0 and 86400 seconds"),
        ("kill_grace = nan", "kill_grace must be between 0 and 86400 seconds"),
        ("quiet = 'yes'", "quiet must be a boolean"),
        ("fail_on_gaps = 0", "fail_on_gaps must be a boolean"),
        ("format = ['json']", "invalid [tool.tmt].format"),
        ("mutators = {}", "invalid [tool.tmt].mutators"),
        ("runner = 'thread'", "invalid [tool.tmt].runner"),
        ("paths = 'src'", "paths must be a list of strings"),
        ("exclude = ['a', 1]", "exclude must be a list of strings"),
        ('pytest_args = ["a", "\\u0000"]', "pytest_args: must not contain NUL bytes"),
        ("exclude_rule = ['comparison-boundry']", "exclude_rule: Unknown rule 'comparison-boundry'"),
        ("lines = ['a.py:5-2']", "[tool.tmt].lines: invalid line range: 'a.py:5-2'"),
        ("lines = ['a.py:0-2']", "[tool.tmt].lines: invalid line range: 'a.py:0-2'"),
        ("lines = ['a.py:']", "[tool.tmt].lines: expected FILE:LINE[-END], got 'a.py:'"),
        ("lines = ['']", "[tool.tmt].lines: expected FILE:LINE[-END], got ''"),
        ("lines = ['a.py:1" + "0" * 5000 + "']", "[tool.tmt].lines: "),
        *(
            (f"{key} = ['ok', '{blank}']", f"[tool.tmt].{key}: must not contain empty strings")
            for key in (
                "paths", "exclude", "copy_exclude", "copy_include", "test", "skip_killed_from",
            )
            for blank in ("", " ")
        ),
        ("skip_killed_from = 'a.json'", "skip_killed_from must be a list of strings"),
        ("after_failed_trial = ''", "after_failed_trial must be a non-empty string"),
        ("baseline = 1", "baseline must be a string path"),
        ("baseline_log = ''", "baseline_log must be a non-empty string"),
        ("since = ''", "since must be a non-empty string"),
        ("since = 1", "since must be a string\n"),
        ('since = "a\\u0000"', "since must be a non-empty string without NUL bytes"),
        ("baseline_log = 1", "baseline_log must be a string path"),
        ("shard = '-1/2'", "[tool.tmt].shard must use INDEX/COUNT"),
        ("shard = '2/2'", "[tool.tmt].shard must use INDEX/COUNT"),
        ("shard = 'half'", "[tool.tmt].shard must use INDEX/COUNT"),
        ("spawn = 1", "[tool.tmt.spawn] must be a table"),
        ("forkserver = []", "[tool.tmt.forkserver] must be a table"),
    ],
)
def test_invalid_values_fail_under_quiet(entry, message, tmp_path, capsys):
    root = _configured(tmp_path, f"[tool.tmt]\n{entry}\n")
    assert cli.main(["analyze", "--root", str(root), "--list", "--quiet"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


@pytest.mark.parametrize("text", ["tool = 1\n", "[tool]\ntmt = false\n", "[[tool.tmt]]\n", "[tool.tmt\n"])
def test_malformed_sections_fail_without_traceback(text, tmp_path, capsys):
    root = _configured(tmp_path, text)
    assert cli.main(["analyze", "--root", str(root), "--list", "--quiet"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("targeted-mutation-python: ")
    assert str(root / "pyproject.toml") in captured.err


def test_undecodable_pyproject_names_the_file(tmp_path, capsys):
    root = _configured(tmp_path, "")
    (root / "pyproject.toml").write_bytes(b"\xff\xfe")
    assert cli.main(["analyze", "--root", str(root), "--list", "--quiet"]) == 1
    assert f"cannot parse {root / 'pyproject.toml'}: " in capsys.readouterr().err


def test_boundary_values_and_other_tools_are_accepted(tmp_path, capsys):
    root = _configured(
        tmp_path,
        "[tool.other]\njbos = 1\n"
        "[tool.tmt]\njobs = 1\nkill_grace = 0\ntimeout = 0.5\nsample_prior_killed = 0\n"
        'shard = "0/1"\npytest_args = [""]\nlines = ["src/shipping.py:1", "src/shipping.py:2-2"]\n'
        # Whether a line selector's file exists is only checked for the settings in effect.
        '[tool.tmt.forkserver]\nkill_grace = 86400\nlines = ["src/missing.py:1-99"]\n',
    )
    assert cli.main(["analyze", "--root", str(root), "--list"]) == 0, capsys.readouterr().err


def test_all_problems_are_reported_in_one_run(tmp_path, capsys):
    root = _configured(
        tmp_path,
        "[tool.tmt]\nquiet = 1\njbos = 1\n"
        '[tool.tmt.spawn]\nrunner = "spawn"\n[tool.tmt.forkserver]\ntimeout = 0\n',
    )
    assert cli.main(["analyze", "--root", str(root), "--list"]) == 1
    err = capsys.readouterr().err
    assert "[tool.tmt].quiet must be a boolean" in err
    assert "unknown key 'jbos' in [tool.tmt]" in err
    assert "unknown key 'runner' in [tool.tmt.spawn]; " in err  # nothing similar to suggest
    assert "[tool.tmt.forkserver].timeout must be positive" in err
    assert err.count("; ") == 3


def test_every_invalid_list_item_is_reported_in_one_run(tmp_path, capsys):
    root = _configured(
        tmp_path,
        "[tool.tmt]\njbos = 1\n"
        'exclude_rule = ["comparison-boundry", "return-value", "return-valu", "zzz", "return-valu"]\n'
        'lines = ["bad", "a.py:1", "a.py:3-1", "nul\\u0000"]\n'
        'exclude = ["", "nul\\u0000"]\n',
    )
    assert cli.main(["analyze", "--root", str(root), "--list", "--quiet"]) == 1
    err = capsys.readouterr().err
    for message in (
        "unknown key 'jbos' in [tool.tmt]",
        "[tool.tmt].exclude_rule: Unknown rule 'comparison-boundry'. Did you mean 'comparison-operator'?",
        "[tool.tmt].exclude_rule: Unknown rule 'return-valu'. Did you mean 'return-value'?",
        "[tool.tmt].exclude_rule: Unknown rule 'zzz'. Valid rules: ",
        "[tool.tmt].lines: must not contain NUL bytes",
        "[tool.tmt].lines: expected FILE:LINE[-END], got 'bad'",
        "[tool.tmt].lines: invalid line range: 'a.py:3-1'",
        "[tool.tmt].exclude: must not contain NUL bytes",
        "[tool.tmt].exclude: must not contain empty strings",
    ):
        assert err.count(message) == 1, message
    assert err.count("; ") == 8


def test_non_string_items_do_not_hide_other_invalid_items(tmp_path, capsys):
    root = _configured(
        tmp_path,
        "[tool.tmt]\n"
        'exclude_rule = ["comparison-boundry", 1, "return-valu"]\n'
        'lines = ["bad", false, "a.py:3-1", 1.5, "a.py:1"]\n'
        'paths = ["", 123]\n'
        'pytest_args = [["-x"], ""]\n',
    )
    assert cli.main(["analyze", "--root", str(root), "--list", "--quiet"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    for message in (
        "[tool.tmt].exclude_rule must be a list of strings (item 2 is int)",
        "[tool.tmt].exclude_rule: Unknown rule 'comparison-boundry'. Did you mean 'comparison-operator'?",
        "[tool.tmt].exclude_rule: Unknown rule 'return-valu'. Did you mean 'return-value'?",
        "[tool.tmt].lines must be a list of strings (item 2 is bool, item 4 is float)",
        "[tool.tmt].lines: expected FILE:LINE[-END], got 'bad'",
        "[tool.tmt].lines: invalid line range: 'a.py:3-1'",
        "[tool.tmt].paths must be a list of strings (item 2 is int)",
        "[tool.tmt].paths: must not contain empty strings",
        "[tool.tmt].pytest_args must be a list of strings (item 1 is list)",
    ):
        assert captured.err.count(message) == 1, message
    assert captured.err.count("; ") == 8
    assert captured.err.index("exclude_rule must be") < captured.err.index("exclude_rule: Unknown")


@pytest.mark.parametrize("blank", ["", "  "])
@pytest.mark.parametrize(
    ("option", "message"),
    [
        ("paths", "paths must not contain empty strings"),
        ("--exclude", "--exclude must not contain empty strings"),
        ("--copy-exclude", "--copy-exclude must not contain empty strings"),
        ("--copy-include", "--copy-include must not contain empty strings"),
        ("--test", "--test must not contain empty strings"),
        ("--since", "--since must be a non-empty string"),
        ("--lines", "expected FILE:LINE[-END], got "),
    ],
)
def test_blank_command_line_values_never_widen_the_scope(
    option, message, blank, tmp_path, capsys
):
    # The blank value overrides a valid configured one, so it must not fall back to the default.
    root = _configured(tmp_path, '[tool.tmt]\npaths = ["src"]\nexclude = ["x.py"]\n')
    given = [blank] if option == "paths" else [f"{option}={blank}"]
    assert cli.main(["analyze", "--root", str(root), "--list", "--quiet", *given]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


def test_blank_since_with_undo_changes_is_not_reported_as_missing(tmp_path, capsys):
    root = _configured(tmp_path, '[tool.tmt]\nsince = "HEAD"\n')
    arguments = ["analyze", "--root", str(root), "--list", "--undo-changes", "--since", "", ""]
    assert cli.main(arguments) == 1
    err = capsys.readouterr().err
    assert "paths must not contain empty strings; --since must be a non-empty string" in err
    assert "requires --since" not in err


def test_blank_path_next_to_a_valid_one_is_rejected(tmp_path, capsys):
    root = _configured(tmp_path, "")
    base = ["analyze", "--root", str(root), "--list"]
    assert cli.main([*base, "src", ""]) == 1
    assert "paths must not contain empty strings" in capsys.readouterr().err
    assert cli.main([*base, "src"]) == 0


def test_every_unknown_command_line_rule_is_reported(tmp_path, capsys):
    root = _configured(tmp_path, "")
    arguments = ["--exclude-rule", "comparison-boundry", "--exclude-rule", "return-valu"]
    assert cli.main(["analyze", "--root", str(root), "--list", *arguments]) == 1
    err = capsys.readouterr().err
    assert "Unknown rule 'comparison-boundry'. Did you mean 'comparison-operator'?; " in err
    assert "Unknown rule 'return-valu'. Did you mean 'return-value'?" in err


def test_unknown_key_cannot_inject_terminal_control_sequences(tmp_path, capsys):
    root = _configured(tmp_path, '[tool.tmt]\n"\\u001b[31mx\\ny" = 1\n')
    assert cli.main(["analyze", "--root", str(root), "--list"]) == 1
    err = capsys.readouterr().err
    assert "unknown key" in err
    assert "\x1b" not in err
    assert err.count("\n") == 1


def _edit(**changes):
    values = {
        "id": "a" * 64, "path": "src/shipping.py", "line": 2, "column": 12,
        "end_line": 2, "end_column": 25, "start": 40, "end": 53, "expression": "price >= 5000",
        "replacement": "price > 5000", "rule": "comparison-operator",
    }
    return Edit(**{**values, **changes})


def _report(outcome):
    gap = Result(_edit(), "input-gap", "observed")
    return {
        "clean": lambda: Report([Result(_edit(), "killed", "source-replay")]),
        "gap": lambda: Report([gap]),
        "suppressed_gap": lambda: Report(
            [Result(_edit(), "input-gap", "observed", suppression="known")]
        ),
        "likely_equivalent_gap": lambda: Report(
            [
                Result(
                    _edit(likely_equivalent={"reason": "same value", "ignore_hint": "# tmt:ignore"}),
                    "input-gap", "observed",
                )
            ]
        ),
        "unreached_weakened": lambda: Report(
            [Result(_edit(), "weakened-test", "previous-tests", reached_by_current=False)]
        ),
        "suppressed_unreached_weakened": lambda: Report(
            [
                Result(
                    _edit(), "weakened-test", "previous-tests",
                    suppression="known", reached_by_current=False,
                )
            ]
        ),
        "incomplete": lambda: Report([gap, Result(_edit(id="b" * 64), "timeout", "source-replay")]),
        "interrupted": lambda: Report([gap], interrupted=True),
        "error": lambda: Report([gap], exit_code_override=1),
        "empty": lambda: Report(empty_reason="nothing to do"),
    }[outcome]()


def _expected_exit(row):
    fixed = {"clean": 0, "suppressed_gap": 0, "incomplete": 3, "interrupted": 130, "error": 1}
    outcome = row["Outcome"]
    if outcome in fixed:
        return fixed[outcome]
    if outcome in {"empty", "suppressed_unreached_weakened"}:
        return 1 if row["FailOnEmpty"] == "yes" else 0
    if outcome == "likely_equivalent_gap" and row["IgnoreLikely"] == "yes":
        return 0
    gate = {"fail": True, "no_fail": False, "unset": row["ConfigGate"] != "false"}[row["CliGate"]]
    return 2 if gate else 0


@pytest.mark.parametrize("row", _pict_rows("gap-gate"))
def test_gap_gate_exit_codes(row, tmp_path, monkeypatch, capsys):
    config = "" if row["ConfigGate"] == "unset" else f"fail_on_gaps = {row['ConfigGate']}\n"
    root = _configured(tmp_path, f"[tool.tmt]\n{config}")

    def run(campaign):
        report = _report(row["Outcome"])
        report.ignore_likely_equivalent = campaign.options.ignore_likely_equivalent
        return report

    monkeypatch.setattr(cli.Campaign, "run", run)
    baseline, todos = tmp_path / "baseline.json", tmp_path / "test_todo.py"
    arguments = ["analyze", "--root", str(root), "--format", "json"]
    arguments += ["--write-baseline", str(baseline), "--emit-todos", str(todos)]
    arguments += {"unset": [], "fail": ["--fail-on-gaps"], "no_fail": ["--no-fail-on-gaps"]}[
        row["CliGate"]
    ]
    if row["IgnoreLikely"] == "yes":
        arguments.append("--ignore-likely-equivalent")
    if row["FailOnEmpty"] == "yes":
        arguments.append("--fail-on-empty")
    code = cli.main(arguments)
    captured = capsys.readouterr()
    assert code == _expected_exit(row), captured.err
    payload = json.loads(captured.out)
    assert payload["exit_code"] == code
    # The gate never hides findings.
    results = _report(row["Outcome"]).results
    assert len(payload["results"]) == len(results)
    # Neither does it withhold the files recording them.
    complete = code in {0, 2}
    assert baseline.exists() is complete
    if complete:
        recorded = json.loads(baseline.read_text(encoding="utf-8"))["findings"]
        assert len(recorded) == sum(result.status in GAPS for result in results)
    assert todos.exists() is (
        complete and any(r.status in GAPS and not r.suppression for r in results)
    )


def test_unreached_weakened_test_is_not_an_empty_run(tmp_path, capsys):
    root = tmp_path / "repo"
    root.mkdir()
    _init_repo(
        root,
        {
            "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
            "src/shipping.py": SOURCE,
            "tests/test_shipping.py": GAP_TESTS.replace("4800", "4999"),
        },
    )
    (root / "tests" / "test_shipping.py").write_text(
        "def test_noop():\n    assert True\n", encoding="utf-8"
    )
    outputs = {}
    for name, gate in (("gated", ()), ("relaxed", ("--no-fail-on-gaps",))):
        baseline, todos = tmp_path / f"{name}.json", tmp_path / f"test_{name}.py"
        code = cli.main(
            [
                "analyze", "--root", str(root), "--since", "HEAD", "--deterministic",
                "--format", "json", "--fail-on-empty",
                "--write-baseline", str(baseline), "--emit-todos", str(todos), *gate,
            ]
        )
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert payload["exit_code"] == code, captured.err
        assert "--fail-on-empty triggered" not in captured.err
        weakened = [r for r in payload["results"] if r["status"] == "weakened-test"]
        assert weakened
        outputs[name] = (code, len(weakened), baseline.read_text("utf-8"), todos.read_text("utf-8"))
    assert (outputs["gated"][0], outputs["relaxed"][0]) == (2, 0)
    assert outputs["gated"][1:] == outputs["relaxed"][1:]


def test_last_gap_flag_wins(tmp_path, monkeypatch, capsys):
    root = _configured(tmp_path, "")
    monkeypatch.setattr(cli.Campaign, "run", lambda _campaign: _report("gap"))
    base = ["analyze", "--root", str(root)]
    assert cli.main([*base, "--fail-on-gaps", "--no-fail-on-gaps"]) == 0
    assert cli.main([*base, "--no-fail-on-gaps", "--fail-on-gaps"]) == 2


@pytest.mark.parametrize("quiet", [False, True])
@pytest.mark.parametrize("output_format", ["text", "json", "jsonl", "sarif", "markdown"])
def test_empty_run_reason_stays_in_the_report_under_quiet(
    quiet, output_format, tmp_path, monkeypatch, capsys
):
    root = _configured(tmp_path, "")
    monkeypatch.setattr(cli.Campaign, "run", lambda _campaign: _report("empty"))
    arguments = ["analyze", "--root", str(root), "--fail-on-empty", "--format", output_format]
    assert cli.main([*arguments, *(["--quiet"] if quiet else [])]) == 1
    captured = capsys.readouterr()
    assert "nothing to do" in captured.out
    assert ("--fail-on-empty triggered: nothing to do" in captured.err) is not quiet


@pytest.mark.parametrize("quiet", [False, True])
@pytest.mark.parametrize(("fail_on_empty", "level"), [(False, "note"), (True, "error")])
def test_sarif_records_why_nothing_was_evaluated(
    fail_on_empty, level, quiet, tmp_path, monkeypatch, capsys
):
    root = _configured(tmp_path, "")
    monkeypatch.setattr(
        cli.Campaign, "run", lambda _campaign: Report(empty_reason="no {sites}\x1b[31m here")
    )
    arguments = ["analyze", "--root", str(root), "--format", "sarif"]
    arguments += ["--fail-on-empty"] * fail_on_empty + ["--quiet"] * quiet
    assert cli.main(arguments) == int(fail_on_empty)
    run = json.loads(capsys.readouterr().out)["runs"][0]
    assert run["results"] == []
    assert run["invocations"] == [
        {
            "executionSuccessful": not fail_on_empty,
            "toolExecutionNotifications": [
                {
                    "level": level,
                    "descriptor": {"id": "empty-run"},
                    "message": {"text": "no {{sites}} here"},
                }
            ],
        }
    ]


def test_sarif_reports_a_run_that_reached_no_mutation_as_empty(tmp_path, monkeypatch, capsys):
    # The campaign gives no reason here; --fail-on-empty works it out from the results.
    root = _configured(tmp_path, "")
    monkeypatch.setattr(
        cli.Campaign, "run",
        lambda _campaign: Report([Result(_edit(), "unreached", "observed", suppression="known")]),
    )
    arguments = ["analyze", "--root", str(root), "--format", "sarif", "--quiet"]
    assert cli.main([*arguments, "--fail-on-empty"]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    (invocation,) = json.loads(captured.out)["runs"][0]["invocations"]
    assert invocation["executionSuccessful"] is False
    (notification,) = invocation["toolExecutionNotifications"]
    assert notification["message"]["text"] == "no mutations were reached by the selected tests"
    assert cli.main(arguments) == 0
    (invocation,) = json.loads(capsys.readouterr().out)["runs"][0]["invocations"]
    assert invocation == {"executionSuccessful": True}


def test_no_fail_on_gaps_end_to_end(tmp_path):
    root = project(tmp_path, SOURCE, GAP_TESTS)
    baseline = tmp_path / "baseline.json"
    checkpoint = tmp_path / "checkpoint.jsonl"
    common = ("--deterministic", "--format", "json", "--checkpoint", str(checkpoint))
    gated = run_cli(root, *common)
    assert gated.returncode == 2, gated.stderr
    # The gate is not part of the checkpoint identity, and the baseline is still written.
    relaxed = run_cli(root, *common, "--no-fail-on-gaps", "--write-baseline", str(baseline))
    assert relaxed.returncode == 0, relaxed.stderr
    payload = json.loads(relaxed.stdout)
    assert payload["counts"]["resumed"] == 3
    assert payload["counts"]["survived"] == json.loads(gated.stdout)["counts"]["survived"] > 0
    assert json.loads(baseline.read_text(encoding="utf-8"))["findings"]


def test_no_fail_on_gaps_keeps_baseline_failure_exit_code(tmp_path):
    root = project(tmp_path, SOURCE, "def test_broken():\n    assert False\n")
    result = run_cli(root, "--no-fail-on-gaps")
    assert result.returncode == 1, result.stderr


SAMPLE_VALUES = {
    "mutators": "full", "jobs": 7, "sample_prior_killed": 3, "timeout": 11, "baseline_timeout": 12,
    "kill_grace": 13, "after_abnormal_exit": ["a", "b"], "after_failed_trial": ["c"],
    "runner": "forkserver", "format": "sarif", "baseline": "b.json", "baseline_log": "b.log",
    "since": "HEAD~1", "shard": "1/3", "exclude_rule": ["return-value"], "rule": ["comparison-operator"],
    "skip_killed_from": ["prior.json"], "lines": ["src/shipping.py:2"],
}
CONVERTED_VALUES = {
    "after_abnormal_exit": ("a", "b"), "after_failed_trial": ("c",), "baseline": Path("b.json"), "baseline_log": Path("b.log"),
    "skip_killed_from": [Path("prior.json")],
}


# Spelled out so that a key dropped from the implementation fails here.
BOOL_KEYS = (
    "audit", "checkpoint_reset_on_mismatch", "deterministic", "fail_on_empty", "fail_on_gaps",
    "ignore_likely_equivalent", "markdown_summary", "no_weakened_tests", "quiet",
    "show_unreached", "timeout_as_killed", "trace_subprocesses", "undo_changes",
    "verify_survivors", "verify_witnesses",
)
LIST_KEYS = ("copy_exclude", "copy_include", "exclude", "paths", "pytest_args", "test")


def test_config_keys_are_the_documented_set():
    assert set(cli._CONFIG_FLAGS) == {*BOOL_KEYS, *LIST_KEYS, *SAMPLE_VALUES}


@pytest.mark.parametrize("key", sorted((*BOOL_KEYS, *LIST_KEYS, *SAMPLE_VALUES)))
def test_every_config_key_applies_and_yields_to_its_cli_flags(key, monkeypatch):
    monkeypatch.setattr(cli, "forkserver_supported", lambda: True)
    parser = cli.analysis_parser()
    default = getattr(parser.parse_args([]), key)
    if key in BOOL_KEYS:
        value = not default
    else:
        value = SAMPLE_VALUES.get(key, ["x"])

    options = parser.parse_args([])
    cli.apply_project_config(options, {key: value}, [])
    assert getattr(options, key) == CONVERTED_VALUES.get(key, value) != default

    for flag in cli._CONFIG_FLAGS[key]:
        assert parser._option_string_actions[flag].dest == key
        options = parser.parse_args([])
        cli.apply_project_config(options, {key: value}, [flag])
        assert getattr(options, key) == default


def test_every_flag_of_a_configurable_option_overrides_the_config():
    for flag, action in cli.analysis_parser()._option_string_actions.items():
        if action.dest in cli._CONFIG_FLAGS:
            assert flag in cli._CONFIG_FLAGS[action.dest]


@pytest.mark.parametrize(
    ("key", "choice"),
    [(key, choice) for key, choices in {
        "mutators": ("targeted", "full", "source-only", "conventional"),
        "runner": ("spawn", "forkserver"),
        "format": ("text", "json", "jsonl", "sarif", "markdown"),
    }.items() for choice in choices],
)
def test_every_documented_choice_is_accepted(key, choice, monkeypatch):
    monkeypatch.setattr(cli, "forkserver_supported", lambda: True)
    options = cli.analysis_parser().parse_args([])
    cli.apply_project_config(options, {key: choice}, [])
    assert getattr(options, key) == choice


def test_command_line_paths_and_pytest_args_override_the_config():
    config = {"paths": ["configured"], "pytest_args": ["-x"]}
    options = cli.analysis_parser().parse_args(["given"])
    cli.apply_project_config(options, config, ["given"])
    assert (options.paths, options.pytest_args) == (["given"], ["-x"])
    options = cli.analysis_parser().parse_args([])
    cli.apply_project_config(options, config, [], cli_pytest_args_supplied=True)
    assert (options.paths, options.pytest_args) == (["configured"], [])


@pytest.mark.parametrize(
    ("cli_args", "supported", "runner", "jobs", "warns"),
    [
        ([], True, "forkserver", 3, False),
        ([], False, "spawn", 2, True),
        (["--runner", "forkserver"], False, "forkserver", 3, False),
        (["--runner", "spawn"], False, "spawn", 2, False),
    ],
)
def test_only_the_effective_runner_table_applies(
    cli_args, supported, runner, jobs, warns, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "forkserver_supported", lambda: supported)
    config = {"runner": "forkserver", "jobs": 1, "spawn": {"jobs": 2}, "forkserver": {"jobs": 3}}
    options = cli.analysis_parser().parse_args(cli_args)
    cli.apply_project_config(options, config, cli_args)
    assert (options.runner, options.jobs) == (runner, jobs)
    assert ("falling back" in capsys.readouterr().err) is warns


def test_forkserver_fallback_notice_is_only_for_a_configured_forkserver(monkeypatch, capsys):
    monkeypatch.setattr(cli, "forkserver_supported", lambda: False)
    for config in ({"runner": "spawn"}, {"runner": "forkserver", "quiet": True}):
        options = cli.analysis_parser().parse_args([])
        cli.apply_project_config(options, config, [])
        assert options.runner == "spawn"
        assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("shared_quiet", "spawn_quiet", "warns"),
    [(None, True, False), (False, True, False), (True, False, True), (None, None, True)],
)
def test_fallback_notice_follows_the_effective_runner_table(
    shared_quiet, spawn_quiet, warns, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "forkserver_supported", lambda: False)
    # The forkserver table is not in effect after the fallback, so its quiet must not count.
    config = {"runner": "forkserver", "forkserver": {"quiet": not spawn_quiet}, "spawn": {}}
    if shared_quiet is not None:
        config["quiet"] = shared_quiet
    if spawn_quiet is not None:
        config["spawn"]["quiet"] = spawn_quiet
    options = cli.analysis_parser().parse_args([])
    cli.apply_project_config(options, config, [])
    assert options.runner == "spawn"
    assert ("falling back" in capsys.readouterr().err) is warns


def test_report_fails_on_gaps_by_default():
    assert _report("gap").exit_code == 2


def test_fail_on_gaps_does_not_shift_positional_report_arguments():
    assert [field.name for field in fields(Report)][-1] == "fail_on_gaps"


@pytest.mark.parametrize(
    ("extra", "expected_flag"),
    [
        (["--root", ""], "--root"),
        (["--root", "   "], "--root"),
        (["--skip-killed-from", ""], "--skip-killed-from"),
        (["--skip-killed-from", "   "], "--skip-killed-from"),
        (["--audit", "--skip-killed-from", ""], "--skip-killed-from"),
        (["--audit", "--skip-killed-from", "   "], "--skip-killed-from"),
    ],
)
def test_blank_root_and_skip_killed_from_fail_before_path_coercion(
    tmp_path, capsys, extra, expected_flag
):
    root = project(tmp_path, SOURCE, GAP_TESTS)
    args = ["analyze", "--list", "--quiet"]
    if "--root" not in extra:
        args += ["--root", str(root)]
    args += extra
    assert cli.main(args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_flag in captured.err
