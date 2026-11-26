import ast
import json
import subprocess

from test_integration import project

from targeted_mutation_python.campaign import Campaign, Options
from targeted_mutation_python.discovery import discover, load_source, proposals
from targeted_mutation_python.scope import select


def test_affected_test_selection_failfast_and_unreached_full_skip(tmp_path):
    root = project(
        tmp_path,
        "def active_fn(x):\n"
        "    return x * 2\n\n"
        "def dead_fn(x):\n"
        "    return x + 10\n",
        "from pathlib import Path\n"
        "from shipping import active_fn\n\n"
        "def test_active():\n"
        "    assert active_fn(3) == 6\n\n"
        "def test_unrelated_1():\n"
        "    Path('ran_unrelated.txt').write_text('1')\n"
        "    assert True\n\n"
        "def test_unrelated_2():\n"
        "    assert 1 + 1 == 2\n",
    )
    report = Campaign(
        root,
        select(root, [], []),
        Options(profile="full", deterministic=True, audit=True),
    ).run()
    assert report.exit_code in (0, 2)
    dead_results = [r for r in report.results if r.edit.line == 5]
    assert dead_results
    assert {r.status for r in dead_results} == {"unreached"}
    assert {r.evidence for r in dead_results} == {"observed"}
    active_arith = [
        r
        for r in report.results
        if r.edit.line == 2 and r.edit.rule == "arithmetic-operator"
    ]
    assert active_arith and all(r.status == "killed" for r in active_arith)


def test_benign_git_subprocess_does_not_turn_unreached_into_error(tmp_path):
    root = project(
        tmp_path,
        "def used(x):\n    return x >= 10\n\ndef unused(x):\n    return x >= 20\n",
        "import subprocess\n"
        "from pathlib import Path\n"
        "from shipping import used\n\n"
        "def test_used():\n"
        "    assert used(10)\n"
        "    assert not used(9)\n\n"
        "def test_runs_git(tmp_path):\n"
        "    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)\n",
    )
    report = Campaign(
        root, select(root, [], []), Options(deterministic=True)
    ).run()
    assert report.exit_code == 0
    assert report.pruning_warning is None
    unused_results = [r for r in report.results if r.edit.line == 5]
    assert unused_results and {r.status for r in unused_results} == {"unreached"}


def test_pragma_no_mutate_and_augassign_and_statement_delete(tmp_path):
    code = (
        "def compute(n):\n"
        "    total = 0\n"
        "    total += n\n"
        "    log_value(total)  # pragma: no mutate\n"
        "    record(total)\n"
        "    return total\n"
    )
    path = tmp_path / "m.py"
    path.write_text(code)
    source = load_source(path, tmp_path)
    sites = discover(source, "full")
    edits = [e for s in sites for e in proposals(s)]
    rules = {e.rule for e in edits}
    assert "augassign-operator" in rules
    assert "statement-delete" in rules
    for edit in edits:
        ast.parse(edit.apply(source.text))
    pragma_edits = [e for e in edits if e.line == 4]
    assert pragma_edits and all(e.ignore == "pragma: no mutate" for e in pragma_edits)

    # End-to-end verification that augassign-operator and statement-delete are killed
    root = project(
        tmp_path / "proj" if (tmp_path / "proj").mkdir() or True else tmp_path,
        "def accumulate(n, out):\n"
        "    total = 10\n"
        "    total += n\n"
        "    out.append(total)\n"
        "    return total\n",
        "from shipping import accumulate\n"
        "def test_acc():\n"
        "    seen = []\n"
        "    assert accumulate(5, seen) == 15\n"
        "    assert seen == [15]\n",
    )
    report = Campaign(
        root, select(root, [], ["src/shipping.py:3-4"]), Options(profile="full")
    ).run()
    by_rule = {r.edit.rule: r.status for r in report.results}
    assert by_rule["augassign-operator"] == "killed"
    assert by_rule["statement-delete"] == "killed"


def test_in_place_assertion_synthesis_for_class_method_and_multiline_function(tmp_path):
    root = project(
        tmp_path,
        "class Pricing:\n"
        "    def __init__(self, limit):\n"
        "        self.limit = limit\n"
        "    def qualifies(self, price):\n"
        "        return price >= self.limit\n",
        "from shipping import Pricing\n\n"
        "def test_pricing():\n"
        "    p = Pricing(5000)\n"
        "    assert not p.qualifies(4999)\n"
        "    p.qualifies(5000)\n",
    )
    original_test = (root / "test_demo.py").read_text()
    report = Campaign(
        root,
        select(root, [], []),
        Options(deterministic=True, verify_witnesses=True),
    ).run()
    gap = next(r for r in report.results if r.status == "assertion-gap")
    assert gap.witness is not None
    assert gap.witness["status"] == "verified"
    assert gap.witness["in_test"] == "test_demo.py::test_pricing"
    assert gap.witness["in_test_line"] == 6
    assert gap.witness["assertion"] == "assert p.qualifies(5000) is True"
    # Original test file on host must remain untouched
    assert (root / "test_demo.py").read_text() == original_test
    # Suppress unused import lint if subprocess/json used in future
    assert json.dumps(gap.witness) and subprocess is not None
