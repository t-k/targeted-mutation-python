import pytest

from targeted_mutation_python.campaign import Campaign, Options
from targeted_mutation_python.scope import select


def project(tmp_path, source, tests):
    root = tmp_path / "project"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "shipping.py").write_text(source)
    (root / "test_demo.py").write_text(tests)
    return root


def test_input_and_assertion_gap_with_snapshot(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 5000\n",
        "from pathlib import Path\nfrom shipping import qualifies\n"
        "def test_low():\n"
        "    marker = Path('written.txt')\n"
        "    assert not marker.exists()\n"
        "    marker.touch()\n"
        "    assert not qualifies(4800)\n"
        "def test_high():\n"
        "    qualifies(5000)\n",
    )
    report = Campaign(root, select(root, [], []), Options(jobs=2, deterministic=True)).run()
    results = {r.status: r for r in report.results}
    assert "assertion-gap" in results
    assert results["assertion-gap"].test == "test_demo.py::test_high"
    assert results["input-gap"].edit.missing == 4999
    assert results["input-gap"].evidence == "observed"
    assert not (root / "written.txt").exists()
    assert ">= 5000" in (root / "src" / "shipping.py").read_text()


def test_overloaded_comparison_keeps_caller_and_does_not_prune(tmp_path):
    root = project(
        tmp_path,
        "import sys\n"
        "class Value:\n"
        "    def __lt__(self, other):\n"
        "        return sys._getframe(1).f_code.co_name == 'qualifies'\n"
        "    def __ge__(self, other):\n"
        "        return False\n"
        "    def __le__(self, other):\n"
        "        return False\n"
        "def qualifies(cost):\n"
        "    return cost < 5000\n",
        "from shipping import Value, qualifies\n"
        "def test_custom():\n"
        "    assert qualifies(Value())\n",
    )
    options = Options(jobs=2, deterministic=True)
    report = Campaign(root, select(root, ["src"], ["src/shipping.py:10"]), options).run()
    assert len(report.results) == 2
    assert {r.status for r in report.results} == {"killed"}
    assert {r.evidence for r in report.results} == {"replayed"}


def test_baseline_records_zero_tests_as_error(tmp_path):
    root = project(tmp_path, "x = 4 < 5\n", "")
    with pytest.raises(RuntimeError, match="baseline"):
        Campaign(root, select(root, [], []), Options()).run()


def test_source_only_mutates_arithmetic(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost * 2\n",
        "from shipping import qualifies\n"
        "def test_price():\n    assert qualifies(3) == 6\n",
    )
    report = Campaign(root, select(root, [], []), Options(profile="source-only", jobs=2)).run()
    assert any(r.edit.rule == "arithmetic-operator" and r.status == "killed" for r in report.results)
