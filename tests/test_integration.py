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
    report = Campaign(
        root, select(root, [], []), Options(jobs=2, deterministic=True)
    ).run()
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
    report = Campaign(
        root, select(root, ["src"], ["src/shipping.py:10"]), options
    ).run()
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
    report = Campaign(
        root, select(root, [], []), Options(profile="source-only", jobs=2)
    ).run()
    assert any(
        r.edit.rule == "arithmetic-operator" and r.status == "killed"
        for r in report.results
    )


def test_failure_in_unactivated_test_is_not_killed(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 5000\n",
        "from shipping import qualifies\n"
        "from pathlib import Path\n"
        "def test_calls():\n"
        "    qualifies(5000)\n"
        "def test_unrelated():\n"
        "    assert '_tmt_observe_' not in str(qualifies.__globals__.keys()) or "
        "'hit' not in qualifies.__code__.co_names\n",
    )
    report = Campaign(
        root, select(root, [], []), Options(deterministic=True, verify_survivors=True)
    ).run()
    assert {r.status for r in report.results} == {"error"}


def test_subprocess_disables_observation_pruning(tmp_path):
    child = "import sys; sys.path.insert(0, 'src'); from shipping import qualifies; assert not qualifies(4999)"
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 5000\n",
        "import subprocess, sys\nfrom shipping import qualifies\n"
        "def test_local():\n"
        "    qualifies(5000)\n"
        f"    done = subprocess.run([sys.executable, '-c', {child!r}], capture_output=True)\n"
        "    assert done.returncode == 0\n",
    )
    report = Campaign(root, select(root, [], []), Options(deterministic=True)).run()
    mutation = next(r for r in report.results if r.edit.missing == 4999)
    assert mutation.status in {"killed", "error"}
    assert mutation.evidence == "source-replay"
    assert report.avoided == 0


def test_source_only_does_not_attribute_short_circuit_rhs(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(enabled, cost):\n    return enabled and cost >= 5000\n",
        "from shipping import qualifies\n"
        "def test_disabled(): assert not qualifies(False, 5000)\n",
    )
    report = Campaign(root, select(root, [], []), Options(profile="source-only")).run()
    comparisons = [r for r in report.results if r.edit.rule == "comparison-operator"]
    assert comparisons and {r.status for r in comparisons} == {"unreached"}


def test_full_preserves_short_circuit_truth_context(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(a, b):\n    if a or b:\n        return True\n    return False\n",
        "from shipping import qualifies\n"
        "class State:\n"
        "    hits = 0\n"
        "    def __bool__(self):\n"
        "        self.hits += 1\n"
        "        return self.hits > 1\n"
        "def test_once():\n"
        "    state = State()\n"
        "    assert qualifies(state, False) is False\n"
        "    assert state.hits == 1\n",
    )

    def campaign():
        selection = select(root, [], ["src/shipping.py:2"])
        return Campaign(root, selection, Options(profile="full")).run()

    result = next(r for r in campaign().results if r.edit.rule == "boolean-operator")
    assert result.status == "source-survivor"


def test_fixture_activates_mutation_before_call(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 5000\n",
        "import pytest\nfrom shipping import qualifies\n"
        "@pytest.fixture\n"
        "def answer(): return qualifies(5000)\n"
        "def test_price(answer): assert answer\n",
    )
    report = Campaign(root, select(root, [], []), Options(deterministic=True)).run()
    assert (
        next(r for r in report.results if "cost > 5000" in r.edit.replacement).status
        == "killed"
    )


def test_folded_constant_condition_keeps_activation(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(value):\n    if value:\n        return 1\n    return 2\n",
        "from shipping import qualifies\ndef test_true(): assert qualifies(True) == 1\n",
    )
    selection = select(root, [], ["src/shipping.py:2"])
    report = Campaign(root, selection, Options(profile="full")).run()
    conditions = {
        r.edit.replacement: r.status
        for r in report.results
        if r.edit.rule == "condition-constant"
    }
    assert conditions == {"(True)": "source-survivor", "(False)": "killed"}


@pytest.mark.parametrize("deterministic", [False, True])
def test_run_path_uses_the_mutant_in_all_loaders(tmp_path, deterministic):
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 0\n",
        "import runpy\nimport shipping\n"
        "def test_loaded(): assert shipping.qualifies(2)\n"
        "def test_run_path(): assert runpy.run_path(shipping.__file__)['qualifies'](0)\n",
    )
    report = Campaign(
        root, select(root, [], []), Options(deterministic=deterministic)
    ).run()
    boundary = next(r for r in report.results if "cost > 0" in r.edit.replacement)
    assert boundary.status == "killed"
    assert boundary.evidence == "source-replay"
