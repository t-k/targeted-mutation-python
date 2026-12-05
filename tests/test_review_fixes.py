import ast
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

from test_cli import run_cli
from test_integration import project

from targeted_mutation_python.campaign import Campaign, Options, Report, Result
from targeted_mutation_python.checkpoint import identity
from targeted_mutation_python.discovery import discover, load_source, proposals
from targeted_mutation_python.model import Edit, Observation
from targeted_mutation_python.report import render
from targeted_mutation_python.revert import reversions
from targeted_mutation_python.runner import Runner, Trial
from targeted_mutation_python.scope import previous_files, select
from targeted_mutation_python.witness import literal, verify
from targeted_mutation_python.worker import Taps


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout


def _init_git(root: Path) -> None:
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(
        root,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "-qm",
        "baseline",
    )


def _subproject(base: Path, name: str, source: str, tests: str) -> Path:
    sub = base / name
    sub.mkdir()
    return project(sub, source, tests)


def test_module_constant_shared_fixture_and_thread_activation(tmp_path):
    # 1) Module-level constant mutated under --full -> killed (not error)
    r1 = _subproject(
        tmp_path,
        "modconst",
        "LIMIT = 5000\ndef ok(x):\n    return x >= LIMIT\n",
        "from shipping import ok\ndef test_ok():\n    assert ok(5000)\n    assert not ok(4999)\n",
    )
    rep1 = Campaign(r1, select(r1, [], ["src/shipping.py:1"]), Options(profile="full")).run()
    assert rep1.exit_code == 0
    assert {r.status for r in rep1.results} == {"killed"}

    # 2) Module-scoped fixture activated in test_first, asserted in test_second -> killed
    r2 = _subproject(
        tmp_path,
        "modfix",
        "def check(x):\n    return x >= 5000\n",
        "import pytest\nfrom shipping import check\n"
        "@pytest.fixture(scope='module')\n"
        "def cached():\n    return check(5000)\n"
        "def test_first(cached):\n    assert isinstance(cached, bool)\n"
        "def test_second(cached):\n    assert cached is True\n",
    )
    rep2 = Campaign(r2, select(r2, [], []), Options(deterministic=True)).run()
    by_repl = {r.edit.replacement: r.status for r in rep2.results}
    assert by_repl["(x > 5000)"] == "killed"
    assert by_repl["(x < 5000)"] == "killed"

    # 3) Worker thread activation -> attributed to active test -> killed
    r3 = _subproject(
        tmp_path,
        "threads",
        "def check(x):\n    return x >= 0\n",
        "from concurrent.futures import ThreadPoolExecutor\nfrom shipping import check\n"
        "def test_threaded():\n"
        "    with ThreadPoolExecutor(max_workers=1) as pool:\n"
        "        assert pool.submit(check, 0).result() is True\n",
    )
    rep3 = Campaign(r3, select(r3, [], []), Options()).run()
    by_repl3 = {r.edit.replacement: r.status for r in rep3.results}
    assert by_repl3["(x > 0)"] == "killed"
    assert by_repl3["(x < 0)"] == "killed"


def test_relative_runpy_is_detected_and_kills_mutant(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 0\n",
        "import runpy\nimport shipping\n"
        "def test_loaded(): assert shipping.qualifies(2)\n"
        "def test_rel_runpy(): assert runpy.run_path('src/shipping.py')['qualifies'](0)\n",
    )
    report = Campaign(root, select(root, [], []), Options(deterministic=True)).run()
    boundary = next(r for r in report.results if "cost > 0" in r.edit.replacement)
    assert boundary.status == "killed"
    assert boundary.evidence == "source-replay"


def test_since_test_only_weakening_and_incompatible_old_tests(tmp_path):
    # 1) Test-only weakening with zero production edits -> detects weakened-test (exit 2)
    r1 = _subproject(
        tmp_path,
        "testonly",
        "def qualifies(cost):\n    return cost >= 5000\n",
        "from shipping import qualifies\n"
        "def test_price():\n    assert not qualifies(4999)\n    assert qualifies(5000)\n",
    )
    _init_git(r1)
    (r1 / "test_demo.py").write_text(
        "from shipping import qualifies\n"
        "def test_price():\n    assert not qualifies(4999)\n    qualifies(5000)\n"
    )
    res1 = run_cli(r1, "--since", "HEAD", "--format", "json")
    assert res1.returncode == 2, res1.stderr
    statuses1 = {r["status"] for r in json.loads(res1.stdout)["results"]}
    assert "weakened-test" in statuses1

    # 2) Signature change breaks old tests -> preserves valid new-code input-gap (exit 2, not 3)
    r2 = _subproject(
        tmp_path,
        "sigchange",
        "def qualifies(cost):\n    return cost >= 5000\n",
        "from shipping import qualifies\ndef test_price():\n    assert qualifies(5000)\n",
    )
    _init_git(r2)
    (r2 / "src" / "shipping.py").write_text(
        "def qualifies(cost, bonus):\n    return (cost + bonus) >= 5000\n"
    )
    (r2 / "test_demo.py").write_text(
        "from shipping import qualifies\n"
        "def test_price():\n    assert qualifies(5000, 0)\n    assert not qualifies(4800, 0)\n"
    )
    res2 = run_cli(r2, "--since", "HEAD", "--deterministic", "--format", "json")
    assert res2.returncode == 2, res2.stderr
    statuses2 = {r["status"] for r in json.loads(res2.stdout)["results"]}
    assert "input-gap" in statuses2
    assert "error" not in statuses2


def test_pure_addition_git_revert_and_u2028_lines(tmp_path):
    # Pure addition at EOF -> untested-change when not tested, killed when tested
    r1 = _subproject(
        tmp_path,
        "addline",
        "def f():\n    return 1\n",
        "import shipping\ndef test_f():\n    assert shipping.f() == 1\n",
    )
    _init_git(r1)
    (r1 / "src" / "shipping.py").write_text("def f():\n    return 1\nMODE = True\n")
    rep_untested = Campaign(
        r1, select(r1, [], [], since="HEAD"), Options(since="HEAD", undo_changes=True)
    ).run()
    assert any(r.status == "untested-change" for r in rep_untested.results)

    (r1 / "test_demo.py").write_text(
        "import shipping\ndef test_f():\n    assert shipping.f() == 1\n    assert getattr(shipping, 'MODE', False)\n"
    )
    rep_killed = Campaign(
        r1,
        select(r1, [], [], since="HEAD"),
        Options(since="HEAD", undo_changes=True, check_weakened=False),
    ).run()
    assert any(
        r.edit.rule == "git-revert" and r.status == "killed" for r in rep_killed.results
    )

    # U+2028 inside a comment must not shift line numbers in reversions()
    r2 = tmp_path / "u2028"
    r2.mkdir()
    (r2 / "m.py").write_text("# note\u2028still comment\nx = 1\n", encoding="utf-8")
    _init_git(r2)
    (r2 / "m.py").write_text("# note\u2028still comment\nx = 2\n", encoding="utf-8")
    sel = select(r2, [], ["m.py:2"], since="HEAD")
    revs = reversions(r2, sel, previous_files(r2, "HEAD"))
    assert len(revs) == 1
    assert revs[0].line == 2


def test_while_condition_does_not_emit_infinite_true_mutant(tmp_path):
    root = project(
        tmp_path,
        "def count(n):\n    i = 0\n    while i < n:\n        i += 1\n    return i\n",
        "from shipping import count\ndef test_c():\n    assert count(3) == 3\n",
    )
    report = Campaign(
        root, select(root, [], ["src/shipping.py:3"]), Options(profile="full")
    ).run()
    assert report.exit_code == 0
    assert not any(
        r.edit.rule == "condition-constant" and r.edit.replacement == "(True)"
        for r in report.results
    )


def test_witness_rejects_skipped_original_and_reports_witness_error():
    edit = Edit(
        "abcd",
        "src/shipping.py",
        2,
        12,
        2,
        25,
        20,
        33,
        "cost >= 5000",
        "(cost >= 4999)",
        "comparison-threshold",
        site_id="s",
        old_op=">=",
        new_op=">=",
        shift=-1,
    )
    res = Result(edit, "input-gap", "observed")
    witness = {
        "status": "candidate",
        "import": "from shipping import qualifies",
        "assertion": "assert qualifies(4999) is False",
        "original": False,
        "mutant": True,
    }

    # Original setup skipped -> must NOT become verified
    class SkipRunner:
        def execute(self, route="baseline", **kwargs):
            if route == "baseline":
                return Trial(
                    code=0,
                    collected=("tmt_witness_abcd.py::test_tmt_witness",),
                    started=("tmt_witness_abcd.py::test_tmt_witness",),
                    outcomes=(
                        ("tmt_witness_abcd.py::test_tmt_witness", "setup", "skipped"),
                    ),
                )
            return Trial(
                code=1,
                collected=("tmt_witness_abcd.py::test_tmt_witness",),
                started=("tmt_witness_abcd.py::test_tmt_witness",),
                outcomes=(
                    ("tmt_witness_abcd.py::test_tmt_witness", "setup", "passed"),
                    ("tmt_witness_abcd.py::test_tmt_witness", "call", "failed"),
                ),
                failure_after_activation=True,
                detail="AssertionError: TMT_WITNESS_abcd",
            )

    assert verify(SkipRunner(), res, witness)["status"] == "unverified"

    # Timeout during witness verification -> status == "error" (triggers witness-error)
    class TimeoutRunner:
        def execute(self, route="baseline", **kwargs):
            return Trial(timed_out=True, detail="timed out")

    assert verify(TimeoutRunner(), res, witness)["status"] == "error"


def test_absolute_test_selector_remapped_to_snapshot_and_scope_resolves_symlink(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 5000\n",
        "from pathlib import Path\nfrom shipping import qualifies\n"
        "def test_abs():\n"
        "    Path(__file__).with_name('side_effect.txt').write_text('x')\n"
        "    assert qualifies(5000)\n",
    )
    link = tmp_path / "symlink_project"
    link.symlink_to(root)
    sel = select(link, [], ["src/shipping.py:2"])
    assert sel.paths == ("src/shipping.py",)

    abs_selector = f"{root / 'test_demo.py'}::test_abs"
    report = Campaign(
        root, select(root, [], []), Options(test_args=(abs_selector,))
    ).run()
    assert report.exit_code in (0, 2)
    assert not (root / "side_effect.txt").exists()


def test_checkpoint_ignores_volatile_env_and_invalidates_on_editable_change(
    tmp_path, monkeypatch
):
    root = project(tmp_path, "x = 1 < 2\n", "def test_ok(): assert True\n")
    monkeypatch.setenv("SHLVL", "1")
    monkeypatch.setenv("TERM_SESSION_ID", "sess-1")
    first = identity(root, {"a": 1}, [])
    monkeypatch.setenv("SHLVL", "2")
    monkeypatch.setenv("TERM_SESSION_ID", "sess-2")
    second = identity(root, {"a": 1}, [])
    assert first == second
    # CI reruns already set GITHUB_RUN_ATTEMPT, so pick a value that differs.
    monkeypatch.setenv(
        "GITHUB_RUN_ATTEMPT", os.environ.get("GITHUB_RUN_ATTEMPT", "") + "-changed"
    )
    third = identity(root, {"a": 1}, [])
    assert second != third

    # External editable package change must alter identity
    ext = tmp_path / "ext_pkg"
    ext.mkdir()
    (ext / "helper.py").write_text("def ok(v): return True\n")

    class FakeDist:
        name = "ext-pkg"
        version = "0.1.0"

        def read_text(self, name):
            if name == "direct_url.json":
                return json.dumps(
                    {"url": ext.as_uri(), "dir_info": {"editable": True}}
                )
            return None

    monkeypatch.setattr(
        "importlib.metadata.distributions", lambda: [FakeDist()]
    )
    before = identity(root, {"a": 1}, [])
    (ext / "helper.py").write_text("def ok(v): return bool(v)\n")
    after = identity(root, {"a": 1}, [])
    assert before != after


def test_large_hex_int_literal_and_lhs_constant_comparison(tmp_path):
    # >4300 decimal digits hex int literal must not crash discover/proposals/literal
    big = tmp_path / "big.py"
    big.write_text("def f(x):\n    return x < 0x1" + "0" * 4000 + "\n")
    sites = discover(load_source(big, tmp_path), "full")
    assert sites
    for site in sites:
        for edit in proposals(site):
            ast.parse(edit.apply(site.source.text))
    big_val = int("1" + "0" * 4000, 16)
    assert literal(big_val).startswith("0x")
    assert ast.literal_eval(literal(big_val)) == big_val

    # LHS constant comparison: 5000 <= price
    lhs_root = _subproject(
        tmp_path,
        "lhs",
        "def qualifies(price):\n    return 5000 <= price\n",
        "from shipping import qualifies\n"
        "def test_q():\n    assert not qualifies(4800)\n    assert qualifies(5000)\n",
    )
    report = Campaign(
        lhs_root,
        select(lhs_root, [], []),
        Options(deterministic=True, verify_witnesses=True),
    ).run()
    gap = next(r for r in report.results if r.edit.rule == "comparison-threshold")
    assert gap.status == "input-gap"
    assert gap.edit.replacement == "(4999 <= price)"
    assert gap.edit.missing == 4999
    assert gap.witness and gap.witness["status"] == "verified"
    assert "qualifies(4999)" in gap.witness["assertion"]


def test_pending_saturation_does_not_poison_constant_rhs_and_unreached_probe_skips_replays(
    tmp_path,
):
    taps = Taps()
    for i in range(300):
        taps.pending[(i, "dyn_site")] = i
        taps.pending_by_site["dyn_site"] = i + 1
        taps.observations.setdefault("dyn_site", Observation())
    taps.constant_rhs("const_site", 10, 20)
    assert taps.observations["const_site"].unknown is False
    assert taps.observations["const_site"].hits == 1

    root = project(
        tmp_path,
        "def unused(x):\n    return x >= 10\ndef used():\n    return 1\n",
        "from shipping import used\ndef test_used():\n    assert used() == 1\n",
    )
    report = Campaign(root, select(root, [], []), Options(deterministic=True)).run()
    assert report.results and {r.status for r in report.results} == {"unreached"}
    assert report.probe_replays == 0
    assert report.source_runs == 0


def test_suppressed_incomplete_shown_in_text_and_sarif_and_forkserver_fallback(tmp_path):
    edit = Edit(
        "id1",
        "src/shipping.py",
        2,
        5,
        2,
        15,
        0,
        10,
        "x >= 5000",
        "(x > 5000)",
        "comparison-operator",
        ignore="known",
    )
    rep = Report(
        results=[
            Result(edit, "timeout", "source-replay", detail="pytest timed out", suppression="known")
        ],
        sites=1,
        tests=1,
    )
    assert rep.exit_code == 3
    text_out = render(rep, "text", tmp_path)
    assert "TIMEOUT" in text_out
    sarif_out = json.loads(render(rep, "sarif", tmp_path))
    assert len(sarif_out["runs"][0]["results"]) == 1

    # Forkserver prepare failure before GO must fall back to _run_spawned,
    # and normal forkserver runs must return the lane to the pool for reuse.
    from targeted_mutation_python.forkserver import ForkServers

    created = []

    class FakeBroker:
        def __init__(self):
            self.active = False
            self.closed = False
            self.calls = 0
            created.append(self)

        def prepare(self, *args):
            self.active = True
            return 12345

        def go(self):
            self.calls += 1

        def wait(self, timeout):
            self.active = False
            return 0

        def close(self):
            self.closed = True

    engine = Runner(SimpleNamespace(root=tmp_path, storage=tmp_path), 5.0, ())
    engine.forkservers = ForkServers(FakeBroker)
    assert engine._run_forked(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path) == (0, False)
    assert engine._run_forked(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path) == (0, False)
    assert len(created) == 1 and not created[0].closed and created[0].calls == 2

    called = []

    class FailingLane:
        def __enter__(self):
            raise OSError("broker startup failed")

        def __exit__(self, *args):
            return False

    engine.forkservers = SimpleNamespace(lane=lambda: FailingLane())
    engine._run_spawned = lambda *args: (called.append("spawned") or 0, False)
    status, timed_out = engine._run_forked(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path)
    assert (status, timed_out) == (0, False)
    assert called == ["spawned"]
