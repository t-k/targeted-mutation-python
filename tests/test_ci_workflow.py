"""Tests for CI workflow structure invariants and xdist LPT scheduling."""

from __future__ import annotations

import ast
import csv
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"
PICT_TSV = REPO_ROOT / "verification" / "pict" / "ci-speedup.tsv"


@dataclass
class _FakeItem:
    nodeid: str


def _load_pict_rows() -> list[dict[str, str]]:
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _supported_python_minors() -> list[str]:
    data = tomllib.loads(PYPROJECT_TOML.read_text(encoding="utf-8"))
    classifiers = data["project"]["classifiers"]
    versions: list[str] = []
    prefix = "Programming Language :: Python :: 3."
    for entry in classifiers:
        if entry.startswith(prefix):
            versions.append(entry.rsplit("::", 1)[-1].strip())
    return sorted(versions, key=lambda v: tuple(int(p) for p in v.split(".")))


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> object:
    val = raw.strip()
    if val == "":
        return None
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    if val == "true":
        return True
    if val == "false":
        return False
    if val.isdigit():
        return int(val)
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in inner.split(",")]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        out: dict[str, object] = {}
        if not inner:
            return out
        for pair in inner.split(","):
            k, _, v = pair.partition(":")
            out[str(_parse_scalar(k))] = _parse_scalar(v)
        return out
    return val


def parse_workflow_yaml(text: str) -> dict[str, object]:
    """Parse the GitHub Actions workflow YAML subset into nested dicts/lists."""
    cleaned: list[tuple[int, str]] = []
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        raw_line = _strip_yaml_comment(lines[idx])
        if not raw_line.strip():
            idx += 1
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        stripped = raw_line.strip()
        if stripped.endswith(": |"):
            key = stripped[:-3].strip()
            idx += 1
            block_lines: list[str] = []
            while idx < len(lines):
                nxt = lines[idx]
                if not nxt.strip():
                    block_lines.append("")
                    idx += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                if nxt_indent <= indent:
                    break
                block_lines.append(nxt.strip())
                idx += 1
            cleaned.append((indent, f'{key}: "{chr(10).join(block_lines)}"'))
            continue
        cleaned.append((indent, stripped))
        idx += 1

    def parse_block(pos: int, expected_indent: int) -> tuple[object, int]:
        if pos >= len(cleaned):
            return {}, pos
        if cleaned[pos][1].startswith("- "):
            items: list[object] = []
            while pos < len(cleaned) and cleaned[pos][0] == expected_indent:
                line = cleaned[pos][1]
                if not line.startswith("- "):
                    break
                rest = line[2:].strip()
                if rest.startswith("{") and rest.endswith("}"):
                    items.append(_parse_scalar(rest))
                    pos += 1
                elif ":" in rest:
                    k, _, v = rest.partition(":")
                    step_obj: dict[str, object] = {}
                    val = _parse_scalar(v)
                    pos += 1
                    if val is None and pos < len(cleaned) and cleaned[pos][0] > expected_indent:
                        sub, pos = parse_block(pos, cleaned[pos][0])
                        step_obj[k.strip()] = sub
                    else:
                        step_obj[k.strip()] = val
                    while pos < len(cleaned) and cleaned[pos][0] > expected_indent:
                        sub_indent = cleaned[pos][0]
                        sub_map, pos = parse_block(pos, sub_indent)
                        assert isinstance(sub_map, dict)
                        step_obj.update(sub_map)
                    items.append(step_obj)
                else:
                    items.append(_parse_scalar(rest))
                    pos += 1
            return items, pos

        mapping: dict[str, object] = {}
        while pos < len(cleaned) and cleaned[pos][0] == expected_indent:
            line = cleaned[pos][1]
            if line.startswith("- "):
                break
            k, sep, v = line.partition(":")
            assert sep == ":", f"invalid YAML line: {line}"
            key = str(_parse_scalar(k))
            val = _parse_scalar(v)
            pos += 1
            if val is None and pos < len(cleaned) and cleaned[pos][0] > expected_indent:
                sub, pos = parse_block(pos, cleaned[pos][0])
                mapping[key] = sub
            else:
                mapping[key] = val
        return mapping, pos

    parsed, end = parse_block(0, 0)
    assert end == len(cleaned)
    assert isinstance(parsed, dict)
    return parsed


def validate_ci_workflow_doc(doc: dict[str, object], supported_pythons: list[str]) -> None:
    """Validate security, concurrency, trigger, and matrix invariants structurally."""
    # 1. Top-level least privilege and no job-level permission escalation
    assert doc.get("permissions") == {"contents": "read"}

    # 2. Triggers: main push and pull_request without paths-ignore blind spots (e.g. README.md)
    on_cfg = doc.get("on")
    assert isinstance(on_cfg, dict)
    push_cfg = on_cfg.get("push")
    assert isinstance(push_cfg, dict)
    assert push_cfg.get("branches") == ["main"]
    assert "paths-ignore" not in push_cfg
    assert "paths" not in push_cfg
    assert "pull_request" in on_cfg
    pr_cfg = on_cfg["pull_request"]
    assert pr_cfg is None or (
        isinstance(pr_cfg, dict)
        and "paths-ignore" not in pr_cfg
        and "paths" not in pr_cfg
    )

    # 3. Concurrency isolates main push runs by run_id while cancelling stale PR runs by ref
    concurrency = doc.get("concurrency")
    assert isinstance(concurrency, dict)
    group = str(concurrency.get("group", ""))
    assert re.fullmatch(
        r"ci-\$\{\{\s*github\.workflow\s*\}\}-\$\{\{\s*github\.event_name\s*==\s*'pull_request'\s*&&\s*github\.ref\s*\|\|\s*github\.run_id\s*\}\}",
        group,
    )
    assert (
        concurrency.get("cancel-in-progress")
        == "${{ github.event_name == 'pull_request' }}"
    )

    # 4. Jobs and step-level invariants
    jobs = doc.get("jobs")
    assert isinstance(jobs, dict)
    assert set(jobs.keys()) >= {"lint", "python", "lockfile"}

    for job_name, job in jobs.items():
        assert isinstance(job, dict), f"invalid job {job_name}"
        assert "permissions" not in job, f"unexpected job permissions on {job_name}"
        timeout = job.get("timeout-minutes")
        assert type(timeout) is int and 1 <= timeout <= 30
        steps = job.get("steps")
        assert isinstance(steps, list) and steps
        checkout_steps = [
            s
            for s in steps
            if isinstance(s, dict)
            and str(s.get("uses", "")).startswith("actions/checkout@")
        ]
        assert len(checkout_steps) >= 1, f"missing checkout step in {job_name}"
        for step in checkout_steps:
            with_cfg = step.get("with")
            assert isinstance(with_cfg, dict), f"checkout missing 'with' in {job_name}"
            assert with_cfg.get("persist-credentials") is False, (
                f"checkout must set persist-credentials: false in {job_name}"
            )

    # 5. Dedicated lint job runs ruff check
    lint_steps = jobs["lint"]["steps"]  # type: ignore[index]
    assert any(
        isinstance(s, dict) and s.get("run") == "ruff check ." for s in lint_steps
    )

    # 6. Python matrix job runs xdist under PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 on the pytest step itself
    py_job = jobs["python"]
    assert isinstance(py_job, dict)
    py_steps = py_job["steps"]
    assert isinstance(py_steps, list)
    assert not any(
        isinstance(s, dict) and "ruff" in str(s.get("run", "")) for s in py_steps
    )
    pytest_steps = [
        s
        for s in py_steps
        if isinstance(s, dict) and "pytest " in str(s.get("run", ""))
    ]
    assert len(pytest_steps) == 1
    pytest_step = pytest_steps[0]
    step_env = pytest_step.get("env")
    assert isinstance(step_env, dict)
    assert step_env.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") == "1"
    assert (
        pytest_step.get("run")
        == "python -m pytest -p xdist -n auto --dist load --maxschedchunk=1"
    )

    # 7. Matrix coverage: all supported CPython minors on ubuntu-24.04, oldest+newest on macos-15
    include = py_job["strategy"]["matrix"]["include"]  # type: ignore[index]
    assert isinstance(include, list)
    pairs = [( row["os"], str(row["python"]) ) for row in include]  # type: ignore[index]
    ubuntu_pythons = sorted(
        (py for os_name, py in pairs if os_name == "ubuntu-24.04"),
        key=lambda v: tuple(int(p) for p in v.split(".")),
    )
    macos_pythons = sorted(
        (py for os_name, py in pairs if os_name == "macos-15"),
        key=lambda v: tuple(int(p) for p in v.split(".")),
    )
    assert ubuntu_pythons == supported_pythons
    assert macos_pythons == [supported_pythons[0], supported_pythons[-1]]
    assert len(macos_pythons) <= 2


def test_ci_workflow_structural_invariants_and_tamper_detection():
    ci_text = CI_YML.read_text(encoding="utf-8")
    supported = _supported_python_minors()
    assert supported == ["3.11", "3.12", "3.13", "3.14"]

    doc = parse_workflow_yaml(ci_text)
    validate_ci_workflow_doc(doc, supported)

    # Tamper 1: checkout persist-credentials=true + decoy comment with persist-credentials: false
    tampered_checkout = re.sub(
        r"persist-credentials:\s*false",
        "persist-credentials: true\n      # persist-credentials: false",
        ci_text,
        count=1,
    )
    with pytest.raises(AssertionError):
        validate_ci_workflow_doc(parse_workflow_yaml(tampered_checkout), supported)

    # Tamper 2: job-level permissions escalation on lint
    tampered_perms = ci_text.replace(
        "  lint:\n", "  lint:\n    permissions: write-all\n", 1
    )
    with pytest.raises(AssertionError):
        validate_ci_workflow_doc(parse_workflow_yaml(tampered_perms), supported)

    # Tamper 3: constant concurrency group that drops run_id / ref separation
    tampered_conc = re.sub(
        r"group:\s*.*", "group: ci-constant", ci_text, count=1
    )
    with pytest.raises(AssertionError):
        validate_ci_workflow_doc(parse_workflow_yaml(tampered_conc), supported)

    # Tamper 4: adding paths-ignore (e.g. README.md or pyproject.toml)
    tampered_ignore = ci_text.replace(
        "    branches: [main]\n",
        '    branches: [main]\n    paths-ignore: ["README.md"]\n',
        1,
    )
    with pytest.raises(AssertionError):
        validate_ci_workflow_doc(parse_workflow_yaml(tampered_ignore), supported)

    # Tamper 5: removing pull_request trigger key entirely
    tampered_no_pr = ci_text.replace("  pull_request:\n", "", 1)
    with pytest.raises(AssertionError):
        validate_ci_workflow_doc(parse_workflow_yaml(tampered_no_pr), supported)

    # Tamper 6: swapping github.ref and github.run_id branches in concurrency group
    tampered_swapped = ci_text.replace(
        "github.ref || github.run_id", "github.run_id || github.ref", 1
    )
    with pytest.raises(AssertionError):
        validate_ci_workflow_doc(parse_workflow_yaml(tampered_swapped), supported)


@pytest.mark.parametrize("row", _load_pict_rows())
def test_pict_ci_speedup_and_lpt_ordering_matrix(row: dict[str, str]):
    import conftest

    collection_input = row["CollectionInput"]
    exec_mode = row["ExecMode"]
    platform = row["RunnerPlatform"]
    python_minor = row["PythonMinor"]

    if exec_mode == "serial_default":
        cfg = SimpleNamespace(option=SimpleNamespace(dist="no"))
    elif exec_mode == "xdist_controller":
        cfg = SimpleNamespace(option=SimpleNamespace(dist="load"))
    elif exec_mode == "xdist_worker":
        cfg = SimpleNamespace(
            option=SimpleNamespace(dist="no"), workerinput={"workerid": "gw0"}
        )
    else:
        raise AssertionError(f"unexpected ExecMode: {exec_mode}")

    if collection_input == "mixed_all_tiers":
        raw = [
            _FakeItem("tests/test_checkpoint.py::test_a"),
            _FakeItem("tests/test_dogfood_v021.py::test_light"),
            _FakeItem("tests/test_dogfood_v021.py::test_codex_r2_regressions"),
            _FakeItem("tests/test_full_targeted.py::test_unit_fast"),
            _FakeItem("tests/test_full_targeted.py::test_review_r2_regressions"),
            _FakeItem("tests/test_full_targeted.py::test_review_regressions_soundness_and_audit"),
            _FakeItem("tests/test_model.py::test_b"),
        ]
    elif collection_input == "parametrized_intra_tier":
        raw = [
            _FakeItem(
                f"tests/test_v011_fixes.py::test_folded_literal_pict_matrix[row{i}]"
            )
            for i in range(6)
        ] + [
            _FakeItem(
                "tests/test_full_targeted.py::test_e2e_compare_literals_int_float_str_and_signed"
            ),
            _FakeItem(
                "tests/test_full_targeted.py::test_review_regressions_soundness_and_audit"
            ),
        ]
    elif collection_input == "subset_no_tier0":
        raw = [
            _FakeItem("tests/test_model.py::test_one"),
            _FakeItem(
                "tests/test_dogfood_v020.py::test_kill_grace_allows_sigterm_cleanup_and_rejects_invalid"
            ),
            _FakeItem("tests/test_cli.py::test_cli_codes_reports_and_baseline"),
        ]
    elif collection_input == "heavy_only":
        raw = [
            _FakeItem("tests/test_full_targeted.py::test_e2e_arith_and_unary_in_compare"),
            _FakeItem("tests/test_full_targeted.py::test_review_r2_regressions"),
        ]
    elif collection_input == "reverse_order":
        raw = [
            _FakeItem("tests/test_model.py::test_z"),
            _FakeItem("tests/test_model.py::test_a"),
            _FakeItem("tests/test_dogfood_v020.py::test_second"),
            _FakeItem("tests/test_dogfood_v020.py::test_first"),
            _FakeItem(
                "tests/test_full_targeted.py::test_e2e_boolop_short_circuit_and_value_context"
            ),
            _FakeItem("tests/test_full_targeted.py::test_review_r2_regressions"),
        ]
    else:
        raise AssertionError(f"unexpected CollectionInput: {collection_input}")

    items = list(raw)
    original_ids = [item.nodeid for item in raw]
    conftest.pytest_collection_modifyitems(cfg, items)
    ordered_ids = [item.nodeid for item in items]

    # Bijection always holds
    assert sorted(ordered_ids) == sorted(original_ids)
    assert len(ordered_ids) == len(original_ids)

    if exec_mode == "serial_default":
        # Non-xdist runs preserve exact original collection order
        assert ordered_ids == original_ids
    else:
        # Controller and worker must produce identical orderings
        peer_cfg = (
            SimpleNamespace(
                option=SimpleNamespace(dist="no"), workerinput={"workerid": "gw1"}
            )
            if exec_mode == "xdist_controller"
            else SimpleNamespace(option=SimpleNamespace(dist="load"))
        )
        peer_items = list(raw)
        conftest.pytest_collection_modifyitems(peer_cfg, peer_items)
        assert [it.nodeid for it in peer_items] == ordered_ids

        # In mixed_all_tiers, each heavy item is interleaved with one fast rank-3 item
        if collection_input == "mixed_all_tiers":
            assert ordered_ids == [
                "tests/test_full_targeted.py::test_review_r2_regressions",
                "tests/test_checkpoint.py::test_a",
                "tests/test_full_targeted.py::test_review_regressions_soundness_and_audit",
                "tests/test_full_targeted.py::test_unit_fast",
                "tests/test_dogfood_v021.py::test_codex_r2_regressions",
                "tests/test_model.py::test_b",
                "tests/test_dogfood_v021.py::test_light",
            ]
        elif collection_input == "heavy_only":
            assert ordered_ids == [
                "tests/test_full_targeted.py::test_review_r2_regressions",
                "tests/test_full_targeted.py::test_e2e_arith_and_unary_in_compare",
            ]

    # Verify CI matrix includes this PICT platform x python pair
    doc = parse_workflow_yaml(CI_YML.read_text(encoding="utf-8"))
    include = doc["jobs"]["python"]["strategy"]["matrix"]["include"]  # type: ignore[index]
    pairs = {(r["os"], str(r["python"])) for r in include}  # type: ignore[index]
    os_label = "ubuntu-24.04" if platform == "ubuntu_24_04" else "macos-15"
    assert (os_label, python_minor) in pairs


def test_lpt_priority_rank_exact_boundaries_and_target_existence():
    import conftest

    assert conftest.is_xdist_active(None) is True
    assert conftest.is_xdist_active(SimpleNamespace()) is False
    assert (
        conftest.is_xdist_active(SimpleNamespace(option=SimpleNamespace(dist="no")))
        is False
    )
    assert (
        conftest.is_xdist_active(SimpleNamespace(option=SimpleNamespace(dist="")))
        is False
    )
    assert (
        conftest.is_xdist_active(SimpleNamespace(option=SimpleNamespace(dist="load")))
        is True
    )
    assert conftest.is_xdist_active(SimpleNamespace(workerinput={})) is True

    cases = [
        ("tests/test_full_targeted.py::test_review_r2_regressions", 0),
        ("test_full_targeted.py::test_review_r2_regressions", 0),
        ("tests/test_full_targeted.py::test_review_r2_regressions[param0]", 0),
        ("tests/test_full_targeted.py::test_e2e_arith_and_unary_in_compare", 1),
        ("test_dogfood_v021.py::test_codex_r2_regressions[case1]", 1),
        ("tests/test_dogfood_ux.py::test_pruning_warning_and_quiet_suppression", 2),
        ("test_v011_fixes.py::test_folded_literal_pict_matrix[row0]", 2),
        ("tests/test_model.py::test_dogfood_ux.py", 3),
        ("tests/test_full_targeted.py::test_unit_fast", 3),
        ("test_checkpoint.py::test_basic", 3),
    ]
    for nodeid, expected in cases:
        actual = conftest.lpt_priority_rank(nodeid)
        assert type(actual) is int
        assert actual == expected

    tests_dir = REPO_ROOT / "tests"
    for mod_name in conftest._TIER2_MODULES:
        assert (tests_dir / mod_name).is_file(), f"stale Tier 2 module: {mod_name}"

    fn_cache: dict[str, set[str]] = {}
    for entry in (*conftest._TIER0_NODEIDS, *conftest._TIER1_NODEIDS):
        mod_name, sep, fn_name = entry.partition("::")
        assert sep == "::" and fn_name
        mod_path = tests_dir / mod_name
        assert mod_path.is_file(), f"stale LPT module: {mod_name}"
        if mod_name not in fn_cache:
            tree = ast.parse(mod_path.read_text(encoding="utf-8"))
            fn_cache[mod_name] = {
                node.name
                for node in tree.body
                if isinstance(node, ast.FunctionDef)
            }
        assert fn_name in fn_cache[mod_name], f"stale LPT function: {entry}"
