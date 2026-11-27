import csv
import json
from pathlib import Path

import pytest
from test_cli import run_cli
from test_integration import project

from targeted_mutation_python.campaign import BaselineError, Campaign, Options
from targeted_mutation_python.scope import select
from targeted_mutation_python.workspace import Workspace

PICT_DIR = Path(__file__).resolve().parents[1] / "verification" / "pict"


def _load_pict(name: str):
    with (PICT_DIR / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


# ---------------------------------------------------------------------------
# Issue 1: Folded constant literal activation
# ---------------------------------------------------------------------------


def test_folded_tuple_literal_reproduction(tmp_path):
    root = project(
        tmp_path,
        'def valid(route):\n    return route in ("native", "fallback")\n',
        "from shipping import valid\n"
        "def test_valid():\n"
        '    assert valid("native")\n'
        '    assert valid("fallback")\n'
        '    assert not valid("invalid")\n',
    )
    res = run_cli(
        root, "--full", "--lines", "src/shipping.py:2", "--format", "json"
    )
    assert res.returncode == 0, res.stderr + "\n" + res.stdout
    payload = json.loads(res.stdout)
    string_results = [
        r for r in payload["results"] if r["rule"] == "string-literal"
    ]
    assert len(string_results) == 2
    assert {r["status"] for r in string_results} == {"killed"}


@pytest.mark.parametrize("row", _load_pict("folded-literal.tsv"))
def test_folded_literal_pict_matrix(tmp_path, row):
    container = row["Container"]
    reachability = row["Reachability"]
    test_effect = row["TestEffect"]

    if container == "tuple_in":
        expr = 'route in ("native", "fallback")'
        expected_val = True
    elif container == "set_in":
        expr = 'route in {"native", "fallback"}'
        expected_val = True
    elif container == "return_tuple":
        expr = '("native", "fallback")'
        expected_val = ("native", "fallback")
    elif container == "nested_tuple":
        expr = 'route in (("native", "a"), ("fallback", "b"))[0]'
        expected_val = True
    else:
        raise AssertionError(container)

    if reachability == "executed":
        src = f"def valid(route):\n    return {expr}\n"
        line = 2
        if test_effect == "fails":
            test_code = (
                "from shipping import valid\n"
                "def test_case():\n"
                f'    assert valid("native") == {expected_val!r}\n'
            )
        else:
            test_code = (
                "from shipping import valid\n"
                "def test_case():\n"
                '    valid("native")\n'
            )
    elif reachability == "unvisited_branch":
        src = (
            "def valid(route, flag=False):\n"
            "    if flag:\n"
            f"        return {expr}\n"
            "    return False\n"
        )
        line = 3
        test_code = (
            "from shipping import valid\n"
            "def test_case():\n"
            '    assert valid("native", False) is False\n'
        )
    elif reachability == "uncalled_func":
        src = (
            "def helper():\n    return True\n"
            f"def unused(route):\n    return {expr}\n"
        )
        line = 4
        test_code = (
            "from shipping import helper\n"
            "def test_case():\n"
            "    assert helper() is True\n"
        )
    else:
        raise AssertionError(reachability)

    root = project(tmp_path, src, test_code)
    report = Campaign(
        root,
        select(root, [], [f"src/shipping.py:{line}"]),
        Options(profile="full"),
    ).run()
    string_results = [r for r in report.results if r.edit.rule == "string-literal"]
    native_edit = next(r for r in string_results if r.edit.expression == '"native"')
    if reachability == "executed":
        expected_status = "killed" if test_effect == "fails" else "source-survivor"
        assert native_edit.status == expected_status, native_edit
    else:
        assert native_edit.status == "unreached", native_edit


# ---------------------------------------------------------------------------
# Issue 2: Baseline failure diagnostics
# ---------------------------------------------------------------------------


def test_long_baseline_failure_preserves_first_root_cause(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(n):\n    return n >= 5\n",
        "import pytest\n"
        "from shipping import qualifies\n"
        "def test_first_failure():\n"
        '    assert qualifies(0), "FIRST_FAILURE_ROOT_CAUSE"\n'
        '@pytest.mark.parametrize("index", range(120))\n'
        "def test_many_following_failures(index):\n"
        '    assert not qualifies(5), f"follow-up case {index}"\n',
    )
    out = tmp_path / "report.json"
    log_file = tmp_path / "baseline.log"
    res = run_cli(
        root,
        "--format",
        "json",
        "--output",
        str(out),
        "--baseline-log",
        str(log_file),
    )
    assert res.returncode == 1
    assert "FIRST_FAILURE_ROOT_CAUSE" in res.stderr
    assert "test_first_failure" in res.stderr
    assert "truncated" in res.stderr.lower()
    # Every non-empty stderr line is tool-prefixed and multiline (not flattened)
    stderr_lines = [line for line in res.stderr.splitlines() if line]
    assert len(stderr_lines) >= 3
    assert all(line.startswith("targeted-mutation-python: ") for line in stderr_lines)
    # Structured error JSON written to --output
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == 1
    assert payload["exit_code"] == 1
    assert payload["error"]["first_failure"]["nodeid"].endswith("test_first_failure")
    assert "FIRST_FAILURE_ROOT_CAUSE" in payload["error"]["first_failure"]["message"]
    assert payload["error"]["truncated"] is True
    assert payload["error"]["baseline_log"] == str(log_file.resolve())
    # Full baseline log retained on disk
    full_log = log_file.read_text(encoding="utf-8")
    assert "FIRST_FAILURE_ROOT_CAUSE" in full_log
    assert "follow-up case 119" in full_log


@pytest.mark.parametrize("row", _load_pict("baseline-diag.tsv"))
def test_baseline_diag_pict_matrix(tmp_path, row):
    shape = row["FailureShape"]
    fmt = row["OutputFormat"]
    ctrl = row["ControlChars"]
    save_log = row["BaselineLog"] == "set"

    marker = (
        "\x1b[31mFIRST_\x07ROOT_CAUSE\x1b[0m"
        if ctrl == "ansi_and_ctrl"
        else "FIRST_ROOT_CAUSE"
    )
    if shape == "short_single":
        test_code = (
            "from shipping import qualifies\n"
            f"def test_first():\n    assert qualifies(0), {marker!r}\n"
        )
    elif shape == "long_sequence":
        test_code = (
            "import pytest\n"
            "from shipping import qualifies\n"
            f"def test_first():\n    assert qualifies(0), {marker!r}\n"
            '@pytest.mark.parametrize("i", range(90))\n'
            'def test_rest(i):\n    assert not qualifies(5), f"later failure {i}"\n'
        )
    elif shape == "collect_error":
        test_code = f"raise ImportError({marker!r})\n"
    else:
        raise AssertionError(shape)

    root = project(tmp_path, "def qualifies(n):\n    return n >= 5\n", test_code)
    args = []
    out_file = tmp_path / "out.json"
    log_file = tmp_path / "base.log"
    if fmt == "json_stdout":
        args.extend(["--format", "json"])
    elif fmt == "json_file":
        args.extend(["--format", "json", "--output", str(out_file)])
    if save_log:
        args.extend(["--baseline-log", str(log_file)])

    res = run_cli(root, *args)
    assert res.returncode == 1
    assert "FIRST_" in res.stderr and "ROOT_CAUSE" in res.stderr
    assert "\x1b" not in res.stderr
    assert "\x07" not in res.stderr
    stderr_lines = [line for line in res.stderr.splitlines() if line]
    assert all(line.startswith("targeted-mutation-python: ") for line in stderr_lines)
    if shape == "long_sequence":
        assert "truncated" in res.stderr.lower()
    if fmt == "json_stdout":
        payload = json.loads(res.stdout)
        assert payload["exit_code"] == 1
        assert payload["error"]["first_failure"] is not None
    elif fmt == "json_file":
        payload = json.loads(out_file.read_text(encoding="utf-8"))
        assert payload["exit_code"] == 1
        assert payload["error"]["first_failure"] is not None
    if save_log:
        assert log_file.is_file()
        assert "ROOT_CAUSE" in log_file.read_text(encoding="utf-8")


def test_baseline_error_is_runtime_error_subclass(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(n):\n    return n >= 5\n",
        'from shipping import qualifies\ndef test_f(): assert qualifies(0), "BOOM"\n',
    )
    with pytest.raises(BaselineError) as exc_info:
        Campaign(root, select(root, [], []), Options()).run()
    assert isinstance(exc_info.value, RuntimeError)
    assert exc_info.value.first_failure is not None
    assert "BOOM" in exc_info.value.first_failure["message"]


# ---------------------------------------------------------------------------
# Issue 3: Auto-exclude Cargo build output with override
# ---------------------------------------------------------------------------


def test_cargo_target_auto_excluded_while_preserving_extension_and_fixtures(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(cost):\n    return cost >= 5000\n",
        "from pathlib import Path\n"
        "from shipping import qualifies\n"
        "def test_q():\n"
        "    assert Path('src/shipping/_core.abi3.so').is_file()\n"
        "    assert Path('fixtures/data.txt').read_text() == 'ok'\n"
        "    assert qualifies(5000)\n"
        "    assert not qualifies(4999)\n",
    )
    (root / "Cargo.toml").write_text('[package]\nname = "demo"\n', encoding="utf-8")
    (root / "target" / "debug").mkdir(parents=True)
    (root / "target" / "debug" / "huge.rlib").write_bytes(b"0" * 1024)
    (root / "src" / "shipping").mkdir(parents=True)
    (root / "src" / "shipping" / "_core.abi3.so").write_bytes(b"ELF")
    (root / "fixtures").mkdir()
    (root / "fixtures" / "data.txt").write_text("ok", encoding="utf-8")

    storage = tmp_path / "storage"
    storage.mkdir()
    ws = Workspace(root, storage)
    ws.prepare()
    assert not (ws.seed / "target").exists()
    assert (ws.seed / "src" / "shipping" / "_core.abi3.so").is_file()
    assert (ws.seed / "fixtures" / "data.txt").is_file()
    assert ws.auto_excluded == ["target"]

    # CLI diagnostic reports skipped Cargo build output and JSON exposes it
    res = run_cli(root, "--format", "json")
    assert res.returncode == 0, res.stderr
    assert "target" in res.stderr
    assert "--copy-include" in res.stderr
    payload = json.loads(res.stdout)
    assert payload["snapshot_excluded"] == ["target"]

    # --quiet suppresses stderr advisory
    res_quiet = run_cli(root, "--format", "json", "--quiet")
    assert res_quiet.returncode == 0
    assert "target" not in res_quiet.stderr

    # --copy-include overrides automatic exclusion
    storage_inc = tmp_path / "storage-inc"
    storage_inc.mkdir()
    ws_inc = Workspace(root, storage_inc, include_patterns=("target",))
    ws_inc.prepare()
    assert (ws_inc.seed / "target" / "debug" / "huge.rlib").is_file()
    assert ws_inc.auto_excluded == []


@pytest.mark.parametrize("row", _load_pict("snapshot-cargo.tsv"))
def test_snapshot_cargo_pict_matrix(tmp_path, row):
    marker = row["CargoMarker"]
    target_kind = row["TargetKind"]
    copy_include = row["CopyInclude"]
    copy_exclude = row["CopyExclude"]

    root = tmp_path / "proj"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "m.py").write_text("x = 1\n", encoding="utf-8")

    if target_kind == "root_target":
        parent = root
        rel_target = "target"
    else:
        parent = root / "rust"
        parent.mkdir()
        rel_target = "rust/target"

    target_dir = parent / "target"
    (target_dir / "debug").mkdir(parents=True)
    (target_dir / "debug" / "bin.dat").write_bytes(b"bin")
    if marker == "cargo_toml":
        (parent / "Cargo.toml").write_text('[package]\nname="x"\n', encoding="utf-8")
    elif marker == "cachedir_tag":
        (target_dir / "CACHEDIR.TAG").write_text(
            "Signature: 8a477f597d28d172789f06886806bc55\n"
            "# This file is a cache directory tag created by cargo.\n",
            encoding="utf-8",
        )

    include_patterns = ()
    if copy_include == "exact_target":
        include_patterns = (rel_target,)
    elif copy_include == "subpath":
        include_patterns = (f"{rel_target}/debug/bin.dat",)

    exclude_patterns = (rel_target,) if copy_exclude == "target" else ()

    storage = tmp_path / "storage"
    storage.mkdir()
    ws = Workspace(
        root, storage, patterns=exclude_patterns, include_patterns=include_patterns
    )
    ws.prepare()

    copied_bin = ws.seed / rel_target / "debug" / "bin.dat"
    if copy_exclude == "target":
        assert not (ws.seed / rel_target).exists()
    elif copy_include != "none":
        assert copied_bin.is_file()
        assert rel_target not in ws.auto_excluded
    elif marker != "none":
        assert not (ws.seed / rel_target).exists()
        assert rel_target in ws.auto_excluded
    else:
        assert copied_bin.is_file()
        assert ws.auto_excluded == []


def test_folded_dict_keys_activation_and_uncalled_isolation(tmp_path):
    root = project(
        tmp_path,
        'def lookup(k):\n'
        '    return {"native": 1, "fallback": 2}.get(k, 0)\n'
        'def unused(k):\n'
        '    return {"native": 1, "fallback": 2}.get(k, 0)\n',
        "from shipping import lookup\n"
        "def test_lookup():\n"
        '    assert lookup("native") == 1\n'
        '    assert lookup("fallback") == 2\n',
    )
    rep = Campaign(
        root,
        select(root, [], ["src/shipping.py:2", "src/shipping.py:4"]),
        Options(profile="full"),
    ).run()
    line2 = [
        r for r in rep.results if r.edit.rule == "string-literal" and r.edit.line == 2
    ]
    line4 = [
        r for r in rep.results if r.edit.rule == "string-literal" and r.edit.line == 4
    ]
    assert len(line2) == 2 and {r.status for r in line2} == {"killed"}
    assert len(line4) == 2 and {r.status for r in line4} == {"unreached"}


def test_copy_include_precedence_partial_pruning_wildcard_and_symlink_tag(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src" / "m.py").write_text("x = 1\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (root / "secrets").mkdir()
    (root / "secrets" / "key.txt").write_text("secret", encoding="utf-8")
    (root / "rust").mkdir()
    (root / "rust" / "Cargo.toml").write_text('[package]\nname="r"\n', encoding="utf-8")
    (root / "rust" / "target" / "debug").mkdir(parents=True)
    (root / "rust" / "target" / "debug" / "needed.so").write_bytes(b"ok")
    (root / "rust" / "target" / "debug" / "other.rlib").write_bytes(b"skip")
    (root / "rust" / "target" / "release").mkdir(parents=True)
    (root / "rust" / "target" / "release" / "huge.rlib").write_bytes(b"skip")

    # 1) --copy-include '*' must NOT override explicit --copy-exclude or OMIT (.git)
    st1 = tmp_path / "st1"
    st1.mkdir()
    ws1 = Workspace(
        root, st1, patterns=("secrets",), include_patterns=("*",)
    )
    ws1.prepare()
    assert not (ws1.seed / ".git").exists()
    assert not (ws1.seed / "secrets").exists()
    assert (ws1.seed / "rust" / "target" / "debug" / "needed.so").is_file()

    # 2) Wildcard subpath include copies ONLY matching file and prunes siblings/release
    #    at both shallow (rust/target) and deep (packages/rust/target) nesting
    (root / "packages" / "rust").mkdir(parents=True)
    (root / "packages" / "rust" / "Cargo.toml").write_text(
        '[package]\nname="p"\n', encoding="utf-8"
    )
    (root / "packages" / "rust" / "target" / "debug").mkdir(parents=True)
    (root / "packages" / "rust" / "target" / "debug" / "needed.so").write_bytes(b"ok")
    (root / "packages" / "rust" / "target" / "debug" / "other.rlib").write_bytes(b"no")
    (root / "packages" / "rust" / "target" / "release").mkdir(parents=True)
    (root / "packages" / "rust" / "target" / "release" / "huge.rlib").write_bytes(b"no")
    st2 = tmp_path / "st2"
    st2.mkdir()
    ws2 = Workspace(root, st2, include_patterns=("*/target/debug/*.so",))
    ws2.prepare()
    assert (ws2.seed / "rust" / "target" / "debug" / "needed.so").is_file()
    assert not (ws2.seed / "rust" / "target" / "debug" / "other.rlib").exists()
    assert not (ws2.seed / "rust" / "target" / "release").exists()
    assert (ws2.seed / "packages" / "rust" / "target" / "debug" / "needed.so").is_file()
    assert not (
        ws2.seed / "packages" / "rust" / "target" / "debug" / "other.rlib"
    ).exists()
    assert not (ws2.seed / "packages" / "rust" / "target" / "release").exists()

    # 3) External symlink CACHEDIR.TAG must not trigger Cargo exclusion
    outside_tag = tmp_path / "outside-tag"
    outside_tag.write_text(
        "Signature: 8a477f597d28d172789f06886806bc55\n# cargo\n", encoding="utf-8"
    )
    py_root = tmp_path / "pyproj"
    (py_root / "target").mkdir(parents=True)
    (py_root / "target" / "CACHEDIR.TAG").symlink_to(outside_tag)
    (py_root / "target" / "data.txt").write_text("keep", encoding="utf-8")
    st3 = tmp_path / "st3"
    st3.mkdir()
    ws3 = Workspace(py_root, st3)
    ws3.prepare()
    assert (ws3.seed / "target" / "data.txt").is_file()
    assert ws3.auto_excluded == []


def test_unwritable_baseline_log_preserves_first_failure_and_cargo_hint(tmp_path):
    root = project(
        tmp_path,
        "def qualifies(n):\n    return n >= 5\n",
        'from shipping import qualifies\n'
        'def test_fail():\n    assert qualifies(0), "REAL_PYTEST_ROOT_CAUSE"\n',
    )
    (root / "Cargo.toml").write_text('[package]\nname="x"\n', encoding="utf-8")
    (root / "target" / "debug").mkdir(parents=True)
    (root / "target" / "debug" / "a.rlib").write_bytes(b"x")

    # Passing a directory as --baseline-log triggers OSError on atomic replace
    bad_log_dir = tmp_path / "as_dir"
    bad_log_dir.mkdir()
    res = run_cli(
        root, "--format", "json", "--baseline-log", str(bad_log_dir)
    )
    assert res.returncode == 1
    assert "REAL_PYTEST_ROOT_CAUSE" in res.stderr
    assert "could not write baseline log" in res.stderr
    assert "full baseline log:" not in res.stderr
    assert "skipped Cargo build output in snapshot: target" in res.stderr
    payload = json.loads(res.stdout)
    assert "REAL_PYTEST_ROOT_CAUSE" in payload["error"]["first_failure"]["message"]
    assert "baseline_log" not in payload["error"]
    assert "baseline_log_error" in payload["error"]
    assert payload["error"]["snapshot_excluded"] == ["target"]

