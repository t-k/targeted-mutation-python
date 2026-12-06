"""Tests for skipping top-level `if __name__ == "__main__":` guard conditions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.discovery import (
    collect_ignore_warnings,
    discover,
    load_source,
    proposals,
)

REPO = Path(__file__).resolve().parents[1]
PICT_TSV = REPO / "verification" / "pict" / "main-guard-skip.tsv"


def _load_pict_cases() -> list[dict[str, str]]:
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


FORM_EXPR = {
    "name_eq_main": '__name__ == "__main__"',
    "main_eq_name": '"__main__" == __name__',
    "name_neq_main": '__name__ != "__main__"',
    "name_eq_other_str": '__name__ == "__other__"',
    "name_eq_bytes": '__name__ == b"__main__"',
    "chained_eq": '__name__ == "__main__" == other',
    "bool_and_guard": '__name__ == "__main__" and flag',
}


def _build_source(
    position: str, form: str, guard_body: str
) -> tuple[str, int, int | None]:
    """Return `(source_text, guard_line, body_cmp_line)`."""
    expr = FORM_EXPR[form]
    lines: list[str] = [
        "other = '__main__'",
        "flag = True",
        "a, b = 1, 2",
        "def main():",
        "    return 0",
    ]
    indent = ""
    if position == "module_top":
        pass
    elif position == "in_function":
        lines.append("def entry():")
        indent = "    "
    elif position == "in_class":
        lines.append("class Entry:")
        indent = "    "
    elif position == "in_nested_if":
        lines.append("if flag:")
        indent = "    "
    elif position == "elif_branch":
        lines.append("if not flag:")
        lines.append("    pass")
    else:
        raise ValueError(f"unknown position: {position}")

    kw = "elif" if position == "elif_branch" else "if"
    lines.append(f"{indent}{kw} {expr}:")
    guard_line = len(lines)

    body_cmp_line: int | None = None
    if guard_body == "simple_call":
        lines.append(f"{indent}    main()")
    elif guard_body == "has_comparison":
        lines.append(f"{indent}    x = a < b")
        body_cmp_line = len(lines)
    elif guard_body == "with_else":
        lines.append(f"{indent}    main()")
        lines.append(f"{indent}else:")
        lines.append(f"{indent}    x = a < b")
        body_cmp_line = len(lines)
    else:
        raise ValueError(f"unknown guard_body: {guard_body}")

    return "\n".join(lines) + "\n", guard_line, body_cmp_line


@pytest.mark.parametrize(
    "case",
    _load_pict_cases(),
    ids=lambda row: "-".join(row.values()),
)
def test_main_guard_pict_matrix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: dict[str, str]
):
    profile = case["Profile"]
    position = case["Position"]
    form = case["Form"]
    guard_body = case["GuardBody"]
    line_scope = case["LineScope"]

    text, guard_line, body_cmp_line = _build_source(position, form, guard_body)
    path = tmp_path / "mod.py"
    path.write_text(text, encoding="utf-8")
    source = load_source(path, tmp_path)
    sites = discover(source, profile)

    guard_sites = [s for s in sites if s.line == guard_line]
    guard_edits = [e for s in guard_sites for e in proposals(s)]

    expected_skip = position == "module_top" and form in {
        "name_eq_main",
        "main_eq_name",
    }
    no_guard_candidates = expected_skip or (
        form == "chained_eq" and profile in {"targeted", "conventional"}
    )
    if no_guard_candidates:
        assert guard_sites == [], f"expected no sites on guard line, got {guard_sites}"
        assert guard_edits == []
    else:
        assert guard_sites, f"expected sites on line {guard_line} for {case}"
        assert guard_edits, f"expected edits on line {guard_line} for {case}"
        if form == "chained_eq":
            chain_site = next(
                (
                    s
                    for s in guard_sites
                    if s.expression == '__name__ == "__main__" == other'
                ),
                None,
            )
            assert chain_site is not None, f"missing chained compare site for {case}"
            chain_repls = {
                e.replacement
                for e in proposals(chain_site)
                if e.rule == "comparison-operator"
            }
            assert "(__name__ != '__main__' == other)" in chain_repls
            assert "(__name__ == '__main__' != other)" in chain_repls

    if line_scope == "all_lines" and body_cmp_line is not None:
        body_sites = [
            s for s in sites if s.line == body_cmp_line and s.expression == "a < b"
        ]
        assert len(body_sites) == 1, f"body/else comparison must stay mutated: {case}"
    elif line_scope == "guard_line_only":
        rc = cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                "--mutators",
                profile,
                "--list",
                "--format",
                "json",
                "--lines",
                f"mod.py:{guard_line}",
                "mod.py",
            ]
        )
        assert rc == 0
        listed = json.loads(capsys.readouterr().out)["results"]
        if no_guard_candidates:
            assert listed == []
        else:
            assert listed
            assert all(item["line"] == guard_line for item in listed)
        if body_cmp_line is not None:
            rc_body = cli.main(
                [
                    "analyze",
                    "--root",
                    str(tmp_path),
                    "--mutators",
                    profile,
                    "--list",
                    "--format",
                    "json",
                    "--lines",
                    f"mod.py:{body_cmp_line}",
                    "mod.py",
                ]
            )
            assert rc_body == 0
            body_listed = json.loads(capsys.readouterr().out)["results"]
            assert any(item["expression"] == "a < b" for item in body_listed)


@pytest.mark.parametrize(
    "expr",
    [
        'other == "__main__"',
        '"__main__" == other',
        "other == __name__",
        "__name__ == other",
    ],
)
def test_non_guard_comparisons_with_name_or_main_stay_mutated(
    tmp_path: Path, expr: str
):
    path = tmp_path / "mod.py"
    path.write_text(f"other = 'x'\nif {expr}:\n    pass\n", encoding="utf-8")
    source = load_source(path, tmp_path)
    for profile in ("targeted", "conventional", "full", "source-only"):
        sites = [s for s in discover(source, profile) if s.line == 2]
        assert sites, f"expected {expr!r} to remain mutated in {profile}"


def test_parenthesized_and_single_quoted_main_guard_skipped(tmp_path: Path):
    path = tmp_path / "cli_mod.py"
    path.write_text(
        "def run():\n"
        "    return 1\n"
        "if (__name__ == '__main__'):\n"
        "    run()\n",
        encoding="utf-8",
    )
    source = load_source(path, tmp_path)
    for profile in ("targeted", "conventional", "full", "source-only"):
        sites = discover(source, profile)
        assert [s for s in sites if s.line == 3] == []


def test_main_guard_inline_body_and_multiline_test(tmp_path: Path):
    inline_path = tmp_path / "inline.py"
    inline_path.write_text(
        'a, b = 1, 2\nif __name__ == "__main__": x = a < b\n',
        encoding="utf-8",
    )
    inline_source = load_source(inline_path, tmp_path)
    for profile in ("targeted", "full"):
        sites = [s for s in discover(inline_source, profile) if s.line == 2]
        assert any(s.expression == "a < b" for s in sites)
        assert all("__main__" not in s.expression for s in sites)

    multi_path = tmp_path / "multi.py"
    multi_path.write_text(
        "a, b = 1, 2\n"
        "if (\n"
        "    __name__\n"
        '    == "__main__"\n'
        "):\n"
        "    x = a < b\n",
        encoding="utf-8",
    )
    multi_source = load_source(multi_path, tmp_path)
    for profile in ("targeted", "full"):
        sites = discover(multi_source, profile)
        assert [s for s in sites if 2 <= s.line <= 5] == []
        assert any(s.line == 6 and s.expression == "a < b" for s in sites)


def test_main_guard_preserves_subsequent_identical_expr_site_and_edit_ids(
    tmp_path: Path,
):
    """Skipping the guard must still consume its occurrence slots so later identical
    expressions keep their v0.9.0 Site.id / Edit.id and never inherit guard baselines.
    """
    # Reference module with a non-skipped occurrence (inside a compound condition)
    # followed by an identical top-level expression at occurrence index 1.
    ref_path = tmp_path / "mod.py"
    ref_path.write_text(
        'flag_first = __name__ == "__main__"\n'
        'flag_second = __name__ == "__main__"\n',
        encoding="utf-8",
    )
    ref_source = load_source(ref_path, tmp_path)

    for profile in ("targeted", "full"):
        ref_sites = discover(ref_source, profile)
        ref_first_cmp = next(
            s for s in ref_sites if s.line == 1 and s.expression == '__name__ == "__main__"'
        )
        ref_second_cmp = next(
            s for s in ref_sites if s.line == 2 and s.expression == '__name__ == "__main__"'
        )
        ref_second_edits = [e.id for e in proposals(ref_second_cmp)]
        ref_second_str_id = (
            next(s.id for s in ref_sites if s.line == 2 and s.expression == '"__main__"')
            if profile == "full"
            else None
        )

        # Now replace line 1 with the skipped top-level main guard.
        ref_path.write_text(
            'if __name__ == "__main__":\n'
            "    pass\n"
            'flag_second = __name__ == "__main__"\n',
            encoding="utf-8",
        )
        guarded_source = load_source(ref_path, tmp_path)
        guarded_sites = discover(guarded_source, profile)
        assert [s for s in guarded_sites if s.line == 1] == []

        guarded_second_cmp = next(
            s
            for s in guarded_sites
            if s.line == 3 and s.expression == '__name__ == "__main__"'
        )
        assert guarded_second_cmp.id == ref_second_cmp.id
        assert guarded_second_cmp.id != ref_first_cmp.id
        assert [e.id for e in proposals(guarded_second_cmp)] == ref_second_edits
        if profile == "full":
            guarded_second_str_id = next(
                s.id
                for s in guarded_sites
                if s.line == 3 and s.expression == '"__main__"'
            )
            assert guarded_second_str_id == ref_second_str_id


def test_main_guard_ignore_directives_and_warnings(tmp_path: Path):
    path = tmp_path / "mod.py"
    path.write_text(
        "a, b = 1, 2\n"
        'if __name__ == "__main__":  # tmt:ignore legacy guard\n'
        "    x = a < b  # tmt:ignore body check\n"
        "else:\n"
        "    y = a > b  # tmt:ignore else check\n",
        encoding="utf-8",
    )
    source = load_source(path, tmp_path)
    sites = discover(source, "targeted")
    edits = [e for s in sites for e in proposals(s)]
    assert [e for e in edits if e.line == 2] == []
    body_edits = [e for e in edits if e.line == 3]
    else_edits = [e for e in edits if e.line == 5]
    assert body_edits and all(e.ignore == "body check" for e in body_edits)
    assert else_edits and all(e.ignore == "else check" for e in else_edits)

    warnings = collect_ignore_warnings(source, sites, edits)
    assert len(warnings) == 1
    assert ":2:" in warnings[0]
    assert "matched no mutations" in warnings[0]


def test_main_guard_zero_site_cli_emits_unused_ignore_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    (tmp_path / "mod.py").write_text(
        "def run():\n"
        "    return 1\n"
        'if __name__ == "__main__":  # tmt:ignore legacy guard\n'
        "    run()\n",
        encoding="utf-8",
    )
    for extra in (["--list"], []):
        rc = cli.main(
            [
                "analyze",
                "--root",
                str(tmp_path),
                *extra,
                "--no-weakened-tests",
                "--lines",
                "mod.py:3",
                "--format",
                "json",
                "mod.py",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 0
        payload = json.loads(captured.out)
        assert payload["results"] == []
        assert "mod.py:3:" in captured.err
        assert "matched no mutations" in captured.err


@pytest.mark.parametrize("mutators", ["targeted", "full"])
def test_e2e_cli_module_with_argparse_main_guard_completes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mutators: str
):
    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    src_dir.mkdir()
    tests_dir.mkdir()

    (tmp_path / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
        encoding="utf-8",
    )
    (src_dir / "guards.py").write_text(
        "import argparse\n"
        "\n"
        "def evaluate(value: int) -> bool:\n"
        "    return value >= 10\n"
        "\n"
        "def main(argv=None) -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('required_arg')\n"
        "    parser.parse_args(argv)\n"
        "    return 0\n"
        "\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(main())\n",
        encoding="utf-8",
    )
    (tests_dir / "test_guards.py").write_text(
        "from guards import evaluate, main\n"
        "\n"
        "def test_evaluate():\n"
        "    assert evaluate(10) is True\n"
        "    assert evaluate(9) is False\n"
        "\n"
        "def test_main():\n"
        "    assert main(['ok']) == 0\n",
        encoding="utf-8",
    )

    rc = cli.main(
        [
            "analyze",
            "--root",
            str(tmp_path),
            "--mutators",
            mutators,
            "--no-weakened-tests",
            "--deterministic",
            "--test",
            "tests/test_guards.py",
            "--format",
            "json",
            "src/guards.py",
        ]
    )
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["counts"]["incomplete"] == 0
    if mutators == "targeted":
        assert rc == 0
        assert report["counts"]["survived"] == 0
    else:
        assert rc in (0, 2)
    for result in report["results"]:
        assert "__main__" not in result["expression"]
