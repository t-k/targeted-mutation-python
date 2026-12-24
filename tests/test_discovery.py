import ast

from targeted_mutation_python.discovery import discover, load_source, proposals


def test_locations_and_stable_move_id(tmp_path):
    path = tmp_path / "m.py"
    source = "def qualifies(café):\r\n    return café >= 5000\r\n"
    path.write_bytes(source.encode())
    first = discover(load_source(path, tmp_path), "targeted")[0]
    path.write_bytes(("# intro\r\n" + source).encode())
    second = discover(load_source(path, tmp_path), "targeted")[0]
    assert first.id == second.id
    assert second.line == 3
    assert second.expression == "café >= 5000"
    mutant = proposals(second)[0]
    assert "café > 5000" in mutant.apply(load_source(path, tmp_path).text)
    ast.parse(mutant.apply(load_source(path, tmp_path).text))


def test_directives_use_comments_and_preserve_reasons(tmp_path):
    path = tmp_path / "m.py"
    path.write_text(
        'example = "# tmt:ignore no"\n'
        "# tmt:ignore invariant\n"
        "# follow-up comment\n"
        "left = a < b\n"
        "right = a != b  # tmt:ignore output\n"
        "normal = a == b\n"
        "# tmt:ignore trailing"
    )
    assert [s.ignore for s in discover(load_source(path, tmp_path), "targeted")] == [
        "invariant",
        "output",
        None,
    ]


def test_three_term_boolean_operand_drops_each_term(tmp_path):
    path = tmp_path / "b.py"
    path.write_text("def f(a, b, c):\n    return a and b and c\n")
    sites = discover(load_source(path, tmp_path), "full")
    bool_site = next(s for s in sites if s.expression == "a and b and c")
    repls = {
        e.replacement for e in proposals(bool_site) if e.rule == "boolean-operand"
    }
    assert repls == {"(b and c)", "(a and c)", "(a and b)"}


def test_full_catalogue_and_chained_compares(tmp_path):
    path = tmp_path / "m.py"
    path.write_text("""
def f(a, b):
    if a and b:
        return a < fetch() <= b
    return a * b + 1
""")
    source = load_source(path, tmp_path)
    sites = discover(source, "full")
    rules = {p.rule for s in sites for p in proposals(s)}
    assert {
        "comparison-operator",
        "boolean-operator",
        "arithmetic-operator",
        "integer-step",
        "return-value",
    } <= rules
    assert not discover(source, "conventional")
    # Logic and chained comparisons are in the default profile; returned numbers are not.
    assert {p.rule for s in discover(source, "targeted") for p in proposals(s)} == {
        "arithmetic-operator",
        "boolean-operand",
        "boolean-operator",
        "comparison-operator",
    }
    for s in sites:
        for mutant in proposals(s):
            compile(mutant.apply(source.text), "m.py", "exec")


def test_non_utf8_source(tmp_path):
    path = tmp_path / "m.py"
    path.write_bytes(b"# coding: latin-1\nx = caf\xe9 < 4\n")
    assert discover(load_source(path, tmp_path), "targeted")[0].expression == "café < 4"


def test_physical_edit_preserves_other_newline_bytes(tmp_path):
    path = tmp_path / "module.py"
    path.write_bytes(b"# coding: latin-1\r\nx = caf\xe9 < 4\r\ny = 42\r\n")
    source = load_source(path, tmp_path)
    edit = proposals(discover(source, "targeted")[0])[0]
    assert (
        source.encoded_edit(edit)
        == b"# coding: latin-1\r\nx = (caf\xe9 <= 4)\r\ny = 42\r\n"
    )


def test_float_threshold_uses_adjacent_representable_value(tmp_path):
    from targeted_mutation_python.model import Observation

    path = tmp_path / "module.py"
    path.write_text("def f(x): return x >= 5.0\n")
    site = discover(load_source(path, tmp_path), "targeted")[0]
    summary = Observation()
    summary.add(4.0, 5.0, "low")
    summary.add(5.0, 5.0, "high")
    (threshold,) = [
        edit for edit in proposals(site, summary) if edit.rule == "comparison-threshold"
    ]
    assert threshold.missing == float.fromhex("0x1.3ffffffffffffp+2")


def test_deletion_only_diff_can_be_reverted(tmp_path):
    import subprocess

    from targeted_mutation_python.revert import reversions
    from targeted_mutation_python.scope import previous_files, select

    path = tmp_path / "m.py"
    previous = "def f(value):\n    if value < 0: return 0\n    return value\n"
    path.write_text(previous)

    def git(*args):
        subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True
        )

    git("init", "-q")
    git("add", "m.py")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "-qm",
        "base",
    )
    path.write_text("def f(value):\n    return value\n")
    scope = select(tmp_path, [], [], since="HEAD")
    assert not scope.includes("m.py", 2, 2)
    (edit,) = reversions(tmp_path, scope, previous_files(tmp_path, "HEAD"))
    assert edit.apply(path.read_text()) == previous
