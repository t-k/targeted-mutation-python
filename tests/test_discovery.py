import ast

from targeted_mutation_python.discovery import discover, proposals, load_source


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
        '# tmt:ignore invariant\n'
        'left = a < b\n'
        'right = a != b  # tmt:ignore output\n'
        'normal = a == b\n'
    )
    assert [s.ignore for s in discover(load_source(path, tmp_path), "targeted")] == [
        "invariant", "output", None
    ]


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
    assert {"comparison-operator", "boolean-operator", "arithmetic-operator",
            "integer-step", "return-value"} <= rules
    assert not discover(source, "targeted")
    for s in sites:
        for mutant in proposals(s):
            compile(mutant.apply(source.text), "m.py", "exec")


def test_non_utf8_source(tmp_path):
    path = tmp_path / "m.py"
    path.write_bytes(b"# coding: latin-1\nx = caf\xe9 < 4\n")
    assert discover(load_source(path, tmp_path), "targeted")[0].expression == "café < 4"
