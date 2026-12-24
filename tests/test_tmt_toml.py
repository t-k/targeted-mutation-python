"""tmt.toml discovery, sections, safety checks and precedence over pyproject.toml."""

import json
import os

import pytest
from test_strict_config_and_gap_gate import GAP_TESTS, SOURCE, _pict_rows

from targeted_mutation_python import cli
from targeted_mutation_python.config_file import MAX_BYTES, ProjectConfig, load

CONTENT = {
    "python": ('[python]\nformat = "json"\n', None),
    "other_tool_only": ('[go]\nformat = "json"\n', None),
    # The keys and values of other tools are none of our business.
    "invalid_other_tool": ('[rust]\njbos = "x"\n[c]\nformat = 1\n[python]\nformat = "json"\n', None),
    "unknown_section": ('[python]\nformat = "json"\n[Rust]\n', "unknown section [Rust]"),
    "key_outside": ('format = "json"\n', "key 'format' is outside a section"),
    "not_a_table": ("python = 1\n", "[python] must be a table"),
    "unknown_key": ("[python]\nfromat = 'json'\n", "unknown key 'fromat' in [python] — did you mean 'format'?"),
    "bad_value": ("[python.spawn]\njobs = 0\n", "[python.spawn].jobs must be positive"),
    "empty_python": ("[python]\n", None),
}


@pytest.fixture(autouse=True)
def usual_umask():
    """A file above the project that others can write is refused, so create none by accident."""
    previous = os.umask(0o022)
    yield
    os.umask(previous)


def _project(directory):
    (directory / "src").mkdir(parents=True)
    (directory / "src" / "shipping.py").write_text(SOURCE)
    (directory / "test_demo.py").write_text(GAP_TESTS)
    return directory


@pytest.mark.parametrize("row", _pict_rows("tmt-toml"))
def test_configuration_sources(row, tmp_path, capsys):
    root = _project(tmp_path / "repo" / "project")
    text, problem = CONTENT[row["Content"]]
    location = row["Location"]
    if location in {"root", "both"}:
        (root / "tmt.toml").write_text(text)
    if location in {"config_dir", "both"}:
        (root / ".config").mkdir()
        (root / ".config" / "tmt.toml").write_text(text)
    if location.startswith("parent"):
        (root.parent / "tmt.toml").write_text(text)
    if location == "parent_in_repo":
        (root.parent / ".git").write_text("gitdir: elsewhere\n")  # as in a worktree
    if row["Pyproject"] == "tool_tmt":
        (root / "pyproject.toml").write_text('[tool.tmt]\nformat = "jsonl"\n')
    arguments = ["analyze", "--root", str(root), "--list"]
    arguments += ["--quiet"] if row["Quiet"] == "on" else []
    arguments += ["--no-config"] if row["NoConfig"] == "yes" else []

    code = cli.main(arguments)
    out, err = capsys.readouterr()

    ignored = row["NoConfig"] == "yes" or location in {"none", "parent_outside_repo"}
    has_settings = "format" in text.partition("[python]")[2]
    legacy = row["Pyproject"] == "tool_tmt" and row["NoConfig"] == "no"
    if ignored:
        expected = None
    elif location == "both":
        expected = "exist; keep one of them"
    elif problem and not problem.startswith(("unknown key", "[python.")):
        expected = problem
    elif legacy and (has_settings or problem):
        expected = "settings exist in both [python] of"
    else:
        expected = problem
    if expected:
        assert (code, out) == (1, "")
        assert expected in err
        assert "tmt.toml" in err
        return
    assert code == 0, err
    if not ignored and has_settings:
        assert json.loads(out)["results"]
    elif legacy:
        assert json.loads(out.splitlines()[-1])
    else:
        assert out.startswith("LISTED")
    announced = not ignored and has_settings and row["Quiet"] == "off"
    assert ("using configuration" in err) == announced


def test_command_line_overrides_the_file_and_runner_table_applies(tmp_path, capsys):
    root = _project(tmp_path / "project")
    (root / "tmt.toml").write_text(
        '[python]\nmutators = "full"\nrule = ["integer-step"]\nformat = "jsonl"\n'
        '[python.spawn]\nformat = "json"\n'
    )
    arguments = ["analyze", "--root", str(root), "--list"]
    assert cli.main(arguments) == 0
    assert {r["rule"] for r in json.loads(capsys.readouterr().out)["results"]} == {"integer-step"}
    assert cli.main([*arguments, "--rule", "comparison-operator"]) == 0
    rules = {r["rule"] for r in json.loads(capsys.readouterr().out)["results"]}
    assert rules == {"comparison-operator"}
    # A profile chosen on the command line may lack the rules that the file selects.
    assert cli.main([*arguments, "--conventional"]) == 1
    assert "rule 'integer-step' is not part of the 'conventional' profile" in capsys.readouterr().err


@pytest.mark.parametrize("location", ["tmt.toml", ".config/tmt.toml"])
def test_files_in_settings_are_relative_to_the_configuration(location, tmp_path, monkeypatch, capsys):
    repository = tmp_path / "repo"
    root = _project(repository / "project")
    (repository / ".git").mkdir()
    path = repository / location
    path.parent.mkdir(exist_ok=True)
    path.write_text('[python]\nskip_killed_from = ["killed.json"]\nbaseline = "known.json"\n')
    (repository / "killed.json").write_text('{"results": []}')
    (repository / "known.json").write_text('{"schema": 2, "findings": []}')
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert cli.main(["analyze", "--root", str(root), "--list"]) == 0, capsys.readouterr().err
    (repository / "known.json").unlink()
    assert cli.main(["analyze", "--root", str(root), "--list"]) == 1
    assert str(repository / "known.json") in capsys.readouterr().err


def test_nearest_directory_wins(tmp_path):
    root = _project(tmp_path / "repo" / "project")
    (root.parent / ".git").mkdir()
    (root.parent / "tmt.toml").write_text("[python]\njobs = 2\n")
    assert load(root).values == {"jobs": 2}
    (root / "tmt.toml").write_text("[python]\njobs = 3\n")
    config = load(root)
    assert (config.values, config.base) == ({"jobs": 3}, root)
    # The search ends at the repository, not at the file system root.
    (root / "tmt.toml").unlink()
    (root / ".git").mkdir()
    assert load(root).values == {}


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"[python]\njobs = 1 # \xff\n", "is not valid UTF-8"),
        (b"[python]\njobs = 1 # \x00\n", "tmt.toml:2 contains the disallowed character U+0000"),
        (b"[python]\r\njobs = 1 # \x1b[2J\n", "U+001B"),
        ("[python]\njobs = 1 # \u202e\n".encode(), "U+202E"),
        ("[go]\nx = '\u0085'\n".encode(), "U+0085"),
        (b'[python]\ntest = ["a\\u0000b"]\n', "[python] contains a control"),
        (b'[python]\ntest = ["ok", "a\\u0000b"]\n', "[python] contains a control"),
        (b'[python]\n"a\\u2066" = 1\n', "[python] contains a control"),
        (b"[python\n", "cannot parse"),
        (b"#" * (MAX_BYTES + 1), "is larger than 1 MiB"),
    ],
)
def test_unsafe_files_are_refused(raw, message, tmp_path):
    (tmp_path / "tmt.toml").write_bytes(raw)
    with pytest.raises(ValueError) as caught:
        load(tmp_path)
    assert message in str(caught.value)
    assert "tmt.toml" in str(caught.value)


def test_safety_limits_are_exact(tmp_path):
    text = b'[python]\r\n\tjobs = 1\n[go]\nx = "\\u0000"\n'
    (tmp_path / "tmt.toml").write_bytes(text + b"#" * (MAX_BYTES - len(text)))
    assert load(tmp_path).values == {"jobs": 1}


@pytest.mark.parametrize("kind", ["symlink", "dangling", "directory", "fifo"])
def test_only_regular_files_are_read(kind, tmp_path):
    path = tmp_path / "tmt.toml"
    if kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)  # must not block while waiting for a writer
    else:
        target = tmp_path / "real.toml"
        if kind == "symlink":
            target.write_text("[python]\njobs = 1\n")
        path.symlink_to(target)
    expected = "symbolic link" if kind in {"symlink", "dangling"} else "must be a regular file"
    with pytest.raises(ValueError, match=expected):
        load(tmp_path)


@pytest.mark.parametrize("above", [False, True])
@pytest.mark.parametrize("target", ["outside", "sibling"])
def test_linked_config_directory_is_refused(target, above, tmp_path, capsys):
    root = _project(tmp_path / "repo" / "project")
    (root.parent / ".git").mkdir()
    real = tmp_path / "outside" if target == "outside" else root.parent / "real"
    real.mkdir()
    (real / "tmt.toml").write_text("[python]\njobs = 1\n")
    link = (root.parent if above else root) / ".config"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match=r"\.config must not be a symbolic link"):
        load(root)
    assert cli.main(["analyze", "--root", str(root), "--list", "--quiet"]) == 1
    assert "must not be a symbolic link" in capsys.readouterr().err


def test_linked_file_in_config_directory_is_refused(tmp_path):
    (tmp_path / "real.toml").write_text("[python]\njobs = 1\n")
    (tmp_path / ".config").mkdir()
    (tmp_path / ".config" / "tmt.toml").symlink_to(tmp_path / "real.toml")
    with pytest.raises(ValueError, match=r"tmt\.toml must not be a symbolic link"):
        load(tmp_path)


def test_unrelated_config_entries_are_ignored(tmp_path):
    (tmp_path / ".config").write_text("")  # a file, not a directory
    assert load(tmp_path) == ProjectConfig()
    (tmp_path / ".config").unlink()
    (tmp_path / ".config").symlink_to(tmp_path / "missing")
    assert load(tmp_path) == ProjectConfig()


def test_project_that_is_itself_a_config_directory(tmp_path):
    root = tmp_path / ".config"
    root.mkdir()
    (root / "tmt.toml").write_text("[python]\njobs = 1\n")
    assert load(root).base == root


@pytest.mark.parametrize("location", ["tmt.toml", ".config/tmt.toml"])
@pytest.mark.parametrize(
    ("owner", "above", "accepted"),
    [
        ("me", True, True),
        ("root", True, True),
        ("other", True, False),
        ("other", False, True),  # --root was chosen by the user
    ],
)
def test_settings_above_the_project_must_not_belong_to_someone_else(
    owner, above, accepted, location, tmp_path, monkeypatch
):
    root = _project(tmp_path / "shared" / "project")
    (root.parent / ".git").mkdir()
    path = (root.parent if above else root) / location
    path.parent.mkdir(exist_ok=True)
    path.write_text("[python]\nafter_failed_trial = 'touch hacked'\n")
    uid = {"me": os.geteuid(), "root": 0, "other": os.geteuid() + 1}[owner]
    fstat = os.fstat

    def owned(descriptor):
        fields = list(fstat(descriptor))
        fields[4] = uid
        return os.stat_result(fields)

    monkeypatch.setattr("targeted_mutation_python.config_file.os.fstat", owned)
    if accepted:
        assert load(root).values == {"after_failed_trial": "touch hacked"}
    else:
        with pytest.raises(ValueError, match=r"belongs to another user \(uid \d+\).*--no-config"):
            load(root)


@pytest.mark.parametrize("location", ["tmt.toml", ".config/tmt.toml"])
@pytest.mark.parametrize("above", [True, False])
@pytest.mark.parametrize("mode", [0o644, 0o755, 0o664, 0o646, 0o666, 0o620, 0o602])
def test_settings_above_the_project_must_not_be_writable_by_others(
    mode, above, location, tmp_path, capsys
):
    root = _project(tmp_path / "shared" / "project")
    (root.parent / ".git").mkdir()
    path = (root.parent if above else root) / location
    path.parent.mkdir(exist_ok=True)
    path.write_text("[python]\njobs = 1\n")
    path.chmod(mode)
    arguments = ["analyze", "--root", str(root), "--list", "--quiet"]
    if above and mode not in {0o644, 0o755}:
        with pytest.raises(ValueError, match=rf"\(mode {mode:04o}\).*chmod go-w.*--no-config"):
            load(root)
        assert cli.main(arguments) == 1
        assert str(path) in capsys.readouterr().err
        assert cli.main([*arguments, "--no-config"]) == 0
    else:  # --root was chosen by the user
        assert load(root).values == {"jobs": 1}


@pytest.mark.parametrize("option", [[], ["--quiet"], ["-q"]])
def test_only_the_command_line_hides_that_a_configuration_is_used(option, tmp_path, capsys):
    root = _project(tmp_path / "project")
    (root / "tmt.toml").write_text("[python]\nquiet = true\n")
    assert cli.main(["analyze", "--root", str(root), "--list", *option]) == 0
    err = capsys.readouterr().err
    assert ("using configuration" in err) == (not option)
    assert option == [] or err == ""


@pytest.mark.parametrize("text", ["", "[project]\nname = 'x'\n", "[tool.ruff]\nline-length = 90\n"])
def test_pyproject_without_settings_is_empty(text, tmp_path):
    (tmp_path / "pyproject.toml").write_text(text)
    assert load(tmp_path) == ProjectConfig()
