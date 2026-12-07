"""Tests for Overlay MetaPathFinder delegation of PathFinder methods."""

from __future__ import annotations

import csv
import importlib
import importlib.machinery
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from targeted_mutation_python import cli
from targeted_mutation_python.discovery import discover, load_source, proposals
from targeted_mutation_python.worker import Overlay, Taps

REPO = Path(__file__).resolve().parents[1]
PICT_TSV = REPO / "verification" / "pict" / "overlay-pathfinder.tsv"
MISSING_PKG = "nonexistent-tmt-overlay-pkg-999"


def _load_pict_cases() -> list[dict[str, str]]:
    with PICT_TSV.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _make_fake_dist(site_dir: Path, name: str = "demo_pkg", version: str = "1.2.3") -> None:
    dist_info = site_dir / f"{name}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\nVersion: {version}\n",
        encoding="utf-8",
    )


def _call_find_distributions(
    overlay: Overlay,
    arg_style: str,
    *,
    name: str | None = None,
    path: list[str] | None = None,
):
    if arg_style == "default":
        if name is None and path is None:
            return list(overlay.find_distributions())
        kwargs: dict[str, object] = {}
        if name is not None:
            kwargs["name"] = name
        if path is not None:
            kwargs["path"] = path
        return list(importlib.metadata.distributions(**kwargs))
    ctx_kwargs: dict[str, object] = {}
    if name is not None:
        ctx_kwargs["name"] = name
    if path is not None:
        ctx_kwargs["path"] = path
    ctx = importlib.metadata.DistributionFinder.Context(**ctx_kwargs)
    if arg_style == "positional_context":
        return list(overlay.find_distributions(ctx))
    if arg_style == "keyword_context":
        return list(overlay.find_distributions(context=ctx))
    raise ValueError(f"unknown ArgStyle: {arg_style}")


def _dist_name(dist: importlib.metadata.Distribution) -> str:
    return (dist.metadata.get("Name") or "").lower()


def _run_unit_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    arg_style: str,
) -> None:
    if not hasattr(importlib.machinery.PathFinder, "find_distributions"):
        monkeypatch.setattr(
            importlib.machinery.PathFinder,
            "find_distributions",
            importlib.metadata.MetadataPathFinder.find_distributions,
            raising=False,
        )
    overlay = Overlay(tmp_path, Taps(), {}, None)
    patched = [
        overlay
        if (finder is importlib.machinery.PathFinder or type(finder).__name__ == "Overlay")
        else finder
        for finder in sys.meta_path
        if "importlib_metadata"
        not in (getattr(finder, "__module__", None) or "").split(".")
    ]
    assert overlay in patched
    monkeypatch.setattr(sys, "meta_path", patched)

    if operation == "version_installed":
        assert importlib.metadata.version("pytest")
        dists = _call_find_distributions(overlay, arg_style, name="pytest")
        assert any(_dist_name(d) == "pytest" for d in dists)
    elif operation == "distributions_all":
        dists = _call_find_distributions(overlay, arg_style)
        names = {_dist_name(d) for d in dists}
        assert "pytest" in names
    elif operation == "distributions_custom_path":
        custom_site = tmp_path / "custom_site"
        _make_fake_dist(custom_site, "demo_pkg", "1.2.3")
        dists = _call_find_distributions(
            overlay, arg_style, name="demo-pkg", path=[str(custom_site)]
        )
        assert [(d.metadata["Name"], d.version) for d in dists] == [("demo-pkg", "1.2.3")]
    elif operation == "version_missing":
        with pytest.raises(importlib.metadata.PackageNotFoundError):
            importlib.metadata.version(MISSING_PKG)
        dists = _call_find_distributions(overlay, arg_style, name=MISSING_PKG)
        assert dists == []
    elif operation == "invalidate_caches_dynamic":
        calls = 0
        orig_invalidate = importlib.machinery.PathFinder.invalidate_caches

        def spy_invalidate():
            nonlocal calls
            calls += 1
            return orig_invalidate()

        monkeypatch.setattr(
            importlib.machinery.PathFinder,
            "invalidate_caches",
            staticmethod(spy_invalidate),
        )
        dyn_dir = tmp_path / "dyn_pkg_dir"
        dyn_dir.mkdir()
        monkeypatch.syspath_prepend(str(dyn_dir))
        mod_name = f"_tmt_dyn_{tmp_path.name.replace('-', '_')}"
        assert importlib.util.find_spec(mod_name) is None
        (dyn_dir / f"{mod_name}.py").write_text("VALUE = 42\n", encoding="utf-8")
        before = calls
        importlib.invalidate_caches()
        assert calls == before + 1
        spec = importlib.util.find_spec(mod_name)
        assert spec is not None
        assert Path(spec.origin).resolve() == (dyn_dir / f"{mod_name}.py").resolve()
    else:
        raise ValueError(f"unknown Operation: {operation}")


def _operation_snippet(operation: str, custom_site: Path, dyn_dir: Path) -> str:
    if operation == "version_installed":
        return (
            "import importlib.metadata\n"
            "assert importlib.metadata.version('pytest')\n"
        )
    if operation == "distributions_all":
        return (
            "import importlib.metadata\n"
            "names = {(d.metadata.get('Name') or '').lower() for d in importlib.metadata.distributions()}\n"
            "assert 'pytest' in names\n"
        )
    if operation == "distributions_custom_path":
        return (
            "import importlib.metadata\n"
            f"dists = list(importlib.metadata.distributions(name='demo-pkg', path=[{str(custom_site)!r}]))\n"
            "assert [(d.metadata['Name'], d.version) for d in dists] == [('demo-pkg', '1.2.3')]\n"
        )
    if operation == "version_missing":
        return (
            "import importlib.metadata\n"
            "try:\n"
            f"    importlib.metadata.version({MISSING_PKG!r})\n"
            "except importlib.metadata.PackageNotFoundError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('expected PackageNotFoundError')\n"
        )
    if operation == "invalidate_caches_dynamic":
        late_dir = dyn_dir / "late_pkg_dir"
        return (
            "import importlib, importlib.util, pathlib, sys\n"
            f"late_dir = pathlib.Path({str(late_dir)!r})\n"
            "sys.path.insert(0, str(late_dir))\n"
            "assert importlib.util.find_spec('_tmt_worker_dyn') is None\n"
            "assert sys.path_importer_cache.get(str(late_dir)) is None\n"
            "assert str(late_dir) in sys.path_importer_cache\n"
            "late_dir.mkdir(parents=True, exist_ok=True)\n"
            "(late_dir / '_tmt_worker_dyn.py').write_text('OK = True\\n', encoding='utf-8')\n"
            "importlib.invalidate_caches()\n"
            "assert importlib.util.find_spec('_tmt_worker_dyn') is not None\n"
        )
    raise ValueError(f"unknown Operation: {operation}")


def _run_worker_case(
    tmp_path: Path,
    operation: str,
    overlay_mode: str,
    call_site: str,
) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    custom_site = tmp_path / "custom_site"
    _make_fake_dist(custom_site, "demo_pkg", "1.2.3")
    dyn_dir = tmp_path / "dyn_dir"
    dyn_dir.mkdir()

    snippet = _operation_snippet(operation, custom_site, dyn_dir)
    indented = "\n".join(f"    {line}" for line in snippet.splitlines())

    if call_site == "module_import":
        mod_text = snippet + "\ndef f(a, b):\n    return a < b\n"
        test_text = (
            "import m\n\n"
            "def test_f():\n"
            "    assert m.f(1, 2)\n"
            "    assert not m.f(2, 2), 'MUTATION_KILLED'\n"
        )
    elif call_site == "test_body":
        mod_text = "def f(a, b):\n    return a < b\n"
        test_text = (
            "import m\n\n"
            "def test_f():\n"
            f"{indented}\n"
            "    assert m.f(1, 2)\n"
            "    assert not m.f(2, 2), 'MUTATION_KILLED'\n"
        )
    else:
        raise ValueError(f"unknown CallSite: {call_site}")

    (project / "m.py").write_text(mod_text, encoding="utf-8")
    (project / "test_m.py").write_text(test_text, encoding="utf-8")

    source = load_source(project / "m.py", project)
    site = next(s for s in discover(source, "targeted") if s.expression == "a < b")
    edit = next(e for e in proposals(site) if "<=" in e.replacement)
    node = site.node
    site_loc = [node.lineno, node.col_offset, node.end_lineno, node.end_col_offset]

    request_path = tmp_path / "request.json"
    response_path = tmp_path / "response.json"
    if overlay_mode == "baseline_observation":
        request = {
            "original": str(project),
            "route": "baseline",
            "args": ["test_m.py"],
            "observations": {"m.py": [[site_loc, site.id]]},
            "edit": None,
        }
        expected_code = 0
    elif overlay_mode == "overlay_mutation":
        request = {
            "original": str(project),
            "route": "overlay",
            "args": ["test_m.py"],
            "observations": {},
            "edit": {
                name: getattr(edit, name)
                for name in (
                    "path",
                    "start",
                    "end",
                    "expression",
                    "replacement",
                    "line",
                    "column",
                    "is_expression",
                )
            },
        }
        # In overlay_mutation mode, the metadata/cache check succeeds and the
        # mutated `a <= b` fails `assert not m.f(2, 2)` (pytest exit code 1, not
        # collection error 2).
        expected_code = 1
    else:
        raise ValueError(f"unknown OverlayMode: {overlay_mode}")

    request_path.write_text(json.dumps(request), encoding="utf-8")
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{REPO / 'src'}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(REPO / "src")
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from targeted_mutation_python.worker import main; main()",
            str(request_path),
            str(response_path),
        ],
        cwd=str(project),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"worker crashed: stdout={proc.stdout}\nstderr={proc.stderr}"
    response = json.loads(response_path.read_text(encoding="utf-8"))
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert response["code"] == expected_code, (
        f"unexpected pytest exit code {response['code']} (expected {expected_code}): "
        f"{combined}"
    )
    assert response["collected"] == ["test_m.py::test_f"]
    call_outcomes = [
        outcome for nodeid, when, outcome in response["outcomes"] if when == "call"
    ]
    if overlay_mode == "baseline_observation":
        assert call_outcomes == ["passed"]
        assert site.id in response["observations"]
        assert response["observations"][site.id]["hits"] == 2
    else:
        assert response["active"] is True
        assert call_outcomes == ["failed"]
        assert "PackageNotFoundError" not in combined
        assert "MUTATION_KILLED" in combined


@pytest.mark.parametrize(
    "case",
    _load_pict_cases(),
    ids=lambda row: "-".join(row.values()),
)
def test_overlay_pathfinder_pict_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: dict[str, str],
) -> None:
    operation = case["Operation"]
    overlay_mode = case["OverlayMode"]
    call_site = case["CallSite"]
    arg_style = case["ArgStyle"]

    if overlay_mode == "unit_meta_path":
        _run_unit_case(tmp_path, monkeypatch, operation, arg_style)
    else:
        _run_worker_case(tmp_path, operation, overlay_mode, call_site)


def test_issue_repro_importlib_metadata_version_in_analyze(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Repro from docs.local/issues/open/2026-12-07-overlay-finder-hides-package-metadata.md."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "repro"\nversion = "0"\n',
        encoding="utf-8",
    )
    (tmp_path / "m.py").write_text(
        "import importlib.metadata\n"
        "PYTEST_VERSION = importlib.metadata.version('pytest')\n\n"
        "def f(a, b):\n"
        "    return a < b\n",
        encoding="utf-8",
    )
    (tmp_path / "test_m.py").write_text(
        "import importlib.metadata\n"
        "import m\n\n"
        "def test_f():\n"
        "    assert m.PYTEST_VERSION\n"
        "    assert importlib.metadata.version('pytest') == m.PYTEST_VERSION\n"
        "    assert m.f(1, 2)\n"
        "    assert not m.f(2, 2)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    code = cli.main(["analyze", "m.py", "--deterministic", "--format", "json"])
    out = capsys.readouterr().out
    assert code == 0, out
    payload = json.loads(out)
    assert payload["counts"]["incomplete"] == 0
    assert payload["counts"]["killed"] >= 1
    assert payload["counts"]["survived"] == 0


def test_overlay_find_distributions_when_stdlib_finder_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Emulate importlib_metadata disabling PathFinder.find_distributions."""
    expected_version = importlib.metadata.version("pytest")
    fallback_finder = importlib.metadata.MetadataPathFinder

    monkeypatch.delattr(importlib.machinery.PathFinder, "find_distributions", raising=False)
    overlay = Overlay(tmp_path, Taps(), {}, None)
    patched = [
        overlay
        if (finder is importlib.machinery.PathFinder or type(finder).__name__ == "Overlay")
        else finder
        for finder in sys.meta_path
    ]
    patched.append(fallback_finder)
    monkeypatch.setattr(sys, "meta_path", patched)

    assert list(overlay.find_distributions()) == []
    assert importlib.metadata.version("pytest") == expected_version


@pytest.mark.parametrize(
    "backport_module",
    ["importlib_metadata", "setuptools._vendor.importlib_metadata"],
)
def test_overlay_find_distributions_no_duplicates_with_late_importlib_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backport_module: str,
) -> None:
    """When importlib_metadata (or a vendored copy) loads after Overlay is installed, distributions are not duplicated."""
    if not hasattr(importlib.machinery.PathFinder, "find_distributions"):
        monkeypatch.setattr(
            importlib.machinery.PathFinder,
            "find_distributions",
            importlib.metadata.MetadataPathFinder.find_distributions,
            raising=False,
        )
    custom_site = tmp_path / "custom_site"
    _make_fake_dist(custom_site, "demo_pkg", "1.2.3")

    class FakeBackportFinder:
        __module__ = backport_module

        @classmethod
        def find_distributions(cls, context=None):
            if context is None:
                return importlib.metadata.MetadataPathFinder.find_distributions()
            return importlib.metadata.MetadataPathFinder.find_distributions(context)

    overlay = Overlay(tmp_path, Taps(), {}, None)
    patched = [
        overlay
        if (finder is importlib.machinery.PathFinder or type(finder).__name__ == "Overlay")
        else finder
        for finder in sys.meta_path
        if "importlib_metadata"
        not in (getattr(finder, "__module__", None) or "").split(".")
    ]
    patched.append(FakeBackportFinder())
    monkeypatch.setattr(sys, "meta_path", patched)

    assert list(overlay.find_distributions()) == []
    dists = list(
        importlib.metadata.distributions(name="demo-pkg", path=[str(custom_site)])
    )
    assert [(d.metadata["Name"], d.version) for d in dists] == [("demo-pkg", "1.2.3")]
