"""Command line for local and CI mutation campaigns."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import tempfile
import tomllib
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .campaign import GAPS, BaselineError, Campaign, Options
from .forkserver import supported as forkserver_supported
from .report import clean, render
from .scope import select


def _version():
    try:
        return version("targeted-mutation")
    except PackageNotFoundError:
        return "0.2.0"


def analysis_parser():
    parser = argparse.ArgumentParser(prog="targeted-mutation-python analyze")
    parser.add_argument(
        "paths", nargs="*", help="Python files or directories relative to the project"
    )
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="pytest project directory"
    )
    parser.add_argument(
        "--lines", action="append", default=[], metavar="PATH:FIRST[-LAST]"
    )
    parser.add_argument(
        "--since", metavar="REV", help="mutate lines changed since this Git revision"
    )
    parser.add_argument(
        "--undo-changes", action="store_true", help="also revert changed Git hunks"
    )
    parser.add_argument("--no-weakened-tests", action="store_true")
    parser.add_argument("--exclude", action="append", default=[], metavar="GLOB")
    parser.add_argument(
        "--copy-exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help="exclude matching files or directories from the temporary workspace",
    )
    parser.add_argument(
        "--copy-include",
        action="append",
        default=[],
        metavar="GLOB",
        help="override automatic exclusions to include matching paths in the temporary workspace",
    )
    parser.add_argument("--exclude-rule", action="append", default=[])
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--mutators", choices=["targeted", "full", "source-only", "conventional"]
    )
    group.add_argument("--full", dest="mutators", action="store_const", const="full")
    group.add_argument(
        "--source-only", dest="mutators", action="store_const", const="source-only"
    )
    group.add_argument(
        "--conventional", dest="mutators", action="store_const", const="conventional"
    )
    parser.set_defaults(mutators="targeted")
    parser.add_argument(
        "--test",
        default=[],
        action="append",
        metavar="SELECTOR",
        help="pytest path or node ID (repeatable)",
    )
    parser.add_argument("-j", "--jobs", type=int, default=1)
    parser.add_argument(
        "--runner",
        choices=["spawn", "forkserver"],
        default="spawn",
        help="trial process runner (forkserver is experimental and Linux-only)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="per-trial timeout in seconds (default: adaptive 5s + 5x baseline)",
    )
    parser.add_argument(
        "--kill-grace",
        type=float,
        default=2.0,
        metavar="SECONDS",
        help="seconds to wait after SIGTERM before SIGKILL on timeout (default: 2.0)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="skip replay of exact comparison edits with identical observed outcomes",
    )
    parser.add_argument(
        "--verify-survivors", action="store_true", help="replay predicted survivors"
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="check overlay and inferred results with physical edits",
    )
    parser.add_argument(
        "--verify-witnesses", "--suggest-assertions", action="store_true"
    )
    parser.add_argument(
        "--list", action="store_true", help="list static edits without running tests"
    )
    parser.add_argument("--show-unreached", action="store_true")
    parser.add_argument("--shard", default="0/1", metavar="INDEX/COUNT")
    parser.add_argument(
        "--format", choices=["text", "json", "jsonl", "sarif"], default="text"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--baseline-log",
        type=Path,
        help="write the full baseline pytest log to this file",
    )
    parser.add_argument(
        "--baseline", type=Path, help="suppress previously recorded finding IDs"
    )
    parser.add_argument(
        "--write-baseline", type=Path, help="write finding IDs to a versioned JSON file"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="resume an identical incomplete campaign"
    )
    parser.add_argument(
        "--checkpoint-reset-on-mismatch",
        action="store_true",
        help="warn and reset the checkpoint instead of failing when its identity no longer matches",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="suppress progress and advisory output on stderr"
    )
    parser.add_argument(
        "--no-config",
        action="store_true",
        help="ignore [tool.tmt] configuration in pyproject.toml",
    )
    return parser


def load_project_config(root: Path) -> dict:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return {}
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    section = data.get("tool", {}).get("tmt", {})
    if not isinstance(section, dict):
        raise ValueError(f"[tool.tmt] in {pyproject} must be a table")
    return section


def apply_project_config(
    options: argparse.Namespace, config: dict, cli_args: list[str]
) -> None:
    def cli_has(*flags: str) -> bool:
        for token in cli_args:
            for flag in flags:
                if token == flag or (flag.startswith("--") and token.startswith(flag + "=")):
                    return True
        return False

    def expect_bool(key: str, value: object) -> bool:
        if type(value) is not bool:
            raise ValueError(f"[tool.tmt].{key} must be a boolean")
        return value

    def expect_str_list(key: str, value: object) -> list[str]:
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"[tool.tmt].{key} must be a list of strings")
        return list(value)

    bool_map = {
        "deterministic": ("deterministic", ("--deterministic",)),
        "verify_survivors": ("verify_survivors", ("--verify-survivors",)),
        "audit": ("audit", ("--audit",)),
        "verify_witnesses": (
            "verify_witnesses",
            ("--verify-witnesses", "--suggest-assertions"),
        ),
        "show_unreached": ("show_unreached", ("--show-unreached",)),
        "quiet": ("quiet", ("-q", "--quiet")),
        "no_weakened_tests": ("no_weakened_tests", ("--no-weakened-tests",)),
        "undo_changes": ("undo_changes", ("--undo-changes",)),
        "checkpoint_reset_on_mismatch": (
            "checkpoint_reset_on_mismatch",
            ("--checkpoint-reset-on-mismatch",),
        ),
    }
    for key, (attr, flags) in bool_map.items():
        if key in config and not cli_has(*flags):
            setattr(options, attr, expect_bool(key, config[key]))

    list_map = {
        "exclude": ("exclude", ("--exclude",)),
        "copy_exclude": ("copy_exclude", ("--copy-exclude",)),
        "copy_include": ("copy_include", ("--copy-include",)),
        "exclude_rule": ("exclude_rule", ("--exclude-rule",)),
        "test": ("test", ("--test",)),
        "lines": ("lines", ("--lines",)),
    }
    for key, (attr, flags) in list_map.items():
        if key in config and not cli_has(*flags):
            setattr(options, attr, expect_str_list(key, config[key]))

    if "paths" in config and not options.paths:
        options.paths = expect_str_list("paths", config["paths"])
    if "mutators" in config and not cli_has(
        "--mutators", "--full", "--source-only", "--conventional"
    ):
        val = config["mutators"]
        if val not in {"targeted", "full", "source-only", "conventional"}:
            raise ValueError(f"invalid [tool.tmt].mutators: {val!r}")
        options.mutators = val
    if "jobs" in config and not cli_has("-j", "--jobs"):
        val = config["jobs"]
        if type(val) is not int:
            raise ValueError("[tool.tmt].jobs must be an integer")
        options.jobs = val
    if "timeout" in config and not cli_has("--timeout"):
        val = config["timeout"]
        if type(val) not in (int, float):
            raise ValueError("[tool.tmt].timeout must be a number")
        options.timeout = float(val)
    if "kill_grace" in config and not cli_has("--kill-grace"):
        val = config["kill_grace"]
        if type(val) not in (int, float):
            raise ValueError("[tool.tmt].kill_grace must be a number")
        options.kill_grace = float(val)
    if "runner" in config and not cli_has("--runner"):
        val = config["runner"]
        if val not in {"spawn", "forkserver"}:
            raise ValueError(f"invalid [tool.tmt].runner: {val!r}")
        options.runner = val
    if "format" in config and not cli_has("--format"):
        val = config["format"]
        if val not in {"text", "json", "jsonl", "sarif"}:
            raise ValueError(f"invalid [tool.tmt].format: {val!r}")
        options.format = val
    if "baseline" in config and not cli_has("--baseline"):
        val = config["baseline"]
        if not isinstance(val, str):
            raise ValueError("[tool.tmt].baseline must be a string path")
        options.baseline = Path(val)
    if "baseline_log" in config and not cli_has("--baseline-log"):
        val = config["baseline_log"]
        if not isinstance(val, str):
            raise ValueError("[tool.tmt].baseline_log must be a string path")
        options.baseline_log = Path(val)
    if "since" in config and not cli_has("--since"):
        val = config["since"]
        if not isinstance(val, str):
            raise ValueError("[tool.tmt].since must be a string")
        options.since = val
    if "shard" in config and not cli_has("--shard"):
        val = config["shard"]
        if not isinstance(val, str):
            raise ValueError("[tool.tmt].shard must be a string")
        options.shard = val


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}-",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load_baseline(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or type(data.get("schema")) is not int
        or data.get("schema") not in (1, 2)
        or not isinstance(data.get("findings"), list)
    ):
        raise ValueError(f"invalid baseline file: {path}")
    entries: dict[str, str] = {}
    for item in data["findings"]:
        if isinstance(item, str):
            entries.setdefault(item, "")
        elif isinstance(item, dict):
            finding_id = item.get("id")
            reason = item.get("reason", "")
            if (
                not isinstance(finding_id, str)
                or not finding_id
                or not isinstance(reason, str)
            ):
                raise ValueError(f"invalid baseline file: {path}")
            cleaned = reason.strip()
            if cleaned or finding_id not in entries:
                entries[finding_id] = cleaned
        else:
            raise ValueError(f"invalid baseline file: {path}")
    return entries


def baseline_ids(path):
    return set(load_baseline(path))


def run_analyze(arguments):
    parser = analysis_parser()
    pytest_args = []
    if "--" in arguments:
        split = arguments.index("--")
        pytest_args = arguments[split + 1 :]
        arguments = arguments[:split]
    options = parser.parse_intermixed_args(arguments)
    if not options.root.is_dir():
        parser.error("--root must be a directory")
    if not options.no_config:
        config = load_project_config(options.root.resolve())
        if config:
            apply_project_config(options, config, arguments)
    if options.runner == "forkserver" and not forkserver_supported():
        parser.error("--runner forkserver is supported on Linux only")
    if options.jobs < 1 or (
        options.timeout is not None
        and (not math.isfinite(options.timeout) or options.timeout <= 0)
    ):
        parser.error("--jobs and --timeout must be positive")
    if (
        not math.isfinite(options.kill_grace)
        or options.kill_grace < 0
        or options.kill_grace > 86_400
    ):
        parser.error("--kill-grace must be between 0 and 86400 seconds")
    if options.undo_changes and not options.since:
        parser.error("--undo-changes requires --since")
    if options.list and (options.checkpoint or options.write_baseline):
        parser.error("--list cannot write a checkpoint or baseline")
    try:
        index, count = map(int, options.shard.split("/"))
        if not 0 <= index < count:
            raise ValueError
    except ValueError:
        parser.error("--shard must use INDEX/COUNT with 0 <= INDEX < COUNT")
    paths = tuple(
        path.resolve()
        for path in (
            options.output,
            options.checkpoint,
            options.write_baseline,
            options.baseline,
            options.baseline_log,
        )
        if path
    )
    writable = [
        path.resolve()
        for path in (
            options.output,
            options.checkpoint,
            options.write_baseline,
            options.baseline_log,
        )
        if path
    ]
    if len(set(writable)) != len(writable) or (
        options.baseline
        and options.baseline.resolve()
        in {
            path.resolve()
            for path in (options.output, options.checkpoint, options.baseline_log)
            if path
        }
    ):
        parser.error("report, baseline, baseline-log and checkpoint paths must be distinct")
    root = options.root.resolve()
    selection = select(
        root, options.paths, options.lines, options.since, tuple(options.exclude)
    )
    previous = load_baseline(options.baseline) if options.baseline else {}
    def _emit_progress(done, total, killed, gaps, incomplete):
        print(
            f"targeted-mutation-python: {done}/{total} evaluated "
            f"({killed} killed, {gaps} gaps, {incomplete} incomplete)",
            file=sys.stderr,
            flush=True,
        )

    campaign = Campaign(
        root,
        selection,
        Options(
            profile=options.mutators,
            jobs=options.jobs,
            timeout=options.timeout,
            kill_grace=options.kill_grace,
            deterministic=options.deterministic,
            verify_survivors=options.verify_survivors,
            audit=options.audit,
            test_args=(*options.test, *pytest_args),
            shard=(index, count),
            excluded_rules=tuple(options.exclude_rule),
            checkpoint=options.checkpoint.resolve() if options.checkpoint else None,
            checkpoint_reset_on_mismatch=options.checkpoint_reset_on_mismatch,
            output_files=paths,
            copy_exclude=tuple(options.copy_exclude),
            copy_include=tuple(options.copy_include),
            baseline_log=(
                options.baseline_log.resolve() if options.baseline_log else None
            ),
            since=options.since,
            undo_changes=options.undo_changes,
            check_weakened=not options.no_weakened_tests,
            verify_witnesses=options.verify_witnesses,
            runner=options.runner,
            quiet=options.quiet,
        ),
        progress=_emit_progress,
    )
    try:
        report = campaign.list() if options.list else campaign.run()
    except BaselineError as error:
        for line in error.format_lines():
            print(f"targeted-mutation-python: {line}", file=sys.stderr)
        if options.format == "json":
            content = json.dumps(error.to_dict(), indent=2)
            if options.output:
                atomic_text(options.output, content + "\n")
            else:
                print(content)
        elif options.format == "jsonl":
            payload = {"schema": 1, "type": "error", **error.to_dict()["error"]}
            content = json.dumps(payload)
            if options.output:
                atomic_text(options.output, content + "\n")
            else:
                print(content)
        return 1
    if report.auto_excluded and not options.quiet:
        skipped = ", ".join(clean(path) for path in report.auto_excluded)
        print(
            f"targeted-mutation-python: skipped Cargo build output in snapshot: {skipped} "
            "(override with --copy-include)",
            file=sys.stderr,
        )
    if report.forkserver_warning and not options.quiet:
        print(
            f"targeted-mutation-python: using fresh subprocesses ({clean(report.forkserver_warning)})",
            file=sys.stderr,
        )
    if report.pruning_warning and not options.quiet:
        print(
            f"targeted-mutation-python: observation-based pruning disabled ({clean(report.pruning_warning)})",
            file=sys.stderr,
        )
    if report.checkpoint_reset and not options.quiet:
        print(
            f"targeted-mutation-python: checkpoint identity changed; reset {clean(str(options.checkpoint))}",
            file=sys.stderr,
        )
    if previous:
        report.results = [
            replace(
                result,
                suppression=result.suppression
                or (
                    f"baseline: {previous[result.edit.id]}"
                    if previous[result.edit.id]
                    else "baseline"
                ),
            )
            if result.edit.id in previous and result.status in GAPS
            else result
            for result in report.results
        ]
    if options.write_baseline and report.exit_code != 3:
        existing_reasons = dict(previous)
        if options.write_baseline.exists():
            for fid, reason in load_baseline(options.write_baseline).items():
                if reason:
                    existing_reasons[fid] = reason
        by_id: dict[str, dict] = {}
        for result in report.results:
            if result.status in GAPS and not result.edit.ignore:
                edit = result.edit
                by_id.setdefault(
                    edit.id,
                    {
                        "id": edit.id,
                        "path": edit.path,
                        "line": edit.line,
                        "rule": edit.rule,
                        "expression": edit.expression,
                        "mutation": edit.replacement,
                        "reason": existing_reasons.get(edit.id, ""),
                    },
                )
        findings = [by_id[fid] for fid in sorted(by_id)]
        atomic_text(
            options.write_baseline,
            json.dumps({"schema": 2, "findings": findings}, indent=2) + "\n",
        )
    content = render(report, options.format, root, options.show_unreached)
    if options.output:
        atomic_text(options.output, content + "\n")
    else:
        print(content)
    return report.exit_code


def _terminate(_signal, _frame):
    raise KeyboardInterrupt


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments in (["version"], ["--version"]):
        print(_version())
        return 0
    if not arguments or arguments in (["--help"], ["-h"]):
        print(
            "Usage: targeted-mutation-python {analyze,version}\n"
            "Run targeted-mutation-python analyze --help for analysis options."
        )
        return 0
    if arguments.pop(0) != "analyze":
        print("targeted-mutation-python: expected analyze or version", file=sys.stderr)
        return 1
    if os.name != "posix":
        print(
            "targeted-mutation-python requires a POSIX process runner", file=sys.stderr
        )
        return 1
    previous_signal = None
    try:
        if (
            __import__("threading").current_thread()
            is __import__("threading").main_thread()
        ):
            previous_signal = signal.signal(signal.SIGTERM, _terminate)
        return run_analyze(arguments)
    except SystemExit as exit:
        return 1 if exit.code else 0
    except BrokenPipeError:
        return 1
    except KeyboardInterrupt:
        print("targeted-mutation-python: analysis interrupted", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, OSError, SyntaxError) as error:
        print(f"targeted-mutation-python: {clean(str(error))}", file=sys.stderr)
        return 1
    finally:
        if previous_signal is not None:
            signal.signal(signal.SIGTERM, previous_signal)
