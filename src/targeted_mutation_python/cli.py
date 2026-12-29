"""Command line for local and CI mutation campaigns."""

from __future__ import annotations

import argparse
import difflib

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None
import ast
import contextvars
import json
import math
import os
import re
import signal
import sys
import tempfile
import textwrap
from dataclasses import replace
from pathlib import Path

from ._version import tool_version as _version
from .campaign import (
    GAPS,
    INCOMPLETE,
    NO_ID_MATCH,
    BaselineError,
    Campaign,
    Options,
    Report,
    format_duration,
    load_killed_entries,
)
from .config_file import ProjectConfig
from .config_file import load as load_project_config
from .discovery import KNOWN_RULE_FILTERS, KNOWN_RULES, PROFILE_RULES, safe_ast_dump
from .forkserver import supported as forkserver_supported
from .report import (
    clean,
    render,
    render_baseline_error_markdown,
    render_baseline_error_sarif,
    render_explain,
    render_todo_tests,
)
from .scope import parse_line_selector, select


def _silence_broken_stdout() -> None:
    """Redirect stdout to /dev/null after BrokenPipeError to avoid shutdown noise."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, sys.stdout.fileno())
        finally:
            os.close(devnull)
    except (OSError, ValueError, AttributeError):
        pass


_DEFAULT_PROG = "targeted-mutation-python"
_CURRENT_PROG: contextvars.ContextVar[str] = contextvars.ContextVar(
    "tmt_cli_prog", default=_DEFAULT_PROG
)
_KNOWN_CLI_PROGS = frozenset(
    {"tmtpy", "targeted-mutation", "targeted-mutation-python"}
)
_ANALYZE_POSITIONAL_FLAG_HINTS = {
    flag: "pass target files or directories as positional arguments [paths ...]"
    for flag in (
        "--target",
        "--targets",
        "--source",
        "--sources",
        "--src",
        "--file",
        "--files",
        "--path",
        "--paths",
    )
}


def _resolve_prog(prog: str | None = None, *, argv_supplied: bool = False) -> str:
    if prog:
        return prog
    if argv_supplied:
        return _DEFAULT_PROG
    raw = sys.argv[0] if sys.argv else ""
    name = os.path.basename(raw)
    if name.lower().endswith(".exe"):
        name = name[:-4]
    if name in _KNOWN_CLI_PROGS:
        return name
    return _DEFAULT_PROG


class _TmtArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, positional_flag_hints: dict[str, str] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._positional_flag_hints = dict(positional_flag_hints or {})

    def _print_message(self, message: str, file=None) -> None:
        if not message:
            return
        if file is None:
            file = sys.stderr
        if file is None:
            return
        file.write(message)
        file.flush()

    def error(self, message: str):
        if message.startswith("unrecognized arguments:"):
            unknown_tokens = message.split(":", 1)[1].strip().split()
            option_names = sorted(
                opt
                for action in self._actions
                for opt in action.option_strings
                if opt.startswith("--")
            )
            hints: list[str] = []
            seen_flags: set[str] = set()
            for tok in unknown_tokens:
                flag = tok.split("=", 1)[0]
                if flag.startswith("-") and flag not in seen_flags:
                    seen_flags.add(flag)
                    if flag in self._positional_flag_hints:
                        hints.append(
                            f"{self._positional_flag_hints[flag]} instead of {flag!r}"
                        )
                        continue
                    match = difflib.get_close_matches(flag, option_names, n=1, cutoff=0.6)
                    if match:
                        hints.append(f"Did you mean {match[0]!r} for {flag!r}?")
            if hints:
                message = f"{message} ({'; '.join(hints)})"
        super().error(message)


def _non_empty_cli_path(flag: str):
    def parse(value: str) -> Path:
        if not value.strip():
            raise argparse.ArgumentTypeError(f"{flag} must not be empty")
        return Path(value)

    return parse


def _profile_help() -> str:
    """Describe the profiles and list the rules that --rule and --exclude-rule accept."""

    def names(rules) -> str:
        return textwrap.fill(
            ", ".join(sorted(rules)),
            78,
            initial_indent="    ",
            subsequent_indent="    ",
            break_on_hyphens=False,
        )

    targeted = PROFILE_RULES["targeted"]
    return "\n".join(
        (
            "profiles (--mutators):",
            "  targeted      comparisons with observed thresholds, plus realistic edits of",
            "                logic, arithmetic, min/max, ordering, slices, None checks and",
            "                exceptions, run only where the tests evaluated the expression",
            "  full          everything in targeted, plus literals, return values, deleted",
            "                statements, constant conditions and further operator swaps",
            "  source-only   the full catalogue without thresholds, by editing source copies",
            "  conventional  only the boundary and negation of standalone comparisons",
            "",
            "comparisons only, with observed thresholds:",
            "  --rule comparison-operator --rule comparison-threshold --rule comparison-margin",
            "",
            "rules in targeted and full:",
            names(targeted),
            "rules only in full:",
            names(PROFILE_RULES["full"] - targeted),
            "with --since and --undo-changes:",
            names({"git-revert"}),
        )
    )


def analysis_parser(prog: str | None = None):
    base_prog = prog or _CURRENT_PROG.get()
    sub_prog = base_prog if base_prog.endswith(" analyze") else f"{base_prog} analyze"
    parser = _TmtArgumentParser(
        prog=sub_prog,
        allow_abbrev=False,
        positional_flag_hints=_ANALYZE_POSITIONAL_FLAG_HINTS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_profile_help(),
    )
    parser.add_argument(
        "paths", nargs="*", help="Python files or directories relative to the project"
    )
    parser.add_argument(
        "--root",
        type=_non_empty_cli_path("--root"),
        default=Path.cwd(),
        help="pytest project directory",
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
    parser.add_argument(
        "--rule",
        action="append",
        default=[],
        metavar="RULE",
        help="run only the mutations of this rule (repeatable; see the rules below)",
    )
    parser.add_argument(
        "--exclude-rule",
        action="append",
        default=[],
        metavar="RULE",
        help="leave out the mutations of this rule, after --rule (repeatable)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--mutators",
        choices=["targeted", "full", "source-only", "conventional"],
        help="which mutations to run (default: targeted; see the profiles below)",
    )
    group.add_argument(
        "--full",
        dest="mutators",
        action="store_const",
        const="full",
        help="same as --mutators full",
    )
    group.add_argument(
        "--source-only",
        dest="mutators",
        action="store_const",
        const="source-only",
        help="same as --mutators source-only",
    )
    group.add_argument(
        "--conventional",
        dest="mutators",
        action="store_const",
        const="conventional",
        help="same as --mutators conventional",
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
        "--baseline-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="baseline pytest timeout in seconds (default: --timeout if set, else 300)",
    )
    parser.add_argument(
        "--kill-grace",
        type=float,
        default=2.0,
        metavar="SECONDS",
        help="seconds to wait after SIGTERM before SIGKILL on timeout (default: 2.0)",
    )
    parser.add_argument(
        "--after-abnormal-exit",
        default=None,
        metavar="COMMAND",
        help="shell command to run after a timed-out or crashed trial (e.g. to reap containers)",
    )
    parser.add_argument(
        "--after-failed-trial",
        default=None,
        metavar="COMMAND",
        help="shell command to run after any failed, timed-out, or crashed trial (e.g. to reset shared DB state)",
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
        "--format",
        choices=["text", "json", "jsonl", "sarif", "markdown"],
        default="text",
    )
    parser.add_argument(
        "--markdown-summary",
        action="store_true",
        help="render compact PR-friendly Markdown using collapsible <details> sections",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--emit-todos",
        type=Path,
        metavar="FILE",
        help="create a new pytest TODO skeleton file for unreported gaps (refuses to overwrite existing files)",
    )
    parser.add_argument(
        "--baseline-log",
        type=Path,
        help="write the full baseline pytest log to this file",
    )
    parser.add_argument(
        "--baseline", type=Path, help="suppress previously recorded finding IDs"
    )
    parser.add_argument(
        "--skip-killed-from",
        action="append",
        default=[],
        type=_non_empty_cli_path("--skip-killed-from"),
        metavar="FILE",
        help="skip mutation IDs already killed in a prior JSON or JSONL report (repeatable)",
    )
    parser.add_argument(
        "--sample-prior-killed",
        type=int,
        default=0,
        metavar="N",
        help="deterministically re-run up to N mutations skipped by --skip-killed-from",
    )
    parser.add_argument(
        "--ignore-likely-equivalent",
        action="store_true",
        help="do not fail with exit code 2 solely for gaps annotated as likely-equivalent (never ignores weakened-test)",
    )
    parser.add_argument(
        "--write-baseline", type=Path, help="write finding IDs to a versioned JSON file"
    )
    parser.add_argument(
        "--replace-baseline",
        action="store_true",
        help="replace the entire baseline file instead of preserving out-of-scope entries",
    )
    parser.add_argument(
        "--fail-on-empty",
        action="store_true",
        help="exit with code 1 when no sites, candidates, or reached mutations are evaluated",
    )
    parser.add_argument(
        "--fail-on-gaps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="exit with code 2 when unsuppressed gaps remain (default); --no-fail-on-gaps "
        "exits 0 instead, while errors (1) and incomplete runs (3) still fail",
    )
    parser.add_argument(
        "--trace-subprocesses",
        action="store_true",
        help="inject a temporary sitecustomize hook to observe mutation activation inside Python subprocesses",
    )
    parser.add_argument(
        "--timeout-as-killed",
        action="store_true",
        help="treat trials that time out after activating the mutation as killed instead of incomplete",
    )
    parser.add_argument(
        "--id",
        dest="only_ids",
        action="append",
        default=[],
        metavar="ID",
        help="evaluate only the specified mutation ID(s) (repeatable)",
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
        help="ignore tmt.toml and [tool.tmt] in pyproject.toml",
    )
    parser.set_defaults(pytest_args=[])
    return parser


def _cli_has_flag(cli_args: list[str], *flags: str) -> bool:
    for token in cli_args:
        for flag in flags:
            if token == flag or (flag.startswith("--") and token.startswith(flag + "=")):
                return True
            if flag == "-j" and token.startswith("-") and not token.startswith("--") and len(token) > 2:
                # Handle attached short values (-j3) and bundled short flags (-qj3, -qj).
                rest = token[1:].lstrip("q")
                if rest.startswith("j"):
                    return True
            if flag == "-q" and token.startswith("-") and not token.startswith("--") and len(token) > 2:
                # Handle bundled short flags starting with q (e.g., -qj3).
                if token[1] == "q":
                    return True
    return False


def _parse_hook_command(section_name: str, key: str, value: object) -> str | tuple[str, ...]:
    if isinstance(value, str):
        if not value.strip() or "\x00" in value:
            raise ValueError(
                f"{section_name}.{key} must be a non-empty string without NUL bytes"
            )
        return value
    if (
        isinstance(value, list)
        and value
        and all(
            isinstance(item, str) and item.strip() and "\x00" not in item
            for item in value
        )
    ):
        return tuple(value)
    raise ValueError(
        f"{section_name}.{key} must be a non-empty string or list of non-empty strings without NUL bytes"
    )


# Config keys map to the CLI flags that override them; each key is also the option's attribute name.
_CONFIG_BOOL_FLAGS = {
    "deterministic": ("--deterministic",),
    "verify_survivors": ("--verify-survivors",),
    "audit": ("--audit",),
    "verify_witnesses": ("--verify-witnesses", "--suggest-assertions"),
    "show_unreached": ("--show-unreached",),
    "quiet": ("-q", "--quiet"),
    "no_weakened_tests": ("--no-weakened-tests",),
    "undo_changes": ("--undo-changes",),
    "checkpoint_reset_on_mismatch": ("--checkpoint-reset-on-mismatch",),
    "fail_on_empty": ("--fail-on-empty",),
    "fail_on_gaps": ("--fail-on-gaps", "--no-fail-on-gaps"),
    "trace_subprocesses": ("--trace-subprocesses",),
    "timeout_as_killed": ("--timeout-as-killed",),
    "ignore_likely_equivalent": ("--ignore-likely-equivalent",),
    "markdown_summary": ("--markdown-summary",),
}
# Positional paths and pytest arguments after -- have no flag; the caller reports their presence.
_CONFIG_LIST_FLAGS = {
    "paths": (),
    "pytest_args": (),
    "exclude": ("--exclude",),
    "copy_exclude": ("--copy-exclude",),
    "copy_include": ("--copy-include",),
    "rule": ("--rule",),
    "exclude_rule": ("--exclude-rule",),
    "test": ("--test",),
    "lines": ("--lines",),
    "skip_killed_from": ("--skip-killed-from",),
}
# An empty path would silently mean the project root or nothing at all. An empty pytest argument
# is legitimate, and lines has its own format check.
_CONFIG_PATH_LISTS = frozenset(
    {"paths", "exclude", "copy_exclude", "copy_include", "test", "skip_killed_from"}
)
_CONFIG_CHOICES = {
    "mutators": ("targeted", "full", "source-only", "conventional"),
    "runner": ("spawn", "forkserver"),
    "format": ("text", "json", "jsonl", "sarif", "markdown"),
}
_CONFIG_SCALAR_FLAGS = {
    "mutators": ("--mutators", "--full", "--source-only", "--conventional"),
    "jobs": ("-j", "--jobs"),
    "sample_prior_killed": ("--sample-prior-killed",),
    "timeout": ("--timeout",),
    "baseline_timeout": ("--baseline-timeout",),
    "kill_grace": ("--kill-grace",),
    "after_abnormal_exit": ("--after-abnormal-exit",),
    "after_failed_trial": ("--after-failed-trial",),
    "runner": ("--runner",),
    "format": ("--format",),
    "baseline": ("--baseline",),
    "baseline_log": ("--baseline-log",),
    "since": ("--since",),
    "shard": ("--shard",),
}
_CONFIG_FLAGS = {**_CONFIG_BOOL_FLAGS, **_CONFIG_LIST_FLAGS, **_CONFIG_SCALAR_FLAGS}
_CONFIG_RUNNER_TABLES = _CONFIG_CHOICES["runner"]


def _config_list_problems(key: str, items: list[str]) -> list[str]:
    """Describe every invalid item of a list-valued configuration key."""
    problems = []
    if any("\x00" in item for item in items):
        problems.append("must not contain NUL bytes")
    if key in _CONFIG_PATH_LISTS and any(not item.strip() for item in items):
        problems.append("must not contain empty strings")
    checked = [item for item in dict.fromkeys(items) if "\x00" not in item]
    if key == "exclude_rule":
        problems.extend(rule_filter_problems(checked))
    if key == "rule":
        problems.extend(rule_filter_problems(checked, KNOWN_RULES))
    if key == "lines":
        for item in checked:
            try:
                parse_line_selector(item)
            except ValueError as error:
                problems.append(str(error))
    return problems


def _parse_config_value(section_name: str, key: str, value: object) -> object:
    """Validate one configuration value and convert it to its option type."""
    name = f"{section_name}.{key}"
    if key in _CONFIG_BOOL_FLAGS:
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
        return value
    if key in _CONFIG_LIST_FLAGS:
        if not isinstance(value, list):
            raise ValueError(f"{name} must be a list of strings")
        problems = [
            f"{name}: {problem}"
            for problem in _config_list_problems(
                key, [item for item in value if isinstance(item, str)]
            )
        ]
        mistyped = ", ".join(
            f"item {position} is {type(item).__name__}"
            for position, item in enumerate(value, 1)
            if not isinstance(item, str)
        )
        if mistyped:
            problems.insert(0, f"{name} must be a list of strings ({mistyped})")
        if problems:
            raise ValueError("; ".join(problems))
        if key == "skip_killed_from":
            return [Path(item) for item in value]
        return list(value)
    if key in _CONFIG_CHOICES:
        if value not in _CONFIG_CHOICES[key]:
            raise ValueError(f"invalid {name}: {value!r}")
        return value
    if key in {"after_abnormal_exit", "after_failed_trial"}:
        return _parse_hook_command(section_name, key, value)
    if key in {"jobs", "sample_prior_killed"}:
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
        if key == "jobs" and value < 1:
            raise ValueError(f"{name} must be positive")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
        return value
    if key in {"timeout", "baseline_timeout", "kill_grace"}:
        if type(value) not in (int, float):
            raise ValueError(f"{name} must be a number")
        try:
            seconds = float(value)
        except OverflowError:
            seconds = math.inf
        if key == "kill_grace":
            if not 0 <= seconds <= 86_400:
                raise ValueError(f"{name} must be between 0 and 86400 seconds")
        elif not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{name} must be positive and finite")
        return seconds
    if not isinstance(value, str):
        kind = "a string path" if key in {"baseline", "baseline_log"} else "a string"
        raise ValueError(f"{name} must be {kind}")
    if not value.strip() or "\x00" in value:
        raise ValueError(f"{name} must be a non-empty string without NUL bytes")
    if key == "shard":
        try:
            _parse_shard(value)
        except ValueError as error:
            raise ValueError(
                f"{name} must use INDEX/COUNT with 0 <= INDEX < COUNT"
            ) from error
    return Path(value) if key in {"baseline", "baseline_log"} else value


def _parse_config(
    config: dict, section: str = "[tool.tmt]", source: str = "pyproject.toml"
) -> dict[str, dict[str, object]]:
    """Validate the whole configuration section, keyed by runner name ("" for the shared table).

    Every problem is reported at once, including those in values overridden on the command
    line and in the table of the runner not in use, so a typo cannot stay hidden.
    """
    problems: list[str] = []
    parsed: dict[str, dict[str, object]] = {}
    prefix = section.removesuffix("]")
    tables = [("", section, config)]
    for runner in _CONFIG_RUNNER_TABLES:
        if runner not in config:
            continue
        if isinstance(config[runner], dict):
            tables.append((runner, f"{prefix}.{runner}]", config[runner]))
        else:
            problems.append(f"{prefix}.{runner}] must be a table")
    for runner, section_name, table in tables:
        values = parsed[runner] = {}
        known_keys = set(_CONFIG_FLAGS)
        if runner:
            known_keys.remove("runner")
        else:
            known_keys.update(_CONFIG_RUNNER_TABLES)
        for key, value in table.items():
            if key not in known_keys:
                suggestion = difflib.get_close_matches(
                    key, sorted(known_keys), n=1, cutoff=0.65
                )
                hint = f" — did you mean {suggestion[0]!r}?" if suggestion else ""
                problems.append(f"unknown key {key!r} in {section_name}{hint}")
            elif key in _CONFIG_FLAGS:
                try:
                    values[key] = _parse_config_value(section_name, key, value)
                except ValueError as error:
                    problems.append(str(error))
    if problems:
        raise ValueError(
            f"invalid {source} configuration (version {_version()}): "
            + "; ".join(problems)
        )
    return parsed


def _resolve_config_paths(key: str, value: object, base: Path | None) -> object:
    """Make file-valued settings of a ``tmt.toml`` relative to its directory."""
    if base is None:
        return value
    if key in {"baseline", "baseline_log"}:
        return base / value
    if key == "skip_killed_from":
        return [base / item for item in value]
    return value


def apply_project_config(
    options: argparse.Namespace,
    config: dict | ProjectConfig,
    cli_args: list[str],
    *,
    cli_pytest_args_supplied: bool = False,
) -> None:
    if isinstance(config, dict):
        config = ProjectConfig(config)
    parsed = _parse_config(
        config.values,
        config.section,
        "pyproject.toml" if config.base is None else str(config.path),
    )
    cli_paths_supplied = bool(options.paths)

    def cli_supplied(key: str) -> bool:
        if key == "paths":
            return cli_paths_supplied
        if key == "pytest_args":
            return cli_pytest_args_supplied
        return _cli_has_flag(cli_args, *_CONFIG_FLAGS[key])

    def apply(values: dict[str, object]) -> None:
        for key, value in values.items():
            if not cli_supplied(key):
                setattr(options, key, _resolve_config_paths(key, value, config.base))

    apply(parsed[""])
    fell_back = (
        options.runner == "forkserver"
        and not cli_supplied("runner")
        and not forkserver_supported()
    )
    if fell_back:
        options.runner = "spawn"
    apply(parsed.get(options.runner, {}))
    # The effective runner's table may set quiet, so decide on the notice after applying it.
    if fell_back and not options.quiet:
        print(
            f"targeted-mutation-python: {config.section}.runner = 'forkserver' is "
            "supported on Linux only; falling back to 'spawn'",
            file=sys.stderr,
        )


def _blank_option_problems(options: argparse.Namespace) -> list[str]:
    """Describe blank path and revision options, which would silently widen the scope."""
    problems = [
        f"{'paths' if key == 'paths' else '--' + key.replace('_', '-')} "
        "must not contain empty strings"
        for key in _CONFIG_LIST_FLAGS
        if key in _CONFIG_PATH_LISTS
        and any(not str(item).strip() for item in getattr(options, key))
    ]
    if options.since is not None and not options.since.strip():
        problems.append("--since must be a non-empty string")
    return problems


def _parse_shard(value: str) -> tuple[int, int]:
    index, count = map(int, value.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"shard index out of range: {value!r}")
    return index, count


def write_exclusive_text(path: Path, text: str) -> None:
    """Create a new file atomically and exclusively without overwriting existing files or symlinks."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        pass
    else:
        raise ValueError(f"refusing to overwrite existing path: {path}")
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
            try:
                os.link(temporary, path)
            except FileExistsError as error:
                raise ValueError(
                    f"refusing to overwrite existing path: {path}"
                ) from error
        finally:
            temporary.unlink(missing_ok=True)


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


def rule_filter_problems(
    rules: list[str] | tuple[str, ...], accepted: frozenset[str] = KNOWN_RULE_FILTERS
) -> list[str]:
    """Describe every unknown rule name, with the closest known rule when there is one."""
    known = sorted(accepted)
    problems = []
    for rule in rules:
        if rule in accepted:
            continue
        suggestion = difflib.get_close_matches(rule, known, n=1, cutoff=0.6)
        if suggestion:
            problems.append(f"Unknown rule {rule!r}. Did you mean {suggestion[0]!r}?")
        else:
            problems.append(f"Unknown rule {rule!r}. Valid rules: {', '.join(known)}")
    return problems


def rule_selection_problems(
    rules: list[str], profile: str, undo_changes: bool
) -> list[str]:
    """Describe every --rule that is unknown or that the selected profile never produces."""
    if problems := rule_filter_problems(rules, KNOWN_RULES):
        return problems
    problems = []
    for rule in rules:
        if rule == "git-revert":
            if not undo_changes:
                problems.append("--rule git-revert requires --since and --undo-changes")
        elif rule not in PROFILE_RULES[profile]:
            available = " or ".join(
                f"--mutators {name}"
                for name in ("targeted", "full", "source-only")
                if rule in PROFILE_RULES[name]
            )
            problems.append(
                f"rule {rule!r} is not part of the {profile!r} profile; use {available}"
            )
    return problems


def validate_rule_filters(rules: list[str] | tuple[str, ...]) -> None:
    problems = rule_filter_problems(rules)
    if problems:
        raise ValueError("; ".join(problems))


def validate_test_selectors(root: Path, selectors: tuple[str, ...]) -> None:
    for token in selectors:
        if not token or token.startswith("-"):
            continue
        file_part = token.split("::", 1)[0]
        if file_part:
            candidate = Path(file_part)
            resolved = candidate if candidate.is_absolute() else (root / candidate)
            if not resolved.exists():
                raise ValueError(f"test path does not exist: {file_part}")


def _normalize_expr_whitespace(value: str) -> str:
    """Normalize formatting whitespace in Python expressions while preserving literals and block structure."""
    stripped = value.strip()
    if not stripped:
        return ""
    for mode in ("eval", "exec"):
        try:
            tree = ast.parse(stripped, mode=mode)
            return f"ast:{mode}:{safe_ast_dump(tree)}"
        except SyntaxError:
            continue
    # Fallback for partial multi-line hunks (e.g. git-revert): preserve line and indent structure.
    return value.replace("\r\n", "\n").replace("\r", "\n")


def _baseline_field_matches(key: str, left: object, right: object) -> bool:
    if key in ("expression", "mutation"):
        return isinstance(left, str) and isinstance(right, str) and (
            _normalize_expr_whitespace(left) == _normalize_expr_whitespace(right)
        )
    return left == right


def load_baseline_entries(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or type(data.get("schema")) is not int
        or data.get("schema") not in (1, 2)
        or not isinstance(data.get("findings"), list)
    ):
        raise ValueError(f"invalid baseline file: {path}")
    entries: dict[str, dict] = {}
    for item in data["findings"]:
        if isinstance(item, str):
            if not item:
                raise ValueError(f"invalid baseline file: {path}")
            entries.setdefault(item, {"id": item, "reason": ""})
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
            existing = entries.get(finding_id)
            if existing is None:
                entry = dict(item)
                entry["id"] = finding_id
                entry["reason"] = cleaned
                entries[finding_id] = entry
            else:
                for key in ("path", "rule", "expression", "mutation"):
                    if (
                        key in existing
                        and existing[key] is not None
                        and key in item
                        and item[key] is not None
                        and not _baseline_field_matches(key, existing[key], item[key])
                    ):
                        raise ValueError(
                            f"conflicting duplicate baseline entry for {finding_id} ({key}): {path}"
                        )
                if cleaned:
                    existing["reason"] = cleaned
                for key, val in item.items():
                    if key not in existing or existing[key] is None:
                        existing[key] = val
        else:
            raise ValueError(f"invalid baseline file: {path}")
    return entries


def load_baseline(path: Path) -> dict[str, str]:
    return {
        fid: entry.get("reason", "")
        for fid, entry in load_baseline_entries(path).items()
    }


def _baseline_entry_mismatches(entry: dict, edit) -> list[str]:
    checks = (
        ("path", edit.path),
        ("rule", edit.rule),
        ("expression", edit.expression),
        ("mutation", edit.replacement),
    )
    mismatches: list[str] = []
    for key, expected in checks:
        if (
            key in entry
            and entry[key] is not None
            and not _baseline_field_matches(key, entry[key], expected)
        ):
            mismatches.append(key)
    return mismatches


def apply_baseline(results, entries: dict[str, dict]):
    if not entries:
        return list(results), []
    updated = []
    warnings: list[str] = []
    for result in results:
        entry = entries.get(result.edit.id)
        if entry is None or result.status not in GAPS:
            updated.append(result)
            continue
        mismatches = _baseline_entry_mismatches(entry, result.edit)
        if mismatches:
            fields = ", ".join(mismatches)
            warnings.append(
                f"baseline entry {result.edit.id} at "
                f"{result.edit.path}:{result.edit.line} not applied: "
                f"metadata mismatch ({fields})"
            )
            updated.append(result)
            continue
        reason = entry.get("reason", "")
        updated.append(
            replace(
                result,
                suppression=result.suppression
                or (f"baseline: {reason}" if reason else "baseline"),
            )
        )
    return updated, warnings


def baseline_ids(path):
    return set(load_baseline(path))


def _has_current_evaluation(results) -> bool:
    return any(
        r.status in GAPS | {"killed"} and r.reached_by_current for r in results
    )


def load_killed_ids(
    paths: list[Path], *, root: Path | None = None
) -> frozenset[str]:
    entries, _ = load_killed_entries(paths, root=root)
    return frozenset(fid for _, fid in entries)


def format_progress_line(
    done: int,
    total: int,
    killed: int,
    gaps: int,
    incomplete: int,
    *,
    breakdown: dict[str, int] | None = None,
    eta_seconds: float | None = None,
) -> str:
    eta = (
        f" ETA ~{format_duration(eta_seconds)}"
        if eta_seconds is not None and done < total
        else ""
    )
    if breakdown and breakdown.get("weakened_total", 0) > 0:
        return (
            f"targeted-mutation-python: {done}/{total} evaluated "
            f"(scoped {breakdown['scoped_done']}/{breakdown['scoped_total']}: "
            f"{breakdown['scoped_killed']} killed, {breakdown['scoped_gaps']} gaps, "
            f"{breakdown['scoped_incomplete']} incomplete; "
            f"weakened-test checks {breakdown['weakened_done']}/{breakdown['weakened_total']}: "
            f"{breakdown['weakened_killed']} killed, {breakdown['weakened_gaps']} survived, "
            f"{breakdown['weakened_incomplete']} incomplete){eta}"
        )
    return (
        f"targeted-mutation-python: {done}/{total} evaluated "
        f"({killed} killed, {gaps} gaps, {incomplete} incomplete){eta}"
    )


def run_analyze(arguments):
    parser = analysis_parser()
    pytest_args = []
    cli_pytest_args_supplied = False
    if "--" in arguments:
        split = arguments.index("--")
        pytest_args = arguments[split + 1 :]
        arguments = arguments[:split]
        cli_pytest_args_supplied = True
    options = parser.parse_intermixed_args(arguments)
    if not options.root.is_dir():
        parser.error("--root must be a directory")
    if not options.no_config:
        config = load_project_config(options.root.resolve())
        # A configuration must not be able to hide that it is in use.
        announced = config.base is not None and not options.quiet
        if config.values:
            apply_project_config(
                options,
                config,
                arguments,
                cli_pytest_args_supplied=cli_pytest_args_supplied,
            )
        if announced:
            print(
                f"targeted-mutation-python: using configuration {clean(str(config.path))}",
                file=sys.stderr,
            )
    if problems := _blank_option_problems(options):
        parser.error("; ".join(problems))
    if options.runner == "forkserver" and not forkserver_supported():
        parser.error("--runner forkserver is supported on Linux only")
    if options.jobs < 1 or (
        options.timeout is not None
        and (not math.isfinite(options.timeout) or options.timeout <= 0)
    ):
        parser.error("--jobs and --timeout must be positive")
    if options.sample_prior_killed < 0:
        parser.error("--sample-prior-killed must be non-negative")
    if (
        options.sample_prior_killed > 0
        and not options.skip_killed_from
        and _cli_has_flag(arguments, "--sample-prior-killed")
    ):
        parser.error("--sample-prior-killed requires --skip-killed-from")
    if options.markdown_summary:
        if _cli_has_flag(arguments, "--format") and options.format != "markdown":
            parser.error("--markdown-summary can only be used with --format markdown")
        if options.format == "text":
            options.format = "markdown"
        elif options.format != "markdown":
            parser.error("--markdown-summary can only be used with --format markdown")
    if options.baseline_timeout is not None and (
        not math.isfinite(options.baseline_timeout) or options.baseline_timeout <= 0
    ):
        parser.error("--baseline-timeout must be positive")
    if (
        not math.isfinite(options.kill_grace)
        or options.kill_grace < 0
        or options.kill_grace > 86_400
    ):
        parser.error("--kill-grace must be between 0 and 86400 seconds")
    if isinstance(options.after_abnormal_exit, str) and (
        not options.after_abnormal_exit.strip() or "\x00" in options.after_abnormal_exit
    ):
        parser.error("--after-abnormal-exit must be non-empty and contain no NUL bytes")
    if isinstance(options.after_failed_trial, str) and (
        not options.after_failed_trial.strip() or "\x00" in options.after_failed_trial
    ):
        parser.error("--after-failed-trial must be non-empty and contain no NUL bytes")
    if options.undo_changes and not options.since:
        parser.error("--undo-changes requires --since")
    if options.replace_baseline and not options.write_baseline:
        parser.error("--replace-baseline requires --write-baseline")
    if options.list and (options.checkpoint or options.write_baseline or options.emit_todos):
        parser.error("--list cannot write a checkpoint, baseline, or TODO tests")
    if options.emit_todos is not None:
        try:
            os.lstat(options.emit_todos)
        except FileNotFoundError:
            pass
        else:
            parser.error(f"--emit-todos refuses to overwrite existing path: {options.emit_todos}")
    try:
        validate_rule_filters(options.exclude_rule)
    except ValueError as error:
        parser.error(str(error))
    if problems := rule_selection_problems(
        options.rule, options.mutators, options.undo_changes
    ):
        parser.error("; ".join(problems))
    try:
        index, count = _parse_shard(options.shard)
    except ValueError:
        parser.error("--shard must use INDEX/COUNT with 0 <= INDEX < COUNT")
    lock_files = (
        (
            options.write_baseline.resolve().parent
            / f".{options.write_baseline.resolve().name}.lock",
        )
        if options.write_baseline
        else ()
    )
    skip_killed_paths = (
        ()
        if options.audit
        else tuple(path.resolve() for path in options.skip_killed_from)
    )
    paths = (
        tuple(
            path.resolve()
            for path in (
                options.output,
                options.emit_todos,
                options.checkpoint,
                options.write_baseline,
                options.baseline,
                options.baseline_log,
            )
            if path
        )
        + skip_killed_paths
        + lock_files
    )
    writable = [
        path.resolve()
        for path in (
            options.output,
            options.emit_todos,
            options.checkpoint,
            options.write_baseline,
            options.baseline_log,
        )
        if path
    ]
    writable_set = set(writable)
    if (
        len(writable_set) != len(writable)
        or (
            options.baseline
            and options.baseline.resolve()
            in {
                path.resolve()
                for path in (
                    options.output,
                    options.emit_todos,
                    options.checkpoint,
                    options.baseline_log,
                )
                if path
            }
        )
        or any(path in writable_set for path in skip_killed_paths)
        or any(path in writable_set for path in lock_files)
    ):
        parser.error(
            "report, emit-todos, baseline, baseline-log, skip-killed-from and checkpoint paths must be distinct"
        )
    root = options.root.resolve()
    effective_pytest_args = (
        pytest_args if cli_pytest_args_supplied else options.pytest_args
    )
    test_args = (*options.test, *effective_pytest_args)
    previous_entries: dict[str, dict] = {}
    try:
        if not options.list:
            validate_test_selectors(root, tuple(options.test))
        selection = select(
            root, options.paths, options.lines, options.since, tuple(options.exclude)
        )
        previous_entries = (
            load_baseline_entries(options.baseline) if options.baseline else {}
        )
        effective_skip_killed_paths = (
            () if options.audit else skip_killed_paths
        )

        def _emit_progress(
            done, total, killed, gaps, incomplete, *, breakdown=None, eta_seconds=None
        ):
            print(
                format_progress_line(
                    done,
                    total,
                    killed,
                    gaps,
                    incomplete,
                    breakdown=breakdown,
                    eta_seconds=eta_seconds,
                ),
                file=sys.stderr,
                flush=True,
            )

        def _emit_notice(message: str) -> None:
            print(
                f"targeted-mutation-python: {clean(message)}",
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
                baseline_timeout=options.baseline_timeout,
                kill_grace=options.kill_grace,
                after_abnormal_exit=options.after_abnormal_exit,
                after_failed_trial=options.after_failed_trial,
                deterministic=options.deterministic,
                verify_survivors=options.verify_survivors,
                audit=options.audit,
                test_args=test_args,
                shard=(index, count),
                rules=tuple(options.rule),
                excluded_rules=tuple(options.exclude_rule),
                only_ids=tuple(options.only_ids),
                skip_killed_paths=effective_skip_killed_paths,
                sample_prior_killed=options.sample_prior_killed,
                ignore_likely_equivalent=options.ignore_likely_equivalent,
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
                trace_subprocesses=options.trace_subprocesses,
                timeout_as_killed=options.timeout_as_killed,
                runner=options.runner,
                quiet=options.quiet,
            ),
            progress=_emit_progress,
            notice=_emit_notice,
        )
        report = campaign.list() if options.list else campaign.run()
    except KeyboardInterrupt:
        report = Report(interrupted=True)
    except BaselineError as error:
        for line in error.format_lines():
            print(f"targeted-mutation-python: {line}", file=sys.stderr)
        if options.format == "json":
            _render_and_write_protected(
                lambda err=error: json.dumps(err.to_dict(), indent=2), options.output
            )
        elif options.format == "jsonl":
            _render_and_write_protected(
                lambda err=error: json.dumps(
                    {"schema": 1, "type": "error", **err.to_dict()["error"]}
                ),
                options.output,
            )
        elif options.format == "sarif":
            _render_and_write_protected(
                lambda err=error: render_baseline_error_sarif(err), options.output
            )
        elif options.format == "markdown":
            _render_and_write_protected(
                lambda err=error: render_baseline_error_markdown(err), options.output
            )
        return 1
    report.fail_on_gaps = options.fail_on_gaps
    if report.auto_excluded and not options.quiet:
        skipped = ", ".join(clean(path) for path in report.auto_excluded)
        print(
            f"targeted-mutation-python: skipped Cargo build output in snapshot: {skipped} "
            "(override with --copy-include)",
            file=sys.stderr,
        )
    if report.checkpoint_reset and not options.quiet:
        print(
            f"targeted-mutation-python: checkpoint identity changed; reset {clean(str(options.checkpoint))}",
            file=sys.stderr,
        )
    if report.list_note and not options.quiet:
        print(
            f"targeted-mutation-python: {clean(report.list_note)}",
            file=sys.stderr,
        )
    if getattr(report, "weakened_note", None) and not options.quiet:
        print(
            f"targeted-mutation-python: {clean(report.weakened_note)}",
            file=sys.stderr,
        )
    if report.ignore_warnings and not options.quiet:
        for warning in report.ignore_warnings:
            print(
                f"targeted-mutation-python: warning: {clean(warning)}",
                file=sys.stderr,
            )
    if report.prior_warnings and not options.quiet:
        for warning in report.prior_warnings:
            print(
                f"targeted-mutation-python: warning: {clean(warning)}",
                file=sys.stderr,
            )
    if report.suppressed_killed and not options.quiet:
        example_list = [
            f"{clean(r.edit.path)}:{r.edit.line} [{clean(r.edit.rule)}]"
            for r in report.results
            if r.status == "killed" and r.edit.ignore
        ]
        shown = ", ".join(example_list[:3])
        if len(example_list) > 3:
            shown = f"{shown}, +{len(example_list) - 3} more"
        print(
            f"targeted-mutation-python: warning: inline tmt:ignore matched "
            f"{report.suppressed_killed} killed mutation(s) ({shown}) — "
            "consider narrowing with # tmt:ignore[rule:mutation]",
            file=sys.stderr,
        )
    if report.forced_kills and not options.quiet:
        print(
            f"targeted-mutation-python: {report.forced_kills} timed-out trial(s) did not exit "
            f"within --kill-grace {options.kill_grace:g}s and were terminated with SIGKILL",
            file=sys.stderr,
        )
    if report.hook_warnings and not options.quiet:
        for warning in report.hook_warnings:
            print(
                f"targeted-mutation-python: warning: {clean(warning)}",
                file=sys.stderr,
            )
    if report.interrupted:
        total_count = getattr(report, "dispatched_total", 0) or len(report.results)
        evaluated_count = (
            getattr(report, "dispatched_evaluated", 0)
            if getattr(report, "dispatched_total", 0)
            else sum(1 for r in report.results if r.status != "not-evaluated")
        )
        resume_hint = (
            "; rerun with the same --checkpoint to resume remaining mutations"
            if options.checkpoint
            else ""
        )
        print(
            f"targeted-mutation-python: analysis interrupted "
            f"({evaluated_count}/{total_count} evaluated){resume_hint}",
            file=sys.stderr,
        )
    if previous_entries:
        report.results, baseline_warnings = apply_baseline(
            report.results, previous_entries
        )
        if baseline_warnings and not options.quiet:
            for warning in baseline_warnings:
                print(
                    f"targeted-mutation-python: warning: {clean(warning)}",
                    file=sys.stderr,
                )
    if (
        options.fail_on_empty
        and not options.list
        and report.exit_code == 0
        and not report.has_remaining_gaps  # --no-fail-on-gaps exits 0 despite findings
    ):
        evaluated = _has_current_evaluation(report.results)
        if not report.results or not evaluated:
            reason = (
                report.empty_reason
                or (
                    "no mutations were reached by the selected tests"
                    if report.results
                    else "no candidates matched the selected scope"
                )
            )
            report.empty_reason = reason
            report.exit_code_override = 1
            if not options.quiet:
                print(
                    f"targeted-mutation-python: --fail-on-empty triggered: {clean(reason)}",
                    file=sys.stderr,
                )
    if report.empty_reason == NO_ID_MATCH:
        # A stale or mistyped ID must not look like a passing re-check.
        print(f"targeted-mutation-python: error: {NO_ID_MATCH}", file=sys.stderr)
    if options.write_baseline and report.exit_code not in {1, 3, 130}:
        baseline_dest = options.write_baseline
        baseline_dest.parent.mkdir(parents=True, exist_ok=True)
        lock_path = baseline_dest.parent / f".{baseline_dest.name}.lock"
        with lock_path.open("a+b") as lock_handle:
            if fcntl is not None:
                fcntl.flock(lock_handle, fcntl.LOCK_EX)
            try:
                existing_entries: dict[str, dict] = {}
                if baseline_dest.exists():
                    existing_entries = load_baseline_entries(baseline_dest)

                def _matched_reason(edit) -> str:
                    for source in (existing_entries, previous_entries):
                        entry = source.get(edit.id)
                        if (
                            entry is not None
                            and entry.get("reason")
                            and not _baseline_entry_mismatches(entry, edit)
                        ):
                            return entry["reason"]
                    return ""

                evaluated_results = [
                    r for r in report.results if r.status in GAPS | {"killed"}
                ]
                if (
                    not evaluated_results
                    and existing_entries
                    and not options.replace_baseline
                ):
                    if not options.quiet:
                        print(
                            f"targeted-mutation-python: preserved existing baseline "
                            f"{clean(str(baseline_dest))} ({len(existing_entries)} findings) "
                            "because no candidates were evaluated (pass --replace-baseline to overwrite)",
                            file=sys.stderr,
                        )
                else:
                    evaluated_ids = {result.edit.id for result in evaluated_results}
                    by_id: dict[str, dict] = {}
                    if not options.replace_baseline:
                        for fid, entry in existing_entries.items():
                            if fid not in evaluated_ids:
                                by_id[fid] = dict(entry)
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
                                    "reason": _matched_reason(edit),
                                },
                            )
                    findings = [by_id[fid] for fid in sorted(by_id)]
                    removed = sum(1 for fid in existing_entries if fid not in by_id)
                    preserved = sum(
                        1
                        for fid in existing_entries
                        if fid in by_id and fid not in evaluated_ids
                    )
                    atomic_text(
                        baseline_dest,
                        json.dumps({"schema": 2, "findings": findings}, indent=2) + "\n",
                    )
                    if not options.quiet and (removed or preserved):
                        print(
                            f"targeted-mutation-python: wrote {clean(str(baseline_dest))} "
                            f"({len(findings)} findings, {removed} removed, {preserved} preserved)",
                            file=sys.stderr,
                        )
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_handle, fcntl.LOCK_UN)
    elif options.write_baseline and not options.quiet:
        if report.exit_code == 130:
            reason = "the analysis was interrupted"
        elif report.exit_code == 3:
            incomplete = sum(r.status in INCOMPLETE for r in report.results)
            reason = f"{incomplete} finding(s) are incomplete"
        else:
            reason = report.empty_reason or f"exit code {report.exit_code}"
        print(
            f"targeted-mutation-python: did not write baseline "
            f"{clean(str(options.write_baseline))}: {clean(reason)}",
            file=sys.stderr,
        )
    if options.emit_todos and report.exit_code not in {1, 3, 130}:
        todo_content, gap_count = render_todo_tests(report)
        if gap_count == 0:
            if not options.quiet:
                print(
                    f"targeted-mutation-python: no unreported gaps; skipped creating {clean(str(options.emit_todos))}",
                    file=sys.stderr,
                )
        else:
            write_exclusive_text(options.emit_todos, todo_content)
            if not options.quiet:
                print(
                    f"targeted-mutation-python: wrote {gap_count} TODO test(s) to {clean(str(options.emit_todos))}",
                    file=sys.stderr,
                )
    _render_and_write_protected(
        lambda: render(
            report,
            options.format,
            root,
            options.show_unreached,
            show_selected=bool(options.only_ids),
            markdown_summary=options.markdown_summary,
        ),
        options.output,
    )
    return report.exit_code


def _render_and_write_protected(render_fn, output: Path | None) -> None:
    """Render, write, and flush report output while shielding from SIGTERM."""
    previous_sigterm = None
    in_main_thread = (
        __import__("threading").current_thread()
        is __import__("threading").main_thread()
    )
    try:
        if in_main_thread:
            previous_sigterm = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        content = render_fn()
        if output:
            atomic_text(output, content + "\n")
        else:
            print(content, flush=True)
    finally:
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)


def _write_report_protected(content: str, output: Path | None) -> None:
    """Write and flush report output while shielding from duplicate SIGTERM."""
    _render_and_write_protected(lambda: content, output)


_sigterm = {"received": False}


def _terminate(_signal, _frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _sigterm["received"] = True
    raise KeyboardInterrupt


def explain_parser(prog: str | None = None):
    base_prog = prog or _CURRENT_PROG.get()
    sub_prog = base_prog if base_prog.endswith(" explain") else f"{base_prog} explain"
    parser = _TmtArgumentParser(
        prog=sub_prog, allow_abbrev=False
    )
    parser.add_argument(
        "id",
        help="mutation ID (full ID or unique prefix) or location (path:line[:col]) to explain",
    )
    parser.add_argument(
        "--from",
        dest="from_file",
        type=Path,
        default=None,
        metavar="FILE",
        help="JSON or JSONL report file (reads piped stdin if omitted)",
    )
    return parser


def _validate_result_entry(item: object, source_label: str) -> dict:
    if (
        not isinstance(item, dict)
        or not isinstance(item.get("id"), str)
        or not item["id"].strip()
        or not isinstance(item.get("status"), str)
        or not item["status"].strip()
    ):
        raise ValueError(f"invalid report entry in {source_label}")
    return item


def load_report_results(raw: str, source_label: str) -> list[dict]:
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"empty report input: {source_label}")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("results"), list):
        return [_validate_result_entry(item, source_label) for item in parsed["results"]]
    if (
        isinstance(parsed, dict)
        and "type" not in parsed
        and ("id" in parsed or "status" in parsed)
    ):
        return [_validate_result_entry(parsed, source_label)]
    entries = []
    saw_row = False
    for lineno, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"invalid JSON/JSONL report input: {source_label}:{lineno}"
            ) from error
        row_type = row.get("type") if isinstance(row, dict) else None
        if (
            not isinstance(row, dict)
            or not isinstance(row_type, str)
            or row_type not in {"result", "summary", "error"}
        ):
            raise ValueError(f"invalid JSONL row in {source_label}:{lineno}")
        saw_row = True
        if row_type == "result":
            entries.append(_validate_result_entry(row, f"{source_label}:{lineno}"))
    if not saw_row:
        raise ValueError(f"invalid report input: {source_label}")
    return entries


def _normalize_location_path(value: str) -> str:
    normalized = value.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _format_explain_candidate(entry: dict) -> str:
    fid = str(entry.get("id", ""))[:16]
    rule = str(entry.get("rule", "?"))
    path = str(entry.get("path", "?"))
    line = entry.get("line", "?")
    col = entry.get("column", "?")
    status = str(entry.get("status", "?"))
    return f"{fid} ({rule} @ {path}:{line}:{col}, {status})"


def resolve_explain_entry(entries: list[dict], query: str) -> dict:
    needle = query.strip()
    if not needle:
        raise ValueError("mutation ID or location must be non-empty")
    exact = [entry for entry in entries if entry.get("id") == needle]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"multiple entries matched exact id {needle!r}")
    prefix = [
        entry
        for entry in entries
        if isinstance(entry.get("id"), str) and entry["id"].startswith(needle)
    ]
    if len(prefix) == 1:
        return prefix[0]
    if len(prefix) > 1:
        sample = ", ".join(_format_explain_candidate(e) for e in prefix[:5])
        suffix = f", +{len(prefix) - 5} more" if len(prefix) > 5 else ""
        raise ValueError(
            f"ambiguous mutation ID prefix {needle!r}; matched {len(prefix)} entries ({sample}{suffix})"
        )
    loc_match = re.fullmatch(r"(.+):(\d+):(\d+)", needle)
    if loc_match is not None:
        raw_path, line_str, col_str = loc_match.groups()
    else:
        loc_match = re.fullmatch(r"(.+):(\d+)", needle)
        raw_path, line_str, col_str = (
            (*loc_match.groups(), None) if loc_match is not None else (None, None, None)
        )
    if raw_path is not None and line_str is not None:
        target_path = _normalize_location_path(raw_path)
        target_line = int(line_str)
        target_col = int(col_str) if col_str is not None else None
        located = [
            entry
            for entry in entries
            if isinstance(entry.get("path"), str)
            and _normalize_location_path(entry["path"]) == target_path
            and entry.get("line") == target_line
            and (target_col is None or entry.get("column") == target_col)
        ]
        if len(located) == 1:
            return located[0]
        if len(located) > 1:
            gaps = [
                entry
                for entry in located
                if entry.get("status") in GAPS and not entry.get("suppression")
            ]
            preferred = gaps or [
                entry for entry in located if entry.get("status") != "killed"
            ]
            if len(preferred) == 1:
                return preferred[0]
            sample = ", ".join(_format_explain_candidate(e) for e in located[:5])
            suffix = f", +{len(located) - 5} more" if len(located) > 5 else ""
            raise ValueError(
                f"ambiguous location {needle!r}; matched {len(located)} entries ({sample}{suffix})"
            )
    raise ValueError(f"no mutation matched ID or location {needle!r}")


def run_explain(arguments: list[str]) -> int:
    parser = explain_parser()
    options = parser.parse_args(arguments)
    if options.from_file is not None:
        raw = options.from_file.read_text(encoding="utf-8")
        source_label = str(options.from_file)
    else:
        if sys.stdin.isatty():
            parser.error(
                "provide --from FILE or pipe a JSON/JSONL report on stdin"
            )
        raw = sys.stdin.read()
        source_label = "<stdin>"
    entries = load_report_results(raw, source_label)
    entry = resolve_explain_entry(entries, options.id)
    print(render_explain(entry), flush=True)
    return 0


def console_main():
    """Entry point for the installed scripts and ``python -m``.

    After SIGTERM interrupts a run, keep ignoring SIGTERM until the process
    exits: a repeated signal during interpreter shutdown would otherwise
    replace exit code 130 with death by signal. Library callers of main() get
    their previous handler back.
    """
    return main(keep_sigterm_ignored=True)


def main(argv=None, *, keep_sigterm_ignored=False, prog: str | None = None):
    argv_supplied = argv is not None
    cli_prog = _resolve_prog(prog, argv_supplied=argv_supplied)
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if arguments in (["version"], ["--version"]):
            print(_version(), flush=True)
            return 0
        if not arguments or arguments in (["--help"], ["-h"]):
            print(
                f"Usage: {cli_prog} {{analyze,explain,version}}\n"
                f"Run {cli_prog} analyze --help for analysis options.\n"
                f"Run {cli_prog} explain --help for explain options.",
                flush=True,
            )
            return 0
    except BrokenPipeError:
        _silence_broken_stdout()
        return 1
    command = arguments.pop(0)
    prog_token = _CURRENT_PROG.set(cli_prog)
    try:
        if command == "explain":
            try:
                return run_explain(arguments)
            except SystemExit as exit:
                if not exit.code:
                    try:
                        sys.stdout.flush()
                    except BrokenPipeError:
                        _silence_broken_stdout()
                        return 1
                return 1 if exit.code else 0
            except BrokenPipeError:
                _silence_broken_stdout()
                return 1
            except (ValueError, OSError) as error:
                print(f"{cli_prog}: {clean(str(error))}", file=sys.stderr)
                return 1
        if command != "analyze":
            print(
                f"{cli_prog}: expected analyze, explain, or version",
                file=sys.stderr,
            )
            return 1
        if os.name != "posix":
            print(
                f"{cli_prog} requires a POSIX process runner", file=sys.stderr
            )
            return 1
        previous_signal = None
        try:
            if (
                __import__("threading").current_thread()
                is __import__("threading").main_thread()
            ):
                _sigterm["received"] = False
                previous_signal = signal.signal(signal.SIGTERM, _terminate)
            return run_analyze(arguments)
        except SystemExit as exit:
            if not exit.code:
                try:
                    sys.stdout.flush()
                except BrokenPipeError:
                    _silence_broken_stdout()
                    return 1
            return 1 if exit.code else 0
        except BrokenPipeError:
            _silence_broken_stdout()
            return 1
        except KeyboardInterrupt:
            print(f"{cli_prog}: analysis interrupted", file=sys.stderr)
            return 130
        except (RuntimeError, ValueError, OSError, SyntaxError) as error:
            print(f"{cli_prog}: {clean(str(error))}", file=sys.stderr)
            return 1
        finally:
            if previous_signal is not None and not (
                keep_sigterm_ignored and _sigterm["received"]
            ):
                signal.signal(signal.SIGTERM, previous_signal)
    finally:
        _CURRENT_PROG.reset(prog_token)
