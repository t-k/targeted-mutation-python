"""Private pytest subprocess entry point and observation instrumentation."""

from __future__ import annotations

import ast
import contextvars
import dis
import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import types
import weakref
from pathlib import Path

from .discovery import load_source
from .model import Observation, is_observable_type, stable_id


def pack(value):
    if type(value) is int:
        return ["int", hex(value)]
    if type(value) is bytes:
        return ["bytes", value.hex()]
    return [type(value).__name__, value]


class Taps:
    def __init__(self):
        self.pending = {}
        self.pending_by_site = {}
        self.observations = {}
        self.active = False
        self.instrumented_codes = weakref.WeakValueDictionary()
        self.activated_tests = set()
        self.activated_scopes = set()
        self.activated_globally = False
        self.current_test = None
        self.active_fixture_scope = None
        self.phase = contextvars.ContextVar("phase", default=None)
        self.context = contextvars.ContextVar("test", default=None)
        self.lock = threading.Lock()

    def constant_rhs(self, site, value, literal):
        with self.lock:
            obs = self.observations.get(site)
            if obs is None:
                obs = self.observations[site] = Observation()
            if is_observable_type(type(value)):
                obs.add(value, literal, self.context.get() or self.current_test)
            else:
                obs.unknown = True
        return value

    def left(self, site, value):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.observations.get(site)
            if obs is None:
                obs = self.observations[site] = Observation()
            count = self.pending_by_site.get(site, 0)
            if key in self.pending or count >= 256:
                obs.unknown = True
            if count < 256:
                if is_observable_type(type(value)):
                    if key not in self.pending:
                        self.pending_by_site[site] = count + 1
                    self.pending[key] = value
                else:
                    if key in self.pending:
                        del self.pending[key]
                        self.pending_by_site[site] = max(0, count - 1)
                    obs.unknown = True
        return value

    def right(self, site, value):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.observations[site]
            if key in self.pending:
                left_value = self.pending.pop(key)
                self.pending_by_site[site] = max(
                    0, self.pending_by_site.get(site, 1) - 1
                )
                obs.add(left_value, value, self.context.get() or self.current_test)
            else:
                obs.unknown = True
        return value

    def hit(self):
        with self.lock:
            self.active = True
            node = self.context.get() or self.current_test
            if self.active_fixture_scope is not None:
                self.activated_scopes.add(self.active_fixture_scope)
            if node is not None:
                self.activated_tests.add((node, self.phase.get()))
            else:
                self.activated_globally = True

    def is_activated_for(self, nodeid: str) -> bool:
        with self.lock:
            if self.activated_globally:
                return True
            if any(node == nodeid for node, _ in self.activated_tests):
                return True
            for scope_kind, scope_id in self.activated_scopes:
                if scope_kind == "session":
                    return True
                if scope_kind == "module" and nodeid.startswith(scope_id + "::"):
                    return True
                if scope_kind == "class" and nodeid.startswith(scope_id + "::"):
                    return True
                if scope_kind == "package" and (
                    not scope_id or nodeid.startswith(scope_id + "/")
                ):
                    return True
            return False

    def output(self):
        with self.lock:
            for _, site in self.pending:
                self.observations[site].unknown = True
            return {
                key: {
                    "hits": obs.hits,
                    "unknown": obs.unknown,
                    "integers": obs.integers,
                    "floats": obs.floats,
                    "float_below": obs.float_below,
                    "float_above": obs.float_above,
                    "float_right_below": obs.float_right_below,
                    "float_right_above": obs.float_right_above,
                    "nearest_below": pack(obs.nearest_below),
                    "nearest_above": pack(obs.nearest_above),
                    "samples": {
                        rel: [pack(a), pack(b), test]
                        for rel, (a, b, test) in obs.samples.items()
                    },
                }
                for key, obs in self.observations.items()
            }


def project_location(node):
    return node.lineno, node.col_offset, node.end_lineno, node.end_col_offset


def scalar_literal(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return is_observable_type(type(node.value))
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and (type(node.operand.value) is int or type(node.operand.value) is float)
    )


class Instrument(ast.NodeTransformer):
    def __init__(self, name, observations, target):
        self.name = name
        self.observations = observations
        self.target = target
        self.found = False

    def callback(self, method, *args):
        return ast.Call(
            func=ast.Attribute(
                value=ast.Name(id=self.name, ctx=ast.Load()),
                attr=method,
                ctx=ast.Load(),
            ),
            args=list(args),
            keywords=[],
        )

    def visit_Compare(self, node):
        self.generic_visit(node)
        site = self.observations.get(project_location(node))
        if site is None:
            return node
        left, right = node.left, node.comparators[0]
        if scalar_literal(right):
            node.left = ast.copy_location(
                self.callback("constant_rhs", ast.Constant(site), left, right),
                left,
            )
        else:
            node.left = ast.copy_location(
                self.callback("left", ast.Constant(site), left), left
            )
            node.comparators[0] = ast.copy_location(
                self.callback("right", ast.Constant(site), right), right
            )
        return node

    def visit(self, node):
        replacement = super().visit(node)
        if (
            self.target is not None
            and isinstance(node, ast.expr)
            and project_location(node) == self.target
        ):
            self.found = True
            sequence = ast.Tuple(
                elts=[self.callback("hit"), replacement], ctx=ast.Load()
            )
            return ast.copy_location(
                ast.Subscript(value=sequence, slice=ast.Constant(1), ctx=ast.Load()),
                node,
            )
        return replacement


def expression_span(edit, source):
    outer = ast.parse(edit["replacement"], mode="eval").body
    first_line = edit["line"]
    column = len(source.lines[first_line - 1][: edit["column"] - 1].encode())
    return (
        first_line + outer.lineno - 1,
        outer.col_offset + (column if outer.lineno == 1 else 0),
        first_line + outer.end_lineno - 1,
        outer.end_col_offset + (column if outer.end_lineno == 1 else 0),
    )


SAFE_NON_PYTHON_BINARIES = frozenset(
    {"git", "hg", "svn", "cp", "mv", "rm", "ls", "cat", "diff", "echo", "true", "false"}
)
SAFE_GIT_SUBCOMMANDS = frozenset(
    {"init", "add", "commit", "status", "diff", "rev-parse", "ls-files", "show", "log"}
)


def _is_benign_non_python_popen(audit_args, project_root: Path) -> bool:
    if not audit_args or len(audit_args) < 2:
        return False
    executable, argv = audit_args[0], audit_args[1]
    if not isinstance(argv, (list, tuple)) or not argv:
        return False
    first = argv[0]
    if not isinstance(first, str):
        return False
    exe_str = executable if isinstance(executable, str) else first
    if os.path.sep in exe_str:
        resolved_exe = Path(exe_str).resolve()
    else:
        found = __import__("shutil").which(exe_str)
        if not found:
            return False
        resolved_exe = Path(found).resolve()
    if resolved_exe.is_relative_to(project_root.resolve()):
        return False
    cmd = resolved_exe.name
    if cmd not in SAFE_NON_PYTHON_BINARIES:
        return False
    if cmd == "git":
        args = argv[1:]
        index = 0
        subcommand = None
        while index < len(args):
            token = args[index]
            if not isinstance(token, str):
                return False
            if token == "-C":
                index += 2
                continue
            if token == "-c":
                if index + 1 >= len(args) or not isinstance(args[index + 1], str):
                    return False
                kv = args[index + 1]
                if not kv.startswith(("user.name=", "user.email=")):
                    return False
                index += 2
                continue
            if token.startswith("-"):
                if token in {"--no-pager", "--literal-pathspecs"}:
                    index += 1
                    continue
                return False
            subcommand = token
            break
        if subcommand not in SAFE_GIT_SUBCOMMANDS:
            return False
    return True


def coverage_tracker(root: Path, target_paths: list[str], taps: Taps):
    resolved_map = {str((root / rel).resolve()): rel for rel in target_paths}
    if not resolved_map:
        return None, None, None
    filename_cache = {}
    line_tests: dict[str, dict[int, set[str]]] = {}
    code_lines: dict[str, set[int]] = {}
    module_lines: dict[str, set[int]] = {}
    shared_scope_files: dict[str, set[tuple[str, str]]] = {}

    def lookup(co_filename):
        rel = filename_cache.get(co_filename)
        if rel is None:
            if co_filename in resolved_map:
                rel = resolved_map[co_filename]
            elif co_filename.startswith("<"):
                rel = ""
            else:
                try:
                    rel = resolved_map.get(
                        os.path.realpath(os.path.abspath(co_filename)), ""
                    )
                except OSError:
                    rel = ""
            filename_cache[co_filename] = rel
        return rel

    def record(rel: str, lineno: int, code: types.CodeType):
        node = taps.context.get() or taps.current_test
        if taps.active_fixture_scope is not None:
            shared_scope_files.setdefault(rel, set()).add(taps.active_fixture_scope)
        if code.co_firstlineno:
            code_lines.setdefault(rel, set()).add(code.co_firstlineno)
        if node is None:
            module_lines.setdefault(rel, set()).add(lineno)
            return
        line_tests.setdefault(rel, {}).setdefault(lineno, set()).add(node)

    def dump_coverage():
        return {
            "lines": {
                rel: {str(ln): sorted(nodes) for ln, nodes in mapping.items()}
                for rel, mapping in line_tests.items()
            },
            "code_starts": {
                rel: sorted(starts) for rel, starts in code_lines.items()
            },
            "module_lines": {
                rel: sorted(lines) for rel, lines in module_lines.items()
            },
            "shared_scopes": {
                rel: [list(item) for item in sorted(scopes)]
                for rel, scopes in shared_scope_files.items()
            },
        }

    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None:
        tool_id = next(
            (slot for slot in (4, 3, 2, 1, 0) if monitoring.get_tool(slot) is None),
            None,
        )
        if tool_id is not None:
            events = monitoring.events
            monitoring.use_tool_id(tool_id, "targeted-mutation-coverage")

            def on_start(code, _offset):
                rel = lookup(code.co_filename)
                if not rel:
                    return monitoring.DISABLE
                monitoring.set_local_events(tool_id, code, events.LINE)
                return monitoring.DISABLE

            def on_line(code, lineno):
                rel = lookup(code.co_filename)
                if rel:
                    record(rel, lineno, code)

            monitoring.register_callback(tool_id, events.PY_START, on_start)
            monitoring.register_callback(tool_id, events.LINE, on_line)
            monitoring.set_events(tool_id, events.PY_START)

            def is_active():
                return monitoring.get_tool(tool_id) == "targeted-mutation-coverage"

            def export():
                if monitoring.get_tool(tool_id) == "targeted-mutation-coverage":
                    monitoring.set_events(tool_id, 0)
                    monitoring.free_tool_id(tool_id)
                return dump_coverage()

            return export, None, is_active

    def trace(frame, event, arg):
        if event == "call":
            rel = lookup(frame.f_code.co_filename)
            if not rel:
                return None
            return trace
        if event == "line":
            rel = lookup(frame.f_code.co_filename)
            if rel:
                record(rel, frame.f_lineno, frame.f_code)
        return trace

    threading.settrace(trace)
    sys.settrace(trace)

    def export_trace():
        sys.settrace(None)
        threading.settrace(None)
        return dump_coverage()

    return export_trace, trace, None


def _folded_constant_spans(source_text: str, target: tuple[int, int, int, int]):
    """Return AST spans of constant-foldable ancestors enclosing target.

    Stops at any scope or control-flow boundary so folded constants can never
    attribute execution to an unvisited branch or uncalled function.
    """
    foldable = (
        ast.Tuple,
        ast.List,
        ast.Set,
        ast.UnaryOp,
        ast.BinOp,
        ast.Subscript,
    )
    tree = ast.parse(source_text)
    spans: set[tuple[int, int, int, int]] = set()

    def walk(node, chain):
        if isinstance(node, ast.expr):
            loc = project_location(node)
            if loc == target:
                spans.update(chain)
                return True
            if isinstance(node, ast.Dict):
                # CPython folds constant dict keys into a tuple LOAD_CONST
                # spanning the dict literal for BUILD_CONST_KEY_MAP; values
                # are evaluated separately.
                key_chain = (*chain, loc)
                for key in node.keys:
                    if key is not None and walk(key, key_chain):
                        return True
                for value in node.values:
                    if walk(value, ()):
                        return True
                return False
            next_chain = (*chain, loc) if isinstance(node, foldable) else ()
        else:
            next_chain = ()
        for child in ast.iter_child_nodes(node):
            if walk(child, next_chain):
                return True
        return False

    walk(tree, ())
    return frozenset(spans)


def physical_tracer(root, edit, taps):
    path = (root / edit["path"]).resolve()
    filename = str(path)
    start = edit["line"]
    end = start + edit["replacement"].count("\n")
    is_deletion = (not edit["is_expression"]) and edit["replacement"] == ""
    source = load_source(path, root) if edit["is_expression"] else None
    target = expression_span(edit, source) if source is not None else None
    folded_spans = (
        _folded_constant_spans(source.text, target) if target is not None else frozenset()
    )
    cache = {}
    filename_cache = {}

    def matches_file(co_filename):
        matched = filename_cache.get(co_filename)
        if matched is None:
            if co_filename == filename:
                matched = True
            elif co_filename.startswith("<"):
                matched = False
            else:
                try:
                    matched = os.path.realpath(os.path.abspath(co_filename)) == filename
                except OSError:
                    matched = False
            filename_cache[co_filename] = matched
        return matched

    def offsets(code):
        if code not in cache:
            first, last = target[:2], target[2:]
            matched = {
                ins.offset
                for ins in dis.get_instructions(code)
                if ins.opname not in {"RESUME", "RETURN_GENERATOR", "COPY_FREE_VARS"}
                and ins.positions.lineno is not None
                and ins.positions.col_offset is not None
                and first <= (ins.positions.lineno, ins.positions.col_offset)
                and (ins.positions.end_lineno, ins.positions.end_col_offset) <= last
            }
            if not matched and folded_spans:
                # CPython folds constant tuples/frozensets/arithmetic into a single
                # constant-loading instruction spanning the enclosing expression.
                matched = {
                    ins.offset
                    for ins in dis.get_instructions(code)
                    if ins.opname in {"LOAD_CONST", "RETURN_CONST", "LOAD_SMALL_INT"}
                    and not isinstance(ins.argval, types.CodeType)
                    and ins.positions.lineno is not None
                    and ins.positions.col_offset is not None
                    and (
                        ins.positions.lineno,
                        ins.positions.col_offset,
                        ins.positions.end_lineno,
                        ins.positions.end_col_offset,
                    )
                    in folded_spans
                }
            if not matched:
                # CPython 3.11 folds constant `if`/`while` conditions into a NOP
                # whose source span encloses the folded condition expression.
                matched = {
                    ins.offset
                    for ins in dis.get_instructions(code)
                    if ins.opname == "NOP"
                    and ins.positions.lineno is not None
                    and ins.positions.col_offset is not None
                    and (ins.positions.lineno, ins.positions.col_offset) <= first
                    and last <= (ins.positions.end_lineno, ins.positions.end_col_offset)
                }
            cache[code] = matched
        return cache[code]

    def trace(frame, event, arg):
        if event == "call":
            if not matches_file(frame.f_code.co_filename):
                return None
            if is_deletion:
                taps.hit()
                return None
            if target is not None:
                if not offsets(frame.f_code):
                    return None
                frame.f_trace_lines = False
                frame.f_trace_opcodes = True
            return trace
        if target is None and event == "line" and start <= frame.f_lineno <= end:
            taps.hit()
        elif event == "opcode" and frame.f_lasti in cache[frame.f_code]:
            taps.hit()
        return trace

    def has_position():
        if target is None or any(cache.values()):
            return True

        def walk(code):
            return bool(offsets(code)) or any(
                walk(item)
                for item in code.co_consts
                if isinstance(item, types.CodeType)
            )

        return walk(compile(path.read_bytes(), filename, "exec", dont_inherit=True))

    def install_monitoring():
        monitoring = getattr(sys, "monitoring", None)
        if monitoring is None:
            return None
        tool_id = next(
            (slot for slot in (4, 3, 2, 1, 0) if monitoring.get_tool(slot) is None),
            None,
        )
        if tool_id is None:
            return None
        events = monitoring.events
        monitoring.use_tool_id(tool_id, "targeted-mutation-python")

        def on_start(code, _offset):
            if not matches_file(code.co_filename):
                return monitoring.DISABLE
            if is_deletion:
                taps.hit()
                return None
            if target is not None:
                if not offsets(code):
                    return monitoring.DISABLE
                monitoring.set_local_events(tool_id, code, events.INSTRUCTION)
                return monitoring.DISABLE
            monitoring.set_local_events(tool_id, code, events.LINE)
            return monitoring.DISABLE

        def on_instruction(code, offset):
            if offset in cache.get(code, ()):
                taps.hit()

        def on_line(_code, lineno):
            if start <= lineno <= end:
                taps.hit()

        monitoring.register_callback(tool_id, events.PY_START, on_start)
        if target is not None:
            monitoring.register_callback(tool_id, events.INSTRUCTION, on_instruction)
        elif not is_deletion:
            monitoring.register_callback(tool_id, events.LINE, on_line)
        monitoring.set_events(tool_id, events.PY_START)

        def is_active():
            return monitoring.get_tool(tool_id) == "targeted-mutation-python"

        def cleanup():
            if monitoring.get_tool(tool_id) == "targeted-mutation-python":
                monitoring.set_events(tool_id, 0)
                monitoring.free_tool_id(tool_id)

        return is_active, cleanup

    trace.install_monitoring = install_monitoring
    return trace, has_position


class Loader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path, root, taps, observations, edit):
        super().__init__(fullname, str(path))
        self.taps = taps
        self.source = load_source(path, root)
        self.observations = observations
        self.edit = edit
        self.runtime_name = "_tmt_observe_" + stable_id(self.source.path)
        while self.runtime_name in self.source.text:
            self.runtime_name += "_"

    def exec_module(self, module):
        module.__dict__[self.runtime_name] = self.taps
        super().exec_module(module)

    def get_code(self, fullname):
        text = self.source.text
        target = None
        if self.edit:
            start, end = self.edit["start"], self.edit["end"]
            if text[start:end] != self.edit["expression"]:
                raise ValueError("mutation source does not match snapshot")
            replacement = self.edit["replacement"]
            text = text[:start] + replacement + text[end:]
            if self.edit["is_expression"]:
                target = expression_span(self.edit, self.source)
        tree = ast.parse(text, filename=self.path)
        instrument = Instrument(self.runtime_name, self.observations, target)
        tree = ast.fix_missing_locations(instrument.visit(tree))
        if self.edit and not instrument.found:
            raise ValueError("could not locate replaced expression")
        code = compile(tree, self.path, "exec", dont_inherit=True)
        self.taps.instrumented_codes[id(code)] = code
        return code


class Overlay(importlib.abc.MetaPathFinder):
    def __init__(self, root, taps, observations, edit):
        self.root = root
        self.taps = taps
        self.observations = observations
        self.edit = edit

    def find_spec(self, fullname, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(
            spec.loader, importlib.machinery.SourceFileLoader
        ):
            return spec
        candidate = Path(spec.origin)
        try:
            relative = candidate.relative_to(self.root).as_posix()
        except ValueError:
            return spec
        active = self.edit if self.edit and self.edit["path"] == relative else None
        if relative not in self.observations and active is None:
            return spec
        spec.loader = Loader(
            fullname,
            candidate,
            self.root,
            self.taps,
            self.observations.get(relative, {}),
            active,
        )
        return spec


def remap_paths(root, original):
    updated = []
    for entry in sys.path:
        path = Path(entry).resolve()
        if path.is_relative_to(original) and not path.is_relative_to(
            Path(sys.prefix).resolve()
        ):
            entry = str(root / path.relative_to(original))
        updated.append(entry)
    sys.path[:] = [str(root), str(root / "src"), *updated]


def main():
    startup_hooks = bool({"sitecustomize", "usercustomize"} & sys.modules.keys())
    request_path, response_path = map(Path, sys.argv[1:])
    request = json.loads(request_path.read_text())
    root = Path.cwd()
    remap_paths(root, Path(request["original"]))
    taps = Taps()
    observations = {
        path: {tuple(loc): site for loc, site in sites}
        for path, sites in request.get("observations", {}).items()
    }
    edit = request.get("edit")
    if observations or request["route"] == "overlay":
        overlay = Overlay(
            root, taps, observations, edit if request["route"] == "overlay" else None
        )
        # Keep pytest's assertion rewriting and installed custom import hooks in charge.
        index = sys.meta_path.index(importlib.machinery.PathFinder)
        sys.meta_path[index] = overlay

    spawned = False
    spawned_globally = False
    spawned_tests = set()
    bypassed = False
    observed_paths = {str((root / name).resolve()) for name in observations}
    if request["route"] == "overlay":
        observed_paths.add(str((root / edit["path"]).resolve()))

    def record_spawn():
        nonlocal spawned, spawned_globally
        spawned = True
        node = taps.context.get() or taps.current_test
        if node is None or taps.active_fixture_scope is not None:
            spawned_globally = True
        else:
            spawned_tests.add(node)

    def audit(event, args):
        nonlocal bypassed
        if event == "exec" and observed_paths:
            code = args[0]
            co_name = code.co_filename
            matched = co_name in observed_paths
            if not matched and isinstance(co_name, str) and not co_name.startswith("<"):
                try:
                    matched = (
                        os.path.realpath(os.path.abspath(co_name)) in observed_paths
                    )
                except OSError:
                    matched = False
            if matched and taps.instrumented_codes.get(id(code)) is not code:
                bypassed = True
        if event == "subprocess.Popen":
            if not _is_benign_non_python_popen(args, root):
                record_spawn()
        elif event in {
            "os.fork",
            "os.forkpty",
            "os.posix_spawn",
            "os.system",
            "os.exec",
        }:
            record_spawn()

    sys.addaudithook(audit)

    import pytest

    trace, has_position = None, None
    monitor_check, monitor_cleanup = None, None
    coverage_export = None
    if request["route"] == "physical" and edit:
        trace, has_position = physical_tracer(root, edit, taps)
        installed = trace.install_monitoring()
        if installed is not None:
            monitor_check, monitor_cleanup = installed
        else:
            threading.settrace(trace)
            if sys.version_info < (3, 13):
                sys._getframe().f_trace_opcodes = True
            sys.settrace(trace)
    elif request["route"] == "baseline" and request.get("coverage_paths"):
        coverage_export, trace, monitor_check = coverage_tracker(
            root, request["coverage_paths"], taps
        )

    class Plugin:
        def __init__(self):
            self.collected = ()
            self.started = []
            self.outcomes = []
            self.failure_after_activation = False
            self.tracing_lost = False
            self.first_failure = None

        def _record_failure(self, report, default_when):
            if not getattr(report, "failed", False) or self.first_failure is not None:
                return
            longrepr = getattr(report, "longreprtext", "") or str(
                getattr(report, "longrepr", "") or ""
            )
            limit = 4000
            self.first_failure = {
                "nodeid": getattr(report, "nodeid", "") or "",
                "when": getattr(report, "when", default_when) or default_when,
                "message": longrepr[:limit],
                "truncated": len(longrepr) > limit,
            }

        def pytest_collectreport(self, report):
            self._record_failure(report, "collect")

        def pytest_collection_finish(self, session):
            self.collected = [item.nodeid for item in session.items]

        @pytest.hookimpl(wrapper=True)
        def pytest_fixture_setup(self, fixturedef, request):
            scope = fixturedef.scope
            previous = taps.active_fixture_scope
            if scope != "function":
                nodeid = getattr(request.node, "nodeid", "")
                if scope == "package":
                    scope_id = nodeid.rsplit("/", 1)[0] if "/" in nodeid else ""
                else:
                    scope_id = nodeid
                taps.active_fixture_scope = (scope, scope_id)
            try:
                return (yield)
            finally:
                taps.active_fixture_scope = previous

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_protocol(self, item, nextitem):
            self.started.append(item.nodeid)
            if monitor_check is not None:
                if not monitor_check():
                    self.tracing_lost = True
            elif trace is not None and sys.gettrace() is not trace:
                self.tracing_lost = True
            token = taps.context.set(item.nodeid)
            taps.current_test = item.nodeid
            try:
                return (yield)
            finally:
                taps.current_test = None
                taps.context.reset(token)

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_setup(self, item):
            token = taps.phase.set("setup")
            try:
                return (yield)
            finally:
                taps.phase.reset(token)

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_call(self, item):
            token = taps.phase.set("call")
            try:
                return (yield)
            finally:
                taps.phase.reset(token)

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_teardown(self, item):
            token = taps.phase.set("teardown")
            try:
                return (yield)
            finally:
                taps.phase.reset(token)

        def pytest_runtest_logreport(self, report):
            self.outcomes.append([report.nodeid, report.when, report.outcome])
            self._record_failure(report, "call")
            if report.failed and taps.is_activated_for(report.nodeid):
                self.failure_after_activation = True

    plugin = Plugin()
    coverage = {}
    try:
        status = pytest.main(["-q", *request["args"]], plugins=[plugin])
    finally:
        if monitor_cleanup is not None:
            monitor_cleanup()
        if coverage_export is not None:
            exported = coverage_export()
            coverage = {} if plugin.tracing_lost else exported
    outside = []
    original = Path(request["original"])
    prefix = Path(sys.prefix)
    for key, module in tuple(sys.modules.items()):
        if key == __package__ or key.startswith(__package__ + "."):
            continue
        name = getattr(module, "__file__", None)
        if isinstance(name, str) and os.path.isabs(name):
            candidate = Path(name)
            if (
                candidate.is_relative_to(original)
                and not candidate.is_relative_to(prefix)
                and not candidate.is_relative_to(root)
            ):
                outside.append(name)
    response = {
        "code": int(status),
        "collected": plugin.collected,
        "started": plugin.started,
        "outcomes": plugin.outcomes,
        "active": taps.active,
        "failure_after_activation": plugin.failure_after_activation,
        "first_failure": plugin.first_failure,
        "outside": sorted(set(outside)),
        "observations": taps.output(),
        "startup_hooks": startup_hooks,
        "pytest_origin": str(Path(pytest.__file__).resolve()),
        "spawned": spawned,
        "spawned_globally": spawned_globally,
        "spawned_tests": sorted(spawned_tests),
        "bypassed": bypassed,
        "coverage": coverage,
        "activation_known": (
            taps.active
            or has_position is None
            or (not plugin.tracing_lost and has_position())
        ),
    }
    response_path.write_text(json.dumps(response), encoding="utf-8")
