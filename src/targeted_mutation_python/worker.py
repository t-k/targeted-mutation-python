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
        self.observations = {}
        self.active = False
        self.instrumented_codes = weakref.WeakValueDictionary()
        self.activated_tests = set()
        self.phase = contextvars.ContextVar("phase", default=None)
        self.context = contextvars.ContextVar("test", default=None)
        self.lock = threading.Lock()

    def constant_rhs(self, site, value, literal):
        with self.lock:
            obs = self.observations.get(site)
            if obs is None:
                obs = self.observations[site] = Observation()
            if len(self.pending) < 4096 and is_observable_type(type(value)):
                obs.add(value, literal, self.context.get())
            else:
                obs.unknown = True
        return value

    def left(self, site, value):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.observations.get(site)
            if obs is None:
                obs = self.observations[site] = Observation()
            if key in self.pending or len(self.pending) >= 4096:
                obs.unknown = True
            if len(self.pending) < 4096:
                if is_observable_type(type(value)):
                    self.pending[key] = value
                else:
                    obs.unknown = True
        return value

    def right(self, site, value):
        key = (id(sys._getframe(1)), site)
        with self.lock:
            obs = self.observations[site]
            if key in self.pending:
                obs.add(self.pending.pop(key), value, self.context.get())
            else:
                obs.unknown = True
        return value

    def hit(self):
        self.active = True
        node = self.context.get()
        if node is not None:
            self.activated_tests.add((node, self.phase.get()))

    def output(self):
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


def physical_tracer(root, edit, taps):
    path = root / edit["path"]
    filename = str(path)
    start = edit["line"]
    end = start + edit["replacement"].count("\n")
    target = (
        expression_span(edit, load_source(path, root))
        if edit["is_expression"]
        else None
    )
    cache = {}

    def offsets(code):
        if code not in cache:
            first, last = target[:2], target[2:]
            cache[code] = {
                ins.offset
                for ins in dis.get_instructions(code)
                if ins.opname not in {"RESUME", "RETURN_GENERATOR", "COPY_FREE_VARS"}
                and ins.positions.lineno is not None
                and ins.positions.col_offset is not None
                and first <= (ins.positions.lineno, ins.positions.col_offset)
                and (ins.positions.end_lineno, ins.positions.end_col_offset) <= last
            }
        return cache[code]

    def trace(frame, event, arg):
        if event == "call":
            if frame.f_code.co_filename != filename:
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
    bypassed = False
    observed_paths = {str(root / name) for name in observations}
    if request["route"] == "overlay":
        observed_paths.add(str(root / edit["path"]))

    def audit(event, args):
        nonlocal spawned, bypassed
        if event == "exec" and observed_paths:
            code = args[0]
            if (
                code.co_filename in observed_paths
                and taps.instrumented_codes.get(id(code)) is not code
            ):
                bypassed = True
        if event in {
            "subprocess.Popen",
            "os.fork",
            "os.forkpty",
            "os.posix_spawn",
            "os.system",
            "os.exec",
        }:
            spawned = True

    sys.addaudithook(audit)

    import pytest

    trace, has_position = None, None
    if request["route"] == "physical" and edit:
        trace, has_position = physical_tracer(root, edit, taps)
        threading.settrace(trace)
        # CPython 3.12 selects opcode tracing at installation time.
        sys._getframe().f_trace_opcodes = True
        sys.settrace(trace)

    class Plugin:
        def __init__(self):
            self.collected = ()
            self.started = []
            self.outcomes = []
            self.failure_after_activation = False
            self.tracing_lost = False

        def pytest_collection_finish(self, session):
            self.collected = [item.nodeid for item in session.items]

        @pytest.hookimpl(wrapper=True)
        def pytest_runtest_protocol(self, item, nextitem):
            self.started.append(item.nodeid)
            if trace is not None and sys.gettrace() is not trace:
                self.tracing_lost = True
            token = taps.context.set(item.nodeid)
            try:
                return (yield)
            finally:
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
            if report.failed and any(
                node == report.nodeid for node, _ in taps.activated_tests
            ):
                self.failure_after_activation = True

    plugin = Plugin()
    status = pytest.main(["-q", *request["args"]], plugins=[plugin])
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
        "outside": sorted(set(outside)),
        "observations": taps.output(),
        "startup_hooks": startup_hooks,
        "pytest_origin": str(Path(pytest.__file__).resolve()),
        "spawned": spawned,
        "bypassed": bypassed,
        "activation_known": (
            taps.active or trace is None or (not plugin.tracing_lost and has_position())
        ),
    }
    response_path.write_text(json.dumps(response), encoding="utf-8")
