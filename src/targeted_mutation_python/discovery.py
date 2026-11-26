"""Python AST discovery and precedence-preserving mutation candidates."""

from __future__ import annotations

import ast
import copy
import io
import re
import tokenize
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .model import (
    ORDERED,
    Edit,
    Observation,
    difference_input,
    float_interval,
    interval,
    stable_id,
    step,
)

COMPARE = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.In: "in",
    ast.NotIn: "not in",
    ast.Is: "is",
    ast.IsNot: "is not",
}
COMPARE_TYPES = {op: cls for cls, op in COMPARE.items()}
FLIP = {
    "<": ">=",
    "<=": ">",
    ">": "<=",
    ">=": "<",
    "==": "!=",
    "!=": "==",
    "in": "not in",
    "not in": "in",
    "is": "is not",
    "is not": "is",
}
BOUNDARY = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
BINARY = {
    ast.Add: (ast.Sub,),
    ast.Sub: (ast.Add,),
    ast.Mult: (ast.Div, ast.FloorDiv),
    ast.Div: (ast.Mult, ast.FloorDiv),
    ast.FloorDiv: (ast.Div, ast.Mult),
    ast.Mod: (ast.Mult,),
    ast.Pow: (ast.Mult,),
    ast.BitAnd: (ast.BitOr, ast.BitXor),
    ast.BitOr: (ast.BitAnd, ast.BitXor),
    ast.BitXor: (ast.BitAnd, ast.BitOr),
    ast.LShift: (ast.RShift,),
    ast.RShift: (ast.LShift,),
    ast.MatMult: (ast.Mult,),
}
SUPPRESSION = re.compile(r"^#\s*tmt:ignore(?:\s+(.*))?$")


@dataclass(frozen=True)
class Source:
    path: str
    text: str
    encoding: str
    lines: list[str]
    offsets: list[int]
    raw_text: str
    raw_offsets: list[int]
    newline: str

    def encoded_edit(self, edit: Edit) -> bytes:
        edit.apply(self.text)

        def original_offset(offset):
            index = bisect_right(self.offsets, offset) - 1
            return self.raw_offsets[index] + offset - self.offsets[index]

        first, last = original_offset(edit.start), original_offset(edit.end)
        replacement = edit.replacement.replace("\n", self.newline)
        return (self.raw_text[:first] + replacement + self.raw_text[last:]).encode(
            self.encoding
        )

    def location(self, line: int, byte_column: int) -> tuple[int, int]:
        column = len(self.lines[line - 1].encode()[:byte_column].decode())
        return self.offsets[line - 1] + column, column + 1


def load_source(path: Path, root: Path) -> Source:
    raw = path.read_bytes()
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    raw_text = raw.decode(encoding)
    endings = list(re.finditer(r"\r\n|\r|\n", raw_text))
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    offsets = [0]
    for line in lines[:-1]:
        offsets.append(offsets[-1] + len(line) + 1)
    return Source(
        path.relative_to(root).as_posix(),
        text,
        encoding,
        lines,
        offsets,
        raw_text,
        [0, *(match.end() for match in endings)],
        endings[0][0] if endings else "\n",
    )


@dataclass(frozen=True)
class Site:
    id: str
    source: Source
    node: ast.expr
    start: int
    end: int
    line: int
    column: int
    end_line: int
    end_column: int
    ignore: str | None
    probe: bool
    full: bool
    condition: bool

    @property
    def expression(self) -> str:
        return self.source.text[self.start : self.end]

    def edit(self, rule: str, replacement: str, **fields) -> Edit:
        return Edit(
            stable_id(self.id, rule, replacement),
            self.source.path,
            self.line,
            self.column,
            self.end_line,
            self.end_column,
            self.start,
            self.end,
            self.expression,
            replacement,
            rule,
            ignore=self.ignore,
            **fields,
        )


def suppressions(source: Source) -> dict[int, str]:
    ignored = {}
    for token in tokenize.generate_tokens(io.StringIO(source.text).readline):
        if token.type != tokenize.COMMENT or not (
            match := SUPPRESSION.fullmatch(token.string)
        ):
            continue
        line, column = token.start
        if not source.lines[line - 1][:column].strip():
            while line < len(source.lines) and source.lines[line].lstrip().startswith(
                "#"
            ):
                line += 1
            line += 1
        ignored[line] = (match[1] or "inline directive").strip()
    return ignored


def discover(source: Source, profile: str) -> list[Site]:
    ignored = suppressions(source)
    sites = []
    occurrences: Counter = Counter()

    def visit(
        node: ast.AST, scope: tuple[str, ...], parent: ast.AST | None = None
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = (*scope, node.name)
        if isinstance(node, (ast.JoinedStr, ast.FormattedValue, ast.pattern)):
            return
        probe = (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and COMPARE[type(node.ops[0])] in ORDERED | {"==", "!="}
        )
        condition = (
            isinstance(parent, (ast.If, ast.IfExp, ast.While)) and parent.test is node
        )
        full = profile in {"full", "source-only"}
        selectable = probe or (
            full
            and (
                isinstance(
                    node,
                    (
                        ast.Compare,
                        ast.BinOp,
                        ast.BoolOp,
                        ast.UnaryOp,
                        ast.Constant,
                        ast.Call,
                    ),
                )
                or (isinstance(parent, ast.Return) and parent.value is node)
                or condition
            )
        )
        # Docstrings, annotations and f-string internals are not runtime mutation targets.
        if isinstance(node, ast.Constant) and isinstance(parent, ast.Expr):
            selectable = False
        if selectable:
            if isinstance(parent, ast.Return) and parent.value is node:
                node._tmt_return = True
            start, column = source.location(node.lineno, node.col_offset)
            end, end_column = source.location(node.end_lineno, node.end_col_offset)
            key = (".".join(scope), ast.dump(node, include_attributes=False))
            instance = occurrences[key]
            occurrences[key] += 1
            site_id = stable_id(source.path, *key, str(instance))
            reason = next(
                (
                    ignored[i]
                    for i in range(node.lineno, node.end_lineno + 1)
                    if i in ignored
                ),
                None,
            )
            sites.append(
                Site(
                    site_id,
                    source,
                    node,
                    start,
                    end,
                    node.lineno,
                    column,
                    node.end_lineno,
                    end_column,
                    reason,
                    probe and profile != "source-only",
                    full,
                    condition,
                )
            )
        for name, value in ast.iter_fields(node):
            if name in {"annotation", "returns", "type_params"}:
                continue
            if isinstance(value, ast.AST):
                visit(value, scope, node)
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, ast.AST):
                        visit(child, scope, node)

    visit(ast.parse(source.text, filename=source.path), ())
    return sites


def numeric_literal(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.operand, ast.Constant) and type(node.operand.value) in (
            int,
            float,
        ):
            return (
                -node.operand.value
                if isinstance(node.op, ast.USub)
                else node.operand.value
            )
    return None


def comparison_text(
    node: ast.Compare, index: int, op: str, rhs: ast.expr | None = None
) -> str:
    amended = copy.copy(node)
    amended.ops = list(node.ops)
    amended.ops[index] = COMPARE_TYPES[op]()
    if rhs is not None:
        amended.comparators = list(node.comparators)
        amended.comparators[index] = rhs
    return f"({ast.unparse(amended)})"


def proposals(site: Site, observation: Observation | None = None) -> list[Edit]:
    node = site.node
    edits = []
    if isinstance(node, ast.Compare):
        for index, operation in enumerate(node.ops):
            op = COMPARE[type(operation)]
            alternatives = [BOUNDARY[op], FLIP[op]] if op in ORDERED else [FLIP[op]]
            if site.full and op in ORDERED:
                alternatives += sorted(ORDERED - {op, *alternatives})
            for other in alternatives:
                fields = (
                    {"site_id": site.id, "old_op": op, "new_op": other}
                    if site.probe
                    else {}
                )
                edits.append(
                    site.edit(
                        "comparison-operator",
                        comparison_text(node, index, other),
                        **fields,
                    )
                )
        if site.probe and observation is not None and op in ORDERED:
            edits.extend(targeted_proposals(site, op, observation))
    if site.full:
        edits.extend(source_proposals(site))
    unique = {}
    for edit in edits:
        unique.setdefault(edit.replacement, edit)
    return list(unique.values())


def targeted_proposals(site: Site, op: str, observation: Observation) -> list[Edit]:
    rhs = site.node.comparators[0]
    constant = numeric_literal(rhs)
    origin = 0 if constant is None else constant
    if type(origin) is float:
        bounds = float_interval(observation, op, origin)
    else:
        bounds = interval(observation, op, origin)
    if bounds is None:
        return []
    edits = []
    for shift in (-1, 1):
        candidate = step(origin, shift)
        if candidate is None or not bounds.contains(candidate):
            continue
        if constant is None:
            amended = ast.BinOp(
                left=rhs,
                op=ast.Sub() if shift < 0 else ast.Add(),
                right=ast.Constant(1),
            )
        else:
            amended = ast.Constant(candidate)
        edits.append(
            site.edit(
                "comparison-margin" if constant is None else "comparison-threshold",
                comparison_text(site.node, 0, op, amended),
                site_id=site.id,
                old_op=op,
                new_op=op,
                shift=shift if type(origin) is int else 0,
                bounds=bounds,
                missing=difference_input(op, origin, candidate),
                threshold=candidate if type(origin) is float else None,
            )
        )
    return edits


def source_proposals(site: Site) -> list[Edit]:
    node = site.node
    edits = []

    def add(rule: str, replacement: ast.expr) -> None:
        if ast.dump(replacement) != ast.dump(node):
            edits.append(site.edit(rule, f"({ast.unparse(replacement)})"))

    if isinstance(node, ast.BinOp):
        for op in BINARY.get(type(node.op), ()):
            add(
                "arithmetic-operator",
                ast.BinOp(left=node.left, op=op(), right=node.right),
            )
        if isinstance(node.op, (ast.Div, ast.FloorDiv)) and isinstance(
            node.left, ast.BinOp
        ):
            if isinstance(node.left.op, ast.Mult):
                for left, right in (
                    (node.left.left, node.left.right),
                    (node.left.right, node.left.left),
                ):
                    divided = ast.BinOp(left=left, op=node.op, right=node.right)
                    add(
                        "rounding-order",
                        ast.BinOp(left=divided, op=ast.Mult(), right=right),
                    )
    elif isinstance(node, ast.BoolOp):
        swap = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        add("boolean-operator", ast.BoolOp(op=swap, values=node.values))
        for index in range(len(node.values)):
            terms = node.values[:index] + node.values[index + 1 :]
            add(
                "boolean-operand",
                terms[0] if len(terms) == 1 else ast.BoolOp(op=node.op, values=terms),
            )
    elif isinstance(node, ast.UnaryOp):
        if isinstance(node.op, (ast.Not, ast.Invert)):
            add("unary-operator", node.operand)
        else:
            op = ast.USub() if isinstance(node.op, ast.UAdd) else ast.UAdd()
            add("unary-operator", ast.UnaryOp(op=op, operand=node.operand))
    elif isinstance(node, ast.Constant):
        value = node.value
        if type(value) is int:
            for step in (-1, 1):
                add("integer-step", ast.Constant(value + step))
        elif type(value) is float:
            for step in (-1.0, 1.0):
                add("float-step", ast.Constant(value + step))
        elif type(value) is bool:
            add("boolean-literal", ast.Constant(not value))
        elif isinstance(value, (str, bytes)):
            add(
                "string-literal",
                ast.Constant(
                    type(value)()
                    if value
                    else type(value)(b"mutated")
                    if isinstance(value, bytes)
                    else "mutated"
                ),
            )
    elif isinstance(node, ast.Call):
        swaps = {
            "min": "max",
            "max": "min",
            "all": "any",
            "any": "all",
            "ceil": "floor",
            "floor": "ceil",
            "startswith": "endswith",
            "endswith": "startswith",
            "lstrip": "rstrip",
            "rstrip": "lstrip",
            "find": "rfind",
            "rfind": "find",
            "index": "rindex",
            "rindex": "index",
        }
        func = copy.copy(node.func)
        if isinstance(func, ast.Name) and func.id in swaps:
            func.id = swaps[func.id]
            add(
                "call-substitution",
                ast.Call(func=func, args=node.args, keywords=node.keywords),
            )
        if isinstance(func, ast.Attribute) and func.attr in swaps:
            func.attr = swaps[func.attr]
            add(
                "call-substitution",
                ast.Call(func=func, args=node.args, keywords=node.keywords),
            )
    if site.condition:
        for value in (True, False):
            add("condition-constant", ast.Constant(value))
    # Return-value candidates are restricted to actual return expressions.
    if getattr(node, "_tmt_return", False):
        for value in (None, True, False, 0):
            add("return-value", ast.Constant(value))
    return edits
