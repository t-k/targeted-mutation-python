"""Python AST discovery and precedence-preserving mutation candidates."""

from __future__ import annotations

import ast
import copy
import difflib
import io
import re
import tokenize
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from . import broad as broad_rules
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
MIRROR = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
KNOWN_RULES = frozenset(
    {
        "comparison-operator",
        "comparison-threshold",
        "comparison-margin",
        "arithmetic-operator",
        "augassign-operator",
        "statement-delete",
        "rounding-order",
        "boolean-operator",
        "boolean-operand",
        "unary-operator",
        "condition-constant",
        "integer-step",
        "float-step",
        "boolean-literal",
        "string-literal",
        "return-value",
        "call-substitution",
        "condition-negation",
        "none-truthiness",
        "fallback-removal",
        "sort-order",
        "slice-boundary",
        "exception-raise",
        "exception-handler",
        "git-revert",
    }
)
_COMPARISON_RULES = frozenset({"comparison-operator", "comparison-threshold", "comparison-margin"})
# Rules that each profile can produce. `git-revert` needs --undo-changes instead of a profile.
PROFILE_RULES = {
    "conventional": frozenset({"comparison-operator"}),
    "targeted": _COMPARISON_RULES
    | {
        "arithmetic-operator",
        "augassign-operator",
        "rounding-order",
        "boolean-operator",
        "boolean-operand",
        "unary-operator",
        "condition-negation",
        "call-substitution",
        "sort-order",
        "slice-boundary",
        "integer-step",
        "fallback-removal",
        "exception-raise",
        "exception-handler",
    },
    "full": KNOWN_RULES - {"git-revert"},
    "source-only": KNOWN_RULES - {"git-revert", "comparison-threshold", "comparison-margin"},
}
KNOWN_RULE_FILTERS = KNOWN_RULES | frozenset({"string-literal:messages"})


def _needs_hex_int(value: int) -> bool:
    try:
        str(value)
        return False
    except ValueError:
        return True


def _replace_big_ints(
    node: ast.AST, replacements: list[tuple[str, str]], prefix: str
) -> ast.AST:
    class Replacer(ast.NodeTransformer):
        def visit_Constant(self, current: ast.Constant):
            if type(current.value) is int and _needs_hex_int(current.value):
                marker = f"{prefix}_{len(replacements)}__"
                replacements.append((marker, hex(current.value)))
                return ast.Name(id=marker, ctx=ast.Load())
            return current

    return Replacer().visit(copy.deepcopy(node))


def _unique_prefix(node: ast.AST) -> str:
    used = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            used.add(child.id)
        elif isinstance(child, ast.Constant) and isinstance(child.value, str):
            used.add(child.value)
    prefix = "__tmt_bigint"
    while any(prefix in item for item in used):
        prefix += "_"
    return prefix


def safe_ast_dump(node: ast.AST) -> str:
    try:
        return ast.dump(node, include_attributes=False)
    except ValueError:
        replacements: list[tuple[str, str]] = []
        sanitized = _replace_big_ints(node, replacements, _unique_prefix(node))
        dumped = ast.dump(sanitized, include_attributes=False)
        for marker, literal in replacements:
            dumped = dumped.replace(
                f"Name(id='{marker}', ctx=Load())", f"Constant(value={literal})"
            )
        return dumped


def safe_unparse(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except ValueError:
        replacements: list[tuple[str, str]] = []
        sanitized = _replace_big_ints(node, replacements, _unique_prefix(node))
        text = ast.unparse(sanitized)
        for marker, literal in replacements:
            text = text.replace(marker, literal)
        return text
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
BINARY_SYMBOLS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.MatMult: "@",
}
SUPPRESSION = re.compile(
    # A directive may follow other comments: `# pragma: no cover  # tmt:ignore reason`.
    r"(?:^|(?<=\s))#\s*(?:(tmt:ignore)(?:\[([^\]]*)\])?|(pragma:\s*no\s+mutate))(?:\s+(.*))?$"
)
LOG_METHODS = frozenset(
    {
        "debug",
        "info",
        "warning",
        "warn",
        "error",
        "critical",
        "exception",
        "fatal",
        "log",
    }
)
LOG_RECEIVERS = frozenset({"logging", "log", "logger"})
NON_MESSAGE_EXCEPTIONS = frozenset({"KeyError", "StopIteration", "SystemExit"})
OS_ERROR_TYPES = frozenset(
    {
        "OSError",
        "IOError",
        "EnvironmentError",
        "FileNotFoundError",
        "FileExistsError",
        "PermissionError",
        "IsADirectoryError",
        "NotADirectoryError",
        "BlockingIOError",
        "ChildProcessError",
        "ConnectionError",
        "BrokenPipeError",
        "ConnectionAbortedError",
        "ConnectionRefusedError",
        "ConnectionResetError",
        "InterruptedError",
        "ProcessLookupError",
        "TimeoutError",
    }
)
STATEMENT_CONTAINERS = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.ExceptHandler,
    ast.match_case,
)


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
class IgnoreRuleSpec:
    rule: str
    mutation: str | None = None
    column: int | None = None

    def matches(
        self,
        rule: str,
        replacement: str,
        column: int,
        *,
        new_op: str | None = None,
        dropped_term: str | None = None,
        aliases: tuple[str, ...] = (),
    ) -> bool:
        if self.rule != rule:
            return False
        if self.column is not None and self.column != column:
            return False
        if self.mutation is not None:
            target = self.mutation
            stripped = (
                replacement[1:-1]
                if replacement.startswith("(") and replacement.endswith(")")
                else replacement
            )
            candidates = {replacement, stripped, replacement.strip()}
            if new_op and rule == "comparison-operator":
                candidates.add(new_op)
            if dropped_term:
                candidates.add(dropped_term)
            for alias in aliases:
                if alias:
                    candidates.add(alias)
            if target not in candidates:
                return False
        return True


@dataclass(frozen=True)
class IgnoreDirective:
    source_line: int
    target_line: int
    specs: tuple[IgnoreRuleSpec, ...] | None
    reason: str
    raw_rules: str | None = None
    unknown_rules: tuple[str, ...] = ()
    invalid_specs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Site:
    id: str
    source: Source
    node: ast.AST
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
    while_condition: bool = False
    is_expression: bool = True
    deletable_stmt: bool = False
    pure_condition: bool = False
    chain_probe: bool = False
    bool_probe: bool = False
    in_bool_context: bool = False
    compare_literal_ctx: tuple | None = None
    compare_arith_ctx: tuple | None = None
    ignore_rules: tuple[tuple[tuple[str, ...] | None, str], ...] = ()
    ignore_directives: tuple[IgnoreDirective, ...] = ()
    message_literal: bool = False
    boundary_equiv_reason: str | None = None
    is_math_rounding_call: bool = False
    broad: bool = False
    context: broad_rules.NodeContext = broad_rules.DEFAULT
    in_message: bool = False

    @property
    def reach_id(self) -> str:
        return f"{self.id}:reach"

    @property
    def expression(self) -> str:
        return self.source.text[self.start : self.end]

    def ignore_for(self, rule: str) -> str | None:
        for rules, reason in reversed(self.ignore_rules):
            if rules is None or rule in rules:
                return reason
        return self.ignore

    def match_ignore_directive(
        self,
        rule: str,
        replacement: str,
        *,
        new_op: str | None = None,
        dropped_term: str | None = None,
        term_lines: tuple[int, int] | None = None,
        aliases: tuple[str, ...] = (),
    ) -> IgnoreDirective | None:
        if self.ignore_directives:
            for directive in reversed(self.ignore_directives):
                if directive.specs is None:
                    return directive
                if (
                    rule == "boolean-operand"
                    and term_lines is not None
                    and self.end_line > self.line
                    and directive.target_line > self.line
                ):
                    if not (term_lines[0] <= directive.target_line <= term_lines[1]):
                        continue
                if any(
                    spec.matches(
                        rule,
                        replacement,
                        self.column,
                        new_op=new_op,
                        dropped_term=dropped_term,
                        aliases=aliases,
                    )
                    for spec in directive.specs
                ):
                    return directive
            return None
        return None

    def ignore_for_edit(
        self,
        rule: str,
        replacement: str,
        *,
        new_op: str | None = None,
        dropped_term: str | None = None,
        term_lines: tuple[int, int] | None = None,
        aliases: tuple[str, ...] = (),
    ) -> str | None:
        if self.ignore_directives:
            matched = self.match_ignore_directive(
                rule,
                replacement,
                new_op=new_op,
                dropped_term=dropped_term,
                term_lines=term_lines,
                aliases=aliases,
            )
            return matched.reason if matched is not None else None
        return self.ignore_for(rule)

    def edit(
        self,
        rule: str,
        replacement: str,
        *,
        dropped_term: str | None = None,
        term_lines: tuple[int, int] | None = None,
        op_hint: str | None = None,
        aliases: tuple[str, ...] = (),
        ignore_form: str | None = None,
        **fields,
    ) -> Edit:
        fields.setdefault("is_expression", self.is_expression)
        fields.setdefault("reach_id", self.reach_id)
        new_op = fields.get("new_op") or op_hint
        if new_op is None and fields.get("obs_kind") == "chain-op":
            payload = fields.get("obs_payload")
            if isinstance(payload, tuple) and len(payload) >= 3:
                new_op = payload[2]
        eff_form = ignore_form or new_op or dropped_term
        if eff_form is None:
            stripped = (
                replacement[1:-1]
                if replacement.startswith("(") and replacement.endswith(")")
                else replacement
            ).strip()
            if stripped and len(stripped) <= 32 and "\n" not in stripped and "," not in stripped and "]" not in stripped:
                eff_form = stripped
        eff_aliases = tuple(a for a in (eff_form, *aliases) if a)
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
            ignore=self.ignore_for_edit(
                rule,
                replacement,
                new_op=new_op,
                dropped_term=dropped_term,
                term_lines=term_lines,
                aliases=eff_aliases,
            ),
            ignore_form=eff_form,
            ignore_aliases=eff_aliases,
            **fields,
        )


def format_ignore_hint(edit: Edit, reason: str = "<reason>") -> str:
    """Return a copy-pasteable `# tmt:ignore[...]` directive targeting a single edit."""
    form = edit.ignore_form
    has_col = type(edit.column) is int and edit.column >= 1
    loc_rule = f"{edit.rule}@{edit.column}" if has_col else edit.rule
    if form and "\n" not in form and "," not in form and "]" not in form:
        spec = f"{loc_rule}:{form}"
    else:
        spec = loc_rule
    return f"# tmt:ignore[{spec}] {reason}"


def _is_log_receiver(node: ast.AST, log_aliases: frozenset[str]) -> bool:
    if isinstance(node, ast.Name):
        lower = node.id.lower()
        return (
            node.id in log_aliases
            or lower in LOG_RECEIVERS
            or lower.endswith(("_log", "_logger"))
        )
    if isinstance(node, ast.Attribute):
        lower = node.attr.lower()
        return lower in LOG_RECEIVERS or lower.endswith(("_log", "_logger"))
    return False


def _is_log_call(node: ast.Call, log_aliases: frozenset[str]) -> bool:
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr in LOG_METHODS
        and _is_log_receiver(node.func.value, log_aliases)
    )


def _message_arg_spec(
    node: ast.Call,
    parent: ast.AST | None,
    log_aliases: frozenset[str],
    warning_aliases: frozenset[str],
    warn_names: frozenset[str],
) -> tuple[int | None, frozenset[str]] | None:
    """Return (positional_index, keyword_names) for message arguments, or None."""
    if isinstance(parent, ast.Raise) and parent.exc is node:
        exc_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else node.func.attr
            if isinstance(node.func, ast.Attribute)
            else ""
        )
        if exc_name in NON_MESSAGE_EXCEPTIONS:
            return None
        if exc_name in OS_ERROR_TYPES and len(node.args) >= 2:
            return 1, frozenset({"strerror", "message", "msg"})
        return 0, frozenset({"message", "msg"})
    if isinstance(node.func, ast.Attribute):
        attr = node.func.attr
        if attr == "warn" and (
            isinstance(node.func.value, ast.Name)
            and node.func.value.id in warning_aliases
        ):
            return 0, frozenset({"message"})
        if _is_log_call(node, log_aliases):
            if attr == "log":
                return 1, frozenset({"msg"})
            return 0, frozenset({"msg"})
    if isinstance(node.func, ast.Name) and node.func.id in warn_names:
        return 0, frozenset({"message"})
    return None


def _collect_message_imports(
    tree: ast.AST,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    log_aliases = {"logging"}
    warning_aliases = {"warnings"}
    warn_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if alias.name == "logging":
                    log_aliases.add(bound)
                elif alias.name == "warnings":
                    warning_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "warnings":
                for alias in node.names:
                    if alias.name == "warn":
                        warn_names.add(alias.asname or alias.name)
    return (
        frozenset(log_aliases),
        frozenset(warning_aliases),
        frozenset(warn_names),
    )


def _parse_ignore_spec(raw: str) -> tuple[IgnoreRuleSpec | None, str | None, str | None]:
    """Parse one item inside `# tmt:ignore[...]`.

    Supports `rule`, `rule@col`, `rule:mutation`, and `rule@col:mutation`.
    Returns `(spec, unknown_rule, invalid_spec)`.
    """
    part = raw.strip()
    if not part:
        return None, None, None
    mutation: str | None = None
    if ":" in part:
        rule_part, mut_part = part.split(":", 1)
        rule_part = rule_part.strip()
        mutation = mut_part.strip()
        if not rule_part or not mutation:
            return None, None, part
    else:
        rule_part = part
    column: int | None = None
    if "@" in rule_part:
        rule_name, col_str = rule_part.split("@", 1)
        rule_name = rule_name.strip()
        col_str = col_str.strip()
        if not rule_name or not col_str.isascii() or not col_str.isdigit():
            return None, None, part
        try:
            col_val = int(col_str)
        except ValueError:
            return None, None, part
        if col_val < 1:
            return None, None, part
        column = col_val
    else:
        rule_name = rule_part
    if not rule_name:
        return None, None, part
    unknown = rule_name if rule_name not in KNOWN_RULES else None
    return IgnoreRuleSpec(rule_name, mutation=mutation, column=column), unknown, None


def suppressions_detailed(
    source: Source,
) -> tuple[dict[int, list[IgnoreDirective]], list[IgnoreDirective]]:
    by_line: dict[int, list[IgnoreDirective]] = {}
    all_directives: list[IgnoreDirective] = []
    for token in tokenize.generate_tokens(io.StringIO(source.text).readline):
        if token.type != tokenize.COMMENT or not (
            match := SUPPRESSION.search(token.string)
        ):
            continue
        source_line, column = token.start
        target_line = source_line
        if not source.lines[target_line - 1][:column].strip():
            while target_line < len(source.lines) and source.lines[
                target_line
            ].lstrip().startswith("#"):
                target_line += 1
            target_line += 1
        default_reason = "pragma: no mutate" if match[3] else "inline directive"
        reason = (match[4] or default_reason).strip()
        raw_rules = match[2]
        specs: tuple[IgnoreRuleSpec, ...] | None = None
        unknown_rules: list[str] = []
        invalid_specs: list[str] = []
        if raw_rules is not None:
            parsed: list[IgnoreRuleSpec] = []
            parts = [part.strip() for part in raw_rules.split(",") if part.strip()]
            if not parts:
                invalid_specs.append("[]")
            else:
                for part in parts:
                    spec, unknown, invalid = _parse_ignore_spec(part)
                    if invalid is not None:
                        invalid_specs.append(invalid)
                    elif spec is not None:
                        parsed.append(spec)
                        if unknown is not None:
                            unknown_rules.append(unknown)
            specs = tuple(parsed)
        directive = IgnoreDirective(
            source_line=source_line,
            target_line=target_line,
            specs=specs,
            reason=reason,
            raw_rules=raw_rules,
            unknown_rules=tuple(unknown_rules),
            invalid_specs=tuple(invalid_specs),
        )
        all_directives.append(directive)
        if specs is None or specs:
            by_line.setdefault(target_line, []).append(directive)
    return by_line, all_directives


def ignore_reason_for(
    ignored: dict[int, list[tuple[tuple[str, ...] | None, str]]],
    first_line: int,
    last_line: int,
    rule: str,
) -> str | None:
    for line in range(first_line, last_line + 1):
        for rules, reason in reversed(ignored.get(line, ())):
            if rules is None or rule in rules:
                return reason
    return None


def suppressions(source: Source) -> dict[int, list[tuple[tuple[str, ...] | None, str]]]:
    by_line, _ = suppressions_detailed(source)
    ignored: dict[int, list[tuple[tuple[str, ...] | None, str]]] = {}
    for line, directives in by_line.items():
        for directive in directives:
            rules = (
                None
                if directive.specs is None
                else tuple(spec.rule for spec in directive.specs)
            )
            ignored.setdefault(line, []).append((rules, directive.reason))
    return ignored


def match_directive_for_lines(
    by_line: dict[int, list[IgnoreDirective]],
    first_line: int,
    last_line: int,
    rule: str,
    replacement: str,
    column: int,
) -> IgnoreDirective | None:
    for line in range(first_line, last_line + 1):
        for directive in reversed(by_line.get(line, ())):
            if directive.specs is None:
                return directive
            if any(
                spec.matches(rule, replacement, column)
                for spec in directive.specs
            ):
                return directive
    return None


def _aliases_for_edit(edit: Edit) -> tuple[str, ...]:
    if edit.ignore_aliases:
        return edit.ignore_aliases
    aliases: list[str] = []
    if edit.ignore_form:
        aliases.append(edit.ignore_form)
    if edit.rule == "augassign-operator" and edit.ignore_form and edit.ignore_form.endswith("="):
        aliases.append(edit.ignore_form[:-1])
    if edit.rule == "call-substitution" and edit.ignore_form and "." in edit.ignore_form:
        aliases.append(edit.ignore_form.rsplit(".", 1)[-1])
    return tuple(dict.fromkeys(aliases))


def _match_edit_directives(
    source: Source,
    by_line: dict[int, list[IgnoreDirective]],
    sites: list[Site],
    sites_by_id: dict[str, Site],
    edits: list[Edit],
) -> set[tuple[int, int, str | None]]:
    matched: set[tuple[int, int, str | None]] = set()
    for edit in edits:
        if edit.path != source.path or not edit.ignore:
            continue
        if edit.rule == "git-revert":
            directive = match_directive_for_lines(
                by_line,
                edit.line,
                edit.end_line,
                edit.rule,
                edit.replacement,
                edit.column,
            )
            if directive is not None:
                matched.add(
                    (directive.source_line, directive.target_line, directive.raw_rules)
                )
            continue
        site = sites_by_id.get(edit.site_id) if edit.site_id else None
        candidate_sites = (
            [site]
            if site is not None
            else [
                s
                for s in sites
                if s.start == edit.start and s.end == edit.end
            ]
        )
        aliases = _aliases_for_edit(edit)
        for s in candidate_sites:
            if edit.rule == "boolean-operand" and isinstance(s.node, ast.BoolOp):
                for idx, term in enumerate(s.node.values):
                    terms = s.node.values[:idx] + s.node.values[idx + 1 :]
                    cand = (
                        terms[0]
                        if len(terms) == 1
                        else ast.BoolOp(op=s.node.op, values=terms)
                    )
                    if f"({safe_unparse(cand)})" == edit.replacement:
                        directive = s.match_ignore_directive(
                            edit.rule,
                            edit.replacement,
                            dropped_term=safe_unparse(term),
                            term_lines=(term.lineno, term.end_lineno),
                            aliases=aliases,
                        )
                        if directive is not None:
                            matched.add(
                                (
                                    directive.source_line,
                                    directive.target_line,
                                    directive.raw_rules,
                                )
                            )
                continue
            op_hint = edit.new_op
            if (
                op_hint is None
                and edit.rule == "comparison-operator"
                and isinstance(s.node, ast.Compare)
            ):
                for idx in range(len(s.node.ops)):
                    for op_name in COMPARE.values():
                        if comparison_text(s.node, idx, op_name) == edit.replacement:
                            op_hint = op_name
                            break
                    if op_hint is not None:
                        break
            directive = s.match_ignore_directive(
                edit.rule,
                edit.replacement,
                new_op=op_hint,
                aliases=aliases,
            )
            if directive is not None:
                matched.add(
                    (directive.source_line, directive.target_line, directive.raw_rules)
                )
    return matched


def _available_selectors_for_line(edits: list[Edit], target_line: int, limit: int = 5) -> list[str]:
    selectors: list[str] = []
    seen: set[str] = set()
    for edit in edits:
        if not (edit.line <= target_line <= edit.end_line):
            continue
        form = edit.ignore_form
        if form and "\n" not in form and "," not in form and "]" not in form:
            sel = f"{edit.rule}@{edit.column}:{form}"
        else:
            sel = f"{edit.rule}@{edit.column}"
        if sel not in seen:
            seen.add(sel)
            selectors.append(sel)
            if len(selectors) >= limit:
                break
    return selectors


def collect_ignore_warnings(
    source: Source,
    sites: list[Site],
    edits: list[Edit],
    *,
    include_line=None,
    excluded_edits: list[Edit] | None = None,
) -> list[str]:
    """Return advisory warnings for unknown rules, invalid syntax, or unused tmt:ignore directives."""
    by_line, directives = suppressions_detailed(source)
    if not directives:
        return []
    warnings: list[str] = []
    sites_by_id = {site.id: site for site in sites}
    matched_directives = _match_edit_directives(
        source, by_line, sites, sites_by_id, edits
    )
    excluded_matched = (
        _match_edit_directives(source, by_line, sites, sites_by_id, excluded_edits)
        if excluded_edits
        else set()
    )
    file_edits = [edit for edit in edits if edit.path == source.path]
    for directive in directives:
        if include_line is not None and not include_line(
            directive.source_line, directive.target_line
        ):
            continue
        for invalid in directive.invalid_specs:
            warnings.append(
                f"{source.path}:{directive.source_line}: invalid tmt:ignore specification {invalid!r}"
            )
        for unknown in directive.unknown_rules:
            suggestion = difflib.get_close_matches(
                unknown, sorted(KNOWN_RULES), n=1, cutoff=0.6
            )
            hint = f" (did you mean {suggestion[0]!r}?)" if suggestion else ""
            warnings.append(
                f"{source.path}:{directive.source_line}: unknown rule {unknown!r} in tmt:ignore{hint}"
            )
        if directive.invalid_specs or directive.unknown_rules:
            continue
        key = (directive.source_line, directive.target_line, directive.raw_rules)
        if key not in matched_directives:
            if key in excluded_matched:
                label = (
                    f"tmt:ignore[{directive.raw_rules}]"
                    if directive.raw_rules is not None
                    else "tmt:ignore"
                )
                warnings.append(
                    f"{source.path}:{directive.source_line}: Redundant {label} already excluded (safe to remove)"
                )
                continue
            avail = _available_selectors_for_line(file_edits, directive.target_line)
            avail_suffix = (
                f"; available on line {directive.target_line}: {', '.join(avail)}"
                if avail
                else ""
            )
            if directive.raw_rules is not None:
                warnings.append(
                    f"{source.path}:{directive.source_line}: tmt:ignore[{directive.raw_rules}] matched no mutations{avail_suffix}"
                )
            else:
                warnings.append(
                    f"{source.path}:{directive.source_line}: tmt:ignore matched no mutations{avail_suffix}"
                )
    return warnings


def _is_pure_const_container(node: ast.AST) -> bool:
    if not isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return False
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and (
            elt.value is None or type(elt.value) in (bool, int, float, str, bytes)
        ):
            continue
        if numeric_literal(elt) is not None:
            continue
        return False
    return True


def is_pure_condition_ast(node: ast.AST) -> bool:
    """Return True if evaluating `node` has no syntactic side effects."""
    if isinstance(node, ast.Constant):
        return node.value is None or type(node.value) in (bool, int, float, str, bytes)
    if isinstance(node, ast.Name):
        return isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            return is_pure_condition_ast(node.operand)
        return numeric_literal(node) is not None
    if isinstance(node, ast.BoolOp):
        return isinstance(node.op, (ast.And, ast.Or)) and all(
            is_pure_condition_ast(value) for value in node.values
        )
    if isinstance(node, ast.Compare):
        if not is_pure_condition_ast(node.left):
            return False
        for op, comp in zip(node.ops, node.comparators, strict=True):
            if isinstance(op, (ast.In, ast.NotIn)):
                if not _is_pure_const_container(comp):
                    return False
            elif isinstance(
                op,
                (
                    ast.Is,
                    ast.IsNot,
                    ast.Eq,
                    ast.NotEq,
                    ast.Lt,
                    ast.LtE,
                    ast.Gt,
                    ast.GtE,
                ),
            ):
                if not is_pure_condition_ast(comp):
                    return False
            else:
                return False
        return True
    return False


def _short_circuits(node: ast.AST) -> bool:
    """Whether observing the value of ``node`` could test the truth of a part of it twice.

    The condition ``a < b < c`` tests each comparison once. When it is passed to a tap as
    a value, the comparison that decides is the result, whose truth is then tested again.
    """
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _short_circuits(node.operand)
    return isinstance(node, (ast.BoolOp, ast.IfExp)) or (
        isinstance(node, ast.Compare) and len(node.ops) > 1
    )


def _is_zero_literal(node: ast.AST | None) -> bool:
    return node is not None and numeric_literal(node) == 0


def _is_pure_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is None or type(node.value) in (bool, int, float, str, bytes)
    if isinstance(node, ast.Name):
        return isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.UnaryOp):
        return numeric_literal(node) is not None
    return False


def _same_pure_expr(a: ast.AST, b: ast.AST) -> bool:
    return _is_pure_expr(a) and _is_pure_expr(b) and safe_ast_dump(a) == safe_ast_dump(b)


def _zero_diff_or_clamp_reason(
    test: ast.AST, zero_expr: ast.AST | None, other_expr: ast.AST | None
) -> str | None:
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or COMPARE[type(test.ops[0])] not in ORDERED
        or not _is_zero_literal(zero_expr)
        or other_expr is None
    ):
        return None
    left = test.left
    right = test.comparators[0]
    if isinstance(other_expr, ast.BinOp) and isinstance(other_expr.op, ast.Sub):
        if (
            _same_pure_expr(other_expr.left, left)
            and _same_pure_expr(other_expr.right, right)
        ) or (
            _same_pure_expr(other_expr.left, right)
            and _same_pure_expr(other_expr.right, left)
        ):
            return "zero-difference boundary: both branches evaluate to 0 at equality (for finite numbers)"
    if _is_zero_literal(right) and _same_pure_expr(other_expr, left):
        return "zero-clamp boundary: both branches evaluate to 0 at equality (ignoring -0.0/type differences)"
    if _is_zero_literal(left) and _same_pure_expr(other_expr, right):
        return "zero-clamp boundary: both branches evaluate to 0 at equality (ignoring -0.0/type differences)"
    return None


def _collect_boundary_equiv_nodes(tree: ast.AST) -> dict[int, str]:
    reasons: dict[int, str] = {}

    def scan_body(stmts: list[ast.stmt]) -> None:
        for idx, stmt in enumerate(stmts):
            if (
                isinstance(stmt, ast.If)
                and not stmt.orelse
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], ast.Return)
                and idx + 1 < len(stmts)
            ):
                nxt = stmts[idx + 1]
                other_expr: ast.AST | None = None
                if isinstance(nxt, ast.Return):
                    other_expr = nxt.value
                elif (
                    isinstance(nxt, ast.Assign)
                    and len(nxt.targets) == 1
                    and isinstance(nxt.targets[0], ast.Name)
                    and idx + 2 < len(stmts)
                    and isinstance(stmts[idx + 2], ast.Return)
                    and isinstance(stmts[idx + 2].value, ast.Name)
                    and stmts[idx + 2].value.id == nxt.targets[0].id
                ):
                    other_expr = nxt.value
                reason = _zero_diff_or_clamp_reason(
                    stmt.test, stmt.body[0].value, other_expr
                )
                if reason is not None:
                    reasons[id(stmt.test)] = reason

    for node in ast.walk(tree):
        if isinstance(node, ast.IfExp):
            reason = _zero_diff_or_clamp_reason(node.test, node.body, node.orelse)
            if reason is None:
                reason = _zero_diff_or_clamp_reason(node.test, node.orelse, node.body)
            if reason is not None:
                reasons[id(node.test)] = reason
        for attr in ("body", "orelse", "finalbody"):
            block = getattr(node, attr, None)
            if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
                scan_body(block)
    return reasons


def _collect_math_imports(tree: ast.AST) -> tuple[frozenset[str], frozenset[str]]:
    math_modules: set[str] = set()
    math_rounding_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "math":
                    math_modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module == "math":
            for alias in node.names:
                if alias.name in {"floor", "ceil"}:
                    math_rounding_names.add(alias.asname or alias.name)
    return frozenset(math_modules), frozenset(math_rounding_names)


def _is_constant_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp):
        return _is_constant_expr(node.operand)
    if isinstance(node, ast.BinOp):
        return _is_constant_expr(node.left) and _is_constant_expr(node.right)
    return False


def _is_math_rounding_call(
    node: ast.AST,
    math_modules: frozenset[str],
    math_rounding_names: frozenset[str],
    shadowed: frozenset[str] = frozenset(),
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Name):
        return node.func.id in math_rounding_names and node.func.id not in shadowed
    if isinstance(node.func, ast.Attribute):
        return (
            node.func.attr in {"floor", "ceil"}
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in math_modules
            and node.func.value.id not in shadowed
        )
    return False


def _is_half_step_arg(node: ast.AST) -> bool:
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mult):
            if numeric_literal(node.left) == 0.5 and not _is_constant_expr(node.right):
                return True
            if numeric_literal(node.right) == 0.5 and not _is_constant_expr(node.left):
                return True
        if isinstance(node.op, ast.Div):
            if numeric_literal(node.right) == 2 and not _is_constant_expr(node.left):
                return True
    return False


def _local_bound_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    names: set[str] = set()
    args = fn.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        names.add(arg.arg)
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return frozenset(names)


def _is_dunder_name(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "__name__"


def _is_dunder_main_str(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "__main__"


def _is_slots_assignment(node: ast.AST, in_class_body: bool) -> bool:
    """Return True for a ``__slots__ = ...`` assignment inside a class body."""
    if not in_class_body:
        return False
    if isinstance(node, ast.Assign):
        return any(
            isinstance(target, ast.Name) and target.id == "__slots__"
            for target in node.targets
        )
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == "__slots__"
    return False


def _is_main_guard(node: ast.AST, parent: ast.AST | None) -> bool:
    """Return True for a top-level `if __name__ == "__main__":` guard statement."""
    return (
        isinstance(node, ast.If)
        and isinstance(parent, ast.Module)
        and isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1
        and isinstance(node.test.ops[0], ast.Eq)
        and (
            (
                _is_dunder_name(node.test.left)
                and _is_dunder_main_str(node.test.comparators[0])
            )
            or (
                _is_dunder_main_str(node.test.left)
                and _is_dunder_name(node.test.comparators[0])
            )
        )
    )


_UNMUTATED_NODES = (
    ast.JoinedStr,
    ast.FormattedValue,
    ast.pattern,
    *(
        getattr(ast, name)
        for name in ("TemplateStr", "Interpolation")
        if hasattr(ast, name)
    ),
)


def discover(source: Source, profile: str) -> list[Site]:
    tree = ast.parse(source.text, filename=source.path)
    log_aliases, warning_aliases, warn_names = _collect_message_imports(tree)
    math_modules, math_rounding_names = _collect_math_imports(tree)
    boundary_equiv_nodes = _collect_boundary_equiv_nodes(tree)
    ignored_directives, _ = suppressions_detailed(source)
    sites = []
    occurrences: Counter = Counter()
    contexts = broad_rules.collect_contexts(tree)
    message_parts: set[int] = set()
    observe_full = profile in {"full", "targeted"}
    literal_ctx_by_node: dict[int, tuple] = {}
    arith_ctx_by_node: dict[int, tuple] = {}

    def register_single_compare_children(node: ast.Compare, site_id: str) -> None:
        op = COMPARE[type(node.ops[0])]
        for side_node, shift_left in ((node.left, True), (node.comparators[0], False)):
            if isinstance(side_node, ast.Constant) and type(side_node.value) in (
                int,
                float,
                str,
                bytes,
            ):
                literal_ctx_by_node[id(side_node)] = (
                    "single",
                    site_id,
                    op,
                    shift_left,
                    side_node.value,
                    False,
                )
            elif (
                isinstance(side_node, ast.UnaryOp)
                and isinstance(side_node.op, (ast.USub, ast.UAdd))
                and isinstance(side_node.operand, ast.Constant)
                and type(side_node.operand.value) in (int, float)
            ):
                neg = isinstance(side_node.op, ast.USub)
                val = -side_node.operand.value if neg else side_node.operand.value
                literal_ctx_by_node[id(side_node)] = (
                    "single-unary-lit",
                    site_id,
                    op,
                    shift_left,
                    val,
                    neg,
                )
                literal_ctx_by_node[id(side_node.operand)] = (
                    "single",
                    site_id,
                    op,
                    shift_left,
                    val,
                    neg,
                )
            elif isinstance(side_node, ast.BinOp) and type(side_node.op) in BINARY:
                arith_ctx_by_node[id(side_node)] = (
                    "binop",
                    site_id,
                    op,
                    shift_left,
                    node,
                )
            elif isinstance(side_node, ast.UnaryOp) and isinstance(
                side_node.op, (ast.USub, ast.UAdd, ast.Invert)
            ):
                arith_ctx_by_node[id(side_node)] = (
                    "unaryop",
                    site_id,
                    op,
                    shift_left,
                    node,
                )

    def register_chain_compare_children(node: ast.Compare, site_id: str) -> None:
        ops = [COMPARE[type(o)] for o in node.ops]
        operands = [node.left, *node.comparators]
        for idx, expr in enumerate(operands):
            pairs = []
            if idx > 0:
                pairs.append((idx - 1, ops[idx - 1], False))
            if idx < len(ops):
                pairs.append((idx, ops[idx], True))
            pairs_t = tuple(pairs)
            if isinstance(expr, ast.Constant) and type(expr.value) in (
                int,
                float,
                str,
                bytes,
            ):
                literal_ctx_by_node[id(expr)] = (
                    "chain",
                    site_id,
                    pairs_t,
                    expr.value,
                    False,
                )
            elif (
                isinstance(expr, ast.UnaryOp)
                and isinstance(expr.op, (ast.USub, ast.UAdd))
                and isinstance(expr.operand, ast.Constant)
                and type(expr.operand.value) in (int, float)
            ):
                neg = isinstance(expr.op, ast.USub)
                val = -expr.operand.value if neg else expr.operand.value
                literal_ctx_by_node[id(expr)] = (
                    "chain-unary-lit",
                    site_id,
                    pairs_t,
                    val,
                    neg,
                )
                literal_ctx_by_node[id(expr.operand)] = (
                    "chain",
                    site_id,
                    pairs_t,
                    val,
                    neg,
                )

    def visit(
        node: ast.AST,
        scope: tuple[str, ...],
        parent: ast.AST | None = None,
        bool_context: bool = False,
        message_context: bool = False,
        dict_key_message: bool = False,
        shadowed: frozenset[str] = frozenset(),
        in_main_guard: bool = False,
        in_class_body: bool = False,
        in_slots: bool = False,
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = (*scope, node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                shadowed = shadowed | _local_bound_names(node)
        if isinstance(node, _UNMUTATED_NODES):
            return
        probe = (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and COMPARE[type(node.ops[0])] in ORDERED | {"==", "!="}
        )
        condition = isinstance(parent, (ast.If, ast.IfExp)) and parent.test is node
        while_condition = isinstance(parent, ast.While) and parent.test is node
        full = profile in {"full", "source-only"}
        context = contexts.get(id(node), broad_rules.DEFAULT)
        if message_context and not isinstance(parent, ast.Raise):
            # Everything that a message is computed from is part of the message.
            message_parts.update(id(child) for child in ast.walk(node))
        same_line_as_parent = (
            parent is not None
            and getattr(parent, "lineno", None) == getattr(node, "lineno", None)
        )
        is_augassign = isinstance(node, ast.AugAssign) and not same_line_as_parent
        deletable_stmt = (
            isinstance(parent, STATEMENT_CONTAINERS)
            and not same_line_as_parent
            and (
                (
                    isinstance(node, ast.Expr)
                    and not isinstance(node.value, ast.Constant)
                )
                or isinstance(node, ast.AugAssign)
            )
        )
        is_expression = not isinstance(node, ast.stmt)
        # Every profile counts occurrences over the same nodes, so that a mutation has the
        # same ID in all of them.
        selectable = (
            is_augassign
            or deletable_stmt
            or isinstance(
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
            or while_condition
        )
        # Nodes that only matter because of where they are have their own numbering, which
        # keeps the IDs of the nodes above independent of these rules.
        position = (
            "raise"
            if isinstance(node, ast.Raise) and not same_line_as_parent
            else "slice"
            if context.slice_bound is not None
            else "handler"
            if context.handler_type
            else "condition"
            if context.comprehension_condition
            else None
        )
        # Docstrings, annotations, __slots__ names and f-string internals are not runtime mutation targets.
        if isinstance(node, ast.Constant) and (
            isinstance(parent, ast.Expr)
            or (in_slots and isinstance(node.value, str))
        ):
            selectable = False
            position = None
        if selectable or position is not None:
            dumped = safe_ast_dump(node)
            key = (
                ".".join(scope),
                dumped if selectable else f"{position}:{dumped}",
            )
            instance = occurrences[key]
            occurrences[key] += 1
        if (
            (selectable or position is not None)
            and (probe or profile != "conventional")
            and not in_main_guard
        ):
            if isinstance(parent, ast.Return) and parent.value is node:
                node._tmt_return = True
            start, column = source.location(node.lineno, node.col_offset)
            end, end_column = source.location(node.end_lineno, node.end_col_offset)
            site_id = stable_id(source.path, *key, str(instance))
            ignore_start_line = node.lineno
            if (
                parent is not None
                and getattr(parent, "lineno", None) is not None
                and parent.lineno < node.lineno
                and (
                    (isinstance(parent, (ast.If, ast.While)) and parent.test is node)
                    or (
                        isinstance(parent, (ast.Return, ast.Assign, ast.AnnAssign))
                        and parent.value is node
                    )
                )
            ):
                ignore_start_line = parent.lineno
            site_directives = tuple(
                entry
                for i in range(ignore_start_line, node.end_lineno + 1)
                for entry in ignored_directives.get(i, ())
            )
            site_ignores = tuple(
                (
                    None
                    if d.specs is None
                    else tuple(spec.rule for spec in d.specs),
                    d.reason,
                )
                for d in site_directives
            )
            reason = next(
                (
                    d.reason
                    for d in reversed(site_directives)
                    if d.specs is None
                ),
                None,
            )
            chain_probe = (
                observe_full
                and isinstance(node, ast.Compare)
                and len(node.ops) > 1
                and all(COMPARE[type(o)] in ORDERED | {"==", "!="} for o in node.ops)
            )
            bool_probe = (
                observe_full
                and isinstance(node, ast.BoolOp)
                and not isinstance(parent, ast.BoolOp)
                and not any(_short_circuits(v) for v in node.values)
            )
            pure_condition = (
                observe_full
                and (condition or while_condition)
                and not _short_circuits(node)
                and is_pure_condition_ast(node)
                and profile == "full"
            )
            if probe and observe_full:
                register_single_compare_children(node, site_id)
            elif chain_probe:
                register_chain_compare_children(node, site_id)
            is_msg_literal = (
                message_context
                and isinstance(node, ast.Constant)
                and isinstance(node.value, (str, bytes))
            )
            site = Site(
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
                    while_condition,
                    is_expression,
                    deletable_stmt,
                    pure_condition=pure_condition,
                    chain_probe=chain_probe,
                    bool_probe=bool_probe,
                    in_bool_context=bool_context,
                    compare_literal_ctx=literal_ctx_by_node.get(id(node)),
                    compare_arith_ctx=arith_ctx_by_node.get(id(node)),
                    ignore_rules=site_ignores,
                    ignore_directives=site_directives,
                    message_literal=is_msg_literal,
                    boundary_equiv_reason=boundary_equiv_nodes.get(id(node)),
                    is_math_rounding_call=_is_math_rounding_call(
                        node, math_modules, math_rounding_names, shadowed
                    ),
                    broad=profile == "targeted",
                    context=context,
                    in_message=message_context or id(node) in message_parts,
            )
            if (
                probe
                or (selectable and profile != "targeted")
                or (
                    broad_rules.may_have_targeted_edit(node, context, condition)
                    and proposals(site)
                )
            ):
                sites.append(site)
        skip_main_guard_test = _is_main_guard(node, parent)
        is_slots_assign = _is_slots_assignment(node, in_class_body)
        for name, value in ast.iter_fields(node):
            if name in {"annotation", "returns", "type_params"}:
                continue
            child_main_guard = in_main_guard or (
                skip_main_guard_test and name == "test"
            )
            if isinstance(node, ast.ClassDef):
                child_class_body = name == "body"
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                child_class_body = False
            else:
                child_class_body = in_class_body
            if is_slots_assign and name == "value":
                child_slots = True
            elif in_slots and (
                isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Starred))
                or (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add))
                or (isinstance(node, ast.Dict) and name == "keys")
                or (isinstance(node, ast.IfExp) and name in {"body", "orelse"})
            ):
                child_slots = True
            else:
                child_slots = False
            if isinstance(node, (ast.If, ast.IfExp, ast.While)) and name == "test":
                child_bool = True
            elif (
                isinstance(node, ast.UnaryOp)
                and isinstance(node.op, ast.Not)
                and name == "operand"
            ):
                child_bool = True
            elif isinstance(node, ast.BoolOp) and name == "values":
                child_bool = bool_context
            else:
                child_bool = False
            if isinstance(node, ast.Raise) and name == "exc":
                child_msg = True
            elif isinstance(node, ast.Assert) and name == "msg":
                child_msg = True
            elif isinstance(node, ast.Call):
                spec = _message_arg_spec(
                    node, parent, log_aliases, warning_aliases, warn_names
                )
                if spec is not None and name in {"args", "keywords"}:
                    pos_idx, kw_names = spec
                    if name == "args" and isinstance(value, list):
                        for idx, child in enumerate(value):
                            if isinstance(child, ast.AST):
                                visit(
                                    child,
                                    scope,
                                    node,
                                    child_bool,
                                    idx == pos_idx,
                                )
                        continue
                    if name == "keywords" and isinstance(value, list):
                        is_log = _is_log_call(node, log_aliases)
                        for child in value:
                            if isinstance(child, ast.keyword):
                                if (
                                    is_log
                                    and child.arg == "extra"
                                    and isinstance(child.value, ast.Dict)
                                ):
                                    visit(
                                        child.value,
                                        scope,
                                        child,
                                        child_bool,
                                        False,
                                        dict_key_message=True,
                                    )
                                    continue
                                visit(
                                    child,
                                    scope,
                                    node,
                                    child_bool,
                                    child.arg in kw_names,
                                )
                        continue
                if (
                    message_context
                    and name == "func"
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "format"
                ):
                    child_msg = True
                else:
                    child_msg = False
            elif isinstance(node, ast.Dict) and dict_key_message:
                if name == "keys" and isinstance(value, list):
                    for child in value:
                        if isinstance(child, ast.AST):
                            visit(child, scope, node, False, True)
                    continue
                if name == "values" and isinstance(value, list):
                    for key_node, val_node in zip(node.keys, value, strict=True):
                        if isinstance(val_node, ast.AST):
                            visit(
                                val_node,
                                scope,
                                node,
                                False,
                                False,
                                dict_key_message=(
                                    key_node is None and isinstance(val_node, ast.Dict)
                                ),
                            )
                    continue
                child_msg = False
            elif isinstance(node, ast.Attribute) and name == "value":
                child_msg = message_context and node.attr == "format"
            elif isinstance(node, ast.keyword) and name == "value":
                child_msg = message_context
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                child_msg = message_context
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
                child_msg = message_context and name == "left"
            elif isinstance(node, ast.IfExp) and name in {"body", "orelse"}:
                child_msg = message_context
            else:
                child_msg = False
            if isinstance(value, ast.AST):
                visit(
                    value,
                    scope,
                    node,
                    child_bool,
                    child_msg,
                    shadowed=shadowed,
                    in_main_guard=child_main_guard,
                    in_class_body=child_class_body,
                    in_slots=child_slots,
                )
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, ast.AST):
                        visit(
                            child,
                            scope,
                            node,
                            child_bool,
                            child_msg,
                            shadowed=shadowed,
                            in_main_guard=child_main_guard,
                            in_class_body=child_class_body,
                            in_slots=child_slots,
                        )

    visit(tree, ())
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
    node: ast.Compare,
    index: int,
    op: str,
    rhs: ast.expr | None = None,
    lhs: ast.expr | None = None,
) -> str:
    amended = copy.copy(node)
    amended.ops = list(node.ops)
    amended.ops[index] = COMPARE_TYPES[op]()
    if lhs is not None:
        amended.left = lhs
    if rhs is not None:
        amended.comparators = list(node.comparators)
        amended.comparators[index] = rhs
    return f"({safe_unparse(amended)})"


def proposals(site: Site, observation: Observation | None = None) -> list[Edit]:
    node = site.node
    edits = []
    if isinstance(node, ast.Compare):
        for index, operation in enumerate(node.ops):
            op = COMPARE[type(operation)]
            alternatives = [BOUNDARY[op], FLIP[op]] if op in ORDERED else [FLIP[op]]
            if site.full and op in ORDERED:
                alternatives += sorted(ORDERED - {op, *alternatives})
            cmp_right = node.comparators[index]
            rhs_is_none = isinstance(cmp_right, ast.Constant) and cmp_right.value is None
            for other in alternatives:
                if site.probe:
                    fields = {"site_id": site.id, "old_op": op, "new_op": other}
                elif site.chain_probe:
                    fields = {
                        "obs_site_id": f"{site.id}:chain:{index}",
                        "obs_kind": "chain-op",
                        "obs_payload": (site.id, op, other),
                    }
                else:
                    fields = {}
                cmp_aliases: tuple[str, ...] = ()
                if rhs_is_none and other in {"==", "!=", "is", "is not"}:
                    label = f"{other} None"
                    cmp_aliases = (label, label.replace(" ", ""))
                replacement_text = comparison_text(node, index, other)
                form = (
                    replacement_text[1:-1]
                    if len(node.ops) > 1
                    else other
                )
                edit = site.edit(
                    "comparison-operator",
                    replacement_text,
                    op_hint=other,
                    ignore_form=form,
                    aliases=cmp_aliases,
                    **fields,
                )
                if (
                    site.boundary_equiv_reason is not None
                    and op in BOUNDARY
                    and other == BOUNDARY[op]
                ):
                    edit = replace(
                        edit,
                        likely_equivalent={
                            "reason": site.boundary_equiv_reason,
                            "ignore_hint": format_ignore_hint(
                                edit, "equivalent boundary"
                            ),
                        },
                    )
                edits.append(edit)
        if site.probe and observation is not None and op in ORDERED:
            edits.extend(targeted_proposals(site, op, observation))
        if site.broad and not site.probe:
            # Membership, identity and chained comparisons join the default profile here.
            edits = (
                [replace(edit, broad=True) for edit in edits]
                if broad_rules.targeted_comparison(site.context, site.in_message)
                else []
            )
    if site.full:
        edits.extend(source_proposals(site))
    elif site.broad:
        edits.extend(edit for edit in source_proposals(site) if edit.broad)
    return _merge_same_replacement(edits)


def _merge_same_replacement(edits: list[Edit]) -> list[Edit]:
    """Keep one edit per replacement text without leaking ignores across rules.

    A suppression is inherited only between candidates of the same rule (for
    example duplicate boolean operands). When candidates of different rules
    produce the same mutant, the mutant stays live unless every one of those
    rules is suppressed.
    """
    groups: dict[str, dict[str, Edit]] = {}
    for edit in edits:
        by_rule = groups.setdefault(edit.replacement, {})
        existing = by_rule.get(edit.rule)
        if existing is None:
            by_rule[edit.rule] = edit
        elif existing.ignore is None and edit.ignore is not None:
            by_rule[edit.rule] = replace(existing, ignore=edit.ignore)
    merged = []
    for by_rule in groups.values():
        candidates = list(by_rule.values())
        merged.append(
            next((edit for edit in candidates if edit.ignore is None), candidates[0])
        )
    return merged


def targeted_proposals(site: Site, op: str, observation: Observation) -> list[Edit]:
    lhs = site.node.left
    rhs = site.node.comparators[0]
    rhs_constant = numeric_literal(rhs)
    lhs_constant = numeric_literal(lhs)
    if rhs_constant is not None and lhs_constant is not None:
        return []
    shift_left = rhs_constant is None and lhs_constant is not None
    constant = lhs_constant if shift_left else rhs_constant
    eff_op = MIRROR[op] if shift_left else op
    eff_obs = observation.mirror() if shift_left else observation
    origin = 0 if constant is None else constant
    if type(origin) is float:
        bounds = float_interval(eff_obs, eff_op, origin)
    else:
        bounds = interval(eff_obs, eff_op, origin)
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
            replacement = comparison_text(site.node, 0, op, rhs=amended)
        elif shift_left:
            replacement = comparison_text(site.node, 0, op, lhs=ast.Constant(candidate))
        else:
            replacement = comparison_text(site.node, 0, op, rhs=ast.Constant(candidate))
        edits.append(
            site.edit(
                "comparison-margin" if constant is None else "comparison-threshold",
                replacement,
                ignore_form=replacement[1:-1]
                if replacement.startswith("(") and replacement.endswith(")")
                else replacement,
                site_id=site.id,
                old_op=op,
                new_op=op,
                shift=shift if type(origin) is int else 0,
                shift_left=shift_left,
                bounds=bounds,
                missing=difference_input(eff_op, origin, candidate),
                threshold=candidate if type(origin) is float else None,
            )
        )
    return edits


def _literal_obs_fields(
    ctx: tuple | None, new_value: int | float | str | bytes
) -> dict:
    if ctx is None:
        return {}
    kind = ctx[0]
    if kind == "single":
        _, parent_id, cmp_op, shift_left, orig_val, negated = ctx
        mut_val = -new_value if negated else new_value
        return {
            "obs_site_id": parent_id,
            "obs_kind": "compare-literal",
            "obs_payload": (cmp_op, orig_val, mut_val, shift_left),
        }
    if kind == "chain":
        _, parent_id, pairs_t, orig_val, negated = ctx
        mut_val = -new_value if negated else new_value
        return {
            "obs_site_id": parent_id,
            "obs_kind": "chain-literal",
            "obs_payload": (pairs_t, orig_val, mut_val),
        }
    return {}


def _annotate_likely_equivalent(edit: Edit, reason: str, note: str) -> Edit:
    return replace(
        edit,
        likely_equivalent={
            "reason": reason,
            "ignore_hint": format_ignore_hint(edit, note),
        },
    )


def _positional_proposals(site: Site) -> list[Edit]:
    """Mutations of conditions, slices, orderings, fallbacks and exceptions.

    All of them belong to the default profile, except for ``none-truthiness``: most
    objects are always true, so treating them as a condition often changes nothing.
    """
    node = site.node
    context = site.context
    edits = []

    def add(rule: str, replacement: ast.expr, *, broad: bool = True, **fields) -> None:
        edits.append(site.edit(rule, f"({safe_unparse(replacement)})", broad=broad, **fields))

    quiet = not broad_rules.targeted_comparison(context, site.in_message)
    if isinstance(node, ast.Raise):
        edits.append(
            site.edit(
                "exception-raise",
                "pass",
                is_expression=False,
                ignore_form="pass",
                # Without the exception a `while` loop may never end.
                broad=not (context.in_while or quiet),
            )
        )
        return edits
    if not isinstance(node, ast.expr) or context.annotation:
        return edits
    if (site.condition or context.comprehension_condition) and broad_rules.negatable_condition(
        node
    ):
        add(
            "condition-negation",
            ast.UnaryOp(ast.Not(), node),
            broad=not quiet,
            ignore_form="not",
        )
    if context.handler_type:
        for dropped, remaining in broad_rules.handler_changes(node):
            add("exception-handler", remaining, broad=not quiet, ignore_form=dropped)
    for bound in broad_rules.shifted_bounds(node, context):
        add("slice-boundary", bound, broad=not quiet)
    if isinstance(node, ast.Call):
        ordered = broad_rules.sort_order_change(node)
        if ordered is not None:
            in_place_sort = (
                isinstance(node.func, ast.Attribute) and node.func.attr == "sort"
            )
            order_free = context.order_free and not in_place_sort
            add(
                "sort-order",
                ordered,
                broad=not quiet and not order_free,
                ignore_form="reverse",
            )
            if order_free:
                edits[-1] = _annotate_likely_equivalent(
                    edits[-1], "the caller does not depend on the order", "order is irrelevant"
                )
        shortened = broad_rules.without_fallback(node)
        if shortened is not None:
            add(
                "fallback-removal",
                shortened,
                broad=not quiet,
                ignore_form="fallback",
            )
    if (
        site.in_bool_context
        and isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], (ast.Is, ast.IsNot))
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value is None
    ):
        add(
            "none-truthiness",
            node.left
            if isinstance(node.ops[0], ast.IsNot)
            else ast.UnaryOp(ast.Not(), node.left),
            broad=False,
            ignore_form="truthiness",
        )
    return edits


def source_proposals(site: Site) -> list[Edit]:
    node = site.node
    context = site.context
    edits = []

    def add(rule: str, replacement: ast.expr, **fields) -> None:
        if safe_ast_dump(replacement) != safe_ast_dump(node):
            edits.append(site.edit(rule, f"({safe_unparse(replacement)})", **fields))

    if isinstance(node, ast.AugAssign):
        for op in BINARY.get(type(node.op), ()):
            sym = BINARY_SYMBOLS.get(op, "")
            aug_sym = f"{sym}=" if sym else None
            amended = ast.AugAssign(target=node.target, op=op(), value=node.value)
            edits.append(
                site.edit(
                    "augassign-operator",
                    safe_unparse(amended),
                    is_expression=False,
                    ignore_form=aug_sym,
                    aliases=(sym,) if sym else (),
                    broad=broad_rules.targeted_arithmetic(
                        node.op, op, node.target, node.value, context, site.in_message
                    ),
                )
            )
            if reason := broad_rules.identity_reason(type(node.op), op, node.value):
                edits[-1] = _annotate_likely_equivalent(edits[-1], reason, "same value")
    if site.deletable_stmt:
        edits.append(
            site.edit(
                "statement-delete",
                "pass",
                is_expression=False,
                ignore_form="pass",
            )
        )
    if isinstance(node, ast.BinOp):
        arith_ctx = site.compare_arith_ctx
        for op in BINARY.get(type(node.op), ()):
            sym = BINARY_SYMBOLS.get(op)
            fields = (
                {
                    "obs_site_id": f"{site.id}:arith",
                    "obs_kind": "arith-compare",
                    "obs_payload": (op.__name__,),
                }
                if arith_ctx is not None and arith_ctx[0] == "binop"
                else {}
            )
            add(
                "arithmetic-operator",
                ast.BinOp(left=node.left, op=op(), right=node.right),
                ignore_form=sym,
                broad=broad_rules.targeted_arithmetic(
                    node.op, op, node.left, node.right, context, site.in_message
                ),
                **fields,
            )
            if reason := broad_rules.identity_reason(type(node.op), op, node.right):
                edits[-1] = _annotate_likely_equivalent(edits[-1], reason, "same value")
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
                        # True division only changes the last bits of a float.
                        broad=isinstance(node.op, ast.FloorDiv)
                        and broad_rules.targeted_rounding(node, context, site.in_message),
                    )
    elif isinstance(node, ast.BoolOp):
        swap = ast.Or() if isinstance(node.op, ast.And) else ast.And()
        is_and = isinstance(node.op, ast.And)
        targeted = broad_rules.targeted_logic(node, context, site.in_message)
        swap_fields = (
            {
                "obs_site_id": f"{site.id}:bool",
                "obs_kind": "bool-operator",
                "obs_payload": (
                    is_and,
                    all(is_pure_condition_ast(v) for v in node.values[1:]),
                    site.in_bool_context,
                ),
            }
            if site.bool_probe
            else {}
        )
        add(
            "boolean-operator",
            ast.BoolOp(op=swap, values=node.values),
            ignore_form="or" if is_and else "and",
            broad=targeted,
            **swap_fields,
        )
        for index in range(len(node.values)):
            dropped = node.values[index]
            terms = node.values[:index] + node.values[index + 1 :]
            drop_fields = (
                {
                    "obs_site_id": f"{site.id}:bool",
                    "obs_kind": "bool-operand",
                    "obs_payload": (
                        is_and,
                        index,
                        is_pure_condition_ast(dropped),
                        site.in_bool_context,
                    ),
                }
                if site.bool_probe
                else {}
            )
            add(
                "boolean-operand",
                terms[0] if len(terms) == 1 else ast.BoolOp(op=node.op, values=terms),
                dropped_term=safe_unparse(dropped),
                term_lines=(dropped.lineno, dropped.end_lineno),
                broad=targeted,
                **drop_fields,
            )
    elif isinstance(node, ast.UnaryOp):
        lit_ctx = site.compare_literal_ctx
        arith_ctx = site.compare_arith_ctx
        targeted = broad_rules.targeted_unary(node, context, site.in_message)
        if isinstance(node.op, (ast.Not, ast.Invert)):
            fields = (
                {
                    "obs_site_id": f"{site.id}:arith",
                    "obs_kind": "arith-compare",
                    "obs_payload": ("Identity",),
                }
                if isinstance(node.op, ast.Invert)
                and arith_ctx is not None
                and arith_ctx[0] == "unaryop"
                else {}
            )
            op_alias = "not" if isinstance(node.op, ast.Not) else "~"
            add(
                "unary-operator",
                node.operand,
                aliases=(op_alias, f"remove-{op_alias}"),
                broad=targeted,
                **fields,
            )
        else:
            op = ast.USub() if isinstance(node.op, ast.UAdd) else ast.UAdd()
            op_sym = "-" if isinstance(op, ast.USub) else "+"
            fields = {}
            if lit_ctx is not None and lit_ctx[0] == "single-unary-lit":
                _, parent_id, cmp_op, shift_left, orig_val, _neg = lit_ctx
                fields = {
                    "obs_site_id": parent_id,
                    "obs_kind": "compare-literal",
                    "obs_payload": (cmp_op, orig_val, -orig_val, shift_left),
                }
            elif lit_ctx is not None and lit_ctx[0] == "chain-unary-lit":
                _, parent_id, pairs_t, orig_val, _neg = lit_ctx
                fields = {
                    "obs_site_id": parent_id,
                    "obs_kind": "chain-literal",
                    "obs_payload": (pairs_t, orig_val, -orig_val),
                }
            elif arith_ctx is not None and arith_ctx[0] == "unaryop":
                fields = {
                    "obs_site_id": f"{site.id}:arith",
                    "obs_kind": "arith-compare",
                    "obs_payload": (type(op).__name__,),
                }
            add(
                "unary-operator",
                ast.UnaryOp(op=op, operand=node.operand),
                ignore_form=op_sym,
                broad=targeted,
                **fields,
            )
    elif isinstance(node, ast.Constant):
        value = node.value
        if type(value) is int:
            for delta in (-1, 1):
                new_val = value + delta
                add(
                    "integer-step",
                    ast.Constant(new_val),
                    broad=broad_rules.targeted_slice_literal(
                        value, delta, context, site.in_message
                    ),
                    **_literal_obs_fields(site.compare_literal_ctx, new_val),
                )
        elif type(value) is float:
            for delta in (-1.0, 1.0):
                new_val = value + delta
                add(
                    "float-step",
                    ast.Constant(new_val),
                    **_literal_obs_fields(site.compare_literal_ctx, new_val),
                )
        elif type(value) is bool:
            add("boolean-literal", ast.Constant(not value))
        elif isinstance(value, (str, bytes)):
            new_val = (
                type(value)()
                if value
                else type(value)(b"mutated")
                if isinstance(value, bytes)
                else "mutated"
            )
            add(
                "string-literal",
                ast.Constant(new_val),
                message_literal=site.message_literal,
                **_literal_obs_fields(site.compare_literal_ctx, new_val),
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
        swapped_call_name: str | None = None
        swapped_short_name: str | None = None
        if isinstance(func, ast.Name) and func.id in swaps:
            swapped_short_name = swaps[func.id]
            func.id = swapped_short_name
            swapped_call_name = swapped_short_name
        elif isinstance(func, ast.Attribute) and func.attr in swaps:
            swapped_short_name = swaps[func.attr]
            func.attr = swapped_short_name
            swapped_call_name = safe_unparse(func)
        if swapped_call_name is not None:
            replacement_node = ast.Call(
                func=func, args=node.args, keywords=node.keywords
            )
            if safe_ast_dump(replacement_node) != safe_ast_dump(node):
                call_edit = site.edit(
                    "call-substitution",
                    f"({safe_unparse(replacement_node)})",
                    ignore_form=swapped_call_name,
                    aliases=(swapped_short_name,) if swapped_short_name else (),
                    broad=swapped_short_name in broad_rules.TARGETED_CALLS
                    and broad_rules.targeted_comparison(context, site.in_message),
                )
                if (
                    site.is_math_rounding_call
                    and swapped_short_name in {"floor", "ceil"}
                    and len(node.args) == 1
                    and _is_half_step_arg(node.args[0])
                ):
                    call_edit = replace(
                        call_edit,
                        likely_equivalent={
                            "reason": "math.floor/ceil on half-step expression is equivalent only on even integer inputs",
                            "counterexample": "e.g. odd integer input such as 3 (3 * 0.5 = 1.5)",
                            "ignore_hint": format_ignore_hint(
                                call_edit, "equivalent on even inputs"
                            ),
                        },
                    )
                edits.append(call_edit)
    if site.condition:
        for value in (True, False):
            fields = (
                {
                    "obs_site_id": f"{site.id}:cond",
                    "obs_kind": "condition-const",
                    "obs_payload": (value,),
                }
                if site.pure_condition
                else {}
            )
            add("condition-constant", ast.Constant(value), **fields)
    elif site.while_condition:
        fields = (
            {
                "obs_site_id": f"{site.id}:cond",
                "obs_kind": "condition-const",
                "obs_payload": (False,),
            }
            if site.pure_condition
            else {}
        )
        add("condition-constant", ast.Constant(False), **fields)
    # Return-value candidates are restricted to actual return expressions.
    if getattr(node, "_tmt_return", False):
        for value in (None, True, False, 0):
            add("return-value", ast.Constant(value))
    edits.extend(_positional_proposals(site))
    return edits
