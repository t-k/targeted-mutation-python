"""Context analysis that keeps the default profile's operator mutations high-signal.

The complete catalogue lives in ``discovery``. This module decides which of its edits
the default ``targeted`` profile runs, and which ones are noise: string concatenation,
constant arithmetic, identities such as ``x + 0``, messages, and edits that tend to turn
a ``while`` loop into an endless one.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace

# One or two realistic replacements per operator. The full catalogue has more.
TARGETED_BINARY = {
    ast.Add: (ast.Sub,),
    ast.Sub: (ast.Add,),
    ast.Mult: (ast.Div,),
    ast.Div: (ast.Mult, ast.FloorDiv),
    ast.FloorDiv: (ast.Div, ast.Mult),
    ast.Mod: (ast.Mult,),
    ast.Pow: (ast.Mult,),
}
TARGETED_CALLS = frozenset({"min", "max", "all", "any", "ceil", "floor"})
_NON_NUMERIC_CALLS = frozenset(
    {"str", "repr", "bytes", "bytearray", "list", "tuple", "set", "frozenset", "dict", "sorted"}
)
_NON_NUMERIC_METHODS = frozenset(
    {
        "join", "format", "strip", "lstrip", "rstrip", "lower", "upper", "title",
        "encode", "decode", "replace", "split", "splitlines", "hexdigest", "isoformat",
    }
)
_NON_NUMERIC_NODES = (
    ast.JoinedStr,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)
# `min`, `max` and `sum` are not here: NaN and rounding make their results depend on the order.
_ORDER_FREE_CALLS = frozenset({"set", "frozenset", "len", "bool"})
# Constants for type checkers and the compiler, whose negation is not a realistic bug.
_STATIC_NAMES = frozenset({"TYPE_CHECKING", "__debug__"})
_LOOP_EXITS = (ast.Break, ast.Return, ast.Raise, ast.Continue)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


@dataclass(frozen=True)
class NodeContext:
    """What the surroundings of a node say about mutating it."""

    slice_bound: str | None = None  # "lower", "upper" or "step"
    slice_negated: bool = False  # the literal inside a bound such as `-1`
    comprehension_condition: bool = False
    handler_type: bool = False  # the type expression of a plain `except`
    annotation: bool = False
    order_free: bool = False  # the consumer ignores the order of this value
    while_test: str | None = None  # "positive", or "other" below `not` and calls
    loop_control: bool = False  # decides or updates how long a `while` loop runs
    in_while: bool = False


DEFAULT = NodeContext()


def _names(node: ast.AST) -> frozenset[str]:
    return frozenset(
        ast.unparse(child)
        for child in ast.walk(node)
        if isinstance(child, (ast.Name, ast.Attribute))
    )


def _targets(node: ast.stmt) -> frozenset[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return frozenset().union(*(_names(target) for target in targets))


def _leaves_loop(statement: ast.If) -> bool:
    return any(isinstance(item, _LOOP_EXITS) for item in (*statement.body, *statement.orelse))


def _callee(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    return node.func.attr if isinstance(node.func, ast.Attribute) else ""


def _bound_names(tree: ast.AST) -> frozenset[str]:
    """Names that are assigned, defined or imported anywhere in ``tree``, in any scope."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.partition(".")[0])  # may be "*"
        elif isinstance(node, ast.MatchMapping):
            names.add(node.rest or "")
        elif isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.ExceptHandler,
                ast.MatchAs,
                ast.MatchStar,
            ),
        ):
            names.add(node.name or "")
    return frozenset(names)


def _ignores_order(node: ast.Call, bound: frozenset[str]) -> bool:
    """Whether a call gives the same result for every order of its first argument.

    Only built-in functions qualify: a method such as ``cache.set`` can do anything, and
    so can a name in ``bound`` that hides the built-in one.
    """
    return (
        isinstance(node.func, ast.Name)
        and node.func.id in _ORDER_FREE_CALLS
        and node.func.id not in bound
        and "*" not in bound
    )


def _is_static_name(node: ast.AST) -> bool:
    name = node.id if isinstance(node, ast.Name) else getattr(node, "attr", None)
    return name in _STATIC_NAMES


def collect_contexts(tree: ast.AST) -> dict[int, NodeContext]:
    """Map ``id(node)`` to its context, for nodes whose context is not the default."""
    contexts: dict[int, NodeContext] = {}
    empty: frozenset[str] = frozenset()
    bound = _bound_names(tree)
    # `except*` always wraps what it catches, so only plain handlers are mutated.
    plain_handlers = {
        id(handler)
        for node in ast.walk(tree)
        if isinstance(node, ast.Try)
        for handler in node.handlers
    }

    def child_context(node: ast.AST, field: str, child: ast.AST, own: NodeContext):
        """Return the context of ``child``, dropping what only applies to ``node``."""
        inherited = replace(
            own,
            slice_bound=None,
            slice_negated=False,
            comprehension_condition=False,
            handler_type=False,
            order_free=False,
            while_test=(
                own.while_test
                if own.while_test is None or isinstance(node, ast.BoolOp)
                else "other"
            ),
        )
        if isinstance(node, ast.Slice):
            return replace(inherited, slice_bound=field)
        if (
            own.slice_bound is not None
            and isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(child, ast.Constant)
        ):
            return replace(inherited, slice_bound=own.slice_bound, slice_negated=True)
        if id(node) in plain_handlers and field == "type":
            return replace(inherited, handler_type=True)
        if isinstance(node, ast.comprehension) and field == "ifs":
            return replace(inherited, comprehension_condition=True)
        if isinstance(node, ast.Call) and field == "args" and node.args[0] is child:
            return replace(inherited, order_free=_ignores_order(node, bound))
        type_alias = getattr(ast, "TypeAlias", None)
        if type_alias is not None and isinstance(node, type_alias):
            return replace(inherited, annotation=True)
        return inherited

    def walk(node: ast.AST, own: NodeContext, loop_names: frozenset[str]) -> None:
        if own != DEFAULT:
            contexts[id(node)] = own
        if isinstance(node, _SCOPES):
            own, loop_names = replace(own, in_while=False), empty
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and (
            loop_names and not loop_names.isdisjoint(_targets(node))
        ):
            own = replace(own, loop_control=True)
            contexts[id(node)] = own
        if isinstance(node, ast.While):
            walk(node.test, replace(own, while_test="positive"), loop_names)
            body = replace(own, in_while=True)
            for child in node.body:
                walk(child, body, loop_names | _names(node.test))
            for child in node.orelse:
                walk(child, own, loop_names)
            return
        if isinstance(node, ast.If) and own.in_while and _leaves_loop(node):
            walk(node.test, replace(own, loop_control=True), loop_names)
            for child in (*node.body, *node.orelse):
                walk(child, own, loop_names)
            return
        for field, value in ast.iter_fields(node):
            for child in value if isinstance(value, list) else (value,):
                if isinstance(child, ast.AST):
                    walk(child, child_context(node, field, child, own), loop_names)

    walk(tree, DEFAULT, empty)
    return contexts


def evidently_non_numeric(node: ast.AST) -> bool:
    """Whether arithmetic on ``node`` is concatenation, repetition or formatting."""
    if isinstance(node, ast.Constant):
        return type(node.value) not in (int, float, complex, bool)
    if isinstance(node, _NON_NUMERIC_NODES):
        return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id in _NON_NUMERIC_CALLS
        return isinstance(node.func, ast.Attribute) and node.func.attr in _NON_NUMERIC_METHODS
    if isinstance(node, ast.Subscript):
        return isinstance(node.slice, ast.Slice)
    if isinstance(node, ast.IfExp):
        return evidently_non_numeric(node.body) or evidently_non_numeric(node.orelse)
    if isinstance(node, ast.BinOp):
        return evidently_non_numeric(node.left) or evidently_non_numeric(node.right)
    return False


def _literal(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal(node.operand)
        return None if value is None else -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    return None


def _constant_only(node: ast.AST) -> bool:
    if isinstance(node, ast.BinOp):
        return _constant_only(node.left) and _constant_only(node.right)
    return isinstance(node, ast.Constant) or _literal(node) is not None


def identity_reason(old: type[ast.operator], new: type[ast.operator], right: ast.AST) -> str | None:
    """Explain why swapping ``old`` for ``new`` keeps the value for this right operand."""
    value = _literal(right)
    if value == 0 and {old, new} == {ast.Add, ast.Sub}:
        return "adding and subtracting zero give the same value"
    # Multiplying and dividing by one are not the same: `10**400 / 1` overflows.
    if value == 1 and old is ast.Pow and new is ast.Mult:
        return "the first power and multiplication by one give the same value"
    return None


def _quiet(context: NodeContext, in_message: bool) -> bool:
    return (
        in_message
        or context.annotation
        or context.loop_control
        or context.while_test is not None
    )


def targeted_arithmetic(
    old: ast.operator,
    new: type[ast.operator],
    left: ast.AST,
    right: ast.AST,
    context: NodeContext,
    in_message: bool,
) -> bool:
    return (
        new in TARGETED_BINARY.get(type(old), ())
        and not _quiet(context, in_message)
        and not evidently_non_numeric(left)
        and not evidently_non_numeric(right)
        and not (_constant_only(left) and _constant_only(right))
        and identity_reason(type(old), new, right) is None
    )


def targeted_logic(node: ast.BoolOp, context: NodeContext, in_message: bool) -> bool:
    """Whether and/or edits of ``node`` belong to the default profile.

    In a ``while`` test only edits that make the condition stricter are kept: exchanging
    or dropping operands of ``and`` lets the loop continue for longer, possibly forever.
    """
    if context.while_test == "positive" and isinstance(node.op, ast.Or):
        return not in_message
    return not _quiet(context, in_message)


def targeted_comparison(context: NodeContext, in_message: bool) -> bool:
    """Whether ``in``, ``is``, chained comparisons and calls belong to the default profile."""
    return not _quiet(context, in_message)


def targeted_rounding(node: ast.BinOp, context: NodeContext, in_message: bool) -> bool:
    """Whether dividing before multiplying in ``a * b // c`` is worth a trial."""
    return (
        not _quiet(context, in_message)
        and not _constant_only(node)
        and not any(_literal(item) in (1, -1) for item in (node.left.left, node.left.right, node.right))
    )


def targeted_unary(node: ast.UnaryOp, context: NodeContext, in_message: bool) -> bool:
    if _quiet(context, in_message):
        return False
    if isinstance(node.op, ast.Not):
        # `not a == b` without `not` is the same mutant as the negated comparison.
        return not (
            isinstance(node.operand, ast.Compare)
            and len(node.operand.ops) == 1
            or _is_static_name(node.operand)
        )
    if isinstance(node.op, ast.USub):
        # Signs of literals are covered by thresholds; `[::-1]` is about the order.
        return _literal(node) is None or context.slice_bound == "step"
    return False


def targeted_slice_literal(value: int, delta: int, context: NodeContext, in_message: bool) -> bool:
    """Whether moving an integer literal in a slice bound by ``delta`` is realistic."""
    if context.slice_bound is None or _quiet(context, in_message):
        return False
    if context.slice_bound == "step":
        return not context.slice_negated and value >= 2
    # Crossing zero changes what the bound means instead of moving it by one.
    return delta > 0 or value >= (2 if context.slice_negated else 1)


def may_have_targeted_edit(node: ast.AST, context: NodeContext, condition: bool) -> bool:
    """Cheaply rule out the many literals and returned names without a default edit."""
    if isinstance(node, ast.Constant):
        return context.slice_bound is not None
    return (
        condition
        or context != DEFAULT
        or isinstance(
            node,
            (ast.Compare, ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Call, ast.AugAssign, ast.Raise),
        )
    )


def negatable_condition(node: ast.expr) -> bool:
    """Whether negating a condition is not already covered by a more specific rule."""
    if isinstance(node, (ast.Compare, ast.BoolOp, ast.Constant)):
        return False
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return False
    return not _is_static_name(node)


def sort_order_change(node: ast.Call) -> ast.Call | None:
    """Return ``node`` with the opposite order, or None when it does not order anything."""
    if isinstance(node.func, ast.Name) and node.func.id == "reversed":
        if len(node.args) != 1 or node.keywords or isinstance(node.args[0], ast.Starred):
            return None
        return ast.Call(func=ast.Name("iter", ast.Load()), args=node.args, keywords=[])
    is_sorted = isinstance(node.func, ast.Name) and node.func.id == "sorted" and len(node.args) == 1
    is_sort = isinstance(node.func, ast.Attribute) and node.func.attr == "sort" and not node.args
    if not (is_sorted or is_sort):
        return None
    if any(keyword.arg is None for keyword in node.keywords):
        return None
    # The keywords keep their places, because their values are evaluated in this order.
    keywords = []
    for item in node.keywords:
        if item.arg != "reverse":
            keywords.append(item)
        elif not isinstance(item.value, ast.Constant):
            keywords.append(ast.keyword("reverse", ast.UnaryOp(ast.Not(), item.value)))
        elif not item.value.value:
            keywords.append(ast.keyword("reverse", ast.Constant(True)))
    if all(item.arg != "reverse" for item in node.keywords):
        keywords.append(ast.keyword("reverse", ast.Constant(True)))
    return ast.Call(func=node.func, args=node.args, keywords=keywords)


def without_fallback(node: ast.Call) -> ast.Call | None:
    """Return ``node`` without its fallback value, e.g. ``d.get(k, 0)`` as ``d.get(k)``."""
    if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
        return None
    name = _callee(node)
    is_name = isinstance(node.func, ast.Name)
    if is_name and name in {"getattr", "next"}:
        expected = 3 if name == "getattr" else 2
    elif name == "getenv" or not is_name and name in {"get", "pop"}:
        expected = 2
    else:
        return None
    if len(node.args) != expected:
        return None
    fallback = node.args[-1]
    if (
        name in {"get", "getenv"}
        and isinstance(fallback, ast.Constant)
        and fallback.value is None
    ):
        return None  # None is what these return anyway.
    return ast.Call(func=node.func, args=node.args[:-1], keywords=[])


def handler_changes(node: ast.expr) -> list[tuple[str, ast.expr]]:
    """Return (dropped type, remaining types) for each exception type of a handler."""
    if isinstance(node, ast.Tuple):
        if any(isinstance(item, ast.Starred) for item in node.elts):
            return []
        return [
            (
                ast.unparse(item),
                ast.Tuple([*node.elts[:index], *node.elts[index + 1 :]], ast.Load()),
            )
            for index, item in enumerate(node.elts)
        ]
    return [(ast.unparse(node), ast.Tuple([], ast.Load()))]


def shifted_bounds(node: ast.expr, context: NodeContext) -> list[ast.expr]:
    """Return off-by-one variants of a slice bound that is not a literal."""
    if (
        context.slice_bound not in {"lower", "upper"}
        or isinstance(node, ast.Constant)
        or _literal(node) is not None
        # `x[: n - 1]` is already covered by the arithmetic rule. `x[i : i + n]` is not:
        # `i - n` is so far off that most tests notice it.
        or isinstance(node, ast.BinOp)
        and isinstance(node.op, (ast.Add, ast.Sub))
        and (_literal(node.left) is not None or _literal(node.right) is not None)
    ):
        return []
    later = ast.BinOp(node, ast.Add(), ast.Constant(1))
    earlier = ast.BinOp(node, ast.Sub(), ast.Constant(1))
    return [later] if context.slice_bound == "lower" else [earlier, later]
