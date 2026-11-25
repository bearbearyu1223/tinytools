"""How exact match reads a calculator expression: as a syntax tree (post 9, section 2).

``check-demo``'s last section prints a few spellings of ``348 * 27``, the tree exact
match compares for each, and exact match's verdict against ``348 * 27``. Nothing in the
table is typed:

* the tree column is :func:`short_tree` of the expression: the checker's own
  canonical form (``checkers._canon_expression``: ``ast.parse``, whole-number floats
  written as ints, ``ast.unparse``) parsed again and written shortly, ``BinOp(348,
  Mult, 27)``;
* the verdict (same / different) is exact match's, computed by the caller through the
  checker's real code path and passed in;
* the reason after it is a fixed label per demo row, and :func:`expression_rows` raises
  unless the label's claim holds for that row's input and agrees with the verdict.

Model-free; tested in ``tests/test_exprtree.py``.
"""

from __future__ import annotations

import ast
from typing import Callable

from .checkers import _canon_expression

EXPRESSION_REFERENCE = "348 * 27"
EXPRESSION_TITLE = "Exact match reads an expression as a tree"

# Reason kinds: (the label printed, the verdict it explains).
REASONS = {
    "spacing": ("spacing is gone", True),
    "brackets": ("brackets are gone", True),
    "float": ("348.0 becomes 348", True),
    "swapped": ("swapped", False),
}

# The demo's inputs, in print order: (expression, reason kind; None for the reference).
EXPRESSION_DEMO = [
    ("348 * 27", None),
    ("348*27", "spacing"),
    ("(348) * 27", "brackets"),
    ("348.0 * 27", "float"),
    ("27 * 348", "swapped"),
]


def _short(node: ast.AST) -> str:
    if isinstance(node, ast.Expression):
        return _short(node.body)
    if isinstance(node, ast.BinOp):
        return f"BinOp({_short(node.left)}, {type(node.op).__name__}, {_short(node.right)})"
    if isinstance(node, ast.UnaryOp):
        return f"UnaryOp({type(node.op).__name__}, {_short(node.operand)})"
    if isinstance(node, ast.Constant):
        return repr(node.value)
    return ast.dump(node)


def short_tree(expr: str) -> str:
    """The tree exact match compares for ``expr``, written shortly: the checker's
    canonical form parsed again, ``BinOp(left, Op, right)``, constants as their values."""
    return _short(ast.parse(_canon_expression(expr), mode="eval"))


def _no_space(s: str) -> str:
    return "".join(s.split())


def _swapped(expr: str, reference: str) -> bool:
    a = ast.parse(_canon_expression(expr), mode="eval").body
    b = ast.parse(_canon_expression(reference), mode="eval").body
    return (isinstance(a, ast.BinOp) and isinstance(b, ast.BinOp)
            and type(a.op) is type(b.op)
            and ast.dump(a.left) == ast.dump(b.right) and ast.dump(a.right) == ast.dump(b.left)
            and ast.dump(a) != ast.dump(b))


def claim_holds(kind: str | None, expr: str, reference: str) -> bool:
    """Whether a row's reason label is true of its input (``None``: the reference itself)."""
    if kind is None:
        return expr == reference
    if kind == "spacing":
        return expr != reference and _no_space(expr) == _no_space(reference)
    if kind == "brackets":
        return ("(" in expr and ")" in expr
                and expr.replace("(", "").replace(")", "") == reference)
    if kind == "float":
        return "348.0" in expr and expr.replace("348.0", "348") == reference
    if kind == "swapped":
        return _swapped(expr, reference)
    raise ValueError(f"unknown reason kind {kind!r}")


def verdict_text(kind: str | None, same: bool) -> str:
    """The verdict cell: ``same`` / ``different``, then the row's reason label."""
    word = "same" if same else "different"
    if kind is None:
        return word
    label, implies = REASONS[kind]
    if implies != same:
        raise ValueError(f"exact match says {word!r} but the label {label!r} explains the other")
    return f"{word}: {label}"


def expression_rows(exact: Callable[[str, str], bool],
                    demo: list[tuple[str, str | None]] = EXPRESSION_DEMO,
                    reference: str = EXPRESSION_REFERENCE) -> list[tuple[str, str, str]]:
    """(expression, its tree, exact match's verdict) per demo row. ``exact(expr,
    reference)`` is exact match on the two calculator calls. Raises if a label's claim is
    false of its input or explains the other verdict."""
    rows = []
    for expr, kind in demo:
        if not claim_holds(kind, expr, reference):
            raise ValueError(f"{expr!r}: the label {kind!r} is not true of it")
        rows.append((expr, short_tree(expr), verdict_text(kind, exact(expr, reference))))
    return rows


def table_lines(rows: list[tuple[str, str, str]], reference: str = EXPRESSION_REFERENCE,
                indent: str = "  ", gap: int = 4) -> list[str]:
    """The table, left-aligned, no rule (the accepted layout)."""
    head = ("expression", "its tree", f"exact match vs {reference}")
    allrows = [head, *rows]
    w = [max(len(r[i]) for r in allrows) + gap for i in range(2)]
    return [(indent + f"{r[0]:<{w[0]}}{r[1]:<{w[1]}}{r[2]}").rstrip() for r in allrows]
