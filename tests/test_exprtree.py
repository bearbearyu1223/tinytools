"""check-demo's expression-tree section: trees computed, labels asserted (exprtree.py)."""

import pytest

from tinytools.checkers import normalize_arguments
from tinytools.exprtree import (EXPRESSION_DEMO, claim_holds, expression_rows, short_tree,
                                table_lines, verdict_text)
from tinytools.report import WIDTH


def norm_exact(a, b):
    return (normalize_arguments("calculator", {"expression": a})
            == normalize_arguments("calculator", {"expression": b}))


@pytest.mark.parametrize("expr, tree", [
    ("348 * 27", "BinOp(348, Mult, 27)"),
    ("348*27", "BinOp(348, Mult, 27)"),
    ("(348) * 27", "BinOp(348, Mult, 27)"),
    ("348.0 * 27", "BinOp(348, Mult, 27)"),
    ("27 * 348", "BinOp(27, Mult, 348)"),
    ("348.5 * 2", "BinOp(348.5, Mult, 2)"),
    ("-(2 + 3)", "UnaryOp(USub, BinOp(2, Add, 3))"),
])
def test_short_tree(expr, tree):
    assert short_tree(expr) == tree


def test_rows_from_exact_match():
    rows = expression_rows(norm_exact)
    assert [r[2] for r in rows] == ["same", "same: spacing is gone", "same: brackets are gone",
                                    "same: 348.0 becomes 348", "different: swapped"]


@pytest.mark.parametrize("kind, expr", [
    ("float", "348 * 27.0"),  # 348.0 isn't in it
    ("brackets", "348 * 27"),
    ("spacing", "348 * 27"),  # nothing changed
    ("swapped", "348 * 27"),
    ("swapped", "27 + 348"),
])
def test_false_claims(kind, expr):
    assert not claim_holds(kind, expr, "348 * 27")
    with pytest.raises(ValueError):
        expression_rows(norm_exact, [(expr, kind)])


def test_label_must_match_verdict():
    with pytest.raises(ValueError):
        verdict_text("swapped", True)
    with pytest.raises(ValueError):
        verdict_text("float", False)
    # a checker that called the swap "same" would be caught
    with pytest.raises(ValueError):
        expression_rows(lambda a, b: True, EXPRESSION_DEMO)


def test_table_fits():
    lines = table_lines(expression_rows(norm_exact))
    assert lines[0].startswith("  expression    its tree")
    assert all(len(x) <= WIDTH and x == x.rstrip() for x in lines)
