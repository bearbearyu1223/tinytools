"""A readable view of where the two checks disagree (post 9, r2c and r2c-exact).

The score capture's r2c prints each disagreeing reply as two lines of JSON, the
reference's call and the model's, broken mid-string with a trailing ``\\``; r2c-exact
prints an unlabelled ``replies 0``. This module lays the same replies out for reading:
grouped by tool, only the arguments whose values differ (or that one side leaves out),
and what execution match compared. Nothing in it is typed:

* an argument "differs" when its JSON text differs (``json.dumps``, keys sorted), so
  ``60`` and ``60.0`` and ``"60"`` all differ, as written;
* a tool that returns a value (the calculator, post 10's math tools) gets a ``gives``
  row: what running each call returned, from the checker's own tool run;
* a state-changing or record-returning tool gets one line saying what execution match
  compared, printed only when the checker's compared values are equal for every reply;
* a group's heading describes it only in terms the diff itself shows (one argument
  differing on both sides, or arguments one side leaves out).

The pieces are model-free and tested in ``tests/test_disagreeview.py``; the command is
``tinytools disagree-view`` (``cli.cmd_disagree_view``), which recomputes every saved
reply's checks and requires the disagreeing tasks to be r2c's and r2c-exact's.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .replyview import LEFT_OUT, unwrap_backslashes

R2C_TITLE = "Execution match but not exact match"
R2C_EXACT_TITLE = "Exact match but not execution match (a check: should be 0)"


# -- the arguments that differ -------------------------------------------------------


@dataclass(frozen=True)
class Diff:
    """One argument whose value differs, or that one side leaves out."""
    name: str
    reference: Any
    model: Any
    in_reference: bool
    in_model: bool


def _text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def arg_diff(reference: dict, model: dict) -> tuple[Diff, ...]:
    """The arguments of the two calls whose JSON text differs, or that only one gives.

    In the reference's order, then the model's extra arguments in the model's order.
    """
    names = list(reference) + [k for k in model if k not in reference]
    out = []
    for k in names:
        a, b = k in reference, k in model
        if a and b and _text(reference[k]) == _text(model[k]):
            continue
        out.append(Diff(k, reference.get(k), model.get(k), a, b))
    return tuple(out)


# -- one disagreeing reply -----------------------------------------------------------

# What execution match compares for a tool that changes state or returns records
# (checkers.run): said only when the compared values are equal for every reply shown.
STATE_LINES = {
    "create_calendar_event": "both calls leave the same calendar",
}
RECORDS_LINE = "both calls return the same records"
WHOLE_STATE_LINE = "both calls leave the same calendar, contacts and documents"


def value_tools() -> tuple[str, ...]:
    """The tools whose result execution match compares as a value (checkers.run)."""
    from .checkers import MATH_OPERATIONS

    return ("calculator", *MATH_OPERATIONS)


def state_line(tool: str) -> str:
    from . import tools

    if tool in STATE_LINES:
        return STATE_LINES[tool]
    if tool in tools.OPERATION_NAMES:
        return WHOLE_STATE_LINE
    return RECORDS_LINE


@dataclass(frozen=True)
class Disagreement:
    task_id: str
    tool: str
    diffs: tuple[Diff, ...]
    reference_result: Any  # what the reference's call returned (the tool's dict)
    model_result: Any  # what the model's call returned
    same_compared: bool  # the checker's compared values are equal (==)


def from_check(task: dict, check) -> Disagreement:
    """A disagreeing reply's view, from ``checkers.check_reply``'s result on it."""
    ref = task["reference"]
    if check.call is None or check.reference_run is None or check.reply_run is None:
        raise ValueError(f"{task['id']}: no single call that ran on both sides")
    name, args = check.call
    if name != ref["name"]:
        raise ValueError(f"{task['id']}: the model called {name}, the reference {ref['name']}")
    return Disagreement(task["id"], ref["name"], arg_diff(ref["arguments"], args),
                        check.reference_run.result, check.reply_run.result,
                        check.reference_run.compared == check.reply_run.compared)


# -- grouping and the heading --------------------------------------------------------


def group_by_tool(items: list[Disagreement]) -> list[tuple[str, list[Disagreement]]]:
    """Items grouped by tool: the largest group first, ties in order of first appearance;
    within a group, the items' own order."""
    groups: dict[str, list[Disagreement]] = {}
    for d in items:
        groups.setdefault(d.tool, []).append(d)
    order = list(groups)
    return sorted(groups.items(), key=lambda kv: (-len(kv[1]), order.index(kv[0])))


def single_argument(items: list[Disagreement]) -> str | None:
    """The one argument every item differs in, given on both sides; else ``None``."""
    names = {tuple(d.name for d in x.diffs) for x in items}
    if len(names) != 1:
        return None
    (only,) = names
    if len(only) != 1:
        return None
    if all(d.in_reference and d.in_model for x in items for d in x.diffs):
        return only[0]
    return None


def describe(items: list[Disagreement]) -> str:
    """The group's description, from its diffs alone."""
    arg = single_argument(items)
    if arg is not None:
        return f"the {arg} differs"
    diffs = [d for x in items for d in x.diffs]
    several = any(len(x.diffs) > 1 for x in items)
    noun = "arguments" if several else "an argument"
    if diffs and all(d.in_model and not d.in_reference for d in diffs):
        return f"{noun} the reference leaves out"
    if diffs and all(d.in_reference and not d.in_model for d in diffs):
        return f"{noun} the model leaves out"
    return "arguments differ"


# -- the group's table ---------------------------------------------------------------


def _result_cell(result: Any) -> str:
    """A tool's result: the bare value of a ``{"result": x}``, else the whole dict."""
    if isinstance(result, dict) and list(result) == ["result"]:
        return _text(result["result"])
    return _text(result)


def _value_cells(items: list[Disagreement]):
    """How argument values print: raw when every value shown is a string on both sides
    (an expression reads best bare), otherwise ``json.dumps`` for all, ``(left out)`` for
    an argument one side doesn't give (it can't then be confused with a string)."""
    raw = all(d.in_reference and d.in_model and isinstance(d.reference, str)
              and isinstance(d.model, str) for x in items for d in x.diffs)

    def cell(value: Any, given: bool) -> str:
        if not given:
            return LEFT_OUT
        return value if raw else json.dumps(value, ensure_ascii=False)

    return cell


def _rows_to_lines(rows: list[tuple[str, ...]], indent: str) -> list[str]:
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]) - 1)]
    return [(indent + "  ".join(f"{c:<{w[i]}}" for i, c in enumerate(r[:-1]))
             + "  " + r[-1]).rstrip() for r in rows]


def group_lines(tool: str, items: list[Disagreement], indent: str = "  ") -> list[str]:
    """One group: its heading, its table, and what execution match compared."""
    cell = _value_cells(items)
    returns_value = tool in value_tools()
    arg = single_argument(items)
    rows: list[tuple[str, ...]] = []
    if arg is not None:
        rows.append(("task", "reference", "model"))
        for x in items:
            (d,) = x.diffs
            rows.append((x.task_id, cell(d.reference, True), cell(d.model, True)))
            if returns_value:
                rows.append(("  gives", _result_cell(x.reference_result),
                             _result_cell(x.model_result)))
    else:
        rows.append(("task", "argument", "reference", "model"))
        for x in items:
            for k, d in enumerate(x.diffs):
                rows.append((x.task_id if k == 0 else "", d.name,
                             cell(d.reference, d.in_reference), cell(d.model, d.in_model)))
            if returns_value:
                rows.append(("", "gives", _result_cell(x.reference_result),
                             _result_cell(x.model_result)))
    out = [f"{indent}{tool}: {describe(items)} ({len(items)})"]
    out += _rows_to_lines(rows, indent + "  ")
    if not returns_value:
        if not all(x.same_compared for x in items):
            raise ValueError(f"{tool}: execution match passed but the compared values differ")
        out.append(f"{indent}  {state_line(tool)}")
    return out


def tolerance_line(items: list[Disagreement], rel_tol: float) -> str | None:
    """A note for value results that aren't identical; ``None`` when every pair is."""
    n = sum(_result_cell(x.reference_result) != _result_cell(x.model_result)
            for x in items if x.tool in value_tools())
    if n == 0:
        return None
    pairs = "one pair of results differs" if n == 1 else f"{n} pairs of results differ"
    return (f"{pairs}; execution match counts results within a "
            f"relative {rel_tol:g} of each other as the same.")


# -- the capture's r2c and r2c-exact ----------------------------------------------------


@dataclass(frozen=True)
class CaptureSection:
    count: int  # the "replies" line
    ids: tuple[str, ...]  # the task ids listed under it
    calls: dict[str, tuple[str, str]]  # task id -> (ref: text, got: text), unwrapped


_ID_LINE = re.compile(r"^  (\S+)(?: sample \d+)?  (\S+)$")


def parse_section(body: list[str]) -> CaptureSection:
    """r2c's or r2c-exact's body (``cli.section_lines``): the count, the ids, the calls."""
    count = None
    ids: list[str] = []
    blocks: dict[str, dict[str, list[str]]] = {}
    which = None
    for line in body:
        if line.startswith("  replies "):
            count = int(line.split()[-1])
        elif line.startswith("      "):
            text = line[6:]
            if text.startswith(("ref: ", "got: ")):
                which = text[:3]
                text = text[5:]
            if not ids or which is None:
                raise ValueError(f"a call line before its task: {line!r}")
            blocks[ids[-1]].setdefault(which, []).append(text)
        elif (m := _ID_LINE.match(line)) is not None:
            ids.append(m.group(1))
            blocks[m.group(1)] = {}
            which = None
        elif line.strip():
            raise ValueError(f"an unexpected line: {line!r}")
    if count is None:
        raise ValueError("no 'replies' line")
    calls = {i: (unwrap_backslashes(b["ref"]), unwrap_backslashes(b["got"]))
             for i, b in blocks.items() if "ref" in b and "got" in b}
    return CaptureSection(count, tuple(ids), calls)


def same_ids(found: list[str], section: CaptureSection) -> bool:
    """The recomputed ids are the capture's, in both directions, and its count agrees."""
    return (len(found) == section.count == len(section.ids)
            and set(found) == set(section.ids) and len(set(found)) == len(found))


def summary_lines(n_exec_only: int, n_exact_only: int, indent: str = "  ") -> list[str]:
    """The two counts, labelled; ``(below)`` only where replies follow."""
    rows = [("execution match yes, exact match no", n_exec_only),
            ("exact match yes, execution match no", n_exact_only)]
    w = max(len(a) for a, _ in rows)
    return [f"{indent}{a:<{w}}  {n} {'reply' if n == 1 else 'replies'}"
            + (" (below)" if n else "") for a, n in rows]
