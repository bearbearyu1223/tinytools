"""BFCL examples, right and wrong, from the saved replies (post 9, ``bfcl-examples``).

For each call category one right reply and one wrong one from the A100 run's greedy BFCL
replies, chosen by a fixed rule (:data:`RULE`): the first right reply in BFCL's file
order, and the first reply whose outcome is the category's most common wrong outcome
(:func:`most_common_wrong`; a tie goes to the outcome first in the capture's table).
Each is shown with its request, the functions offered, the model's calls written
Python-style, BFCL's accepted values per argument, and for the wrong one BFCL's error
type and the first argument its checker rejects. No model runs: the command rechecks every
shown reply with ``bfcl.judge_detail`` (the scoring path) and stops on any mismatch.

The pieces here are pure and tested in ``tests/test_bfclexamples.py``; the command is
``tinytools bfcl-examples`` (``cli.cmd_bfcl_examples``).
"""

from __future__ import annotations

import json
import re
from typing import Any

from .classify import CALL_OUTCOMES, RIGHT

CALL_CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple")
LEFT_OUT = "(may be left out)"  # BFCL's "" in a possible-answer list
REQUEST_LIMIT = 600  # characters; a longer request is cut there (none shown is)
RULE = ("right: the first right reply in BFCL's file order. wrong: the first reply, "
        "in the same order, whose outcome is the category's most common wrong outcome "
        "(a tie goes to the outcome listed first in the capture's table).")


# -- choosing -------------------------------------------------------------------------


def most_common_wrong(counts: dict[str, int],
                      order: tuple[str, ...] = CALL_OUTCOMES) -> tuple[str, int]:
    """The wrong outcome with the most replies; a tie goes to the first in ``order``."""
    wrong = [(o, counts.get(o, 0)) for o in order if o != RIGHT and counts.get(o, 0) > 0]
    if not wrong:
        raise ValueError("no wrong replies")
    best = max(n for _, n in wrong)
    return next((o, n) for o, n in wrong if n == best)


def tied_with(counts: dict[str, int], outcome: str) -> list[str]:
    """The other wrong outcomes with as many replies as ``outcome``."""
    return [o for o in CALL_OUTCOMES if o not in (RIGHT, outcome)
            and counts.get(o, 0) == counts.get(outcome, 0)]


def first_with(rows: list[dict], outcome: str) -> dict:
    """The first row (in the list's order) whose outcome is ``outcome``."""
    for r in rows:
        if r["outcome"] == outcome:
            return r
    raise ValueError(f"no reply with outcome {outcome!r}")


# -- writing values -------------------------------------------------------------------


def py_value(value: Any) -> str:
    """A JSON value written as a Python literal (strings in double quotes)."""
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(py_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{py_value(k)}: {py_value(v)}" for k, v in value.items()) + "}"
    return repr(value)


def call_line(name: str, args: dict) -> str:
    """``name(arg=value, ...)``, in the order the call gives its arguments."""
    return f"{name}(" + ", ".join(f"{k}={py_value(v)}" for k, v in args.items()) + ")"


def accepted(options: Any) -> str:
    """BFCL's possible answers for one argument: each, in BFCL's order, joined by
    ``or``; ``""`` written as ``(may be left out)``."""
    if not isinstance(options, list):
        return py_value(options)
    return " or ".join(LEFT_OUT if o == "" else py_value(o) for o in options)


def cut_request(text: str, limit: int = REQUEST_LIMIT) -> str:
    """The request whole, or its first ``limit`` characters and how many were cut."""
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f" [... {len(text) - limit} more characters]"


# -- what failed ----------------------------------------------------------------------

_PARAM = re.compile(r"[Pp]arameter:? '([^']+)'")


def _param(message: str) -> str | None:
    m = _PARAM.search(message)
    return m.group(1) if m else None


_EXPECTED = re.compile(r"for index (\d+)\b")


def _argument_failures(result: dict) -> list[tuple[int | None, str, str]]:
    """Every argument BFCL's checker names in ``result['error']``, in its order:
    (BFCL's expected call number from 1, or None for a single call; the argument; BFCL's
    message).

    A single-call checker's errors are strings. A parallel checker's are its summary
    string ("... for index K of possible answers": the first expected call no model call
    matched), then one dict per model call it tried against that expected call; only the
    tries on a call with the same function name are an argument's failure (the rest are
    name mismatches). Every try is numbered by the expected call, K + 1, the numbering of
    "BFCL accepts ... call 1:", not by the model's call it tried."""
    out: list[tuple[int | None, str, str]] = []
    expected: int | None = None
    for err in result.get("error", []):
        if isinstance(err, str):
            m = _EXPECTED.search(err)
            if m is not None:
                expected = int(m.group(1)) + 1
                continue
            p = _param(err)
            if p is not None:
                out.append((None, p, err))
            continue
        for key, sub in err.items():
            if re.fullmatch(r"Model Result Index \d+", key) is None or not isinstance(sub, dict):
                continue
            got, want = sub.get("model_output_item", {}), sub.get("possible_answer_item", {})
            if list(got)[:1] != list(want)[:1]:
                continue
            for msg in sub.get("sub_error", []):
                p = _param(msg) if isinstance(msg, str) else None
                if p is None:
                    continue
                if expected is None:
                    raise ValueError("a parallel checker's try with no 'for index K of "
                                     "possible answers' before it")
                out.append((expected, p, msg))
    return out


def failing_arguments(result: dict) -> list[tuple[int | None, str, str]]:
    """The first argument BFCL's checker rejects, as a one-item list (empty if it names
    none): (BFCL's expected call number from 1, or None for a single call; the argument;
    BFCL's message). See :func:`_argument_failures` for the numbering."""
    return _argument_failures(result)[:1]


def argument_messages(result: dict) -> list[str]:
    """BFCL's message for every argument its checker rejects, in its order (a parallel
    reply can fail on a different argument in each model call it tried)."""
    out: list[str] = []
    for _, _, msg in _argument_failures(result):
        if msg not in out:
            out.append(msg)
    return out


def bfcl_messages(result: dict) -> list[str]:
    """BFCL's top-level error strings (the parallel checker's per-call dicts left out)."""
    return [e for e in result.get("error", []) if isinstance(e, str)]


# -- the capture's table --------------------------------------------------------------

NEED_CALL_TITLE = "Tasks that need a call: every reply"


def short_category(cat: str) -> str:
    return {"parallel_multiple": "par_multi"}.get(cat, cat)


def parse_need_call_table(body: list[str]) -> dict[str, dict[str, int]]:
    """The capture's outcome table: category (short name) -> outcome -> replies."""
    out: dict[str, dict[str, int]] = {}
    for line in body:
        parts = line.split()
        if len(parts) == 2 + len(CALL_OUTCOMES) and all(p.isdigit() for p in parts[1:]):
            out[parts[0]] = dict(zip(CALL_OUTCOMES, map(int, parts[2:]), strict=True))
    return out


def outcome_counts(rows: list[dict]) -> dict[str, int]:
    counts = {o: 0 for o in CALL_OUTCOMES}
    for r in rows:
        counts[r["outcome"]] += 1
    return counts


def accepted_lines(lead: str, options: Any, width: int) -> list[str]:
    """``lead`` + :func:`accepted`; when that is wider than ``width`` and there are
    several options, one option per line, each after the first starting ``or``. A line
    that still doesn't fit is left wide (the caller prints it to scroll)."""
    one = lead + accepted(options)
    if len(one) <= width or not isinstance(options, list) or len(options) < 2:
        return [one]
    cells = [LEFT_OUT if o == "" else py_value(o) for o in options]
    pad = " " * len(lead)
    return [lead + cells[0]] + [f"{pad}or {c}" for c in cells[1:]]
