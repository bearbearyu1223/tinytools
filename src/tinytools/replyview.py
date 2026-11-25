"""A readable view of one saved reply (post 9, r1b): the reply, the call beside the reference.

The score capture's r1b prints the model's reply, its parsed call, the tool's result and
the reference, each as one line of JSON broken mid-string with a trailing ``\\``. This
module lays the same text out for reading. Nothing in it is typed: a long JSON line is
broken only after a ``", "`` that is already in it (:func:`break_after_commas` checks that
undoing the breaks gives the line back), and the table's cells are the parsed call's and
the reference's own values, written with ``json.dumps``.

The pieces are model-free and tested in ``tests/test_replyview.py``; the command is
``tinytools reply-view`` (``cli.cmd_reply_view``), which reads the saved reply, runs the
checkers and the tool, and brings the tokenizer's chat template.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

LEFT_OUT = "(left out)"
_OPEN, _CLOSE = "{[", "}]"


@dataclass(frozen=True)
class _Value:
    """A raw JSON text cut at its outermost container: ``head`` (up to and including the
    opening bracket), ``items`` (the members, split at that level's ``", "``) and ``tail``
    (the closing bracket); ``items is None`` for a text with no container to open."""
    head: str
    items: list[str] | None
    tail: str


def _split(text: str) -> _Value:
    """``text`` (a JSON value, or a ``"key": value`` member) cut at its first bracket.

    Only a ``", "`` directly inside that bracket separates items; commas inside strings or
    deeper brackets, and commas with no space after them, stay inside an item.
    """
    in_str = esc = False
    depth, start, items, cut = 0, None, [], 0
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in _OPEN:
            depth += 1
            if depth == 1 and start is None:
                start = cut = i + 1
        elif ch in _CLOSE:
            depth -= 1
            if depth == 0 and start is not None:
                if text[i + 1:]:  # something after the container: not one value
                    return _Value(text, None, "")
                items.append(text[cut:i])
                return _Value(text[:start], [x for x in items if x != ""] or None, text[i:])
        elif ch == "," and depth == 1 and text[i + 1:i + 2] == " ":
            items.append(text[cut:i])
            cut = i + 2
    return _Value(text, None, "")


def _layout(text: str, col: int, width: int, after: int) -> list[str]:
    """``text`` starting at column ``col`` with ``after`` more characters to follow its last
    line. The first line is returned without its indent; later lines carry theirs."""
    if col + len(text) + after <= width:
        return [text]
    v = _split(text)
    if v.items is None:
        raise ValueError(f"no ', ' to break after in {text[:40]!r}... ({width} columns)")
    inner = col + len(v.head)
    lines = [v.head]  # lines[-1] is being filled; lines[0] starts at col, the rest at 0
    filled = False  # whether lines[-1] holds an item yet

    def end_col() -> int:
        return (col if len(lines) == 1 else 0) + len(lines[-1])

    for k, item in enumerate(v.items):
        last = k == len(v.items) - 1
        rest = len(v.tail) + after if last else 1  # the closing bracket(s), or the comma
        sep = " " if filled else ""
        if end_col() + len(sep) + len(item) + rest <= width:
            lines[-1] += sep + item
        else:
            if filled:  # a fresh line, under the first item
                lines.append(" " * inner)
            if inner + len(item) + rest <= width:
                lines[-1] += item
            else:  # too long on a line of its own too: break it in turn
                sub = _layout(item, inner, width, rest)
                lines[-1] += sub[0]
                lines += sub[1:]
        lines[-1] += v.tail if last else ","
        filled = True
    return lines


def break_after_commas(line: str, width: int) -> list[str]:
    """``line`` (one line of JSON) as lines no wider than ``width``, broken only after a
    ``", "`` already in it, each continuation lined up under its bracket's first item.

    Members fill a line while they fit; a member too long for a line of its own starts a
    new line and is broken the same way. Raises ``ValueError`` if ``line`` isn't JSON, or
    if no such breaking fits it in ``width``.
    """
    json.loads(line)
    out = _layout(line, 0, width, 0)
    if unbreak(out) != line:  # the view can't drift from the reply
        raise ValueError("the broken lines do not join back to the line")
    if any(len(x) > width for x in out):
        raise ValueError(f"a broken line is still over {width} columns")
    return out


def unbreak(lines: list[str]) -> str:
    """The inverse of :func:`break_after_commas`: each break was the space after a comma."""
    return " ".join([lines[0], *(x.lstrip(" ") for x in lines[1:])]) if lines else ""


@dataclass(frozen=True)
class Readable:
    lines: list[str]
    broken: int  # how many of the text's lines were broken after commas


def readable(text: str, width: int) -> Readable:
    """``text``'s lines, each one longer than ``width`` broken by :func:`break_after_commas`."""
    out, broken = [], 0
    for line in text.split("\n"):
        if len(line) <= width:
            out.append(line)
        else:
            out += break_after_commas(line, width)
            broken += 1
    return Readable(out, broken)


def broken_note(broken: int, where: str) -> str | None:
    """The note under a block: ``None`` when nothing was broken, so it is never claimed."""
    if broken == 0:
        return None
    if broken == 1:
        return f"(one line in {where}; broken here after commas)"
    return f"({broken} lines in {where}, each one line there; broken here after commas)"


def cell(value: object) -> str:
    """An argument's value as JSON writes it (strings quoted, lists bracketed)."""
    return json.dumps(value, ensure_ascii=False)


def call_table(call: tuple[str, dict] | None, reference: dict, width: int) -> list[str]:
    """The model's call beside the reference: the tool, then one row per argument.

    Rows follow the model's arguments in its order, then any the model left out in the
    reference's order; an argument one side doesn't give reads ``(left out)``.
    """
    ref_name, ref_args = reference["name"], reference["arguments"]
    name, args = call if call is not None else ("(no single call)", {})
    names = list(args) + [k for k in ref_args if k not in args]
    rows = [("tool", name, ref_name), ("argument", "model", "reference")]
    rows += [(k, cell(args[k]) if k in args else LEFT_OUT,
              cell(ref_args[k]) if k in ref_args else LEFT_OUT) for k in names]
    w = [max(len(r[i]) for r in rows) for i in range(2)]
    out = [f"{a:<{w[0]}}  {b:<{w[1]}}  {c}".rstrip() for a, b, c in rows]
    if any(len(x) > width for x in out):
        raise ValueError(f"the table is over {width} columns")
    return out


def unwrap_backslashes(lines: list[str]) -> str:
    """The inverse of ``ours.wrap_lines``: a line ending in ``\\`` continues on the next."""
    text = ""
    for line in lines:
        text += line[:-1] if line.endswith("\\") else line + "\n"
    return text[:-1] if text.endswith("\n") else text


def capture_blocks(body: list[str]) -> dict[str, str]:
    """The r1b section of a score capture (``cli.section_lines``) as ``{note: text}``:
    each 2-space note line ending in ``:`` labels the 4-space block under it, unwrapped.
    Other 2-space lines (the ``kv`` lines) end a block and are left out."""
    out: dict[str, str] = {}
    label, block = None, []

    def flush():
        if label is not None:
            out[label] = unwrap_backslashes(block)

    for line in body:
        if line.startswith("    "):
            block.append(line[4:])
        elif line.startswith("  ") and line.endswith(":"):
            flush()
            label, block = line.strip()[:-1], []
        elif line.startswith("  "):
            flush()
            label, block = None, []
    flush()
    return out


def next_turn(tok, task: dict, call: tuple[str, dict], result: dict) -> str:
    """What the program writes back after ``call``: the chat template's tool turn, from its
    ``<|im_start|>user`` to its end, exactly as ``cli._r1`` renders it for r1b."""
    from . import tasks

    msgs = [*tasks.messages(task),
            {"role": "assistant", "content": "",
             "tool_calls": [{"type": "function",
                             "function": {"name": call[0], "arguments": call[1]}}]},
            {"role": "tool", "content": json.dumps(result)}]
    full = tok.apply_chat_template(msgs, tools=tasks.tool_list(task), tokenize=False)
    start = full.index("<|im_start|>user\n<tool_response>")
    return full[start:].rstrip("\n")
