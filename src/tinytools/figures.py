"""Figures for post 9 (teaching a small model to call tools).

The figures, in the post's order:

* ``tool-call-round-trip`` (section 1, :func:`figure_round_trip`): one call's
  round trip. A program renders the tool list and the request into the
  prompt; the model writes text; a program parses it, runs the tool and feeds
  the result back as more text. From the r1 block of a greedy ``score``
  capture and ``outputs/r1-prompt.txt``.
* ``two-checks`` (section 2, :func:`figure_two_checks`): ``check-demo``'s
  three calls, each checked by exact match and by execution match.
* ``untrained-outcomes`` (section 3, :func:`figure_untrained_outcomes`): every
  greedy reply of the untrained model, split by outcome, one bar per BFCL
  category and per kind of our tasks. From the greedy ``score`` capture and
  the greedy ``bfcl-score --split eval`` capture; skipped with a message while
  either is missing or still being written.
* ``toolace-funnel`` (section 4, :func:`figure_toolace_funnel`): ToolACE's rows
  down to the ones each arm trains on, bars sized by row count. From the
  ``toolace-stats`` and ``sft-data`` captures.
* ``what-sft-trains`` (section 4, :func:`figure_what_sft_trains`): the
  ``sft-data`` example row, its turns as blocks sized by token count, scored
  vs masked, above its random-call control twin.
* ``sft-effects`` (section 5, :func:`figure_effects`): r5d's four failure
  shares, ours and BFCL side by side, each row the share for the untrained model,
  SFT and the random-call control (levels; the paired differences and intervals
  stay in r5d's receipts). From ``outputs/sft.txt``.
* ``group-movements`` (section 6, :func:`figure_movements`): r6a's movements on
  the tasks that need a call, the noise floor beside SFT and the control, and
  each arm's difference from the floor. From ``outputs/sft.txt``.
* ``base-vs-instruct`` (section 5, :func:`figure_base_vs_instruct`): each model
  untrained to SFT on the post's eight rows, from r5b and r5d of both reports.
* ``onetool-rerun`` (section 5, :func:`figure_rerun`): right on BFCL by category
  for the untrained model, the main run and the rerun without the one-tool
  no-call rows, with each arm's no-call share. From ``sft-onetool.txt`` (its
  per-category counts), ``sft-data-onetool.txt`` (the rows left out) and
  ``sft.txt`` (r5a's per-seed counts, checked against the main run's).

* ``untrained-accuracy`` and ``group-shares`` (sections 3 and 6): the untrained
  model's right counts; r6a's all wrong / mixed / all right groups, both models.
* ``tied-rows`` (section 4, :func:`figure_tied_rows`): the base model's four
  special rows, identical as released, then each with its trained delta. From
  ``sft-check-base.txt`` (r4e-rows), ``sft-pair-seed1-base.txt`` (r4e-after) and
  ``sft-base.txt`` (r4c-base).
* ``delta-training`` (section 4, :func:`figure_delta_training`): how the four
  rows are trained, one step (lora.py's ``DeltaEmbedding``, ``DeltaHead`` and
  ``merge_rows``): the same delta added at the input and the output, its gradient
  from both uses. Mechanism only: counts from the tied-rows captures and the
  delta's dtype from r4c; score bars marked illustrative.
* ``four-rows`` (section 4, :func:`figure_four_rows`): one figure for what tied-rows
  and delta-training show separately, in two stacked panels on one pipeline: LoRA
  alone keeps the four rows' tie; LoRA plus a trained delta per row breaks it, with
  the gradient and the parameter counts (r4c). From the tied-rows captures; score
  bars marked illustrative.
* ``decline-wording`` (section 5, :func:`figure_decline_wording`): ToolACE's
  no-call rows and the trained models' BFCL no-call replies by wording class,
  from ``sft-followup.txt`` (r5-wording).
* ``loss-dumbbell`` (section 4, :func:`figure_loss_dumbbell`): every run's training
  loss at its first and last step, real arm and control, both models (the "real
  again" repeat left out). From r4d of ``sft.txt`` and of ``sft-base.txt``.

None of them runs a model. Every number and every name they draw is parsed
from a capture under ``outputs/``, the same text the post's receipts are pasted
from. The parsers are strict: a section is found by its exact title between
two rules, a ``label  value`` line by its exact label, a table by its exact
header, every row is checked (counts sum to n, totals equal the column sums),
and any mismatch raises :class:`CaptureError`. Nothing falls back to a typed
value. Sentences a figure states are built from parsed values (which
arguments differ, which check passed) and raise if the values don't support
them. A figure whose capture is missing stops the command (non-zero exit), for
the figures added in post 9's later review rounds (``need``), so last run's PNG is never
left in place under a current name.

``tinytools figures [--only NAME]`` renders them to ``figures/<name>-light.png``
and ``figures/<name>-dark.png``.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from .classify import (
    CALL_OUTCOMES, CALLED_ANYWAY, DECLINED, NO_CALL, NO_FIT_OUTCOMES, RIGHT, UNPARSEABLE,
    WRONG_ARGUMENTS, WRONG_COUNT, WRONG_FUNCTION, short_label,
)
from .plotting import THEMES, Theme, ink_for, save_both, styled
from .report import WIDTH

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
MODEL = "Qwen2.5-1.5B-Instruct"  # the post's model (the main run, 2026-11-23)
RULE = "-" * WIDTH
KV_WIDTH = 34  # Report.kv's label width


class CaptureError(ValueError):
    """The capture does not hold what a figure needs, in the shape it needs."""


# --------------------------------------------------------------------------
# Generic reading
# --------------------------------------------------------------------------


def sections(text: str) -> list[tuple[str, list[str]]]:
    """Every ``(title, body lines)`` in a report, in order.

    A section is a title line between two rules; its body runs to the next
    title's opening rule (or the end).
    """
    lines = text.splitlines()
    starts = [i for i in range(1, len(lines) - 1)
              if lines[i - 1] == RULE and lines[i + 1] == RULE and lines[i] != RULE]
    out = []
    for k, i in enumerate(starts):
        end = starts[k + 1] - 1 if k + 1 < len(starts) else len(lines)
        out.append((lines[i], lines[i + 2:end]))
    return out


def section(text: str, title: str) -> list[str]:
    """The body of the one section titled exactly ``title``."""
    hits = [body for t, body in sections(text) if t == title]
    if len(hits) != 1:
        raise CaptureError(f"expected one section titled {title!r}, found {len(hits)}")
    return hits[0]


def section_matching(text: str, pattern: str) -> list[tuple[re.Match, list[str]]]:
    """Every section whose whole title matches ``pattern``."""
    return [(m, body) for t, body in sections(text) if (m := re.fullmatch(pattern, t))]


def report_model(text: str) -> str:
    """The model a report scored (its Setup's ``model`` line), without the org prefix."""
    return kv(section(text, "Setup"), "model", "Setup").split("/")[-1]


def has_section(text: str, title: str) -> bool:
    return any(t == title for t, _ in sections(text))


NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                "nine", "ten")


def number_word(k: int) -> str:
    """``k`` as a word (zero to ten), as a sentence in a figure says it."""
    if not 0 <= k < len(NUMBER_WORDS):
        raise CaptureError(f"no word for {k}")
    return NUMBER_WORDS[k]


def seed_list(value: str, what: str) -> list[int]:
    """A printed seed list (``1, 2, 3``) as ints."""
    return [int(x) for x in match(r"\d+(?:, \d+)*", value, what).group(0).split(", ")]


def seed_count(text: str) -> int:
    """How many seeds an sft-report's arms are means of: its Setup's ``seeds with a whole
    pair`` line."""
    label = "seeds with a whole pair"
    return len(seed_list(kv(section(text, "Setup"), label, "Setup"), f"Setup, {label}"))


def same(values, what: str):
    """The one value every panel shares; a CaptureError if they differ."""
    got = set(values)
    if len(got) != 1:
        raise CaptureError(f"the panels differ in {what}: {sorted(got)}")
    return got.pop()


def kv(lines: list[str], label: str, where: str) -> str:
    """The value of the one ``Report.kv`` line labelled exactly ``label``.

    ``label`` may start with spaces (the reports indent sub-items that way).
    """
    start = 2 + KV_WIDTH + 1
    hits = [line[start:] for line in lines
            if len(line) > start and line.startswith("  ") and line[start - 1] == " "
            and line[2:2 + KV_WIDTH].rstrip() == label]
    if len(hits) != 1:
        raise CaptureError(f"expected one {label.strip()!r} line in {where}, found {len(hits)}")
    return hits[0]


def to_int(cell: str, what: str) -> int:
    if not re.fullmatch(r"\d+", cell):
        raise CaptureError(f"{what}: {cell!r} is not a count")
    return int(cell)


def yes_no(cell: str, what: str) -> bool:
    if cell not in ("yes", "no"):
        raise CaptureError(f"{what}: {cell!r} is not yes or no")
    return cell == "yes"


def match(pattern: str, value: str, what: str) -> re.Match:
    m = re.fullmatch(pattern, value)
    if not m:
        raise CaptureError(f"{what}: {value!r} is not in the printed format")
    return m


def note_index(lines: list[str], note: str, where: str, start: int = 0) -> int:
    """Index of the one line that is exactly ``"  " + note`` (at or after ``start``)."""
    hits = [i for i in range(start, len(lines)) if lines[i] == "  " + note]
    if len(hits) != 1:
        raise CaptureError(f"expected the note {note!r} once in {where}, found {len(hits)}")
    return hits[0]


def unwrap(lines: list[str], indent: int, where: str) -> str:
    """Undo ``ours.wrap_lines`` as ``cli._block`` printed it.

    Each line carries ``indent`` spaces (blank lines are empty); a line broken
    to fit ends in a backslash, and joining the pieces gives the text back.
    """
    out, buf = [], ""
    for line in lines:
        if line and not line.startswith(" " * indent):
            raise CaptureError(f"{where}: {line!r} is not indented {indent} spaces")
        piece = line[indent:]
        if piece.endswith("\\"):
            buf += piece[:-1]
        else:
            out.append(buf + piece)
            buf = ""
    if buf:
        raise CaptureError(f"{where}: the text ends on a broken line")
    return "\n".join(out)


def block_after(lines: list[str], note: str, where: str, indent: int = 4,
                start: int = 0) -> str:
    """The text printed (by ``cli._block``) under the note ``note``."""
    i = note_index(lines, note, where, start) + 1
    body = []
    while i < len(lines) and lines[i].startswith(" " * indent) and lines[i].strip():
        body.append(lines[i])
        i += 1
    if not body:
        raise CaptureError(f"{where}: nothing printed under {note!r}")
    return unwrap(body, indent, f"{where}, {note!r}")


def table(lines: list[str], headers: list[str], where: str, start: int = 0) -> list[list[str]]:
    """The cells of the first table at or after ``start`` with exactly these headers.

    ``Report.table`` puts two or more spaces between columns, so a line split
    on runs of 2+ spaces gives its cells (a label may hold single spaces). The
    header is followed by its dashed rule; rows run while a line splits into as
    many cells as there are headers (a note under the table has fewer).
    """
    hits = [i for i in range(start, len(lines))
            if lines[i].startswith("  ") and re.split(r"\s{2,}", lines[i].strip()) == headers]
    if not hits:
        raise CaptureError(f"no table headed {headers} in {where}")
    i = hits[0]
    if i + 1 >= len(lines) or not re.fullmatch(r"  -+", lines[i + 1]):
        raise CaptureError(f"no dashed rule under the table headed {headers} in {where}")
    rows = []
    for line in lines[i + 2:]:
        cells = re.split(r"\s{2,}", line.strip())
        if not line.startswith("  ") or len(cells) != len(headers):
            break
        rows.append(cells)
    if not rows:
        raise CaptureError(f"the table headed {headers} in {where} has no rows")
    return rows


def call_of(text: str, what: str) -> tuple[str, dict]:
    """``(name, arguments)`` of a printed call ``{"name": ..., "arguments": {...}}``."""
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        raise CaptureError(f"{what}: not JSON ({e})") from None
    if not (isinstance(d, dict) and set(d) == {"name", "arguments"}
            and isinstance(d["name"], str) and isinstance(d["arguments"], dict)):
        raise CaptureError(f"{what}: not a call")
    return d["name"], d["arguments"]


def argument_span(call_text: str, key: str, value) -> tuple[int, int]:
    """Where ``"key": value`` sits in a call printed by ``checkers.call_text``."""
    piece = f"{json.dumps(key)}: {json.dumps(value)}"
    i = call_text.find(piece)
    if i < 0 or call_text.find(piece, i + 1) >= 0:
        raise CaptureError(f"{piece!r} is not in {call_text!r} exactly once")
    return i, i + len(piece)


def differing_arguments(ref: dict, got: dict) -> list[str]:
    """Argument names whose printed values differ (or that one side lacks), in the
    reference's order, then the extra ones."""
    keys = list(ref) + [k for k in got if k not in ref]
    return [k for k in keys
            if k not in ref or k not in got or json.dumps(ref[k]) != json.dumps(got[k])]


def join_names(names: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    if not names:
        raise ValueError("no names to join")
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# --------------------------------------------------------------------------
# r1: one task's round trip (score capture + r1-prompt.txt)
# --------------------------------------------------------------------------

R1_TITLE = r"One task, whole: (\S+) \((.+), (\S+)\)"
R1_REPLY = "The model's reply, parsed and run"


@dataclass(frozen=True)
class RoundTrip:
    task_id: str
    kind: str
    tool: str
    prompt: str
    prompt_tokens: int
    prompt_exact: str  # r1-prompt.txt as written (``prompt`` is it without the final newline)
    tool_list_tokens: int
    reply: str
    call: tuple[str, dict]
    call_text: str
    fed_back: str
    reference: tuple[str, dict]
    outcome: str
    exact: bool
    execution: bool


def parse_round_trip(text: str, prompt_file: str) -> RoundTrip:
    """The r1 block of a greedy ``score`` capture, checked against ``r1-prompt.txt``."""
    found = section_matching(text, R1_TITLE)
    if len(found) != 1:
        raise CaptureError(f"expected one 'One task, whole' section, found {len(found)}")
    m, lines = found[0]
    where = "the r1 section"
    i = note_index(lines, "in outputs/r1-prompt.txt):", where)
    if i + 1 >= len(lines) or lines[i + 1] != "":
        raise CaptureError(f"{where}: no blank line before the prompt")
    end = next((j for j in range(i + 2, len(lines)) if lines[j].startswith("  prompt tokens")),
               None)
    if end is None:
        raise CaptureError(f"{where}: no 'prompt tokens' line after the prompt")
    body = lines[i + 2:end]
    while body and body[-1] == "":
        body.pop()
    printed = unwrap(body, 4, where)
    if printed != prompt_file.rstrip("\n"):
        raise CaptureError("the prompt printed in the capture is not r1-prompt.txt")
    tokens = to_int(kv(lines, "prompt tokens", where), "prompt tokens")
    tool_list = to_int(kv(lines, "  the tool list (<tools> block)", where), "tool list tokens")
    if not 0 < tool_list < tokens:
        raise CaptureError(f"tool list tokens {tool_list} not inside the prompt's {tokens}")

    lines = section(text, R1_REPLY)
    where = "the r1 reply section"
    reply = block_after(lines, "raw reply (up to the end-of-turn token):", where)
    call_text = block_after(lines, "parsed call:", where)
    fed = block_after(lines, "the tool's result, fed back as the next turn:", where)
    ref = block_after(lines, "reference call:", where)
    ex = match(r"(yes|no) / (yes|no)", kv(lines, "exact match / execution match", where),
               "exact match / execution match")
    call = call_of(call_text, "parsed call")
    if f"<tool_call>\n{call_text}\n</tool_call>" != reply.strip():
        raise CaptureError("the raw reply is not the parsed call in <tool_call> tags")
    if "<tool_response>" not in fed:
        raise CaptureError("the fed-back turn has no <tool_response>")
    return RoundTrip(task_id=m.group(1), kind=m.group(2), tool=m.group(3),
                     prompt=prompt_file.rstrip("\n"), prompt_tokens=tokens,
                     prompt_exact=prompt_file,
                     tool_list_tokens=tool_list, reply=reply, call=call, call_text=call_text,
                     fed_back=fed, reference=call_of(ref, "reference call"),
                     outcome=kv(lines, "outcome", where), exact=ex.group(1) == "yes",
                     execution=ex.group(2) == "yes")


def prompt_excerpt(prompt: str, width: int) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """The prompt shortened to fit a card ``width`` characters wide (see
    :func:`_excerpt`)."""
    return _excerpt(prompt, width)[:3]


def _excerpt(prompt: str, width: int):
    """The prompt shortened to fit a card ``width`` characters wide.

    Each tool's JSON line becomes ``{"type": "function", "function": {"name":
    "<name>", ...}}`` (its name parsed from the line); blank lines go; other
    long lines end in ``...``, except the user's request, which is kept whole
    (the caller wraps it). Returns the excerpt and the character spans of the
    tool list (``<tools>`` to ``</tools>``) and of the request, and per kept line
    ``(start, end)`` in the prompt and ``(start, end)`` in the excerpt.
    """
    lines = prompt.split("\n")
    kept: list[tuple[tuple[int, int], tuple[int, int]]] = []
    orig = 0
    try:
        a, b = lines.index("<tools>"), lines.index("</tools>")
        u = lines.index("<|im_start|>user")
    except ValueError as e:
        raise CaptureError(f"the prompt lacks a line it should have ({e})") from None
    if not (a < b < u):
        raise CaptureError("the prompt's <tools> block and user turn are out of order")
    out: list[str] = []
    tools_start = tools_end = req_start = req_end = -1
    pos = 0
    for k, line in enumerate(lines):
        o_start, orig = orig, orig + len(line) + 1
        if k == a:
            tools_start = pos
        if a < k < b:
            try:
                name = json.loads(line)["function"]["name"]
            except (json.JSONDecodeError, KeyError, TypeError):
                raise CaptureError(f"tool line {line[:40]!r}... is not a tool") from None
            line = f'{{"type": "function", "function": {{"name": "{name}", ...}}}}'
        elif k == u + 1:
            if not line.endswith("<|im_end|>"):
                raise CaptureError("the request line does not end the user turn")
            req_start, req_end = pos, pos + len(line) - len("<|im_end|>")
        elif not line:
            continue
        elif len(line) > width:
            line = line[:width - 3].rstrip() + "..."
        out.append(line)
        kept.append(((o_start, o_start + len(lines[k])), (pos, pos + len(line))))
        pos += len(line) + 1
        if k == b:
            tools_end = pos - 1
    return "\n".join(out), (tools_start, tools_end), (req_start, req_end), kept


def part_spans(prompt: str, exact: str, width: int) -> list[tuple[str, tuple[int, int]]]:
    """Each part of the prompt (``promptview.split_prompt``'s names, the readable view's)
    as a character span of :func:`_excerpt`'s text: from the first to the last kept line
    holding one of its characters. A part with no characters on a kept line (the empty
    assistant turn) is left out. ``exact``: the prompt as the template wrote it, which
    ``split_prompt`` cuts (``prompt`` is it, final newline stripped)."""
    from .promptview import split_prompt

    if exact.rstrip("\n") != prompt:
        raise CaptureError("the exact prompt is not the excerpt's prompt")
    kept = _excerpt(prompt, width)[3]
    out = []
    for seg in split_prompt(exact):
        if seg.kind != "part":
            continue
        hit = [ex for (o0, o1), ex in kept if o1 > o0 and o0 < seg.end and o1 > seg.start
               and prompt[max(o0, seg.start):min(o1, seg.end)].strip()]
        if hit:
            out.append((seg.name, (hit[0][0], hit[-1][1])))
    return out


PROMPT_VIEW_PARTS = "The prompt, part by part"
PROMPT_VIEW_TOKENS = "The prompt's tokens, part by part"


def check_prompt_view(view: str, rt: RoundTrip) -> None:
    """``outputs/r1-prompt-view.txt`` against the figure: its part labels are
    ``split_prompt``'s, in order, and its token table gives r1's prompt and tool-list
    counts (the bar's two numbers)."""
    from .promptview import PARTS, split_prompt

    labels = [m.group(1) for x in section(view, PROMPT_VIEW_PARTS)
              if (m := re.fullmatch(r"  \[(\w+)\]", x))]
    names = [s.name for s in split_prompt(rt.prompt_exact) if s.kind == "part"]
    if labels != names or tuple(names) != PARTS:
        raise CaptureError(f"the prompt view's parts {labels}, the prompt's {names}")
    rows = {r[0]: r[1] for r in table(section(view, PROMPT_VIEW_TOKENS), ["part", "tokens"],
                                      "the prompt view's tokens")}
    got = (to_int(rows.get("prompt tokens (indented rows aside)", ""), "view, prompt tokens"),
           to_int(rows.get("the tool list itself", ""), "view, tool list tokens"))
    if got != (rt.prompt_tokens, rt.tool_list_tokens):
        raise CaptureError(f"the prompt view counts {got}, r1 "
                           f"{(rt.prompt_tokens, rt.tool_list_tokens)}")


# --------------------------------------------------------------------------
# r2b: three calls checked two ways (check-demo)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckedCall:
    number: int
    title: str
    request: str
    reference_text: str
    reference: tuple[str, dict]
    checked_text: str
    checked: tuple[str, dict]
    exact: bool
    execution: bool
    compared: str


def parse_check_demo(text: str) -> list[CheckedCall]:
    found = section_matching(text, r"Call (\d+): (.+)")
    if [int(m.group(1)) for m, _ in found] != [1, 2, 3]:
        raise CaptureError(f"expected sections Call 1..3, found {[m.group(0) for m, _ in found]}")
    out = []
    for m, lines in found:
        where = f"check-demo call {m.group(1)}"
        ref = block_after(lines, "reference call:", where)
        got = block_after(lines, "the call checked:", where)
        out.append(CheckedCall(
            number=int(m.group(1)), title=m.group(2),
            request=block_after(lines, "request:", where),
            reference_text=ref, reference=call_of(ref, f"{where} reference"),
            checked_text=got, checked=call_of(got, f"{where} checked call"),
            exact=yes_no(kv(lines, "exact match", where), "exact match"),
            execution=yes_no(kv(lines, "execution match", where), "execution match"),
            compared=kv(lines, "execution match compared", where)))
    return out


# --------------------------------------------------------------------------
# r4b: one SFT row and its control twin (sft-data)
# --------------------------------------------------------------------------

R4B_TITLE = r"One training row and its control twin \((.+), seed (\d+)\)"
TURN_HEADERS = ["turn", "tokens", "scored", "masked"]


@dataclass(frozen=True)
class Turn:
    role: str
    tokens: int
    scored: int
    masked: int


@dataclass(frozen=True)
class SftExample:
    row_id: str
    seed: int
    tools: tuple[str, ...]
    real: tuple[Turn, ...]
    control: tuple[Turn, ...]
    user: str
    real_text: str
    real_call: tuple[str, dict]
    control_text: str
    control_call: tuple[str, dict]
    drawn: str
    replaced: str
    source: str
    copied_from: str


def _turns(lines: list[str], note: str, where: str) -> tuple[Turn, ...]:
    i = note_index(lines, note, where)
    rows = table(lines, TURN_HEADERS, where, start=i)
    if rows[-1][0] != "total" or len(rows) < 2:
        raise CaptureError(f"{where}, {note!r}: no total row")
    turns = []
    for r in rows:
        t = Turn(r[0], *(to_int(c, f"{where}, {r[0]}") for c in r[1:]))
        if t.scored + t.masked != t.tokens:
            raise CaptureError(f"{where}, {t.role}: scored + masked != tokens")
        turns.append(t)
    total, body = turns[-1], turns[:-1]
    for field in ("tokens", "scored", "masked"):
        if sum(getattr(t, field) for t in body) != getattr(total, field):
            raise CaptureError(f"{where}, {note!r}: the {field} column does not sum to its total")
    return tuple(body)


def parse_sft_example(text: str) -> SftExample:
    found = section_matching(text, R4B_TITLE)
    if len(found) != 1:
        raise CaptureError(f"expected one 'One training row' section, found {len(found)}")
    m, lines = found[0]
    where = "the r4b section"
    real_text = block_after(lines, "real call:", where)
    control_text = block_after(lines, "control call:", where)
    drawn = match(r"(.+) \(replaced (.+)\)", kv(lines, "control's tool", where), "control's tool")
    args = match(r"(.+): copied from (\S+)", kv(lines, "arguments", where), "arguments")
    ex = SftExample(
        row_id=m.group(1), seed=int(m.group(2)),
        tools=tuple(kv(lines, "tools offered", where).split(", ")),
        real=_turns(lines, "real arm, turn by turn:", where),
        control=_turns(lines, "control, turn by turn:", where),
        user=block_after(lines, "user:", where),
        real_text=real_text, real_call=call_of(real_text, "real call"),
        control_text=control_text, control_call=call_of(control_text, "control call"),
        drawn=drawn.group(1), replaced=drawn.group(2),
        source=args.group(1), copied_from=args.group(2))
    if [t.role for t in ex.real] != [t.role for t in ex.control]:
        raise CaptureError("the real row and its twin have different turns")
    if ex.real_call[0] != ex.replaced or ex.control_call[0] != ex.drawn:
        raise CaptureError("the calls' names disagree with the 'control's tool' line")
    if ex.drawn not in ex.tools or ex.replaced not in ex.tools:
        raise CaptureError("the control's tool is not one the row offers")
    return ex


# --------------------------------------------------------------------------
# r3a / r3b: outcome counts per category (score and bfcl-score, greedy)
# --------------------------------------------------------------------------

CALL_SECTION = "Tasks that need a call: every reply"
NO_FIT_SECTION = "Tasks where no tool fits: every reply"
LAST_SECTION = "Wall clock (varies run to run)"
# The rows each capture must print, in order: (label in the capture, label drawn).
BFCL_CALL_ROWS = (("simple", "simple"), ("multiple", "multiple"), ("parallel", "parallel"),
                  ("par_multi", "parallel_multiple"))
BFCL_NO_FIT_ROWS = (("irrelevance", "irrelevance"),)
OUR_CALL_ROWS = (("choose+fill", "choose+fill"), ("tricky args", "tricky arguments"))
OUR_NO_FIT_ROWS = (("no tool fits", "no tool fits"),)


@dataclass(frozen=True)
class OutcomeRow:
    label: str
    needs_call: bool
    n: int
    counts: dict[str, int]  # outcome (classify's full name) -> count


@dataclass(frozen=True)
class Outcomes:
    model: str
    rows: tuple[OutcomeRow, ...]


def _outcome_rows(lines: list[str], first: str, outcomes: tuple[str, ...],
                  expected: tuple[tuple[str, str], ...], extra: list[str], where: str,
                  needs_call: bool, total: bool) -> list[OutcomeRow]:
    headers = [first, "n", *[short_label(o) for o in outcomes], *extra]
    rows = table(lines, headers, where)
    if total:
        if rows[-1][0] != "total":
            raise CaptureError(f"{where}: no total row")
        rows, total_row = rows[:-1], rows[-1]
    if [r[0] for r in rows] != [e[0] for e in expected]:
        raise CaptureError(f"{where}: rows {[r[0] for r in rows]}, expected "
                           f"{[e[0] for e in expected]}")
    out = []
    for r, (_, label) in zip(rows, expected, strict=True):
        n = to_int(r[1], f"{where}, {r[0]}, n")
        counts = {o: to_int(c, f"{where}, {r[0]}, {o}")
                  for o, c in zip(outcomes, r[2:2 + len(outcomes)], strict=True)}
        if sum(counts.values()) != n:
            raise CaptureError(f"{where}, {r[0]}: outcomes sum to {sum(counts.values())}, n = {n}")
        if n == 0:
            raise CaptureError(f"{where}, {r[0]}: no replies")
        out.append(OutcomeRow(label, needs_call, n, counts))
    if total:
        sums = [sum(x.n for x in out), *[sum(x.counts[o] for x in out) for o in outcomes]]
        if [to_int(c, f"{where}, total") for c in total_row[1:2 + len(outcomes)]] != sums:
            raise CaptureError(f"{where}: the total row is not the column sums")
    return out


def _greedy_model(text: str, decoding: str, what: str) -> str:
    setup = section(text, "Setup")
    if kv(setup, "decoding", f"{what} setup") != decoding:
        raise CaptureError(f"{what} is not a greedy capture")
    if not has_section(text, LAST_SECTION):
        raise CaptureError(f"{what} has no {LAST_SECTION!r} section: still being written?")
    return kv(setup, "model", f"{what} setup")


def parse_score_outcomes(text: str) -> Outcomes:
    """r3b: our three kinds, from a greedy ``tinytools score`` capture."""
    model = _greedy_model(text, "greedy (argmax)", "the score capture")
    calls = _outcome_rows(section(text, CALL_SECTION), "kind", CALL_OUTCOMES, OUR_CALL_ROWS, [],
                          "our call-needing tasks", True, True)
    no_fit = _outcome_rows(section(text, NO_FIT_SECTION), "kind", NO_FIT_OUTCOMES,
                           OUR_NO_FIT_ROWS, [], "our no-tool-fits tasks", False, False)
    return Outcomes(model, tuple(calls + no_fit))


def parse_bfcl_outcomes(text: str) -> Outcomes:
    """r3a: BFCL's five categories, from a greedy ``tinytools bfcl-score`` capture."""
    model = _greedy_model(text, "greedy", "the BFCL capture")
    calls = _outcome_rows(section(text, CALL_SECTION), "category", CALL_OUTCOMES,
                          BFCL_CALL_ROWS, [], "BFCL's call-needing categories", True, True)
    no_fit = _outcome_rows(section(text, NO_FIT_SECTION), "category", NO_FIT_OUTCOMES,
                           BFCL_NO_FIT_ROWS, ["bfcl right"], "BFCL irrelevance", False, False)
    return Outcomes(model, tuple(calls + no_fit))


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------

MONO = "DejaVu Sans Mono"  # ships with matplotlib, so a Mac and a Linux box draw alike
MONO_ADVANCE = 0.602       # DejaVu Sans Mono's advance width, in ems

# The outcome ramps, one per theme: warm neutrals (never an arm's colour: grey
# untrained, blue SFT, green control, orange post 10), stepped in CIE L* so the
# right answer is the highest-contrast fill on either surface. Light theme: right
# darkest (L* 28), then 44, 59, 71, 82, no call palest (92). Dark theme, reversed:
# right lightest (L* 89), then 74, 59, 48, 39, no call darkest (30; every bar has a
# 1 px mid-grey outline, so its end stays visible). Wrong arguments and wrong
# number of calls, side by side in BFCL's parallel rows, are 15 L* apart in both.
# On no-tool-fits tasks "declined" is right and takes right's colour, and "called
# anyway" (a function where none fits) takes wrong function's grey, hatched in F3
# (CALLED_ANYWAY_HATCH) so no fill there means two outcomes.
_RAMP_ORDER = (RIGHT, WRONG_ARGUMENTS, WRONG_COUNT, WRONG_FUNCTION, UNPARSEABLE, NO_CALL)
_RAMPS = {
    "light": ("#494137", "#70665d", "#978c82", "#b7aca1", "#d5cabf", "#f2e6db"),
    "dark": ("#e9ded2", "#bfb4a9", "#978c82", "#7a7066", "#645a51", "#4e453c"),
}


def outcome_colours(theme: Theme) -> dict[str, str]:
    """Each outcome's fill on this theme's surface (see the ramps above)."""
    out = dict(zip(_RAMP_ORDER, _RAMPS[theme.name], strict=True))
    out[DECLINED] = out[RIGHT]
    out[CALLED_ANYWAY] = out[WRONG_FUNCTION]
    return out


CALLED_ANYWAY_HATCH = "////"
# Drawn left to right: right first, so every bar's right share starts at 0.
CALL_ORDER = (RIGHT, WRONG_ARGUMENTS, WRONG_COUNT, WRONG_FUNCTION, UNPARSEABLE, NO_CALL)
NO_FIT_ORDER = (DECLINED, CALLED_ANYWAY)


def tint(theme: Theme) -> str:
    """A quiet fill for highlighting text on the surface (ink from ``ink_for``)."""
    return "#e8e4da" if theme.name == "light" else "#45413a"


def canvas(w: float, h: float):
    """A figure whose one axes fills it, so data units are inches."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, edge, *, fill="none", lw=1.4, dashed=False, z=2, r=0.08):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fill, edgecolor=edge, linewidth=lw,
                                linestyle=(0, (3, 2)) if dashed else "solid", zorder=z))


def arrow(ax, x0, y0, x1, y1, color, *, lw=1.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=13))


_WIDTHS: dict[float, float] = {}


def char_width(size: float) -> float:
    """One monospace character's width in inches at ``size`` points, as rendered.

    Measured, not taken from the font's advance (``MONO_ADVANCE``): the
    renderer rounds each glyph's advance to whole pixels at the figure's dpi,
    so a typed advance drifts by a character over a long line and highlight
    bands land beside their text.
    """
    if size not in _WIDTHS:
        fig = plt.figure(dpi=plt.rcParams["figure.dpi"])
        n = 200
        t = fig.text(0, 0, "M" * n, fontsize=size, family=MONO)
        _WIDTHS[size] = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi / n
        plt.close(fig)
    return _WIDTHS[size]


def wrap_offsets(text: str, width: int) -> list[tuple[int, str]]:
    """``text`` broken into lines of at most ``width`` characters, each with its
    offset in ``text``. Breaks after the last space that fits (mid-word if
    none), keeps hard newlines; the pieces put back together give ``text``."""
    out, pos = [], 0
    for line in text.split("\n"):
        while len(line) > width:
            cut = line.rfind(" ", 0, width) + 1 or width
            out.append((pos, line[:cut]))
            pos += cut
            line = line[cut:]
        out.append((pos, line))
        pos += len(line) + 1
    return out


def mono(ax, x: float, y_top: float, text: str, *, width: int, size: float, color: str,
         spans: list[tuple[int, int, str]] = (), bold_spans: bool = True,
         line_h: float | None = None) -> float:
    """Draw ``text`` in monospace from ``(x, y_top)`` down, wrapped at ``width``.

    ``spans`` are ``(start, end, fill)`` character ranges of ``text`` drawn on
    a filled band with ink from the fill's luminance. Returns the y of the
    last line's bottom.
    """
    cw = char_width(size)
    lh = line_h or size * 1.5 / 72
    lines = wrap_offsets(text, width)
    for i, (off, line) in enumerate(lines):
        y = y_top - (i + 0.5) * lh
        marks = [""] * len(line)
        for a, b, fill in spans:
            for c in range(max(a, off), min(b, off + len(line))):
                marks[c - off] = fill
        # runs of equal marking, drawn piece by piece at their column
        c = 0
        while c < len(line):
            d = c
            while d < len(line) and marks[d] == marks[c]:
                d += 1
            piece, fill = line[c:d], marks[c]
            if fill:
                ax.add_patch(Rectangle((x + c * cw, y - 0.47 * lh), (d - c) * cw, 0.94 * lh,
                                       facecolor=fill, edgecolor="none", zorder=3))
            if piece.strip():
                ax.text(x + c * cw, y, piece, ha="left", va="center", fontsize=size,
                        family=MONO, color=ink_for(fill) if fill else color, zorder=5,
                        fontweight="bold" if (fill and bold_spans) else "normal")
            c = d
    return y_top - len(lines) * lh


def mono_height(text: str, width: int, size: float) -> float:
    return len(wrap_offsets(text, width)) * size * 1.5 / 72


# --------------------------------------------------------------------------
# F1: one call's round trip
# --------------------------------------------------------------------------


# The tool list's solid fill, the same in both themes (the muted grey: 3.5:1 on the light
# surface, 4.8:1 on the dark), on the token bar and behind the tool list in the prompt
# text, so the two read as the same thing; its ink comes from plotting.ink_for.
TOOL_LIST_FILL = "#898781"


def figure_round_trip(theme: Theme, rt: RoundTrip, out: Path | None = None) -> Path:
    """Program lane left, model lane right; every crossing between them is text."""
    ink, sec = theme.ink, theme.secondary
    grey = theme.muted  # the untrained model
    band = tint(theme)
    W = 12.8
    fig, ax = canvas(W, 11.0)
    size = 9.0
    cw = char_width(size)
    lh = size * 1.5 / 72

    px0, px1 = 0.2, 7.75          # program lane
    mx0, mx1 = 8.85, W - 0.2      # model lane
    top = 10.7

    # lane headers and the model lane's shading
    ax.text(px0, top, "A program", ha="left", va="center", fontsize=13, fontweight="bold",
            color=ink)
    ax.text(px0 + 1.15, top, "builds the prompt, parses the reply, runs the tool",
            ha="left", va="center", fontsize=11, color=sec)
    ax.text(mx0, top, "The model", ha="left", va="center", fontsize=13, fontweight="bold",
            color=ink)
    ax.text(mx0 + 1.15, top, "reads text, writes text", ha="left", va="center",
            fontsize=11, color=sec)

    def card(x0, x1, y_top, height, title, edge, *, fill="none"):
        box(ax, x0, y_top - height, x1 - x0, height, edge, fill=fill, lw=1.5)
        ax.text(x0 + 0.6, y_top - 0.27, title, ha="left", va="center", fontsize=11.2,
                fontweight="bold", color=ink, zorder=5)

    def step(x, y, k):
        ax.add_patch(plt.Circle((x, y), 0.15, facecolor="none", edgecolor=sec, lw=1.3, zorder=5))
        ax.text(x, y, str(k), ha="center", va="center", fontsize=10, color=sec,
                fontweight="bold", zorder=6)

    # -- 1: the prompt -----------------------------------------------------------
    inner = px1 - px0 - 0.36
    label_w = 1.6   # the gutter for two levels of brackets: parts, and the tool list
    chars = int((inner - label_w) / cw)
    excerpt, tools_span, req_span = prompt_excerpt(rt.prompt, chars)
    body_h = mono_height(excerpt, chars, size)
    c1_h = 0.55 + body_h + 0.3 + 0.35  # the prompt, then one token bar
    c1_top = top - 0.35
    card(px0, px1, c1_top, c1_h, "The chat template puts the tool list and the request "
         "into one prompt", sec)
    step(px0 + 0.33, c1_top - 0.27, 1)
    y_text = c1_top - 0.55
    mono(ax, px0 + 0.18, y_text, excerpt, width=chars, size=size, color=sec,
         spans=[(tools_span[0], tools_span[1], TOOL_LIST_FILL),
                (req_span[0], req_span[1], band)],
         bold_spans=False)
    # the right gutter: each part of the prompt under a bracket with its name (the
    # readable view's), and the tool list's own bracket nested inside [tools], nearer the
    # text; turn-marker lines have none. Strokes and labels in the theme's text grey.
    lines = wrap_offsets(excerpt, chars)

    def rows_of(span):
        rows = [i for i, (off, line) in enumerate(lines)
                if off < span[1] and off + len(line) > span[0]]
        return rows[0], rows[-1]

    def bracket(x, r0, r1):
        y0 = y_text - r0 * lh - 0.03
        y1 = y_text - (r1 + 1) * lh + 0.03
        ax.plot([x, x + 0.06, x + 0.06, x], [y0, y0, y1, y1], color=sec, lw=1.0, zorder=4)

    def label(x, y, words):
        for j, w in enumerate(words):
            ax.text(x, y + (len(words) - 1) * 0.1 - j * 0.2, w, ha="left", va="center",
                    fontsize=10, color=sec, zorder=5)

    lx_in = px0 + 0.18 + chars * cw + 0.1     # the tool list's bracket
    lx_out = lx_in + 0.14                     # the parts' brackets
    lx_lab = lx_out + 0.16                    # every label
    t0, t1 = rows_of(tools_span)
    bracket(lx_in, t0, t1)
    label(lx_lab, y_text - (t0 + t1 + 1) / 2 * lh, ["the tool list"])
    for name, span in part_spans(rt.prompt, rt.prompt_exact, chars):
        r0, r1 = rows_of(span)
        bracket(lx_out, r0, r1)
        if name == "tools":  # its name over the rows above the nested tool list
            if t0 <= r0 or t1 > r1:
                raise CaptureError("layout: the tool list is not inside [tools]")
            label(lx_lab, y_text - (r0 + t0) / 2 * lh, [f"[{name}]"])
        elif name == "user":
            label(lx_lab, y_text - (r0 + r1 + 1) / 2 * lh, [f"[{name}]", "the request"])
        else:
            label(lx_lab, y_text - (r0 + r1 + 1) / 2 * lh, [f"[{name}]"])

    # token bars, one scale and one left edge: the whole prompt an outline, the tool list
    # a solid fill inside it (the same encoding in both themes)
    by = c1_top - 0.55 - body_h - 0.3
    bx0 = px0 + 0.18
    bar_w = inner - 2.3
    per = bar_w / rt.prompt_tokens
    bar_h = 0.3
    ax.add_patch(Rectangle((bx0, by - bar_h / 2), rt.prompt_tokens * per, bar_h,
                           facecolor="none", edgecolor=sec, lw=1.1, zorder=4))
    ax.add_patch(Rectangle((bx0, by - bar_h / 2), rt.tool_list_tokens * per, bar_h,
                           facecolor=TOOL_LIST_FILL, edgecolor="none", zorder=3))
    ax.text(bx0 + rt.prompt_tokens * per + 0.1, by, f"{rt.prompt_tokens:,} tokens in the prompt",
            ha="left", va="center", fontsize=10.5, color=ink, zorder=5)
    t = ax.text(bx0 + 0.1, by, f"{rt.tool_list_tokens:,} of them, the tool list", ha="left",
                va="center", fontsize=10.5, color=ink_for(TOOL_LIST_FILL), zorder=5)
    if text_width(fig, t) + 0.2 > rt.tool_list_tokens * per:
        raise CaptureError("layout: the tool list's label is wider than its bar")
    c1_bottom = c1_top - c1_h

    # -- 2: the model writes text -------------------------------------------------
    mchars = int((mx1 - mx0 - 0.36) / cw)
    reply_h = mono_height(rt.reply, mchars, size)
    note2 = [f"it picks {rt.call[0]},", f"one of the {count_tools(rt.prompt)} tools offered"]
    c2_h = 0.55 + reply_h + 0.55 + 0.2 * (len(note2) - 1)
    c2_top = c1_bottom + 1.35
    model_fill = theme.grid
    card(mx0, mx1, c2_top, c2_h, "The model writes text", grey, fill=model_fill)
    step(mx0 + 0.33, c2_top - 0.27, 2)
    mono(ax, mx0 + 0.18, c2_top - 0.55, rt.reply, width=mchars, size=size, color=ink)
    for j, line in enumerate(note2):  # two lines: one is wider than the card
        ax.text(mx0 + 0.18, c2_top - c2_h + 0.25 + 0.2 * (len(note2) - 1 - j), line,
                ha="left", va="center", fontsize=10, color=sec, zorder=5)
    y_a1 = c2_top - 0.27
    if not c1_bottom + 0.2 < y_a1 < c1_top - 0.2:
        raise CaptureError("layout: the prompt arrow misses card 1")
    arrow(ax, px1, y_a1, mx0, y_a1, sec)
    ax.text((px1 + mx0) / 2, y_a1 + 0.17, "text", ha="center", va="center", fontsize=10.5,
            color=sec, fontweight="bold")

    # -- 3: a program parses it -----------------------------------------------------
    name, args = rt.call
    parsed = "\n".join([f"name       {name}"] + [
        f"{'arguments' if i == 0 else '':<10} {k} = {json.dumps(v)}"
        for i, (k, v) in enumerate(args.items())])
    pchars = int((px1 - px0 - 0.36) / cw)
    wrong = differing_arguments(rt.reference[1], args) if rt.reference[0] == name else []
    notes = call_note(rt.reference[1], args, wrong, rt.exact, rt.execution) if wrong else []
    c3_h = 0.55 + mono_height(parsed, pchars, size) + (0.3 + 0.22 * len(notes) if notes else 0.2)
    c3_top = c2_top - c2_h + 0.45 - 0.05
    c3_top = min(c3_top, c1_bottom - 0.45)
    card(px0, px1, c3_top, c3_h, "A program parses the text into a call", sec)
    step(px0 + 0.33, c3_top - 0.27, 3)
    spans = []
    if wrong:
        off = 0
        for line in parsed.split("\n"):
            for k in wrong:
                if k in args and re.search(rf"\b{re.escape(k)} = ", line):
                    spans.append((off + 11, off + len(line), band))
            off += len(line) + 1
    mono(ax, px0 + 0.18, c3_top - 0.55, parsed, width=pchars, size=size, color=ink, spans=spans)
    for j, line in enumerate(notes):
        ax.text(px0 + 0.18, c3_top - c3_h + 0.25 + 0.22 * (len(notes) - 1 - j), line,
                ha="left", va="center", fontsize=10, color=sec, zorder=5)
    y_a2 = c3_top - 0.27
    if not c2_top - c2_h + 0.1 < y_a2 < c2_top - 0.1:
        # the reply arrow must leave the model's card: move card 3 up under it
        raise CaptureError("layout: the reply arrow misses card 2")
    arrow(ax, mx0, y_a2, px1, y_a2, grey)
    ax.text((px1 + mx0) / 2, y_a2 + 0.17, "text", ha="center", va="center", fontsize=10.5,
            color=sec, fontweight="bold")

    # -- 4: runs the tool, feeds the result back ------------------------------------
    c4_h = 0.55 + mono_height(rt.fed_back, pchars, size) + 0.2
    c4_top = c3_top - c3_h - 0.5
    arrow(ax, (px0 + px1) / 2, c3_top - c3_h, (px0 + px1) / 2, c4_top, sec)
    card(px0, px1, c4_top, c4_h, f"It runs {name}, and writes the result into the "
         "conversation as text", sec)
    step(px0 + 0.33, c4_top - 0.27, 4)
    mono(ax, px0 + 0.18, c4_top - 0.55, rt.fed_back, width=pchars, size=size, color=ink)

    # -- 5: back to the model -----------------------------------------------------
    c5_h = 0.85
    y_a3 = c4_top - c4_h / 2
    c5_top = y_a3 + 0.27
    card(mx0, mx1, c5_top, c5_h, "The model reads it", grey, fill=model_fill)
    step(mx0 + 0.33, c5_top - 0.27, 5)
    ax.text(mx0 + 0.18, c5_top - 0.62, "as more prompt, and writes again", ha="left",
            va="center", fontsize=10.5, color=sec, zorder=5)
    arrow(ax, px1, y_a3, mx0, y_a3, sec)
    ax.text((px1 + mx0) / 2, y_a3 + 0.17, "text", ha="center", va="center", fontsize=10.5,
            color=sec, fontweight="bold")

    bottom = min(c4_top - c4_h, c5_top - c5_h) - 0.15
    ax.set_ylim(bottom, top + 0.3)
    fig.set_size_inches(W, top + 0.3 - bottom)
    return save_both(fig, "tool-call-round-trip", theme, out)


def call_note(ref: dict, got: dict, differ: list[str], exact: bool,
              execution: bool) -> list[str]:
    """Card 3's note on the arguments that differ from the reference, built from the
    verdicts: wrong ones when execution match fails, harmless ones when it passes."""
    if not differ:
        raise ValueError("no differing arguments to note")
    if exact:
        raise CaptureError("exact match passed, yet arguments differ")
    extra = [k for k in differ if k not in ref]
    if execution:
        what = []
        if extra:
            what.append(f"{join_names(extra)}: not in the reference call")
        rest = [k for k in differ if k in ref]
        if rest:
            what.append(f"{join_names(rest)}: written differently from the reference")
        return ["; ".join(what) + ". Exact match says no, execution match yes.",
                "The program parses and runs the call as written, right or wrong."]
    return [f"{join_names(differ)}: not what the request asked for. "
            "The program parses and runs the call as written."]


def count_tools(prompt: str) -> int:
    lines = prompt.split("\n")
    try:
        return lines.index("</tools>") - lines.index("<tools>") - 1
    except ValueError:
        raise CaptureError("the prompt has no <tools> block") from None


# --------------------------------------------------------------------------
# F2: three calls, two checks
# --------------------------------------------------------------------------


def two_checks_claims(calls: list[CheckedCall]) -> None:
    """The figure's shape assumes: one passes both, one passes execution only,
    one fails both. Raise if check-demo printed anything else."""
    got = [(c.exact, c.execution) for c in calls]
    if got != [(True, True), (False, True), (False, False)]:
        raise CaptureError(f"check-demo's verdicts are {got}, not pass both / "
                           "execution only / fail both")


def compared_label(compared: str) -> str:
    """The note under an execution-match pill: a search's line shortened to its counts
    (``documents found: 1 vs 4 (different)`` -> ``documents found: 1 vs 4``);
    the calculator's and the calendar's as printed."""
    m = re.fullmatch(r"(\w+) found: (\d+) vs (\d+) \((?:the same|different)\)", compared)
    if m:
        return f"{m.group(1)} found: {m.group(2)} vs {m.group(3)}"
    if "found" in compared:
        raise CaptureError(f"execution match compared: {compared!r} is not in the printed format")
    return compared


def figure_two_checks(theme: Theme, calls: list[CheckedCall], out: Path | None = None) -> Path:
    two_checks_claims(calls)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    band = tint(theme)
    yes_fill = outcome_colours(theme)[RIGHT]
    W = 12.8
    size = 9.2
    cw = char_width(size)
    tx = 0.2                  # text column
    lab_w = 1.0               # "reference" / "checked" labels
    cx = tx + lab_w           # where the calls start
    chars = int((9.3 - cx) / cw)
    ex_x, run_x = 10.25, 11.75  # badge column centres
    fig, ax = canvas(W, 9.0)
    top = 8.8
    ax.text(ex_x, top, "exact match", ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=ink)
    ax.text(run_x, top, "execution match", ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=ink)

    def badge(x, y, ok):
        """'yes' a filled pill with a 1 px outline in the text colour; 'no' outlined."""
        w, h = 0.78, 0.36
        box(ax, x - w / 2, y - h / 2, w, h, ink if ok else muted,
            fill=yes_fill if ok else "none", lw=0.72 if ok else 1.3, r=0.12)
        ax.text(x, y, "yes" if ok else "no", ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=ink_for(yes_fill) if ok else sec, zorder=5)

    y = top - 0.35
    for c in calls:
        ax.plot([tx, W - 0.2], [y, y], color=theme.grid, lw=1.0, zorder=1)
        y -= 0.33
        ax.text(tx, y, f"{c.number}.  {c.title[0].upper()}{c.title[1:]}", ha="left",
                va="center", fontsize=11.5, fontweight="bold", color=ink)
        y -= 0.34
        ax.text(tx, y, "request", ha="left", va="center", fontsize=10, color=muted)
        ax.text(cx, y, c.request, ha="left", va="center", fontsize=10.5, color=ink)
        y -= 0.3
        row_top = y + 0.1
        ax.text(tx, y + 0.12 - 0.5 * size * 1.5 / 72, "reference", ha="left", va="center", fontsize=10, color=muted)
        y = mono(ax, cx, y + 0.12, c.reference_text, width=chars, size=size, color=sec) - 0.08
        ax.text(tx, y - 0.5 * size * 1.5 / 72, "checked", ha="left", va="center", fontsize=10, color=muted)
        diff = (differing_arguments(c.reference[1], c.checked[1])
                if c.reference[0] == c.checked[0] else [])
        spans = [(*argument_span(c.checked_text, k, c.checked[1][k]), band)
                 for k in diff if k in c.checked[1]]
        y = mono(ax, cx, y, c.checked_text, width=chars, size=size, color=ink, spans=spans)
        notes = []
        if diff:
            notes.append(f"differs in {join_names(diff)}")
        if list(c.reference[1]) != list(c.checked[1]) and set(c.reference[1]) == set(c.checked[1]):
            notes.append("arguments in another order")
        if notes:
            y -= 0.2
            ax.text(cx, y, "; ".join(notes), ha="left", va="center", fontsize=10, color=sec)
        mid = (row_top + y) / 2
        badge(ex_x, mid + 0.12, c.exact)
        badge(run_x, mid + 0.12, c.execution)
        ax.text(run_x, mid - 0.25, compared_label(c.compared), ha="center", va="center",
                fontsize=9.5, color=sec)
        y -= 0.3
    ax.plot([tx, W - 0.2], [y, y], color=theme.grid, lw=1.0, zorder=1)
    ax.set_ylim(y - 0.1, top + 0.3)
    fig.set_size_inches(W, top + 0.4 - y)
    return save_both(fig, "two-checks", theme, out)


# --------------------------------------------------------------------------
# F3: the untrained model's outcomes, per category
# --------------------------------------------------------------------------


def outcome_groups(bfcl: Outcomes, ours: Outcomes) -> list[tuple[str, list[tuple[str, OutcomeRow]]]]:
    """F3's groups, in section 3's order: our tasks, then BFCL, then no tool fits
    (ours above BFCL irrelevance)."""
    return [
        ("Our tasks, a call is needed", [(r.label, r) for r in ours.rows if r.needs_call]),
        ("BFCL, a call is needed", [(r.label, r) for r in bfcl.rows if r.needs_call]),
        ("No tool fits: declining is right",
         [(f"ours: {r.label}", r) for r in ours.rows if not r.needs_call]
         + [(f"BFCL {r.label}", r) for r in bfcl.rows if not r.needs_call]),
    ]


def figure_untrained_outcomes(theme: Theme, bfcl: Outcomes, ours: Outcomes,
                              out: Path | None = None) -> Path:
    if bfcl.model != ours.model:
        raise CaptureError(f"the BFCL capture scores {bfcl.model}, ours {ours.model}")
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    colours = outcome_colours(theme)
    groups = outcome_groups(bfcl, ours)
    W = 12.8
    fig, ax = canvas(W, 8.0)
    x0, x1 = 2.6, 10.6
    bar_h, row_gap, group_gap = 0.42, 0.2, 0.2
    top = 7.0
    ax.text(0.2, top + 0.75, f"Every greedy reply of the untrained {ours.model.split('/')[-1]}, "
            "by outcome", ha="left", va="center", fontsize=13.5, fontweight="bold", color=ink)

    # legend: the call-needing outcomes, then the two no-fit ones
    def legend(y, items):
        x = x0
        for o, label in items:
            ax.add_patch(Rectangle((x, y - 0.09), 0.26, 0.18, facecolor=colours[o],
                                   edgecolor=muted, lw=0.6, zorder=3,
                                   hatch=CALLED_ANYWAY_HATCH if o == CALLED_ANYWAY else None))
            t = ax.text(x + 0.34, y, label, ha="left", va="center", fontsize=10.5, color=sec)
            x += 0.34 + text_width(fig, t) + 0.35
    legend(top + 0.32, [(o, o) for o in CALL_ORDER])

    y = top - 0.2
    for gi, (title, rows) in enumerate(groups):
        if gi:
            y -= group_gap
        ax.text(0.2, y, title, ha="left", va="center", fontsize=11.2, fontweight="bold",
                color=ink)
        if gi == 2:
            legend(y, [(DECLINED, "declined (right here)"), (CALLED_ANYWAY, CALLED_ANYWAY)])
        y -= 0.42
        for label, r in rows:
            order = CALL_ORDER if r.needs_call else NO_FIT_ORDER
            ax.text(x0 - 0.15, y, label, ha="right", va="center", fontsize=10.5, color=ink)
            x = x0
            unlabelled = []  # segments too thin for their count: named beside the bar
            for o in order:
                n = r.counts[o]
                if n == 0:
                    continue
                w = (x1 - x0) * n / r.n
                fill = colours[o]
                hatched = o == CALLED_ANYWAY
                ax.add_patch(Rectangle((x, y - bar_h / 2), w, bar_h, facecolor=fill,
                                       edgecolor=theme.surface, lw=1.0, zorder=3,
                                       hatch=CALLED_ANYWAY_HATCH if hatched else None))
                t = f"{n}"
                if w >= 0.14 * len(t) + 0.1:
                    ax.text(x + w / 2, y, t, ha="center", va="center", fontsize=9.5,
                            color=ink_for(fill), zorder=5,
                            bbox=dict(boxstyle="round,pad=0.15", facecolor=fill,
                                      edgecolor="none") if hatched else None)
                else:
                    unlabelled.append(f"{n} {o}")
                x += w
            # the whole bar outlined, so a fill close to the surface keeps its edge
            ax.add_patch(Rectangle((x0, y - bar_h / 2), x1 - x0, bar_h, facecolor="none",
                                   edgecolor=muted, lw=0.72, zorder=4))
            right = f"{_right(r)} of {r.n} right"
            if not unlabelled:
                ax.text(x1 + 0.15, y, right, ha="left", va="center", fontsize=10, color=sec)
            else:  # the right count above, the thin segments' counts below, a leader
                ax.text(x1 + 0.15, y + 0.11, right, ha="left", va="center", fontsize=10,
                        color=sec)
                ax.plot([x1 + 0.02, x1 + 0.11], [y - 0.13, y - 0.13], color=muted, lw=0.8)
                ax.text(x1 + 0.15, y - 0.13, ", ".join(unlabelled), ha="left", va="center",
                        fontsize=8.8, color=ink)
            y -= bar_h + row_gap
    # share axis under the bars
    y_axis = y + row_gap - 0.05
    ax.plot([x0, x1], [y_axis, y_axis], color=theme.axis, lw=0.8)
    for k in range(0, 101, 25):
        xx = x0 + (x1 - x0) * k / 100
        ax.plot([xx, xx], [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
        ax.text(xx, y_axis - 0.2, f"{k}%", ha="center", va="center", fontsize=9.5, color=muted)
    ax.text((x0 + x1) / 2, y_axis - 0.46, "share of the category's replies (counts where they fit)",
            ha="center", va="center", fontsize=10, color=sec)
    bottom = y_axis - 0.65
    ax.set_ylim(bottom, top + 1.0)
    fig.set_size_inches(W, top + 1.0 - bottom)
    return save_both(fig, "untrained-outcomes", theme, out)


def _right(r: OutcomeRow) -> int:
    return r.counts[RIGHT] if r.needs_call else r.counts[DECLINED]


def text_width(fig, t) -> float:
    """A text artist's rendered width in inches."""
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    return bb.width / fig.dpi


# --------------------------------------------------------------------------
# F4: what SFT trains
# --------------------------------------------------------------------------


def figure_what_sft_trains(theme: Theme, ex: SftExample, out: Path | None = None) -> Path:
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    blue, green = theme.series[0], theme.series[2]
    band = tint(theme)
    masked_fill = theme.grid
    W = 12.8
    fig, ax = canvas(W, 8.0)
    x0 = 2.0
    longest = max(sum(t.tokens for t in ex.real), sum(t.tokens for t in ex.control))
    per = (W - 0.3 - x0) / longest
    size = 9.2
    cw = char_width(size)
    top = 7.6

    # legend
    lx = x0
    for fill, edge, label in ((blue, blue, "scored (in the loss): real arm"),
                              (green, green, "scored: control"),
                              (masked_fill, theme.axis, "masked (read, not scored)")):
        ax.add_patch(Rectangle((lx, top - 0.09), 0.3, 0.18, facecolor=fill, edgecolor=edge,
                               lw=0.8, zorder=3))
        t = ax.text(lx + 0.4, top, label, ha="left", va="center", fontsize=10.5, color=sec)
        lx += 0.4 + text_width(fig, t) + 0.45

    def strip(y, turns, colour, label, sub):
        ax.text(0.2, y + 0.1, label, ha="left", va="center", fontsize=12, fontweight="bold",
                color=colour)
        ax.text(0.2, y - 0.17, sub, ha="left", va="center", fontsize=10, color=sec)
        x = x0
        h = 0.5
        spans = {}
        for t in turns:
            for n, scored in ((t.masked, False), (t.scored, True)):
                if n == 0:
                    continue
                w = n * per
                fill = colour if scored else masked_fill
                ax.add_patch(Rectangle((x, y - h / 2), w, h, facecolor=fill,
                                       edgecolor=theme.surface if scored else theme.axis,
                                       lw=0.8, zorder=3))
                spans.setdefault(t.role, []).append((x, x + w, scored, n))
                x += w
        return spans

    def above(spans, role, lines, y, *, inside=False):
        """Label a turn: inside its block if it fits, else above it."""
        xa, xb = spans[role][0][0], spans[role][-1][1]
        if inside:
            for j, line in enumerate(lines):
                ax.text(xa + 0.15, y + 0.1 - 0.22 * j, line, ha="left", va="center",
                        fontsize=10.2, color=ink_for(masked_fill), zorder=5)
            return
        for j, line in enumerate(lines):
            ax.text((xa + xb) / 2, y + 0.42 + 0.2 * (len(lines) - 1 - j), line,
                    ha="center", va="center", fontsize=10, color=sec, zorder=5)

    def assistant_labels(spans, y, colour):
        (ma, mb, _, mn), (sa, sb, _, sn) = spans["assistant"]
        # masked header: leader to the left; scored body: above
        ax.text(sb, y + 0.42, f"{sn} scored", ha="right", va="center", fontsize=10.2,
                color=colour, fontweight="bold")
        ax.text(sb, y + 0.62, f"assistant: {mn + sn} tokens, {mn} masked (header line, final newline)",
                ha="right", va="center", fontsize=10, color=sec)

    roles = [t.role for t in ex.real]
    if roles != ["system", "user", "assistant"]:
        raise CaptureError(f"the example's turns are {roles}, not system, user, assistant")
    for row in (ex.real, ex.control):
        sysr, user, asst = row
        if sysr.scored or user.scored or asst.masked == 0 or asst.scored == 0:
            raise CaptureError("the example is not masked the way the figure draws it")
    if ex.real[:2] != ex.control[:2]:
        raise CaptureError("the twin's system and user turns differ from the real row's")

    # -- real row ----------------------------------------------------------------
    y_real = top - 1.25
    sp = strip(y_real, ex.real, blue, "Real arm", "the row as written")
    sysr, user, asst = ex.real
    above(sp, "system", [f"system: {sysr.tokens} tokens, masked",
                         f"the tool list ({', '.join(ex.tools)})"], y_real, inside=True)
    ux = (sp["user"][0][0] + sp["user"][0][1]) / 2
    ax.text(ux, y_real + 0.42, f"user: {user.tokens}", ha="center", va="center",
            fontsize=10, color=sec)
    assistant_labels(sp, y_real, blue)

    # the real call, zoomed out of the scored block
    def zoom(spans, y, text, colour, card_top, extra_spans=(), note_lines=()):
        sa, sb = spans["assistant"][-1][0], spans["assistant"][-1][1]
        width = int((W - 0.3 - x0 - 0.36) / cw)
        h = 0.3 + mono_height(text, width, size) + 0.22 * len(note_lines) + (0.1 if note_lines else 0)
        cx0, cx1 = x0, W - 0.3
        ax.add_patch(Polygon([(sa, y - 0.25), (sb, y - 0.25), (cx1, card_top), (cx0, card_top)],
                             closed=True, facecolor=colour, alpha=0.10, edgecolor="none",
                             zorder=1))
        box(ax, cx0, card_top - h, cx1 - cx0, h, colour, lw=1.4)
        yb = mono(ax, cx0 + 0.18, card_top - 0.15, text, width=width, size=size, color=ink,
                  spans=list(extra_spans))
        for j, line in enumerate(note_lines):
            ax.text(cx0 + 0.18, yb - 0.17 - 0.22 * j, line, ha="left", va="center",
                    fontsize=10.2, color=sec, zorder=5)
        return card_top - h

    ax.text(0.2, y_real - 0.75, "its call:", ha="left", va="center", fontsize=10, color=sec)
    card_bottom = zoom(sp, y_real, ex.real_text, blue, y_real - 0.6)

    # the request, beside the row label
    # -- control row ---------------------------------------------------------------
    y_ctrl = card_bottom - 1.15
    sp2 = strip(y_ctrl, ex.control, green, "Control", "a random-call twin")
    sysc, userc, asstc = ex.control
    above(sp2, "system", [f"system: {sysc.tokens} tokens, masked", "the same as the real row, and so is the user turn"],
          y_ctrl, inside=True)
    ux = (sp2["user"][0][0] + sp2["user"][0][1]) / 2
    ax.text(ux, y_ctrl + 0.42, f"user: {userc.tokens}", ha="center", va="center",
            fontsize=10, color=sec)
    assistant_labels(sp2, y_ctrl, green)

    name, args = ex.control_call
    changed = [(*argument_span(ex.control_text, "name", name), band)]
    for k, v in args.items():
        changed.append((*argument_span(ex.control_text, k, v), band))
    notes = [f"tool drawn at random from the row's {len(ex.tools)}: {ex.drawn} "
             f"(the real call used {ex.replaced})"]
    if ex.source.startswith("another row"):
        notes.append(f"arguments copied from another row ({ex.copied_from})")
    else:
        notes.append(f"arguments: {ex.source}, from {ex.copied_from}")
    ax.text(0.2, y_ctrl - 0.75, "its call:", ha="left", va="center", fontsize=10, color=sec)
    bottom = zoom(sp2, y_ctrl, ex.control_text, green, y_ctrl - 0.6, changed, notes)

    # the request both rows answer
    ax.text(0.2, top - 0.5, "request:", ha="left", va="center", fontsize=10, color=muted)
    ax.text(x0, top - 0.5, ex.user, ha="left", va="center", fontsize=10.5, color=ink)

    ax.set_ylim(bottom - 0.15, top + 0.3)
    fig.set_size_inches(W, top + 0.45 - bottom)
    return save_both(fig, "what-sft-trains", theme, out)


# --------------------------------------------------------------------------
# F5: ToolACE's rows, down to the training rows (toolace-stats + sft-data)
# --------------------------------------------------------------------------

# sft-data's labels (sft.ROW_TYPES, sft.DROP_REASONS), as printed.
R_CALL_LABEL = "2+ tools, with a call"
R_NO_CALL_LABELS = ("no call, 2+ tools", "no call, 1 tool", "no call, empty tool list")
R_OUT_LABEL = "1 tool, with a call (left out)"
DROP_LABELS = {"an empty assistant turn": "with an empty reply turn",
               "a bracket-syntax call in a text turn": "with a call written in a text reply"}
NOT_JSON_LABEL = "tool list not JSON (format-variation row)"
SUB_NO_CALL = "no call (the three rows above)"
SUB_TRAINS = "all but the left-out rows"


@dataclass(frozen=True)
class Funnel:
    total: int
    chinese: int
    english: int
    not_json: int
    converted: int
    left_out: int  # one tool and a call
    offered: int   # rows of a training type, before the drops
    dropped: tuple[tuple[str, int], ...]  # (figure wording, rows), in sft-data's order
    each_arm: int
    with_call: int  # in each arm
    no_call: int    # in each arm, the same rows in both
    no_call_parts: tuple[int, ...] = ()  # no_call by tools offered: 2+, one, none


def parse_funnel(stats: str, sft_text: str) -> Funnel:
    """The row counts from ``toolace-stats`` and ``sft-data``, each subtraction checked."""
    f = section(stats, "The file")
    total = to_int(kv(f, "rows", "toolace-stats, The file"), "rows")
    lang = section(stats, "Language")
    chinese = to_int(kv(lang, "Chinese rows (dropped)", "Language"), "Chinese rows")
    english = to_int(kv(lang, "English rows", "Language"), "English rows")
    conv = section(stats, "English rows that do not convert, by reason")
    reasons = table(conv, ["reason", "rows"], "the conversion failures")
    if [r[0] for r in reasons] != [NOT_JSON_LABEL]:
        raise CaptureError(f"conversion failures {[r[0] for r in reasons]}: the funnel draws "
                           "only the not-JSON drop")
    not_json = to_int(reasons[0][1], "not JSON rows")
    converted = to_int(kv(conv, "rows converted", "the conversion"), "rows converted")

    lines = section(sft_text, "Which rows train")
    rows = table(lines, ["row type", "converted", "dropped", "each arm"], "Which rows train")
    by = {r[0]: r for r in rows}
    want = [R_CALL_LABEL, *R_NO_CALL_LABELS, R_OUT_LABEL, "total"]
    if [r[0] for r in rows] != want:
        raise CaptureError(f"Which rows train: rows {[r[0] for r in rows]}, expected {want}")

    def n(label, col):
        return to_int(by[label][col], f"Which rows train, {label}")

    if by[R_OUT_LABEL][2] != "-" or n(R_OUT_LABEL, 3) != 0:
        raise CaptureError("the left-out rows are not left out")
    drops = table(lines, ["reason", "rows"], "the dropped rows")
    if drops[-1][0] != "total" or [r[0] for r in drops[:-1]] != list(DROP_LABELS):
        raise CaptureError(f"dropped rows: reasons {[r[0] for r in drops]}")
    dropped = tuple((DROP_LABELS[r[0]], to_int(r[1], r[0])) for r in drops[:-1])
    fn = Funnel(
        total=total, chinese=chinese, english=english, not_json=not_json, converted=converted,
        left_out=n(R_OUT_LABEL, 1),
        offered=n("total", 1) - n(R_OUT_LABEL, 1),
        dropped=dropped, each_arm=n("total", 3),
        with_call=n(R_CALL_LABEL, 3), no_call=sum(n(lab, 3) for lab in R_NO_CALL_LABELS),
        no_call_parts=tuple(n(lab, 3) for lab in R_NO_CALL_LABELS))
    checks = [
        (fn.total - fn.chinese == fn.english, "rows - Chinese != English"),
        (fn.english - fn.not_json == fn.converted, "English - not JSON != converted"),
        (n("total", 1) == fn.converted, "sft-data's converted rows != toolace-stats'"),
        (fn.offered - sum(k for _, k in dropped) == fn.each_arm, "offered - dropped != each arm"),
        (sum(k for _, k in dropped) == to_int(drops[-1][1], "total") == n("total", 2),
         "the drop counts disagree"),
        (fn.with_call + fn.no_call == fn.each_arm, "with a call + no call != each arm"),
    ]
    # The printed subtotals are what the figure's labels quote (8,518 offered; no-call rows each arm).
    subs = {r[0]: r for r in table(lines, ["subtotal", "converted", "dropped", "each arm"],
                                   "the subtotals")}
    if list(subs) != [SUB_NO_CALL, SUB_TRAINS]:
        raise CaptureError(f"subtotals: rows {list(subs)}")
    checks += [
        (to_int(subs[SUB_TRAINS][1], SUB_TRAINS) == fn.offered, "printed subtotal != offered"),
        (to_int(subs[SUB_TRAINS][3], SUB_TRAINS) == fn.each_arm, "printed subtotal != each arm"),
        (to_int(subs[SUB_NO_CALL][3], SUB_NO_CALL) == fn.no_call, "printed subtotal != no call"),
    ]
    for ok, what in checks:
        if not ok:
            raise CaptureError(f"funnel: {what}")
    return fn


FUNNEL_GREY = {"light": ("#c9c6bd", "#9f9b91"), "dark": ("#6f6c66", "#57544f")}
# The one-tool no-call rows: the no-call grey under a hatch, no new colour (blue and green
# are the arms'). The hatch is darker than the grey on light, lighter on dark.
FUNNEL_HATCH = {"light": "#6f6b62", "dark": "#b3afa6"}
NO_CALL_TOOLS = ("2+ tools", "1 tool", "none")  # R_NO_CALL_LABELS' order, as the bracket says


def figure_toolace_funnel(theme: Theme, fn: Funnel, out: Path | None = None) -> Path:
    """Left-aligned bars on one scale; each drop a hollow outline to the bar's right."""
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    blue, green = theme.series[0], theme.series[2]
    grey, grey2 = FUNNEL_GREY[theme.name]
    W = 12.8
    fig, ax = canvas(W, 8.0)
    x0, x1 = 3.35, 8.6          # bar lane: x1 is 11,300 rows
    side = x1 + 0.25            # side labels for the drops
    per = (x1 - x0) / fn.total
    bar_h, step = 0.46, 0.86
    top = 7.6

    def bar(y, n, fill):
        ax.add_patch(Rectangle((x0, y - bar_h / 2), n * per, bar_h, facecolor=fill,
                               edgecolor="none", zorder=3))

    def count_in(x, y, text, fill, ha="left"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=10.5, color=ink_for(fill), zorder=5)

    def hollow(y, start, n, lines):
        """A dropped slice: outline only, from where the bar ends, and its label."""
        ax.add_patch(Rectangle((x0 + start * per, y - bar_h / 2), max(n * per, 0.025), bar_h,
                               facecolor="none", edgecolor=muted, lw=0.9, linestyle=(0, (3, 2)),
                               zorder=3))
        for j, line in enumerate(lines):
            ax.text(side, y + 0.11 * (len(lines) - 1) - 0.22 * j, line, ha="left",
                    va="center", fontsize=10, color=sec if j else ink, zorder=5)

    hatch = FUNNEL_HATCH[theme.name]
    one_tool = fn.no_call_parts[1]

    def no_call_segments(y):
        """The no-call rows split by tools offered, left to right: 2+, one (hatched), none;
        each labelled inside if its count fits, else above the bar."""
        start = fn.with_call
        spans, above = [], []
        for k, n in enumerate(fn.no_call_parts):
            ax.add_patch(Rectangle((x0 + start * per, y - bar_h / 2), n * per, bar_h,
                                   facecolor=grey, edgecolor="none", zorder=3,
                                   hatch="////" if k == 1 else None, hatchcolor=hatch))
            ax.add_patch(Rectangle((x0 + start * per, y - bar_h / 2), n * per, bar_h,
                                   facecolor="none", edgecolor=theme.surface, lw=1.0, zorder=4))
            mid = x0 + (start + n / 2) * per
            t = ax.text(mid, y, f"{n:,}", ha="center", va="center", fontsize=9.2,
                        color=ink_for(grey), zorder=6,
                        bbox=dict(boxstyle="square,pad=0.12", facecolor=grey, edgecolor="none"))
            if text_width(fig, t) + 0.04 > n * per:
                above.append((t, mid))
            spans.append((x0 + start * per, x0 + (start + n) * per))
            start += n
        # counts too wide for their segment go above the bar, spread apart (fan), each
        # with a leader to its segment when it had to move
        if above:
            gap = max(text_width(fig, t) for t, _ in above) + 0.1
            ya = y + bar_h / 2 + 0.17
            for (t, mid), xl in zip(above, fan([m for _, m in above], gap, x0, W - 0.2),
                                    strict=True):
                t.set_position((xl, ya))
                t.set_color(sec)
                t.set_bbox(None)
                if abs(xl - mid) > 0.03:
                    ax.plot([mid, xl], [y + bar_h / 2 + 0.01, ya - 0.08], color=sec, lw=0.7,
                            zorder=5)
        return spans

    def title(y, text, sub=None):
        ax.text(x0 - 0.15, y + (0.1 if sub else 0), text, ha="right", va="center",
                fontsize=10.8, color=ink, fontweight="bold")
        if sub:
            ax.text(x0 - 0.15, y - 0.15, sub, ha="right", va="center", fontsize=9.8, color=sec)

    ax.text(0.2, top + 0.45, "From ToolACE's rows to the rows each arm trains on",
            ha="left", va="center", fontsize=13.5, fontweight="bold", color=ink)
    ax.text(x0 + (x1 - x0) / 2, top - 0.05, "bar length = number of rows, one scale",
            ha="center", va="center", fontsize=9.8, color=muted)

    y = top - 0.6
    title(y, "ToolACE on Hugging Face")
    bar(y, fn.total, grey)
    count_in(x0 + 0.12, y, f"{fn.total:,} rows", grey)

    y -= step
    title(y, "English")
    bar(y, fn.english, grey)
    count_in(x0 + 0.12, y, f"{fn.english:,}", grey)
    hollow(y, fn.english, fn.chinese, [f"{fn.chinese:,} Chinese rows dropped"])

    y -= step
    title(y, "converted to Qwen's format")
    bar(y, fn.converted, grey)
    count_in(x0 + 0.12, y, f"{fn.converted:,}", grey)
    hollow(y, fn.converted, fn.not_json, [f"{fn.not_json:,} tool lists not in JSON, dropped"])

    y -= step
    title(y, "offer a choice, or make no call")
    bar(y, fn.offered, grey)
    count_in(x0 + 0.12, y, f"{fn.offered:,}", grey)
    hollow(y, fn.offered, fn.left_out,
           [f"{fn.left_out:,} rows with one tool and a call, left out:",
            "the control would always draw the right tool"])

    y -= step
    n_drop = sum(k for _, k in fn.dropped)
    title(y, "without broken turns")
    bar(y, fn.with_call, grey2)
    count_in(x0 + 0.12, y, f"{fn.with_call:,} with a call", grey2)
    spans = no_call_segments(y)
    hollow(y, fn.each_arm, n_drop,
           [f"{n_drop:,} rows dropped:",
            ", ".join(f"{k:,} {label}" for label, k in fn.dropped)])
    # a bracket under the three no-call segments, and what they offer
    ya, yb = y - bar_h / 2 - 0.05, y - bar_h / 2 - 0.12
    ax.plot([spans[0][0], spans[0][0], spans[-1][1], spans[-1][1]], [ya, yb, yb, ya],
            color=sec, lw=1.0)
    offers = [f"{n:,} offer {t}" if t != "none" else f"{n:,} offer none"
              for n, t in zip(fn.no_call_parts, NO_CALL_TOOLS, strict=True)]
    ax.text((spans[0][0] + spans[-1][1]) / 2, yb - 0.17, "no call: " + ", ".join(offers),
            ha="center", va="center", fontsize=9.6, color=sec)

    # the two arms, the same rows; only the call turns differ
    y -= step + 0.6
    ax.plot([0.2, W - 0.2], [y + step / 2 + 0.12, y + step / 2 + 0.12], color=theme.grid, lw=1.0)
    for label, call, colour in (("real arm", "ToolACE's call", blue),
                                ("control", "a random call", green)):
        title(y, f"{label}: {fn.each_arm:,}")
        bar(y, fn.with_call, colour)
        count_in(x0 + 0.12, y, f"{fn.with_call:,} with {call}", colour)
        no_call_segments(y)
        y -= step * 0.8 + 0.12
    # one bracket across both arms' no-call segments
    yb_top, yb_bot = y + 2 * (step * 0.8 + 0.12) + bar_h / 2, y + step * 0.8 + 0.12 - bar_h / 2
    bx = x0 + fn.each_arm * per + 0.1
    ax.plot([bx, bx + 0.07, bx + 0.07, bx], [yb_top, yb_top, yb_bot, yb_bot], color=sec, lw=1.0)
    ax.text(bx + 0.2, (yb_top + yb_bot) / 2 + 0.12, "no-call rows: the same rows in both arms",
            ha="left", va="center", fontsize=10, color=sec)
    ax.text(bx + 0.2, (yb_top + yb_bot) / 2 - 0.12, f"the {one_tool:,} hatched rows are the "
            "only one-tool rows left (§5)", ha="left", va="center", fontsize=10, color=sec)
    ax.text(x0, y + 0.15, "Every row is cut after its first call turn.", ha="left",
            va="center", fontsize=10, color=sec)
    bottom = y - 0.15
    ax.set_ylim(bottom, top + 0.8)
    fig.set_size_inches(W, top + 0.8 - bottom)
    return save_both(fig, "toolace-funnel", theme, out)


# --------------------------------------------------------------------------
# F5: section 5's effects (sft-report, r5d)
# --------------------------------------------------------------------------

R5D_TITLE = "The effects: three paired differences each (r5d)"
DIFF_HEADERS = ["difference", "points", "95% interval", "excludes 0"]
DIFF_LABELS = ("SFT - untrained", "control - untrained", "SFT - control")
# The four effects F5 draws (r5d's names), in the post's order; "right" is not one.
F5_EFFECTS = ("calling when a tool fits", "filling", "declining when none fits", "choosing")


@dataclass(frozen=True)
class Diff:
    label: str
    points: float
    lo: float
    hi: float
    excludes_zero: bool


@dataclass(frozen=True)
class EffectBlock:
    name: str
    harm_check: bool
    primary: int | None
    variable: str
    on: str
    n: int
    shares: dict[str, float]  # arm -> percent
    diffs: tuple[Diff, ...]


def pts(x: float) -> str:
    """A difference as ``effects.points`` prints it: signed, one decimal, ``0.0`` unsigned."""
    return "0.0" if round(x, 1) == 0 else f"{x:+.1f}"


def signed(cell: str, what: str) -> float:
    """``+12.4`` / ``-0.5`` / ``0.0`` as printed by ``effects.points``."""
    return float(match(r"[+-]?\d+\.\d", cell, what).group(0))


def one_decimal(printed: str) -> float:
    """A share r5d printed (``13.0`` or, where its points need it, ``0.63``) at one
    decimal, half up as ``effects.percent`` rounds: the figures show one decimal."""
    from decimal import ROUND_HALF_UP, Decimal

    return float(Decimal(printed).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def parse_effects(text: str) -> list[EffectBlock]:
    """Every block of r5d, each difference checked: its point inside its interval and
    "excludes 0" agreeing with the interval."""
    lines = section(text, R5D_TITLE)
    out = []
    for i, line in enumerate(lines):
        m = re.fullmatch(r"  (\S.*?)(?:  \[primary (\d)\])?", line)
        if not m or i + 3 >= len(lines) or not lines[i + 1].startswith("    1 = "):
            continue
        title = m.group(1)
        harm = title.endswith(" (harm check only)")
        name = title.removesuffix(" (harm check only)")
        where = f"r5d, {name}"
        on = match(r"    on (.+), (\d+) tasks", lines[i + 2], f"{where}, on")
        sh = match(r"    untrained (\d+\.\d+)%   SFT (\d+\.\d+)%   "
                   r"control (\d+\.\d+)%   \(seed means\)", lines[i + 3], f"{where}, shares")
        rows = table(lines, DIFF_HEADERS, where, start=i + 4)
        if [r[0] for r in rows] != list(DIFF_LABELS):
            raise CaptureError(f"{where}: differences {[r[0] for r in rows]}")
        diffs = []
        for r in rows:
            iv = match(r"\[([+-]?\d+\.\d), ([+-]?\d+\.\d)\]", r[2], f"{where}, {r[0]}")
            d = Diff(r[0], signed(r[1], where), float(iv.group(1)), float(iv.group(2)),
                     yes_no(r[3], f"{where}, {r[0]}"))
            if not d.lo <= d.points <= d.hi:
                raise CaptureError(f"{where}, {r[0]}: {d.points} outside [{d.lo}, {d.hi}]")
            if d.excludes_zero != (d.lo > 0 or d.hi < 0):
                raise CaptureError(f"{where}, {r[0]}: 'excludes 0' disagrees with the interval")
            diffs.append(d)
        out.append(EffectBlock(name, harm, int(m.group(2)) if m.group(2) else None,
                               lines[i + 1][len("    1 = "):], on.group(1), int(on.group(2)),
                               dict(zip(("untrained", "SFT", "control"),
                                        map(one_decimal, sh.groups()), strict=True)),
                               tuple(diffs)))
    if not out:
        raise CaptureError("r5d has no effect blocks")
    return out


def f5_blocks(blocks: list[EffectBlock]) -> list[EffectBlock]:
    """F5's rows: the four effects, in :data:`F5_EFFECTS` order, each set as r5d prints."""
    got = [b for e in F5_EFFECTS for b in blocks if b.name == e]
    missing = [e for e in F5_EFFECTS if not any(b.name == e for b in got)]
    if missing:
        raise CaptureError(f"r5d lacks {missing}")
    return got


def primary_summary(blocks: list[EffectBlock]) -> tuple[int, EffectBlock]:
    """How many distinct primaries r5d names, and its block named ``right`` (a primary,
    not one of F5's failure shares)."""
    primaries = {b.primary for b in blocks if b.primary}
    right = [b for b in blocks if b.name == "right"]
    if len(right) != 1 or right[0].primary is None:
        raise CaptureError(f"r5d: expected one primary block named 'right', found {len(right)}")
    return len(primaries), right[0]


# Each set's plain name in a row label, keyed by r5d's ``on`` text; its panel is the
# text's first word.
SET_WORDS = {"ours, tasks that need a call": "tasks that need a call",
             "ours, no tool fits": "tasks where no tool fits",
             "BFCL call items, pooled": "call items",
             "BFCL irrelevance": "irrelevance items"}
F5_PANELS = (("ours", "Our tasks"), ("BFCL", "BFCL"))
F5_ARMS = ("untrained", "SFT", "control")
ARROW_FONT = "DejaVu Sans"  # ships with matplotlib and has U+2192; Helvetica Neue lacks it


def effect_panels(blocks: list[EffectBlock]) -> list[tuple[str, list[EffectBlock]]]:
    """F5's two panels, ours then BFCL, each one block per effect in :data:`F5_EFFECTS`
    order (every effect is drawn on both)."""
    rows = f5_blocks(blocks)
    out = []
    for key, title in F5_PANELS:
        got = [b for b in rows if b.on.split(",")[0].split()[0] == key]
        if [b.name for b in got] != list(F5_EFFECTS):
            raise CaptureError(f"r5d, {title}: effects {[b.name for b in got]}, expected "
                               f"{list(F5_EFFECTS)}")
        out.append((title, got))
    return out


def effect_label(b: EffectBlock) -> str:
    """A row's label: what it counts and over what, e.g. ``wrong arguments (800 tasks that
    need a call)``."""
    if b.on not in SET_WORDS:
        raise CaptureError(f"r5d, {b.name}: no plain name for the set {b.on!r}")
    return f"{b.variable} ({b.n:,} {SET_WORDS[b.on]})"


def effect_values(b: EffectBlock) -> list[tuple[str, str]]:
    """A row's printed values, as (arm, text) pieces: untrained, SFT, control."""
    return [(a, f"{a} {b.shares[a]:.1f}%") for a in F5_ARMS]


def effects_subtitle(model: str, seeds: int) -> str:
    return (f"{model}, one greedy reply per task. SFT and the random-call control are each "
            f"the mean of {number_word(seeds)} seeds.")


def effects_alt(blocks: list[EffectBlock], model: str, seeds: int) -> str:
    """The figure's alt text, every value from the parsed blocks."""
    parts = []
    for title, rows in effect_panels(blocks):
        cells = "; ".join(f"{effect_label(b)}: " + ", ".join(t for _, t in effect_values(b))
                          for b in rows)
        parts.append(f"{title}: {cells}.")
    return (f"Two panels, our tasks and BFCL, one row per kind of failure, each on a 0 to "
            f"100% axis of the share of tasks with that failure (left is fewer failures), "
            f"for {model} untrained (open circle), after SFT (blue dot, an arrow from the "
            f"untrained value) and after the random-call control (green square); SFT and the "
            f"control are each a mean of {number_word(seeds)} seeds. " + " ".join(parts))


def figure_effects(theme: Theme, blocks: list[EffectBlock], model: str, seeds: int,
                   out: Path | None = None) -> Path:
    """Two panels (ours, BFCL), one row per failure kind: the share of tasks with it for
    the untrained model (open circle), SFT (blue dot, arrow from untrained) and the control
    (green square, a fixed step below so near-equal values stay apart), on one 0-100% axis;
    the three values printed under the row. Levels only: the paired differences and their
    intervals are r5d's receipts."""
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    blue, green = theme.series[0], theme.series[2]
    panels = effect_panels(blocks)
    colour = {"untrained": sec, "SFT": blue, "control": green}
    W = 13.0
    fig, ax = canvas(W, 8.0)
    margin, gap = 0.2, 0.7
    pw = (W - 2 * margin - gap) / 2
    pad = 0.12                   # the 0% and 100% markers stay inside the panel
    lane = 0.17                  # the control's lane, below untrained -> SFT
    ring, dot, square = 10.0, 7.0, 6.6   # marker sizes, points
    min_arrow = 0.28             # inches; a shorter move is drawn as dot-in-ring, no arrow

    def untrained_mark(x, y):
        ax.plot(x, y, marker="o", ms=ring, mfc="none", mec=sec, mew=1.4, zorder=4)

    def sft_mark(x, y):
        ax.plot(x, y, marker="o", ms=dot, color=blue, mec=blue, zorder=5)

    def control_mark(x, y):
        ax.plot(x, y, marker="s", ms=square, color=green, mec=green, zorder=5)

    top = 7.4
    ax.text(margin, top + 0.3, "Where SFT and the control left each kind of failure",
            ha="left", va="center", fontsize=13.5, fontweight="bold", color=ink)
    ax.text(margin, top - 0.04, effects_subtitle(model, seeds), ha="left", va="center",
            fontsize=10, color=sec)
    # legend
    ly, lx = top - 0.45, margin + 0.08
    for mark, label in ((untrained_mark, "untrained"), (sft_mark, "SFT"),
                        (control_mark, "random-call control"), (None, "SFT's change from untrained")):
        if mark is None:
            arrow(ax, lx - 0.08, ly, lx + 0.32, ly, blue, lw=1.4)
            lx += 0.32
        else:
            mark(lx, ly)
        t = ax.text(lx + 0.16, ly, label, ha="left", va="center", fontsize=10.8, color=sec)
        lx += 0.16 + text_width(fig, t) + 0.5
    pitch = 1.0
    y_title = ly - 0.5
    for p, (title, rows) in enumerate(panels):
        px = margin + p * (pw + gap)
        a0, a1 = px + pad, px + pw - pad

        def X(v, a0=a0, a1=a1):
            return a0 + (a1 - a0) * v / 100

        ax.text(px, y_title, title, ha="left", va="center", fontsize=12, fontweight="bold",
                color=ink)
        y = y_title - 0.42
        for b in rows:
            for a in F5_ARMS:
                if not 0 <= b.shares[a] <= 100:
                    raise CaptureError(f"{title}, {b.name}: {a} {b.shares[a]} off the axis")
            ax.text(px, y, effect_label(b), ha="left", va="center", fontsize=11, color=ink)
            ya, yb = y - 0.3, y - 0.3 - lane
            for k in range(0, 101, 25):
                ax.plot([X(k)] * 2, [ya + 0.12, yb - 0.12], color=theme.grid, lw=0.7,
                        zorder=0)
            ax.plot([a0, a1], [yb - 0.12] * 2, color=theme.grid, lw=0.7, zorder=0)
            u, s, c = (b.shares[a] for a in F5_ARMS)
            xu, xs = X(u), X(s)
            if abs(xs - xu) >= min_arrow:
                d = 1 if xs > xu else -1
                arrow(ax, xu + d * 0.075, ya, xs - d * 0.06, ya, blue, lw=1.4)
            untrained_mark(xu, ya)
            sft_mark(xs, ya)
            control_mark(X(c), yb)
            vx, vy = px, yb - 0.28
            for k, (a, text) in enumerate(effect_values(b)):
                if k:
                    font = {"family": ARROW_FONT} if k == 1 else {}
                    sep = ax.text(vx, vy, "  →  " if k == 1 else ",   ", ha="left",
                                  va="center", fontsize=10, color=muted, **font)
                    vx += text_width(fig, sep)
                t = ax.text(vx, vy, text, ha="left", va="center", fontsize=10,
                            color=colour[a])
                vx += text_width(fig, t)
            if vx > px + pw:
                raise CaptureError(f"{title}, {b.name}: values run past the panel")
            y -= pitch + lane
        y_axis = y + pitch + lane - 0.3 - lane - 0.6
        ax.plot([a0, a1], [y_axis, y_axis], color=theme.axis, lw=0.8)
        for k in range(0, 101, 25):
            ax.plot([X(k)] * 2, [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
            ax.text(X(k), y_axis - 0.2, f"{k}%", ha="center", va="center", fontsize=10,
                    color=muted)
        ax.text((a0 + a1) / 2, y_axis - 0.48, "share of tasks with this failure "
                "(left: fewer failures)", ha="center", va="center", fontsize=10.8, color=sec)
    bottom = y_axis - 0.7
    ax.set_ylim(bottom, top + 0.6)
    fig.set_size_inches(W, top + 0.6 - bottom)
    return save_both(fig, "sft-effects", theme, out)


# --------------------------------------------------------------------------
# F6: group movements against the noise floor (sft-report, r6a)
# --------------------------------------------------------------------------

R6A_FLOOR_TITLE = "r6a: untrained -> untrained again, the noise floor"
R6A_ARM_TITLE = "r6a: untrained -> {arm}, task by task"
MOVEMENTS = ("mixed -> all right", "all wrong -> mixed", "mixed -> all wrong",
             "all wrong -> all wrong")


@dataclass(frozen=True)
class Movement:
    name: str
    floor: float           # percent
    floor_lo: float
    floor_hi: float
    sft: float
    sft_beyond: Diff
    control: float
    control_beyond: Diff


@dataclass(frozen=True)
class Movements:
    n: int
    rows: tuple[Movement, ...]
    seeds: int          # SFT and the control: means of this many seeds (Setup)
    samples: int        # answers per task (r6a's samples line)
    temperature: str    # as printed, e.g. "1"


R6A_SETUP_TITLE = r"Groups of (\d+) on .* \(r6a\)"


def r6a_sampling(text: str) -> tuple[int, str]:
    """r6a's ``samples`` line (``8 per task at T=1, seed 0``): the group size and the
    temperature as printed; the section title's group size must agree."""
    hits = section_matching(text, R6A_SETUP_TITLE)
    if len(hits) != 1:
        raise CaptureError(f"expected one r6a setup section, found {len(hits)}")
    m, body = hits[0]
    s = match(r"(\d+) per task at T=(\d+(?:\.\d+)?), seed \d+", kv(body, "samples", "r6a"),
              "r6a, samples")
    if s.group(1) != m.group(1):
        raise CaptureError(f"r6a: groups of {m.group(1)} but {s.group(1)} samples per task")
    return int(s.group(1)), s.group(2)


def _pct(cell: str, what: str) -> float:
    return float(match(r"(\d+\.\d)%", cell, what).group(1))


def parse_movements(text: str) -> Movements:
    """r6a's movement tables on the tasks that need a call: the floor's, SFT's and the
    control's, each arm's floor column checked against the floor's own table."""
    lines = section(text, R6A_FLOOR_TITLE)
    hits = [r for r in (re.split(r"\s{2,}", x.strip()) for x in lines)
            if r and re.fullmatch(r"movement, need a call", r[0])]
    if len(hits) != 1:
        raise CaptureError("r6a floor: no 'movement, need a call' table")
    head = hits[0]
    n = to_int(match(r"share of (\d+)", head[1], "r6a floor header").group(1), "floor n")
    floor_rows = table(lines, head, "r6a floor")
    floor = {}
    for r in floor_rows:
        iv = match(r"\[(\d+\.\d), (\d+\.\d)\]", r[2], f"r6a floor, {r[0]}")
        floor[r[0]] = (_pct(r[1], r[0]), float(iv.group(1)), float(iv.group(2)))
    arms = {}
    for arm in ("SFT", "control"):
        where = f"r6a {arm}"
        body = section(text, R6A_ARM_TITLE.format(arm=arm))
        head = [f"movement, need a call ({n})", arm, "floor", "beyond", "95% interval"]
        got = {}
        for r in table(body, head, where):
            iv = match(r"\[([+-]?\d+\.\d), ([+-]?\d+\.\d)\]", r[4], f"{where}, {r[0]}")
            share, fl = _pct(r[1], f"{where}, {r[0]}"), _pct(r[2], f"{where}, {r[0]}")
            beyond = signed(r[3], f"{where}, {r[0]}")
            if r[0] not in floor or fl != floor[r[0]][0]:
                raise CaptureError(f"{where}, {r[0]}: floor {fl} is not the floor table's")
            if abs(share - fl - beyond) > 0.15:
                raise CaptureError(f"{where}, {r[0]}: {share} - {fl} != {beyond}")
            lo, hi = float(iv.group(1)), float(iv.group(2))
            if not lo <= beyond <= hi:
                raise CaptureError(f"{where}, {r[0]}: {beyond} outside its interval")
            got[r[0]] = (share, Diff(f"{arm} - floor", beyond, lo, hi, lo > 0 or hi < 0))
        arms[arm] = got
    if not (list(floor) == list(arms["SFT"]) == list(arms["control"]) == list(MOVEMENTS)):
        raise CaptureError(f"r6a movements {list(floor)}, expected {list(MOVEMENTS)}")
    return Movements(n, tuple(
        Movement(m, *floor[m], arms["SFT"][m][0], arms["SFT"][m][1], arms["control"][m][0],
                 arms["control"][m][1]) for m in MOVEMENTS), seed_count(text), *r6a_sampling(text))


@dataclass(frozen=True)
class PooledMove:
    """One cell of r6a's pooled transition table on the tasks that need a call: tasks
    moving ``frm`` -> ``to`` under ``arm``, summed over its seeds, of ``total`` task-runs
    (the tasks times the seeds). ``largest``: no other cell of the table is bigger."""
    arm: str
    frm: str
    to: str
    count: int
    total: int
    largest: bool

    @property
    def name(self) -> str:
        return f"{self.frm} -> {self.to}"

    @property
    def share(self) -> str:
        from fractions import Fraction

        from .effects import percent

        return percent(Fraction(self.count, self.total))


POOLED_SCOPE = "pooled, need a call"


def pooled_move(text: str, arm: str, frm: str, to: str) -> PooledMove:
    """r6a's ``untrained -> {arm}`` transition table, its pooled rows on the tasks that
    need a call: the ``frm`` row's ``to`` column, of all the rows' totals."""
    where = f"r6a {arm}, {POOLED_SCOPE}"
    lines = section(text, R6A_ARM_TITLE.format(arm=arm))
    head = [i for i, x in enumerate(lines) if re.split(r"\s{2,}", x.strip())
            == ["scope", "untrained", "all wrong", "mixed", "all right", "total"]]
    if len(head) != 1:
        raise CaptureError(f"{where}: no transition table")
    groups = ("all wrong", "mixed", "all right")
    rows = {}
    for k, line in enumerate(lines[head[0] + 2:head[0] + 2 + len(groups)]):
        cells = re.split(r"\s{2,}", line.strip())
        if k == 0:
            if cells[0] != POOLED_SCOPE:
                raise CaptureError(f"{where}: the table starts with {cells[0]!r}")
            cells = cells[1:]
        if len(cells) != 5 or cells[0] != groups[k]:
            raise CaptureError(f"{where}: row {line!r}")
        counts = [to_int(c, where) for c in cells[1:]]
        if sum(counts[:3]) != counts[3]:
            raise CaptureError(f"{where}, {cells[0]}: the row doesn't sum to its total")
        rows[cells[0]] = counts
    count = rows[frm][groups.index(to)]
    biggest = max(c for r in rows.values() for c in r[:3])
    return PooledMove(arm, frm, to, count, sum(r[3] for r in rows.values()),
                      count == biggest)


def movements_caption(instruct: Movements, base: Movements, extra: PooledMove) -> str:
    """The caption's shares, each from the figure's own rows."""
    i, b = ({m.name: m for m in mv.rows} for mv in (instruct, base))
    return ("Beyond what sampling again moves, the instruct model's mixed groups mostly "
            "become all right. On the base model, SFT sends "
            f"{b['all wrong -> mixed'].sft:.1f}% of the tasks from all wrong to mixed, new "
            f"signal for a reward, and {extra.share} straight to all right. The control "
            f"sends {i['mixed -> all wrong'].control:.1f}% of the instruct model's tasks "
            "from mixed to all wrong, and leaves the base model's all wrong on "
            f"{b['all wrong -> all wrong'].control:.1f}%.")


def movements_alt_extra(extra: PooledMove, seeds: int) -> str:
    """The sentence the alt text gains for the extra row."""
    return (f"A fifth base-model row, {extra.frm} to {extra.to}, not named before the run: "
            f"{extra.arm} {extra.share} of task-runs pooled over {seeds} seeds, no floor shown.")


def largest_beyond(mv: Movements, arm: str = "sft") -> Movement:
    """The movement with the largest gain beyond the floor whose interval excludes 0."""
    key = f"{arm}_beyond"
    ok = [m for m in mv.rows if getattr(m, key).excludes_zero]
    if not ok:
        raise CaptureError(f"no {arm} movement is beyond the floor")
    return max(ok, key=lambda m: getattr(m, key).points)


def panel_title(text: str) -> str:
    """A movements panel's title from its report: the model, and for the base profile
    "(base), read tag-free" (the reading the post uses for the base model)."""
    head = text.split("\n")[1]
    model = report_model(text)
    if "--profile base" not in head:
        return model
    reading = kv(section(text, "Setup"), "reading", "Setup")
    if not reading.startswith("tag-free"):
        raise CaptureError("the base model's movements are drawn on the tag-free reading")
    return f"{model} (base), read tag-free"


def figure_movements(theme: Theme, panels: list[tuple[str, Movements]],
                     out: Path | None = None,
                     extras: dict[int, PooledMove] | None = None) -> Path:
    """One panel per model, stacked on one share axis (0-100%): per movement, three
    bars, the floor (with its interval), SFT and the control; beside them each arm's
    difference from the floor, the largest beyond the floor in bold. ``extras``: per
    panel index, one more row under the four, a movement not named before the run
    (:func:`pooled_move`; the arm's bar only, no floor, no difference)."""
    extras = extras or {}
    for k, e in extras.items():
        if e.arm != "SFT" or not e.largest or e.name in MOVEMENTS:
            raise CaptureError(f"panel {k}: the extra row is drawn for SFT's largest "
                               "movement outside the four")
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    blue, green, grey = theme.series[0], theme.series[2], theme.muted
    ns = {mv.n for _, mv in panels}
    if len(ns) != 1:
        raise CaptureError(f"the panels count different tasks: {sorted(ns)}")
    n = ns.pop()
    seeds = same((mv.seeds for _, mv in panels), "seed count")
    samples = same((mv.samples for _, mv in panels), "samples per task")
    temperature = same((mv.temperature for _, mv in panels), "temperature")
    W = 12.8
    fig, ax = canvas(W, 14.0)
    x0, x1 = 3.0, 7.9
    top_share = 100.0
    if max(max(m.sft, m.control, m.floor_hi) for _, mv in panels for m in mv.rows) > top_share:
        raise CaptureError("a movement over 100% of tasks")

    def X(v):
        return x0 + (x1 - x0) * v / top_share

    top = 13.4
    ax.text(0.2, top + 0.35, f"Where the {n} tasks that need a call move, from the untrained "
            "model's group to the trained model's", ha="left", va="center", fontsize=13.5,
            fontweight="bold", color=ink)
    ax.text(0.2, top, f"Groups of {samples} answers at T = {temperature}: all wrong, mixed, "
            "all right. "
            "The noise floor is the untrained model sampled again, no training.",
            ha="left", va="center", fontsize=10, color=sec)
    shift = 0.0
    if extras:
        shift = 0.27
        ax.text(0.2, top - shift, "Rows: the four movements named before the run plus, for "
                "the base model, its largest; tasks that stay mixed or all right aren't "
                "shown, so rows don't sum to 100%.", ha="left", va="center", fontsize=10,
                color=sec)
    bar_h, gap = 0.22, 0.04
    arms = (("noise floor (sampled again)", grey), (f"SFT, mean of {seeds} seeds", blue),
            (f"control, mean of {seeds} seeds", green))
    lx, ly = x0, top - 0.45 - shift
    for label, c in arms:
        ax.add_patch(Rectangle((lx, ly - 0.09), 0.3, 0.18, facecolor=c, edgecolor="none"))
        t = ax.text(lx + 0.4, ly, label, ha="left", va="center", fontsize=10.5, color=sec)
        lx += 0.4 + text_width(fig, t) + 0.45
    cx_s, cx_c = 8.55, 10.75   # beyond-the-floor columns
    y = ly - 0.55
    ax.text(cx_s, y, "SFT − floor", ha="left", va="center", fontsize=10.3,
            fontweight="bold", color=blue)
    ax.text(cx_c, y, "control − floor", ha="left", va="center", fontsize=10.3,
            fontweight="bold", color=green)
    ax.text(cx_s, y - 0.2, "points [95% interval]", ha="left", va="center", fontsize=9,
            color=muted)
    ax.text(cx_c, y - 0.2, "points [95% interval]", ha="left", va="center", fontsize=9,
            color=muted)
    y -= 0.4
    reading = {"mixed -> all right": "SFT taught it; less left for a reward",
               "all wrong -> mixed": "new signal for a reward",
               "mixed -> all wrong": "damage",
               "all wrong -> all wrong": "neither model gets it in 8 tries"}
    row_h = 1.0
    spans = []  # each panel's (top, bottom) for the gridlines
    for p_i, (title, mv) in enumerate(panels):
        best = largest_beyond(mv)
        ax.text(0.2, y, title, ha="left", va="center", fontsize=12, fontweight="bold",
                color=ink)
        ax.plot([0.2, W - 0.2], [y - 0.2, y - 0.2], color=theme.axis, lw=0.9, zorder=1)
        y -= 0.75
        y_top = y + 0.45
        for m in mv.rows:
            label = m.name.replace(" -> ", " to ")
            ax.text(x0 - 0.15, y + 0.1, label, ha="right", va="center", fontsize=11,
                    fontweight="bold" if m is best else "normal", color=ink)
            ax.text(x0 - 0.15, y - 0.13, reading[m.name], ha="right", va="center",
                    fontsize=9.2, color=muted)
            for k, ((_, c), v) in enumerate(zip(arms, (m.floor, m.sft, m.control),
                                                strict=True)):
                yy = y + (bar_h + gap) - k * (bar_h + gap)
                ax.add_patch(Rectangle((x0, yy - bar_h / 2), max(X(v) - x0, 0.012), bar_h,
                                       facecolor=c, edgecolor="none", zorder=3))
                if k == 0:  # the floor's interval
                    ax.plot([X(m.floor_lo), X(m.floor_hi)], [yy, yy], color=ink, lw=1.1,
                            zorder=4)
                    for e in (m.floor_lo, m.floor_hi):
                        ax.plot([X(e), X(e)], [yy - 0.06, yy + 0.06], color=ink, lw=1.1,
                                zorder=4)
                ax.text(max(X(v), X(m.floor_hi) if k == 0 else X(v)) + 0.08, yy,
                        f"{v:.1f}%", ha="left", va="center", fontsize=9.2, color=sec, zorder=5)
            for cx, d, c in ((cx_s, m.sft_beyond, blue), (cx_c, m.control_beyond, green)):
                ax.text(cx, y, f"{pts(d.points)}  [{pts(d.lo)}, {pts(d.hi)}]", ha="left",
                        va="center", fontsize=9.6, family=MONO, color=ink if d.excludes_zero
                        else muted, fontweight="bold" if (m is best and c == blue) else "normal")
            y -= row_h
            if m is not mv.rows[-1] or p_i in extras:
                ax.plot([x0 - 2.8, W - 0.2], [y + row_h / 2, y + row_h / 2], color=theme.grid,
                        lw=0.8, zorder=1)
        if p_i in extras:  # not named before the run: SFT's bar alone, dashes for the rest
            e = extras[p_i]
            ax.text(x0 - 0.15, y + 0.1, f"{e.frm} to {e.to}", ha="right", va="center",
                    fontsize=11, color=ink)
            ax.text(x0 - 0.15, y - 0.13, "not one of the four named before the run",
                    ha="right", va="center", fontsize=9.2, color=muted, fontstyle="italic")
            v = float(e.share[:-1])
            ax.add_patch(Rectangle((x0, y - bar_h / 2), max(X(v) - x0, 0.012), bar_h,
                                   facecolor=blue, edgecolor="none", zorder=3))
            ax.text(X(v) + 0.08, y, e.share, ha="left", va="center", fontsize=9.2,
                    color=sec, zorder=5)
            for cx in (cx_s, cx_c):
                ax.text(cx, y, "–", ha="left", va="center", fontsize=11, color=muted)
            ax.text(cx_s + 0.25, y, "no floor printed", ha="left", va="center", fontsize=9,
                    color=muted)
            y -= row_h
        spans.append((y_top, y + row_h / 2))
        y -= 0.15
    y_axis = spans[-1][1]
    ax.plot([x0, x1], [y_axis, y_axis], color=theme.axis, lw=0.8)
    for v in range(0, int(top_share) + 1, 10):
        ax.plot([X(v), X(v)], [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
        for a, b in spans:
            ax.plot([X(v), X(v)], [b, a], color=theme.grid, lw=0.6, zorder=0)
        ax.text(X(v), y_axis - 0.2, f"{v}%", ha="center", va="center", fontsize=9.5,
                color=muted)
    ax.text((x0 + x1) / 2, y_axis - 0.45, f"share of the {n} tasks (both panels)",
            ha="center", va="center", fontsize=10, color=sec)
    if not all(m.sft_beyond.excludes_zero and m.control_beyond.excludes_zero
               for _, mv in panels for m in mv.rows):
        ax.text(cx_s, y_axis - 0.2, "grey: interval includes 0", ha="left", va="center",
                fontsize=9, color=muted)
    bottom = y_axis - 0.7
    ax.set_ylim(bottom, top + 0.7)
    fig.set_size_inches(W, top + 0.7 - bottom)
    return save_both(fig, "group-movements", theme, out)


# --------------------------------------------------------------------------
# F7: base vs instruct, untrained -> SFT (sft-report r5b and r5d, both models)
# --------------------------------------------------------------------------

R5B_TITLE = "Outcomes per arm, tasks that need a call (r5b)"
R5B_HEADERS = ["arm", "no call", "unparse", "wrong fn", "wrong n", "bad args", "right"]
R5B_TABLES = {"ours": "ours, tasks that need a call (800), greedy:",
              "bfcl": "BFCL call items, pooled (900), greedy:"}


def parse_r5b(text: str) -> dict[str, dict[str, list[dict[str, int]]]]:
    """r5b's two count tables: {"ours"|"bfcl": {"untrained": [counts], "SFT": [per seed],
    "control": [per seed]}}, counts by column; every row checked to sum to the table's n."""
    lines = section(text, R5B_TITLE)
    out = {}
    for key, note in R5B_TABLES.items():
        n = to_int(match(r".*\((\d+)\), greedy:", note, "r5b").group(1), "r5b n")
        rows = table(lines, R5B_HEADERS, f"r5b, {key}", start=note_index(lines, note, "r5b"))
        arms: dict[str, list[dict[str, int]]] = {"untrained": [], "SFT": [], "control": []}
        arm = None
        for r in rows:
            if r[0] in ("SFT, mean", "control, mean"):
                arm = r[0].split(",")[0]
                continue
            if r[0] == "untrained":
                arm = "untrained"
            elif not re.fullmatch(r"seed \d", r[0]) or arm in (None, "untrained"):
                raise CaptureError(f"r5b, {key}: unexpected row {r[0]!r}")
            counts = {h: to_int(c, f"r5b, {key}, {r[0]}") for h, c in zip(R5B_HEADERS[1:], r[1:],
                                                                          strict=True)}
            if sum(counts.values()) != n:
                raise CaptureError(f"r5b, {key}, {r[0]}: counts sum to {sum(counts.values())}, "
                                   f"not {n}")
            arms[arm].append(counts)
        if len(arms["untrained"]) != 1 or not arms["SFT"]:
            raise CaptureError(f"r5b, {key}: no untrained row or no SFT seeds")
        out[key] = {a: v for a, v in arms.items()}
        out[key]["n"] = n  # type: ignore[assignment]
    return out


# (group, label, source table, r5b columns counted, the r5d block that also prints it)
BVI_ROWS = (
    ("Our tasks, a call is needed", "right", "ours", ("right",), None),
    ("Our tasks, a call is needed", "no call or unparseable", "ours", ("no call", "unparse"),
     ("calling when a tool fits", "ours, tasks that need a call")),
    ("Our tasks, a call is needed", "wrong arguments", "ours", ("bad args",),
     ("filling", "ours, tasks that need a call")),
    ("Our tasks, a call is needed", "wrong function or number of calls", "ours",
     ("wrong fn", "wrong n"), ("choosing", "ours, tasks that need a call")),
    ("Our tasks, no tool fits", "called anyway", None, (),
     ("declining when none fits", "ours, no tool fits")),
    ("BFCL, a call is needed", "right", "bfcl", ("right",), ("right", "BFCL call items, pooled")),
    ("BFCL, a call is needed", "no call or unparseable", "bfcl", ("no call", "unparse"),
     ("calling when a tool fits", "BFCL call items, pooled")),
    ("BFCL irrelevance", "called anyway", None, (),
     ("declining when none fits", "BFCL irrelevance")),
)


@dataclass(frozen=True)
class Shift:
    group: str
    label: str
    untrained: float   # percent, one decimal, as the reports print it
    sft: float         # the mean over SFT seeds


def model_shifts(text: str) -> list[Shift]:
    """The eight rows of the post's base-vs-instruct table for one report: from r5b's
    counts (exact seed means, rounded half up as the reports round) where r5b has them,
    else r5d's printed shares; every r5b value checked against r5d where both print it."""
    from fractions import Fraction

    from .effects import percent

    r5b = parse_r5b(text)
    r5d = {(b.name, b.on): b for b in parse_effects(text)}

    def share(counts: list[dict[str, int]], cols, n) -> float:
        k = Fraction(sum(sum(c[x] for x in cols) for c in counts), len(counts) * n)
        return float(percent(k)[:-1])

    out = []
    for group, label, src, cols, block in BVI_ROWS:
        b = r5d.get(block) if block else None
        if block and b is None:
            raise CaptureError(f"r5d has no {block[0]!r} block on {block[1]!r}")
        if src is None:
            un, sft = b.shares["untrained"], b.shares["SFT"]
        else:
            t = r5b[src]
            un, sft = share(t["untrained"], cols, t["n"]), share(t["SFT"], cols, t["n"])
            if b is not None and (b.shares["untrained"], b.shares["SFT"]) != (un, sft):
                raise CaptureError(f"{group}, {label}: r5b gives {un} -> {sft}, r5d prints "
                                   f"{b.shares['untrained']} -> {b.shares['SFT']}")
        out.append(Shift(group, label, un, sft))
    return out


def figure_base_vs_instruct(theme: Theme, panels: list[tuple[str, list[Shift]]],
                            seeds: list[int], out: Path | None = None) -> Path:
    """Two dumbbell panels sharing one row order: per row, a hollow circle untrained, a
    filled circle after SFT (the mean of its seeds), an arrow between, both values printed.
    ``seeds``: each panel's seed count (:func:`seed_count`); they must agree."""
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    blue = theme.series[0]
    if len(panels) != 2 or [(s.group, s.label) for s in panels[0][1]] != [
            (s.group, s.label) for s in panels[1][1]]:
        raise CaptureError("base-vs-instruct needs two panels with the same rows")
    rows = panels[0][1]
    if len(seeds) != len(panels):
        raise CaptureError("base-vs-instruct: one seed count per panel")
    n_seeds = same(seeds, "seed count")
    W = 12.8
    fig, ax = canvas(W, 9.0)
    label_x = 2.85                 # row labels end here
    pw, pgap = 3.5, 1.05           # panel width and the gap between panels
    px = [label_x + 0.6, label_x + 0.6 + pw + pgap]
    note_x = px[1] + pw + 0.2

    def X(k, v):
        return px[k] + pw * v / 100

    top = 8.6
    ax.text(0.2, top + 0.3, "Where SFT takes each model, untrained to trained", ha="left",
            va="center", fontsize=13.5, fontweight="bold", color=ink)
    ax.text(0.2, top - 0.05, "Share of tasks with each outcome. Hollow circle: untrained; "
            f"filled: after SFT, mean of {n_seeds} seeds; the arrow is SFT's change.",
            ha="left", va="center", fontsize=10, color=sec)
    y = top - 0.6
    for k, (title, _) in enumerate(panels):
        ax.text(px[k] + pw / 2, y, title, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=ink)
    y -= 0.35
    y_grid_top = y + 0.1
    row_h, group_gap = 0.5, 0.42
    prev = None
    ys = []
    for i, r in enumerate(rows):
        if r.group != prev:
            y -= group_gap if prev else 0.2
            ax.text(0.2, y + 0.3, r.group, ha="left", va="center", fontsize=10.3,
                    fontweight="bold", color=sec)
            prev = r.group
        right = r.label == "right"
        ax.text(label_x, y, r.label, ha="right", va="center", fontsize=10.5, color=ink,
                fontweight="bold" if right else "normal")
        ax.text(note_x, y, "higher is better" if right else "lower is better", ha="left",
                va="center", fontsize=9.2, color=muted)
        for k, (_, shifts) in enumerate(panels):
            s = shifts[i]
            a, b = X(k, s.untrained), X(k, s.sft)
            if abs(b - a) > 0.12:
                ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(
                    arrowstyle="-|>", color=blue, lw=1.6, shrinkA=5, shrinkB=5,
                    mutation_scale=11), zorder=3)
            ax.plot(a, y, marker="o", ms=8, mfc=theme.surface, mec=sec, mew=1.5, zorder=4)
            ax.plot(b, y, marker="o", ms=8, mfc=blue, mec=blue, mew=1.5, zorder=5)
            lo, hi = (a, b) if a <= b else (b, a)
            fw = "bold" if right else "normal"
            kw = dict(va="center", fontsize=9.2, family=MONO, fontweight=fw, zorder=6)
            if hi - lo < 0.3:  # too close for a label each side: "untrained -> SFT" after
                t = ax.text(hi + 0.12, y, f"{s.untrained:.1f} → ", ha="left", color=sec, **kw)
                ax.text(hi + 0.12 + text_width(fig, t), y, f"{s.sft:.1f}", ha="left",
                        color=blue, **kw)
            else:
                v_lo, v_hi = (s.untrained, s.sft) if a <= b else (s.sft, s.untrained)
                c_lo, c_hi = (sec, blue) if a <= b else (blue, sec)
                ax.text(lo - 0.1, y, f"{v_lo:.1f}", ha="right", color=c_lo, **kw)
                ax.text(hi + 0.1, y, f"{v_hi:.1f}", ha="left", color=c_hi, **kw)
        ys.append(y)
        y -= row_h
    y_axis = ys[-1] - 0.35
    for k in range(2):
        ax.plot([X(k, 0), X(k, 100)], [y_axis, y_axis], color=theme.axis, lw=0.8)
        for v in range(0, 101, 25):
            ax.plot([X(k, v), X(k, v)], [y_axis, y_grid_top], color=theme.grid, lw=0.7,
                    zorder=0)
            ax.text(X(k, v), y_axis - 0.18, f"{v}%", ha="center", va="center", fontsize=9.2,
                    color=muted)
        ax.text(px[k] + pw / 2, y_axis - 0.42, "share of tasks", ha="center", va="center",
                fontsize=10, color=sec)
    # the centre line between the panels
    cx = px[0] + pw + pgap / 2
    ax.plot([cx, cx], [y_axis - 0.1, y_grid_top + 0.35], color=theme.axis, lw=0.9)
    bottom = y_axis - 0.7
    ax.set_ylim(bottom, top + 0.6)
    fig.set_size_inches(W, top + 0.6 - bottom)
    return save_both(fig, "base-vs-instruct", theme, out)


# --------------------------------------------------------------------------
# F8: the one-tool rerun, right on BFCL by category (sft-report --profile onetool)
# --------------------------------------------------------------------------

ONETOOL_CAT_TITLE = "BFCL call items: outcomes per category"
ONETOOL_CAT_HEADERS = ["category", "arm", "n", "right", "no call", "bad args", "wrong fn",
                       "wrong n"]
ONETOOL_ARMS = ("untrained", "main real", "onetool")
# (group header, the categories under it); the capture's note says which offer one function
ONETOOL_GROUPS = (("one function offered", ("simple", "parallel")),
                  ("several functions offered", ("multiple", "par_multi")))
CATEGORY_LABELS = dict(BFCL_CALL_ROWS)


def aligned_cells(line: str, header: str, n_cols: int) -> list[str]:
    """A ``Report.table`` row's cells by column, blanks kept: the first column is
    left-aligned at column 2, the rest right-aligned to their header's end."""
    ends = [m.end() for m in re.finditer(r"\S+(?: \S+)*", header)]
    if len(ends) != n_cols:
        raise CaptureError(f"header {header!r}: {len(ends)} columns, not {n_cols}")
    cells = [""] * n_cols
    for m in re.finditer(r"\S+(?: \S+)*", line):
        if m.start() == 2:
            cells[0] = m.group(0)
        elif m.end() in ends[1:]:
            cells[ends.index(m.end())] = m.group(0)
        else:
            raise CaptureError(f"{line!r}: {m.group(0)!r} is under no column")
    return cells


def exact_total(cell: str, k: int, what: str) -> int:
    """The seed total behind a printed mean of ``k`` seeds (one decimal): the one
    integer whose mean prints as ``cell``."""
    mean = float(match(r"\d+\.\d", cell, what).group(0))
    total = round(mean * k)
    if f"{total / k:.1f}" != cell:
        raise CaptureError(f"{what}: no total over {k} seeds has the mean {cell}")
    return total


@dataclass(frozen=True)
class RerunRow:
    category: str      # as the capture prints it
    n: int
    right: dict[str, str]    # arm -> share, as effects.percent prints it ("90.6%")
    no_call: dict[str, str]
    counts: dict[str, tuple[str, str]]  # arm -> (right, no call) as printed


@dataclass(frozen=True)
class Rerun:
    model: str
    seeds: int
    left_out: int      # one-tool no-call rows left out of the training set
    untrained_runs: int  # the untrained arm's runs (the reading table's; one)
    decoding: str        # Setup's decoding, e.g. "greedy"
    rows: tuple[RerunRow, ...]


def parse_rerun(onetool: str, data: str, main: str | None = None) -> Rerun:
    """The onetool report's per-category counts as shares of n. Untrained counts are
    single runs; main real and onetool are means of their seeds, turned back into
    exact seed totals so a share rounds as the reports round (``effects.percent``).
    ``data``: the onetool sft-data capture (the left-out row count, checked against its
    count of real.jsonl's rows of those types). ``main``: the main run's sft-report, if
    given; its r5a per-seed right counts must give the same totals."""
    from fractions import Fraction

    from .effects import percent

    setup = section(onetool, "Setup")
    ks = {len(seed_list(kv(setup, label, "Setup"), label))
          for label in ("onetool real, seeds", "  real, seeds")}
    seeds = same(ks, "seed count (onetool real, main real)")
    lines = section(onetool, ONETOOL_CAT_TITLE)
    head = [i for i, x in enumerate(lines)
            if re.split(r"\s{2,}", x.strip()) == ONETOOL_CAT_HEADERS]
    if len(head) != 1 or not re.fullmatch(r"  -+", lines[head[0] + 1]):
        raise CaptureError(f"{ONETOOL_CAT_TITLE}: no table headed {ONETOOL_CAT_HEADERS}")
    cols = {h: i for i, h in enumerate(ONETOOL_CAT_HEADERS)}
    by_cat: dict[str, dict] = {}
    cat = None
    for line in lines[head[0] + 2:]:
        if not line.strip() or not re.fullmatch(r"  .*\d", line):
            break
        c = aligned_cells(line, lines[head[0]], len(ONETOOL_CAT_HEADERS))
        if c[0]:
            cat = c[0]
            if cat in by_cat or c[1] != "untrained":
                raise CaptureError(f"{ONETOOL_CAT_TITLE}: {cat!r} starts on {c[1]!r}")
            by_cat[cat] = {"n": to_int(c[cols["n"]], f"{cat}, n"), "arms": {}}
        elif cat is None or c[cols["n"]]:
            raise CaptureError(f"{ONETOOL_CAT_TITLE}: unexpected row {line!r}")
        by_cat[cat]["arms"][c[1]] = c
    want = [c for _, cats in ONETOOL_GROUPS for c in cats]
    if sorted(by_cat) != sorted(want):
        raise CaptureError(f"{ONETOOL_CAT_TITLE}: categories {list(by_cat)}, expected {want}")
    left = kv(section(data, "Which rows train"), "  left out (no call, 1 tool)",
              "Which rows train")
    check = kv(section(data, "Against data/sft/real.jsonl"), "  its rows of the left-out types",
               "Against data/sft/real.jsonl")
    if left != check:
        raise CaptureError(f"sft-data: {left} rows left out, but real.jsonl has {check}")
    main_right = r5a_right_totals(main, seeds) if main is not None else None
    rows = []
    for cat in want:
        n, arms = by_cat[cat]["n"], by_cat[cat]["arms"]
        if tuple(arms) != ONETOOL_ARMS:
            raise CaptureError(f"{cat}: arms {list(arms)}, expected {list(ONETOOL_ARMS)}")
        right, no_call, counts = {}, {}, {}
        for arm, c in arms.items():
            where = f"{cat}, {arm}"
            outcome = c[cols["right"]:]
            if arm == "untrained":
                totals = [to_int(x, where) for x in outcome]
                k = 1
            else:
                totals = [exact_total(x, seeds, where) for x in outcome]
                k = seeds
            if sum(totals) > k * n:
                raise CaptureError(f"{where}: outcomes over n")
            if main_right is not None and arm in main_right[cat]:
                if main_right[cat][arm] != totals[0]:
                    raise CaptureError(f"{where}: right totals {totals[0]}, the main report's "
                                       f"r5a {main_right[cat][arm]}")
            right[arm] = percent(Fraction(totals[0], k * n))
            no_call[arm] = percent(Fraction(totals[1], k * n))
            counts[arm] = (c[cols["right"]], c[cols["no call"]])
        rows.append(RerunRow(cat, n, right, no_call, counts))
    reading = section_matching(onetool, r"The reading: \w+(?:-\w+)*")
    if len(reading) != 1:
        raise CaptureError(f"expected one 'The reading' section, found {len(reading)}")
    runs = {r[0]: to_int(r[1], f"the reading, {r[0]}") for r in table(
        reading[0][1], ["arm", "runs", "replies", "changed"], "the reading")}
    if runs.get("main real") != seeds or runs.get("onetool real") != seeds:
        raise CaptureError(f"the reading's runs {runs}, but {seeds} seeds per SFT arm")
    if "untrained" not in runs:
        raise CaptureError("the reading has no untrained row")
    return Rerun(model=report_model(onetool), seeds=seeds, left_out=to_int(left, "left out"),
                 untrained_runs=runs["untrained"], decoding=kv(setup, "decoding", "Setup"),
                 rows=tuple(rows))


R5A_TITLE = "Right, per arm and category (r5a)"


def r5a_right_totals(text: str, seeds: int) -> dict[str, dict[str, int]]:
    """The main report's r5a per-seed right counts: per category, {"untrained": count,
    "main real": the SFT seeds' total}."""
    lines = section(text, R5A_TITLE)
    head = (["category", "n", "untr"] + [f"SFT {s}" for s in range(1, seeds + 1)]
            + [f"ctl {s}" for s in range(1, seeds + 1)])
    out = {}
    for r in table(lines, head, "r5a"):
        out[r[0]] = {"untrained": to_int(r[2], f"r5a, {r[0]}"),
                     "main real": sum(to_int(x, f"r5a, {r[0]}") for x in r[3:3 + seeds])}
    return out


LABEL_GAP = 0.5  # inches between the centres of two value labels in a row


def fan(xs: list[float], gap: float, lo: float | None = None,
        hi: float | None = None) -> list[float]:
    """Label centres for markers at ``xs`` (ascending), in the markers' order, every two
    neighbours at least ``gap`` apart, and inside ``[lo, hi]`` when given.

    Labels that would come closer than ``gap`` form a run, spaced ``gap`` apart and
    centred on the run's markers (the midpoint of its first and last); runs that then
    come too close merge, until none do. A layout pushed past ``lo`` or ``hi`` is shifted
    back in, pushing its neighbours along to keep the gap."""
    if any(b < a for a, b in zip(xs, xs[1:], strict=False)):
        raise ValueError("fan: markers out of order")
    runs: list[list[float]] = [[x] for x in xs]

    def placed(run: list[float]) -> list[float]:
        mid = (run[0] + run[-1]) / 2
        return [mid + gap * (i - (len(run) - 1) / 2) for i in range(len(run))]

    merged = True
    while merged:
        merged = False
        for i in range(len(runs) - 1):
            if placed(runs[i + 1])[0] - placed(runs[i])[-1] < gap - 1e-12:
                runs[i:i + 2] = [runs[i] + runs[i + 1]]
                merged = True
                break
    out = [x for run in runs for x in placed(run)]
    if lo is not None and hi is not None and hi - lo < gap * (len(out) - 1):
        raise ValueError(f"fan: {len(out)} labels {gap} apart don't fit in [{lo}, {hi}]")
    if lo is not None and out and out[0] < lo:
        out[0] = lo
        for i in range(1, len(out)):
            out[i] = max(out[i], out[i - 1] + gap)
    if hi is not None and out and out[-1] > hi:
        out[-1] = hi
        for i in range(len(out) - 2, -1, -1):
            out[i] = min(out[i], out[i + 1] - gap)
    return out


LABEL_EDGE = 0.2  # inches: a value label's centre stays this far inside the share axis


def share_value(cell: str) -> float:
    return float(cell.rstrip("%"))


def figure_rerun(theme: Theme, rr: Rerun, out: Path | None = None) -> Path:
    """One dumbbell panel: per BFCL category, right for the untrained model (hollow), the
    main run's SFT (blue circle) and the rerun without the one-tool no-call rows (blue
    diamond), an arrow from the main run to the rerun; a thin 'no call' column beside."""
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    blue = theme.series[0]
    W = 12.8
    fig, ax = canvas(W, 6.0)
    label_x = 2.6
    x0, x1 = label_x + 0.75, 9.45          # the share axis
    nc_x = [10.3, 11.15, 12.0]             # the no-call column: one value per arm

    def X(v):
        return x0 + (x1 - x0) * v / 100

    top = 5.6
    ax.text(0.2, top + 0.3, "Leaving out the one-tool rows that don't call: right on BFCL, "
            "by category", ha="left", va="center", fontsize=13.5, fontweight="bold", color=ink)
    ax.text(0.2, top - 0.05, f"{rr.model}. Hollow: untrained; blue circle: SFT, main run; "
            f"blue diamond: SFT without the {rr.left_out} one-tool no-call rows.",
            ha="left", va="center", fontsize=10, color=sec)
    runs = "run" if rr.untrained_runs == 1 else "runs"
    ax.text(0.2, top - 0.3, f"The two SFT arms are means of {rr.seeds} seeds; untrained is "
            f"{number_word(rr.untrained_runs)} {rr.decoding} {runs}.", ha="left", va="center",
            fontsize=10, color=sec)
    top -= 0.25  # everything below sits under the subtitle's second line
    # untrained hollow and drawn last, so its ring shows over an SFT marker it overlaps
    styles = {"untrained": ("o", "none", sec), "main real": ("o", blue, blue),
              "onetool": ("D", blue, blue)}
    # legend
    lx, ly = x0, top - 0.5
    for arm, label in (("untrained", "untrained"), ("main real", "SFT, main run"),
                       ("onetool", "SFT without the one-tool no-call rows")):
        mk, fc, ec = styles[arm]
        ax.plot(lx + 0.1, ly, marker=mk, ms=8 if mk == "o" else 7, mfc=fc, mec=ec, mew=1.5)
        t = ax.text(lx + 0.28, ly, label, ha="left", va="center", fontsize=10.5, color=sec)
        lx += 0.28 + text_width(fig, t) + 0.45
    y = ly - 0.55
    ax.text(nc_x[1], y, "no call", ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=ink)
    for xx, name in zip(nc_x, ("untrained", "main", "rerun"), strict=True):
        ax.text(xx, y - 0.24, name, ha="center", va="center", fontsize=8.8, color=muted)
    y -= 0.35
    y_grid_top = y
    row_h, group_gap = 0.62, 0.15
    by_cat = {r.category: r for r in rr.rows}
    ys = []
    first = True
    for group, cats in ONETOOL_GROUPS:
        y -= 0.2 if first else group_gap
        first = False
        ax.text(0.2, y + 0.05, group, ha="left", va="center", fontsize=10.3,
                fontweight="bold", color=sec)
        y -= 0.45
        for cat in cats:
            r = by_cat[cat]
            ax.text(label_x, y, f"{CATEGORY_LABELS[cat]} (n={r.n})", ha="right", va="center",
                    fontsize=10.5, color=ink)
            v = {a: share_value(r.right[a]) for a in ONETOOL_ARMS}
            a, b = X(v["main real"]), X(v["onetool"])
            if abs(b - a) > 0.15:
                ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(
                    arrowstyle="-|>", color=blue, lw=1.6, shrinkA=5, shrinkB=5,
                    mutation_scale=11), zorder=3)
            for arm in ONETOOL_ARMS:
                mk, fc, ec = styles[arm]
                ax.plot(X(v[arm]), y, marker=mk, ms=8 if mk == "o" else 7.5, mfc=fc, mec=ec,
                        mew=1.5, zorder=6 if arm == "untrained" else 5)
            # values above their markers, in the markers' left-to-right order; labels
            # of markers closer than a label's width fan out, with a leader to the marker
            colour = {"untrained": sec, "main real": blue, "onetool": blue}
            order = sorted(ONETOOL_ARMS, key=lambda k: (v[k], ONETOOL_ARMS.index(k)))
            lx_ = fan([X(v[k]) for k in order], LABEL_GAP, x0 + LABEL_EDGE, x1 - LABEL_EDGE)
            for k, xl in zip(order, lx_, strict=True):
                ax.text(xl, y + 0.27, f"{v[k]:.1f}", ha="center", va="center", fontsize=9.2,
                        family=MONO, color=colour[k], zorder=6)
                if abs(xl - X(v[k])) > 0.04:
                    ax.plot([X(v[k]), xl], [y + 0.09, y + 0.18], color=theme.grid, lw=0.8,
                            zorder=2)
            for xx, arm in zip(nc_x, ONETOOL_ARMS, strict=True):
                ax.text(xx, y, r.no_call[arm], ha="center", va="center", fontsize=9,
                        family=MONO, color=colour[arm])
            ys.append(y)
            y -= row_h
    y_axis = ys[-1] - 0.35
    ax.plot([x0, x1], [y_axis, y_axis], color=theme.axis, lw=0.8)
    for v in range(0, 101, 25):
        ax.plot([X(v), X(v)], [y_axis, y_grid_top], color=theme.grid, lw=0.7, zorder=0)
        ax.text(X(v), y_axis - 0.18, f"{v}%", ha="center", va="center", fontsize=9.2,
                color=muted)
    sep = (x1 + nc_x[0]) / 2 + 0.05
    ax.plot([sep, sep], [y_axis, y_grid_top + 0.45], color=theme.axis, lw=0.9)
    ax.text((x0 + x1) / 2, y_axis - 0.42, "right, share of items", ha="center",
            va="center", fontsize=10, color=sec)
    bottom = y_axis - 0.7
    ax.set_ylim(bottom, top + 0.25 + 0.6)
    fig.set_size_inches(W, top + 0.25 + 0.6 - bottom)
    return save_both(fig, "onetool-rerun", theme, out)


# --------------------------------------------------------------------------
# Accuracy before training (section 3): right on each set's call-needing tasks
# --------------------------------------------------------------------------

FOLLOWUP_RIGHT_TITLE = "Right on our tasks that need a call, pooled"
OURS_ACCURACY_LABEL = "Our tasks (execution match)"
BFCL_ACCURACY_LABEL = "BFCL call items (BFCL's checker)"


@dataclass(frozen=True)
class AccuracyBar:
    label: str
    right: int
    n: int
    share: str  # as a receipt prints it, e.g. "60.0%"

    @property
    def text(self) -> str:
        return f"{self.right} of {self.n} ({self.share})"


@dataclass(frozen=True)
class UntrainedAccuracy:
    model: str
    bars: tuple[AccuracyBar, ...]  # ours, then BFCL


def _call_right(o: Outcomes) -> tuple[int, int]:
    rows = [r for r in o.rows if r.needs_call]
    return sum(r.counts[RIGHT] for r in rows), sum(r.n for r in rows)


def parse_untrained_accuracy(score: str, bfcl: str, followup: str, sft: str) -> UntrainedAccuracy:
    """The untrained model's right count on each set's call-needing tasks, from the two
    greedy captures (r3b and r3a's total rows), each with its rate as a receipt prints
    it: ours from sft-followup's pooled table (r5-right), BFCL from r5d's ``right``
    block in sft.txt (r5d-p4). The printed rates must be the counts' own."""
    from fractions import Fraction

    from .effects import percent

    ours, bf = parse_score_outcomes(score), parse_bfcl_outcomes(bfcl)
    models = {ours.model.split("/")[-1], bf.model.split("/")[-1], report_model(followup),
              report_model(sft)}
    model = same(models, "model (score, bfcl-score, sft-followup, sft-report)")
    o_right, o_n = _call_right(ours)
    b_right, b_n = _call_right(bf)
    rows = {r[0]: r for r in table(section(followup, FOLLOWUP_RIGHT_TITLE),
                                   ["arm", "right", "seeds"], FOLLOWUP_RIGHT_TITLE)}
    if "untrained" not in rows:
        raise CaptureError(f"{FOLLOWUP_RIGHT_TITLE}: no untrained row")
    m = match(r"(\d+) of (\d+) \((\d+\.\d%)\)", rows["untrained"][1],
              f"{FOLLOWUP_RIGHT_TITLE}, untrained")
    if (int(m.group(1)), int(m.group(2))) != (o_right, o_n):
        raise CaptureError(f"sft-followup's untrained {m.group(1)} of {m.group(2)}, the score "
                           f"capture's {o_right} of {o_n}")
    o_share = m.group(3)
    _, right_block = primary_summary(parse_effects(sft))
    if (right_block.on, right_block.n) != ("BFCL call items, pooled", b_n):
        raise CaptureError(f"r5d's right block is on {right_block.on} ({right_block.n}), not "
                           f"BFCL call items ({b_n})")
    b_share = f"{right_block.shares['untrained']:.1f}%"
    for share, right, n, what in ((o_share, o_right, o_n, "ours"),
                                  (b_share, b_right, b_n, "BFCL")):
        if share != percent(Fraction(right, n)):
            raise CaptureError(f"{what}: printed {share}, but {right} of {n} is "
                               f"{percent(Fraction(right, n))}")
    return UntrainedAccuracy(model, (AccuracyBar(OURS_ACCURACY_LABEL, o_right, o_n, o_share),
                                     AccuracyBar(BFCL_ACCURACY_LABEL, b_right, b_n, b_share)))


def untrained_accuracy_alt(ua: UntrainedAccuracy) -> str:
    ours, bf = ua.bars
    return (f"Two horizontal bars for the untrained {ua.model} on tasks that need a tool call. "
            f"Our tasks: {ours.right} of {ours.n} right, {ours.share}. BFCL call items: "
            f"{bf.right} of {bf.n} right, {bf.share}.")


def figure_untrained_accuracy(theme: Theme, ua: UntrainedAccuracy,
                              out: Path | None = None) -> Path:
    """Two horizontal bars on one 0-100% axis: right on our call-needing tasks and on
    BFCL's call items, each labelled with its count and the receipt's rate."""
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    fill = outcome_colours(theme)[RIGHT]  # right's colour in untrained-outcomes
    W = 12.8
    fig, ax = canvas(W, 4.0)
    x0, x1 = 3.55, 10.6

    def X(v):
        return x0 + (x1 - x0) * v

    top = 3.4
    ax.text(0.2, top + 0.35, "Accuracy before training", ha="left", va="center",
            fontsize=13.5, fontweight="bold", color=ink)
    ax.text(0.2, top, f"The untrained {ua.model}, one greedy reply per task", ha="left",
            va="center", fontsize=10, color=sec)
    bar_h, pitch = 0.5, 0.85
    ys = [top - 0.65 - k * pitch for k in range(len(ua.bars))]
    y_axis = ys[-1] - bar_h / 2 - 0.2
    for k in range(0, 101, 25):
        ax.plot([X(k / 100)] * 2, [y_axis, ys[0] + bar_h / 2 + 0.12], color=theme.grid,
                lw=0.7, zorder=0)
    for b, y in zip(ua.bars, ys, strict=True):
        ax.text(x0 - 0.15, y, b.label, ha="right", va="center", fontsize=11, color=ink)
        end = X(b.right / b.n)
        ax.add_patch(Rectangle((x0, y - bar_h / 2), end - x0, bar_h, facecolor=fill,
                               edgecolor=muted, lw=0.72, zorder=3))
        ax.text(end + 0.12, y, b.text, ha="left", va="center", fontsize=10.5, color=sec)
    ax.plot([x0, x1], [y_axis, y_axis], color=theme.axis, lw=0.8)
    for k in range(0, 101, 25):
        ax.plot([X(k / 100)] * 2, [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
        ax.text(X(k / 100), y_axis - 0.2, f"{k}%", ha="center", va="center", fontsize=9.5,
                color=muted)
    ax.text((x0 + x1) / 2, y_axis - 0.46, "right, % of tasks that need a call", ha="center",
            va="center", fontsize=10, color=sec)
    bottom = y_axis - 0.65
    ax.set_ylim(bottom, top + 0.6)
    fig.set_size_inches(W, top + 0.6 - bottom)
    return save_both(fig, "untrained-accuracy", theme, out)


# --------------------------------------------------------------------------
# Group shares (section 6): all wrong / mixed / all right per arm, both models
# --------------------------------------------------------------------------

GROUPS_NOTE = "Groups, tasks that need a call:"
GROUPS_HEADERS = ["arm", "tasks", "all wrong", "mixed", "all right", "share", "per 1k"]


@dataclass(frozen=True)
class GroupRow:
    arm: str       # as printed: "untrained", "SFT 1", "control 1", ...
    tasks: int
    all_wrong: int
    mixed: int
    all_right: int
    share: str     # the mixed share as printed, e.g. "49.3%"


@dataclass(frozen=True)
class GroupShares:
    title: str     # panel_title(): the model, "(base), read tag-free" for the base
    samples: int
    temperature: str
    seeds: int
    rows: tuple[GroupRow, ...]  # untrained, SFT 1..k, control 1..k

    def drawn(self) -> tuple[GroupRow, ...]:
        """The rows the figure draws: untrained and the SFT seeds (no control)."""
        return tuple(r for r in self.rows if not r.arm.startswith("control"))


def parse_groups(text: str) -> GroupShares:
    """r6a's ``Groups, tasks that need a call`` table: each row's three groups sum to its
    tasks, its share is mixed / tasks as ``effects.percent`` prints it, and the arms are
    untrained, SFT 1..k and control 1..k for the report's k seeds."""
    from fractions import Fraction

    from .effects import percent

    hits = section_matching(text, R6A_SETUP_TITLE)
    if len(hits) != 1:
        raise CaptureError(f"expected one r6a setup section, found {len(hits)}")
    body = hits[0][1]
    where = f"r6a, {GROUPS_NOTE}"
    rows = table(body, GROUPS_HEADERS, where, start=note_index(body, GROUPS_NOTE, "r6a"))
    seeds = seed_count(text)
    want = (["untrained"] + [f"SFT {s}" for s in range(1, seeds + 1)]
            + [f"control {s}" for s in range(1, seeds + 1)])
    if [r[0] for r in rows] != want:
        raise CaptureError(f"{where}: arms {[r[0] for r in rows]}, expected {want}")
    out = []
    for r in rows:
        tasks, wrong, mixed, right = (to_int(c, f"{where}, {r[0]}") for c in r[1:5])
        if wrong + mixed + right != tasks:
            raise CaptureError(f"{where}, {r[0]}: {wrong} + {mixed} + {right} != {tasks}")
        if r[5] != percent(Fraction(mixed, tasks)):
            raise CaptureError(f"{where}, {r[0]}: share {r[5]}, but {mixed} of {tasks} is "
                               f"{percent(Fraction(mixed, tasks))}")
        out.append(GroupRow(r[0], tasks, wrong, mixed, right, r[5]))
    same((r.tasks for r in out), "tasks per arm")
    return GroupShares(panel_title(text), *r6a_sampling(text), seeds, tuple(out))


def group_row_label(arm: str) -> str:
    return arm.replace("SFT ", "SFT seed ")


def check_group_claims(instruct: GroupShares, base: GroupShares) -> None:
    """What the caption says: SFT lowers the instruct model's mixed share while raising its
    all right count, and raises the base model's mixed share while lowering its all wrong."""
    u, *sft = instruct.drawn()
    if not all(r.mixed < u.mixed and r.all_right > u.all_right for r in sft):
        raise CaptureError("instruct: not every SFT seed has fewer mixed and more all right")
    u, *sft = base.drawn()
    if not all(r.mixed > u.mixed and r.all_wrong < u.all_wrong for r in sft):
        raise CaptureError("base: not every SFT seed has more mixed and fewer all wrong")


def _list_and(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def group_shares_caption(instruct: GroupShares, base: GroupShares) -> str:
    check_group_claims(instruct, base)
    (iu, *isft), (bu, *bsft) = instruct.drawn(), base.drawn()
    return ("SFT moves the two models in opposite directions. The instruct model's mixed "
            f"groups fall from {iu.share} of the tasks to {_list_and([r.share for r in isft])} "
            f"as tasks become all right; the base model's rise from {bu.share} to "
            f"{_list_and([r.share for r in bsft])} as tasks leave all wrong.")


def group_shares_title(gs: GroupShares) -> str:
    n = same((r.tasks for r in gs.rows), "tasks")
    return (f"Groups of {gs.samples} answers at T = {gs.temperature}, on the {n} tasks that "
            "need a call")


def group_shares_alt(instruct: GroupShares, base: GroupShares) -> str:
    def panel(gs: GroupShares) -> str:
        u, *sft = gs.drawn()
        parts = [f"untrained {u.all_wrong} all wrong, {u.mixed} mixed ({u.share}), "
                 f"{u.all_right} all right"]
        for k, r in enumerate(sft):
            name = group_row_label(r.arm) if k == 0 else r.arm.replace("SFT ", "seed ")
            parts.append(f"{name} {r.all_wrong}, {r.mixed} ({r.share}), {r.all_right}")
        return "; ".join(parts)

    n = same((r.tasks for gs in (instruct, base) for r in gs.rows), "tasks")
    return (f"Two panels of stacked horizontal bars titled {group_shares_title(instruct)}. "
            f"Each bar splits the {n} tasks into all wrong (dark grey), mixed ({GROUP_MIXED_NAME}) "
            "and all "
            f"right (light grey). Left, {instruct.title}: {panel(instruct)}. Right, "
            f"{base.title}: {panel(base)}.")


# all wrong darker than all right in both themes, both apart from the surface and the mixed hue
GROUP_GREYS = {"light": ("#5f5b53", "#d9d6cd"), "dark": ("#5a5751", "#bdb9ae")}
# mixed: a red-purple no arm uses in posts 8-10 (blue is SFT, green the control, orange
# GRPO). Reddish rather than violet so it stays apart from the SFT blue for protan and
# deutan readers too (simulated CIE76 distance 16 and 31 on light, 17 and 30 on dark; a
# violet of the same lightness is 3 to 9). L* 53 on light, 60 on dark: between the greys.
GROUP_MIXED = {"light": "#a865b5", "dark": "#b07cc6"}
GROUP_MIXED_NAME = "purple"
GROUP_COUNT_MIN = 25  # tasks: a grey segment narrower than this carries no count


def figure_group_shares(theme: Theme, panels: list[GroupShares],
                        out: Path | None = None) -> Path:
    """Two panels side by side on one task axis: per arm (untrained, SFT seeds) a 100%
    stacked bar of all wrong, mixed (with its share) and all right."""
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    dark, light = GROUP_GREYS[theme.name]
    mixed = GROUP_MIXED[theme.name]
    n = same((r.tasks for gs in panels for r in gs.rows), "tasks")
    samples = same((gs.samples for gs in panels), "samples per task")
    same((gs.temperature for gs in panels), "temperature")  # the title names one
    arms = same((tuple(r.arm for r in gs.drawn()) for gs in panels), "arms")
    W = 12.8
    fig, ax = canvas(W, 5.0)
    label_w = 1.45
    pw, gap = 4.95, 0.75                      # panel width, gap between the panels
    starts = [label_w, label_w + pw + gap]
    top = 4.6
    ax.text(0.2, top + 0.3, group_shares_title(panels[0]), ha="left", va="center",
            fontsize=13.5, fontweight="bold", color=ink)
    segs = (("all wrong", f"all wrong (0 of {samples} right)", dark),
            ("mixed", "mixed (some right, some wrong)", mixed),
            ("all right", f"all right ({samples} of {samples})", light))
    lx, ly = 0.2, top - 0.12
    for _, label, c in segs:
        ax.add_patch(Rectangle((lx, ly - 0.09), 0.3, 0.18, facecolor=c, edgecolor=muted,
                               lw=0.6))
        t = ax.text(lx + 0.4, ly, label, ha="left", va="center", fontsize=10.5, color=sec)
        lx += 0.4 + text_width(fig, t) + 0.45
    bar_h, pitch, extra = 0.4, 0.55, 0.15     # extra: the gap after untrained
    y_title = ly - 0.5
    ys, y = [], y_title - 0.5
    for i in range(len(arms)):
        ys.append(y)
        y -= pitch + (extra if i == 0 else 0)
    for i, arm in enumerate(arms):
        ax.text(starts[0] - 0.12, ys[i], group_row_label(arm), ha="right", va="center",
                fontsize=10.5, color=ink)
    y_axis = ys[-1] - bar_h / 2 - 0.15
    for x0, gs in zip(starts, panels, strict=True):
        def X(v, x0=x0):
            return x0 + pw * v / n

        ax.text(x0, y_title, gs.title, ha="left", va="center", fontsize=11.5,
                fontweight="bold", color=ink)
        for k in range(0, n + 1, 100):
            ax.plot([X(k)] * 2, [y_axis, ys[0] + bar_h / 2 + 0.08], color=theme.grid,
                    lw=0.7, zorder=0)
        for r, y in zip(gs.drawn(), ys, strict=True):
            x = x0
            for (key, _, c), v in zip(segs, (r.all_wrong, r.mixed, r.all_right), strict=True):
                w = pw * v / n
                if v:
                    ax.add_patch(Rectangle((x, y - bar_h / 2), w, bar_h, facecolor=c,
                                           edgecolor=theme.surface, lw=1.0, zorder=3))
                if key == "mixed":
                    t = ax.text(x + w / 2, y, r.share, ha="center", va="center",
                                fontsize=10, fontweight="bold", color=ink_for(c), zorder=5)
                    if text_width(fig, t) + 0.1 > w:   # too narrow: beside the bar
                        t.remove()
                        ax.text(X(n) + 0.08, y, r.share, ha="left", va="center",
                                fontsize=10, fontweight="bold", color=mixed, zorder=5)
                elif v >= GROUP_COUNT_MIN:
                    ax.text(x + w / 2, y, f"{v}", ha="center", va="center", fontsize=9.5,
                            color=ink_for(c), zorder=5)
                x += w
            ax.add_patch(Rectangle((x0, y - bar_h / 2), pw, bar_h, facecolor="none",
                                   edgecolor=muted, lw=0.72, zorder=4))
        ax.plot([x0, X(n)], [y_axis, y_axis], color=theme.axis, lw=0.8)
        for k in range(0, n + 1, 100):
            ax.plot([X(k)] * 2, [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
            ax.text(X(k), y_axis - 0.2, f"{k}", ha="center", va="center", fontsize=9.5,
                    color=muted)
        ax.text(x0 + pw / 2, y_axis - 0.45, "tasks", ha="center", va="center", fontsize=10,
                color=sec)
    bottom = y_axis - 0.65
    ax.set_ylim(bottom, top + 0.6)
    fig.set_size_inches(W, top + 0.6 - bottom)
    return save_both(fig, "group-shares", theme, out)


# --------------------------------------------------------------------------
# Tied rows (section 4, the base model): four identical rows, then a delta each
# --------------------------------------------------------------------------

TIED_ROWS_CAPTURES = ("sft-check-base.txt", "sft-pair-seed1-base.txt", "sft-base.txt")
ROWS_CHECK_TITLE = "The four embedding rows: why the base arm trains them"
ROWS_CHECK_HEADERS = ["token", "id", "norm", "cosine", "Instruct norm", "cosine"]
TRAINED_TITLE = r"Trained: real-seed(\d+)"
DELTA_HEADERS = ["token", "id", "|delta|"]
R4C_TITLE = "Training: settings, the same for both arms (r4c)"
IDENTICAL_COSINE = 0.9999  # the check's own threshold: "identical: every pairwise cosine at least"
END_TURN, START_CALL = "<|im_end|>", "<tool_call>"


@dataclass(frozen=True)
class TiedRow:
    token: str
    id: int
    norm: str    # in the base model, as printed ("0.414")
    delta: str   # |delta| after seed k's real run, as printed ("0.175")


@dataclass(frozen=True)
class TiedRows:
    model: str               # the base model
    rows: tuple[TiedRow, ...]
    table_rows: int          # rows in the embedding table
    cos_before: tuple[str, str]  # pairwise cosine range in the base model, as printed
    cos_after: tuple[str, str]   # after training, seed ``seed``
    seed: int
    params: int              # the delta's trained numbers
    width: int               # numbers per row: params / rows

    def token(self, name: str) -> TiedRow:
        hits = [r for r in self.rows if r.token == name]
        if len(hits) != 1:
            raise CaptureError(f"tied rows: no {name} row")
        return hits[0]


def cosine_range(value: str, what: str) -> tuple[str, str]:
    m = match(r"(\d\.\d{4}) to (\d\.\d{4})", value, what)
    return m.group(1), m.group(2)


def count(cell: str, what: str) -> int:
    """A count printed with thousands commas (``6,144``)."""
    return int(match(r"\d{1,3}(?:,\d{3})*", cell, what).group(0).replace(",", ""))


def _r4c_rows(text: str) -> tuple[list[tuple[str, int]], int]:
    """r4c's ``embedding rows (delta)`` block: its rows (token, id) and its trainable
    parameters (the first ``trainable parameters`` line after the block's own line;
    LoRA's line above has the same label)."""
    body = section(text, R4C_TITLE)
    head = [i for i, line in enumerate(body)
            if line[2:2 + KV_WIDTH].rstrip() == "embedding rows (delta)"]
    if len(head) != 1:
        raise CaptureError(f"r4c: expected one 'embedding rows (delta)' line, found {len(head)}")
    n_rows = to_int(match(r"(\d+) rows, zero at the start", body[head[0]][2 + KV_WIDTH + 1:],
                          "r4c, embedding rows").group(1), "r4c rows")
    rows, params = [], None
    for line in body[head[0] + 1:]:
        label, value = line[2:2 + KV_WIDTH].strip(), line[2 + KV_WIDTH + 1:]
        if label == "trainable parameters":
            params = count(value, "r4c, the rows' trainable parameters")
            break
        rows.append((label, int(match(r"id (\d+)", value, f"r4c, {label}").group(1))))
    if params is None or len(rows) != n_rows:
        raise CaptureError(f"r4c: {len(rows)} rows listed, {n_rows} announced, or no "
                           "trainable parameters line")
    return rows, params


def parse_tied_rows(check: str, pair: str, report: str) -> TiedRows:
    """The base model's four special rows: their norms and pairwise cosines as released
    (sft-check, r4e-rows), the size of each row's trained delta and the cosines after
    seed k's real run (sft-pair, r4e-after), and the delta's parameter count (sft-report
    --profile base, r4c). Every capture must name the same rows, the same model, and
    agree on the count."""
    body = section(check, ROWS_CHECK_TITLE)
    model = kv(body, "model", ROWS_CHECK_TITLE)
    if not yes_no(kv(body, "embeddings tied (input = output)", ROWS_CHECK_TITLE), "tied"):
        raise CaptureError("the base model's embeddings are not tied: no tie to draw")
    if not yes_no(kv(body, "identical in the base model", ROWS_CHECK_TITLE), "identical"):
        raise CaptureError("the four rows are not identical in the base model")
    cos_before = cosine_range(kv(body, "pairwise cosine, base", ROWS_CHECK_TITLE),
                              "pairwise cosine, base")
    table_rows = count(match(r"\S+ \(all ([\d,]+) rows\)", kv(body, "median row norm, base",
                                                                 ROWS_CHECK_TITLE),
                             "median row norm").group(1), "table rows")
    checked = table(body, ROWS_CHECK_HEADERS, ROWS_CHECK_TITLE)
    for r in checked:
        if r[3] != "1.0000":
            raise CaptureError(f"{r[0]}: cosine {r[3]} with the first row in the base model")

    hits = section_matching(pair, TRAINED_TITLE)
    if len(hits) != 1:
        raise CaptureError(f"sft-pair: expected one real run, found {len(hits)}")
    (m, trained), = hits
    seed = int(m.group(1))
    if model != kv(section(pair, "Setup"), "model", "sft-pair, Setup") \
            or model != kv(section(report, "Setup"), "model", "sft-report, Setup"):
        raise CaptureError("the three captures name different models")
    deltas = table(trained, DELTA_HEADERS, m.group(0))
    pair_params = count(match(r"([\d,]+) parameters", kv(trained, "embedding rows (delta)",
                                                         m.group(0)),
                              "sft-pair, embedding rows").group(1), "sft-pair parameters")
    before = cosine_range(kv(trained, "pairwise cosine, before", m.group(0)), "before")
    cos_after = cosine_range(kv(trained, "pairwise cosine, after", m.group(0)), "after")
    r4c_rows, params = _r4c_rows(report)

    ids = [(r[0], to_int(r[1], r[0])) for r in checked]
    if ids != [(r[0], to_int(r[1], r[0])) for r in deltas] or ids != r4c_rows:
        raise CaptureError(f"the captures list different rows: {ids}, "
                           f"{[(r[0], r[1]) for r in deltas]}, {r4c_rows}")
    if before != cos_before:
        raise CaptureError(f"sft-pair's cosine before {before}, the check's {cos_before}")
    if pair_params != params or params % len(ids):
        raise CaptureError(f"delta parameters: sft-pair {pair_params}, r4c {params}, "
                           f"{len(ids)} rows")
    if float(cos_before[0]) < IDENTICAL_COSINE or float(cos_after[1]) >= IDENTICAL_COSINE:
        raise CaptureError(f"cosines {cos_before} before and {cos_after} after: the figure "
                           "draws identical rows made distinct")
    rows = tuple(TiedRow(t, i, c[2], d[2])
                 for (t, i), c, d in zip(ids, checked, deltas, strict=True))
    tr = TiedRows(model.split("/")[-1], rows, table_rows, cos_before, cos_after, seed, params,
                  params // len(ids))
    tr.token(END_TURN), tr.token(START_CALL)
    same((r.norm for r in rows), "the four rows' norms")
    return tr


def tied_rows_caption(tr: TiedRows) -> str:
    return (f"In the base model the {number_word(len(tr.rows))} special tokens share one "
            "embedding row, and because the table also scores the output, ending a turn and "
            "opening a call always tie. A trained delta per row breaks the tie; LoRA alone "
            "can't, since it only changes the hidden state.")


def tied_rows_alt(tr: TiedRows) -> str:
    names = ", ".join(r.token for r in tr.rows)
    lo, hi = tr.cos_after
    return (f"Two panels. Left: the base model's embedding table with "
            f"{number_word(len(tr.rows))} special-token rows ({names}) drawn identical, "
            f"pairwise cosine {tr.cos_before[0]}, norm {tr.rows[0].norm}; the same table reads "
            "tokens at the input and scores them at the output, so a hidden state gives end "
            "the turn and start a call equal scores; LoRA changes the hidden state, not the "
            f"rows. Right: after training, each of the {number_word(len(tr.rows))} rows has its "
            f"own delta added (sizes {_list_and([r.delta for r in tr.rows])} in seed "
            f"{tr.seed}), the pairwise cosines fall to {lo} to {hi}, and the same hidden state "
            "gives the two tokens different scores (score bars illustrative); "
            f"{tr.params:,} trained numbers, "
            f"{len(tr.rows)} rows of {tr.width:,}.")


# The rows: other tokens pale, the four special rows one mid warm grey (the same vector),
# and after training every delta block one neutral fill, so only its length carries
# |delta|. No arm's colour: blue, green and orange mean SFT, the control and GRPO in
# posts 8-10.
TIED_FILLS = {"light": {"other": "#e6e3db", "row": "#9f9b91", "delta": "#8c8176"},
              "dark": {"other": "#2f2e2b", "row": "#6f6c66", "delta": "#a59a8f"}}
DELTA_MAX_W = 0.7  # inches: the largest delta's block
TABLE_LAYOUT = ("other", "other", 0, 1, "other", "other", 2, 3, "other", "other")


def figure_tied_rows(theme: Theme, tr: TiedRows, out: Path | None = None) -> Path:
    """Two panels with one structure: the embedding table between the model (input) and
    the scores (output). Left the four rows as released, one fill; right each with its
    trained delta, a block sized by |delta|."""
    if len(tr.rows) != 4:
        raise CaptureError(f"the layout draws four rows, the captures have {len(tr.rows)}")
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    fills = TIED_FILLS[theme.name]
    W = 12.8
    fig, ax = canvas(W, 8.0)
    pw, gap = 6.1, 0.4
    top = 7.7
    ax.text(0.2, top + 0.35, "One table reads tokens in and scores them out", ha="left",
            va="center", fontsize=13.5, fontweight="bold", color=ink)
    ax.text(0.2, top, f"{tr.model}: the embedding table is tied, so the row a token is read "
            "from is also the row it is scored with", ha="left", va="center", fontsize=10,
            color=sec)
    big = max(float(r.delta) for r in tr.rows)
    end_k = [r.token for r in tr.rows].index(END_TURN)
    call_k = [r.token for r in tr.rows].index(START_CALL)
    for p, trained in enumerate((False, True)):
        px = 0.2 + p * (pw + gap)
        ax.text(px, top - 0.55, "After training the four deltas" if trained
                else "Base model, as released", ha="left", va="center", fontsize=12,
                fontweight="bold", color=ink)
        # the hidden state and the two scores
        y_h = top - 1.25
        hx0, hx1 = px + 0.35, px + 1.75
        cells = 7
        for c in range(cells):
            ax.add_patch(Rectangle((hx0 + c * (hx1 - hx0) / cells, y_h - 0.13),
                                   (hx1 - hx0) / cells, 0.26, facecolor=tint(theme),
                                   edgecolor=muted, lw=0.7, zorder=3))
        ax.text((hx0 + hx1) / 2, y_h + 0.3, "hidden state h", ha="center", va="center",
                fontsize=10, color=sec)
        chips = [(END_TURN, "end the turn", end_k), (START_CALL, "start a call", call_k)]
        cw, cg, cx0 = 1.6, 0.25, px + 2.45
        bar_full = cw - 0.3
        lens = (0.62, 0.62) if not trained else (0.38, 0.86)  # equal / unequal, no values
        for j, ((tok, what, _), frac) in enumerate(zip(chips, lens, strict=True)):
            x = cx0 + j * (cw + cg)
            box(ax, x, y_h - 0.36, cw, 0.76, muted, fill=theme.surface, lw=1.0, z=3)
            ax.text(x + 0.15, y_h + 0.22, what, ha="left", va="center", fontsize=9.8,
                    color=ink, zorder=5)
            ax.text(x + 0.15, y_h + 0.01, tok, ha="left", va="center", fontsize=8.4,
                    family=MONO, color=sec, zorder=5)
            ax.add_patch(Rectangle((x + 0.15, y_h - 0.24), bar_full * frac, 0.12,
                                   facecolor=sec, edgecolor="none", zorder=4))
        arrow(ax, hx1 + 0.05, y_h, cx0 - 0.05, y_h, sec, lw=1.2)
        note = ("the same h, now different scores" if trained
                else "equal rows, equal scores, for any h")
        ax.text(cx0 + cw + cg / 2, y_h - 0.57, note, ha="center", va="center", fontsize=9.8,
                color=ink, fontweight="bold")
        ax.text(cx0 + cw + cg / 2, y_h - 0.8, "score bars: illustrative, not measured",
                ha="center", va="center", fontsize=8.8, color=muted)
        # the table
        row_h = 0.27
        tx0, tw = px + 2.05, 1.75
        t_top = y_h - 1.55
        ys = [t_top - (i + 0.5) * row_h for i in range(len(TABLE_LAYOUT))]
        for i, kind in enumerate(TABLE_LAYOUT):
            y = ys[i]
            if kind == "other":
                ax.add_patch(Rectangle((tx0, y - row_h / 2), tw, row_h, facecolor=fills["other"],
                                       edgecolor=theme.surface, lw=1.0, zorder=3))
                continue
            r = tr.rows[kind]
            ax.add_patch(Rectangle((tx0, y - row_h / 2), tw, row_h, facecolor=fills["row"],
                                   edgecolor=theme.surface, lw=1.0, zorder=3))
            ax.text(tx0 - 0.1, y, f"{r.token} {r.id}", ha="right", va="center", fontsize=8.6,
                    family=MONO, color=ink)
            if trained:  # + its delta, a block beside the row sized by |delta|
                dw = DELTA_MAX_W * float(r.delta) / big
                ax.text(tx0 + tw + 0.1, y, "+", ha="center", va="center", fontsize=11,
                        color=ink, fontweight="bold")
                ax.add_patch(Rectangle((tx0 + tw + 0.2, y - row_h / 2 + 0.02), dw,
                                       row_h - 0.04, facecolor=fills["delta"], edgecolor=muted,
                                       lw=0.6, zorder=4))
                ax.text(tx0 + tw + 0.3 + DELTA_MAX_W, y, f"|delta| {r.delta}", ha="left",
                        va="center", fontsize=9, color=sec)
            else:
                ax.text(tx0 + tw + 0.12, y, f"norm {r.norm}", ha="left", va="center",
                        fontsize=9, color=sec)
        if trained:
            ax.text(tx0 + tw + 0.2, (ys[4] + ys[5]) / 2, "delta blocks: length to scale",
                    ha="left", va="center", fontsize=8.8, color=muted)
        ax.add_patch(Rectangle((tx0, ys[-1] - row_h / 2), tw, len(ys) * row_h,
                               facecolor="none", edgecolor=muted, lw=0.8, zorder=5))
        ax.text(tx0 - 0.1, ys[0], "embedding table,", ha="right", va="center",
                fontsize=9.6, color=sec)
        ax.text(tx0 - 0.1, ys[1], "one row per token", ha="right", va="center",
                fontsize=9.6, color=sec)
        lo, hi = tr.cos_after if trained else tr.cos_before
        cos = f"{lo} to {hi} (seed {tr.seed})" if trained else lo
        ax.text(tx0 + tw + 0.12, (ys[8] + ys[9]) / 2 + 0.1,
                "pairwise cosine" if trained else "the same vector:", ha="left",
                va="center", fontsize=9.4, color=ink, fontweight="bold")
        ax.text(tx0 + tw + 0.12, (ys[8] + ys[9]) / 2 - 0.12,
                cos if trained else f"pairwise cosine {cos}", ha="left", va="center",
                fontsize=9.4, color=ink, fontweight="bold")
        # output: the table up to the scores
        ox = tx0 + tw / 2
        arrow(ax, ox, t_top + 0.04, ox, y_h - 0.72, sec, lw=1.2)
        ax.text(ox - 0.12, t_top + 0.55, "output: score = h · row", ha="right", va="center",
                fontsize=9.6, color=sec)
        ax.text(ox - 0.12, t_top + 0.33, "(tied: the same table)", ha="right", va="center",
                fontsize=9.6, color=sec)
        # input: a row down into the model
        t_bot = ys[-1] - row_h / 2
        y_m = t_bot - 0.85
        arrow(ax, ox, t_bot - 0.04, ox, y_m + 0.28, sec, lw=1.2)
        ax.text(ox + 0.12, (t_bot + y_m + 0.28) / 2, "input: read a token's row", ha="left",
                va="center", fontsize=9.6, color=sec)
        mx0, mx1 = px + 0.75, px + pw - 0.6
        box(ax, mx0, y_m - 0.28, mx1 - mx0, 0.56, muted, fill=theme.surface, lw=1.0, z=3)
        ax.text((mx0 + mx1) / 2, y_m, "the model's layers (attention, MLP)", ha="center",
                va="center", fontsize=10, color=ink, zorder=5)
        # h: from the model, round the left of the table, up to the hidden state
        lx = px + 0.12
        ax.plot([mx0, lx, lx], [y_m, y_m, y_h], color=sec, lw=1.2, zorder=2)
        arrow(ax, lx, y_h, hx0 - 0.03, y_h, sec, lw=1.2)
        ax.text(lx + 0.08, y_h - 0.45, "h", ha="left", va="center", fontsize=10,
                color=sec, fontstyle="italic")
        under = (f"{tr.params:,} trained numbers: {len(tr.rows)} rows x {tr.width:,}" if trained
                 else "LoRA changes h, not the rows")
        ax.text((mx0 + mx1) / 2, y_m - 0.5, under, ha="center", va="center", fontsize=10,
                color=ink, fontweight="bold")
    bottom = y_m - 0.8
    ax.plot([0.2 + pw + gap / 2] * 2, [bottom + 0.2, top - 0.35], color=theme.grid, lw=1.0)
    ax.set_ylim(bottom, top + 0.6)
    fig.set_size_inches(W, top + 0.6 - bottom)
    return save_both(fig, "tied-rows", theme, out)


# --------------------------------------------------------------------------
# Delta training (section 4): how the four rows' deltas are trained, one step
# --------------------------------------------------------------------------

R4C_DELTA_DTYPE = "dtype: embedding rows delta"


def delta_dtype(report: str) -> str:
    """The delta's dtype as r4c prints it (``float32``)."""
    return match(r"\w+", kv(section(report, R4C_TITLE), R4C_DELTA_DTYPE, R4C_TITLE),
                 "r4c, the delta's dtype").group(0)


HT = r"h^{\!\!\top}\!"  # mathtext for the post's h^T, without the gap \top leaves


def delta_training_caption(tr: TiedRows, dtype: str) -> str:
    return (f"How the {number_word(len(tr.rows))} rows are trained. A small {dtype} table, "
            "delta, starts at zero beside the frozen embedding. Because the embedding is tied, "
            "the same rows are read on the way in and scored on the way out, so delta is added "
            "in both places and learns from both. After training it is merged into the table.")


def delta_training_alt(tr: TiedRows, dtype: str) -> str:
    k = number_word(len(tr.rows))
    names = ", ".join(f"{r.token} ({r.id})" for r in tr.rows)
    call = tr.token(START_CALL)
    return (f"A mechanism diagram of one training step, left to right. The input token "
            f"{call.token} (id {call.id}) reads its row of the frozen grey embedding table E "
            f"({tr.table_rows:,} rows x {tr.width:,}), in which {k} rows are marked: {names}, "
            f"nearly identical before training (pairwise cosine {tr.cos_before[0]}). Beside those rows sits the "
            f"trained delta table, {len(tr.rows)} rows x {tr.width:,} = {tr.params:,} numbers, "
            f"{dtype}, starting at 0; a plus sign joins each marked row to its delta, so the row "
            "read in is e_t + Delta_t for the four ids and E's row unchanged for every other "
            "token. The row goes into the model's layers (attention, MLP: frozen weights plus "
            "LoRA adapters), which produce the hidden state h. On the output side the same table "
            "E and the same delta are drawn again, joined to the input side by a dashed line "
            "labelled tied: the same table and the same delta; each token's score is "
            "s_t = h.e_t + h.Delta_t for the four tokens and h.e_t for the rest, with two score "
            f"bars, {END_TURN} and {START_CALL}, of different lengths (illustrative). From the "
            "loss, gradient arrows run back to delta at both places it was used, labelled "
            "gradient reaches delta from both uses: straight down into the output-side "
            "delta, and into the layers box and out of it again to the input-side delta "
            "(labelled back through the layers); a crossed-out arrow into E is labelled no "
            "update: frozen. A footer says that after training, merge writes e_t + Delta_t "
            f"into the table, so the saved model is an ordinary model with {k} changed rows "
            "(merge_rows in lora.py).")


def figure_delta_training(theme: Theme, tr: TiedRows, dtype: str,
                          out: Path | None = None) -> Path:
    """One training step of the base arm, left to right: the token's row read from the
    frozen table plus its delta (``DeltaEmbedding``), the layers with LoRA, the hidden
    state, the same table and delta again scoring the output (``DeltaHead``), and the
    gradient back to the one delta from both uses. Frozen parts in tied-rows' greys, the
    delta and LoRA in its delta fill with an ink edge."""
    if len(tr.rows) != 4:
        raise CaptureError(f"the layout draws four rows, the captures have {len(tr.rows)}")
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    fills = TIED_FILLS[theme.name]
    k = len(tr.rows)
    W = 12.8
    fig, ax = canvas(W, 8.0)
    top = 7.6
    ax.text(0.2, top + 0.35, f"One small trainable table, added to {number_word(k)} frozen "
            "rows, used on the way in and on the way out", ha="left", va="center", fontsize=13.5,
            fontweight="bold", color=ink)
    ax.text(0.2, top, f"{tr.model}, base arm: one training step. The same delta is added where "
            "a row is read and where it is scored.", ha="left", va="center", fontsize=10,
            color=sec)

    def trained_patch(x, y, w, h, z=4):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fills["delta"], edgecolor=ink,
                               lw=1.1, zorder=z))

    # legend, right of the subtitle row
    lx = W - 2.55
    ax.add_patch(Rectangle((lx, top + 0.27), 0.28, 0.16, facecolor=fills["row"],
                           edgecolor=theme.surface, lw=1.0, zorder=4))
    ax.text(lx + 0.36, top + 0.35, "frozen", ha="left", va="center", fontsize=9.6, color=sec)
    trained_patch(lx + 1.05, top + 0.27, 0.28, 0.16)
    ax.text(lx + 1.41, top + 0.35, "trained", ha="left", va="center", fontsize=9.6, color=sec)

    # columns (inches)
    in_x, d_in_x, tw = 2.75, 4.0, 1.0          # input: E, then delta
    mx0, mx1 = 5.35, 7.0                        # the layers
    hx0, hx1 = 7.3, 7.55                        # h, a column of cells
    out_x, d_out_x = 7.9, 9.15                  # output: E, then delta
    name_x, bar_x, bar_full = 10.27, 11.2, 1.3  # output rows' names and score bars
    head_y, lane_y = top - 0.6, top - 1.2
    rh = 0.28
    t_top = top - 1.75
    ys = [t_top - (i + 0.5) * rh for i in range(len(TABLE_LAYOUT))]
    t_bot = ys[-1] - rh / 2
    row_y = {kind: ys[i] for i, kind in enumerate(TABLE_LAYOUT) if kind != "other"}
    names = [r.token for r in tr.rows]
    end_k, call_k = names.index(END_TURN), names.index(START_CALL)

    for x, text in ((0.2, "Input: read the token's row"), (mx0, "The layers"),
                    (out_x, "Output: score every token")):
        ax.text(x, head_y, text, ha="left", va="center", fontsize=12, fontweight="bold",
                color=ink)

    def table(x0, label):
        for i, kind in enumerate(TABLE_LAYOUT):
            fill = fills["other"] if kind == "other" else fills["row"]
            ax.add_patch(Rectangle((x0, ys[i] - rh / 2), tw, rh, facecolor=fill,
                                   edgecolor=theme.surface, lw=1.0, zorder=3))
        ax.add_patch(Rectangle((x0, t_bot), tw, len(ys) * rh, facecolor="none",
                               edgecolor=muted, lw=0.8, zorder=5))
        ax.text(x0 + tw / 2, ys[0], label, ha="center", va="center", fontsize=9.2,
                color=ink_for(fills["other"]), zorder=6)

    def deltas(x0):
        for j in range(k):
            y = row_y[j]
            ax.text(x0 - 0.13, y, "+", ha="center", va="center", fontsize=11, color=ink,
                    fontweight="bold")
            trained_patch(x0, y - rh / 2 + 0.025, tw, rh - 0.05)
        ax.text(x0, (ys[0] + ys[1]) / 2, "delta", ha="left", va="center", fontsize=10,
                color=ink, fontweight="bold")

    # input side
    table(in_x, "E, frozen")
    deltas(d_in_x)
    for j, r in enumerate(tr.rows):
        ax.text(in_x - 0.1, row_y[j], f"{r.token} {r.id}", ha="right", va="center",
                fontsize=8.6, family=MONO, color=ink,
                fontweight="bold" if j == call_k else "normal")
    # the input token: a chip at the lane's height, an arrow round to its row's label
    call = tr.rows[call_k]
    cx0, cx1 = 0.2, 1.35
    box(ax, cx0, lane_y - 0.27, cx1 - cx0, 0.54, ink, fill=tint(theme), lw=1.1, z=3)
    ax.text((cx0 + cx1) / 2, lane_y + 0.1, call.token, ha="center", va="center",
            fontsize=9.4, family=MONO, color=ink_for(tint(theme)), fontweight="bold", zorder=5)
    ax.text((cx0 + cx1) / 2, lane_y - 0.13, "input token", ha="center", va="center",
            fontsize=8.8, color=ink_for(tint(theme)), zorder=5)
    label_left = in_x - 0.1 - len(f"{call.token} {call.id}") * char_width(8.6)
    ax.plot([0.5, 0.5], [lane_y - 0.27, row_y[call_k]], color=sec, lw=1.2, zorder=2)
    arrow(ax, 0.5, row_y[call_k], label_left - 0.08, row_y[call_k], sec, lw=1.2)
    # the summed row into the layers
    arrow(ax, d_in_x + tw + 0.04, row_y[call_k], mx0 - 0.03, row_y[call_k], sec, lw=1.2)

    # the layers
    m_top, m_bot = ys[1] + rh / 2, ys[8] - rh / 2
    mc = (mx0 + mx1) / 2
    box(ax, mx0, m_bot, mx1 - mx0, m_top - m_bot, muted, fill=theme.surface, lw=1.0, z=3)
    ax.text(mc, m_top - 0.3, "the model's layers", ha="center", va="center", fontsize=10,
            color=ink, zorder=5)
    ax.text(mc, m_top - 0.55, "(attention, MLP)", ha="center", va="center", fontsize=9.4,
            color=sec, zorder=5)
    sx = mx0 + 0.2
    ax.add_patch(Rectangle((sx, m_bot + 0.62), 0.22, 0.14, facecolor=fills["row"],
                           edgecolor=theme.surface, lw=1.0, zorder=4))
    ax.text(sx + 0.32, m_bot + 0.69, "frozen weights", ha="left", va="center", fontsize=9.4,
            color=ink, zorder=5)
    trained_patch(sx, m_bot + 0.25, 0.22, 0.14)
    ax.text(sx + 0.32, m_bot + 0.32, "+ LoRA adapters", ha="left", va="center", fontsize=9.4,
            color=ink, zorder=5)

    # h
    y_mid = (m_top + m_bot) / 2
    cells = 7
    ch = 0.17
    h_top = y_mid + cells * ch / 2
    for c in range(cells):
        ax.add_patch(Rectangle((hx0, h_top - (c + 1) * ch), hx1 - hx0, ch,
                               facecolor=tint(theme), edgecolor=muted, lw=0.7, zorder=3))
    ax.text((hx0 + hx1) / 2, h_top + 0.17, "$h$", ha="center", va="center", fontsize=11,
            color=ink)
    arrow(ax, mx1 + 0.03, y_mid, hx0 - 0.03, y_mid, sec, lw=1.2)
    arrow(ax, hx1 + 0.03, y_mid, out_x - 0.03, y_mid, sec, lw=1.2)

    # output side: the same table and delta, then each marked row's score
    table(out_x, "E, frozen")
    deltas(d_out_x)
    for j, r in enumerate(tr.rows):
        ax.text(name_x, row_y[j], r.token, ha="left", va="center", fontsize=8.6,
                family=MONO, color=ink)
    for j, frac in ((end_k, 0.4), (call_k, 1.0)):  # unequal, no values
        ax.add_patch(Rectangle((bar_x, row_y[j] - 0.07), bar_full * frac, 0.14,
                               facecolor=sec, edgecolor="none", zorder=4))
    ax.text(name_x, ys[1], "score, illustrative", ha="left", va="center", fontsize=9.2,
            color=muted)
    ax.text(name_x, ys[8], "different deltas,", ha="left", va="center", fontsize=9.2,
            color=muted)
    ax.text(name_x, ys[9], "different scores", ha="left", va="center", fontsize=9.2,
            color=muted)

    # the tie: a dashed bracket under both pairs
    tie_y = t_bot - 0.3
    dash = (0, (3, 2))
    for x in (in_x + tw / 2, out_x + tw / 2):
        ax.plot([x, x], [t_bot, tie_y], color=sec, lw=1.1, ls=dash, zorder=2)
    for x in (d_in_x + tw / 2, d_out_x + tw / 2):
        ax.plot([x, x], [row_y[k - 1] - rh / 2, tie_y], color=sec, lw=1.1, ls=dash, zorder=2)
    ax.plot([in_x + tw / 2, d_out_x + tw / 2], [tie_y, tie_y], color=sec, lw=1.1, ls=dash,
            zorder=2)
    ax.text((mx0 + mx1) / 2 + 0.2, tie_y, "tied: the same table and the same delta",
            ha="center", va="center", fontsize=9.8, color=ink, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="square,pad=0.25", facecolor=theme.surface, edgecolor="none"))

    # notes under each side
    n_y = tie_y - 0.42
    ax.text(0.2, n_y, f"delta: {k} rows x {tr.width:,} = {tr.params:,} numbers, {dtype}, "
            "starts at 0", ha="left", va="center", fontsize=9.8, color=ink, fontweight="bold")
    ax.text(0.2, n_y - 0.27, r"row in: $e_t + \Delta_t$ for the " f"{number_word(k)} ids;", ha="left",
            va="center", fontsize=9.8, color=sec)
    ax.text(0.2, n_y - 0.52, r"every other token reads $e_t$ unchanged", ha="left",
            va="center", fontsize=9.8, color=sec)
    ax.text(0.2, n_y - 0.77, f"E: {tr.table_rows:,} rows x {tr.width:,}; the {k} marked rows "
            f"start nearly identical (pairwise cosine {tr.cos_before[0]})", ha="left",
            va="center", fontsize=9.8, color=sec)
    ax.text(out_x, n_y, f"score $s_t = {HT}e_t + {HT}\\Delta_t$", ha="left",
            va="center", fontsize=10.4, color=ink, fontweight="bold")
    ax.text(out_x, n_y - 0.27, f"for the {number_word(k)} tokens;", ha="left", va="center", fontsize=9.8,
            color=sec)
    ax.text(out_x, n_y - 0.52, f"every other token scores ${HT}e_t$", ha="left",
            va="center", fontsize=9.8, color=sec)

    # backward: from the loss, one lane over the top, down into delta at both uses
    lb0, lb1 = 11.2, 12.55
    box(ax, lb0, lane_y - 0.24, lb1 - lb0, 0.48, ink, fill=theme.surface, lw=1.1, z=3)
    ax.text((lb0 + lb1) / 2, lane_y, "loss", ha="center", va="center", fontsize=10,
            color=ink, zorder=5)
    arrow(ax, 12.35, row_y[call_k] + 0.09, 12.35, lane_y - 0.26, sec, lw=1.2)
    # the output-side delta straight from the loss; the input-side delta through the
    # layers: into the box's top, out of it again, over to the input delta
    gx_in, gx_out = d_in_x + 0.72, d_out_x + 0.72
    g_into, g_out_of = mx1 - 0.3, mx0 + 0.3
    ax.plot([lb0, g_into], [lane_y, lane_y], color=ink, lw=1.1, zorder=2)
    arrow(ax, gx_out, lane_y, gx_out, row_y[0] + rh / 2 + 0.03, ink, lw=1.1)
    arrow(ax, g_into, lane_y, g_into, m_top + 0.03, ink, lw=1.1)
    y_back = t_top + 0.2
    ax.plot([g_out_of, g_out_of, gx_in], [m_top, y_back, y_back], color=ink, lw=1.1,
            zorder=2)
    arrow(ax, gx_in, y_back, gx_in, row_y[0] + rh / 2 + 0.03, ink, lw=1.1)
    ax.text(gx_in + 0.1, y_back + 0.14, "back through the layers", ha="left", va="center",
            fontsize=9.2, color=sec)
    ax.text((g_into + lb0) / 2, lane_y + 0.2, "gradient reaches delta from both uses",
            ha="center", va="center", fontsize=9.8, color=ink, fontweight="bold")
    ex = out_x + 0.5
    arrow(ax, ex, lane_y, ex, t_top + 0.03, muted, lw=1.0)
    xm, xs = (lane_y + t_top) / 2, 0.08
    for s in (1, -1):
        ax.plot([ex - xs, ex + xs], [xm - s * xs, xm + s * xs], color=ink, lw=1.6, zorder=6)
    ax.text(ex - 0.16, xm, "no update: frozen", ha="right", va="center", fontsize=9.2,
            color=sec)

    # footer: the merge
    f_top = n_y - 1.07
    fh = 0.42
    box(ax, 0.2, f_top - fh, W - 0.4, fh, muted, fill=tint(theme), lw=0.8, z=2)
    ax.text(0.38, f_top - fh / 2, "After training: merge writes $e_t + \\Delta_t$ into the "
            f"table, so the saved model is an ordinary model with {number_word(k)} changed "
            "rows (merge_rows in lora.py).", ha="left", va="center", fontsize=9.8,
            color=ink_for(tint(theme)), zorder=5)
    bottom = f_top - fh - 0.15
    ax.set_ylim(bottom, top + 0.6)
    fig.set_size_inches(W, top + 0.6 - bottom)
    return save_both(fig, "delta-training", theme, out)


# --------------------------------------------------------------------------
# Four rows (section 4): one figure for the tie, why LoRA alone keeps it, and the fix
# --------------------------------------------------------------------------

R4C_LORA = "LoRA"
R4C_ALL = "trainable parameters, all"
# The trained accent: a raspberry no other figure in posts 8-10 uses (blue is SFT, green
# the control, orange GRPO, purple group-shares' "mixed"), stepped per surface so it sits
# far from the frozen greys in lightness as well as hue: light L* 36 against the grey row's
# 64, dark L* 68 against 46. Every trained patch also gets an ink edge and a "trained" label,
# so colour never carries the distinction alone.
FOUR_ROWS_ACCENT = {"light": "#a3175a", "dark": "#f283b0"}
FOUR_ROWS_ACCENT_NAME = "raspberry"


@dataclass(frozen=True)
class FourRows:
    tr: TiedRows
    dtype: str          # the delta's dtype (r4c)
    rank: int           # LoRA's rank (r4c)
    lora_params: int    # LoRA's trainable parameters (r4c)
    all_params: int     # every trainable parameter: LoRA + the deltas (r4c)


def _r4c_lora(text: str) -> tuple[int, int]:
    """r4c's ``LoRA`` line (its rank) and the first ``trainable parameters`` line under it
    (the delta block below has a line with the same label)."""
    body = section(text, R4C_TITLE)
    head = [i for i, line in enumerate(body) if line[2:2 + KV_WIDTH].rstrip() == R4C_LORA]
    if len(head) != 1:
        raise CaptureError(f"r4c: expected one 'LoRA' line, found {len(head)}")
    rank = int(match(r"rank (\d+), alpha \d+, dropout \S+", body[head[0]][2 + KV_WIDTH + 1:],
                     "r4c, LoRA").group(1))
    for line in body[head[0] + 1:]:
        if line[2:2 + KV_WIDTH].strip() == "trainable parameters":
            return rank, count(line[2 + KV_WIDTH + 1:], "r4c, LoRA's trainable parameters")
    raise CaptureError("r4c: no trainable parameters line under LoRA")


def parse_four_rows(check: str, pair: str, report: str) -> FourRows:
    """The tied-rows captures (:func:`parse_tied_rows`), the delta's dtype and LoRA's rank
    and parameter count from r4c; LoRA's count plus the deltas' must be r4c's total."""
    tr = parse_tied_rows(check, pair, report)
    rank, lora = _r4c_lora(report)
    total = count(kv(section(report, R4C_TITLE), R4C_ALL, R4C_TITLE), "r4c, all trainable")
    if lora + tr.params != total:
        raise CaptureError(f"r4c: LoRA {lora:,} + deltas {tr.params:,} is not the total "
                           f"{total:,}")
    return FourRows(tr, delta_dtype(report), rank, lora, total)


def bare(token: str) -> str:
    """A special token without its angle brackets and bars (``<|im_end|>`` -> ``im_end``),
    for alt text the post embeds in markdown, where an unclosed tag-like token stops the
    image from rendering."""
    return token.replace("<|", "").replace("|>", "").replace("<", "").replace(">", "")


def four_rows_steps(fr: FourRows) -> list[str]:
    """The five numbered steps the figure's badges mark, as the caption says them."""
    k = number_word(len(fr.tr.rows))
    return [f"the {k} rows start nearly identical",
            "the table is tied, so the same rows score the output",
            "LoRA changes h, but nearly identical rows still score almost the same",
            "a trained delta per row, added at both ends, lets the scores differ",
            "training updates only LoRA and the deltas, which are then merged into E"]


CIRCLED = "①②③④⑤"


def four_rows_caption(fr: FourRows) -> str:
    steps = four_rows_steps(fr)
    body = "; ".join(f"{CIRCLED[i]} {s}" for i, s in enumerate(steps))
    return (f"How the base arm trains the {number_word(len(fr.tr.rows))} special tokens' rows: "
            f"{body}.")


def four_rows_alt(fr: FourRows) -> str:
    tr = fr.tr
    k = number_word(len(tr.rows))
    names = ", ".join(f"{bare(r.token)} ({r.id})" for r in tr.rows)
    call = bare(START_CALL)
    lo, hi = tr.cos_after
    return (f"Two stacked panels with the same left-to-right pipeline, numbered 1 to 5. In "
            f"each, the input token {call} reads its row of the embedding table E, all "
            f"{tr.table_rows:,} rows frozen and drawn in one grey, in which {k} rows are "
            f"outlined and labelled: {names}. The row goes into the model's "
            f"layers, where the frozen weights are grey and LoRA's B A (rank {fr.rank}) is "
            f"trained ({FOUR_ROWS_ACCENT_NAME}); the layers give the hidden state h, which the same table E scores at the output; a dashed line "
            f"labelled tied joins the input and output tables. Top panel, LoRA alone: the "
            f"tie stays. 1: the {k} rows are nearly identical, pairwise cosine "
            f"{tr.cos_before[0]}, norm {tr.rows[0].norm}. 2: tied, the same E rows at input "
            f"and output. 3: score s_t = h^T e_t; the {k} tokens' score bars are equal "
            f"(illustrative), because LoRA changes h but nearly identical rows still score "
            f"almost the same. Bottom panel, LoRA plus {k} trained deltas: the tie breaks. 4: a "
            f"trained delta ({FOUR_ROWS_ACCENT_NAME}) sits beside each of the {k} rows at the "
            f"input and at the output, the same delta at both ends (tied), {len(tr.rows)} "
            f"rows x {tr.width:,} = {tr.params:,} numbers, {fr.dtype}, starting at 0; the row "
            f"read in is e_t + Delta_t and the score is s_t = h^T e_t + h^T Delta_t, so the "
            f"{k} score bars now differ (illustrative); pairwise cosine after "
            f"training {lo} to {hi} (seed {tr.seed}). 5: gradient arrows run from the loss to "
            f"the output-side deltas, and back through the layers to LoRA and the input-side "
            f"deltas; E and the model's weights get none. A footer: trained, LoRA {fr.lora_params:,} + deltas "
            f"{tr.params:,} = {fr.all_params:,} parameters; after training each delta is "
            f"merged into its row, so the saved model is an ordinary model with "
            f"{k} changed rows.")


def four_rows_bars(names: list[str]) -> list[float]:
    """The bottom panel's illustrative bar lengths (fractions of the full bar), one per
    token: all four differ, END_TURN the shortest and START_CALL the longest."""
    fracs = [0.55, 0.3, 1.0, 0.75]  # in TABLE order: im_start, im_end, tool_call, /tool_call
    order = ["<|im_start|>", END_TURN, START_CALL, "</tool_call>"]
    if sorted(names) != sorted(order):
        raise CaptureError(f"four-rows: unexpected tokens {names}")
    return [fracs[order.index(n)] for n in names]


def figure_four_rows(theme: Theme, fr: FourRows, out: Path | None = None) -> Path:
    """Two stacked panels on one pipeline (input E, the layers with LoRA, h, output E, the
    scores): LoRA alone keeps the tie; LoRA plus a trained delta per row breaks it."""
    tr = fr.tr
    if len(tr.rows) != 4:
        raise CaptureError(f"the layout draws four rows, the captures have {len(tr.rows)}")
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    fills = TIED_FILLS[theme.name]
    accent = FOUR_ROWS_ACCENT[theme.name]
    k = len(tr.rows)
    names = [r.token for r in tr.rows]
    end_k, call_k = names.index(END_TURN), names.index(START_CALL)
    W = 12.8
    fig, ax = canvas(W, 12.0)
    small, body = 8.6, 9.4

    # columns (inches), shared by both panels
    lbl_r = 1.85                       # input row labels end here
    e_in, d_in, tw, dw = 1.95, 2.90, 0.75, 0.40
    slot = 3.42                        # callouts right of the input
    lay0, lay1 = 4.85, 6.75            # the layers
    hx0, hx1 = 7.0, 7.2                # h
    e_out, d_out = 7.45, 8.40
    name_x, bar_x, bar_full = 8.98, 9.88, 0.95
    right = 10.98                      # callout column
    rh = 0.25

    def trained_patch(x, y, w, h, z=4):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=accent, edgecolor=ink, lw=0.9,
                               zorder=z))

    def frozen_patch(x, y, w, h, z=4):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fills["row"], edgecolor=muted, lw=0.6,
                               zorder=z))

    def badge(x, y, n):
        ax.text(x, y, str(n), ha="center", va="center", fontsize=small, fontweight="bold",
                color=ink, zorder=8,
                bbox=dict(boxstyle="circle,pad=0.22", facecolor=theme.surface, edgecolor=ink,
                          linewidth=1.0))

    def say(x, y, text, *, size=body, color=None, bold=False, ha="left", **kw):
        ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color or ink,
                fontweight="bold" if bold else "normal", **kw)

    # header and legend
    top = 11.7
    say(0.2, top, f"{number_word(k).capitalize()} nearly identical rows in a tied table, and "
        "how a delta per row separates them", size=13.5, bold=True)
    say(0.2, top - 0.34, f"{tr.model}, base arm. Score bars are illustrative, not measured.",
        size=10, color=sec)
    lx = W - 3.55
    frozen_patch(lx, top - 0.08, 0.3, 0.17)
    say(lx + 0.4, top, "frozen: E and the model's weights", color=sec)
    trained_patch(lx, top - 0.42, 0.3, 0.17)
    say(lx + 0.4, top - 0.34, f"trained: LoRA's B A and the {number_word(k)} deltas",
        color=sec)

    def panel(P, trained):
        say(0.2, P, f"LoRA + {number_word(k)} trained deltas: the tie breaks" if trained
            else "LoRA alone: the tie stays", size=12, bold=True)
        y_tie = P - 0.48
        t_top = P - 0.92
        ys = [t_top - (i + 0.5) * rh for i in range(len(TABLE_LAYOUT))]
        t_bot = ys[-1] - rh / 2
        row_y = {kind: ys[i] for i, kind in enumerate(TABLE_LAYOUT) if kind != "other"}

        def table(x0):
            # all of E in the frozen fill, the four rows included: they are marked by an
            # outline and their labels, never by a fill of their own
            for i in range(len(TABLE_LAYOUT)):
                ax.add_patch(Rectangle((x0, ys[i] - rh / 2), tw, rh, facecolor=fills["row"],
                                       edgecolor=theme.surface, lw=1.0, zorder=3))
            ax.add_patch(Rectangle((x0, t_bot), tw, len(ys) * rh, facecolor="none",
                                   edgecolor=muted, lw=0.8, zorder=5))
            for j in range(k):
                ax.add_patch(Rectangle((x0 + 0.03, row_y[j] - rh / 2 + 0.03), tw - 0.06,
                                       rh - 0.06, facecolor="none", edgecolor=ink, lw=1.5,
                                       zorder=6))
            say(x0 + tw / 2, ys[0], "E", size=10, ha="center", bold=True,
                color=ink_for(fills["row"]), zorder=6)
            say(x0 + tw / 2, t_bot - 0.15, f"E, all {tr.table_rows:,}", size=small,
                ha="center", color=sec)
            say(x0 + tw / 2, t_bot - 0.33, "rows, frozen", size=small, ha="center", color=sec)

        def deltas(x0):
            for j in range(k):
                say(x0 - 0.1, row_y[j], "+", size=11, bold=True, ha="center")
                trained_patch(x0, row_y[j] - rh / 2 + 0.03, dw, rh - 0.06)

        # input: the token, its row, the delta
        table(e_in)
        for j, r in enumerate(tr.rows):
            say(lbl_r, row_y[j], f"{r.token} {r.id}", size=small, ha="right", family=MONO,
                bold=j == call_k)
        call = tr.rows[call_k]
        cx0, cx1, cy = 0.2, 1.4, y_tie
        box(ax, cx0, cy - 0.22, cx1 - cx0, 0.44, ink, fill=tint(theme), lw=1.0, z=3)
        say((cx0 + cx1) / 2, cy + 0.08, call.token, size=small, ha="center", family=MONO,
            bold=True, color=ink_for(tint(theme)), zorder=5)
        say((cx0 + cx1) / 2, cy - 0.11, "input token", size=small, ha="center",
            color=ink_for(tint(theme)), zorder=5)
        label_left = lbl_r - len(f"{call.token} {call.id}") * char_width(small)
        ax.plot([0.32, 0.32], [cy - 0.22, row_y[call_k]], color=sec, lw=1.1, zorder=2)
        arrow(ax, 0.32, row_y[call_k], label_left - 0.07, row_y[call_k], sec, lw=1.1)
        if trained:
            deltas(d_in)
            in_edge = d_in + dw
            badge(slot + 0.1, (ys[4] + ys[5]) / 2 + 0.11, 4)
            say(slot + 0.28, (ys[4] + ys[5]) / 2 + 0.11, "a delta per row,")
            say(slot + 0.28, (ys[4] + ys[5]) / 2 - 0.11, "starts at 0")
        else:
            in_edge = e_in + tw
            badge(e_in + tw + 0.22, ys[1], 1)
            say(e_in + tw + 0.4, ys[1], "nearly identical:", bold=True)
            say(e_in + tw + 0.4, ys[2], f"cosine {tr.cos_before[0]},")
            say(e_in + tw + 0.4, ys[3], f"norm {tr.rows[0].norm}")
        arrow(ax, in_edge + 0.04, row_y[call_k], lay0 - 0.03, row_y[call_k], sec, lw=1.1)

        # the layers: frozen W and LoRA's B A
        m_top, m_bot = ys[1] + rh / 2, ys[8] - rh / 2
        mc = (lay0 + lay1) / 2
        box(ax, lay0, m_bot, lay1 - lay0, m_top - m_bot, muted, fill=theme.surface, lw=1.0, z=3)
        say(mc, m_top - 0.22, "the model's layers", size=10, ha="center", zorder=5)
        say(mc, m_top - 0.44, "(attention, MLP)", size=small, ha="center", color=sec, zorder=5)
        cx, y_lora = lay0 + 0.18, m_bot + 0.5  # the chips, centred under the title
        frozen_patch(cx, y_lora + 0.3, 0.22, 0.14, z=5)
        say(cx + 0.3, y_lora + 0.37, "frozen weights", zorder=5)
        trained_patch(cx, y_lora - 0.07, 0.22, 0.14, z=5)
        lora_t = ax.text(cx + 0.3, y_lora, f"LoRA: B A, rank {fr.rank}", ha="left",
                         va="center", fontsize=body, color=ink, zorder=5)

        # h, then the output table
        y_mid = (m_top + m_bot) / 2
        cells, ch = 7, 0.17
        h_top = y_mid + cells * ch / 2
        for c in range(cells):
            ax.add_patch(Rectangle((hx0, h_top - (c + 1) * ch), hx1 - hx0, ch,
                                   facecolor=tint(theme), edgecolor=muted, lw=0.7, zorder=3))
        say((hx0 + hx1) / 2, h_top + 0.16, "$h$", size=11, ha="center")
        arrow(ax, lay1 + 0.03, y_mid, hx0 - 0.03, y_mid, sec, lw=1.1)
        arrow(ax, hx1 + 0.03, y_mid, e_out - 0.03, y_mid, sec, lw=1.1)
        table(e_out)
        if trained:
            deltas(d_out)
        for j, r in enumerate(tr.rows):
            say(name_x, row_y[j], r.token, size=small, family=MONO)
        say(name_x, ys[1], "score, illustrative", size=small, color=muted)
        # a bar for every token: equal in the top panel; in the bottom all four differ, with
        # im_end and tool_call (the pair that matters) the shortest and longest, the other
        # two between them in the lighter grey
        fracs = four_rows_bars(names) if trained else [0.6] * k
        for j, frac in enumerate(fracs):
            ax.add_patch(Rectangle((bar_x, row_y[j] - 0.07), bar_full * frac, 0.14,
                                   facecolor=sec if j in (end_k, call_k) else muted,
                                   edgecolor="none", zorder=4))
        lo, hi = tr.cos_after if trained else tr.cos_before
        say(name_x, ys[8], "pairwise cosine" + (" after training:" if trained else ":"),
            color=sec)
        say(name_x, ys[9], f"{lo} to {hi} (seed {tr.seed})" if trained else lo,
            bold=trained, color=ink if trained else sec)
        yc = (row_y[end_k] + row_y[call_k]) / 2
        if trained:
            say(right, yc + 0.11, "different deltas,", bold=True)
            say(right, yc - 0.11, "different scores", bold=True)
        else:
            # left of the trained panel's column (the equal bars end at 10.45), so the
            # longest line ends inside the canvas
            c3 = right - 0.35
            badge(c3 + 0.1, yc + 0.24, 3)
            say(c3 + 0.28, yc + 0.24, "LoRA changes h;", bold=True)
            say(c3 + 0.28, yc + 0.02, "nearly identical rows", bold=True)
            say(c3 + 0.28, yc - 0.2, "still score almost the same", bold=True)

        # the tie: one dashed line over the top, from each input part to its output twin
        dash = (0, (3, 2))
        xs = [e_in + tw / 2, e_out + tw / 2] + ([d_in + dw / 2, d_out + dw / 2] if trained
                                               else [])
        for x in xs:
            ax.plot([x, x], [t_top if x in (e_in + tw / 2, e_out + tw / 2)
                             else row_y[0] + rh / 2 - 0.03, y_tie],
                    color=sec, lw=1.1, ls=dash, zorder=2)
        ax.plot([min(xs), max(xs)], [y_tie, y_tie], color=sec, lw=1.1, ls=dash, zorder=2)
        tie = ("tied: the same E rows and the same delta at input and output" if trained
               else "tied: the same E rows at input and output")
        t = ax.text(mc, y_tie, tie, ha="center", va="center", fontsize=body, color=ink,
                    fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.25", facecolor=theme.surface,
                              edgecolor="none"))
        if not trained:
            fig.canvas.draw()
            bb = t.get_window_extent().transformed(ax.transData.inverted())
            badge(bb.x0 - 0.18, y_tie, 2)

        y = t_bot - 0.42  # under E's own label
        if trained:  # the gradient: loss -> output deltas; loss -> layers -> LoRA -> input deltas
            y_g = t_bot - 0.68
            lb0, lb1 = bar_x, bar_x + bar_full
            box(ax, lb0, y_g - 0.2, lb1 - lb0, 0.4, ink, fill=theme.surface, lw=1.0, z=3)
            say((lb0 + lb1) / 2, y_g, "loss", ha="center", zorder=5)
            fig.canvas.draw()
            lora_end = lora_t.get_window_extent().transformed(ax.transData.inverted()).x1
            g_out, g_into, g_from = d_out + dw / 2, lay1 - 0.12, lay0 + 0.45
            gx_in = d_in + dw / 2
            ax.plot([lb0, g_into], [y_g, y_g], color=accent, lw=1.4, zorder=2)
            arrow(ax, g_out, y_g, g_out, row_y[k - 1] - rh / 2 + 0.02, accent, lw=1.4)
            ax.plot([g_into, g_into], [y_g, y_lora], color=accent, lw=1.4, zorder=6)
            arrow(ax, g_into, y_lora, lora_end + 0.06, y_lora, accent, lw=1.4)
            ax.plot([g_from, g_from, gx_in], [m_bot, y_g, y_g], color=accent, lw=1.4, zorder=2)
            arrow(ax, gx_in, y_g, gx_in, row_y[k - 1] - rh / 2 + 0.02, accent, lw=1.4)
            say((gx_in + g_from) / 2, y_g - 0.2, "back through the layers", size=small,
                ha="center", color=sec)
            badge(g_into + 0.3, y_g - 0.24, 5)
            say(g_into + 0.48, y_g - 0.24, "gradient: only LoRA and the deltas train")
            y = y_g - 0.32
        y_n = y - 0.32
        say(0.2, y_n, r"row read in: $e_t + \Delta_t$" if trained else "row read in: $e_t$",
            size=10.4)
        say(e_out, y_n, f"score $s_t = {HT}e_t + {HT}\\Delta_t$" if trained
            else f"score $s_t = {HT}e_t$", size=10.4, bold=True)
        if trained:
            say(0.2, y_n - 0.27, f"delta: {k} rows x {tr.width:,} = {tr.params:,} numbers, "
                f"{fr.dtype}", color=sec)
        return y_n - (0.27 if trained else 0)

    b1 = panel(top - 0.9, False)
    ax.plot([0.2, W - 0.2], [b1 - 0.3, b1 - 0.3], color=theme.grid, lw=1.0)
    b2 = panel(b1 - 0.7, True)

    # footer: the count and the merge
    f_top = b2 - 0.3
    fh = 0.62
    box(ax, 0.2, f_top - fh, W - 0.4, fh, muted, fill=tint(theme), lw=0.8, z=2)
    fi = ink_for(tint(theme))
    say(0.38, f_top - 0.19, f"Trained: LoRA {fr.lora_params:,} + deltas {tr.params:,} = "
        f"{fr.all_params:,} parameters.", bold=True, color=fi, zorder=5)
    say(0.38, f_top - 0.43, "After training, each delta is merged into its row, "
        f"so the saved model is an ordinary model with {number_word(k)} changed rows.",
        color=fi, zorder=5)
    bottom = f_top - fh - 0.12
    ax.set_ylim(bottom, top + 0.3)
    fig.set_size_inches(W, top + 0.3 - bottom)
    return save_both(fig, "four-rows", theme, out)


# --------------------------------------------------------------------------
# Decline wording (section 5): ToolACE's no-call rows vs the trained models' replies
# --------------------------------------------------------------------------

WORDING_TITLE = "ToolACE's no-call rows, by wording"
WORDING_HEADERS = ["wording", "ToolACE", "SFT", "control", "untr"]
WORDING_CLASSES = ('1 "question lacks" opener', "2 lacks the required",
                   "3 asks outright", "4 no function fits", "5 other")
MISSING_CLASSES = WORDING_CLASSES[:2]  # the two that say a value is missing


@dataclass(frozen=True)
class WordingBar:
    key: str          # the table's column: ToolACE, SFT, control
    counts: tuple[int, ...]  # by WORDING_CLASSES

    @property
    def total(self) -> int:
        return sum(self.counts)

    @property
    def missing(self) -> int:
        return sum(self.counts[:len(MISSING_CLASSES)])

    @property
    def share(self) -> str:
        from fractions import Fraction

        from .effects import percent

        return percent(Fraction(self.missing, self.total))


@dataclass(frozen=True)
class DeclineWording:
    bars: tuple[WordingBar, ...]  # ToolACE, SFT, control
    untrained: int                # the untrained model's no-call replies (left out)
    seeds: int
    items: int                    # BFCL call items


def parse_decline_wording(text: str) -> DeclineWording:
    """r5-wording's table in sft-followup: the five classes and the total row per column,
    each column's classes summing to its total."""
    body = section(text, WORDING_TITLE)
    rows = table(body, WORDING_HEADERS, WORDING_TITLE)
    if [r[0] for r in rows] != [*WORDING_CLASSES, "total"]:
        raise CaptureError(f"{WORDING_TITLE}: rows {[r[0] for r in rows]}")
    cols = {h: [to_int(r[j], f"{r[0]}, {h}") for r in rows]
            for j, h in enumerate(WORDING_HEADERS) if j}
    for h, v in cols.items():
        if sum(v[:-1]) != v[-1]:
            raise CaptureError(f"{WORDING_TITLE}, {h}: the classes sum to {sum(v[:-1])}, "
                               f"the total row says {v[-1]}")
    seeds = len(seed_list(kv(section(text, "Setup"), "seeds", "sft-followup, Setup"),
                          "seeds"))
    note = " ".join(line.strip() for line in body)
    items = int(match(r".*on BFCL's (\d+) call items, seeds pooled.*", note,
                      f"{WORDING_TITLE}, the note").group(1))
    return DeclineWording(tuple(WordingBar(h, tuple(cols[h][:-1]))
                                for h in ("ToolACE", "SFT", "control")),
                          cols["untr"][-1], seeds, items)


def check_wording_claims(dw: DeclineWording) -> None:
    """What the caption says: the trained models' no-call replies are almost all the two
    missing-value wordings (over 90%), against well under half of ToolACE's rows."""
    toolace, *trained = dw.bars
    if not 2 * toolace.missing < toolace.total:
        raise CaptureError("ToolACE: the missing-value wordings are not a minority")
    for b in trained:
        if not 10 * b.missing > 9 * b.total:
            raise CaptureError(f"{b.key}: the missing-value wordings are not 90% of replies")


def wording_bar_label(dw: DeclineWording, b: WordingBar) -> tuple[str, str]:
    if b.key == "ToolACE":
        return "ToolACE no-call rows", f"({b.total:,})"
    who = "SFT" if b.key == "SFT" else "control"
    return f"{who}, no-call replies on BFCL", f"({b.total:,}, {dw.seeds} seeds)"


def decline_wording_caption(dw: DeclineWording) -> str:
    check_wording_claims(dw)
    return ("Both trained models answer BFCL's call items, when they don't call, almost only "
            "by saying a value is missing, one of ToolACE's "
            f"{number_word(len(WORDING_CLASSES))} ways of declining. Classes are a keyword "
            "rule on the wording, not a judgement of meaning.")


def decline_wording_alt(dw: DeclineWording) -> str:
    check_wording_claims(dw)
    t, s, c = dw.bars
    return ("Three stacked bars of ways of not calling. "
            f"ToolACE's {t.total:,} no-call rows: {t.counts[0]} \"question lacks\" opener, "
            f"{t.counts[1]} lacks the required, {t.counts[2]} asks outright, "
            f"{t.counts[3]} no function fits, {t.counts[4]} other. SFT's {s.total:,} no-call replies on BFCL: "
            f"{', '.join(map(str, s.counts))}. The control's {c.total:,}: "
            f"{', '.join(map(str, c.counts))}. The two missing-value wordings are "
            f"{t.share} of ToolACE's rows and {s.share} and {c.share} of the two trained "
            "models' replies.")


# Missing-value wordings: two shades of orange, a hue no other figure of the post uses
# (blue is SFT, green the control, grey untrained and floors, purple group-shares' mixed);
# the darker one is "lacks the required", the SFT replies' own phrase. The others: warm
# greys, darkest "asks outright". The same fills in both themes, so two screenshots agree
# on which segment is which; label ink from each fill (ink_for).
WORDING_ORANGES = ("#f2aa80", "#c4541c")  # "question lacks" opener, lacks the required
WORDING_GREYS = ("#6f6a61", "#9f9a90", "#cfcbc1")  # asks outright, no fit, other
WORDING_FILLS = {name: (*WORDING_ORANGES, *WORDING_GREYS) for name in ("light", "dark")}
WORDING_LEGEND = ('"question lacks" opener', "lacks the required", "asks outright",
                  "says no function fits", "other")
WORDING_COUNT_MIN = 0.42  # inches: a narrower segment carries no count


def figure_decline_wording(theme: Theme, dw: DeclineWording, out: Path | None = None) -> Path:
    """Three 100% stacked horizontal bars, one scale: per bar the five wording classes,
    the two missing-value ones first and bracketed, the missing-value share at the right."""
    check_wording_claims(dw)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    fills = WORDING_FILLS[theme.name]
    W = 12.8
    fig, ax = canvas(W, 5.0)
    x0, x1 = 3.85, 10.75
    top = 4.6
    ax.text(0.2, top + 0.35, "How each declines to call: by the wording of the reply",
            ha="left", va="center", fontsize=13.5, fontweight="bold", color=ink)
    ax.text(0.2, top, "Each bar is 100% of its no-call rows or replies, each sorted into one "
            "keyword class",
            ha="left", va="center", fontsize=10, color=sec)
    # the legend: the two missing-value classes under one bracket, then the rest
    ly = top - 0.82
    lx = 0.2
    spans = []
    for k, (label, c) in enumerate(zip(WORDING_LEGEND, fills, strict=True)):
        ax.add_patch(Rectangle((lx, ly - 0.09), 0.3, 0.18, facecolor=c, edgecolor=muted,
                               lw=0.6))
        t = ax.text(lx + 0.4, ly, label, ha="left", va="center", fontsize=10.3, color=sec)
        end = lx + 0.4 + text_width(fig, t)
        spans.append((lx, end))
        lx = end + (0.45 if k != 1 else 0.7)
    a, b = spans[0][0], spans[1][1]
    yb = ly + 0.2
    ax.plot([a, a, b, b], [yb, yb + 0.07, yb + 0.07, yb], color=sec, lw=1.0)
    ax.text((a + b) / 2, yb + 0.22, "says a value is missing", ha="center", va="center",
            fontsize=10, color=ink, fontweight="bold")
    bar_h, pitch = 0.46, 0.78
    ys = [ly - 0.8 - k * pitch for k in range(len(dw.bars))]
    for g in range(0, 101, 25):
        ax.plot([x0 + (x1 - x0) * g / 100] * 2, [ys[-1] - bar_h / 2 - 0.15,
                                                 ys[0] + bar_h / 2 + 0.1],
                color=theme.grid, lw=0.7, zorder=0)
    ax.text(x1 + 0.25, ys[0] + bar_h / 2 + 0.22, "says a value", ha="left", va="center",
            fontsize=9.6, color=sec)
    ax.text(x1 + 0.25, ys[0] + bar_h / 2 + 0.04, "is missing", ha="left", va="center",
            fontsize=9.6, color=sec)
    for bar, y in zip(dw.bars, ys, strict=True):
        name, n = wording_bar_label(dw, bar)
        ax.text(x0 - 0.15, y + 0.1, name, ha="right", va="center", fontsize=10.8, color=ink)
        ax.text(x0 - 0.15, y - 0.13, n, ha="right", va="center", fontsize=9.6, color=sec)
        x = x0
        for v, c in zip(bar.counts, fills, strict=True):
            w = (x1 - x0) * v / bar.total
            ax.add_patch(Rectangle((x, y - bar_h / 2), w, bar_h, facecolor=c,
                                   edgecolor=theme.surface, lw=1.0, zorder=3))
            if w >= WORDING_COUNT_MIN:
                ax.text(x + w / 2, y, f"{v:,}", ha="center", va="center", fontsize=9.6,
                        color=ink_for(c), zorder=5)
            x += w
        ax.add_patch(Rectangle((x0, y - bar_h / 2), x1 - x0, bar_h, facecolor="none",
                               edgecolor=muted, lw=0.72, zorder=4))
        ax.text(x1 + 0.25, y, bar.share, ha="left", va="center", fontsize=11,
                fontweight="bold", color=ink)
    y_axis = ys[-1] - bar_h / 2 - 0.15
    ax.plot([x0, x1], [y_axis, y_axis], color=theme.axis, lw=0.8)
    for g in range(0, 101, 25):
        X = x0 + (x1 - x0) * g / 100
        ax.plot([X, X], [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
        ax.text(X, y_axis - 0.2, f"{g}%", ha="center", va="center", fontsize=9.5,
                color=muted)
    ax.text((x0 + x1) / 2, y_axis - 0.45, "share of the bar's no-call rows or replies",
            ha="center", va="center", fontsize=10, color=sec)
    s = "" if dw.untrained == 1 else "s"
    ax.text(0.2, y_axis - 0.82, f"BFCL: its {dw.items} call items, {dw.seeds} seeds pooled per "
            f"model. The untrained model's {dw.untrained} no-call repl{'y' if not s else 'ies'} "
            "left out. Counts printed where they fit.", ha="left", va="center", fontsize=9.4,
            color=muted)
    bottom = y_axis - 1.05
    ax.set_ylim(bottom, top + 0.6)
    fig.set_size_inches(W, top + 0.6 - bottom)
    return save_both(fig, "decline-wording", theme, out)


# --------------------------------------------------------------------------
# Loss dumbbell (section 4, the base model): first- and last-step loss, every run
# --------------------------------------------------------------------------

R4D_TITLE = "Training runs (r4d)"
R4D_HEADERS = ["arm", "seed", "steps", "loss, first", "loss, last", "minutes"]
R4D_ARMS = ("real", "control")
R4D_REPEAT = "real again"  # seed 1's real run trained twice; left out of the chart
LOSS_MAX = 2.0             # the x axis: 0 to this


@dataclass(frozen=True)
class LossRun:
    arm: str     # "real" or "control"
    seed: int
    first: str   # as printed (four decimals), so the alt text quotes the receipt
    last: str

    @property
    def first_f(self) -> float:
        return float(self.first)

    @property
    def last_f(self) -> float:
        return float(self.last)


@dataclass(frozen=True)
class LossModel:
    model: str                    # the report's model, without the org prefix
    base: bool                    # the base model (not an -Instruct one)
    steps: int                    # optimizer steps, the same for every run
    seeds: tuple[int, ...]
    runs: tuple[LossRun, ...]     # real seeds in order, then control seeds in order

    def arm(self, arm: str) -> list[LossRun]:
        return [r for r in self.runs if r.arm == arm]

    @property
    def label(self) -> str:
        return f"{self.model} (base)" if self.base else self.model


def parse_loss_runs(text: str) -> LossModel:
    """r4d's table: one row per arm and seed (the seeds of the Setup's ``seeds with a whole
    pair``), every run the same step count, every loss printed to four decimals. The
    ``real again`` row must repeat real seed 1's losses (it is left out on that ground)."""
    body = section(text, R4D_TITLE)
    rows = table(body, R4D_HEADERS, R4D_TITLE)
    seeds = seed_list(kv(section(text, "Setup"), "seeds with a whole pair", "Setup"),
                      "Setup, seeds with a whole pair")
    runs, repeats, steps = {}, [], []
    for r in rows:
        arm, seed = r[0], to_int(r[1], f"{R4D_TITLE}, seed")
        steps.append(to_int(r[2], f"{R4D_TITLE}, {arm} {seed}, steps"))
        first, last = (match(r"\d+\.\d{4}", c, f"{R4D_TITLE}, {arm} {seed}, {h}").group(0)
                       for c, h in ((r[3], "loss, first"), (r[4], "loss, last")))
        if arm == R4D_REPEAT:
            repeats.append((seed, first, last))
        elif arm in R4D_ARMS:
            if (arm, seed) in runs:
                raise CaptureError(f"{R4D_TITLE}: {arm} seed {seed} twice")
            runs[arm, seed] = LossRun(arm, seed, first, last)
        else:
            raise CaptureError(f"{R4D_TITLE}: unknown arm {arm!r}")
    for arm in R4D_ARMS:
        got = sorted(s for a, s in runs if a == arm)
        if got != sorted(seeds):
            raise CaptureError(f"{R4D_TITLE}: {arm} seeds {got}, Setup says {seeds}")
    for seed, first, last in repeats:
        r = runs["real", seed]
        if (first, last) != (r.first, r.last):
            raise CaptureError(f"{R4D_TITLE}: real again {seed} differs from real {seed}")
    model = report_model(text)
    return LossModel(model, not model.endswith("-Instruct"),
                     same(steps, f"{R4D_TITLE}, steps"), tuple(seeds),
                     tuple(runs[a, s] for a in R4D_ARMS for s in seeds))


def check_loss_claims(inst: LossModel, base: LossModel) -> None:
    """What the caption says. The base model starts far higher (its lowest first-step loss
    over twice the instruct model's highest, real arm); it ends almost level (the gap
    between the two real arms' mean last losses under a tenth of the gap between their
    mean first losses); the control can't fit its rows (on each model, every control run
    ends over four times as high as every real run)."""
    if inst.base or not base.base:
        raise CaptureError("loss-dumbbell: expected the instruct report, then the base one")
    if inst.steps != base.steps:
        raise CaptureError(f"loss-dumbbell: {inst.steps} steps against {base.steps}")
    ir, br = inst.arm("real"), base.arm("real")
    if not min(r.first_f for r in br) > 2 * max(r.first_f for r in ir):
        raise CaptureError("loss-dumbbell: the base model does not start far higher")

    def mean(xs):
        return sum(xs) / len(xs)

    gap_first = mean([r.first_f for r in br]) - mean([r.first_f for r in ir])
    gap_last = abs(mean([r.last_f for r in br]) - mean([r.last_f for r in ir]))
    if not gap_last < gap_first / 10:
        raise CaptureError("loss-dumbbell: the base model does not end almost level")
    for m in (inst, base):
        if not min(r.last_f for r in m.arm("control")) > 4 * max(r.last_f for r in m.arm("real")):
            raise CaptureError(f"loss-dumbbell: {m.label}'s control ends near its real arm")


def loss_range(runs: list[LossRun], which: str, places: int) -> str:
    """``lo-hi`` of the runs' printed first or last losses, rounded half up to ``places``."""
    from decimal import ROUND_HALF_UP, Decimal

    q = Decimal(1).scaleb(-places)
    vals = sorted(Decimal(getattr(r, which)) for r in runs)
    lo, hi = (v.quantize(q, rounding=ROUND_HALF_UP) for v in (vals[0], vals[-1]))
    return f"{lo}-{hi}"


def loss_annotation(base: LossModel) -> str:
    """The one note on the chart, on the base model's real arm."""
    real = base.arm("real")
    return f"starts {loss_range(real, 'first', 2)}, ends {loss_range(real, 'last', 3)}"


def seed_span(seeds: tuple[int, ...]) -> str:
    if list(seeds) == list(range(seeds[0], seeds[0] + len(seeds))) and len(seeds) > 1:
        return f"{seeds[0]}-{seeds[-1]}"
    return ", ".join(map(str, seeds))


def loss_dumbbell_caption(inst: LossModel, base: LossModel) -> str:
    check_loss_claims(inst, base)
    return (f"Training loss at the first and last of {inst.steps:,} steps, every run. The base "
            "model starts far higher than the instruct model and ends almost level with it; "
            "the random-call control can't fit its rows on either model.")


def loss_dumbbell_alt(inst: LossModel, base: LossModel) -> str:
    check_loss_claims(inst, base)
    n = len(inst.runs) + len(base.runs)

    def pairs(m: LossModel, arm: str) -> str:
        return ", ".join(f"{r.first} to {r.last}" for r in m.arm(arm))

    return (f"A dumbbell chart of training loss, first step to last, for {n} runs. "
            f"Instruct real arm, seeds {seed_span(inst.seeds)}: {pairs(inst, 'real')}. "
            f"Instruct control: {pairs(inst, 'control')}. "
            f"Base real arm: {pairs(base, 'real')}. Base control: {pairs(base, 'control')}.")


LOSS_ARM_LABELS = {"real": "real arm", "control": "control"}


def figure_loss_dumbbell(theme: Theme, inst: LossModel, base: LossModel,
                         out: Path | None = None) -> Path:
    """One row per run, grouped by model then arm: a hollow circle at the first step's loss,
    an arrow to a filled circle at the last step's. Real arm blue, control green."""
    check_loss_claims(inst, base)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    colour = {"real": theme.series[0], "control": theme.series[2]}
    W = 12.8
    fig, ax = canvas(W, 7.0)
    x0, x1 = 3.75, 12.3
    scale = (x1 - x0) / LOSS_MAX

    def X(loss: float) -> float:
        return x0 + scale * loss

    top = 6.6
    ax.text(0.2, top + 0.35, "Training loss, first step to last, every run",
            ha="left", va="center", fontsize=13.5, fontweight="bold", color=ink)
    ax.text(0.2, top, f"{inst.label} and {base.label}, seeds {seed_span(inst.seeds)}, "
            f"{inst.steps:,} steps per run", ha="left", va="center", fontsize=10, color=sec)
    # the legend: the two markers, then the two arms
    ly, lx = top - 0.5, 0.2
    for filled, label in ((False, "first step"), (True, f"last step ({inst.steps:,})")):
        ax.plot([lx + 0.08], [ly], marker="o", markersize=8.5, linestyle="none",
                markerfacecolor=sec if filled else theme.surface, markeredgecolor=sec,
                markeredgewidth=1.6)
        t = ax.text(lx + 0.25, ly, label, ha="left", va="center", fontsize=10.3, color=sec)
        lx += 0.25 + text_width(fig, t) + 0.5
    for arm, label in (("real", "real arm: ToolACE's calls"), ("control", "control: random calls")):
        ax.plot([lx, lx + 0.4], [ly, ly], color=colour[arm], lw=2.4, solid_capstyle="butt")
        t = ax.text(lx + 0.52, ly, label, ha="left", va="center", fontsize=10.3, color=sec)
        lx += 0.52 + text_width(fig, t) + 0.5
    pitch, arm_gap, model_gap = 0.3, 0.22, 0.42
    y = ly - 0.62
    rows = []  # (model, arm, run, y)
    for k, m in enumerate((inst, base)):
        if k:
            y -= model_gap
        for j, arm in enumerate(R4D_ARMS):
            if j:
                y -= arm_gap
            for r in m.arm(arm):
                rows.append((m, arm, r, y))
                y -= pitch
    y_top = rows[0][3] + pitch / 2 + 0.1
    y_axis = rows[-1][3] - pitch / 2 - 0.1
    for g in range(0, 5):
        loss = LOSS_MAX * g / 4
        ax.plot([X(loss)] * 2, [y_axis, y_top], color=theme.grid, lw=0.7, zorder=0)
    # group labels: the model, then its two arms, then each run's seed
    for m in (inst, base):
        ys = [yy for mm, _, _, yy in rows if mm is m]
        ax.text(0.2, (ys[0] + ys[-1]) / 2, m.label, ha="left", va="center", fontsize=11,
                fontweight="bold", color=ink)
        for arm in R4D_ARMS:
            ya = [yy for mm, a, _, yy in rows if mm is m and a == arm]
            ax.text(2.35, (ya[0] + ya[-1]) / 2, LOSS_ARM_LABELS[arm], ha="left",
                    va="center", fontsize=10.5, fontweight="bold", color=colour[arm])
            ax.plot([2.25, 2.25], [ya[-1] - pitch * 0.35, ya[0] + pitch * 0.35],
                    color=colour[arm], lw=1.6)
    for _m, arm, r, yy in rows:
        c = colour[arm]
        ax.text(x0 - 0.15, yy, f"seed {r.seed}", ha="right", va="center", fontsize=9.6,
                color=sec)
        ax.annotate("", xy=(X(r.last_f), yy), xytext=(X(r.first_f), yy),
                    arrowprops=dict(arrowstyle="-|>", color=c, linewidth=1.6,
                                    shrinkA=5.5, shrinkB=5.5, mutation_scale=11), zorder=3)
        ax.plot([X(r.first_f)], [yy], marker="o", markersize=8.5, linestyle="none",
                markerfacecolor=theme.surface, markeredgecolor=c, markeredgewidth=1.8,
                zorder=4)
        ax.plot([X(r.last_f)], [yy], marker="o", markersize=8.5, linestyle="none",
                markerfacecolor=c, markeredgecolor=c, markeredgewidth=1.8, zorder=4)
    # the one annotation: the base model's real arm, right of its first-step circles
    yb = [yy for m, a, _, yy in rows if m is base and a == "real"]
    right = max(r.first_f for r in base.arm("real"))
    ax.text(X(right) + 0.3, (yb[0] + yb[-1]) / 2, loss_annotation(base), ha="left",
            va="center", fontsize=10.3, color=ink, zorder=5,  # the box hides the grid
            bbox=dict(boxstyle="square,pad=0.25", facecolor=theme.surface, edgecolor="none"))
    ax.plot([x0, x1], [y_axis, y_axis], color=theme.axis, lw=0.8)
    for g in range(0, 5):
        loss = LOSS_MAX * g / 4
        ax.plot([X(loss)] * 2, [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
        ax.text(X(loss), y_axis - 0.2, f"{loss:.1f}", ha="center", va="center",
                fontsize=9.5, color=muted)
    ax.text((x0 + x1) / 2, y_axis - 0.45, "training loss (mean over scored tokens)",
            ha="center", va="center", fontsize=10, color=sec)
    bottom = y_axis - 0.65
    ax.set_ylim(bottom, top + 0.6)
    fig.set_size_inches(W, top + 0.6 - bottom)
    return save_both(fig, "loss-dumbbell", theme, out)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

NAMES = ("tool-call-round-trip", "two-checks", "untrained-outcomes", "toolace-funnel",
         "what-sft-trains", "sft-effects", "group-movements", "base-vs-instruct",
         "onetool-rerun", "untrained-accuracy", "group-shares", "tied-rows",
         "delta-training", "four-rows", "decline-wording", "loss-dumbbell")


def default_score_capture(model: str = MODEL) -> Path:
    """The greedy score capture over the whole test split; while it doesn't exist,
    the 30-per-kind trial in old-labels/ (its r1 block is the same task)."""
    full = OUTPUTS / f"score-{model}-test-greedy-limitall.txt"
    return full if full.exists() else OUTPUTS / "old-labels" / f"score-{model}-test-greedy-limit30.txt"


def default_bfcl_capture(model: str = MODEL) -> Path | None:
    """The one greedy BFCL capture of the eval split under outputs/ (any limit); None if
    there is none. The eval split is every item minus the dev slice, the one the post
    publishes; an all-split or dev capture is used only when passed with --bfcl."""
    found = sorted(OUTPUTS.glob(f"bfcl-{model}-eval-greedy-limit*.txt"))
    if len(found) > 1:
        raise SystemExit(f"several greedy eval BFCL captures: {[p.name for p in found]}; "
                         "choose one with --bfcl")
    return found[0] if found else None


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def need(name: str, paths: list[Path]) -> list[Path]:
    """``paths`` if every one exists; otherwise stop with a non-zero exit, so a figure whose
    capture is missing is never left as last run's PNG under a current name."""
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{name}: capture missing: {', '.join(missing)}; nothing written")
    return paths


def make_figures(only: str | None = None, *, score: Path | None = None,
                 bfcl: Path | None = None, out: Path | None = None) -> list[Path]:
    """Render the figures (both themes); return the files written."""
    if only is not None and only not in NAMES:
        raise SystemExit(f"unknown figure {only!r}; choose from {list(NAMES)}")
    want = [only] if only else list(NAMES)
    written: list[Path] = []

    def render(fn, *args, **kw):
        for theme in THEMES:
            with styled(theme):
                written.append(fn(theme, *args, out=out, **kw))

    if "tool-call-round-trip" in want:
        path = score or default_score_capture()
        _say(f"tool-call-round-trip: r1 from {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
        rt = parse_round_trip(path.read_text(), (OUTPUTS / "r1-prompt.txt").read_text())
        check_prompt_view((OUTPUTS / "r1-prompt-view.txt").read_text(), rt)
        render(figure_round_trip, rt)
    if "two-checks" in want:
        render(figure_two_checks, parse_check_demo((OUTPUTS / "check-demo.txt").read_text()))
    if "untrained-outcomes" in want:
        s_path = score or OUTPUTS / f"score-{MODEL}-test-greedy-limitall.txt"
        b_path = bfcl or default_bfcl_capture()
        missing = [p.name for p in (s_path, b_path) if p is not None and not p.exists()]
        if b_path is None:
            missing.append(f"bfcl-{MODEL}-eval-greedy-limit<N>.txt")
        if missing:
            _say(f"untrained-outcomes: skipped, capture missing: {', '.join(missing)}")
        else:
            s_text, b_text = s_path.read_text(), b_path.read_text()
            unfinished = [p.name for p, t in ((s_path, s_text), (b_path, b_text))
                          if not has_section(t, LAST_SECTION)]
            if unfinished:
                _say(f"untrained-outcomes: skipped, still being written: {', '.join(unfinished)}")
            else:
                _say(f"untrained-outcomes: from {s_path.name} and {b_path.name}")
                render(figure_untrained_outcomes, parse_bfcl_outcomes(b_text),
                       parse_score_outcomes(s_text))
    if "toolace-funnel" in want:
        render(figure_toolace_funnel, parse_funnel((OUTPUTS / "toolace-stats.txt").read_text(),
                                                   (OUTPUTS / "sft-data.txt").read_text()))
    if "what-sft-trains" in want:
        render(figure_what_sft_trains, parse_sft_example((OUTPUTS / "sft-data.txt").read_text()))
    if "sft-effects" in want or "group-movements" in want:
        report = OUTPUTS / "sft.txt"
        r_text = report.read_text()
        if not has_section(r_text, R5D_TITLE):
            _say("sft-effects, group-movements: skipped, outputs/sft.txt has no r5d")
        else:
            if "sft-effects" in want:
                blocks, model = parse_effects(r_text), report_model(r_text)
                seeds = seed_count(r_text)
                render(figure_effects, blocks, model, seeds)
                _say(f"sft-effects alt: {effects_alt(blocks, model, seeds)}")
            if "group-movements" in want:
                base = OUTPUTS / "sft-tagfree-base.txt"
                panels = [(panel_title(r_text), parse_movements(r_text))]
                if base.exists():
                    b_text = base.read_text()
                    panels.append((panel_title(b_text), parse_movements(b_text)))
                else:
                    _say("group-movements: outputs/sft-tagfree-base.txt missing, one panel")
                extras = {}
                if base.exists():
                    extras[1] = pooled_move(b_text, "SFT", "all wrong", "all right")
                    _say("group-movements caption: "
                         + movements_caption(panels[0][1], panels[1][1], extras[1]))
                    _say("group-movements alt, appended: "
                         + movements_alt_extra(extras[1], panels[1][1].seeds))
                render(figure_movements, panels, extras=extras)
    if "base-vs-instruct" in want:
        base, inst = OUTPUTS / "sft-tagfree-base.txt", OUTPUTS / "sft.txt"
        if not (base.exists() and inst.exists()):
            _say("base-vs-instruct: skipped, outputs/sft-tagfree-base.txt or sft.txt missing")
        else:
            b_text, i_text = base.read_text(), inst.read_text()
            render(figure_base_vs_instruct, [(panel_title(b_text), model_shifts(b_text)),
                                             (panel_title(i_text), model_shifts(i_text))],
                   [seed_count(b_text), seed_count(i_text)])
    if "onetool-rerun" in want:
        paths = [OUTPUTS / x for x in ("sft-onetool.txt", "sft-data-onetool.txt", "sft.txt")]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            _say(f"onetool-rerun: skipped, capture missing: {', '.join(missing)}")
        else:
            render(figure_rerun, parse_rerun(*(p.read_text() for p in paths)))
    if "untrained-accuracy" in want:
        paths = need("untrained-accuracy",
                     [score or OUTPUTS / f"score-{MODEL}-test-greedy-limitall.txt",
                      bfcl or default_bfcl_capture()
                      or OUTPUTS / f"bfcl-{MODEL}-eval-greedy-limitall.txt",
                      OUTPUTS / "sft-followup.txt", OUTPUTS / "sft.txt"])
        ua = parse_untrained_accuracy(*(p.read_text() for p in paths))
        render(figure_untrained_accuracy, ua)
        _say(f"untrained-accuracy alt: {untrained_accuracy_alt(ua)}")
    if "group-shares" in want:
        paths = need("group-shares", [OUTPUTS / "sft.txt", OUTPUTS / "sft-tagfree-base.txt"])
        inst, base = (parse_groups(p.read_text()) for p in paths)
        render(figure_group_shares, [inst, base])
        _say(f"group-shares caption: {group_shares_caption(inst, base)}")
        _say(f"group-shares alt: {group_shares_alt(inst, base)}")
    if "tied-rows" in want:
        paths = need("tied-rows", [OUTPUTS / x for x in TIED_ROWS_CAPTURES])
        tr = parse_tied_rows(*(p.read_text() for p in paths))
        render(figure_tied_rows, tr)
        _say(f"tied-rows caption: {tied_rows_caption(tr)}")
        _say(f"tied-rows alt: {tied_rows_alt(tr)}")
    if "delta-training" in want:
        paths = need("delta-training", [OUTPUTS / x for x in TIED_ROWS_CAPTURES])
        texts = [p.read_text() for p in paths]
        tr, dtype = parse_tied_rows(*texts), delta_dtype(texts[2])
        render(figure_delta_training, tr, dtype)
        _say(f"delta-training caption: {delta_training_caption(tr, dtype)}")
        _say(f"delta-training alt: {delta_training_alt(tr, dtype)}")
    if "four-rows" in want:
        paths = need("four-rows", [OUTPUTS / x for x in TIED_ROWS_CAPTURES])
        fr = parse_four_rows(*(p.read_text() for p in paths))
        render(figure_four_rows, fr)
        _say(f"four-rows caption: {four_rows_caption(fr)}")
        _say(f"four-rows alt: {four_rows_alt(fr)}")
    if "decline-wording" in want:
        path, = need("decline-wording", [OUTPUTS / "sft-followup.txt"])
        dw = parse_decline_wording(path.read_text())
        render(figure_decline_wording, dw)
        _say(f"decline-wording caption: {decline_wording_caption(dw)}")
        _say(f"decline-wording alt: {decline_wording_alt(dw)}")
    if "loss-dumbbell" in want:
        paths = need("loss-dumbbell", [OUTPUTS / "sft.txt", OUTPUTS / "sft-base.txt"])
        inst, base = (parse_loss_runs(p.read_text()) for p in paths)
        render(figure_loss_dumbbell, inst, base)
        _say(f"loss-dumbbell caption: {loss_dumbbell_caption(inst, base)}")
        _say(f"loss-dumbbell alt: {loss_dumbbell_alt(inst, base)}")
    for p in written:
        _say(f"wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    return written
