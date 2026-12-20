"""``tinytools episode-view``: one post 11 episode laid out turn by turn (plan §4, §5's F1
and F2, §6). No model; the tokenizer only.

Three sources:

- ``--file F`` (an ``episodes.jsonl`` of ep-grpo, ep-sample or a Milestone 1 run, whose
  rows keep their segments): every segment in order, its role, its tokens, whether the
  update trains on it, and its text. The masked share is the episode's own. F1's figure
  and §1's receipt read this view of a real F1 episode.
- ``--arm A --seed N`` (a scoring's ``R.jsonl``): the turns as the checker saw them (the
  text, each call's result, the user's replies), the verdict and how the act call got its
  id.
- ``--oracle --start R|L|X`` (F2's three shapes): the oracle's episode of a task from that
  start through the rollout with a scripted sampler, segments as in ``--file``; prefilled
  turns are marked "given, not trained".

``--task ID`` picks the episode (default: the first row of ``--kind``, default F1
rename); ``--sample`` the sample. ``--full`` prints every segment's text uncut (the
default cuts it at :data:`TEXT_CHARS`), wrapped only at spaces (:func:`full_lines`) so
joining a segment's lines with one space gives its text back exactly; the capture gets a
``-full`` suffix. Pure parts (:func:`segment_lines`, :func:`pick`, :func:`full_lines`) are
tested in ``tests/test_epview.py``.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

from . import eprun as R
from . import gates as G

ROLE_WORDS = {R.PROMPT: "context", R.ASSISTANT: "trained", R.TOOL: "not trained",
              R.USER: "not trained", R.PREFILL: "given, not trained"}
LEGEND = ("prompt: the system turn, the tools and the request; tool: a tool's result; "
          "user: the simulated user's reply; prefill: the oracle's turns a start from L "
          "or X begins with. Only assistant segments are trained.")
TEXT_CHARS = 600  # a segment's text is cut here (the prompt is long), unless --full
TEXT_INDENT = 3  # a segment's text lines sit under its label


def pick(rows: list[dict], task: str | None = None, kind: str | None = None,
         sample: int | None = None) -> dict | None:
    """The first row with ``task`` (or of ``kind``) and ``sample``. Pure."""
    for r in rows:
        if task is not None and r["id"] != task:
            continue
        if task is None and kind is not None and r["kind"] != kind:
            continue
        if sample is not None and r.get("sample") != sample:
            continue
        return r
    return None


def segment_lines(segments: list[list], decode, full: bool = False
                  ) -> list[tuple[str, int, str, str]]:
    """(role, tokens, what the update does with it, text) per segment; ``decode(ids)``
    gives the text, its whitespace runs made one space; cut at :data:`TEXT_CHARS` unless
    ``full``. Pure given ``decode``."""
    out = []
    for role, ids in segments:
        text = " ".join(decode(ids).split())
        if not full and len(text) > TEXT_CHARS:
            text = text[:TEXT_CHARS] + " ..."
        out.append((role, len(ids), ROLE_WORDS[role], text))
    return out


def full_lines(text: str, width: int) -> list[str]:
    """``text`` (single-spaced) in lines of at most ``width``, broken only at its spaces,
    so ``" ".join(lines) == text``; raises ``ValueError`` on a word wider than ``width``
    (it can't be printed whole). Pure."""
    if text != " ".join(text.split()):
        raise ValueError("full_lines takes single-spaced text")
    lines = textwrap.wrap(text, width=width, break_long_words=False,
                          break_on_hyphens=False) or [""]
    if " ".join(lines) != text or any(len(x) > width for x in lines):
        raise ValueError(f"a word wider than {width} columns: no exact wrap")
    return lines


def print_text(rep, text: str, full: bool) -> None:
    """A segment's text under its label: the report's own wrap, or with ``full``
    :func:`full_lines` (one ``note`` per line, the same indent)."""
    if not full:
        rep.note(" " * TEXT_INDENT + text, wrap=True)
        return
    from .report import WIDTH

    for line in full_lines(text, WIDTH - 2 - TEXT_INDENT):
        rep.note(" " * TEXT_INDENT + line)


def masked_share(segments: list[list]) -> tuple[int, int]:
    """(assistant tokens, all tokens) of one episode. Pure."""
    return (sum(len(ids) for role, ids in segments if role == R.ASSISTANT),
            sum(len(ids) for _, ids in segments))


def report_segments(rep, row: dict, tok, full: bool = False) -> None:
    def decode(ids):
        return tok.decode(ids, skip_special_tokens=False)
    for k, (role, n, what, text) in enumerate(segment_lines(row["segments"], decode, full)):
        rep.kv(f"{k + 1}. {role}", f"{n} tokens, {what}")
        print_text(rep, text, full)
    a, t = masked_share(row["segments"])
    rep.blank()
    rep.note(LEGEND, wrap=True)
    rep.kv("assistant tokens (trained)", f"{a} of {t} ({100 * a / t:.1f}%)")
    rep.kv("masked", f"{t - a} ({100 * (t - a) / t:.1f}%)")


def report_turns(rep, row: dict) -> None:
    for k, t in enumerate(row["turns"]):
        rep.kv(f"turn {k + 1} ({row['rule'][k] if k < len(row['rule']) else '-'})",
               f"{t['tokens']} tokens" + (" (prefilled)" if k < row.get("prefilled_turns", 0)
                                          else ""))
        rep.note("   " + " ".join(t["text"].split())[:TEXT_CHARS], wrap=True)
        for res in row["results"][k] if k < len(row["results"]) else []:
            rep.note("   -> " + json.dumps(res)[:300], wrap=True)
        if k < len(row["replies"]) and row["replies"][k]:
            rep.note("   user: " + row["replies"][k], wrap=True)


def run_view(root: Path, *, file: Path | None = None, arm: str | None = None,
             seed: int | None = None, oracle: bool = False, start: str = G.R,
             task: str | None = None, kind: str | None = "F1 rename",
             sample: int | None = None, quick: bool = False,
             out_capture: Path | None = None, full: bool = False) -> int:
    from . import episodes as E
    from . import idtasks as IT
    from . import workflows as wf
    from .fp32start import MODELS
    from .report import Report
    from .train import load_tokenizer

    tok = load_tokenizer(MODELS[quick])
    if oracle:
        from .epgrpo import prefill_for

        if start not in G.STARTS:
            sys.exit(f"--start is one of {G.STARTS}")
        splits = wf.generate(wf.DEFAULT_SEED)
        cands = [t for t in splits["train"] if t["kind"] in IT.KINDS]
        if start == G.X:
            cands = [t for t in cands if G.x_eligible(t)]
        raw = pick(cands, task, None if task else kind)
        if raw is None:
            sys.exit("no such task for that start")
        t = IT.convert(raw, wf.DEFAULT_SEED)
        smp = IT.scripted_sampler(tok, {t["id"]: t["oracle"]})
        ro = R.rollout(tok, smp, smp.stop, [t], samples=1, seed="oracle", batch_size=1,
                       prefill=prefill_for({t["id"]: start}))
        r = ro.runs[0]
        v = E.check(t, r.episode)
        row = {"id": t["id"], "kind": t["kind"], "start": start, "success": v.success,
               "label": v.label, "segments": [[s.role, s.ids] for s in r.segments]}
        name = f"episode-view-oracle-{start}-{t['id']}"
    elif file is not None:
        from .epsft import read_jsonl

        row = pick(read_jsonl(file), task, None if task else kind, sample)
        if row is None:
            sys.exit(f"no such episode in {file}")
        name = f"episode-view-{file.parent.name}-{row['id']}-{row.get('sample', 0)}"
    elif arm is not None:
        from . import epscore as SC
        from .epsft import read_jsonl

        d = SC.out_dir(root, quick) / SC.score_label(arm, seed, quick)
        row = pick(read_jsonl(d / "R.jsonl"), task, None if task else kind, sample)
        if row is None:
            sys.exit(f"no such episode in {d / 'R.jsonl'}")
        name = f"episode-view-{d.name}-{row['id']}"
    else:
        sys.exit("give --file, --arm (with --seed) or --oracle")
    if full and "segments" not in row:
        sys.exit("--full needs an episode that keeps its segments (--file or --oracle)")
    rep = Report("tinytools episode-view" + (" --quick" if quick else "")
                 + (" --full" if full else ""),
                 out=out_capture or root / "outputs" / f"{name}{'-full' if full else ''}.txt")
    rep.header()
    rep.section(f"Episode {row['id']} ({row['kind']})")
    rep.kv("start", f"{row.get('start', G.R)}: {G.START_NAMES[row.get('start', G.R)]}")
    rep.kv("verdict", f"{row['label']} (success: {'yes' if row['success'] else 'no'})")
    if row.get("act_use"):
        rep.kv("act call's id", row["act_use"])
    rep.blank()
    if "segments" in row:
        report_segments(rep, row, tok, full)
    else:
        report_turns(rep, row)
    rep.close()
    return 0
