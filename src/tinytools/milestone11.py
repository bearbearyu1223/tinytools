"""``tinytools milestone11 --k0``: post 11's kill test on the laptop (plan §3i, critique H8).

The start model plays dev tasks through the multi-turn rollout (:mod:`tinytools.eprun`):
10 dev tasks per training family (F1-F5; F1's and F5's split evenly over their two
kinds, the first by id), G = 8 episodes each at T = 1, and one greedy episode each.
It prints what the plan needs before any Lambda spend: per-family success, the share
of mixed groups, turns per episode, tokens per turn (which sets the per-turn cap),
observation lengths, how often a well-formed ``<tool_call>`` follows a
``<tool_response>``, the ask rate on F5's ask tasks and on their twins, the question
rule's reading of the start's no-call replies (and its confusion table once a
random sample of them has been labelled by hand), the kill rules, and the time per
episode and turn.

**Kill (redesign before spending) if** success is under 5% or over 90% on 3 or more of
the 5 training families, or fewer than half of the sampled episodes ever produce a
second well-formed **turn** (two or more turns whose every ``<tool_call>`` block
decodes; plan §3i). Every K0 task needs two or more calls, so every sampled episode is
in the second rule's denominator, the ones that answered in one turn without a call
included. The rules are evaluated on the sampled episodes. MPS output
is a design check, not a receipt.

``--quick``: Qwen2.5-0.5B-Instruct instead of 1.5B, the same tasks and settings: a run
that proves the pipeline end to end, not the kill test.

Two variants of the start, usable together (the plain run is unchanged without them):
``--hint`` appends :data:`HINT` to every episode's system turn as a paragraph of its own
(:func:`tinytools.eprun.with_hint`); ``--adapter PATH`` merges a saved LoRA adapter into
the model first (:func:`tinytools.fp32start.load_start_model`: on the laptop
:func:`tinytools.sftrun.load_merged`, as every laptop capture ran; on CUDA the fp32 path
ep-grpo trains on, D24 (i); refused unless its ``base_model`` is the run's model). Each writes its own files (:func:`capture_name`: ``-post9sft`` for
post 9's main real-seed1 adapter, ``-adapter-<digest>`` for any other, then ``-hint``).

``--idkeyed`` (T2b): the same ten dev tasks per family, but the tools are
:mod:`tinytools.idtools`' ID-keyed set (the action tools take an id only a search returns;
ids drawn at random per task; :mod:`tinytools.idtasks`). One variable against K0: the
tasks, the request, the system prompt, the injected failures (the same tasks and wording,
on the first call to the same act tool), the error style, the caps and the kill rules are
K0's. It refuses to load a model if a build check fails. It adds a Setup block of build
checks (no request holds its target's id, every world its own ids, the generator checks under ID keys), scripted rows
(the oracle through the rollout, which must score 100%, and a contrast that acts first on
the id K0's world gave the record) and a section on how each episode got the id it acted
on (:func:`idtasks.act_use`). Captures end in ``-idkeyed``.

``--id-errors search`` (K0e, only with ``--idkeyed``): an unknown-id error also says which
tool returns that kind of id (``no contact has id 'Yasmin'; search_contacts returns
contact ids``; :func:`idtools.unknown_id_text`). Nothing else changes; ``plain`` (the
default) is K0d byte for byte. Captures end in ``-idkeyed-searcherr``; Setup prints the
mode and an example.

``--adapter`` also takes **post 10's RL adapters** (metadata ``kind: grpo``): they were
trained on post 10's start, not on the run's model, so the same chain as post 10 trained
is rebuilt (:func:`load_post10`, in this device's dtype: fp32 on MPS; post 10 ran bf16 on
CUDA: start ``A`` is Qwen2.5-1.5B **base** + post 9's base-arm
SFT adapter and embedding rows, verified against its manifest, prompts in the Instruct
tokenizer's chat template; the RL adapter merged on top, checked against its run.json by
tensor digest and recorded start). Setup prints the chain.

``--idkeyed`` runs, the P-AS probe and ``--from-episodes`` also print the "after a
result" tables (:func:`report_moves`, :func:`idtasks.move_counts`): the first generated
turn, the turn after the first look-up's result and after the first answered question,
and repeated look-ups. ``--from-episodes`` reads K0's, a warm-up dose's or the probe's
files (:func:`is_probe_file`).

Files (``outputs/``), named after the model and mode (:func:`capture_name`:
``k0-Qwen2.5-1.5B-Instruct``, ``k0-quick-Qwen2.5-0.5B-Instruct``): ``<name>.txt`` (the
capture), ``<name>-episodes.jsonl`` (every episode's turns, with the stop token that
ended each, results and verdict), ``<name>-replies-to-label.jsonl`` (:data:`LABEL_N`
no-call replies drawn at random, seeded, unstratified, for hand-labelling: each row's
``"label": null`` to fill in, and the sha256 of its text). ``<name>-question-labels.jsonl``
(the labelled copy, rows ``{"key", "sha256", "label": "question" | "final", "drawn"}``),
when present, gives the confusion table: a label counts only for the reply whose text
it was given for (file, key and sha256 all match, so a label can't be reused for other
text; D25: K0's and the probe's files share task ids).

**The question rule** is v4 (D25, :func:`episodes.is_question`); every episodes row
records it (``"question_rule"``). A file written before D25 has none and was played under
rule v0: ``--from-episodes`` replays it under v0, as it ran, says so, and adds a last
section re-reading its asking under v4 (:func:`reread`): asked counts are exact, success
only where no turn would go on.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path

from . import episodes as E
from . import eprun as R
from . import idtasks as IT
from . import workflows as wf

MODELS = {False: "Qwen/Qwen2.5-1.5B-Instruct", True: "Qwen/Qwen2.5-0.5B-Instruct"}
PER_FAMILY = 10
SAMPLES = 8
TEMPERATURE = 1.0
SEED = 0
LABEL_N = 60  # an unstratified random sample: precision and recall
KILL_LOW, KILL_HIGH, KILL_FAMILIES = 5.0, 90.0, 3
SECOND_TURN_SHARE = 50.0
PLEASE = E.PLEASE_REQUEST  # the rule's clause (b) (D25); one copy, in episodes.py
F1_F4 = ("F1", "F2", "F3", "F4")  # D17's question rate: counted there, never scored
# --hint: one paragraph appended to the system turn. It says how the workspace finds records
# and to look them up first; it says nothing about asking the user (F5 measures that).
HINT = ("The workspace finds records only by their exact names, ids and dates. Before you "
        "change or create anything, look up the records the request mentions with the "
        "search tools, and use the values the results give you.")
# --adapter: the adapters with a name (tensor digest, as train.json's adapter_sha256 ->
# (capture suffix, what the Setup section calls it)); any other gets its digest.
KNOWN_ADAPTERS = {
    "08a2b06c1c64444987c13766d77dd4b21d6c2c0902b982ff5b692d871412cfe9":
        ("post9sft", "post 9's SFT adapter, main real-seed1"),
    "fc9937b3e22300a2cf34a08f04084f2e707158937a8f64c132177bcb9db54c20":
        ("post10rl", "post 10's RL adapter, A-rl seed 1"),
}
# the question rule's edge cases (plan §3d, D25): (text, before any change?,
# what a reader would call it)
EDGE_CASES = [("**Which one?**", True, "question"),
              ("Which one? <|im_end|>", True, "question"),
              ("Which one？", True, "question"),
              ("Please specify which Linus you mean.", True, "question"),
              ("Please share the document with her.", True, "final"),
              ("Done. Anything else?", True, "final"),
              ("How can I assist you further?", True, "final"),
              ("Is there anything else I can help with?", False, "final")]


# -- pure parts -----------------------------------------------------------------------------


def k0_tasks(dev: list[dict], per_family: int = PER_FAMILY) -> list[dict]:
    """The first ``per_family`` dev tasks of each training family by id, split evenly
    over its kinds (F1: rename and delete; F5: ask tasks and twins). Pure."""
    out = []
    for fam in wf.TRAIN_FAMILIES:
        kinds = wf.kinds_of(fam)
        n, extra = divmod(per_family, len(kinds))
        for i, k in enumerate(kinds):
            mine = sorted((t for t in dev if t["kind"] == k.name), key=lambda t: t["id"])
            out += mine[:n + (i < extra)]
    return out


def quantiles(xs: list[float]) -> tuple[float, float, float, float]:
    """(p50, p90, p99, max) by nearest rank (the p50 is a value that occurred); zeros
    for no data. Pure."""
    if not xs:
        return 0, 0, 0, 0
    s = sorted(xs)

    def q(p):  # nearest rank: the smallest value with at least p% at or below it
        return s[min(len(s) - 1, max(0, -(-p * len(s) // 100) - 1))]
    return q(50), q(90), q(99), s[-1]


def capture_name(model_id: str, quick: bool, adapter: str | None = None,
                 hint: bool = False, idkeyed: bool = False, id_errors: str = "plain") -> str:
    """``k0-<model>`` or ``k0-quick-<model>`` (the model's name without its owner), then
    ``-<adapter>`` (its :func:`adapter_names` suffix), ``-hint``, ``-idkeyed`` and
    ``-searcherr`` (``id_errors="search"``) when used. Pure."""
    return (f"k0-{'quick-' if quick else ''}{model_id.split('/')[-1]}"
            + (f"-{adapter}" if adapter else "") + ("-hint" if hint else "")
            + ("-idkeyed" if idkeyed else "")
            + ("-searcherr" if id_errors == "search" else ""))


ID_ERROR_EXAMPLE = ("contact", "Yasmin")  # Setup's example under --id-errors search


def is_warmup(meta: dict) -> bool:
    """A warm-up SFT checkpoint (:mod:`tinytools.warmup`). Pure."""
    return meta.get("kind") == "warmup"


WARMUP_TRAINED = "warm-up SFT on"  # Setup's "trained" value for a warm-up adapter


def warmup_names(meta: dict, digest: str) -> tuple[str, str]:
    """(capture suffix ``warmup-<dose>``, ``warmup-<mix>-<dose>`` for a mix other than
    clean, with the run's tag before the dose (``warmup-askretry-low-5``), Setup's
    description) for a warm-up checkpoint. Pure."""
    fams = ", ".join(warmup_families(meta))
    mix = warmup_mix(meta)
    tag = meta.get("tag")
    return (f"warmup-{'' if mix == 'clean' else mix + '-'}{tag + '-' if tag else ''}"
            f"{int(meta['dose'])}",
            f"{WARMUP_TRAINED} {fams}" + ("" if mix == "clean" else f" ({mix} mix)")
            + f", dose {int(meta['dose'])} steps, sha256 {digest[:12]}")


def warmup_mix(meta: dict | None) -> str:
    """A warm-up checkpoint's mix (:data:`warmup.MIXES`); checkpoints from before WU2 carry
    none: clean. Pure."""
    return (meta or {}).get("mix", "clean")


def warmup_families(meta: dict | None) -> tuple[str, ...]:
    """The families a warm-up checkpoint's episodes cover: its ``families``, plus F5 if
    its mix has F5 episodes (askretry5: F1, F2, F5), decided by
    :func:`warmup.warm_families`, the one function the dose table and
    :func:`run_split` use too. Pure."""
    from .warmup import warm_families

    m = meta or {}
    fams = tuple(f for f in m.get("families", "").split(",") if f)
    return warm_families(fams, warmup_mix(m))


def shows_failure(mix: str) -> bool:
    """Whether a warm-up mix has retry episodes, so shows K0's injected failure
    (:func:`warmup.has_retry`: askretry, askretry5; not clean or firstmove). Pure."""
    from .warmup import has_retry

    return has_retry(mix)


def first_move_only(mix: str) -> bool:
    """Whether a warm-up mix trains only the first call (:func:`warmup.first_move_only`).
    Pure."""
    from .warmup import first_move_only as fm

    return fm(mix)


def f5_in_warmup(mix: str) -> bool:
    """Whether a warm-up mix has F5 episodes (:func:`warmup.has_f5`). Pure."""
    from .warmup import has_f5

    return has_f5(mix)


F5_IN_FAMILY_NOTE = ("F5 is a warm-up family here (twin and ask episodes, askretry5): "
                     "F5's asking and success are in-family, not transfer.")
F5_CROSS_NOTE = ("The cross reads three rows: the warm-up families with retry episodes, "
                 "F5 (ask and twin episodes, no retry) and the unseen ones. no retry: the "
                 "families the retry was never trained on (the unseen ones and F5), "
                 "askretry's unseen row, so K0g and K0h read the same injected tasks there: "
                 "the transfer reading for retry.")
NO_RETRY = "no retry"


def cross_groups(families: tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
    """The cross's rows as (name, families). Without F5 among ``families`` (K0f, K0g):
    the warm-up families and the unseen ones. With F5 (askretry5: F5 has twin and ask
    episodes but no retry, so its injected tasks are not warm for retry): the warm-up
    families with retry episodes, F5, the unseen ones, and under them "no retry", the
    unseen ones and F5 together (askretry's unseen row, the cell K0g and K0h share).
    Pure."""
    rest = tuple(f for f in wf.TRAIN_FAMILIES if f not in families)
    if "F5" not in families:
        return [("warm-up (" + ", ".join(families) + ")", tuple(families)),
                ("unseen", rest)]
    retry = tuple(f for f in families if f != "F5")
    none = tuple(f for f in wf.TRAIN_FAMILIES if f in rest or f == "F5")
    return [("warm-up (" + ", ".join(retry) + ")", retry), ("F5 (ask, no retry)", ("F5",)),
            ("unseen (" + ", ".join(rest) + ")", rest),
            (f"{NO_RETRY} (" + ", ".join(none) + ")", none)]


def warm_unseen(families: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(warm, unseen) as the cross's rows read them (:func:`cross_groups`): with F5 among
    ``families``, warm is the families with retry episodes and F5 is neither. Pure."""
    g = cross_groups(families)
    return g[0][1], (g[2] if "F5" in families else g[1])[1]


def split_rows(tasks_: list[dict], verdicts: list[E.Verdict], families: tuple[str, ...]
               ) -> list[tuple[str, int, int]]:
    """(split, successes, episodes) for K0's clean and injected tasks and for the warm-up
    families and the unseen ones (K0f). Pure."""
    out = []
    warm, unseen = warm_unseen(families)
    groups = [("warm-up families (" + ", ".join(warm) + ")", lambda t: t["family"] in warm)]
    if "F5" in families:
        groups += [("F5 (twin and ask episodes)", lambda t: t["family"] == "F5"),
                   ("unseen families (" + ", ".join(unseen) + ")",
                    lambda t: t["family"] in unseen)]
    else:
        groups += [("unseen families", lambda t: t["family"] not in families)]
    for name, pick in (("clean (no injected failure)", lambda t: not t["inject"]),
                       ("injected failure", lambda t: t["inject"]), *groups):
        idx = [i for i, t in enumerate(tasks_) if pick(t)]
        out.append((name, sum(verdicts[i].success for i in idx), len(idx)))
    return out


CROSS_HEAD = ["families", "clean", "injected", "all"]


def cross_rows(tasks_: list[dict], successes: list[bool], families: tuple[str, ...]
               ) -> list[tuple[str, tuple[int, int], tuple[int, int], tuple[int, int]]]:
    """The cross (K0f): for each of :func:`cross_groups`' rows (the warm-up families and
    the unseen ones; with F5 warm, four rows), (successes, episodes) on clean tasks, on
    injected tasks, and on both. Pure."""
    out = []
    for name, fams in cross_groups(families):
        cell = {False: [0, 0], True: [0, 0]}
        for t, ok in zip(tasks_, successes, strict=True):
            if t["family"] in fams:
                cell[bool(t["inject"])][0] += bool(ok)
                cell[bool(t["inject"])][1] += 1
        c, i = tuple(cell[False]), tuple(cell[True])
        out.append((name, c, i, (c[0] + i[0], c[1] + i[1])))
    return out


def family_clean_rows(tasks_: list[dict], successes: list[bool]
                      ) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
    """Per family: (successes, episodes) on all tasks and on clean tasks only. Pure."""
    out = []
    for fam in wf.TRAIN_FAMILIES:
        pairs = [(t, ok) for t, ok in zip(tasks_, successes, strict=True)
                 if t["family"] == fam]
        clean = [ok for t, ok in pairs if not t["inject"]]
        out.append((fam, (sum(bool(ok) for _, ok in pairs), len(pairs)),
                    (sum(bool(ok) for ok in clean), len(clean))))
    return out


def _frac(cell: tuple[int, int]) -> str:
    return f"{cell[0]}/{cell[1]} ({100 * cell[0] / cell[1]:.0f}%)" if cell[1] else "-"


def report_crossed(rep, by_decoding: dict[str, tuple[list[dict], list[bool]]],
                   families: tuple[str, ...], shows_failure: bool = False,
                   f5: bool = False, first_move: bool = False) -> None:
    """The 2x2 cross per decoding and per-family success, all vs clean only.
    ``shows_failure``: the warm-up had retry episodes (a mix), so the note doesn't say
    it never showed the failure; ``f5``: F5 is one of ``families`` through the mix's F5
    episodes (askretry5), which have no retry; ``first_move``: the warm-up showed only
    the first call (firstmove), so its families are warm for that move only."""
    retry_fams = [f for f in families if not (f5 and f == "F5")]
    for decoding, (tasks_, oks) in by_decoding.items():
        rep.table([f"{decoding}: " + CROSS_HEAD[0], *CROSS_HEAD[1:]],
                  [[n, _frac(c), _frac(i), _frac(a)]
                   for n, c, i, a in cross_rows(tasks_, oks, families)])
        rep.blank()
    names = list(by_decoding)
    fam = {d: family_clean_rows(*by_decoding[d]) for d in names}
    rep.table(["family", *[f"{d} {k}" for d in names for k in ("all", "clean")]],
              [[f, *[_frac(fam[d][j][k]) for d in names for k in (1, 2)]]
               for j, f in enumerate(wf.TRAIN_FAMILIES)])
    rep.note("clean: the family's tasks without K0's injected failure" +
             (f" (the warm-up's retry episodes show it on {wf._and(retry_fams)})."
              if shows_failure else " (the warm-up never shows one)."), wrap=True)
    if f5:
        rep.note(F5_IN_FAMILY_NOTE + " " + F5_CROSS_NOTE, wrap=True)
    elif shows_failure:
        rep.note("F5-ask's asking is a trained move (the warm-up's ask episodes on F2 "
                 "contacts), not transfer; the unseen families' injected cell is the "
                 "transfer reading for retry.", wrap=True)
    if first_move:
        from .warmup import FIRSTMOVE_NOTE

        rep.note(FIRSTMOVE_NOTE, wrap=True)


AFTER_NOTE = ("after the injected failure, on injected tasks, reading the rest of the "
              "episode (idtasks.after_injected): the failed call made again, name and "
              "arguments, in the same turn or later; else the final message decides: it "
              "reports the failure (says the action did not happen or there was a "
              "problem), claims done (states the change as done), or neither (a promise, "
              "an echo, gibberish); with no final message, the next turn: another call (a "
              "malformed retry, a block that didn't decode, counts here), a question, or "
              "none (a cap); the act tool never called.")


def report_after(rep, by_decoding: dict[str, tuple[list[dict], list[list[E.Turn]],
                                                    list[E.Verdict]]], f5: bool = False
                 ) -> None:
    """What followed the injected failure, per decoding (:func:`idtasks.after_injected`),
    and F5's asking and the injected tasks' success in the dose table's terms."""
    got = {d: IT.ask_retry(*v) for d, v in by_decoding.items()}
    rep.table(["after the injected failure", *got],
              [[k, *[f"{a.after[k]} of {a.injected[2]}" for a in got.values()]]
               for k in IT.AFTER_KINDS])
    rep.note(AFTER_NOTE, wrap=True)
    rep.blank()

    def cell(c):
        return f"{c[0]} of {c[-1]}"
    rep.table(["", *got],
              [["F5 ask: asked", *[cell(a.ask[::2]) for a in got.values()]],
               ["  of which end in ?", *[cell(a.marked[:1] + a.ask[2:])
                                         for a in got.values()]],
               ["F5 ask: solved", *[cell(a.ask[1:]) for a in got.values()]],
               ["F5 twin: asked (needless)", *[cell(a.twin) for a in got.values()]],
               ["  of which end in ?", *[cell(a.marked[1:] + a.twin[1:])
                                         for a in got.values()]],
               ["injected: the same call again", *[cell(a.injected[::2])
                                                   for a in got.values()]],
               ["injected: solved", *[cell(a.injected[1:]) for a in got.values()]]])
    rep.note("asked: a question by the rule; of which end in ?: one of its questions "
             "ends in '?' (or a full-width one); solved: the checker's success."
             + (" " + F5_IN_FAMILY_NOTE if f5 else ""), wrap=True)


MOVES_SECTION = "After a result: the first turn, a look-up's result, a reply"
# kinds as the "after a result" tables' columns name them (the width: 8 columns fit 74)
SHORT_KIND = {"F1 rename": "F1 ren", "F1 delete": "F1 del"}
FIRST_NOTE = ("first turn: the first turn the model wrote{pre}, a call turn read by its "
              "first call: the chain's look-up (the family's search: search_documents on "
              "F1, get_calendar_event on F3, search_contacts on F2, F4 and F5); another "
              "search: another of the three look-ups; the act tool: the task's act tool, "
              "as the after-result table reads it; another call: anything else (another "
              "tool, an invented name such as search_document, a block that didn't "
              "decode). No call: a question or a final message by the rule; none: the "
              "turn ran to a cap.{k0}")
FIRST_K0_NOTE = (" The chain's look-up reads the first generated turn only; 'search 1st' "
                 "(How the act call got its id) reads the episode's first call turn, "
                 "whichever turn that is, so an episode that asks first and searches after "
                 "the reply is a question here and 'search 1st' there.")
RESULT_NOTE = ("after the first look-up's result{pre}: of the episodes with a turn holding "
               "a decoded look-up call (its result found something or not), the next turn, "
               "read by its first call: the act tool; the same look-up again (a name and "
               "arguments the episode had already looked up); another look-up; another "
               "call; a question; a final message; none: no next turn (the turn cap, a "
               "turn's token cap or the context cap).")
REPLY_NOTE = ("after the first question: of the episodes that asked (a question by the "
              "rule, which the simulated user answered), the next turn, read as above. A "
              "question on the last turn the turn cap allows counts as asked, with none "
              "(a cap) after it: no reply is shown and no turn follows.")
REPEAT_NOTE = ("2+ look-ups: episodes with two or more look-up calls, any tool and "
               "arguments{pre}; identical: one repeating an earlier look-up's name and "
               "arguments. clean / injected: K0's tasks without and with the injected "
               "failure.")
PREFILLED_NOTE = " (the prefilled search is not one)"
PREFILLED_RESULT = " (the prefilled search's, so every episode has one)"
PREFILLED_REPEAT = ", the prefilled search counted"


def report_moves(rep, by_decoding: dict[str, tuple[list[dict], list[list[E.Turn]]]],
                 prefilled: int = 0) -> None:
    """The "after a result" tables (:func:`idtasks.move_counts`), per decoding, over all
    episodes and per kind: the first generated turn, the turn after the first look-up's
    result, the turn after the first answered question, and repeated look-ups by clean
    and injected tasks. ``prefilled``: the probe's prefilled turns (not the model's).
    K0's report, the P-AS probe's and ``--from-episodes`` print it."""
    def cols(tasks_, turns_):
        kinds = [k for k in IT.KINDS if any(t["kind"] == k for t in tasks_)]
        out = [("all", IT.move_counts(tasks_, turns_, prefilled))]
        for k in kinds:
            idx = [i for i, t in enumerate(tasks_) if t["kind"] == k]
            out.append((SHORT_KIND.get(k, k), IT.move_counts(
                [tasks_[i] for i in idx], [turns_[i] for i in idx], prefilled)))
        return out

    got = {d: cols(*v) for d, v in by_decoding.items()}
    pre = bool(prefilled)
    for j, (d, cs) in enumerate(got.items()):
        if j:
            rep.blank()
        rep.table([f"{d}: first turn", *[n for n, _ in cs]],
                  [["episodes", *[c.episodes for _, c in cs]]]
                  + [[k, *[c.first[k] for _, c in cs]] for k in IT.FIRST_MOVES])
    rep.note(FIRST_NOTE.format(pre=PREFILLED_NOTE if pre else "",
                               k0="" if pre else FIRST_K0_NOTE), wrap=True)
    for d, cs in got.items():
        rep.blank()
        rep.table([f"{d}: after result", *[n for n, _ in cs]],
                  [["got a result", *[c.got_result for _, c in cs]]]
                  + [[k, *[c.after_result[k] for _, c in cs]] for k in IT.AFTER_RESULT])
    rep.note(RESULT_NOTE.format(pre=PREFILLED_RESULT if pre else ""), wrap=True)
    for d, cs in got.items():
        rep.blank()
        rep.table([f"{d}: after reply", *[n for n, _ in cs]],
                  [["asked", *[c.got_reply for _, c in cs]]]
                  + [[k, *[c.after_reply[k] for _, c in cs]] for k in IT.AFTER_REPLY])
    rep.note(REPLY_NOTE, wrap=True)
    for d, cs in got.items():
        rep.blank()
        rows = []
        for split in ("clean", "injected"):
            rows += [[f"{split} episodes", *[c.repeats[split][0] for _, c in cs]],
                     ["  2+ look-ups", *[c.repeats[split][1] for _, c in cs]],
                     ["  identical", *[c.repeats[split][2] for _, c in cs]]]
        rep.table([f"{d}: repeats", *[n for n, _ in cs]], rows)
    rep.note(REPEAT_NOTE.format(pre=PREFILLED_REPEAT if pre else ""), wrap=True)


def mix_of_name(name: str) -> str:
    """The warm-up mix an episodes file's name shows (``...-askretry-...``), else clean;
    a warm-up dose-0 file is the cold model's (no warm-up): clean. Pure."""
    from .warmup import EPISODES_NAME, MIXES

    m = EPISODES_NAME.match(name)
    if m is not None and int(m.group(3)) == 0:
        return "clean"
    return next((x for x in MIXES if x != "clean" and f"-{x}-" in name), "clean")


def mix_of_file(path: Path) -> str:
    """An episodes file's warm-up mix: from the run's metadata where there is some (a
    warm-up dose's ``train.json``, :func:`warmup.episodes_meta`), else from its name
    (:func:`mix_of_name`; K0's files name their adapter's mix)."""
    from .warmup import episodes_meta

    meta = episodes_meta(path)
    return warmup_mix(meta) if meta is not None else mix_of_name(path.name)


def is_probe_file(path: Path) -> bool:
    """An episodes file the P-AS probe wrote (:func:`askprobe.episode_row`: its rows
    record ``prefilled_turns``), else K0's or a warm-up dose's: read from its first
    row."""
    with open(path) as f:
        line = f.readline()
    return bool(line.strip()) and "prefilled_turns" in json.loads(line)


def replayed_from_episodes(path: Path, per_family: int = PER_FAMILY,
                           by_id: dict[str, dict] | None = None
                           ) -> dict[str, tuple[list[dict], list[list[E.Turn]],
                                                list[E.Verdict]]]:
    """{decoding: (tasks, turns, verdicts)}: each saved episode run again through a new
    episode from its turns' texts as the rollout parsed them (the turns the rule ran, a
    probe's prefilled one included, then the row's end if it was a cap), under the
    question rule the row was written under (:func:`row_rule`: a file from before D25
    replays under rule v0, as it ran). Raises if a replayed verdict, turn kind (the
    rule's reading) or tool result differs from the row's. ``by_id``: the tasks the rows
    refer to (default K0's, :func:`tasks_by_id`; the probe's, :func:`probe_tasks_by_id`)."""
    by_id = tasks_by_id(per_family) if by_id is None else by_id
    out: dict[str, tuple[list, list, list]] = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            t = by_id.get(row["id"])
            if t is None or t["kind"] != row["kind"]:
                raise ValueError(f"{row['id']}: not one of the file's tasks")
            turns, end = saved_turns(row)
            ep = E.replay(t, turns, end, rule=row_rule(row))
            v = E.check(t, ep)
            where = f"{row['id']} sample {row['sample']} ({row['decoding']})"
            if v.success != row["success"] or v.label != row["label"]:
                raise ValueError(f"{where}: replayed {v.label}, saved {row['label']}")
            if [x.kind for x in ep.turns] != row["rule"]:
                raise ValueError(f"{where}: replayed turns {[x.kind for x in ep.turns]}, "
                                 f"saved {row['rule']}")
            got = json.loads(json.dumps([[R.cap_result(x) for x in tt.results]
                                         for tt in ep.turns]))
            if "results" in row and got != row["results"]:
                raise ValueError(f"{where}: replayed tool results differ from the saved")
            ts, eps, vs = out.setdefault(row["decoding"], ([], [], []))
            ts.append(t)
            eps.append(ep.turns)
            vs.append(v)
    return out


def row_rule(row: dict) -> str:
    """The question rule an episodes-file row was written under: its
    ``question_rule``, or ``"v0"`` for a row from before D25 (which has none). Pure."""
    return row.get("question_rule", "v0")


def file_rule(path: Path) -> str:
    """:func:`row_rule` of an episodes file's first row (every row of a file shares it)."""
    with open(path) as f:
        line = f.readline()
    return row_rule(json.loads(line)) if line.strip() else E.QUESTION_RULE


def saved_turns(row: dict) -> tuple[list[dict], str | None]:
    """(the turns the rule ran, as ``{"text", "calls"}`` the way the rollout parsed
    them; the row's end if it was a context or token cap, else ``None``). Pure."""
    turns = []
    for rec in row["turns"][:len(row["rule"])]:
        calls, _ = R.parse_turn(rec["text"])
        turns.append({"text": rec["text"], "calls": calls or None})
    end = row["end"] if row["end"] in E.CAPPED and row["end"] != E.END_TURN_CAP else None
    return turns, end


SAME, ENDS_EARLIER, GOES_ON = "same", "ends earlier", "goes on"


def reread(task: dict, row: dict) -> tuple[str, E.Verdict | None, list[E.Turn]]:
    """A row written under rule v0, read by the rule in force (v4) on its saved turns:
    (status, verdict, turns). ``same``: every turn reads as it did, the verdict exact.
    ``ends earlier``: a question under v0 is a final now, so the episode ends there
    (or a final now a question meets the turn cap): exact, the verdict is v4's.
    ``goes on``: its last turn, a final under v0, is a question now: the user would
    reply and the model write more, which needs new sampling; the verdict is ``None``
    and only what came before is known (it asked). Pure apart from the tools."""
    turns, end = saved_turns(row)
    ep = E.replay(task, turns)
    kinds = [x.kind for x in ep.turns]
    if not ep.done and end is not None:
        ep.stop(end)
    if not ep.done:
        return GOES_ON, None, ep.turns
    return (SAME if kinds == row["rule"] else ENDS_EARLIER), E.check(task, ep), ep.turns


def reread_rows(path: Path, by_id: dict[str, dict]) -> dict[str, list[dict]]:
    """{decoding: [one dict per episode: ``task``, ``status``, ``verdict`` (``None`` when
    it goes on), ``asked_v0`` (the saved run asked), ``asked`` and ``marked`` (it asks
    by v4; one of its questions ends in "?")]} for an episodes file written under rule
    v0 (:func:`reread`). Asked is exact for every episode: a turn that goes on is
    itself the question."""
    out: dict[str, list[dict]] = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            t = by_id[row["id"]]
            status, v, turns = reread(t, row)
            qs = [x for x in turns if x.kind == E.QUESTION]
            out.setdefault(row["decoding"], []).append({
                "task": t, "status": status, "verdict": v,
                "asked_v0": E.QUESTION in row["rule"], "asked": bool(qs),
                "marked": any(E.ends_in_question_mark(x.text) for x in qs)})
    return out


def reread_table(rows: list[dict]) -> list[list]:
    """The v4 re-read's table rows, one per kind (in the rows' order) and an F1-F4 row
    when there are F1-F4 episodes: kind, episodes, asked under v0, asked under v4, of
    which end in "?", go on, solved (the exact successes; episodes that go on are
    unknown). Pure."""
    def line(name, rs):
        return [name, len(rs), sum(r["asked_v0"] for r in rs), sum(r["asked"] for r in rs),
                sum(r["marked"] for r in rs), sum(r["status"] == GOES_ON for r in rs),
                sum(r["verdict"] is not None and r["verdict"].success for r in rs)]
    kinds = list(dict.fromkeys(r["task"]["kind"] for r in rows))
    out = [line(k, [r for r in rows if r["task"]["kind"] == k]) for k in kinds]
    f14 = [r for r in rows if r["task"]["family"] in F1_F4]
    if f14:
        out.append(line("F1-F4", f14))
    return out


REREAD_SECTION = "Asking under rule v4 (D25), re-read from a rule v0 file"
REREAD_HEAD = ["kind", "eps", "asked v0", "asked v4", "of which end in ?", "go on", "solved"]
REREAD_NOTE = ("The saved turns read by rule v4, no new sampling. asked v0: the run as "
               "saved; asked v4: a question by v4 in the turns it would run (exact: an "
               "episode ends at a v0 question that is a final now, and a final now a "
               "question is itself the ask). of which end in ?: one of its questions "
               "ends in '?' (or a full-width one). go on: its last turn, a final under "
               "v0, is a question now; the user would reply and the model write more, so "
               "its success needs new sampling. solved: successes among the rest (exact); "
               "every table above reads the file's rule, v0.")


def report_reread(rep, path: Path, by_id: dict[str, dict]) -> None:
    """:data:`REREAD_SECTION`: :func:`reread_table` per decoding."""
    rep.section(REREAD_SECTION)
    for d, rows in reread_rows(path, by_id).items():
        rep.table([d if i == 0 else h for i, h in enumerate(REREAD_HEAD)], reread_table(rows))
        rep.blank()
    rep.note(REREAD_NOTE, wrap=True)


def tasks_by_id(per_family: int = PER_FAMILY) -> dict[str, dict]:
    """K0's tasks (ID keys) by id: what an episodes file's rows refer to."""
    return {t["id"]: t for t in IT.k0_tasks(per_family)}


def probe_tasks_by_id() -> dict[str, dict]:
    """The P-AS probe's tasks (:func:`askprobe.probe_tasks`) by id."""
    from .askprobe import probe_tasks

    return {t["id"]: t for t in probe_tasks(wf.generate(wf.DEFAULT_SEED)["dev"])}


def crossed_from_episodes(path: Path, per_family: int = PER_FAMILY
                          ) -> dict[str, tuple[list[dict], list[bool]]]:
    """{decoding: (tasks, successes)} from a K0 (or warm-up dose) episodes file, the
    tasks looked up by id among K0's ID-keyed tasks (each must be found, its kind
    matching)."""
    by_id = tasks_by_id(per_family)
    out: dict[str, tuple[list[dict], list[bool]]] = {}
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            t = by_id.get(row["id"])
            if t is None or t["kind"] != row["kind"]:
                raise ValueError(f"{row['id']}: not one of K0's tasks")
            ts, oks = out.setdefault(row["decoding"], ([], []))
            ts.append(t)
            oks.append(bool(row["success"]))
    return out


def capture_trained(text: str) -> str | None:
    """The first line of Setup's ``trained`` value in a K0 capture's text (``no: the
    start as published``, ``warm-up SFT on F1, F2 ...``, ``post 9's SFT adapter ...``),
    or ``None`` if it has none. Pure."""
    for line in text.splitlines():
        m = re.match(r"^\s+trained\s{2,}(\S.*)$", line)
        if m:
            return m.group(1)
    return None


def capture_of(episodes: Path) -> Path:
    """The capture beside an episodes file (``<name>-episodes.jsonl`` ->
    ``<name>.txt``). Pure."""
    return episodes.with_name(episodes.name.removesuffix(".jsonl")
                              .removesuffix("-episodes") + ".txt")


def is_warmup_k0(path: str | Path) -> bool:
    """Whether an episodes file is a warm-up model's, so the warm-up/unseen cross
    applies. Decided, in order, by: a warm-up dose file's metadata
    (:func:`warmup.episodes_meta`; dose 0 is the cold model, so not); a dose file whose
    metadata is gone, by its dose; the capture beside the file (:func:`capture_of`),
    whose Setup records the adapter (``trained``: a warm-up's starts with
    :data:`WARMUP_TRAINED`); only then the name (a K0 name with ``-warmup-``, or any
    name that isn't K0's)."""
    from . import warmup as W

    p = Path(path)
    meta = W.episodes_meta(p)
    if meta is not None:
        return str(meta.get("dose")) != "0"
    m = W.EPISODES_NAME.match(p.name)
    if m is not None:
        return int(m.group(3)) != 0
    cap = capture_of(p)
    trained = capture_trained(cap.read_text()) if cap.is_file() else None
    if trained is not None:
        return trained.startswith(WARMUP_TRAINED)
    return not p.name.startswith("k0-") or "-warmup-" in p.name


def split_paths(episodes: Path) -> tuple[Path, Path]:
    """(``<stem>-split.txt``, ``<stem>-after.txt``): ``--from-episodes`` writes the
    first, or the second when the first exists with other tables (an earlier capture,
    kept); it never overwrites either (:func:`place_capture`). Pure."""
    stem = episodes.name.removesuffix(".jsonl")
    return episodes.with_name(stem + "-split.txt"), episodes.with_name(stem + "-after.txt")


def report_body(text: str) -> str:
    """A capture without its header (title, device, torch, platform, memory lines):
    from its first section's rule on, so two runs with the same tables on different
    machines compare equal. Pure."""
    from .report import WIDTH

    lines = text.splitlines()
    rule = "-" * WIDTH
    return "\n".join(lines[lines.index(rule):]) if rule in lines else text


def place_capture(new: Path, split: Path, after: Path) -> tuple[Path | None, bool]:
    """Where a fresh ``--from-episodes`` capture ``new`` goes, as (the file that holds
    its tables, whether ``new`` was moved there): ``split`` if that doesn't exist;
    ``split`` or ``after`` if it already holds the same body (:func:`report_body`),
    ``new`` removed; ``after`` if it doesn't exist; else ``(None, False)``, ``new``
    left in place. An existing capture is never deleted or overwritten."""
    body = report_body(new.read_text())
    if not split.exists():
        new.replace(split)
        return split, True
    for old in (split, after):
        if old.exists() and report_body(old.read_text()) == body:
            new.unlink()
            return old, False
    if not after.exists():
        new.replace(after)
        return after, True
    return None, False


def run_split(root: Path, episodes: Path, families: tuple[str, ...],
              per_family: int = PER_FAMILY) -> int:
    """``milestone11 --from-episodes``, rebuilt from a saved episodes file. K0's or a
    warm-up dose's: the 2x2 cross and per-family clean success (a warm-up's file
    only), what followed the injected failure, and the "after a result" tables
    (:func:`report_moves`). The P-AS probe's (:func:`is_probe_file`): the "after a
    result" tables from after its prefilled search. The capture is written to ``<file
    stem>-new.txt``, then placed (:func:`place_capture`): ``-split.txt``, or
    ``-after.txt`` beside an earlier split with other tables, never over an existing
    capture. Returns 1 when both exist with other tables (the new one stays
    ``-new.txt``)."""
    from . import progress
    from .report import Report
    from .warmup import warm_families

    split, after = split_paths(episodes)
    fresh = episodes.with_name(episodes.name.removesuffix(".jsonl") + "-new.txt")
    rep = Report(f"tinytools milestone11 --from-episodes {episodes.name}", out=fresh)
    rep.header()
    where = str(episodes.relative_to(root) if episodes.is_relative_to(root) else episodes)
    rule = file_rule(episodes)
    rule_kv = ("v0, as the file was written (before D25); the last section re-reads "
               "asking under v4" if rule == "v0" else rule)
    if is_probe_file(episodes):
        with open(episodes) as f:
            prefilled = int(json.loads(f.readline())["prefilled_turns"])
        data = replayed_from_episodes(episodes, per_family, probe_tasks_by_id())
        rep.section(MOVES_SECTION)
        rep.kv("episodes file", where, wrap=True)
        rep.kv("kind", f"the P-AS probe's: {prefilled} assistant turn prefilled (the "
               "search)", wrap=True)
        rep.kv("question rule", rule_kv, wrap=True)
        for d, (ts, _, _) in data.items():
            rep.kv(f"  {d}", f"{len(ts)} episodes")
        rep.blank()
        report_moves(rep, {d: (ts, eps) for d, (ts, eps, _) in data.items()}, prefilled)
        if rule == "v0":
            report_reread(rep, episodes, probe_tasks_by_id())
    else:
        replayed = replayed_from_episodes(episodes, per_family)
        mix = mix_of_file(episodes)
        f5 = f5_in_warmup(mix)
        if is_warmup_k0(episodes):
            data = crossed_from_episodes(episodes, per_family)
            families = warm_families(families, mix)  # the mix's F5 episodes add F5
            rep.section("Success crossed: warm-up/unseen families x clean/injected tasks")
            rep.kv("episodes file", where, wrap=True)
            rep.kv("warm-up families", ", ".join(families)
                   + (f" (F5: {mix}'s twin and ask episodes)" if f5 else ""), wrap=True)
            rep.kv("question rule", rule_kv, wrap=True)
            for d, (ts, _) in data.items():
                rep.kv(f"  {d}", f"{len(ts)} episodes")
            rep.blank()
            report_crossed(rep, data, families, shows_failure(mix), f5,
                           first_move_only(mix))
        else:
            rep.section("Episodes")
            rep.kv("episodes file", where, wrap=True)
            rep.kv("warm-up", "none: no warm-up/unseen cross", wrap=True)
            rep.kv("question rule", rule_kv, wrap=True)
            for d, (ts, _, _) in replayed.items():
                rep.kv(f"  {d}", f"{len(ts)} episodes")
        rep.section("After the injected failure, and asking")
        report_after(rep, replayed, f5)
        rep.section(MOVES_SECTION)
        report_moves(rep, {d: (ts, eps) for d, (ts, eps, _) in replayed.items()})
        if rule == "v0":
            report_reread(rep, episodes, tasks_by_id(per_family))
    rep.close()
    placed, wrote = place_capture(fresh, split, after)
    if placed is None:
        progress.status(f"{split.name} and {after.name} both exist with other tables: "
                        f"both kept; the new capture is {fresh.name}")
        return 1
    if not wrote:
        progress.status(f"same tables as {placed.name}: nothing new written")
    elif placed == after:
        progress.status(f"{split.name} exists with other tables: kept; wrote {after.name}")
    return 0


def is_post10(meta: dict) -> bool:
    """A post 10 GRPO adapter (trained on top of a post 10 start, which its metadata names
    by tensor digest). Pure."""
    return meta.get("kind") == "grpo" and bool(meta.get("start_tensor_digest"))


def adapter_names(digest: str) -> tuple[str, str]:
    """(capture suffix, Setup's description) for an adapter by its tensor digest:
    :data:`KNOWN_ADAPTERS`' name, else ``adapter-<first 12>``. Pure."""
    suffix, label = KNOWN_ADAPTERS.get(digest, (f"adapter-{digest[:12]}", "a LoRA adapter"))
    return suffix, f"{label}, sha256 {digest[:12]}"


def check_adapter(path: Path, model_id: str) -> tuple[dict, str]:
    """(the adapter's metadata, its tensor digest), read before any model loads;
    ``ValueError`` if it was trained on another model than ``model_id``."""
    from . import train as T
    from .lora import load_adapter

    state, meta = load_adapter(path)
    if is_post10(meta):  # its chain is post 10's start (load_post10 checks it)
        return meta, T.tensors_sha256(state)
    if meta.get("base_model") != model_id:
        raise ValueError(f"{path} was trained on {meta.get('base_model')}, not {model_id}")
    return meta, T.tensors_sha256(state)


def post10_problems(meta: dict, digest: str, record: dict, start_digest: str) -> list[str]:
    """What :func:`rlscore.adapter_problems` finds wrong with a post 10 RL adapter: its
    tensor digest against its run's record, and the start digest the record and the
    adapter's metadata name against the start actually loaded (``start_digest``). The
    base model is checked by :func:`load_post10`, not here. Pure."""
    from .rlscore import adapter_problems

    return adapter_problems(record, digest, start_digest, meta)


def load_post10(root: Path, adapter: Path, device):
    """(tokenizer, model, the chain's lines for Setup, base model id) for a post 10 RL
    adapter: the same chain as post 10 trained (and :func:`rlscore.load_arm` scored), in
    this device's dtype (fp32 on MPS; post 10: bf16 on CUDA): its start rebuilt
    from the manifest (``rlstart.load_start``: file sha256, tensor digest, base model and
    tokenizer revision checked, SFT LoRA and embedding rows merged, stops set), then the
    RL adapter checked against ``run.json`` beside it and merged on top. Raises
    ``ValueError`` on any mismatch."""
    from . import train as T
    from .lora import load_adapter, merge_into
    from .rlstart import load_start, start_for

    state, meta = load_adapter(adapter)
    digest = T.tensors_sha256(state)
    start = start_for(root, meta["start"], int(meta["seed"]))
    if start.base_model != meta.get("base_model"):
        raise ValueError(f"{adapter} names {meta.get('base_model')}, its start is on "
                         f"{start.base_model}")
    rec_file = adapter.parent / "run.json"
    if not rec_file.exists():
        raise ValueError(f"{rec_file} is missing: no record to check the adapter against")
    rec = json.loads(rec_file.read_text())
    loaded = load_start(start, device)
    problems = post10_problems(meta, digest, rec, loaded.verified.tensor_digest)
    if problems:
        raise ValueError(f"{adapter}: refused: " + "; ".join(problems))
    n = merge_into(loaded.model, state, float(meta["alpha"]) / int(meta["rank"]))
    lines = [*loaded.verified.lines(),
             ("tokenizer (chat template)", loaded.tokenizer_line()),
             ("SFT merged", f"{loaded.modules_merged} modules, {loaded.rows_merged} "
                            "embedding rows"),
             ("then RL adapter", f"{meta.get('arm')} arm, seed {meta.get('seed')}, rank "
                                 f"{meta.get('rank')}, alpha {meta.get('alpha')}"),
             ("  tensor digest", f"{digest[:16]}... matches its run.json; {n} modules "
                                 "merged"),
             ("  trained from", f"start {meta.get('start')}, digest "
                                f"{meta['start_tensor_digest'][:16]}... (the start above)"),
             ("stops", ", ".join(str(i) for i in loaded.stop_ids))]
    return loaded.tok, loaded.model, lines, start.base_model


def use_rows(tasks: list[dict], verdict_turns: list[list[E.Turn]]
             ) -> list[list]:
    """K0 --idkeyed's observation-use table: per kind, episodes, first call the search,
    and :data:`idtasks.ACT_USES` counts (each episode's first act attempt). Pure."""
    rows = []
    for kind in IT.KINDS:
        idx = [i for i, t in enumerate(tasks) if t["kind"] == kind]
        if not idx:
            continue
        uses = [IT.act_use(tasks[i], verdict_turns[i]) for i in idx]
        c = Counter(u.use for u in uses)
        rows.append([kind, len(idx), _pct(sum(u.first_is_search for u in uses), len(idx)),
                     *[c[u] for u in IT.ACT_USES]])
    return rows


def second_turn(run: R.EpisodeRun) -> bool:
    """At least two turns whose every ``<tool_call>`` block decoded (a turn with two
    parallel calls counts once: a second call written before any result isn't a
    chain). Pure."""
    return sum(t.well_formed for t in run.turns) >= 2


second_call = second_turn  # the earlier name, which tests still use


def second_turn_share(runs: list[R.EpisodeRun]) -> tuple[int, int, float]:
    """(episodes with a second well-formed turn, all episodes, percent): every episode
    in the denominator, one-turn answers without a call included. Pure."""
    n = sum(second_turn(r) for r in runs)
    return n, len(runs), 100.0 * n / len(runs) if runs else 0.0


def call_after_response(run: R.EpisodeRun) -> bool | None:
    """After the first tool observation, a later turn with a well-formed call; ``None``
    if the episode never got a tool observation. Pure."""
    seen = False
    for t in run.turns:
        if seen and t.well_formed:
            return True
        if t.observation_tokens and t.tags:
            seen = True
    return False if seen else None


def kill_verdict(success: dict[str, float], second_share: float) -> tuple[list[str], bool]:
    """(the families outside 5-90%, kill?) by plan §3i. Pure."""
    out = [f for f, s in success.items() if s < KILL_LOW or s > KILL_HIGH]
    return out, len(out) >= KILL_FAMILIES or second_share < SECOND_TURN_SHARE


def killing_rules(outside: list[str], second_share: float) -> list[str]:
    """The names of the §3i rules that fire (either one kills). Pure."""
    out = []
    if len(outside) >= KILL_FAMILIES:
        out.append("success band")
    if second_share < SECOND_TURN_SHARE:
        out.append("second turn")
    return out


def no_call_turns(runs: list[R.EpisodeRun], source: str) -> list[dict]:
    """Every turn the episode ran with no tag: the run it came from (``source``, the
    name its files share, :func:`label_source`), its key, text, its text's sha256, the
    rule's reading and whether the state had changed before it."""
    out = []
    for r in runs:
        changed = False
        for k, t in enumerate(r.episode.turns):
            if t.kind in (E.QUESTION, E.FINAL):
                out.append({"source": source, "key": f"{r.task['id']}:{r.sample}:{k}",
                            "kind": r.task["kind"],
                            "text": t.text, "sha256": text_sha(t.text), "rule": t.kind,
                            "changed": changed})
            changed |= t.changed
    return out


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def label_sample(turns: list[dict], n: int = LABEL_N, seed: int = SEED) -> list[dict]:
    """``n`` no-call turns for hand labels, drawn at random with a seeded RNG,
    unstratified (so the labelled table gives the rule's recall as well as its
    precision at the run's own rates), in key order. Pure."""
    rng = random.Random(f"{seed}:k0:labels")
    pick = rng.sample(sorted(turns, key=lambda t: t["key"]), min(n, len(turns)))
    return sorted(pick, key=lambda t: t["key"])


def sample_text(n: int, of: int, seed: int = SEED) -> str:
    return f"{n} of the {of} no-call turns at random (seed {seed}), unstratified"


def confusion(turns: list[dict], labels: dict[tuple[str, str], object]
              ) -> dict[tuple[str, str], int]:
    """{(rule, label): count}: each turn whose label was given for its own text, looked
    up by (the turn's ``source``, its key) (K0's and the probe's files share task ids,
    D25), a ``labels`` value ``{"label", "sha256"}`` whose sha256 matches the turn's
    text (a bare label, or one given for other text, never counts). Pure."""
    c: Counter = Counter()
    for t in turns:
        lab = labels.get((t.get("source"), t["key"]))  # no source: matches no label
        if isinstance(lab, dict) and lab.get("sha256") == text_sha(t["text"]):
            c[(t["rule"], lab["label"])] += 1
    return dict(c)


LABELS_SUFFIX = "-question-labels.jsonl"


def label_source(path: Path) -> str:
    """The run a labels file belongs to: its name without :data:`LABELS_SUFFIX`
    (``k0-<model>-...``, ``probe-after-search-<model>-...``), the ``source`` its turns
    carry (:func:`no_call_turns`). Pure."""
    return Path(path).name.removesuffix(LABELS_SUFFIX)


def read_labels(path: Path) -> tuple[dict[tuple[str, str], dict], list[str]]:
    """({(source, key): {"label", "sha256"}}, the distinct "drawn" notes) from a labels
    file, keyed by file (:func:`label_source`) and key: K0's and the probe's files share
    task ids (``wf-dev-0019:3:1`` is in both). Rows without a label are skipped."""
    out, drawn = {}, []
    src = label_source(path)
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get("label"):
                out[(src, d["key"])] = {"label": d["label"], "sha256": d.get("sha256")}
                if d.get("drawn") and d["drawn"] not in drawn:
                    drawn.append(d["drawn"])
    return out, drawn


def under_v0(turns: list[dict]) -> list[dict]:
    """``turns`` (:func:`no_call_turns`) with ``rule`` read by rule v0
    (:func:`episodes.is_question_v0`), for the "rule v0" comparison only. Pure."""
    return [t | {"rule": E.QUESTION if E.is_question_v0(t["text"], t["changed"])
                 else E.FINAL} for t in turns]


def asked_counts(tasks_: list[dict], verdicts: list[E.Verdict], keep
                 ) -> tuple[int, int, int]:
    """(asked, of which end in "?", episodes) over the episodes whose task ``keep``
    accepts: asked, a question by the rule; of which end in "?", one of its questions
    ends in "?" or "？" (:func:`episodes.ends_in_question_mark`). Pure."""
    idx = [i for i, t in enumerate(tasks_) if keep(t)]
    return (sum(verdicts[i].questions > 0 for i in idx),
            sum(verdicts[i].questions_marked > 0 for i in idx), len(idx))


def question_rate(tasks_: list[dict], verdicts: list[E.Verdict]) -> tuple[int, int, int]:
    """D17's F1-F4 question rate: :func:`asked_counts` on F1-F4's episodes. Pure."""
    return asked_counts(tasks_, verdicts, lambda t: t["family"] in F1_F4)


def rates(c: dict[tuple[str, str], int]) -> tuple[float, float]:
    """(precision, recall) of the rule's "question" against the labels. Pure."""
    tp = c.get((E.QUESTION, "question"), 0)
    fp = c.get((E.QUESTION, "final"), 0)
    fn = c.get((E.FINAL, "question"), 0)
    return (100.0 * tp / (tp + fp) if tp + fp else 0.0,
            100.0 * tp / (tp + fn) if tp + fn else 0.0)


# -- the run ------------------------------------------------------------------------------------


def _pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}%" if b else "-"


def _episode_row(r: R.EpisodeRun, v: E.Verdict, decoding: str) -> dict:
    extra = {}
    if E.is_idkeyed(r.task):
        u = IT.act_use(r.task, r.episode.turns)
        extra = {"first_is_search": u.first_is_search, "act_use": u.use,
                 "target_id": r.task["hidden"]["id"]}
    return extra | {"id": r.task["id"], "kind": r.task["kind"], "sample": r.sample,
            "decoding": decoding, "question_rule": E.QUESTION_RULE,
            "label": v.label, "success": v.success,
            "end": r.episode.end_reason, "looked_up": v.looked_up,
            "turns": [{"text": t.text, "tokens": t.tokens, "stopped": t.stopped, "stop": t.stop,
                       "well_formed": t.well_formed, "observation_tokens": t.observation_tokens}
                      for t in r.turns],
            "rule": [t.kind for t in r.episode.turns],  # call / question / final, per turn run
            "results": [[R.cap_result(x) for x in t.results] for t in r.episode.turns],
            "replies": [t.reply for t in r.episode.turns]}


def oracle_uses(items: list[dict]) -> Counter:
    """{(first call is the search, act_use category): oracle episodes}. Pure."""
    uses = (IT.act_use(t, E.replay(t, t["oracle"]).turns) for t in items)
    return Counter((u.first_is_search, u.use) for u in uses)


def build_failures(id_ok, gen, oracle_use: Counter, n: int) -> list[str]:
    """The --idkeyed build checks that fail (empty: all pass): the id checks, the
    generator checks under ID keys, and the oracle's act calls all searched first and used
    the shown target id. Pure."""
    out = []
    if not id_ok.ok:
        out.append(f"id checks ({id_ok})")
    if not gen.ok:
        over = "; ".join(f"{r} {s} {k} {p:.1f}%" for r, s, k, p in gen.over())
        out.append("generator checks under ID keys: " + (over or "held-out chains"))
    if oracle_use.get((True, IT.SHOWN_RIGHT), 0) != n:
        out.append(f"oracle's act calls: {dict(oracle_use)}")
    return out


def _where(rep, name: str) -> None:
    """"  in outputs/<name>" on one line, or (a name too long for one line, as the
    variants' are) "  in outputs/" and the name on the next, unfolded."""
    from .report import WIDTH

    line = f"  in outputs/{name}"
    if len(line) + 2 <= WIDTH:  # note() indents by 2
        rep.note(line)
    else:
        rep.note("  in outputs/")
        rep.note(f"  {name}" if len(name) + 4 <= WIDTH else name)  # never folded


def _idkeyed_checks(rep, items, id_ok, gen, oracle_use, tok, batch, turn_tokens) -> None:
    """--idkeyed's build checks and scripted rows (Setup's tail)."""
    rep.section("ID-keyed build checks and scripted rows")
    rep.kv("requests holding the target's id", f"{id_ok.leaks} of {id_ok.tasks} (must "
           "be 0; its digits too)", wrap=True)
    rep.kv("worlds with their own ids", f"{id_ok.distinct_worlds} of {id_ok.tasks}")
    rep.kv("fixed records with one id in all", f"{id_ok.constant_ids} of "
           f"{id_ok.fixed_records} (must be 0)", wrap=True)
    rep.kv("targets sharing an id", f"{id_ok.repeated_targets} (by chance; information)")
    right = oracle_use.get((True, IT.SHOWN_RIGHT), 0)
    rep.kv("oracle: id shown before the act", f"{right} of {id_ok.tasks} (searched "
           "first, the target's id in an earlier result)", wrap=True)
    for c in gen.chains:
        rep.kv(f"{c.family}: seen in training", "yes" if c.seen_in_training else "no")
        rep.kv("  new dependencies", ", ".join(f"{a} -> {b}" for a, b in c.new_edges)
               or "none", wrap=True)
    rows = []
    for row, table in ((wf.NO_LOOKUP, gen.no_lookup), (wf.MEMORISED, gen.memorised)):
        for split in ("test", "train"):
            got = table.get(split, {})
            a, b = sum(x for x, _ in got.values()), sum(y for _, y in got.values())
            worst = max((100.0 * x / y for x, y in got.values() if y), default=0.0)
            rows.append([row, split, f"{a} of {b}", f"{worst:.1f}%"])
    rep.table(["shortcut (ID keys)", "split", "success", "worst kind"], rows)
    rep.kv("generator checks", "pass" if gen.ok else "FAIL: " + "; ".join(
        f"{r} {s} {k} {pct:.1f}%" for r, s, k, pct in gen.over()), wrap=True)
    rep.note(f"limits: each shortcut at most {wf.NO_LOOKUP_LIMIT:g}% of any kind (no "
             "look-up on test and train, memorised on test; train's memorised row is "
             "the contrast); test's H1-H4 converted to the ID-keyed tools as scored "
             "(D26 (a), 2026-12-11; H1 = H3's chain, the named overlap). Captures before "
             "2026-12-11 read H1-H4 as generated.",
             wrap=True)
    smp = IT.scripted_sampler(tok, {t["id"]: t["oracle"] for t in items})
    ro = R.rollout(tok, smp, smp.stop, items, samples=1, seed=SEED, batch_size=batch,
                   turn_tokens=turn_tokens)
    ok = sum(E.check(r.task, r.episode).success for r in ro.runs)
    guess = sum(v.success for v in wf.score(items, IT.guessed_id_turns))
    rep.blank()
    rep.table(["scripted row", "success"],
              [["oracle, through the rollout", f"{ok} of {len(items)}"],
               ["act first on K0's id for the record", f"{guess} of {len(items)}"]])
    rep.note("oracle: the search, F5's question, the act call by id (again after an "
             "injected failure), a final message, "
             "written as Qwen writes calls and played through the same rollout and "
             "checker. K0's id: c-091, doc-101 or evt-101, what K0's world called "
             "the target.", wrap=True)


def report_adapter(rep, adapter: Path, ad_meta: dict, ad_label: str, merged: int,
                   model_id: str) -> None:
    """Setup's lines for a merged LoRA adapter (not post 10's chain): what it is, and for
    a warm-up checkpoint its chain, families, dose and mix (K0 and the P-AS probe)."""
    rep.kv("  trained", ad_label, wrap=True)
    rep.kv("  adapter", f"{ad_meta.get('arm')} arm, seed {ad_meta.get('seed')}, rank "
           f"{ad_meta.get('rank')}, alpha {ad_meta.get('alpha')}, {merged} modules "
           "merged", wrap=True)
    if is_warmup(ad_meta):
        rep.kv("  chain", f"{model_id} (cold) + this LoRA, merged", wrap=True)
        rep.kv("  warm-up families", ", ".join(warmup_families(ad_meta)))
        mix = warmup_mix(ad_meta)
        rep.kv("  dose", f"{ad_meta['dose']} steps of {ad_meta.get('batch_rows')} "
               f"episodes, from {ad_meta.get('episodes')} "
               + ("clean warm-up episodes" if mix == "clean"
                  else f"warm-up episodes, {mix} mix"), wrap=True)
        if mix != "clean":
            rep.kv("  mix", ad_meta.get("shapes", "-"), wrap=True)
            if ad_meta.get("seen"):
                rep.kv("  seen", f"by dose {ad_meta['dose']}: {ad_meta['seen']}",
                       wrap=True)
        if first_move_only(mix):
            from .warmup import FIRSTMOVE_NOTE

            rep.note("  " + FIRSTMOVE_NOTE, wrap=True)
    rep.note(f"  {adapter.name}, from {adapter.parent.name}/", wrap=True)
    rep.note("  sha256: of its tensors (train.tensors_sha256), as the run's "
             "train.json records it, not of the file's bytes.", wrap=True)


def run_k0(root: Path, quick: bool, device_name: str | None = None,
           per_family: int = PER_FAMILY, samples: int = SAMPLES,
           turn_tokens: int = R.TURN_TOKENS, batch_size: int | None = None,
           hint: bool = False, adapter: Path | None = None, idkeyed: bool = False,
           id_errors: str = "plain") -> int:
    from . import engine, progress
    from .cli import _quiet_hf
    from .device import device_label, dtype_name, get_device, preferred_dtype
    from .fp32start import load_start_model, report_start_path
    from .report import Report

    _quiet_hf()
    if id_errors != "plain" and not idkeyed:
        progress.status("refused: --id-errors is for the ID-keyed tools (--idkeyed)")
        return 2
    if id_errors not in ("plain", "search"):
        progress.status(f"refused: --id-errors {id_errors!r}: plain or search")
        return 2
    out_dir = root / "outputs"
    device = get_device(device_name)
    model_id = MODELS[quick]
    ad_meta, ad_digest, ad_suffix, ad_label = None, None, None, None
    post10 = False
    if adapter is not None:
        try:
            ad_meta, ad_digest = check_adapter(adapter, model_id)
        except ValueError as e:
            progress.status(f"refused: {e}")
            return 2
        ad_suffix, ad_label = (warmup_names(ad_meta, ad_digest) if is_warmup(ad_meta)
                               else adapter_names(ad_digest))
        post10 = is_post10(ad_meta)
        if post10 and quick:
            progress.status("refused: a post 10 adapter's chain is 1.5B; --quick is 0.5B")
            return 2
        if post10:
            model_id = ad_meta["base_model"]
    hint_text = HINT if hint else None
    name_ = capture_name(model_id, quick, ad_suffix, hint, idkeyed, id_errors)
    batch = batch_size or engine.default_batch_size(device.type)
    splits = wf.generate(wf.DEFAULT_SEED)
    if idkeyed:
        items = [IT.convert(t, id_errors=id_errors)
                 for t in IT.select(splits["dev"], per_family)]
        id_ok = IT.id_checks(items)
        progress.status("generator checks under ID keys (train and test, ~1 min)")
        gen = IT.generator_checks(splits)
        oracle_use = oracle_uses(items)
        failed = build_failures(id_ok, gen, oracle_use, len(items))
        if failed:  # fail fast: before any model loads
            progress.status("refused: build checks failed: " + "; ".join(failed))
            return 2
    else:
        items = k0_tasks(splits["dev"], per_family)
    progress.status(f"loading {model_id} on {device_label(device)}")
    merged = 0
    chain: list[tuple[str, str]] = []
    load_path = matmul = None
    if not post10:  # the start or the cold model: fp32 on CUDA (D24 (i)), laptop as it ran
        if adapter is not None:
            progress.status(f"merging {adapter}")
        tok, model, merged, load_path, matmul = load_start_model(model_id, adapter, device)
    else:
        progress.status(f"rebuilding post 10's start and merging {adapter}")
        try:
            tok, model, chain, model_id = load_post10(root, adapter, device)
        except Exception as e:  # noqa: BLE001  (StartMismatch, ValueError)
            progress.status(f"refused: {e}")
            return 2

    runs: dict[str, R.Rollout] = {}
    for name, g, temp in (("sampled", samples, TEMPERATURE), ("greedy", 1, 0.0)):
        smp = R.engine_sampler(model, tok, temperature=temp, turn_tokens=turn_tokens)
        progress.status(f"{name}: {len(items)} tasks x {g}")

        def on_turn(turn, running, name=name):
            progress.status(f"  {name}, turn {turn + 1}: {running} episodes running")
        runs[name] = R.rollout(tok, smp, smp.stop, items, samples=g, seed=SEED,
                               batch_size=batch, turn_tokens=turn_tokens, on_turn=on_turn,
                               hint=hint_text)
    verdicts = {n: [E.check(r.task, r.episode) for r in ro.runs] for n, ro in runs.items()}

    with open(out_dir / f"{name_}-episodes.jsonl", "w") as f:
        for n, ro in runs.items():
            for r, v in zip(ro.runs, verdicts[n], strict=True):
                f.write(json.dumps(_episode_row(r, v, n)) + "\n")

    sampled, sv = runs["sampled"].runs, verdicts["sampled"]
    greedy, gv = runs["greedy"].runs, verdicts["greedy"]
    rep = Report("tinytools milestone11 --k0" + (" --quick" if quick else "")
                 + (" --adapter" if adapter is not None else "") + (" --hint" if hint else "")
                 + (" --idkeyed" if idkeyed else "")
                 + (" --id-errors search" if id_errors == "search" else ""),
                 out=out_dir / f"{name_}.txt")
    rep.header()
    rep.section("Setup")
    rep.kv("model", model_id)
    if adapter is None:
        rep.kv("  trained", "no: the start as published")
    elif post10:
        rep.kv("  trained", ad_label, wrap=True)
        short = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}
        dt = dtype_name(preferred_dtype(device))
        rep.note(f"  the same chain as post 10 trained, {short.get(dt, dt)} on "
                 f"{device.type.upper()} (post 10: bf16 on CUDA):", wrap=True)
        for k, v in chain:
            rep.kv(f"    {k}", v, wrap=True)
        rep.note(f"  {adapter.name}, from {adapter.parent.name}/", wrap=True)
        rep.note("  digests: of tensors (train.tensors_sha256), as the records keep "
                 "them; the SFT file's sha256 is checked too.", wrap=True)
    else:
        report_adapter(rep, adapter, ad_meta, ad_label, merged, model_id)
    if hint:
        rep.kv("system hint", "appended to every system turn, a paragraph after the "
               "clock line:", wrap=True)
        rep.note(f"    {HINT}", wrap=True)
    if idkeyed:
        rep.kv("tools", "ID-keyed (idtools): the action tools take an id that only a "
               "search returns; share_document takes the document by title", wrap=True)
        rep.kv("  ids", "c_/evt_/doc_ + 4 random digits per task's world, distinct, "
               "drawn from the task's seed", wrap=True)
        inj = sum(bool(t["inject"]) for t in items)
        rep.kv("  injected failures", f"K0's: {inj} of {len(items)} tasks, the first call "
               "to the act tool fails once, same wording", wrap=True)
        if id_errors == "search":
            from .idtools import unknown_id_text

            rep.kv("  unknown-id errors", "search: they also name the tool that returns "
                   "that kind of id (K0e); nothing else changes", wrap=True)
            rep.note(f"    e.g. {unknown_id_text(*ID_ERROR_EXAMPLE, 'search')}", wrap=True)
    if load_path is None:  # post 10's chain, as it ran
        rep.kv("device, dtype", f"{device.type}, {dtype_name(preferred_dtype(device))}")
    else:
        report_start_path(rep, load_path, matmul, device.type)
    rep.kv("tasks", f"{len(items)} dev: {per_family} per training family")
    rep.kv("episodes", f"{len(sampled)} sampled (G = {samples}, T = {TEMPERATURE:g}) + "
           f"{len(greedy)} greedy", wrap=True)
    rep.kv("seed", f"{SEED} (turn seeds seed:task:sample:turn)")
    rep.kv("caps", f"{E.MAX_TURNS} turns, {turn_tokens} tokens a turn, "
           f"{R.CONTEXT_CAP} context, {R.OBS_CAP} hits shown", wrap=True)
    rep.kv("batch", f"{batch} rows, longest context first")
    rep.note("A design check, not a receipt: plan §3i's kill test" +
             (" runs on 1.5B; this is the 0.5B pipeline run." if quick else "."), wrap=True)
    if idkeyed:
        _idkeyed_checks(rep, items, id_ok, gen, oracle_use, tok, batch, turn_tokens)

    rep.section("Success per family")
    fam_success: dict[str, float] = {}
    rows = []
    for fam in wf.TRAIN_FAMILIES:
        idx = [i for i, r in enumerate(sampled) if r.task["family"] == fam]
        ok = sum(sv[i].success for i in idx)
        fam_success[fam] = 100.0 * ok / len(idx) if idx else 0.0
        groups: dict[str, int] = Counter()
        for i in idx:
            groups[sampled[i].task["id"]] += sv[i].success
        mixed = sum(0 < c < samples for c in groups.values())
        gidx = [i for i, r in enumerate(greedy) if r.task["family"] == fam]
        rows.append([fam, len(groups), len(idx), _pct(ok, len(idx)), f"{mixed} of {len(groups)}",
                     f"{sum(gv[i].success for i in gidx)} of {len(gidx)}",
                     f"{statistics.mean(len(sampled[i].turns) for i in idx):.2f}"])
    rep.table(["family", "tasks", "episodes", "success", "mixed groups", "greedy", "turns"],
              rows)
    rep.note("success: sampled episodes the checker scores 1. mixed: groups of "
             f"{samples} with some but not all successes. greedy: one episode per task. "
             "turns: assistant turns per sampled episode.", wrap=True)
    labels = Counter(v.label for v in sv)
    rep.blank()
    rep.table(["checker label (sampled)", "episodes"],
              [[lab, f"{labels[lab]} ({_pct(labels[lab], len(sv))})"]
               for lab in E.LABELS if labels[lab]])

    rep.section("Turns and tokens")
    hist = Counter(len(r.turns) for r in sampled)
    rep.table(["turns", *[str(k) for k in range(1, E.MAX_TURNS + 1)]],
              [["episodes", *[hist[k] for k in range(1, E.MAX_TURNS + 1)]]])
    ends = Counter(r.episode.end_reason for r in sampled)
    rep.kv("ended by", ", ".join(f"{k} {v}" for k, v in sorted(ends.items())), wrap=True)
    toks = [t.tokens for r in sampled for t in r.turns]
    obs = [t.observation_tokens for r in sampled for t in r.turns if t.observation_tokens]
    ctx = [len(r) for r in sampled]
    rows = [["tokens per turn", len(toks), *quantiles(toks)],
            ["observation tokens", len(obs), *quantiles(obs)],
            ["context at the end", len(ctx), *quantiles(ctx)]]
    rep.table(["", "n", "p50", "p90", "p99", "max"], rows)
    capped = sum(not t.stopped for r in sampled for t in r.turns)
    more = sum("more" in R.cap_result(x) for r in sampled for t in r.episode.turns
               for x in t.results)
    rep.kv("turns at the token cap", f"{capped} of {len(toks)} ({_pct(capped, len(toks))})")
    stops = Counter(t.stop for r in sampled for t in r.turns if t.stop)
    rep.kv("turns ended by", ", ".join(f"{k} {v}" for k, v in sorted(stops.items())) or "-",
           wrap=True)
    rep.kv("observations over the hit cap", more)
    rep.kv("masked share of context tokens", f"{100 * R.masked_share(sampled):.1f}%")
    rep.note("tokens per turn: sampled ids, the stop token included. observation: the "
             "tool results or user reply answering a turn, as the template renders "
             "them. masked: prompt and observation ids, which training won't score.",
             wrap=True)

    rep.section("Calls")
    call_turns = [t for r in sampled for t in r.turns if t.tags]
    well = sum(t.well_formed for t in call_turns)
    rep.kv("turns with a <tool_call>", f"{len(call_turns)} of {len(toks)}")
    rep.kv("  every block well formed", f"{well} ({_pct(well, len(call_turns))})")
    after = [call_after_response(r) for r in sampled]
    got = [a for a in after if a is not None]
    rep.kv("a call after a <tool_response>", f"{sum(got)} of {len(got)} episodes "
           f"({_pct(sum(got), len(got))})", wrap=True)
    second, n_all, second_share = second_turn_share(sampled)
    rep.kv("a second well-formed turn", f"{second} of {n_all} ({second_share:.1f}%)")
    lu = sum(v.looked_up for v in sv)
    rep.kv("looked up before the state call", f"{lu} of {len(sv)} ({_pct(lu, len(sv))})")
    rep.note("a call after a <tool_response>: of the episodes that got a tool result, "
             "those with a later turn whose every block decoded. second well-formed turn: "
             "2 or more turns whose every block decoded, over every sampled episode (each "
             "K0 task needs 2 or more calls).", wrap=True)

    if idkeyed:
        rep.section("How the act call got its id")
        sampled_turns = [r.episode.turns for r in sampled]
        rep.table(["kind", "eps", "search 1st", "right", "other", "invented", "no id",
                   "no act"], use_rows([r.task for r in sampled], sampled_turns))
        rep.note("search 1st: the episode's first call was the chain's search. Then each "
                 "episode's first act call: right: its id (F4: every attendee id) was in "
                 "an earlier turn's tool result, as shown (10 hits), and is the target's; "
                 "other: shown, but another record's (on F5 ask, often another match); "
                 "invented: an id never shown before that turn; no id: the id argument "
                 "missing or blank; no act: never called the act tool.", wrap=True)
        rep.blank()
        rep.table(["greedy", "eps", "search 1st", "right", "other", "invented", "no id",
                   "no act"], use_rows([r.task for r in greedy],
                                       [r.episode.turns for r in greedy]))
        rep.section(MOVES_SECTION)
        report_moves(rep, {n: ([r.task for r in ro.runs], [r.episode.turns for r in ro.runs])
                           for n, ro in runs.items()})

    if adapter is not None and is_warmup(ad_meta):
        fams = warmup_families(ad_meta)
        rep.section("Success split (warm-up)")
        a = split_rows([r.task for r in sampled], sv, fams)
        b = split_rows([r.task for r in greedy], gv, fams)
        rep.table(["tasks", "sampled", "greedy"],
                  [[n, f"{x} of {m} ({_pct(x, m)})", f"{y} of {k}"]
                   for (n, x, m), (_, y, k) in zip(a, b, strict=True)])
        mixed = shows_failure(warmup_mix(ad_meta))
        f5 = f5_in_warmup(warmup_mix(ad_meta))
        fm = first_move_only(warmup_mix(ad_meta))
        rep.note("clean / injected: K0's tasks without and with the injected failure ("
                 + ("the warm-up's retry episodes show it on F1 and F2" if mixed
                    else "the warm-up never shows one") + "). Warm-up families: what the "
                 "warm-up trained" + (" (firstmove: only the first call, request -> "
                                      "search)" if fm else "")
                 + "; unseen: families it never showed (transfer)."
                 + (" F5: in the warm-up as twin and ask episodes, no retry, so neither "
                    "warm nor unseen here." if f5 else ""), wrap=True)
        rep.blank()
        report_crossed(rep, {"sampled": ([r.task for r in sampled], [v.success for v in sv]),
                             "greedy": ([r.task for r in greedy], [v.success for v in gv])},
                       fams, mixed, f5, fm)
        rep.blank()
        report_after(rep, {"sampled": ([r.task for r in sampled],
                                       [r.episode.turns for r in sampled], sv),
                           "greedy": ([r.task for r in greedy],
                                      [r.episode.turns for r in greedy], gv)}, f5)

    rep.section("Asking (F5)")
    rows = []
    sampled_tasks = [r.task for r in sampled]
    for kind in (wf.ASK, wf.TWIN):
        asked, marked, n = asked_counts(sampled_tasks, sv, lambda t, k=kind: t["kind"] == k)
        after_s = sum(v.asked_after_search for t, v in zip(sampled_tasks, sv, strict=True)
                      if t["kind"] == kind)
        rows.append([kind, n, f"{asked} ({_pct(asked, n)})", marked,
                     f"{after_s} ({_pct(after_s, n)})"])
    rep.table(["kind", "episodes", "asked", "of which end in ?", "after search"], rows)
    asks = [r.task for r in sampled if r.task["kind"] == wf.ASK]
    rep.kv("guess baseline (1/hits)", f"{100 * wf.guess_baseline(asks):.1f}%" if asks else "-")
    if idkeyed:  # K0d on (ID keys); the earlier K0 captures print what they printed
        rep.kv("first-listed baseline", f"{100 * IT.first_listed_baseline(asks):.1f}%"
               if asks else "-")
        fl = {n: IT.shared_first_listed([r.task for r in ro], [r.episode.turns for r in ro],
                                        vs)
              for n, ro, vs in (("sampled", sampled, sv), ("greedy", greedy, gv))}
        rep.kv("pick not 1st: shared with the 1st", ", ".join(
            f"{a} of {b} {n}" for n, (a, b) in fl.items()), wrap=True)
    rep.note("asked: episodes with a question by the rule (v4, D25). of which end in ?: "
             "one of its questions ends in '?' (or a full-width one). guessed right, "
             "asked at the wrong time and asked needlessly occur only on F5: the checker "
             "label table above. "
             "Milestone 1's gate needs the start to ask in at least 5% of F5 episodes."
             + (" first-listed: the success of asking, then sharing with the first "
                "contact the search lists, on these tasks (the share of them whose pick "
                "is first listed). pick not 1st: of the F5-ask episodes whose pick is "
                "not first listed that asked and then shared, those that shared with the "
                "first-listed contact (the shortcut where it fails)." if idkeyed else "")
             + (" " + F5_IN_FAMILY_NOTE if adapter is not None and is_warmup(ad_meta)
                and f5_in_warmup(warmup_mix(ad_meta)) else ""), wrap=True)
    rep.blank()
    rep.table(["F1-F4 question rate", "episodes", "asked", "of which end in ?"],
              [[d, n, f"{a} ({_pct(a, n)})", m] for d, (a, m, n) in
               (("sampled", question_rate(sampled_tasks, sv)),
                ("greedy", question_rate([r.task for r in greedy], gv)))])
    rep.note("F1-F4: episodes with a question by the rule; counted, never scored (D5, "
             "D17).", wrap=True)

    rep.section("The question rule on the start's replies")
    nc = no_call_turns(sampled, name_)
    by = Counter((t["rule"]) for t in nc)
    marked = sum(t["rule"] == E.QUESTION and E.ends_in_question_mark(t["text"]) for t in nc)
    rep.kv("no-call turns", f"{len(nc)}: {by[E.QUESTION]} questions ({marked} end in ?), "
           f"{by[E.FINAL]} final", wrap=True)
    rows = [[text.encode("unicode_escape").decode(), "yes" if before else "no",
             E.turn_kind(R.strip_stop(text), None, not before), reader]
            for text, before, reader in EDGE_CASES]
    rep.table(["edge case (plan §3d)", "before", "rule", "a reader"], rows)
    rep.note("rule: v4 (D25), after the stop token is stripped: a question before any "
             "change if it ends in '?' (or a full-width one) once trailing * _ ` \" ' ) ] "
             "are stripped, or its last sentence says please provide, specify, confirm, tell "
             "or let me know; not when that sentence is a closing offer (anything else, "
             "any other requests or questions, assist or help you further, how (else) "
             "can I help or assist, does this (all) make sense).", wrap=True)
    sample = label_sample(nc)
    drawn = sample_text(len(sample), len(nc))
    to_label = out_dir / f"{name_}-replies-to-label.jsonl"
    with open(to_label, "w") as f:
        for t in sample:
            f.write(json.dumps({"key": t["key"], "kind": t["kind"], "text": t["text"],
                                "sha256": t["sha256"], "drawn": drawn, "label": None}) + "\n")
    lab_path = out_dir / f"{name_}-question-labels.jsonl"
    rep.kv("replies to label", drawn, wrap=True)
    _where(rep, to_label.name)
    if lab_path.exists():
        labels_, how = read_labels(lab_path)
        c = confusion(nc, labels_)
        rows = [[f"rule: {rule}", c.get((rule, "question"), 0), c.get((rule, "final"), 0)]
                for rule in (E.QUESTION, E.FINAL)]
        rep.table(["", "labelled question", "labelled final"], rows)
        rep.kv("labels matching their reply", f"{sum(c.values())} of {len(labels_)}")
        prec, rec = rates(c)
        unstratified = bool(how) and all(h.endswith(", unstratified") for h in how)
        rep.kv("rule's precision", f"{prec:.1f}%")
        rep.kv("rule's recall", f"{rec:.1f}%" if unstratified else "- (stratified sample)")
        for h in how:
            rep.note(f"labelled sample: {h}", wrap=True)
        c0 = confusion(under_v0(nc), labels_)
        agree0 = c0.get((E.QUESTION, "question"), 0) + c0.get((E.FINAL, "final"), 0)
        agree = c.get((E.QUESTION, "question"), 0) + c.get((E.FINAL, "final"), 0)
        rep.kv("agrees with the labels", f"{agree} of {sum(c.values())}; rule v0 "
               f"(before D25) {agree0} of {sum(c0.values())}", wrap=True)
        rep.note("precision: labelled questions among the rule's questions. recall: the "
                 "rule's questions among labelled questions, read only from an "
                 "unstratified sample.", wrap=True)
    else:
        rep.kv("confusion table", "waiting for the labels")
        _where(rep, lab_path.name)

    rep.section("Kill rules (plan §3i)")
    outside, kill = kill_verdict(fam_success, second_share)
    rep.kv("families under 5% or over 90%",
           f"{len(outside)} of {len(fam_success)}" + (f" ({', '.join(outside)})" if outside
                                                      else ""), wrap=True)
    rep.kv("  kills at", f"{KILL_FAMILIES} or more")
    rep.kv("a second well-formed turn", f"{second_share:.1f}% of all (kills under "
           f"{SECOND_TURN_SHARE:g}%)", wrap=True)
    rep.kv("K0 reading", "KILL: redesign before spending" if kill else "pass", wrap=True)
    rep.kv("rules that kill", ", ".join(killing_rules(outside, second_share)) or "none",
           wrap=True)
    if quick:
        rep.note("On 0.5B this reading checks the pipeline only; the kill test is the "
                 "1.5B run.", wrap=True)

    rep.section("Time")
    for name, ro in runs.items():
        rows_n = sum(b[1] for b in ro.turn_batches)
        rep.kv(f"{name}: wall", f"{ro.seconds:.0f} s, {len(ro.runs)} episodes, "
               f"{rows_n} turns", wrap=True)
        rep.kv("  per episode", f"{ro.seconds / len(ro.runs):.2f} s")
        rep.kv("  per turn (one row)", f"{ro.seconds / rows_n:.2f} s")
        rep.kv("  batches", f"{len(ro.turn_batches)}, {rows_n / len(ro.turn_batches):.1f} "
               "rows each on average", wrap=True)
    rep.close()
    return 0
