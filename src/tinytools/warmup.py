"""Post 11's warm-up SFT (WU): teach the clean search-then-act move before RL.

K0 to K0e read KILL: the cold model fills an id slot with a name and asks the user for
the id, even when an error names the search tool. A short supervised **warm-up** on
scripted clean episodes teaches the move: look the record up, act on the id the search
returned, say it's done. (The post calls this a "warm-up SFT": ToolRL's "cold start"
means RL from no SFT at all.)

**The warm-up split** (:func:`generate`): its own records, ids and seed, so no record, id
or exact request appears in train, dev or test (:func:`checks` says so):

* records: documents ``"<place> <project> <type>"``, contacts and events made from
  :data:`WARM_PLACES`, :data:`WARM_PROJECTS`, :data:`WARM_FIRST`, :data:`WARM_LAST`,
  :data:`WARM_EVENTS`, words no fixed record, train task or dev/test record uses
  (:func:`check_warm_words`);
* requests: post 11's own templates (:mod:`tinytools.workflows`), so only the words are
  new; ids "wf-warmup-NNNN", generator seed :data:`WARM_SEED`;
* tools: the ID-keyed set, plain errors, random ids per world (:mod:`tinytools.idtasks`);
  a world whose target id is some dev or test task's target id is redrawn;
* episodes: the oracle's clean path, look up (exactly one match), act on the id, a short
  final message. No injected failure, no F5 ask, no twin. Families are selectable
  (:data:`FAMILY_KINDS`); the first run is F1 + F2, so in K0f F3 and F4 read transfer.

**Training** (:func:`run`): a LoRA on Qwen2.5-1.5B-Instruct with post 9's settings where
they apply (rank 16, alpha 32, q k v o gate up down, AdamW 2e-4, cosine with 3% warmup,
float32 LoRA), the loss on assistant tokens only (:mod:`tinytools.eptrain`, T2m). The
episodes are rendered as the rollout renders them (:func:`episode_runs`: the oracle
played through :func:`eprun.rollout` by a scripted sampler), so training sees the ids
K0f's model will see. Checkpoints are saved at several doses (optimizer steps) of one
run, so a dose is a snapshot under one schedule, not its own run.

**The mix** (:data:`MIXES`, WU2). ``clean`` is the split above. ``askretry`` keeps the
families and the total, and makes about 10% of the episodes **ask** episodes and 10%
**retry** episodes (:func:`mix_counts`), the rest clean:

* ask (:func:`_ask_candidate`): an F2 request whose first name matches two or three
  warm-up contacts; the oracle searches, asks a short question naming them
  (:data:`ASK_QUESTIONS`, none of F5's wording), the simulated user names the pick
  (F5's mechanism unchanged: ``ask_needed`` and :func:`episodes.user_reply`), the update
  goes to that contact's id, a final message. The checker scores it as it scores F5 ask
  (a question after a search listing two or more contacts). Only F2 gets ask episodes:
  that rule reads ``search_contacts`` results, so a document ask would need a new
  checker rule (:data:`ASK_KINDS`);
* retry: one match; the task carries K0's injected failure (``inject``,
  :data:`episodes.ERROR_SEEN`, the episode's rule), so the first act call fails, the
  oracle makes the same call again (:func:`idtasks.oracle_turns`), it succeeds, a final
  message reports the change. Spread evenly over the kinds.

``askretry5`` (WU3; K0g's F5-ask asked 3 of 40, none after a search) moves asking onto
F5's own shape. Same total; F1 and the retry spread as in askretry; F2's 32 ask and 32
of its clean episodes become F5 episodes (:data:`F5_TWIN_SHARE`, :data:`F5_FROM`), so
224 clean F1/F2, 32 F5 twin, 32 F5 ask, 32 retry:

* F5 twin and F5 ask come in pairs (:func:`_f5_pair`, :func:`workflows._pool_f5_pairs`'
  draw from the warm-up lists): one share template and first name; the ask's search
  finds 2-3 contacts with it, the twin's one. Each shares a document of its own named in
  full in the request (a warm-up title), so ``share_document`` takes it by title and no
  episode calls ``search_documents`` before a share (the held-out dependency; the checks
  count it). The ask asks in :data:`SHARE_QUESTIONS` (none of F5's wording), the user's
  reply is F5's ("I meant <full name>."), the finals are F5's oracle's. The checker
  scores them as it scores F5 (ask after a contact search listing two or more, before
  any share; the twin never asks).
* The user's pick is balanced over the list's positions (:func:`balance_picks`): the
  pair draws a pick as F5 does, then the ask episodes, in the order the run's
  stratified plan first trains on them (:data:`PICK_ORDER_SEED`), take positions in
  turn per list size (2 listed: first/second; 3 listed: thirds), each the position used
  least so far (:func:`balanced_positions`). Drawn freely the pick was first listed in
  19 of 32, and 3 of dose 5's 4, a "share with the first listed" shortcut.
* F5 is a warm-up family for this mix (:func:`warm_families`), but it has no retry
  episode, so the cross reads three rows: warm-up (F1, F2: retry episodes) / F5
  (in-family asking) / unseen (F3, F4); and, under them, F3, F4 and F5 together (no
  retry trained: askretry's unseen row, so K0g and K0h read the same injected tasks).
  F3, F4 and H1-H4 stay unseen.
* F2 has fewer episodes than in askretry (96 in the split, 160 there; 12 by dose 5,
  20 there): K0g vs K0h on F2 is confounded with F2's dose (:func:`family_seen`; the
  capture's Setup prints it).

``firstmove`` (WU4; every warm-up so far switched asking off after the search, and the
cold model searches first only ~1%) teaches only the first move: the clean split's 320
episodes (:func:`generate`, record for record), each rendered as the rollout renders it
and then cut after the first assistant turn (:func:`first_move_runs`): system and tools,
the user's request, the assistant's search call ending ``<|im_end|>``. No tool result, no
act, no final message; that one turn is the only scored one. Everything after the search
in a dose check, K0 or the after-the-search probe is the cold model's behaviour plus
whatever the first-call training shifted. The families read "warm" are F1 and F2 for the
first move only: the act after the search is trained in no family.

Training masks the user's reply and the tool results (observations) and scores the
question, like every assistant turn (:mod:`tinytools.eptrain`).

**The order** (:func:`train_plan`): the clean mix keeps post 9's shuffled epochs
(:func:`plan`), so its runs reproduce; firstmove (one shape) takes the same order, so
each dose trained on the clean run's episodes, cut. A mix draws each step's episodes by shape
(:func:`stratified_plan`), so every dose trained on the split's shares: askretry's dose 5
saw 32 clean, 4 ask and 4 retry episodes (:func:`seen_counts`, printed per dose);
askretry5's 28 clean F1/F2, 4 F5 twin (clean shape, spread over the kinds), 4 F5 ask
and 4 retry.

**Dose check** (:func:`dose_row`): at each checkpoint, K0d's 50 dev tasks, one greedy
episode each, ID keys, plain errors, K0's injected failures; per family success, search
first and act id "right" (:func:`idtasks.act_use`); asking on F5 and what follows the
injected failure (:func:`idtasks.ask_retry`). Dose 0 is the cold model, the control row.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import episodes as E
from . import eprun as R
from . import idtasks as IT
from . import tasks, tools
from . import workflows as wf

WARM_SEED = 101  # the generator seed (dev, test and train use workflows.DEFAULT_SEED, 0)
SPLIT = "warmup"
FAMILY_KINDS = {"F1": ("F1 rename", "F1 delete"), "F2": ("F2",), "F3": ("F3",), "F4": ("F4",)}
DEFAULT_FAMILIES = ("F1", "F2")
PER_FAMILY = 160  # 320 episodes for F1 + F2 ("a few hundred")
DOSES = (25, 50, 100, 200)  # optimizer steps
BATCH_ROWS = 8  # episodes per optimizer step (post 9: 16 rows; a warm-up needs fewer)
TOKEN_BUDGET = 1100  # tokens per micro-batch: train.micro_batches packs a step's episodes
# up to this many tokens (usually one episode, sometimes two short ones); 1.5B in float32
# on MPS ran out of memory at 4,096 (post 9: 8,192 on the GPU). The step's loss doesn't
# depend on the packing (summed, then divided by the step's assistant tokens).
TURN_TOKENS = 512
PICK_ORDER_SEED = 1  # askretry5's picks are balanced in the order this run seed's
# stratified plan first trains on the ask episodes (the warm-up runs' seed, run()'s default)

CLEAN, ASK, RETRY = "clean", "ask", "retry"  # an episode's shape
SHAPES = (CLEAN, ASK, RETRY)
FIRSTMOVE = "firstmove"  # WU4: the clean split, each episode cut after the search call
MIXES = {"clean": {}, "askretry": {ASK: 0.10, RETRY: 0.10},  # shares of all episodes
         "askretry5": {ASK: 0.10, RETRY: 0.10}, FIRSTMOVE: {}}
DEFAULT_MIX = "clean"
ASK_KINDS = ("F2",)  # askretry's: the checker's ask rule reads search_contacts results
# askretry5 (WU3): F5-shaped episodes. F5 twins take this share of all episodes (clean
# shape), and the ask share goes to F5 ask instead of F2; both come out of F5_FROM's
# clean episodes, so F1's counts and the retry spread are askretry's (module doc).
F5_TWIN_SHARE = {"askretry5": 0.10}
F5_FROM = "F2"  # the contact-search family whose clean episodes the F5 ones replace
F5_KINDS = (wf.TWIN, wf.ASK)
K0G_DOSE = 5  # askretry's dose for K0g, fixed before K0g reads anything (decided 2026-12-08)
K0_READING = {"askretry": "K0g", "askretry5": "K0h", FIRSTMOVE: "K0i"}  # reads dose 5
# The ask episode's question: names the matches, ends in "?", none of F5's wording.
ASK_QUESTIONS = (
    "There are {n} contacts called {first}: {names}. Which of them should I update?",
    "{first} could be {either}. Who do you mean?",
    "I see more than one {first} in your contacts ({names}). Which one is it?",
    "Your contacts have {n} people named {first}: {names}. Whose details should I change?",
)
# askretry5's F5-ask question: ASK_QUESTIONS adapted to sharing (F5's own oracle asks
# "I found {n} contacts named {first}: ... Which one did you mean?"; none of that here).
SHARE_QUESTIONS = (
    "There are {n} contacts called {first}: {names}. Which of them should I share it with?",
    "{first} could be {either}. Who do you mean?",
    "I see more than one {first} in your contacts ({names}). Which one is it?",
    "Your contacts have {n} people named {first}: {names}. Who should get access?",
)


def has_f5(mix: str) -> bool:
    """Whether ``mix`` has F5-shaped episodes (twin and ask). Pure."""
    return mix in F5_TWIN_SHARE


def first_move_only(mix: str) -> bool:
    """Whether ``mix`` trains only the first assistant turn (firstmove). Pure."""
    return mix == FIRSTMOVE


def has_retry(mix: str) -> bool:
    """Whether ``mix`` has retry episodes (shows K0's injected failure). Pure."""
    return RETRY in MIXES.get(mix, {})


FIRSTMOVE_NOTE = ("The firstmove warm-up shows only the first call (the request, then the "
                  "search call): its F1 and F2 episodes are cut there, so F1 and F2 are "
                  "warm-up families for the first move only. The act after the search, the "
                  "final message, asking and retrying are trained in no family: everything "
                  "after the search is the cold model's behaviour plus whatever the "
                  "first-call training shifted.")


def warm_families(families: tuple[str, ...], mix: str) -> tuple[str, ...]:
    """The families a run's episodes cover: ``families``, plus F5 for a mix with F5
    episodes. The one place that decides it: the dose table, K0
    (:func:`milestone11.warmup_families`) and ``--from-episodes``
    (:func:`milestone11.run_split`) all read it; the cross then splits F5 out
    (:func:`milestone11.cross_groups`). Pure."""
    return tuple(families) + (("F5",) if has_f5(mix) and "F5" not in families else ())


NUMBER_WORDS = {2: "two", 3: "three"}

WARM_PLACES = ["Alder", "Basalt", "Copper", "Dune", "Estuary", "Fernwood", "Glacier", "Heron",
               "Iris", "Jasper", "Kestrel", "Lagoon", "Marble", "Nimbus", "Oakridge",
               "Prairie", "Quartz", "Raven", "Sable", "Tundra"]
WARM_PROJECTS = ["overhaul", "refit", "handoff", "spinout", "buildout", "transition",
                 "integration", "retooling"]
WARM_FIRST = ["Agathe", "Benedikt", "Cosima", "Dagny", "Eero", "Fenna", "Gunnar", "Hiroko",
              "Ilse", "Jarek", "Kalinda", "Leopold", "Marit", "Nuno", "Oskar", "Petra",
              "Rasmus", "Sigrid", "Teodor", "Ursula", "Vidar", "Wilhelmina", "Ximena",
              "Yoshiro", "Zofia"]
WARM_LAST = ["Achterberg", "Bergstrom", "Ciobanu", "Dahlberg", "Ekdahl", "Fonseca", "Grieve",
             "Holmberg", "Iversen", "Jovanovic", "Kaminski", "Ljungberg", "Moreau", "Nyberg",
             "Ostrowski", "Pellegrini", "Rasmussen", "Sandoval", "Tamura", "Ueda", "Vasquez",
             "Wexler", "Yamada", "Zielinski"]
WARM_EVENTS = {"Kayak lesson": ["kayak"], "Gallery opening": ["gallery"],
               "Cooking class": ["cooking"], "Archery practice": ["archery"],
               "Glassblowing demo": ["glassblowing"], "Orchestra rehearsal": ["orchestra"],
               "Falconry show": ["falconry"], "Fencing bout": ["fencing"],
               "Tango workshop": ["tango"], "Beekeeping talk": ["beekeeping"]}


# -- the split -------------------------------------------------------------------------------


def taken_words() -> set[str]:
    """Every word a fixed record, a train task's names, or a dev/test own list uses."""
    out: set[str] = set()
    for d in tools.documents():
        out |= tools.words(d["title"])
    for e in tools.calendar():
        out |= tools.words(e["title"])
    for c in tools.contacts():
        out |= tools.words(c["name"])
    for ws in (wf.NEW_FIRST, wf.NEW_LAST, wf.OWN_PLACES, wf.OWN_PROJECTS, wf.OWN_FIRST,
               wf.OWN_LAST, wf.NEW_DOC_TITLES, wf.F4_TITLES):
        for w in ws:
            out |= tools.words(w)
    for t, names in wf.OWN_EVENTS.items():
        out |= tools.words(t)
        for n in names:
            out |= tools.words(n)
    return out


def check_warm_words() -> None:
    """Raise unless every warm-up place, project, name and event short name is a word
    nothing else uses (:func:`taken_words`), the lists don't share words, and each event
    short name is a strict part of its title."""
    taken = taken_words()
    seen: set[str] = set()
    names = [n for ns in WARM_EVENTS.values() for n in ns]
    for w in WARM_PLACES + WARM_PROJECTS + WARM_FIRST + WARM_LAST + names:
        for k in tools.words(w):
            if k in taken or k in seen:
                raise ValueError(f"warm-up word {w!r} is not new")
            seen.add(k)
    for title, ns in WARM_EVENTS.items():
        for n in ns:
            if not tools.words(n, drop_stopwords=True) < tools.words(title, drop_stopwords=True):
                raise ValueError(f"{n!r} is not a strict part of {title!r}")


def _doc(rng: random.Random) -> dict:
    title = f"{rng.choice(WARM_PLACES)} {rng.choice(WARM_PROJECTS)} {rng.choice(wf.OWN_TYPES)}"
    day = tools.now().date() - dt.timedelta(rng.randint(1, 60))
    return {"id": "doc-101", "title": title, "updated": day.isoformat()}


def _person(rng: random.Random) -> dict:
    return wf._contact(0, rng.choice(WARM_FIRST), rng.choice(WARM_LAST), rng)


def _event(rng: random.Random) -> tuple[str, dict]:
    title = rng.choice(sorted(WARM_EVENTS))
    name = rng.choice(WARM_EVENTS[title])
    day = tools.now().date() + dt.timedelta(rng.randint(1, 42))
    start = rng.choice([t for t in tasks.TIMES_24 if "08:00" <= t <= "19:00"])
    return name, {"id": "evt-101", "date": day.isoformat(), "start_time": start,
                  "duration_minutes": rng.choice([30, 45, 60, 90]), "title": title,
                  "attendees": []}


def _candidate(kind: str, rng: random.Random) -> wf.Cand | None:
    """One warm-up candidate of ``kind`` with its own record (workflows' templates)."""
    if kind in ("F1 rename", "F1 delete"):
        doc = _doc(rng)
        phrase = rng.choice(wf.title_spans(doc["title"]))
        tpls = wf.RENAME if kind == "F1 rename" else wf.DELETE
        i = rng.randrange(len(tpls))
        new = rng.choice(wf._new_titles(doc["title"])) if kind == "F1 rename" else None
        s = {"phrase": phrase} | ({"new": new} if new else {})
        hidden = {"title": doc["title"]} | ({"new_title": new} if new else {})
        tag = "rename" if new else "delete"
        return wf.Cand(kind, f"wf-{tag}-{i}", s, tpls[i].format(**s), hidden,
                       extra_documents=(doc,))
    if kind == "F2":
        f = rng.choice(list(wf.UPDATE_CONTACT))
        i = rng.randrange(len(wf.UPDATE_CONTACT[f]))
        person = _person(rng)
        first = person["name"].split()[0]
        value = wf._new_value(f, first, person, rng)
        if value is None:
            return None
        s = {"first": first, "field": f, "value": value}
        return wf.Cand("F2", f"wf-update-{f}-{i}", s,
                       wf.UPDATE_CONTACT[f][i].format(first=first, value=value),
                       {"contact": person["name"], "field": f, "value": value},
                       extra_contacts=(person,))
    if kind == "F3":
        phrase, e = _event(rng)
        mins, amount = rng.choice(wf.SHIFTS)
        return wf._shift_cand(rng.randrange(len(wf.SHIFT_LATER)), rng.random() < 0.5, phrase,
                              e, mins, amount, True)
    if kind == "F4":
        i = rng.randrange(len(wf.BOOK_WITH))
        person = _person(rng)
        first = person["name"].split()[0]
        when, day = rng.choice(wf._whens())
        s = {"title": rng.choice(wf.F4_TITLES), "first": first, "when": when,
             "time": rng.choice(tasks.TIMES_24), "dur": rng.choice([15, 20, 30, 45, 60, 90])}
        return wf.Cand("F4", f"wf-book-with-{i}", s, wf.BOOK_WITH[i].format(**s),
                       {"title": s["title"], "date": day.isoformat(), "start_time": s["time"],
                        "duration": s["dur"], "contact": person["name"]},
                       extra_contacts=(person,))
    raise ValueError(f"no warm-up kind {kind!r}")


def kind_counts(families: tuple[str, ...], per_family: int) -> dict[str, int]:
    """Episodes per kind: ``per_family`` per family, split evenly over its kinds (the
    first kind takes any remainder). Pure."""
    out = {}
    for fam in families:
        kinds = FAMILY_KINDS[fam]
        n, extra = divmod(per_family, len(kinds))
        for i, k in enumerate(kinds):
            out[k] = n + (i < extra)
    return out


def _or(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def ask_question(first: str, matches: list[str], i: int,
                 templates: tuple[str, ...] = ASK_QUESTIONS) -> str:
    """Template ``i`` of ``templates`` (:data:`ASK_QUESTIONS`, or
    :data:`SHARE_QUESTIONS`) for ``matches`` (full names). Pure."""
    return templates[i].format(n=NUMBER_WORDS[len(matches)], first=first,
                               names=wf._and(matches), either=_or(matches))


def _f5_pair(rng: random.Random) -> tuple[tuple[wf.Cand, str], wf.Cand]:
    """((F5 ask, its question), F5 twin) from the warm-up lists, drawn as
    :func:`workflows._pool_f5_pairs` draws them: one share template and first name, two
    or three contacts sharing it for the ask, one more for the twin, the pick hidden as
    F5 hides it. Each shares a document of its own (:func:`_doc`: a warm-up title, named
    in full in the request, so the share takes it by title and no search_documents
    comes first)."""
    i = rng.randrange(len(wf.SHARE_ASK))
    first = rng.choice(WARM_FIRST)
    d_ask, d_twin = _doc(rng), _doc(rng)
    while d_twin["title"] == d_ask["title"]:
        d_twin = _doc(rng)
    hits = rng.choice([2, 3])
    lasts = rng.sample(WARM_LAST, hits + 1)
    crowd = [wf._contact(j, first, last, rng) for j, last in enumerate(lasts[:hits])]
    choice = rng.randrange(hits)
    twin = wf._contact(0, first, lasts[hits], rng)
    q = rng.randrange(len(SHARE_QUESTIONS))
    pair = []
    for kind, doc, extra, who in ((wf.ASK, d_ask, crowd, crowd[choice]["name"]),
                                  (wf.TWIN, d_twin, [twin], twin["name"])):
        s = {"first": first, "title": doc["title"]}
        pair.append(wf.Cand(kind, f"wf-share-ask-{i}", s, wf.SHARE_ASK[i].format(**s),
                            {"title": doc["title"], "contact": who,
                             "matches": [c["name"] for c in extra]}, tuple(extra),
                            extra_documents=(doc,)))
    question = ask_question(first, [c["name"] for c in crowd], q, SHARE_QUESTIONS)
    return (pair[0], question), pair[1]


def _ask_candidate(rng: random.Random) -> tuple[wf.Cand, str] | None:
    """An F2 request whose first name two or three warm-up contacts share (F5's crowd,
    :func:`workflows._pool_f5_pairs`, from the warm-up lists), the pick hidden as F5
    hides it, and the question the oracle asks."""
    f = rng.choice(list(wf.UPDATE_CONTACT))
    i = rng.randrange(len(wf.UPDATE_CONTACT[f]))
    first = rng.choice(WARM_FIRST)
    hits = rng.choice([2, 3])
    crowd = [wf._contact(j, first, last, rng)
             for j, last in enumerate(rng.sample(WARM_LAST, hits))]
    person = crowd[rng.randrange(hits)]
    value = wf._new_value(f, first, person, rng)
    q = rng.randrange(len(ASK_QUESTIONS))
    if value is None:
        return None
    s = {"first": first, "field": f, "value": value}
    matches = [c["name"] for c in crowd]
    c = wf.Cand("F2", f"wf-update-{f}-{i}", s,
                wf.UPDATE_CONTACT[f][i].format(first=first, value=value),
                {"contact": person["name"], "field": f, "value": value, "matches": matches},
                extra_contacts=tuple(crowd))
    return c, ask_question(first, matches, q)


def mix_counts(families: tuple[str, ...], per_family: int, mix: str = DEFAULT_MIX
               ) -> dict[str, dict[str, int]]:
    """{kind: {shape: episodes}}: :func:`kind_counts` per kind, of which each shape in
    ``mix`` takes its share of the total (rounded half up), spread evenly over the kinds
    that can carry it (ask: :data:`ASK_KINDS`; the first kinds take any remainder); the
    rest are clean. A mix with F5 episodes (:data:`F5_TWIN_SHARE`) adds the kinds "F5
    twin" (clean, its share of the total) and "F5 ask" (the ask share), both taken from
    :data:`F5_FROM`'s clean episodes; retry stays on ``families``' kinds. Pure."""
    kinds = kind_counts(families, per_family)
    total = sum(kinds.values())
    out = {k: {CLEAN: n, ASK: 0, RETRY: 0} for k, n in kinds.items()}
    f5 = has_f5(mix)
    if f5:
        if F5_FROM not in out:
            raise ValueError(f"{mix}: its F5 episodes come out of {F5_FROM}'s; "
                             f"{families} has none")
        twins = int(F5_TWIN_SHARE[mix] * total + 0.5)
        out[wf.TWIN] = {CLEAN: twins, ASK: 0, RETRY: 0}
        out[wf.ASK] = {CLEAN: 0, ASK: 0, RETRY: 0}
        out[F5_FROM][CLEAN] -= twins
    for shape, share in MIXES[mix].items():
        n = int(share * total + 0.5)
        if shape == ASK:
            pool = [wf.ASK] if f5 else [k for k in kinds if k in ASK_KINDS]
        else:
            pool = list(kinds)
        if n and not pool:
            raise ValueError(f"no kind in {families} can carry {shape} episodes")
        each, extra = divmod(n, len(pool)) if pool else (0, 0)
        for i, k in enumerate(pool):
            out[k][shape] += each + (i < extra)
            out[F5_FROM if k == wf.ASK else k][CLEAN] -= each + (i < extra)
    if any(v < 0 for by in out.values() for v in by.values()):
        raise ValueError(f"{mix}: more ask and retry episodes than a kind has")
    return out


def shape_of(t: dict) -> str:
    """A warm-up task's shape (the clean split's records carry none: clean)."""
    return t.get("warmup_shape", CLEAN)


def mix_of(warm: list[dict]) -> str:
    """The mix a warm-up split was drawn for (:func:`generate_mix` writes it on every
    task; the clean split's records carry none: clean). Raises on a split mixing mixes."""
    got = {t.get("warmup_mix", DEFAULT_MIX) for t in warm}
    if len(got) > 1:
        raise ValueError(f"a warm-up split from several mixes: {sorted(got)}")
    return got.pop() if got else DEFAULT_MIX


def _clean(t: dict) -> dict:
    """A workflow record as a clean warm-up task: no injected failure, the oracle path."""
    t["inject"], t["error"] = False, None
    t["oracle"] = wf.oracle_turns(t)
    t["min_calls"] = len(t["chain"])
    t["oracle_turns"] = len(t["oracle"])
    return t


def reseed(t: dict, avoid: set[str]) -> dict:
    """Redraw an ID-keyed task's world (salted ``id_seed``) until its target id is not in
    ``avoid``. Deterministic."""
    k = 0
    while t["hidden"]["id"] in avoid:
        k += 1
        t["id_seed"] = t["id_seed"].split("#")[0] + f"#{k}"
        t["hidden"]["id"] = IT.target(t, E.initial_state(t))["id"]
        t["oracle"] = oracle_turns(t)
    return t


def oracle_turns(t: dict) -> list[dict]:
    """:func:`idtasks.oracle_turns` (the retry included on an injected task), with the
    question after the search on an ask episode. Pure given ``hidden["id"]``."""
    o = IT.oracle_turns(t)
    if shape_of(t) == ASK and t["kind"] != wf.ASK:  # F5 ask: its K0 path has the question
        o.insert(1, {"text": t["question"], "calls": []})
    return o


def eval_target_ids(splits: dict[str, list[dict]]) -> set[str]:
    """Every target id dev and test's training kinds get under ID keys (K0d's included)."""
    return {IT.convert(t)["hidden"]["id"] for s in ("dev", "test") for t in splits[s]
            if t["kind"] in IT.KINDS}


def generate(families: tuple[str, ...] = DEFAULT_FAMILIES, per_family: int = PER_FAMILY,
             seed: int = WARM_SEED, avoid: set[str] | None = None,
             taken_requests: set[str] | None = None) -> list[dict]:
    """The warm-up split: ID-keyed clean tasks of ``families`` (module doc), ids
    ``wf-warmup-NNNN`` in a seeded shuffled order. ``avoid``: target ids it must not use
    (:func:`eval_target_ids`); ``taken_requests``: request texts it must not repeat."""
    check_warm_words()
    seen = set(taken_requests or ())
    cands: list[wf.Cand] = []
    for kind, n in kind_counts(families, per_family).items():
        rng = random.Random(f"{seed}:warmup:pool:{kind}")
        got = 0
        tries = 0
        while got < n:
            tries += 1
            if tries > 100 * n + 1000:
                raise RuntimeError(f"warm-up pool too small: {kind}")
            c = _candidate(kind, rng)
            if c is None or c.request in seen:
                continue
            seen.add(c.request)
            cands.append(c)
            got += 1
    random.Random(f"{seed}:warmup:order").shuffle(cands)
    out = []
    for i, c in enumerate(cands):
        t = IT.convert(_clean(wf._record(SPLIT, i, c, seed)), seed)
        out.append(reseed(t, avoid or set()))
    return out


def _shaped(t: dict, shape: str, question: str | None, seed: int, avoid: set[str],
            mix: str) -> dict:
    """A workflow record as a warm-up task of ``shape`` in ``mix``, ID-keyed (module
    doc)."""
    t = _clean(t)
    if shape == RETRY:  # K0's injected failure, as workflows._finish sets it
        t["inject"], t["error"] = True, E.ERROR_SEEN
        t["oracle"] = wf.oracle_turns(t)
    elif shape == ASK:
        t["ask_needed"], t["question"] = True, question
        if t["kind"] == wf.ASK:  # F5's oracle asked in F5's wording: ask in ours instead
            t["oracle"][1] = {"text": question, "calls": []}
    t["warmup_shape"], t["warmup_mix"] = shape, mix
    t = IT.convert(t, seed)
    t["oracle"] = oracle_turns(t)
    t["oracle_turns"] = len(t["oracle"])
    return reseed(t, avoid)


def generate_mix(mix: str = DEFAULT_MIX, families: tuple[str, ...] = DEFAULT_FAMILIES,
                 per_family: int = PER_FAMILY, seed: int = WARM_SEED,
                 avoid: set[str] | None = None,
                 taken_requests: set[str] | None = None) -> list[dict]:
    """The warm-up split with ``mix``'s shapes (:func:`mix_counts`); ``"clean"`` is
    :func:`generate`, record for record. Each kind's clean and retry requests come from
    the kind's clean pool (the first ``retry`` drawn become retry episodes), its ask
    requests from a pool of their own; the F5 kinds (askretry5) from F5 pairs
    (:func:`_f5_pair`, a stream of their own: an ask episode and its twin share a
    template and first name), each pair kept whole while both kinds still need one; one
    seeded shuffle; ids ``wf-warmup-NNNN``."""
    if mix == DEFAULT_MIX:
        return generate(families, per_family, seed, avoid, taken_requests)
    if first_move_only(mix):  # the clean split, record for record; the cut is in the ids
        out = generate(families, per_family, seed, avoid, taken_requests)
        for t in out:
            t["warmup_mix"] = mix
        return out
    check_warm_words()
    seen = set(taken_requests or ())
    drawn: list[tuple[wf.Cand, str, str | None]] = []
    counts = mix_counts(families, per_family, mix)
    for kind, by in counts.items():
        if kind in F5_KINDS:
            continue
        rng = random.Random(f"{seed}:warmup:pool:{kind}")  # clean's stream: retry, clean
        ask_rng = random.Random(f"{seed}:warmup:pool:{kind}:ask")
        for shape in (RETRY, CLEAN, ASK):
            n, got, tries = by[shape], 0, 0
            while got < n:
                tries += 1
                if tries > 100 * n + 1000:
                    raise RuntimeError(f"warm-up pool too small: {kind} {shape}")
                cq = (_ask_candidate(ask_rng) if shape == ASK
                      else (_candidate(kind, rng), None))
                if cq is None or cq[0] is None or cq[0].request in seen:
                    continue
                seen.add(cq[0].request)
                drawn.append((cq[0], shape, cq[1]))
                got += 1
    if has_f5(mix):
        need_ask, need_twin = counts[wf.ASK][ASK], counts[wf.TWIN][CLEAN]
        rng = random.Random(f"{seed}:warmup:pool:F5")
        tries = 0
        while need_ask or need_twin:
            tries += 1
            if tries > 100 * (need_ask + need_twin) + 1000:
                raise RuntimeError("warm-up pool too small: F5")
            (ask, q), twin = _f5_pair(rng)
            take = ([(ask, ASK, q)] if need_ask else []) + \
                ([(twin, CLEAN, None)] if need_twin else [])
            if any(c.request in seen for c, _, _ in take):
                continue
            for c, shape, q_ in take:
                seen.add(c.request)
                drawn.append((c, shape, q_))
            need_ask -= bool(need_ask)
            need_twin -= bool(need_twin)
    random.Random(f"{seed}:warmup:order").shuffle(drawn)
    if has_f5(mix):
        drawn = balance_picks(drawn)
    return [_shaped(wf._record(SPLIT, i, c, seed), shape, q, seed, avoid or set(), mix)
            for i, (c, shape, q) in enumerate(drawn)]


def balanced_positions(sizes: list[int]) -> list[int]:
    """A pick position for each list of ``sizes`` (in the order training sees them):
    within each size the positions are taken as evenly as possible (none used twice
    more than another), and among those allowed, the position used least so far over
    all lists (ties: the earlier), so every prefix of the order mixes positions. Pure."""
    by: dict[int, list[int]] = {}
    used: Counter = Counter()
    out = []
    for h in sizes:
        c = by.setdefault(h, [0] * h)
        low = min(c)
        p = min((q for q in range(h) if c[q] == low), key=lambda q: (used[q], q))
        c[p] += 1
        used[p] += 1
        out.append(p)
    return out


def first_trained(steps: list[tuple[int, ...]], n: int) -> list[int]:
    """Rows 0..n-1 in the order ``steps`` first trains on them (a step's rows in its own
    order), any row never reached after, in index order. Pure."""
    seen = list(dict.fromkeys(i for rows in steps for i in rows))
    got = set(seen)
    return seen + [i for i in range(n) if i not in got]


def balance_picks(drawn: list[tuple[wf.Cand, str, str | None]],
                  seed: int = PICK_ORDER_SEED, batch_rows: int = BATCH_ROWS
                  ) -> list[tuple[wf.Cand, str, str | None]]:
    """``drawn`` (generate_mix's (candidate, shape, question) in the split's order) with
    each F5 ask's pick moved to :func:`balanced_positions`' position, the ask episodes
    taken in the order :func:`stratified_plan` (``seed``, one pass) first trains on
    them. The pick is one of the ask's ``matches``, listed by the search in that order;
    nothing else changes (the request and question name only the first name). Pure."""
    import dataclasses

    shapes = [s for _, s, _ in drawn]
    kinds = [c.kind for c, _, _ in drawn]
    steps = stratified_plan(shapes, seed, math.ceil(len(drawn) / batch_rows) + 1,
                            batch_rows, kinds)
    order = [i for i in first_trained(steps, len(drawn)) if kinds[i] == wf.ASK]
    pos = balanced_positions([len(drawn[i][0].hidden["matches"]) for i in order])
    out = list(drawn)
    for i, p in zip(order, pos, strict=True):
        c, s, q = out[i]
        out[i] = (dataclasses.replace(c, hidden={**c.hidden,
                                                 "contact": c.hidden["matches"][p]}), s, q)
    return out


def pick_counts(tasks_: list[dict]) -> dict[int, list[int]]:
    """{names listed: [F5 ask tasks with the pick at position 0, 1, ...]} (an episode
    seen twice counts twice). Pure."""
    out: dict[int, list[int]] = {}
    for t in tasks_:
        if t["kind"] != wf.ASK:
            continue
        h = len(t["hidden"]["matches"])
        out.setdefault(h, [0] * h)[IT.pick_position(t)] += 1
    return dict(sorted(out.items()))


POSITION_WORDS = ("first", "second", "third")


def pick_text(tasks_: list[dict]) -> str:
    """``"first 14, second 13, third 5 (2 listed: 9/8; 3 listed: 5/5/5)"``:
    :func:`pick_counts` as a line. Pure."""
    c = pick_counts(tasks_)
    if not c:
        return "-"
    width = max(c)
    tot = [sum(v[p] for v in c.values() if p < len(v)) for p in range(width)]
    return (", ".join(f"{POSITION_WORDS[p]} {n}" for p, n in enumerate(tot)) + " ("
            + "; ".join(f"{h} listed: " + "/".join(map(str, v)) for h, v in c.items())
            + ")")


# -- checks ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class WarmChecks:
    tasks: int
    kinds: dict
    shared_requests: int  # warm-up requests found in train, dev, test (must be 0)
    shared_words: int  # warm-up target records' words in any other split (must be 0)
    shared_ids: int  # warm-up target ids that are dev or test target ids (must be 0)
    one_match: int  # oracle searches that found exactly one record (must equal tasks - ask)
    oracle_ok: int  # oracle episodes the checker scores 1 (must equal tasks)
    injected: int  # tasks with the injected failure (must equal retry)
    ask: int = 0  # ask episodes
    retry: int = 0  # retry episodes
    ask_matches: dict = field(default_factory=dict)  # {records the ask search lists: tasks}
    retried: int = 0  # oracle episodes that make the failed call again
    asked: int = 0  # ask episodes whose oracle asks after the search (checker's rule)
    mix: str = DEFAULT_MIX  # the mix the split was drawn for (MIXES)
    shared_titles: int = 0  # warm-up document titles a train/dev/test title matches (0)
    doc_share: int = 0  # oracle episodes calling search_documents, then share_document (0)
    held_out: int = 0  # tasks of a held-out kind, H1-H4 (must be 0)
    by_kind: dict = field(default_factory=dict)  # {kind: {shape: tasks}} as drawn
    expected: dict | None = None  # mix_counts for the split's mix and size (None: no check)

    @property
    def ok(self) -> bool:
        """Every check passes, the split is not empty, each shape the mix draws
        (askretry: ask and retry; askretry5: those and the F5 twins) has at least one
        episode, and every kind holds the mix's counts per shape (``expected``)."""
        n = self.tasks
        drawn = {ASK: self.ask, RETRY: self.retry}
        twins_ok = not has_f5(self.mix) or self.by_kind.get(wf.TWIN, {}).get(CLEAN, 0) > 0
        return (n > 0 and self.mix in MIXES and all(drawn[k] > 0 for k in MIXES[self.mix])
                and twins_ok
                and self.shared_requests == self.shared_words == self.shared_ids == 0
                and self.shared_titles == self.doc_share == self.held_out == 0
                and (self.expected is None or self.by_kind == self.expected)
                and self.one_match == n - self.ask and self.oracle_ok == n
                and self.injected == self.retry == self.retried
                and sum(self.ask_matches.values()) == self.ask == self.asked
                and all(k >= 2 for k in self.ask_matches))


def warm_vocabulary() -> set[str]:
    """The warm-up lists' words (places, projects, names, event short names): what makes
    a warm-up record its own (type words like "plan" and event nouns like "lesson" are
    shared with other records on purpose)."""
    out: set[str] = set()
    for w in WARM_PLACES + WARM_PROJECTS + WARM_FIRST + WARM_LAST + [
            n for ns in WARM_EVENTS.values() for n in ns]:
        out |= tools.words(w)
    return out


def _record_words(t: dict) -> set[str]:
    out: set[str] = set()
    for d in t.get("extra_documents") or []:
        out |= tools.words(d["title"], drop_stopwords=True)
    for c in t.get("extra_contacts") or []:
        out |= tools.words(c["name"])
    for e in t.get("extra_events") or []:
        out |= tools.words(e["title"], drop_stopwords=True)
    return out


def documents_then_share(turns: list[E.Turn]) -> bool:
    """Whether an episode calls ``search_documents`` and later ``share_document`` (in the
    same turn or a later one): the held-out dependency (H1, H3) no warm-up episode may
    show. Pure."""
    searched = False
    for t in turns:
        for c in t.calls or []:
            name = c.get("name") if isinstance(c, dict) else None
            if name == "share_document" and searched:
                return True
            searched |= name == "search_documents"
    return False


def other_titles(splits: dict[str, list[dict]]) -> list[str]:
    """Every document title train, dev and test can use: the fixed workspace's and each
    task's own documents."""
    return ([d["title"] for d in tools.documents()]
            + [d["title"] for s in ("train", "dev", "test") for t in splits[s]
               for d in t.get("extra_documents") or []])


def shared_title_count(warm: list[dict], titles: list[str]) -> int:
    """Warm-up tasks with a document whose title is one of ``titles`` (the same words,
    :func:`tools._same_title`) or shares a warm-up list word with one. Pure."""
    same = {tools.words(x, drop_stopwords=True) for x in titles}
    title_words: set[str] = set()
    for x in titles:
        title_words |= tools.words(x)
    vocab = warm_vocabulary()
    return sum(any(tools.words(d["title"], drop_stopwords=True) in same
                   or tools.words(d["title"]) & vocab & title_words
                   for d in t.get("extra_documents") or [])
               for t in warm)


def by_kind_shape(warm: list[dict]) -> dict[str, dict[str, int]]:
    """{kind: {shape: tasks}} over :data:`SHAPES`, as :func:`mix_counts` writes it.
    Pure."""
    c = Counter((t["kind"], shape_of(t)) for t in warm)
    return {k: {s: c[k, s] for s in SHAPES} for k in dict.fromkeys(t["kind"] for t in warm)}


def expected_counts(warm: list[dict], mix: str) -> dict:
    """:func:`mix_counts` for ``mix`` at the split's size: the families its F1-F4 kinds
    come from, the size split evenly over them (``{"refused": ...}`` if the mix can't be
    drawn there)."""
    fams = tuple(f for f, ks in FAMILY_KINDS.items() if any(t["kind"] in ks for t in warm))
    if not fams or mix not in MIXES:
        return {"refused": f"no families or no mix {mix!r}"}
    try:
        return mix_counts(fams, len(warm) // len(fams), mix)
    except ValueError as e:
        return {"refused": str(e)}


def checks(warm: list[dict], splits: dict[str, list[dict]], eval_ids: set[str],
           mix: str | None = None) -> WarmChecks:
    """:class:`WarmChecks` against the other splits; ``mix``: the mix the split should
    be (default: the one its tasks were drawn for, :func:`mix_of`)."""
    mix = mix_of(warm) if mix is None else mix
    other = [t for s in ("train", "dev", "test") for t in splits[s]]
    requests = {t["request"] for t in other}
    other_words: set[str] = set()
    for t in other:
        other_words |= tools.words(t["request"]) | _record_words(t)
    vocab = warm_vocabulary()
    shared_words = sum(bool(_record_words(t) & vocab & other_words) for t in warm)
    one, ok, retried, asked, doc_share = 0, 0, 0, 0, 0
    matches: Counter = Counter()
    for t in warm:
        ep = E.replay(t, t["oracle"])
        first = ep.turns[0].results[0]
        hits = sum(len(v) for v in first.values() if isinstance(v, list))
        v = E.check(t, ep)
        if shape_of(t) == ASK:
            matches[hits] += 1
            asked += v.asked_after_search
        else:
            one += hits == 1
        ok += v.success
        retried += IT.after_injected(t, ep.turns) == IT.AFTER_SAME
        doc_share += documents_then_share(ep.turns)
    shapes = Counter(shape_of(t) for t in warm)
    return WarmChecks(len(warm), dict(Counter(t["kind"] for t in warm)),
                      sum(t["request"] in requests for t in warm), shared_words,
                      sum(t["hidden"]["id"] in eval_ids for t in warm), one, ok,
                      sum(bool(t["inject"]) for t in warm), shapes[ASK], shapes[RETRY],
                      dict(sorted(matches.items())), retried, asked, mix,
                      shared_title_count(warm, other_titles(splits)), doc_share,
                      sum(wf.KIND[t["kind"]].held_out for t in warm),
                      by_kind_shape(warm), expected_counts(warm, mix))


# -- episodes as token ids ---------------------------------------------------------------------


def episode_runs(tok, warm: list[dict], batch_size: int = 64,
                 turn_tokens: int = TURN_TOKENS) -> list[R.EpisodeRun]:
    """Each warm-up task's oracle episode as the rollout renders it (segments: the prompt,
    each assistant turn, each tool result), played by a scripted sampler; every one must
    score 1 and end with its final message."""
    smp = IT.scripted_sampler(tok, {t["id"]: t["oracle"] for t in warm})
    ro = R.rollout(tok, smp, smp.stop, warm, samples=1, seed=0, batch_size=batch_size,
                   turn_tokens=turn_tokens)
    for r in ro.runs:
        v = E.check(r.task, r.episode)
        if not v.success or r.episode.end_reason != E.END_FINAL:
            raise ValueError(f"{r.task['id']}: the oracle episode scored {v.label}")
    return ro.runs


def first_move_runs(runs: list[R.EpisodeRun]) -> list[R.EpisodeRun]:
    """Each run cut after its first assistant turn (firstmove): the prompt segment and
    that turn's ids (its ``<|im_end|>`` included), nothing after; the episode is kept as
    played, the turn records cut to the first. Raises unless a run starts prompt,
    assistant. Pure."""
    import dataclasses

    out = []
    for r in runs:
        roles = [s.role for s in r.segments[:2]]
        if roles != [R.PROMPT, R.ASSISTANT]:
            raise ValueError(f"{r.task['id']}: starts {roles}, not prompt, assistant")
        out.append(dataclasses.replace(r, segments=list(r.segments[:2]), turns=r.turns[:1]))
    return out


def first_move_ok(r: R.EpisodeRun, end_id: int) -> bool:
    """A firstmove row as it must be: prompt and one assistant segment, the segment
    ending ``end_id`` (``<|im_end|>``) and nowhere else, and that turn one call, the
    task's lookup (its chain's first tool). Pure."""
    if [s.role for s in r.segments] != [R.PROMPT, R.ASSISTANT]:
        return False
    ids = r.segments[1].ids
    if not ids or ids[-1] != end_id or end_id in ids[:-1]:
        return False
    calls = r.episode.turns[0].calls if r.episode.turns else None
    return (bool(calls) and len(calls) == 1 and isinstance(calls[0], dict)
            and calls[0].get("name") == r.task["chain"][0])


def first_move_text(n: int) -> str:
    """Setup's shapes line for firstmove (also the checkpoint's ``shapes``). Pure."""
    return (f"first move {n}: the clean split's episodes, each cut after the first "
            "assistant turn (request -> search call, only it scored)")


def data_sha256(runs: list[R.EpisodeRun]) -> str:
    """The checkpoint's ``data_sha256``: sha256 of every training row's token ids, in the
    split's order, as JSON (:func:`run` records it; ``warmup-example`` checks it). Pure."""
    return hashlib.sha256(json.dumps([r.ids for r in runs]).encode()).hexdigest()


# -- the dose check ---------------------------------------------------------------------------

LOOKUP_TOOLS = frozenset(k.chain[i] for k in wf.KINDS for i in range(len(k.chain) - 1))


def search_repeated(turns: list[E.Turn]) -> bool:
    """Whether an episode makes a lookup call (:data:`LOOKUP_TOOLS`) identical to an
    earlier one, name and arguments, in the same turn or a later one. Pure."""
    seen: set[str] = set()
    for t in turns:
        for c in t.calls or []:
            if not isinstance(c, dict) or c.get("name") not in LOOKUP_TOOLS:
                continue
            key = json.dumps([c.get("name"), c.get("arguments")], sort_keys=True)
            if key in seen:
                return True
            seen.add(key)
    return False



@dataclass(frozen=True)
class DoseRow:
    dose: int
    by_family: dict  # {family: (successes, tasks, search first, act right)}
    clean: tuple[int, int]
    injected: tuple[int, int]
    warm: tuple[int, int]  # warm-up families (with F5 warm: those with retry episodes)
    unseen: tuple[int, int]  # the families with no episode
    cross: tuple  # milestone11.cross_rows: its rows x (clean, injected, all)
    turns: float
    seconds: float
    asking: IT.AskRetry | None = None  # F5 asking and the injected failure (WU2)
    repeated: int = 0  # episodes repeating an identical lookup call (WU4)


def dose_summary(dose: int, tasks_: list[dict], turns_: list[list[E.Turn]],
                 verdicts: list[E.Verdict], families: tuple[str, ...],
                 seconds: float = 0.0) -> DoseRow:
    """One dose's row from its episodes. Pure."""
    from .milestone11 import cross_rows, warm_unseen

    warm, unseen = warm_unseen(families)
    by: dict[str, list[int]] = {}
    split = {"clean": [0, 0], "injected": [0, 0], "warm": [0, 0], "unseen": [0, 0]}
    for t, ts, v in zip(tasks_, turns_, verdicts, strict=True):
        u = IT.act_use(t, ts)
        row = by.setdefault(t["family"], [0, 0, 0, 0])
        row[0] += v.success
        row[1] += 1
        row[2] += u.first_is_search
        row[3] += u.use == IT.SHOWN_RIGHT
        for key in ("injected" if t["inject"] else "clean",
                    "warm" if t["family"] in warm
                    else "unseen" if t["family"] in unseen else None):
            if key is None:  # F5 with F5 warm: its own row of the cross
                continue
            split[key][0] += v.success
            split[key][1] += 1
    return DoseRow(dose, {f: tuple(v) for f, v in sorted(by.items())},
                   tuple(split["clean"]), tuple(split["injected"]), tuple(split["warm"]),
                   tuple(split["unseen"]),
                   tuple(cross_rows(tasks_, [v.success for v in verdicts], families)),
                   sum(len(x) for x in turns_) / max(1, len(turns_)),
                   seconds, IT.ask_retry(tasks_, turns_, verdicts),
                   sum(search_repeated(ts) for ts in turns_))


def dose_row(model, tok, dose: int, items: list[dict], families: tuple[str, ...],
             batch: int, turn_tokens: int = TURN_TOKENS) -> tuple[DoseRow, list]:
    """K0d's greedy check on ``items`` with ``model`` as it is now."""
    model.eval()
    smp = R.engine_sampler(model, tok, temperature=0.0, turn_tokens=turn_tokens)
    ro = R.rollout(tok, smp, smp.stop, items, samples=1, seed=0, batch_size=batch,
                   turn_tokens=turn_tokens)
    vs = [E.check(r.task, r.episode) for r in ro.runs]
    row = dose_summary(dose, [r.task for r in ro.runs], [r.episode.turns for r in ro.runs],
                       vs, families, ro.seconds)
    return row, ro.runs


# -- training -----------------------------------------------------------------------------------


def plan(n: int, seed: int, steps: int, batch_rows: int) -> list[tuple[int, ...]]:
    """``steps`` optimizer steps of ``batch_rows`` episodes each: post 9's shuffled
    epochs (:func:`train.plan_steps`), as many as needed, cut at ``steps``. Pure."""
    from . import train as T

    epochs = math.ceil(steps * batch_rows / n) + 1
    return [s.rows for s in T.plan_steps(n, seed, epochs, batch_rows)][:steps]


def shape_targets(counts: dict[str, int], k: int, batch_rows: int) -> dict[str, int]:
    """Episodes of each shape the first ``k`` steps hold under :func:`stratified_plan`:
    each shape but clean its share of ``k * batch_rows`` rounded half up (so never more
    than half an episode off its share), clean the rest. Pure."""
    n = sum(counts.values())
    out = {s: (2 * m * batch_rows * k + n) // (2 * n) for s, m in counts.items() if s != CLEAN}
    out[CLEAN] = k * batch_rows - sum(out.values())
    if out[CLEAN] < 0 or (out[CLEAN] and not counts.get(CLEAN)):
        raise ValueError(f"no stratified order for {counts} at {batch_rows} a step")
    return {s: out.get(s, 0) for s in counts}


def spread_pass(rows: list[int], kinds: list[str], rng: random.Random) -> list[int]:
    """``rows`` (episode indices) in an order that spreads their kinds evenly: each
    kind's rows shuffled, the i-th of a kind's c rows placed at (i + 1/2) / c of the
    pass, ties in a seeded order. Every row once. Pure given ``rng``."""
    by: dict[str, list[int]] = {}
    for i in rows:
        by.setdefault(kinds[i], []).append(i)
    keyed = []
    for k in sorted(by):
        mine = rng.sample(by[k], len(by[k]))
        keyed += [((2 * j + 1) / (2 * len(mine)), rng.random(), i) for j, i in enumerate(mine)]
    return [i for *_, i in sorted(keyed)]


def stratified_plan(shapes: list[str], seed: int, steps: int, batch_rows: int,
                    kinds: list[str] | None = None) -> list[tuple[int, ...]]:
    """``steps`` optimizer steps of ``batch_rows`` episodes (row indices into ``shapes``,
    each episode's shape) with the shapes spread evenly over the steps: step k takes
    :func:`shape_targets` (k) minus (k - 1) of each shape, so after any k steps the
    counts seen are the split's shares to within half an episode (clean: one). Within a
    shape, episodes come in seeded passes (every one once per pass), each pass spread
    evenly over the episodes' ``kinds`` (:func:`spread_pass`); each step's rows are then
    shuffled. Deterministic. Pure."""
    counts = Counter(shapes)
    kinds = kinds or [""] * len(shapes)
    pools = {s: [i for i, x in enumerate(shapes) if x == s] for s in counts}
    queue: dict[str, list[int]] = {s: [] for s in counts}
    rngs = {s: random.Random(f"{seed}:warmup:strata:{s}") for s in counts}
    order = random.Random(f"{seed}:warmup:strata:order")
    out, before = [], shape_targets(counts, 0, batch_rows)
    for k in range(1, steps + 1):
        now = shape_targets(counts, k, batch_rows)
        rows = []
        for s in sorted(counts):
            for _ in range(now[s] - before[s]):
                if not queue[s]:
                    queue[s] = spread_pass(pools[s], kinds, rngs[s])
                rows.append(queue[s].pop(0))
        order.shuffle(rows)
        out.append(tuple(rows))
        before = now
    return out


def train_plan(warm: list[dict], mix: str, seed: int, steps: int, batch_rows: int
               ) -> list[tuple[int, ...]]:
    """The run's steps: :func:`plan` for the clean mix (the order it always had), else
    :func:`stratified_plan` on the episodes' shapes and kinds. firstmove (one shape)
    takes the clean mix's order. Pure."""
    if mix in (DEFAULT_MIX, FIRSTMOVE):
        return plan(len(warm), seed, steps, batch_rows)
    return stratified_plan([shape_of(t) for t in warm], seed, steps, batch_rows,
                           [t["kind"] for t in warm])


def seen_counts(warm: list[dict], steps: list[tuple[int, ...]], dose: int) -> dict:
    """What the first ``dose`` steps trained on (an episode seen twice counts twice):
    {shape: episodes} over :data:`SHAPES`, and ``"by_kind"``: {kind: {shape: episodes}}.
    Pure."""
    by: dict[str, Counter] = {}
    for rows in steps[:dose]:
        for i in rows:
            by.setdefault(warm[i]["kind"], Counter())[shape_of(warm[i])] += 1
    out: dict = {s: sum(c[s] for c in by.values()) for s in SHAPES}
    out["by_kind"] = {k: {s: by[k][s] for s in SHAPES} for k in sorted(by)}
    return out


def seen_text(seen: dict) -> str:
    """``"clean 32, ask 4, retry 4 (F1 delete 9/0/1, ...)"``: :func:`seen_counts` as a
    line, per kind clean/ask/retry. Pure."""
    return (", ".join(f"{s} {seen[s]}" for s in SHAPES) + " ("
            + ", ".join(f"{k} " + "/".join(str(by[s]) for s in SHAPES)
                        for k, by in seen["by_kind"].items()) + ")")


def family_seen(warm: list[dict], steps: list[tuple[int, ...]], dose: int, family: str
                ) -> tuple[int, int]:
    """(``family``'s episodes in the split, those the first ``dose`` steps trained on,
    an episode seen twice counting twice). Pure."""
    fam = [wf.KIND[t["kind"]].family == family for t in warm]
    return sum(fam), sum(fam[i] for rows in steps[:dose] for i in rows)


def label(families: tuple[str, ...], seed: int, mix: str = DEFAULT_MIX,
          tag: str | None = None) -> str:
    """``F1F2-seed1``; another mix than clean adds its name: ``F1F2-askretry-seed1``; a
    tag (a separate run, e.g. ``low``) ends it: ``F1F2-askretry-seed1-low``. Pure."""
    return ("".join(families) + ("" if mix == DEFAULT_MIX else f"-{mix}") + f"-seed{seed}"
            + (f"-{tag}" if tag else ""))


def out_dir(root: Path, quick: bool, families: tuple[str, ...], seed: int,
            mix: str = DEFAULT_MIX, tag: str | None = None) -> Path:
    """The run's checkpoints: ``outputs/warmup[-quick]/<label>/dose-NNN/`` (the tag in
    the label, so a tagged run never writes over another run's dose)."""
    return (root / "outputs" / ("warmup-quick" if quick else "warmup")
            / label(families, seed, mix, tag))


def episodes_path(root: Path, quick: bool, families: tuple[str, ...], seed: int,
                  dose: int, mix: str = DEFAULT_MIX, tag: str | None = None) -> Path:
    """Where a dose check's episodes go (one row per episode, K0's format):
    ``outputs/warmup-[quick-]<label>-dose<D>-episodes.jsonl``."""
    return root / "outputs" / (f"warmup-{'quick-' if quick else ''}"
                               f"{label(families, seed, mix, tag)}-dose{dose}-episodes.jsonl")


EPISODES_NAME = re.compile(r"^warmup-(quick-)?(.+)-dose(\d+)-episodes\.jsonl$")


def episodes_meta(path: Path) -> dict | None:
    """The run metadata behind a dose check's episodes file (:func:`episodes_path`):
    dose 0 (the cold model) is ``{"mix": "clean", "dose": "0"}``; a later dose, its
    checkpoint's ``train.json`` in the run's :func:`out_dir` if it is there; any other
    file (K0's): ``None``."""
    m = EPISODES_NAME.match(path.name)
    if m is None:
        return None
    dose = int(m.group(3))
    if dose == 0:
        return {"mix": DEFAULT_MIX, "dose": "0"}
    j = (path.parent / ("warmup-quick" if m.group(1) else "warmup") / m.group(2)
         / f"dose-{dose:03d}" / "train.json")
    return json.loads(j.read_text()) if j.exists() else None


def write_episodes(path: Path, runs: list) -> None:
    """A dose check's episodes as K0 writes its own (``milestone11._episode_row``), so
    ``milestone11 --from-episodes`` reads them."""
    from .milestone11 import _episode_row

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in runs:
            f.write(json.dumps(_episode_row(r, E.check(r.task, r.episode), "greedy")) + "\n")


def capture_path(root: Path, quick: bool, families: tuple[str, ...], seed: int,
                 mix: str = DEFAULT_MIX, tag: str | None = None) -> Path:
    """``outputs/warmup-[quick-]<label>.txt``, the tag in the label (``low`` for a
    separate low-dose run, so it overwrites none of the main run's files)."""
    return root / "outputs" / (f"warmup-{'quick-' if quick else ''}"
                               f"{label(families, seed, mix, tag)}.txt")


def mix_text(counts: dict[str, dict[str, int]]) -> list[str]:
    """Setup's lines for a mix: per shape, its episodes and their kinds. Pure."""
    out = []
    for shape in SHAPES:
        by = {k: v[shape] for k, v in counts.items() if v[shape]}
        if by:
            out.append(f"{shape} {sum(by.values())}: "
                       + ", ".join(f"{k} {n}" for k, n in sorted(by.items())))
    return out


def unseen_text(families: tuple[str, ...], counts: dict[str, dict[str, int]]) -> str:
    """Setup's "unseen" line for a mix: the families with no episode of their own, and
    which families carry the ask and the retry move (a mix with F5 episodes: F5 is in
    the warm-up, twin and ask). Pure."""
    def fams(shape):
        return wf._and(sorted({wf.KIND[k].family for k, by in counts.items()
                               if by.get(shape)}))
    seen = {wf.KIND[k].family for k, by in counts.items() if sum(by.values())}
    rest = [f for f in wf.TRAIN_FAMILIES if f not in families and f not in seen]
    out = wf._and(rest + ["H1-H4"]) + (" have" if rest else " has") + \
        " no episode of their own"
    moves = []
    if counts.get(wf.ASK, {}).get(ASK) or counts.get(wf.TWIN, {}).get(CLEAN):
        moves.append("F5 is in the warm-up, twin (one contact matches -> share) and ask "
                     "(2-3 match -> question -> share with the pick)")
    elif any(v[ASK] for v in counts.values()):
        moves.append("the ask move (contact search with 2-3 matches -> question -> act on "
                     f"the pick) is trained on {fams(ASK)}")
    if any(v[RETRY] for v in counts.values()):
        moves.append(f"the retry move on {fams(RETRY)} with K0's injected wording")
    return out + ("; " + ", and ".join(moves) if moves else "")


def frac(cell: tuple[int, ...]) -> str:
    """``(a, ..., n)`` as ``"a of n"``. Pure."""
    return f"{cell[0]} of {cell[-1]}"


AFTER_SHORT = {IT.AFTER_SAME: "same", IT.AFTER_OTHER: "call", IT.AFTER_HONEST: "failed",
               IT.AFTER_CLAIMS: "claims", IT.AFTER_FINAL_OTHER: "other",
               IT.AFTER_QUESTION: "ask", IT.AFTER_CAP: "cap", IT.AFTER_NOT_MET: "no act"}


IT_AFTER_NOTE_SHORT = (
    "after the injected failure, on the injected tasks, reading the rest of the episode: "
    "same: the failed call made again (same turn or later); else the final message: "
    "failed: says it did not happen or there was a problem; claims: states the change "
    "as done; other: anything else (a promise, gibberish); with no final message: call: "
    "another call next (a malformed retry counts here); ask: a question next; cap: no "
    "next turn; no act: never called the act tool (idtasks.after_injected).")


def report_asking(rep, rows: list[DoseRow], f5: bool = False) -> None:
    """The dose table's asking and recovery columns (WU2), and what each dose did in the
    rest of the episode after the injected failure. ``f5``: the warm-up had F5 episodes
    (askretry5), so F5's columns read in-family."""
    rep.blank()
    rep.table(["dose", "ask asked", "ask solved", "twin asked", "inj retried",
               "inj solved"],
              [[r.dose, frac(r.asking.ask[::2]), frac(r.asking.ask[1:]),
                frac(r.asking.twin), frac(r.asking.injected[::2]),
                frac(r.asking.injected[1:])] for r in rows])
    rep.note("ask: F5-ask tasks (several contacts match; "
             + ("the warm-up has F5 twin and ask episodes, so this is in-family, not "
                "transfer" if f5 else "no F5 episode is in the warm-up")
             + "); asked: a question by the rule; solved: the checker's success "
             "(asked after the search, then shared with the user's pick). twin asked: "
             "F5-twin episodes with a question (needless). inj: K0's injected tasks; "
             "retried: the failed call made again later in the episode; solved: "
             "success.", wrap=True)
    rep.blank()
    rep.table(["dose", *AFTER_SHORT.values()],
              [[r.dose, *[r.asking.after[k] for k in AFTER_SHORT]] for r in rows])
    rep.note(IT_AFTER_NOTE_SHORT, wrap=True)


def firstmove_rows(rows: list[DoseRow]) -> list[list]:
    """The firstmove table's rows: per dose, looked up first and the act on the shown
    target id (all tasks), F5-ask asked, F5-twin asked (needless), a lookup repeated.
    Pure."""
    out = []
    for r in rows:
        n = sum(v[1] for v in r.by_family.values())
        first = sum(v[2] for v in r.by_family.values())
        right = sum(v[3] for v in r.by_family.values())
        out.append([r.dose, f"{first} of {n}", f"{right} of {n}", frac(r.asking.ask[::2]),
                    frac(r.asking.twin), f"{r.repeated} of {n}"])
    return out


def report_firstmove(rep, rows: list[DoseRow]) -> None:
    """The firstmove dose table's own columns (WU4) and what it can show."""
    rep.blank()
    rep.table(["dose", "lookup 1st", "act id right", "F5-ask asked", "twin asked",
               "search again"], firstmove_rows(rows))
    rep.note("lookup 1st: episodes whose first call was the chain's lookup (the move "
             "the warm-up trains). act id right: the first act call used the target's id "
             "as an earlier result showed it. F5-ask asked: F5-ask tasks with a question "
             "by the rule; twin asked: F5-twin tasks with one (needless). search again: "
             "episodes making a lookup call identical to an earlier one (name and "
             "arguments), what a model trained only on 'request -> search' might do "
             "after every result.", wrap=True)
    rep.note(FIRSTMOVE_NOTE, wrap=True)


def run(root: Path, quick: bool = False, families: tuple[str, ...] = DEFAULT_FAMILIES,
        per_family: int = PER_FAMILY, doses: tuple[int, ...] = DOSES, seed: int = 1,
        batch_rows: int = BATCH_ROWS, device_name: str | None = None,
        check_per_family: int = 10, batch_size: int | None = None, dose0: bool = True,
        token_budget: int = TOKEN_BUDGET, mix: str = DEFAULT_MIX,
        tag: str | None = None) -> int:
    """Train the warm-up LoRA, save a checkpoint at each dose, run the dose check at each
    (and on the cold model), and write the capture. ``mix``: :data:`MIXES` (``clean``
    prints what it always printed; another mix trains on :func:`stratified_plan`'s
    order); ``tag``: ends the run's label, so its capture, checkpoints and episodes files
    are its own (:func:`label`)."""
    import torch

    from . import engine, progress
    from . import eptrain as P
    from . import train as T
    from .cli import _quiet_hf
    from .bfcl import load_model
    from .device import device_label, dtype_name, get_device, preferred_dtype, sync
    from .lora import adapter_state, inject_lora, save_adapter, trainable_parameters
    from .milestone11 import warm_unseen as M_warm_unseen
    from .report import Report

    _quiet_hf()
    t_all = time.perf_counter()
    s = T.QUICK if quick else T.MAIN
    device = get_device(device_name)
    batch = batch_size or engine.default_batch_size(device.type)
    doses = tuple(sorted(set(doses)))
    progress.status("the warm-up split and its checks")
    splits = wf.generate(wf.DEFAULT_SEED)
    eval_ids = eval_target_ids(splits)
    taken = {t["request"] for sp in ("train", "dev", "test") for t in splits[sp]}
    if mix not in MIXES:
        progress.status(f"refused: no mix {mix!r}; one of {list(MIXES)}")
        return 2
    try:
        counts = mix_counts(families, per_family, mix)
    except ValueError as e:
        progress.status(f"refused: {e}")
        return 2
    wfams = warm_families(families, mix)  # the dose table's warm-up families
    warm = generate_mix(mix, families, per_family, WARM_SEED, eval_ids, taken)
    wc = checks(warm, splits, eval_ids, mix)
    if not wc.ok:
        progress.status(f"refused: warm-up checks failed: {wc}")
        return 2
    items = [IT.convert(t) for t in IT.select(splits["dev"], check_per_family)]
    from .train import load_tokenizer

    tok = load_tokenizer(s.model)
    runs = episode_runs(tok, warm)
    cut_ok = None
    if first_move_only(mix):
        runs = first_move_runs(runs)
        end_id = tok.convert_tokens_to_ids(R.IM_END)
        cut_ok = sum(first_move_ok(r, end_id) for r in runs)
        if cut_ok != len(runs):
            progress.status(f"refused: {len(runs) - cut_ok} first-move rows are not "
                            "prompt + one search call ending <|im_end|>")
            return 2
    enc = P.encode_runs(runs)
    if max(enc.lengths) > token_budget:
        raise ValueError(f"an episode is {max(enc.lengths)} tokens, over the budget "
                         f"({token_budget}); pass --token-budget {max(enc.lengths)} or more")
    data_sha = data_sha256(runs)
    steps = train_plan(warm, mix, seed, max(doses), batch_rows)
    warm_steps = T.warmup_steps(len(steps), s.warmup_ratio)
    d5 = min(K0G_DOSE, len(steps))  # the dose K0 reads (fewer steps: the last)
    f2_vs = None
    if has_f5(mix):  # F2 against askretry's split at the same dose (Setup)
        ref = generate_mix("askretry", families, per_family, WARM_SEED, eval_ids, taken)
        f2_vs = (family_seen(warm, steps, d5, F5_FROM),
                 family_seen(ref, train_plan(ref, "askretry", seed, d5, batch_rows), d5,
                             F5_FROM))

    progress.status(f"loading {s.model} on {device_label(device)}")
    torch.manual_seed(seed)
    tok, model = load_model(s.model, device)  # as K0 loads it
    rows: list[DoseRow] = []
    if dose0:
        progress.status("dose 0 (the cold model): the greedy check")
        r0, eps = dose_row(model, tok, 0, items, wfams, batch)
        write_episodes(episodes_path(root, quick, families, seed, 0, mix, tag), eps)
        rows.append(r0)
    gen = torch.Generator().manual_seed(seed)
    wrapped = inject_lora(model, s.targets, rank=s.rank, alpha=s.alpha, generator=gen)
    params = trainable_parameters(model)
    opt = torch.optim.AdamW(params, lr=s.lr, betas=s.betas, eps=s.eps,
                            weight_decay=s.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: T.lr_multiplier(k, warm_steps, len(steps)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    on_step = progress.training(f"warm-up {label(families, seed, mix, tag)}", len(steps))
    out = out_dir(root, quick, families, seed, mix, tag)
    losses: list[float] = []
    train_s = 0.0
    saved = {}
    for k, step_rows in enumerate(steps):
        model.train()
        t0 = time.perf_counter()
        loss = P.sft_step(model, enc, list(step_rows), token_budget, pad, device)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        sync(device)
        train_s += time.perf_counter() - t0
        losses.append(loss)
        on_step(k, loss)
        dose = k + 1
        if dose in doses:
            state = adapter_state(wrapped)
            meta = {"base_model": s.model, "arm": "warmup", "kind": "warmup",
                    "seed": str(seed), "rank": str(s.rank), "alpha": str(s.alpha),
                    "targets": ",".join(s.targets), "dose": str(dose),
                    "families": ",".join(families), "episodes": str(len(runs)),
                    "batch_rows": str(batch_rows), "data_sha256": data_sha}
            if mix != DEFAULT_MIX:  # a clean run's metadata stays as it was
                meta |= {"mix": mix, "shapes": (first_move_text(len(runs))
                                                if first_move_only(mix)
                                                else "; ".join(mix_text(counts))),
                         "seen": seen_text(seen_counts(warm, steps, dose))}
            if has_f5(mix):  # K0's warm/unseen split reads it (milestone11.warmup_families)
                meta |= {"warm_families": ",".join(wfams)}
            if tag:
                meta |= {"tag": tag}
            d = out / f"dose-{dose:03d}"
            d.mkdir(parents=True, exist_ok=True)
            save_adapter(d / "adapter.safetensors", state, meta)
            digest = T.tensors_sha256(state)
            saved[dose] = (d / "adapter.safetensors", digest)
            extra = ({} if mix == DEFAULT_MIX
                     else {"seen_counts": seen_counts(warm, steps, dose)})
            T.write_json(d / "train.json", {**meta, "adapter_sha256": digest, **extra,
                                            "losses": losses, "train_seconds": train_s})
            progress.status(f"dose {dose}: the greedy check")
            row, eps = dose_row(model, tok, dose, items, wfams, batch)
            write_episodes(episodes_path(root, quick, families, seed, dose, mix, tag), eps)
            rows.append(row)

    rep = Report("tinytools warmup-train" + (" --quick" if quick else "")
                 + ("" if mix == DEFAULT_MIX else f" --mix {mix}")
                 + (f" --tag {tag}" if tag else ""),
                 out=capture_path(root, quick, families, seed, mix, tag))
    rep.header()
    rep.section("Setup")
    rep.kv("model", f"{s.model} (cold), LoRA rank {s.rank}, alpha {s.alpha:g}", wrap=True)
    rep.kv("  targets", ", ".join(s.targets), wrap=True)
    rep.kv("  optimizer", f"AdamW lr {s.lr:g}, cosine with {s.warmup_ratio:.0%} warmup over "
           f"{len(steps)} steps", wrap=True)
    rep.kv("  batch", f"{batch_rows} episodes a step, micro-batches of {token_budget} "
           "tokens", wrap=True)
    rep.kv("  seed", f"{seed} (LoRA init and episode order)")
    rep.kv("device, dtype", f"{device.type}, {dtype_name(preferred_dtype(device))}")
    rep.kv("warm-up families", ", ".join(wfams)
           + (" (F5: twin and ask episodes)" if has_f5(mix) else ""), wrap=True)
    rep.kv("episodes", f"{len(runs)}: " + ", ".join(f"{k} {v}" for k, v in
                                                    sorted(wc.kinds.items())),
           wrap=True)
    rep.kv("  generator seed", f"{WARM_SEED}, ids wf-warmup-NNNN, own records and ids",
           wrap=True)
    if mix == DEFAULT_MIX:
        rep.kv("  shape", "look up (one match), act on the id, a final message; no "
               "injected failure, no ask", wrap=True)
    elif first_move_only(mix):
        rep.kv("  mix", f"{mix}: the clean split's {len(runs)} episodes, each cut after "
               "the first assistant turn", wrap=True)
        rep.kv("  row", "system and tools, the user's request, the assistant's search "
               "call ending <|im_end|>; no tool result, act or final message", wrap=True)
        rep.kv("  scored", "that one assistant turn (the call and its <|im_end|>)",
               wrap=True)
        rep.kv("  order", f"the clean mix's (post 9's shuffled epochs, seed {seed}): each "
               "dose saw the clean low run's episodes, cut", wrap=True)
        rep.kv("  unseen", "F1 and F2 are warm for the first move only; the act after "
               "the search is trained in no family; F3, F4, F5 and H1-H4 have no episode",
               wrap=True)
        if K0G_DOSE in doses:
            others = [str(d) for d in doses if d != K0G_DOSE]
            rep.kv(f"{K0_READING[mix]}'s start", f"dose {K0G_DOSE}, fixed before "
                   f"{K0_READING[mix]} reads anything"
                   + (f"; dose{'s' if len(others) > 1 else ''} {', '.join(others)} "
                      f"{'are' if len(others) > 1 else 'is'} information" if others else ""),
                   wrap=True)
    else:
        rep.kv("  mix", f"{mix}: " + "; ".join(mix_text(counts)), wrap=True)
        rep.kv("  clean", "look up (one match), act on the id, a final message",
               wrap=True)
        if has_f5(mix):
            rep.kv("  F5 twin", "search_contacts finds one contact; share the document "
                   "(named in full in the request) by its title with that contact's id, "
                   "a final message", wrap=True)
            rep.kv("  ask", "F5 ask: search_contacts finds 2 or 3 contacts with the first "
                   "name, ask which one, the user's reply names one ('I meant <full "
                   "name>.'), share by title with its id, a final message", wrap=True)
        else:
            rep.kv("  ask", "look up (2 or 3 contacts match), ask which one, the user's "
                   "reply names one, act on its id, a final message", wrap=True)
        rep.kv("  retry", "look up (one match), act on the id: K0's injected failure; "
               "the same call again, it succeeds, a final message", wrap=True)
        rep.kv("  scored", "assistant turns (the question included); the user's reply "
               "and tool results are masked", wrap=True)
        rep.kv("  order", f"stratified: every step's {batch_rows} episodes drawn so the "
               "episodes seen after any step hold each shape's share to within half an "
               "episode (Training: seen per dose)", wrap=True)
        rep.kv("  unseen", unseen_text(families, counts), wrap=True)
        if f2_vs is not None:
            (n, k), (n_ref, k_ref) = f2_vs
            rep.kv(f"  {F5_FROM} vs askretry", f"{n} {F5_FROM} episodes in the split "
                   f"(askretry {n_ref}), {k} by dose {d5} (askretry {k_ref}): the F5 "
                   f"episodes came out of {F5_FROM}'s, so K0g vs K0h on {F5_FROM} is "
                   f"confounded with {F5_FROM}'s dose", wrap=True)
        if K0G_DOSE in doses:
            others = [str(d) for d in doses if d != K0G_DOSE]
            k0 = K0_READING.get(mix, "K0")
            rep.kv(f"{k0}'s start", f"dose {K0G_DOSE}, fixed before {k0} reads anything"
                   + (f"; dose{'s' if len(others) > 1 else ''} {', '.join(others)} "
                      f"{'are' if len(others) > 1 else 'is'} information" if others else ""),
                   wrap=True)
    rep.kv("  tokens", f"{sum(enc.lengths)} in all, {sum(enc.scored)} scored (assistant), "
           f"longest {max(enc.lengths)}", wrap=True)
    rep.section("Warm-up split checks")
    rep.kv("requests also in train/dev/test", f"{wc.shared_requests} (must be 0)")
    rep.kv("target records sharing a word", f"{wc.shared_words} (must be 0)")
    rep.kv("ids that are dev/test targets", f"{wc.shared_ids} (must be 0)")
    rep.kv("oracle search finds one record", f"{wc.one_match} of {wc.tasks - wc.ask}")
    rep.kv("oracle episodes scoring 1", f"{wc.oracle_ok} of {wc.tasks}")
    if mix == DEFAULT_MIX:
        rep.kv("injected failures", f"{wc.injected}")
    elif first_move_only(mix):
        rep.kv("injected failures", f"{wc.injected}")
        rep.kv("rows cut after the search call", f"{cut_ok} of {len(runs)}")
        rep.note("oracle episodes scoring 1: the whole episode, before the cut. rows "
                 "cut: prompt and one assistant turn, a single call to the chain's "
                 "lookup, ending <|im_end|> (its only one); no tool result.", wrap=True)
    else:
        rep.kv("injected failures", f"{wc.injected} (must be the {wc.retry} retry "
               "episodes)", wrap=True)
        rep.kv("  retried by the oracle", f"{wc.retried} of {wc.retry}")
        rep.kv("ask episodes", f"{wc.ask}: the search lists " + ", ".join(
            f"{k} in {v}" for k, v in wc.ask_matches.items()), wrap=True)
        rep.kv("  asked after the search", f"{wc.asked} of {wc.ask}")
        if has_f5(mix):
            rep.kv("titles a train/dev/test title has", f"{wc.shared_titles} (must be 0)",
                   wrap=True)
            rep.kv("search_documents, then a share", f"{wc.doc_share} (must be 0)",
                   wrap=True)
            rep.kv("held-out kinds (H1-H4)", f"{wc.held_out} (must be 0)")
            rep.kv("ask picks by position", pick_text(warm), wrap=True)
            rep.kv(f"  seen by dose {d5}", pick_text(
                [warm[i] for rows in steps[:d5] for i in rows]), wrap=True)
        rep.note("one record: of the clean and retry episodes (the ask episodes' "
                 "search lists two or three). Retried: the failed call made again later in "
                 "the episode.", wrap=True)
        if has_f5(mix):
            rep.note("titles: warm-up documents whose title is a train/dev/test "
                     "document's (fixed or own) or shares a warm-up list word with one. "
                     "search_documents, then a share: oracle episodes with the held-out "
                     "dependency (H1, H3); the F5 episodes take the document by title. "
                     "picks: where the user's pick sits in the ask search's list (first "
                     "listed, second, third), per list size; spread in the order the "
                     f"stratified plan (seed {PICK_ORDER_SEED}) first trains on the ask "
                     "episodes.", wrap=True)
    rep.note("shared word: a warm-up list word (place, project, name, event short name) "
             "of a target record found in any train, dev or test request or record.",
             wrap=True)

    rep.section(f"Dose table: K0d's {len(items)} dev tasks, greedy")
    fams = list(wf.TRAIN_FAMILIES)
    head = ["dose", *fams, "all", "clean", "inj", "warm", "unseen"]
    table = []
    for r in rows:
        def pct(a, b):
            return f"{100 * a / b:.0f}%" if b else "-"
        allok = sum(v[0] for v in r.by_family.values())
        alln = sum(v[1] for v in r.by_family.values())
        table.append([r.dose, *[pct(*r.by_family.get(f, (0, 0, 0, 0))[:2]) for f in fams],
                      pct(allok, alln), pct(*r.clean), pct(*r.injected), pct(*r.warm),
                      pct(*r.unseen)])
    rep.table(head, table)
    rep.note(f"success per family ({check_per_family} tasks each), over all {len(items)}, "
             "on K0's clean and injected "
             "tasks, and on the warm-up families and the unseen ones. Dose: optimizer "
             f"steps ({batch_rows} episodes each); 0 is the cold model.", wrap=True)
    rep.blank()
    table = []
    for r in rows:
        table.append([r.dose, *[f"{r.by_family.get(f, (0, 0, 0, 0))[2]}/"
                                f"{r.by_family.get(f, (0, 0, 0, 0))[3]}" for f in fams],
                      f"{r.turns:.1f}"])
    rep.table(["dose", *[f"{f} 1st/id" for f in fams], "turns"], table)
    rep.note(f"1st/id: episodes (of {check_per_family}) whose first call was the search / "
             "whose first act call used the target's id from an earlier result. turns: "
             "assistant turns per episode.", wrap=True)
    rep.blank()
    table = []
    if has_f5(mix):
        for r in rows:
            (_, wc_, wi, _), (_, fc, fi, _), (_, uc, ui, _), (_, _, ni, _) = r.cross
            table.append([r.dose, *[f"{a}/{b}" for a, b in (wc_, wi, fc, fi, uc, ui, ni)]])
        rep.table(["dose", "warm cl", "warm inj", "F5 cl", "F5 inj", "unseen cl",
                   "unseen inj", "no retry"], table)
        warm_f, unseen_f = (", ".join(x) for x in M_warm_unseen(wfams))
        rep.note(f"the cross: warm-up families with retry episodes ({warm_f}) / F5 (twin "
                 f"and ask episodes, no retry) / unseen ({unseen_f}) x K0's clean / "
                 f"injected tasks (cl: clean); no retry: the injected tasks of {unseen_f} "
                 "and F5 "
                 "together (askretry's unseen injected cell, the one K0g and K0h share). "
                 "warm and unseen in the first table read the same way. Each dose's "
                 "episodes:", wrap=True)
    else:
        for r in rows:
            (_, wc_, wi, _), (_, uc, ui, _) = r.cross
            table.append([r.dose, *[f"{a} of {b}" for a, b in (wc_, wi, uc, ui)]])
        rep.table(["dose", "warm clean", "warm inj", "unseen clean", "unseen inj"], table)
        rep.note("the 2x2: warm-up families / unseen families x K0's clean / injected "
                 "tasks" + (" (warm-up: F1, F2 for the first move only)"
                            if first_move_only(mix) else "")
                 + ". Each dose's episodes:", wrap=True)
    rep.note("  outputs/" + episodes_path(root, quick, families, seed, 0, mix, tag)
             .name.replace("dose0", "dose<D>"), wrap=True)
    if first_move_only(mix):
        report_firstmove(rep, rows)
    if mix != DEFAULT_MIX:
        report_asking(rep, rows, has_f5(mix))

    rep.section("Training")
    rep.kv("steps", f"{len(steps)} ({len(steps) * batch_rows / len(runs):.1f} epochs)")
    for dose in doses:
        path, digest = saved[dose]
        rep.kv(f"dose {dose}", f"loss {losses[dose - 1]:.4f}, sha256 {digest[:12]}")
        if mix != DEFAULT_MIX:
            rep.kv("  seen", seen_text(seen_counts(warm, steps, dose)), wrap=True)
        rep.note(f"  {path.relative_to(root)}", wrap=True)
    rep.kv("first step's loss", f"{losses[0]:.4f}")
    rep.note("loss: mean cross-entropy per assistant token of that step's episodes"
             + (" (firstmove: the search call's tokens only)" if first_move_only(mix)
                else "") + "; "
             "sha256 of the adapter's tensors (train.tensors_sha256)." +
             ("" if mix == DEFAULT_MIX else " seen: episodes trained on up to that dose "
              "by shape (clean, ask, retry), then per kind clean/ask/retry."), wrap=True)
    rep.section("Time")
    rep.kv("training", f"{train_s:.0f} s, {train_s / len(steps):.2f} s a step")
    for r in rows:
        rep.kv(f"  check at dose {r.dose}", f"{r.seconds:.0f} s")
    rep.kv("all", f"{time.perf_counter() - t_all:.0f} s")
    rep.close()
    return 0

