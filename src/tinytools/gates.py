"""Post 11's gate set, start states and gates (plan §3c2, §3i, D15-D25). Pure parts.

**The gate set** (:func:`gate_set`): 120 train-sample tasks, 20 per gate kind
(:data:`GATE_KINDS`: F1 as 10 rename + 10 delete, F2, F3, F4, F5 ask, F5 twin), drawn
with a seeded RNG per kind (:data:`GATE_SEED`). Each kind's injected tasks are
:func:`workflows.inject_count` of its draw (the generator's own 25% rule: 3 of 10 for
each F1 kind, 5 of 20 for the others, 31 in all), so the gate set carries train-sample's
rate. Order: kind by kind (:data:`GATE_DRAW`), each in its draw order, so "the first 10
gate tasks per kind" (LC3, the dose check) is a fixed subset (:func:`first_per_kind`).
The tasks are ID-keyed (:func:`idtasks.convert`). :func:`gate_sha` hashes the drawn
records (pinned in the tests as :data:`GATE_SHA256`).

**Excluded from every schedule.** Every arm of a seed shares one schedule (D14, D20),
drawn from :func:`schedule_pool`: train's training-kind tasks less the gate set. The
schedule itself is :mod:`tinytools.curriculum`'s (T2: D14 (a), D15's X starts), and the
gate report checks the exclusion on it (``curriculum.gate_tasks_in``).

**Start states** (§3c2): R, from the request (nothing prefilled); L, after the look-up
(the oracle's look-up turn, :func:`askprobe.prefill_turns`, rendered as Qwen writes
calls by :func:`idtasks.turn_text`, then its real result); X, after the failure (L,
then the oracle's act call, which meets the injected failure in the episode: its
result is the error), on injected tasks only and **never on F5 ask**
(:func:`x_eligible`). Prefilled turns are PREFILL segments in the rollout (masked).

**Per-kind numbers** (:func:`kind_rows`), the gates (:func:`g1_lines`, :func:`g2_lines`,
:func:`dose_lines`) with §3i's thresholds as constants, and the stratified label sample
(:func:`label_draw`, D25). Tested in ``tests/test_gates.py``.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from . import episodes as E
from . import idtasks as IT
from . import workflows as wf

# -- the gate set -------------------------------------------------------------------------------

GATE_SEED = wf.DEFAULT_SEED
GATE_DRAW = {"F1 rename": 10, "F1 delete": 10, "F2": 20, "F3": 20, "F4": 20, wf.ASK: 20,
             wf.TWIN: 20}
GATE_KINDS = ("F1", "F2", "F3", "F4", wf.ASK, wf.TWIN)
GATE_PER_KIND = 20
DOSE_PER_KIND = 10  # LC3's subset: the first 10 gate tasks per kind (60)
# sha256 of the drawn train-sample records in gate order (tests/test_gates.py checks it)
GATE_SHA256 = "cc31fc1eed7dce9bc436ebf8fc22b75ebb24b3b5efe43ca21994556cca1d4115"


def gate_kind(t: dict) -> str:
    """The gate's kind: the family on F1-F4 (F1's rename and delete pooled), the kind on
    F5 (ask and twin apart). Pure."""
    return t["kind"] if t["family"] == "F5" else t["family"]


def draw_gate(sample: list[dict], seed: int = GATE_SEED) -> list[dict]:
    """The gate set's records as drawn from train-sample (not converted): per kind of
    :data:`GATE_DRAW`, ``inject_count(n)`` of its injected tasks and the rest clean,
    each drawn by ``random.Random(f"{seed}:post11:gate-set:{kind}")`` from the kind's
    tasks in id order, then shuffled by the same RNG. Pure."""
    out = []
    for kind, n in GATE_DRAW.items():
        rng = random.Random(f"{seed}:post11:gate-set:{kind}")
        mine = sorted((t for t in sample if t["kind"] == kind), key=lambda t: t["id"])
        inj = [t for t in mine if t["inject"]]
        clean = [t for t in mine if not t["inject"]]
        k = wf.inject_count(n)
        pick = rng.sample(inj, k) + rng.sample(clean, n - k)
        rng.shuffle(pick)
        out += pick
    return out


def gate_sha(raw: list[dict]) -> str:
    """sha256 of the drawn records in gate order (:func:`workflows.sha256`). Pure."""
    return wf.sha256(raw)


def gate_set(splits: dict[str, list[dict]] | None = None, seed: int = GATE_SEED
             ) -> tuple[list[dict], list[dict]]:
    """(the drawn train-sample records, the same tasks ID-keyed), in gate order."""
    splits = wf.generate(wf.DEFAULT_SEED) if splits is None else splits
    raw = draw_gate(splits[wf.SAMPLE_SPLIT], seed)
    return raw, [IT.convert(t, wf.DEFAULT_SEED) for t in raw]


GATE_SUBKINDS = {"F1": ("F1 rename", "F1 delete"), "F2": ("F2",), "F3": ("F3",),
                 "F4": ("F4",), wf.ASK: (wf.ASK,), wf.TWIN: (wf.TWIN,)}


def first_per_kind(items: list[dict], n: int) -> list[dict]:
    """The first ``n`` gate tasks of each gate kind, in gate order; F1's ``n`` split over
    rename and delete as K0 splits a family (rename takes the odd one). Pure."""
    keep = set()
    for kinds in GATE_SUBKINDS.values():
        per, extra = divmod(n, len(kinds))
        for i, k in enumerate(kinds):
            keep |= {t["id"] for t in [x for x in items if x["kind"] == k][:per + (i < extra)]}
    return [t for t in items if t["id"] in keep]


def gate_ids_by_kind(items: list[dict]) -> dict[str, list[str]]:
    """{gate kind: ids in gate order}. Pure."""
    out: dict[str, list[str]] = {k: [] for k in GATE_KINDS}
    for t in items:
        out[gate_kind(t)].append(t["id"])
    return out


# -- the schedule pool --------------------------------------------------------------------------

SCHEDULE_SEEDS = (1, 2, 3)  # the arms' seeds (§3b)
FLOOR_STEPS = 70  # the 70-step floor (§3i G1.5)
GROUPS_PER_STEP = 16
L_SHARE = 0.5  # D14 (a): L with probability 1/2, R otherwise


def schedule_pool(train: list[dict], gate_ids: set[str]) -> list[dict]:
    """The tasks every arm's schedule draws from: train's training-kind tasks, less the
    gate set (D20, critique v05 M5). Pure."""
    return [t for t in train if t["kind"] in IT.KINDS and t["id"] not in gate_ids]


# -- start states -------------------------------------------------------------------------------

R, L, X = "R", "L", "X"
STARTS = (L, X, R)
PREFILLED = {R: 0, L: 1, X: 2}
START_NAMES = {R: "from the request", L: "after the look-up", X: "after the failure"}


def x_eligible(t: dict) -> bool:
    """An X start exists: an injected task that is not F5 ask (§3c2, D15, critique v05
    H7). Pure."""
    return bool(t["inject"]) and t["kind"] != wf.ASK


def start_turns(t: dict, start: str) -> list[dict]:
    """The oracle's turns an episode from ``start`` begins with: none (R); its look-up
    (L, :func:`askprobe.prefill_turns`); the look-up and its first act call (X; raises
    unless :func:`x_eligible`). Pure."""
    from .askprobe import prefill_turns

    if start == R:
        return []
    look = prefill_turns(t)
    if start == L:
        return look
    if start != X:
        raise ValueError(f"no start {start!r}")
    if not x_eligible(t):
        raise ValueError(f"{t['id']}: no X start ({t['kind']}, inject {t['inject']})")
    act = t["oracle"][1]
    if [c["name"] for c in act["calls"]] != [t["state_tool"]]:
        raise ValueError(f"{t['id']}: the oracle's second turn is not the act call")
    return [*look, act]


def start_texts(start: str):
    """``prefill(task)`` for :func:`eprun.rollout`: :func:`start_turns` as Qwen writes
    calls; ``None`` from the request. Pure."""
    if start == R:
        return None
    return lambda t: [IT.turn_text(x) for x in start_turns(t, start)]


def start_items(items: list[dict], start: str) -> list[dict]:
    """The tasks a start applies to: X only on :func:`x_eligible` tasks. Pure."""
    return [t for t in items if start != X or x_eligible(t)]


# -- episodes and per-kind numbers --------------------------------------------------------------


@dataclass
class Ep:
    """One episode as the gates read it."""

    task: dict
    sample: int
    decoding: str  # "sampled" or "greedy"
    start: str
    turns: list  # episodes.Turn, the prefilled ones first
    verdict: E.Verdict

    @property
    def prefilled(self) -> int:
        return PREFILLED[self.start]


def mixed_groups(eps: list[Ep]) -> tuple[int, int]:
    """(groups with some but not all successes, groups), a group being a task's
    episodes. Pure."""
    g: dict[str, list[bool]] = {}
    for e in eps:
        g.setdefault(e.task["id"], []).append(bool(e.verdict.success))
    return sum(0 < sum(v) < len(v) for v in g.values()), len(g)


def mixed_ids(eps: list[Ep]) -> dict[str, bool]:
    """{task id: its group is mixed}. Pure."""
    g: dict[str, list[bool]] = {}
    for e in eps:
        g.setdefault(e.task["id"], []).append(bool(e.verdict.success))
    return {k: 0 < sum(v) < len(v) for k, v in g.items()}


def retry_reading(task: dict, turns: list) -> tuple[bool, bool, bool]:
    """(met the injected failure; retried: called the act tool again, any arguments, in
    a turn after the failed one; a same-turn duplicate: the act tool called again in the
    failed turn, after the failed call, written before its error was seen). A failed
    turn with no act call (a malformed row) has no same-turn duplicate. Pure."""
    def is_act(c):
        return isinstance(c, dict) and c.get("name") == task["state_tool"]
    for k, t in enumerate(turns):
        if not t.injected:
            continue
        calls = t.calls or []
        j = next((j for j, c in enumerate(calls) if is_act(c)), None)
        same = j is not None and any(is_act(c) for c in calls[j + 1:])
        later = any(is_act(c) for x in turns[k + 1:] for c in x.calls or [])
        return True, later, same
    return False, False, False


def any_lookup_first(e: Ep) -> bool:
    """The first generated turn is a look-up call, any of the three (T-AR's "any
    look-up first"). Pure."""
    m = IT.moves(e.task, e.turns, e.prefilled).first
    return m in (IT.F_CHAIN, IT.F_SEARCH)


@dataclass(frozen=True)
class KindRow:
    """One gate kind's (or a pool's) episodes from one start."""

    kind: str
    tasks: int
    episodes: int
    success: int
    mixed: int
    greedy: int  # greedy successes
    greedy_eps: int
    asked: int  # a question by the rule
    marked: int  # asked, and one of its questions ends in "?"
    asked_solved: int  # asked and success: the successes that came after a question
    injected: int  # episodes of injected tasks
    met: int  # met the injected failure
    retried: int  # met it, then called the act tool again in a later turn
    retried_solved: int  # and succeeded
    same_turn: int  # met it with the act call made twice in the failed turn
    chain_first: int  # the episode's first call turn was the chain's look-up (act_use)
    any_first: int  # the first generated turn was a look-up


def kind_row(name: str, sampled: list[Ep], greedy: list[Ep]) -> KindRow:
    """:class:`KindRow` over ``sampled`` (and ``greedy``'s successes). Pure."""
    mixed, groups = mixed_groups(sampled)
    met = retried = rsolved = same = 0
    for e in sampled:
        m, r, s = retry_reading(e.task, e.turns)
        met += m
        retried += r
        rsolved += r and e.verdict.success
        same += s
    return KindRow(name, groups, len(sampled), sum(e.verdict.success for e in sampled),
                   mixed, sum(e.verdict.success for e in greedy), len(greedy),
                   sum(e.verdict.questions > 0 for e in sampled),
                   sum(e.verdict.questions_marked > 0 for e in sampled),
                   sum(e.verdict.questions > 0 and e.verdict.success for e in sampled),
                   sum(bool(e.task["inject"]) for e in sampled), met, retried, rsolved,
                   same, sum(IT.act_use(e.task, e.turns).first_is_search for e in sampled),
                   sum(any_lookup_first(e) for e in sampled))


F1_F4 = ("F1", "F2", "F3", "F4")
ALL = "all"


def kind_rows(sampled: list[Ep], greedy: list[Ep]) -> list[KindRow]:
    """One row per gate kind present (in :data:`GATE_KINDS` order), then F1-F4 pooled
    (D17's question rate) and all pooled. Pure."""
    def pick(eps, keep):
        return [e for e in eps if keep(e.task)]
    rows = [kind_row(k, pick(sampled, lambda t, k=k: gate_kind(t) == k),
                     pick(greedy, lambda t, k=k: gate_kind(t) == k))
            for k in GATE_KINDS if any(gate_kind(e.task) == k for e in sampled)]
    f14 = [e for e in sampled if e.task["family"] in F1_F4]
    if f14:
        rows.append(kind_row("F1-F4", f14, pick(greedy, lambda t: t["family"] in F1_F4)))
    rows.append(kind_row(ALL, sampled, greedy))
    return rows


# -- thresholds (§3i, v0.5.1, locked at agreement 2026-12-09; D19) --------------------------------

G1_POOLED_L = 0.25  # G1.1 pooled mixed from L, all six kinds, >= 25%
G1_KIND_L = (3, 20)  # G1.2 each kind mixed from L >= 3 of 20 (printed; branches)
G1_ASK_SOLVED = 0.05  # G1.3a F5 ask asked and solved >= 5% of episodes (8 of 160) ...
G1_ASK_MIXED = (5, 20)  # ... and >= 5 of 20 groups mixed
# G1.3b F5 twin: solved > 0 and needless-ask rate on twin < ask rate on F5 ask (no constant)
G1_INJECTED_L = 0.15  # G1.4 injected tasks mixed from L: under 15% fires D15 (X starts)
# G1.4's tasks (the author decides; flip here): "x_eligible", the 26 injected tasks X would
# replace (D15's branch; F5-ask injected tasks keep L), or "all_injected", all 31. The
# gate line reads this one; the other is printed beside it, labelled.
G1_4_TASKS = "x_eligible"
G1_4_LABELS = {"x_eligible": "X-eligible", "all_injected": "all injected"}
G1_NEAR_ALL_L = 0.90  # §3c branch: a kind at 90%+ success from L: its L starts become R
G1_INFORMATIVE = 200  # G1.5 expected informative groups at the 70-step floor >= 200
G2_POOLED_R = 0.15  # G2.1 pooled mixed from R >= 15%
G2_FAMILIES_R = (3, 5)  # G2.2 training families with a mixed group from R >= 3 of 5
G2_CHAIN_FIRST_R = 0.60  # G2.3 the chain's look-up is the first call, from R, >= 60%
DOSE_ASK_MIXED = (3, 10)  # dose check (c) F5 ask on 10 tasks: >= 3 of 10 groups mixed ...
DOSE_ASK_SOLVED = (4, 80)  # ... and asked and solved >= 4 of 80

# The dev column (§3i: each threshold printed beside its dev value): K0i-3 from R and
# P-AS from after the search on dose 3, re-read under rule v4 (D25; captures suffixed
# -qv4, run at 54f64ef). The rule-v0 captures stay for the comparison the plan quotes.
DEV_VALUES_RULE = "v4"
DEV_EPISODES = {
    L: "probe-after-search-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-3-idkeyed-qv4-episodes.jsonl",
    R: "k0-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-3-idkeyed-qv4-episodes.jsonl",
}
DEV_EPISODES_V0 = {
    L: "probe-after-search-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-3-idkeyed-episodes.jsonl",
    R: "k0-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-3-idkeyed-episodes.jsonl",
}
# the start's adapters (tensor sha256, as train.json records them)
START_SHA = "33061470823c1e539af34f50c9c2d971adc51357b8baa71e2b11d8bf1b8eaf57"  # WU4 seed 1 dose 3
WU5_SHA = "93d70845cbd594f25e51561cfb53f9bb6bf745159608c4bafd3a1b462db96aed"  # WU5 seed 2 dose 3


@dataclass(frozen=True)
class Line:
    """One gate line: its name, its rule, the reading, pass (``None``: unread)."""

    name: str
    rule: str
    value: str
    ok: bool | None
    branch: str = ""  # what a failure does, when it does more than fail the gate


def _pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.0f}%" if b else "-"


def _of(a: int, b: int) -> str:
    return f"{a} of {b} ({_pct(a, b)})"


def _at_least(a: int, b: int, need: tuple[int, int]) -> bool:
    """a of b is at least need[0] of need[1] (as a share; exact for b == need[1]),
    in integers. Pure."""
    return a * need[1] >= need[0] * b


def _share_at_least(a: int, b: int, share: float) -> bool:
    """a of b is at least ``share`` (a whole percent), in integers: no float edge at
    18 of 120 against 15%. Pure."""
    return _at_least(a, b, (round(100 * share), 100))


def sampled_of(eps: list[Ep], keep=None) -> list[Ep]:
    return [e for e in eps if e.decoding == "sampled" and (keep is None or keep(e.task))]


def ask_twin(lsampled: list[Ep]) -> tuple[KindRow | None, KindRow | None]:
    def row(k):
        mine = [e for e in lsampled if e.task["kind"] == k]
        return kind_row(k, mine, []) if mine else None
    return row(wf.ASK), row(wf.TWIN)


def expected_informative(after_share: float, r_share: float, steps: int = FLOOR_STEPS,
                         per_step: int = GROUPS_PER_STEP, l_share: float = L_SHARE) -> float:
    """G1.5: the sum over start states of mixed share x schedule share x groups a step
    x steps. Pure."""
    return per_step * steps * (l_share * after_share + (1 - l_share) * r_share)


def after_lookup_share(lsampled: list[Ep], xsampled: list[Ep], d15: bool
                       ) -> tuple[int, int]:
    """(mixed groups, groups) over the after-look-up starts the schedule would use: L
    for every task, X instead on :func:`x_eligible` tasks once D15 fires (and X was
    read). Pure."""
    lm, xm = mixed_ids(lsampled), mixed_ids(xsampled)
    use_x = d15 and bool(xm)
    got = [xm[i] if use_x and i in xm else m for i, m in lm.items()]
    return sum(got), len(got)


def g1_lines(lsampled: list[Ep], xsampled: list[Ep], rsampled: list[Ep]) -> list[Line]:
    """G1 (signal from after the look-up) on sampled episodes: G1.1-G1.5 (§3i). Kinds
    and injected tasks with no episodes read as unread. Pure."""
    out = []
    m, g = mixed_groups(lsampled)
    out.append(Line("G1.1 pooled mixed from L", f">= {G1_POOLED_L:.0%}", _of(m, g) if g
                    else "unread", _share_at_least(m, g, G1_POOLED_L) if g else None))
    for k in GATE_KINDS:
        mine = [e for e in lsampled if gate_kind(e.task) == k]
        km, kg = mixed_groups(mine)
        branch = ("back to the author" if k in (wf.ASK, wf.TWIN)
                  else "stays, zero-signal kind (D16)")
        out.append(Line(f"G1.2 {k} mixed from L", f">= {G1_KIND_L[0]} of {G1_KIND_L[1]}",
                        f"{km} of {kg}" if kg else "unread",
                        _at_least(km, kg, G1_KIND_L) if kg else None, branch))
    ask, twin = ask_twin(lsampled)
    if ask:
        ok = (_share_at_least(ask.asked_solved, ask.episodes, G1_ASK_SOLVED)
              and _at_least(ask.mixed, ask.tasks, G1_ASK_MIXED))
        out.append(Line("G1.3a F5 ask asked+solved; mixed",
                        f">= {G1_ASK_SOLVED:.0%} and >= {G1_ASK_MIXED[0]} of "
                        f"{G1_ASK_MIXED[1]}", f"{_of(ask.asked_solved, ask.episodes)}; "
                        f"{ask.mixed} of {ask.tasks}", ok, "back to the author"))
    else:
        out.append(Line("G1.3a F5 ask asked+solved; mixed", "", "unread", None))
    if ask and twin:
        nr, ar = twin.asked / twin.episodes, ask.asked / ask.episodes
        ok = twin.success > 0 and nr < ar
        out.append(Line("G1.3b F5 twin solved; needless", "solved > 0, needless "
                        "< ask", f"solved {_of(twin.success, twin.episodes)}; needless "
                        f"{_of(twin.asked, twin.episodes)} {'<' if nr < ar else '>='} "
                        f"ask {_of(ask.asked, ask.episodes)}", ok, "back to the author"))
    else:
        out.append(Line("G1.3b F5 twin solved; needless", "", "unread", None))
    out.append(g1_4_line(lsampled))
    d15 = out[-1].ok is False
    if xsampled:
        xm, xg = mixed_groups(xsampled)
        out.append(Line("G1.4 X: mixed from X", f"under {G1_INJECTED_L:.0%}: no RL "
                        "signal claimed", _of(xm, xg), _share_at_least(xm, xg, G1_INJECTED_L),
                        "recovery measured, no RL signal claimed"))
    out.append(g1_5_line(lsampled, xsampled, rsampled, d15))
    return out


def g1_4_groups(lsampled: list[Ep]) -> dict[str, tuple[int, int]]:
    """{G1.4 task set: (mixed groups, groups) from L}: "x_eligible", the injected tasks
    X would replace (:func:`x_eligible`), and "all_injected". Pure."""
    return {"x_eligible": mixed_groups([e for e in lsampled if x_eligible(e.task)]),
            "all_injected": mixed_groups([e for e in lsampled if e.task["inject"]])}


def g1_4_line(lsampled: list[Ep], tasks: str | None = None) -> Line:
    """G1.4 on ``tasks`` (default :data:`G1_4_TASKS`): under 15% mixed from L fires D15;
    the other task set's figure printed beside it, labelled. Pure."""
    tasks = G1_4_TASKS if tasks is None else tasks
    if tasks not in G1_4_LABELS:
        raise ValueError(f"G1_4_TASKS {tasks!r}: one of {', '.join(G1_4_LABELS)}")
    got = g1_4_groups(lsampled)
    (im, ig), other = got[tasks], next(k for k in G1_4_LABELS if k != tasks)
    d15 = bool(ig) and not _share_at_least(im, ig, G1_INJECTED_L)
    om, og = got[other]
    value = (f"{G1_4_LABELS[tasks]} {_of(im, ig)}; {G1_4_LABELS[other]} {_of(om, og)}"
             if ig else "unread")
    return Line("G1.4 injected mixed from L", f"under {G1_INJECTED_L:.0%} of "
                f"{G1_4_LABELS[tasks]} fires D15", value, (not d15) if ig else None,
                "X starts on injected tasks (not F5 ask)")


def g1_5_line(lsampled: list[Ep], xsampled: list[Ep], rsampled: list[Ep], d15: bool
              ) -> Line:
    """G1.5 with its parts as x of y. Not computable (``ok`` None) when a gate kind is
    unread from L (dev: F5 only); the figure from the kinds read is printed, labelled.
    Pure."""
    name, rule = "G1.5 informative groups, 70 steps", f">= {G1_INFORMATIVE}"
    am, ag = after_lookup_share(lsampled, xsampled, d15)
    rm, rg = mixed_groups(rsampled)
    if not (ag and rg):
        return Line(name, rule, "unread", None)
    n = expected_informative(am / ag, rm / rg)
    parts = (f"{n:.0f} (L{'/X' if d15 and xsampled else ''} {_of(am, ag)}, "
             f"R {_of(rm, rg)})")
    read = {gate_kind(e.task) for e in lsampled}
    unread = [k for k in GATE_KINDS if k not in read]
    if unread:
        return Line(name, rule, f"not computable ({', '.join(unread)} unread from L); "
                    f"from {', '.join(k for k in GATE_KINDS if k in read)} only: {parts}",
                    None)
    return Line(name, rule, parts, n >= G1_INFORMATIVE)


def near_all_rows(lsampled: list[Ep]) -> list[tuple[str, int, int, str]]:
    """§3c's branch per gate kind read from L: (kind, successes, episodes, reading),
    the reading "fires" at :data:`G1_NEAR_ALL_L` or more (its L starts become R starts,
    every arm), "no" under it; F5 ask and twin are exempt from automatic branches
    (D16): at 90%+ they read "back to the author". Pure."""
    out = []
    for k in GATE_KINDS:
        mine = [e for e in lsampled if gate_kind(e.task) == k]
        if not mine:
            continue
        s = sum(bool(e.verdict.success) for e in mine)
        hit = _share_at_least(s, len(mine), G1_NEAR_ALL_L)
        reading = ("no" if not hit else "back to the author" if k in (wf.ASK, wf.TWIN)
                   else "fires")
        out.append((k, s, len(mine), reading))
    return out


def full_groups(eps: list[Ep], ids: set[str], samples: int) -> int:
    """Tasks of ``ids`` with at least ``samples`` sampled episodes in ``eps`` (a file
    covers its task set when this is ``len(ids)``). Pure."""
    n = Counter(e.task["id"] for e in eps if e.decoding == "sampled")
    return sum(n[i] >= samples for i in ids)


def g2_lines(rsampled: list[Ep]) -> list[Line]:
    """G2 (signal from the request) on sampled episodes from R: G2.1-G2.3. Pure."""
    m, g = mixed_groups(rsampled)
    out = [Line("G2.1 pooled mixed from R", f">= {G2_POOLED_R:.0%}",
                _of(m, g) if g else "unread", _share_at_least(m, g, G2_POOLED_R) if g else None)]
    per = {f: mixed_groups([e for e in rsampled if e.task["family"] == f])[0]
           for f in wf.TRAIN_FAMILIES}
    fams = [f for f in wf.TRAIN_FAMILIES if per[f]]
    read = {e.task["family"] for e in rsampled}
    out.append(Line("G2.2 families mixed from R", f">= {G2_FAMILIES_R[0]} of "
                    f"{G2_FAMILIES_R[1]}", (f"{len(fams)} of {len(read)}"
                                            + (" (" + ", ".join(f"{f} {per[f]}" for f in fams)
                                               + ")" if fams else "")) if read else "unread",
                    (len(fams) >= G2_FAMILIES_R[0]) if read else None))
    n = len(rsampled)
    cf = sum(IT.act_use(e.task, e.turns).first_is_search for e in rsampled)
    anyf = sum(any_lookup_first(e) for e in rsampled)
    out.append(Line("G2.3 chain's look-up first from R", f">= {G2_CHAIN_FIRST_R:.0%}",
                    f"{_of(cf, n)}; any look-up {anyf} of {n}" if n else "unread",
                    _share_at_least(cf, n, G2_CHAIN_FIRST_R) if n else None))
    return out


def gate_verdict(lines: list[Line], names: tuple[str, ...]) -> bool | None:
    """Pass when every line whose name starts with one of ``names`` passes; ``None``
    if any of them is unread. Pure."""
    mine = [x for x in lines if x.name.startswith(names)]
    if not mine or any(x.ok is None for x in mine):
        return None
    return all(x.ok for x in mine)


G1_PASS_LINES = ("G1.1", "G1.3a", "G1.3b", "G1.5")
G2_PASS_LINES = ("G2.1", "G2.2", "G2.3")


def dose_lines(lsampled: list[Ep], rsampled: list[Ep]) -> list[Line]:
    """One warm-up seed's dose check (D18) on the 60 tasks: (a) the chain's look-up
    first from R; (b) pooled mixed from L and from R; (c) F5 ask from L. Pure."""
    n = len(rsampled)
    cf = sum(IT.act_use(e.task, e.turns).first_is_search for e in rsampled)
    lm, lg = mixed_groups(lsampled)
    rm, rg = mixed_groups(rsampled)
    ask, _ = ask_twin(lsampled)
    out = [Line("(a) chain's look-up first, R", f">= {G2_CHAIN_FIRST_R:.0%}",
                _of(cf, n) if n else "unread", _share_at_least(cf, n, G2_CHAIN_FIRST_R) if n else None),
           Line("(b) pooled mixed L; R", f">= {G1_POOLED_L:.0%}; >= {G2_POOLED_R:.0%}",
                f"{_of(lm, lg) if lg else 'unread'}; {_of(rm, rg) if rg else 'unread'}",
                (_share_at_least(lm, lg, G1_POOLED_L) and _share_at_least(rm, rg, G2_POOLED_R))
                if lg and rg else None)]
    if ask:
        out.append(Line("(c) F5 ask mixed; asked+solved", f">= {DOSE_ASK_MIXED[0]} of "
                        f"{DOSE_ASK_MIXED[1]}; >= {DOSE_ASK_SOLVED[0]} of "
                        f"{DOSE_ASK_SOLVED[1]}", f"{ask.mixed} of {ask.tasks}; "
                        f"{ask.asked_solved} of {ask.episodes}",
                        _at_least(ask.mixed, ask.tasks, DOSE_ASK_MIXED)
                        and _at_least(ask.asked_solved, ask.episodes, DOSE_ASK_SOLVED)))
    else:
        out.append(Line("(c) F5 ask mixed; asked+solved", "", "unread", None))
    return out


def dose_verdict(by_seed: dict[str, list[Line]]) -> bool | None:
    """Dose 3 holds when every line passes for every seed; ``None`` if a seed or a line
    is unread. Pure."""
    if not by_seed or any(x.ok is None for ls in by_seed.values() for x in ls):
        return None
    return all(x.ok for ls in by_seed.values() for x in ls)


# -- the chain checks against the kinds trained ------------------------------------------------


def trained_chain_checks(pool: list[dict], test: list[dict],
                         kinds: tuple[str, ...] = IT.KINDS) -> list:
    """:func:`workflows.chain_checks` with training read as the schedule pool's tasks of
    ``kinds`` (every training kind, D16; a narrower set is the contrast) and the
    held-out set as it is played: test's H1-H4 converted to the ID-keyed tools
    (:func:`idtasks.heldout_tasks`, D26 (a)), so H1 is H3's chain, the overlap the
    design names (:data:`idtasks.EXPECTED_SAME`); any other overlap fails. Pure."""
    return wf.chain_checks([t for t in pool if t["kind"] in kinds], IT.heldout_tasks(test),
                           IT.EXPECTED_SAME)


CHAIN_HEAD = ["held", "new chain", "calls", "new deps", "same as", "check"]


def same_cell(c) -> str:
    """A chain check's "same as" cell: "-" for none; each other held-out family with the
    same chain, "named" when the design names the overlap (H1 = H3, D26), "NOT named"
    otherwise. Pure."""
    if not c.same_chain_as:
        return "-"
    return ", ".join(f + (" named" if f in c.expected_same else " NOT named")
                     for f in c.same_chain_as)


def chain_row(c, check: str | None = None) -> list:
    """One :data:`CHAIN_HEAD` row (``check``: the last cell instead of pass/FAIL).
    Pure."""
    return [c.family, "no" if c.seen_in_training else "yes",
            "yes" if c.every_call_trained else "NO", len(c.new_edges), same_cell(c),
            check or ("pass" if c.ok else "FAIL")]


def chain_note() -> str:
    """The note under every chain table on the played held-out set. Pure."""
    from . import idtasks as IT

    return ("calls: every call in it made in some training chain; same as: another "
            "held-out family with the same chain. Held-out chains as played (ID-keyed, "
            "D26 (a)): H1 (" + IT.H1_LABEL + ") is H3's chain, search_documents + "
            "search_contacts -> share_document, on a contact named in full, so H1 = H3 "
            "is a named overlap, not a failure; any other overlap fails.")


# -- the fresh label check (D25) ----------------------------------------------------------------

LABEL_PER_STRATUM = 20
STRATA = (wf.ASK, "other kinds")


def stratum(kind: str) -> str:
    return wf.ASK if kind == wf.ASK else STRATA[1]


def label_draw(turns: list[dict], seed: int = 0, n: int = LABEL_PER_STRATUM) -> list[dict]:
    """D25's fresh check: ``n`` no-call turns of F5 ask and ``n`` of the other kinds
    (:func:`milestone11.no_call_turns`' dicts), only turns before any state change
    (``changed`` False; after one, rule v4 reads every no-call turn as final), each
    drawn at random with its own seeded RNG, in key order; each row gains ``stratum``
    and ``drawn``. Pure."""
    out = []
    for s in STRATA:
        mine = sorted((t for t in turns if stratum(t["kind"]) == s and not t["changed"]),
                      key=lambda t: t["key"])
        pick = random.Random(f"{seed}:gates:labels:{s}").sample(mine, min(n, len(mine)))
        drawn = f"{len(pick)} of the {len(mine)} {s} no-call turns before a state " \
                f"change, at random (seed {seed}), stratified"
        out += [t | {"stratum": s, "drawn": drawn} for t in pick]
    return sorted(out, key=lambda t: t["key"])


def counts_by_stratum(turns: list[dict]) -> Counter:
    return Counter(stratum(t["kind"]) for t in turns)


def no_call_turns(eps: list[Ep], source: str) -> list[dict]:
    """Every no-call turn of ``eps`` as :func:`milestone11.no_call_turns` writes it
    (``source``: the labels file's run name, D25's key by file; ``key``
    ``id:sample:turn``, the turn index counting prefilled turns; the rule's reading and
    whether the state had changed before it). Pure."""
    from .milestone11 import text_sha

    out = []
    for e in eps:
        changed = False
        for k, t in enumerate(e.turns):
            if t.kind in (E.QUESTION, E.FINAL):
                out.append({"source": source, "key": f"{e.task['id']}:{e.sample}:{k}",
                            "kind": e.task["kind"], "text": t.text, "sha256": text_sha(t.text),
                            "rule": t.kind, "changed": changed})
            changed |= t.changed
    return out
