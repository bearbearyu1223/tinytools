"""Post 11's start-state schedule (plan §3c2, D13-D15, D20).

**One schedule per seed, shared by every arm of that seed** (§3b, D20): RL, the shuffle
control, SFT-success (it samples the same pairs), SFT->RL (its RL half takes the second
half, :meth:`Schedule.half`), and oracle-SFT / SFT-unfiltered match it per start state. It
is a pure function of the seed, the number of steps and the pool (:func:`build`); no
argument names an arm, so no arm can get another list.

**The pool** (:func:`gates.schedule_pool`): train's training-kind tasks less the 120
gate-set tasks (sha256 :data:`gates.GATE_SHA256`; §3i, M5): 4,880 tasks, F1-F4 980 each
and F5 960 (ask and twin 480 each). The gate set is never in a schedule
(:func:`gate_tasks_in`, printed by the gate report and every run).

**Tasks.** The pool's ids, sorted, shuffled by ``Random(f"{seed}:post11:schedule:order:
{epoch}")``, then taken :data:`gates.GROUPS_PER_STEP` (16) a step in that order, so no
task repeats until the pool is spent (4,880 = 305 steps of 16, beyond any planned run);
a pass whose rest is shorter than a step is dropped and the next pass starts (no task
twice in a step). The family mix is the pool's, about 1/5 each.

**Start states** (D14 (a), decided 2026-12-09): each pair's start is drawn once for its
whole group, in pair order, from ``Random(f"{seed}:post11:schedule:start")``: **L with
probability 1/2** (:data:`gates.L_SHARE`), R otherwise, for the whole run. Then the
branches GATE-H read on the laptop (2026-12-10):

- **D15 fired** (:data:`D15_FIRED`; G1.4: injected tasks mixed from L 0 of 26
  X-eligible): an L draw on an X-eligible task (:func:`gates.x_eligible`: injected, not
  F5 ask) becomes **X** (after the oracle's failed act call); F5-ask injected tasks keep
  L (critique v05 H7).
- **§3c's 90% branch** (:data:`NEAR_ALL_KINDS`, empty: no kind read 90%+ from L): a
  listed kind's L draws become R, for every arm.

Both draws are sequential, so a run of N steps is the first N steps of any longer run of
the same seed (:func:`build` is prefix-stable; a test checks it), and the E/4, E/2
budget checkpoints see the same mix as E. The schedule's sha256 (:meth:`Schedule.digest`)
goes in every run's record; the realised shares print per step, per family and per start
(:func:`step_counts`, :func:`family_counts`).

Pure; tested in ``tests/test_curriculum.py``.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass

from . import gates as G
from . import workflows as wf

D15_FIRED = True  # GATE-H 2026-12-10: G1.4 0 of 26 X-eligible from L -> X starts
NEAR_ALL_KINDS: tuple[str, ...] = ()  # §3c's 90% branch: none fired (GATE-H 2026-12-10)
FAMILIES = ("F1", "F2", "F3", "F4", "F5")


@dataclass(frozen=True)
class Pair:
    """One group of a step: a pool task and the state its episodes start from."""

    task_id: str
    kind: str
    family: str
    inject: bool
    start: str  # gates.L, X or R


@dataclass(frozen=True)
class Schedule:
    seed: int
    per_step: int
    l_share: float
    d15: bool
    near_all: tuple[str, ...]
    steps: tuple[tuple[Pair, ...], ...]

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def pairs(self) -> list[Pair]:
        return [p for s in self.steps for p in s]

    def digest(self) -> str:
        """sha256 of the pairs in order, one line per step (``id:start`` pairs)."""
        text = "\n".join(" ".join(f"{p.task_id}:{p.start}" for p in s) for s in self.steps)
        return hashlib.sha256(text.encode()).hexdigest()

    def half(self, which: int) -> tuple[tuple[Pair, ...], ...]:
        """The first (``which`` 1) or second (2) half of the steps: SFT->RL's SFT phase
        reuses SFT-success's first-half samples, its RL half takes the second half's
        pairs (D20). An odd count gives the extra step to the second half."""
        if which not in (1, 2):
            raise ValueError("half 1 or 2")
        k = len(self.steps) // 2
        return self.steps[:k] if which == 1 else self.steps[k:]


def start_of(task: dict, coin: str, d15: bool = D15_FIRED,
             near_all: tuple[str, ...] = NEAR_ALL_KINDS) -> str:
    """A pair's start from its L/R draw and the branches (module doc). Pure."""
    if coin == G.R:
        return G.R
    if G.gate_kind(task) in near_all:
        return G.R
    if d15 and G.x_eligible(task):
        return G.X
    return G.L


def build(pool: list[dict], seed: int, steps: int, per_step: int = G.GROUPS_PER_STEP,
          l_share: float = G.L_SHARE, d15: bool = D15_FIRED,
          near_all: tuple[str, ...] = NEAR_ALL_KINDS) -> Schedule:
    """The schedule (module doc). Pure."""
    if steps < 0 or per_step < 1 or per_step > len(pool):
        raise ValueError(f"{steps} steps of {per_step} from a pool of {len(pool)}")
    by_id = {t["id"]: t for t in pool}
    ids = sorted(by_id)
    coin = random.Random(f"{seed}:post11:schedule:start")
    order: list[str] = []
    epoch, cursor = -1, 0
    out = []
    for _ in range(steps):
        if cursor + per_step > len(order):
            epoch += 1
            order = list(ids)
            random.Random(f"{seed}:post11:schedule:order:{epoch}").shuffle(order)
            cursor = 0
        step = []
        for i in order[cursor:cursor + per_step]:
            t = by_id[i]
            draw = G.L if coin.random() < l_share else G.R
            step.append(Pair(i, t["kind"], t["family"], bool(t["inject"]),
                             start_of(t, draw, d15, near_all)))
        cursor += per_step
        out.append(tuple(step))
    return Schedule(seed, per_step, l_share, d15, tuple(near_all), tuple(out))


def pool_and_gate(splits: dict | None = None) -> tuple[list[dict], set[str]]:
    """(the schedule pool, the gate set's ids); refuses a gate set that is not the
    pinned one."""
    splits = wf.generate(wf.DEFAULT_SEED) if splits is None else splits
    raw, items = G.gate_set(splits)
    if G.gate_sha(raw) != G.GATE_SHA256:
        raise ValueError("the gate set's sha256 is not the pinned one")
    ids = {t["id"] for t in items}
    return G.schedule_pool(splits["train"], ids), ids


def for_seed(seed: int, steps: int, per_step: int = G.GROUPS_PER_STEP,
             splits: dict | None = None) -> Schedule:
    """Seed ``seed``'s schedule from the pinned pool: what every arm of the seed reads."""
    pool, _ = pool_and_gate(splits)
    return build(pool, seed, steps, per_step)


def gate_tasks_in(schedule: Schedule, gate_ids: set[str]) -> int:
    """Pairs whose task is a gate task (must be 0). Pure."""
    return sum(p.task_id in gate_ids for p in schedule.pairs)


def step_counts(schedule: Schedule) -> list[dict[str, int]]:
    """Per step: groups from each start. Pure."""
    return [{s: sum(p.start == s for p in st) for s in G.STARTS} for st in schedule.steps]


def family_counts(schedule: Schedule) -> dict[str, dict[str, int]]:
    """{family: {start: groups}} over the whole schedule (F5's two kinds pooled). Pure."""
    out = {f: {s: 0 for s in G.STARTS} for f in FAMILIES}
    for p in schedule.pairs:
        out[p.family][p.start] += 1
    return out


def kind_counts(schedule: Schedule) -> dict[str, Counter]:
    """{gate kind: Counter of starts} (F1 pooled, F5 ask and twin apart). Pure."""
    out: dict[str, Counter] = {k: Counter() for k in G.GATE_KINDS}
    for p in schedule.pairs:
        out[p.kind if p.family == "F5" else p.family][p.start] += 1
    return out


def x_problems(schedule: Schedule) -> list[str]:
    """Pairs whose start breaks §3c2's rules: X on a task that is not X-eligible
    (clean, or F5 ask), or, with D15 on, an X-eligible task from L. Pure."""
    out = []
    for p in schedule.pairs:
        eligible = p.inject and p.kind != wf.ASK
        if p.start == G.X and not eligible:
            out.append(f"{p.task_id}: X on {p.kind}, inject {p.inject}")
        if schedule.d15 and eligible and p.start == G.L:
            out.append(f"{p.task_id}: L on an X-eligible task with D15 on")
    return out


def report_schedule(rep, schedule: Schedule, gate_ids: set[str], *, per_step: bool) -> None:
    """The schedule's settings, its exclusion check and its realised shares (and, with
    ``per_step``, one row per step)."""
    pairs = schedule.pairs
    n = len(pairs)
    rep.kv("schedule seed, steps x groups", f"{schedule.seed}, {len(schedule)} x "
           f"{schedule.per_step} = {n} (task, start) pairs", wrap=True)
    rep.kv("  sha256", schedule.digest()[:16])
    rep.kv("  rule", f"D14 (a): L with probability {schedule.l_share:g}, else R, per "
           "group, for the whole run", wrap=True)
    rep.kv("  D15 (X on X-eligible tasks)", "on: GATE-H, 2026-12-10" if schedule.d15
           else "off")
    rep.kv("  90% branch (L -> R)", ", ".join(schedule.near_all) or "none fired")
    rep.kv("  gate tasks in it", f"{gate_tasks_in(schedule, gate_ids)} of {n} pairs")
    c = Counter(p.start for p in pairs)
    rep.kv("  realised starts", ", ".join(f"{s} {c[s]} ({100 * c[s] / n:.1f}%)" if n
                                          else f"{s} 0" for s in G.STARTS), wrap=True)
    fam = family_counts(schedule)
    rep.table(["family", *G.STARTS, "all"],
              [[f, *[fam[f][s] for s in G.STARTS], sum(fam[f].values())] for f in FAMILIES])
    rep.note("Groups per family and start over the whole schedule. X replaces an L draw "
             "on injected tasks except F5 ask (D15); F5-ask injected tasks keep L. Every "
             "arm of this seed reads this list (D20); the gate set is never in it.",
             wrap=True)
    if per_step:
        rep.blank()
        rows = []
        for k, (st, cnt) in enumerate(zip(schedule.steps, step_counts(schedule),
                                          strict=True)):
            fams = Counter(p.family for p in st)
            rows.append([k + 1, *[cnt[s] for s in G.STARTS], *[fams[f] for f in FAMILIES]])
        rep.table(["step", *G.STARTS, *FAMILIES], rows)
        rep.note("Per step: groups from each start, and per family.", wrap=True)
