"""Post 11's reading rules, model-free (plan §3b, §3f, §3h, §3i, D6, D19).

**Statistics are post 10's** (:mod:`tinytools.rlstats`, unchanged): per-task values per
seed, paired by test task, seed means, bootstrap 10,000 (``default_rng(0)``), 95%
percentile intervals; a side with one seed (the start, scored once) pairs with every
seed. :func:`reading` turns a difference into §3b's words with post 10's
:func:`rlstats.margin_label` (M = 5 points): **"differs"** needs the interval to exclude 0
**and** every seed pair to agree in sign (§3b: "a claim needs the interval to exclude 0
and all three seed pairs to agree"); an interval off 0 whose seed pairs disagree reads
"can't tell". "matches" (inside +/-M) and "matches, differs" (inside +/-M, off 0, seeds
agree) as post 10.

**The verdict** (:data:`VERDICT_RULES`, :func:`verdict`; one function gives the verdict
string, F7's title and F8's flow): the outcomes in order, the first that holds:

1. RL ahead, demonstrations matter only when free: RL - SFT-success differs above, and
   RL - oracle-SFT was read and does not differ above;
2. RL ahead regardless: both differ above (RL - oracle-SFT read);
3. ahead, within the margin: RL - SFT-success "matches, differs" above 0;
4. imitation is enough: RL - SFT-success "matches" or "matches, differs below" (inside
   +/-M either way, as the second dimension reads it; decided 2026-12-11);
5. SFT still ahead: RL - SFT-success differs below;
6. can't tell.

**A missing reading is never "not above"**: rules 1 and 2 are claims about
oracle-SFT, so both need RL - oracle-SFT to exist (condition ``oracle_read``); without
it they don't hold, and RL - SFT-success differing above falls through to "can't tell".
Every other condition needs its reading to *be* something ("differs above", "matches",
...), so a missing difference holds none of them; a missing RL - control leaves the
precondition unread: an RL-ahead outcome becomes "can't tell" (never "the loop, not
the reward", which no reading would support; :attr:`Verdict.reason` says why) and the
other outcomes stand; the second dimension reads "can't tell" when oracle-SFT -
SFT-success is missing.
The trained-chains qualifier needs primary 1's RL - SFT-success read (a missing primary
1 says nothing about the new dependencies), and the qualifiers whose input is missing
are listed in :attr:`Verdict.unread` (printed beside the verdict, never silently
dropped).

**Precondition** (read before the outcomes, §3b; decided 2026-12-11): RL's gain over its
shuffle control is shown only when RL - control on held-out success has its interval
above 0 **and** every seed pair agrees (each pair's difference above 0); otherwise no
outcome that says RL ahead (1-3) can be printed and the verdict reads "the loop, not the
reward" instead (:data:`LOOP`). This covers the control ahead of RL (an interval wholly
below 0 fails it) and an interval above 0 whose seed pairs disagree.

**Second dimension** (:func:`second_dimension`), printed with every outcome: oracle-SFT -
SFT-success "differs" above: "free demonstrations helped"; "matches" or "matches,
differs": "the source didn't matter"; anything else (below, or can't tell): "can't tell".

**Qualifiers** (:func:`qualifiers`): "learned the trained chains, not the new
dependencies" when RL - SFT-success differs above on primary 2 and not on primary 1;
"RL still improving at E" when RL's last-50-step slope interval (:func:`slope_interval`)
is above 0 **and** every seed's last-50 slope is above 0 (the seeds agree in sign, as
every other claim needs; decided 2026-12-11), each seed read over the interval's window;
unread unless every RL seed has a slope; and, on
the asking line per arm, "also asks on unambiguous requests" (:func:`asks_unambiguous`) when the arm's F1-F4/H1-H4 question rate minus the start's has
an interval above 0.

**Gate branches** (§3c's table, GATE-H 2026-12-10; :data:`BRANCHES`): each branch with
whether it fired and what it does to the reading, printed by ``ep-report``.

**G3** (§3i, :func:`g3`): from-the-request sampled success on the gate tasks minus the
start's on the same tasks and seeds, paired by task (each task's value its mean over its
G episodes), bootstrap 10,000: passes when the 95% lower bound is above 0. **lr and epoch
picks** (:func:`tie_pick`): post 10's tie rule (:func:`rlstats.lr_pick`'s: a difference
under 4 is a tie, a tie goes to the default) on success counts. **The budget**
(:func:`seed_hours`, :func:`fit_steps`): §3h's per-seed table, steps from the median s/step
x 1.25, the main run's cap, the 70-step floor.

Tested in ``tests/test_epstats.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import rlstats as S

MARGIN = S.MARGIN  # M = 5 points (D6)
N_SEEDS = 3  # every trained arm's seeds in the main run (§3b); quick runs pass their own
DIFFERS_ABOVE, DIFFERS_BELOW = "differs above", "differs below"
MATCHES_DIFFERS_ABOVE = "matches, differs above"
MATCHES_DIFFERS_BELOW = "matches, differs below"
MISSING = "missing"

# -- reading one difference --------------------------------------------------------------------


def reading(d: S.Diff | None, m: float = MARGIN) -> str:
    """§3b's word for one difference (module doc): "differs above" / "differs below" /
    "matches, differs above" / "matches, differs below" / "matches" / "can't tell"
    (and "missing" when there is no difference). Pure."""
    if d is None or math.isnan(d.lo) or math.isnan(d.hi):
        return MISSING
    label = S.margin_label(d, m)
    side = "above" if d.diff > 0 else "below"
    if label == S.DIFFERS:
        return f"differs {side}" if d.agree else S.CANT_TELL
    if label == f"{S.MATCHES}, {S.DIFFERS}":
        return f"matches, differs {side}" if d.agree else S.MATCHES
    return label


# -- the verdict ----------------------------------------------------------------------------------

AHEAD_FREE = "RL ahead, demonstrations matter only when free"
AHEAD_ALWAYS = "RL ahead regardless"
AHEAD_MARGIN = "ahead, within the margin"
ENOUGH = "imitation is enough"
SFT_AHEAD = "SFT still ahead"
CANT = "can't tell"
LOOP = "the loop, not the reward"
OUTCOMES = (AHEAD_FREE, AHEAD_ALWAYS, AHEAD_MARGIN, ENOUGH, SFT_AHEAD, CANT)
RL_AHEAD = (AHEAD_FREE, AHEAD_ALWAYS, AHEAD_MARGIN)  # the precondition guards these
STORY = {AHEAD_FREE: "Post 10 flips when demonstrations aren't free.",
         AHEAD_ALWAYS: "RL beat imitation even of perfect demonstrations.",
         AHEAD_MARGIN: "With a checker, filter-and-imitate did almost as well; RL slightly "
                       "ahead.",
         ENOUGH: "With a checker, filter-and-imitate did as well, in minutes of training.",
         SFT_AHEAD: "Post 10's finding holds even without free answers.",
         CANT: "Can't tell.",
         LOOP: "RL's gain over its shuffle control is not shown: the loop, not the reward."}

# Condition keys, in the order the report prints them.
COND_KEYS = ("pre", "sft_above", "oracle_read", "oracle_above", "sft_md_above", "sft_matches",
             "sft_below")
COND_TEXT = {"pre": "precondition: RL - control above 0, every seed pair agreeing",
             "sft_above": "RL - SFT-success differs above (held-out)",
             "oracle_read": "RL - oracle-SFT was read (held-out)",
             "oracle_above": "RL - oracle-SFT differs above (held-out)",
             "sft_md_above": "RL - SFT-success matches, differs above 0",
             "sft_matches": "RL - SFT-success matches (inside +/-M, either side)",
             "sft_below": "RL - SFT-success differs below"}
# (outcome, conditions that must hold, conditions that must not hold); first that holds.
# F8's flowchart reads this table.
VERDICT_RULES = ((AHEAD_FREE, ("sft_above", "oracle_read"), ("oracle_above",)),
                 (AHEAD_ALWAYS, ("sft_above", "oracle_read", "oracle_above"), ()),
                 (AHEAD_MARGIN, ("sft_md_above",), ()),
                 (ENOUGH, ("sft_matches",), ()),
                 (SFT_AHEAD, ("sft_below",), ()),
                 (CANT, (), ()))


def precondition(rl_control: S.Diff | None) -> bool:
    """§3b's precondition (module doc): RL - control's interval above 0 and every seed
    pair above 0. A missing reading fails it. Pure."""
    return (rl_control is not None and not math.isnan(rl_control.lo)
            and rl_control.lo > 0 and rl_control.agree)


def conditions(rl_sft: S.Diff | None, rl_oracle: S.Diff | None,
               rl_control: S.Diff | None) -> dict[str, bool]:
    """The verdict's conditions (keys :data:`COND_KEYS`) on primary 1's differences.
    Pure."""
    a, o = reading(rl_sft), reading(rl_oracle)
    pre = precondition(rl_control)
    return {"pre": pre, "sft_above": a == DIFFERS_ABOVE, "oracle_read": o != MISSING,
            "oracle_above": o == DIFFERS_ABOVE,
            "sft_md_above": a == MATCHES_DIFFERS_ABOVE, "sft_matches": a in (S.MATCHES, MATCHES_DIFFERS_BELOW),
            "sft_below": a == DIFFERS_BELOW}


@dataclass(frozen=True)
class Verdict:
    name: str  # an OUTCOMES entry or LOOP
    outcome: str  # the outcome the rules gave before the precondition
    held: tuple[tuple[str, bool], ...]
    second: str
    qualifiers: tuple[str, ...]
    unread: tuple[str, ...] = ()  # qualifiers whose input is missing (module doc)
    reason: str = ""  # why an RL-ahead outcome reads "can't tell" (control missing)

    @property
    def line(self) -> str:
        """The verdict string (F7's title): the name, the second dimension, the
        qualifiers."""
        q = "; ".join(self.qualifiers)
        return f"{self.name} ({self.second})" + (f"; {q}" if q else "")


def outcome(held: dict[str, bool]) -> str:
    """The first rule of :data:`VERDICT_RULES` that holds. Pure."""
    for name, need, not_all in VERDICT_RULES:
        if all(held[k] for k in need) and not (not_all and all(held[k] for k in not_all)):
            return name
    raise AssertionError("the last rule needs nothing")


HELPED, SOURCE_SAME = "free demonstrations helped", "the source didn't matter"


def second_dimension(oracle_sft: S.Diff | None) -> str:
    """oracle-SFT - SFT-success in words (module doc). Pure."""
    r = reading(oracle_sft)
    if r == DIFFERS_ABOVE:
        return HELPED
    if r in (S.MATCHES, MATCHES_DIFFERS_ABOVE, MATCHES_DIFFERS_BELOW):
        return SOURCE_SAME
    return CANT


TRAINED_ONLY = "learned the trained chains, not the new dependencies"
STILL_IMPROVING = "RL still improving at E"
ASKS_UNAMBIGUOUS = "also asks on unambiguous requests"


def _slope_unread(slope_iv, seed_slopes, n_seeds: int = N_SEEDS) -> bool:
    """The slope qualifier is unread without the interval or without a slope for every
    one of the ``n_seeds`` RL seeds (one seed's slope is not "every seed agrees").
    Pure."""
    return (slope_iv is None or any(math.isnan(x) for x in slope_iv) or not seed_slopes
            or len(seed_slopes) != n_seeds or any(math.isnan(x) for x in seed_slopes))


def still_improving(slope_iv: tuple[float, float] | None,
                    seed_slopes: tuple[float, ...] | None, n_seeds: int = N_SEEDS) -> bool:
    """"RL still improving at E" (module doc): the seed-mean slope's interval above 0 and
    every one of the ``n_seeds`` seeds' last-50 slope above 0. Pure."""
    if _slope_unread(slope_iv, seed_slopes, n_seeds):
        return False
    return slope_iv[0] > 0 and all(x > 0 for x in seed_slopes)


def qualifiers(rl_sft_p1: S.Diff | None, rl_sft_p2: S.Diff | None,
               slope_iv: tuple[float, float] | None,
               seed_slopes: tuple[float, ...] | None = None,
               n_seeds: int = N_SEEDS) -> tuple[str, ...]:
    """The verdict line's coded qualifiers (module doc); ``seed_slopes``: each seed's
    last-50 slope, one per RL seed (``n_seeds`` of them). Pure."""
    out = []
    p1 = reading(rl_sft_p1)
    if reading(rl_sft_p2) == DIFFERS_ABOVE and p1 not in (DIFFERS_ABOVE, MISSING):
        out.append(TRAINED_ONLY)
    if still_improving(slope_iv, seed_slopes, n_seeds):
        out.append(STILL_IMPROVING)
    return tuple(out)


def unread_qualifiers(rl_sft_p1: S.Diff | None, rl_sft_p2: S.Diff | None,
                      slope_iv: tuple[float, float] | None,
                      seed_slopes: tuple[float, ...] | None = None,
                      n_seeds: int = N_SEEDS) -> tuple[str, ...]:
    """The verdict line's qualifiers that could not be read: an input is missing (module
    doc; the slope qualifier needs the interval and a slope for each of the ``n_seeds``
    RL seeds). Pure."""
    out = []
    if MISSING in (reading(rl_sft_p1), reading(rl_sft_p2)):
        out.append(TRAINED_ONLY)
    if _slope_unread(slope_iv, seed_slopes, n_seeds):
        out.append(STILL_IMPROVING)
    return tuple(out)


PRE_UNREAD = "precondition unread: no RL - control reading on held-out success"


def verdict(rl_sft: S.Diff | None, rl_oracle: S.Diff | None, rl_control: S.Diff | None,
            oracle_sft: S.Diff | None, rl_sft_p2: S.Diff | None = None,
            slope_iv: tuple[float, float] | None = None,
            seed_slopes: tuple[float, ...] | None = None,
            n_seeds: int = N_SEEDS) -> Verdict:
    """The verdict (module doc), from primary 1's differences (``rl_sft_p2``: primary 2's
    RL - SFT-success, for the qualifier; ``seed_slopes``: each RL seed's last-50 slope,
    ``n_seeds`` of them). A missing RL - control leaves the precondition unread: an
    RL-ahead outcome becomes "can't tell" with :data:`PRE_UNREAD` as the reason (never
    :data:`LOOP`, a claim no reading supports); the outcomes that don't
    say RL ahead stand, as §3b's precondition guards only those. Pure."""
    held = conditions(rl_sft, rl_oracle, rl_control)
    out = outcome(held)
    reason = ""
    if reading(rl_control) == MISSING:
        name = out
        if out in RL_AHEAD:
            name, reason = CANT, PRE_UNREAD
    else:
        name = LOOP if out in RL_AHEAD and not held["pre"] else out
    return Verdict(name, out, tuple((k, held[k]) for k in COND_KEYS),
                   second_dimension(oracle_sft),
                   qualifiers(rl_sft, rl_sft_p2, slope_iv, seed_slopes, n_seeds),
                   unread_qualifiers(rl_sft, rl_sft_p2, slope_iv, seed_slopes, n_seeds),
                   reason)


def asks_unambiguous(arm_minus_start: S.Diff | None) -> bool:
    """The asking line's qualifier: the arm's question rate on F1-F4/H1-H4 minus the
    start's, interval above 0. Pure."""
    return arm_minus_start is not None and not math.isnan(arm_minus_start.lo) and \
        arm_minus_start.lo > 0


def asks_cell(arm_minus_start: S.Diff | None) -> str:
    """The asking qualifier as a table cell: "fires", "-" (read, doesn't fire) or
    "missing" (no reading: never printed as "doesn't fire"). Pure."""
    if reading(arm_minus_start) == MISSING:
        return MISSING
    return "fires" if asks_unambiguous(arm_minus_start) else "-"


# -- ratios and within-arm drops ------------------------------------------------------------------


def ratio_diff(name: str, a_name: str, a_num: list[list[float]], a_den: list[list[float]],
               b_name: str, b_num: list[list[float]], b_den: list[list[float]],
               resamples: int = S.RESAMPLES, seed: int = S.BOOT_SEED, level: int = S.LEVEL
               ) -> S.Diff | None:
    """Arm a minus arm b on a **ratio over items** (sum of numerators / sum of
    denominators per seed; the arm's value the mean over its seeds), in points, as
    :func:`rlstats.compare` reads a mean: paired by item (seed s of a with seed s of b, a
    one-seed side with every seed), the interval from resampling items
    (``default_rng(seed)``, percentile; resamples where a side's denominator is 0 are
    dropped). M3's "share of successes after a question": numerator win-after-a-question,
    denominator win, per task. None when a side has no denominator. Pure."""
    def val(num, den, idx=None):
        out = []
        for n, d in zip(num, den, strict=True):
            n, d = np.asarray(n, float), np.asarray(d, float)
            if idx is not None:
                n, d = n[idx], d[idx]
            sd = d.sum(axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out.append(np.where(sd > 0, n.sum(axis=-1) / np.where(sd > 0, sd, 1), np.nan))
        return np.mean(out, axis=0)

    if len(a_num) != len(b_num) and 1 not in (len(a_num), len(b_num)):
        raise ValueError("seed lists must pair")
    va, vb = float(val(a_num, a_den)), float(val(b_num, b_den))
    if math.isnan(va) or math.isnan(vb):
        return None
    n_items = len(a_num[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_items, size=(resamples, n_items))
    d = val(a_num, a_den, idx) - val(b_num, b_den, idx)
    d = d[~np.isnan(d)]
    tail = (100 - level) / 2
    lo, hi = np.percentile(d, [tail, 100 - tail]) if len(d) else (math.nan, math.nan)
    k = max(len(a_num), len(b_num))
    pairs = []
    for s in range(k):
        i, j = min(s, len(a_num) - 1), min(s, len(b_num) - 1)
        pa = float(val([a_num[i]], [a_den[i]]))
        pb = float(val([b_num[j]], [b_den[j]]))
        pairs.append(100 * (pa - pb))
    return S.Diff(name, a_name, b_name, 100 * va, 100 * vb, 100 * float(lo), 100 * float(hi),
                  tuple(pairs))


def drop_within(name: str, plus_ids: list[str], minus_ids: list[str],
                per_seed: list[list[float]]) -> tuple[float, float, float, tuple[float, ...]]:
    """(value, lo, hi, per seed) in points of one arm's mean over ``plus_ids`` minus its
    mean over ``minus_ids`` (``per_seed``: values on ``plus_ids + minus_ids``, in that
    order), each set resampled on its own (:class:`rlstats.Quantity` with sides, one
    stratum; post 10's bootstrap). Recovery's drop: un-injected minus injected. Pure."""
    q = S.Quantity(name, tuple("all" for _ in (*plus_ids, *minus_ids)),
                   tuple([S.PLUS] * len(plus_ids) + [S.MINUS] * len(minus_ids)))
    return S.one_arm(q, per_seed)


# §3c's branch table as GATE-H read it (2026-12-10): (branch, fired, what it does to the
# reading). The CUDA re-read at Milestone 1 re-applies them (critique v05 M4).
BRANCHES = (
    ("a kind under 15% mixed from L (F3 likely)", False,
     "stays in training as a zero-signal kind (D16); none"),
    ("a kind 90%+ from L", False, "its L starts become R starts (schedule only)"),
    ("injected tasks under 15% mixed from L (D15)", True,
     "X starts on X-eligible tasks; recovery stays a test-from-R row; X's signal is "
     "'retry a shown correct call'"),
    ("F5-ask or F5-twin fails its line", False, "back to the author"),
    ("G2 fails", False, "G3 decides"),
)


# -- slopes ------------------------------------------------------------------------------------


def slope_interval(values: list[float], resamples: int = S.RESAMPLES, seed: int = S.BOOT_SEED,
                   level: int = S.LEVEL) -> tuple[float, float, float]:
    """(slope, lo, hi) of ``values`` against 0, 1, 2, ... (per step), the interval from
    a bootstrap of (step, value) pairs (``default_rng(seed)``, percentile). RL's
    last-50 reading passes the seed-mean reward of its last 50 steps. Pure."""
    from .grpo import slope

    n = len(values)
    if n < 3:
        return slope(values), math.nan, math.nan
    x = np.arange(n, dtype=float)
    y = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    xs, ys = x[idx], y[idx]
    mx, my = xs.mean(axis=1, keepdims=True), ys.mean(axis=1, keepdims=True)
    sxx = ((xs - mx) ** 2).sum(axis=1)
    ok = sxx > 0
    b = ((xs - mx) * (ys - my)).sum(axis=1)[ok] / sxx[ok]
    tail = (100 - level) / 2
    lo, hi = np.percentile(b, [tail, 100 - tail]) if len(b) else (math.nan, math.nan)
    return slope(values), float(lo), float(hi)


# -- G3 -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class G3:
    tasks: int
    arm: float  # mean success, points
    start: float
    diff: float
    lo: float
    hi: float

    @property
    def passed(self) -> bool:
        return self.lo > 0


def per_task_means(rows: list[dict], ids: list[str]) -> list[float]:
    """Each task's mean success over its episodes, in ``ids`` order. Pure."""
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r["id"], []).append(float(r["success"]))
    missing = [i for i in ids if i not in by]
    if missing:
        raise ValueError(f"{len(missing)} tasks have no episodes (e.g. {missing[0]})")
    return [sum(by[i]) / len(by[i]) for i in ids]


def g3(arm_rows: list[dict], start_rows: list[dict], ids: list[str]) -> G3:
    """G3 (module doc) on the tasks ``ids``. Pure."""
    a, b = per_task_means(arm_rows, ids), per_task_means(start_rows, ids)
    q = S.Quantity("G3", tuple("all" for _ in ids))
    lo, hi = q.bootstrap([x - y for x, y in zip(a, b, strict=True)])
    va, vb = q.value(a), q.value(b)
    return G3(len(ids), 100 * va, 100 * vb, 100 * (va - vb), 100 * lo, 100 * hi)


def tie_pick(scores: dict, default, tie: int = 4, unit: str = "episodes") -> tuple[object, str]:
    """Post 10's tie rule (:func:`rlstats.lr_pick`) on any two settings: the higher score
    wins, a difference under ``tie`` is a tie, a tie goes to ``default``. Pure."""
    (a, ra), (b, rb) = sorted(scores.items())
    if abs(ra - rb) < tie:
        return default, f"tie ({abs(ra - rb)} under {tie} {unit}): {default:g}"
    win = a if ra > rb else b
    return win, f"{win:g} by {abs(ra - rb)} {unit}"


def lr_forward(passed: dict[float, bool], successes: dict[float, int], default: float = 1e-5
               ) -> tuple[float | None, str]:
    """§3i "which lr goes forward": both pass G3, post 10's tie rule on their G3 success
    counts; one passes, that one; neither, None (back to the author). Pure."""
    ok = [lr for lr, p in passed.items() if p]
    if len(ok) == 2:
        return tie_pick(successes, default)
    if len(ok) == 1:
        return ok[0], f"{ok[0]:g}: the only lr that passes G3"
    return None, "neither lr passes G3: back to the author before the pre-registration"


# -- the budget (§3h) ------------------------------------------------------------------------------

PRICE = S.PRICE  # $/h, 1x A100 40 GB (the runner reads the live price)
MAIN_CAP = 52.0  # the main run's dollars (D4 as amended)
SEEDS = 3
FLOOR = 70  # the 70-step floor (§3h, critique B4)
SIZING = 1.25  # steps fitted from the median s/step x this (D4, critique H5)
SFT_TRAININGS_H = 0.35  # five SFT trainings per seed (§3h's 0.25-0.35, the slow end)
SETUP_H = 1.2  # 2-3 experiments per seed (§3h's 0.8-1.2, the slow end)
SCORED_TRAINED, SCORED_HELDOUT = 750, 600
SCORED_ARMS = 6  # RL, control, SFT-success, SFT->RL, SFT-unfiltered, oracle-SFT
CHECKPOINTS = 4  # RL and SFT-success at E/4 and E/2


@dataclass(frozen=True)
class Budget:
    steps: int
    hours_per_seed: float
    cost: float
    floor_holds: bool
    max_hours: float  # per seed (sum of its experiments), from the p95


def seed_hours(steps: int, s_step: float, s_gen_step: float, s_scored: float) -> float:
    """§3h's per-seed hours at ``steps``: RL and control (``s_step`` each), SFT-success's
    sampling (generation only, ``s_gen_step`` a step), SFT->RL's RL half, five SFT
    trainings, the scorings (6 arms x 1,350 + 4 checkpoints x 600 episodes at
    ``s_scored`` s each, greedy) and setup. Pure."""
    rl = 2 * steps * s_step + (steps - steps // 2) * s_step
    sampling = steps * s_gen_step
    scoring = (SCORED_ARMS * (SCORED_TRAINED + SCORED_HELDOUT)
               + CHECKPOINTS * SCORED_HELDOUT) * s_scored
    return (rl + sampling + scoring) / 3600 + SFT_TRAININGS_H + SETUP_H


def fit_steps(median_step: float, p95_step: float, gen_step: float, s_scored: float,
              cap: float = MAIN_CAP, price: float = PRICE, limit: int = 400) -> Budget:
    """The most steps whose three seeds fit ``cap`` at the median s/step x
    :data:`SIZING` (generation likewise), and ``max_hours`` per seed from the p95. Pure."""
    best = 0
    for k in range(1, limit + 1):
        h = seed_hours(k, median_step * SIZING, gen_step * SIZING, s_scored)
        if SEEDS * h * price <= cap:
            best = k
        else:
            break
    h = seed_hours(best, median_step * SIZING, gen_step * SIZING, s_scored)
    return Budget(best, h, SEEDS * h * price, best >= FLOOR,
                  seed_hours(best, p95_step, gen_step * p95_step / max(median_step, 1e-9),
                             s_scored))
