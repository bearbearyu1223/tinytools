"""Post 10's reading rules, model-free (fixed before the run): the statistics behind
``grpo-report`` and the budget behind ``milestone1``.

**Quantities** (:class:`Quantity`). Every primary is a function of per-item values (a 0/1
call, right or declined indicator, or its mean over seeds), linear in them:

* a plain share: the mean over items (ours: right on the 800 call tasks; declined on
  the 200 no-tool-fits tasks);
* a stratified discrimination: items carry a stratum (a job for D_R, an operation family
  for D_near, one stratum for the whole set or BFCL) and a side (+: a call is needed,
  -: it isn't); the value is the mean over strata with both sides of (mean on + minus
  mean on -). c+ and c- of the same strata are the side means averaged over strata.

**Paired by item.** Arm a minus arm b on the same items is the quantity of the per-item
differences (it is linear), so one resample of items serves both arms.

**Bootstrap** (post 9's): 10,000 resamples, ``numpy.random.default_rng(0)``
created afresh for each comparison, 95% percentile interval. For a stratified quantity
items are resampled **within each (stratum, side) cell** ("bootstrap within job and
side"), so every resample keeps each cell's size; a plain share resamples the items.

**Claims**: a difference is claimed only if its interval excludes 0 **and**
every seed pair's own difference has the sign of the mean (:func:`signs_agree`; a pair
at exactly 0 does not agree). **Margins**: against SFT-same, "matches" if the
interval lies inside +/- M (M = 5 points), "differs" if it excludes 0, otherwise "can't
tell"; an interval that is both inside the margin and off 0 reads "matches, differs".
Half-widths are printed beside every label.

**The verdict** (two levels, evaluated in order, the first that holds is it):
:func:`verdict`. **Stage 2's rule**: :func:`stage2_rule`. Rule 3's "can't tell"
reads only primary 5's c+ and c- rows (on R and on the near-miss pairs,
:data:`CANT_TELL_ROWS`; a review's fix, 2026-11-25): D_R and D_near are expected to
read can't tell, and counting them made rules 4 and 5 unreachable. Rule 4's KL is
**recomputed in float32** (``grpo-kl32``, :mod:`tinytools.kl32`; a review's fix,
2026-11-25): the exact per-token KL(policy || start) over the reply tokens of each RL
seed's last 50 steps, averaged over the RL seeds; it fires when that is under
:data:`KL_MOVEMENT` (0.01, a placeholder fixed before the run). The KL training logs (bf16 on the GPU)
is printed beside it, not used: with |B| ~ 1e-5 the bf16 logged KL reads about the same
whatever the movement (MPS bf16, ``grpo-kl32-check``); not usable for rule 4. Nor is
Milestone 1's lr-1e-9 floor (it reads 0: an update that small is under a bf16 ulp). A
missing fp32 KL leaves "kept the habit" undecided (no design written).

**The budget**: :func:`plan_budget` sets the main run's steps from
Milestone 1's p95 seconds per step so that (a) no experiment can be cut by its
``max_hours`` (6), (b) the main run's hours fit $34 and (c) stage 2's fit $15, at the
price; the main run is one experiment per seed (start scoring, RL, SFT-same, control),
stage 2 one per seed. Every GRPO hour carries a 10% margin on top of the p95.

Tested in ``tests/test_rlstats.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RESAMPLES = 10_000
BOOT_SEED = 0
LEVEL = 95
MARGIN = 5.0  # M = X = 5 points (fixed before the run)
KL_MOVEMENT = 0.01  # stage 2 rule 4: fp32 KL from the start, last 50 steps (placeholder)
THIN_GROUPS = 200  # stage 2 rule 3: the gate (2026-11-25; Milestone 1 gave 228 at 170 steps)
GATE = 200  # Milestone 1's gate: expected informative one-tool-fits groups (fixed before the run)
ALREADY_CALLS = 0.80  # the branch table: the start already calls on our one-tool fits

PLUS, MINUS = "+", "-"


# -- quantities ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Quantity:
    """Which items a quantity reads, and how: ``strata[i]`` and ``sides[i]`` per item
    (``sides`` None: a plain share over the items). ``part``: "d" (the discrimination),
    "plus" or "minus" (that side's stratified mean)."""

    name: str
    strata: tuple[str, ...]
    sides: tuple[str, ...] | None = None
    part: str = "d"

    def __post_init__(self):
        if self.sides is not None and len(self.sides) != len(self.strata):
            raise ValueError("one side per item")
        if self.part not in ("d", "plus", "minus"):
            raise ValueError(f"unknown part {self.part!r}")

    @property
    def n(self) -> int:
        return len(self.strata)

    def cells(self) -> dict[tuple[str, str], list[int]]:
        """(stratum, side) -> item indices; a plain share is one cell."""
        out: dict[tuple[str, str], list[int]] = {}
        for i, s in enumerate(self.strata):
            out.setdefault((s, PLUS if self.sides is None else self.sides[i]), []).append(i)
        return out

    def strata_used(self) -> list[str]:
        """Strata with items on both sides (a stratified quantity), in first-seen order."""
        c = self.cells()
        return [s for s in dict.fromkeys(self.strata) if (s, PLUS) in c and (s, MINUS) in c]

    def value(self, values) -> float:
        """The quantity on per-item ``values`` (any real numbers), in [0, 1] units."""
        v = np.asarray(values, dtype=float)
        if len(v) != self.n:
            raise ValueError(f"{self.name}: {len(v)} values for {self.n} items")
        if self.sides is None:
            return float(v.mean()) if len(v) else math.nan
        c = self.cells()
        used = self.strata_used()
        if not used:
            return math.nan
        plus = [v[c[(s, PLUS)]].mean() for s in used]
        minus = [v[c[(s, MINUS)]].mean() for s in used]
        return float({"d": np.mean(plus) - np.mean(minus), "plus": np.mean(plus),
                      "minus": np.mean(minus)}[self.part])

    def bootstrap(self, values, resamples: int = RESAMPLES, seed: int = BOOT_SEED,
                  level: int = LEVEL) -> tuple[float, float]:
        """Percentile interval of the quantity over resamples within each cell."""
        v = np.asarray(values, dtype=float)
        if len(v) == 0 or (self.sides is not None and not self.strata_used()):
            return math.nan, math.nan  # nothing to resample (a tiny quick set)
        rng = np.random.default_rng(seed)
        cells = self.cells()
        if self.sides is None:
            idx = rng.integers(0, len(v), size=(resamples, len(v)))
            stats = v[idx].mean(axis=1)
        else:
            used = self.strata_used()
            means = {}
            for key in sorted(cells):
                if key[0] not in used:
                    continue
                ix = np.asarray(cells[key])
                pick = rng.integers(0, len(ix), size=(resamples, len(ix)))
                means[key] = v[ix[pick]].mean(axis=1)
            plus = np.mean([means[(s, PLUS)] for s in used], axis=0)
            minus = np.mean([means[(s, MINUS)] for s in used], axis=0)
            stats = {"d": plus - minus, "plus": plus, "minus": minus}[self.part]
        tail = (100 - level) / 2
        lo, hi = np.percentile(stats, [tail, 100 - tail])
        return float(lo), float(hi)

    def without(self, drop: set[int]) -> tuple["Quantity", list[int]]:
        """The quantity on the items not in ``drop`` (indices), and the kept indices."""
        keep = [i for i in range(self.n) if i not in drop]
        return Quantity(self.name, tuple(self.strata[i] for i in keep),
                        None if self.sides is None else tuple(self.sides[i] for i in keep),
                        self.part), keep


# -- comparisons --------------------------------------------------------------------------


def seed_mean(per_seed: list[list[float]]) -> list[float]:
    """Per item, the mean over seeds (``per_seed[s][i]``)."""
    if not per_seed or any(len(x) != len(per_seed[0]) for x in per_seed):
        raise ValueError("every seed must cover the same items")
    return [sum(c) / len(c) for c in zip(*per_seed, strict=True)]


def signs_agree(pairs: list[float], mean: float) -> bool:
    """Every seed pair's difference has the mean's sign (a 0 on either side never agrees)."""
    if not pairs or mean == 0:
        return False
    return all((p > 0) == (mean > 0) and p != 0 for p in pairs)


@dataclass(frozen=True)
class Diff:
    """Arm a minus arm b on one quantity, in points (x 100)."""

    quantity: str
    a: str
    b: str
    value_a: float
    value_b: float
    lo: float
    hi: float
    pairs: tuple[float, ...]  # per seed pair, a_s - b_s

    @property
    def diff(self) -> float:
        return self.value_a - self.value_b

    @property
    def half_width(self) -> float:
        return (self.hi - self.lo) / 2

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0

    @property
    def agree(self) -> bool:
        return signs_agree(list(self.pairs), self.diff)

    @property
    def claim(self) -> bool:
        return self.excludes_zero and self.agree


def compare(q: Quantity, a_name: str, a: list[list[float]], b_name: str,
            b: list[list[float]]) -> Diff:
    """``a``, ``b``: per seed, per item values (seed s of a pairs with seed s of b; a
    side with one seed, such as an untrained model, pairs with every seed of the other)."""
    if len(a) != len(b) and 1 not in (len(a), len(b)):
        raise ValueError("seed lists must pair")
    ma, mb = seed_mean(a), seed_mean(b)
    lo, hi = q.bootstrap([x - y for x, y in zip(ma, mb, strict=True)])
    n = max(len(a), len(b))
    pairs = tuple(100 * (q.value(a[min(s, len(a) - 1)]) - q.value(b[min(s, len(b) - 1)]))
                  for s in range(n))
    return Diff(q.name, a_name, b_name, 100 * q.value(ma), 100 * q.value(mb), 100 * lo,
                100 * hi, pairs)


def one_arm(q: Quantity, per_seed: list[list[float]]) -> tuple[float, float, float,
                                                               tuple[float, ...]]:
    """(value, lo, hi, per-seed values) of one arm, in points: the arm's own interval
    (the verdict reads D_near and D_R "at RL", not only their change)."""
    m = seed_mean(per_seed)
    lo, hi = q.bootstrap(m)
    return 100 * q.value(m), 100 * lo, 100 * hi, tuple(100 * q.value(s) for s in per_seed)


MATCHES, DIFFERS, CANT_TELL = "matches", "differs", "can't tell"


def margin_label(d: Diff, m: float = MARGIN) -> str:
    """The equivalence reading against SFT-same (module doc)."""
    inside = d.lo > -m and d.hi < m
    if inside and d.excludes_zero:
        return f"{MATCHES}, {DIFFERS}"
    if inside:
        return MATCHES
    if d.excludes_zero:
        return DIFFERS
    return CANT_TELL


# -- the verdict -----------------------------------------------------------------------------

READ_TOOL = "read the tool"
READS_APP = "reads the app, not the operation"
FLIPPED = "flipped the rule"
KEPT = "kept the habit"
INCONCLUSIVE = "inconclusive"
VERDICTS = (READ_TOOL, READS_APP, FLIPPED, KEPT, INCONCLUSIVE)


@dataclass(frozen=True)
class VerdictInputs:
    """Everything the verdict reads, in points. ``*_rl``: (value, lo, hi, per seed) of the
    RL arm alone; the rest are RL - start :class:`Diff` s."""

    d_near_rl: tuple[float, float, float, tuple[float, ...]]
    d_near_change: Diff
    d_r_rl: tuple[float, float, float, tuple[float, ...]]
    bar: float  # the domain-identity row's D_R (the pre-registered bar)
    declined_r_change: Diff  # declined on R's doesn't-fit side, RL - start
    c_plus_r_change: Diff
    d_r_change: Diff
    x: float = MARGIN


@dataclass(frozen=True)
class Verdict:
    name: str
    conditions: tuple[tuple[str, bool], ...] = field(default_factory=tuple)


# The verdict's conditions, by key, in the order the report prints them (yes / no).
COND_KEYS = ("near_rl", "near_up", "tool", "guard", "plus_up", "d_r_flat", "plus_flat")
# The verdicts in order, as fixed before the run: (name, conditions that must all hold,
# conditions that must NOT all hold). The first rule that holds is the verdict; the last
# needs nothing. verdict() reads this table and so does figures10's flowchart.
VERDICT_RULES = ((READ_TOOL, ("near_rl", "near_up", "tool", "guard"), ()),
                 (READS_APP, ("tool", "guard"), ("near_rl", "near_up")),
                 (FLIPPED, ("plus_up", "d_r_flat"), ()),
                 (KEPT, ("plus_flat",), ()),
                 (INCONCLUSIVE, (), ()))


def condition_labels(x: float = MARGIN) -> dict[str, str]:
    """Each condition's printed text, by key. Pure."""
    return {"near_rl": "D_near at RL above 0, every seed",
            "near_up": "D_near rising (RL - start above 0), seeds agree",
            "tool": "D_R at RL above the domain-identity bar, every seed",
            "guard": f"declined on R falls by under {x:g} (lower bound)",
            "plus_up": "c+ on R rising (RL - start above 0), seeds agree",
            "d_r_flat": "D_R's RL - start interval includes 0 or lies below",
            "plus_flat": "c+ on R: RL - start interval includes 0"}


def rule_holds(held: dict[str, bool], need: tuple[str, ...], not_all: tuple[str, ...]) -> bool:
    """One row of :data:`VERDICT_RULES` on the conditions that hold. Pure."""
    return all(held[k] for k in need) and not (not_all and all(held[k] for k in not_all))


def verdict(v: VerdictInputs) -> Verdict:
    """The verdicts, as fixed before the run, in order (:data:`VERDICT_RULES`); the first
    that holds is returned, with every condition it read (printed as yes / no)."""
    held = {"near_rl": v.d_near_rl[1] > 0 and all(x > 0 for x in v.d_near_rl[3]),
            "near_up": v.d_near_change.lo > 0 and v.d_near_change.agree,
            "tool": v.d_r_rl[1] > v.bar and all(x > v.bar for x in v.d_r_rl[3]),
            "guard": v.declined_r_change.lo > -v.x,
            "plus_up": v.c_plus_r_change.lo > 0 and v.c_plus_r_change.agree,
            "d_r_flat": v.d_r_change.lo <= 0,
            "plus_flat": v.c_plus_r_change.lo <= 0 <= v.c_plus_r_change.hi}
    labels = condition_labels(v.x)
    conds = tuple((labels[k], held[k]) for k in COND_KEYS)
    for name, need, not_all in VERDICT_RULES:
        if rule_holds(held, need, not_all):
            return Verdict(name, conds)
    raise AssertionError("the last verdict rule needs nothing")


# -- stage 2's rule --------------------------------------------------------------------------

PARTIAL, G16, BETA0 = "partial", "g16", "beta0"


# primary 5's rows rule 3's "can't tell" reads: c+ and c- of RL - SFT-same,
# on R and on the near-miss pairs, as r5b prints them. D_R and D_near are not read.
CANT_TELL_ROWS = ("c+ on R", "c- on R", "c+ near", "c- near")


UNDECIDED = 0  # Stage2.fired: kept the habit, but rule 4's fp32 KL is missing (no design)


@dataclass(frozen=True)
class Stage2:
    design: str | None  # None: undecided (nothing is written)
    fired: int  # the rule that fired (1-5), or UNDECIDED
    lines: tuple[tuple[str, str], ...]  # (condition, value) as printed


def _kl_text(x: float) -> str:
    return "missing" if math.isnan(x) else f"{x:.3g}"


def stage2_rule(verdict_name: str, gate_groups: float, primary5: dict[str, str],
                kl32_last50: float, kl_logged: float = math.nan,
                movement: float = KL_MOVEMENT, thin: float = THIN_GROUPS) -> Stage2:
    """The first rule that fires wins. ``primary5``: primary 5's readings on the
    one-tool test, row -> :func:`margin_label`; only :data:`CANT_TELL_ROWS` count for rule 3
    (the rest are printed, marked not read); all four must be there (ValueError
    otherwise: a renamed row would read nothing). ``kl32_last50``: the RL seeds' mean
    float32 KL from the start over their last 50 steps; NaN (a seed's kl32.json missing
    or refused) leaves "kept the habit" **undecided** (:data:`UNDECIDED`, design None)
    rather than falling to rule 5. ``kl_logged``: the KL training logged over the same
    steps (printed, not used)."""
    missing = [k for k in CANT_TELL_ROWS if k not in primary5]
    if missing:
        raise ValueError(f"primary 5 lacks {missing}: rule 3 can't be read")
    read = list(CANT_TELL_ROWS)
    cant = [k for k in read if primary5[k] == CANT_TELL]
    other = [k for k in primary5 if k not in CANT_TELL_ROWS and primary5[k] == CANT_TELL]
    lines = (("verdict", verdict_name),
             ("expected informative fits groups", f"{gate_groups:.0f} (thin if under "
                                                  f"{thin:.0f})"),
             ("primary 5 rows read (one-tool)", ", ".join(read) or "none"),
             ("  of them can't tell", ", ".join(cant) or "none"),
             ("  can't tell, rows not read", ", ".join(other) or "none"),
             ("KL fp32, last 50 steps (RL mean)", f"{_kl_text(kl32_last50)} (low if under "
                                                  f"{movement:g})"),
             ("KL as logged by training, not used", _kl_text(kl_logged)))
    if verdict_name == FLIPPED:
        return Stage2(PARTIAL, 1, lines)
    if verdict_name == READS_APP:
        return Stage2(G16, 2, lines)
    if gate_groups < thin or verdict_name == INCONCLUSIVE or cant:
        return Stage2(G16, 3, lines)
    if verdict_name == KEPT and math.isnan(kl32_last50):
        return Stage2(None, UNDECIDED, lines)
    if verdict_name == KEPT and kl32_last50 < movement:
        return Stage2(BETA0, 4, lines)
    return Stage2(G16, 5, lines)


RULE_TEXT = {UNDECIDED: "undecided: kept the habit, but rule 4's fp32 KL is missing; "
                        "no design",
             1: "1: flipped the rule -> partial credit",
             2: "2: reads the app, not the operation -> G = 16 vs 8",
             3: "3: thin groups, inconclusive, or can't tell on c+ / c- (R, near-miss) "
                "-> G = 16 vs 8",
             4: f"4: kept the habit, fp32 KL from the start under {KL_MOVEMENT:g} -> "
                "beta = 0",
             5: f"5: nothing above (read the tool, or kept the habit with fp32 KL at "
                f"or above {KL_MOVEMENT:g}) -> G = 16 vs 8 (default)"}


# -- Milestone 1: the gate, the lr pick ----------------------------------------------------


def expected_groups(mixed_share: float, weight: int, total_weight: int, prompts: int,
                    steps: int) -> float:
    """Expected informative one-tool-fits groups over a run: mixed share x
    the kind's share of the mix x P x steps."""
    return mixed_share * weight / total_weight * prompts * steps


def lr_pick(right: dict[float, int], tie: int = 4, default: float = 1e-5) -> tuple[float, str]:
    """The rule fixed before Milestone 1: the higher dev reward wins; a difference under ``tie`` dev tasks is a
    tie, and a tie goes to ``default``. ``right``: lr -> dev tasks rewarded (of the same
    280). Returns (lr, why)."""
    (a, ra), (b, rb) = sorted(right.items())
    if abs(ra - rb) < tie:
        return default, f"tie ({abs(ra - rb)} under {tie} dev tasks): {default:g}"
    win = a if ra > rb else b
    return win, f"{win:g} by {abs(ra - rb)} dev tasks"


def quantile(xs: list[float], q: float) -> float:
    """Linear-interpolated quantile (numpy's default). Pure."""
    v = sorted(xs)
    if not v:
        return math.nan
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


# -- the budget ------------------------------------------------------------------------------

PRICE = 1.99  # $/h, gpu_1x_a100_sxm4 (the ledger's price; the runner reads the live one)
MAX_HOURS = 6.0  # per experiment (the post's budget)
RESERVE_H = 10 / 60  # the runner's reserve before max_hours (lambda_run.RESERVE_S)
SETUP_H = 0.4  # launch, boot, uv sync, downloads (post 9's runs: ~0.1-0.4 h)
SCORING_H = 0.25  # one model on ours test + one-tool test + BFCL eval, greedy
GROUPS_H = 0.35  # the start's train-sample groups, 700 tasks x 8 at T = 1
SFT_SAME_H = 0.15
WRAP_H = 0.1  # report, last fetch, terminate
# grpo-kl32 on RL seed N: the start loaded and upcast, then two float32
# forwards (no TF32: ~19.5 TFLOP/s peak on an A100) over the last 50 steps' 800 groups:
# each prompt once (~500 tokens) and its 8 replies (Milestone 1: median 29, p95 69 reply
# tokens), ~5-10 min plus loading (a review's FLOP estimate). Not measured on CUDA:
# it must be measured in the first seed run (its capture's wall time) and this re-read.
KL32_H = 0.2
MAIN_CAP = 34.0
STAGE2_CAP = 15.0
# The K = 3 follow-up's cap (experiments/post10-k3-seed1.toml's cap_usd, raised from 6 after run #1).
K3_CAP = 7.0
MILESTONE1_CAP = 6.0
SAFETY = 1.1  # on the GRPO hours: the p95 already covers slow steps; 10% on top


@dataclass(frozen=True)
class Experiment:
    name: str
    grpo_runs: int  # GRPO runs in it (0 or 1: split per arm)
    fixed_h: float  # everything but the GRPO steps


def main_experiments() -> list[Experiment]:
    """The main run, one experiment per seed N: the start (SFT seed N) scored with its
    train-sample groups, RL seed N, SFT-same seed N, control seed N, each scored. Split
    per seed rather than per arm: the caps bind before max_hours does (at 35-58 s/step
    the caps allow 100-170 steps, max_hours 6 fits two runs of them), and each split
    costs another setup. Each also runs grpo-kl32 on its RL run (:data:`KL32_H`)."""
    return [Experiment(f"post10-seed{s}", 2, SETUP_H + SCORING_H + GROUPS_H + SFT_SAME_H
                       + 3 * SCORING_H + KL32_H + WRAP_H) for s in (1, 2, 3)]


def stage2_experiments() -> list[Experiment]:
    return [Experiment(f"post10-stage2-seed{s}", 1, SETUP_H + SCORING_H + WRAP_H)
            for s in (1, 2, 3)]


def run_hours(e: Experiment, steps: int, s_per_step: float) -> float:
    return e.fixed_h + e.grpo_runs * steps * s_per_step / 3600 * SAFETY


@dataclass(frozen=True)
class Budget:
    s_per_step: float
    steps: int
    limits: tuple[tuple[str, int], ...]  # (constraint, the most steps it allows)
    main_hours: float
    stage2_hours: float
    price: float

    @property
    def main_cost(self) -> float:
        return self.main_hours * self.price

    @property
    def stage2_cost(self) -> float:
        return self.stage2_hours * self.price


def max_steps(exps: list[Experiment], s_per_step: float, hours: float, per_run: bool) -> int:
    """The most steps (a multiple of 10) such that every experiment (``per_run``) or the
    experiments together fit ``hours``."""
    per_step = SAFETY * s_per_step / 3600
    if per_run:
        room = min((hours - e.fixed_h) / (e.grpo_runs * per_step)
                   for e in exps if e.grpo_runs)
    else:
        room = (hours - sum(e.fixed_h for e in exps)) / (
            sum(e.grpo_runs for e in exps) * per_step)
    return max(0, int(room // 10) * 10)


def plan_budget(s_per_step: float, price: float = PRICE, working: int = 200) -> Budget:
    """Steps from the p95 s/step (module doc), at most the working figure (200)."""
    main, st2 = main_experiments(), stage2_experiments()
    limits = (("working figure", working),
              (f"max_hours {MAX_HOURS:g} per experiment",
               max_steps(main + st2, s_per_step, MAX_HOURS - RESERVE_H, True)),
              (f"main run within ${MAIN_CAP:g}", max_steps(main, s_per_step,
                                                           MAIN_CAP / price, False)),
              (f"stage 2 within ${STAGE2_CAP:g}", max_steps(st2, s_per_step,
                                                            STAGE2_CAP / price, False)))
    steps = min(n for _, n in limits)
    return Budget(s_per_step, steps, limits,
                  sum(run_hours(e, steps, s_per_step) for e in main),
                  sum(run_hours(e, steps, s_per_step) for e in st2), price)


def max_hours_for(e: Experiment, steps: int, s_per_step: float) -> float:
    """An experiment's max_hours: its hours at the slow end, rounded up to 0.5 h, at
    most :data:`MAX_HOURS`."""
    return min(MAX_HOURS, math.ceil(2 * (run_hours(e, steps, s_per_step) + RESERVE_H)) / 2)
