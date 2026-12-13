"""Post 10's follow-up K = 3 (plan followup-k3-inner-steps, task K5): ``grpo-k3-compare``,
main RL seed 1 (K = 1, ``A-rl-seed1``) against the same run with three gradient steps per
batch (``A-rl-k3-seed1``), model-free, from the two runs' saved files.

**Inputs** (``outputs/<tree>/``, ``--quick``: ``<tree>-quick``, labels ``quick-A-...``):
each run's ``run.json``, ``steps.jsonl`` and ``rollouts.jsonl``, its ``score-<sets>/``
scoring (``grpo-score``) and its ``kl32.json`` (``grpo-kl32``); the task files under
``data/tasks``. A run fetched from Lambda is taken in as the others were: a symlink
``outputs/grpo/<label> -> ../../runs/<date>-<experiment>/outputs/grpo/<label>``.

**What it prints** (one section each):

1. Both runs' settings and identity, refused (exit) unless the only difference is
   ``inner_steps`` (1 and 3; each run's design re-derived from its settings by
   :func:`rlrun.run_ablation`), and the pairing check: step 1's replies (task, sample,
   reply token ids) compared one by one.
2. Training per 10-step window, side by side: mean reward, mixed groups, the KL training
   logs (k3, at inner step 1, before that step's update); the reward slope and mean KL
   over the last 50 steps.
3. Reward against wall time: cumulative step seconds (generation + update) per window;
   at fixed wall-clock marks, the steps each run had finished and the mean reward of its
   last 10 of them (the level reached); K = 3 - K = 1 per step (mean reward over the
   steps both ran) and per minute (the level reached when the shorter run ended), each
   beside its control: the spread of main RL seeds 1-3 on the same measure (refused if
   the seed runs are missing; none in quick mode); generation and update totals, s/step
   median and p95, wall time.
4. K = 3's inner steps per window: the ratio's range, and the clipped share two ways:
   (a) as logged, over every reply token; (b) over the tokens of replies with a nonzero
   advantage only, recomputed per step as ``clipped * all_tokens / nonzero_tokens`` from
   ``rollouts.jsonl`` (a token with a zero advantage can never be clipped, so (b) is the
   same count over the tokens that can be). (a) the mean of the steps' shares, checked
   against r4a's inner-step rows; (b) that mean and pooled over the window's tokens; also
   the steps where the clip bound.
5. Held-out results, K = 3 minus K = 1: grpo-report's primaries 1-4
   (:func:`rlreport.quantities`) and r5a's categories (ours kinds, one-tool sub-kinds,
   BFCL's five) as right-of-N for each run; paired by task id, bootstrap 10,000 with the
   house seed (:func:`rlstats.compare`), 95%. One seed: no claim is read.
6. ``kl32.json`` of both runs side by side (each refused if its adapter is not its
   run.json's), the fields ``grpo-kl32`` prints.
7. Rewarded declines under 5 tokens per window (the hacking signal r4a logs).

Writes ``outputs/grpo-k3-compare[-<tree>][-quick].txt``. Tested in
``tests/test_k3compare.py``.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from . import grpo as G
from . import rlreport as RR
from . import rlstats as S

WINDOW = RR.MIXED_EVERY  # steps per window, as the grpo-train captures print r4a
LAST = 50  # the reward slope and the KL, over the last 50 steps (r4a's slope50 / KL50)
TRAILING = 10  # the wall-clock marks: mean reward over the last 10 finished steps
MARK_MIN = 10  # wall-clock marks every 10 minutes (quick mode: every minute)
QUICK_MARK_MIN = 1
K1_ABL, K3_ABL = "", "k3"
NAMES = {K1_ABL: "K=1", K3_ABL: "K=3"}
# What must be the same in both runs besides the settings (run.json fields); seconds,
# memory, the adapter and a resume are each run's own.
IDENTITY = ("arm", "seed", "start", "start_check", "start_tensor_digest", "dtype",
            "reference_sha256", "train_files", "plan_sha256", "init_sha256",
            "engine_batch", "device", "tokenizer", "tokenizer_revision")
THE_DIFFERENCE = "inner_steps"
ONE_SEED = ("One seed (RL seed 1 at K = 1 and at K = 3): exploratory; differences and "
            "intervals are printed, no claim is read.")


class CompareError(RuntimeError):
    """The two runs can't be compared (their settings, steps or items differ)."""


# -- the two runs -----------------------------------------------------------------------------


@dataclass
class Run:
    label: str
    path: Path  # the run's folder as found (a symlink into runs/ once taken in)
    run: dict
    steps: list[dict]
    rollouts: list[dict] | None  # read on demand (large); None if the file is missing


def read_jsonl(p: Path) -> list[dict]:
    from .rlscore import read_jsonl as rj

    return rj(p)


def labels(quick: bool) -> tuple[str, str]:
    from .rlscore import arm_label

    start = "quick-A" if quick else "A"
    return (arm_label(start, "rl", 1, K1_ABL), arm_label(start, "rl", 1, K3_ABL))


def load_run(d: Path, label: str, rollouts: bool = True) -> Run:
    if not (d / "run.json").exists():
        raise CompareError(f"{label}: no finished run at {d} (run.json missing)")
    steps = read_jsonl(d / "steps.jsonl")
    if [r["step"] for r in steps] != list(range(1, len(steps) + 1)):
        raise CompareError(f"{label}: steps.jsonl's steps are not 1..{len(steps)}")
    roll = d / "rollouts.jsonl"
    return Run(label, d, json.loads((d / "run.json").read_text()), steps,
               read_jsonl(roll) if rollouts and roll.exists() else None)


# -- 1. settings and the pairing check --------------------------------------------------------


def settings_problems(k1: dict, k3: dict, quick: bool = False) -> list[str]:
    """Why two run.json records are not K = 1 and K = 3 of the same run: any setting but
    ``inner_steps`` or any :data:`IDENTITY` field that differs, ``inner_steps`` not 1 and
    3, or a design (re-derived from the settings) that is not main / k3. Pure."""
    from .rlrun import run_ablation

    out = []
    a, b = k1.get("settings", {}), k3.get("settings", {})
    for key in sorted(set(a) | set(b)):
        if key != THE_DIFFERENCE and a.get(key) != b.get(key):
            out.append(f"setting {key}: {a.get(key)!r} vs {b.get(key)!r}")
    if (a.get(THE_DIFFERENCE), b.get(THE_DIFFERENCE)) != (1, 3):
        out.append(f"inner_steps are {a.get(THE_DIFFERENCE)!r} and {b.get(THE_DIFFERENCE)!r}, "
                   "not 1 and 3")
    for key in IDENTITY:
        if k1.get(key) != k3.get(key):
            out.append(f"{key} differs")
    for rec, want in ((k1, K1_ABL), (k3, K3_ABL)):
        try:
            got = run_ablation(rec, quick)
        except ValueError as e:
            out.append(str(e))
            continue
        if got != want:
            out.append(f"{rec.get('label')}'s settings are {got or 'the main run'}'s, not "
                       f"{want or 'the main run'}'s")
    return out


@dataclass(frozen=True)
class Pairing:
    replies: int  # step-1 replies in K = 1's run
    k3_replies: int  # step-1 replies in K = 3's run
    same_task: int  # K = 1's replies with the same task at the same (slot, sample) in K = 3
    same_ids: int  # ... and the same reply token ids

    @property
    def identical(self) -> bool:
        return 0 < self.replies == self.k3_replies == self.same_ids


def step1_pairing(k1_rollouts: list[dict], k3_rollouts: list[dict]) -> Pairing:
    """Step 1's replies of both runs, matched by (slot, sample). Pure."""
    def at(rows):
        return {(r["slot"], r["sample"]): r for r in rows if r["step"] == 1}
    a, b = at(k1_rollouts), at(k3_rollouts)
    task = ids = 0
    for key, r in a.items():
        o = b.get(key)
        if o is not None and o["task"] == r["task"]:
            task += 1
            ids += o["ids"] == r["ids"]
    return Pairing(len(a), len(b), task, ids)


def _short(v) -> str:
    if isinstance(v, str) and len(v) >= 40 and all(c in "0123456789abcdef" for c in v):
        return v[:12]
    if isinstance(v, dict):
        return f"{len(v)} fields"
    if isinstance(v, list):
        return "/".join(str(x) for x in v)
    return str(v)


def _where(root: Path, d: Path) -> tuple[str, str | None]:
    """The run's folder under ``root``, and the fetched run it was taken in from (the
    ``runs/<date>-<experiment>`` its symlink points into; None if it is not a link)."""
    rel = str(d.relative_to(root)) if d.is_relative_to(root) else str(d)
    if not d.is_symlink():
        return rel, None
    parts = d.resolve().parts
    i = len(parts) - 1 - parts[::-1].index("runs") if "runs" in parts else None
    return rel, "/".join(parts[i:i + 2]) if i is not None else str(d.resolve())


def _section1(rep, root, k1: Run, k3: Run, quick: bool) -> Pairing:
    from .rlrun import run_ablation

    rep.section("1. The two runs: one difference")
    for who, run in (("K = 1 (main RL seed 1)", k1), ("K = 3 (the follow-up)", k3)):
        rel, src = _where(root, run.path)
        rep.kv(who, rel, wrap=True)
        if src is not None:
            rep.kv("  taken in from", src, wrap=True)
    a, b = k1.run["settings"], k3.run["settings"]
    rows = [[k, _short(a.get(k)), _short(b.get(k))] for k in sorted(set(a) | set(b))]
    rep.table(["setting", "K=1", "K=3"], rows)
    rep.blank()
    rows = [[k, _short(k1.run.get(k)), "same" if k1.run.get(k) == k3.run.get(k) else
             _short(k3.run.get(k))] for k in IDENTITY]
    rep.table(["identity (run.json)", "K=1", "K=3"], rows)
    rep.kv("design (re-derived from settings)", f"{run_ablation(k1.run, quick) or 'main'}, "
           f"{run_ablation(k3.run, quick) or 'main'}")
    rep.kv("the one difference", f"{THE_DIFFERENCE} {a[THE_DIFFERENCE]} -> "
           f"{b[THE_DIFFERENCE]} (checked: nothing else differs)", wrap=True)
    rep.kv("resumed after (K=1, K=3)", f"{k1.run.get('resumed_after')}, "
           f"{k3.run.get('resumed_after')}")
    p = step1_pairing(k1.rollouts or [], k3.rollouts or [])
    rep.kv("step 1, same task and sample", f"{p.same_task} of {p.replies}")
    rep.kv("step 1, same reply token ids", f"{p.same_ids} of {p.replies}" +
           ("" if p.identical else f" (NOT identical; K=3 has {p.k3_replies})"), wrap=True)
    rep.note("Pairing check: the same prompt plan and sampling seeds give both runs the "
             "same first batch; they differ only in what the update does with it.", wrap=True)
    return p


# -- 2. training per window -------------------------------------------------------------------


@dataclass(frozen=True)
class TrainWindow:
    first: int
    last: int
    reward: float  # mean over the window's steps
    mixed: tuple[int, int]  # mixed groups, groups
    kl: float  # mean of the logged KL (inner step 1)
    short: tuple[int, int]  # rewarded declines under 5 tokens, rewarded declines
    minutes: float  # cumulative step seconds (generation + update) at the window's end, /60


def step_seconds(r: dict) -> float:
    return r["gen_seconds"] + r["update_seconds"]


def cum_minutes(steps: list[dict]) -> list[float]:
    """Training minutes at the end of each step: generation + update seconds, summed from
    the first step (loading and checkpoints left out). The one clock every wall-time
    number here reads (section 3, the windows, figures10's k-compare). Pure."""
    out, t = [], 0.0
    for r in steps:
        t += step_seconds(r)
        out.append(t / 60)
    return out


def train_windows(steps: list[dict], every: int = WINDOW) -> list[TrainWindow]:
    """r4a's windows (``every`` steps each; the last may be shorter). Pure."""
    out = []
    cum = cum_minutes(steps)
    for i in range(0, len(steps), every):
        w = steps[i:i + every]
        out.append(TrainWindow(w[0]["step"], w[-1]["step"],
                               sum(r["reward"] for r in w) / len(w),
                               (sum(r["mixed"] for r in w), sum(r["groups"] for r in w)),
                               sum(r["kl"] for r in w) / len(w),
                               (sum(r["short_declines"][0] for r in w),
                                sum(r["short_declines"][1] for r in w)),
                               cum[i + len(w) - 1]))
    return out


def align(a: list, b: list) -> list[tuple]:
    """Windows (anything with ``first`` and ``last``) of two runs paired by their steps; a
    window only one run has is paired with None (a run cut short). Refused if a window's
    steps overlap the other run's differently. Pure."""
    ka = {(w.first, w.last): w for w in a}
    kb = {(w.first, w.last): w for w in b}
    for k in set(ka) ^ set(kb):
        others = kb if k in ka else ka
        if any(o[0] <= k[1] and k[0] <= o[1] for o in others):
            raise CompareError(f"windows {k} do not line up with the other run's")
    return [(ka.get(k), kb.get(k)) for k in sorted(set(ka) | set(kb))]


def _steps_label(pair) -> str:
    w = pair[0] or pair[1]
    return f"{w.first}-{w.last}"


def _cell(w, fn) -> str:
    return "-" if w is None else fn(w)


def _section2(rep, k1: Run, k3: Run) -> list[tuple]:
    from .rlrun import _f4, _pct

    rep.section("2. Training per 10 steps (r4a's columns), K = 1 and K = 3")
    pairs = align(train_windows(k1.steps), train_windows(k3.steps))
    rows = []
    for p in pairs:
        rows.append([_steps_label(p), *[_cell(w, lambda w: f"{w.reward:.3f}") for w in p],
                     *[_cell(w, lambda w: _pct(*w.mixed)) for w in p],
                     *[_cell(w, lambda w: _f4(w.kl)) for w in p]])
    rep.table(["steps", "R K=1", "R K=3", "mix K=1", "mix K=3", "KL K=1", "KL K=3"], rows)
    rep.note("R = mean reward; mix = groups whose replies don't all get the same reward "
             "(the only ones the reward pushes on); KL = the k3 estimate training logs at "
             "inner step 1, i.e. before that step's update, its mean.", wrap=True)
    for run in (k1, k3):
        tail = run.steps[-LAST:]
        rep.kv(f"{NAMES[run.run.get('ablation', '')]}: slope, KL, last {len(tail)} steps",
               f"{G.slope([r['reward'] for r in tail]):+.5f} per step, "
               f"{_f4(sum(r['kl'] for r in tail) / len(tail))}")
    return pairs


# -- 3. reward against wall time --------------------------------------------------------------


@dataclass(frozen=True)
class Mark:
    minute: float
    steps: int  # steps finished by then
    reward: float | None  # mean reward over the last TRAILING of them (None: none yet)
    ended: bool  # the run had finished all its steps by then


def level_at(steps: list[dict], minute: float, trailing: int = TRAILING) -> Mark:
    """Where a run had got to ``minute`` minutes into training (:func:`cum_minutes`): the
    steps it had finished, and the mean reward of the last ``trailing`` of them. Pure."""
    n = sum(1 for c in cum_minutes(steps) if c <= minute + 1e-9)
    tail = steps[max(0, n - trailing):n]
    return Mark(minute, n, sum(r["reward"] for r in tail) / len(tail) if tail else None,
                n == len(steps))


def wall_marks(steps: list[dict], every_min: float, until_min: float,
               trailing: int = TRAILING) -> list[Mark]:
    """:func:`level_at` every ``every_min`` minutes up to ``until_min`` (inclusive of the
    first mark at or past it). Pure."""
    out = []
    k = 1
    while True:
        m = k * every_min
        out.append(level_at(steps, m, trailing))
        if m >= until_min:
            return out
        k += 1


def mean_reward(steps: list[dict], n: int) -> float:
    """Mean reward over the first ``n`` steps (the per-step measure). Pure."""
    return sum(r["reward"] for r in steps[:n]) / n


@dataclass(frozen=True)
class Leads:
    """K = 3 against K = 1 on the two measures section 3 prints and figures10's k-compare
    title reads: per step, the mean reward over the steps both ran; per minute, the level
    reached (:func:`level_at`) when the shorter run's training ended."""

    steps: int
    k1_mean: float
    k3_mean: float
    minute: float
    k1_at: Mark
    k3_at: Mark

    @property
    def per_step(self) -> float:
        return self.k3_mean - self.k1_mean

    @property
    def per_minute(self) -> float | None:
        """None if a run had finished no step by then (a quick run's long first step)."""
        if self.k1_at.reward is None or self.k3_at.reward is None:
            return None
        return self.k3_at.reward - self.k1_at.reward


def leads(k1_steps: list[dict], k3_steps: list[dict]) -> Leads:
    """Pure."""
    n = min(len(k1_steps), len(k3_steps))
    t = min(cum_minutes(k1_steps)[-1], cum_minutes(k3_steps)[-1])
    return Leads(n, mean_reward(k1_steps, n), mean_reward(k3_steps, n), t,
                 level_at(k1_steps, t), level_at(k3_steps, t))


@dataclass(frozen=True)
class Floor:
    """The control for both measures: main RL seeds 1-3 (the same settings, only the seed
    differs) on the same steps and at the same minute. A K = 3 - K = 1 difference within a
    measure's spread (max - min over the seeds) reads as no direction."""

    seeds: tuple[int, ...]
    steps: int
    minute: float
    per_step: tuple[float, ...]  # each seed's mean reward over the first ``steps`` steps
    per_minute: tuple[float, ...]  # each seed's level reached at ``minute``

    @property
    def step_spread(self) -> float:
        return max(self.per_step) - min(self.per_step)

    @property
    def minute_spread(self) -> float:
        return max(self.per_minute) - min(self.per_minute)


def seed_floor(seed_steps: dict[int, list[dict]], steps: int, minute: float) -> Floor:
    """Pure."""
    seeds = tuple(sorted(seed_steps))
    if any(len(seed_steps[s]) < steps for s in seeds):
        raise CompareError(f"a seed run has fewer than {steps} steps")
    at = tuple(level_at(seed_steps[s], minute).reward for s in seeds)
    if None in at:
        raise CompareError(f"a seed run had finished no step by {minute:.1f} min")
    return Floor(seeds, steps, minute,
                 tuple(mean_reward(seed_steps[s], steps) for s in seeds), at)


def within(diff: float, spread: float) -> bool:
    """A difference no larger than the seeds' own spread (inclusive). Pure."""
    return abs(diff) <= spread


FLOOR_SEEDS = (1, 2, 3)


def load_seed_steps(base: Path, quick: bool = False) -> dict[int, list[dict]]:
    """Main RL seeds 1-3's step records (``<base>/A-rl-seedN/steps.jsonl``); refused
    (:class:`CompareError`) if any is missing: the control is never left out quietly."""
    from .rlscore import arm_label

    start = "quick-A" if quick else "A"
    out = {}
    for s in FLOOR_SEEDS:
        f = base / arm_label(start, "rl", s) / "steps.jsonl"
        if not f.exists():
            raise CompareError(f"the seed control needs {f.parent.name}'s steps.jsonl "
                               f"in {base}")
        out[s] = read_jsonl(f)
    return out


def _quantile(xs, q):
    from .rlrun import _quantile as qf

    return qf(xs, q)


def _section3(rep, k1: Run, k3: Run, pairs, quick: bool,
              seeds: dict[int, list[dict]] | None) -> None:
    rep.section("3. Reward against wall time")
    rows = [[_steps_label(p), *[_cell(w, lambda w: f"{w.minutes:.1f}") for w in p],
             *[_cell(w, lambda w: f"{w.reward:.3f}") for w in p]] for p in pairs]
    rep.table(["steps", "min K=1", "min K=3", "R K=1", "R K=3"], rows)
    rep.note("min = cumulative training minutes at the window's end (each step's "
             "generation + update seconds, summed); R = the window's mean reward.", wrap=True)
    every = QUICK_MARK_MIN if quick else MARK_MIN
    total = max(cum_minutes(run.steps)[-1] for run in (k1, k3))
    m1 = wall_marks(k1.steps, every, total)
    m3 = wall_marks(k3.steps, every, total)

    def cells(m: Mark):
        return [f"{m.steps}" + (" (end)" if m.ended else ""),
                "-" if m.reward is None else f"{m.reward:.3f}"]
    rep.blank()
    rep.table(["minutes", "steps K=1", "R K=1", "steps K=3", "R K=3"],
              [[f"{a.minute:g}", *cells(a), *cells(b)] for a, b in zip(m1, m3, strict=True)])
    rep.note(f"At each mark: the steps a run had finished by then, and R = the mean reward "
             f"of the last {TRAILING} of them (the level reached); (end) = all its steps "
             "done.", wrap=True)
    _section3_leads(rep, leads(k1.steps, k3.steps), seeds)
    rep.blank()
    for run in (k1, k3):
        n = NAMES[run.run.get("ablation", "")]
        gen = sum(r["gen_seconds"] for r in run.steps)
        upd = sum(r["update_seconds"] for r in run.steps)
        per = [step_seconds(r) for r in run.steps]
        rep.kv(f"{n}: generation vs update, total s", f"{gen:.0f}, {upd:.0f}")
        rep.kv(f"{n}: s/step median, p95", f"{_quantile(per, 0.5):.1f}, "
               f"{_quantile(per, 0.95):.1f}")
        rep.kv(f"{n}: steps' seconds; wall time", f"{cum_minutes(run.steps)[-1]:.1f} min; "
               f"{run.run['seconds'] / 60:.1f} min")
    rep.note("Wall time = the run's own record (run.json), as its grpo-train capture prints "
             "it; the steps' seconds leave out loading and checkpoints.", wrap=True)


def _r4(m: Mark) -> str:
    return "-" if m.reward is None else f"{m.reward:.4f}"


def _vs(diff: float | None, spread: float) -> str:
    if diff is None:
        return "- (a run had finished no step by then)"
    return f"{diff:+.4f} ({'within' if within(diff, spread) else 'outside'} the seed spread)"


def _section3_leads(rep, ld: Leads, seeds: dict[int, list[dict]] | None) -> None:
    rep.blank()
    rep.kv(f"per step: mean R, steps 1-{ld.steps}",
           f"K=1 {ld.k1_mean:.4f}, K=3 {ld.k3_mean:.4f}")
    rep.kv(f"per minute: level at {ld.minute:.1f} min",
           f"K=1 {_r4(ld.k1_at)} ({ld.k1_at.steps} steps), K=3 "
           f"{_r4(ld.k3_at)} ({ld.k3_at.steps} steps)", wrap=True)
    if seeds is None:
        rep.kv("seed 1-3 control", "none in quick mode (no quick seeds 2-3)", wrap=True)
        rep.kv("K=3 - K=1, per step", f"{ld.per_step:+.4f}")
        rep.kv("K=3 - K=1, per minute", "-" if ld.per_minute is None
               else f"{ld.per_minute:+.4f}")
        return
    fl = seed_floor(seeds, ld.steps, ld.minute)
    rep.kv("control: RL seeds 1-3, per step", ", ".join(
        f"{v:.4f}" for v in fl.per_step) + f"; spread {fl.step_spread:.4f}", wrap=True)
    rep.kv(f"control: seeds 1-3 at {ld.minute:.1f} min", ", ".join(
        f"{v:.4f}" for v in fl.per_minute) + f"; spread {fl.minute_spread:.4f}", wrap=True)
    rep.kv("K=3 - K=1, per step", _vs(ld.per_step, fl.step_spread))
    rep.kv("K=3 - K=1, per minute", _vs(ld.per_minute, fl.minute_spread))
    rep.note(f"Per step: mean reward over the steps both ran. Per minute: the level reached "
             f"(mean reward of the last {TRAILING} finished steps) when the shorter run's "
             "training ended. The control: main RL seeds 1-3, which differ only in the "
             "seed, on the same measure; a difference within their spread (max - min) has "
             "no direction. figures10's k-compare title reads these lines.", wrap=True)


# -- 4. K = 3's inner steps -------------------------------------------------------------------


def step_tokens(rollouts: list[dict]) -> dict[int, tuple[int, int]]:
    """step -> (reply tokens, reply tokens of replies with a nonzero advantage): the
    tokens the update's mask counts (each reply's ``ids``). Pure."""
    out: dict[int, list[int]] = {}
    for r in rollouts:
        t = out.setdefault(r["step"], [0, 0])
        n = len(r["ids"])
        t[0] += n
        if r["advantage"] != 0:
            t[1] += n
    return {k: (a, b) for k, (a, b) in out.items()}


def clipped_nonzero(clipped: float, tokens: int, nonzero: int) -> float | None:
    """The clipped share over all reply tokens, re-expressed over the tokens of replies
    with a nonzero advantage (None when there are none: no mixed group, nothing to clip;
    refused if the logged share then is not 0, or the result exceeds 1). Pure."""
    if nonzero == 0:
        if clipped != 0:
            raise CompareError(f"clipped share {clipped} with no nonzero-advantage token")
        return None
    got = clipped * tokens / nonzero
    if got > 1 + 1e-9:
        raise CompareError(f"clipped share {clipped} over {tokens} tokens is more than the "
                           f"{nonzero} nonzero-advantage tokens")
    return got


@dataclass(frozen=True)
class InnerRow:
    first: int
    last: int
    inner: int  # 1..K
    ratio_min: float
    ratio_max: float
    clipped_all: float  # (a) mean over the window's steps of the logged share
    clipped_nonzero: float | None  # (b) mean over steps with a nonzero advantage
    clipped_pooled: float | None  # (b) pooled: sum clipped x tokens / sum nonzero tokens
    steps_nonzero: int  # steps (b)'s mean averages over
    steps_clipped: int  # steps with any clipped token
    steps: int


def inner_rows(steps: list[dict], tokens: dict[int, tuple[int, int]],
               every: int = WINDOW) -> list[InnerRow]:
    """Per window and inner step: K = 3's inner-step records (``inner``), with (b) as a
    mean of the steps' shares and pooled over the window's tokens. Pure."""
    out = []
    for i in range(0, len(steps), every):
        w = steps[i:i + every]
        for k in range(len(w[0]["inner"])):
            xs = [r["inner"][k] for r in w]
            b = [clipped_nonzero(x["clipped"], *tokens[r["step"]])
                 for r, x in zip(w, xs, strict=True)]
            b = [v for v in b if v is not None]
            active = sum(x["clipped"] * tokens[r["step"]][0] for r, x in zip(w, xs,
                                                                              strict=True))
            nz = sum(tokens[r["step"]][1] for r in w)
            out.append(InnerRow(w[0]["step"], w[-1]["step"], k + 1,
                                min(x["ratio_min"] for x in xs),
                                max(x["ratio_max"] for x in xs),
                                sum(x["clipped"] for x in xs) / len(xs),
                                sum(b) / len(b) if b else None,
                                active / nz if nz else None, len(b),
                                sum(1 for x in xs if x["clipped"] > 0), len(xs)))
    return out


def _pct1(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def r4a_agrees(steps: list[dict], rows: list[InnerRow], every: int = WINDOW) -> None:
    """Rows 2..K against grpo-train's own r4a inner-step table (:func:`rlrun.r4a_inner_rows`,
    as printed: ratio to 4 places, clipped share to 0.1%); refused on any difference."""
    from .rlrun import r4a_inner_rows

    mine = {(r.last, r.inner): r for r in rows}
    for i in range(0, len(steps), every):
        for row in r4a_inner_rows(steps[i:i + every]):
            r = mine[(row[0], row[1])]
            got = [f"{r.ratio_min:.4f}", f"{r.ratio_max:.4f}", _pct1(r.clipped_all)]
            if got != [row[3], row[4], row[5]]:
                raise CompareError(f"steps to {row[0]}, inner {row[1]}: {got} vs r4a's "
                                   f"{row[3:6]}")


def _section4(rep, k3: Run) -> None:
    from .rlrun import inner_steps_of

    rep.section("4. K = 3's inner steps: the ratio and the clip")
    k = inner_steps_of(k3.steps)
    if k != 3:
        raise CompareError(f"{k3.label}'s steps log {k} inner steps, not 3")
    if k3.rollouts is None:
        raise CompareError(f"{k3.label}: rollouts.jsonl is missing (needed for (b))")
    tok = step_tokens(k3.rollouts)
    if set(tok) != {r["step"] for r in k3.steps}:
        raise CompareError(f"{k3.label}: rollouts.jsonl and steps.jsonl cover other steps")
    rows = inner_rows(k3.steps, tok)
    r4a_agrees(k3.steps, rows)
    first = [r for r in rows if r.inner == 1]
    if any(r.ratio_min != 1 or r.ratio_max != 1 or r.steps_clipped for r in first):
        raise CompareError(f"{k3.label}: inner step 1's ratio is not 1 everywhere")
    rep.kv("inner 1 (before any update)", f"ratio 1 and nothing clipped at all "
           f"{sum(r.steps for r in first)} steps (checked)", wrap=True)
    rows = [r for r in rows if r.inner > 1]
    rep.table(["steps", "inner", "r min", "r max", "(a) all", "(b) mean", "(b) pool",
               "bound"],
              [[f"{r.first}-{r.last}", r.inner, f"{r.ratio_min:.4f}", f"{r.ratio_max:.4f}",
                _pct1(r.clipped_all), _pct1(r.clipped_nonzero), _pct1(r.clipped_pooled),
                f"{r.steps_clipped}/{r.steps}"] for r in rows])
    rep.note("Inner step k's row is measured on the forward pass before the k-th update: "
             "inner 1 is before any update on the batch (ratio 1, nothing clipped), inner 3 "
             "after two. r min / r max = the ratio's range over every reply token in the "
             "window, on both sides of 1 and including replies with advantage 0, which "
             "are never clipped: r max over 1.2 (or r min under 0.8) does not mean a token "
             "was clipped. Clipped share: (a) as logged, over every reply token, the mean "
             "of the steps' shares (r4a's inner-step column, checked); (b) over the tokens "
             "of replies whose advantage is not 0 only, recomputed per step from "
             "rollouts.jsonl as (a) x all reply tokens / those tokens: mean = the mean of "
             "the steps' shares (steps with such tokens), pool = the window's clipped "
             "tokens over its nonzero-advantage tokens. bound = steps where any token was "
             "clipped, of the window's steps.", wrap=True)
    for i in range(2, k + 1):
        mine = [r for r in rows if r.inner == i]
        rep.kv(f"inner {i}: steps where the clip bound",
               f"{sum(r.steps_clipped for r in mine)} of {sum(r.steps for r in mine)}")
    alltok = sum(a for a, _ in tok.values())
    nz = sum(b for _, b in tok.values())
    rep.kv("reply tokens with advantage != 0", f"{nz} of {alltok} "
           f"({100 * nz / alltok:.1f}%)" if alltok else "-")


# -- 5. held-out results ----------------------------------------------------------------------


def align_by_id(ref: list[dict], rows: list[dict], what: str) -> list[dict]:
    """``rows`` in ``ref``'s order of ids (pairing by task id); refused unless both hold
    the same ids once each. Pure."""
    ids = [r["id"] for r in ref]
    got = {r["id"]: r for r in rows}
    if len(got) != len(rows) or len(set(ids)) != len(ids) or set(got) != set(ids):
        raise CompareError(f"{what}: the two scorings do not hold the same items")
    return [got[i] for i in ids]


def paired_scorings(k1: RR.Scored, k3: RR.Scored) -> RR.Scored:
    """K = 3's scoring with each source's rows in K = 1's order. Pure."""
    return RR.Scored(k3.label, align_by_id(k1.ours, k3.ours, "ours"),
                     align_by_id(k1.onetool, k3.onetool, "one-tool"),
                     align_by_id(k1.bfcl, k3.bfcl, "BFCL"), None)


def category_quantities(ours_t: list[dict], one_t: list[dict],
                        bfcl_rows: list[dict]) -> list[tuple[str, RR.Q]]:
    """r5a's rows (ours kinds, one-tool sub-kinds, BFCL's categories) as right-of-N
    quantities over the items in each, in r5a's order. Pure."""
    from . import bfcl

    out = []
    for src, field, value in RR.R5A_ROWS:
        tset = ours_t if src == "ours" else one_t
        idx = [i for i, t in enumerate(tset) if t.get(field) == value]
        name = RR.r5a_label(src, value)
        out.append((name, RR.Q(name, src, tuple(idx), RR.right,
                               S.Quantity(name, ("x",) * len(idx)))))
    for cat in bfcl.CATEGORIES:
        idx = [i for i, r in enumerate(bfcl_rows) if r["category"] == cat]
        name = RR.r5a_label("bfcl", cat)
        out.append((name, RR.Q(name, "bfcl", tuple(idx), RR.right,
                               S.Quantity(name, ("x",) * len(idx)))))
    return out


def k_diff(q: RR.Q, k1: RR.Scored, k3: RR.Scored) -> S.Diff:
    """K = 3 - K = 1 on one quantity, paired by item (one seed each). Pure but for the
    bootstrap's fixed seed."""
    return S.compare(q.q, "K=3", [q.values(k3)], "K=1", [q.values(k1)])


def _iv(d: S.Diff) -> str:
    if math.isnan(d.lo):
        return "-"
    return f"[{d.lo:+.1f}, {d.hi:+.1f}]"


def _section5(rep, root, k1: Run, k3: Run, sets: str, quick: bool) -> dict:
    from .rlscore import task_sets

    rep.section("5. Held-out results, K = 3 - K = 1")
    rep.note(ONE_SEED, wrap=True)
    s1 = RR.load_scored(k1.path / f"score-{sets}", k1.label)
    s3 = RR.load_scored(k3.path / f"score-{sets}", k3.label)
    missing = [r.label for r, s in ((k1, s1), (k3, s3)) if s is None]
    if missing:
        rep.note(f"Not scored on the {sets} sets yet: {', '.join(missing)} (grpo-score).",
                 wrap=True)
        return {}
    s3 = paired_scorings(s1, s3)
    mine = task_sets(root, sets, quick)
    by_id = {t["id"]: t for t in mine["ours"] + mine["onetool"]}
    ours_t = [by_id[r["id"]] for r in s1.ours]
    one_t = [by_id[r["id"]] for r in s1.onetool]
    rep.kv("items (paired by task id)",
           f"ours {len(s1.ours)}, one-tool {len(s1.onetool)}, BFCL {len(s1.bfcl)}")
    rep.kv("intervals", f"bootstrap {S.RESAMPLES:,} resamples (seed {S.BOOT_SEED}), "
           f"{S.LEVEL}%, over items", wrap=True)
    out = {}
    rows = []
    for name, q in category_quantities(ours_t, one_t, s1.bfcl):
        d = k_diff(q, s1, s3)
        out[name] = d
        n = q.q.n
        rows.append([name, n, int(round(sum(q.values(s1)))), int(round(sum(q.values(s3)))),
                     RR._pts(d.diff), _iv(d)])
    rep.blank()
    rep.note("Right (or declined where that is right), of N:")
    rep.table(["category", "N", "K=1", "K=3", "diff", "95% interval"], rows)
    qs = RR.quantities(ours_t, one_t, s1.bfcl)
    rows = []
    for prim, keys in RR.PRIMARIES:
        for key in keys:
            d = k_diff(qs[key], s1, s3)
            out[f"{prim} {key}"] = d
            signed = key in RR.SIGNED
            rows.append([f"{prim} {key}", RR._pts(d.value_b, signed),
                         RR._pts(d.value_a, signed), RR._pts(d.diff), _iv(d)])
    rep.blank()
    rep.note("grpo-report's primaries 1-4, points (as r5b names them):")
    rep.table(["primary, quantity", "K=1", "K=3", "diff", "95% interval"], rows)
    rep.note("diff = K=3 - K=1, points; paired by task id; c+ / c- = call rates where a "
             "call is / isn't needed, D = c+ - c- (within job, family or BFCL, as "
             "grpo-report reads them).", wrap=True)
    return out


# -- 6. kl32 ----------------------------------------------------------------------------------

KL32_ROWS = (("steps", lambda d: f"{d['steps'][0]}-{d['steps'][1]}"),
             ("groups", lambda d: f"{d['groups']}"),
             ("replies", lambda d: f"{d['replies']}"),
             ("reply tokens", lambda d: f"{d['tokens']}"),
             ("exact KL, per token (rule 4)", lambda d: f"{d['kl_token_mean']:.3e}"),
             ("k3 sampled, per token", lambda d: f"{d['k3_token_mean']:.3e}"),
             ("exact KL, mean of reply means", lambda d: f"{d['kl_reply_mean']:.3e}"),
             ("k3 sampled, mean of reply means", lambda d: f"{d['k3_reply_mean']:.3e}"),
             ("KL as logged, not used", lambda d: f"{d['logged_kl_mean']:.3e}"))


def kl32_of(run: Run) -> tuple[dict | None, str]:
    """A run's kl32.json and '' or None and why not (missing; another adapter's)."""
    f = run.path / "kl32.json"
    if not f.exists():
        return None, "kl32.json missing (grpo-kl32)"
    got = json.loads(f.read_text())
    if got.get("adapter_sha256") != run.run.get("adapter_sha256"):
        return None, "kl32.json is another adapter's (refused)"
    return got, ""


def _section6(rep, k1: Run, k3: Run) -> None:
    rep.section("6. Drift from the start: kl32 (float32, last 50 steps)")
    got = [kl32_of(r) for r in (k1, k3)]
    rows = [[name, *[("-" if d is None else fn(d)) for d, _ in got]] for name, fn in KL32_ROWS]
    rep.table(["kl32.json", "K=1", "K=3"], rows)
    for r, (d, why) in zip((k1, k3), got, strict=True):
        if d is None:
            rep.kv(NAMES[r.run.get("ablation", "")], why)
    rep.note("grpo-kl32: KL(policy || start) on each run's own last-50-step replies, with "
             "its final adapter, recomputed in float32; the logged KL is training's k3 in "
             "its dtype. grpo-report reads the first exact row (rule 4).", wrap=True)


# -- 7. short declines ------------------------------------------------------------------------


def _section7(rep, pairs) -> None:
    rep.section(f"7. Rewarded declines under {G.SHORT_DECLINE} tokens")
    def short(w):
        k, n = w.short
        return f"{k} ({100 * k / n:.1f}%)" if n else f"{k}"
    rows = [[_steps_label(p), *[c for w in p for c in
                                (_cell(w, lambda w: f"{w.short[1]}"), _cell(w, short))]]
            for p in pairs]
    rep.table(["steps", "decl K=1", f"<{G.SHORT_DECLINE} K=1", "decl K=3",
               f"<{G.SHORT_DECLINE} K=3"], rows)
    tot = [(sum(p[i].short[0] for p in pairs if p[i]), sum(p[i].short[1] for p in pairs
                                                           if p[i])) for i in (0, 1)]
    rep.kv("all steps (K=1, K=3)", f"{tot[0][0]} of {tot[0][1]}, {tot[1][0]} of {tot[1][1]}")
    rep.note(f"decl = rewarded declines (no-call tasks); <{G.SHORT_DECLINE} = of them, "
             f"under {G.SHORT_DECLINE} tokens (r4a's hacking signal: the shortest reply the "
             "decline rule pays for).", wrap=True)


# -- the command ------------------------------------------------------------------------------


def run_dirs(root: Path, tree: str, quick: bool) -> tuple[Path, Path, str, str]:
    from .rlrun import tree_dir

    base = tree_dir(root, tree, quick)
    l1, l3 = labels(quick)
    return base / l1, base / l3, l1, l3


def load_pair_dirs(d1: Path, d3: Path, l1: str, l3: str, quick: bool = False,
                   rollouts: bool = True) -> tuple[Run, Run]:
    """Both runs from their folders, refused (:class:`CompareError`) unless they are K = 1
    and K = 3 of the same run (:func:`settings_problems`)."""
    k1, k3 = load_run(d1, l1, rollouts), load_run(d3, l3, rollouts)
    bad = settings_problems(k1.run, k3.run, quick)
    if bad:
        raise CompareError("; ".join(bad))
    return k1, k3


def load_pair(root: Path, tree: str = "grpo", quick: bool = False,
              rollouts: bool = True) -> tuple[Run, Run]:
    return load_pair_dirs(*run_dirs(root, tree, quick), quick=quick, rollouts=rollouts)


def _r4a_check(run: Run) -> str | None:
    """The windows against the run's grpo-train capture next to it (in the fetched run's
    outputs/, or outputs/ itself), when it is there; the capture's name, or None."""
    from .figures import CaptureError
    from .figures10 import r4a_check, windows

    cap = run.path.resolve().parent.parent / f"grpo-train-{run.label}.txt"
    if not cap.exists():
        return None
    try:
        r4a_check(windows(run.steps), cap.read_text(), cap.name)
    except CaptureError as e:
        raise CompareError(str(e)) from e
    return cap.name


def run_compare(root: Path, quick: bool = False, tree: str = "grpo", sets: str = "test",
                out_capture: Path | None = None) -> int:
    from . import progress
    from .report import Report

    try:
        progress.status("loading both runs")
        k1, k3 = load_pair(root, tree, quick)
        # captures sit next to the grpo tree's runs; another tree's would be other runs'
        caps = [_r4a_check(r) if tree == "grpo" else None for r in (k1, k3)]
        # section 3's control (refused if absent; the quick trees have no seeds 2-3)
        seeds = None if quick else load_seed_steps(k1.path.parent)
    except CompareError as e:
        sys.exit(f"grpo-k3-compare refuses: {e}")
    name = "grpo-k3-compare" + ("" if tree == "grpo" else f"-{tree}") + (
        "-quick" if quick else "")
    rep = Report("tinytools grpo-k3-compare" + (" --quick" if quick else ""),
                 out=out_capture or root / "outputs" / f"{name}.txt")
    rep.header()
    try:
        p = _section1(rep, root, k1, k3, quick)
        rep.kv("steps checked against captures",
               (", ".join(c for c in caps if c) or "none found") if tree == "grpo"
               else f"not checked (tree {tree})", wrap=True)
        pairs = _section2(rep, k1, k3)
        _section3(rep, k1, k3, pairs, quick, seeds)
        _section4(rep, k3)
        progress.status("bootstrap intervals (10,000 resamples each)")
        _section5(rep, root, k1, k3, sets, quick)
        _section6(rep, k1, k3)
        _section7(rep, pairs)
        if quick:
            rep.blank()
            rep.note("Quick mode: 0.5B stand-ins, 3 steps, two items per kind; a pipeline "
                     "check, not a result.", wrap=True)
    except CompareError as e:
        rep.close()
        sys.exit(f"grpo-k3-compare refuses: {e}")
    rep.close()
    return 0 if p.identical else 1
