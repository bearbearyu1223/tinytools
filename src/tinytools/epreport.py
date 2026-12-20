"""``tinytools ep-report``: post 11's results from saved runs and scorings, no model
(plan §3b, §3f, §6).

Reads, per seed (1-3; quick mode the seeds it finds): the ep-grpo runs (``rl``,
``control``, ``sftrl``; ``outputs/epgrpo/``), the start's samples and the SFT runs
(``outputs/epsft/``), and every scoring (``outputs/epscore/``: the start once, each arm at
E, RL and SFT-success at E/4 and E/2). Anything missing prints as missing; nothing is
typed by hand. Sections, in order:

1. **Settings**: E, steps, lr, epochs, rows per arm and seed; the D20 checks (one
   schedule sha per seed across RL, control, the samples and SFT->RL; no gate task in
   it, nor among the SFT arms' training rows; the samples' step 1 equal to RL's);
   **oracle turns used as context** per arm and seed (prefilled L and X turns, and
   their share of the arm's assistant turns; B1); **masked share** of tokens per arm.
2. **Schedule**: realised start-state shares per step (range), per family and arm;
   generation seconds per episode by start state; the samples' yield and each SFT arm's
   rows per start state and per family; the chain checks against the kinds the
   schedules trained (:func:`gates.trained_chain_checks`).
3. **Training** (RL, control, SFT->RL): per start state, reward first and last 10 steps,
   slope over the last 50, turns and calls per episode, short-episode share, act after a
   result, look-up after a reply, F1-F4 question rate and "of which end in ?" (run
   totals); then the **step series** (short-episode share by start state and the four
   rates) per step, or per :data:`BIN` steps for runs over :data:`PER_STEP_UPTO` steps,
   seeds pooled.
4. **Primaries 1-4** per arm (4 and 4b with "asked" and "of which end in ?"), every
   pre-registered difference (§3f) with its interval, half-width, seed pairs and
   reading; recovery's drop from the same arm's un-injected success with its interval;
   the **verdict** (:mod:`tinytools.epstats`' ``VERDICT_RULES``), its second dimension,
   qualifiers and the qualifiers not read; the gate branches.
5. **The asking guard** (M3): per arm on F1-F4 and H1-H4 from R, the question rate (with
   "of which end in ?") and the share of successes after a question, each minus the
   start's with its interval; the "also asks on unambiguous requests" qualifier
   ("missing" when unread).
6. **Budget curve**: held-out success at E/4, E/2, E for RL and SFT-success; RL's
   last-50 slope interval.
7. **Descriptive**: H1+H3 and H2+H4 pooled; per-family success; "succeeded without the
   look-up"; how the act call got its id (D21); unnecessary calls per success,
   duplicates; error wording (seen vs unseen); turns and tokens per episode; L-start
   success on F5 and injected tasks; the shortcut rows and the guess baseline.
8. **Cost**: per arm and seed, episodes, generated tokens, GPU-minutes (sampling /
   training / scoring), dollars, the same seed's held-out success per dollar (SFT->RL's
   row counts both halves, D3); the Lambda total from the ledger.

Milestone 1's report (``mini_sft``) names its "success" run :data:`MINI_LABEL`.

Pure parts tested in ``tests/test_epreport.py``; a regeneration test checks that the
report is byte-identical across runs on the same files.
"""

from __future__ import annotations

import functools
import json
import math
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import epstats as X
from . import gates as G
from . import rlstats as S

GRPO_ARMS = ("rl", "control", "sftrl")
SFT_ARMS = ("success", "unfiltered", "oracle")
ARMS = ("start", "rl", "control", "sftrl", "success", "unfiltered", "oracle")
NAMES = {"start": "start", "rl": "RL", "control": "control", "sftrl": "SFT->RL",
         "success": "SFT-success", "unfiltered": "SFT-unfiltered", "oracle": "oracle-SFT"}
SHORT = {"start": "start", "rl": "RL", "control": "ctrl", "sftrl": "SFT->RL",
         "success": "SFT-s", "unfiltered": "SFT-u", "oracle": "oracle"}  # tables' names
# §3f's differences, in its order, then every arm - start.
COMPARISONS = (("rl", "success"), ("rl", "control"), ("oracle", "success"),
               ("rl", "oracle"), ("success", "unfiltered"), ("sftrl", "success"),
               ("sftrl", "rl"))
SEEDS = (1, 2, 3)
F1_F4 = ("F1", "F2", "F3", "F4")
MINI_LABEL = "Milestone 1 mini SFT (gate-set wins, not an arm)"
MINI_SHORT = "M1 mini SFT"  # its name in tables (MINI_LABEL is printed as their key)
BIN = 10  # step series: per step up to PER_STEP_UPTO steps, else bins of BIN steps
PER_STEP_UPTO = 20
H_POOLS = (("H1+H3", ("H1", "H3")), ("H2+H4", ("H2", "H4")))
# the pooled rows' plain names (plan §6 as amended by D26 (a), 2026-12-11)
H_POOL_LABELS = {"H1+H3": "documents -> share, beside a contact look-up",
                 "H2+H4": "event -> create, alone and beside a look-up"}


# -- loading --------------------------------------------------------------------------------------


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]


def _pairs_of(d: Path) -> list | None:
    """A run's schedule, step by step, from its ``schedule.json`` (None: not saved)."""
    sj = _json(d / "schedule.json")
    return None if sj is None or "pairs" not in sj else sj["pairs"]


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


class Saved:
    """Everything ep-report reads, by arm and seed (missing: absent keys)."""

    def __init__(self, root: Path, quick: bool, trees: dict | None = None,
                 seeds: tuple[int, ...] | None = None, tags: dict | None = None,
                 mini_sft: bool = False):
        from . import epgrpo as P
        from . import epscore as SC
        from . import epsft as F

        t = {"grpo": "epgrpo", "sft": "epsft", "score": "epscore"} | (trees or {})
        self.quick = quick
        # Milestone 1: its "success" is the mini SFT on the gate set's wins, not the arm
        self.mini_sft = mini_sft
        self.names = NAMES | ({"success": MINI_SHORT} if mini_sft else {})
        self.short = SHORT | ({"success": "mini"} if mini_sft else {})
        self._sample_rows: dict[int, list[dict]] = {}
        self.tags = tags or {}  # Milestone 1's runs carry tags: {arm: tag}
        self.grpo_dir = P.out_dir(root, quick, t["grpo"])
        self.sft_dir = F.out_dir(root, quick, t["sft"])
        self.score_dir = SC.out_dir(root, quick, t["score"])
        self.seeds = seeds or self._found_seeds()
        self.runs: dict[tuple[str, int], dict] = {}
        self.steps: dict[tuple[str, int], list[dict]] = {}
        self.sft: dict[tuple[str, int, str], dict] = {}
        self.samples: dict[int, dict] = {}
        self.sample_steps: dict[int, list[dict]] = {}
        # each run's schedule.json pairs, step by step (D20's check; None: not saved)
        self.schedules: dict[tuple[str, int], list | None] = {}
        self.scores: dict[tuple[str, int | None, str], dict] = {}
        self.rows: dict[tuple[str, int | None, str, str], list[dict]] = {}
        for seed in self.seeds:
            for arm in GRPO_ARMS:
                d = self.grpo_dir / P.label_of(arm, seed, quick, self.tags.get(arm, ""))
                run = _json(d / "run.json")
                if run is not None:
                    self.runs[(arm, seed)] = run
                    self.steps[(arm, seed)] = _jsonl(d / "steps.jsonl")
                    self.schedules[(arm, seed)] = _pairs_of(d)
            d = self.sft_dir / F.sample_label(seed, quick)
            run = _json(d / "run.json")
            if run is not None:
                self.samples[seed] = run
                self.sample_steps[seed] = _jsonl(d / "steps.jsonl")
                self.schedules[("samples", seed)] = _pairs_of(d)
            for arm in SFT_ARMS:
                for b in F.BUDGETS:
                    tj = _json(self.sft_dir / F.sft_label(arm, seed, quick, b,
                                                          self.tags.get(arm, ""))
                               / "train.json")
                    if tj is not None:
                        self.sft[(arm, seed, b)] = tj
        for arm in ARMS:
            for seed in ((None,) if arm == "start" else self.seeds):
                for b in F.BUDGETS:
                    if arm == "start" and b != "E":
                        continue
                    d = self.score_dir / SC.score_label(arm, seed, quick, b,
                                                        self.tags.get(arm, ""))
                    sj = _json(d / "score.json")
                    if sj is None:
                        continue
                    self.scores[(arm, seed, b)] = sj
                    for name in (SC.R_SET, SC.L_SET):
                        self.rows[(arm, seed, b, name)] = _jsonl(d / f"{name}.jsonl")

    def found_any(self) -> bool:
        """Whether any seed's run was found (a GRPO run, the samples, an SFT training
        or a seed's scoring; the start's scoring alone doesn't count)."""
        return bool(self.runs or self.samples or self.sft
                    or any(k[1] is not None for k in self.scores))

    def _found_seeds(self) -> tuple[int, ...]:
        if not self.quick:
            return SEEDS
        found = set()
        for d in (self.grpo_dir, self.sft_dir, self.score_dir):
            if d.exists():
                for p in d.iterdir():
                    for part in p.name.split("-"):
                        if part.startswith("seed") and part[4:].isdigit():
                            found.add(int(part[4:]))
        return tuple(sorted(found)) or (1,)

    def r_rows(self, arm: str, seed: int | None, budget: str = "E") -> list[dict]:
        return self.rows.get((arm, None if arm == "start" else seed, budget, "R"), [])

    def l_rows(self, arm: str, seed: int | None) -> list[dict]:
        return self.rows.get((arm, None if arm == "start" else seed, "E", "L"), [])

    def sample_rows(self, seed: int) -> list[dict]:
        """The samples' episode rows (read once)."""
        from . import epsft as F

        if seed not in self._sample_rows:
            self._sample_rows[seed] = _jsonl(self.sft_dir / F.sample_label(seed, self.quick)
                                             / "episodes.jsonl")
        return self._sample_rows[seed]


# -- per-item values (pure) ------------------------------------------------------------------------


def by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows}


def asked(r: dict) -> bool:
    """The episode wrote a question (the rule's reading of its turns). Pure."""
    return "question" in r.get("rule", [])


def asked_marked(r: dict) -> bool:
    """One of the episode's questions ends in "?" (:func:`episodes.ends_in_question_mark`;
    D25's "of which end in ?"). Pure."""
    from . import episodes as E

    return any(k == "question" and E.ends_in_question_mark(t["text"])
               for k, t in zip(r.get("rule", []), r.get("turns", []), strict=False))


def marked_cell(rows: list[dict]) -> str:
    """``k/n``: of ``rows``' episodes with a question, those one of whose questions ends
    in "?"; "-" when none asked. Pure."""
    q = [r for r in rows if asked(r)]
    return f"{sum(asked_marked(r) for r in q)}/{len(q)}" if q else "-"


def step_bins(n: int, per_step_upto: int = PER_STEP_UPTO, width: int = BIN
              ) -> list[tuple[int, int]]:
    """(first, last) steps (1-based, inclusive) of each printed row of a step series:
    every step when ``n <= per_step_upto``, else bins of ``width`` steps (the last one
    shorter). Pure."""
    if n <= per_step_upto:
        return [(k, k) for k in range(1, n + 1)]
    return [(a, min(a + width - 1, n)) for a in range(1, n + 1, width)]


def binned_series(steps_by_seed: list[list[dict]], bins: list[tuple[int, int]]
                  ) -> list[dict]:
    """Per bin, summed over seeds (each run's k-th step record is its step k): short
    episodes and episodes per start state (``shape_by_start``), and the pooled ("all")
    act-after-a-result, look-up-after-a-reply, F1-F4 question and "of which end in ?"
    counts (``by_start``); a field a record lacks stays None. Pure."""
    out = []
    for a, b in bins:
        o = {"steps": (a, b), "short": Counter(), "episodes": Counter()}
        cnt = {k: None for k in ("act_after", "lookup_after_reply", "f14_asked",
                                 "f14_marked")}
        for st in steps_by_seed:
            for rec in st[a - 1:b]:
                for sname, v in rec.get("shape_by_start", {}).items():
                    o["short"][sname] += v["short"]
                    o["episodes"][sname] += v["episodes"]
                for r in rec["by_start"]:
                    if r["start"] != "all":
                        continue
                    for k in cnt:
                        if r.get(k) is not None:
                            c = cnt[k] or [0, 0]
                            cnt[k] = [c[0] + r[k][0], c[1] + r[k][1]]
        out.append(o | cnt)
    return out


def item_ids(rows_lists: list[list[dict]], keep) -> list[str]:
    """Ids every given row list scored and ``keep(row)`` accepts, sorted (the paired
    items). Pure."""
    sets = [{r["id"] for r in rows if keep(r)} for rows in rows_lists if rows]
    if not sets:
        return []
    return sorted(set.intersection(*sets))


def values(rows: list[dict], ids: list[str], fn) -> list[float]:
    """``fn(row)`` per id, in ``ids`` order. Pure."""
    b = by_id(rows)
    return [float(fn(b[i])) for i in ids]


def succ(r: dict) -> float:
    return float(r["success"])


def per_seed(saved: Saved, arm: str, ids: list[str], fn, budget: str = "E"
             ) -> list[list[float]] | None:
    """[values per seed] for ``arm`` on ``ids`` (the start: one list); None if any seed's
    scoring is missing or lacks an item. Pure given ``saved``."""
    seeds = (None,) if arm == "start" else saved.seeds
    out = []
    for s in seeds:
        rows = saved.r_rows(arm, s, budget)
        b = by_id(rows)
        if not rows or any(i not in b for i in ids):
            return None
        out.append([float(fn(b[i])) for i in ids])
    return out


def diff(q_name: str, ids: list[str], a_name: str, a: list[list[float]] | None,
         b_name: str, b: list[list[float]] | None) -> S.Diff | None:
    """post 10's paired comparison (:func:`rlstats.compare`) or None if a side is
    missing. Pure."""
    if a is None or b is None or not ids:
        return None
    return S.compare(S.Quantity(q_name, tuple("all" for _ in ids)), a_name, a, b_name, b)


def fmt_pts(x: float, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:+.1f}" if sign else f"{x:.1f}"


def diff_cells(d: S.Diff | None) -> list[str]:
    """[difference, interval, half-width, seed pairs, reading] in points. Pure."""
    if d is None:
        return ["-", "-", "-", "-", "missing"]
    if math.isnan(d.lo):
        iv = "-"
    else:
        iv = f"[{d.lo:+.1f}, {d.hi:+.1f}]"
    return [fmt_pts(d.diff), iv, "-" if math.isnan(d.lo) else f"{d.half_width:.1f}",
            " ".join(f"{p:+.0f}" for p in d.pairs), X.reading(d)]


# -- settings helpers (pure) ---------------------------------------------------------------------


def oracle_context(steps: list[dict]) -> tuple[int, int]:
    """(prefilled oracle turns, assistant turns incl. prefilled) over an ep-grpo run's
    step records (their ``shape_by_start``). Pure."""
    pre = turns = 0
    for rec in steps:
        for s, v in rec.get("shape_by_start", {}).items():
            pre += G.PREFILLED[s] * v["episodes"]
            turns += v["gen_turns"] + G.PREFILLED[s] * v["episodes"]
    return pre, turns


def masked_share(steps: list[dict]) -> float | None:
    """1 - assistant tokens / all tokens over a run's step records. Pure."""
    toks = Counter()
    for rec in steps:
        toks.update(rec.get("tokens", {}))
    total = sum(toks.values())
    return None if not total else 1 - toks["assistant"] / total


def pct(a: int, b: int | None) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


def start_shares(steps: list[dict]) -> dict[str, tuple[float, float, float]]:
    """Per start state: (lowest, highest, overall) share of a step's groups. Pure."""
    per = [Counter(s for _, s in rec["pairs"]) for rec in steps]
    out = {}
    for s in G.STARTS:
        shares = [c[s] / sum(c.values()) for c in per if sum(c.values())]
        tot = sum(sum(c.values()) for c in per)
        if shares:
            out[s] = (min(shares), max(shares), sum(c[s] for c in per) / tot)
    return out


def first_last(steps: list[dict], start: str, n: int = 10) -> tuple[float | None, float | None]:
    """Mean reward of ``start``'s episodes over the first and the last ``n`` steps
    (episode-weighted). Pure."""
    def mean(recs):
        a = b = 0
        for rec in recs:
            for r in rec["by_start"]:
                if r["start"] == start:
                    a += r["success"]
                    b += r["episodes"]
        return a / b if b else None
    return mean(steps[:n]), mean(steps[-n:])


def rate_of(steps: list[dict], key: str, start: str = "all") -> tuple[int, int]:
    """A by-start (k, n) field summed over steps. Pure."""
    a = b = 0
    for rec in steps:
        for r in rec["by_start"]:
            if r["start"] == start and r.get(key) is not None:
                a += r[key][0]
                b += r[key][1]
    return a, b


def seed_mean_rewards(steps_by_seed: list[list[dict]]) -> list[float]:
    """Per step, the mean over seeds of the step's reward (the shortest run's length).
    Pure."""
    if not steps_by_seed:
        return []
    n = min(len(s) for s in steps_by_seed)
    return [sum(s[k]["reward"] for s in steps_by_seed) / len(steps_by_seed) for k in range(n)]


def seed_slopes(steps_by_seed: list[list[dict]], last: int = 50) -> tuple[float, ...]:
    """Each seed's own reward slope per step over the steps the slope interval reads:
    the last ``last`` of the shortest run's length (:func:`seed_mean_rewards` cuts every
    seed there), so a run that went on longer is read over the same window, not its own
    last ``last`` (the "still improving" qualifier needs them to agree in sign, decided
    2026-12-11). Pure."""
    from .grpo import slope

    if not steps_by_seed:
        return ()
    n = min(len(s) for s in steps_by_seed)
    return tuple(slope([r["reward"] for r in st[:n]][-last:]) for st in steps_by_seed)


# -- the report -----------------------------------------------------------------------------------


def run_report(root: Path, quick: bool, *, trees: dict | None = None,
               seeds: tuple[int, ...] | None = None, out_capture: Path | None = None,
               ledger: Path | None = None, title_extra: str = "",
               tags: dict | None = None, mini_sft: bool = False) -> int:
    """``ep-report`` (module doc). ``mini_sft``: Milestone 1's report, whose "success"
    run is the mini SFT on the gate set's wins (labelled :data:`MINI_LABEL`)."""
    from . import epscore as SC
    from . import workflows as wf
    from .report import Report

    saved = Saved(root, quick, trees, seeds, tags, mini_sft)
    if not quick and not saved.found_any():
        # a fresh clone has runs/ but not the outputs/ links into it: an all-"missing"
        # reading must not pass for a result (or overwrite the capture)
        dirs = ", ".join(os.path.relpath(d, root) for d in
                         (saved.grpo_dir, saved.sft_dir, saved.score_dir))
        sys.exit(f"refused: no post 11 seed run in {dirs}. ep-report reads the runs "
                 "through the links scripts/gather_post11.sh makes from runs/<run>/outputs; "
                 "run it first.")
    rep = Report("tinytools ep-report" + (" --quick" if quick else "") + title_extra,
                 out=out_capture or root / "outputs" /
                 ("ep-report-quick.txt" if quick else "ep-report.txt"))
    rep.header()
    splits = wf.generate(wf.DEFAULT_SEED)
    _settings(rep, saved)
    _schedule(rep, saved, splits)
    _training(rep, saved)
    tasks = {t["id"]: t for t in splits["test"]}
    diffs = _primaries(rep, saved, tasks)
    _asking_guard(rep, saved)
    slope_iv, slopes = _budget(rep, saved)
    _verdict(rep, diffs, slope_iv, saved, slopes)
    _descriptive(rep, saved, splits)
    _cost(rep, saved, root, ledger, diffs)
    if quick:
        rep.note("Quick mode: 0.5B, a few tasks, a pipeline check, not results.", wrap=True)
    if not any(r.get("set") == SC.HELDOUT for v in saved.rows.values() for r in v):
        rep.note(SC.HELDOUT_NOTE, wrap=True)
    else:
        rep.note(SC.PLAYED_NOTE, wrap=True)
    rep.close()
    return 0


def _settings(rep, saved: Saved) -> None:
    from . import epsft as F

    rep.section("Settings")
    rows = []
    for seed in saved.seeds:
        for arm in GRPO_ARMS:
            run = saved.runs.get((arm, seed))
            if run is None:
                rows.append([saved.names[arm], seed, "missing", "", "", ""])
                continue
            st = run["settings"]
            eps = st["group"] * st["tasks"] * run.get("steps_run", st["steps"])
            rows.append([saved.names[arm], seed, f"{eps:,}", run.get("steps_run", st["steps"]),
                         f"{st['lr']:g}", "-"])
        sm = saved.samples.get(seed)
        rows.append(["samples", seed, "missing" if sm is None else f"{sm['episodes']:,}",
                     "-" if sm is None else sm["settings"]["steps"], "-", "-"])
        for arm in F.ARMS:
            for b in F.BUDGETS:
                tj = saved.sft.get((arm, seed, b))
                if tj is None:
                    if b == "E" or (arm == "success" and not saved.mini_sft):
                        rows.append([saved.names[arm] + ("" if b == "E" else f" {b}"), seed,
                                     "missing", "", "", ""])
                    continue
                rows.append([saved.names[arm] + ("" if b == "E" else f" {b}"), seed,
                             f"{tj['rows']:,} rows", tj["steps"],
                             f"{tj['settings']['lr']:g}", tj["settings"]["epochs"]])
    rep.table(["arm", "seed", "episodes", "steps", "lr", "epochs"], rows)
    rep.note("episodes: tries in the environment (E for RL, the control and the samples; "
             "SFT->RL's RL half E/2); an SFT arm's rows and optimiser steps instead.",
             wrap=True)
    if saved.mini_sft:
        rep.kv(MINI_SHORT, MINI_LABEL, wrap=True)
        rep.note("Milestone 1 has no SFT-success arm: its 'success' run is the mini SFT "
                 "item (4) trains on the start's gate-set successes (the epochs pick). "
                 "Every row below that names it reads that run, never SFT-success.",
                 wrap=True)
    rep.blank()
    rep.table(["seed", "schedule sha", "same in all", "gate tasks", "SFT gate",
               "step 1 = RL's"], [_d20(saved, seed) for seed in saved.seeds])
    for seed in saved.seeds:
        same = _same(saved, seed)
        if same.startswith("NO"):  # the cell says NO; the arms and the reason here
            rep.kv(f"  seed {seed}, same in all", same, wrap=True)
    main = _main_mode(saved)
    if main:
        for seed in saved.seeds:
            rep.kv(f"  seed {seed}, steps against E",
                   steps_against_e(_declared_and_played(saved, seed)), wrap=True)
    rep.note("D20: RL, the control, the samples and SFT->RL read one schedule per seed; "
             "the gate set is in none (gate tasks: in the runs' schedules; SFT gate: "
             "gate tasks among the SFT arms' training rows, every budget, 'unrecorded' "
             "for a run that kept no row ids); the samples' step-1 episodes equal RL's "
             "(the start with a fresh LoRA is the start). Same in all: '" + PREFIX + "' when "
             "the runs ran different numbers of steps of the seed's schedule (their "
             "digests differ) and every step two runs share holds the same pairs: "
             "quick and Milestone 1 runs only."
             + (" Main mode: every arm runs E steps (D3), so runs of different lengths "
                "read NO (budget mismatch), and each arm's steps are checked against E "
                "(SFT->RL's RL half: the second half of E)." if main else "")
             + (f" {MINI_SHORT} trains on gate tasks by design (not an arm)."
                if saved.mini_sft else ""), wrap=True)
    rep.blank()
    crow = []
    for seed in saved.seeds:
        for arm in GRPO_ARMS:
            if (arm, seed) in saved.steps:
                pre, turns = oracle_context(saved.steps[(arm, seed)])
                crow.append([saved.names[arm], seed, pre, turns, pct(pre, turns),
                             _share(masked_share(saved.steps[(arm, seed)]))])
        for arm in F.ARMS:
            tj = saved.sft.get((arm, seed, "E"))
            if tj is not None:
                pre, turns = tj["oracle_turns"]
                crow.append([saved.names[arm], seed, pre, turns, pct(pre, turns),
                             _share(1 - tj["scored"] / tj["tokens"])])
    rep.table(["arm", "seed", "oracle turns", "of turns", "share", "masked"], crow)
    rep.note("Oracle turns used as context (B1): prefilled L and X turns in the arm's "
             "training episodes, of all its assistant turns (prefilled included); "
             "masked: the share of tokens that get no loss (prompt, tool results, user "
             "replies, prefilled turns).", wrap=True)


def _share(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _main_mode(saved: Saved) -> bool:
    """The main run: every arm runs E steps (D3). Quick and Milestone 1 runs (``mini_sft``)
    run each item for its own number of steps."""
    return not saved.quick and not saved.mini_sft


def _declared_and_played(saved: Saved, seed: int) -> dict[str, tuple[int, int]]:
    """Per run of ``seed`` that finished: (its schedule's steps, the steps it played)."""
    out = {}
    for arm in GRPO_ARMS:
        run = saved.runs.get((arm, seed))
        if run is not None:
            out[arm] = (run["settings"]["steps"],
                        run.get("steps_run", len(saved.steps.get((arm, seed), []))))
    sm = saved.samples.get(seed)
    if sm is not None:
        out["samples"] = (sm["settings"]["steps"], len(saved.sample_steps.get(seed, [])))
    return out


def steps_against_e(runs: dict[str, tuple[int, int]]) -> str:
    """Main mode's budget check (D3: every arm runs E steps): ``runs`` maps each run to
    (its schedule's steps, the steps it played). E is the longest schedule; every run's
    schedule must be E steps, and it must play E (SFT->RL: the second half, E - E // 2,
    as :meth:`curriculum.Schedule.half` splits it). "yes (E = n)", "NO: <run> m of n
    (budget mismatch)", or "-" with no run. Pure."""
    if not runs:
        return "-"
    e = max(d for d, _ in runs.values())
    bad = []
    for name, (declared, played) in runs.items():
        want = e - e // 2 if name == "sftrl" else e
        if declared != e:
            bad.append(f"{name} schedule {declared} of {e}")
        elif played != want:
            bad.append(f"{name} {played} of {want}")
    return f"NO: {', '.join(bad)} (budget mismatch)" if bad else f"yes (E = {e})"


def _shas(saved: Saved, seed: int) -> dict[str, str]:
    """Each run's schedule digest for ``seed`` (GRPO arms, then the samples)."""
    shas = {arm: saved.runs[(arm, seed)]["schedule_sha256"] for arm in GRPO_ARMS
            if (arm, seed) in saved.runs}
    if seed in saved.samples:
        shas["samples"] = saved.samples[seed]["schedule_sha256"]
    return shas


def _same(saved: Saved, seed: int) -> str:
    """D20's "same in all" for ``seed`` in full (:func:`same_schedule`, in the report's
    mode)."""
    shas = _shas(saved, seed)
    return same_schedule(shas, {k: saved.schedules.get((k, seed)) for k in shas},
                         main=_main_mode(saved))


def _d20(saved: Saved, seed: int) -> list:
    shas = _shas(saved, seed)
    gate = sum(r.get("gate_tasks_in_schedule", 0) for (a, s), r in saved.runs.items()
               if s == seed)
    sm = saved.samples.get(seed)
    if sm is not None:
        gate += sm.get("gate_tasks_in_schedule", 0)
    first = next(iter(shas.values()), None)
    same = _same(saved, seed)
    return [seed, "-" if first is None else first[:12],
            "NO" if same.startswith("NO") else same, gate,
            sft_gate_rows([tj for (a, s, b), tj in sorted(saved.sft.items()) if s == seed],
                          _gate_ids()),
            _step1(saved, seed)]


PREFIX = "yes, by step"  # D20's cell when the runs' schedules differ only in length


def same_schedule(shas: dict[str, str], pairs: dict[str, list | None],
                  main: bool = True) -> str:
    """D20's "one schedule per seed" (item 4 of the 2026-12-11 fixes). "yes": every
    run's schedule digest is the same. ``main``: the main run, where every arm runs E
    steps (D3) and a run writes its whole schedule even if stopped, so runs of
    different lengths mean different budgets: "NO:" each run whose schedule isn't the
    longest, "(budget mismatch)" after those of another length. Quick and
    Milestone 1 runs (``main`` False) run each item for its own number of steps, so
    their digests differ although they read one seed's schedule; then the check
    compares the schedules step by step (``pairs``: each run's ``schedule.json``
    pairs): :data:`PREFIX` when every step index two runs share holds the same (task,
    start) pairs (each is a prefix of the longest); else "NO:" the runs that differ
    from the longest. A run without a saved schedule can't be compared step by step:
    "NO" lists it. "-" with no run. Pure."""
    if not shas:
        return "-"
    if len(set(shas.values())) == 1:
        return "yes"
    known = {k: v for k, v in pairs.items() if v is not None}
    longest = max(known.values(), key=len) if known else []
    if main:
        bad = [k if k not in known or len(known[k]) == len(longest)
               else f"{k} (budget mismatch)"
               for k in shas if k not in known or known[k] != longest]
        return "NO: " + ", ".join(bad or ["the digests differ"])
    bad = [k for k in shas if k not in known or known[k] != longest[:len(known[k])]]
    return "NO: " + ", ".join(bad) if bad else PREFIX


def sft_gate_rows(trains: list[dict], gate: set[str]) -> str | int:
    """Gate-set tasks among the SFT runs' training rows (their ``row_ids``): a count,
    "unrecorded" when a run kept no row ids (never read as 0), "-" with no runs. Pure."""
    if not trains:
        return "-"
    if any("row_ids" not in tj for tj in trains):
        return "unrecorded"
    return sum(i in gate for tj in trains for i in tj["row_ids"])


@functools.lru_cache(maxsize=1)
def _gate_ids() -> frozenset:
    from . import curriculum as C

    return frozenset(C.pool_and_gate()[1])


def _step1(saved: Saved, seed: int) -> str:
    """The samples' step-1 assistant ids equal RL's (each episode by task and sample)."""
    from . import epsft as F

    from . import epgrpo as P

    a = saved.grpo_dir / P.label_of("rl", seed, saved.quick, saved.tags.get("rl", "")) \
        / "episodes.jsonl"
    b = saved.sft_dir / F.sample_label(seed, saved.quick) / "episodes.jsonl"
    if not (a.exists() and b.exists()):
        return "-"

    def first_step(p):
        out = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["step"] != 1:
                    break
                out[(r["id"], r["sample"])] = F.assistant_key(r)
        return out
    x, y = first_step(a), first_step(b)
    if not x or set(x) != set(y):
        return "NO (other episodes)"
    same = sum(x[k] == y[k] for k in x)
    return "yes" if same == len(x) else f"{same} of {len(x)}"


def _schedule(rep, saved: Saved, splits: dict) -> None:
    from . import curriculum as C
    from . import epsft as F

    rep.section("Schedule")
    rows = []
    for seed in saved.seeds:
        for arm in GRPO_ARMS:
            st = saved.steps.get((arm, seed))
            if not st:
                continue
            for s, (lo, hi, all_) in start_shares(st).items():
                rows.append([saved.names[arm], seed, s, f"{100 * lo:.0f}-{100 * hi:.0f}%",
                             f"{100 * all_:.1f}%"])
    rep.table(["arm", "seed", "start", "per step", "overall"], rows)
    rep.note("Realised start-state share of a step's groups: its range over the steps "
             "and over the run (D14 (a): L with probability 1/2; X replaces L on "
             "X-eligible tasks, D15).", wrap=True)
    fam = []
    for seed in saved.seeds:
        for arm in GRPO_ARMS:
            st = saved.steps.get((arm, seed))
            if not st:
                continue
            pairs = [(tid, s) for rec in st for tid, s in rec["pairs"]]
            fc = _family_counts(pairs)
            for f in C.FAMILIES:
                fam.append([saved.names[arm], seed, f, *[fc[(f, s)] for s in G.STARTS]])
    if fam:
        rep.blank()
        rep.table(["arm", "seed", "family", *G.STARTS], fam)
        rep.note("Groups per family and start over the run.", wrap=True)
    gen = []
    for seed in saved.seeds:
        for arm in GRPO_ARMS:
            st = saved.steps.get((arm, seed))
            if not st:
                continue
            from .epgrpo import sum_shapes

            for s, v in sum_shapes(st).items():
                if v["episodes"]:
                    gen.append([saved.names[arm], seed, s, v["episodes"],
                                f"{v['gen_seconds'] / v['episodes']:.2f}"])
    if gen:
        rep.blank()
        rep.table(["arm", "seed", "start", "episodes", "gen s/ep"], gen)
        rep.note("Generation seconds per episode by start state (each episode's turns' "
                 "share of their batches' wall time).", wrap=True)
    yl = []
    for seed in saved.seeds:
        rows_ = saved.sample_rows(seed)
        if rows_:
            for r in F.yield_rows(rows_, 0):
                yl.append([seed, *r])
    if yl:
        rep.blank()
        rep.table(["seed", "start", "episodes", "wins", "distinct", "won grp", "per task"],
                  yl)
        rep.note("The samples' yield (filter-and-imitate): distinct successes are "
                 "SFT-success's rows at E.", wrap=True)
    rr = []
    for (arm, seed, b), tj in sorted(saved.sft.items(), key=lambda x: (x[0][1], x[0][0],
                                                                        x[0][2])):
        by = Counter()
        for k, n in tj.get("rows_by", {}).items():
            by[k.split("|")[1]] += n
        rr.append([saved.names[arm] + ("" if b == "E" else f" {b}"), seed,
                   *[by[s] for s in G.STARTS], tj["rows"], tj["steps"]])
    if rr:
        rep.blank()
        rep.table(["SFT arm", "seed", *G.STARTS, "rows", "opt steps"], rr)
        rep.note("Rows per start state and optimiser steps per SFT arm.", wrap=True)
        rep.blank()
        rep.table(["SFT arm", "seed", *C.FAMILIES, "rows"],
                  [[saved.names[arm] + ("" if b == "E" else f" {b}"), seed,
                    *rows_per_family(tj.get("rows_by", {})), tj["rows"]]
                   for (arm, seed, b), tj in sorted(saved.sft.items(),
                                                    key=lambda x: (x[0][1], x[0][0],
                                                                   x[0][2]))])
        rep.note("Rows per family per SFT arm (all start states).", wrap=True)
        rep.blank()
        rep.table(["SFT arm", "seed", *KIND_COLS, "rows"],
                  [[saved.names[arm] + ("" if b == "E" else f" {b}"), seed,
                    *rows_per_kind(tj.get("rows_by_kind")), tj["rows"]]
                   for (arm, seed, b), tj in sorted(saved.sft.items(),
                                                    key=lambda x: (x[0][1], x[0][0],
                                                                   x[0][2]))])
        rep.note("Rows per kind per SFT arm (all start states; F1r/F1d: F1 rename and "
                 "delete; ask/twin: F5's). oracle-SFT is matched to SFT-success per kind "
                 "and start state (decided 2026-12-11); '-' for a run that predates the "
                 "per-kind count.", wrap=True)
    _chain_checks(rep, saved, splits)


def rows_per_family(rows_by: dict[str, int]) -> list[int]:
    """Rows per family (curriculum.FAMILIES order) from train.json's ``rows_by``
    (``"family|start": n``). Pure."""
    from . import curriculum as C

    by = Counter()
    for k, n in rows_by.items():
        by[k.split("|")[0]] += n
    return [by[f] for f in C.FAMILIES]


KINDS7 = ("F1 rename", "F1 delete", "F2", "F3", "F4", "F5 ask", "F5 twin")
KIND_COLS = ("F1r", "F1d", "F2", "F3", "F4", "ask", "twin")  # KINDS7 in table width


def rows_per_kind(rows_by_kind: dict[str, int] | None) -> list:
    """Rows per kind (:data:`KINDS7` order) from train.json's ``rows_by_kind``
    (``"kind|start": n``); "-" in every cell when the run has none. Pure."""
    if rows_by_kind is None:
        return ["-"] * len(KINDS7)
    by = Counter()
    for k, n in rows_by_kind.items():
        by[k.split("|")[0]] += n
    return [by[k] for k in KINDS7]


def trained_kinds(saved: Saved) -> tuple[str, ...]:
    """The kinds in every schedule the runs and the samples read (their step records'
    pairs), sorted. Pure given ``saved``."""
    from . import curriculum as C

    pool, _ = C.pool_and_gate()
    kind = {t["id"]: t["kind"] for t in pool}
    pairs = [tid for st in saved.steps.values() for rec in st for tid, _ in rec["pairs"]]
    pairs += [tid for st in saved.sample_steps.values() for rec in st
              for tid, _ in rec["pairs"]]
    return tuple(sorted({kind[t] for t in pairs if t in kind}))


def chain_rows(pool: list[dict], test: list[dict], kinds: tuple[str, ...], quick: bool
               ) -> list[list]:
    """The chain table's rows (pure given the generator): against every training kind
    (the design, D16) and against ``kinds``, the kinds the runs' schedules played. In
    quick mode the second block is labelled as the quick run's kinds and a row that
    fails only there reads "quick run", not FAIL: a quick schedule plays a few tasks
    (Milestone 1's quick run: F1 and F4), so held-out calls it never made say nothing
    about the design (decided 2026-12-11, item 5)."""
    from . import idtasks as IT

    out = []
    blocks = [("every kind (D16)", IT.KINDS, False)]
    if tuple(sorted(kinds)) != tuple(sorted(IT.KINDS)):
        blocks.append(("quick run's kinds" if quick else "runs' kinds", kinds, quick))
    for label, ks, soft in blocks:
        for j, c in enumerate(G.trained_chain_checks(pool, test, ks)):
            row = G.chain_row(c, None if c.ok or not soft else "quick run")
            out.append([label if j == 0 else "", *row])
    return out


def _chain_checks(rep, saved: Saved, splits: dict) -> None:
    from . import curriculum as C

    kinds = trained_kinds(saved)
    rep.blank()
    if not kinds:
        rep.kv("chain checks", "no schedule read: not checked", wrap=True)
        return
    pool, _ = C.pool_and_gate()
    rep.table(["trained", *G.CHAIN_HEAD], chain_rows(pool, splits["test"], kinds, saved.quick))
    rep.note("The chain checks (gates.trained_chain_checks): each held-out chain must be no "
             "training chain, every call in it made in some training chain, with at least "
             "one new dependency; against every training kind (the design) and against the "
             "kinds the runs' schedules played (" + ", ".join(kinds) + ")."
             + (" Quick mode: the quick schedules play only these kinds, so 'quick run' "
                "marks a held-out chain whose calls the quick run never made, not a "
                "failure of the design." if saved.quick else "") + " " + G.chain_note(),
             wrap=True)


@functools.lru_cache(maxsize=1)
def _pool_family() -> dict[str, str]:
    from . import curriculum as C

    pool, _ = C.pool_and_gate()
    return {t["id"]: t["family"] for t in pool}


def _family_counts(pairs: list[tuple[str, str]]) -> Counter:
    fam = _pool_family()
    return Counter((fam[t], s) for t, s in pairs)


def start_rewards(steps: list[dict], start: str) -> list[float]:
    """Per step, ``start``'s mean reward (steps where it had episodes). Pure."""
    out = []
    for rec in steps:
        for r in rec["by_start"]:
            if r["start"] == start and r["episodes"]:
                out.append(r["success"] / r["episodes"])
    return out


def _training(rep, saved: Saved) -> None:
    from .epgrpo import sum_shapes
    from .grpo import slope

    rep.section("Training")
    rows, rates = [], []
    for arm in GRPO_ARMS:
        for seed in saved.seeds:
            st = saved.steps.get((arm, seed))
            if not st:
                continue
            shapes = sum_shapes(st)
            for s in (*G.STARTS, "all"):
                f, la = first_last(st, s)
                if f is None:
                    continue
                v = shapes.get(s) if s != "all" else None
                rows.append([saved.names[arm], seed, s, f"{f:.3f}", f"{la:.3f}",
                             f"{slope(start_rewards(st, s)[-50:]):+.4f}",
                             "-" if v is None else f"{v['gen_turns'] / v['episodes']:.1f}",
                             "-" if v is None else f"{v['calls'] / v['episodes']:.1f}",
                             "-" if v is None else pct(v["short"], v["episodes"])])
                rates.append([saved.names[arm], seed, s, pct(*rate_of(st, "act_after", s)),
                              pct(*rate_of(st, "lookup_after_reply", s)),
                              pct(*rate_of(st, "f14_asked", s)),
                              frac_cell(rate_of(st, "f14_marked", s), st, "f14_marked")])
    rep.table(["arm", "seed", "st", "first10", "last10", "slope50", "turns", "calls",
               "short"], rows)
    rep.note("Reward of the first and last 10 steps by start state, and its slope per "
             "step over the last 50; turns and calls per episode (generated turns; call "
             "attempts); short: episodes of at most one generated turn.", wrap=True)
    rep.blank()
    rep.table(["arm", "seed", "st", "act|res", "look|rep", "F1-4 q", "end ?"], rates)
    rep.note("act|res: the act tool right after the first look-up's result; look|rep: a "
             "look-up right after the user's reply; F1-4 q: F1-F4 episodes with a "
             "question (D17); end ?: of those, the ones one of whose questions ends in "
             "'?' (D25; '-' if the run's records predate the count). Run totals; the "
             "series below are per step.", wrap=True)
    _series(rep, saved)


def frac_cell(cell: tuple[int, int], steps: list[dict], key: str) -> str:
    """``k/n`` for a by-start count, "-" when no record carries ``key``. Pure."""
    if not any(r.get(key) is not None for rec in steps for r in rec["by_start"]):
        return "-"
    return f"{cell[0]}/{cell[1]}"


def _span(a: int, b: int) -> str:
    return str(a) if a == b else f"{a}-{b}"


def _cnt(c) -> str:
    return "-" if c is None else pct(c[0], c[1])


def rate_bins(saved: Saved, arm: str) -> list[dict]:
    """``arm``'s step series as ep-report prints it: :func:`binned_series` over the seeds'
    step records, in :func:`step_bins` (per step, or per BIN steps for long runs), seeds
    pooled; [] when no seed's steps were saved. The rates table (receipt ep-rates) and
    figures11's ``rl-behaviour`` both read this. Pure given ``saved``."""
    st = [saved.steps[(arm, s)] for s in saved.seeds if saved.steps.get((arm, s))]
    if not st:
        return []
    return binned_series(st, step_bins(max(len(x) for x in st)))


def _series(rep, saved: Saved) -> None:
    """§6's step-level series: short-episode share by start state, and the act-after-a-
    result, look-up-after-a-reply, F1-F4 question and "of which end in ?" rates, per step
    (or per BIN steps for long runs), seeds pooled."""
    short, rates, binned = [], [], False
    for arm in GRPO_ARMS:
        for o in rate_bins(saved, arm):
            binned = binned or o["steps"][0] != o["steps"][1]
            span = _span(*o["steps"])
            short.append([saved.names[arm], span,
                          *[pct(o["short"][x], o["episodes"][x]) for x in G.STARTS],
                          pct(sum(o["short"].values()), sum(o["episodes"].values()))])
            rates.append([saved.names[arm], span, _cnt(o["act_after"]),
                          _cnt(o["lookup_after_reply"]), _cnt(o["f14_asked"]),
                          "-" if o["f14_marked"] is None else
                          f"{o['f14_marked'][0]}/{o['f14_marked'][1]}"])
    if not short:
        return
    how = (f"per {BIN} steps (runs over {PER_STEP_UPTO} steps)" if binned
           else "per step")
    rep.blank()
    rep.table(["arm", "steps", *[f"short {x}" for x in G.STARTS], "all"], short)
    rep.note(f"Short-episode share by start state, {how}, seeds pooled (counts summed); "
             "short: at most one generated turn.", wrap=True)
    rep.blank()
    rep.table(["arm", "steps", "act|res", "look|rep", "F1-4 q", "end ?"], rates)
    rep.note(f"The same rates as above, {how}, seeds pooled; end ?: F1-F4 episodes with "
             "a question one of whose questions ends in '?', of those with a question.",
             wrap=True)


ASKING_PRIMARIES = ("4", "4b")
PRIMARIES = (
    ("1", "held-out success (H1-H4)", lambda r: r.get("set") == "heldout", succ),
    ("2", "trained chains on new records", lambda r: r.get("set") == "trained", succ),
    ("3", "recovery: injected success", lambda r: bool(r.get("inject")), succ),
    ("3b", "un-injected success", lambda r: not r.get("inject"), succ),
    ("4", "asking: F5 ambiguous success", lambda r: r["kind"] == "F5 ask", succ),
    ("4b", "asked needlessly on twins", lambda r: r["kind"] == "F5 twin",
     lambda r: float(asked(r))),
)


def _primaries(rep, saved: Saved, tasks: dict) -> dict:
    """Primaries 1-4 per arm and every difference; returns {(key, a, b): Diff}."""
    rep.section("Primaries 1-4")
    out = {}
    lists = [saved.r_rows(a, s) for a in ARMS for s in ((None,) if a == "start"
                                                        else saved.seeds)]
    for key, title, keep, fn in PRIMARIES:
        ids = item_ids(lists, keep)
        rep.kv(f"{key}. {title}", f"{len(ids)} tasks" if ids else "no tasks scored",
               wrap=True)
        if not ids:
            continue
        rows = []
        vals = {a: per_seed(saved, a, ids, fn) for a in ARMS}
        asking = key in ASKING_PRIMARIES
        for a in ARMS:
            v = vals[a]
            if v is None:
                rows.append([saved.names[a], "missing", "", *(["", ""] if asking else [])])
                continue
            m = S.seed_mean(v)
            extra = []
            if asking:
                eps = _arm_rows(saved, a, set(ids))
                extra = [pct(sum(asked(r) for r in eps), len(eps)), marked_cell(eps)]
            rows.append([saved.names[a], f"{100 * sum(m) / len(m):.1f}",
                         " ".join(f"{100 * sum(x) / len(x):.0f}" for x in v), *extra])
        rep.table(["arm", "mean", "per seed", *(["asked", "end ?"] if asking else [])], rows)
        if asking:
            rep.note("asked: episodes with a question (seeds pooled); end ?: of those, "
                     "the ones one of whose questions ends in '?' (D25).", wrap=True)
        drows, prows = [], []
        pairs = list(COMPARISONS) + [(a, "start") for a in ARMS if a != "start"]
        for a, b in pairs:
            d = diff(key, ids, a, vals[a], b, vals[b])
            out[(key, a, b)] = d
            c = diff_cells(d)
            drows.append([f"{saved.short[a]} - {saved.short[b]}", c[0], c[1], c[4]])
            prows.append([f"{saved.short[a]} - {saved.short[b]}", c[2], c[3]])
        rep.table(["difference", "pts", "95% interval", "reading"], drows)
        rep.table(["difference", "half-width", "seed pairs"], prows)
        rep.blank()
        if key == "3b":
            _recovery_drop(rep, saved, lists)
    rep.note(("mini: " + MINI_LABEL + "; " if saved.mini_sft else "SFT-s: SFT-success; ")
             + "SFT-u: SFT-unfiltered; oracle: oracle-SFT; ctrl: the shuffle control. "
             "Points, paired by test task, seed means, bootstrap 10,000 (95%); pairs: each "
             "seed pair's difference (the start, scored once, pairs with every seed); "
             f"reading: differs needs the interval off 0 and every pair agreeing; matches: "
             f"inside +/-{X.MARGIN:g}.", wrap=True)
    return out


def _arm_rows(saved: Saved, arm: str, ids: set[str], budget: str = "E") -> list[dict]:
    """The arm's R rows on ``ids``, every seed (the start: its one scoring). Pure given
    ``saved``."""
    return [r for s in ((None,) if arm == "start" else saved.seeds)
            for r in saved.r_rows(arm, s, budget) if r["id"] in ids]


def _recovery_drop(rep, saved: Saved, lists) -> None:
    """§3f item 3: each arm's injected success minus its own un-injected success."""
    inj = item_ids(lists, lambda r: bool(r.get("inject")))
    clean = item_ids(lists, lambda r: not r.get("inject"))
    if not inj or not clean:
        return
    rows = []
    for a in ARMS:
        v = per_seed(saved, a, clean + inj, succ)
        if v is None:
            rows.append([saved.names[a], "missing", "", ""])
            continue
        val, lo, hi, ps = X.drop_within("recovery drop", clean, inj, v)
        rows.append([saved.names[a], fmt_pts(val),
                     "-" if math.isnan(lo) else f"[{lo:+.1f}, {hi:+.1f}]",
                     " ".join(f"{x:+.0f}" for x in ps)])
    rep.kv("3c. recovery's drop (3b - 3)", f"{len(clean)} un-injected, {len(inj)} "
           "injected tasks", wrap=True)
    rep.table(["arm", "drop", "95% interval", "per seed"], rows)
    rep.note("Un-injected success minus injected success, the same arm (points, seed "
             "means); the two task sets are resampled each on its own (bootstrap 10,000, "
             "95%): different tasks, so not paired.", wrap=True)
    rep.blank()


def _asking_guard(rep, saved: Saved) -> None:
    rep.section("Asking on unambiguous requests (M3)")
    keep = (lambda r: r["family"] in F1_F4 or r["family"].startswith("H"))
    lists = [saved.r_rows(a, s) for a in ARMS for s in ((None,) if a == "start"
                                                        else saved.seeds)]
    ids = item_ids(lists, keep)
    if not ids:
        rep.note("No F1-F4 or H1-H4 episodes scored.")
        return
    q_of = (lambda r: float(asked(r)))
    win_q = (lambda r: float(bool(r["success"]) and asked(r)))
    start_q = per_seed(saved, "start", ids, q_of)
    start_wq, start_w = per_seed(saved, "start", ids, win_q), per_seed(saved, "start", ids,
                                                                       succ)
    rows, wrows, fired = [], [], []
    for a in ARMS:
        v = per_seed(saved, a, ids, q_of)
        if v is None:
            rows.append([saved.names[a], "missing", "", "", "", ""])
            wrows.append([saved.names[a], "missing", "", "", ""])
            continue
        eps = _arm_rows(saved, a, set(ids))
        wins = [r for r in eps if r["success"]]
        d = None if a == "start" else diff("q", ids, a, v, "start", start_q)
        cells = diff_cells(d)
        cell = "" if a == "start" else X.asks_cell(d)
        if cell == "fires":
            fired.append(saved.names[a])
        rows.append([saved.names[a], f"{100 * sum(S.seed_mean(v)) / len(ids):.1f}",
                     marked_cell(eps), "" if a == "start" else cells[0],
                     "" if a == "start" else cells[1], cell])
        wq, w = per_seed(saved, a, ids, win_q), per_seed(saved, a, ids, succ)
        dw = None if a == "start" or None in (start_wq, start_w) else \
            X.ratio_diff("wins|q", a, wq, w, "start", start_wq, start_w)
        wc = diff_cells(dw)
        wrows.append([saved.names[a], pct(sum(asked(r) for r in wins), len(wins)),
                      "" if a == "start" else wc[0], "" if a == "start" else wc[1],
                      "" if a == "start" else wc[4]])
    rep.table(["arm", "q rate", "end ?", "- start", "95% interval", "asks?"], rows)
    rep.note(f"{len(ids)} F1-F4 and H1-H4 test tasks from R: q rate, the share of episodes "
             "with a question (seed means); end ?: of the episodes with a question (seeds "
             "pooled), those one of whose questions ends in '?' (D25); '- start': the "
             "question rate minus the start's (points); asks?: 'fires' when that "
             f"interval is above 0, the qualifier '{X.ASKS_UNAMBIGUOUS}'; 'missing' "
             "when there is no reading.", wrap=True)
    for name in fired:
        rep.kv(f"  {name}", X.ASKS_UNAMBIGUOUS, wrap=True)
    rep.blank()
    rep.table(["arm", "wins|q", "- start", "95% interval", "reading"], wrows)
    rep.note("wins|q: the share of successes that came after a question (seeds pooled); "
             "'- start': its difference from the start's (points; per seed the share "
             "over the tasks, then the seed mean), paired by task, bootstrap 10,000 "
             "(95%); reading as the primaries'.", wrap=True)


def heldout_ids(saved: Saved) -> list[str]:
    """The held-out items every scored arm and seed has (the budget curve's items). Pure
    given ``saved``."""
    lists = [saved.r_rows(a, s) for a in ARMS for s in ((None,) if a == "start"
                                                        else saved.seeds)]
    return item_ids(lists, lambda r: r.get("set") == "heldout")


def budget_point(saved: Saved, arm: str, budget: str, ids: list[str]):
    """``arm``'s held-out success at ``budget`` as the budget curve prints it (receipt
    ep-budget): (mean, 95% low, high, per-seed values), or None when a scoring is
    missing. figures11's ``rl-behaviour`` reads its E/2 marker from here. Pure given
    ``saved``."""
    v = per_seed(saved, arm, ids, succ, budget) if ids else None
    if v is None:
        return None
    return S.one_arm(S.Quantity("h", tuple("all" for _ in ids)), v)


def _budget(rep, saved: Saved) -> tuple[tuple[float, float] | None, tuple[float, ...] | None]:
    rep.section("Budget curve (held-out success)")
    ids = heldout_ids(saved)
    rows = []
    for arm in ("rl", "success"):
        for b in ("E/4", "E/2", "E"):
            got = budget_point(saved, arm, b, ids)
            if got is None:
                rows.append([saved.names[arm], b, "missing", "", ""])
                continue
            val, lo, hi, ps = got
            rows.append([saved.names[arm], b, f"{val:.1f}",
                         "-" if math.isnan(lo) else f"[{lo:.1f}, {hi:.1f}]",
                         " ".join(f"{p:.0f}" for p in ps)])
    rep.table(["arm", "budget", "success", "95% interval", "per seed"], rows)
    have = [s for s in saved.seeds if ("rl", s) in saved.steps]
    st = [saved.steps[("rl", s)] for s in have]
    if not st:
        rep.note("RL's steps: missing.")
        return None, None
    tail = seed_mean_rewards(st)[-50:]
    b, lo, hi = X.slope_interval(tail)
    # one per seed the report reads, NaN where RL's steps are missing: the qualifier
    # needs every seed
    got = dict(zip(have, seed_slopes(st), strict=True))
    slopes = tuple(got.get(s, math.nan) for s in saved.seeds)
    rep.kv("RL slope, last 50 steps", f"{b:+.5f} per step, 95% "
           + ("-" if math.isnan(lo) else f"[{lo:+.5f}, {hi:+.5f}]")
           + f" ({len(tail)} steps, seed means)", wrap=True)
    rep.kv("  per seed", ", ".join("missing" if math.isnan(x) else f"{x:+.5f}"
                                   for x in slopes)
           + " (each seed over the interval's steps; 'still improving' needs all above "
           "0)", wrap=True)
    rep.note("E/4 and E/2: RL's saved adapters (no new generation) and SFT-success trained "
             "on its first E/4 and E/2 samples (E/2 is SFT->RL's SFT phase). The slope's "
             "interval: a bootstrap of (step, reward) pairs.", wrap=True)
    return (None if math.isnan(lo) else (lo, hi)), slopes


def _verdict(rep, diffs: dict, slope_iv, saved: Saved, slopes=None) -> None:
    rep.section("The verdict (VERDICT_RULES)")
    pre_missing = X.reading(diffs.get(("1", "rl", "control"))) == X.MISSING
    v = X.verdict(diffs.get(("1", "rl", "success")), diffs.get(("1", "rl", "oracle")),
                  diffs.get(("1", "rl", "control")), diffs.get(("1", "oracle", "success")),
                  diffs.get(("2", "rl", "success")), slope_iv, slopes,
                  n_seeds=len(saved.seeds))
    rep.table(["condition (primary 1)", "holds"],
              [[X.COND_TEXT[k], "missing" if k == "pre" and pre_missing
                else "yes" if held else "no"] for k, held in v.held])
    rep.kv("outcome (first that holds)", v.outcome, wrap=True)
    rep.kv("verdict", v.line, wrap=True)
    if v.reason:
        rep.kv("why", v.reason, wrap=True)
    rep.kv("qualifiers not read", "; ".join(v.unread) + " (an input is missing)"
           if v.unread else "none", wrap=True)
    if saved.mini_sft:
        rep.note(f"Milestone 1: 'SFT-success' in these conditions is {MINI_LABEL}; a "
                 "pipeline check of the rules, not a verdict.", wrap=True)
    rep.note(X.STORY[v.name], wrap=True)
    rep.note("Evaluated in order: " + "; ".join(n for n, _, _ in X.VERDICT_RULES) + ". An "
             "RL-ahead outcome needs the precondition, else: " + X.LOOP + "; with no "
             "RL - control reading it is " + X.CANT + ".", wrap=True)
    rep.blank()
    rep.table(["gate branch (GATE-H)", "fired"], [[b[:52], "yes" if f else "no"]
                                                   for b, f, _ in X.BRANCHES])
    for b, f, what in X.BRANCHES:
        if f:
            rep.note(f"Fired: {b}: {what}.", wrap=True)


def _descriptive(rep, saved: Saved, splits: dict) -> None:
    from . import idtasks as IT
    from . import workflows as wf

    rep.section("Descriptive")
    present = [(a, s) for a in ARMS for s in ((None,) if a == "start" else saved.seeds)
               if saved.r_rows(a, s)]
    # pooled held-out
    pool = []
    for a, s in present:
        rows = saved.r_rows(a, s)
        cells = []
        for _, fams in H_POOLS:
            rs = [r for r in rows if r["family"] in fams]
            cells.append(pct(sum(r["success"] for r in rs), len(rs)))
        pool.append([saved.short[a], "-" if s is None else s, *cells])
    rep.table(["arm", "seed", *[n for n, _ in H_POOLS]], pool)
    rep.note("Held-out pooled (descriptive), H1-H4 as played under the ID-keyed tools "
             "(D26 (a)): " + "; ".join(f"{k}: {v}" for k, v in H_POOL_LABELS.items())
             + ". H1 is " + IT.H1_LABEL + " (H3's chain on a contact named in full): "
             "documents -> share is held out only beside a contact look-up, because a "
             "share needs the person's id.", wrap=True)
    rep.blank()
    fams = sorted({r["family"] for a, s in present for r in saved.r_rows(a, s)})
    for group in ([f for f in fams if f.startswith("F")], [f for f in fams if f[0] == "H"]):
        if group:
            rep.table(["arm", "seed", *group],
                      [[saved.short[a], "-" if s is None else s,
                        *[_succ_of([r for r in saved.r_rows(a, s) if r["family"] == f])
                          for f in group]] for a, s in present])
    rep.note("Success per family from R (%).", wrap=True)
    rep.blank()
    rows = []
    for a, s in present:
        rs = saved.r_rows(a, s)
        wins = [r for r in rs if r["success"]]
        nolook = sum(not r["verdict"]["looked_up"] for r in wins)
        unn = sum(r["verdict"]["unnecessary_calls"] for r in wins)
        dup = sum(r["verdict"]["duplicate_changes"] for r in rs)
        turns = sum(len(r["turns"]) for r in rs)
        toks = sum(r["generated_tokens"] for r in rs)
        rows.append([saved.short[a], "-" if s is None else s, f"{nolook}/{len(wins)}",
                     f"{unn / len(wins):.2f}" if wins else "-", dup,
                     f"{turns / len(rs):.1f}", f"{toks / len(rs):.0f}"])
    rep.table(["arm", "seed", "no look", "unn/win", "dups", "turns", "tokens"], rows)
    rep.note("no look: successes without the look-up (episodes.without_lookup's rule), "
             "of successes; unn/win: calls beyond the fewest per success (a retry after "
             "the injected failure counts as needed); dups: a state change repeated with "
             "the same arguments; turns and generated tokens per episode.", wrap=True)
    rep.blank()
    rows = []
    for a, s in present:
        for name, rs, h2 in act_use_sets(saved.r_rows(a, s)):
            rows.append(act_use_row(saved.short[a], "-" if s is None else s, name, rs, h2))
    rep.table(["arm", "seed", "set", "right", "other", "invented", "none", "eps", "H2"],
              rows)
    rep.note("How the act call got its id (D21), ID-keyed test episodes from R, the "
             "trained kinds and the held-out ones apart: the target's id shown earlier; "
             "another shown record's; an id never shown; no act call or no id. held out "
             "reads H1, H3 and H4 (the person's id); H2's act call needs no id, so its "
             "episodes count apart (H2: those with an act call, of H2's).", wrap=True)
    rep.blank()
    rows = []
    for a, s in present:
        inj = [r for r in saved.r_rows(a, s) if r.get("inject")]
        seen = [r for r in inj if r.get("error") == _err_seen()]
        unseen = [r for r in inj if r.get("error") != _err_seen()]
        ask = [r for r in saved.r_rows(a, s) if r["kind"] == "F5 ask"]
        lab = Counter(r["label"] for r in ask)
        rows.append([saved.short[a], "-" if s is None else s, _succ_of(seen), _succ_of(unseen),
                     lab["guessed right"], lab["asked at the wrong time"],
                     sum(r["label"] == "asked needlessly" for r in saved.r_rows(a, s))])
    rep.table(["arm", "seed", "err seen", "unseen", "guessed", "wrong time", "needless"],
              rows)
    test = splits["test"]
    rep.note(f"Injected success by error wording (%); on F5 ask: guessed right and asked "
             f"at the wrong time; asked needlessly on twins. Guess baseline (1/hits) on "
             f"test's ask tasks: {100 * wf.guess_baseline(test):.1f}%.", wrap=True)
    rep.blank()
    rows = []
    for a, s in present:
        ls = saved.l_rows(a, s)
        f5 = [r for r in ls if r["family"] == "F5"]
        inj = [r for r in ls if r["family"] != "F5" and r.get("inject")]
        rows.append([saved.short[a], "-" if s is None else s, _succ_of(f5), len(f5), _succ_of(inj),
                     len(inj)])
    rep.table(["arm", "seed", "F5 from L", "n", "injected from L", "n"], rows)
    rep.note("After the look-up (L), descriptive: 'learned to search first' against "
             "'learned what to do after a result'.", wrap=True)
    rep.blank()
    _shortcuts(rep, splits, present, saved)


def act_use_sets(rows: list[dict]) -> list[tuple[str, list[dict], tuple[int, int] | None]]:
    """D21's sets: ("trained", the training kinds' rows, None) and ("held out", H1, H3
    and H4's rows, (H2 episodes with an act call, H2 episodes)); a set with no row is
    left out. Pure."""
    tr = [r for r in rows if r.get("set") != "heldout" and r.get("act_use")]
    h = [r for r in rows if r.get("set") == "heldout" and r.get("act_use")]
    h2 = [r for r in h if r["kind"] == "H2"]
    out = []
    if tr:
        out.append(("trained", tr, None))
    if h:
        from . import idtasks as IT

        out.append(("held out", [r for r in h if r["kind"] != "H2"],
                    (sum(r["act_use"] == IT.NO_ID_NEEDED for r in h2), len(h2))))
    return out


def act_use_row(arm: str, seed, name: str, rows: list[dict], h2) -> list:
    """One D21 row (:func:`act_use_sets`). Pure."""
    from . import idtasks as IT

    c = Counter(r["act_use"] for r in rows)
    n = sum(c.values())
    return [arm, seed, name, *[pct(c[u], n) for u in (IT.SHOWN_RIGHT, IT.SHOWN_WRONG,
                                                      IT.INVENTED)],
            pct(c[IT.NO_ID] + c[IT.NO_ACT], n), n, "-" if h2 is None else f"{h2[0]}/{h2[1]}"]


def _err_seen() -> str:
    from . import episodes as E

    return E.ERROR_SEEN


def _succ_of(rows: list[dict]) -> str:
    return pct(sum(r["success"] for r in rows), len(rows))


@functools.lru_cache(maxsize=1)
def _generator_checks():
    """:func:`idtasks.generator_checks` on the generator's splits (about 40 s; once)."""
    from . import idtasks as IT
    from . import workflows as wf

    return IT.generator_checks(wf.generate(wf.DEFAULT_SEED))


def _shortcuts(rep, splits, present, saved) -> None:
    from . import idtasks as IT

    gc = _generator_checks()
    scored = {r["kind"] for a, s in present for r in saved.r_rows(a, s)}
    for group in (IT.KINDS, IT.HELD_KINDS):
        kinds = sorted(k for k in scored if k in group)
        if not kinds:
            continue
        rows = []
        for name, table in (("no look-up", gc.no_lookup["test"]),
                            ("memorised", gc.memorised["test"])):
            rows.append([name, *[pct(*table.get(k, (0, 0))) for k in kinds]])
        rep.table(["shortcut", *[k.replace("F1 ", "") for k in kinds]], rows)
    rep.note("Shortcut rows on the whole test set's kinds (training kinds, then H1-H4 as "
             "played), ID-keyed, scored by the same checker (scripted, no model).",
             wrap=True)


def sftrl_first_half(sample_steps: list[dict], sample_rows: list[dict], half: int,
                     group: int | None) -> dict:
    """SFT->RL's first half from the samples: episodes (pairs x G over steps 1..``half``),
    generated tokens (the samples' episode rows of those steps) and sampling seconds.
    Pure."""
    steps = sample_steps[:half]
    return {"episodes": sum(len(r["pairs"]) for r in steps) * (group or 0),
            "tokens": sum(r.get("generated_tokens", 0) for r in sample_rows
                          if r["step"] <= half),
            "gen_seconds": sum(r["gen_seconds"] for r in steps)}


def seed_success(rows: list[dict], ids: list[str]) -> float | None:
    """One seed's mean success (points) on ``ids``; None if a task is unscored. Pure."""
    b = by_id(rows)
    if not ids or any(i not in b for i in ids):
        return None
    return 100 * sum(float(b[i]["success"]) for i in ids) / len(ids)


POST11_PREFIX = "post11-"  # the twelve experiments and Milestone 1


@dataclass(frozen=True)
class CentMismatch:
    """A ledger row whose stored dollars and hours x price round to different cents."""
    run: str
    stored: float  # cost_usd as stored
    cents_stored: int
    cents_from_hours: int


def cent_mismatches(rows: list[dict]) -> list[CentMismatch]:
    """Pure: the ledger rows whose ``cost_usd`` rounds to another cent than ``hours`` x
    ``price_usd_per_hour`` does (the runner rounds the two to 4 decimals separately)."""
    out = []
    for r in rows:
        stored = float(r["cost_usd"])
        a = round(stored * 100)
        b = round(float(r["hours"]) * float(r["price_usd_per_hour"]) * 100)
        if a != b:
            out.append(CentMismatch(r["run"], stored, a, b))
    return out


def cent_direction(off: list[CentMismatch]) -> str:
    """Pure: how the printed cents sit against hours x price: "under" or "over" when
    every mismatch goes that way, else "off"."""
    if off and all(m.cents_stored < m.cents_from_hours for m in off):
        return "under"
    if off and all(m.cents_stored > m.cents_from_hours for m in off):
        return "over"
    return "off"


def is_post11_cost_row(row: dict) -> bool:
    """A ledger row the post's Lambda total counts: post 11 and an experiment named
    ``post11-*``. The turn-cost follow-up's runs (``followup-turncost-*``) are tagged post
    11 for the runner's cap but are left out of the post's total (decided 2026-12-14).
    Pure."""
    return row.get("post") == "11" and (row.get("experiment") or "").startswith(POST11_PREFIX)


def _cost(rep, saved: Saved, root: Path, ledger: Path | None, diffs: dict) -> None:
    import csv

    rep.section("Cost")
    price = X.PRICE
    rows = []
    lists = [saved.r_rows(a, s) for a in ARMS for s in ((None,) if a == "start"
                                                        else saved.seeds)]
    held = item_ids(lists, lambda r: r.get("set") == "heldout")
    partial = False
    for seed in saved.seeds:
        samp = saved.samples.get(seed)
        ssteps = saved.sample_steps.get(seed, [])
        for arm in ("rl", "control", "sftrl", "success", "unfiltered", "oracle"):
            sc = saved.scores.get((arm, seed, "E"))
            score_s = sum(sc["seconds"].values()) if sc else 0.0
            star = ""
            if arm in GRPO_ARMS:
                run = saved.runs.get((arm, seed))
                if run is None:
                    continue
                st = saved.steps[(arm, seed)]
                eps = sum(r["groups"] for r in st) * run["settings"]["group"]
                gen_tok = sum(r["tokens"]["assistant"] for r in st)
                samp_s, train_s = run.get("gen_seconds", 0.0), run.get("update_seconds", 0.0)
                if arm == "sftrl" and ssteps:
                    # D3: its halves sum to E, so the row counts both: the first half's
                    # samples (episodes, tokens, minutes) and its SFT phase, then the RL half
                    half = run.get("first_step", 0)
                    first = sftrl_first_half(ssteps, saved.sample_rows(seed), half,
                                             samp["settings"]["group"] if samp else None)
                    eps += first["episodes"]
                    gen_tok += first["tokens"]
                    samp_s += first["gen_seconds"]
                    tj = saved.sft.get(("success", seed, "E/2"))
                    train_s += tj["seconds"] if tj else 0.0
                    star = "" if samp is not None and tj is not None else "*"
                elif arm == "sftrl":
                    star = "*"
            else:
                tj = saved.sft.get((arm, seed, "E"))
                if tj is None:
                    continue
                train_s = tj["seconds"]
                if arm == "success" and samp is not None:
                    eps, gen_tok, samp_s = samp["episodes"], samp["generated_tokens"], \
                        samp["gen_seconds"]
                else:
                    eps, gen_tok, samp_s = 0, 0, 0.0
                    star = "*" if arm == "success" and not saved.mini_sft else ""
            mins = [samp_s / 60, train_s / 60, score_s / 60]
            dollars = sum(mins) / 60 * price
            pts = seed_success(saved.r_rows(arm, seed), held)
            per = "-" if pts is None or not dollars else f"{pts / dollars:.1f}"
            partial = partial or bool(star)
            rows.append([saved.short[arm] + star, seed, f"{eps:,}", f"{gen_tok:,}",
                         " / ".join(f"{m:.1f}" for m in mins), f"{dollars:.2f}", per])
    rep.table(["arm", "seed", "episodes", "gen tokens", "GPU-min s/t/sc", "$", "pts/$"], rows)
    rep.note(f"GPU-minutes: sampling / training / scoring, from each run's record; $ at "
             f"${price:.2f}/h; pts/$: the same seed's held-out success (points) per that "
             "seed's dollars. SFT-success's cost includes its sampling. SFT->RL's row "
             "counts both halves (D3: they sum to E): the first half's samples (episodes, "
             "generated tokens, sampling minutes) and its SFT phase, then its RL half. "
             "SFT-unfiltered reuses the samples; oracle-SFT's GPU minutes leave out what "
             "isn't priced: writing the script.", wrap=True)
    if partial:
        rep.note("*: part of the row's record is missing (the samples or the SFT phase), "
                 "so the row counts less than the arm spent.", wrap=True)
    if saved.mini_sft:
        rep.note(f"mini: {MINI_LABEL}; its sampling is (1)'s gate read, not counted "
                 "here.", wrap=True)
    path = ledger or root / "runs" / "ledger.csv"
    total = None
    if path.exists():
        with open(path, newline="") as f:
            mine = [r for r in csv.DictReader(f) if is_post11_cost_row(r)]
        total = sum(round(float(r["cost_usd"]) * 100) for r in mine) / 100 if mine else None
        if mine:
            off = cent_mismatches(mine)
            rep.table(["run", "hours", "$", "status"],
                      [[r["run"], f"{float(r['hours']):.4f}",
                        f"{round(float(r['cost_usd']) * 100) / 100:.2f}",
                        r["status"].split(":", 1)[0]] for r in mine])
            rep.note("Every post 11 row of runs/ledger.csv whose experiment starts with "
                     f"'{POST11_PREFIX}' (the turn-cost follow-up's followup-turncost-* "
                     "runs are left out of the post's total), in launch order: billed "
                     "hours as the ledger stores them, dollars rounded to the cent (as the "
                     "total sums them), and the status's first word. The runner rounds "
                     "hours and dollars to 4 decimals separately, so a row on a half "
                     f"cent can print a cent {cent_direction(off)} hours x the hourly price"
                     + (" (here: " + ", ".join(
                         f"{m.run.split('post11-', 1)[-1]} ${m.stored:.4f} stored"
                         for m in off) + ")" if off else "")
                     + ". The runner's full status for each row that isn't ok:", wrap=True)
            for r in mine:
                if r["status"] != "ok":
                    rep.note(f"{r['run']}: {r['status']}", wrap=True)
    rep.kv("Lambda total for the post", "no post 11 run in the ledger yet" if total is None
           else f"${total:.2f} (the ledger's rows, summed in cents)", wrap=True)
    if path.exists():
        with open(path, newline="") as f:
            left = [r for r in csv.DictReader(f)
                    if r["post"] == "11" and not is_post11_cost_row(r)]
        for r in left:
            rep.kv("left out of the total",
                   f"{r['experiment']}, ${round(float(r['cost_usd']) * 100) / 100:.2f}", wrap=True)
