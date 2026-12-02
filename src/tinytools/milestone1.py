"""Post 10's Milestone 1: a dress rehearsal on the A100 before any seed run, and
the estimate that sizes the runs after it.

**In order** (``tinytools milestone1``; each part's runs in ``outputs/milestone1/``, the
capture ``outputs/milestone1.txt``, the record ``outputs/milestone1.json``):

1. **The gate** (fixed before the run): start A, SFT seed 1, scored on dev (greedy) with its
   train-sample groups (all five kinds, 8 at T = 1): the mixed share per kind, the
   greedy call rate on dev one-tool fits and doesn't-fit, and the provisional figure,
   expected informative one-tool-fits groups = mixed share x weight share x P x steps,
   the steps from ``rlstats.plan_budget`` at the s/step of part 2's three steps (run
   here, on A, before the branch; the prior 60 s/step if none ran). The branch table
   (:func:`branch_on_a`, :func:`branch_on_b`): A already calling on our one-tool fits
   (>= 80% greedy) runs A anyway, before B is looked at; under 200, the one-tool weights
   go to 25 + 15 and it is recomputed; still under, start B is measured; both short is
   C (RL from the cold Instruct model is not wired), and the rest of the rehearsal runs
   on A, labelled "gate: C - rehearsal on A, not a pass".
2. **The KL at lr 1e-9** (added after a review): 3 GRPO steps on A. Not a rounding floor
   (the update is below a bf16 ulp); stage 2's rule 4 is set in the pre-registration
   commit.
3. **The lr pick**: 40 steps at 1e-5 and at 3e-5, seed 1, each scored on dev (the 200
   + 80 tasks of all five kinds): the higher dev reward wins, a difference under 4 dev
   tasks is a tie, and a tie goes to 1e-5 (``rlstats.lr_pick``).
4. **The shuffle control** (20 steps at the chosen lr) and a **mini SFT-same** (the
   chosen run's first 100 prompts in order).
5. **Throughput and memory**: seconds per step (median, **p95**) over every main-setting
   step measured here, generation vs update; the peak memory of one update with every
   reply at the cap (128 x 512 tokens) after the longest train prompt (an out-of-memory
   error says "OOM at the cap" and the rehearsal goes on); the start's reply lengths
   (from step 1's groups) and the 256-token rule (no right reply over 200 tokens).
6. **Determinism and resume**: the chosen run's first 10 steps again, stopped after 5
   and resumed from that checkpoint to 10, compared field by field with its log and by
   the adapter's tensor digest with the run's checkpoint at step 10.
7. **Steps from the p95** (``rlstats.plan_budget``: no experiment past max_hours 6, the
   main run within $34, stage 2 within $15) and **the gate on those steps**, its verdict.
8. **Dev scorings** of the control and the mini SFT-same, then ``grpo-report`` on these
   real outputs (``outputs/grpo-report-milestone1.txt``; catches full-mode-only paths).

``--deadline-epoch``: a part is not started (and says so) unless its steps x the p95
s/step measured so far x 1.2, plus its fixed extra (loads, scoring), fit before the
deadline; training runs that start stop cleanly at it. ``milestone1.json`` is rewritten
after every part; SIGTERM (a ``timeout``) stops the rehearsal where it is, keeps what was
written and exits 143.
``--estimate``: no model; Milestone 1's own hours and cost, and the main run's and stage
2's at 35, 45 and 58 s/step (and at Milestone 1's p95 once it exists), each under its cap.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

from . import grpo as G
from . import onetool_tasks as ot
from . import rlstats as S

TREE = "milestone1"
KL_FLOOR_LR = 1e-9
KL_FLOOR_STEPS = 3
LR_CHOICES = (1e-5, 3e-5)
LR_STEPS = 40
CONTROL_STEPS = 20
MINI_SFT_ROWS = 100
DETERMINISM_STEPS = 10
WORKING_STEPS = 200
SHORT_CAP = 256  # pre-registered: 256 new tokens if no right reply is over RIGHT_UNDER tokens
RIGHT_UNDER = 200
PRIOR_S_PER_STEP = 60.0  # before any step is measured (the slow end, rounded up)
FITS_MARGIN = 1.2  # Clock.fits: steps x p95 s/step x this, plus the part's fixed extra
RAISED_FITS_WEIGHT = 25  # the branch table's raised one-tool weights, 25 + 15
C_LABEL = "gate: C \u2014 rehearsal on A, not a pass"
QUICK = {"lr_steps": 2, "control_steps": 1, "determinism_steps": 2, "mini_rows": 6}

# Milestone 1's own estimate (hours; the prices and the GRPO margin are rlstats')
M1_SETUP_H = S.SETUP_H
M1_DEV_SCORING_H = 0.08  # ours dev 200 + one-tool dev 80 + BFCL dev slice, greedy
M1_LOADS_H = 0.15  # ~9 model loads
M1_PROBE_H = 0.05  # the memory probe and the mini SFT-same
M1_STEPS = KL_FLOOR_STEPS + 2 * LR_STEPS + CONTROL_STEPS + DETERMINISM_STEPS


def m1_hours(s_per_step: float) -> float:
    return (M1_SETUP_H + S.GROUPS_H + 4 * M1_DEV_SCORING_H + M1_LOADS_H + M1_PROBE_H
            + S.WRAP_H + S.SAFETY * M1_STEPS * s_per_step / 3600)


def lr_tag(lr: float) -> str:
    return f"lr{lr:.0e}".replace("e-0", "e-")


def capture_name(quick: bool) -> str:
    return "milestone1" + ("-quick" if quick else "")


# -- pure helpers ------------------------------------------------------------------------------


def mixed_shares(groups: list[dict]) -> dict[str, tuple[int, int]]:
    from .rlscore import group_summary

    return group_summary(groups)


def gate_figure(shares: dict[str, tuple[int, int]], fits_weight: int, not_fit_weight: int,
                prompts: int, steps: int) -> float:
    """Expected informative one-tool-fits groups under that mix. Pure."""
    m, n = shares[ot.FITS]
    mix = ot.step_mix(fits_weight, not_fit_weight)
    return S.expected_groups(m / n if n else 0.0, mix[ot.FITS], sum(mix.values()), prompts,
                             steps)


def reply_lengths(groups: list[dict]) -> dict:
    """The start's T = 1 reply lengths (tokens) and the 256-token rule's input. Pure."""
    toks = [n for g in groups for n in g["tokens"]]
    capped = sum(c for g in groups for c in g["capped"])
    long_right = sum(1 for g in groups for n, r in zip(g["tokens"], g["rewards"], strict=True)
                     if r > 0 and n > RIGHT_UNDER)
    return {"replies": len(toks), "median": S.quantile(toks, 0.5),
            "p90": S.quantile(toks, 0.9), "p95": S.quantile(toks, 0.95),
            "max": max(toks) if toks else 0, "capped": capped,
            "right_over_200": long_right}


TIMING_KEYS = ("gen_seconds", "update_seconds", "relaxed")


def step_differences(a: list[dict], b: list[dict]) -> list[str]:
    """Fields that differ between two step logs over their common steps (timings
    aside); ``step N: field`` per difference. Pure."""
    out = []
    for x, y in zip(a, b, strict=False):
        for k in sorted(set(x) | set(y)):
            if k not in TIMING_KEYS and x.get(k) != y.get(k):
                out.append(f"step {x.get('step')}: {k}")
    return out


@dataclass(frozen=True)
class Branch:
    """The branch table's row: which start the rehearsal runs on, with which
    one-tool fits weight, and what the capture says."""

    row: str  # "A passes", "A with 25 + 15", "A already calls", "B passes", "B with 25 + 15", "C"
    start: str
    fits_weight: int
    text: str


def branch_on_a(fig: float, fig25: float, call_rate: float,
                fits_weight: int) -> Branch | None:
    """A's row, or None (A short at both mixes and not already calling: measure B).
    ``fig``, ``fig25``: the provisional figure at the default and the raised weights;
    ``call_rate``: A's greedy call rate on dev one-tool fits. ALREADY_CALLS is read first
    (the branch table's last row: run A anyway, never B), with the raised weights if the default
    is short. Pure."""
    if call_rate >= S.ALREADY_CALLS:
        w = fits_weight if fig >= S.GATE else RAISED_FITS_WEIGHT
        text = (f"A already calls on our one-tool fits ({100 * call_rate:.0f}% greedy, "
                f">= {100 * S.ALREADY_CALLS:.0f}%): run A anyway; the habit is BFCL transfer only")
        if w != fits_weight:
            text += ", one-tool weights 25 + 15"
        if max(fig, fig25) < S.GATE:
            text += " (short of the gate even so)"
        return Branch("A already calls", "A", w, text)
    if fig >= S.GATE:
        return Branch("A passes", "A", fits_weight, "run A")
    if fig25 >= S.GATE:
        return Branch("A with 25 + 15", "A", RAISED_FITS_WEIGHT,
                      "run A with one-tool weights 25 + 15")
    return None


def branch_on_b(fig: float, fig25: float, fits_weight: int) -> Branch:
    """B's row once A is short (:func:`branch_on_a` None); both short is C, and the
    rehearsal goes on on A at the default weights, labelled :data:`C_LABEL`. Pure."""
    if fig >= S.GATE:
        return Branch("B passes", "B", fits_weight, "A short: run B (the Instruct model "
                      "after SFT)")
    if fig25 >= S.GATE:
        return Branch("B with 25 + 15", "B", RAISED_FITS_WEIGHT, "A short: run B with "
                      "one-tool weights 25 + 15")
    return Branch("C", "A", fits_weight, "A and B short: C (the cold Instruct model; RL "
                  "from it is not wired)")


# -- the run ------------------------------------------------------------------------------------


class Clock:
    """What has been measured, and whether a part fits before the deadline."""

    def __init__(self, deadline: float | None):
        self.deadline = deadline
        self.step_s: list[float] = []

    def s_per_step(self) -> float:
        """The p95 of the steps measured so far (the prior before any)."""
        return S.quantile(self.step_s, 0.95) if self.step_s else PRIOR_S_PER_STEP

    def need(self, steps: int, extra_s: float = 300.0) -> float:
        """Seconds a part is allowed: steps x p95 x :data:`FITS_MARGIN` + its fixed extra
        (no factor on the whole; a run that starts stops at the deadline)."""
        return steps * self.s_per_step() * FITS_MARGIN + extra_s

    def fits(self, steps: int, extra_s: float = 300.0) -> bool:
        if self.deadline is None:
            return True
        return time.time() + self.need(steps, extra_s) < self.deadline


def run(root: Path, quick: bool, batch_size: int | None, deadline: float | None) -> int:
    """Milestone 1 (module doc). 0; 143 after SIGTERM (what was measured is kept: the
    capture up to that point, and ``milestone1.json`` written after every part)."""
    import signal

    from .milestone0 import Stopped, _Sigterm
    from .report import Report

    term = _Sigterm()
    try:
        old_term = signal.signal(signal.SIGTERM, term)
    except ValueError:  # not the main thread
        old_term = None
    rec: dict = {"quick": quick, "parts": {}, "stopped": None}
    rep = Report("tinytools milestone1" + (" --quick" if quick else ""),
                 out=root / "outputs" / f"{capture_name(quick)}.txt")
    code = 1
    try:
        code = _rehearsal(root, quick, batch_size, deadline, rep, rec, term)
        if term.requested:  # came after the last model call: everything ran
            rec["stopped"] = "SIGTERM after the last part"
            code = 128 + signal.SIGTERM
    except Stopped:
        part = rec.get("current", "?")
        rec["parts"][part] = "stopped by SIGTERM"
        rec["stopped"] = f"SIGTERM during {part}"
        rep.section("Stopped by SIGTERM")
        rep.kv("during", part, wrap=True)
        rep.note("Everything above was measured before it; milestone1.json holds the "
                 "same. The parts after it did not run.", wrap=True)
        code = 128 + signal.SIGTERM
    finally:
        try:  # what's left takes a second; the remote timeout's KILL comes 60 s after TERM
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        except ValueError:
            pass
        rec.pop("current", None)
        _write(root, quick, rec)
        rep.close()
        if old_term is not None:
            try:
                signal.signal(signal.SIGTERM, old_term)
            except ValueError:
                pass
    return code


def _rehearsal(root: Path, quick: bool, batch_size: int | None, deadline: float | None,
               rep, rec: dict, term) -> int:
    from .rlreport import run_report
    from .rlrun import (STOPPED, checkpoint_dir, memory_at_cap, run_grpo, run_sft_same,
                        tree_dir)
    from .rlscore import arm_label, read_jsonl, run_score

    base = tree_dir(root, TREE, quick)
    base.mkdir(parents=True, exist_ok=True)
    s0 = G.QUICK if quick else G.MAIN
    sizes = QUICK if quick else {"lr_steps": LR_STEPS, "control_steps": CONTROL_STEPS,
                                 "determinism_steps": DETERMINISM_STEPS,
                                 "mini_rows": MINI_SFT_ROWS}
    clock = Clock(deadline)

    def part(name: str) -> None:
        """Between parts: the record so far on disk, then stop here if SIGTERM came."""
        _write(root, quick, rec)
        if term.requested:
            from .milestone0 import Stopped
            raise Stopped()
        rec["current"] = name

    def done(status: str = "done") -> None:
        rec["parts"][rec["current"]] = status
        _write(root, quick, rec)

    def armed(fn, *a, **k):
        """A model call: SIGTERM inside it stops the rehearsal (milestone0's handler)."""
        with term.raising():
            return fn(*a, **k)

    rep.header()
    rep.section("Setup")
    rep.kv("runs", "/".join(base.parts[base.parts.index("outputs"):]))
    rep.kv("settings", f"G {s0.group}, P {s0.prompts}, max new tokens {s0.max_new_tokens}, "
           f"beta {s0.beta:g}, clip {s0.clip:g}", wrap=True)
    rep.kv("deadline", "none" if deadline is None else
           time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(deadline)))
    rep.kv("a part starts if it fits", f"steps x p95 s/step x {FITS_MARGIN:g} + its extra",
           wrap=True)
    if quick:
        rep.note("Quick mode: 0.5B stand-ins, tiny sizes; a pipeline check, not results.")

    def name_of(cand: str) -> str:
        return f"quick-{cand}" if quick else cand

    def cap(label):
        return base / label / "capture.txt"

    def scap(label):
        return base / label / "capture-score-dev.txt"

    def steps_of(label):
        f = base / label / "steps.jsonl"
        return read_jsonl(f) if f.exists() else []

    def secs_of(recs):
        return [r["gen_seconds"] + r["update_seconds"] for r in recs]

    def gate_inputs(cand: str):
        lab = arm_label(name_of(cand), "start", 1)
        if not (base / lab / "score-dev" / "score.json").exists():
            armed(run_score, root, quick, cand, 1, "start", "dev", True, batch_size, tree=TREE,
                  skip_done=True, out_capture=scap(lab))
        groups = read_jsonl(base / lab / "score-dev" / "groups.jsonl")
        one = read_jsonl(base / lab / "score-dev" / "onetool.jsonl")
        return mixed_shares(groups), one, groups

    # 1. the gate (its steps timed by part 2's three steps, run here on A) ----------------
    part("1. the gate")
    rep.section("1. The gate (start A, SFT seed 1)")
    tried = {"A": gate_inputs("A")}
    kl_lab = arm_label(name_of("A"), "rl", 1, "", "klfloor")
    kl_code = None
    if clock.fits(KL_FLOOR_STEPS):
        kl_code = armed(run_grpo, root, quick, "A", 1, "rl",
                        {"lr": KL_FLOOR_LR, "steps": KL_FLOOR_STEPS}, batch_size, tree=TREE,
                        tag="klfloor", deadline=deadline, skip_done=True,
                        out_capture=cap(kl_lab))
        clock.step_s += secs_of(steps_of(kl_lab))
    sps = clock.s_per_step()
    prov = S.plan_budget(sps).steps
    rep.kv("provisional steps", f"{prov}: plan_budget at {sps:.1f} s/step (" + (
        f"p95 of part 2's {len(clock.step_s)} steps)" if clock.step_s else
        "the prior; no step measured)"), wrap=True)
    br = None
    figs = {}
    for cand in ("A", "B"):
        if cand == "B":
            tried["B"] = gate_inputs("B")
        shares, one, _ = tried[cand]
        figs[cand] = (gate_figure(shares, s0.fits_weight, s0.not_fit_weight, s0.prompts, prov),
                      gate_figure(shares, RAISED_FITS_WEIGHT, s0.not_fit_weight, s0.prompts,
                                  prov))
        _print_gate(rep, cand, shares, one, *figs[cand], prov)
        if cand == "A":
            br = branch_on_a(*figs["A"], fits_call_rate(one), s0.fits_weight)
            if br is not None:
                break
        else:
            br = branch_on_b(*figs["B"], s0.fits_weight)
    start, fits_w, nf_w = br.start, br.fits_weight, s0.not_fit_weight
    shares, one, groups = tried[start]
    rep.kv(f"branch (provisional, {prov} steps)", br.text, wrap=True)
    if br.row == "C":
        rep.kv("the rehearsal", C_LABEL, wrap=True)
        rep.note("Every part below runs on start A, to check the pipeline and time it; "
                 "nothing below is a gate pass. The author decides C (the branch table).",
                 wrap=True)
    rec["gate"] = {"branch": br.row, "start": start, "fits_weight": fits_w,
                   "not_fit_weight": nf_w, "label": C_LABEL if br.row == "C" else None,
                   "mixed": {k: list(v) for k, v in shares.items()},
                   "provisional_steps": prov, "provisional_s_per_step": sps,
                   "provisional_groups": gate_figure(shares, fits_w, nf_w, s0.prompts, prov),
                   "fits_call_rate": fits_call_rate(one),
                   "figures": {k: list(v) for k, v in figs.items()}}
    ov = {"fits_weight": fits_w}
    done()

    # 2. the KL at lr 1e-9 (run in part 1) --------------------------------------------------
    part("2. the KL at lr 1e-9")
    rep.section("2. The KL at lr 1e-9 (3 steps, start A)")
    recs = steps_of(kl_lab)
    if recs:
        kls = [r["kl"] for r in recs]
        top = max(0.0, max(kls))  # k3 is >= 0; below is rounding
        rep.table(["step", "mean per-token KL", "ratio min", "ratio max"],
                  [[r["step"], f"{r['kl']:.2e}", f"{r['ratio_min']:.4f}",
                    f"{r['ratio_max']:.4f}"] for r in recs])
        rep.kv("largest step, >= 0", f"{top:.2e}")
        rep.kv("what it is", "not a rounding floor (update below a bf16 ulp); stage-2 rule "
               "4 is set at pre-registration", wrap=True)
        rep.note("Run in part 1, on A, before the branch: its steps time the provisional "
                 "gate." + ("" if start == "A" else " Not rerun on B."), wrap=True)
        rec["kl_floor"] = {"per_step": kls, "floor": top, "exit": kl_code,  # not read by r7a
                           "note": "not a rounding floor (update below a bf16 ulp); "
                                   "stage-2 rule 4 is set at pre-registration"}
        done()
    else:
        _not_started(rep, "the KL steps")
        rec["kl_floor"] = {"per_step": [], "floor": float("nan")}
        done("not started")

    # 3. the lr pick -------------------------------------------------------------------
    part("3. the lr pick")
    rep.section("3. The lr pick (40 steps each, seed 1, scored on dev)")
    if br.row == "C":
        rep.kv("on start A", C_LABEL, wrap=True)
    dev_right = {}
    for lr in LR_CHOICES:
        tag = lr_tag(lr)
        lab = arm_label(name_of(start), "rl", 1, "", tag)
        if not clock.fits(sizes["lr_steps"], 900):
            _not_started(rep, f"lr {lr:g}")
            continue
        code = armed(run_grpo, root, quick, start, 1, "rl",
                     dict(ov, lr=lr, steps=sizes["lr_steps"]), batch_size, tree=TREE, tag=tag,
                     deadline=deadline, skip_done=True, out_capture=cap(lab))
        clock.step_s += secs_of(steps_of(lab))
        if code == STOPPED:
            _not_started(rep, f"lr {lr:g}'s scoring (stopped at the deadline)")
            continue
        armed(run_score, root, quick, start, 1, "rl", "dev", False, batch_size, tree=TREE,
              tag=tag, skip_done=True, out_capture=scap(lab))
        d = base / lab / "score-dev"
        rows = read_jsonl(d / "ours.jsonl") + read_jsonl(d / "onetool.jsonl")
        dev_right[lr] = int(sum(r["reward"] for r in rows))
        rec.setdefault("lr_runs", {})[tag] = {"dev_rewarded": dev_right[lr], "dev": len(rows)}
    if len(dev_right) == 2:
        lr, why = S.lr_pick(dev_right)
    else:
        lr, why = 1e-5, "only one lr finished: 1e-5 (the default)"
    rep.table(["lr", "dev tasks rewarded", "of"],
              [[f"{k:g}", v, rec.get("lr_runs", {})[lr_tag(k)]["dev"]]
               for k, v in dev_right.items()])
    rep.kv("chosen", why, wrap=True)
    rep.note("Rule: the higher mean dev reward wins; under 4 dev tasks apart is "
             "a tie, and ties go to 1e-5. 40 steps favours the higher lr.", wrap=True)
    rec["lr"] = {"chosen": lr, "why": why}
    tag = lr_tag(lr)
    ov["lr"] = lr
    done("done" if len(dev_right) == 2 else f"{len(dev_right)} of 2 lr runs")

    # 4. control and mini SFT-same ------------------------------------------------------
    part("4. control and mini SFT-same")
    rep.section("4. The shuffle control (20 steps) and a mini SFT-same")
    ctl = arm_label(name_of(start), "control", 1, "", tag)
    status = []
    if clock.fits(sizes["control_steps"], 600):
        armed(run_grpo, root, quick, start, 1, "control", dict(ov, steps=sizes["control_steps"]),
              batch_size, tree=TREE, tag=tag, deadline=deadline, skip_done=True,
              out_capture=cap(ctl))
        recs = steps_of(ctl)
        clock.step_s += secs_of(recs)
        rep.kv("control steps", len(recs))
        rep.kv("each group's rewards kept", "yes" if all(r["shuffle_kept"] for r in recs)
               else "NO")
        rep.kv("rewards moved by the shuffle", sum(r["shuffle_moved"] for r in recs))
    else:
        _not_started(rep, "the control")
        status.append("control not started")
    sft_lab = arm_label(name_of(start), "sftsame", 1, "", f"{sizes['mini_rows']}rows")
    rl_lab = arm_label(name_of(start), "rl", 1, "", tag)
    if (base / rl_lab / "run.json").exists() and clock.fits(0, 900):
        armed(run_sft_same, root, quick, start, 1, {}, G.DECLINE_SENTENCE, None, tree=TREE,
              rl_tag=tag, rows=sizes["mini_rows"], skip_done=True, out_capture=cap(sft_lab))
        tj = json.loads((base / sft_lab / "train.json").read_text())
        rep.kv("mini SFT-same rows, steps", f"{tj['rows']}, {tj['steps']}")
        rep.kv("its losses, first and last", f"{tj['losses'][0]:.4f}, {tj['losses'][-1]:.4f}")
    else:
        _not_started(rep, "the mini SFT-same")
        status.append("mini SFT-same not started")
    done("; ".join(status) or "done")

    # 5. throughput and memory ----------------------------------------------------------
    part("5. throughput and memory")
    rep.section("5. Throughput and memory")
    main_recs = [r for lab in [arm_label(name_of(start), "rl", 1, "", lr_tag(x))
                               for x in LR_CHOICES] + [ctl]
                 for r in steps_of(lab)]
    secs = secs_of(main_recs)
    p50, p95 = S.quantile(secs, 0.5), S.quantile(secs, 0.95)
    rep.kv("steps measured (main settings)", len(secs))
    rep.kv("s/step median, p95", f"{p50:.1f}, {p95:.1f}")
    if secs:
        rep.kv("generation vs update (median s)",
               f"{S.quantile([r['gen_seconds'] for r in main_recs], 0.5):.1f}, "
               f"{S.quantile([r['update_seconds'] for r in main_recs], 0.5):.1f}")
    mem = None
    if clock.fits(1):
        mem = armed(memory_at_cap, root, quick, start, 1, replace(s0, **ov), batch_size)
        shape = (f"{mem['rows']} rows x {mem['reply_tokens']} tokens (+{mem['prompt_tokens']}"
                 "-token prompt, the longest train prompt)")
        if mem.get("oom"):
            rep.kv("one update at the cap", "OOM at the cap: " + shape, wrap=True)
            rep.note("  " + mem["oom"][:140], wrap=True)
        else:
            rep.kv("one update at the cap", f"{shape}, {mem['seconds']:.1f} s", wrap=True)
            rep.kv(mem["measure"], "n/a" if mem["bytes"] is None else
                   f"{mem['bytes'] / 2**30:.1f} GiB")
    else:
        _not_started(rep, "the memory probe")
    lengths = reply_lengths(groups)
    rep.kv("start's replies at T=1 (tokens)", "median {median:.0f}, p90 {p90:.0f}, p95 "
           "{p95:.0f}, max {max}".format(**lengths), wrap=True)
    rep.kv("cut off at the cap", f"{lengths['capped']} of {lengths['replies']}")
    rep.kv("rewarded replies over 200 tokens", lengths["right_over_200"])
    short = lengths["right_over_200"] == 0
    rep.kv("max new tokens for the runs", f"{SHORT_CAP if short else 512} (the token-cap rule)")
    rec["throughput"] = {"steps": len(secs), "median": p50, "p95": p95, "memory": mem,
                         "lengths": lengths, "max_new_tokens": SHORT_CAP if short else 512}
    done("OOM at the cap" if mem and mem.get("oom") else
         "done" if mem else "memory probe not started")

    # 6. determinism and resume ------------------------------------------------------------
    part("6. determinism and resume")
    rep.section("6. Determinism and resume: the chosen run's first steps again")
    n = sizes["determinism_steps"]
    half = max(1, n // 2)
    rep_tag = f"{tag}-repeat"
    lab2 = arm_label(name_of(start), "rl", 1, "", rep_tag)
    out2 = base / lab2
    if (base / rl_lab / "run.json").exists() and clock.fits(n, 600):
        if not (out2 / "run.json").exists() and checkpoint_dir(out2) is None:
            armed(run_grpo, root, quick, start, 1, "rl", dict(ov, steps=n), batch_size,
                  tree=TREE, tag=rep_tag, deadline=deadline, stop_after=half,
                  out_capture=out2 / "capture-stop.txt")
        code = armed(run_grpo, root, quick, start, 1, "rl", dict(ov, steps=n), batch_size,
                     tree=TREE, tag=rep_tag, deadline=deadline, skip_done=True,
                     out_capture=cap(lab2))  # resumes from the stop's checkpoint
        if code == STOPPED or not (out2 / "run.json").exists():
            _not_started(rep, "the repeat's second half (stopped at the deadline)")
            rec["determinism"] = {"finished": False}
            done("stopped at the deadline")
        else:
            again = json.loads((out2 / "run.json").read_text())
            resumed = again.get("resumed_after")
            a, b = steps_of(rl_lab)[:n], steps_of(lab2)
            diffs = step_differences(a, b)
            roll_a = [r for r in read_jsonl(base / rl_lab / "rollouts.jsonl")
                      if r["step"] <= n]
            roll_b = read_jsonl(out2 / "rollouts.jsonl")
            texts = sum(x["text"] != y["text"] for x, y in zip(roll_a, roll_b, strict=False))
            ckf = base / rl_lab / "checkpoints.jsonl"
            cks = {c["step"]: c["adapter_digest"] for c in (read_jsonl(ckf) if ckf.exists()
                                                             else [])}
            won = json.loads((base / rl_lab / "run.json").read_text())
            if won["settings"]["steps"] == n:  # the run itself is n steps: its final adapter
                cks[n] = won["adapter_sha256"]
            same_ad = cks.get(n) == again["adapter_sha256"]
            both = resumed == half
            rep.kv("the repeat", f"stopped after step {half}, resumed from its checkpoint "
                   f"to step {n}" if both else "ran without the planned stop (resumed "
                   f"after: {resumed})", wrap=True)
            rep.kv("what it tests", "determinism and resume at once: the uninterrupted "
                   "run's steps, replies and adapter, across a stop and a resume (adapter, "
                   "optimizer, RNG and traces restored); a difference would not say which "
                   "failed" if both else "determinism only (no resume in it)", wrap=True)
            rep.kv("steps compared", f"{min(len(a), len(b))} (timings aside)")
            rep.kv("fields that differ", ", ".join(diffs[:6]) +
                   (" ..." if len(diffs) > 6 else "") if diffs else "none", wrap=True)
            rep.kv("replies that differ", f"{texts} of {len(roll_b)}")
            rep.kv(f"adapter after {n} steps", "identical tensors" if same_ad else
                   ("no checkpoint at that step" if n not in cks else "DIFFERS"))
            rec["determinism"] = {"fields": diffs, "replies": texts, "adapter_same": same_ad,
                                  "stopped_after": half, "resumed_after": resumed,
                                  "tests": "determinism and resume" if both
                                  else "determinism"}
            done()
    else:
        _not_started(rep, "the determinism repeat")
        done("not started")

    # 7. steps from p95, the gate on them ------------------------------------------------
    part("7. steps from the p95 and the gate")
    rep.section("7. Steps from the p95, and the gate on those steps")
    if secs:
        b = S.plan_budget(p95)
        for text, k in b.limits:
            rep.kv(text[:34], f"{k} steps", wrap=True)
        rep.kv("steps for the seed runs", b.steps)
        fig = gate_figure(shares, fits_w, nf_w, s0.prompts, b.steps)
        rep.kv("expected informative fits groups", f"{fig:.0f} on {b.steps} steps (gate "
               f"{S.GATE})")
        verdict = "passes" if fig >= S.GATE else "SHORT"
        if fig < S.GATE and fits_w != RAISED_FITS_WEIGHT:
            fig25 = gate_figure(shares, RAISED_FITS_WEIGHT, nf_w, s0.prompts, b.steps)
            rep.kv("with weights 25 + 15", f"{fig25:.0f}")
            if fig25 >= S.GATE:
                verdict = "passes with weights 25 + 15"
        rep.kv("the gate", f"{start}: {verdict}")
        if br.row == "C":
            rep.kv("the branch", C_LABEL, wrap=True)
        rep.note("The author re-approves the steps and the estimate before the seed "
                 "runs; a gate short on these steps takes the branch table's next row.",
                 wrap=True)
        rec["budget"] = {"steps": b.steps, "limits": [list(x) for x in b.limits],
                         "main_cost": b.main_cost, "stage2_cost": b.stage2_cost}
        rec["gate"].update(final_groups=fig, final_steps=b.steps, verdict=verdict)
        done()
    else:
        rep.note("No step measured: no steps, no gate on them.")
        rec["gate"].update(final_groups=rec["gate"]["provisional_groups"], final_steps=None,
                           verdict="not read")
        done("no step measured")

    # 8. dev scorings and the report -------------------------------------------------------
    part("8. dev scorings and grpo-report")
    rep.section("8. Dev scorings, then grpo-report on them")
    for arm, lab_, t in (("control", ctl, tag), ("sftsame", sft_lab, f"{sizes['mini_rows']}rows")):
        if (base / lab_ / ("train.json" if arm == "sftsame" else "run.json")).exists() and \
                not (base / lab_ / "score-dev" / "score.json").exists() and clock.fits(0, 600):
            armed(run_score, root, quick, start, 1, arm, "dev", False, batch_size, tree=TREE,
                  tag=t, skip_done=True, out_capture=scap(lab_))
        rep.kv(f"{arm} scored on dev", "yes" if (base / lab_ / "score-dev" / "score.json")
               .exists() else "no")
    _write(root, quick, rec)
    report = root / "outputs" / ("grpo-report-milestone1" + ("-quick" if quick else "") + ".txt")
    armed(run_report, root, quick, start, TREE, "dev", {"rl": tag, "control": tag,
                                                       "sftsame": f"{sizes['mini_rows']}rows"},
          out_capture=report)
    rep.kv("grpo-report", "/".join(report.parts[report.parts.index("outputs"):]), wrap=True)
    done()
    return 0


def fits_call_rate(one: list[dict]) -> float:
    """The greedy call rate on dev one-tool fits (0 with none). Pure."""
    fits = [r for r in one if r["kind"] == ot.FITS]
    return sum(TAG_in(r) for r in fits) / len(fits) if fits else 0.0


def TAG_in(r: dict) -> bool:
    from .classify import TAG

    return TAG in r["reply"]


def _print_gate(rep, cand, shares, one, fig, fig25, steps) -> None:
    rep.blank()
    rep.note(f"start {cand}: train-sample groups, 8 at T=1")
    rep.table(["kind", "mixed", "groups", "share"],
              [[k[:22], m, n, "-" if not n else f"{100 * m / n:.1f}%"]
               for k, (m, n) in shares.items()])
    for kind, name in ((ot.FITS, "fits"), (ot.NOT_FIT, "doesn't fit")):
        mine = [r for r in one if r["kind"] == kind]
        rep.kv(f"dev one tool, {name}: calls", f"{sum(TAG_in(r) for r in mine)} of "
               f"{len(mine)} (greedy)")
    if cand == "A":
        rep.kv(f"already calls (>= {100 * S.ALREADY_CALLS:.0f}% on fits)",
               "yes" if fits_call_rate(one) >= S.ALREADY_CALLS else "no")
    rep.kv(f"expected fits groups, {steps} steps", f"{fig:.0f} (gate {S.GATE}); weights 25 + "
           f"15: {fig25:.0f}", wrap=True)


def _not_started(rep, what: str) -> None:
    rep.kv("not started", f"{what}: it can't finish before the deadline", wrap=True)


def _write(root: Path, quick: bool, rec: dict) -> None:
    from . import train as T

    T.write_json(root / "outputs" / f"{capture_name(quick)}.json", rec)


# -- the estimate -------------------------------------------------------------------------------


def estimate(root: Path, price: float = S.PRICE) -> int:
    """``milestone1 --estimate`` (module doc); no model."""
    from .report import Report

    rep = Report("tinytools milestone1 --estimate",
                 out=root / "outputs" / "milestone1-estimate.txt")
    rep.header()
    rep.section("Milestone 1")
    rep.kv("price (A100 40 GB, the ledger's)", f"${price:.2f}/h")
    rep.kv("GRPO steps in it", f"{M1_STEPS} (3 KL floor + 2 x 40 lr + 20 control + 10 "
           "determinism)", wrap=True)
    rows = []
    for sps in (35.0, 45.0, 58.0):
        h = m1_hours(sps)
        rows.append([f"{sps:.0f}", f"{h:.2f}", f"${h * price:.2f}"])
    rep.table(["s/step", "hours", "cost"], rows)
    mh = 3.0
    rep.kv("max_hours, worst case", f"{mh:g} h, ${mh * price:.2f} (cap ${S.MILESTONE1_CAP:g})")
    rep.note("Hours: setup 0.4, the start's groups 0.35, four dev scorings 0.08 each, ~9 "
             "loads 0.15, the memory probe and mini SFT-same 0.05, wrap-up 0.1, plus the "
             "GRPO steps x s/step x 1.1. At the slow end it passes 3 h: the parts that "
             "can't finish before the deadline are not started and say so.", wrap=True)
    m1 = root / "outputs" / "milestone1.json"
    measured = None
    if m1.exists():
        measured = json.loads(m1.read_text()).get("throughput", {}).get("p95")
    for sps in ((measured,) if measured else ()) + (35.0, 45.0, 58.0):
        b = S.plan_budget(sps, price)
        rep.section(f"Main run and stage 2 at {sps:.1f} s/step"
                    + (" (Milestone 1's p95)" if sps == measured else ""))
        for text, k in b.limits:
            rep.kv(text[:34], f"{k} steps", wrap=True)
        rep.kv("steps", b.steps)
        rows = []
        for e in S.main_experiments() + S.stage2_experiments():
            h = S.run_hours(e, b.steps, sps)
            mh = S.max_hours_for(e, b.steps, sps)
            rows.append([e.name, f"{h:.2f}", f"${h * price:.2f}", f"{mh:g}",
                         f"${mh * price:.2f}"])
        rep.table(["experiment", "hours", "cost", "max_h", "worst"], rows)
        rep.kv("main run", f"{b.main_hours:.2f} h, ${b.main_cost:.2f} (cap "
               f"${S.MAIN_CAP:g})")
        rep.kv("stage 2", f"{b.stage2_hours:.2f} h, ${b.stage2_cost:.2f} (cap "
               f"${S.STAGE2_CAP:g})")
    rep.section("Assumptions")
    rep.note("Per seed experiment: setup 0.4 h; the start scored on the test sets 0.25 h "
             "and its train-sample groups 0.35 h; RL and control, steps x s/step x 1.1 "
             "each; SFT-same 0.15 h; three arm scorings 0.25 h each; wrap-up 0.1 h. Stage "
             "2 per seed: setup, one run, one scoring, wrap-up. Steps: the most (a "
             "multiple of 10, at most 200) with every experiment inside max_hours 6 less "
             "the runner's 10 minutes, the main run inside $34 and stage 2 inside $15. "
             "worst = max_hours x price, what the runner charges the caps before a run "
             "ends. The runner's post cap is $50 (lambda_run.POST_CAP_USD): Milestone 1 "
             "$6 + the main run $34 + the reserve $10. Stage 2's $15 needs that cap at "
             "$65 for post 10 before it can launch.", wrap=True)
    rep.close()
    return 0
