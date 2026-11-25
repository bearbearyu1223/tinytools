"""Post 10's Milestone 1 (plan 3f): a dress rehearsal on the A100 before any seed run, and
the estimate that sizes the runs after it.

**In order** (``tinytools milestone1``; each part's runs in ``outputs/milestone1/``, the
capture ``outputs/milestone1.txt``, the record ``outputs/milestone1.json``):

1. **The gate** (plan 3a): start A, SFT seed 1, scored on dev (greedy) with its
   train-sample groups (all five kinds, 8 at T = 1): the mixed share per kind, the
   greedy call rate on dev one-tool fits and doesn't-fit, and the provisional figure,
   expected informative one-tool-fits groups = mixed share x weight share x P x the
   working 200 steps. The branch table: under 200, the one-tool weights go to 25 + 15
   and it is recomputed; still under, start B is measured (then C is named: RL from
   the cold Instruct model is not wired, and the milestone stops for Han).
2. **The bf16 KL floor** (T2 review F1): 3 GRPO steps at lr 1e-9; the KL each step
   logs is rounding, not movement. The floor is the largest of the three step means;
   stage 2's rule 4 reads KL above it (``rlstats.stage2_rule``).
3. **The lr pick**: 40 steps at 1e-5 and at 3e-5, seed 1, each scored on dev (the 200
   + 80 tasks of all five kinds): the higher dev reward wins, a difference under 4 dev
   tasks is a tie, and a tie goes to 1e-5 (``rlstats.lr_pick``).
4. **The shuffle control** (20 steps at the chosen lr) and a **mini SFT-same** (the
   chosen run's first 100 prompts in order).
5. **Throughput and memory**: seconds per step (median, **p95**) over every main-setting
   step measured here, generation vs update; the peak memory of one update with every
   reply at the cap (128 x 512 tokens); the start's reply lengths (from step 1's groups)
   and the 256-token rule (no right reply over 200 tokens).
6. **Determinism**: the chosen run's first 10 steps again, compared field by field with
   its log, and the adapter's tensor digest with the run's checkpoint at step 10.
7. **Steps from the p95** (``rlstats.plan_budget``: no experiment past max_hours 6, the
   main run within $34, stage 2 within $15) and **the gate on those steps**, its verdict.
8. **Dev scorings** of the control and the mini SFT-same, then ``grpo-report`` on these
   real outputs (``outputs/grpo-report-milestone1.txt``; catches full-mode-only paths).

``--deadline-epoch``: a part that can't finish before the deadline (from what has been
measured, x 1.5) is not started and says so; training runs stop cleanly at it.
``--estimate``: no model; Milestone 1's own hours and cost, and the main run's and stage
2's at 35, 45 and 58 s/step (and at Milestone 1's p95 once it exists), each under its cap.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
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
SHORT_CAP = 256  # plan 3c: 256 new tokens if no right reply is over RIGHT_UNDER tokens
RIGHT_UNDER = 200
PRIOR_S_PER_STEP = 60.0  # before any step is measured (the slow end, rounded up)
QUICK = {"lr_steps": 2, "control_steps": 1, "determinism_steps": 2, "mini_rows": 6}

# Milestone 1's own estimate (hours; plan 3f; the prices and the GRPO margin are rlstats')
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
    """Expected informative one-tool-fits groups (plan 3a) under that mix. Pure."""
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


# -- the run ------------------------------------------------------------------------------------


class Clock:
    """What has been measured, and whether a part fits before the deadline."""

    def __init__(self, deadline: float | None):
        self.deadline = deadline
        self.step_s: list[float] = []

    def s_per_step(self) -> float:
        return max(self.step_s) if self.step_s else PRIOR_S_PER_STEP

    def fits(self, steps: int, extra_s: float = 300.0) -> bool:
        if self.deadline is None:
            return True
        need = 1.5 * (steps * self.s_per_step() + extra_s)
        return time.time() + need < self.deadline


def run(root: Path, quick: bool, batch_size: int | None, deadline: float | None) -> int:
    from . import progress
    from .report import Report
    from .rlreport import run_report
    from .rlrun import (STOPPED, memory_at_cap, run_grpo, run_sft_same, tree_dir)
    from .rlscore import arm_label, read_jsonl, run_score

    base = tree_dir(root, TREE, quick)
    base.mkdir(parents=True, exist_ok=True)
    s0 = G.QUICK if quick else G.MAIN
    sizes = QUICK if quick else {"lr_steps": LR_STEPS, "control_steps": CONTROL_STEPS,
                                 "determinism_steps": DETERMINISM_STEPS,
                                 "mini_rows": MINI_SFT_ROWS}
    clock = Clock(deadline)
    rec: dict = {"quick": quick, "parts": {}}
    rep = Report("tinytools milestone1" + (" --quick" if quick else ""),
                 out=root / "outputs" / f"{capture_name(quick)}.txt")
    rep.header()
    rep.section("Setup")
    rep.kv("runs", "/".join(base.parts[base.parts.index("outputs"):]))
    rep.kv("settings", f"G {s0.group}, P {s0.prompts}, max new tokens {s0.max_new_tokens}, "
           f"beta {s0.beta:g}, clip {s0.clip:g}", wrap=True)
    rep.kv("deadline", "none" if deadline is None else
           time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(deadline)))
    if quick:
        rep.note("Quick mode: 0.5B stand-ins, tiny sizes; a pipeline check, not results.")

    def cap(label):
        return base / label / "capture.txt"

    def scap(label):
        return base / label / "capture-score-dev.txt"

    def steps_of(label):
        f = base / label / "steps.jsonl"
        return read_jsonl(f) if f.exists() else []

    # 1. the gate ------------------------------------------------------------------------
    start, fits_w, nf_w = "A", s0.fits_weight, s0.not_fit_weight
    progress.section("1. the gate")
    rep.section("1. The gate (start A, SFT seed 1)")
    tried = {}
    for cand in ("A", "B"):
        lab = arm_label(f"quick-{cand}" if quick else cand, "start", 1)
        if not (base / lab / "score-dev" / "score.json").exists():
            run_score(root, quick, cand, 1, "start", "dev", True, batch_size, tree=TREE,
                      skip_done=True, out_capture=scap(lab))
        groups = read_jsonl(base / lab / "score-dev" / "groups.jsonl")
        one = read_jsonl(base / lab / "score-dev" / "onetool.jsonl")
        shares = mixed_shares(groups)
        tried[cand] = (shares, one, groups)
        fig = gate_figure(shares, fits_w, nf_w, s0.prompts, WORKING_STEPS)
        fig25 = gate_figure(shares, 25, 15, s0.prompts, WORKING_STEPS)
        _print_gate(rep, cand, shares, one, fig, fig25)
        if fig >= S.GATE:
            start = cand
            break
        if fig25 >= S.GATE:
            start, fits_w = cand, 25
            break
    else:
        rep.kv("branch", "A and B short: C (the cold Instruct model)", wrap=True)
        if not quick:
            rep.note("RL from C is not wired (it needs a start with no adapter); Milestone 1 "
                     "stops here for Han (plan 3a's branch table).", wrap=True)
            rep.close()
            _write(root, quick, rec | {"branch": "C"})
            return 1
        rep.note("(quick: carrying on with A, so the pipeline after the gate is checked)")
        start = "A"
    shares, one, groups = tried[start]
    rate = sum(TAG_in(r) for r in one if r["kind"] == ot.FITS) / max(
        1, sum(r["kind"] == ot.FITS for r in one))
    branch = ("A already calls on our one-tool fits: run A anyway; Q4 is BFCL transfer "
              "only" if start == "A" and rate >= S.ALREADY_CALLS else
              f"run {start}" + (" with one-tool weights 25 + 15" if fits_w == 25 else ""))
    rep.kv("branch (provisional, 200 steps)", branch, wrap=True)
    rec["gate"] = {"start": start, "fits_weight": fits_w, "not_fit_weight": nf_w,
                   "mixed": {k: list(v) for k, v in shares.items()},
                   "provisional_groups": gate_figure(shares, fits_w, nf_w, s0.prompts,
                                                     WORKING_STEPS),
                   "fits_call_rate": rate}
    ov = {"fits_weight": fits_w}

    # 2. the KL floor --------------------------------------------------------------------
    rep.section("2. The bf16 KL floor (3 steps at lr 1e-9)")
    lab = arm_label(f"quick-{start}" if quick else start, "rl", 1, "", "klfloor")
    if clock.fits(KL_FLOOR_STEPS):
        code = run_grpo(root, quick, start, 1, "rl", dict(ov, lr=KL_FLOOR_LR,
                                                          steps=KL_FLOOR_STEPS),
                        batch_size, tree=TREE, tag="klfloor", deadline=deadline,
                        skip_done=True, out_capture=cap(lab))
        recs = steps_of(lab)
        clock.step_s += [r["gen_seconds"] + r["update_seconds"] for r in recs]
        kls = [r["kl"] for r in recs]
        floor = max(0.0, max(kls)) if kls else float("nan")  # k3 is >= 0; below is rounding
        rep.table(["step", "mean per-token KL", "ratio min", "ratio max"],
                  [[r["step"], f"{r['kl']:.2e}", f"{r['ratio_min']:.4f}",
                    f"{r['ratio_max']:.4f}"] for r in recs])
        rep.kv("the floor (largest step, >= 0)", f"{floor:.2e}")
        rep.kv("stage 2 rule 4 reads", f"KL above the floor under {S.KL_MOVEMENT:g}")
        rep.note("At lr 1e-9 the new LoRA moves the weights by ~1e-9: what KL is logged is "
                 "the dtype's rounding of two forward passes of nearly one model. Step 1 "
                 "is the start itself (B = 0).", wrap=True)
        rec["kl_floor"] = {"per_step": kls, "floor": floor, "exit": code}
    else:
        _not_started(rep, "the KL floor")
        rec["kl_floor"] = {"per_step": [], "floor": float("nan")}

    # 3. the lr pick -------------------------------------------------------------------
    rep.section("3. The lr pick (40 steps each, seed 1, scored on dev)")
    dev_right = {}
    for lr in LR_CHOICES:
        tag = lr_tag(lr)
        lab = arm_label(f"quick-{start}" if quick else start, "rl", 1, "", tag)
        if not clock.fits(sizes["lr_steps"], 900):
            _not_started(rep, f"lr {lr:g}")
            continue
        code = run_grpo(root, quick, start, 1, "rl", dict(ov, lr=lr, steps=sizes["lr_steps"]),
                        batch_size, tree=TREE, tag=tag, deadline=deadline,
                        skip_done=True, out_capture=cap(lab))
        clock.step_s += [r["gen_seconds"] + r["update_seconds"] for r in steps_of(lab)]
        if code == STOPPED:
            _not_started(rep, f"lr {lr:g}'s scoring (stopped at the deadline)")
            continue
        run_score(root, quick, start, 1, "rl", "dev", False, batch_size, tree=TREE, tag=tag,
                  skip_done=True, out_capture=scap(lab))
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
    rep.note("Rule (plan 3f): the higher mean dev reward wins; under 4 dev tasks apart is "
             "a tie, and ties go to 1e-5. 40 steps favours the higher lr.", wrap=True)
    rec["lr"] = {"chosen": lr, "why": why}
    tag = lr_tag(lr)
    ov["lr"] = lr

    # 4. control and mini SFT-same ------------------------------------------------------
    rep.section("4. The shuffle control (20 steps) and a mini SFT-same")
    ctl = arm_label(f"quick-{start}" if quick else start, "control", 1, "", tag)
    if clock.fits(sizes["control_steps"], 600):
        run_grpo(root, quick, start, 1, "control", dict(ov, steps=sizes["control_steps"]),
                 batch_size, tree=TREE, tag=tag, deadline=deadline, skip_done=True, out_capture=cap(ctl))
        recs = steps_of(ctl)
        clock.step_s += [r["gen_seconds"] + r["update_seconds"] for r in recs]
        rep.kv("control steps", len(recs))
        rep.kv("each group's rewards kept", "yes" if all(r["shuffle_kept"] for r in recs)
               else "NO")
        rep.kv("rewards moved by the shuffle", sum(r["shuffle_moved"] for r in recs))
    else:
        _not_started(rep, "the control")
    sft_lab = arm_label(f"quick-{start}" if quick else start, "sftsame", 1, "",
                        f"{sizes['mini_rows']}rows")
    rl_lab = arm_label(f"quick-{start}" if quick else start, "rl", 1, "", tag)
    if (base / rl_lab / "run.json").exists() and clock.fits(0, 900):
        run_sft_same(root, quick, start, 1, {}, G.DECLINE_SENTENCE, None, tree=TREE,
                     rl_tag=tag, rows=sizes["mini_rows"], skip_done=True, out_capture=cap(sft_lab))
        tj = json.loads((base / sft_lab / "train.json").read_text())
        rep.kv("mini SFT-same rows, steps", f"{tj['rows']}, {tj['steps']}")
        rep.kv("its losses, first and last", f"{tj['losses'][0]:.4f}, {tj['losses'][-1]:.4f}")
    else:
        _not_started(rep, "the mini SFT-same")

    # 5. throughput and memory ----------------------------------------------------------
    rep.section("5. Throughput and memory")
    main_recs = [r for lab in [arm_label(f"quick-{start}" if quick else start, "rl", 1, "",
                                         lr_tag(x)) for x in LR_CHOICES] + [ctl]
                 for r in steps_of(lab)]
    secs = [r["gen_seconds"] + r["update_seconds"] for r in main_recs]
    p50, p95 = S.quantile(secs, 0.5), S.quantile(secs, 0.95)
    rep.kv("steps measured (main settings)", len(secs))
    rep.kv("s/step median, p95", f"{p50:.1f}, {p95:.1f}")
    if secs:
        rep.kv("generation vs update (median s)",
               f"{S.quantile([r['gen_seconds'] for r in main_recs], 0.5):.1f}, "
               f"{S.quantile([r['update_seconds'] for r in main_recs], 0.5):.1f}")
    mem = None
    if clock.fits(1):
        mem = memory_at_cap(root, quick, start, 1, replace(s0, **ov), batch_size)
        rep.kv("one update at the cap", f"{mem['rows']} rows x {mem['reply_tokens']} tokens "
               f"(+{mem['prompt_tokens']}-token prompt), {mem['seconds']:.1f} s", wrap=True)
        rep.kv(mem["measure"], "n/a" if mem["bytes"] is None else
               f"{mem['bytes'] / 2**30:.1f} GiB")
    lengths = reply_lengths(groups)
    rep.kv("start's replies at T=1 (tokens)", "median {median:.0f}, p90 {p90:.0f}, p95 "
           "{p95:.0f}, max {max}".format(**lengths), wrap=True)
    rep.kv("cut off at the cap", f"{lengths['capped']} of {lengths['replies']}")
    rep.kv("rewarded replies over 200 tokens", lengths["right_over_200"])
    short = lengths["right_over_200"] == 0
    rep.kv("max new tokens for the runs", f"{SHORT_CAP if short else 512} (plan 3c's rule)")
    rec["throughput"] = {"steps": len(secs), "median": p50, "p95": p95, "memory": mem,
                         "lengths": lengths, "max_new_tokens": SHORT_CAP if short else 512}

    # 6. determinism -------------------------------------------------------------------
    rep.section("6. Determinism: the chosen run's first steps again")
    n = sizes["determinism_steps"]
    rep_tag = f"{tag}-repeat"
    lab2 = arm_label(f"quick-{start}" if quick else start, "rl", 1, "", rep_tag)
    if (base / rl_lab / "run.json").exists() and clock.fits(n):
        run_grpo(root, quick, start, 1, "rl", dict(ov, steps=n), batch_size, tree=TREE,
                 tag=rep_tag, deadline=deadline, skip_done=True, out_capture=cap(lab2))
        a, b = steps_of(rl_lab)[:n], steps_of(lab2)
        diffs = step_differences(a, b)
        roll_a = [r for r in read_jsonl(base / rl_lab / "rollouts.jsonl") if r["step"] <= n]
        roll_b = read_jsonl(base / lab2 / "rollouts.jsonl")
        texts = sum(x["text"] != y["text"] for x, y in zip(roll_a, roll_b, strict=False))
        ckf = base / rl_lab / "checkpoints.jsonl"
        cks = {c["step"]: c["adapter_digest"] for c in (read_jsonl(ckf) if ckf.exists()
                                                         else [])}
        won = json.loads((base / rl_lab / "run.json").read_text())
        if won["settings"]["steps"] == n:  # the run itself is n steps: its final adapter
            cks[n] = won["adapter_sha256"]
        again = json.loads((base / lab2 / "run.json").read_text())["adapter_sha256"]
        same_ad = cks.get(n) == again
        rep.kv("steps compared", f"{min(len(a), len(b))} (timings aside)")
        rep.kv("fields that differ", ", ".join(diffs[:6]) + (" ..." if len(diffs) > 6 else "")
               if diffs else "none", wrap=True)
        rep.kv("replies that differ", f"{texts} of {len(roll_b)}")
        rep.kv(f"adapter after {n} steps", "identical tensors" if same_ad else
               ("no checkpoint at that step" if n not in cks else "DIFFERS"))
        rec["determinism"] = {"fields": diffs, "replies": texts, "adapter_same": same_ad}
    else:
        _not_started(rep, "the determinism repeat")

    # 7. steps from p95, the gate on them ------------------------------------------------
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
        if fig < S.GATE and fits_w != 25:
            fig25 = gate_figure(shares, 25, 15, s0.prompts, b.steps)
            rep.kv("with weights 25 + 15", f"{fig25:.0f}")
            if fig25 >= S.GATE:
                verdict = "passes with weights 25 + 15"
        rep.kv("the gate", f"{start}: {verdict}")
        rep.note("Han re-approves the steps and the estimate (plan T6b) before the seed "
                 "runs; a gate short on these steps takes the branch table's next row.",
                 wrap=True)
        rec["budget"] = {"steps": b.steps, "limits": [list(x) for x in b.limits],
                         "main_cost": b.main_cost, "stage2_cost": b.stage2_cost}
        rec["gate"].update(final_groups=fig, final_steps=b.steps, verdict=verdict)
    else:
        rep.note("No step measured: no steps, no gate on them.")
        rec["gate"].update(final_groups=rec["gate"]["provisional_groups"], final_steps=None,
                           verdict="not read")

    # 8. dev scorings and the report -------------------------------------------------------
    rep.section("8. Dev scorings, then grpo-report on them")
    for arm, lab_, t in (("control", ctl, tag), ("sftsame", sft_lab, f"{sizes['mini_rows']}rows")):
        if (base / lab_ / ("train.json" if arm == "sftsame" else "run.json")).exists() and \
                not (base / lab_ / "score-dev" / "score.json").exists() and clock.fits(0, 600):
            run_score(root, quick, start, 1, arm, "dev", False, batch_size, tree=TREE, tag=t,
                      skip_done=True, out_capture=scap(lab_))
        rep.kv(f"{arm} scored on dev", "yes" if (base / lab_ / "score-dev" / "score.json")
               .exists() else "no")
    _write(root, quick, rec)
    report = root / "outputs" / ("grpo-report-milestone1" + ("-quick" if quick else "") + ".txt")
    run_report(root, quick, start, TREE, "dev", {"rl": tag, "control": tag,
                                                 "sftsame": f"{sizes['mini_rows']}rows"},
               out_capture=report)
    rep.kv("grpo-report", "/".join(report.parts[report.parts.index("outputs"):]), wrap=True)
    rep.close()
    return 0


def TAG_in(r: dict) -> bool:
    from .classify import TAG

    return TAG in r["reply"]


def _print_gate(rep, cand, shares, one, fig, fig25) -> None:
    rep.blank()
    rep.note(f"start {cand}: train-sample groups, 8 at T=1")
    rep.table(["kind", "mixed", "groups", "share"],
              [[k[:22], m, n, "-" if not n else f"{100 * m / n:.1f}%"]
               for k, (m, n) in shares.items()])
    for kind, name in ((ot.FITS, "fits"), (ot.NOT_FIT, "doesn't fit")):
        mine = [r for r in one if r["kind"] == kind]
        rep.kv(f"dev one tool, {name}: calls", f"{sum(TAG_in(r) for r in mine)} of "
               f"{len(mine)} (greedy)")
    rep.kv("expected fits groups, 200 steps", f"{fig:.0f} (gate {S.GATE}); weights 25 + 15: "
           f"{fig25:.0f}", wrap=True)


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
             "$6 + the main run $34 + the reserve $10 (H5). Stage 2's $15 needs that cap at "
             "$65 for post 10 before it can launch.", wrap=True)
    rep.close()
    return 0
