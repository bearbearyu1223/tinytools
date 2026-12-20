"""Post 11's GRPO over multi-turn episodes (plan §3b, §3c2, §3d).

Command (``cli.py``): ``tinytools ep-grpo --arm rl|control|sftrl|turnpen|turncap --seed N
[--quick] [--sft-adapter PATH] [--question-penalty LAMBDA] [--train-max-turns N]
[--l-only] [--save-at N,M] [--deadline-epoch T] [--skip-done]``.

**The arms**: ``rl`` and ``control`` play the seed's whole schedule (as do the turn-cost
follow-up's ``turnpen`` and ``turncap``, below); ``sftrl``
(SFT->RL's RL half, D20) merges its SFT adapter (SFT-success seed N at E/2, checked by
:func:`sft_adapter_problems`) onto the start in fp32 and plays the schedule's second
half (:func:`run_steps`; its turn seeds are the schedule's steps, so its first step is
RL's step E/2 + 1). ``--l-only`` (Milestone 1's carry-over run, item 7b) draws every L/R
coin as L (:func:`run_schedule`; label tag ``lonly``).

**One step.** The step's 16 (task, start state) pairs from the seed's schedule
(:mod:`tinytools.curriculum`, shared by every arm of the seed, the gate set excluded);
G = 8 episodes of each from its start, at T = 1, through the multi-turn rollout
(:func:`eprun.rollout`): from R nothing is prefilled; from L the oracle's look-up and its
real result; from X the look-up and the oracle's act call, which meets the injected
failure (:func:`gates.start_turns`). Prefilled turns are PREFILL segments: never
sampled, never trained. Turn seeds are ``<seed>s<step>:<task>:<sample>:<turn>``
(:func:`step_seed`), so RL N and control N play the same first step.

**The reward** is the episode's final state, 0 or 1 (:func:`episodes.check`'s
``success``; D5: questions on F1-F4 are counted, not scored).

**The turn-cost follow-up's arms** (post 11 §5; otherwise rl's: the
start, lr, schedule, seeds, E and the E/4, E/2 adapters). ``turnpen`` (arm A, option A1,
decided 2026-12-14) keeps rl's 0/1 reward and rl's normalised advantage, then adds a
penalty term **after** the normalisation, unscaled: ``question_penalty`` (default
:data:`QUESTION_PENALTY`) x (the group's mean unneeded questions - the episode's own)
(:func:`penalty_terms`). Unneeded questions are the ones the simulated user answered "You
have everything you need." (:func:`episodes.unneeded_questions`), counted on F1-F4
episodes only (:func:`charged_questions`); F5 ask and F5 twin groups get rl's advantage
unchanged. The term applies in every F1-F4 group, all-success and all-fail ones included,
at its own scale: one question more than the group's mean moves an advantage by at most
lambda, never by a success-sized step. ``turncap`` (arm B) keeps rl's reward and plays its
training episodes with ``max_turns`` :data:`TRAIN_MAX_TURNS` (prefilled turns counted, as
always). ep-score plays every arm with :data:`episodes.MAX_TURNS` (6).

**The advantage is the episode's**: post 8's ``(r - mean) / (std + 1e-4)`` within each
task's group of G (:func:`grpo.group_advantages`), the same value on every assistant
token of the episode.
**The shuffle control** permutes each group's rewards among its own episodes first
(:func:`grpo.shuffle_within_groups`, from the seed and the step), so every group keeps
its mean, spread and whether it has signal.

**The update** is post 10's (:func:`rlrun.grpo_update`) on whole episodes
(:mod:`tinytools.eptrain`): one sequence per episode (its segments' ids exactly as
sampled), the loss on assistant tokens only (the prompt, tool results, the user's
replies and prefilled turns are masked, :func:`eptrain.segment_mask`), per-token ratios
clipped at 0.2, minus beta 0.04 times the k3 KL to the reference, averaged over each
episode's assistant tokens, then over episodes. The old log-probs are the update's own
forward, detached, at the first inner step (ratio 1 there, as post 10); the reference
is the start, every new adapter's scaling set to 0 (:func:`rlrun.adapters_off`),
computed as the policy pass is (train mode, grad enabled, then detached), so at step 1,
where the new B is 0, reference and policy agree to the bit and a step with no signal
moves nothing (on MPS a no_grad pass takes another attention kernel).

**The start runs in fp32** (T-B3, :func:`fp32start.load_chain`): the base loaded in
float32, the warm-up adapter (and for SFT->RL its SFT adapter, ``extra_adapters``)
merged on the CPU in float32, the new LoRA r16 (A from a CPU generator seeded N)
in float32.

**What a step logs, by start state** (D17, §3c2 "Visible drift"): mean reward, mixed
groups, the act-after-a-result rate (of episodes whose turn after the first look-up's
result is the model's: L and R; from X that turn is the prefilled act call, so "-"),
the search-after-a-reply rate (the turn after the first answered question is a
look-up), the question rate on F1-F4, and the share of successes that came after a
question (:func:`start_rows`).

**Files** (``outputs/epgrpo/<label>/``, ``outputs/epgrpo-quick/`` with ``--quick``):
``schedule.json`` (the pairs), ``steps.jsonl``, ``episodes.jsonl`` (every episode: K0's
row plus step, slot, start, reward, reward used, advantage and its segments' roles and
ids), ``adapter.safetensors`` (the new LoRA, unmerged), ``adapter-step-NNN.safetensors``
at ``save_at`` steps (the budget checkpoints: every arm in :data:`BUDGET_ARMS`, rl,
turnpen and turncap, saves E/4 and E/2 by default, :func:`budget_steps`), ``run.json``
last; the capture ``outputs/ep-grpo-<label>.txt``.
A directory with a trace but no ``run.json`` refuses a rerun
(:func:`rlrun.refuse_rerun`), unless it holds a checkpoint: **resume after a deadline**
is post 10's (:func:`rlrun.write_checkpoint`): every :data:`CHECKPOINT_EVERY` steps (quick:
every step) and when the next step might not fit before ``--deadline-epoch``, the
adapter, optimizer, RNG states and trace sizes are saved; a stop exits
:data:`rlrun.STOPPED` (75) and the same command resumes, the traces cut back to the
checkpoint. **The sampler gap** (post 10's r4b reading): each step logs the largest and
mean |update - sampling-time| log-prob over the episodes' assistant tokens
(:func:`episode_gap`), and the generation / sampler / tool-execution / update seconds
and the episode shapes by start state (:func:`shape_rows`) that ``ep-report`` and
Milestone 1 read.

Pure parts (:func:`start_rows`, :func:`step_seed`, :func:`prefill_for`,
:func:`budget_steps`, :func:`run_steps`, :func:`label_tag`,
:func:`sft_adapter_problems`, :func:`episode_gap`, :func:`shape_rows`) are tested in
``tests/test_epgrpo.py``; the update's masking on prefilled turns in
``tests/test_eptrain.py``; quick mode runs end to end on 0.5B.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import curriculum as C
from . import episodes as E
from . import eprun as R
from . import gates as G
from . import grpo as GR
from . import idtasks as IT
from . import workflows as wf

ARMS = ("rl", "control")
F1_F4 = ("F1", "F2", "F3", "F4")
# The turn-cost follow-up's arms (module doc; post 11 §5)
TURNPEN, TURNCAP = "turnpen", "turncap"
FOLLOWUP_ARMS = (TURNPEN, TURNCAP)
QUESTION_PENALTY = 0.1  # turnpen's lambda (decided 2026-12-14)
TRAIN_MAX_TURNS = 4  # turncap's training turn cap; scoring keeps episodes.MAX_TURNS
EPISODE_TRACES = ("steps.jsonl", "episodes.jsonl")


# E in steps (T-PR, 2026-12-12): the 70-step floor fired at Milestone 1 (36 steps fit $52
# in fp32) and the floor decision (plan §3h) chose fp32 at 70 steps with the post 11 cap
# raised to $100. 70 x 16 pairs x G 8 = 8,960 episodes per arm per seed.
E_STEPS = 70


@dataclass(frozen=True)
class Settings:
    """One run's settings, fixed at T-PR (``tinytools ep-prereg`` records each with its
    source): post 10's GRPO settings, E and lr from Milestone 1."""

    group: int = 8  # G: episodes per (task, start) pair
    tasks: int = G.GROUPS_PER_STEP  # pairs per step
    steps: int = E_STEPS  # E (T-PR); Milestone 1 passes its own step counts
    lr: float = 3e-5  # post 10's; Milestone 1 item (3): 3e-5 passed G3 and went forward
    clip: float = 0.2
    beta: float = 0.04
    inner_steps: int = 1
    temperature: float = 1.0
    turn_tokens: int = 512  # the gate runs' per-turn cap
    context_cap: int = R.CONTEXT_CAP
    max_turns: int = E.MAX_TURNS
    rank: int = 16
    alpha: float = 32.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    # update micro-batches: rows x longest episode (>= context cap). 2,048 = 1 row at the
    # cap: Milestone 1's first try ran out of 40 GB at 8,192 (4 rows), fp32 (2026-12-11).
    token_budget: int = 2048
    # The turn-cost follow-up's arm A (turnpen, option A1): lambda of the term added to
    # rl's advantage after normalisation on F1-F4 groups (:func:`penalty_terms`); 0 for
    # every other arm. Left out of the settings record when 0 (:func:`settings_record`).
    question_penalty: float = 0.0

    @property
    def episodes(self) -> int:
        return self.group * self.tasks


MAIN = Settings()
# Quick mode: a pipeline check on 0.5B (its smoke warm-up merged in fp32), not a result:
# 4 pairs a step, 2 steps, short turns. The schedule is built at 4 a step from the same
# order and coin draws, so quick's 8 pairs are main's first 8: quick step 1 is main step
# 1's pairs 1-4 and quick step 2 is main step 1's pairs 5-8 (not main step 2's first 4).
QUICK = replace(MAIN, tasks=4, steps=2, turn_tokens=128, token_budget=4096, lr=1e-5)


def step_seed(seed: int, step: int) -> str:
    """The rollout's seed for step ``step`` (1-based): ``<seed>s<step>`` (no ``:``, so
    :func:`eprun.turn_seed` and the scripted samplers still split the key). Pure."""
    return f"{seed}s{step}"


def prefill_for(starts: dict[str, str]):
    """``prefill(task)`` for :func:`eprun.rollout` when each task has its own start
    (``starts``: task id -> L, X or R): the oracle's turns as Qwen writes calls, none
    from R. Pure."""
    def prefill(t: dict) -> list[str]:
        s = starts[t["id"]]
        return [] if s == G.R else [IT.turn_text(x) for x in G.start_turns(t, s)]
    return prefill


def charged_questions(task: dict, turns: list, penalty: float) -> int:
    """The unneeded questions turnpen counts against an episode:
    :func:`episodes.unneeded_questions` on an F1-F4 episode when ``penalty`` > 0; 0 on F5
    ask and F5 twin (a needed question costs nothing; a twin's question already fails it)
    and for every other arm (``penalty`` 0). Pure."""
    if penalty == 0 or task["family"] not in F1_F4:
        return 0
    return E.unneeded_questions(turns)


def penalty_terms(counts: list[list[int]], penalty: float) -> list[list[float]]:
    """Option A1's term, per group of charged-question counts: ``penalty`` x (the group's
    mean - the episode's count), added to rl's normalised advantage, not normalised
    itself. A group whose counts are all equal (no questions, or F5) gets 0 everywhere;
    every term lies within ``penalty`` x (the group's largest count - its smallest).
    Pure."""
    out = []
    for g in counts:
        mean = sum(g) / len(g)
        out.append([penalty * (mean - n) for n in g])
    return out


def over_cap(items: list[dict], max_turns: int) -> int:
    """Tasks whose oracle path takes more than ``max_turns`` assistant turns (prefilled
    ones included), so no episode of theirs can succeed under that cap. Pure."""
    return sum(len(t["oracle"]) > max_turns for t in items)


def label_of(arm: str, seed: int, quick: bool, tag: str = "") -> str:
    return ("quick-" if quick else "") + f"{arm}-seed{seed}" + (f"-{tag}" if tag else "")


# -- what a step logs, by start state ------------------------------------------------------------


@dataclass(frozen=True)
class EpRead:
    """One episode as the step's tables read it."""

    task: dict
    start: str
    turns: list  # episodes.Turn, the prefilled ones first
    verdict: E.Verdict
    group: int  # its pair's slot in the step


@dataclass(frozen=True)
class StartRow:
    start: str
    groups: int
    episodes: int
    success: int
    mixed: int
    act_after: tuple[int, int] | None  # (the act tool next, episodes with a result); X: None
    lookup_after_reply: tuple[int, int]  # (a look-up next, episodes with an answered question)
    f14_asked: tuple[int, int]  # (F1-F4 episodes with a question, F1-F4 episodes)
    after_question: tuple[int, int]  # (successes with a question before, successes)
    retried: tuple[int, int]  # (met the injected failure and called the act tool again, met)
    # (F1-F4 episodes with a question one of whose questions ends in "?", F1-F4 episodes
    # with a question): D25's "of which end in ?" beside the F1-F4 question rate
    f14_marked: tuple[int, int] = (0, 0)


def start_row(start: str, eps: list[EpRead]) -> StartRow:
    """:class:`StartRow` over ``eps`` (all from ``start``). Pure."""
    groups: dict[int, list[bool]] = {}
    act = res = look = rep = 0
    for e in eps:
        groups.setdefault(e.group, []).append(bool(e.verdict.success))
        m = IT.moves(e.task, e.turns, G.PREFILLED[start])
        if m.after_result is not None:
            res += 1
            act += m.after_result == IT.N_ACT
        if m.after_reply is not None:
            rep += 1
            look += m.after_reply == IT.N_LOOKUP
    f14 = [e for e in eps if e.task["family"] in F1_F4]
    wins = [e for e in eps if e.verdict.success]
    met = [G.retry_reading(e.task, e.turns) for e in eps]
    f14q = [e for e in f14 if e.verdict.questions > 0]
    return StartRow(start, len(groups), len(eps), len(wins),
                    sum(0 < sum(v) < len(v) for v in groups.values()),
                    None if start == G.X else (act, res), (look, rep),
                    (len(f14q), len(f14)),
                    (sum(e.verdict.questions > 0 for e in wins), len(wins)),
                    (sum(r for m_, r, _ in met if m_), sum(m_ for m_, _, _ in met)),
                    (sum(e.verdict.questions_marked > 0 for e in f14q), len(f14q)))


def start_rows(eps: list[EpRead]) -> list[StartRow]:
    """One row per start present (L, X, R order), then all pooled (start "all"; its
    act-after-a-result over L and R only). Pure."""
    rows = [start_row(s, [e for e in eps if e.start == s]) for s in G.STARTS
            if any(e.start == s for e in eps)]
    if not rows:
        return []
    acts = [r.act_after for r in rows if r.act_after is not None]
    pooled = StartRow("all", sum(r.groups for r in rows), sum(r.episodes for r in rows),
                      sum(r.success for r in rows), sum(r.mixed for r in rows),
                      (sum(a for a, _ in acts), sum(b for _, b in acts)) if acts else None,
                      *[tuple(sum(getattr(r, f)[i] for r in rows) for i in (0, 1))
                        for f in ("lookup_after_reply", "f14_asked", "after_question",
                                  "retried", "f14_marked")])
    return rows + [pooled]


def row_json(r: StartRow) -> dict:
    return asdict(r)


def frac(cell) -> str:
    """``k/n``, ``-`` for no cell or n = 0. Pure."""
    if cell is None or cell[1] == 0:
        return "-"
    return f"{cell[0]}/{cell[1]}"


STEP_HEAD = ["step", "start", "grp", "reward", "mixed", "act|res", "look|rep", "F1-4 q",
             "win|q"]


def step_table_rows(step: int, rows: list[dict]) -> list[list]:
    return [[step, r["start"], r["groups"], f"{r['success'] / r['episodes']:.3f}"
             if r["episodes"] else "-", r["mixed"], frac(r["act_after"]),
             frac(r["lookup_after_reply"]), frac(r["f14_asked"]), frac(r["after_question"])]
            for r in rows]


def sum_rows(records: list[dict]) -> list[dict]:
    """Every step's start rows added up, by start. Pure."""
    out: dict[str, dict] = {}
    for rec in records:
        for r in rec["by_start"]:
            o = out.setdefault(r["start"], {k: (None if v is None else
                                                [0, 0] if isinstance(v, (list, tuple)) else 0)
                                            for k, v in r.items()} | {"start": r["start"]})
            for k, v in r.items():
                if k == "start" or v is None:
                    continue
                if isinstance(v, (list, tuple)):
                    if o[k] is None:
                        o[k] = [0, 0]
                    o[k] = [o[k][0] + v[0], o[k][1] + v[1]]
                else:
                    o[k] += v
    return [out[s] for s in (*G.STARTS, "all") if s in out]


# -- the update -------------------------------------------------------------------------------


def episode_update(model, wrapped, opt, enc, advantages: list[float], s: Settings, pad: int,
                   device, olds: list | None = None) -> list[GR.Terms]:
    """``s.inner_steps`` gradient steps on one step's episodes (module doc): post 10's
    :func:`rlrun.grpo_update` with :mod:`eptrain`'s collate, scored positions and
    per-episode objective. Returns each inner step's terms (micro-batches combined).
    ``olds`` (a list): filled with each episode's old log-probs (the first inner step's
    forward, detached), in episode order: the sampler gap reads them."""
    import torch

    from . import eptrain as P
    from . import train as T
    from .rlrun import _combine, adapters_off

    n = len(enc.ids)
    mbs = [mb for mb in T.micro_batches(list(range(n)), enc.lengths, s.token_budget)
           if any(enc.scored[i] for i in mb)]
    adv = torch.tensor(advantages, dtype=torch.float32)
    # The reference pass runs as the policy pass does (train mode, grad enabled, then
    # detached), not under no_grad: on MPS, grad mode alone picks another attention
    # kernel, and at step 1 (new B = 0, policy = reference) that noise became a KL
    # gradient that AdamW's first step turned into lr-sized moves.
    model.train()
    ref: dict[int, torch.Tensor] = {}
    with torch.enable_grad(), adapters_off(wrapped):
        for mb in mbs:
            ids, attn, keep = P.collate(enc, mb, pad, device)
            flat = P.episode_logprobs(model, ids, attn, keep).detach()
            for i, part in zip(mb, flat.split([enc.scored[i] for i in mb]), strict=True):
                ref[i] = part
            del ids, attn, keep, flat
    old: dict[int, torch.Tensor] = {}
    history = []
    for k in range(s.inner_steps):
        model.train()
        parts = []
        for mb in mbs:
            ids, attn, keep = P.collate(enc, mb, pad, device)
            counts = [enc.scored[i] for i in mb]
            flat = P.episode_logprobs(model, ids, attn, keep)
            if k == 0:
                for i, part in zip(mb, flat.detach().split(counts), strict=True):
                    old[i] = part
            terms = P.grpo_terms(flat, torch.cat([old[i] for i in mb]),
                                 torch.cat([ref[i] for i in mb]), counts,
                                 adv[mb].to(device), s.clip, s.beta)
            (-terms.per_answer.sum() / n).backward()
            parts.append((terms, len(mb)))
            del ids, attn, keep, flat
        opt.step()
        opt.zero_grad(set_to_none=True)
        history.append(_combine(parts, n))
    model.eval()
    if olds is not None:
        olds.extend(old[i].float().cpu().tolist() if i in old else [] for i in range(n))
    return history


def update_or_relax(model, wrapped, opt, enc, adv, s, pad, device, where: str,
                    olds: list | None = None) -> tuple[list, str]:
    """:func:`episode_update`; if deterministic CUDA has no kernel for an op, switch to
    ``warn_only``, zero the gradients and redo it (post 10's
    :func:`rlrun.update_or_relax`). The caller restores the setting."""
    import torch

    from . import train as T

    try:
        return episode_update(model, wrapped, opt, enc, adv, s, pad, device, olds), ""
    except RuntimeError as e:
        if not T.is_nondeterminism_error(e) or \
                torch.is_deterministic_algorithms_warn_only_enabled():
            raise
        note = f"warn_only from {where}: " + str(e).split("\n")[0][:120]
    torch.use_deterministic_algorithms(True, warn_only=True)
    opt.zero_grad(set_to_none=True)
    if olds is not None:
        olds.clear()
    return episode_update(model, wrapped, opt, enc, adv, s, pad, device, olds), note


# -- one step ----------------------------------------------------------------------------------


def sampled_logprobs(run) -> list[float] | None:
    """An episode's sampling-time log-probs over its assistant tokens, in order (None
    if a segment has none: a scripted sampler). Pure."""
    out: list[float] = []
    for seg in run.segments:
        if seg.role != R.ASSISTANT:
            continue
        if seg.logprobs is None or len(seg.logprobs) != len(seg.ids):
            return None
        out.extend(seg.logprobs)
    return out


def episode_gap(olds: list[list[float]], sampled: list[list[float] | None]
                ) -> tuple[float, float, int]:
    """(largest |update - sampled|, mean, episodes compared): post 10's sampler gap
    (:func:`grpo.sampler_gap`) over the episodes with both sides of equal length. Pure."""
    pairs = [(u, x) for u, x in zip(olds, sampled, strict=True)
             if x is not None and len(u) == len(x) and u]
    if not pairs:
        return 0.0, 0.0, 0
    hi, mean = GR.sampler_gap([u for u, _ in pairs], [x for _, x in pairs])
    return hi, mean, len(pairs)


def followup_record(reads: list[EpRead], terms: list[float],
                    ends: list[str | None]) -> dict:
    """A follow-up arm's step numbers, over the step's episodes (``reads`` in group order,
    ``terms`` :func:`penalty_terms` flattened): mean success (the 0/1 reward, as rl);
    F1-F4 episodes with an unneeded question and those questions, counted the same way
    for both arms (turnpen charges them, turncap only counts them); groups whose penalty term is nonzero
    somewhere (all, and by start: the groups A1 gives a signal that rl's "mixed" doesn't
    count); the mean |penalty term|; F1-F4 episodes; episodes ended by the turn cap. Pure."""
    n = len(reads)
    asked = [E.unneeded_questions(e.turns) if e.task["family"] in F1_F4 else 0
             for e in reads]
    groups: dict[int, tuple[str, bool]] = {}
    for e, t in zip(reads, terms, strict=True):
        st, nz = groups.get(e.group, (e.start, False))
        groups[e.group] = (st, nz or t != 0)
    by_start = {st: [sum(nz for s_, nz in groups.values() if s_ == st),
                     sum(s_ == st for s_, _ in groups.values())]
                for st in G.STARTS if any(s_ == st for s_, _ in groups.values())}
    return {"success": sum(e.verdict.success for e in reads) / n,
            "penalised": sum(k > 0 for k in asked),
            "unneeded_questions": sum(asked),
            "penalty_groups": sum(nz for _, nz in groups.values()),
            "penalty_groups_by_start": by_start,
            "penalty_abs_mean": sum(abs(t) for t in terms) / n,
            "f14_episodes": sum(e.task["family"] in F1_F4 for e in reads),
            "turn_capped": sum(x == E.END_TURN_CAP for x in ends)}


SHORT_TURNS = 1  # a "short" episode: at most this many generated turns (ep-report's share)


def shape_rows(reads: list[EpRead], seconds: list[float]) -> dict[str, dict]:
    """Per start state: episodes, generated turns, calls, short episodes (at most
    :data:`SHORT_TURNS` generated turns) and generation seconds (each episode's turns'
    share of their batches' wall time). Pure."""
    out: dict[str, dict] = {}
    for e, sec in zip(reads, seconds, strict=True):
        o = out.setdefault(e.start, {"episodes": 0, "gen_turns": 0, "calls": 0, "short": 0,
                                     "gen_seconds": 0.0})
        gen = len(e.turns) - G.PREFILLED[e.start]
        o["episodes"] += 1
        o["gen_turns"] += gen
        o["calls"] += e.verdict.calls
        o["short"] += gen <= SHORT_TURNS
        o["gen_seconds"] += sec
    return {k: out[k] for k in G.STARTS if k in out}


def run_step(k: int, pairs, items: dict[str, dict], tok, lm, wrapped, opt, s: Settings,
             seed: int, arm: str, batch: int, pad: int, device, run_meta: dict,
             schedule_step: int | None = None) -> tuple[dict, list[dict], str]:
    """One GRPO step (module doc): its record, its episode rows, a determinism note.
    ``schedule_step``: the step's 1-based index in the seed's schedule (the turn seeds'
    step; SFT->RL's second half starts past the first); default ``k + 1``."""
    import torch

    from . import eptrain as P
    from . import progress
    from .device import sync
    from .gaterun import episode_row

    at = k + 1 if schedule_step is None else schedule_step
    tasks = [items[p.task_id] for p in pairs]
    starts = {p.task_id: p.start for p in pairs}
    smp = R.engine_sampler(lm, tok, temperature=s.temperature, turn_tokens=s.turn_tokens,
                           keep_logprobs=True)

    def on_turn(turn, running):
        progress.status(f"  step {k + 1}, turn {turn + 1}: {running} episodes running")
    ro = R.rollout(tok, smp, smp.stop, tasks, samples=s.group, seed=step_seed(seed, at),
                   batch_size=batch, turn_tokens=s.turn_tokens, context_cap=s.context_cap,
                   max_turns=s.max_turns, on_turn=on_turn, prefill=prefill_for(starts))
    verdicts = [E.check(r.task, r.episode) for r in ro.runs]
    rewards = [[float(verdicts[g * s.group + j].success) for j in range(s.group)]
               for g in range(len(tasks))]
    used = GR.shuffle_within_groups(rewards, seed, at) if arm == "control" else rewards
    same, moved, _ = GR.shuffle_check(rewards, used)
    adv = GR.group_advantages(torch.tensor(used, dtype=torch.float32)).flatten().tolist()
    # turnpen (A1): rl's advantage above, plus the penalty term after normalisation
    charged = [charged_questions(r.task, r.episode.turns, s.question_penalty)
               for r in ro.runs]
    terms = [x for g in penalty_terms([charged[g * s.group:(g + 1) * s.group]
                                       for g in range(len(tasks))], s.question_penalty)
             for x in g]
    adv_success = adv
    if arm == TURNPEN:
        adv = [a + t for a, t in zip(adv_success, terms, strict=True)]
    enc = P.encode_runs(ro.runs)
    sync(device)
    t0 = time.perf_counter()
    olds: list = []
    hist, note = update_or_relax(lm, wrapped, opt, enc, adv, s, pad, device,
                                 f"step {k + 1}", olds)
    sync(device)
    t_upd = time.perf_counter() - t0
    gap_max, gap_mean, gap_n = episode_gap(olds, [sampled_logprobs(r) for r in ro.runs])
    reads = [EpRead(r.task, starts[r.task["id"]], r.episode.turns, v, i // s.group)
             for i, (r, v) in enumerate(zip(ro.runs, verdicts, strict=True))]
    by_start = [row_json(x) for x in start_rows(reads)]
    tok_counts = {role: sum(len(seg.ids) for r in ro.runs for seg in r.segments
                            if seg.role == role)
                  for role in (R.PROMPT, R.ASSISTANT, R.TOOL, R.USER, R.PREFILL)}
    sampler_s = sum(b[3] for b in ro.turn_batches)
    first = hist[0]
    flat_r = [x for g in rewards for x in g]
    rec = {"step": k + 1, "reward": sum(flat_r) / len(flat_r), "groups": len(rewards),
           "mixed": GR.mixed(rewards), "kl": first.kl, "surrogate": first.surrogate,
           "loss": float(first.loss), "ratio_min": first.ratio_min,
           "ratio_max": first.ratio_max, "clipped": first.clipped,
           "shuffle_moved": moved, "shuffle_kept": same, "by_start": by_start,
           "shape_by_start": shape_rows(reads, [sum(t.seconds for t in r.turns)
                                                for r in ro.runs]),
           "tokens": tok_counts, "assistant_tokens": sum(enc.scored),
           "capped": sum(r.episode.end_reason in E.CAPPED for r in ro.runs),
           "sampler_gap_max": gap_max, "sampler_gap_mean": gap_mean,
           "sampler_gap_episodes": gap_n,
           "gen_seconds": ro.seconds, "sampler_seconds": sampler_s,
           "env_seconds": max(0.0, ro.seconds - sampler_s), "update_seconds": t_upd,
           "pairs": [[p.task_id, p.start] for p in pairs]}
    if schedule_step is not None:
        rec["schedule_step"] = at
    if arm in FOLLOWUP_ARMS:
        rec |= followup_record(reads, terms,
                               [r.episode.end_reason for r in ro.runs])
    if note:
        rec["relaxed"] = note
    rows = []
    for i, (r, v) in enumerate(zip(ro.runs, verdicts, strict=True)):
        g, j = divmod(i, s.group)
        rows.append(episode_row(r, v, "sampled", starts[r.task["id"]], run_meta) | {
            "step": k + 1, "slot": g, "reward": rewards[g][j], "reward_used": used[g][j],
            "advantage": adv[i], "segments": [[seg.role, seg.ids] for seg in r.segments]}
            | ({"unneeded_questions": charged[i], "advantage_success": adv_success[i],
                "advantage_penalty": terms[i]} if arm == TURNPEN else {}))
    return rec, rows, note


# -- the run ---------------------------------------------------------------------------------------

SFTRL = "sftrl"  # SFT->RL's RL half: the real reward on the schedule's second half (D20)
RUN_ARMS = (*ARMS, SFTRL, *FOLLOWUP_ARMS)
LONLY = "lonly"  # the tag an L-only run's label carries (Milestone 1 item 7b)
CHECKPOINT_EVERY = 10  # steps between resume checkpoints (quick mode: every step)


def out_dir(root: Path, quick: bool, tree: str = "epgrpo") -> Path:
    return root / "outputs" / (f"{tree}-quick" if quick else tree)


def settings_record(s: Settings) -> dict:
    """``s`` as run.json and the resume checkpoint record it (tuples as lists). Without
    ``question_penalty`` when it is 0: every arm but turnpen records exactly what it did
    before the field existed, so a checkpoint written then still resumes. Pure."""
    out = {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(s).items()}
    if not out["question_penalty"]:
        del out["question_penalty"]
    return out


def run_schedule(pool: list[dict], seed: int, s: Settings, l_only: bool = False
                 ) -> C.Schedule:
    """The schedule a run of ``s`` reads: seed ``seed``'s, ``s.steps`` x ``s.tasks``
    (quick: 4 a step, the same order and draws). No arm in it: every arm of a seed gets
    this list (D20). ``l_only``: Milestone 1's carry-over run (item 7b), every L/R draw
    an L (X still replaces L on X-eligible tasks, D15): ``curriculum.build(l_share=1)``,
    the same task order. Pure."""
    return C.build(pool, seed, s.steps, s.tasks, l_share=1.0 if l_only else G.L_SHARE)


def run_steps(sched: C.Schedule, arm: str) -> tuple[tuple, int]:
    """(the steps a run of ``arm`` plays, the schedule index of its first step): SFT->RL
    plays the second half (:meth:`curriculum.Schedule.half`), every other arm all of
    it. Pure."""
    if arm == SFTRL:
        return sched.half(2), len(sched) - len(sched.half(2))
    return sched.steps, 0


def budget_steps(steps: int) -> tuple[int, ...]:
    """The budget checkpoints' steps (plan §3b, B4): E/4 and E/2 of a run of ``steps``
    (floor), each once, none at 0 or at the end. Pure."""
    return tuple(sorted({k for k in (steps // 4, steps // 2) if 0 < k < steps}))


BUDGET_ARMS = ("rl", *FOLLOWUP_ARMS)  # the arms that save E/4 and E/2 adapters


def default_save_at(arm: str, steps: int) -> tuple[int, ...]:
    """RL and the follow-up's arms save their adapter at the budget checkpoints; the
    other arms save none. Pure."""
    return budget_steps(steps) if arm in BUDGET_ARMS else ()


def followup_overrides(arm: str, question_penalty: float | None,
                       train_max_turns: int | None) -> dict:
    """The Settings a follow-up arm changes (module doc): turnpen's ``question_penalty``
    (default :data:`QUESTION_PENALTY`), turncap's ``max_turns`` (default
    :data:`TRAIN_MAX_TURNS`). Raises ``ValueError`` for a flag on another arm, a
    penalty not above 0, or a cap that the prefilled turns would fill (it must exceed
    X's 2) or that passes :data:`episodes.MAX_TURNS`. Pure."""
    if question_penalty is not None and arm != TURNPEN:
        raise ValueError("--question-penalty goes with --arm turnpen")
    if train_max_turns is not None and arm != TURNCAP:
        raise ValueError("--train-max-turns goes with --arm turncap")
    if arm == TURNPEN:
        lam = QUESTION_PENALTY if question_penalty is None else question_penalty
        if not lam > 0:
            raise ValueError(f"--question-penalty {lam:g}: must be above 0")
        return {"question_penalty": float(lam)}
    if arm == TURNCAP:
        n = TRAIN_MAX_TURNS if train_max_turns is None else train_max_turns
        if not max(G.PREFILLED.values()) < n <= E.MAX_TURNS:
            raise ValueError(f"--train-max-turns {n}: must be above "
                             f"{max(G.PREFILLED.values())} (X's prefilled turns) and at "
                             f"most {E.MAX_TURNS}")
        return {"max_turns": n}
    return {}


def label_tag(tag: str, l_only: bool) -> str:
    """The label's tag: ``lonly`` first for an L-only run. Pure."""
    parts = ([LONLY] if l_only and LONLY not in tag.split("-") else []) + \
        ([tag] if tag else [])
    return "-".join(parts)


def sft_adapter_problems(meta: dict, seed: int, quick: bool) -> list[str]:
    """Why an adapter can't be SFT->RL's SFT phase (empty: it can). Main mode: it must be
    SFT-success seed ``seed`` at E/2 (:mod:`tinytools.epsft`'s metadata). Quick mode (and
    Milestone 1's handover rehearsal, which passes ``quick``-like checks): any ep-sft
    adapter. Pure."""
    out = []
    if meta.get("kind") != "epsft":
        out.append(f"its kind is {meta.get('kind')!r}, not an ep-sft adapter")
        return out
    if quick:
        return out
    if meta.get("arm") != "success":
        out.append(f"it is the {meta.get('arm')} arm, not SFT-success")
    if meta.get("budget") != "E/2":
        out.append(f"its budget is {meta.get('budget')}, not E/2")
    if str(meta.get("seed")) != str(seed):
        out.append(f"it is seed {meta.get('seed')}, not {seed}")
    return out


def _write(f, obj) -> None:
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    f.flush()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x] \
        if path.exists() else []


def run_epgrpo(root: Path, quick: bool, seed: int, arm: str, overrides: dict | None = None,
               batch_size: int | None = None, device_name: str | None = None,
               extra_adapters: tuple[Path, ...] = (), tag: str = "",
               save_at: tuple[int, ...] | None = None, *, l_only: bool = False,
               deadline: float | None = None, stop_after: int | None = None,
               tree: str = "epgrpo", out_capture: Path | None = None,
               skip_done: bool = False, dtype: str = "float32",
               checkpoint_every: int | None = None, sft_check: bool = True,
               question_penalty: float | None = None,
               train_max_turns: int | None = None) -> int:
    """One GRPO run over episodes (module doc).

    ``arm``: rl, control, or sftrl (SFT->RL's RL half: ``extra_adapters`` is its SFT
    adapter, merged in fp32 after the start, the KL reference then being that merged
    model; it plays the schedule's second half of ``steps``). ``save_at``: steps after
    which the adapter is saved (``adapter-step-NNN``; default the budget checkpoints
    E/4 and E/2 for rl, none otherwise). ``l_only``: the L-only contrast (label tag
    ``lonly``). ``deadline`` (Unix time): stop cleanly with a checkpoint (adapter,
    optimizer, RNG, trace sizes), exit :data:`rlrun.STOPPED`, when the next step might
    not fit; the same command resumes from it (post 10's :func:`rlrun.run_grpo`).
    ``stop_after``: stop after that many steps as if the deadline came (the resume
    test). ``tree``: ``outputs/<tree>/`` (Milestone 1's runs: its own). ``dtype``
    bfloat16: Milestone 1's timing-only steps of the bf16 path (never read).
    ``sft_check``: False lets Milestone 1's handover rehearsal merge its mini SFT.
    ``question_penalty`` (turnpen), ``train_max_turns`` (turncap): the follow-up's arms
    (:func:`followup_overrides`)."""
    import shutil

    import torch

    from . import engine, progress
    from . import train as T
    from .cli import _quiet_hf
    from .device import (device_label, dtype_name, get_device, peak_memory_bytes,
                         reset_peak_memory, set_determinism)
    from .fp32start import (MODELS, check_chain, load_chain, merge_kept, report_kept,
                            start_adapter, start_refusal)
    from .lora import (ATTENTION_MLP, adapter_state, inject_lora, load_adapter,
                       save_adapter, trainable_parameters)
    from .report import Report
    from .rlrun import (CHECKPOINT, STOPPED, _rng_state, _set_rng_state,
                        checkpoint_dir, checkpoint_problems, deadline_left, fetch_now,
                        memory_label, refuse_rerun, truncate, write_checkpoint)
    from .rlstart import weights_sha256

    if arm not in RUN_ARMS:
        sys.exit(f"--arm is one of {RUN_ARMS}")
    if arm == SFTRL and len(extra_adapters) != 1:
        sys.exit("--arm sftrl needs its SFT adapter (--sft-adapter)")
    if arm != SFTRL and extra_adapters:
        sys.exit("--sft-adapter goes with --arm sftrl")
    if dtype not in ("float32", "bfloat16"):
        sys.exit(f"dtype {dtype}: float32 or bfloat16")
    if dtype == "bfloat16" and not tag:
        sys.exit("a bf16 run is timing only: give it a tag")
    try:
        follow = followup_overrides(arm, question_penalty, train_max_turns)
    except ValueError as e:
        sys.exit(str(e))
    s = replace(QUICK if quick else MAIN, **(overrides or {}), **follow)
    if s.token_budget < s.context_cap:
        sys.exit(f"token budget {s.token_budget} < the context cap {s.context_cap}")
    save_at = default_save_at(arm, s.steps) if save_at is None else tuple(save_at)
    tag = label_tag(tag, l_only)
    label = label_of(arm, seed, quick, tag)
    out = out_dir(root, quick, tree) / label
    every = checkpoint_every or (1 if quick else CHECKPOINT_EVERY)
    if skip_done and (out / "run.json").exists():
        sys.stderr.write(f"{label}: finished already (run.json); skipped\n")
        return 0
    ck = checkpoint_dir(out)
    if ck is None:
        why = refuse_rerun(out, "run.json", EPISODE_TRACES)
        if why:
            sys.exit(why)
    elif (out / "run.json").exists():
        sys.exit(f"{out} already holds a finished run; move it aside to run again")
    _quiet_hf()
    device = get_device(device_name)
    determinism = set_determinism(device)
    batch = batch_size or engine.default_batch_size(device.type)
    model_id = MODELS[quick]
    adapter = start_adapter(root, quick)
    chain = [adapter, *extra_adapters]
    for p in chain:
        if not p.exists():
            sys.exit(f"no adapter at {p}")
    try:  # main mode trains only on the start (gates.START_SHA), as run_logprob_ref checks
        (_, _, digest), = check_chain(model_id, [adapter])
    except ValueError as e:
        sys.exit(f"refused: {e}")
    why = start_refusal(digest, quick)
    if why:
        sys.exit(f"refused: {adapter}: {why}")
    sft_meta = None
    if extra_adapters:
        _, sft_meta = load_adapter(extra_adapters[0])
        bad = sft_adapter_problems(sft_meta, seed, quick or not sft_check)
        if bad:
            sys.exit(f"refused: {extra_adapters[0]}: " + "; ".join(bad))
    splits = wf.generate(wf.DEFAULT_SEED)
    pool, gate_ids = C.pool_and_gate(splits)
    sched = run_schedule(pool, seed, s, l_only)
    steps, first = run_steps(sched, arm)
    in_gate = C.gate_tasks_in(sched, gate_ids)
    bad = C.x_problems(sched)
    if in_gate or bad:
        sys.exit(f"refused: the schedule holds {in_gate} gate tasks; " + "; ".join(bad[:3]))
    by_id = {t["id"]: t for t in pool}
    items = {p.task_id: IT.convert(by_id[p.task_id], wf.DEFAULT_SEED)
             for st in steps for p in st}
    for st in steps:  # every start's prefill exists (raises otherwise), before loading
        for p in st:
            prefill_for({p.task_id: p.start})(items[p.task_id])

    progress.status("the merge's kept share (stored weights)")
    kept = merge_kept(model_id, adapter)
    progress.status(f"loading {model_id} in {dtype}, merging {len(chain)} adapter(s), on "
                    f"{device_label(device)}")
    try:
        tok, lm, merged, matmul = load_chain(model_id, chain, device, getattr(torch, dtype))
    except ValueError as e:
        sys.exit(f"refused: {e}")
    reference_sha = weights_sha256(lm)
    pad = tok.pad_token_id if tok.pad_token_id is not None else \
        tok.convert_tokens_to_ids(R.IM_END)
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=s.rank, alpha=s.alpha,
                          generator=torch.Generator().manual_seed(seed))
    init_sha = T.tensors_sha256({k: v for k, v in adapter_state(wrapped).items()
                                 if k.endswith(".A")})
    opt = torch.optim.AdamW(trainable_parameters(lm), lr=s.lr, betas=s.betas, eps=s.eps,
                            weight_decay=s.weight_decay)
    meta = {"base_model": model_id, "kind": "epgrpo", "arm": arm, "seed": str(seed),
            "rank": str(s.rank), "alpha": str(s.alpha), "targets": ",".join(ATTENTION_MLP),
            "start": ",".join(m.sha256 for m in merged), "reference_sha256": reference_sha}
    run_meta = {"model": model_id, "adapters": [m.sha256 for m in merged], "arm": arm,
                "seed": seed, "question_rule": E.QUESTION_RULE,
                "turn_tokens": s.turn_tokens, "temperature": s.temperature}
    settings_json = settings_record(s)
    expect = {"label": label, "settings": settings_json, "schedule_sha256": sched.digest(),
              "init_sha256": init_sha, "seed": seed, "arm": arm,
              "chain": [m.sha256 for m in merged], "dtype": dtype, "l_only": l_only}

    first_step, resumed, elapsed0 = 0, None, 0.0
    if ck is not None:
        st = json.loads((ck / "state.json").read_text())
        ad, _ = load_adapter(ck / "adapter.safetensors")
        opt_state = torch.load(ck / "optimizer.pt", map_location="cpu", weights_only=False)
        steps_seen = {int(v["step"]) for v in opt_state["state"].values() if "step" in v}
        problems = checkpoint_problems(st, expect, T.tensors_sha256(ad), steps_seen)
        if problems:
            sys.exit(f"{ck} can't resume this run: " + "; ".join(problems))
        with torch.no_grad():
            for name, m in wrapped.items():
                m.A.copy_(ad[f"{name}.A"].to(m.A.device, m.A.dtype))
                m.B.copy_(ad[f"{name}.B"].to(m.B.device, m.B.dtype))
        opt.load_state_dict(opt_state)
        _set_rng_state(torch.load(ck / "rng.pt", map_location="cpu", weights_only=False),
                       device)
        truncate(out / "steps.jsonl", st["steps_bytes"])
        truncate(out / "episodes.jsonl", st["episodes_bytes"])
        first_step, elapsed0, resumed = st["step"], st["seconds"], st["step"]
        progress.status(f"resuming {label} after step {first_step} ({ck.name})")

    rep = Report(f"tinytools ep-grpo ({label})" + (" --quick" if quick else ""),
                 out=out_capture or root / "outputs" / f"ep-grpo-{label}.txt")
    rep.header()
    rep.section("Settings (fixed before the run)")
    rep.kv("run", label)
    rep.kv("arm", {"rl": "GRPO over episodes, real reward",
                   "control": "GRPO over episodes, rewards shuffled in groups",
                   SFTRL: "SFT->RL: GRPO from the SFT model, real reward",
                   TURNPEN: "turn-cost follow-up A: GRPO over episodes, real reward, "
                            "plus a penalty per unneeded question on F1-F4 added "
                            "to the advantage (A1)",
                   TURNCAP: "turn-cost follow-up B: GRPO over episodes, real reward, "
                            "training episodes capped at fewer turns"}[arm]
           + (", L-only schedule" if l_only else ""), wrap=True)
    rep.kv("G episodes per pair, pairs", f"{s.group}, {s.tasks} ({s.episodes} episodes)")
    rep.kv("steps", s.steps if arm != SFTRL else
           f"{len(steps)}: the second half of {s.steps} (schedule steps {first + 1}-"
           f"{first + len(steps)})")
    rep.kv("lr (AdamW, constant)", f"{s.lr:g}, betas {s.betas[0]:g}/{s.betas[1]:g}, "
           f"wd {s.weight_decay:g}")
    rep.kv("clip, beta (k3 KL), inner steps", f"{s.clip:g}, {s.beta:g}, {s.inner_steps}")
    rep.kv("temperature", f"{s.temperature:g}")
    rep.kv("caps", f"{s.max_turns} turns (prefilled ones counted), {s.turn_tokens} tokens "
           f"a turn, {s.context_cap} context, {R.OBS_CAP} hits shown", wrap=True)
    rep.kv("reward", "final state, 0 or 1 (episodes.check)")
    if s.question_penalty:
        rep.kv("question penalty (lambda)", f"{s.question_penalty:g}")
        rep.kv("  applied", "after normalisation (A1): each episode's advantage is "
               f"rl's plus {s.question_penalty:g} x (its group's mean unneeded questions "
               "- its own), on F1-F4 groups only; an unneeded question is one the user "
               f"answered \"{E.USER_NOTHING}\". F5 ask and twin: rl's advantage",
               wrap=True)
    if arm in FOLLOWUP_ARMS:
        rep.kv("training turn cap", f"{s.max_turns} turns" + (
            f" (episodes.MAX_TURNS is {E.MAX_TURNS})" if s.max_turns != E.MAX_TURNS
            else " (episodes.MAX_TURNS)"))
        rep.kv("scoring turn cap", f"{E.MAX_TURNS} turns (episodes.MAX_TURNS): ep-score "
               "plays every arm the same way", wrap=True)
    rep.kv("advantage", "per episode: (r - mean) / (std + 1e-4) in its group of G, on "
           "every assistant token" + (", plus the penalty term above" if s.question_penalty
                                      else ""), wrap=True)
    rep.kv("scored tokens", "assistant turns only: prompt, tool results, user replies "
           "and prefilled turns masked; the normaliser counts assistant tokens", wrap=True)
    rep.kv("new LoRA", f"r{s.rank}, alpha {s.alpha:g}, q k v o gate up down, fp32",
           wrap=True)
    rep.kv("  A init sha256", init_sha[:16])
    rep.kv("question rule", E.QUESTION_RULE)
    rep.kv("engine batch, update token budget", f"{batch} rows, {s.token_budget}")
    rep.kv("determinism", determinism, wrap=True)
    rep.kv("checkpoints", f"every {every} steps (adapter, optimizer, RNG, traces)")
    rep.kv("budget checkpoints (adapters)", ", ".join(f"step {k}" for k in save_at)
           or "none")
    if resumed is not None:
        rep.kv("resumed", f"after step {resumed}, from its checkpoint")
    if dtype != "float32":
        rep.note("bf16: Milestone 1's timing-only steps of the bf16 path (option (a)'s "
                 "price); never read as a result.", wrap=True)
    rep.section("The start (fp32 path)" if dtype == "float32" else "The start (bf16 path)")
    rep.kv("model", model_id)
    for i, m in enumerate(merged):
        rep.kv("merged" if i == 0 else "then merged", f"{Path(m.path).name} in "
               f"{Path(m.path).parent.name}, sha256 {m.sha256[:12]}", wrap=True)
    if sft_meta is not None:
        rep.kv("  SFT adapter", f"{sft_meta.get('arm')} seed {sft_meta.get('seed')}, "
               f"budget {sft_meta.get('budget')}, {sft_meta.get('rows')} rows", wrap=True)
    rep.kv("merge", f"on the CPU in {dtype}, then moved")
    rep.kv("device, dtype", f"{device.type}, {dtype_name(next(lm.parameters()).dtype)}")
    rep.kv("matmuls", matmul)
    rep.kv("KL reference", "this model" + (" (start + SFT, merged)" if extra_adapters
                                           else "") + ", the new LoRA off; weights "
           f"{reference_sha[:12]}", wrap=True)
    rep.blank()
    report_kept(rep, kept, "The start adapter")
    if quick:
        rep.note("Quick mode: 0.5B with its smoke warm-up, a pipeline check, not a "
                 "result.", wrap=True)
    rep.section("The schedule")
    C.report_schedule(rep, sched, gate_ids, per_step=True)
    if l_only:
        rep.note("L-only: every L/R draw is L (D15's X on X-eligible tasks kept): the "
                 "carry-over contrast, Milestone 1 item 7b.", wrap=True)
    if arm == SFTRL:
        rep.note(f"SFT->RL plays steps {first + 1}-{first + len(steps)}; its SFT phase "
                 f"read SFT-success's samples of steps 1-{first} (D20).", wrap=True)
    if arm in FOLLOWUP_ARMS:
        played = [items[p.task_id] for st in steps for p in st]
        rep.kv(f"pairs whose oracle needs > {s.max_turns} turns",
               f"{over_cap(played, s.max_turns)} of {len(played)}"
               + (" (none can succeed under this cap)" if s.max_turns < E.MAX_TURNS
                  else ""), wrap=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "schedule.json").write_text(json.dumps({
        "seed": seed, "steps": len(sched), "per_step": sched.per_step,
        "l_share": sched.l_share, "first": first,
        "sha256": sched.digest(), "pairs": [[[p.task_id, p.start] for p in st]
                                            for st in sched.steps]}) + "\n")
    records: list[dict] = _read_jsonl(out / "steps.jsonl") if resumed is not None else []
    on_step = progress.training(label, len(steps))
    t_run = time.perf_counter()
    reset_peak_memory(device)
    restore = (torch.are_deterministic_algorithms_enabled(),
               torch.is_deterministic_algorithms_warn_only_enabled())
    relax = next((r["relaxed"] for r in records if r.get("relaxed")), "")
    stopped = None
    mode = "a" if resumed is not None else "w"

    def save(step_done: int) -> None:
        steps_f.flush()
        eps_f.flush()
        state = adapter_state(wrapped)
        write_checkpoint(out, {**expect, "step": step_done, "inner_steps": s.inner_steps,
                               "steps_bytes": (out / "steps.jsonl").stat().st_size,
                               "episodes_bytes": (out / "episodes.jsonl").stat().st_size,
                               "seconds": elapsed0 + time.perf_counter() - t_run,
                               "adapter_digest": T.tensors_sha256(state)},
                         state, meta, opt.state_dict(), _rng_state(device))
        with open(out / "checkpoints.jsonl", "a", encoding="utf-8") as f:
            _write(f, {"step": step_done, "adapter_digest": T.tensors_sha256(state)})
        fetch_now()

    try:
        with open(out / "steps.jsonl", mode, encoding="utf-8") as steps_f, \
                open(out / "episodes.jsonl", mode, encoding="utf-8") as eps_f:
            for k in range(first_step, len(steps)):
                times = [r["gen_seconds"] + r["update_seconds"] for r in records]
                if (stop_after is not None and k - first_step >= stop_after) or \
                        not deadline_left(deadline, times):
                    save(k)
                    stopped = k
                    break
                rec, rows, note = run_step(k, steps[k], items, tok, lm, wrapped, opt, s,
                                           seed, arm, batch, pad, device, run_meta,
                                           first + k + 1 if first else None)
                relax = relax or note
                records.append(rec)
                _write(steps_f, rec)
                for r in rows:
                    _write(eps_f, r)
                on_step(k, rec["loss"])
                if k + 1 in save_at:
                    save_adapter(out / f"adapter-step-{k + 1:03d}.safetensors",
                                 adapter_state(wrapped), meta | {"step": str(k + 1)})
                if (k + 1) % every == 0 and k + 1 < len(steps):
                    save(k + 1)
    finally:
        torch.use_deterministic_algorithms(restore[0], warn_only=restore[1])
    seconds = elapsed0 + time.perf_counter() - t_run
    if stopped is not None:
        rep.section("Stopped before the deadline")
        rep.kv("steps done", f"{stopped} of {len(steps)}")
        rep.kv("checkpoint", f"{out.name}/{CHECKPOINT} (the same command resumes)",
               wrap=True)
        rep.close()
        lm = opt = wrapped = None  # noqa: F841
        from .rlrun import _free

        _free(device)
        return STOPPED
    state = adapter_state(wrapped)
    save_adapter(out / ".adapter.safetensors.tmp", state, meta)
    (out / ".adapter.safetensors.tmp").replace(out / "adapter.safetensors")
    peak = peak_memory_bytes(device)
    report_training(rep, records, arm, s)
    rep.section("Files and time")
    rep.kv("run directory", "/".join(out.parts[out.parts.index("outputs"):]), wrap=True)
    gen = sum(r["gen_seconds"] for r in records)
    upd = sum(r["update_seconds"] for r in records)
    rep.kv("generation, update", f"{gen:.0f} s, {upd:.0f} s")
    rep.kv("s/step mean", f"{(gen + upd) / len(records):.1f}")
    rep.kv(memory_label(device.type), "n/a" if peak is None else f"{peak / 2**30:.1f} GiB")
    rep.kv("wall", f"{seconds / 60:.1f} min")
    T.write_json(out / "run.json", {
        "label": label, "arm": arm, "seed": seed, "quick": quick, "settings": settings_json,
        "schedule_sha256": sched.digest(), "gate_tasks_in_schedule": in_gate,
        "l_only": l_only, "first_step": first, "steps_run": len(records),
        "model": model_id, "merged": [asdict(m) for m in merged],
        "sft_adapter": None if sft_meta is None else {
            k: sft_meta.get(k) for k in ("arm", "seed", "budget", "rows", "label")},
        "kept": [asdict(k) for k in kept], "reference_sha256": reference_sha,
        "init_sha256": init_sha, "adapter_sha256": T.tensors_sha256(state),
        "device": device.type, "dtype": dtype, "matmul": matmul, "seconds": seconds,
        "gen_seconds": gen, "update_seconds": upd, "memory_bytes": peak,
        "determinism_note": relax, "save_at": list(save_at), "tag": tag,
        "resumed_after": resumed, "question_penalty": s.question_penalty,
        "train_max_turns": s.max_turns, "score_max_turns": E.MAX_TURNS})
    for name in (CHECKPOINT, ".checkpoint.old"):  # finished: the adapter is the result
        if (out / name).exists():
            shutil.rmtree(out / name)
    rep.close()
    lm = opt = wrapped = None  # noqa: F841
    from .rlrun import _free

    _free(device)
    return 0


def report_training(rep, records: list[dict], arm: str, s: Settings) -> None:
    """The run's step table, the by-start tables and the token, cap and gap lines."""
    from .rlrun import _f4

    rep.section("Training, step by step")
    rep.table(["step", "reward", "mixed", "KL", "r min", "r max", "clip", "loss"],
              [[r["step"], f"{r['reward']:.3f}", f"{r['mixed']}/{r['groups']}",
                _f4(r["kl"]), f"{r['ratio_min']:.4f}", f"{r['ratio_max']:.4f}",
                f"{100 * r['clipped']:.1f}%", f"{r['loss']:+.4f}"] for r in records])
    rep.note("reward: mean final-state reward over the step's episodes; mixed: groups "
             "whose episodes are not all equal; r min / r max: the ratio's range over "
             "assistant tokens (1 at the first inner step); clip: tokens where the clip "
             "was active.", wrap=True)
    rep.blank()
    rep.table(STEP_HEAD, [row for r in records for row in step_table_rows(r["step"],
                                                                        r["by_start"])])
    rep.note("By start state. grp: groups; reward: mean; mixed: mixed groups; act|res: "
             "the turn after the first look-up's result is the act tool, of episodes "
             "with such a turn of the model's own (L, R; from X it is the prefilled act "
             "call, '-'); look|rep: a look-up right after the user's reply to a "
             "question, of episodes with a reply; F1-4 q: F1-F4 episodes with a "
             "question (D17: counted, not scored); win|q: successes that came after a "
             "question, of successes.", wrap=True)
    rep.section("The run, by start state")
    tot = sum_rows(records)
    rep.table(["start", "groups", "episodes", "reward", "mixed", "act|res", "look|rep",
               "F1-4 q", "win|q"],
              [[r["start"], r["groups"], r["episodes"],
                f"{r['success'] / r['episodes']:.3f}" if r["episodes"] else "-",
                r["mixed"], frac(r["act_after"]), frac(r["lookup_after_reply"]),
                frac(r["f14_asked"]), frac(r["after_question"])] for r in tot])
    x = next((r for r in tot if r["start"] == G.X), None)
    if x is not None:
        rep.kv("X: retried after the error", f"{frac(x['retried'])} of the episodes that "
               "met it (the act tool called again in a later turn)", wrap=True)
    shapes = sum_shapes(records)
    rep.blank()
    rep.table(["start", "episodes", "turns/ep", "calls/ep", "short", "gen s/ep"],
              [[k, v["episodes"], f"{v['gen_turns'] / v['episodes']:.2f}",
                f"{v['calls'] / v['episodes']:.2f}", v["short"],
                f"{v['gen_seconds'] / v['episodes']:.2f}"] for k, v in shapes.items()
               if v["episodes"]])
    rep.note(f"turns/ep: generated turns per episode (prefilled ones not counted); "
             f"calls/ep: call attempts; short: episodes of at most {SHORT_TURNS} generated "
             "turn; gen s/ep: each episode's turns' share of their batches' wall time.",
             wrap=True)
    toks = {k: sum(r["tokens"][k] for r in records) for k in records[0]["tokens"]}
    total = sum(toks.values())
    rep.kv("tokens: assistant (scored)", f"{toks[R.ASSISTANT]:,} of {total:,} "
           f"({100 * toks[R.ASSISTANT] / total:.1f}%)")
    rep.kv("  masked: prompt, tool, user", f"{toks[R.PROMPT]:,}, {toks[R.TOOL]:,}, "
           f"{toks[R.USER]:,}")
    rep.kv("  masked: prefilled turns", f"{toks[R.PREFILL]:,}")
    rep.kv("episodes ended at a cap", f"{sum(r['capped'] for r in records)} of "
           f"{s.episodes * len(records)}")
    gaps = [r for r in records if r.get("sampler_gap_episodes")]
    if gaps:
        rep.kv("sampler gap, largest |d log p|", f"{max(r['sampler_gap_max'] for r in gaps):.2e}")
        rep.kv("sampler gap, mean |d log p|",
               f"{sum(r['sampler_gap_mean'] for r in gaps) / len(gaps):.2e}")
        rep.note("(the update's forward vs the probabilities the engine sampled with, "
                 "on assistant tokens; the ratio uses the update's own, so it is 1 at the "
                 "first inner step)", wrap=True)
    if arm in FOLLOWUP_ARMS:
        report_followup(rep, records, arm, s)
    if arm == "control":
        rep.kv("shuffle: each group's rewards kept",
               "yes" if all(r["shuffle_kept"] for r in records) else "NO")
        rep.kv("shuffle: rewards moved", f"{sum(r['shuffle_moved'] for r in records)} of "
               f"{s.episodes * len(records)}")
    relax = next((r["relaxed"] for r in records if r.get("relaxed")), "")
    if relax:
        rep.kv("determinism note", relax, wrap=True)


def report_followup(rep, records: list[dict], arm: str, s: Settings) -> None:
    """The follow-up arm's step table: success (the 0/1 reward), rl's mixed groups beside
    the groups the penalty term reaches (A1), the episodes and questions charged, the
    mean |penalty term|, and turn-cap endings."""
    rep.section("The question penalty, step by step" if arm == TURNPEN else
                "The training turn cap, step by step")
    head = ["step", "success", "mixed", "pen grp", "charged", "q", "|pen|", "F1-4",
            "turn cap"]
    rows = [[r["step"], f"{r['success']:.3f}", f"{r['mixed']}/{r['groups']}",
             f"{r['penalty_groups']}/{r['groups']}", r["penalised"],
             r["unneeded_questions"], f"{r['penalty_abs_mean']:.4f}", r["f14_episodes"],
             r["turn_capped"]] for r in records]
    n = s.episodes * len(records)
    groups = sum(r["groups"] for r in records)
    rows.append(["all", f"{sum(r['success'] for r in records) / len(records):.3f}",
                 f"{sum(r['mixed'] for r in records)}/{groups}",
                 f"{sum(r['penalty_groups'] for r in records)}/{groups}",
                 sum(r["penalised"] for r in records),
                 sum(r["unneeded_questions"] for r in records),
                 f"{sum(r['penalty_abs_mean'] for r in records) / len(records):.4f}",
                 sum(r["f14_episodes"] for r in records),
                 sum(r["turn_capped"] for r in records)])
    rep.table(head, rows)
    by: dict[str, list[int]] = {}
    for r in records:
        for st, (k, m) in r["penalty_groups_by_start"].items():
            o = by.setdefault(st, [0, 0])
            o[0] += k
            o[1] += m
    rep.kv("pen grp by start", ", ".join(f"{st} {k}/{m}" for st, (k, m) in by.items()))
    rep.note(f"Over each step's {s.episodes} episodes. success: the final state's 0/1, the "
             "reward (as rl). mixed: groups whose 0/1 rewards are not all equal (rl's "
             "count, as in the tables above). pen grp: groups where the penalty term is "
             "nonzero for some episode (their unneeded-question counts differ), mixed or "
             "not. charged: F1-F4 episodes with an unneeded question (turnpen charges "
             "them; turncap only counts them); q: those "
             "questions (the user answered \"" + E.USER_NOTHING + "\"). |pen|: the "
             "mean |lambda x (group mean - own)| added to the advantage after "
             "normalisation. F1-4: F1-F4 episodes. turn cap: episodes ended by the "
             f"{s.max_turns}-turn cap. All {n} episodes over the run.", wrap=True)


def sum_shapes(records: list[dict]) -> dict[str, dict]:
    """Every step's :func:`shape_rows` added up, by start. Pure."""
    out: dict[str, dict] = {}
    for rec in records:
        for k, v in rec.get("shape_by_start", {}).items():
            o = out.setdefault(k, dict.fromkeys(v, 0))
            for f, x in v.items():
                o[f] += x
    return {k: out[k] for k in G.STARTS if k in out}
