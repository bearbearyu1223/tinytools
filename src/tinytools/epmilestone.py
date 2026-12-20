"""``tinytools milestone11`` (no mode flag): post 11's Milestone 1, every arm's full-mode
path rehearsed in fp32, in plan §3i's order (launched on 1x A100 by
experiments/post11-milestone1.toml).

(0) item (0), :func:`fp32start.run_logprob_check`: CUDA only; **Milestone 1 stops here
    if it fails** (exit 1). Main mode is refused off CUDA (:func:`main_mode_refusal`);
    the laptop's quick run skips item (0) with a printed note.
(0b) the preflight, a safety check before any long item: one fp32 ep-grpo update on the
    start at the worst case the real runs can hit (every row at the turn and context
    caps, the main token budget's micro-batches, a fresh LoRA; :func:`memory_at_cap`).
    **Main mode stops (back to the author) if it runs out of memory** (:func:`preflight_stop`),
    printing the peak memory and the settings; its peak and update time go in the record,
    and its update time feeds the fit checks' estimate. Item (5) still runs its own probe.
(1) G1 and G2 re-read on the 120-task gate set from L, X and R (sampled, G = 8, the
    gate's settings), the start in fp32; the cold model from L on the gate set's 40 F5
    tasks (F5's reference row); ``--gate-report`` on these files.
(2) filter-and-imitate's yield from (1)'s sampled episodes, per start state.
(3) lr: 3e-5 and 1e-5, :data:`LR_STEPS` steps each on seed 1's start-state mix; G3 for
    each (:func:`epstats.g3`: from-the-request sampled success on the first
    :data:`G3_PER_KIND` gate tasks per kind, G = 8, minus the start's on the same tasks
    and turn seeds, which are (1)'s R episodes); which lr goes forward
    (:func:`epstats.lr_forward`; neither: back to the author, the run stops). **Main mode stops
    (back to the author) unless both lrs ran and were scored** (:func:`lr_stop`, with the
    reason: not started before the deadline, no adapter, not scored); quick mode goes
    on, labelled.
(4) epochs: a mini SFT-success on (1)'s distinct successes at 1 and 3 epochs (2e-4),
    each scored greedy from R on dev (:data:`DEV_PER_KIND` tasks per kind), post 10's tie
    rule on the success counts (a tie goes to 1). **Main mode stops (back to the author)** when
    (1) gave no successes, or unless both epoch counts were trained and scored
    (:func:`epochs_stop`): the epochs pick and the handover are the author's then; quick mode
    trains on the oracle's episodes instead, labelled. ep-report labels this run
    "Milestone 1 mini SFT (gate-set wins, not an arm)".
(5) throughput and memory: s/step median and p95 over every fp32 RL step run here,
    generation per episode by start state, the generation / update / tool-execution
    split, the peak memory of one update with every row at the context cap
    (:func:`memory_at_cap`), and :data:`BF16_STEPS` timing-only steps of the bf16 path.
(6) determinism: :data:`DET_STEPS` RL steps twice, compared field by field
    (:func:`record_differences`); and the resume path: the same run stopped after
    :data:`RESUME_AFTER` steps and resumed, compared with the first; and the three final
    adapters' ``adapter_sha256`` (run.json). The clock counts each step once (a resumed
    run's steps.jsonl holds its first part too).
(7) the shuffle control and (7b) the L-only run, 20 steps each at the chosen lr, scored
    as G3 (their lower bounds against the start: "the loop" and "carry-over").
(8) the SFT->RL handover: (4)'s chosen mini SFT merged onto the fp32 start, a new LoRA,
    a few steps of the schedule's second half.
(9) one scoring of a trained adapter (the chosen lr's) through ``ep-score``'s path.
(10) the masking check on real episodes (prefilled turns included; :func:`mask_check`)
    and one rendered F1 episode (``episode-view``).
(11) ``ep-report`` on all of it.
(12) steps from the median s/step x 1.25 for the main run's cap, the 70-step floor
    (:func:`epstats.fit_steps`), and the bf16 path's price beside.

Everything goes to ``outputs/m1[-quick]/`` and its own run trees (``m1-epgrpo``,
``m1-epsft``, ``m1-epscore``); the capture is ``outputs/milestone11-m1[-quick].txt``,
the record ``.json`` beside it, written after every item. SIGTERM between or inside
model calls stops it cleanly (post 10's handler); a part that can't fit before
``--deadline-epoch`` is not started: (3) and (7) check steps x s/step x
:data:`FITS_MARGIN` + 5 min against it, s/step being the p95 of the fp32 steps run so far,
else the estimate from (1)'s generation rate and (0b)'s update (:func:`step_estimate`),
else the :data:`PRIOR_S_PER_STEP` prior, the one used printed (:class:`Clock`). Out of
memory anywhere past the preflight (a training step's, say) ends Milestone 1 cleanly:
exit 1, back to the author, the record written with the item it stopped in and the peak memory.
Quick mode (0.5B) shrinks every size (:data:`QUICK`): a pipeline check, minutes on the
laptop.

Pure parts (:func:`record_differences`, :func:`mask_check`, :func:`sizes`,
:func:`timing_summary`, :func:`yield_input`, :func:`gen_rate`, :func:`step_estimate`,
:func:`preflight_stop`, :class:`Clock`) are tested in ``tests/test_epmilestone.py``.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from . import epstats as X
from . import gates as G
from . import rlstats as S

SEED = 1  # Milestone 1's runs: seed 1's schedule
LRS = (3e-5, 1e-5)
LR_DEFAULT = 1e-5  # post 10's tie rule: a tie goes to 1e-5
EPOCHS = (1, 3)
EPOCH_DEFAULT = 1
MINI_LR = 2e-4
MAIN = {"gate_first": G.GATE_PER_KIND, "samples": 8, "lr_steps": 20, "g3_per_kind": 10,
        "dev_per_kind": 10, "det_steps": 5, "resume_after": 2, "contrast_steps": 20,
        "handover_steps": 6, "bf16_steps": 5, "score_limit": 10, "g3_samples": 8,
        "group": None, "tasks": None, "probe_rows": None}
QUICK = {"gate_first": 1, "samples": 8, "lr_steps": 1, "g3_per_kind": 1,
         "dev_per_kind": 1, "det_steps": 2, "resume_after": 1, "contrast_steps": 1,
         "handover_steps": 2, "bf16_steps": 1, "score_limit": 1, "g3_samples": 2,
         "group": 2, "tasks": 2, "probe_rows": 2}
# Quick mode: G = 2 and 2 pairs a step for every ep-grpo run (a full quick step took ~250 s
# on the Mac), 2 samples a G3 task, a 2-row memory probe (32 rows at 2,048 tokens ran out
# of MPS memory after ~10 min); the gate's own G = 8 stays (the gate report refuses others).
LR_STEPS, G3_PER_KIND, DEV_PER_KIND = MAIN["lr_steps"], MAIN["g3_per_kind"], MAIN["dev_per_kind"]
DET_STEPS, RESUME_AFTER, BF16_STEPS = MAIN["det_steps"], MAIN["resume_after"], MAIN["bf16_steps"]
F5_KINDS = ("F5 ask", "F5 twin")
PRIOR_S_PER_STEP = 600.0  # the fallback with no measurement: fp32 at 1.5-2x post 10's (§3h)
FITS_MARGIN = 1.2
FIT_EXTRA_S = 300.0  # the fit check's allowance past the steps (scoring, loading)


def main_mode_refusal(quick: bool, device_type: str) -> str | None:
    """Why Milestone 1 can't run (None: it can): main mode needs CUDA, because item (0)
    reads the CUDA fp32 merge and Milestone 1 must stop if it fails. Pure."""
    if not quick and device_type != "cuda":
        return (f"refused: Milestone 1's main mode runs on CUDA only (item (0), the fp32 "
                f"merge check, can't run on {device_type}); --quick is the laptop's "
                "pipeline check")
    return None


def _device_type(device_name: str | None) -> str:
    from .device import get_device

    return get_device(device_name).type


def lr_stop(reasons: dict[float, str], scored: set[float]) -> str | None:
    """Main mode's stop before the lr pick (§3i: G3 reads both lrs): None when every lr
    in :data:`LRS` ran and was scored, else the reasons, lr by lr. Pure."""
    missing = [lr for lr in LRS if lr not in scored]
    if not missing:
        return None
    return "; ".join(f"lr {lr:g}: {reasons.get(lr, 'not run')}" for lr in missing)


def epochs_stop(wins: int, scored: dict[int, int], reasons: dict[int, str]) -> str | None:
    """Main mode's stop before the epochs pick: None when (1) gave successes and both
    epoch counts were trained and scored, else why. Pure."""
    if not wins:
        return "(1) has no successes of the start, so the mini SFT has no rows"
    missing = [e for e in EPOCHS if e not in scored]
    if not missing:
        return None
    return "; ".join(f"{e} epoch(s): {reasons.get(e, 'not run')}" for e in missing)


def preflight_stop(quick: bool, mem) -> str | None:
    """Main mode's stop after the preflight (0b): None when the worst-case update ran
    (or in quick mode, which goes on, labelled), else why. ``mem``: :func:`memory_at_cap`'s
    dict, or what :func:`armed` returned instead. Pure."""
    if quick:
        return None
    if not isinstance(mem, dict):
        return f"the preflight did not run ({mem})"
    if mem.get("oom"):
        return "the preflight ran out of memory: " + mem["oom"]
    return None


def gen_rate(timing: list[dict], turn_tokens: int, context_cap: int
             ) -> tuple[float | None, str]:
    """(generation seconds an episode, how it was read) from the start's gate rollouts
    (:func:`gaterun.run_gate`'s ``timing``): sampled rollouts in float32 at the runs'
    caps (``turn_tokens``, ``context_cap``), total seconds over total episodes. None
    with the reason when there are none. Pure."""
    same = [t for t in timing if t["decoding"] == "sampled" and t["dtype"] == "float32"
            and t["turn_tokens"] == turn_tokens and t["context_cap"] == context_cap]
    eps = sum(t["episodes"] for t in same)
    if not same or not eps:
        if not timing:
            return None, "no gate rollout timed"
        t = timing[0]
        return None, (f"the gate ran at {t['turn_tokens']} tokens a turn, "
                      f"{t['context_cap']} context, {t['dtype']}; the runs at "
                      f"{turn_tokens}, {context_cap}, float32")
    sec = sum(t["seconds"] for t in same)
    return sec / eps, (f"{sec:.0f} s over {eps} gate episodes from "
                       + ", ".join(t["start"] for t in same))


def step_estimate(per_episode: float | None, episodes: int, update_s: float | None
                  ) -> float | None:
    """s/step before any step runs: one step's episodes (groups x G) at the gate's
    generation rate plus the preflight's worst-case update. None unless both were
    measured. Pure."""
    if per_episode is None or update_s is None:
        return None
    return per_episode * episodes + update_s


def oom_settings(s, batch: int | None, rows: int | None = None) -> str:
    """The settings an out-of-memory stop prints: rows, caps, token budget (rows a
    micro-batch at the cap), engine batch, LoRA rank, dtype. Pure."""
    rows = s.episodes if rows is None else rows
    return (f"{rows} episodes ({s.tasks} groups x G = {s.group}), {s.max_turns} turns x "
            f"{s.turn_tokens} tokens, context cap {s.context_cap}, token budget "
            f"{s.token_budget} ({s.token_budget // s.context_cap} rows a micro-batch at "
            f"the cap), engine batch {batch if batch is not None else 'default'}, LoRA "
            f"rank {s.rank}, fp32")


def adapter_shas(dirs: dict[str, Path]) -> dict[str, str | None]:
    """Each run's ``adapter_sha256`` from its run.json (None when it has none). Pure
    apart from reading."""
    out = {}
    for name, d in dirs.items():
        rj = d / "run.json"
        out[name] = json.loads(rj.read_text()).get("adapter_sha256") if rj.exists() else None
    return out


def sha_line(shas: dict[str, str | None]) -> str:
    """Item (6)'s adapter line: identical, or which differ, or which are missing. Pure."""
    missing = [k for k, v in shas.items() if v is None]
    if missing:
        return "missing for " + ", ".join(missing)
    first = next(iter(shas.values()))
    if all(v == first for v in shas.values()):
        return f"identical ({first[:12]})"
    return "DIFFER: " + ", ".join(f"{k} {v[:12]}" for k, v in shas.items())


def untimed_steps(recs: list[dict], timed: dict, key) -> list[float]:
    """s/step (generation + update) of the run's step records not yet timed, and marks
    them timed (``timed[key]``: how many of the run's records are): a resumed run's
    steps.jsonl holds its first part's steps too, so each step is counted once.
    Pure apart from updating ``timed``."""
    out = [r["gen_seconds"] + r["update_seconds"] for r in recs[timed.get(key, 0):]]
    timed[key] = max(timed.get(key, 0), len(recs))
    return out


def sizes(quick: bool) -> dict:
    return dict(QUICK if quick else MAIN)


def lr_tag(lr: float) -> str:
    """``lr3e-5`` (post 10's :func:`milestone1.lr_tag`). Pure."""
    return f"lr{lr:.0e}".replace("e-0", "e-")


def capture_name(quick: bool) -> str:
    return "milestone11-m1" + ("-quick" if quick else "")


def trees(quick: bool) -> dict[str, str]:
    return {"grpo": "m1-epgrpo", "sft": "m1-epsft", "score": "m1-epscore"}


# What a resume reuses (``--resume-from``): items (1)-(3)'s finished outputs. The gate
# episodes (1), each lr's ep-grpo run (3) and its G3 episodes; never a checkpoint
# directory (a finished run's run.json skips it), never (4)'s or a later item's.
RESUME_KEEP = ("gates/", "g3-", "ep-grpo-rl-lr")


def resume_files(src_outputs: Path, quick: bool) -> list[str]:
    """The files under ``src_outputs`` (a fetched run's ``outputs/``) a resume copies,
    as paths relative to it, sorted: in Milestone 1's directory, the gate episodes and
    reports, ``g3-*.jsonl`` and each lr's ``ep-grpo-rl-lr*.txt``; in the ep-grpo tree,
    the lr runs (``rl-*-lr*``) without their ``checkpoint/``. Pure apart from listing."""
    base = "m1-quick" if quick else "m1"
    out = []
    for p in sorted((src_outputs / base).rglob("*")):
        rel = p.relative_to(src_outputs / base).as_posix()
        if p.is_file() and rel.startswith(RESUME_KEEP):
            out.append(f"{base}/{rel}")
    tree = trees(quick)["grpo"]
    for lr in LRS:
        for d in sorted((src_outputs / tree).glob(f"rl-*-{lr_tag(lr)}")):
            for p in sorted(d.rglob("*")):
                rel = p.relative_to(src_outputs).as_posix()
                if p.is_file() and "checkpoint" not in p.relative_to(d).parts:
                    out.append(rel)
    return out


def copy_resume(src_outputs: Path, root: Path, quick: bool) -> dict[str, str]:
    """Copy :func:`resume_files` into ``root/outputs``; {relative path: sha256}. Refuses
    (SystemExit) a source with no finished lr run (no ``run.json``) and a target that
    exists with other bytes."""
    import hashlib
    import shutil

    files = resume_files(src_outputs, quick)
    if not any(f.endswith("/run.json") for f in files):
        sys.exit(f"--resume-from {src_outputs.parent}: no finished ep-grpo lr run "
                 f"(run.json) under {src_outputs}")
    shas = {}
    for rel in files:
        src, dst = src_outputs / rel, root / "outputs" / rel
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        if dst.exists():
            if hashlib.sha256(dst.read_bytes()).hexdigest() != sha:
                sys.exit(f"--resume-from: {dst} exists with other bytes; refused")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        shas[rel] = sha
    return shas


# -- pure helpers ------------------------------------------------------------------------------

TIMING = ("gen_seconds", "update_seconds", "sampler_seconds", "env_seconds", "relaxed",
          "seconds", "gen_turns_seconds")


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in TIMING}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def record_differences(a: list[dict], b: list[dict]) -> list[str]:
    """``step N: field`` for each top-level field that differs between two step logs
    (timings removed at every depth, :data:`TIMING`), over their common steps; plus a
    line when the lengths differ. Pure."""
    out = []
    for x, y in zip(a, b, strict=False):
        x, y = _strip(x), _strip(y)
        for k in sorted(set(x) | set(y)):
            if x.get(k) != y.get(k):
                out.append(f"step {x.get('step')}: {k}")
    if len(a) != len(b):
        out.append(f"{len(a)} steps against {len(b)}")
    return out


def mask_check(rows: list[dict]) -> dict:
    """The masking check (item 10) on episode rows with segments: tokens per role, the
    tokens the update scores (the encoded mask), and the scored tokens outside assistant
    segments (must be 0; prefilled turns included). Pure."""
    from . import eprun as R
    from .epsft import encode_rows

    enc = encode_rows(rows)
    roles: dict[str, int] = {}
    wrong = 0
    for r, mask in zip(rows, enc.masks, strict=True):
        flat = [role for role, ids in r["segments"] for _ in ids]
        for role in flat:
            roles[role] = roles.get(role, 0) + 1
        wrong += sum(m and role != R.ASSISTANT for m, role in zip(mask, flat, strict=True))
        wrong += sum((not m) and role == R.ASSISTANT for m, role in zip(mask, flat,
                                                                         strict=True))
    return {"episodes": len(rows), "tokens": roles, "scored": sum(enc.scored),
            "wrong": wrong, "prefilled_episodes": sum(
                any(role == R.PREFILL for role, _ in r["segments"]) for r in rows)}


def timing_summary(records: list[dict]) -> dict:
    """Median and p95 s/step (generation + update), and the generation / update /
    tool-execution medians, over step records. Pure."""
    if not records:
        return {}
    step = [r["gen_seconds"] + r["update_seconds"] for r in records]
    q = S.quantile
    return {"steps": len(records), "median": q(step, 0.5), "p95": q(step, 0.95),
            "gen": q([r["gen_seconds"] for r in records], 0.5),
            "sampler": q([r.get("sampler_seconds", r["gen_seconds"]) for r in records], 0.5),
            "env": q([r.get("env_seconds", 0.0) for r in records], 0.5),
            "update": q([r["update_seconds"] for r in records], 0.5)}


def yield_input(rows: list[dict], by_id: dict[str, dict]) -> list[dict]:
    """Gate episode rows as :mod:`epsft`'s sample rows: sampled only, step 1, the slot
    (one per task and start), the family. Pure."""
    out, slots = [], {}
    for r in rows:
        if r["decoding"] != "sampled":
            continue
        slot = slots.setdefault((r["id"], r["start"]), len(slots))
        out.append(r | {"step": 1, "slot": slot, "family": by_id[r["id"]]["family"]})
    return out


# -- model calls --------------------------------------------------------------------------------


def score_chain(root: Path, quick: bool, paths: list[Path], items: list[dict], start: str, *,
                samples: int, temperature: float, turn_tokens: int, device_name, batch_size,
                label: str, seed=0) -> tuple[list[dict], float]:
    """``items`` from ``start`` on the base with ``paths`` merged in fp32 (epscore's
    rows), the model freed after."""
    import torch

    from . import engine, progress
    from . import episodes as E
    from .device import get_device
    from .epscore import score_items
    from .fp32start import MODELS, load_chain
    from .rlrun import _free

    device = get_device(device_name)
    batch = batch_size or engine.default_batch_size(device.type)
    progress.status(f"{label}: loading, {len(items)} tasks x {samples} from {start}")
    tok, lm, merged, _ = load_chain(MODELS[quick], paths, device, torch.float32)
    meta = {"model": MODELS[quick], "adapters": [m.sha256 for m in merged],
            "question_rule": E.QUESTION_RULE, "turn_tokens": turn_tokens,
            "temperature": temperature, "label": label}
    rows, secs = score_items(tok, lm, items, start, samples=samples, temperature=temperature,
                             turn_tokens=turn_tokens, batch=batch, run_meta=meta, seed=seed,
                             label=label)
    lm = None  # noqa: F841
    _free(device)
    return rows, secs


def memory_at_cap(root: Path, quick: bool, device_name, rows: int, cap: int,
                  scored: int, seed: int = SEED, kind: str = "rl") -> dict:
    """One update with ``rows`` episodes at the context cap ``cap`` (random ids, seeded;
    the last ``scored`` tokens assistant), a fresh LoRA on the fp32 start; peak memory
    and seconds (post 10's :func:`rlrun.memory_at_cap`, on episodes). ``kind`` "rl":
    ep-grpo's update (:data:`epgrpo.MAIN`'s token budget); "sft": one SFT optimizer
    step (:func:`epsft.sft_settings`' token budget). Out of memory is caught: ``oom``
    holds its message and ``bytes`` the peak reached before it."""
    import torch

    from . import epgrpo as P
    from . import epsft as F
    from . import train as T
    from .device import get_device, peak_memory_bytes, reset_peak_memory, sync
    from .fp32start import MODELS, load_chain, start_adapter
    from .lora import ATTENTION_MLP, inject_lora, trainable_parameters
    from .rlrun import _free, is_oom, memory_label

    if kind not in ("rl", "sft"):
        raise ValueError(f"kind {kind!r}: rl or sft")
    s = F.sft_settings(quick) if kind == "sft" else P.QUICK if quick else P.MAIN
    device = get_device(device_name)
    tok, lm, _, _ = load_chain(MODELS[quick], [start_adapter(root, quick)], device,
                               torch.float32)
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=s.rank, alpha=s.alpha,
                          generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(trainable_parameters(lm), lr=s.lr)
    g = torch.Generator().manual_seed(seed)
    enc = T.Encoded([], [], [], [])
    for _ in range(rows):
        enc.ids.append(torch.randint(0, len(tok), (cap,), generator=g).tolist())
        mask = [False] * (cap - scored) + [True] * scored
        enc.masks.append(mask)
        enc.lengths.append(cap)
        enc.scored.append(scored)
    adv = torch.randn(rows, generator=g).tolist()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    reset_peak_memory(device)
    sync(device)
    t0 = time.perf_counter()
    oom = None
    restore = (torch.are_deterministic_algorithms_enabled(),
               torch.is_deterministic_algorithms_warn_only_enabled())
    try:
        if kind == "sft":
            mbs = T.micro_batches(list(range(rows)), enc.lengths, s.token_budget)
            T.accumulate_or_relax(lm, opt, enc, mbs, sum(enc.scored), pad, device,
                                  "the SFT memory probe")
            opt.step()
        else:
            P.update_or_relax(lm, wrapped, opt, enc, adv, s, pad, device, "the memory probe")
    except RuntimeError as e:
        if not is_oom(e):
            raise
        oom = str(e).strip().split("\n")[0][:200]
    finally:
        torch.use_deterministic_algorithms(restore[0], warn_only=restore[1])
    sync(device)
    out = {"rows": rows, "tokens": cap, "scored": scored, "seconds": time.perf_counter() - t0,
           "bytes": peak_memory_bytes(device), "token_budget": s.token_budget,
           "measure": memory_label(device.type), "oom": oom, "kind": kind}
    lm = opt = wrapped = None  # noqa: F841
    _free(device)
    return out


# -- the run ------------------------------------------------------------------------------------


class Clock:
    """s/step and whether a part fits before the deadline (post 10's
    :class:`milestone1.Clock`): the p95 of the fp32 steps measured so far; before any,
    ``estimate`` (:func:`step_estimate`); with neither, :data:`PRIOR_S_PER_STEP`."""

    def __init__(self, deadline: float | None, estimate: float | None = None,
                 estimate_why: str = ""):
        self.deadline = deadline
        self.step_s: list[float] = []
        self.estimate = estimate
        self.estimate_why = estimate_why

    def basis(self) -> tuple[float, str]:
        """(s/step, which it is). Pure."""
        if self.step_s:
            return (S.quantile(self.step_s, 0.95),
                    f"measured: p95 of {len(self.step_s)} fp32 steps")
        if self.estimate is not None:
            return self.estimate, "estimate: " + self.estimate_why
        return PRIOR_S_PER_STEP, ("prior (no measurement" + (
            f": {self.estimate_why})" if self.estimate_why else ")"))

    def s_per_step(self) -> float:
        return self.basis()[0]

    def fits(self, steps: int, extra_s: float = FIT_EXTRA_S) -> bool:
        if self.deadline is None:
            return True
        return time.time() + steps * self.s_per_step() * FITS_MARGIN + extra_s < self.deadline

    def check(self, steps: int, extra_s: float = FIT_EXTRA_S) -> tuple[bool, str]:
        """(fits, the line printed: the sum, the verdict, the s/step's source), from one
        reading of the clock."""
        sps, src = self.basis()
        ok = self.fits(steps, extra_s)
        verdict = "no deadline" if self.deadline is None else "fits" if ok else "does not fit"
        return ok, (f"{steps} steps x {sps:.0f} s/step x {FITS_MARGIN:g} + "
                    f"{extra_s / 60:.0f} min: {verdict}; {src}")

    def line(self, steps: int, extra_s: float = FIT_EXTRA_S) -> str:
        return self.check(steps, extra_s)[1]


def run(root: Path, quick: bool, device_name: str | None = None, batch_size: int | None = None,
        deadline: float | None = None, resume_from: Path | None = None) -> int:
    """Milestone 1 (module doc). 0 done; 1 stopped, back to the author (item (0) failed; in
    main mode, an lr or epoch reading is missing or no lr passed G3; no successes for
    the mini SFT); 143 after SIGTERM (what was measured is kept). Main mode is refused
    off CUDA (item (0) can't run there)."""
    import signal

    from .milestone0 import Stopped, _Sigterm
    from .report import Report

    why = main_mode_refusal(quick, _device_type(device_name))
    if why:
        sys.exit(why)

    term = _Sigterm()
    try:
        old = signal.signal(signal.SIGTERM, term)
    except ValueError:
        old = None
    rec: dict = {"quick": quick, "parts": {}, "stopped": None}
    ctx: dict = {}  # what an out-of-memory stop prints (set by _milestone as it goes)
    rep = Report("tinytools milestone11" + (" --quick" if quick else ""),
                 out=root / "outputs" / f"{capture_name(quick)}.txt")
    code = 1
    try:
        code = _milestone(root, quick, device_name, batch_size, deadline, rep, rec, term,
                          ctx, resume_from)
    except RuntimeError as e:
        from .rlrun import is_oom

        if not is_oom(e):
            raise
        _oom_stop(rep, rec, str(e), device_name, ctx)
        code = 1
    except Stopped:
        part = rec.get("current", "?")
        rec["parts"][part] = "stopped by SIGTERM"
        rec["stopped"] = f"SIGTERM during {part}"
        rep.section("Stopped by SIGTERM")
        rep.kv("during", part, wrap=True)
        code = 128 + signal.SIGTERM
    finally:
        try:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        except ValueError:
            pass
        rec.pop("current", None)
        _write(root, quick, rec)
        rep.close()
        if old is not None:
            try:
                signal.signal(signal.SIGTERM, old)
            except ValueError:
                pass
    return code


def _oom_stop(rep, rec: dict, msg: str, device_name, ctx: dict) -> None:
    """Out of memory past the preflight: the record names the item and the peak, the
    capture says so, back to the author (the caller returns 1)."""
    from .device import get_device, peak_memory_bytes
    from .rlrun import _free, memory_label

    device = get_device(device_name)
    peak = peak_memory_bytes(device)
    part = rec.get("current", "?")
    first = msg.strip().split("\n")[0][:200]
    rec["parts"][part] = {"status": "out of memory", "error": first, "peak_bytes": peak,
                          "settings": ctx.get("settings")}
    rec["stopped"] = f"out of memory during {part}"
    _free(device)
    rep.section("Stopped: out of memory")
    rep.kv("during", part, wrap=True)
    rep.kv("error", first, wrap=True)
    rep.kv(memory_label(device.type), "n/a" if peak is None else f"{peak / 2**30:.1f} GiB")
    if ctx.get("settings"):
        rep.kv("settings", ctx["settings"], wrap=True)
    rep.kv("Milestone 1", "stops here, back to the author: what was measured is kept in the "
           "record", wrap=True)


def _write(root: Path, quick: bool, rec: dict) -> None:
    from . import train as T

    T.write_json(root / "outputs" / f"{capture_name(quick)}.json", rec)


def _rel(p: Path) -> str:
    return "/".join(p.parts[p.parts.index("outputs"):]) if "outputs" in p.parts else str(p)


def _milestone(root: Path, quick: bool, device_name, batch_size, deadline, rep, rec,
               term, ctx: dict | None = None, resume_from: Path | None = None) -> int:
    from . import epgrpo as P
    from . import epsft as F
    from . import gaterun as GR
    from . import idtasks as IT
    from . import workflows as wf
    from .device import device_label, get_device
    from .fp32start import MODELS, start_adapter

    z = sizes(quick)
    t = trees(quick)
    base = root / "outputs" / ("m1-quick" if quick else "m1")
    gate_dir = base / "gates"
    base.mkdir(parents=True, exist_ok=True)
    device = get_device(device_name)
    clock = Clock(deadline)
    timed: dict[Path, int] = {}  # step records already in clock.step_s, per run directory
    start = start_adapter(root, quick)
    s0 = P.QUICK if quick else P.MAIN
    s_run = replace(s0, **{k: z[k] for k in ("group", "tasks") if z[k] is not None})
    ctx = {} if ctx is None else ctx
    ctx["settings"] = oom_settings(s_run, batch_size)
    t_all = time.perf_counter()

    def part(name: str) -> None:
        from .milestone0 import Stopped

        _write(root, quick, rec)
        if term.requested:
            raise Stopped()
        rec["current"] = name
        progress_note(name)

    def progress_note(name):
        from . import progress
        progress.status(f"Milestone 1: {name}")

    def done(status="done", **extra) -> None:
        rec["parts"][rec["current"]] = {"status": status, **extra}
        _write(root, quick, rec)

    def armed(fn, *a, **k):
        """A model call: SIGTERM inside it stops Milestone 1; a sub-run's refusal
        (SystemExit) comes back as its message."""
        with term.raising():
            try:
                return fn(*a, **k)
            except SystemExit as e:
                return e.code if isinstance(e.code, int) else str(e.code)

    def ep(arm, tag, steps, lr, **kw):
        over = {"steps": steps, "lr": lr} | {k: z[k] for k in ("group", "tasks")
                                             if z[k] is not None}
        code = armed(P.run_epgrpo, root, quick, SEED, arm, over, batch_size, device_name,
                     tag=tag, tree=t["grpo"], save_at=(), skip_done=True,
                     out_capture=base / f"ep-grpo-{arm}-{tag}.txt", deadline=deadline, **kw)
        d = P.out_dir(root, quick, t["grpo"]) / P.label_of(arm, SEED, quick,
                                                           P.label_tag(tag, kw.get("l_only",
                                                                                   False)))
        recs = F.read_jsonl(d / "steps.jsonl") if (d / "steps.jsonl").exists() else []
        if kw.get("dtype", "float32") == "float32":
            clock.step_s += untimed_steps(recs, timed, d)
        return code, d, recs

    rep.header()
    rep.section("Setup")
    rep.kv("model", MODELS[quick])
    rep.kv("device", device_label(device))
    rep.kv("runs", _rel(base) + f"; trees {', '.join(v for v in t.values())}", wrap=True)
    rep.kv("seed", f"{SEED} (the schedule's, the LoRA's, the sampling's)", wrap=True)
    rep.kv("sizes", ", ".join(f"{k} {v}" for k, v in z.items()), wrap=True)
    rep.kv("deadline", "none" if deadline is None else
           time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(deadline)))
    if quick:
        rep.note("Quick mode: 0.5B and its smoke warm-up, every size shrunk: a pipeline "
                 "check of every item, not a reading.", wrap=True)
    reused: dict[str, str] = {}
    if resume_from is not None:
        reused = copy_resume(Path(resume_from) / "outputs", root, quick)
        rec["resumed_from"] = {"run": str(resume_from), "files": reused}
        rep.kv("resumed from", f"{resume_from}: {len(reused)} files of items (1)-(3) "
               "copied in (sha256 in the json)", wrap=True)
        rep.note("Resume: items (0) and (0b) run again on this instance; (1) reads the "
                 "copied gate episodes instead of sampling, (3) skips each finished lr run "
                 "(run.json) and reads its copied G3 episodes; (2), the gate report and "
                 "every table are computed again from them.", wrap=True)

    # (0) ------------------------------------------------------------------------------------
    part("(0) item (0): the fp32 merge on CUDA")
    rep.section("(0) Item (0): the fp32 merge against the exact merge")
    if device.type != "cuda":
        rep.note(f"Skipped on {device.type}: item (0) reads the CUDA fp32 merge (CUDA "
                 "only). On Lambda it runs first and Milestone 1 stops if it fails.",
                 wrap=True)
        done("skipped (not CUDA)")
    else:
        from .fp32start import run_logprob_check

        ref = root / "outputs" / ("logprob-ref-quick.json" if quick else "logprob-ref.json")
        code = armed(run_logprob_check, root, quick, ref, device_name)
        rep.kv("logprob-check", f"exit {code}: " + {0: "PASS", 1: "FAIL", 2: "refused"}
               .get(code, str(code)))
        rep.kv("capture", f"outputs/{ref.stem.replace('logprob-ref', 'logprob-check')}"
               "-cuda.txt", wrap=True)
        if code != 0:
            rep.kv("Milestone 1", "stops here: item (0) did not pass; the plan goes back "
                   "to the author", wrap=True)
            done(f"failed (exit {code})")
            return 1
        done("pass")

    # (0b) -----------------------------------------------------------------------------------
    part("(0b) preflight: one worst-case update")
    rep.section("(0b) Preflight: one fp32 update at the worst case")
    pf_rows = z["probe_rows"] or s_run.episodes
    pf_scored = min(s0.context_cap - 1, s0.max_turns * s0.turn_tokens)
    pf_settings = oom_settings(s_run, batch_size, pf_rows)
    pf = armed(memory_at_cap, root, quick, device_name, pf_rows, s0.context_cap, pf_scored)
    rep.kv("settings", pf_settings + f", {pf_scored} tokens scored each", wrap=True)
    if isinstance(pf, dict):
        rep.kv(pf["measure"], ("n/a" if pf["bytes"] is None else
                               f"{pf['bytes'] / 2**30:.1f} GiB")
               + (" when it ran out" if pf["oom"] else ""), wrap=True)
        rep.kv("update", ("out of memory: " + pf["oom"]) if pf["oom"] else
               f"{pf['seconds']:.0f} s (one update, every row at the cap)", wrap=True)
    else:
        rep.kv("preflight", f"did not run ({pf})", wrap=True)
    pf_rec = pf if isinstance(pf, dict) else {"error": str(pf)}
    pf_update = pf["seconds"] if isinstance(pf, dict) and not pf["oom"] else None
    why0 = preflight_stop(quick, pf)
    if why0:
        rep.kv("Milestone 1", f"stops here, back to the author: {why0}; before any long item "
               "runs", wrap=True)
        done("stopped", why=why0, settings=pf_settings, **pf_rec)
        return 1
    if quick and isinstance(pf, dict) and pf["oom"]:
        rep.note("Quick mode goes on; main mode stops here and goes back to the author.",
                 wrap=True)
    # the SFT step at the worst case: a full step of rows, every row at the cap
    s_sft = F.sft_settings(quick)
    sf_settings = (f"{s_sft.batch_rows} rows a step at the {s0.context_cap} context cap, "
                   f"token budget {s_sft.token_budget} ({s_sft.token_budget // s0.context_cap}"
                   f" rows a micro-batch at the cap), LoRA rank {s_sft.rank}, fp32, "
                   f"{pf_scored} tokens scored each")
    sf = armed(memory_at_cap, root, quick, device_name, s_sft.batch_rows, s0.context_cap,
               pf_scored, kind="sft")
    rep.kv("SFT step settings", sf_settings, wrap=True)
    if isinstance(sf, dict):
        rep.kv(f"SFT {sf['measure']}", ("n/a" if sf["bytes"] is None else
                                        f"{sf['bytes'] / 2**30:.1f} GiB")
               + (" when it ran out" if sf["oom"] else ""), wrap=True)
        rep.kv("SFT step", ("out of memory: " + sf["oom"]) if sf["oom"] else
               f"{sf['seconds']:.0f} s (one optimizer step, every row at the cap)",
               wrap=True)
    else:
        rep.kv("SFT step", f"did not run ({sf})", wrap=True)
    sf_rec = sf if isinstance(sf, dict) else {"error": str(sf)}
    why_sft = preflight_stop(quick, sf)
    if why_sft:
        why_sft = why_sft.replace("the preflight", "the preflight's SFT step")
        rep.kv("Milestone 1", f"stops here, back to the author: {why_sft}; before any long item "
               "runs", wrap=True)
        done("stopped", why=why_sft, settings=pf_settings, sft_settings=sf_settings,
             sft=sf_rec, **pf_rec)
        return 1
    if quick and isinstance(sf, dict) and sf["oom"]:
        rep.note("Quick mode goes on; main mode stops here and goes back to the author.",
                 wrap=True)
    rep.note("A safety check before the hours of items: the largest step's update (RL and "
             "SFT), fresh LoRA on the fp32 start. Item (5) measures its own probe later.",
             wrap=True)
    done("done", settings=pf_settings, sft_settings=sf_settings, sft=sf_rec, **pf_rec)

    # (1) ------------------------------------------------------------------------------------
    part("(1) G1 and G2 on the gate set")
    rep.section("(1) G1 and G2 re-read (gate set, fp32 start)")
    splits = wf.generate(wf.DEFAULT_SEED)
    _, gate = G.gate_set(splits)
    by_id = {x["id"]: x for x in gate}
    gate_timing: list[dict] = []
    reuse_gates = any(k.startswith(f"{base.name}/gates/") and k.endswith("-episodes.jsonl")
                      for k in reused)
    if reuse_gates:
        code = code_cold = "reused"
    else:
        code = armed(GR.run_gate, root, quick, tuple(G.STARTS), device_name, z["samples"],
                     GR.TURN_TOKENS, batch_size, start, z["gate_first"], False,
                     out_dir=gate_dir, keep_segments=True, timing=gate_timing)
        code_cold = armed(GR.run_gate, root, quick, (G.L,), device_name, z["samples"],
                          GR.TURN_TOKENS, batch_size, None, z["gate_first"], False,
                          out_dir=gate_dir, kinds=F5_KINDS)
    files = sorted(gate_dir.glob("gate-*-episodes.jsonl"))
    gcode = armed(GR.run_gate_report, root, quick, [str(p) for p in files],
                  base / "gate-report.txt")
    rep.kv("start's gate run", f"exit {code}; cold model from L on F5: exit {code_cold}"
           if not reuse_gates else "reused: the resumed run's gate episodes (not sampled "
           "again)", wrap=True)
    rep.kv("gate report", f"exit {gcode}: {_rel(base / 'gate-report.txt')}", wrap=True)
    for p in files:
        rep.kv("  episodes", _rel(p), wrap=True)
    rep.note("G1 and G2 read the sampled episodes (G = 8, T = 1, the gate's settings); "
             "the gate report prints every line, the memorised-look-up row beside, and "
             "the branches. The CUDA reading decides (critique v05 M4).", wrap=True)
    start_rows_all = [r for p in files if "-cold" not in p.name and _is_start(p)
                      for r in F.read_jsonl(p)]
    per_ep, rate_why = gen_rate(gate_timing, s0.turn_tokens, s0.context_cap)
    est = step_estimate(per_ep, s_run.episodes, pf_update)
    est_why = (f"generation {per_ep:.2f} s/episode ({rate_why}) x {s_run.episodes} "
               f"episodes + the preflight's update {pf_update:.0f} s"
               if est is not None else rate_why if per_ep is None
               else "the preflight's update was not measured")
    clock.estimate, clock.estimate_why = est, est_why
    rep.kv("generation, start", "-" if per_ep is None else
           f"{per_ep:.2f} s an episode ({rate_why})", wrap=True)
    rep.kv("s/step estimate", (f"{est:.0f} s: the fit checks use it" if est is not None
                               else f"none: the fit checks use the {PRIOR_S_PER_STEP:.0f} s "
                               "prior") + " until a step is measured", wrap=True)
    done("done", gate=code, cold=code_cold, report=gcode, gen_per_episode=per_ep,
         gen_rate_from=rate_why, step_estimate=est, step_estimate_from=est_why)

    # (2) ------------------------------------------------------------------------------------
    part("(2) yield")
    rep.section("(2) Filter-and-imitate yield (from (1))")
    seg_rows = [r for r in start_rows_all if "segments" in r]
    ys = yield_input(seg_rows, by_id)
    if ys:
        rep.table(["start", "episodes", "wins", "distinct", "won grp", "per task"],
                  F.yield_rows(ys, z["samples"]))
    rep.note("From (1)'s sampled episodes of the start: distinct successes per start "
             "state (distinct: the task and identical assistant ids); per task: of tasks "
             "with one.", wrap=True)
    wins = F.success_rows(ys, 1)
    done("done", episodes=len(ys), distinct=len(wins))

    # (3) ------------------------------------------------------------------------------------
    part("(3) lr and G3")
    rep.section(f"(3) lr: {z['lr_steps']} steps each, then G3")
    g3_items = G.first_per_kind(gate, z["g3_per_kind"])
    g3_ids = sorted(x["id"] for x in g3_items)
    start_r = [r for r in ys if r["start"] == G.R and r["id"] in set(g3_ids)
               and r["sample"] < z["g3_samples"]]  # the same turn seeds as the arm's
    lr_res, lr_why, fit3 = {}, {}, {}
    if reused:  # the resumed runs' measured steps set the fit checks' s/step
        for lr in LRS:
            d = P.out_dir(root, quick, t["grpo"]) / P.label_of("rl", SEED, quick, lr_tag(lr))
            if (d / "steps.jsonl").exists():
                clock.step_s += untimed_steps(F.read_jsonl(d / "steps.jsonl"), timed, d)
    for lr in LRS:
        ok, fit3[lr] = clock.check(z["lr_steps"])
        rep.kv(f"lr {lr:g} fit check", fit3[lr], wrap=True)
        if not ok:
            lr_why[lr] = "not started: it can't finish before the deadline"
            rep.kv(f"lr {lr:g}", lr_why[lr], wrap=True)
            continue
        code, d, recs = ep("rl", lr_tag(lr), z["lr_steps"], lr)
        if not (d / "adapter.safetensors").exists():
            lr_why[lr] = f"no adapter (exit {code})"
            rep.kv(f"lr {lr:g}", lr_why[lr])
            continue
        g3_path = base / f"g3-{lr_tag(lr)}.jsonl"
        if f"{base.name}/{g3_path.name}" in reused:
            got = (F.read_jsonl(g3_path), None)
            rep.kv(f"lr {lr:g} G3", f"reused: {_rel(g3_path)} (the resumed run's)",
                   wrap=True)
        else:
            got = armed(score_chain, root, quick, _chain(d), g3_items, G.R,
                        samples=z["g3_samples"], temperature=GR.TEMPERATURE,
                        turn_tokens=GR.TURN_TOKENS, device_name=device_name,
                        batch_size=batch_size, label=f"G3 {lr_tag(lr)}", seed=GR.SEED)
        if not isinstance(got, tuple):
            lr_why[lr] = f"G3 not scored ({got})"
            rep.kv(f"lr {lr:g}", lr_why[lr], wrap=True)
            continue
        rows, _ = got
        _save(base / f"g3-{lr_tag(lr)}.jsonl", rows)
        g = X.g3(rows, start_r, g3_ids)
        act = _act_after(rows, by_id)
        lr_res[lr] = (g, sum(r["success"] for r in rows), act, d, recs)
    if lr_res:
        rep.table(["lr", "steps", "reward 1st", "last", "G3 arm", "start", "diff",
                   "95% interval", "pass", "act|res"],
                  [[f"{lr:g}", len(recs), f"{recs[0]['reward']:.3f}" if recs else "-",
                    f"{recs[-1]['reward']:.3f}" if recs else "-", f"{g.arm:.1f}",
                    f"{g.start:.1f}", f"{g.diff:+.1f}", f"[{g.lo:+.1f}, {g.hi:+.1f}]",
                    "yes" if g.passed else "no", act]
                   for lr, (g, _, act, _, recs) in lr_res.items()])
    rep.note(f"G3: from-the-request sampled success (points) on the first "
             f"{z['g3_per_kind']} gate tasks per kind ({len(g3_ids)}), G = "
             f"{z['g3_samples']}, minus the start's on the same tasks and turn seeds ((1)'s R "
             "episodes), paired by task, bootstrap 10,000: passes when the 95% lower "
             "bound is above 0. act|res: the act tool right after the first look-up's "
             "result.", wrap=True)
    stop = lr_stop(lr_why, set(lr_res))
    if stop and not quick:
        rep.kv("Milestone 1", f"stops here, back to the author: the lr pick needs both lrs run "
               f"and scored ({stop})", wrap=True)
        done("stopped", why=stop, fit_checks={str(k): v for k, v in fit3.items()})
        return 1
    if stop:
        rep.note(f"Quick mode goes on without both lr readings ({stop}); main mode stops "
                 "here and goes back to the author.", wrap=True)
    chosen, why = X.lr_forward({lr: v[0].passed for lr, v in lr_res.items()},
                               {lr: v[1] for lr, v in lr_res.items()}, LR_DEFAULT)
    if chosen is None and quick and lr_res:
        chosen, why = LR_DEFAULT, why + f" (quick mode goes on with {LR_DEFAULT:g})"
    rep.kv("lr forward", why, wrap=True)
    done("done", chosen=chosen, why=why, g3={str(lr): [v[0].diff, v[0].lo, v[0].hi]
                                             for lr, v in lr_res.items()},
         fit_checks={str(k): v for k, v in fit3.items()})
    if chosen is None:
        rep.kv("Milestone 1", "stops here: no lr passes G3; back to the author before the "
               "pre-registration", wrap=True)
        return 1
    chosen_dir = lr_res[chosen][3]

    # (4) ------------------------------------------------------------------------------------
    part("(4) SFT epochs")
    rep.section("(4) SFT epochs: a mini SFT-success at 1 and 3 epochs, scored on dev")
    source = "(1)'s distinct successes of the start (gate set)"
    if not wins and not quick:
        why4 = epochs_stop(len(wins), {}, {})
        rep.kv("Milestone 1", f"stops here, back to the author: {why4}; the epochs pick and the "
               "SFT->RL handover need the author's call", wrap=True)
        done("stopped", why=why4)
        return 1
    if not wins and quick:
        from .epsft import oracle_episodes
        from .train import load_tokenizer

        tok = load_tokenizer(MODELS[quick])
        wins = oracle_episodes(tok, [(x["id"], G.R) for x in g3_items], by_id,
                               turn_tokens=GR.TURN_TOKENS)
        source = "the oracle's episodes of the G3 tasks from R (quick stand-in: no wins)"
        rep.note("Quick mode: (1) had no successes, so the mini SFT trains on the "
                 "oracle's episodes of the G3 tasks from R, a pipeline stand-in.", wrap=True)
    dev_raw = [x for x in splits["dev"] if x["kind"] in IT.KINDS]
    from .epscore import limit_per_kind

    dev = [IT.convert(x, wf.DEFAULT_SEED) for x in limit_per_kind(dev_raw, z["dev_per_kind"])]
    sft_dirs, ep_res, ep_why = {}, {}, {}
    for e in EPOCHS:
        label = F.sft_label("success", SEED, quick, "E", f"m1-e{e}")
        code = armed(F.train_rows, root, quick, wins, label, SEED, "success", "E",
                     {"rows": source, "epochs": str(e)}, epochs=e, lr=MINI_LR,
                     device_name=device_name, tree=t["sft"],
                     out_capture=base / f"ep-sft-e{e}.txt", skip_done=True,
                     title="milestone11 mini SFT")
        d = F.out_dir(root, quick, t["sft"]) / label
        sft_dirs[e] = d
        if not (d / "adapter.safetensors").exists():
            ep_why[e] = f"no adapter (exit {code})"
            rep.kv(f"{e} epoch(s)", ep_why[e], wrap=True)
            continue
        got = armed(score_chain, root, quick, [start, d / "adapter.safetensors"], dev,
                    G.R, samples=1, temperature=0.0, turn_tokens=s0.turn_tokens,
                    device_name=device_name, batch_size=batch_size,
                    label=f"dev e{e}")
        if not isinstance(got, tuple):
            ep_why[e] = f"dev not scored ({got})"
            rep.kv(f"{e} epoch(s)", ep_why[e], wrap=True)
            continue
        rows, _ = got
        _save(base / f"dev-e{e}.jsonl", rows)
        ep_res[e] = sum(r["success"] for r in rows)
    rep.kv("rows", f"{len(wins)}: {source}", wrap=True)
    rep.table(["epochs", "dev successes", "of"], [[e, n, len(dev)] for e, n in ep_res.items()])
    stop4 = epochs_stop(len(wins), ep_res, ep_why)
    if stop4 and not quick:
        rep.kv("Milestone 1", f"stops here, back to the author: the epochs pick needs both "
               f"epoch counts trained and scored ({stop4})", wrap=True)
        done("stopped", why=stop4, dev=ep_res)
        return 1
    if len(ep_res) == 2:
        e_pick, e_why = X.tie_pick(ep_res, EPOCH_DEFAULT, unit="dev tasks")
    else:
        e_pick, e_why = EPOCH_DEFAULT, (f"quick mode goes on with the default ({stop4}); "
                                        "main mode stops here and goes back to the author")
    rep.kv("epochs forward", e_why, wrap=True)
    rep.note("Dev is where dose 3 was picked: its numbers decide the epochs and are never "
             "quoted as results (critique v05 M5). Greedy, from the request.", wrap=True)
    done("done", epochs=e_pick, dev=ep_res)

    # (5) ------------------------------------------------------------------------------------
    part("(5) throughput and memory")
    rep.section("(5) Throughput and memory (fp32)")
    all_recs = [r for v in lr_res.values() for r in v[4]]
    tm = timing_summary(all_recs)
    if tm:
        rep.kv("s/step", f"median {tm['median']:.1f}, p95 {tm['p95']:.1f} ({tm['steps']} "
               "steps, both lrs)", wrap=True)
        rep.kv("  split (median)", f"generation {tm['gen']:.1f} s (sampler "
               f"{tm['sampler']:.1f}, tools and checker {tm['env']:.1f}), update "
               f"{tm['update']:.1f} s", wrap=True)
    from .epgrpo import sum_shapes

    shp = sum_shapes(all_recs)
    rep.table(["start", "episodes", "gen s/ep", "turns/ep"],
              [[k, v["episodes"], f"{v['gen_seconds'] / v['episodes']:.2f}",
                f"{v['gen_turns'] / v['episodes']:.1f}"] for k, v in shp.items()
               if v["episodes"]])
    mem = armed(memory_at_cap, root, quick, device_name, z["probe_rows"] or s0.episodes,
                s0.context_cap,
                min(s0.context_cap - 1, s0.max_turns * s0.turn_tokens))
    if isinstance(mem, dict):
        rep.kv(mem["measure"], "out of memory: " + mem["oom"] if mem["oom"] else
               "n/a" if mem["bytes"] is None else f"{mem['bytes'] / 2**30:.1f} GiB", wrap=True)
        rep.kv("  at", f"{mem['rows']} episodes x {mem['tokens']} tokens ({mem['scored']} "
               f"scored each), one update, {mem['seconds']:.0f} s", wrap=True)
    code, d16, r16 = ep("rl", "bf16timing", z["bf16_steps"], chosen, dtype="bfloat16")
    t16 = timing_summary(r16)
    if t16:
        rep.kv("bf16 path, timing only", f"median {t16['median']:.1f} s/step over "
               f"{t16['steps']} steps (never read)", wrap=True)
    done("done", fp32=tm, bf16=t16, memory=mem if isinstance(mem, dict) else str(mem))

    # (6) ------------------------------------------------------------------------------------
    part("(6) determinism and resume")
    rep.section("(6) Determinism and resume")
    _, da, ra = ep("rl", "det-a", z["det_steps"], chosen)
    _, db, rb = ep("rl", "det-b", z["det_steps"], chosen)
    c1, _, _ = ep("rl", "det-resume", z["det_steps"], chosen,
                  stop_after=z["resume_after"])
    c2, dr, rr = ep("rl", "det-resume", z["det_steps"], chosen)
    d_ab, d_ar = record_differences(ra, rb), record_differences(ra, rr)
    shas = adapter_shas({"twice (a)": da, "twice (b)": db, "resumed": dr})
    rep.kv("twice, same seed", "identical" if not d_ab else f"{len(d_ab)} differences: "
           + "; ".join(d_ab[:6]), wrap=True)
    rep.kv("stopped and resumed", f"exits {c1} then {c2}; " + (
        "identical to the straight run" if not d_ar else f"{len(d_ar)} differences: "
        + "; ".join(d_ar[:6])), wrap=True)
    rep.kv("final adapters (sha256)", sha_line(shas), wrap=True)
    rep.note(f"{z['det_steps']} steps each; every step record compared field by field, "
             "timings aside, and the three final adapters by their run.json "
             f"adapter_sha256. The resume run stopped after {z['resume_after']} step(s) as "
             "if its deadline came (exit 75) and the same command resumed it.", wrap=True)
    done("done", twice=d_ab, resumed=d_ar, adapters=shas)

    # (7) ------------------------------------------------------------------------------------
    part("(7) the shuffle control and (7b) L-only")
    rep.section("(7) The loop (shuffle control) and (7b) carry-over (L-only)")
    rows7, fit7 = [], {}
    for name, arm, kw in (("shuffle control", "control", {}),
                          ("L-only", "rl", {"l_only": True})):
        ok, fit7[name] = clock.check(z["contrast_steps"])
        rep.kv(f"{name} fit check", fit7[name], wrap=True)
        if not ok:
            rows7.append([name, "not started", "", "", "", ""])
            continue
        _, d, _ = ep(arm, "m1", z["contrast_steps"], chosen, **kw)
        if not (d / "adapter.safetensors").exists():
            rows7.append([name, "no adapter", "", "", "", ""])
            continue
        rows, _ = armed(score_chain, root, quick, _chain(d), g3_items, G.R,
                        samples=z["g3_samples"], temperature=GR.TEMPERATURE,
                        turn_tokens=GR.TURN_TOKENS, device_name=device_name,
                        batch_size=batch_size, label=f"G3 {name}", seed=GR.SEED)
        _save(base / f"g3-{arm}{'-lonly' if kw else ''}.jsonl", rows)
        g = X.g3(rows, start_r, g3_ids)
        rows7.append([name, f"{g.diff:+.1f}", f"[{g.lo:+.1f}, {g.hi:+.1f}]",
                      "yes" if g.passed else "no", _act_after(rows, by_id),
                      _act_after(start_r, by_id)])
    rep.table(["run", "- start", "95% interval", "lower > 0", "act|res", "start's"], rows7)
    rep.note("Scored as G3 at the chosen lr. The control's lower bound above 0 makes G3's "
             "reading 'the loop, not only the reward' (to the author before the "
             "pre-registration); L-only is carry-over, quoted with its interval, never a "
             "gate.", wrap=True)
    done("done", rows=rows7, fit_checks=fit7)

    # (8) ------------------------------------------------------------------------------------
    part("(8) the SFT->RL handover")
    rep.section("(8) The SFT->RL handover")
    mini = sft_dirs.get(e_pick, Path("-")) / "adapter.safetensors"
    if mini.exists():
        code, d, recs = ep("sftrl", "m1", z["handover_steps"], chosen,
                           extra_adapters=(mini,), sft_check=False)
        run8 = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
        rep.kv("exit", str(code))
        rep.kv("merged", " then ".join(Path(m["path"]).parent.name
                                       for m in run8.get("merged", [])) or "-", wrap=True)
        rep.kv("first schedule step", str(run8.get("first_step", "-")))
        if recs:
            rep.kv("step 1 KL", f"{recs[0]['kl']:.2e} (the new LoRA starts at the "
                   "merged model, its KL reference)", wrap=True)
        done("done", exit=code, steps=len(recs))
    else:
        rep.kv("handover", "no mini SFT adapter from (4)")
        done("no adapter")

    # (9) ------------------------------------------------------------------------------------
    part("(9) one scoring of a trained adapter")
    rep.section("(9) Scoring a trained adapter (ep-score's path)")
    from . import epscore as SC

    score_tag = lr_tag(chosen)
    code = armed(SC.run_score, root, quick, "rl", SEED, "E", limit=z["score_limit"],
                 batch_size=batch_size, device_name=device_name, tree=t["score"],
                 tag=score_tag, chain=_chain(chosen_dir),
                 out_capture=base / "ep-score.txt", skip_done=True, with_l=True)
    sj_path = SC.out_dir(root, quick, t["score"]) / SC.score_label("rl", SEED, quick, "E",
                                                                    score_tag) / "score.json"
    sj = json.loads(sj_path.read_text()) if sj_path.exists() else None
    s_scored = None
    if sj:
        n = sum(sj["tasks"].values())
        s_scored = sum(sj["seconds"].values()) / max(1, n)
        rep.kv("scored", ", ".join(f"{k}: {v} tasks" for k, v in sj["tasks"].items())
               + f"; {s_scored:.2f} s an episode (greedy)", wrap=True)
        rep.kv("held-out", "ID-keyed (D26 (a): H1 is H3's chain on a contact named in "
               "full)" if sj.get("heldout_mode") == "idkeyed" else
               f"played {sj.get('heldout_mode')!r}", wrap=True)
    rep.kv("exit", str(code))
    done("done", exit=code, s_per_episode=s_scored)

    # (10) -----------------------------------------------------------------------------------
    part("(10) masking check and a rendered F1 episode")
    rep.section("(10) Masking on real episodes, and one F1 episode")
    eps_rows = F.read_jsonl(chosen_dir / "episodes.jsonl") \
        if (chosen_dir / "episodes.jsonl").exists() else []
    mc = mask_check(eps_rows)
    rep.kv("episodes", f"{mc['episodes']} ({mc['prefilled_episodes']} with prefilled turns)")
    rep.table(["role", "tokens"], [[k, f"{v:,}"] for k, v in sorted(mc["tokens"].items())])
    rep.kv("scored tokens", f"{mc['scored']:,} (the assistant's)")
    rep.kv("scored outside assistant turns", f"{mc['wrong']} (must be 0)")
    f1 = next((r for r in eps_rows if r["kind"].startswith("F1")), None)
    if f1 is not None:
        from .epview import run_view

        view = base / f"episode-view-F1-{f1['id']}.txt"
        armed(run_view, root, file=chosen_dir / "episodes.jsonl", task=f1["id"],
              sample=f1["sample"], quick=quick, out_capture=view)
        rep.kv("rendered", _rel(view), wrap=True)
    else:
        rep.kv("rendered", "no F1 episode in the run")
    done("done", **{k: v for k, v in mc.items() if k != "tokens"})

    # (11) -----------------------------------------------------------------------------------
    part("(11) ep-report")
    rep.section("(11) ep-report on Milestone 1's runs")
    from .epreport import run_report

    tags = {"rl": score_tag, "control": "m1", "sftrl": "m1", "success": f"m1-e{e_pick}"}
    armed(run_report, root, quick, trees=t, seeds=(SEED,), tags=tags,
          out_capture=base / "ep-report.txt", title_extra=" (Milestone 1)", mini_sft=True)
    rep.kv("capture", _rel(base / "ep-report.txt"))
    done("done")

    # (12) -----------------------------------------------------------------------------------
    part("(12) steps and the floor")
    rep.section("(12) Steps for the cap, and the 70-step floor")
    every = [r for r in clock.step_s]
    if every and s_scored is not None:
        med, p95 = S.quantile(every, 0.5), S.quantile(every, 0.95)
        gen = tm.get("gen", med) if tm else med
        b = X.fit_steps(med, p95, gen, s_scored)
        rep.kv("fp32 s/step", f"median {med:.1f}, p95 {p95:.1f} ({len(every)} steps)")
        rep.kv("steps E", f"{b.steps} (3 seeds ${b.cost:.2f} of ${X.MAIN_CAP:.0f}, "
               f"{b.hours_per_seed:.1f} h a seed at the median x {X.SIZING:g})", wrap=True)
        rep.kv("70-step floor", "holds" if b.floor_holds else
               "FIRES: the author gets fp32's and option (a)'s prices before the "
               "pre-registration", wrap=True)
        rep.kv("max_hours a seed (p95)", f"{b.max_hours:.1f}")
        if t16:
            b16 = X.fit_steps(t16["median"], t16["p95"], t16["gen"], s_scored)
            rep.kv("bf16 path beside", f"{b16.steps} steps at the cap (median "
                   f"{t16['median']:.1f} s/step; timing only)", wrap=True)
        done("done", steps=b.steps, floor=b.floor_holds, cost=b.cost)
    else:
        rep.kv("steps", "not computed: no timed steps or no scoring")
        done("not computed")
    rep.kv("wall", f"{(time.perf_counter() - t_all) / 60:.1f} min")
    return 0


def _is_start(p: Path) -> bool:
    """A gate file of the start (any adapter), not the cold model's."""
    run = json.loads(p.open().readline())["run"]
    return run.get("adapter") is not None


def _chain(d: Path) -> list[Path]:
    run = json.loads((d / "run.json").read_text())
    return [*(Path(m["path"]) for m in run["merged"]), d / "adapter.safetensors"]


def _save(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _act_after(rows: list[dict], by_id: dict[str, dict]) -> str:
    """The act tool right after the first look-up's result, of episodes with one."""
    from . import episodes as E
    from . import idtasks as IT
    from .milestone11 import saved_turns

    a = b = 0
    for r in rows:
        t = by_id[r["id"]]
        saved, end = saved_turns(r)
        turns = E.replay(t, saved, end).turns
        m = IT.moves(t, turns, r.get("prefilled_turns", 0))
        if m.after_result is not None:
            b += 1
            a += m.after_result == IT.N_ACT
    return f"{a}/{b}" if b else "-"


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run(Path.cwd(), "--quick" in sys.argv))
