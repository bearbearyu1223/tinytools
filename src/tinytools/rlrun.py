"""Post 10's training runs: GRPO (the RL arm and the shuffle control) and SFT-same.

Commands (``cli.py`` wires them):

    grpo-check     no training: the starts' digests (A and B, seeds 1-3), the reward truth
                   table, the shuffle check, the prompt plan's mix, SFT-same's set (r3a-b)
    grpo-train     one GRPO run from a verified start: ``--arm rl`` or ``--arm control``
                   (rewards shuffled within each group); stage 2's switches ``--reward
                   partial``, ``--group 16 --prompts 8``, ``--beta 0``
    grpo-sft-same  SFT on exactly the prompts RL seed N drew, in its order: reads
                   RL seed N's run.json and takes its steps, P and mix from it,
                   refusing on any difference (start, train files, plan, logged prompts)

**One GRPO step**: the step's P prompts (:func:`grpo.plan_prompts`), G replies
each at T = 1 from the **live adapter** (the merged start + the new LoRA, through the
batched engine, ``engine.generate(keep_ids=True)``: the token ids and the log-probability
each was drawn with), each reply's reward (:func:`grpo.reward`), the control's shuffle,
the advantages, then ``inner_steps`` (1; 3 in the ``k3`` follow-up) gradient steps on the
whole batch. The update's
forward pass is right-padded prompt + reply, one explicit 4-D attention mask per
micro-batch (``train.attention_mask_4d``, as post 9's trainer), log-probs of the reply
tokens only (``-cross_entropy`` on their positions, float32). **The old log-probs are the
update's own forward, detached**, at the first inner step (post 8's ``grpo_update``), so
the ratio is exactly 1 there and the clip can't bind; r4a prints ratio min / max and the
clipped share to show it. How far the update's probabilities are from the ones the engine
sampled with (KV cache, left padding, the same weights) is logged separately as the
**sampler gap** (largest and mean |log-prob difference| per step): that is the
off-policy-ness the ratio does not see (sources check, "ratio is 1"). With more than one
inner step the record also keeps every inner step's terms (``inner``: KL, loss, ratio
min / max, clipped share; K = 1 records have no such field) and r4a prints inner steps 2
to K, where the ratio is no longer 1 by construction.

**The reference** is the merged start: every new adapter's scaling set to 0 (``base(x) +
0``), so no second copy of the weights. Its log-probs are computed under ``no_grad``
before the update.

**Seeds.** Run seed N: SFT start seed N; the new LoRA's A from a CPU generator seeded N
(``lora.inject_lora``); the prompt plan from N; sampling seed N, each reply's draws from
(N, ``"<step>:<slot>:<task id>"``, sample number) (``engine.row_seed``); the control's
shuffle from N and the step. RL N and control N share all of it, so their first step's
replies are identical and they differ only in the shuffle.

**What a run writes** (``outputs/grpo/<label>/``, ``outputs/grpo-quick/`` with
``--quick``): ``steps.jsonl`` (one r4a record per step, with ``prompt_ids``: each slot's
prompt token ids as the update read them), ``rollouts.jsonl`` (every reply: step, slot,
task, sample, text, tokens, how it ended, reward, the reward used, advantage, and ``ids``:
the reply's token ids as the update read them; post 12's sharpening reads these T = 1
samples, ``grpo-kl32`` the ids), ``adapter.safetensors`` (the new LoRA, unmerged),
``run.json`` (settings, start check, plan digest, the start's dtype and the digest of its
merged weights, timings) written last; and the capture ``outputs/grpo-train-<label>.txt``
(quick labels start ``quick-``). A run directory
with a trace (``steps.jsonl`` or ``rollouts.jsonl``) but no ``run.json`` is a dead run:
a rerun refuses rather than overwrite it (:func:`refuse_rerun`).
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from . import grpo as G
from . import onetool_tasks as ot
from . import tasks
from . import train as T

ARMS = ("rl", "control")
LOG_EVERY = 10  # r4a: one table row per 10 steps (quick mode: every step)
TRAIN_FILES = {"train.jsonl": ot.POST9_SHA256["train"],
               "onetool-train.jsonl": "bc4289c6b3b26635"}  # tests/test_onetool_tasks.py's pin


def out_dir(root: Path, quick: bool) -> Path:
    return root / "outputs" / ("grpo-quick" if quick else "grpo")


def run_label(start: str, arm: str, seed: int, ablation: str = "") -> str:
    return f"{start}-{arm}" + (f"-{ablation}" if ablation else "") + f"-seed{seed}"


def capture(root: Path, kind: str, label: str) -> Path:
    """``outputs/<kind>-<label>.txt`` (a quick run's label starts ``quick-``)."""
    return root / "outputs" / f"{kind}-{label}.txt"


def tree_capture(root: Path, tree: str, quick: bool, kind: str, label: str) -> Path:
    """A run's capture: :func:`capture` for the grpo tree; inside the tree otherwise
    (``outputs/<tree>[-quick]/<kind>-<label>.txt``), so a run in another tree (``--tree``,
    e.g. the quick K = 3 comparison's) never rewrites the grpo tree's captures."""
    if tree == "grpo":
        return capture(root, kind, label)
    return tree_dir(root, tree, quick) / f"{kind}-{label}.txt"


def refuse_rerun(out: Path, done: str, traces: tuple[str, ...]) -> str | None:
    """Why a run may not start in ``out`` (None: it may): a finished run (``done`` there),
    or a dead one (a trace file there without ``done``), whose trace a rerun would
    overwrite."""
    if (out / done).exists():
        return f"{out} already holds a finished run; move it aside to run again"
    left = [t for t in traces if (out / t).exists()]
    if left:
        return (f"{out} holds {', '.join(left)} but no {done}: a run that did not finish. "
                f"Move the directory aside (its trace is the only record) to run again")
    return None


GRPO_TRACES = ("steps.jsonl", "rollouts.jsonl")
SFT_TRACES = (".losses.jsonl.tmp", "losses.jsonl", "adapter.safetensors")


def memory_label(device_type: str) -> str:
    """What :func:`device.peak_memory_bytes` measures on this backend (r4a's label)."""
    return {"cuda": "peak memory (allocated)",
            "mps": "memory (MPS: current, at the end)"}.get(device_type, "memory")


# -- the train tasks --------------------------------------------------------------------------


def load_pools(root: Path) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Train tasks by kind (post 9's train and the one-tool train; sorted by id), and each
    file's sha256, checked against its pin (refused on a mismatch: the RL set is fixed)."""
    d = root / "data" / "tasks"
    pools: dict[str, list[dict]] = {k: [] for k in G.ALL_KINDS}
    shas = {}
    for name, pin in TRAIN_FILES.items():
        p = d / name
        if not p.exists():
            sys.exit(f"{p} is missing: run `tinytools tasks` and `tinytools tasks --onetool`")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if not sha.startswith(pin):
            sys.exit(f"{p}: sha256 {sha[:16]}..., pinned {pin[:16]}...: not the pre-registered set")
        shas[name] = sha
        for line in p.read_text(encoding="utf-8").split("\n"):
            if line:
                t = json.loads(line)
                G.call_expected(t)  # kind and reference agree, or this raises
                pools[t["kind"]].append(t)
    for k in pools:
        pools[k].sort(key=lambda t: t["id"])
    return pools, shas


def plan_digest(plan: list[list[tuple[str, int]]], pools: dict[str, list[dict]]) -> str:
    """sha256 of the plan's task ids in order (one line per step): RL, control and
    SFT-same of one seed must agree on it."""
    text = "\n".join(" ".join(pools[k][i]["id"] for k, i in step) for step in plan)
    return hashlib.sha256(text.encode()).hexdigest()


# -- the model ----------------------------------------------------------------------------------


@contextmanager
def adapters_off(wrapped: dict):
    """The reference: every new adapter's update scaled by 0 (post 8's ``adapters_off``)."""
    saved = {n: m.scaling for n, m in wrapped.items()}
    for m in wrapped.values():
        m.scaling = 0.0
    try:
        yield
    finally:
        for n, m in wrapped.items():
            m.scaling = saved[n]


def _collate(prompts: list[list[int]], replies: list[list[int]], rows: list[int], pad: int,
             device):
    """Right-padded prompt + reply ids, the 4-D mask, and which positions predict a reply
    token: ``keep[r, t]`` is true when token t + 1 of row r is a reply token."""
    import torch

    lengths = [len(prompts[i]) + len(replies[i]) for i in rows]
    width = max(lengths)
    ids = torch.full((len(rows), width), pad, dtype=torch.int64)
    keep = torch.zeros((len(rows), width - 1), dtype=torch.bool)
    for k, i in enumerate(rows):
        seq = prompts[i] + replies[i]
        ids[k, :len(seq)] = torch.tensor(seq, dtype=torch.int64)
        keep[k, len(prompts[i]) - 1:len(seq) - 1] = True
    attn = T.attention_mask_4d(lengths, width)
    return ids.to(device), attn.to(device), keep.to(device)  # move only (the MPS bug)


def reply_logprobs(model, ids, attn, keep):
    """The reply tokens' log-probs, flat in row-major order (each row's in order), float32:
    ``-cross_entropy`` at their positions, as post 9's trainer computes its loss."""
    import torch.nn.functional as F

    hidden = model.model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[:, :-1][keep]).float()
    return -F.cross_entropy(logits, ids[:, 1:][keep], reduction="none")


def _padded(flat, counts: list[int]):
    """(rows, longest) from a flat row-major vector, and its mask (float)."""
    import torch

    n = max(counts)
    mask = torch.arange(n, device=flat.device)[None, :] < torch.tensor(
        counts, dtype=torch.int64).to(flat.device)[:, None]
    return flat.new_zeros(len(counts), n).masked_scatter(mask, flat), mask.float()


def grpo_update(model, wrapped, opt, prompts, replies, advantages: list[float],
                s: G.Settings, pad: int, device, state: dict | None = None
                ) -> tuple[list[G.Terms], list[list[float]]]:
    """``s.inner_steps`` gradient steps on one batch of rollouts (module doc). Returns
    each inner step's terms (summed over micro-batches) and the first step's per-reply
    log-probs (for the sampler gap).

    ``state`` (optional): filled as the update goes: the reference and old log-probs, the
    terms so far, and ``done``, the inner steps whose ``opt.step`` has run. Passed back
    with ``done`` > 0 it resumes at inner step ``done`` without redoing the reference pass
    or the steps taken (:func:`update_or_relax`'s redo at K > 1)."""
    import torch

    n = len(replies)
    lengths = [len(prompts[i]) + len(replies[i]) for i in range(n)]
    mbs = T.micro_batches(list(range(n)), lengths, s.token_budget)
    adv = torch.tensor(advantages, dtype=torch.float32)
    model.eval()
    if state is not None and state.get("done", 0) > 0:
        ref, old = state["ref"], state["old"]
        history, first, start = state["history"], state["first"], state["done"]
    else:
        ref: dict[int, torch.Tensor] = {}
        with torch.no_grad(), adapters_off(wrapped):
            for mb in mbs:
                ids, attn, keep = _collate(prompts, replies, mb, pad, device)
                flat = reply_logprobs(model, ids, attn, keep)
                for i, part in zip(mb, flat.split([len(replies[i]) for i in mb]), strict=True):
                    ref[i] = part
        old: dict[int, torch.Tensor] = {}
        history = []
        first: list[list[float]] = [[] for _ in range(n)]
        start = 0
        if state is not None:
            state.update(ref=ref, old=old, history=history, first=first, done=0)
    for k in range(start, s.inner_steps):
        model.train()
        parts = []
        for mb in mbs:
            ids, attn, keep = _collate(prompts, replies, mb, pad, device)
            counts = [len(replies[i]) for i in mb]
            flat = reply_logprobs(model, ids, attn, keep)
            logp, mask = _padded(flat, counts)
            if k == 0:
                for i, part in zip(mb, flat.detach().split(counts), strict=True):
                    old[i] = part
                    first[i] = part.cpu().tolist()
            old_p, _ = _padded(torch.cat([old[i] for i in mb]), counts)
            ref_p, _ = _padded(torch.cat([ref[i] for i in mb]), counts)
            terms = G.grpo_objective(logp, old_p, ref_p, adv[mb].to(device), mask,
                                     s.clip, s.beta)
            (-terms.per_answer.sum() / n).backward()
            parts.append((terms, len(mb)))
            del ids, attn, keep, flat, logp
        opt.step()
        opt.zero_grad(set_to_none=True)
        history.append(_combine(parts, n))
        if state is not None:
            state["done"] = k + 1
    model.eval()
    return history, first


def _combine(parts: list[tuple[G.Terms, int]], n: int) -> G.Terms:
    """One batch's terms from its micro-batches': answer means weighted by rows, the
    clipped share over all answer tokens."""
    import torch

    tokens = sum(t.tokens for t, _ in parts)
    active = sum(t.active for t, _ in parts)
    return G.Terms(
        loss=torch.tensor(sum(-t.per_answer.detach().sum().item() for t, _ in parts) / n),
        surrogate=sum(t.surrogate * w for t, w in parts) / n,
        kl=sum(t.kl * w for t, w in parts) / n,
        ratio_min=min(t.ratio_min for t, _ in parts),
        ratio_max=max(t.ratio_max for t, _ in parts),
        clipped=active / max(1, tokens),
        per_answer=torch.zeros(0), tokens=tokens, active=active)


def _free(device) -> None:
    from .milestone0 import _free as free

    gc.collect()
    free(device)


def _write_jsonl_line(f, obj) -> None:
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    f.flush()


# -- printing -----------------------------------------------------------------------------------


def _f4(x: float) -> str:
    """Four decimals, with a rounding-to-zero negative shown as 0 (the KL is >= 0; at the
    first step the policy is the reference and float noise can give -0.0)."""
    t = f"{x:.4f}"
    return "0.0000" if t == "-0.0000" else t


def _signed4(x: float) -> str:
    """Four decimals with a sign, a rounding-to-zero value shown as +0.0000."""
    t = f"{x:+.4f}"
    return "+0.0000" if t == "-0.0000" else t


KEY_SHORT = {"attendees": "att", "duration_minutes": "dur", "start_time": "start",
             "new_title": "new", "expression": "expr", "polynomial": "poly"}


def _span(x: tuple[float, float]) -> str:
    """A (min, max) range as one number when they agree, else "min-max"."""
    return f"{x[0]:.3g}" if x[0] == x[1] else f"{x[0]:.3g}-{x[1]:.3g}"


def _pct(k: int, n: int) -> str:
    return "-" if n == 0 else f"{100 * k / n:.0f}%"


def _setup(rep, s: G.Settings, label: str, arm: str, device, determinism: str, batch: int,
           loaded, shas: dict, digest: str, quick: bool, ablation: str) -> None:
    """r3a: the settings and the start's check."""
    from .device import dtype_name

    rep.header()
    rep.section("Settings (fixed before the run)")
    rep.kv("run", label)
    rep.kv("arm", {"rl": "GRPO, real reward", "control": "GRPO, rewards shuffled in "
                   "groups", "sftsame": "SFT on the same prompts"}[arm])
    if ablation:
        rep.kv("stage-2 design" if ablation in G.STAGE2 else "follow-up design", ablation)
    rep.kv("G replies per prompt, P prompts", f"{s.group}, {s.prompts} ({s.rollouts} replies)")
    rep.kv("steps", s.steps)
    rep.kv("lr (AdamW, constant)", f"{s.lr:g}, betas {s.betas[0]:g}/{s.betas[1]:g}, "
           f"wd {s.weight_decay:g}")
    rep.kv("clip, beta (k3 KL), inner steps", f"{s.clip:g}, {s.beta:g}, {s.inner_steps}")
    rep.kv("temperature, max new tokens", f"{s.temperature:g}, {s.max_new_tokens}")
    rep.kv("new LoRA", f"r{s.rank}, alpha {s.alpha:g}, q k v o gate up down")
    rep.kv("  embedding rows trained", "none")
    rep.kv("reward", "strict 0/1" if s.reward == G.STRICT else "partial credit (name-gated)")
    mix = s.mix()
    rep.kv("step mix (weights)", " / ".join(str(mix[k]) for k in G.ALL_KINDS))
    rep.note("  choose+fill / tricky args / no tool fits / one tool, fits /")
    rep.note("  one tool, no fit")
    rep.kv("train tasks", ", ".join(f"{n} {v[:12]}" for n, v in shas.items()), wrap=True)
    rep.kv("prompt plan sha256", digest[:16])
    rep.kv("engine batch, update token budget", f"{batch} sequences, {s.token_budget}")
    rep.kv("dtype", dtype_name(next(loaded.model.parameters()).dtype))
    rep.kv("determinism", determinism, wrap=True)
    rep.section("The start, checked against its manifest")
    for k, v in loaded.verified.lines():
        rep.kv(k, v, wrap=True)
    rep.kv("modules merged, embedding rows", f"{loaded.modules_merged}, {loaded.rows_merged}")
    rep.kv("chat template (tokenizer)", loaded.tokenizer_line(), wrap=True)
    rep.kv("replies end at", "<|im_end|> or <|endoftext|>")
    if quick:
        rep.note("Quick mode: a pipeline check on 0.5B, not a result.", wrap=True)


R4A_HEAD = ["step", "reward", "mixed", "KL", "r min", "r max", "clip", "c+", "c-"]
R4A_REWARDED_HEAD = ["step", "declines", "<5 tok", "bare JSON", "calls", "at the cap"]


def _sum_pair(window: list[dict], key: str) -> tuple[int, int]:
    return sum(r[key][0] for r in window), sum(r[key][1] for r in window)


def r4a_row(window: list[dict]) -> list:
    """One r4a row from a window of step records (means, or min / max for the ratio)."""
    def mean(key):
        return sum(r[key] for r in window) / len(window)

    return [window[-1]["step"], f"{mean('reward'):.3f}",
            _pct(sum(r["mixed"] for r in window), sum(r["groups"] for r in window)),
            _f4(mean('kl')), f"{min(r['ratio_min'] for r in window):.4f}",
            f"{max(r['ratio_max'] for r in window):.4f}",
            f"{100 * mean('clipped'):.1f}%", _pct(*_sum_pair(window, "c_plus")),
            _pct(*_sum_pair(window, "c_minus"))]


def r4a_rewarded_row(window: list[dict]) -> list:
    """One row of r4a's second table: rewarded declines (how many; under 5 tokens; bare
    JSON calls), rewarded calls (how many; cut off at the cap)."""
    sd, jc, cc = (_sum_pair(window, k) for k in ("short_declines", "json_costumes",
                                                 "capped_calls"))
    return [window[-1]["step"], sd[1], _pct(*sd), _pct(*jc), cc[1], _pct(*cc)]


INNER_HEAD = ["step", "inner", "KL", "r min", "r max", "clip", "loss"]


def inner_terms(history: list) -> list[dict]:
    """Each inner step's logged terms (a step record's ``inner`` list, K > 1 only): the
    KL, the loss, the ratio's range and the clipped share, as :func:`_combine` gives
    them. Pure."""
    return [{"kl": h.kl, "loss": float(h.loss), "ratio_min": h.ratio_min,
             "ratio_max": h.ratio_max, "clipped": h.clipped} for h in history]


def inner_steps_of(records: list[dict]) -> int:
    """How many inner steps the records logged (1 when none has an ``inner`` list);
    raises if they disagree. Pure."""
    ks = {len(r.get("inner", [None])) for r in records}
    if len(ks) > 1:
        raise ValueError(f"step records log different inner step counts: {sorted(ks)}")
    return ks.pop() if ks else 1


def r4a_inner_rows(window: list[dict]) -> list[list]:
    """r4a's inner-step rows for one window: one row per inner step 2..K (step 1 is the
    main table's), the KL and loss their mean over the window, the ratio its min / max,
    the clipped share its mean. Pure."""
    rows = []
    for k in range(1, len(window[0]["inner"])):
        xs = [r["inner"][k] for r in window]
        rows.append([window[-1]["step"], k + 1, _f4(_mean([x["kl"] for x in xs])),
                     f"{min(x['ratio_min'] for x in xs):.4f}",
                     f"{max(x['ratio_max'] for x in xs):.4f}",
                     f"{100 * _mean([x['clipped'] for x in xs]):.1f}%",
                     _signed4(_mean([x["loss"] for x in xs]))])
    return rows


def print_r4a(rep, records: list[dict], every: int) -> None:
    windows = [records[i:i + every] for i in range(0, len(records), every)]
    rep.table(R4A_HEAD, [r4a_row(w) for w in windows])
    rep.note(f"Each row: the {every} steps ending there" if every > 1 else
             "Each row: one step", wrap=True)
    rep.note("(reward and KL their mean; mixed = groups not all equal; r min / r max = "
             "the ratio's range over every reply token; clip = tokens where the clip was "
             "active; c+ / c- = calls on one-tool prompts that need / don't need one).",
             wrap=True)
    rep.blank()
    rep.table(R4A_REWARDED_HEAD, [r4a_rewarded_row(w) for w in windows])
    rep.note("Rewarded replies. declines = rewarded declines (no-call tasks); of them, <5 "
             "tok = under 5 tokens, bare JSON = a call written without the tag (a decline "
             "by the rule, a call on the tag-free reading). calls = rewarded replies to "
             "call tasks; at the cap = of them, cut off at the token cap (they keep the "
             "reward, as the scorer gives it).", wrap=True)
    k = inner_steps_of(records)
    if k > 1:  # K = 1 prints nothing more: its output is unchanged
        rep.blank()
        rep.table(INNER_HEAD, [row for w in windows for row in r4a_inner_rows(w)])
        rep.note(f"Inner steps 2-{k}: the same batch again after each gradient step. The "
                 "ratio is to inner step 1's probabilities (the main table's rows, where "
                 "it is 1), so here it can move and the clip can bind. KL and loss their "
                 "mean, r min / r max over every reply token, clip = tokens where the "
                 "clip was active.", wrap=True)


# -- grpo-train ---------------------------------------------------------------------------------


CHECKPOINT = "checkpoint"
CHECKPOINT_EVERY = 10  # steps between checkpoints (quick mode: every step)
STOPPED = 75  # exit code: stopped cleanly before the deadline, checkpoint saved
SAVE_S = 120.0  # seconds kept for writing a checkpoint and the run's end before the deadline
DEADLINE_FACTOR = 1.5  # a step is assumed to take up to this x the slowest measured so far


def checkpoint_dir(out: Path) -> Path | None:
    """The checkpoint to resume from: ``checkpoint/``, or ``.checkpoint.old/`` if a crash
    came between the two renames that replace it (None: none)."""
    for name in (CHECKPOINT, ".checkpoint.old"):
        if (out / name / "state.json").exists():
            return out / name
    return None


def write_checkpoint(out: Path, state: dict, adapter: dict, meta: dict, opt_state: dict,
                     rng: dict) -> None:
    """Atomically: everything into ``.checkpoint.tmp/``, then renamed into place (the old
    one renamed aside first, removed last). Each file written whole before any rename,
    and ``state.json`` records the adapter's tensor digest and the optimizer's step, so a
    copy taken mid-replace is caught at resume (:func:`checkpoint_problems`)."""
    import shutil

    import torch

    from .lora import save_adapter

    tmp, old, cur = out / ".checkpoint.tmp", out / ".checkpoint.old", out / CHECKPOINT
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    save_adapter(tmp / "adapter.safetensors", adapter, meta)
    torch.save(opt_state, tmp / "optimizer.pt")
    torch.save(rng, tmp / "rng.pt")
    T.write_json(tmp / "state.json", state)
    if old.exists():
        shutil.rmtree(old)
    if cur.exists():
        cur.replace(old)
    tmp.replace(cur)
    if old.exists():
        shutil.rmtree(old)


def checkpoint_problems(state: dict, expect: dict, adapter_digest: str,
                        opt_steps: set[int]) -> list[str]:
    """Why a checkpoint can't resume this run (empty: it can). ``expect``: what this run
    is (settings, plan digest, start digest, label, init digest); ``opt_steps``: the
    optimizer state's step counts. Pure."""
    out = []
    for k, v in expect.items():
        if state.get(k) != v:
            out.append(f"its {k} is {str(state.get(k))[:40]}, this run's {str(v)[:40]}")
    if state.get("adapter_digest") != adapter_digest:
        out.append("its adapter's tensors are not the ones it recorded")
    inner = state.get("step", 0) * state.get("inner_steps", 1)
    if opt_steps and opt_steps != {inner}:
        out.append(f"its optimizer has taken {sorted(opt_steps)} steps, not {inner}")
    return out


def truncate(path: Path, size: int) -> None:
    """Cut a trace file back to ``size`` bytes (what the checkpoint recorded). Refused
    (exit) when the file is shorter than that: the trace is not the one the checkpoint
    saw, and extending it would pad it with NUL bytes."""
    have = path.stat().st_size
    if have < size:
        sys.exit(f"{path} is {have} bytes, shorter than the {size} its checkpoint recorded: "
                 "not the trace that checkpoint saw; restore it or move the run aside")
    with open(path, "r+b") as f:
        f.truncate(size)


def is_oom(e: BaseException) -> bool:
    """An out-of-memory error from any backend (torch.OutOfMemoryError on CUDA; MPS raises
    a RuntimeError saying "out of memory"). Pure."""
    return isinstance(e, RuntimeError) and "out of memory" in str(e).lower()


def longest_prompt(tok, tasks: list[dict], prompt) -> list[int]:
    """The token ids of the longest prompt among ``tasks`` (``prompt(tok, task)`` -> text;
    ties: the first by order). The memory probe's prompt."""
    best: list[int] = []
    for t in tasks:
        ids = tok(prompt(tok, t), add_special_tokens=False)["input_ids"]
        if len(ids) > len(best):
            best = ids
    return best


def deadline_left(deadline: float | None, step_seconds: list[float]) -> bool:
    """Whether one more step fits before ``deadline`` (Unix time): the slowest step so
    far x :data:`DEADLINE_FACTOR` plus :data:`SAVE_S`. No deadline or no step measured
    yet: True. Pure apart from the clock."""
    if deadline is None or not step_seconds:
        return True
    return time.time() + DEADLINE_FACTOR * max(step_seconds) + SAVE_S < deadline


def _rng_state(device) -> dict:
    import random

    import torch

    out = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if device.type == "cuda":
        out["cuda"] = torch.cuda.get_rng_state_all()
    elif device.type == "mps":
        out["mps"] = torch.mps.get_rng_state()
    return out


def _set_rng_state(rng: dict, device) -> None:
    import random

    import torch

    torch.set_rng_state(rng["torch"])
    random.setstate(rng["python"])
    if "cuda" in rng and device.type == "cuda":
        torch.cuda.set_rng_state_all(rng["cuda"])
    if "mps" in rng and device.type == "mps":
        torch.mps.set_rng_state(rng["mps"])


def fetch_now() -> None:
    """Ask the Lambda runner to fetch what is written so far (playbook, "Checkpoint
    fetches"): a line of the job's output that is exactly the mark. stderr: stdout
    stays the capture's."""
    sys.stderr.write("\nTINYTOOLS_FETCH_NOW\n")
    sys.stderr.flush()


def tree_dir(root: Path, tree: str, quick: bool) -> Path:
    """``outputs/<tree>/`` (``<tree>-quick`` in quick mode): grpo (the main and stage-2
    runs) or milestone1 (its rehearsal runs)."""
    return root / "outputs" / (f"{tree}-quick" if quick else tree)


def run_grpo(root: Path, quick: bool, start_name: str, seed: int, arm: str,
             overrides: dict, batch_size: int | None, *, tree: str = "grpo", tag: str = "",
             deadline: float | None = None, checkpoint_every: int | None = None,
             stop_after: int | None = None, out_capture: Path | None = None,
             skip_done: bool = False) -> int:
    """One GRPO run (module doc). Resumes from ``<run>/checkpoint`` when one is there and
    no run.json (the same command resumes; the result is the uninterrupted run's, a test
    checks it in quick mode). ``deadline`` (Unix time): stop cleanly, checkpoint saved,
    exit :data:`STOPPED`, when the next step might not fit. ``tag``: appended to the label
    (Milestone 1's runs, e.g. ``lr3e-05``). ``stop_after``: stop after this many steps as
    if the deadline came (the resume test)."""
    import torch

    from . import engine, ours, progress
    from .cli import _quiet_hf
    from .device import get_device, peak_memory_bytes, reset_peak_memory, set_determinism, sync
    from .lora import (ATTENTION_MLP, adapter_state, inject_lora, load_adapter,
                       trainable_parameters)
    from .report import Report
    from .rlstart import load_start, start_for, weights_sha256

    if arm not in ARMS:
        sys.exit(f"--arm is one of {ARMS}")
    s = replace(G.QUICK if quick else G.MAIN, **overrides)
    ablation = G.ablation_name(s, G.QUICK if quick else G.MAIN)
    start = start_name
    start_name = f"quick-{start}" if quick else start
    label = run_label(start_name, arm, seed, ablation) + (f"-{tag}" if tag else "")
    out = tree_dir(root, tree, quick) / label
    every = checkpoint_every or (1 if quick else CHECKPOINT_EVERY)
    if skip_done and (out / "run.json").exists():
        sys.stderr.write(f"{label}: finished already (run.json); skipped\n")
        return 0
    ck = checkpoint_dir(out)
    if ck is None:
        why = refuse_rerun(out, "run.json", GRPO_TRACES)
        if why:
            sys.exit(why)
    elif (out / "run.json").exists():
        sys.exit(f"{out} already holds a finished run; move it aside to run again")
    _quiet_hf()
    device = get_device()
    determinism = set_determinism(device)
    batch = batch_size or engine.default_batch_size(device.type)
    pools, shas = load_pools(root)
    plan = G.plan_prompts(seed, s.steps, s.prompts, s.mix(), {k: len(v) for k, v in pools.items()})
    digest = plan_digest(plan, pools)

    progress.status(f"loading the start ({start_name}, SFT seed {seed})")
    loaded = load_start(start_for(root, start, seed, quick), device)
    tok, lm = loaded.tok, loaded.model
    start_dtype = next(lm.parameters()).dtype
    reference_sha = weights_sha256(lm)  # the KL reference's weights (grpo-kl32 checks it)
    end_id = tok.convert_tokens_to_ids(G.END)
    pad = tok.pad_token_id if tok.pad_token_id is not None else end_id
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=s.rank, alpha=s.alpha,
                          generator=torch.Generator().manual_seed(seed))
    init_sha = T.tensors_sha256({k: v for k, v in adapter_state(wrapped).items()
                                 if k.endswith(".A")})
    opt = torch.optim.AdamW(trainable_parameters(lm), lr=s.lr, betas=s.betas, eps=s.eps,
                            weight_decay=s.weight_decay)
    expect = {"label": label, "settings": _jsonable(asdict(s)), "plan_sha256": digest,
              "start_tensor_digest": loaded.verified.tensor_digest, "init_sha256": init_sha,
              "seed": seed, "arm": arm}
    meta = {"base_model": loaded.verified.start.base_model, "kind": "grpo", "arm": arm,
            "seed": str(seed), "rank": str(s.rank), "alpha": str(s.alpha),
            "targets": ",".join(ATTENTION_MLP), "start": start_name,
            "start_tensor_digest": loaded.verified.tensor_digest}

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
        truncate(out / "rollouts.jsonl", st["rollouts_bytes"])
        first_step, elapsed0, resumed = st["step"], st["seconds"], st["step"]
        progress.status(f"resuming {label} after step {first_step} ({ck.name})")

    rep = Report(f"tinytools grpo-train ({label})" + (" --quick" if quick else ""),
                 out=out_capture or tree_capture(root, tree, quick, "grpo-train", label))
    _setup(rep, s, label, arm, device, determinism, batch, loaded, shas, digest, quick,
           ablation)
    rep.kv("new LoRA A init sha256", init_sha[:16])
    rep.kv("checkpoints", f"every {every} steps, optimizer and RNG too")
    if resumed is not None:
        rep.kv("resumed", f"after step {resumed}, from its checkpoint")

    out.mkdir(parents=True, exist_ok=True)
    records: list[dict] = [json.loads(x) for x in (out / "steps.jsonl").read_text(
        encoding="utf-8").split("\n") if x] if resumed is not None else []
    on_step = progress.training(label, s.steps)
    t_run = time.perf_counter()
    reset_peak_memory(device)
    shuffle_ok = all(r.get("shuffle_kept", True) for r in records)
    relax_note = next((r["relaxed"] for r in records if r.get("relaxed")), "")
    restore = (torch.are_deterministic_algorithms_enabled(),
               torch.is_deterministic_algorithms_warn_only_enabled())
    stopped = None
    mode = "a" if resumed is not None else "w"

    def save(step_done: int) -> None:
        steps_f.flush()
        roll_f.flush()
        write_checkpoint(out, {**expect, "step": step_done, "inner_steps": s.inner_steps,
                               "steps_bytes": (out / "steps.jsonl").stat().st_size,
                               "rollouts_bytes": (out / "rollouts.jsonl").stat().st_size,
                               "seconds": elapsed0 + time.perf_counter() - t_run,
                               "adapter_digest": T.tensors_sha256(adapter_state(wrapped))},
                         adapter_state(wrapped), meta, opt.state_dict(), _rng_state(device))
        with open(out / "checkpoints.jsonl", "a", encoding="utf-8") as f:
            _write_jsonl_line(f, {"step": step_done, "adapter_digest":
                                  T.tensors_sha256(adapter_state(wrapped))})
        fetch_now()

    try:
        with open(out / "steps.jsonl", mode, encoding="utf-8") as steps_f, \
                open(out / "rollouts.jsonl", mode, encoding="utf-8") as roll_f:
            for step in range(first_step, s.steps):
                if (stop_after is not None and step - first_step >= stop_after) or \
                        not deadline_left(deadline, [r["gen_seconds"] + r["update_seconds"]
                                                     for r in records]):
                    save(step)
                    stopped = step
                    break
                rec, rolls, note = _one_step(step, plan, pools, tok, lm, wrapped, opt, s, seed,
                                             arm, batch, end_id, pad, device, sync, engine,
                                             ours)
                relax_note = relax_note or note
                shuffle_ok = shuffle_ok and rec["shuffle_kept"]
                records.append(rec)
                _write_jsonl_line(steps_f, rec)
                for r in rolls:
                    _write_jsonl_line(roll_f, r)
                on_step(step, rec["loss"])
                if (step + 1) % LOG_EVERY == 0:
                    progress.status(f"  step {step + 1}: reward {rec['reward']:.3f}, "
                                    f"mixed {rec['mixed']}/{rec['groups']}, KL "
                                    f"{rec['kl']:.4f}")
                if (step + 1) % every == 0 and step + 1 < s.steps:
                    save(step + 1)
    finally:
        torch.use_deterministic_algorithms(restore[0], warn_only=restore[1])
    seconds = elapsed0 + time.perf_counter() - t_run
    if stopped is not None:
        rep.section("Stopped before the deadline")
        rep.kv("steps done", f"{stopped} of {s.steps}")
        rep.kv("checkpoint", f"{_short(out / CHECKPOINT)} (the same command resumes)",
               wrap=True)
        rep.close()
        lm = opt = loaded = wrapped = None  # noqa: F841
        _free(device)
        return STOPPED
    state = adapter_state(wrapped)
    tmp = out / ".adapter.safetensors.tmp"
    from .lora import save_adapter

    save_adapter(tmp, state, meta)
    tmp.replace(out / "adapter.safetensors")
    peak = peak_memory_bytes(device)

    print_training(rep, records, s, arm, quick, shuffle_ok, device.type, peak, relax_note,
                   seconds)
    run = {"label": label, "arm": arm, "seed": seed, "start": start_name,
           "ablation": ablation, "settings": _jsonable(asdict(s)),
           "start_check": dict(loaded.verified.lines()),
           "start_tensor_digest": loaded.verified.tensor_digest,
           "dtype": str(start_dtype).removeprefix("torch."),
           "reference_sha256": reference_sha,
           "train_files": shas, "plan_sha256": digest, "init_sha256": init_sha,
           "adapter_sha256": T.tensors_sha256(state), "engine_batch": batch,
           "device": device.type, "seconds": seconds, "memory_bytes": peak,
           "memory_measure": memory_label(device.type), "shuffle_ok": shuffle_ok,
           "tokenizer": loaded.tokenizer, "tokenizer_revision": loaded.tokenizer_commit,
           "resumed_after": resumed, "determinism_note": relax_note, "tag": tag}
    T.write_json(out / "run.json", run)
    import shutil

    for name in (CHECKPOINT, ".checkpoint.old"):  # finished: the adapter is the result
        if (out / name).exists():
            shutil.rmtree(out / name)
    rep.close()
    lm = opt = loaded = wrapped = None  # noqa: F841 - free the model for the next run
    _free(device)
    return 0


def print_training(rep, records: list[dict], s: G.Settings, arm: str, quick: bool,
                   shuffle_ok: bool, device_type: str, peak: int | None, relax_note: str,
                   seconds: float) -> None:
    """grpo-train's "Training, step by step (r4a)" section, from the step records and
    the run's totals (all a finished run's run.json keeps: a test reprints committed
    captures' sections from them)."""
    rep.section("Training, step by step (r4a)")
    print_r4a(rep, records, 1 if quick else LOG_EVERY)
    tail = [r["reward"] for r in records[-50:]]
    rep.blank()
    rep.kv("reward slope, last 50 steps", f"{G.slope(tail):+.5f} per step "
           f"(over {len(tail)} steps)")
    rep.kv("KL, mean of the last 50 steps", _f4(_mean([r['kl'] for r in records[-50:]])))
    rep.kv("sampler gap, largest |d log p|", f"{max(r['sampler_gap_max'] for r in records):.2e}")
    rep.kv("sampler gap, mean |d log p|",
           f"{_mean([r['sampler_gap_mean'] for r in records]):.2e}")
    rep.note("(the update's forward vs the probabilities the engine sampled with; the "
             "ratio uses the update's own, so it is 1 at the first inner step)", wrap=True)
    if arm == "control":
        rep.kv("shuffle: each group's rewards kept", "yes" if shuffle_ok else "NO")
        rep.kv("shuffle: rewards moved", f"{sum(r['shuffle_moved'] for r in records)}"
               f" of {s.rollouts * s.steps}")
    rep.kv("replies cut off at the cap", f"{sum(r['capped'] for r in records)} of "
           f"{s.rollouts * s.steps}")
    rep.kv("replies ended at <|endoftext|>", f"{sum(r['ended_other'] for r in records)} of "
           f"{s.rollouts * s.steps}")
    gen_s = [r["gen_seconds"] + r["update_seconds"] for r in records]
    rep.kv("s/step median, p95", f"{_quantile(gen_s, 0.5):.1f}, {_quantile(gen_s, 0.95):.1f}")
    rep.kv("generation vs update, total s", f"{sum(r['gen_seconds'] for r in records):.0f}, "
           f"{sum(r['update_seconds'] for r in records):.0f}")
    rep.kv(memory_label(device_type), "n/a" if peak is None else f"{peak / 2**30:.1f} GiB")
    if relax_note:
        rep.kv("determinism note", relax_note, wrap=True)
    rep.kv("wall time", f"{seconds / 60:.1f} min")


def memory_at_cap(root: Path, quick: bool, start: str, seed: int, s: G.Settings,
                  batch_size: int | None) -> dict:
    """Milestone 1's step 4: one update with every reply forced to the token cap (G x P rows of
    ``max_new_tokens`` tokens drawn uniformly from the vocabulary, seeded) after the
    longest train prompt (every row; the batch pads to its longest anyway), on a fresh
    LoRA over the start; the peak memory (CUDA's peak counter; elsewhere what the backend
    reports at the end) and the update's seconds. The adapter is thrown away. An
    out-of-memory error is caught: ``oom`` holds its first line and ``bytes`` is None."""
    import torch

    from . import ours
    from .device import get_device, peak_memory_bytes, reset_peak_memory, set_determinism, sync
    from .lora import ATTENTION_MLP, inject_lora, trainable_parameters
    from .rlstart import load_start, start_for

    device = get_device()
    set_determinism(device)
    loaded = load_start(start_for(root, start, seed, quick), device)
    tok, lm = loaded.tok, loaded.model
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=s.rank, alpha=s.alpha,
                          generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(trainable_parameters(lm), lr=s.lr)
    g = torch.Generator().manual_seed(seed)
    pools, _ = load_pools(root)
    prompt = longest_prompt(tok, [t for k in G.ALL_KINDS for t in pools[k]], ours.prompt)
    rows = [torch.randint(0, len(tok), (s.max_new_tokens,), generator=g).tolist()
            for _ in range(s.rollouts)]
    adv = torch.randn(s.rollouts, generator=g).tolist()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    reset_peak_memory(device)
    sync(device)
    t0 = time.perf_counter()
    restore = (torch.are_deterministic_algorithms_enabled(),
               torch.is_deterministic_algorithms_warn_only_enabled())
    oom = None
    try:
        update_or_relax(lm, wrapped, opt, [prompt] * s.rollouts, rows, adv, s, pad, device,
                        "the memory probe")
    except RuntimeError as e:
        if not is_oom(e):
            raise
        oom = str(e).strip().split("\n")[0][:200]
    finally:
        torch.use_deterministic_algorithms(restore[0], warn_only=restore[1])
    if oom is not None:
        opt.zero_grad(set_to_none=True)
        _free(device)
    sync(device)
    out = {"rows": s.rollouts, "reply_tokens": s.max_new_tokens, "prompt_tokens": len(prompt),
           "seconds": time.perf_counter() - t0,
           "bytes": None if oom else peak_memory_bytes(device),
           "measure": memory_label(device.type), "oom": oom}
    lm = opt = loaded = wrapped = None  # noqa: F841 - free the model
    _free(device)
    return out


def _short(p: Path) -> str:
    parts = p.parts
    return "/".join(parts[parts.index("outputs"):]) if "outputs" in parts else str(p)


def _one_step(step, plan, pools, tok, lm, wrapped, opt, s, seed, arm, batch, end_id, pad,
              device, sync, engine, ours) -> tuple[dict, list[dict], str]:
    """One GRPO step (module doc): its r4a record, its rollouts and a determinism note
    ("" unless deterministic CUDA refused an op and the update was redone warn-only)."""
    import torch

    batch_tasks = [pools[k][i] for k, i in plan[step]]
    keys = [f"{step + 1}:{j}:{t['id']}" for j, t in enumerate(batch_tasks)]
    prompts_txt = [ours.prompt(tok, t) for t in batch_tasks]
    sync(device)
    t0 = time.perf_counter()
    gen = engine.generate(tok, lm, keys, prompts_txt, samples=s.group,
                          temperature=s.temperature, seed=seed, batch_size=batch,
                          max_new_tokens=s.max_new_tokens, keep_ids=True)
    sync(device)
    t_gen = time.perf_counter() - t0
    rewards, endings = [], []
    for t, g in zip(batch_tasks, gen.items, strict=True):
        e = [G.ending(ids, c, end_id) for ids, c in zip(g.ids, g.capped, strict=True)]
        endings.append(e)
        rewards.append([G.reward(t, x, en, s.reward) for x, en in zip(g.texts, e, strict=True)])
    used = G.shuffle_within_groups(rewards, seed, step + 1) if arm == "control" else rewards
    same, moved, _ = G.shuffle_check(rewards, used)
    adv = G.group_advantages(torch.tensor(used, dtype=torch.float32))
    prompt_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts_txt]
    p_rows = [prompt_ids[i] for i in range(len(batch_tasks)) for _ in range(s.group)]
    r_rows = [ids for g in gen.items for ids in g.ids]
    t0 = time.perf_counter()
    hist, upd, note = update_or_relax(lm, wrapped, opt, p_rows, r_rows,
                                      adv.flatten().tolist(), s, pad, device, f"step {step + 1}")
    sync(device)
    t_upd = time.perf_counter() - t0
    sampled = [lp for g in gen.items for lp in g.logprobs]
    gap_max, gap_mean = G.sampler_gap(upd, sampled)
    kinds = [t["kind"] for t in batch_tasks for _ in range(s.group)]
    texts = [x for g in gen.items for x in g.texts]
    flat_r = [r for g in rewards for r in g]
    ntok = [n for g in gen.items for n in g.new_tokens]
    capped = [c for g in gen.items for c in g.capped]
    cp, cm = G.call_rates(kinds, texts)
    first = hist[0]
    rec: dict = {"step": step + 1, "reward": sum(flat_r) / len(flat_r),
           "reward_by_kind": {k: _mean_or_none([r for kk, r in zip(
               kinds, flat_r, strict=True) if kk == k]) for k in G.ALL_KINDS},
           "groups": len(rewards), "mixed": G.mixed(rewards),
           "kl": first.kl, "surrogate": first.surrogate,
           "loss": float(first.loss), "ratio_min": first.ratio_min,
           "ratio_max": first.ratio_max, "clipped": first.clipped,
           "c_plus": list(cp), "c_minus": list(cm),
           "short_declines": list(G.short_declines(kinds, flat_r, ntok)),
           "json_costumes": list(G.json_costumes(kinds, flat_r, texts)),
           "capped_calls": list(G.capped_calls(kinds, flat_r, capped)),
           "reply_tokens_mean": sum(ntok) / len(ntok), "reply_tokens_max": max(ntok),
           "capped": sum(capped),
           "ended_other": sum(e == G.ENDED_OTHER for g in endings for e in g),
           "shuffle_moved": moved, "shuffle_kept": same,
           "sampler_gap_max": gap_max, "sampler_gap_mean": gap_mean,
           "gen_seconds": t_gen, "update_seconds": t_upd,
           "tasks": [t["id"] for t in batch_tasks], "prompt_ids": prompt_ids}
    if s.inner_steps > 1:  # K = 1's record keeps its old shape (inner step 1 is above)
        rec["inner"] = inner_terms(hist)
    if note:
        rec["relaxed"] = note
    rolls = []
    k = 0
    for slot, (t, g, e, rr, uu) in enumerate(zip(batch_tasks, gen.items, endings, rewards,
                                                 used, strict=True)):
        for j in range(s.group):
            rolls.append({"step": step + 1, "slot": slot, "task": t["id"], "kind": t["kind"],
                          "sample": j, "text": g.texts[j], "tokens": g.new_tokens[j],
                          "ended": e[j], "reward": rr[j], "reward_used": uu[j],
                          "advantage": float(adv.flatten()[k]), "ids": g.ids[j]})
            k += 1
    return rec, rolls, note


def update_or_relax(lm, wrapped, opt, p_rows, r_rows, adv, s, pad, device,
                    where: str) -> tuple[list, list, str]:
    """:func:`grpo_update`; if deterministic CUDA has no kernel for an op (in the
    reference pass or the update), switch to ``warn_only``, zero the gradients and redo
    (post 9's ``train.accumulate_or_relax``): the whole update if no inner step had
    stepped the optimizer (always the case at K = 1), else from the inner step that
    failed, with the reference and old log-probs already computed, so the batch still
    gets exactly K optimizer steps. The caller restores the setting at the end of the
    run."""
    import torch

    state: dict = {}
    try:
        h, u = grpo_update(lm, wrapped, opt, p_rows, r_rows, adv, s, pad, device, state)
        return h, u, ""
    except RuntimeError as e:
        if not T.is_nondeterminism_error(e) or \
                torch.is_deterministic_algorithms_warn_only_enabled():
            raise
        note = f"warn_only from {where}: " + str(e).split("\n")[0][:120]
    torch.use_deterministic_algorithms(True, warn_only=True)
    opt.zero_grad(set_to_none=True)
    done = state.get("done", 0)
    if done:
        note += f" (redone from inner step {done + 1})"
    h, u = grpo_update(lm, wrapped, opt, p_rows, r_rows, adv, s, pad, device,
                       state if done else None)
    return h, u, note


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _mean_or_none(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def _quantile(xs: list[float], q: float) -> float:
    """Linear-interpolated quantile (numpy's default). Pure."""
    v = sorted(xs)
    if not v:
        return float("nan")
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _jsonable(d: dict) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


# -- SFT-same -------------------------------------------------------------------------------------


def sft_target(task: dict, sentence: str = G.DECLINE_SENTENCE) -> dict:
    """The assistant turn SFT-same trains on: the reference call (post 9's format, in the
    chat template's tags) or, where no call is expected, the fixed decline sentence."""
    if G.call_expected(task):
        ref = task["reference"]
        return {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": ref["name"],
                                              "arguments": ref["arguments"]}}]}
    return {"role": "assistant", "content": sentence}


def sft_record(task: dict, row_id: str, tok, sentence: str = G.DECLINE_SENTENCE) -> dict:
    """One training row in post 9's shape (``sft.render``: text, train_spans, n_tokens,
    n_trained), checked: the text up to the trained span is the prompt RL sees."""
    from . import ours, sft, tools

    rec = sft.render(row_id, [tools.schema(n) for n in task["tools"]],
                     tasks.messages(task) + [sft_target(task, sentence)], tok)
    (a, _), = rec["train_spans"]
    if rec["text"][:a] != ours.prompt(tok, task):
        raise ValueError(f"{task['id']}: the SFT row's prompt is not the one RL sees")
    return rec


def sft_same_records(plan, pools, tok, sentence: str = G.DECLINE_SENTENCE) -> list[dict]:
    """Every prompt of the plan, in its order, as an SFT row (``<step>:<slot>:<task>``)."""
    return [sft_record(pools[k][i], f"{n + 1}:{j}:{pools[k][i]['id']}", tok, sentence)
            for n, step in enumerate(plan) for j, (k, i) in enumerate(step)]


# What SFT-same takes from RL seed N's run.json (the prompt plan's inputs besides the seed).
FROM_RL = ("steps", "prompts", "fits_weight", "not_fit_weight")


def rl_run_problems(rl: dict, *, seed: int, start: str, train_files: dict,
                    checks: dict) -> list[str]:
    """Why RL's run.json can't be SFT-same seed ``seed``'s source (empty: it can). ``checks``:
    values given on the command line (None: not given), each must equal RL's. Pure."""
    out = []
    if rl.get("arm") != "rl":
        out.append(f"its arm is {rl.get('arm')!r}, not 'rl'")
    try:
        design = run_ablation(rl, quick=str(rl.get("start", "")).startswith("quick-"))
    except ValueError as e:
        design = str(e)
    if design:
        kind = "stage-2 design" if design in G.STAGE2 else "design"
        out.append(f"its settings are {kind} {design!r}, not the main run's")
    if rl.get("seed") != seed:
        out.append(f"its seed is {rl.get('seed')}, not {seed}")
    if rl.get("start") != start:
        out.append(f"its start is {rl.get('start')!r}, not {start!r}")
    if rl.get("train_files") != train_files:
        out.append("its train files' sha256 differ from the ones on disk")
    for k, v in checks.items():
        if v is not None and rl["settings"].get(k) != v:
            out.append(f"it ran with {k} {rl['settings'].get(k)}, the command says {v}")
    return out


def settings_of(run: dict) -> G.Settings:
    """A run's settings rebuilt from its run.json (lists back to tuples). Pure."""
    from dataclasses import fields

    names = {f.name for f in fields(G.Settings)}
    got = {k: (tuple(v) if isinstance(v, list) else v)
           for k, v in run["settings"].items() if k in names}
    return G.Settings(**got)


def run_ablation(run: dict, quick: bool = False) -> str:
    """Which stage-2 design a run is, **re-derived from its settings** (never from the
    ``ablation`` field it wrote); "" for the main run's settings. Raises
    ``ValueError`` if the settings are neither, or if the recorded field disagrees."""
    got = G.ablation_name(settings_of(run), G.QUICK if quick else G.MAIN)
    if "ablation" in run and run["ablation"] != got:
        raise ValueError(f"run.json says ablation {run['ablation']!r}, its settings are "
                         f"{got or 'the main run'!r}")
    return got


def plan_problems(rl: dict, digest: str, planned: list[list[str]],
                  logged: list[list[str]]) -> list[str]:
    """The prompt plan rebuilt from RL's settings against RL's recorded digest and its
    logged prompts, in full (every step, not a prefix). Pure."""
    out = []
    if digest != rl.get("plan_sha256"):
        out.append(f"the plan rebuilt from its settings has sha256 {digest[:16]}, it "
                   f"recorded {str(rl.get('plan_sha256'))[:16]}")
    if logged != planned:
        n = min(len(logged), len(planned))
        first = next((i for i in range(n) if logged[i] != planned[i]), n)
        out.append(f"its steps.jsonl logs {len(logged)} steps against {len(planned)} "
                   f"planned, first different at step {first + 1}")
    return out


def start_problems(rl: dict, loaded) -> list[str]:
    """The start SFT-same loaded against the one RL recorded (every check line, the
    tensor digest, the chat template's commit). Pure."""
    out = []
    if rl.get("start_check") != dict(loaded.verified.lines()):
        out.append("its start check lines differ from this start's")
    if rl.get("start_tensor_digest") != loaded.verified.tensor_digest:
        out.append("its start tensor digest differs")
    if rl.get("tokenizer_revision") != loaded.tokenizer_commit:
        out.append(f"its tokenizer revision {str(rl.get('tokenizer_revision'))[:12]} is not "
                   f"{loaded.tokenizer_commit[:12]}")
    return out


def _refuse(path: Path, problems: list[str]) -> None:
    if problems:
        sys.exit(f"SFT-same refuses: {path} can't be its source: " + "; ".join(problems))


def run_sft_same(root: Path, quick: bool, start_name: str, seed: int, checks: dict,
                 sentence: str, token_budget: int | None, *, tree: str = "grpo",
                 rl_tag: str = "", rows: int | None = None,
                 out_capture: Path | None = None, skip_done: bool = False) -> int:
    """SFT-same (designed before the run): one epoch over RL seed N's prompts, in its order, one optimizer
    step per RL step (its P rows), post 9's optimizer (AdamW 2e-4, cosine over RL's
    steps, 3% warmup), a new LoRA r16 (A seeded N) on the same merged start. The steps,
    P and mix come from RL seed N's run.json; any difference refuses (``checks``: values
    from the command line, which must equal RL's)."""
    import torch

    from . import progress
    from .cli import _quiet_hf
    from .device import get_device, set_determinism
    from .lora import ATTENTION_MLP, adapter_state, inject_lora, save_adapter, trainable_parameters
    from .report import Report
    from .rlstart import _short_path, load_start, start_for

    start = start_name
    start_name = f"quick-{start}" if quick else start
    rl_dir = tree_dir(root, tree, quick) / (run_label(start_name, "rl", seed)
                                             + (f"-{rl_tag}" if rl_tag else ""))
    if not (rl_dir / "run.json").exists():
        sys.exit(f"{rl_dir / 'run.json'} is missing: SFT-same follows a finished RL run "
                 f"(grpo-train --arm rl --seed {seed}{' --quick' if quick else ''} first)")
    rl = json.loads((rl_dir / "run.json").read_text())
    g = replace(G.QUICK if quick else G.MAIN, **{k: rl["settings"][k] for k in FROM_RL})
    sft_s = replace(T.QUICK if quick else T.MAIN, epochs=1, batch_rows=g.prompts,
                    token_budget=token_budget or (T.QUICK if quick else T.MAIN).token_budget)
    label = run_label(start_name, "sftsame", seed) + (f"-{rows}rows" if rows else "")
    out = tree_dir(root, tree, quick) / label
    if skip_done and (out / "train.json").exists():
        sys.stderr.write(f"{label}: finished already (train.json); skipped\n")
        return 0
    why = refuse_rerun(out, "train.json", SFT_TRACES)
    if why:
        sys.exit(why)
    pools, shas = load_pools(root)
    _refuse(rl_dir / "run.json", rl_run_problems(rl, seed=seed, start=start_name,
                                                  train_files=shas, checks=checks))
    plan = G.plan_prompts(seed, g.steps, g.prompts, g.mix(), {k: len(v) for k, v in pools.items()})
    digest = plan_digest(plan, pools)
    planned = [[pools[k][i]["id"] for k, i in st] for st in plan]
    log = rl_dir / "steps.jsonl"
    logged = [json.loads(x)["tasks"] for x in
              (log.read_text(encoding="utf-8") if log.exists() else "").split("\n") if x]
    _refuse(rl_dir, plan_problems(rl, digest, planned, logged))
    _quiet_hf()
    device = get_device()
    determinism = set_determinism(device)
    progress.status(f"loading the start ({start_name}, SFT seed {seed})")
    loaded = load_start(start_for(root, start, seed, quick), device)
    _refuse(rl_dir / "run.json", start_problems(rl, loaded))
    tok, lm = loaded.tok, loaded.model
    records = sft_same_records(plan, pools, tok, sentence)
    if rows is not None:  # Milestone 1's mini SFT-same: the plan's first rows, in order
        records = records[:rows]
    enc = T.encode(tok, records)
    if max(enc.lengths) > sft_s.token_budget:
        sys.exit(f"token budget {sft_s.token_budget} < the longest row ({max(enc.lengths)})")
    step_rows = [list(range(n, min(n + g.prompts, len(records))))
                 for n in range(0, len(records), g.prompts)]
    warm = T.warmup_steps(len(step_rows), sft_s.warmup_ratio)
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=sft_s.rank, alpha=sft_s.alpha,
                          generator=torch.Generator().manual_seed(seed))
    init_sha = T.tensors_sha256({k: v for k, v in adapter_state(wrapped).items()
                                 if k.endswith(".A")})
    opt = torch.optim.AdamW(trainable_parameters(lm), lr=sft_s.lr, betas=sft_s.betas,
                            eps=sft_s.eps, weight_decay=sft_s.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: T.lr_multiplier(k, warm, len(step_rows)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    rep = Report(f"tinytools grpo-sft-same ({label})" + (" --quick" if quick else ""),
                 out=out_capture or capture(root, "grpo-sft-same", label))
    rep.header()
    rep.section("SFT on the same prompts (fixed before the run)")
    rep.kv("run", label)
    rep.kv("prompts", f"RL seed {seed}'s, {g.steps} steps x {g.prompts}, in order",
           wrap=True)
    if rows is not None:
        rep.kv("rows (Milestone 1's mini run)", f"the plan's first {len(records)}")
    rep.kv("taken from", _short_path(rl_dir / "run.json"), wrap=True)
    mix = g.mix()
    rep.kv("step mix (weights)", " / ".join(str(mix[k]) for k in G.ALL_KINDS))
    rep.kv("prompt plan sha256", f"{digest[:16]} (= RL's)")
    rep.kv("targets", "the reference call; where no call is expected, the decline "
           "sentence", wrap=True)
    rep.kv("decline sentence", f'"{sentence}"', wrap=True)
    rep.kv("rows, tokens, tokens trained", f"{len(records):,}, {sum(enc.lengths):,}, "
           f"{sum(enc.scored):,}")
    rep.kv("optimizer steps (1 epoch)", f"{len(step_rows)}, warmup {warm}")
    rep.kv("optimizer", f"AdamW lr {sft_s.lr:g} cosine, betas {sft_s.betas[0]:g}/"
           f"{sft_s.betas[1]:g}, wd {sft_s.weight_decay:g}", wrap=True)
    rep.kv("new LoRA", f"r{sft_s.rank}, alpha {sft_s.alpha:g}")
    rep.kv("new LoRA A init sha256", init_sha[:16])
    rep.kv("token budget", sft_s.token_budget)
    rep.kv("determinism", determinism, wrap=True)
    rep.section("The start, checked against its manifest")
    for k, v in loaded.verified.lines():
        rep.kv(k, v, wrap=True)
    rep.kv("chat template (tokenizer)", loaded.tokenizer_line(), wrap=True)
    rep.kv("RL seed's run checked", f"seed, start, train files, plan; all {len(logged)} "
           "logged steps' prompts", wrap=True)
    rep.note("(any difference refuses the run before training)", wrap=True)

    out.mkdir(parents=True, exist_ok=True)
    on_step = progress.training(label, len(step_rows))
    t0 = time.perf_counter()
    losses = []
    note = ""
    restore = (torch.are_deterministic_algorithms_enabled(),
               torch.is_deterministic_algorithms_warn_only_enabled())
    lm.train()
    try:
        with open(out / ".losses.jsonl.tmp", "w", encoding="utf-8") as log:
            for k, rows in enumerate(step_rows):
                mbs = T.micro_batches(rows, enc.lengths, sft_s.token_budget)
                n_scored = sum(enc.scored[i] for i in rows)
                total, why = T.accumulate_or_relax(lm, opt, enc, mbs, n_scored, pad, device,
                                                   f"step {k + 1}")
                note = note or why
                lr_now = opt.param_groups[0]["lr"]
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                losses.append(total / n_scored)
                _write_jsonl_line(log, {"step": k + 1, "loss": losses[-1], "lr": lr_now,
                                        "rows": len(rows), "scored": n_scored,
                                        "micro_batches": len(mbs)})
                on_step(k, losses[-1])
    finally:
        torch.use_deterministic_algorithms(restore[0], warn_only=restore[1])
    (out / ".losses.jsonl.tmp").replace(out / "losses.jsonl")
    state = adapter_state(wrapped)
    meta = {"base_model": loaded.verified.start.base_model, "kind": "sftsame",
            "seed": str(seed), "rank": str(sft_s.rank), "alpha": str(sft_s.alpha),
            "targets": ",".join(ATTENTION_MLP), "start": start_name,
            "start_tensor_digest": loaded.verified.tensor_digest}
    tmp = out / ".adapter.safetensors.tmp"
    save_adapter(tmp, state, meta)
    tmp.replace(out / "adapter.safetensors")
    seconds = time.perf_counter() - t0
    rep.section("Training")
    show = [0, 1, len(losses) - 1] if len(losses) > 3 else list(range(len(losses)))
    rep.table(["step", "loss"], [[i + 1, f"{losses[i]:.4f}"] for i in sorted(set(show))])
    if note:
        rep.kv("determinism note", note, wrap=True)
    rep.kv("wall time", f"{seconds / 60:.1f} min")
    T.write_json(out / "train.json", {
        "label": label, "seed": seed, "start": start_name, "sentence": sentence,
        "settings": _jsonable(asdict(sft_s)), "plan_sha256": digest, "rows": len(records),
        "tokens": sum(enc.lengths), "scored": sum(enc.scored), "steps": len(step_rows),
        "warmup": warm, "init_sha256": init_sha, "adapter_sha256": T.tensors_sha256(state),
        "start_tensor_digest": loaded.verified.tensor_digest, "losses": losses,
        "seconds": seconds, "note": note, "train_files": shas,
        "rl_run": _short_path(rl_dir / "run.json"),
        "rl_run_sha256": hashlib.sha256((rl_dir / "run.json").read_bytes()).hexdigest(),
        "from_rl": {k: rl["settings"][k] for k in FROM_RL},
        "tokenizer": loaded.tokenizer, "tokenizer_revision": loaded.tokenizer_commit})
    rep.close()
    del lm, opt
    _free(device)
    return 0


# -- grpo-check ---------------------------------------------------------------------------------


def run_check(root: Path, quick: bool, sentence: str) -> int:
    """r3a / r3b without a model: the starts' digests, the reward truth table, the shuffle
    check on fixed groups, the plan's kind counts, SFT-same's set (rows, tokens, steps)."""
    from collections import Counter

    from .cli import _quiet_hf
    from .report import Report
    from .rlstart import STARTS, StartMismatch, start_for, start_tokenizer, verify

    _quiet_hf()
    s = G.QUICK if quick else G.MAIN
    bad = 0
    rows, why = [], []
    for name in STARTS:
        for seed in ((1,) if quick else (1, 2, 3)):
            try:
                v = verify(start_for(root, name, seed, quick))
                rows.append([v.start.name, seed, v.file_sha256[:16], v.tensor_digest[:16],
                             "match" if v.start.file_sha256 else "match (digest only)"])
            except (StartMismatch, FileNotFoundError) as e:
                bad += 1
                rows.append([f"quick-{name}" if quick else name, seed, "-", "-", "REFUSED"])
                why.append(str(e)[:300])
    capture = root / "outputs" / f"grpo-check{'-quick' if quick else ''}.txt"
    # a refused start leaves the committed capture as it was: the report goes to stdout only
    rep = Report("tinytools grpo-check" + (" --quick" if quick else ""),
                 out=None if bad else capture)
    rep.header()
    rep.section("The starts, checked against their manifests")
    rep.table(["start", "seed", "file sha256", "tensor digest", "check"], rows)
    for w in why:
        rep.note(w, wrap=True)
    rep.note("A: Qwen2.5-1.5B + post 9's base-arm SFT; B: Qwen2.5-1.5B-Instruct + post 9's "
             "main SFT; each against its checkpoints.json (quick: 0.5B stand-ins, each "
             "against its train.json). A mismatch refuses the start.", wrap=True)
    if bad:
        rep.note(f"{bad} start(s) refused; the rest of the check needs them. "
                 f"{capture.relative_to(root)} was not written.", wrap=True)
        rep.close()
        return 1
    rep.section("The reward on a fixed truth table")
    rep.note('Call task: "What is 27 times 348?", reference calculator(27 * 348).')
    rep.note('No-fit task: one tool (calculator), "What\'s the weather in Oslo?".')
    rep.blank()
    rows = []
    for c, strict, partial, tagfree in G.truth_rows():
        end = {G.ENDED_TURN: "im_end", G.ENDED_OTHER: "eot", G.CAPPED: "cap"}[c.ended]
        rows.append(["call" if c.call_task else "no fit", c.label, end, f"{strict:g}",
                     f"{partial:.3g}", f"{tagfree:g}"])
    rep.table(["task", "reply", "end", "strict", "partial", "tagfree"], rows)
    rep.note("end: im_end = ended at <|im_end|>; eot = at <|endoftext|>; cap = cut off. "
             "strict is the reward; partial is stage 2's; tag-free is the strict rule on "
             "the tag-free reading of the reply, for contrast (never rewarded).", wrap=True)
    pools, shas = load_pools(root)
    rep.section("Partial credit's floor, per reference shape")
    refs = [t["reference"] for k in G.CALL_KINDS for t in pools[k]]
    floors = G.tool_floors(refs)
    rows = [[f.tool, " ".join(KEY_SHORT.get(k, k) for k in f.keys), f"{f.refs:,}",
             _span(f.floor), "-" if f.one_right is None else _span(f.one_right)]
            for f in floors]
    rep.table(["tool", "argument keys", "refs", "floor", "one right"], rows)
    lo = min(f.ungated[0] for f in floors)
    hi = max(f.ungated[1] for f in floors)
    rep.kv("all wrong, the rule before (ungated)", _span((lo, hi)) + " on every shape")
    rep.kv("references with no arguments", sum(1 for r in refs if not r["arguments"]))
    rep.note("Every train reference call, grouped by shape (the tool and its argument "
             "keys), each as a reply with the right name. floor = partial reward with every "
             "value wrong (each changed so the tool does something else); one right = the "
             "first key's value right, the rest wrong (- for one argument); ungated = the "
             "all-wrong reply with the key half always paid, for contrast. A value is right "
             "when the reference call with only that argument replaced does what the "
             "reference does, as execution match runs it (a phone by its digits, a title by "
             "its words). A range is shown as one number when every reference agrees. A "
             "reference with no arguments is refused (there are none). Keys: att = "
             "attendees, dur = duration_minutes, start = start_time, new = new_title, "
             "expr = expression, poly = polynomial.", wrap=True)
    rep.section("The shuffle control on fixed groups")
    before = [[1, 0, 0, 0, 0, 0, 0, 1], [0] * 8, [1] * 8, [1, 1, 0, 1, 0, 1, 1, 0]]
    after = G.shuffle_within_groups(before, seed=1, step=1)
    same, moved, n = G.shuffle_check(before, after)
    for b, a in zip(before, after, strict=True):
        rep.note(f"{' '.join(map(str, b))}  ->  {' '.join(map(str, a))}")
    rep.kv("every group's rewards kept", "yes" if same else "NO")
    rep.kv("mixed groups before, after", f"{G.mixed(before)}, {G.mixed(after)}")
    rep.kv("replies whose reward moved", f"{moved} of {n}")
    sizes = {k: len(v) for k, v in pools.items()}
    rep.section("The prompt plan (seeds 1-3)")
    rep.kv("train tasks per kind", " / ".join(str(sizes[k]) for k in G.ALL_KINDS))
    for seed in (1, 2, 3):
        plan = G.plan_prompts(seed, s.steps, s.prompts, s.mix(), sizes)
        c = Counter(k for st in plan for k, _ in st)
        rep.kv(f"seed {seed}: prompts per kind", " / ".join(str(c[k]) for k in G.ALL_KINDS))
        rep.kv(f"seed {seed}: plan sha256", plan_digest(plan, pools)[:16])
    rep.note("Kinds: choose+fill / tricky args / no tool fits / one tool, fits / one tool, "
             f"no fit; weights {' / '.join(str(s.mix()[k]) for k in G.ALL_KINDS)}; "
             f"{s.steps} steps x {s.prompts} prompts.", wrap=True)
    rep.section("SFT on the same prompts: the set (seed 1)")
    tok, commit, tok_name = start_tokenizer(start_for(root, "A", 1, quick))
    rep.kv("tokenizer (start A's, pinned)", f"{tok_name} @ {commit[:12]}", wrap=True)
    plan = G.plan_prompts(1, s.steps, s.prompts, s.mix(), sizes)
    recs = sft_same_records(plan, pools, tok, sentence)
    rep.kv("rows", f"{len(recs):,}")
    rep.kv("tokens, tokens trained", f"{sum(r['n_tokens'] for r in recs):,}, "
           f"{sum(r['n_trained'] for r in recs):,}")
    rep.kv("optimizer steps", f"{s.steps} (one epoch, {s.prompts} rows a step)")
    rep.kv("decline sentence", f'"{sentence}"', wrap=True)
    rep.kv("rows with the decline sentence",
           f"{sum(1 for r in recs if not r['messages'][-1].get('tool_calls')):,}")
    rep.close()
    return 1 if bad else 0
