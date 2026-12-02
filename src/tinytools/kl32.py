"""Stage 2 rule 4's KL, recomputed in float32 (``grpo-kl32``; added after a review, 2026-11-25).

**Why.** The KL ``grpo-train`` logs is computed in the run's dtype, bf16 on the GPU. With
|B| ~ 1e-5 the bf16 logged KL reads about the same whatever the movement (MPS bf16,
``grpo-kl32-check``: 1.0e-4 to 1.7e-4 on quick-B while the float32 k3 runs from 1.3e-8
to 5.5e-3; ~1.2e-3 on quick-A), so it is not usable for rule 4 ("kept the habit with
low movement from the start"), which reads this recomputation instead.

**The reference** is the start training used as its KL reference, rebuilt the way
training built it: :func:`rlstart.load_start` on the start named in run.json (the SFT
adapter verified against its manifest, ``checkpoints.json``; quick: its train.json), the
base loaded **in the dtype the run recorded** (bf16 on CUDA, float32 on a Mac) and the SFT
adapter merged as ``lora.merge_into`` does (``W + (alpha / r) B A`` in float32, cast to
that dtype once). Refused unless the adapter's digest is run.json's
``start_tensor_digest`` and the merged weights' digest is run.json's
``reference_sha256`` (a run from before that field: the same device type and dtype are
required instead, and the capture says the digest was not recorded). Then every weight
is upcast to float32 (exact: bf16 -> float32 loses nothing), so the reference **is** the
training reference, run in float32.

**The policy** is that float32 start plus the run's final RL adapter (its digest checked
against run.json's ``adapter_sha256``), loaded into float32 ``A`` and ``B``: each adapted
layer computes ``W x + (alpha / r) B (A x)`` with every operand float32, so the delta is
never rounded through bf16. The reference is the same model with the adapters' scaling
set to 0 (``base(x) + 0``, as training's reference): with ``B = 0`` the two passes are the
same operations on the same numbers and the KL is exactly 0.

**Float32, genuinely.** The model's parameters are checked to be float32, autocast must be
off, TF32 is switched off for the computation (``torch.backends.cuda.matmul.allow_tf32``,
``torch.backends.cudnn.allow_tf32``, float32 matmul precision "highest"; restored after;
the flags only matter on CUDA), and every logits tensor is checked to be float32 before
the log-softmax. Nothing is computed in bf16 and cast up.

**Data.** The run's rollouts from its last 50 steps (fewer if it has fewer), with the
token ids the update read: each reply's ``ids`` (rollouts.jsonl) and each slot's
``prompt_ids`` (steps.jsonl), stored by ``grpo-train``. Nothing is retokenized; a run
that kept no ids is refused. One group (a prompt and its G replies) at a time: the
prompt runs once and its KV cache is repeated over the G replies (equal to the full
sequences, checked in ``tests/test_kl32.py``), once with the adapters off and once on.

**Quantities.** Per reply position, exact ``KL(policy || reference) = sum_v p_v (log p_v -
log q_v)`` over the full vocabulary (float32 log-softmax); its mean over every reply
token of the last 50 steps is rule 4's number. Beside it on the same tokens: the sampled
k3 estimate ``exp(log q - log p) - (log q - log p) - 1`` at the token drawn (the
estimator training uses), as a token mean and as training aggregates it (each reply's
token mean, averaged over replies), and the KL the run logged over the same steps.
Note the logged KL of step t is the policy before step t's update on step t's replies;
this one is the final adapter on all of them.

Writes ``<run>/kl32.json`` and the capture ``outputs/grpo-kl32-<label>.txt``.
Validation: ``tests/test_kl32.py`` (a tiny random model) and ``grpo-kl32-check`` (the
quick start on this machine).
"""

from __future__ import annotations

import json
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

KL32_STEPS = 50  # rule 4: the last 50 steps
CHUNK = 512  # reply positions per output-head chunk (logits: CHUNK x vocab, float32)


class Kl32Error(RuntimeError):
    """The run can't be read this way (no token ids, a different start, ...): refuse."""


# -- the trace ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Group:
    step: int
    slot: int
    task: str
    prompt: list[int]
    replies: list[list[int]]  # in sample order
    advantages: list[float] = field(default_factory=list)


def last_steps(records: list[dict], k: int = KL32_STEPS) -> list[dict]:
    """The step records of the last ``k`` steps (all of them if there are fewer). Pure."""
    return records[-k:]


def groups_from_trace(steps: list[dict], rollouts: list[dict], k: int = KL32_STEPS) -> \
        list[Group]:
    """The last ``k`` steps' groups, in step and slot order, from the stored ids. Raises
    :class:`Kl32Error` if the trace kept no ids or disagrees with itself. Pure."""
    recs = last_steps(steps, k)
    if not recs:
        raise Kl32Error("the run has no steps")
    if any("prompt_ids" not in r for r in recs):
        raise Kl32Error("steps.jsonl keeps no prompt_ids: a run from before grpo-train "
                        "stored token ids; it can't be recomputed without retokenizing")
    wanted = {r["step"]: r for r in recs}
    groups: dict[tuple[int, int], Group] = {}
    for r in rollouts:
        if r["step"] not in wanted:
            continue
        if "ids" not in r or "slot" not in r:
            raise Kl32Error("rollouts.jsonl keeps no reply ids: a run from before "
                            "grpo-train stored them")
        rec = wanted[r["step"]]
        if rec["tasks"][r["slot"]] != r["task"]:
            raise Kl32Error(f"step {r['step']} slot {r['slot']}: rollout task {r['task']}, "
                            f"the step's {rec['tasks'][r['slot']]}")
        key = (r["step"], r["slot"])
        g = groups.setdefault(key, Group(r["step"], r["slot"], r["task"],
                                         rec["prompt_ids"][r["slot"]], [], []))
        if r["sample"] != len(g.replies):
            raise Kl32Error(f"step {r['step']} slot {r['slot']}: sample {r['sample']} out "
                            "of order")
        if not r["ids"]:
            raise Kl32Error(f"step {r['step']} slot {r['slot']}: an empty reply")
        g.replies.append(list(r["ids"]))
        g.advantages.append(r.get("advantage", 0.0))
    for rec in recs:
        for slot in range(len(rec["tasks"])):
            if (rec["step"], slot) not in groups:
                raise Kl32Error(f"step {rec['step']} slot {slot} has no rollouts")
    return [groups[k] for k in sorted(groups)]


# -- the arithmetic -----------------------------------------------------------------------


def exact_kl(logits_p, logits_q):
    """Per row, ``KL(p || q) = sum_v p_v (log p_v - log q_v)`` over the full last
    dimension, from float32 logits (refused otherwise), all in float32.

    Written in the logit difference ``d = z_p - z_q`` (centred on its q-mean; the KL
    doesn't change when d moves by a constant): ``KL = E_p[d] - log E_q[exp d]``, the
    second term as ``log1p(E_q[expm1 d])`` when every |d| < 1 (else a log-sum-exp).
    Subtracting two log-softmaxes instead makes each one's rounding (~1e-7 x |log q|)
    a first-order error in the KL; in d, rounding of the logits enters only as
    O(|d| x rounding), so a KL of 1e-6 is resolved (tests/test_kl32.py)."""
    import torch

    if logits_p.dtype != torch.float32 or logits_q.dtype != torch.float32:
        raise Kl32Error(f"logits are {logits_p.dtype} / {logits_q.dtype}, not float32")
    lq = torch.log_softmax(logits_q, dim=-1)
    q = lq.exp()
    p = torch.softmax(logits_p, dim=-1)
    d = logits_p - logits_q
    d = d - (q * d).sum(dim=-1, keepdim=True)
    small = torch.log1p((q * torch.expm1(d)).sum(dim=-1))
    big = torch.logsumexp(lq + d, dim=-1)
    tail = torch.where(d.abs().amax(dim=-1) < 1, small, big)
    return (p * d).sum(dim=-1) - tail


def k3(logp_policy, logp_ref):
    """The sampled estimate training uses (``grpo.grpo_objective``):
    ``exp(log q - log p) - (log q - log p) - 1`` at the drawn token."""
    import torch

    d = logp_ref - logp_policy
    return torch.exp(d) - d - 1


@dataclass
class Sums:
    """Running totals over replies: token sums (pooled) and each reply's token means."""

    tokens: int = 0
    replies: int = 0
    kl: float = 0.0  # sum over tokens of the exact KL
    k3: float = 0.0
    kl_reply_means: float = 0.0  # sum over replies of their token mean
    k3_reply_means: float = 0.0

    def add(self, kl_tok: list[float], k3_tok: list[float]) -> None:
        if len(kl_tok) != len(k3_tok) or not kl_tok:
            raise ValueError("one exact KL and one k3 per token, at least one token")
        n = len(kl_tok)
        self.tokens += n
        self.replies += 1
        self.kl += math.fsum(kl_tok)
        self.k3 += math.fsum(k3_tok)
        self.kl_reply_means += math.fsum(kl_tok) / n
        self.k3_reply_means += math.fsum(k3_tok) / n

    def means(self) -> dict:
        t, r = max(1, self.tokens), max(1, self.replies)
        return {"kl_token_mean": self.kl / t, "k3_token_mean": self.k3 / t,
                "kl_reply_mean": self.kl_reply_means / r,
                "k3_reply_mean": self.k3_reply_means / r}


def reference_problems(run: dict, start_digest: str, ref_digest: str, dtype: str,
                       device_type: str) -> list[str]:
    """Why the rebuilt start is not the run's KL reference (empty: it is). ``start_digest``:
    the SFT adapter's (verified against its manifest); ``ref_digest``: the merged
    weights'; ``dtype``: theirs. Pure."""
    out = []
    if run.get("start_tensor_digest") != start_digest:
        out.append(f"the start adapter's digest is {start_digest[:16]}..., the run's "
                   f"{str(run.get('start_tensor_digest'))[:16]}...")
    if run.get("dtype") is not None and run["dtype"] != dtype:
        out.append(f"the start was rebuilt in {dtype}, the run trained in {run['dtype']}")
    if run.get("reference_sha256") is not None:
        if run["reference_sha256"] != ref_digest:
            out.append(f"the merged start's digest is {ref_digest[:16]}..., the run "
                       f"recorded {run['reference_sha256'][:16]}...")
    elif run.get("device") != device_type:
        out.append(f"the run recorded no reference digest and trained on "
                   f"{run.get('device')}, not {device_type}: the merge can't be checked")
    return out


# -- float32, genuinely -----------------------------------------------------------------------


@contextmanager
def strict_fp32(device):
    """TF32 off and float32 matmul precision "highest" (restored after); refuses if
    autocast is on for ``device``'s type."""
    import torch

    if torch.is_autocast_enabled(device.type):
        raise Kl32Error(f"autocast is on for {device.type}: not a float32 computation")
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved[0]
        torch.backends.cudnn.allow_tf32 = saved[1]
        torch.set_float32_matmul_precision(saved[2])


def assert_fp32(model) -> None:
    import torch

    bad = {str(p.dtype) for p in model.parameters() if p.dtype != torch.float32}
    if bad:
        raise Kl32Error(f"model parameters in {sorted(bad)}, not all float32")


def _right_pad(replies: list[list[int]], pad: int, device):
    import torch

    width = max(len(r) for r in replies)
    ids = torch.full((len(replies), width), pad, dtype=torch.int64)
    for i, r in enumerate(replies):
        ids[i, :len(r)] = torch.tensor(r, dtype=torch.int64)
    return ids.to(device)  # int64 stays int64: move only (the MPS bug)


def hidden_cached(model, prompt: list[int], replies: list[list[int]], pad: int, device):
    """The hidden states that predict each reply token, rows in order (``[sum of reply
    lengths, hidden]``): the prompt once, its KV cache repeated over the replies, then the
    replies right-padded (a padded position is seen only by later padded ones)."""
    import torch

    p = torch.tensor([prompt], dtype=torch.int64).to(device)
    out = model.model(input_ids=p, use_cache=True)
    last = out.last_hidden_state[0, -1]
    cache = out.past_key_values
    cache.batch_repeat_interleave(len(replies))
    r = _right_pad(replies, pad, device)
    mask = torch.ones((len(replies), len(prompt) + r.shape[1]), dtype=torch.int64).to(device)
    h = model.model(input_ids=r, attention_mask=mask, past_key_values=cache,
                    use_cache=True).last_hidden_state
    parts = []
    for i, rep in enumerate(replies):
        parts.append(last[None, :])
        parts.append(h[i, :len(rep) - 1])
    return torch.cat(parts, dim=0)


def hidden_plain(model, prompt: list[int], replies: list[list[int]], pad: int, device):
    """The same from full prompt + reply sequences (training's collate and 4-D mask)."""
    from .rlrun import _collate

    rows = list(range(len(replies)))
    ids, attn, keep = _collate([prompt] * len(replies), replies, rows, pad, device)
    h = model.model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
    return h[:, :-1][keep]


def group_kl(model, wrapped: dict, prompt: list[int], replies: list[list[int]], pad: int,
             device, chunk: int = CHUNK, hidden=hidden_cached) -> tuple[list[list[float]],
                                                                       list[list[float]]]:
    """Per reply, the exact KL and the k3 at each of its tokens (policy = the adapters
    on, reference = off). float32 throughout (checked)."""
    import torch

    from .rlrun import adapters_off

    assert_fp32(model)
    targets = torch.tensor([t for r in replies for t in r], dtype=torch.int64).to(device)
    with torch.no_grad(), strict_fp32(device):
        with adapters_off(wrapped):
            h_ref = hidden(model, prompt, replies, pad, device)
        h_pol = hidden(model, prompt, replies, pad, device)
        if h_ref.dtype != torch.float32 or h_pol.dtype != torch.float32:
            raise Kl32Error(f"hidden states are {h_ref.dtype} / {h_pol.dtype}")
        kl_all, k3_all = [], []
        for a in range(0, len(targets), chunk):
            lg_ref = model.lm_head(h_ref[a:a + chunk])
            lg_pol = model.lm_head(h_pol[a:a + chunk])
            kl_all.append(exact_kl(lg_pol, lg_ref))
            tgt = targets[a:a + chunk, None]
            lp = torch.log_softmax(lg_pol, -1).gather(-1, tgt)[:, 0]
            lq = torch.log_softmax(lg_ref, -1).gather(-1, tgt)[:, 0]
            k3_all.append(k3(lp, lq))
            del lg_ref, lg_pol
        kl_flat = torch.cat(kl_all).cpu().tolist()
        k3_flat = torch.cat(k3_all).cpu().tolist()
    out_kl, out_k3, a = [], [], 0
    for r in replies:
        out_kl.append(kl_flat[a:a + len(r)])
        out_k3.append(k3_flat[a:a + len(r)])
        a += len(r)
    return out_kl, out_k3


# -- the start and the adapter --------------------------------------------------------------


@dataclass
class Pair:
    tok: object
    model: object  # float32: the start, with the run's adapter beside it
    wrapped: dict
    lines: list[tuple[str, str]]  # what was checked, as printed
    reference_sha256: str
    pad: int


def load_pair(root: Path, run_dir: Path, device, *, start_override: str | None = None,
              dtype_override=None) -> Pair:
    """The run's KL reference rebuilt and checked, upcast to float32, with the run's final
    adapter in float32 beside it (module doc). ``start_override`` / ``dtype_override``:
    rebuild a different start or in a different dtype (``grpo-kl32-check``: they must be
    refused)."""
    import torch

    from . import train as T
    from .device import dtype_name, set_determinism
    from .lora import ATTENTION_MLP, inject_lora, load_adapter
    from .rlstart import load_start, start_for, weights_sha256

    run = json.loads((run_dir / "run.json").read_text())
    quick = run["start"].startswith("quick-")
    name = start_override or run["start"].removeprefix("quick-")
    dtype = dtype_override or (getattr(torch, run["dtype"]) if run.get("dtype") else None)
    set_determinism(device)  # as grpo-train set it before loading the start
    loaded = load_start(start_for(root, name, run["seed"], quick), device, dtype)
    lm = loaded.model
    got_dtype = dtype_name(next(lm.parameters()).dtype)
    ref_sha = weights_sha256(lm)
    problems = reference_problems(run, loaded.verified.tensor_digest, ref_sha, got_dtype,
                                  device.type)
    if problems:
        raise Kl32Error(f"{run_dir.name}: not the run's KL reference: " + "; ".join(problems))
    lm.float()  # every weight upcast; exact from bf16
    state, meta = load_adapter(run_dir / "adapter.safetensors")
    if T.tensors_sha256(state) != run["adapter_sha256"]:
        raise Kl32Error(f"{run_dir}/adapter.safetensors is not the adapter run.json records")
    s = run["settings"]
    if (float(meta["alpha"]), int(meta["rank"])) != (float(s["alpha"]), int(s["rank"])):
        raise Kl32Error("the adapter's rank / alpha are not the run's settings")
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=int(s["rank"]), alpha=float(s["alpha"]),
                          generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        for n, m in wrapped.items():
            m.A.copy_(state[f"{n}.A"].to(torch.float32).to(device))  # dtype, then device
            m.B.copy_(state[f"{n}.B"].to(torch.float32).to(device))
    if len(state) != 2 * len(wrapped):
        raise Kl32Error("the adapter's modules are not the ones the run adapts")
    assert_fp32(lm)
    tok = loaded.tok
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else end_id
    lines = [("start", f"{loaded.verified.start.name}, SFT seed {run['seed']}"),
             ("start adapter digest", f"{loaded.verified.tensor_digest[:16]}... matches "
                                      "the manifest and run.json"),
             ("start rebuilt in", f"{got_dtype} (the run's dtype), merge in float32"),
             ("merged start digest", f"{ref_sha[:16]}... " + (
                 "matches run.json" if run.get("reference_sha256") else
                 f"(not recorded by the run; same device type, {device.type})")),
             ("then upcast to", "float32 (every weight)"),
             ("RL adapter digest", f"{run['adapter_sha256'][:16]}... matches run.json"),
             ("RL adapter", f"r{s['rank']}, alpha {float(s['alpha']):g}, A and B float32")]
    return Pair(tok, lm, wrapped, lines, ref_sha, pad)


def measure(pair: Pair, groups: list[Group], device, on_group=None) -> Sums:
    """Exact KL and k3 over every reply of ``groups``."""
    sums = Sums()
    for i, g in enumerate(groups):
        kl, k3s = group_kl(pair.model, pair.wrapped, g.prompt, g.replies, pair.pad, device)
        for a, b in zip(kl, k3s, strict=True):
            sums.add(a, b)
        if on_group:
            on_group(i)
    return sums


# -- grpo-kl32 ----------------------------------------------------------------------------


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x]


def _e(x: float) -> str:
    return f"{x:.3e}"


def run_kl32(root: Path, quick: bool, start: str, seed: int, arm: str, ablation: str = "",
             tree: str = "grpo", skip_done: bool = False,
             out_capture: Path | None = None) -> int:
    """``grpo-kl32``: the float32 KL of one finished run (module doc)."""
    from . import progress
    from .cli import _quiet_hf
    from .device import get_device, sync
    from .report import Report
    from .rlrun import _free, capture, run_label, tree_dir

    start_name = f"quick-{start}" if quick else start
    label = run_label(start_name, arm, seed, ablation)
    run_dir = tree_dir(root, tree, quick) / label
    if not (run_dir / "run.json").exists():
        sys.exit(f"{run_dir} holds no finished run (run.json): grpo-train first")
    if skip_done and (run_dir / "kl32.json").exists():
        sys.stderr.write(f"{label}: kl32.json there already; skipped\n")
        return 0
    steps = _read_jsonl(run_dir / "steps.jsonl")
    try:
        groups = groups_from_trace(steps, _read_jsonl(run_dir / "rollouts.jsonl"))
    except Kl32Error as e:
        sys.exit(f"grpo-kl32 refuses {label}: {e}")
    recs = last_steps(steps)
    run = json.loads((run_dir / "run.json").read_text())
    _quiet_hf()
    device = get_device()
    progress.status(f"rebuilding {label}'s start and adapter in float32")
    try:
        pair = load_pair(root, run_dir, device)
    except Kl32Error as e:
        sys.exit(f"grpo-kl32 refuses: {e}")
    on = progress.items(f"kl32 {label}: groups (a prompt and its replies)", len(groups))
    sync(device)
    t0 = time.perf_counter()
    sums = measure(pair, groups, device, on_group=lambda i: on(i + 1))
    sync(device)
    seconds = time.perf_counter() - t0
    m = sums.means()
    logged = sum(r["kl"] for r in recs) / len(recs)
    rep = Report(f"tinytools grpo-kl32 ({label})" + (" --quick" if quick else ""),
                 out=out_capture or capture(root, "grpo-kl32", label))
    rep.header()
    rep.section("The reference and the policy, rebuilt in float32")
    for k, v in pair.lines:
        rep.kv(k, v, wrap=True)
    rep.kv("TF32, autocast", "off, off (matmul precision highest)")
    rep.kv("logits, log-softmax", "float32 (checked), float32")
    rep.section("KL(policy || start) over the last steps' replies")
    rep.kv("steps", f"{recs[0]['step']}-{recs[-1]['step']} ({len(recs)} of {len(steps)})")
    rep.kv("groups, replies, reply tokens", f"{len(groups)}, {sums.replies}, {sums.tokens}")
    rep.kv("exact KL, mean per token (rule 4)", _e(m["kl_token_mean"]))
    rep.kv("k3 sampled, mean per token", _e(m["k3_token_mean"]))
    rep.kv("exact KL, mean of reply means", _e(m["kl_reply_mean"]))
    rep.kv("k3 sampled, mean of reply means", _e(m["k3_reply_mean"]))
    rep.kv(f"KL as logged ({run.get('dtype', '?')}), not used", _e(logged))
    rep.note("Exact: sum over the vocabulary at each reply position; k3: at the token "
             "drawn. 'Mean of reply means' is how training aggregates its logged KL "
             "(each reply's token mean, averaged); the logged value at step t is the "
             "policy before that step's update, the rows above are the final adapter.",
             wrap=True)
    rep.kv("wall time", f"{seconds / 60:.1f} min")
    rep.close()
    out = {"label": label, "steps": [recs[0]["step"], recs[-1]["step"]],
           "groups": len(groups), "replies": sums.replies, "tokens": sums.tokens, **m,
           "logged_kl_mean": logged, "logged_dtype": run.get("dtype"),
           "reference_sha256": pair.reference_sha256,
           "reference_recorded": run.get("reference_sha256") is not None,
           "adapter_sha256": run["adapter_sha256"], "device": device.type,
           "precision": "float32; TF32 off; autocast off", "seconds": seconds}
    tmp = run_dir / ".kl32.json.tmp"
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(run_dir / "kl32.json")
    pair = None  # noqa: F841
    _free(device)
    return 0
