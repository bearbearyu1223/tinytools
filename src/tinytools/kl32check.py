"""``grpo-kl32-check``: grpo-kl32's validation on the quick start (Han, 2026-11-25), before
any seed run. A pipeline and numerics check on Qwen2.5-0.5B, not a result.

It trains (once) a quick GRPO run into ``outputs/kl32check-quick/quick-A-rl-seed1`` (3
steps, seed 1, the quick settings: lr 1e-5) with token ids stored, runs ``grpo-kl32`` on
it end to end, and then:

1. **B = 0**: every adapter's B zeroed, the KL on the run's groups is exactly 0;
2. **float64**: on the CPU, an independent float64 computation (the start's weights in
   float64, ``(alpha / r) B A`` merged into them in float64, full sequences, float64
   log-softmax) against the float32 path, on one group. Not fully float64: Hugging
   Face's Qwen2 computes RMSNorm and RoPE in float32 internally (modeling_qwen2.py
   RMSNorm.forward and RotaryEmbedding.forward); patching both to float64 moved the
   mean by 2e-6 (measured once, 2026-11-25), far below the 3.5e-4 gap to float32;
3. **s^2**: the trained adapter's B scaled by 1, 1/2, 1/4: the KL's ratios ~4;
4. **the review's contrast**: the quick-B start merged in **bf16** (as on CUDA), a new
   LoRA (seed 1) with |B| ~ 1e-5 set three ways: by hand, every entry +/-1e-5 with a
   random sign (the T3 review's setup); by one GRPO step at lr 1e-5 on quick-B RL seed
   1's step-1 groups with their advantages (one group of four mixed); and by the same
   step with the advantages zeroed (the KL term's gradient alone). For each, the KL
   training would log (bf16 passes, k3, its aggregation) against the same estimator in
   float32, and grpo-kl32's exact number. The bar (bf16 k3 >= 100x fp32 k3) is on the
   review's B; the steps' ratios are printed as findings. (quick-A earns no reward in
   3 steps, so its groups can't train a mixed step; quick-B's run predates stored ids,
   so its replies are retokenized from their text: a training batch, the KL read on
   those same ids.) On this machine's device: MPS has bf16 matmuls, the CPU's are
   single-threaded (~20 min here);
5. **the reference**: the rebuilt start's digest equals the one the run recorded;
   rebuilding it in bf16 (another dtype history), or from the other quick start, is
   refused.

Check 2 runs on the CPU (MPS has no float64); 1, 3, 4 and 5 on this machine's device.
Every model is freed (gc, then the backend's cache) after each check: without that, MPS's
driver memory passed the machine's recommended maximum (23 GB of 17) and check 4's
real-step row came out silently wrong (0, 1.1e-7, 9.7e-7 in three runs; 5.27e-4 in a
fresh process, on MPS and on the CPU alike).
Nothing here is CUDA-specific (on CUDA the same code runs; TF32 is off inside the
float32 passes). Writes ``outputs/grpo-kl32-check-quick.txt``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

TREE = "kl32check"
LABEL = "quick-A-rl-seed1"


def _flat(x: list[list[float]]) -> list[float]:
    return [v for r in x for v in r]


def _mean(x: list[float]) -> float:
    return sum(x) / len(x)


def _kl64(pair, group) -> list[float]:
    """Check 2's independent float64 KL per reply position (module doc), CPU."""
    import torch

    ref = copy.deepcopy(pair.model)
    for name, mod in pair.wrapped.items():
        parent = ref.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], copy.deepcopy(mod.base))
    ref = ref.double()
    out_ref = []
    with torch.no_grad():
        for r in group.replies:
            ids = torch.tensor([group.prompt + r])
            pos = slice(len(group.prompt) - 1, len(group.prompt) + len(r) - 1)
            out_ref.append(torch.log_softmax(ref(ids).logits[0, pos].double(), -1))
        for name, mod in pair.wrapped.items():  # the policy: the delta merged in float64
            ref.get_submodule(name).weight += mod.scaling * (mod.B.double() @ mod.A.double())
        out = []
        for r, lq in zip(group.replies, out_ref, strict=True):
            ids = torch.tensor([group.prompt + r])
            pos = slice(len(group.prompt) - 1, len(group.prompt) + len(r) - 1)
            lp = torch.log_softmax(ref(ids).logits[0, pos].double(), -1)
            out.extend((lp.exp() * (lp - lq)).sum(-1).tolist())
    del ref
    return out


def _bf16_logged_kl(model, wrapped, groups, pad, device) -> float:
    """The KL training logs (rlrun.grpo_update's reference and policy passes, k3, each
    reply's token mean averaged), in the model's dtype."""
    import torch

    from .rlrun import _collate, adapters_off, reply_logprobs

    means = []
    with torch.no_grad():
        for g in groups:
            rows = list(range(len(g.replies)))
            ids, attn, keep = _collate([g.prompt] * len(rows), g.replies, rows, pad, device)
            with adapters_off(wrapped):
                ref = reply_logprobs(model, ids, attn, keep)
            pol = reply_logprobs(model, ids, attn, keep)
            d = ref - pol
            k3 = torch.exp(d) - d - 1
            for part in k3.split([len(r) for r in g.replies]):
                means.append(part.mean().item())
    return _mean(means)


def run_check(root: Path) -> int:
    import torch

    from . import kl32 as K
    from . import progress
    from .cli import _quiet_hf
    from .device import get_device
    from .report import Report
    from .rlrun import _free, run_grpo, tree_dir

    _quiet_hf()
    base = tree_dir(root, TREE, True)
    run_dir = base / LABEL
    if not (run_dir / "run.json").exists():
        progress.status("training the quick run grpo-kl32 reads (3 steps, ids stored)")
        code = run_grpo(root, True, "A", 1, "rl", {}, None, tree=TREE,
                        out_capture=base / "grpo-train.txt")
        if code:
            return code
    progress.status("grpo-kl32 on it, end to end")
    K.run_kl32(root, True, "A", 1, "rl", tree=TREE, out_capture=base / "grpo-kl32.txt")
    got = json.loads((run_dir / "kl32.json").read_text())
    run = json.loads((run_dir / "run.json").read_text())
    steps = K._read_jsonl(run_dir / "steps.jsonl")
    rolls = K._read_jsonl(run_dir / "rollouts.jsonl")
    groups = K.groups_from_trace(steps, rolls)
    device = get_device()
    rep = Report("tinytools grpo-kl32-check --quick",
                 out=root / "outputs" / "grpo-kl32-check-quick.txt")
    rep.header()
    ok_all = []

    def verdict(ok: bool) -> str:
        ok_all.append(ok)
        return "yes" if ok else "NO"

    rep.section("The run read, and grpo-kl32 on it")
    rep.kv("run", f"outputs/{TREE}-quick/{LABEL} ({run['settings']['steps']} steps, "
           f"lr {run['settings']['lr']:g}, {run['dtype']}, {run['device']})", wrap=True)
    rep.kv("groups, replies, reply tokens", f"{got['groups']}, {got['replies']}, "
           f"{got['tokens']}")
    rep.kv("exact KL per token (float32)", K._e(got["kl_token_mean"]))
    rep.kv(f"KL as logged ({run['dtype']})", K._e(got["logged_kl_mean"]))

    # 5: the reference (load_pair raises on any mismatch)
    progress.status("check 5: the reference, and two wrong ones")
    rep.section("5. The reference is the start training used")
    pair = K.load_pair(root, run_dir, device)
    for k, v in pair.lines:
        rep.kv(k, v, wrap=True)
    rep.kv("digest equals run.json's", verdict(pair.reference_sha256 == run["reference_sha256"]))
    pair = None
    _free(device)
    for what, kw in (("rebuilt in bfloat16", {"dtype_override": torch.bfloat16}),
                     ("the other quick start (B)", {"start_override": "B"})):
        try:
            K.load_pair(root, run_dir, device, **kw)
            rep.kv(what, verdict(False) + ": accepted")
        except K.Kl32Error as e:
            verdict(True)
            rep.kv(what, "refused: " + str(e).split("KL reference: ", 1)[-1], wrap=True)
        except Exception as e:  # noqa: BLE001 - e.g. quick-B not built here
            rep.kv(what, f"not run ({type(e).__name__}: {str(e)[:60]})", wrap=True)
        _free(device)

    # 1: B = 0
    progress.status("check 1: B = 0")
    rep.section("1. B = 0 gives KL exactly 0")
    pair = K.load_pair(root, run_dir, device)
    with torch.no_grad():
        for m in pair.wrapped.values():
            m.B.zero_()
    s0 = K.measure(pair, groups, device)
    rep.kv("groups, reply tokens", f"{len(groups)}, {s0.tokens}")
    rep.kv("exact KL sum, k3 sum", f"{s0.kl:.3g}, {s0.k3:.3g}")
    rep.kv("both exactly 0", verdict(s0.kl == 0.0 and s0.k3 == 0.0))

    # 3: s^2
    progress.status("check 3: KL ~ s^2")
    rep.section("3. Scaling the delta by s scales the KL by s^2")
    pair = K.load_pair(root, run_dir, device)
    trained = {n: m.B.detach().clone() for n, m in pair.wrapped.items()}
    vals = {}
    for s in (1.0, 0.5, 0.25):
        with torch.no_grad():
            for n, m in pair.wrapped.items():
                m.B.copy_(trained[n] * s)
        vals[s] = K.measure(pair, groups, device).means()["kl_token_mean"]
        rep.kv(f"s = {s:g}", K._e(vals[s]))
    r1, r2 = vals[1.0] / vals[0.5], vals[0.5] / vals[0.25]
    rep.kv("KL(1) / KL(1/2), KL(1/2) / KL(1/4)", f"{r1:.4f}, {r2:.4f}")
    rep.kv("both within 1% of 4", verdict(abs(r1 / 4 - 1) < 0.01 and abs(r2 / 4 - 1) < 0.01))
    pair = None
    _free(device)

    # 2: float64, CPU
    progress.status("check 2: an independent float64 computation (CPU)")
    rep.section("2. Float64 agrees (CPU, one group)")
    cpu = torch.device("cpu")
    pair = K.load_pair(root, run_dir, cpu)
    g = groups[0]
    kl32_vals, _ = K.group_kl(pair.model, pair.wrapped, g.prompt, g.replies, pair.pad, cpu)
    a = _flat(kl32_vals)
    b = _kl64(pair, g)
    worst = max(abs(x - y) / abs(y) for x, y in zip(a, b, strict=True) if y != 0)
    rep.kv("group", f"step {g.step} slot {g.slot}: {len(g.replies)} replies, {len(a)} tokens")
    rep.kv("mean KL, float32 / float64", f"{K._e(_mean(a))} / {K._e(_mean(b))}")
    rel = abs(_mean(a) / _mean(b) - 1)
    rep.kv("relative difference: mean, worst token", f"{rel:.1e}, {worst:.1e}")
    rep.kv("mean within 1e-3", verdict(rel < 1e-3))
    rep.note("float64 here is Hugging Face's Qwen2 in float64, which still computes "
             "RMSNorm and RoPE in float32 inside (modeling_qwen2.py); both patched to "
             "float64 moved the mean by 2e-6 (measured once, 2026-11-25).", wrap=True)
    rep.note("float32 reads ~4e-4 low here, a relative shrink constant from s = 1/4 to "
             "16 (not a floor), from the float32 transformer body (the head and the KL "
             "arithmetic account for 5e-5). The bar was 1e-4 at first; it failed at "
             "3.5e-4 and was set to 1e-3 after that diagnosis.", wrap=True)
    pair = None
    _free(device)

    # 4: the review's contrast, and real steps, on quick-B's mixed step-1 groups
    progress.status("check 4: bf16 as logged vs float32 (the review's B, two real steps)")
    rep.section("4. |B| ~ 1e-5: bf16 as logged vs float32")
    first = _b_groups(root)
    share = sum(a != 0 for g in first for a in g.advantages) / sum(
        len(g.advantages) for g in first)
    rows = {}
    for kind in ("review", "kl-only", "step"):
        rows[kind] = _contrast(root, first, device, kind)
        _free(device)
    rep.kv("start, LoRA", f"quick-B merged in bfloat16 (as on CUDA), new LoRA seed 1; "
           f"{device.type}", wrap=True)
    rep.kv("replies", f"quick-B RL seed 1's step 1: {len(first)} groups, "
           f"{rows['step']['replies']} replies, {rows['step']['tokens']} reply tokens; "
           f"nonzero advantages {100 * share:.0f}%", wrap=True)
    names = {"review": "review, by hand", "kl-only": "step, adv zeroed",
             "step": "step, run's adv"}
    rep.table(["B", "adv", "mean |B|", "bf16 k3", "fp32 k3", "fp32 KL"],
              [[names[k], "-" if k == "review" else
                f"{100 * (share if k == 'step' else 0):.0f}%", f"{r['b']:.2e}",
                K._e(r["bf16"]), K._e(r["k3"]), K._e(r["kl"])] for k, r in rows.items()])
    rep.note("adv = nonzero advantages; bf16 k3 = the KL training would log (bf16 passes, k3 at the drawn token, "
             "each reply's mean averaged); fp32 k3 = the same estimator and aggregation "
             "in float32; fp32 KL = grpo-kl32's exact number (per token, over the "
             "vocabulary). Review: every B entry +/-1e-5 with a random sign (generator "
             "seed 0), as the T3 review set it. Steps: one GRPO update "
             "(rlrun.grpo_update, lr 1e-5) on these replies; with the advantages zeroed "
             "its gradient is the KL term's alone. quick-B's run predates stored ids: "
             "its replies are retokenized from their text here (a training batch, the "
             "KL then read on those same ids); quick-A's run earns no reward (every "
             "advantage 0), so it can't give a mixed batch.", wrap=True)
    rv = rows["review"]
    ratio = rv["bf16"] / max(rv["k3"], 1e-30)
    rep.kv("review's B: bf16 k3 / fp32 k3", f"{ratio:.0f}x")
    rep.kv("the review's contrast (>= 100x)", verdict(ratio >= 100))
    for k in ("kl-only", "step"):
        r = rows[k]
        rep.kv(f"{names[k]}: bf16 / fp32 k3",
               f"{r['bf16'] / max(r['k3'], 1e-30):.2g}x (a finding, no bar)", wrap=True)
    rep.note("The T3 review measured bf16 2.46e-3 vs float32 1.43e-6 with that B on one "
             "decline reply (0.5B Instruct).", wrap=True)

    rep.section("Summary")
    rep.kv("checks that hold", f"{sum(ok_all)} of {len(ok_all)}")
    rep.close()
    return 0 if all(ok_all) else 1


def _b_groups(root: Path):
    """quick-B RL seed 1's step-1 groups (``outputs/grpo-quick``): prompts rebuilt from the
    tasks, replies retokenized from their text (that run kept no ids), the stop token
    added back where the reply ended at it, the run's advantages."""
    from . import grpo as G
    from . import kl32 as K
    from . import ours
    from .rlrun import load_pools
    from .rlstart import start_for, start_tokenizer

    tok, _, _ = start_tokenizer(start_for(root, "B", 1, True))
    pools, _ = load_pools(root)
    by_id = {t["id"]: t for k in pools for t in pools[k]}
    rolls = [r for r in K._read_jsonl(root / "outputs" / "grpo-quick" / "quick-B-rl-seed1" /
                                      "rollouts.jsonl") if r["step"] == 1]
    end = tok.convert_tokens_to_ids(G.END)
    out: dict[str, K.Group] = {}
    for r in rolls:
        g = out.setdefault(r["task"], K.Group(1, len(out), r["task"], tok(
            ours.prompt(tok, by_id[r["task"]]), add_special_tokens=False)["input_ids"],
            [], []))
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        g.replies.append(ids + ([end] if r["ended"] == G.ENDED_TURN else []))
        g.advantages.append(r["advantage"])
    return list(out.values())


def _contrast(root: Path, first, device, kind: str) -> dict:
    """Check 4, one row: the quick-B start merged in bf16, a new LoRA (seed 1) whose B is
    set by hand (``review``) or by one GRPO step on ``first`` with its advantages
    (``step``) or with them zeroed (``kl-only``); the bf16 KL as training logs it, then
    the same model upcast to float32 and grpo-kl32's numbers."""
    import torch

    from . import grpo as G
    from . import kl32 as K
    from .lora import ATTENTION_MLP, adapter_state, inject_lora, trainable_parameters
    from .rlrun import grpo_update
    from .rlstart import load_start, start_for

    s = G.QUICK
    loaded = load_start(start_for(root, "B", 1, True), device, torch.bfloat16)
    lm, pad = loaded.model, pair_pad(loaded)
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=s.rank, alpha=s.alpha,
                          generator=torch.Generator().manual_seed(1))
    if kind == "review":
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for m in wrapped.values():
                sign = torch.randint(0, 2, tuple(m.B.shape), generator=g).float() * 2 - 1
                m.B.copy_((sign * 1e-5).to(m.B.device))
    else:
        opt = torch.optim.AdamW(trainable_parameters(lm), lr=s.lr, betas=s.betas, eps=s.eps,
                                weight_decay=s.weight_decay)
        adv = [a if kind == "step" else 0.0 for x in first for a in x.advantages]
        grpo_update(lm, wrapped, opt, [x.prompt for x in first for _ in x.replies],
                    [r for x in first for r in x.replies], adv, s, pad, device)
    b = _mean([m.B.abs().mean().item() for m in wrapped.values()])
    bf16 = _bf16_logged_kl(lm, wrapped, first, pad, device)
    state = adapter_state(wrapped)
    lm.float()  # the same start, upcast; the same adapter in float32
    with torch.no_grad():
        for n, m in wrapped.items():
            m.A.copy_(state[f"{n}.A"].to(m.A.device))
            m.B.copy_(state[f"{n}.B"].to(m.B.device))
    sums = K.measure(K.Pair(loaded.tok, lm, wrapped, [], "", pad), first, device)
    m32 = sums.means()
    return {"b": b, "bf16": bf16, "k3": m32["k3_reply_mean"], "kl": m32["kl_token_mean"],
            "replies": sums.replies, "tokens": sums.tokens}


def pair_pad(loaded) -> int:
    tok = loaded.tok
    return tok.pad_token_id if tok.pad_token_id is not None else \
        tok.convert_tokens_to_ids("<|im_end|>")
