"""Post 11's start in fp32 (plan §3c "Precision", D24 (i)).

**The start** is Qwen2.5-1.5B-Instruct with WU4's first-move warm-up at dose 3 merged in
(:data:`START_ADAPTER`, tensors sha256 :data:`gates.START_SHA`). Every laptop reading of
it (K0i-3, P-AS, LC1-LC3) ran in float32 on MPS. On CUDA, post 10 loaded bf16 weights,
and :func:`lora.merged_weight` computes ``(W.float() + s·BA).to(W.dtype)``: merged into
bf16 weights the dose-3 change keeps only part of itself along its own direction (the
rest rounds away), so a bf16 merge would train a lighter start than the one the gates
read. The fix the plan chose, (b): **load the base in float32, merge in float32, run in
float32.**

**The fp32 path** (:func:`load_chain`): the tokenizer, the base model loaded on the CPU in
``dtype`` (float32 by default, whatever the device prefers), each adapter of the chain
merged in order with :func:`lora.merge_into` **on the CPU** (the start; for SFT->RL, then
its SFT adapter, the same way), then the model moved to the device. On the CPU the merge
reads the same stored weights and the same adapter on a Mac and on a Lambda GPU box, so
the merged weights equal the laptop's up to the CPU's own float32 rounding; their digest
is printed (:func:`rlstart.weights_sha256`) so a run can compare. ``dtype`` bfloat16 is
the contrast: the same chain merged into bf16 weights, as post 10 merged.
:func:`set_matmul` sets CUDA's TF32 matmuls (:data:`CUDA_TF32`, on: the plan prices fp32
on an A100 with TF32 matmuls; it is a kernel difference, which the logprob check below
measures) after the merge, and returns the line a Setup block prints.

**The merge's "kept" share** (:func:`kept_parts`, :func:`merge_kept`): per adapted
module, ``d = s·BA`` in float32 and ``M = (W + d)`` cast to ``dtype``; kept is the
projection of what the merge actually changed (``M - W``) on ``d``, over its squared
norm, summed over every module: ``Σ (M - W)·d / Σ d·d``. 1 when nothing rounds away
(float32: up to float32's own rounding, printed 1.000); the same measure with the merge
cast to bfloat16, from a one-off script not in this repo, gave 0.639 for dose 3 (25.9% of
the elements changed). ``W`` is read from
the model's stored safetensors (bf16 for Qwen2.5), as both paths load it.

**The logprob check (Milestone 1 item (0)).** ``tinytools milestone11 --logprob-ref``
(laptop) plays the oracle's whole episode, from the request, on 20 gate tasks
(:func:`logprob_tasks`: the gate kinds in turn) through the rollout, and saves each
episode's token ids, its assistant mask, and every position's log-probability under the
laptop's fp32 cold model and fp32 start (:func:`sequence_logprobs`, one episode at a
time, no padding). ``--logprob-check FILE`` (CUDA, Milestone 1) scores the same ids with
the CUDA cold model and fp32 start. **Item (0) passes** (plan §3c, amended
2026-12-10; :func:`merge_passes`) when the CUDA fp32 merge matches the exact merge within
rounding (:func:`merge_drift`'s readout: no element further from ``W + s·BA`` summed in
float64 and rounded once than one float32 ulp at its module's scale, :func:`beyond_ulp`;
the laptop's own merge: max 3.0e-08, 0 beyond) and keeps 1.0000.
The log-prob comparison on the assistant tokens is printed beside it as **supporting
readings only** (:func:`logprob_match`'s ``passed``): (1) the start's mean absolute
per-token difference from the laptop is at most :data:`NOISE_FACTOR` x the cold model's
(kernel noise, the same tokens) and (2) the warm-up's own shift (start minus cold, per
token), CUDA's regressed on the laptop's (least squares with an intercept), has slope at least
:data:`SLOPE_MIN`. The bf16 merge (bf16 weights and activations, its shift against the
bf16 cold model) goes through the same test beside it, as the contrast. The reference
capture prints the laptop's own contrast: the bf16-merged weights run in float32,
against the fp32 start. Measured on the laptop (2026-12-10), the contrast's slope is
0.92-0.93, not the weight-space kept share (0.639): the log-prob shift does not lose
what the weights lose one for one, so (2)'s 0.95 separates the two paths by a few
hundredths, and (1) separates them only when the noise floor is fp32's. So the check
also prints a third row: **the bf16-merged weights run in float32** on CUDA, against
the fp32 cold model's noise, beside the bf16 contrast (all supporting readings). **Merged weights against the laptop's**: their sha256
can differ on summation order alone (a Linux CPU BLAS may sum B@A in another order), so
beside the byte check both machines print the merge's distance from the exact merge
(``W + s·BA`` in float64, rounded once; :func:`merge_drift`): elements that differ, the
largest difference and the kept share.

**The gate, K0 and probe runs on CUDA** load the start, and the cold model
they compare it with, through this fp32 path too (:func:`load_start_model`,
:func:`start_path`), so Milestone 1's G1/G2 re-reads read the start that trains. On the
laptop they load as every laptop capture ran (float32, the adapter merged on MPS).

Pure parts (:func:`kept_parts`, :func:`drift_parts`, :func:`beyond_ulp`,
:func:`merge_passes`, :func:`logprob_match`,
:func:`ols_slope`, :func:`logprob_tasks`, :func:`start_path`, :func:`start_refusal`) are
tested in ``tests/test_fp32start.py`` on synthetic inputs; the
0.639 figure on the real adapter when the files are on disk.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import episodes as E
from . import eprun as R
from . import gates as G
from . import idtasks as IT
from . import workflows as wf

MODELS = {False: "Qwen/Qwen2.5-1.5B-Instruct", True: "Qwen/Qwen2.5-0.5B-Instruct"}
# The start: WU4 seed 1 dose 3 (plan §3c). Quick mode: the 0.5B smoke warm-up's dose 3
# (a pipeline stand-in, not the start).
START_ADAPTER = Path("outputs/warmup/F1F2-firstmove-seed1-low/dose-003/adapter.safetensors")
QUICK_ADAPTER = Path("outputs/warmup-quick/F1F2-firstmove-seed1-smoke/dose-003/"
                     "adapter.safetensors")
# the kept share of a bfloat16 merge of the start, from a one-off script outside this repo
# (plan §3c); a test checks it
START_KEPT_BF16 = 0.639
CUDA_TF32 = True  # TF32 matmuls on CUDA in the fp32 path (the plan's fp32 price assumes it)
NOISE_FACTOR = 2.0  # (1): start's mean |CUDA - laptop| <= 2 x the cold model's
SLOPE_MIN = 0.95  # (2): slope of the warm-up's shift, CUDA on laptop, >= 0.95
EPISODES = 20  # gate episodes in the reference
# Milestone 1 item (0)'s model rows: (key, the start merged?, dtype merged and run in;
# bf16merge_fp32 is merged in bf16, then cast and run in float32, TF32 as the fp32 rows).
CHECK_ROWS = (("cold", False, "float32"), ("start", True, "float32"),
              ("bf16merge_fp32", True, "bfloat16"), ("cold_bf16", False, "bfloat16"),
              ("start_bf16", True, "bfloat16"))
SEED = 0
TURN_TOKENS = 512  # the gate runs' per-turn cap (gaterun.TURN_TOKENS)
CHUNK = 256  # positions per lm_head chunk in sequence_logprobs


def start_adapter(root: Path, quick: bool) -> Path:
    return root / (QUICK_ADAPTER if quick else START_ADAPTER)


# -- the merge's kept share ------------------------------------------------------------------


@dataclass(frozen=True)
class Kept:
    """The merge of one adapter into stored weights, cast to ``dtype``."""

    dtype: str
    modules: int
    elements: int  # elements of the adapted weights
    changed: int  # elements whose stored value the merge changes
    kept: float  # Σ (M - W)·d / Σ d·d

    @property
    def changed_share(self) -> float:
        return self.changed / self.elements if self.elements else 0.0


def kept_parts(W, A, B, scaling: float, dtype) -> tuple[int, int, float, float]:
    """(elements changed, elements, Σ (M - W)·d, Σ d·d) for one module: ``d = scaling·BA``
    in float32, ``M = (W + d)`` cast to ``dtype``, as :func:`lora.merged_weight` merges
    (``W`` the stored weight, any dtype). The sums in float64. Pure torch."""
    import torch

    w = W.to(torch.float32)
    d = scaling * (B.to(torch.float32) @ A.to(torch.float32))
    m = (w + d).to(dtype)
    changed = int((m != W.to(dtype)).sum())
    e = m.to(torch.float32) - w
    return (changed, d.numel(), float((e.double() * d.double()).sum()),
            float((d.double() * d.double()).sum()))


def stored_weights_file(model_id: str) -> Path:
    """The model's ``model.safetensors`` in the Hugging Face cache (downloaded if it is
    missing); a sharded checkpoint is refused (Qwen2.5-0.5B and 1.5B are one file)."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    hit = try_to_load_from_cache(model_id, "model.safetensors")
    if isinstance(hit, str):
        return Path(hit)
    return Path(hf_hub_download(model_id, "model.safetensors"))


def merge_kept(model_id: str, adapter: Path, dtypes=None) -> list[Kept]:
    """:class:`Kept` for ``adapter`` merged into ``model_id``'s stored weights, one per
    dtype (default float32 and bfloat16), from the files, without loading a model."""
    import torch
    from safetensors import safe_open

    from .lora import load_adapter, module_names

    dtypes = dtypes or (torch.float32, torch.bfloat16)
    state, meta = load_adapter(adapter)
    scaling = float(meta["alpha"]) / int(meta["rank"])
    names = module_names(state)
    sums = {dt: [0, 0, 0.0, 0.0] for dt in dtypes}
    with safe_open(str(stored_weights_file(model_id)), framework="pt") as f:
        keys = set(f.keys())
        for n in names:
            if f"{n}.weight" not in keys:
                raise ValueError(f"{model_id} has no {n}.weight for the adapter's module")
            w = f.get_tensor(f"{n}.weight")
            for dt in dtypes:
                for i, v in enumerate(kept_parts(w, state[f"{n}.A"], state[f"{n}.B"],
                                                 scaling, dt)):
                    sums[dt][i] += v
    from .device import dtype_name

    return [Kept(dtype_name(dt), len(names), s[1], s[0], s[2] / s[3] if s[3] else 1.0)
            for dt, s in sums.items()]


# -- how far a merge is from the exact one ---------------------------------------------------


@dataclass(frozen=True)
class Drift:
    """A loaded model's merged weights against the exact merge (``W + s·BA`` summed in
    float64, rounded once to float32), over every adapted module."""

    elements: int
    differ: int  # elements not equal to the exact merge
    max_abs: float  # max |M - exact|
    kept: float  # Σ (M - W)·d / Σ d·d, d in float64
    beyond_ulp: int = -1  # elements beyond 1 float32 ulp at the module's scale; -1: unread


def beyond_ulp(M, exact) -> int:
    """Elements of ``M`` further from ``exact`` (float32) than one float32 ulp **at the
    module's scale** (the ulp of the module's largest |exact| element): "within rounding"
    of the exact merge, item (0)'s pass test as amended 2026-12-10. Not an elementwise
    ulp: the laptop's own fp32 merge of the start puts 549,439 near-zero elements more
    than one of their own ulps from the exact merge (up to 1.8M ulps, all under 3.0e-08
    absolute), because ``merged_weight`` rounds BA and then the sum (measured
    2026-12-10). Pure torch."""
    import torch

    m = M.detach().to("cpu").to(torch.float32)
    top = exact.abs().max() if exact.numel() else torch.tensor(0.0)
    ulp = torch.nextafter(top, torch.tensor(float("inf"))) - top
    return int(((m - exact).abs() > ulp).sum())


def merge_passes(d: dict | None) -> bool:
    """Item (0)'s pass test (plan §3c, amended 2026-12-10): the CUDA fp32 merge matches
    the exact merge within rounding (no element beyond one float32 ulp at its module's
    scale, :func:`beyond_ulp`) and keeps
    1.0000 (``kept`` rounds to 1.0000 at four places). A drift without the ulp count
    (an older reference) fails. Pure."""
    return bool(d) and d.get("beyond_ulp", -1) == 0 and f"{d['kept']:.4f}" == "1.0000"


def drift_parts(M, W, A, B, scaling: float) -> tuple[int, int, float, float, float]:
    """(elements, differing from the exact merge, max |M - exact|, Σ (M - W)·d, Σ d·d)
    for one module: ``M`` the merged weight as loaded, ``W`` the stored one, ``d =
    scaling·BA`` in float64. Pure torch."""
    import torch

    w = W.to(torch.float64)
    d = scaling * (B.to(torch.float64) @ A.to(torch.float64))
    exact = (w + d).to(torch.float32)
    m = M.detach().to("cpu").to(torch.float32)
    diff = (m - exact).abs()
    return (m.numel(), int((m != exact).sum()), float(diff.max()) if m.numel() else 0.0,
            float(((m.double() - w) * d).sum()), float((d * d).sum()))


def merge_drift(model, model_id: str, adapter: Path) -> Drift:
    """:class:`Drift` of ``model`` (``adapter`` merged into ``model_id``'s stored weights)
    against the exact merge. Byte equality across machines can fail on summation order
    alone (another CPU BLAS sums B@A in another order); this says by how much."""
    from safetensors import safe_open

    from .lora import load_adapter, module_names

    state, meta = load_adapter(adapter)
    scaling = float(meta["alpha"]) / int(meta["rank"])
    import torch

    tot = [0, 0, 0.0, 0.0, 0.0]
    far = 0
    with safe_open(str(stored_weights_file(model_id)), framework="pt") as f:
        for n in module_names(state):
            M, W = model.get_submodule(n).weight, f.get_tensor(f"{n}.weight")
            A, B = state[f"{n}.A"], state[f"{n}.B"]
            e, k, mx, num, den = drift_parts(M, W, A, B, scaling)
            tot = [tot[0] + e, tot[1] + k, max(tot[2], mx), tot[3] + num, tot[4] + den]
            exact = (W.to(torch.float64) + scaling * (B.to(torch.float64)
                                                      @ A.to(torch.float64))).to(torch.float32)
            far += beyond_ulp(M, exact)
    return Drift(tot[0], tot[1], tot[2], tot[3] / tot[4] if tot[4] else 1.0, far)


def drift_text(d: dict | None) -> str:
    """One Setup cell for a :class:`Drift` (as a dict); "-" if missing; the ulp count
    when the drift has one. Pure."""
    if not d:
        return "- (not in this reference)"
    far = d.get("beyond_ulp", -1)
    return (f"max |M - exact| {d['max_abs']:.1e}, {d['differ']:,} of {d['elements']:,} "
            f"differ" + (f", {far:,} beyond 1 ulp at scale" if far >= 0 else "")
            + f", kept {d['kept']:.4f}")


# -- the fp32 path ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Merged:
    """One adapter of a chain, as merged."""

    path: str
    sha256: str  # tensors (train.tensors_sha256)
    modules: int
    rank: int
    alpha: float
    kind: str | None
    base_model: str | None


def check_chain(model_id: str, adapters: list[Path]) -> list[tuple[dict, dict, str]]:
    """(state, metadata, tensor digest) per adapter, read before any model loads;
    ``ValueError`` if one was trained on another base model than ``model_id``."""
    from . import train as T
    from .lora import load_adapter

    out = []
    for p in adapters:
        state, meta = load_adapter(p)
        if meta.get("base_model") != model_id:
            raise ValueError(f"{p} was trained on {meta.get('base_model')}, not {model_id}")
        out.append((state, meta, T.tensors_sha256(state)))
    return out


def merge_chain(model, chain: list[tuple[dict, dict, str]], paths: list[Path]) -> list[Merged]:
    """Merge each adapter of ``chain`` into ``model`` in order (:func:`lora.merge_into`,
    in place, on the model's device and dtype)."""
    from .lora import merge_into

    out = []
    for p, (state, meta, digest) in zip(paths, chain, strict=True):
        rank, alpha = int(meta["rank"]), float(meta["alpha"])
        n = merge_into(model, state, alpha / rank)
        out.append(Merged(str(p), digest, n, rank, alpha, meta.get("kind"),
                          meta.get("base_model")))
    return out


def set_matmul(device, dtype, tf32: bool = CUDA_TF32) -> str:
    """CUDA's TF32 matmuls for a float32 model (``tf32``; off for any other dtype), set
    after the merge; returns the Setup line. Elsewhere nothing to set."""
    import torch

    if device.type != "cuda":
        return f"{device.type}: no TF32 setting"
    on = bool(tf32) and dtype == torch.float32
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on
    return "TF32 matmuls on" if on else "TF32 matmuls off"


def load_chain(model_id: str, adapters: list[Path], device, dtype=None):
    """(tokenizer, model, merged adapters, the matmul line): ``model_id`` loaded on the
    CPU in ``dtype`` (default float32), every adapter merged there in order, then moved
    to ``device`` (module doc). Raises ``ValueError`` before loading if an adapter was
    trained on another model."""
    import torch
    from transformers import AutoModelForCausalLM

    from .train import load_tokenizer

    dtype = dtype or torch.float32
    chain = check_chain(model_id, adapters)
    tok = load_tokenizer(model_id)
    lm = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    lm.eval()
    merged = merge_chain(lm, chain, adapters)
    lm.to(device)
    return tok, lm, merged, set_matmul(device, dtype)


# -- the gate, K0 and probe paths (D24 (i)) -------------------------------------------------


@dataclass(frozen=True)
class StartPath:
    """How a gate, K0 or probe run loads the start (or the cold model it is compared
    with) on one device type."""

    loader: str  # "fp32start.load_chain" (CUDA) or the laptop's loader
    dtype: str
    merge: str  # Setup's line


def start_path(device_type: str, adapter: bool, preferred: str = "float32") -> StartPath:
    """CUDA: the fp32 path ep-grpo trains on (:func:`load_chain`: float32 whatever the
    device prefers, merged on the CPU in float32), so Milestone 1's G1/G2 re-reads read
    the start that trains. Elsewhere (the laptop) the path every laptop capture ran:
    the device's dtype (``preferred``; float32 off CUDA), the adapter merged on the device
    after the move (:func:`sftrun.load_merged`; cold: :func:`bfcl.load_model`). Pure."""
    if device_type == "cuda":
        return StartPath("fp32start.load_chain", "float32",
                         ("loaded on the CPU in float32, adapter merged there, then moved "
                          if adapter else "loaded on the CPU in float32, then moved ")
                         + "(fp32start.load_chain, as ep-grpo trains; D24 (i))")
    if adapter:
        return StartPath("sftrun.load_merged", preferred,
                         f"loaded in {preferred}, moved, adapter merged on {device_type} "
                         "(sftrun.load_merged, as the laptop captures)")
    return StartPath("bfcl.load_model", preferred,
                     f"loaded in {preferred}, moved, no adapter (bfcl.load_model, as the "
                     "laptop captures)")


def load_start_model(model_id: str, adapter: Path | None, device):
    """(tokenizer, model, modules merged, :class:`StartPath`, the matmul line or "") for
    the gate, K0 and probe runs: the start (``adapter``) or the cold model (``None``),
    by :func:`start_path`. Raises ``ValueError`` if the adapter was trained on another
    model."""
    import torch

    from .device import dtype_name, preferred_dtype

    pref = "float32" if device.type == "cuda" else dtype_name(preferred_dtype(device))
    sp = start_path(device.type, adapter is not None, pref)
    if sp.loader == "fp32start.load_chain":
        tok, lm, merged, matmul = load_chain(model_id, [] if adapter is None else [adapter],
                                             device, torch.float32)
        return tok, lm, sum(m.modules for m in merged), sp, matmul
    if adapter is None:
        from .bfcl import load_model

        tok, lm = load_model(model_id, device)
        return tok, lm, 0, sp, ""
    from .sftrun import load_merged

    tok, lm, _, n = load_merged(model_id, adapter, device)
    return tok, lm, n, sp, ""


def report_start_path(rep, sp: StartPath, matmul: str, device_type: str) -> None:
    """Setup's "device, dtype" line and the load and merge path under it."""
    rep.kv("device, dtype", f"{device_type}, {sp.dtype}")
    rep.kv("  load, merge", sp.merge + (f"; {matmul}" if matmul else ""), wrap=True)


def start_refusal(digest: str, quick: bool) -> str:
    """Why an adapter with tensors sha256 ``digest`` can't be a main run's start ("" if
    it can; quick mode reads the smoke stand-in, never refused here). Pure."""
    if quick or digest == G.START_SHA:
        return ""
    return f"the start adapter has tensors sha256 {digest[:12]}, not the start's " \
           f"{G.START_SHA[:12]}"


# -- per-token log-probabilities --------------------------------------------------------------


def sequence_logprobs(model, ids: list[int], chunk: int = CHUNK) -> list[float]:
    """``log p(ids[t + 1] | ids[:t + 1])`` for every position (``len(ids) - 1`` values),
    float32 log-softmax, one sequence (no padding), the head applied in chunks."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.int64).to(device)  # int64: move only (the MPS bug)
    with torch.no_grad():
        hidden = model.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1]
        out = []
        for a in range(0, hidden.shape[0], chunk):
            logits = model.lm_head(hidden[a:a + chunk]).float()
            lp = F.log_softmax(logits, dim=-1)
            out.append(lp.gather(-1, x[0, a + 1:a + 1 + chunk].unsqueeze(-1)).squeeze(-1))
        return torch.cat(out).cpu().tolist()


def scored(lps: list[float], mask: list[bool]) -> list[float]:
    """The log-probs of the assistant (scored) tokens: position t predicts token t + 1.
    Pure."""
    from .eptrain import target_keep

    keep = target_keep(mask)
    if len(keep) != len(lps):
        raise ValueError(f"{len(lps)} log-probs for {len(mask)} tokens")
    return [v for v, k in zip(lps, keep, strict=True) if k]


# -- the comparison (Milestone 1 item (0)) ----------------------------------------------------


def ols_slope(x: list[float], y: list[float]) -> float:
    """Least-squares slope of ``y`` on ``x`` with an intercept; nan if ``x`` is
    constant. Pure."""
    n = len(x)
    if n != len(y) or n < 2:
        raise ValueError("ols_slope needs two equal lists of 2+ values")
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return float("nan")
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / sxx


def mean_abs(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("mean_abs needs two equal, non-empty lists")
    return sum(abs(p - q) for p, q in zip(a, b, strict=True)) / len(a)


@dataclass(frozen=True)
class Match:
    """One model pair (cold, start) on one machine against the laptop reference."""

    tokens: int
    diff: float  # mean |got start - laptop start|
    noise: float  # mean |got cold - laptop cold|
    shift: float  # mean |laptop start - laptop cold|: the warm-up's own shift
    slope: float  # (got start - got cold) regressed on (laptop start - laptop cold)

    @property
    def diff_ok(self) -> bool:
        return self.diff <= NOISE_FACTOR * self.noise

    @property
    def slope_ok(self) -> bool:
        return self.slope >= SLOPE_MIN  # nan fails

    @property
    def passed(self) -> bool:
        return self.diff_ok and self.slope_ok


def logprob_match(ref_cold: list[float], ref_start: list[float], got_cold: list[float],
                  got_start: list[float]) -> Match:
    """Milestone 1 item (0)'s test on one set of tokens (module doc). Pure."""
    n = len(ref_cold)
    if not n or any(len(v) != n for v in (ref_start, got_cold, got_start)):
        raise ValueError("logprob_match needs four equal, non-empty lists")
    x = [s - c for s, c in zip(ref_start, ref_cold, strict=True)]
    y = [s - c for s, c in zip(got_start, got_cold, strict=True)]
    return Match(n, mean_abs(got_start, ref_start), mean_abs(got_cold, ref_cold),
                 sum(abs(v) for v in x) / n, ols_slope(x, y))


def pooled(ref: dict, key: str) -> list[float]:
    """Every reference episode's scored log-probs under ``key`` ("cold", "start", ...),
    concatenated in episode order. Pure."""
    return [v for ep in ref["episodes"] for v in scored(ep["lp"][key], ep["mask"])]


# -- the reference episodes --------------------------------------------------------------------


def logprob_tasks(items: list[dict], n: int = EPISODES) -> list[dict]:
    """``n`` gate tasks, the gate kinds in turn (:data:`gates.GATE_KINDS`; F1's rename
    and delete pooled), each kind's in gate order: 4, 4, 3, 3, 3, 3 for 20. Pure."""
    by = {k: [t for t in items if G.gate_kind(t) == k] for k in G.GATE_KINDS}
    out, i = [], 0
    while len(out) < n:
        took = False
        for k in G.GATE_KINDS:
            if i < len(by[k]) and len(out) < n:
                out.append(by[k][i])
                took = True
        if not took:
            raise ValueError(f"only {len(out)} tasks for {n}")
        i += 1
    keep = {t["id"] for t in out}
    return [t for t in items if t["id"] in keep]


def oracle_runs(tok, items: list[dict]) -> list[R.EpisodeRun]:
    """The oracle's whole episode, from the request, on every task, through the rollout
    (scripted sampler): the fixed token sequences. Raises unless each scores 1."""
    smp = IT.scripted_sampler(tok, {t["id"]: t["oracle"] for t in items})
    ro = R.rollout(tok, smp, smp.stop, items, samples=1, seed=SEED, batch_size=len(items),
                   turn_tokens=TURN_TOKENS)
    for r in ro.runs:
        if not E.check(r.task, r.episode).success:
            raise ValueError(f"{r.task['id']}: the oracle's episode does not score 1")
    return ro.runs


def ref_name(quick: bool) -> str:
    return "logprob-ref" + ("-quick" if quick else "")


# -- the runs ------------------------------------------------------------------------------------


def _gate_items():
    splits = wf.generate(wf.DEFAULT_SEED)
    raw, gate = G.gate_set(splits)
    if G.gate_sha(raw) != G.GATE_SHA256:
        raise ValueError("the gate set's sha256 is not the pinned one")
    return gate


def _score(model, eps: list[dict], label: str) -> list[list[float]]:
    from . import progress

    out = []
    for i, ep in enumerate(eps):
        out.append(sequence_logprobs(model, ep["ids"]))
        if (i + 1) % 5 == 0:
            progress.status(f"  {label}: {i + 1} of {len(eps)} episodes")
    return out


def _free(device) -> None:
    import gc

    from .milestone0 import _free as free

    gc.collect()
    free(device)


def report_kept(rep, kept: list[Kept], label: str) -> None:
    rep.table(["merged into", "elements changed", "kept along d"],
              [[k.dtype, f"{k.changed:,} of {k.elements:,} ({100 * k.changed_share:.1f}%)",
                f"{k.kept:.3f}"] for k in kept])
    rep.note(f"{label}: d = (alpha / r) BA per adapted module, M = (W + d) cast to "
             "the weights' dtype, W the stored weights (bf16 on disk). kept = Σ (M - W)·d "
             "/ Σ d·d over every module: the share of the change left along its own "
             "direction after the cast (1 when nothing rounds away).", wrap=True)


def run_logprob_ref(root: Path, quick: bool, device_name: str | None = None) -> int:
    """``milestone11 --logprob-ref``: the reference (module doc). Writes
    ``outputs/logprob-ref[-quick].json`` and the capture ``.txt`` beside it."""
    import torch

    from . import progress
    from .cli import _quiet_hf
    from .device import device_label, dtype_name, get_device
    from .report import Report
    from .rlstart import weights_sha256
    from .train import load_tokenizer

    _quiet_hf()
    device = get_device(device_name)
    model_id = MODELS[quick]
    adapter = start_adapter(root, quick)
    if not adapter.exists():
        progress.status(f"refused: no start adapter at {adapter}")
        return 2
    try:
        (_, meta, digest), = check_chain(model_id, [adapter])
    except ValueError as e:
        progress.status(f"refused: {e}")
        return 2
    why = start_refusal(digest, quick)
    if why:
        progress.status(f"refused: {adapter}: {why}")
        return 2
    t0 = time.perf_counter()
    progress.status("the merge's kept share (stored weights, no model)")
    kept = merge_kept(model_id, adapter)
    gate = _gate_items()
    items = logprob_tasks(gate)
    tok = load_tokenizer(model_id)
    runs = oracle_runs(tok, items)
    eps = [{"id": r.task["id"], "gate_kind": G.gate_kind(r.task), "inject": r.task["inject"],
            "ids": r.ids, "mask": r.mask,
            "segments": [[s.role, len(s.ids)] for s in r.segments], "lp": {}}
           for r in runs]
    weights, lines = {}, {}
    drift = None
    rows = [("cold", [], None), ("start", [adapter], None),
            ("bf16merge_fp32", [adapter], torch.bfloat16)]
    for key, chain, merge_dtype in rows:
        progress.status(f"loading {model_id} ({key}) on {device_label(device)}")
        tok, lm, _, lines[key] = load_chain(model_id, chain, device, merge_dtype)
        if merge_dtype is not None:  # the laptop's contrast: bf16-merged weights, fp32 compute
            lm.to(torch.float32)
            lines[key] = set_matmul(device, torch.float32)
        weights[key] = weights_sha256(lm)
        if key == "start":
            drift = merge_drift(lm, model_id, adapter)
        for ep, lp in zip(eps, _score(lm, eps, key), strict=True):
            ep["lp"][key] = lp
        lm = None
        _free(device)
    ref = {"kind": "post11-logprob-ref", "model": model_id, "quick": quick,
           "adapter": {"path": str(adapter.relative_to(root)), "sha256": digest,
                       "rank": meta.get("rank"), "alpha": meta.get("alpha")},
           "gate_sha256": G.GATE_SHA256, "tasks": [t["id"] for t in items],
           "device": device.type, "dtype": "float32", "torch": torch.__version__,
           "matmul": lines["start"], "weights_sha256": weights,
           "merge_drift": asdict(drift), "kept": [asdict(k) for k in kept],
           "episodes": eps}
    out = root / "outputs" / f"{ref_name(quick)}.json"
    out.write_text(json.dumps(ref) + "\n")

    rep = Report("tinytools milestone11 --logprob-ref" + (" --quick" if quick else ""),
                 out=out.with_suffix(".txt"))
    rep.header()
    rep.section("Setup")
    rep.kv("model", model_id)
    rep.kv("start adapter", f"{ref['adapter']['path']}", wrap=True)
    rep.kv("  tensors sha256", digest[:12] + ("" if quick else " (WU4 seed 1 dose 3)"))
    rep.kv("device, dtype", f"{device.type}, {dtype_name(torch.float32)}")
    rep.kv("merge", "on the CPU in float32, then moved (lora.merge_into)", wrap=True)
    if quick:
        rep.note("Quick mode: 0.5B and its smoke warm-up, a pipeline check, not the "
                 "reference Milestone 1 reads.", wrap=True)
    rep.section("The merge's kept share")
    report_kept(rep, kept, "The start's adapter")
    rep.section("The reference episodes")
    kinds = {k: sum(G.gate_kind(t) == k for t in items) for k in G.GATE_KINDS}
    rep.kv("episodes", f"{len(items)} gate tasks: " + ", ".join(
        f"{k.replace('F5 ', '')} {n}" for k, n in kinds.items()), wrap=True)
    rep.kv("  injected", sum(bool(t["inject"]) for t in items))
    rep.kv("what is played", "the oracle's whole episode from the request (scripted, "
           "through the rollout; each scores 1)", wrap=True)
    n_tok = sum(len(e["ids"]) for e in eps)
    n_sc = sum(sum(e["mask"]) for e in eps)
    rep.kv("tokens, assistant tokens", f"{n_tok:,}, {n_sc:,}")
    rep.kv("gate set sha256", G.GATE_SHA256[:16])
    rep.section("Laptop log-probs on the assistant tokens")
    cold, start = pooled(ref, "cold"), pooled(ref, "start")
    rep.table(["model", "mean log p", "mean |shift|"],
              [["cold (fp32)", f"{sum(cold) / len(cold):.4f}", "-"],
               ["start (fp32 merge)", f"{sum(start) / len(start):.4f}",
                f"{mean_abs(start, cold):.4f}"]])
    rep.note("shift: the start's log-prob minus the cold model's, per token: what the "
             "warm-up moved. Milestone 1 item (0) regresses CUDA's shift on this one.",
             wrap=True)
    rep.blank()
    report_matches(rep, [("fp32 start vs itself", logprob_match(cold, start, cold, start)),
                         ("bf16 merge, fp32 compute", logprob_match(
                             cold, start, cold, pooled(ref, "bf16merge_fp32")))],
                   "laptop vs laptop")
    rep.note("Both rows are on the laptop, so the cold model's noise is 0: the first row "
             "is the test's identity, the second its contrast, the bf16-merged weights "
             "run in float32 (CUDA's contrast also runs in bf16). The slope column is "
             "what separates them.", wrap=True)
    rep.section("Files and time")
    rep.kv("reference", f"outputs/{out.name}", wrap=True)
    rep.kv("weights sha256, cold", weights["cold"][:16])
    rep.kv("weights sha256, start", weights["start"][:16])
    rep.kv("  start vs exact merge", drift_text(ref["merge_drift"]), wrap=True)
    rep.note("exact merge: W + (alpha / r) BA summed in float64, rounded once to float32. "
             "Milestone 1 item (0) prints CUDA's beside this, so a sha256 that differs "
             "can be read.", wrap=True)
    rep.kv("wall", f"{time.perf_counter() - t0:.0f} s")
    rep.close()
    return 0


def report_matches(rep, rows: list[tuple[str, Match]], against: str) -> None:
    def pf(ok):
        return "yes" if ok else "no"
    rep.table(["model pair", "tokens", "mean |d|", f"{NOISE_FACTOR:g}x noise", "slope",
               "(1)", "(2)"],
              [[name, f"{m.tokens:,}", f"{m.diff:.2e}", f"{NOISE_FACTOR * m.noise:.2e}",
                f"{m.slope:.3f}", pf(m.diff_ok), pf(m.slope_ok)] for name, m in rows])
    rep.note(f"{against}, on the assistant tokens. mean |d|: the start's mean absolute "
             "per-token log-prob difference from the laptop's fp32 start; noise: the "
             "cold model's, the same tokens. (1) mean |d| <= "
             f"{NOISE_FACTOR:g}x noise; (2) slope >= {SLOPE_MIN}: the warm-up's shift "
             "(start minus cold, per token) regressed on the laptop's, least squares with "
             "an intercept.", wrap=True)


def ref_problems(ref: dict, quick: bool, digest: str) -> list[str]:
    """Why a reference file can't be checked by this run (empty: it can). Pure."""
    out = []
    if ref.get("kind") != "post11-logprob-ref":
        out.append("it is not a --logprob-ref file")
    if ref.get("model") != MODELS[quick]:
        out.append(f"its model is {ref.get('model')}, this run's {MODELS[quick]}")
    if ref.get("gate_sha256") != G.GATE_SHA256:
        out.append("its gate set is not the pinned one")
    if (ref.get("adapter") or {}).get("sha256") != digest:
        out.append("its start adapter is not the one on disk")
    return out


def run_logprob_check(root: Path, quick: bool, ref_path: Path,
                      device_name: str | None = None) -> int:
    """``milestone11 --logprob-check FILE``: Milestone 1 item (0) (module doc). Exit 0 on
    pass, 1 on fail (Milestone 1 stops there), 2 refused. On a non-CUDA device it runs as
    a dry run of the code, said so."""
    import torch

    from . import progress
    from .cli import _quiet_hf
    from .device import device_label, get_device, set_determinism
    from .report import Report
    from .rlstart import weights_sha256

    _quiet_hf()
    device = get_device(device_name)
    determinism = set_determinism(device)
    ref = json.loads(ref_path.read_text())
    adapter = start_adapter(root, quick)
    try:
        (_, _, digest), = check_chain(MODELS[quick], [adapter])
    except (ValueError, FileNotFoundError) as e:
        progress.status(f"refused: {e}")
        return 2
    bad = ref_problems(ref, quick, digest)
    if bad:
        progress.status(f"refused: {ref_path.name}: " + "; ".join(bad))
        return 2
    t0 = time.perf_counter()
    eps = ref["episodes"]
    got: dict[str, list[float]] = {}
    weights, lines = {}, {}
    drift = None
    for key, with_start, dt in CHECK_ROWS:
        progress.status(f"loading {ref['model']} ({key}) on {device_label(device)}")
        _, lm, _, lines[key] = load_chain(ref["model"], [adapter] if with_start else [],
                                          device, getattr(torch, dt))
        if key == "bf16merge_fp32":  # bf16-merged weights, run as the fp32 rows run
            lm.to(torch.float32)
            lines[key] = set_matmul(device, torch.float32)
        weights[key] = weights_sha256(lm)
        if key == "start":
            drift = merge_drift(lm, ref["model"], adapter)
        lps = _score(lm, eps, key)
        got[key] = [v for ep, lp in zip(eps, lps, strict=True) for v in scored(lp, ep["mask"])]
        lm = None
        _free(device)
    cold, start = pooled(ref, "cold"), pooled(ref, "start")
    main = logprob_match(cold, start, got["cold"], got["start"])
    contrast = logprob_match(cold, start, got["cold_bf16"], got["start_bf16"])
    bf16_fp32 = logprob_match(cold, start, got["cold"], got["bf16merge_fp32"])
    name = ref_path.stem.replace("logprob-ref", "logprob-check") + f"-{device.type}"
    rep = Report("tinytools milestone11 --logprob-check" + (" --quick" if quick else ""),
                 out=root / "outputs" / f"{name}.txt")
    rep.header()
    rep.section("Milestone 1 item (0): the start's log-probs against the laptop")
    rep.kv("reference", f"{ref_path.name} ({ref['device']}, {ref['dtype']}, torch "
           f"{ref['torch']})", wrap=True)
    rep.kv("model", ref["model"])
    rep.kv("start adapter", f"{ref['adapter']['path']}, sha256 {digest[:12]}", wrap=True)
    rep.kv("this run", f"{device_label(device)}, torch {torch.__version__}", wrap=True)
    rep.kv("  fp32 matmuls", lines["start"])
    rep.kv("  determinism", determinism, wrap=True)
    rep.kv("episodes", f"{len(eps)} (the reference's token ids)")
    same = "yes" if weights["start"] == ref["weights_sha256"]["start"] else "no"
    rep.kv("merged fp32 weights = laptop's", f"{same} (sha256 {weights['start'][:12]}, "
           f"laptop {ref['weights_sha256']['start'][:12]})", wrap=True)
    rep.kv("  vs exact merge, here", drift_text(asdict(drift)), wrap=True)
    rep.kv("  vs exact merge, laptop", drift_text(ref.get("merge_drift")), wrap=True)
    rep.note("exact merge: W + (alpha / r) BA summed in float64, rounded once to float32. "
             "A sha256 'no' is summation order alone (another CPU BLAS sums B@A in "
             "another order) when both sides sit within float32 rounding of the exact "
             "merge (max |M - exact| of order 1e-8, as the laptop's) and keep 1.0000; "
             "then the two machines' weights differ by at most the sum of the two "
             "maxima.", wrap=True)
    rep.blank()
    passed = merge_passes(asdict(drift))
    rep.kv("pass test (as amended)", f"{'yes' if passed else 'no'}: every element within 1 "
           "float32 ulp (at its module's scale) of the exact merge, kept 1.0000", wrap=True)
    rep.blank()
    rep.note("Supporting readings (they do not decide item (0); amended 2026-12-10):",
             wrap=True)
    report_matches(rep, [("fp32 start", main), ("bf16 merge (contrast)", contrast),
                         ("bf16 merge, fp32 compute", bf16_fp32)],
                   f"{device.type} vs the laptop")
    rep.note("bf16 merge (contrast): the start merged into bf16 weights and run in bf16, "
             "its shift against the bf16 cold model and its noise the bf16 cold model's: "
             "the path the plan replaced, expected to fail (2). bf16 merge, fp32 compute: "
             "the same bf16-merged weights run in float32 as the fp32 rows run, its shift "
             "and noise against the fp32 cold model: what the merge alone loses, against "
             "fp32's own kernel noise (the laptop's reference prints its slope). Item "
             "(0) passes on the merge alone (the pass test above).", wrap=True)
    rep.kv("item (0)", "PASS" if passed else
           "FAIL: Milestone 1 stops here; the plan goes back to the author")
    if device.type != "cuda":
        rep.note(f"Run on {device.type}: a dry run of the check, not Milestone 1's "
                 "reading (that runs on CUDA).", wrap=True)
    rep.kv("wall", f"{time.perf_counter() - t0:.0f} s")
    rep.close()
    return 0 if passed else 1
