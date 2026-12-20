"""T-B3: the start's fp32 path, the merge's kept share and the logprob check.

The fp32 merge is exact (W + s·BA in float32, nothing cast down; a chain of two adapters
equals the two merges in order); the kept-share tool gives 1 in float32 and reproduces
the critic's 0.639 for the start's bf16 merge (when the files are on disk); the logprob
comparison passes the identity, fails a shift kept at 0.64 and fails a start further
from the laptop than 2x the cold model's noise."""

from pathlib import Path

import pytest
import torch

from tinytools import eprun as R
from tinytools import fp32start as F
from tinytools import gates as G
from tinytools.lora import ATTENTION_MLP, adapter_state, inject_lora, merge_into, merged_weight

ROOT = Path(__file__).resolve().parents[1]


def lowrank(out_f, in_f, r=4, seed=0, scale=1e-3):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(r, in_f, generator=g) * scale,
            torch.randn(out_f, r, generator=g) * scale)


# -- the merge ---------------------------------------------------------------------------------


def test_fp32_merge_is_exact():
    g = torch.Generator().manual_seed(1)
    W = torch.randn(64, 48, generator=g) * 0.02
    A, B = lowrank(64, 48)
    got = merged_weight(W, A, B, 2.0)
    assert got.dtype == torch.float32
    assert torch.equal(got, W + 2.0 * (B @ A))  # bit for bit: no cast anywhere
    changed, n, num, den = F.kept_parts(W, A, B, 2.0, torch.float32)
    assert n == W.numel() and f"{num / den:.3f}" == "1.000"  # float32 add rounding only


def test_bf16_merge_loses_small_deltas():
    """The same change merged into bf16 weights: most of it rounds away (the critic's
    finding, on synthetic weights)."""
    g = torch.Generator().manual_seed(2)
    W = (torch.randn(64, 48, generator=g) * 0.02).to(torch.bfloat16)
    A, B = lowrank(64, 48, scale=3e-3)
    changed, n, num, den = F.kept_parts(W, A, B, 2.0, torch.bfloat16)
    assert 0 < changed < n
    assert num / den < 0.9
    changed32, _, num32, den32 = F.kept_parts(W, A, B, 2.0, torch.float32)
    assert changed32 > changed and f"{num32 / den32:.3f}" == "1.000"
    # kept_parts reads the merge as lora.merged_weight writes it
    assert torch.equal(merged_weight(W, A, B, 2.0),
                       (W.float() + 2.0 * (B @ A)).to(torch.bfloat16))


def tiny_model(seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=128)
    return Qwen2ForCausalLM(cfg).float().eval()


def adapter_for(model, seed, rank=2, alpha=4.0):
    """A random adapter's saved state for ``model`` (on a copy: the model is untouched)."""
    import copy

    m = copy.deepcopy(model)
    wrapped = inject_lora(m, ATTENTION_MLP, rank=rank, alpha=alpha,
                          generator=torch.Generator().manual_seed(seed))
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for w in wrapped.values():
            w.B.copy_(torch.randn(tuple(w.B.shape), generator=g) * 0.01)
    return adapter_state(wrapped), {"rank": str(rank), "alpha": str(alpha),
                                    "base_model": "tiny", "kind": "test"}


def test_merge_chain_is_the_merges_in_order():
    """The start, then SFT->RL's SFT adapter on top: each merged in fp32 in order."""
    base = tiny_model()
    s1, m1 = adapter_for(base, 1)
    s2, m2 = adapter_for(base, 2)
    want = tiny_model()
    merge_into(want, s1, 2.0)
    merge_into(want, s2, 2.0)
    got = tiny_model()
    merged = F.merge_chain(got, [(s1, m1, "a"), (s2, m2, "b")], [Path("a"), Path("b")])
    assert [m.modules for m in merged] == [7, 7] and [m.sha256 for m in merged] == ["a", "b"]
    for (k, v), (k2, v2) in zip(want.state_dict().items(), got.state_dict().items(),
                                strict=True):
        assert k == k2 and torch.equal(v, v2)
    # and by hand on one module: W + s1 B1 A1 + s2 B2 A2, each step in float32
    n = "model.layers.0.self_attn.q_proj"
    W = tiny_model().get_submodule(n).weight
    by_hand = (W + 2.0 * (s1[f"{n}.B"] @ s1[f"{n}.A"])) + 2.0 * (s2[f"{n}.B"] @ s2[f"{n}.A"])
    assert torch.equal(got.get_submodule(n).weight, by_hand)


def test_check_chain_refuses_another_base(tmp_path):
    from tinytools.lora import save_adapter

    s, m = adapter_for(tiny_model(), 3)
    save_adapter(tmp_path / "a.safetensors", s, m)
    with pytest.raises(ValueError, match="trained on tiny"):
        F.check_chain("Qwen/Qwen2.5-1.5B-Instruct", [tmp_path / "a.safetensors"])
    (_, meta, digest), = F.check_chain("tiny", [tmp_path / "a.safetensors"])
    assert meta["rank"] == "2" and len(digest) == 64


def test_reproduces_the_start_bf16_kept_share():
    """The tool on the real start: bf16 keeps 0.639 of the change (25.9% of the
    elements change), fp32 1.000 (plan §3c, the critic's bf16merge.py)."""
    adapter = ROOT / F.START_ADAPTER
    if not adapter.exists():
        pytest.skip("the start adapter is laptop-only (git-ignored)")
    try:
        F.stored_weights_file(F.MODELS[False])
    except Exception:  # noqa: BLE001
        pytest.skip("Qwen2.5-1.5B-Instruct's weights are not in the cache")
    k32, k16 = F.merge_kept(F.MODELS[False], adapter)
    assert (k32.dtype, k16.dtype) == ("float32", "bfloat16")
    assert k32.modules == k16.modules == 196
    assert f"{k16.kept:.3f}" == f"{F.START_KEPT_BF16:.3f}"
    assert f"{100 * k16.changed_share:.1f}" == "25.9"
    assert f"{k32.kept:.3f}" == "1.000"


# -- the comparison --------------------------------------------------------------------------------


def test_ols_slope():
    assert F.ols_slope([0, 1, 2, 3], [1, 3, 5, 7]) == pytest.approx(2.0)
    assert F.ols_slope([1, 2, 3], [5, 5, 5]) == 0.0
    assert F.ols_slope([1, 1], [0, 3]) != F.ols_slope([1, 1], [0, 3])  # nan: x constant
    with pytest.raises(ValueError):
        F.ols_slope([1], [1])


def synthetic(n=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    cold = (-torch.rand(n, generator=g) * 3).tolist()
    shift = (torch.randn(n, generator=g) * 0.3).tolist()
    start = [c + s for c, s in zip(cold, shift, strict=True)]
    noise = (torch.randn(n, generator=g) * 1e-3).tolist()
    noise2 = (torch.randn(n, generator=g) * 1e-3).tolist()
    return cold, start, shift, noise, noise2


def test_logprob_match_identity_and_kernel_noise_pass():
    cold, start, _, e1, e2 = synthetic()
    same = F.logprob_match(cold, start, cold, start)
    assert same.diff == 0 and same.noise == 0 and same.slope == pytest.approx(1.0)
    assert same.passed  # 0 <= 2 x 0
    m = F.logprob_match(cold, start, [c + e for c, e in zip(cold, e1, strict=True)],
                        [s + e for s, e in zip(start, e2, strict=True)])
    assert m.diff_ok and m.slope > 0.99 and m.passed
    assert m.tokens == len(cold) and m.shift > 0.1


def test_logprob_match_fails_a_lighter_start():
    """The bf16 contrast: the shift kept at 0.64, the same kernel noise: (2) fails, and
    the start sits far from the laptop's, so (1) fails too."""
    cold, start, shift, e1, e2 = synthetic()
    got_cold = [c + e for c, e in zip(cold, e1, strict=True)]
    got_start = [c + 0.64 * s + e for c, s, e in zip(cold, shift, e2, strict=True)]
    m = F.logprob_match(cold, start, got_cold, got_start)
    assert m.slope == pytest.approx(0.64, abs=0.01)
    assert not m.slope_ok and not m.diff_ok and not m.passed


def test_logprob_match_fails_on_noise_alone():
    """Slope fine, but the start is 10x further from the laptop than the cold model."""
    cold, start, _, e1, e2 = synthetic()
    m = F.logprob_match(cold, start, [c + e for c, e in zip(cold, e1, strict=True)],
                        [s + 10 * e for s, e in zip(start, e2, strict=True)])
    assert m.slope_ok and not m.diff_ok and not m.passed


def test_scored_positions():
    mask = [False, False, True, True, False, True]
    lps = [0.1, 0.2, 0.3, 0.4, 0.5]  # position t predicts token t + 1
    assert F.scored(lps, mask) == [0.2, 0.3, 0.5]
    with pytest.raises(ValueError):
        F.scored(lps[:-1], mask)
    ref = {"episodes": [{"mask": mask, "lp": {"cold": lps}},
                        {"mask": [False, True], "lp": {"cold": [0.9]}}]}
    assert F.pooled(ref, "cold") == [0.2, 0.3, 0.5, 0.9]


def test_ref_problems():
    ref = {"kind": "post11-logprob-ref", "model": F.MODELS[False],
           "gate_sha256": G.GATE_SHA256, "adapter": {"sha256": "x"}}
    assert F.ref_problems(ref, False, "x") == []
    assert len(F.ref_problems(ref, True, "y")) == 2
    assert F.ref_problems({}, False, "x")


# -- the reference episodes -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def gate():
    return F._gate_items()


def test_logprob_tasks_take_the_kinds_in_turn(gate):
    got = F.logprob_tasks(gate)
    assert len(got) == F.EPISODES == 20
    by = G.gate_ids_by_kind(got)
    assert [len(by[k]) for k in G.GATE_KINDS] == [4, 4, 3, 3, 3, 3]
    full = G.gate_ids_by_kind(gate)
    assert all(by[k] == full[k][:len(by[k])] for k in G.GATE_KINDS)
    assert [t["id"] for t in got] == [t["id"] for t in gate if t["id"] in
                                      {x["id"] for x in got}]  # gate order


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(F.MODELS[True], local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("the 0.5B tokenizer is not in the local cache")


def test_oracle_runs_score_one_and_mask_assistant_tokens(tok, gate):
    runs = F.oracle_runs(tok, F.logprob_tasks(gate))
    assert len(runs) == 20
    for r in runs:
        assert not any(s.role == R.PREFILL for s in r.segments)  # from the request
        assert sum(r.mask) == sum(len(s.ids) for s in r.segments if s.role == R.ASSISTANT)
        assert len(r.mask) == len(r.ids)


def test_sequence_logprobs_match_full_logits():
    from tinytools import eptrain as P

    m = tiny_model()
    ids = torch.randint(0, 64, (1, 40), generator=torch.Generator().manual_seed(5))
    got = F.sequence_logprobs(m, ids[0].tolist(), chunk=7)
    with torch.no_grad():
        want = P.token_logprobs(m(input_ids=ids).logits, ids)[0]
    assert len(got) == 39
    assert torch.allclose(torch.tensor(got), want, atol=1e-5)


# -- T2r: the gate, K0 and probe paths on CUDA; the merge's drift; the start's sha ----------------


def test_start_path_is_fp32_on_cuda_and_as_it_ran_elsewhere():
    for adapter in (True, False):
        sp = F.start_path("cuda", adapter, "bfloat16")  # what preferred_dtype says on Ampere
        assert (sp.loader, sp.dtype) == ("fp32start.load_chain", "float32")
        assert "on the CPU in float32" in sp.merge
    assert F.start_path("mps", True).loader == "sftrun.load_merged"
    assert F.start_path("mps", False).loader == "bfcl.load_model"
    assert F.start_path("mps", True).dtype == F.start_path("cpu", False).dtype == "float32"


def test_load_start_model_on_a_cuda_device_takes_the_fp32_chain(monkeypatch):
    """No CUDA needed: a cuda device string must reach load_chain in float32 with the
    adapter (or nothing, the cold model), never the device's preferred dtype."""
    from tinytools import bfcl, sftrun

    calls = []

    def fake_chain(model_id, adapters, device, dtype=None):
        calls.append((model_id, list(adapters), device.type, dtype))
        return "tok", "lm", [F.Merged("a", "x" * 64, 196, 16, 32.0, None, model_id)], "TF32 on"

    def refuse(*a, **k):
        raise AssertionError("the laptop loader on CUDA")

    monkeypatch.setattr(F, "load_chain", fake_chain)
    monkeypatch.setattr(sftrun, "load_merged", refuse)
    monkeypatch.setattr(bfcl, "load_model", refuse)
    cuda = torch.device("cuda")
    tok, lm, n, sp, matmul = F.load_start_model("m", Path("start.safetensors"), cuda)
    assert calls[-1] == ("m", [Path("start.safetensors")], "cuda", torch.float32)
    assert (n, sp.dtype, matmul) == (196, "float32", "TF32 on")
    F.load_start_model("m", None, cuda)  # the cold model, as the start's comparison
    assert calls[-1] == ("m", [], "cuda", torch.float32)


def test_load_start_model_on_the_laptop_is_unchanged(monkeypatch):
    from tinytools import bfcl, sftrun

    monkeypatch.setattr(F, "load_chain", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("the fp32 chain off CUDA")))
    monkeypatch.setattr(sftrun, "load_merged", lambda m, a, d: ("tok", "lm", {}, 7))
    monkeypatch.setattr(bfcl, "load_model", lambda m, d: ("tok", "lm"))
    cpu = torch.device("cpu")
    assert F.load_start_model("m", Path("a"), cpu)[2:4] == (7, F.start_path("cpu", True))
    assert F.load_start_model("m", None, cpu)[2:4] == (0, F.start_path("cpu", False))


def test_gate_k0_and_probe_runs_load_through_load_start_model():
    """Every post-11 path that loads the start or the cold model calls
    load_start_model; none calls the laptop loaders directly (post 10's chain in K0
    excepted)."""
    import inspect

    from tinytools import askprobe, gaterun, milestone11

    for fn in (gaterun.run_gate, milestone11.run_k0, askprobe.run_probe):
        src = inspect.getsource(fn)
        assert "load_start_model(" in src, fn.__name__
        assert "load_merged(" not in src and "load_model(" not in src, fn.__name__


def test_drift_parts_reads_order_noise_and_a_lighter_merge():
    A, B = lowrank(48, 32, scale=3e-3)
    W = (torch.randn(48, 32, generator=torch.Generator().manual_seed(5)) * 0.02).to(
        torch.bfloat16)  # stored weights are bf16
    exact = (W.double() + 2.0 * (B.double() @ A.double())).float()
    n, k, mx, num, den = F.drift_parts(exact, W, A, B, 2.0)
    assert (n, k, mx) == (48 * 32, 0, 0.0) and num / den == pytest.approx(1.0, abs=1e-6)
    # merge_into's float32 sum: within float32 rounding of exact, kept 1 to 4 places
    m32 = W.float() + 2.0 * (B @ A)
    _, k32, mx32, num, den = F.drift_parts(m32, W, A, B, 2.0)
    assert mx32 < 1e-6 and f"{num / den:.4f}" == "1.0000"
    # the bf16 merge: far from exact, kept well under 1
    m16 = (W.float() + 2.0 * (B @ A)).to(torch.bfloat16)
    _, k16, mx16, num, den = F.drift_parts(m16, W, A, B, 2.0)
    assert mx16 > 100 * max(mx32, 1e-12) and num / den < 0.9


def test_drift_text():
    assert F.drift_text(None).startswith("-")
    t = F.drift_text({"elements": 1000, "differ": 3, "max_abs": 1.5e-9, "kept": 1.0})
    assert t == "max |M - exact| 1.5e-09, 3 of 1,000 differ, kept 1.0000"


def test_beyond_ulp_and_merge_passes_item0():
    """Item (0)'s pass test as amended: within one float32 ulp at the module's scale of
    the exact merge and kept 1.0000; the float32 merge passes, the bf16 merge fails."""
    A, B = lowrank(48, 32, scale=3e-3)
    W = (torch.randn(48, 32, generator=torch.Generator().manual_seed(5)) * 0.02).to(
        torch.bfloat16)
    exact = (W.double() + 2.0 * (B.double() @ A.double())).float()
    assert F.beyond_ulp(exact, exact) == 0
    top = exact.abs().max()
    ulp = (torch.nextafter(top, torch.tensor(float("inf"))) - top).item()
    assert F.beyond_ulp(exact + ulp, exact) == 0  # one step at scale: within rounding
    assert F.beyond_ulp(exact + 2.5 * ulp, exact) == exact.numel()
    m32 = W.float() + 2.0 * (B @ A)  # merged_weight's float32 sum: two roundings
    m16 = m32.to(torch.bfloat16)
    assert F.beyond_ulp(m32, exact) == 0 and F.beyond_ulp(m16, exact) > 0
    ok = {"elements": 10, "differ": 2, "max_abs": 1e-9, "kept": 1.00001, "beyond_ulp": 0}
    assert F.merge_passes(ok)
    assert not F.merge_passes(ok | {"beyond_ulp": 1})
    assert not F.merge_passes(ok | {"kept": 0.99994})  # rounds to 0.9999
    assert F.merge_passes(ok | {"kept": 0.99996})  # rounds to 1.0000
    assert not F.merge_passes({k: v for k, v in ok.items() if k != "beyond_ulp"})
    assert not F.merge_passes(None)
    assert F.drift_text(ok) == ("max |M - exact| 1.0e-09, 2 of 10 differ, 0 beyond 1 ulp at "
                                "scale, kept 1.0000")


def test_logprob_check_passes_on_the_merge_not_the_logprobs():
    import inspect

    src = inspect.getsource(F.run_logprob_check)
    assert "passed = merge_passes(asdict(drift))" in src
    assert "return 0 if passed else 1" in src and "main.passed" not in src


def test_start_refusal():
    assert F.start_refusal(G.START_SHA, quick=False) == ""
    assert F.start_refusal("0" * 64, quick=True) == ""
    assert "not the start's 33061470823c" in F.start_refusal("0" * 64, quick=False)


def test_ep_grpo_main_refuses_another_start(tmp_path, monkeypatch):
    """Main mode trains only on the start (gates.START_SHA): an adapter with other
    tensors at the start's path is refused before any model loads."""
    from tinytools import epgrpo
    from tinytools.lora import save_adapter

    s, m = adapter_for(tiny_model(), 3)
    m["base_model"] = F.MODELS[False]
    p = tmp_path / F.START_ADAPTER
    p.parent.mkdir(parents=True)
    save_adapter(p, s, m)
    monkeypatch.setattr(F, "load_chain", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("loaded a model")))
    with pytest.raises(SystemExit, match="not the start's 33061470823c"):
        epgrpo.run_epgrpo(tmp_path, quick=False, seed=1, arm="rl", device_name="cpu")
