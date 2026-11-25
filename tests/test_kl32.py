"""grpo-kl32's float32 KL (T3 review F3, Han 2026-11-25), on a tiny random Qwen2 (CPU).

Checks 1-3 and 5 of the validation Han asked for; check 4 (the bf16 contrast) needs the
quick start and runs in ``tinytools grpo-kl32-check``:

1. B = 0: the KL is exactly 0;
2. an independent float64 computation (the delta merged into the weights, full
   sequences, float64 log-softmax) agrees with the float32 path;
3. scaling the delta by s scales the KL by ~s^2 for small s;
5. a start other than the run's (adapter digest, merged weights, dtype, device) is refused.
Plus: the prompt-cache path equals full sequences, the trace reader, float32 is enforced.
"""

import math

import pytest
import torch

from tinytools import kl32 as K
from tinytools.lora import ATTENTION_MLP, inject_lora


def _tiny(dtype=torch.float32, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=128, tie_word_embeddings=True)
    m = Qwen2ForCausalLM(cfg).to(dtype).eval()
    return m


PROMPT = [5, 17, 3, 44, 9, 61, 2]
REPLIES = [[11, 12, 13, 14], [20, 21], [30, 31, 32, 33, 34, 35], [40]]
DEV = torch.device("cpu")


def _with_adapter(scale=0.05, seed=1):
    m = _tiny()
    w = inject_lora(m, ATTENTION_MLP, rank=4, alpha=8.0,
                    generator=torch.Generator().manual_seed(seed))
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for mod in w.values():
            mod.B.copy_(torch.randn(tuple(mod.B.shape), generator=g) * scale)
    return m, w


def _mean(kl):
    flat = [x for r in kl for x in r]
    return sum(flat) / len(flat)


def test_check1_zero_adapter_gives_exactly_zero():
    m = _tiny()
    w = inject_lora(m, ATTENTION_MLP, rank=4, alpha=8.0,
                    generator=torch.Generator().manual_seed(1))  # B = 0, A random
    kl, k3 = K.group_kl(m, w, PROMPT, REPLIES, 0, DEV)
    assert all(x == 0.0 for r in kl for x in r)
    assert all(x == 0.0 for r in k3 for x in r)


def _kl64(m32, w, prompt, replies):
    """Independent: a float64 copy, the delta s B A merged into each weight in float64,
    full sequences without the LoRA modules or the cache, float64 log-softmax."""
    import copy

    ref = copy.deepcopy(m32)
    # strip the LoRA wrappers: put each base Linear back, in float64
    for name, mod in w.items():
        parent = ref.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], copy.deepcopy(mod.base))
    ref = ref.double()
    pol = copy.deepcopy(ref)
    with torch.no_grad():
        for name, mod in w.items():
            lin = pol.get_submodule(name)
            lin.weight += mod.scaling * (mod.B.double() @ mod.A.double())
    out = []
    for r in replies:
        ids = torch.tensor([prompt + r])
        lp = torch.log_softmax(pol(ids).logits[0].double(), -1)
        lq = torch.log_softmax(ref(ids).logits[0].double(), -1)
        pos = slice(len(prompt) - 1, len(prompt) + len(r) - 1)
        out.append((lp[pos].exp() * (lp[pos] - lq[pos])).sum(-1).tolist())
    return out


@pytest.mark.parametrize("scale", [0.05, 0.01, 1e-3])
def test_check2_float64_reference_agrees(scale):
    # measured 2026-11-25: relative differences 2e-7 (KL 3.7e-3), 4e-7 (6.4e-5),
    # 7e-7 (6.3e-7) on the mean
    m, w = _with_adapter(scale=scale)
    kl, _ = K.group_kl(m, w, PROMPT, REPLIES, 0, DEV)
    ref = _kl64(m, w, PROMPT, REPLIES)
    assert _mean(ref) > 1e-7  # a KL worth comparing
    assert _mean(kl) == pytest.approx(_mean(ref), rel=1e-5)
    for x, y in zip([v for r in kl for v in r], [v for r in ref for v in r], strict=True):
        assert x == pytest.approx(y, rel=1e-3)  # per position: 1.2e-4 at a KL of 3e-7


def test_check3_kl_scales_as_s_squared():
    vals = {}
    for s in (1e-3, 5e-4, 2.5e-4):  # small: at 2e-2 / 1e-2 the ratio is 4.59 (cubic terms)
        m, w = _with_adapter(scale=s)
        kl, _ = K.group_kl(m, w, PROMPT, REPLIES, 0, DEV)
        vals[s] = _mean(kl)
    assert vals[1e-3] / vals[5e-4] == pytest.approx(4.0, rel=0.005)
    assert vals[5e-4] / vals[2.5e-4] == pytest.approx(4.0, rel=0.005)


def test_cached_prompt_equals_full_sequences():
    m, w = _with_adapter(scale=0.05)
    a, ka = K.group_kl(m, w, PROMPT, REPLIES, 0, DEV, hidden=K.hidden_cached)
    b, kb = K.group_kl(m, w, PROMPT, REPLIES, 0, DEV, hidden=K.hidden_plain)
    for x, y in zip([v for r in a for v in r], [v for r in b for v in r], strict=True):
        assert x == pytest.approx(y, rel=1e-4)
    for x, y in zip([v for r in ka for v in r], [v for r in kb for v in r], strict=True):
        assert x == pytest.approx(y, rel=1e-3, abs=1e-9)


def test_chunking_does_not_change_the_numbers():
    m, w = _with_adapter(scale=0.05)
    a, _ = K.group_kl(m, w, PROMPT, REPLIES, 0, DEV, chunk=3)
    b, _ = K.group_kl(m, w, PROMPT, REPLIES, 0, DEV, chunk=1000)
    # the head's matmul blocks differently by shape: float32 rounding only
    for x, y in zip([v for r in a for v in r], [v for r in b for v in r], strict=True):
        assert x == pytest.approx(y, rel=1e-4)


def test_float32_is_enforced():
    m, w = _with_adapter()
    m.to(torch.bfloat16)
    with pytest.raises(K.Kl32Error, match="float32"):
        K.group_kl(m, w, PROMPT, REPLIES, 0, DEV)
    with pytest.raises(K.Kl32Error, match="float32"):
        K.exact_kl(torch.zeros(2, 5, dtype=torch.bfloat16), torch.zeros(2, 5))


def test_strict_fp32_turns_tf32_off_and_restores():
    before = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
    torch.set_float32_matmul_precision("high")
    try:
        with K.strict_fp32(DEV):
            assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.allow_tf32 is False
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.set_float32_matmul_precision(before[1])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(K.Kl32Error, match="autocast"):
            with K.strict_fp32(DEV):
                pass


def test_exact_kl_and_k3_arithmetic():
    p = torch.tensor([[0.0, math.log(3.0)]])  # p = (1/4, 3/4)
    q = torch.tensor([[0.0, 0.0]])  # q = (1/2, 1/2)
    want = 0.25 * math.log(0.5) + 0.75 * math.log(1.5)
    assert K.exact_kl(p, q).item() == pytest.approx(want, rel=1e-6)
    assert K.exact_kl(q, q).item() == 0.0
    d = torch.tensor([0.1])
    assert K.k3(torch.zeros(1), d).item() == pytest.approx(math.exp(0.1) - 0.1 - 1, rel=1e-5)
    s = K.Sums()
    s.add([1.0, 3.0], [0.0, 2.0])
    s.add([5.0], [1.0])
    m = s.means()
    assert m["kl_token_mean"] == 3.0 and m["kl_reply_mean"] == 3.5
    assert m["k3_token_mean"] == 1.0 and m["k3_reply_mean"] == 1.0


def _trace():
    steps = [{"step": i, "tasks": ["t1", "t2"], "prompt_ids": [[1, 2], [3]], "kl": 0.1 * i}
             for i in range(1, 61)]
    rolls = [{"step": i, "slot": s, "task": f"t{s + 1}", "sample": j, "ids": [7, j + 1],
              "advantage": 0.0}
             for i in range(1, 61) for s in range(2) for j in range(3)]
    return steps, rolls


def test_trace_reader_takes_the_last_50_steps_from_stored_ids():
    steps, rolls = _trace()
    g = K.groups_from_trace(steps, rolls)
    assert len(g) == 100 and g[0].step == 11 and g[-1].step == 60
    assert g[1].prompt == [3] and g[1].replies == [[7, 1], [7, 2], [7, 3]]
    assert len(K.groups_from_trace(steps[:20], [r for r in rolls if r["step"] <= 20])) == 40


def test_trace_reader_refuses_runs_without_ids():
    steps, rolls = _trace()
    with pytest.raises(K.Kl32Error, match="prompt_ids"):
        K.groups_from_trace([{k: v for k, v in s.items() if k != "prompt_ids"}
                             for s in steps], rolls)
    with pytest.raises(K.Kl32Error, match="reply ids"):
        K.groups_from_trace(steps, [{k: v for k, v in r.items() if k != "ids"}
                                    for r in rolls])
    bad = [dict(r, task="t9") if r["step"] == 60 else r for r in rolls]
    with pytest.raises(K.Kl32Error, match="rollout task"):
        K.groups_from_trace(steps, bad)
    with pytest.raises(K.Kl32Error, match="no rollouts"):
        K.groups_from_trace(steps, [r for r in rolls if r["step"] != 55])


def test_check5_a_different_start_is_refused():
    run = {"start_tensor_digest": "a" * 64, "reference_sha256": "b" * 64,
           "dtype": "bfloat16", "device": "cuda"}
    assert K.reference_problems(run, "a" * 64, "b" * 64, "bfloat16", "cuda") == []
    assert K.reference_problems(run, "a" * 64, "b" * 64, "bfloat16", "mps") == []  # digest
    p = K.reference_problems(run, "c" * 64, "b" * 64, "bfloat16", "cuda")
    assert len(p) == 1 and "start adapter" in p[0]
    p = K.reference_problems(run, "a" * 64, "d" * 64, "bfloat16", "cuda")
    assert len(p) == 1 and "merged start" in p[0]
    p = K.reference_problems(run, "a" * 64, "d" * 64, "float32", "cuda")
    assert len(p) == 2 and "rebuilt in float32" in p[0]
    old = {"start_tensor_digest": "a" * 64, "device": "cuda"}  # no digest, no dtype
    assert K.reference_problems(old, "a" * 64, "x" * 64, "bfloat16", "cuda") == []
    assert "can't be checked" in K.reference_problems(old, "a" * 64, "x", "bfloat16",
                                                      "mps")[0]


def test_weights_digest_sees_one_ulp():
    from tinytools.rlstart import weights_sha256

    a, b = _tiny(torch.bfloat16), _tiny(torch.bfloat16)
    assert weights_sha256(a) == weights_sha256(b)
    with torch.no_grad():
        w = b.model.layers[0].mlp.up_proj.weight
        w.view(torch.int16)[0, 0] += 1  # the next bf16 value: one ulp
    assert weights_sha256(a) != weights_sha256(b)


def test_r7a_reads_every_rl_seeds_kl32(tmp_path):
    import json

    from tinytools import rlreport as R

    lab = {"rl": lambda s: f"A-rl-seed{s}"}
    for s, v in ((1, 0.002), (2, 0.004), (3, None)):
        d = tmp_path / lab["rl"](s)
        d.mkdir()
        (d / "run.json").write_text(json.dumps({"adapter_sha256": f"ad{s}"}))
        if v is not None:
            (d / "kl32.json").write_text(json.dumps({"kl_token_mean": v,
                                                     "adapter_sha256": f"ad{s}"}))
    mean, per = R.kl32_mean(tmp_path, lab)
    assert math.isnan(mean)
    assert per == [(1, 0.002, ""), (2, 0.004, ""), (3, None, "kl32.json missing")]
    f3 = tmp_path / "A-rl-seed3" / "kl32.json"
    f3.write_text(json.dumps({"kl_token_mean": 0.006, "adapter_sha256": "other"}))
    mean, per = R.kl32_mean(tmp_path, lab)  # another adapter's KL: refused, as missing
    assert math.isnan(mean) and per[2][1] is None and "refused" in per[2][2]
    f3.write_text(json.dumps({"kl_token_mean": 0.006, "adapter_sha256": "ad3"}))
    mean, _ = R.kl32_mean(tmp_path, lab)
    assert mean == pytest.approx(0.004)
    assert math.isnan(R.kl32_mean(tmp_path / "none", lab)[0])


class _Rep:
    def __init__(self):
        self.lines = []

    def section(self, t):
        self.lines.append(t)

    def kv(self, k, v, wrap=False):
        self.lines.append(f"{k}: {v}")

    def note(self, t, wrap=False):
        self.lines.append(t)


def test_r7a_undecided_writes_nothing(tmp_path):
    """Kept the habit with a seed's kl32.json missing: no design, nothing written, an
    earlier design file removed, and the reason printed (T3b review B1)."""
    import json

    from tinytools import rlreport as R
    from tinytools import rlstats as S

    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "milestone1.json").write_text(
        json.dumps({"gate": {"final_groups": 900}}))
    base = tmp_path / "outputs" / "grpo"
    lab = {"rl": lambda s: f"A-rl-seed{s}"}
    for s in (1, 2, 3):
        (base / lab["rl"](s)).mkdir(parents=True)
        (base / lab["rl"](s) / "run.json").write_text(json.dumps({"adapter_sha256": "x"}))
    (base / "stage2-design.txt").write_text("g16\n")
    same = S.Diff("q", "RL", "SFT-same", 0, 0, -1, 1, (0.5, 0.5, 0.5))  # matches
    diffs = {("rl", "sftsame", k): same for k in R.PRIMARY5}
    rep = _Rep()
    R._r7a(rep, tmp_path, S.KEPT, diffs, 0.001, True, False, "test", base, lab)
    text = "\n".join(rep.lines)
    assert "undecided: nothing written" in text
    assert "seed 1: kl32.json missing" in text
    assert not (base / "stage2-design.txt").exists()
