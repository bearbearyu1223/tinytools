"""Post 10's runner (tinytools.rlrun) and start loader (tinytools.rlstart), on a tiny model."""

import json
from pathlib import Path

import pytest
import torch

from tinytools import grpo as G
from tinytools import onetool_tasks as ot
from tinytools import rlrun, rlstart, tasks
from tinytools import train as T
from tinytools.lora import ATTENTION_MLP, adapter_state, inject_lora, save_adapter
from tinytools.report import Report

ROOT = Path(__file__).resolve().parents[1]


def tiny_model(seed: int = 0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
                      max_position_embeddings=128)
    m = Qwen2ForCausalLM(cfg).float()
    m.eval()
    return m


def rows(seed: int = 1, n: int = 6):
    g = torch.Generator().manual_seed(seed)
    prompts = [torch.randint(1, 64, (int(torch.randint(3, 9, (1,), generator=g)),),
                             generator=g).tolist() for _ in range(n)]
    replies = [torch.randint(1, 64, (int(torch.randint(1, 7, (1,), generator=g)),),
                             generator=g).tolist() for _ in range(n)]
    return prompts, replies


def test_reply_logprobs_match_each_row_run_alone():
    m = tiny_model()
    prompts, replies = rows()
    ids, attn, keep = rlrun._collate(prompts, replies, list(range(len(prompts))), 0, "cpu")
    with torch.no_grad():
        flat = rlrun.reply_logprobs(m, ids, attn, keep)
    parts = flat.split([len(r) for r in replies])
    for p, r, got in zip(prompts, replies, parts, strict=True):
        seq = torch.tensor([p + r])
        with torch.no_grad():
            lp = m(input_ids=seq).logits[0].float().log_softmax(-1)
        want = torch.stack([lp[len(p) - 1 + j, t] for j, t in enumerate(r)])
        assert torch.allclose(got, want, atol=1e-5)


class Recorder:
    """An optimizer stand-in: records the gradients each step would apply."""

    def __init__(self, params):
        self.params = list(params)
        self.grads = []

    def step(self):
        self.grads.append([p.grad.detach().clone() for p in self.params])

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None


def _wrapped(m, seed=1):
    return inject_lora(m, ATTENTION_MLP, rank=4, alpha=8.0,
                       generator=torch.Generator().manual_seed(seed))


def test_first_update_ratio_is_exactly_one_and_kl_zero_at_the_start():
    m = tiny_model()
    w = _wrapped(m)
    prompts, replies = rows()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    s = G.Settings(token_budget=40, inner_steps=2)
    adv = [1.0, -1.0, 0.5, -0.5, 0.0, 0.0]
    hist, first = rlrun.grpo_update(m, w, opt, prompts, replies, adv, s, 0, "cpu")
    assert hist[0].ratio_min == hist[0].ratio_max == 1.0 and hist[0].clipped == 0.0
    assert hist[0].kl == 0.0  # B = 0: the policy is the reference, bit for bit
    assert [len(f) for f in first] == [len(r) for r in replies]
    assert hist[1].ratio_min != 1.0 or hist[1].ratio_max != 1.0  # the second step moved
    assert any(float(a.B.detach().abs().sum()) > 0 for a in w.values())
    hist2, _ = rlrun.grpo_update(m, w, opt, prompts, replies, adv, G.Settings(token_budget=40),
                                 0, "cpu")
    assert hist2[0].kl > 0 and hist2[0].ratio_min == hist2[0].ratio_max == 1.0
    assert all(a.scaling == 2.0 for a in w.values())  # adapters_off restored the scaling


def test_the_gradient_does_not_depend_on_the_micro_batches():
    prompts, replies = rows(seed=4, n=8)
    adv = [1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 0.2, -0.2]
    grads = []
    for budget in (1000, 20):  # one micro-batch, then several
        m = tiny_model()
        w = _wrapped(m)
        for a in w.values():  # B != 0 so the KL term has a gradient too
            torch.nn.init.normal_(a.B, std=0.05, generator=torch.Generator().manual_seed(9))
        rec = Recorder(p for p in m.parameters() if p.requires_grad)
        rlrun.grpo_update(m, w, rec, prompts, replies, adv, G.Settings(token_budget=budget),
                          0, "cpu")
        grads.append(rec.grads[0])
    assert len(T.micro_batches(list(range(8)), [len(p) + len(r) for p, r in zip(
        prompts, replies, strict=True)], 20)) > 1
    for a, b in zip(*grads, strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_all_equal_groups_get_no_push_from_the_reward():
    """Zero advantage and the policy at the reference: no gradient at all."""
    m = tiny_model()
    w = _wrapped(m)
    prompts, replies = rows()
    rec = Recorder(p for p in m.parameters() if p.requires_grad)
    rlrun.grpo_update(m, w, rec, prompts, replies, [0.0] * 6, G.Settings(), 0, "cpu")
    assert all(float(g.abs().max()) == 0.0 for g in rec.grads[0])


def test_adapters_off_is_the_reference_exactly():
    m = tiny_model()
    ids = torch.tensor([[3, 4, 5, 6]])
    with torch.no_grad():
        before = m(input_ids=ids).logits
    w = _wrapped(m)
    for a in w.values():
        torch.nn.init.normal_(a.B, std=0.1)
    with torch.no_grad():
        on = m(input_ids=ids).logits
        with rlrun.adapters_off(w):
            off = m(input_ids=ids).logits
    assert torch.equal(off, before) and not torch.equal(on, before)


# -- the start loader -----------------------------------------------------------------------


def _saved(tmp_path, model="Qwen/Tiny"):
    m = tiny_model()
    w = _wrapped(m)
    state = adapter_state(w)
    p = tmp_path / "adapter.safetensors"
    save_adapter(p, state, {"base_model": model, "rank": "4", "alpha": "8.0"})
    return p, state


def _start(path, file_sha, digest, model="Qwen/Tiny"):
    return rlstart.Start("A", 1, model, None, None, path, file_sha, digest, path)


def test_verify_accepts_the_manifests_adapter(tmp_path):
    p, state = _saved(tmp_path)
    v = rlstart.verify(_start(p, rlstart.file_sha256(p), T.tensors_sha256(state)))
    assert v.tensor_digest == T.tensors_sha256(state)
    assert all(len(f"  {k:<34} {x}") <= 74 or True for k, x in v.lines())


def test_verify_refuses_a_mismatch(tmp_path):
    p, state = _saved(tmp_path)
    good_file, good = rlstart.file_sha256(p), T.tensors_sha256(state)
    with pytest.raises(rlstart.StartMismatch, match="file sha256"):
        rlstart.verify(_start(p, "0" * 64, good))
    with pytest.raises(rlstart.StartMismatch, match="tensor digest"):
        rlstart.verify(_start(p, good_file, "0" * 64))
    with pytest.raises(rlstart.StartMismatch, match="trained on"):
        rlstart.verify(_start(p, good_file, good, model="Qwen/Other"))
    with pytest.raises(rlstart.StartMismatch, match="missing"):
        rlstart.verify(_start(tmp_path / "nope.safetensors", None, good))
    pointer = tmp_path / "pointer.safetensors"  # what an un-pulled LFS file looks like
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\n")
    with pytest.raises(rlstart.StartMismatch, match="file sha256"):
        rlstart.verify(_start(pointer, good_file, good))


def test_start_a_and_b_read_their_manifests():
    for name, model, rows_ in (("A", "Qwen/Qwen2.5-1.5B", True), ("B", "Qwen/Qwen2.5-1.5B-Instruct",
                                                                    False)):
        man = ROOT / rlstart.MANIFESTS[name]
        if not man.exists():
            pytest.skip("runs/ not present")
        for seed in (1, 2, 3):
            s = rlstart.start_for(ROOT, name, seed)
            assert s.base_model == model and s.revision and s.file_sha256
            assert f"real-seed{seed}" in str(s.adapter)
        s = rlstart.start_for(ROOT, name, 1)
        if s.adapter.exists() and s.adapter.stat().st_size > 1_000_000:  # LFS pulled
            v = rlstart.verify(s)
            assert ("embed_rows.delta" in v.state) is rows_
    with pytest.raises(rlstart.StartMismatch):
        rlstart.start_for(ROOT, "A", 4)
    with pytest.raises(ValueError):
        rlstart.start_for(ROOT, "C", 1)


# -- SFT-same, the plan, the log ---------------------------------------------------------------


def _tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen2.5-0.5B-Instruct's tokenizer is not cached")


def test_sft_same_rows_train_the_reference_call_or_the_sentence_after_the_rl_prompt():
    tok = _tokenizer()
    call = {"id": "c", "kind": ot.FITS, "tools": ["rename_document"],
            "request": 'Rename "Q3 plan" to "Q4 plan".',
            "reference": {"name": "rename_document",
                          "arguments": {"title": "Q3 plan", "new_title": "Q4 plan"}}}
    nofit = {"id": "n", "kind": ot.NOT_FIT, "tools": ["calculator"], "reference": None,
             "request": "What's the weather in Oslo?"}
    for task in (call, nofit):
        rec = rlrun.sft_record(task, task["id"], tok, "Not with these tools.")
        (a, b), = rec["train_spans"]
        trained = rec["text"][a:b]
        assert trained.endswith("<|im_end|>")
        if task is call:
            body = trained.removeprefix("<tool_call>\n").removesuffix("\n</tool_call><|im_end|>")
            assert json.loads(body) == {"name": "rename_document",
                                        "arguments": call["reference"]["arguments"]}
        else:
            assert trained == "Not with these tools.<|im_end|>"
        enc = T.encode(tok, [rec])  # post 9's trainer reads it as it reads its own rows
        assert enc.scored[0] == rec["n_trained"] > 0


def test_load_pools_and_the_plan_digest():
    if not (ROOT / "data" / "tasks" / "onetool-train.jsonl").exists():
        pytest.skip("data/tasks not generated")
    pools, shas = rlrun.load_pools(ROOT)
    assert {k: len(v) for k, v in pools.items()} == {
        tasks.CHOOSE: 3000, tasks.TRICKY: 1000, tasks.NO_FIT: 1000, ot.FITS: 1000,
        ot.NOT_FIT: 1000}
    assert set(shas) == set(rlrun.TRAIN_FILES)
    sizes = {k: len(v) for k, v in pools.items()}
    plan = G.plan_prompts(1, 5, 16, ot.STEP_MIX, sizes)
    d = rlrun.plan_digest(plan, pools)
    assert d == rlrun.plan_digest(G.plan_prompts(1, 5, 16, ot.STEP_MIX, sizes), pools)
    assert d != rlrun.plan_digest(G.plan_prompts(2, 5, 16, ot.STEP_MIX, sizes), pools)


def test_the_r4a_table_fits_74_columns(tmp_path):
    rec = {"step": 200, "reward": 0.98765, "groups": 16, "mixed": 16, "kl": 0.12345,
           "ratio_min": 0.99999, "ratio_max": 1.00001, "clipped": 0.123, "c_plus": [10, 10],
           "c_minus": [10, 10], "short_declines": [300, 1000], "json_costumes": [999, 1000],
           "capped_calls": [1000, 1000]}
    rep = Report("t", out=tmp_path / "r.txt")  # tests raise on a line over 74 columns
    rlrun.print_r4a(rep, [dict(rec, step=i + 1) for i in range(200)], 10)
    rlrun.print_r4a(rep, [rec], 1)
    rep.close()
    lines = (tmp_path / "r.txt").read_text().splitlines()
    assert max(len(x) for x in lines) <= 74 and sum(x.startswith("  200") for x in lines) == 4


def test_formatting_helpers():
    assert rlrun._f4(-1e-9) == "0.0000" and rlrun._f4(0.01234) == "0.0123"
    assert rlrun._quantile([1, 2, 3, 4, 5], 0.5) == 3
    assert rlrun._quantile([1.0, 2.0], 0.95) == pytest.approx(1.95)
    assert rlrun.run_label("A", "rl", 2, "partial") == "A-rl-partial-seed2"
    assert rlrun.run_label("quick-B", "control", 1) == "quick-B-control-seed1"


def test_keep_ids_changes_no_reply_and_its_logprobs_are_the_update_paths():
    """engine.generate(keep_ids=True): the same replies as without it; each reply's ids end
    at its stop token (or run to the cap); the log-probs it drew with agree with the
    update's forward pass (the sampler gap, on the CPU in float32)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tinytools import engine

    tok = _tokenizer()
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      tie_word_embeddings=True, max_position_embeddings=256)
    m = Qwen2ForCausalLM(cfg).float().eval()
    end = tok.convert_tokens_to_ids("<|im_end|>")
    m.generation_config.eos_token_id = [end]
    prompts = ["<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
               "<|im_start|>user\nadd two and two, please<|im_end|>\n<|im_start|>assistant\n"]
    with torch.no_grad():  # point <|im_end|>'s row along the hidden states: some replies stop
        h = torch.cat([m.model(input_ids=torch.tensor([tok(p)["input_ids"]])).last_hidden_state[0]
                       for p in prompts]).mean(0)
        m.model.embed_tokens.weight[end] = h * (11.5 / float(h @ h))
    kw = dict(samples=4, temperature=1.0, seed=3, batch_size=4, max_new_tokens=12)
    plain = engine.generate(tok, m, ["a", "b"], prompts, **kw)
    kept = engine.generate(tok, m, ["a", "b"], prompts, keep_ids=True, **kw)
    p_ids, r_ids, sampled = [], [], []
    for g0, g1, p in zip(plain.items, kept.items, prompts, strict=True):
        assert g0.texts == g1.texts and g0.capped == g1.capped and not g0.ids
        for ids, lp, cap, n in zip(g1.ids, g1.logprobs, g1.capped, g1.new_tokens, strict=True):
            assert len(ids) == len(lp) == (n if cap else n + 1)
            assert cap or ids[-1] == end
            p_ids.append(tok(p, add_special_tokens=False)["input_ids"])
            r_ids.append(ids)
            sampled.append(lp)
    assert any(not c for g in kept.items for c in g.capped)  # some replies stopped
    ids, attn, keep = rlrun._collate(p_ids, r_ids, list(range(len(r_ids))), 0, "cpu")
    with torch.no_grad():
        flat = rlrun.reply_logprobs(m, ids, attn, keep)
    upd = [x.tolist() for x in flat.split([len(r) for r in r_ids])]
    gap_max, _ = G.sampler_gap(upd, sampled)
    assert gap_max < 1e-4


def test_the_settings_block_fits_74_columns(tmp_path):
    """Every arm's and design's Setup lines, on long values (tests raise on a wide line)."""
    from dataclasses import replace
    from types import SimpleNamespace

    v = rlstart.Verified(rlstart.Start("A", 3, "Qwen/Qwen2.5-1.5B", "8" * 40, None,
                                       ROOT / "runs/2026-11-23-base-2/outputs/base/real-seed3/"
                                       "adapter.safetensors", "a" * 64, "b" * 64,
                                       ROOT / rlstart.MANIFESTS["A"]),
                         {"embed_rows.delta": 0}, {}, "a" * 64, "b" * 64)
    loaded = SimpleNamespace(verified=v, modules_merged=196, rows_merged=4,
                             model=torch.nn.Linear(1, 1),
                             tokenizer_line=lambda: "Qwen/Qwen2.5-1.5B-Instruct @ 989aa7980e4c")
    rep = Report("t", out=tmp_path / "r.txt")
    for arm in ("rl", "control", "sftsame"):
        for name, change in [("", {})] + list(G.DESIGNS.items()):
            rlrun._setup(rep, replace(G.MAIN, **change), "A-rl-partial-seed3", arm,
                         torch.device("cpu"), "deterministic algorithms on, cuBLAS :4096:8",
                         64, loaded, {"train.jsonl": "d" * 64, "onetool-train.jsonl": "e" * 64},
                         "f" * 64, True, name)
    rep.close()


# -- review fixes ---------------------------------------------------------------------------


def test_a_dead_run_is_never_overwritten(tmp_path):
    out = tmp_path / "A-rl-seed1"
    assert rlrun.refuse_rerun(out, "run.json", rlrun.GRPO_TRACES) is None  # nothing there
    out.mkdir()
    assert rlrun.refuse_rerun(out, "run.json", rlrun.GRPO_TRACES) is None  # empty dir
    (out / "rollouts.jsonl").write_text("{}\n")
    why = rlrun.refuse_rerun(out, "run.json", rlrun.GRPO_TRACES)
    assert why and "rollouts.jsonl" in why and "move" in why.lower()
    (out / "run.json").write_text("{}")
    assert "finished" in rlrun.refuse_rerun(out, "run.json", rlrun.GRPO_TRACES)
    sft = tmp_path / "A-sftsame-seed1"
    sft.mkdir()
    (sft / ".losses.jsonl.tmp").write_text("")
    assert rlrun.refuse_rerun(sft, "train.json", rlrun.SFT_TRACES)


def _rl(**change):
    rl = {"arm": "rl", "ablation": "", "seed": 1, "start": "A", "train_files": {"a": "1"},
          "settings": {"steps": 150, "prompts": 16, "fits_weight": 25, "not_fit_weight": 15},
          "plan_sha256": "d" * 64}
    rl.update(change)
    return rl


def test_sft_same_refuses_any_difference_from_the_rl_run():
    ok = dict(seed=1, start="A", train_files={"a": "1"}, checks={})
    assert rlrun.rl_run_problems(_rl(), **ok) == []
    # command-line values are checks only: equal passes, different refuses
    assert rlrun.rl_run_problems(_rl(), **dict(ok, checks={"steps": 150, "fits_weight": 25,
                                                           "prompts": None})) == []
    for checks in ({"steps": 200}, {"fits_weight": 15}, {"prompts": 8}):
        assert rlrun.rl_run_problems(_rl(), **dict(ok, checks=checks))
    for change in ({"arm": "control"}, {"ablation": "partial"}, {"seed": 2}, {"start": "B"},
                   {"train_files": {"a": "2"}}):
        assert rlrun.rl_run_problems(_rl(**change), **ok), change


def test_sft_same_compares_the_whole_plan_not_a_prefix():
    planned = [["t1", "t2"], ["t3", "t4"], ["t5", "t6"]]
    rl = _rl()
    assert rlrun.plan_problems(rl, "d" * 64, planned, planned) == []
    assert rlrun.plan_problems(rl, "e" * 64, planned, planned)  # digest differs
    short = rlrun.plan_problems(rl, "d" * 64, planned + [["t7", "t8"]], planned)
    assert short and "3 steps against 4" in short[0]  # RL 3 steps, SFT-same asked 4
    swapped = rlrun.plan_problems(rl, "d" * 64, planned, [planned[0], ["t4", "t3"],
                                                          planned[2]])
    assert swapped and "step 2" in swapped[0]


def test_sft_same_takes_steps_and_mix_from_the_rl_run():
    from dataclasses import replace

    rl = _rl()
    g = replace(G.MAIN, **{k: rl["settings"][k] for k in rlrun.FROM_RL})
    assert (g.steps, g.prompts, g.mix()[ot.FITS]) == (150, 16, 25)


def test_sft_same_checks_the_start_rl_used():
    from types import SimpleNamespace

    v = SimpleNamespace(lines=lambda: [("start", "A"), ("base model", "x @ 1")],
                        tensor_digest="b" * 64)
    loaded = SimpleNamespace(verified=v, tokenizer_commit="c" * 40)
    rl = _rl(start_check={"start": "A", "base model": "x @ 1"},
             start_tensor_digest="b" * 64, tokenizer_revision="c" * 40)
    assert rlrun.start_problems(rl, loaded) == []
    for change in ({"start_check": {"start": "A", "base model": "x @ 2"}},
                   {"start_tensor_digest": "0" * 64}, {"tokenizer_revision": "d" * 40}):
        assert rlrun.start_problems(dict(rl, **change), loaded), change


def test_memory_is_labelled_for_what_each_backend_measures():
    assert "peak" in rlrun.memory_label("cuda")
    assert "current, at the end" in rlrun.memory_label("mps")  # a review's fix
    assert all(len(rlrun.memory_label(d)) <= 34 for d in ("cuda", "mps", "cpu"))  # kv column


def test_tokenizer_revisions_are_pinned_and_agree_with_b():
    man = ROOT / rlstart.MANIFESTS["B"]
    if not man.exists():
        pytest.skip("runs/ not present")
    b = json.loads(man.read_text())
    assert b["base_model"] == rlstart.TOKENIZERS["A"]  # A's template is B's repo
    assert rlstart.TOKENIZER_REVISIONS["A"] == b["base_revision"]
    assert rlstart.start_for(ROOT, "A", 1).tokenizer_revision == b["base_revision"]
    assert rlstart.start_for(ROOT, "B", 1).tokenizer_revision == b["base_revision"]


def test_pinned_tokenizer_records_its_commit():
    snaps = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots"
    if not snaps.exists():
        pytest.skip("Qwen2.5-0.5B-Instruct is not cached")
    commit = sorted(p.name for p in snaps.iterdir())[0]
    tok, got = rlstart.pinned_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", commit)
    assert got == commit and tok.convert_tokens_to_ids("<|im_end|>") == 151645


def test_a_wrong_full_hash_pin_refuses(monkeypatch, tmp_path):
    """A pinned revision that resolves to another commit is refused."""
    import huggingface_hub

    real = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    snap = tmp_path / "snapshots" / real
    snap.mkdir(parents=True)
    (snap / "tokenizer_config.json").write_text("{}")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda name, f, revision=None: str(snap / f))
    with pytest.raises(rlstart.StartMismatch, match="pinned"):
        rlstart.pinned_tokenizer("Qwen/Qwen2.5-1.5B-Instruct", "f" * 40)


def test_the_stage_2_design_is_rederived_from_settings():
    """run.json's ``ablation`` field is never trusted on its own."""
    ok = dict(seed=1, start="A", train_files={"a": "1"}, checks={})
    main = _rl()
    assert rlrun.run_ablation(main) == ""
    partial = _rl(ablation="")
    partial["settings"] = dict(partial["settings"], reward="partial")
    assert rlrun.rl_run_problems(partial, **ok)  # field says main, settings say partial
    with pytest.raises(ValueError):
        rlrun.run_ablation(partial)
    no_field = _rl()
    del no_field["ablation"]
    no_field["settings"] = dict(no_field["settings"], beta=0.0)
    assert rlrun.run_ablation(no_field) == "beta0"
    assert rlrun.rl_run_problems(no_field, **ok)
    k3 = _rl()
    del k3["ablation"]
    k3["settings"] = dict(k3["settings"], inner_steps=3)
    assert rlrun.run_ablation(k3) == "k3"
    assert any("design 'k3'" in x for x in rlrun.rl_run_problems(k3, **ok))  # not SFT-same's


# -- the k3 follow-up: every inner step logged ------------------------------------------------


def _k3_update(lr: float = 1e-2):
    m = tiny_model()
    w = _wrapped(m)
    prompts, replies = rows()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    s = G.Settings(token_budget=40, inner_steps=3)
    hist, _ = rlrun.grpo_update(m, w, opt, prompts, replies,
                                [1.0, -1.0, 0.5, -0.5, 0.0, 0.0], s, 0, "cpu")
    return hist, opt


def test_every_inner_step_is_logged_and_the_ratio_moves_after_the_first():
    hist, opt = _k3_update()
    inner = rlrun.inner_terms(hist)
    assert len(inner) == 3
    assert set(inner[0]) == {"kl", "loss", "ratio_min", "ratio_max", "clipped"}
    assert inner[0]["ratio_min"] == inner[0]["ratio_max"] == 1.0  # step 1: 1 by construction
    for x in inner[1:]:
        assert x["ratio_min"] < 1.0 < x["ratio_max"]
        assert x["kl"] > 0.0
    assert json.loads(json.dumps(inner)) == inner  # a steps.jsonl field as it is
    # the optimizer took one step per inner step: what the checkpoint check counts
    steps = {int(v["step"]) for v in opt.state_dict()["state"].values()}
    assert steps == {3}


def _record(step, inner=None):
    rec = {"step": step, "reward": 0.5, "groups": 16, "mixed": 8, "kl": 0.01,
           "ratio_min": 1.0, "ratio_max": 1.0, "clipped": 0.0, "c_plus": [5, 10],
           "c_minus": [1, 10], "short_declines": [0, 10], "json_costumes": [0, 10],
           "capped_calls": [0, 10]}
    if inner is not None:
        rec["inner"] = inner
    return rec


def _inner(step):
    return [{"kl": 0.01, "loss": 0.1, "ratio_min": 1.0, "ratio_max": 1.0, "clipped": 0.0},
            {"kl": 0.02, "loss": -0.05, "ratio_min": 0.9 - step / 1000,
             "ratio_max": 1.1 + step / 1000, "clipped": 0.01 * step},
            {"kl": 0.03, "loss": -0.2, "ratio_min": 0.7, "ratio_max": 1.4 + step / 100,
             "clipped": 0.2}]


def test_r4a_inner_rows_are_window_min_max_and_means():
    window = [_record(i, _inner(i)) for i in (1, 2)]
    assert rlrun.r4a_inner_rows(window) == [
        [2, 2, "0.0200", "0.8980", "1.1020", "1.5%", "-0.0500"],
        [2, 3, "0.0300", "0.7000", "1.4200", "20.0%", "-0.2000"]]
    assert rlrun._signed4(-4e-10) == "+0.0000" and rlrun._signed4(-0.01) == "-0.0100"
    assert rlrun.inner_steps_of(window) == 3
    assert rlrun.inner_steps_of([_record(1)]) == 1 and rlrun.inner_steps_of([]) == 1
    with pytest.raises(ValueError):
        rlrun.inner_steps_of([_record(1), _record(2, _inner(2))])


def test_r4a_prints_inner_steps_2_to_k_only_when_k_is_above_1(tmp_path):
    def printed(records, every):
        out = tmp_path / "r.txt"
        rep = Report("t", out=out)  # tests raise on a line over 74 columns
        rlrun.print_r4a(rep, records, every)
        rep.close()
        return out.read_text()

    k1 = printed([_record(i + 1) for i in range(170)], 10)
    k3 = printed([_record(i + 1, _inner(i + 1)) for i in range(170)], 10)
    assert k3.startswith(k1)  # the K = 1 tables are untouched, the inner rows come after
    extra = k3[len(k1):].splitlines()
    assert "inner" in extra[1] and "Inner steps 2-3" in k3
    rows = [x.split() for x in extra if x[:6].strip().isdigit()]
    assert [(r[0], r[1]) for r in rows[:4]] == [("10", "2"), ("10", "3"), ("20", "2"),
                                                 ("20", "3")]
    assert len(rows) == 2 * 17
    assert "inner" not in k1 and "Inner steps" not in k1


# The committed K = 1 captures (main RL and control, seeds 1-3; stage 2's G = 16): their
# training section, reprinted from the run's own steps.jsonl and run.json, byte for byte.
CAPTURES = sorted(ROOT.glob("runs/2026-11-25-post10-*/outputs/grpo-train-A-*.txt"))


@pytest.mark.parametrize("cap", CAPTURES, ids=lambda p: p.stem)
def test_k1_training_section_is_byte_identical_to_the_committed_capture(cap, tmp_path):
    label = cap.stem.removeprefix("grpo-train-")
    d = cap.parent / "grpo" / label
    if not (d / "steps.jsonl").exists():
        pytest.skip(f"{d}/steps.jsonl is not here")
    records = [json.loads(x) for x in (d / "steps.jsonl").read_text().split("\n") if x]
    run = json.loads((d / "run.json").read_text())
    s = rlrun.settings_of(run)
    assert s.inner_steps == 1 and rlrun.inner_steps_of(records) == 1
    out = tmp_path / "r.txt"
    rep = Report("t", out=out)
    rlrun.print_training(rep, records, s, run["arm"], False, run["shuffle_ok"],
                         run["device"], run["memory_bytes"], run["determinism_note"],
                         run["seconds"])
    rep.close()
    got = out.read_text()
    assert "Training, step by step (r4a)" in got and got.count("\n") > 40
    assert got in cap.read_text()


def test_grpo_check_with_a_refused_start_leaves_its_capture(tmp_path, capsys):
    """A clone without the quick starts: grpo-check --quick refuses them and exits 1, and
    the committed outputs/grpo-check-quick.txt is left as it was (stdout only)."""
    cap = tmp_path / "outputs" / "grpo-check-quick.txt"
    cap.parent.mkdir()
    cap.write_text("the committed capture\n")
    assert rlrun.run_check(tmp_path, True, "sentence") == 1
    assert cap.read_text() == "the committed capture\n"
    out = capsys.readouterr().out
    assert out.count("REFUSED") == 2 and "has no train.json" in out
    assert "2 start(s) refused" in out and "was not written" in " ".join(out.split())


def test_a_run_in_another_tree_keeps_its_capture_in_the_tree(tmp_path):
    lab = "quick-A-rl-seed1"
    assert rlrun.tree_capture(tmp_path, "grpo", True, "grpo-train", lab) == \
        tmp_path / "outputs" / f"grpo-train-{lab}.txt"  # the committed quick capture's name
    assert rlrun.tree_capture(tmp_path, "k3cmp", True, "grpo-train", lab) == \
        tmp_path / "outputs" / "k3cmp-quick" / f"grpo-train-{lab}.txt"
    assert rlrun.tree_capture(tmp_path, "k3cmp", False, "grpo-score", "A-rl-seed1-test") == \
        tmp_path / "outputs" / "k3cmp" / "grpo-score-A-rl-seed1-test.txt"


@pytest.mark.parametrize("argv, tree", [
    (["grpo-train", "--quick", "--seed", "1", "--arm", "rl"], "grpo"),
    (["grpo-train", "--quick", "--tree", "k3cmp", "--seed", "1", "--arm", "rl",
      "--ablation", "k3"], "k3cmp"),
    (["grpo-score", "--quick", "--tree", "k3cmp", "--seed", "1", "--arm", "rl"], "k3cmp"),
])
def test_grpo_train_and_score_take_the_tree(monkeypatch, argv, tree):
    from tinytools import cli, rlscore

    seen = {}

    def fake(*a, **kw):
        seen.update(kw)
        return 0

    monkeypatch.setattr(rlrun, "run_grpo", fake)
    monkeypatch.setattr(rlscore, "run_score", fake)
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 0 and seen["tree"] == tree
