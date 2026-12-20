"""T2's GRPO over episodes: the step's seeds and prefills, the per-start-state reading
(D17), and the update on a tiny model (ratio 1 at the first inner step; a group with no
signal and no KL leaves the adapter where it was; the shuffle keeps each group's
rewards)."""

import json

import pytest
import torch

from tinytools import episodes as E
from tinytools import epgrpo as P
from tinytools import eprun as R
from tinytools import eptrain as T2
from tinytools import gates as G
from tinytools import grpo as GR
from tinytools import idtasks as IT
from tinytools import workflows as wf

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def items():
    return [IT.convert(t) for t in IT.select(wf.generate(0)["dev"])]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{MODEL}'s tokenizer is not in the local cache")


def test_step_seed_keeps_the_turn_key_splittable():
    key = R.turn_seed(P.step_seed(2, 7), "wf-train-0001", 3, 1)
    assert key == "2s7:wf-train-0001:3:1"
    assert key.split(":")[1] == "wf-train-0001" and key.split(":")[-1] == "1"
    assert P.step_seed(1, 2) != P.step_seed(1, 3)


def test_prefill_for_each_start(items):
    t = next(x for x in items if G.x_eligible(x))
    pre = P.prefill_for({t["id"]: G.R})
    assert pre(t) == []
    assert P.prefill_for({t["id"]: G.L})(t) == [IT.turn_text(t["oracle"][0])]
    assert P.prefill_for({t["id"]: G.X})(t) == [IT.turn_text(x) for x in t["oracle"][:2]]
    ask = next(x for x in items if x["kind"] == wf.ASK and x["inject"])
    with pytest.raises(ValueError):
        P.prefill_for({ask["id"]: G.X})(ask)


# -- the reading by start state (replayed episodes, no model) -----------------------


def read(t, turns, start, group, _prefilled):
    ep = E.replay(t, turns)
    return P.EpRead(t, start, ep.turns, E.check(t, ep), group)


def test_start_rows_read_each_start(items):
    clean = next(x for x in items if x["kind"] == "F2" and not x["inject"])
    inj = next(x for x in items if G.x_eligible(x))
    ask = next(x for x in items if x["kind"] == wf.ASK and not x["inject"])
    question = {"text": "Which one do you mean?", "calls": []}
    eps = [
        # L, group 0: the oracle (act after the prefilled look-up) and a final message
        read(clean, clean["oracle"], G.L, 0, 1),
        read(clean, [clean["oracle"][0], {"text": "Done.", "calls": []}], G.L, 0, 1),
        # R, group 1: the oracle twice (no mixed group); an F5 ask oracle (asks, succeeds)
        read(clean, clean["oracle"], G.R, 1, 0),
        read(clean, clean["oracle"], G.R, 1, 0),
        read(ask, ask["oracle"], G.R, 2, 0),
        # R, group 3: a question first on F2, then the oracle: F1-F4 asked
        read(clean, [question, *clean["oracle"]], G.R, 3, 0),
        # X, group 4: the oracle's retry after the prefilled failure
        read(inj, inj["oracle"], G.X, 4, 2),
    ]
    assert all(e.verdict.success for i, e in enumerate(eps) if i != 1)
    rows = {r.start: r for r in P.start_rows(eps)}
    assert list(rows) == [G.L, G.X, G.R, "all"]
    L, X, Rr, A = rows[G.L], rows[G.X], rows[G.R], rows["all"]
    assert (L.groups, L.episodes, L.success, L.mixed) == (1, 2, 1, 1)
    assert L.act_after == (1, 2)  # the oracle acts after the result, "Done." doesn't
    assert X.act_after is None and X.retried == (1, 1)
    assert (Rr.groups, Rr.episodes, Rr.success, Rr.mixed) == (3, 4, 4, 0)
    assert Rr.f14_asked == (1, 3)  # the question on F2 (F5 ask is not F1-F4)
    assert Rr.f14_marked == (1, 1)  # and it ends in "?" (D25's column)
    assert L.f14_marked == (0, 0)
    assert Rr.after_question == (2, 4)  # the F5 ask oracle and the F2 question first
    assert A.episodes == 7 and A.success == 6 and A.mixed == 1
    assert A.act_after == (L.act_after[0] + Rr.act_after[0], L.act_after[1] + Rr.act_after[1])
    assert A.after_question == (2, 6)
    assert A.f14_marked == (1, 1)
    # the step records add up by start
    recs = [{"by_start": [P.row_json(r) for r in P.start_rows(eps)]}] * 2
    tot = {r["start"]: r for r in P.sum_rows(recs)}
    assert tot[G.L]["episodes"] == 4 and tot[G.L]["act_after"] == [2, 4]
    assert tot[G.X]["act_after"] is None
    # and the rows survive a JSON round trip (steps.jsonl)
    back = json.loads(json.dumps(recs[0]))
    assert P.sum_rows([back]) == P.sum_rows([recs[0]])


def test_step_table_fits():
    from tinytools.report import Report

    rows = [{"start": s, "groups": 16, "episodes": 128, "success": 47, "mixed": 12,
             "act_after": None if s == G.X else [123, 128], "lookup_after_reply": [12, 40],
             "f14_asked": [100, 102], "after_question": [40, 47], "retried": [3, 30]}
            for s in (*G.STARTS, "all")]
    rep = Report("t")
    rep.table(P.STEP_HEAD, P.step_table_rows(999, rows))  # strict width in tests


# -- the update on a tiny model -------------------------------------------------------------


@pytest.fixture()
def tiny(tok):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, eos_token_id=[151645, 151643])
    return Qwen2ForCausalLM(cfg).float().eval()


def episodes_from(tok, items, n=4):
    """``n`` scripted episodes of one X-eligible task: two from L, two from X (their
    prefills differ), the oracle's continuation each time."""
    t = next(x for x in items if G.x_eligible(x))
    out = []
    for start in (G.L, G.X):
        smp = IT.scripted_sampler(tok, {t["id"]: t["oracle"]})
        out += R.rollout(tok, smp, smp.stop, [t], samples=n // 2, seed=0, batch_size=2,
                         prefill=P.prefill_for({t["id"]: start})).runs
    return out


def lora(tiny, seed=1):
    from tinytools.lora import ATTENTION_MLP, inject_lora, trainable_parameters

    wrapped = inject_lora(tiny, ATTENTION_MLP, rank=2, alpha=4.0,
                          generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():  # a nonzero B, so the adapter is not the reference
        for w in wrapped.values():
            w.B.normal_(0, 0.01, generator=torch.Generator().manual_seed(seed + 1))
    return wrapped, torch.optim.AdamW(trainable_parameters(tiny), lr=1e-2, weight_decay=0.0)


def params(wrapped):
    return torch.cat([torch.cat([w.A.flatten(), w.B.flatten()]) for w in wrapped.values()])


def test_update_ratio_is_one_and_moves_the_adapter(tok, items, tiny):
    runs = episodes_from(tok, items)
    enc = T2.encode_runs(runs)
    wrapped, opt = lora(tiny)
    before = params(wrapped).clone()
    s = P.Settings(token_budget=4096, inner_steps=1)
    hist = P.episode_update(tiny, wrapped, opt, enc, [1.0, -1.0, 0.5, -0.5], s,
                            tok.pad_token_id, "cpu")
    assert len(hist) == 1
    assert hist[0].ratio_min == pytest.approx(1.0) and hist[0].ratio_max == pytest.approx(1.0)
    assert hist[0].tokens == sum(enc.scored)  # assistant tokens only, prefill not among them
    assert hist[0].kl > 0  # the new adapter's B is nonzero: away from the reference
    assert not torch.equal(params(wrapped), before)


def test_no_signal_and_no_kl_leaves_the_adapter(tok, items, tiny):
    """An all-equal group gets advantage 0; with beta 0 nothing pushes the adapter."""
    runs = episodes_from(tok, items)
    enc = T2.encode_runs(runs)
    wrapped, opt = lora(tiny)
    before = params(wrapped).clone()
    adv = GR.group_advantages(torch.tensor([[1.0, 1.0, 1.0, 1.0]])).flatten().tolist()
    assert adv == [0.0] * 4
    P.episode_update(tiny, wrapped, opt, enc, adv, P.Settings(beta=0.0, token_budget=4096),
                     tok.pad_token_id, "cpu")
    assert torch.equal(params(wrapped), before)


def test_update_equals_the_tensor_objective(tok, items, tiny):
    """The update's loss is eptrain's GRPO terms on full-logit log-probs (episode by
    episode), so the model path adds nothing the tensor tests didn't check."""
    runs = episodes_from(tok, items)
    enc = T2.encode_runs(runs)
    wrapped, opt = lora(tiny)
    adv = [1.0, -1.0, 0.5, -0.5]
    from tinytools.rlrun import adapters_off

    flats, refs = [], []
    with torch.no_grad():
        for i in range(len(runs)):
            x = torch.tensor([enc.ids[i]])
            m = torch.tensor([enc.masks[i]])
            flats.append(T2.masked_logprobs(tiny(input_ids=x).logits, x, m))
            with adapters_off(wrapped):
                refs.append(T2.masked_logprobs(tiny(input_ids=x).logits, x, m))
    flat = torch.cat(flats)
    want = T2.grpo_terms(flat, flat, torch.cat(refs), enc.scored, torch.tensor(adv), 0.2,
                         0.04)
    hist = P.episode_update(tiny, wrapped, opt, enc, adv, P.Settings(token_budget=4096),
                            tok.pad_token_id, "cpu")
    assert float(hist[0].loss) == pytest.approx(float(want.loss), abs=1e-5)
    assert hist[0].kl == pytest.approx(want.kl, abs=1e-6)


def test_shuffle_keeps_each_group():
    rewards = [[1, 0, 0, 1, 0, 0, 0, 1], [0] * 8, [1] * 8]
    used = GR.shuffle_within_groups(rewards, 1, 1)
    same, moved, n = GR.shuffle_check(rewards, used)
    assert same and n == 24 and GR.mixed(used) == GR.mixed(rewards) == 1


# -- a step with no signal at step 1 (T2r finding 2) -------------------------------------------

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_zero_signal_fresh_adapter_with_kl_moves_nothing(tok, items, tiny, device):
    """Step 1: the new LoRA's B is 0, so policy = reference; every advantage 0 and beta
    > 0. The true gradient is 0, so AdamW (whose first step is ~lr·sign(g) for any
    |g| > eps) must move no element, and the KL must be exactly 0."""
    from tinytools.lora import ATTENTION_MLP, inject_lora, trainable_parameters

    runs = episodes_from(tok, items)
    enc = T2.encode_runs(runs)
    wrapped = inject_lora(tiny, ATTENTION_MLP, rank=2, alpha=4.0,
                          generator=torch.Generator().manual_seed(1))
    tiny.to(device)
    opt = torch.optim.AdamW(trainable_parameters(tiny), lr=1e-2, weight_decay=0.0)
    before = params(wrapped).detach().cpu().clone()
    hist = P.episode_update(tiny, wrapped, opt, enc, [0.0] * len(runs),
                            P.Settings(beta=0.1, token_budget=4096), tok.pad_token_id,
                            torch.device(device))
    assert hist[0].kl == 0.0
    assert torch.equal(params(wrapped).detach().cpu(), before)


def test_reference_pass_runs_as_the_policy_pass(tok, items, tiny, monkeypatch):
    """The cause on MPS was grad mode (no_grad takes another attention kernel; train/eval
    and the adapters' scaling made no difference): the reference pass must run with grad
    enabled and in the policy pass's mode, its log-probs detached."""
    from tinytools import eptrain

    runs = episodes_from(tok, items)
    enc = T2.encode_runs(runs)
    wrapped, opt = lora(tiny)
    seen = []
    real = eptrain.episode_logprobs

    def spy(model, ids, attn, keep):
        seen.append((torch.is_grad_enabled(), model.training,
                     next(iter(wrapped.values())).scaling))
        return real(model, ids, attn, keep)

    monkeypatch.setattr(eptrain, "episode_logprobs", spy)
    P.episode_update(tiny, wrapped, opt, enc, [1.0, -1.0, 0.5, -0.5],
                     P.Settings(token_budget=4096), tok.pad_token_id, "cpu")
    ref, pol = seen[0], seen[-1]
    assert ref == (True, True, 0.0)  # grad on, train mode, the new adapters off
    assert pol == (True, True, 2.0)
    assert not tiny.training  # left in eval


# -- the control arm end to end (T2r finding 7) ---------------------------------------------------


def half_oracle_sampler(tok, by_id):
    """Even samples play the task's oracle (turn by turn index), odd ones say "Done." at
    once (no call: a failure), so every group is mixed."""
    end = tok.convert_tokens_to_ids(R.IM_END)

    def sample(rows, seeds):
        out = []
        for s in seeds:
            _, task, j, k = s.split(":")
            turns = by_id[task]
            text = (IT.turn_text(turns[int(k)]) if int(j) % 2 == 0 and int(k) < len(turns)
                    else "Done.")
            out.append(R.encode(tok, text) + [end])
        return out
    sample.stop = {end}
    return sample


def test_control_arm_trains_on_moved_rewards(tok, monkeypatch):
    """One step of each arm, the same episodes (half the samples succeed): the control's
    shuffle moves successes, so the rewards it trains on differ from the real ones, and
    its adapter differs from the rl arm's; the rl arm trains on the real rewards."""
    from tinytools import curriculum as C
    from tinytools.lora import ATTENTION_MLP, inject_lora, trainable_parameters

    pool, _ = C.pool_and_gate()
    seed = 1
    pairs = tuple(p for p in C.build(pool, seed, 1).steps[0] if p.start != G.X)[:2]
    by_pool = {t["id"]: t for t in pool}
    items = {p.task_id: IT.convert(by_pool[p.task_id], wf.DEFAULT_SEED) for p in pairs}
    oracle = {i: t["oracle"] for i, t in items.items()}
    monkeypatch.setattr(R, "engine_sampler", lambda *a, **k: half_oracle_sampler(tok, oracle))
    s = P.Settings(group=4, tasks=len(pairs), token_budget=8192, lr=1e-2)
    out = {}
    for arm in P.ARMS:
        torch.manual_seed(0)
        from transformers import Qwen2Config, Qwen2ForCausalLM

        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                          num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                          max_position_embeddings=4096, eos_token_id=[151645, 151643])
        lm = Qwen2ForCausalLM(cfg).float().eval()
        wrapped = inject_lora(lm, ATTENTION_MLP, rank=2, alpha=4.0,
                              generator=torch.Generator().manual_seed(seed))
        opt = torch.optim.AdamW(trainable_parameters(lm), lr=s.lr, weight_decay=0.0)
        rec, rows, _ = P.run_step(0, pairs, items, tok, lm, wrapped, opt, s, seed, arm, 8,
                                  tok.pad_token_id, torch.device("cpu"), {})
        out[arm] = (rec, rows, params(wrapped).detach().clone())
    (rec_rl, rows_rl, a_rl), (rec_c, rows_c, a_c) = out["rl"], out["control"]
    real = [r["reward"] for r in rows_rl]
    assert real == [r["reward"] for r in rows_c]  # the same episodes in both arms
    assert 0 < sum(real) < len(real) and rec_rl["mixed"] == len(pairs)
    assert [r["reward_used"] for r in rows_rl] == real
    used = [r["reward_used"] for r in rows_c]
    assert used != real and rec_c["shuffle_moved"] > 0 and rec_c["shuffle_kept"]
    assert sorted(used) == sorted(real)
    assert not torch.equal(a_rl, a_c)


# -- T3: budget checkpoints, SFT->RL's half, labels, the SFT adapter check, sampler gap --


def test_budget_steps_and_default_save_at():
    assert P.budget_steps(20) == (5, 10)
    assert P.budget_steps(3) == (1,)
    assert P.budget_steps(1) == ()
    assert P.default_save_at("rl", 20) == (5, 10)
    assert P.default_save_at("control", 20) == P.default_save_at("sftrl", 20) == ()


def test_run_steps_sftrl_plays_the_second_half():
    from tinytools import curriculum as C

    pool, _ = C.pool_and_gate()
    sched = C.build(pool, 1, 6, 4)
    steps, first = P.run_steps(sched, P.SFTRL)
    assert steps == sched.half(2) and first == len(sched.half(1)) == 3
    assert P.run_steps(sched, "rl") == (sched.steps, 0)


def test_run_schedule_l_only_keeps_the_order():
    from tinytools import curriculum as C

    pool, _ = C.pool_and_gate()
    a = P.run_schedule(pool, 1, P.MAIN)
    b = P.run_schedule(pool, 1, P.MAIN, l_only=True)
    ids = [[p.task_id for p in st] for st in a.steps]
    assert ids == [[p.task_id for p in st] for st in b.steps]
    assert {p.start for st in b.steps for p in st} <= {G.L, G.X}


def test_label_tag():
    assert P.label_tag("", False) == "" and P.label_tag("m1", False) == "m1"
    assert P.label_tag("m1", True) == "lonly-m1" and P.label_tag("", True) == "lonly"
    assert P.label_tag("lonly-m1", True) == "lonly-m1"


def test_sft_adapter_problems():
    good = {"kind": "epsft", "arm": "success", "budget": "E/2", "seed": "2"}
    assert P.sft_adapter_problems(good, 2, False) == []
    assert len(P.sft_adapter_problems(good | {"arm": "oracle", "budget": "E"}, 3, False)) == 3
    assert P.sft_adapter_problems(good | {"arm": "oracle"}, 3, True) == []
    assert P.sft_adapter_problems({"kind": "warmup"}, 2, True)


def test_episode_gap_and_sampled_logprobs():
    run = R.EpisodeRun.__new__(R.EpisodeRun)
    object.__setattr__(run, "segments", [R.Segment(R.PROMPT, [1, 2]),
                                         R.Segment(R.ASSISTANT, [3, 4], [-0.5, -1.0])])
    assert P.sampled_logprobs(run) == [-0.5, -1.0]
    object.__setattr__(run, "segments", [R.Segment(R.ASSISTANT, [3, 4])])
    assert P.sampled_logprobs(run) is None
    hi, mean, n = P.episode_gap([[-0.5, -1.0], [-1.0], [-2.0]],
                                [[-0.6, -1.0], None, [-2.0, -1.0]])
    assert n == 1 and hi == pytest.approx(0.1) and mean == pytest.approx(0.05)
    assert P.episode_gap([[-1.0]], [None]) == (0.0, 0.0, 0)


def test_shape_rows_counts_generated_turns_only():
    def read(start, turns, calls):
        v = type("V", (), {"calls": calls})()
        return P.EpRead({"family": "F1"}, start, [None] * turns, v, 0)
    rows = P.shape_rows([read("L", 2, 1), read("L", 4, 3), read("R", 1, 1)],
                        [1.0, 2.0, 0.5])
    assert list(rows) == ["L", "R"]
    assert rows["L"] == {"episodes": 2, "gen_turns": 1 + 3, "calls": 4, "short": 1,
                         "gen_seconds": 3.0}
    assert rows["R"]["short"] == 1
