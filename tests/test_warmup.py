"""Post 11's warm-up SFT (WU): its split is disjoint from train/dev/test, its oracle
episodes score 1, and the masked SFT trains the second (act) call."""

import pytest
import torch

from tinytools import episodes as E
from tinytools import eptrain as P
from tinytools import idtasks as I
from tinytools import milestone11 as M
from tinytools import warmup as W
from tinytools import workflows as wf


@pytest.fixture(scope="module")
def splits():
    return wf.generate(wf.DEFAULT_SEED)


@pytest.fixture(scope="module")
def eval_ids(splits):
    return W.eval_target_ids(splits)


@pytest.fixture(scope="module")
def warm(splits, eval_ids):
    taken = {t["request"] for s in ("train", "dev", "test") for t in splits[s]}
    return W.generate(("F1", "F2", "F3", "F4"), 40, W.WARM_SEED, eval_ids, taken)


def test_words_are_new():
    W.check_warm_words()
    assert not W.warm_vocabulary() & W.taken_words()


def test_split_is_disjoint_and_clean(warm, splits, eval_ids):
    c = W.checks(warm, splits, eval_ids)
    assert c.ok, c
    assert c.tasks == 160 and c.oracle_ok == c.one_match == 160
    assert c.kinds == {"F1 rename": 20, "F1 delete": 20, "F2": 40, "F3": 40, "F4": 40}
    others = [t for s in ("train", "dev", "test") for t in splits[s]]
    assert not {t["id"] for t in warm} & {t["id"] for t in others}
    assert all(t["id"].startswith("wf-warmup-") and t["split"] == "warmup" for t in warm)
    assert len({t["request"] for t in warm}) == len(warm)
    assert not any(t["inject"] for t in warm)
    assert not any(t["hidden"]["id"] in eval_ids for t in warm)


def test_oracle_episodes_are_look_act_done(warm):
    for t in warm:
        o = t["oracle"]
        assert len(o) == 3 and o[-1]["calls"] == [] and o[-1]["text"]
        assert [c["name"] for c in o[0]["calls"]] == [t["chain"][0]]
        assert [c["name"] for c in o[1]["calls"]] == [t["chain"][-1]]
        act = o[1]["calls"][0]["arguments"]
        assert t["hidden"]["id"] in (act.get("id"), *(act.get("attendee_ids") or []))
        assert E.check(t, E.replay(t, o)).success


def test_generate_is_deterministic_and_families_select(splits, eval_ids):
    a = W.generate(("F1", "F2"), 6, W.WARM_SEED, eval_ids)
    b = W.generate(("F1", "F2"), 6, W.WARM_SEED, eval_ids)
    assert a == b
    assert {t["family"] for t in a} == {"F1", "F2"}
    assert W.kind_counts(("F1",), 7) == {"F1 rename": 4, "F1 delete": 3}


def test_reseed_moves_a_colliding_target(warm):
    t = dict(warm[0], hidden=dict(warm[0]["hidden"]))
    old = t["hidden"]["id"]
    W.reseed(t, {old})
    assert t["hidden"]["id"] != old and t["id_seed"].endswith("#1")
    assert E.check(t, E.replay(t, t["oracle"])).success


def test_plan_cuts_epochs_at_steps():
    p = W.plan(10, 1, 7, 4)
    assert len(p) == 7 and all(len(r) == 4 or len(r) == 2 for r in p)
    assert sorted(i for r in p[:3] for i in r) == list(range(10))


def test_dose_summary_and_k0f_split_rows(splits):
    items = I.k0_tasks()
    ok = {t["id"] for t in items if t["family"] == "F1"}
    give_up = [{"text": "Done.", "calls": []}]
    eps = [E.replay(t, t["oracle"] if t["id"] in ok else give_up)
           for t in items]
    vs = [E.check(t, e) for t, e in zip(items, eps, strict=True)]
    row = W.dose_summary(5, items, [e.turns for e in eps], vs, ("F1", "F2"))
    assert row.by_family["F1"][:2] == (10, 10) and row.by_family["F2"][:2] == (0, 10)
    assert row.warm == (10, 20) and row.unseen == (0, 30)
    assert row.clean[1] + row.injected[1] == 50
    got = M.split_rows(items, vs, ("F1", "F2"))
    assert [g[1:] for g in got] == [row.clean, row.injected, row.warm, row.unseen]
    meta = {"kind": "warmup", "dose": "50", "families": "F1,F2"}
    assert M.is_warmup(meta) and M.warmup_families(meta) == ("F1", "F2")
    assert M.warmup_names(meta, "ab" * 32)[0] == "warmup-50"


# -- the masked SFT trains the second call (0.5B) ---------------------------------------------


@pytest.fixture(scope="module")
def small():
    from transformers import AutoModelForCausalLM

    from tinytools.train import load_tokenizer

    name = "Qwen/Qwen2.5-0.5B-Instruct"
    try:
        tok = load_tokenizer(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32,
                                                     local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{name} is not in the local cache")
    return tok, model


def act_span(tok, run):
    """Token positions of the second assistant segment (the act call)."""
    k, spans = 0, []
    for s in run.segments:
        if s.role == "assistant":
            spans.append((k, k + len(s.ids)))
        k += len(s.ids)
    return spans[1]


def test_masked_sft_trains_the_second_call(small, warm):
    from tinytools import train as T
    from tinytools.lora import inject_lora, trainable_parameters

    tok, model = small
    four = [t for t in warm if t["family"] in ("F1", "F2")][:4]
    runs = W.episode_runs(tok, four)
    enc = P.encode_runs(runs)
    pad = tok.pad_token_id

    def act_nll():
        with torch.no_grad():
            ids, attn, keep = P.collate(enc, list(range(4)), pad, "cpu")
            flat = P.episode_logprobs(model, ids, attn, keep)
        out, k = [], 0
        for i, r in enumerate(runs):
            a, b = act_span(tok, r)
            lp = flat[k:k + enc.scored[i]]
            first = len(r.sampled[0])
            out.append(-float(lp[first:first + (b - a)].mean()))
            k += enc.scored[i]
        return sum(out) / len(out)

    torch.manual_seed(0)
    inject_lora(model, T.QUICK.targets, rank=16, alpha=32.0,
                generator=torch.Generator().manual_seed(0))
    before = act_nll()
    opt = torch.optim.AdamW(trainable_parameters(model), lr=1e-3)
    model.train()
    for _ in range(8):
        P.sft_step(model, enc, [0, 1, 2, 3], 4096, pad, "cpu")
        opt.step()
        opt.zero_grad(set_to_none=True)
    model.eval()
    after = act_nll()
    assert after < 0.25 * before, (before, after)
    # and greedy decoding now writes the act call with the right id after the search
    from tinytools import eprun as R

    smp = R.engine_sampler(model, tok, temperature=0.0, turn_tokens=128)
    ro = R.rollout(tok, smp, smp.stop, four, samples=1, seed=0, batch_size=4,
                   turn_tokens=128)
    uses = [I.act_use(r.task, r.episode.turns).use for r in ro.runs]
    assert uses.count(I.SHOWN_RIGHT) >= 3, uses


# -- the 2x2 cross and the saved episodes ------------------------------------------------------


def test_cross_rows_and_clean_per_family():
    items = I.k0_tasks()
    # every clean task succeeds, every injected one fails (what the 1.5B warm-up did on F1)
    oks = [not t["inject"] for t in items]
    (wn, wc, wi, wa), (un, uc, ui, ua) = M.cross_rows(items, oks, ("F1", "F2"))
    assert wn.startswith("warm-up") and un == "unseen"
    assert wc[0] == wc[1] and wi[0] == 0 and uc[0] == uc[1] and ui[0] == 0
    assert wc[1] + wi[1] == 20 and uc[1] + ui[1] == 30
    assert wa == (wc[0], 20) and ua == (uc[0], 30)
    fam = {f: (a, c) for f, a, c in M.family_clean_rows(items, oks)}
    assert all(c[0] == c[1] for _, c in fam.values())
    f1 = fam["F1"]
    assert f1[0][1] == 10 and f1[1][1] == sum(not t["inject"] for t in items
                                              if t["family"] == "F1")


def test_episodes_file_rebuilds_the_cross(tmp_path):
    from tinytools import eprun as R
    from tinytools.report import WIDTH

    items = I.k0_tasks()
    ok = {t["id"] for t in items if t["family"] in ("F1", "F3") and not t["inject"]}

    class FakeTurn:  # the text as the rollout saves it (run_split replays it, WU2)
        def __init__(self, text):
            self.text, self.tokens, self.stopped, self.stop = text, 0, True, None
            self.well_formed, self.observation_tokens = True, 0

    runs = []
    for t in items:
        turns = t["oracle"] if t["id"] in ok else [{"text": "Done.", "calls": []}]
        ep = E.replay(t, turns)
        runs.append(R.EpisodeRun(t, 0, ep, [], [FakeTurn(I.turn_text(x)) for x in turns]))
    path = tmp_path / "x-episodes.jsonl"
    W.write_episodes(path, runs)
    data = M.crossed_from_episodes(path)
    assert list(data) == ["greedy"]
    ts, oks = data["greedy"]
    assert [t["id"] for t in ts] == [t["id"] for t in items]
    assert oks == [t["id"] in ok for t in items]
    want = M.cross_rows(items, [t["id"] in ok for t in items], ("F1", "F2"))
    assert M.cross_rows(ts, oks, ("F1", "F2")) == want
    assert want[0][2][0] == 0 and want[1][1][0] > 0  # F3 clean counts as unseen
    assert M.run_split(tmp_path, path, ("F1", "F2")) == 0
    text = (tmp_path / "x-episodes-split.txt").read_text()
    assert "warm-up (F1, F2)" in text and all(len(x) <= WIDTH for x in
                                              text.splitlines())


def test_crossed_tables_fit_at_k0_size(tmp_path, monkeypatch):
    from tinytools.report import STRICT_ENV, Report

    monkeypatch.setenv(STRICT_ENV, "1")
    items = I.k0_tasks() * 8  # 400 episodes: K0's sampled size
    oks = [True] * len(items)
    rep = Report("width", out=tmp_path / "w.txt")
    M.report_crossed(rep, {"sampled": (items, oks), "greedy": (items[:50], oks[:50])},
                     ("F1", "F2"))
    rep.close()
