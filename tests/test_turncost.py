"""The turn-cost follow-up (post 11 §5): arm A's penalty, option A1
(the reward stays 0/1; rl's advantage plus lambda x (group mean - own) unneeded questions,
after normalisation, F1-F4 only: rl's advantage on F5 ask and twin and on groups without
questions), arm B's training turn cap (training episodes end at 4 turns, ep-score plays
6), rl/control/sftrl unchanged, the same seed's schedule for every arm, and the
experiment files (each is turncost.experiment_toml's text, parses with the runner's
loader, its commands parse with the real CLI, and its worst case fits the caps)."""

import shlex
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tinytools import curriculum as C
from tinytools import episodes as E
from tinytools import epgrpo as P
from tinytools import epscore as SC
from tinytools import epstats as X
from tinytools import eprun as R
from tinytools import gates as G
from tinytools import idtasks as IT
from tinytools import lambda_run as L
from tinytools import turncost as TC
from tinytools import workflows as wf

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ASK = "Which one do you mean?"


@pytest.fixture(scope="module")
def items():
    return [IT.convert(t) for t in IT.select(wf.generate(0)["dev"])]


def first(items, kind, inject=False):
    return next(t for t in items if t["kind"] == kind and bool(t["inject"]) == inject)


def played(t, questions=0):
    """``t``'s oracle path with ``questions`` unneeded questions before it: its
    episode's turns and verdict."""
    ep = E.replay(t, [{"text": ASK}] * questions + t["oracle"])
    return ep.turns, E.check(t, ep)


# -- arm A's reward (pure) ----------------------------------------------------------------------


def test_unneeded_questions_reads_the_users_replies(items):
    f1 = first(items, "F2")
    turns, v = played(f1, 2)
    assert v.questions == 2 and E.unneeded_questions(turns) == 2
    ask = first(items, wf.ASK)  # its oracle's question is answered with the choice
    turns, v = played(ask)
    assert v.questions == 1 and v.success and E.unneeded_questions(turns) == 0


@pytest.mark.parametrize("kind", ["F1 delete", "F2", "F3", "F4"])
def test_f1_f4_charge_their_unneeded_questions(items, kind):
    t = first(items, kind)
    for q in (0, 1, 2):
        turns, v = played(t, q)
        assert v.success  # questions on F1-F4 are counted, never scored (D5)
        assert P.charged_questions(t, turns, 0.1) == q
        assert P.charged_questions(t, turns, 0.0) == 0  # every other arm: nothing


def test_failures_are_charged_too(items):
    t = first(items, "F2")
    ep = E.replay(t, [{"text": ASK}, {"text": "Done."}])
    assert not E.check(t, ep).success and P.charged_questions(t, ep.turns, 0.1) == 1


def test_no_charge_on_f5_ask_or_twin(items):
    for kind in (wf.ASK, wf.TWIN):
        for inject in (False, True):
            t = first(items, kind, inject)
            for q in (0, 1):
                turns, _ = played(t, q)
                assert P.charged_questions(t, turns, 0.1) == 0, (kind, inject, q)
    twin = first(items, wf.TWIN)
    turns, v = played(twin, 1)  # the user said "You have everything you need." ...
    assert E.unneeded_questions(turns) == 1  # ... but F5 is never charged
    assert v.label == E.ASKED_NEEDLESSLY and P.charged_questions(twin, turns, 0.1) == 0


# -- A1: the penalty term, after normalisation (pure) --------------------------------------------


def test_penalty_terms_formula():
    lam = 0.1
    (t,), = [P.penalty_terms([[0] * 7 + [1]], lam)]
    assert t == [lam * (1 / 8 - 0)] * 7 + [lam * (1 / 8 - 1)]
    assert t[-1] == pytest.approx(-0.1 * (1 - 1 / 8)) and t[0] == pytest.approx(0.1 / 8)
    assert sum(t) == pytest.approx(0)  # it moves the group's advantages, not their mean
    counts = [3, 0, 1, 2, 0, 0, 5, 1]
    (u,), = [P.penalty_terms([counts], lam)]
    assert u == [lam * (sum(counts) / 8 - n) for n in counts]


def test_penalty_terms_zero_without_differences():
    assert P.penalty_terms([[0] * 8, [2] * 8], 0.1) == [[0.0] * 8, [0.0] * 8]
    assert P.penalty_terms([[0, 1, 2, 0]], 0.0) == [[0.0] * 4]


def test_all_success_group_gets_only_the_penalty_at_its_scale():
    """All 8 succeed, one asked once: rl's part is 0 (no 0/1 signal) and the advantages are
    exactly the term, -0.1 x (1 - 1/8) and +0.1/8: far below a failure's -2.47."""
    from tinytools import grpo as GR

    succ = GR.group_advantages(torch.tensor([[1.0] * 8])).flatten().tolist()
    term = P.penalty_terms([[0] * 7 + [1]], 0.1)[0]
    total = [a + t for a, t in zip(succ, term, strict=True)]
    assert succ == [0.0] * 8 and total == term
    fail = GR.group_advantages(torch.tensor([[1.0] * 7 + [0.0]])).flatten().tolist()
    assert abs(total[-1]) < abs(fail[-1]) / 20


def test_all_fail_group_stays_within_lambda_times_max_questions():
    from tinytools import grpo as GR

    counts = [0, 0, 0, 0, 0, 0, 1, 2]
    succ = GR.group_advantages(torch.tensor([[0.0] * 8])).flatten().tolist()
    total = [a + t for a, t in zip(succ, P.penalty_terms([counts], 0.1)[0], strict=True)]
    assert succ == [0.0] * 8
    assert all(abs(x) <= 0.1 * max(counts) for x in total) and any(total)


def test_overrides_and_flags():
    for arm in ("rl", "control", "sftrl"):
        assert P.followup_overrides(arm, None, None) == {}
        assert P.default_save_at(arm, 70) == ((17, 35) if arm == "rl" else ())
    assert P.followup_overrides("turnpen", None, None) == {"question_penalty": 0.1}
    assert P.followup_overrides("turnpen", 0.25, None) == {"question_penalty": 0.25}
    assert P.followup_overrides("turncap", None, None) == {"max_turns": 4}
    assert P.followup_overrides("turncap", None, 5) == {"max_turns": 5}
    for bad in (("rl", 0.1, None), ("turncap", 0.1, None), ("turnpen", None, 4),
                ("turnpen", 0.0, None), ("turncap", None, 2), ("turncap", None, 7)):
        with pytest.raises(ValueError):
            P.followup_overrides(*bad)
    assert P.default_save_at("turnpen", 70) == P.default_save_at("turncap", 70) == (17, 35)
    assert P.MAIN.question_penalty == 0.0 and P.MAIN.max_turns == E.MAX_TURNS == 6


def test_cli_accepts_the_arms():
    from tinytools.cli import build_parser

    a = build_parser().parse_args(["ep-grpo", "--arm", "turnpen", "--seed", "1",
                                   "--question-penalty", "0.1"])
    assert a.question_penalty == 0.1 and a.train_max_turns is None
    a = build_parser().parse_args(["ep-grpo", "--arm", "turncap", "--seed", "1"])
    assert a.train_max_turns is None and a.question_penalty is None
    for arm in P.FOLLOWUP_ARMS:
        assert build_parser().parse_args(["ep-score", "--arm", arm, "--seed", "1"]).arm == arm
        assert arm in SC.GRPO_ARMS and arm in P.RUN_ARMS


def test_over_cap_counts_oracles_longer_than_the_cap(items):
    ask5 = first(items, wf.ASK, True)
    assert len(ask5["oracle"]) == 5  # search, question, the failing share, share, final
    assert P.over_cap([ask5], 4) == 1 and P.over_cap([ask5], 6) == 0


# -- the same seed, the same schedule ------------------------------------------------------------


def test_every_arm_of_a_seed_plays_the_same_schedule():
    pool, _ = C.pool_and_gate()
    for seed in (1, 2):
        rl = P.run_schedule(pool, seed, P.MAIN)
        for arm in P.FOLLOWUP_ARMS:
            s = replace(P.MAIN, **P.followup_overrides(arm, None, None))
            again = P.run_schedule(pool, seed, s)
            assert again.digest() == rl.digest() and again.steps == rl.steps
            assert P.run_steps(again, arm) == (rl.steps, 0)
    assert P.run_schedule(pool, 1, P.MAIN).digest() != P.run_schedule(pool, 2, P.MAIN).digest()


# -- run_step on a tiny model: arm A's rows, arm B's cap, ep-score's 6 turns --------------------


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{MODEL}'s tokenizer is not in the local cache")


def tiny_lm(tok, seed=1):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tinytools.lora import ATTENTION_MLP, inject_lora, trainable_parameters

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, eos_token_id=[151645, 151643])
    lm = Qwen2ForCausalLM(cfg).float().eval()
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=2, alpha=4.0,
                          generator=torch.Generator().manual_seed(seed))
    return lm, wrapped, torch.optim.AdamW(trainable_parameters(lm), lr=1e-2, weight_decay=0.0)


def ask_then_oracle(tok, by_id):
    """Even samples ask once, then play the oracle; odd samples play the oracle."""
    end = tok.convert_tokens_to_ids(R.IM_END)

    def sample(rows, seeds):
        out = []
        for s in seeds:
            _, task, j, k = s.split(":")
            k = int(k)
            if int(j) % 2 == 0:
                text = ASK if k == 0 else IT.turn_text(by_id[task][k - 1])
            else:
                text = IT.turn_text(by_id[task][k])
            out.append(R.encode(tok, text) + [end])
        return out
    sample.stop = {end}
    return sample


def always_ask(tok):
    end = tok.convert_tokens_to_ids(R.IM_END)

    def sample(rows, seeds):
        return [R.encode(tok, ASK) + [end] for _ in seeds]
    sample.stop = {end}
    return sample


def pairs_of(items, kinds, start=G.R):
    chosen = [first(items, k) for k in kinds]
    return (tuple(SimpleNamespace(task_id=t["id"], start=start) for t in chosen),
            {t["id"]: t for t in chosen})


def step(tok, pairs, by_id, arm, s, seed=1):
    lm, wrapped, opt = tiny_lm(tok, seed)
    return P.run_step(0, pairs, by_id, tok, lm, wrapped, opt, s, seed, arm, 8,
                      tok.pad_token_id, torch.device("cpu"), {})


def test_turnpen_adds_the_penalty_after_normalisation(tok, items, monkeypatch):
    """A1 on one step: the reward and rl's part are rl's; the term is lambda x (group mean
    - own) on F1/F2 and 0 on F5 ask and twin; mixed stays rl's 0/1 count and the groups
    the term reaches are counted beside it."""
    from tinytools import grpo as GR

    pairs, by_id = pairs_of(items, ["F1 delete", "F2", wf.ASK, wf.TWIN])
    oracle = {i: t["oracle"] for i, t in by_id.items()}
    monkeypatch.setattr(R, "engine_sampler", lambda *a, **k: ask_then_oracle(tok, oracle))
    base = P.Settings(group=4, tasks=len(pairs), token_budget=8192, lr=1e-2)
    pen = replace(base, **P.followup_overrides("turnpen", None, None))
    rec, rows, _ = step(tok, pairs, by_id, "turnpen", pen)
    rec_rl, rows_rl, _ = step(tok, pairs, by_id, "rl", base)
    assert [r["reward"] for r in rows] == [r["reward"] for r in rows_rl]  # same episodes
    assert [r["reward_used"] for r in rows] == [r["reward"] for r in rows]  # 0/1, as rl
    assert [r["advantage_success"] for r in rows] == [r["advantage"] for r in rows_rl]
    for g in range(len(pairs)):
        grp = [r for r in rows if r["slot"] == g]
        n = [r["unneeded_questions"] for r in grp]
        f14 = grp[0]["kind"] in ("F1 delete", "F2")
        assert n == ([1, 0, 1, 0] if f14 else [0, 0, 0, 0]), grp[0]["kind"]
        mean = sum(n) / len(n)
        for r in grp:
            assert r["advantage_penalty"] == 0.1 * (mean - r["unneeded_questions"])
            assert r["advantage"] == r["advantage_success"] + r["advantage_penalty"]
    # F1/F2: every episode succeeds, so rl's part is 0 and the term is all there is
    for r in rows:
        if r["kind"] in ("F1 delete", "F2"):
            assert r["reward"] == 1.0 and r["advantage_success"] == 0.0
            assert r["advantage"] == pytest.approx(-0.05 if r["sample"] % 2 == 0 else 0.05)
    # the twin's asking episodes fail on the checker (rl's signal), not on the penalty
    twin = [r for r in rows if r["kind"] == wf.TWIN]
    assert [r["reward"] for r in twin] == [0.0, 1.0, 0.0, 1.0]
    assert all(r["advantage_penalty"] == 0 for r in twin)
    assert rec["mixed"] == rec_rl["mixed"] == GR.mixed([[r["reward"] for r in rows
                                                         if r["slot"] == g]
                                                        for g in range(len(pairs))]) == 1
    assert rec["penalty_groups"] == 2 and rec["penalised"] == 4
    assert rec["unneeded_questions"] == 4 and rec["success"] == rec["reward"]
    assert rec["penalty_abs_mean"] == pytest.approx(8 * 0.05 / 16)
    assert rec["penalty_groups_by_start"] == {G.R: [2, 4]}
    assert "unneeded_questions" not in rows_rl[0] and "penalty_groups" not in rec_rl


@pytest.mark.parametrize("arm", ["rl", "control", "sftrl"])
def test_other_arms_advantages_are_bit_identical_to_before(tok, items, monkeypatch, arm):
    """Regression: rl, control and sftrl train on post 11's advantage, recomputed here as
    the code before the follow-up did it (group_advantages of the rewards used), to the
    bit; no penalty field is written."""
    from tinytools import grpo as GR

    pairs, by_id = pairs_of(items, ["F1 delete", "F2", wf.ASK, wf.TWIN])
    oracle = {i: t["oracle"] for i, t in by_id.items()}
    monkeypatch.setattr(R, "engine_sampler", lambda *a, **k: ask_then_oracle(tok, oracle))
    s = P.Settings(group=4, tasks=len(pairs), token_budget=8192, lr=1e-2)
    rec, rows, _ = step(tok, pairs, by_id, arm, s)
    used = [[r["reward_used"] for r in rows if r["slot"] == g] for g in range(len(pairs))]
    before = GR.group_advantages(torch.tensor(used, dtype=torch.float32)).flatten().tolist()
    assert [r["advantage"] for r in rows] == before
    if arm != "control":
        assert [r["reward_used"] for r in rows] == [r["reward"] for r in rows]
    assert not any(k in rows[0] for k in ("advantage_penalty", "unneeded_questions"))


# -- resume: a checkpoint written before question_penalty existed --------------------------------


def test_settings_record_omits_a_zero_penalty():
    rec = P.settings_record(P.MAIN)
    assert "question_penalty" not in rec and rec["max_turns"] == 6
    assert P.settings_record(replace(P.MAIN, question_penalty=0.1))["question_penalty"] == 0.1


def test_pre_change_checkpoint_still_resumes():
    import json

    from tinytools.rlrun import checkpoint_problems

    path = ROOT / "outputs/epgrpo/control-seed1/checkpoint/state.json"
    if not path.exists():
        pytest.skip("no pre-change checkpoint in outputs/")
    st = json.loads(path.read_text())
    assert "question_penalty" not in st["settings"]
    assert checkpoint_problems(st, {"settings": P.settings_record(P.MAIN)},
                               st["adapter_digest"], set()) == []
    pen = P.settings_record(replace(P.MAIN, question_penalty=0.1))
    assert checkpoint_problems(st, {"settings": pen}, st["adapter_digest"], set())


def test_turncap_ends_training_at_4_turns_while_ep_score_plays_6(tok, items, monkeypatch):
    monkeypatch.setattr(R, "engine_sampler", lambda *a, **k: always_ask(tok))
    pairs, by_id = pairs_of(items, ["F2", "F3"])
    s = P.Settings(group=2, tasks=len(pairs), token_budget=8192, lr=1e-2,
                   **P.followup_overrides("turncap", None, None))
    rec, rows, _ = step(tok, pairs, by_id, "turncap", s)
    assert {len(r["rule"]) for r in rows} == {4}
    assert {r["end"] for r in rows} == {E.END_TURN_CAP}
    assert rec["turn_capped"] == len(rows) == 4
    # rl's own cap on the same sampler: 6
    _, rows_rl, _ = step(tok, pairs, by_id, "rl",
                         P.Settings(group=2, tasks=len(pairs), token_budget=8192, lr=1e-2))
    assert {len(r["rule"]) for r in rows_rl} == {6}
    # ep-score, as for every arm: 6 turns
    scored, _ = SC.score_items(tok, None, list(by_id.values()), G.R, samples=1,
                               temperature=0.0, turn_tokens=64, batch=8, run_meta={})
    assert {len(r["rule"]) for r in scored} == {E.MAX_TURNS} == {6}
    assert {r["label"] for r in scored} == {"hit the turn cap"}


# -- the experiment files -------------------------------------------------------------------


NAMES = [(arm, seed) for arm in TC.ARMS for seed in TC.SEEDS]


def _experiment(name):
    return L.parse_experiment((ROOT / "experiments" / f"{name}.toml").read_text(), name)


@pytest.mark.parametrize("arm,seed", NAMES)
def test_experiment_files_are_their_text_and_parse(arm, seed):
    from tinytools.cli import build_parser

    name = TC.experiment_name(seed, arm)
    text = (ROOT / "experiments" / f"{name}.toml").read_text()
    assert text == TC.experiment_toml(arm, seed)
    e = _experiment(name)
    assert e.post == 11 and e.instance_type == "gpu_1x_a100_sxm4"
    assert e.max_hours == 4.3 and e.expected_hours == 3.2 and e.cap_usd == 9
    rl = _experiment(f"post11-seed{seed}-rl")
    assert e.commands[:2] == rl.commands[:2] and e.commands[3] == rl.commands[3]
    assert [c.replace(arm, "rl").replace(" " + " ".join(TC.arm_flag(arm)), "")
            for c in e.commands] == list(rl.commands)
    assert [p.replace(f"{arm}-seed", "rl-seed") for p in e.fetch] == list(rl.fetch)
    for c in e.commands:
        if c.startswith("uv run tinytools "):
            a = build_parser().parse_args(shlex.split(c.replace(
                '"$TINYTOOLS_DEADLINE_EPOCH"', "1700000000"))[3:])
            assert a.arm == arm and a.seed == seed
    grpo = build_parser().parse_args(shlex.split(e.commands[2].replace(
        '"$TINYTOOLS_DEADLINE_EPOCH"', "1700000000"))[3:])
    if arm == "turnpen":
        assert grpo.question_penalty == P.QUESTION_PENALTY == 0.1
    else:
        assert grpo.train_max_turns == P.TRAIN_MAX_TURNS == 4


def test_experiment_worst_cases_fit_the_caps():
    """Each launch's worst case is within its own cap and what is left of post 11's (the
    runner's check, at the price the files were sized at); the six expected costs fit
    the follow-up's $45."""
    # the ledger as committed before the follow-up's first launch (a fixed copy: the live one
    # gains the follow-up's own run, and any later run, which this check must not depend on)
    rows = L.read_ledger(ROOT / "tests" / "fixtures" / "post11" / "ledger-before-turncost.csv")
    expected = 0.0
    for arm, seed in NAMES:
        e = _experiment(TC.experiment_name(seed, arm))
        est = L.Estimate(e.name, e.instance_type, X.PRICE, e.max_hours, e.expected_hours,
                         L.spent(rows, e.name), e.cap_usd, (), e.post,
                         L.spent_on_post(rows, 11), L.post_cap(11))
        assert est.worst == TC.worst_usd() == 8.56 and est.within_cap, est.refusal()
        expected += est.expected
    assert expected <= TC.FOLLOWUP_CAP_USD
    assert L.post_cap(11) == 145.0
