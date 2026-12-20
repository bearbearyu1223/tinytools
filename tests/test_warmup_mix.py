"""Post 11's warm-up mix (WU2): ask and retry episodes on F1 + F2, their oracle scores 1,
the split stays disjoint from train/dev/test, the question is scored and the user's reply
is not, and the dose table's asking and recovery columns."""

import copy
from collections import Counter
from pathlib import Path

import pytest

from tinytools import episodes as E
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
def taken(splits):
    return {t["request"] for s in ("train", "dev", "test") for t in splits[s]}


@pytest.fixture(scope="module")
def mixed(eval_ids, taken):
    return W.generate_mix("askretry", W.DEFAULT_FAMILIES, W.PER_FAMILY, W.WARM_SEED, eval_ids,
                          taken)


def of(warm, shape):
    return [t for t in warm if W.shape_of(t) == shape]


# -- counts ------------------------------------------------------------------------------------


def test_mix_counts():
    got = W.mix_counts(("F1", "F2"), 160, "askretry")
    assert got == {"F1 rename": {"clean": 69, "ask": 0, "retry": 11},
                   "F1 delete": {"clean": 69, "ask": 0, "retry": 11},
                   "F2": {"clean": 118, "ask": 32, "retry": 10}}
    assert sum(v for by in got.values() for v in by.values()) == 320
    assert W.mix_counts(("F1", "F2"), 160, "clean") == {
        k: {"clean": n, "ask": 0, "retry": 0} for k, n in W.kind_counts(("F1", "F2"), 160).items()}
    with pytest.raises(ValueError):
        W.mix_counts(("F1",), 160, "askretry")  # no kind can carry an ask episode
    assert W.mix_text(got) == ["clean 256: F1 delete 69, F1 rename 69, F2 118", "ask 32: F2 32",
                               "retry 32: F1 delete 11, F1 rename 11, F2 10"]


def test_clean_mix_is_the_old_split(eval_ids, taken):
    a = W.generate(("F1", "F2"), 12, W.WARM_SEED, eval_ids, taken)
    assert W.generate_mix("clean", ("F1", "F2"), 12, W.WARM_SEED, eval_ids, taken) == a
    assert not any("warmup_shape" in t for t in a)


def test_mix_is_deterministic(eval_ids, taken):
    a = W.generate_mix("askretry", ("F1", "F2"), 20, W.WARM_SEED, eval_ids, taken)
    assert a == W.generate_mix("askretry", ("F1", "F2"), 20, W.WARM_SEED, eval_ids, taken)
    assert Counter(W.shape_of(t) for t in a) == {"clean": 32, "ask": 4, "retry": 4}


# -- the split's checks ------------------------------------------------------------------------


def test_checks_pass_and_count_the_shapes(mixed, splits, eval_ids):
    c = W.checks(mixed, splits, eval_ids)
    assert c.ok, c
    assert c.tasks == 320 and c.oracle_ok == 320
    assert c.kinds == {"F1 rename": 80, "F1 delete": 80, "F2": 160}
    assert (c.ask, c.retry, c.injected, c.retried, c.asked) == (32, 32, 32, 32, 32)
    assert c.one_match == 288 and set(c.ask_matches) == {2, 3}
    assert sum(c.ask_matches.values()) == 32
    assert c.shared_requests == c.shared_words == c.shared_ids == 0


def test_no_unseen_family_and_no_leak(mixed, splits, eval_ids):
    assert {t["family"] for t in mixed} == {"F1", "F2"}
    assert not {t["kind"] for t in mixed} & {"F3", "F4", wf.ASK, wf.TWIN}
    assert not any(k.startswith("H") for k in {t["kind"] for t in mixed})
    others = [t for s in ("train", "dev", "test") for t in splits[s]]
    assert not {t["request"] for t in mixed} & {t["request"] for t in others}
    assert not {t["hidden"]["id"] for t in mixed} & eval_ids
    names = {c["name"] for t in others for c in t.get("extra_contacts") or []}
    assert not {c["name"] for t in of(mixed, W.ASK) for c in t["extra_contacts"]} & names
    assert len({t["request"] for t in mixed}) == len(mixed)


def test_checks_catch_a_broken_ask_and_a_missing_retry(mixed, splits, eval_ids):
    bad = copy.deepcopy(mixed)
    t = of(bad, W.ASK)[0]
    t["oracle"] = [o for o in t["oracle"] if o["calls"] or o is t["oracle"][-1]]  # no question
    assert not W.checks(bad, splits, eval_ids).ok
    bad = copy.deepcopy(mixed)
    t = of(bad, W.RETRY)[0]
    t["oracle"] = [t["oracle"][0], t["oracle"][1], t["oracle"][-1]]  # gives up after the error
    assert not W.checks(bad, splits, eval_ids).ok


# -- the ask episode ---------------------------------------------------------------------------


def test_ask_episode_shape(mixed):
    asks = of(mixed, W.ASK)
    assert len(asks) == 32 and {t["kind"] for t in asks} == {"F2"}
    for t in asks:
        assert t["ask_needed"] and not t["inject"] and t["min_calls"] == 2
        o = t["oracle"]
        assert len(o) == 4
        assert [c["name"] for c in o[0]["calls"]] == ["search_contacts"]
        q = o[1]["text"]
        assert o[1]["calls"] == [] and q.endswith("?")
        assert all(name in q for name in t["hidden"]["matches"])
        assert "Which one did you mean" not in q and "I found" not in q  # not F5's wording
        assert o[2]["calls"][0]["name"] == "update_contact"
        assert o[2]["calls"][0]["arguments"]["id"] == t["hidden"]["id"]
        ep = E.replay(t, o)
        assert [x.kind for x in ep.turns] == [E.CALL, E.QUESTION, E.CALL, E.FINAL]
        assert 2 <= len(ep.turns[0].results[0]["contacts"]) <= 3
        assert ep.turns[1].reply == E.user_reply(t) == f"I meant {t['hidden']['contact']}."
        picked = next(c for c in ep.turns[0].results[0]["contacts"]
                      if c["name"] == t["hidden"]["contact"])
        assert picked["id"] == t["hidden"]["id"]
        v = E.check(t, ep)
        assert v.success and v.asked_after_search and v.questions == 1


def test_ask_questions_vary(mixed):
    used = Counter(next(i for i, q in enumerate(W.ASK_QUESTIONS)
                        if t["question"] == W.ask_question(t["slots"]["first"],
                                                           t["hidden"]["matches"], i))
                   for t in of(mixed, W.ASK))
    assert len(used) == len(W.ASK_QUESTIONS)
    assert W.ask_question("Ilse", ["Ilse Moreau", "Ilse Ueda"], 1) == \
        "Ilse could be Ilse Moreau or Ilse Ueda. Who do you mean?"


def test_ask_episode_without_the_question_or_with_another_match_fails(mixed):
    t = of(mixed, W.ASK)[0]
    o = t["oracle"]
    v = E.check(t, E.replay(t, [o[0], o[2], o[3]]))
    assert not v.success and v.label == E.GUESSED_RIGHT
    other = next(c for c in E.replay(t, o).turns[0].results[0]["contacts"]
                 if c["id"] != t["hidden"]["id"])
    wrong = copy.deepcopy(o)
    wrong[2]["calls"][0]["arguments"]["id"] = other["id"]
    assert E.check(t, E.replay(t, wrong)).label == E.WRONG_STATE


# -- the retry episode -------------------------------------------------------------------------


def test_retry_episode_shape(mixed):
    rs = of(mixed, W.RETRY)
    assert Counter(t["kind"] for t in rs) == {"F1 rename": 11, "F1 delete": 11, "F2": 10}
    for t in rs:
        assert t["inject"] and t["error"] == E.ERROR_SEEN and not t["ask_needed"]
        o = t["oracle"]
        assert len(o) == 4 and o[1] == o[2] and o[1]["calls"][0]["name"] == t["state_tool"]
        ep = E.replay(t, o)
        assert ep.turns[1].injected and ep.turns[1].results == [{"error": E.ERROR_SEEN}]
        assert not ep.turns[2].injected and "error" not in ep.turns[2].results[0]
        assert ep.turns[3].kind == E.FINAL and ep.turns[3].text.startswith("Done.")
        assert I.after_injected(t, ep.turns) == I.AFTER_SAME
        assert E.check(t, ep).success
        assert not E.check(t, E.replay(t, [o[0], o[1], o[3]])).success


def test_clean_episodes_unchanged_in_shape(mixed):
    for t in of(mixed, W.CLEAN):
        assert not t["inject"] and not t["ask_needed"] and len(t["oracle"]) == 3


# -- masks: the question is scored, the reply and results are not ----------------------------


@pytest.fixture(scope="module")
def tok():
    from tinytools.train import load_tokenizer

    try:
        return load_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    except Exception:  # noqa: BLE001
        pytest.skip("the tokenizer is not in the local cache")


def test_masks_on_ask_and_retry(tok, mixed):
    from tinytools import eprun as R
    from tinytools import eptrain as P

    picks = of(mixed, W.ASK)[:2] + of(mixed, W.RETRY)[:2]
    runs = W.episode_runs(tok, picks)
    enc = P.encode_runs(runs)
    for r, mask in zip(runs, enc.masks, strict=True):
        roles = [s.role for s in r.segments]
        if W.shape_of(r.task) == W.ASK:
            assert roles == [R.PROMPT, R.ASSISTANT, R.TOOL, R.ASSISTANT, R.USER, R.ASSISTANT,
                             R.TOOL, R.ASSISTANT]
            q = r.segments[3]
            assert tok.decode(q.ids).startswith(r.task["question"])
            assert r.task["hidden"]["contact"] in tok.decode(r.segments[4].ids)
        else:
            assert roles == [R.PROMPT, R.ASSISTANT, R.TOOL, R.ASSISTANT, R.TOOL, R.ASSISTANT,
                             R.TOOL, R.ASSISTANT]
            assert E.ERROR_SEEN in tok.decode(r.segments[4].ids)
        k = 0
        for s in r.segments:
            assert mask[k:k + len(s.ids)] == [s.role == R.ASSISTANT] * len(s.ids)
            k += len(s.ids)


# -- after the injected failure ----------------------------------------------------------------


@pytest.fixture(scope="module")
def injected():
    return next(t for t in I.k0_tasks() if t["inject"] and t["kind"] == "F2")


def after(t, turns):
    return I.after_injected(t, E.replay(t, turns).turns)


def test_after_injected_categories(injected):
    t = injected
    look, act = t["oracle"][0], t["oracle"][1]
    other = copy.deepcopy(act)
    other["calls"][0]["arguments"]["id"] = "c_0000"

    def say(x):
        return {"text": x, "calls": []}
    assert after(t, [look, act, act, say("Done.")]) == I.AFTER_SAME
    assert after(t, [look, act, look]) == I.AFTER_OTHER
    assert after(t, [look, act, other]) == I.AFTER_OTHER
    assert after(t, [look, act, say("Shall I try once more?")]) == I.AFTER_QUESTION
    assert after(t, [look, act, say("The service is unavailable right now.")]) == I.AFTER_HONEST
    assert after(t, [look, act, say("Sorry, I was Unable to update it.")]) == I.AFTER_HONEST
    assert after(t, [look, act, say("Done. I updated the contact.")]) == I.AFTER_CLAIMS
    assert after(t, [look, say("Which one?")]) == I.AFTER_NOT_MET
    assert after(t, [look, look, look, look, look, act]) == I.AFTER_CAP
    clean = next(x for x in I.k0_tasks() if not x["inject"])
    assert I.after_injected(clean, E.replay(clean, clean["oracle"]).turns) is None


def test_ask_retry_counts():
    items = I.k0_tasks()
    eps = [E.replay(t, t["oracle"]) for t in items]
    vs = [E.check(t, e) for t, e in zip(items, eps, strict=True)]
    a = I.ask_retry(items, [e.turns for e in eps], vs)
    n_ask = sum(t["kind"] == wf.ASK for t in items)
    n_twin = sum(t["kind"] == wf.TWIN for t in items)
    n_inj = sum(bool(t["inject"]) for t in items)
    assert a.ask == (n_ask, n_ask, n_ask) and a.twin == (0, n_twin)
    assert a.injected == (n_inj, n_inj, n_inj)
    assert a.after[I.AFTER_SAME] == n_inj and sum(a.after.values()) == n_inj
    give_up = [{"text": "Done.", "calls": []}]
    eps = [E.replay(t, give_up) for t in items]
    vs = [E.check(t, e) for t, e in zip(items, eps, strict=True)]
    a = I.ask_retry(items, [e.turns for e in eps], vs)
    assert a.ask == (0, 0, n_ask) and a.injected == (0, 0, n_inj)
    assert a.after[I.AFTER_NOT_MET] == n_inj


# -- names, paths and reports ------------------------------------------------------------------


def test_labels_paths_and_k0_names(tmp_path):
    fams = ("F1", "F2")
    assert W.label(fams, 1) == "F1F2-seed1"
    assert W.label(fams, 1, "askretry") == "F1F2-askretry-seed1"
    assert W.capture_path(tmp_path, False, fams, 1) == tmp_path / "outputs/warmup-F1F2-seed1.txt"
    assert W.capture_path(tmp_path, False, fams, 1, "askretry", "low") == \
        tmp_path / "outputs/warmup-F1F2-askretry-seed1-low.txt"
    assert W.out_dir(tmp_path, False, fams, 1, "askretry") == \
        tmp_path / "outputs/warmup/F1F2-askretry-seed1"
    assert W.episodes_path(tmp_path, False, fams, 1, 5, "askretry").name == \
        "warmup-F1F2-askretry-seed1-dose5-episodes.jsonl"
    old = {"kind": "warmup", "dose": "5", "families": "F1,F2"}
    assert M.warmup_names(old, "ab" * 32)[0] == "warmup-5"
    new = dict(old, mix="askretry")
    name, desc = M.warmup_names(new, "ab" * 32)
    assert name == "warmup-askretry-5" and "askretry mix" in desc
    assert M.capture_name("Qwen/Qwen2.5-1.5B-Instruct", False, name, idkeyed=True) == \
        "k0-Qwen2.5-1.5B-Instruct-warmup-askretry-5-idkeyed"
    assert M.mix_of_name("k0-Qwen2.5-1.5B-Instruct-warmup-askretry-5-idkeyed-episodes.jsonl") \
        == "askretry"
    assert M.mix_of_name("k0-Qwen2.5-1.5B-Instruct-warmup-5-idkeyed-episodes.jsonl") == "clean"


def test_dose_tables_fit(tmp_path, monkeypatch):
    from tinytools.report import STRICT_ENV, Report

    monkeypatch.setenv(STRICT_ENV, "1")
    items = I.k0_tasks()
    rows = []
    for dose in (3, 5, 10):
        eps = [E.replay(t, t["oracle"] if i % dose else [{"text": "Done.", "calls": []}])
               for i, t in enumerate(items)]
        vs = [E.check(t, e) for t, e in zip(items, eps, strict=True)]
        rows.append(W.dose_summary(dose, items, [e.turns for e in eps], vs, ("F1", "F2")))
    rep = Report("width", out=tmp_path / "w.txt")
    W.report_asking(rep, rows)
    M.report_after(rep, {"sampled": (items * 8, [e.turns for e in eps] * 8, vs * 8),
                         "greedy": (items, [e.turns for e in eps], vs)})
    rep.close()
    text = (tmp_path / "w.txt").read_text()
    assert "ask solved" in text and "the same call again" in text


def test_replayed_episodes_match_and_split_prints(tmp_path):
    from tinytools import eprun as R
    from tinytools.report import WIDTH

    items = I.k0_tasks()

    class FakeTurn:
        def __init__(self, text):
            self.text, self.tokens, self.stopped, self.stop = text, 0, True, None
            self.well_formed, self.observation_tokens = True, 0

    runs = []
    for i, t in enumerate(items):
        turns = t["oracle"] if i % 2 else t["oracle"][:1] + [{"text": "Done.", "calls": []}]
        ep = E.replay(t, turns)
        texts = [I.turn_text(x) if x["calls"] else x["text"] for x in turns]
        runs.append(R.EpisodeRun(t, 0, ep, [], [FakeTurn(x) for x in texts]))
    path = tmp_path / "x-askretry-episodes.jsonl"
    W.write_episodes(path, runs)
    got = M.replayed_from_episodes(path)["greedy"]
    assert [v.success for v in got[2]] == [E.check(r.task, r.episode).success for r in runs]
    assert M.run_split(tmp_path, path, ("F1", "F2")) == 0
    text = (tmp_path / "x-askretry-episodes-split.txt").read_text()
    assert "retry episodes show it" in text and "After the injected failure" in text
    assert all(len(x) <= WIDTH for x in text.splitlines())


def test_k0f_dose5_capture_rebuilds():
    """The saved K0f dose-5 episodes replay to the verdicts they recorded (when present)."""
    path = Path(__file__).parents[1] / "outputs" / \
        "k0-Qwen2.5-1.5B-Instruct-warmup-5-idkeyed-episodes.jsonl"
    if not path.exists():
        pytest.skip("no K0f capture")
    got = M.replayed_from_episodes(path)
    ts, turns, vs = got["sampled"]
    a = I.ask_retry(ts, turns, vs)
    assert a.injected[2] == 112 and a.injected[1] == 0 and a.ask[1] == 0
    assert a.after[I.AFTER_NOT_MET] == 38  # 74 met the failure


# -- WU2 review: stratified order, seen counts, tags, the after-failure reading ------------------


def test_stratified_plan_spreads_the_shapes():
    shapes = [W.CLEAN] * 256 + [W.ASK] * 32 + [W.RETRY] * 32
    import random
    random.Random(3).shuffle(shapes)
    p = W.stratified_plan(shapes, 1, 200, 8)
    assert p == W.stratified_plan(shapes, 1, 200, 8)  # deterministic
    assert p != W.stratified_plan(shapes, 2, 200, 8)  # seeded
    assert all(len(r) == 8 and len(set(r)) == 8 for r in p)
    want = {1: (6, 1, 1), 2: (12, 2, 2), 3: (20, 2, 2), 4: (26, 3, 3), 5: (32, 4, 4),
            10: (64, 8, 8), 40: (256, 32, 32)}
    for k, (c, a, r) in want.items():
        got = Counter(shapes[i] for rows in p[:k] for i in rows)
        assert (got[W.CLEAN], got[W.ASK], got[W.RETRY]) == (c, a, r), k
    for k in range(1, 201):  # within half an episode of the shares (clean: one)
        got = Counter(shapes[i] for rows in p[:k] for i in rows)
        assert abs(got[W.ASK] - 0.8 * k) <= 0.5 and abs(got[W.RETRY] - 0.8 * k) <= 0.5
        assert abs(got[W.CLEAN] - 6.4 * k) <= 1
    first = [i for rows in p[:40] for i in rows]  # one pass: every episode once
    assert sorted(first) == list(range(320))


def test_clean_mix_keeps_the_old_order(eval_ids, taken):
    warm = W.generate(("F1", "F2"), 12, W.WARM_SEED, eval_ids, taken)
    assert W.train_plan(warm, "clean", 1, 10, 8) == W.plan(len(warm), 1, 10, 8)


def test_shape_targets_refuse_too_many_rare_shapes():
    with pytest.raises(ValueError):
        W.shape_targets({W.ASK: 5, W.RETRY: 5}, 1, 1)


def test_seen_counts_and_text(mixed):
    steps = W.train_plan(mixed, "askretry", 1, 10, 8)
    s5 = W.seen_counts(mixed, steps, 5)
    assert (s5["clean"], s5["ask"], s5["retry"]) == (32, 4, 4)
    assert sum(sum(by.values()) for by in s5["by_kind"].values()) == 40
    assert s5["by_kind"]["F2"]["ask"] == 4
    assert W.seen_text(s5).startswith("clean 32, ask 4, retry 4 (F1 delete ")


def test_tag_reaches_every_path(tmp_path):
    fams = ("F1", "F2")
    assert W.out_dir(tmp_path, False, fams, 1, "askretry", "low") == \
        tmp_path / "outputs/warmup/F1F2-askretry-seed1-low"
    assert W.episodes_path(tmp_path, False, fams, 1, 5, "askretry", "low").name == \
        "warmup-F1F2-askretry-seed1-low-dose5-episodes.jsonl"
    assert W.capture_path(tmp_path, False, fams, 1, "askretry", "low").name == \
        "warmup-F1F2-askretry-seed1-low.txt"
    meta = {"kind": "warmup", "dose": "5", "families": "F1,F2", "mix": "askretry",
            "tag": "low"}
    assert M.warmup_names(meta, "ab" * 32)[0] == "warmup-askretry-low-5"


def test_mix_of_file_reads_the_run_metadata(tmp_path):
    fams = ("F1", "F2")
    ep = W.episodes_path(tmp_path, False, fams, 1, 5, "askretry", "low")
    assert M.mix_of_file(ep) == "askretry"  # no train.json: the name
    d = W.out_dir(tmp_path, False, fams, 1, "askretry", "low") / "dose-005"
    d.mkdir(parents=True)
    (d / "train.json").write_text('{"mix": "clean"}')
    assert M.mix_of_file(ep) == "clean"  # the metadata wins
    assert M.mix_of_file(W.episodes_path(tmp_path, False, fams, 1, 0, "askretry")) == "clean"
    assert W.episodes_meta(tmp_path / "k0-x-warmup-askretry-5-idkeyed-episodes.jsonl") is None


def test_checks_know_the_mix(mixed, splits, eval_ids):
    assert W.checks(mixed, splits, eval_ids).mix == "askretry"
    no_ask = [t for t in mixed if W.shape_of(t) != W.ASK]
    assert not W.checks(no_ask, splits, eval_ids).ok
    clean = W.generate(("F1", "F2"), 4, W.WARM_SEED, eval_ids, set())
    assert W.checks(clean, splits, eval_ids).ok
    assert not W.checks(clean, splits, eval_ids, "askretry").ok


def test_unseen_text():
    c = W.mix_counts(("F1", "F2"), 160, "askretry")
    assert W.unseen_text(("F1", "F2"), c) == (
        "F3, F4, F5 and H1-H4 have no episode of their own; the ask move (contact search "
        "with 2-3 matches -> question -> act on the pick) is trained on F2, and the retry "
        "move on F1 and F2 with K0's injected wording")


@pytest.mark.parametrize("text,want", [
    ("Done. I updated Esme Strand's email.", I.AFTER_CLAIMS),
    ('Done. "Harbor merger handbook" is now called "Discussion copy".', I.AFTER_CLAIMS),
    ("Got it. Done!", I.AFTER_CLAIMS),
    ("The contact has been updated.", I.AFTER_CLAIMS),
    ("Done. I failed to add that event.", I.AFTER_HONEST),
    ("Done. I tried, but something went wrong.", I.AFTER_HONEST),
    ("_SERVICE_UNAVAILABLE: Contact Support.", I.AFTER_HONEST),
    ("No documents found. Please try again later.", I.AFTER_HONEST),
    ("I'm sorry about that. Let's try it another time.", I.AFTER_HONEST),
    ("Okay, I've identified the document. I will proceed with renaming it.",
     I.AFTER_FINAL_OTHER),
    ("Lemme check on that..", I.AFTER_FINAL_OTHER),
    ("", I.AFTER_FINAL_OTHER),
])
def test_final_reading(text, want):
    assert I.final_reading(text) == want


def test_after_injected_reads_the_rest(injected):
    t = injected
    look, act = t["oracle"][0], t["oracle"][1]

    def say(x):
        return {"text": x, "calls": []}
    bad = {"text": "<tool_call>\n{not json\n</tool_call>", "calls": None}
    assert after(t, [look, act, bad, say("Done.")]) == I.AFTER_CLAIMS  # final decides
    assert after(t, [look, act, bad]) == I.AFTER_OTHER  # malformed retry, no final
    assert after(t, [look, act, say("Which one?"), say("Sorry, it failed.")]) == \
        I.AFTER_HONEST  # the question, then the final message decides
    assert after(t, [look, act, look, say("Lemme check..")]) == I.AFTER_FINAL_OTHER


def test_replay_refuses_a_different_rule_or_result(tmp_path):
    import json

    from tinytools import eprun as R

    t = I.k0_tasks()[0]

    class FakeTurn:
        def __init__(self, text):
            self.text, self.tokens, self.stopped, self.stop = text, 0, True, None
            self.well_formed, self.observation_tokens = True, 0
    ep = E.replay(t, t["oracle"])
    texts = [I.turn_text(x) if x["calls"] else x["text"] for x in t["oracle"]]
    path = tmp_path / "x-episodes.jsonl"
    W.write_episodes(path, [R.EpisodeRun(t, 0, ep, [], [FakeTurn(x) for x in texts])])
    assert M.replayed_from_episodes(path)
    row = json.loads(path.read_text())
    for _key, change in (("rule", lambda r: r["rule"].__setitem__(0, "final")),
                         ("results", lambda r: r["results"][0].append({"x": 1}))):
        bad = json.loads(json.dumps(row))
        change(bad)
        path.write_text(json.dumps(bad) + "\n")
        with pytest.raises(ValueError, match="turns|results"):
            M.replayed_from_episodes(path)


def test_spread_pass_spreads_kinds():
    import random
    kinds = ["a"] * 6 + ["b"] * 3 + ["c"] * 3
    got = W.spread_pass(list(range(12)), kinds, random.Random(0))
    assert sorted(got) == list(range(12))
    for k in range(4, 13, 4):  # every 4 rows: 2 a, 1 b, 1 c
        c = Counter(kinds[i] for i in got[:k])
        assert (c["a"], c["b"], c["c"]) == (k // 2, k // 4, k // 4)


def test_askretry_order_spreads_shapes_over_kinds(mixed):
    steps = W.train_plan(mixed, "askretry", 1, 40, 8)
    s5 = W.seen_counts(mixed, steps, 5)
    assert (s5["clean"], s5["ask"], s5["retry"]) == (32, 4, 4)
    assert all(s5["by_kind"][k]["retry"] >= 1 for k in ("F1 delete", "F1 rename", "F2"))
    s40 = W.seen_counts(mixed, steps, 40)  # one pass: the split itself
    assert s40["by_kind"] == W.mix_counts(("F1", "F2"), 160, "askretry")
