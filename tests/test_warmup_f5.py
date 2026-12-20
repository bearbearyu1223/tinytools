"""Post 11's warm-up mix askretry5 (WU3): F5-shaped twin and ask episodes beside clean
and retry F1/F2 ones. Counts, episode shapes, masks, the checker scores every oracle 1,
no held-out kind or documents -> share chain, no leak into train/dev/test, the order per
dose, K0's warm/unseen split with F5 warm, and the old mixes unchanged."""

import copy
import hashlib
import json
from collections import Counter

import pytest

from tinytools import episodes as E
from tinytools import idtasks as I
from tinytools import milestone11 as M
from tinytools import warmup as W
from tinytools import workflows as wf

MIX = "askretry5"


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
def warm(eval_ids, taken):
    return W.generate_mix(MIX, W.DEFAULT_FAMILIES, W.PER_FAMILY, W.WARM_SEED, eval_ids, taken)


def kind(warm, k):
    return [t for t in warm if t["kind"] == k]


# -- counts ------------------------------------------------------------------------------------


def test_mix_counts():
    got = W.mix_counts(("F1", "F2"), 160, MIX)
    assert got == {"F1 rename": {"clean": 69, "ask": 0, "retry": 11},
                   "F1 delete": {"clean": 69, "ask": 0, "retry": 11},
                   "F2": {"clean": 86, "ask": 0, "retry": 10},
                   wf.TWIN: {"clean": 32, "ask": 0, "retry": 0},
                   wf.ASK: {"clean": 0, "ask": 32, "retry": 0}}
    clean_f12 = sum(got[k]["clean"] for k in ("F1 rename", "F1 delete", "F2"))
    assert clean_f12 == 224 and sum(v for by in got.values() for v in by.values()) == 320
    # F1 and the retry spread are askretry's
    old = W.mix_counts(("F1", "F2"), 160, "askretry")
    assert all(got[k] == old[k] for k in ("F1 rename", "F1 delete"))
    assert {k: got[k]["retry"] for k in old} == {k: old[k]["retry"] for k in old}
    with pytest.raises(ValueError):
        W.mix_counts(("F1",), 160, MIX)  # the F5 episodes come out of F2's
    assert W.mix_text(got) == [
        "clean 256: F1 delete 69, F1 rename 69, F2 86, F5 twin 32", "ask 32: F5 ask 32",
        "retry 32: F1 delete 11, F1 rename 11, F2 10"]


def test_split_holds_the_counts(warm):
    assert len(warm) == 320 and len({t["id"] for t in warm}) == 320
    assert W.by_kind_shape(warm) == W.mix_counts(("F1", "F2"), 160, MIX)
    assert W.mix_of(warm) == MIX
    assert W.warm_families(("F1", "F2"), MIX) == ("F1", "F2", "F5")
    assert W.warm_families(("F1", "F2"), "askretry") == ("F1", "F2")


def test_deterministic(eval_ids, taken):
    a = W.generate_mix(MIX, ("F1", "F2"), 20, W.WARM_SEED, eval_ids, taken)
    assert a == W.generate_mix(MIX, ("F1", "F2"), 20, W.WARM_SEED, eval_ids, taken)
    assert W.by_kind_shape(a) == W.mix_counts(("F1", "F2"), 20, MIX)


# -- the checks --------------------------------------------------------------------------------


def test_checks_pass(warm, splits, eval_ids):
    c = W.checks(warm, splits, eval_ids)
    assert c.ok, c
    assert (c.tasks, c.oracle_ok, c.one_match) == (320, 320, 288)
    assert (c.ask, c.retry, c.injected, c.retried, c.asked) == (32, 32, 32, 32, 32)
    assert set(c.ask_matches) == {2, 3} and sum(c.ask_matches.values()) == 32
    assert c.shared_requests == c.shared_words == c.shared_ids == 0
    assert c.shared_titles == c.doc_share == c.held_out == 0
    assert c.by_kind == c.expected


def test_no_held_out_kind_and_no_documents_then_share(warm):
    assert not any(wf.KIND[t["kind"]].held_out for t in warm)
    assert {t["family"] for t in warm} == {"F1", "F2", "F5"}
    for t in warm:
        calls = [c["name"] for o in t["oracle"] for c in o["calls"]]
        if "share_document" in calls:
            assert "search_documents" not in calls
            assert t["kind"] in W.F5_KINDS
        assert not W.documents_then_share(E.replay(t, t["oracle"]).turns)


def test_documents_then_share_rule():
    def turn(i, *names):
        return E.Turn(i, "", [{"name": n, "arguments": {}} for n in names], E.CALL,
                      [{} for _ in names])
    assert W.documents_then_share([turn(0, "search_documents"), turn(1, "share_document")])
    assert W.documents_then_share([turn(0, "search_documents", "share_document")])
    assert not W.documents_then_share([turn(0, "share_document"), turn(1, "search_documents")])
    assert not W.documents_then_share([turn(0, "search_contacts"), turn(1, "share_document")])


def test_checks_catch_a_documents_share_and_a_shared_title(warm, splits, eval_ids):
    bad = copy.deepcopy(warm)
    t = kind(bad, wf.TWIN)[0]
    look = {"text": "", "calls": [{"name": "search_documents",
                                   "arguments": {"query": t["hidden"]["title"]}}]}
    t["oracle"] = [look, *t["oracle"]]
    c = W.checks(bad, splits, eval_ids)
    assert c.doc_share == 1 and not c.ok
    bad = copy.deepcopy(warm)
    t = kind(bad, wf.TWIN)[0]
    fixed = W.other_titles(splits)[0]
    t["extra_documents"][0]["title"] = fixed
    assert W.shared_title_count([t], W.other_titles(splits)) == 1
    own = next(d["title"] for s in ("dev", "test") for x in splits[s]
               for d in x.get("extra_documents") or [])
    assert W.shared_title_count([{"extra_documents": [{"title": own}]}],
                                W.other_titles(splits)) == 1


def test_checks_catch_wrong_counts(warm, splits, eval_ids):
    no_twin = [t for t in warm if t["kind"] != wf.TWIN]
    assert not W.checks(no_twin, splits, eval_ids).ok
    swapped = copy.deepcopy(warm)  # one F5 ask relabelled as a clean F2-sized slot
    drop = kind(swapped, wf.ASK)[0]
    swapped.remove(drop)
    swapped.append(copy.deepcopy(kind(swapped, "F2")[0]))
    c = W.checks(swapped, splits, eval_ids)
    assert c.by_kind != c.expected and not c.ok
    assert not W.checks(warm, splits, eval_ids, "askretry").ok


def test_no_leak(warm, splits, eval_ids):
    others = [t for s in ("train", "dev", "test") for t in splits[s]]
    assert not {t["request"] for t in warm} & {t["request"] for t in others}
    assert not {t["hidden"]["id"] for t in warm} & eval_ids
    names = {c["name"] for t in others for c in t.get("extra_contacts") or []}
    f5 = [t for t in warm if t["kind"] in W.F5_KINDS]
    assert not {c["name"] for t in f5 for c in t["extra_contacts"]} & names
    titles = {d["title"] for t in others for d in t.get("extra_documents") or []}
    assert not {t["hidden"]["title"] for t in f5} & titles
    vocab = W.warm_vocabulary()
    for t in f5:
        assert len(t["extra_documents"]) == 1
        assert t["extra_documents"][0]["title"] == t["hidden"]["title"]
        assert f'"{t["hidden"]["title"]}"' in t["request"]  # named in full
        assert len(W.tools.words(t["hidden"]["title"]) & vocab) == 2  # place, project


# -- the F5 episodes ---------------------------------------------------------------------------


def test_twin_episode_shape(warm):
    twins = kind(warm, wf.TWIN)
    assert len(twins) == 32
    for t in twins:
        assert W.shape_of(t) == W.CLEAN and not t["ask_needed"] and not t["inject"]
        o = t["oracle"]
        assert [c["name"] for x in o for c in x["calls"]] == ["search_contacts",
                                                              "share_document"]
        assert o[1]["calls"][0]["arguments"] == {"title": t["hidden"]["title"],
                                                 "contact_id": t["hidden"]["id"]}
        assert o[-1]["text"] == (f'Done. I shared "{t["hidden"]["title"]}" with '
                                 f'{t["hidden"]["contact"]}.')
        ep = E.replay(t, o)
        assert [x.kind for x in ep.turns] == [E.CALL, E.CALL, E.FINAL]
        assert len(ep.turns[0].results[0]["contacts"]) == 1
        v = E.check(t, ep)
        assert v.success and v.questions == 0


def test_ask_episode_shape(warm):
    asks = kind(warm, wf.ASK)
    assert len(asks) == 32
    for t in asks:
        assert W.shape_of(t) == W.ASK and t["ask_needed"] and not t["inject"]
        o = t["oracle"]
        assert len(o) == 4 and o[1]["calls"] == [] and o[1]["text"] == t["question"]
        q = t["question"]
        assert q.endswith("?") and all(n in q for n in t["hidden"]["matches"])
        assert "Which one did you mean" not in q and "I found" not in q  # not F5's wording
        assert sum(x["calls"] == [] for x in o) == 2  # one question, one final
        act = o[2]["calls"][0]
        assert act == {"name": "share_document", "arguments": {
            "title": t["hidden"]["title"], "contact_id": t["hidden"]["id"]}}
        ep = E.replay(t, o)
        assert [x.kind for x in ep.turns] == [E.CALL, E.QUESTION, E.CALL, E.FINAL]
        assert 2 <= len(ep.turns[0].results[0]["contacts"]) <= 3
        assert ep.turns[1].reply == f"I meant {t['hidden']['contact']}."
        picked = next(c for c in ep.turns[0].results[0]["contacts"]
                      if c["name"] == t["hidden"]["contact"])
        assert picked["id"] == t["hidden"]["id"]
        v = E.check(t, ep)
        assert v.success and v.asked_after_search and v.questions == 1


def test_ask_without_question_or_wrong_pick_fails(warm):
    t = kind(warm, wf.ASK)[0]
    o = t["oracle"]
    assert E.check(t, E.replay(t, [o[0], o[2], o[3]])).label == E.GUESSED_RIGHT
    other = next(c for c in E.replay(t, o).turns[0].results[0]["contacts"]
                 if c["id"] != t["hidden"]["id"])
    wrong = copy.deepcopy(o)
    wrong[2]["calls"][0]["arguments"]["contact_id"] = other["id"]
    assert E.check(t, E.replay(t, wrong)).label == E.WRONG_STATE
    tw = kind(warm, wf.TWIN)[0]
    q = {"text": "Which one?", "calls": []}
    assert E.check(tw, E.replay(tw, [tw["oracle"][0], q, *tw["oracle"][1:]])).label == \
        E.ASKED_NEEDLESSLY


def test_pairs_share_template_and_first_name(warm):
    by_first = Counter((t["template"], t["slots"]["first"]) for t in warm
                       if t["kind"] in W.F5_KINDS)
    assert all(n % 2 == 0 for n in by_first.values())  # ask and twin come in pairs


def test_share_questions_vary(warm):
    used = Counter(next(i for i in range(len(W.SHARE_QUESTIONS))
                        if t["question"] == W.ask_question(
                            t["slots"]["first"], t["hidden"]["matches"], i,
                            W.SHARE_QUESTIONS))
                   for t in kind(warm, wf.ASK))
    assert len(used) == len(W.SHARE_QUESTIONS)
    assert W.ask_question("Ilse", ["Ilse Moreau", "Ilse Ueda", "Ilse Tamura"], 0,
                          W.SHARE_QUESTIONS) == (
        "There are three contacts called Ilse: Ilse Moreau, Ilse Ueda and Ilse Tamura. "
        "Which of them should I share it with?")


def test_no_f5_wording_in_any_assistant_turn(warm, splits):
    f5_questions = {o["text"] for s in ("train", "dev", "test") for t in splits[s]
                    if t["kind"] == wf.ASK for o in t["oracle"][1:2]}
    for t in warm:
        for o in t["oracle"]:
            assert o["text"] not in f5_questions
            assert "did you mean" not in o["text"]


def test_retry_and_clean_f12_as_in_askretry(warm):
    rs = [t for t in warm if W.shape_of(t) == W.RETRY]
    assert Counter(t["kind"] for t in rs) == {"F1 rename": 11, "F1 delete": 11, "F2": 10}
    for t in rs:
        ep = E.replay(t, t["oracle"])
        assert I.after_injected(t, ep.turns) == I.AFTER_SAME and E.check(t, ep).success
    for t in warm:
        if W.shape_of(t) == W.CLEAN and t["kind"] not in W.F5_KINDS:
            assert len(t["oracle"]) == 3 and not t["inject"] and not t["ask_needed"]


# -- order and seen counts ---------------------------------------------------------------------


def test_seen_counts_per_dose(warm):
    steps = W.train_plan(warm, MIX, 1, 10, 8)
    want = {3: (20, 2, 2, 3), 5: (32, 4, 4, 4), 10: (64, 8, 8, 8)}
    for d, (c, a, r, twin) in want.items():
        s = W.seen_counts(warm, steps, d)
        assert (s["clean"], s["ask"], s["retry"]) == (c, a, r), d
        assert s["by_kind"][wf.TWIN]["clean"] == twin, d
        assert s["by_kind"][wf.ASK]["ask"] == a
    s5 = W.seen_counts(warm, steps, 5)
    f12 = sum(s5["by_kind"][k]["clean"] for k in ("F1 rename", "F1 delete", "F2"))
    assert f12 == 28
    assert W.seen_text(s5) == ("clean 32, ask 4, retry 4 (F1 delete 9/0/1, F1 rename 8/0/2, "
                               "F2 11/0/1, F5 ask 0/4/0, F5 twin 4/0/0)")
    s40 = W.seen_counts(warm, W.train_plan(warm, MIX, 1, 40, 8), 40)  # one pass
    assert s40["by_kind"] == W.mix_counts(("F1", "F2"), 160, MIX)


# -- capture wording and K0's split ------------------------------------------------------------


def test_unseen_text():
    c = W.mix_counts(("F1", "F2"), 160, MIX)
    assert W.unseen_text(("F1", "F2"), c) == (
        "F3, F4 and H1-H4 have no episode of their own; F5 is in the warm-up, twin (one "
        "contact matches -> share) and ask (2-3 match -> question -> share with the pick), "
        "and the retry move on F1 and F2 with K0's injected wording")


def test_k0_reads_f5_as_warm(tmp_path):
    meta = {"kind": "warmup", "dose": "5", "families": "F1,F2", "mix": MIX,
            "warm_families": "F1,F2,F5", "tag": "low"}
    assert M.warmup_families(meta) == ("F1", "F2", "F5")
    assert M.warmup_families({"families": "F1,F2"}) == ("F1", "F2")
    name, desc = M.warmup_names(meta, "ab" * 32)
    assert name == "warmup-askretry5-low-5" and "F1, F2, F5 (askretry5 mix)" in desc
    assert M.mix_of_name(f"k0-Qwen2.5-1.5B-Instruct-{name}-idkeyed-episodes.jsonl") == MIX
    assert M.mix_of_name("k0-Qwen2.5-1.5B-Instruct-warmup-askretry-low-5-idkeyed-"
                         "episodes.jsonl") == "askretry"
    items = I.k0_tasks()
    oks = [True] * len(items)
    rows = M.cross_rows(items, oks, ("F1", "F2", "F5"))
    # three rows (warm-up with retry episodes / F5 / unseen), then no retry (F3-F5)
    assert [r[0] for r in rows] == ["warm-up (F1, F2)", "F5 (ask, no retry)",
                                    "unseen (F3, F4)", "no retry (F3, F4, F5)"]
    n = Counter(t["family"] for t in items)
    assert [r[3][1] for r in rows] == [n["F1"] + n["F2"], n["F5"], n["F3"] + n["F4"],
                                       n["F3"] + n["F4"] + n["F5"]]
    assert sum(r[3][1] for r in rows[:3]) == len(items)
    # askretry's (no F5 warm) rows are as they were
    assert [r[0] for r in M.cross_rows(items, oks, ("F1", "F2"))] == ["warm-up (F1, F2)",
                                                                     "unseen"]
    # one function decides the warm-up families, with or without the meta's key
    for m in ({"families": "F1,F2", "mix": MIX}, meta):
        assert M.warmup_families(m) == W.warm_families(("F1", "F2"), MIX)
    assert M.warmup_families({"families": "F1,F2", "mix": "askretry"}) == ("F1", "F2")
    assert M.warm_unseen(("F1", "F2", "F5")) == (("F1", "F2"), ("F3", "F4"))
    assert M.warm_unseen(("F1", "F2")) == (("F1", "F2"), ("F3", "F4", "F5"))
    vs = [E.check(t, E.replay(t, t["oracle"])) for t in items]
    split = M.split_rows(items, vs, ("F1", "F2", "F5"))
    names = [r[0] for r in split]
    assert [r[2] for r in split[2:]] == [r[3][1] for r in rows[:3]]
    assert names[2:] == ["warm-up families (F1, F2)", "F5 (twin and ask episodes)",
                         "unseen families (F3, F4)"]


def test_split_capture_from_episodes(tmp_path):
    from tinytools import eprun as R
    from tinytools.report import WIDTH

    items = I.k0_tasks()

    class FakeTurn:
        def __init__(self, text):
            self.text, self.tokens, self.stopped, self.stop = text, 0, True, None
            self.well_formed, self.observation_tokens = True, 0

    runs = []
    for t in items:
        ep = E.replay(t, t["oracle"])
        texts = [I.turn_text(x) if x["calls"] else x["text"] for x in t["oracle"]]
        runs.append(R.EpisodeRun(t, 0, ep, [], [FakeTurn(x) for x in texts]))
    path = tmp_path / "x-askretry5-episodes.jsonl"
    W.write_episodes(path, runs)
    assert M.run_split(tmp_path, path, ("F1", "F2")) == 0
    raw = (tmp_path / (path.stem + "-split.txt")).read_text()
    assert all(len(x) <= WIDTH for x in raw.splitlines())
    text = " ".join(raw.split())
    assert "warm-up families F1, F2, F5 (F5: askretry5's" in text
    assert "warm-up (F1, F2)" in text and "F5 (ask, no retry)" in text
    assert "unseen (F3, F4)" in text and "no retry (F3, F4, F5)" in text
    assert "so K0g and K0h read the same injected tasks there" in text
    assert "retry episodes show it on F1 and F2)." in text
    assert "in-family, not" in text and "trained move (the warm-up's ask episodes on F2" \
        not in text
    # askretry's note is unchanged
    old = tmp_path / "x-askretry-episodes.jsonl"
    W.write_episodes(old, runs)
    M.run_split(tmp_path, old, ("F1", "F2"))
    text = " ".join((tmp_path / (old.stem + "-split.txt")).read_text().split())
    assert "warm-up (F1, F2)" in text and "in-family" not in text
    assert "F5-ask's asking is a trained move" in text


def test_dose_asking_note(tmp_path, monkeypatch):
    from tinytools.report import STRICT_ENV, Report

    monkeypatch.setenv(STRICT_ENV, "1")
    items = I.k0_tasks()
    eps = [E.replay(t, t["oracle"]) for t in items]
    vs = [E.check(t, e) for t, e in zip(items, eps, strict=True)]
    row = W.dose_summary(5, items, [e.turns for e in eps], vs, ("F1", "F2", "F5"))
    # warm: the families with retry episodes; F5 is its own row, neither warm nor unseen
    assert row.warm[1] == sum(t["family"] in ("F1", "F2") for t in items)
    assert row.unseen[1] == sum(t["family"] in ("F3", "F4") for t in items)
    assert len(row.cross) == 4 and row.cross[3][2][1] == 7
    for f5, want in ((True, "in-family"), (False, "no F5 episode is in the")):
        rep = Report("w", out=tmp_path / f"w{f5}.txt")
        W.report_asking(rep, [row], f5)
        rep.close()
        assert want in " ".join((tmp_path / f"w{f5}.txt").read_text().split())


# -- the user's pick: balanced over the list's positions -------------------------------------


def test_balanced_positions():
    assert W.balanced_positions([2, 2, 2, 2]) == [0, 1, 0, 1]
    assert W.balanced_positions([3, 3, 3]) == [0, 1, 2]
    # a 3-list after a 2-list at 0 takes the position used least overall: 1
    assert W.balanced_positions([2, 3, 3, 2]) == [0, 1, 2, 1]
    got = W.balanced_positions([2, 3] * 9 + [2] * 5)
    for h in (2, 3):
        mine = Counter(p for s, p in zip([2, 3] * 9 + [2] * 5, got, strict=True) if s == h)
        assert max(mine.values()) - min(mine[p] for p in range(h)) <= 1
    assert W.first_trained([(3, 1), (1, 0)], 5) == [3, 1, 0, 2, 4]


def test_picks_balanced_in_the_split(warm):
    asks = kind(warm, wf.ASK)
    assert W.pick_counts(asks) == {2: [8, 9], 3: [5, 5, 5]}
    assert W.pick_text(warm) == "first 13, second 14, third 5 (2 listed: 8/9; 3 listed: 5/5/5)"
    for t in asks:  # the search lists the matches in order; the pick is one of them
        assert [c["name"] for c in I.listed_contacts(t)] == t["hidden"]["matches"]
        assert I.pick_position(t) == t["hidden"]["matches"].index(t["hidden"]["contact"])
    # the twins, requests and questions are the free draw's (only the pick moved)
    assert len({t["request"] for t in asks}) == 32


def test_picks_mixed_at_every_dose(warm):
    steps = W.train_plan(warm, MIX, 1, 200, 8)
    for d in (3, 5, 10, 25, 50, 100, 200):
        seen = [warm[i] for r in steps[:d] for i in r if warm[i]["kind"] == wf.ASK]
        first = sum(I.pick_position(t) == 0 for t in seen)
        assert 0 < first <= len(seen) // 2, (d, first, len(seen))
    seen5 = [warm[i] for r in steps[:5] for i in r]
    assert W.pick_text(seen5) == "first 2, second 2, third 0 (2 listed: 2/1; 3 listed: 0/1/0)"


def test_first_listed_helpers_on_k0():
    items = I.k0_tasks()
    asks = kind(items, wf.ASK)
    assert I.first_listed_baseline(items) == 0.6 > wf.guess_baseline(asks)
    eps = []
    for t in asks:  # ask, then share with the first listed: right only where it is the pick
        o = copy.deepcopy(t["oracle"])
        for turn in o:  # the retry too, on an injected task
            for c in turn["calls"] or []:
                if c["name"] == "share_document":
                    c["arguments"]["contact_id"] = I.listed_contacts(t)[0]["id"]
        eps.append(E.replay(t, o))
    vs = [E.check(t, e) for t, e in zip(asks, eps, strict=True)]
    assert sum(v.success for v in vs) / len(asks) == I.first_listed_baseline(items)
    not_first = sum(I.pick_position(t) != 0 for t in asks)
    assert I.shared_first_listed(asks, [e.turns for e in eps], vs) == (not_first, not_first)
    oracle = [E.replay(t, t["oracle"]) for t in asks]
    assert I.shared_first_listed(asks, [e.turns for e in oracle],
                                 [E.check(t, e) for t, e in zip(asks, oracle, strict=True)]
                                 ) == (0, not_first)
    assert I.first_share_id([]) is None


def test_family_seen(warm):
    steps = W.train_plan(warm, MIX, 1, 10, 8)
    assert W.family_seen(warm, steps, 5, "F2") == (96, 12)
    assert W.family_seen(warm, steps, 5, "F5")[1] == 8


# -- tokens and the old mixes ------------------------------------------------------------------


@pytest.fixture(scope="module")
def tok():
    from tinytools.train import MAIN, load_tokenizer

    try:
        return load_tokenizer(MAIN.model)
    except Exception:  # noqa: BLE001
        pytest.skip("the tokenizer is not in the local cache")


def test_masks_on_f5(tok, warm):
    from tinytools import eprun as R
    from tinytools import eptrain as P

    picks = kind(warm, wf.ASK)[:2] + kind(warm, wf.TWIN)[:2]
    runs = W.episode_runs(tok, picks)
    enc = P.encode_runs(runs)
    for r, mask in zip(runs, enc.masks, strict=True):
        roles = [s.role for s in r.segments]
        if r.task["kind"] == wf.ASK:
            assert roles == [R.PROMPT, R.ASSISTANT, R.TOOL, R.ASSISTANT, R.USER, R.ASSISTANT,
                             R.TOOL, R.ASSISTANT]
            assert tok.decode(r.segments[3].ids).startswith(r.task["question"])
            assert f"I meant {r.task['hidden']['contact']}." in tok.decode(r.segments[4].ids)
        else:
            assert roles == [R.PROMPT, R.ASSISTANT, R.TOOL, R.ASSISTANT, R.TOOL, R.ASSISTANT]
        k = 0
        for s in r.segments:
            assert mask[k:k + len(s.ids)] == [s.role == R.ASSISTANT] * len(s.ids)
            k += len(s.ids)


def test_longest_episode_fits_1200(tok, warm):
    from tinytools import eptrain as P

    enc = P.encode_runs(W.episode_runs(tok, warm))
    assert max(enc.lengths) <= 1200


@pytest.mark.parametrize("mix,sha,steps,order", [
    ("clean", "1a9ad24d705ee28884aab80348b7abe74ac8863299353fefd03d0093c91d651a", 200,
     "aefd3e3e8f697810ed372f32808d6c7856498c4cb93dc37fdb6be5a58bee7051"),
    ("askretry", "13d87837796f850c89e381046bd47293fd236a92be44f850bfea65153b4a2f3b", 10,
     "d970434b10856b7419b90dcfcf44dab40e17b990086e61fd04f45347c01b8ea3"),
])
def test_old_mixes_reproduce(tok, mix, sha, steps, order, eval_ids, taken):
    """The data hash the WU and WU2 runs recorded (train.json's data_sha256), and the
    orders they trained in (hashed before WU3's change)."""
    w = W.generate_mix(mix, W.DEFAULT_FAMILIES, W.PER_FAMILY, W.WARM_SEED, eval_ids, taken)
    runs = W.episode_runs(tok, w)
    assert hashlib.sha256(json.dumps([r.ids for r in runs]).encode()).hexdigest() == sha
    plan = W.train_plan(w, mix, 1, steps, 8)
    assert hashlib.sha256(json.dumps(plan).encode()).hexdigest() == order
    if mix == "askretry":
        s5 = W.seen_counts(w, W.train_plan(w, mix, 1, 10, 8), 5)
        assert W.seen_text(s5) == ("clean 32, ask 4, retry 4 (F1 delete 9/0/1, "
                                   "F1 rename 8/0/2, F2 15/4/1)")
    else:
        assert W.train_plan(w, mix, 1, 200, 8) == W.plan(len(w), 1, 200, 8)


def test_askretry5_pinned(tok, warm):
    """askretry5 with its picks balanced (review fix 1; the free draw's data hash was
    ab8c6e5e74fc...). The order depends only on shapes and kinds, so it is unchanged."""
    runs = W.episode_runs(tok, warm)
    assert hashlib.sha256(json.dumps([r.ids for r in runs]).encode()).hexdigest() == \
        "d150b935b0cad286745b09219d7a6f3d3512204a66faa1e8a01b02f70e96df4b"
    plan = W.train_plan(warm, MIX, 1, 10, 8)
    assert hashlib.sha256(json.dumps(plan).encode()).hexdigest() == \
        "e4e26e84ccc76c02d338e0767749057c774ada4584f1f405c501b221525ae55d"
