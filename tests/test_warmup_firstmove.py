"""Post 11's first-move-only warm-up (WU4, --mix firstmove): the clean split's 320 episodes,
each cut after the first assistant turn (request -> search call ending <|im_end|>), only
that turn scored; the clean order; the dose table's own columns; K0 and the probe name its
adapter; the old mixes still reproduce (their pins live in test_warmup_f5.py)."""

import hashlib
import json

import pytest

from tinytools import episodes as E
from tinytools import eprun as R
from tinytools import idtasks as I
from tinytools import milestone11 as M
from tinytools import warmup as W
from tinytools import workflows as wf

MIX = W.FIRSTMOVE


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


@pytest.fixture(scope="module")
def clean(eval_ids, taken):
    return W.generate(W.DEFAULT_FAMILIES, W.PER_FAMILY, W.WARM_SEED, eval_ids, taken)


@pytest.fixture(scope="module")
def tok():
    from tinytools.train import load_tokenizer

    try:
        return load_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    except Exception:  # noqa: BLE001
        pytest.skip("the tokenizer is not in the local cache")


@pytest.fixture(scope="module")
def full_runs(tok, warm):
    return W.episode_runs(tok, warm)


@pytest.fixture(scope="module")
def cut(full_runs):
    return W.first_move_runs(full_runs)


# -- the split: clean's records, the mix named -------------------------------------------------


def test_records_are_the_clean_split(warm, clean):
    assert len(warm) == 320
    assert [{k: v for k, v in t.items() if k != "warmup_mix"} for t in warm] == clean
    assert all(t["warmup_mix"] == MIX for t in warm)
    assert W.mix_of(warm) == MIX and all(W.shape_of(t) == W.CLEAN for t in warm)
    assert W.mix_counts(("F1", "F2"), 160, MIX) == W.mix_counts(("F1", "F2"), 160, "clean")


def test_checks_pass_no_leak(warm, splits, eval_ids):
    c = W.checks(warm, splits, eval_ids)
    assert c.ok and c.mix == MIX
    assert c.shared_requests == c.shared_words == c.shared_ids == 0
    assert c.oracle_ok == c.one_match == 320 and c.injected == c.ask == c.retry == 0
    assert c.held_out == 0
    assert not W.checks(warm, splits, eval_ids, "askretry").ok


def test_flags():
    assert W.first_move_only(MIX) and not W.first_move_only("clean")
    assert not W.has_retry(MIX) and not W.has_retry("clean")
    assert W.has_retry("askretry") and W.has_retry("askretry5")
    assert not W.has_f5(MIX) and W.warm_families(("F1", "F2"), MIX) == ("F1", "F2")
    assert M.shows_failure("askretry") and not M.shows_failure(MIX)
    assert M.first_move_only(MIX) and not M.first_move_only("askretry5")
    assert W.K0_READING[MIX] == "K0i" and W.K0G_DOSE == 5


# -- the cut rows on real token ids --------------------------------------------------------------


def test_cut_row_shape(tok, cut, full_runs):
    end = tok.convert_tokens_to_ids(R.IM_END)
    assert len(cut) == 320
    assert all(W.first_move_ok(r, end) for r in cut)
    for r, f in zip(cut, full_runs, strict=True):
        assert [s.role for s in r.segments] == [R.PROMPT, R.ASSISTANT]
        assert r.ids == f.ids[:len(r.ids)]  # a prefix of the full episode
        assert len(f.segments) > 2 and f.segments[2].role == R.TOOL  # the result is cut
        text = tok.decode(r.segments[1].ids)
        assert text.endswith(R.IM_END) and text.count(R.IM_END) == 1
        assert "<tool_response>" not in tok.decode(r.ids)
        call = json.loads(text.split("<tool_call>")[1].split("</tool_call>")[0])
        assert call["name"] == r.task["chain"][0] and call == r.task["oracle"][0]["calls"][0]
        assert r.task["state_tool"] not in tok.decode(r.segments[1].ids)
    # the prompt ends with the assistant header, so the call is the model's first token on
    assert tok.decode(cut[0].segments[0].ids).endswith("<|im_start|>assistant\n")


def test_masks_score_only_the_search_turn(tok, cut):
    from tinytools import eptrain as P

    enc = P.encode_runs(cut)
    for r, mask in zip(cut, enc.masks, strict=True):
        p, a = (len(s.ids) for s in r.segments)
        assert mask == [False] * p + [True] * a
        keep = P.target_keep(mask)
        assert sum(keep) == a and keep[p - 1]  # the first call token is predicted
        assert mask[-1]  # <|im_end|> scored
    assert sum(enc.scored) < sum(enc.lengths) // 10
    assert max(enc.lengths) <= W.TOKEN_BUDGET  # the default budget fits


def test_first_move_ok_refuses_broken_rows(tok, cut, full_runs):
    import dataclasses

    end = tok.convert_tokens_to_ids(R.IM_END)
    r = cut[0]
    assert not W.first_move_ok(full_runs[0], end)  # not cut
    no_end = dataclasses.replace(r, segments=[r.segments[0],
                                              R.Segment(R.ASSISTANT, r.segments[1].ids[:-1])])
    assert not W.first_move_ok(no_end, end)
    acted = next(x for x in full_runs if x.task["kind"] == "F2")
    wrong = dataclasses.replace(acted, segments=acted.segments[:2],
                                episode=E.replay(acted.task, acted.task["oracle"][1:]))
    assert not W.first_move_ok(wrong, end)
    with pytest.raises(ValueError):
        W.first_move_runs([dataclasses.replace(r, segments=r.segments[1:])])


def test_firstmove_pinned(cut, warm):
    """firstmove's data and order: the order is the clean mix's (plan()), so each dose saw
    the clean run's episodes, cut."""
    assert hashlib.sha256(json.dumps([r.ids for r in cut]).encode()).hexdigest() == \
        "f9d2799ecb2327fc49d376fcc39a4a76c1d30717faf44654a8b3ca4ba77f7a30"
    plan = W.train_plan(warm, MIX, 1, 10, 8)
    assert plan == W.plan(len(warm), 1, 10, 8)
    assert hashlib.sha256(json.dumps(plan).encode()).hexdigest() == \
        "bedb2883b999f3d1058c72cd02f3a123d493e49b31201d55d7b3168096f9b08a"


# -- the dose table ------------------------------------------------------------------------------


def test_search_repeated():
    t = next(x for x in I.k0_tasks() if x["kind"] == "F2" and not x["inject"])
    look, act, done = t["oracle"][0], t["oracle"][1], t["oracle"][-1]
    assert not W.search_repeated(E.replay(t, t["oracle"]).turns)
    assert W.search_repeated(E.replay(t, [look, look, act, done]).turns)
    assert W.search_repeated(E.replay(t, [look, act, look, done]).turns)
    other = {"text": "", "calls": [{"name": look["calls"][0]["name"],
                                    "arguments": {"query": "someone else"}}]}
    assert not W.search_repeated(E.replay(t, [look, other, act, done]).turns)
    both = {"text": "", "calls": look["calls"] * 2}  # twice in one turn
    assert W.search_repeated(E.replay(t, [both, act, done]).turns)
    assert not W.search_repeated(E.replay(t, [act, act, done]).turns)  # acts aren't lookups
    assert W.LOOKUP_TOOLS == {"search_documents", "search_contacts", "get_calendar_event"}


def test_firstmove_table(tmp_path, monkeypatch):
    from tinytools.report import STRICT_ENV, Report

    monkeypatch.setenv(STRICT_ENV, "1")
    items = I.k0_tasks()
    rows = []
    for dose in (3, 5):
        turns = [t["oracle"] if i % dose else [t["oracle"][0]] + t["oracle"]
                 for i, t in enumerate(items)]
        eps = [E.replay(t, ts) for t, ts in zip(items, turns, strict=True)]
        vs = [E.check(t, e) for t, e in zip(items, eps, strict=True)]
        rows.append(W.dose_summary(dose, items, [e.turns for e in eps], vs, ("F1", "F2")))
    n = len(items)
    assert rows[0].repeated == len(range(0, n, 3)) and rows[1].repeated == len(range(0, n, 5))
    got = W.firstmove_rows(rows)
    n_ask = sum(t["kind"] == wf.ASK for t in items)
    n_twin = sum(t["kind"] == wf.TWIN for t in items)
    assert got[0] == [3, f"{n} of {n}", f"{n} of {n}", f"{n_ask} of {n_ask}",
                      f"0 of {n_twin}", f"{rows[0].repeated} of {n}"]
    rep = Report("width", out=tmp_path / "w.txt")
    W.report_firstmove(rep, rows)
    rep.close()
    text = " ".join((tmp_path / "w.txt").read_text().split())
    assert "search again" in text and "only the first call" in text


# -- names: K0 and the probe ---------------------------------------------------------------------


def test_names_and_paths(tmp_path):
    fams = ("F1", "F2")
    assert W.label(fams, 1, MIX, "low") == "F1F2-firstmove-seed1-low"
    assert W.capture_path(tmp_path, False, fams, 1, MIX, "low").name == \
        "warmup-F1F2-firstmove-seed1-low.txt"
    assert W.out_dir(tmp_path, False, fams, 1, MIX, "low") == \
        tmp_path / "outputs/warmup/F1F2-firstmove-seed1-low"
    meta = {"kind": "warmup", "dose": "5", "families": "F1,F2", "mix": MIX, "tag": "low"}
    name, desc = M.warmup_names(meta, "ab" * 32)
    assert name == "warmup-firstmove-low-5" and "firstmove mix" in desc
    assert M.warmup_families(meta) == ("F1", "F2")
    assert M.capture_name("Qwen/Qwen2.5-1.5B-Instruct", False, name, idkeyed=True) == \
        "k0-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-5-idkeyed"
    from tinytools import askprobe as A

    assert A.capture_name("Qwen/Qwen2.5-1.5B-Instruct", False, name) == \
        "probe-after-search-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-5-idkeyed"
    assert M.mix_of_name("k0-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-5-idkeyed-"
                         "episodes.jsonl") == MIX
    ep = W.episodes_path(tmp_path, False, fams, 1, 5, MIX, "low")
    assert ep.name == "warmup-F1F2-firstmove-seed1-low-dose5-episodes.jsonl"
    assert M.mix_of_file(ep) == MIX


def test_crossed_note_says_first_move(tmp_path, monkeypatch):
    from tinytools.report import STRICT_ENV, Report

    monkeypatch.setenv(STRICT_ENV, "1")
    items = I.k0_tasks()
    oks = [True] * len(items)
    rep = Report("width", out=tmp_path / "w.txt")
    M.report_crossed(rep, {"greedy": (items, oks)}, ("F1", "F2"), M.shows_failure(MIX),
                     False, M.first_move_only(MIX))
    rep.close()
    text = " ".join((tmp_path / "w.txt").read_text().split())
    assert "the warm-up never shows one" in text and "only the first call" in text
    assert "trained in no family" in text and "retry episodes show it" not in text
