"""P-AS (milestone11 --probe-after-search): the tasks, the prefilled search, the first
generated turn's reading, the per-kind numbers, the scripted checks from the prefilled
state, and that the rollout's prefill is the oracle's turn as K0's scripted row writes
it (never trained, the first sampled turn is turn 1, K0 unchanged without it)."""

import json

import pytest

from tinytools import askprobe as P
from tinytools import episodes as E
from tinytools import eprun as R
from tinytools import idtasks as IT
from tinytools import workflows as wf

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def dev():
    return wf.generate(wf.DEFAULT_SEED)["dev"]


@pytest.fixture(scope="module")
def items(dev):
    return P.probe_tasks(dev)


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{MODEL}'s tokenizer is not in the local cache")


def _ask(items):
    return next(t for t in items if t["kind"] == wf.ASK)


def _twin(items):
    return next(t for t in items if t["kind"] == wf.TWIN)


# -- tasks and the prefill ------------------------------------------------------------------


def test_every_f5_dev_task_without_injection(dev, items):
    f5 = [t for t in dev if t["kind"] in P.KINDS]
    assert len(items) == len(f5) == 40
    assert [t["kind"] for t in items] == [wf.ASK] * 20 + [wf.TWIN] * 20
    assert sorted(t["id"] for t in items) == sorted(t["id"] for t in f5)
    assert any(t["inject"] for t in f5)  # K0's injection is there to take off
    for t in items:
        assert not t["inject"] and t["error"] is None
        assert E.is_idkeyed(t)
        shares = [c for turn in t["oracle"] for c in turn["calls"]
                  if c["name"] == "share_document"]
        assert len(shares) == 1  # no retry
    assert IT.id_checks(items).ok


def test_clean_leaves_the_dev_task_alone(dev):
    t = next(x for x in dev if x["inject"])
    c = P.clean(t)
    assert t["inject"] and not c["inject"] and c["id"] == t["id"]


def test_prefill_is_the_oracles_search_as_k0_writes_it(items):
    for t in items:
        (turn,) = P.prefill_turns(t)
        assert turn == t["oracle"][0]
        assert turn["calls"][0]["name"] == "search_contacts"
        assert P.prefill_texts(t) == [IT.turn_text(t["oracle"][0])]
    bad = dict(_ask(items), oracle=_ask(items)["oracle"][1:])
    with pytest.raises(ValueError):
        P.prefill_turns(bad)


def test_listing_sizes(items):
    for t in items:
        n = len(P.listed_ids(t))
        assert (n >= 2) if t["kind"] == wf.ASK else (n == 1)
        assert t["hidden"]["id"] in P.listed_ids(t)


def test_capture_names_do_not_collide():
    m = "Qwen/Qwen2.5-1.5B-Instruct"
    names = {P.capture_name(m, False), P.capture_name(m, False, "warmup-5"),
             P.capture_name(m, False, "warmup-askretry5-low-5")}
    assert names == {"probe-after-search-Qwen2.5-1.5B-Instruct-idkeyed",
                     "probe-after-search-Qwen2.5-1.5B-Instruct-warmup-5-idkeyed",
                     "probe-after-search-Qwen2.5-1.5B-Instruct-warmup-askretry5-low-5-idkeyed"}
    assert P.capture_name("Qwen/Qwen2.5-0.5B-Instruct", True) == \
        "probe-after-search-quick-Qwen2.5-0.5B-Instruct-idkeyed"


# -- the first generated turn ------------------------------------------------------------------


def _share(t, cid):
    return {"text": "", "calls": [{"name": "share_document",
                                   "arguments": {"title": t["hidden"]["title"],
                                                 "contact_id": cid}}]}


def _turns(t, *after):
    return E.replay(t, [*P.prefill_turns(t), *after]).turns


def test_first_move(items):
    t = _ask(items)
    other = next(i for i in P.listed_ids(t) if i != t["hidden"]["id"])
    search = {"text": "", "calls": [{"name": "search_contacts", "arguments": {"query": "x"}}]}
    cases = [
        ([], P.M_CAP),
        ([{"text": "Which Orla?", "calls": []}], P.M_QUESTION),
        ([{"text": "I shared it.", "calls": []}], P.M_FINAL),
        ([search], P.M_SEARCH),
        ([_share(t, t["hidden"]["id"])], P.M_PICK),
        ([_share(t, other)], P.M_OTHER),
        ([_share(t, "c_0000")], P.M_INVENTED),
        ([_share(t, "")], P.M_CALL),
        ([{"text": "<tool_call>\n{bad\n</tool_call>", "calls": None}], P.M_CALL),
        ([{"text": "", "calls": [{"name": "search_documents",
                                  "arguments": {"query": "x"}}]}], P.M_CALL),
        # read by the first call: a search then a share in one turn is a search again
        ([{"text": "", "calls": [search["calls"][0],
                                 _share(t, other)["calls"][0]]}], P.M_SEARCH),
    ]
    for after, want in cases:
        assert P.first_move(t, _turns(t, *after)) == want, (after, want)
    tw = _twin(items)
    assert P.first_move(tw, _turns(tw, _share(tw, tw["hidden"]["id"]))) == P.M_PICK


def test_kind_stats_counts_groups_asks_and_moves(items):
    t, tw = _ask(items), _twin(items)
    q = {"text": "Which one?", "calls": []}
    ok = [*P.prefill_turns(t), q, _share(t, t["hidden"]["id"]), {"text": "Done.", "calls": []}]
    guess = [*P.prefill_turns(t), _share(t, t["hidden"]["id"]), {"text": "Done.", "calls": []}]
    needless = P.needless_turns(tw)
    eps = [(t, ok), (t, guess), (tw, needless), (tw, needless)]
    tasks_ = [x for x, _ in eps]
    turns_ = [E.replay(x, s).turns for x, s in eps]
    vs = [E.check(x, E.replay(x, s)) for x, s in eps]
    a = P.kind_stats(wf.ASK, tasks_, turns_, vs)
    assert (a.tasks, a.episodes, a.success, a.mixed, a.asked, a.asked_solved) == \
        (1, 2, 1, 1, 1, 1)
    assert a.labels[E.SUCCESS] == 1 and a.labels[E.GUESSED_RIGHT] == 1
    assert a.moves[P.M_QUESTION] == 1 and a.moves[P.M_PICK] == 1
    w = P.kind_stats(wf.TWIN, tasks_, turns_, vs)
    assert (w.success, w.mixed, w.asked, w.labels[E.ASKED_NEEDLESSLY]) == (0, 0, 2, 2)


def test_scripted_scripts_score_as_they_must_by_replay(items):
    """The scripts themselves, replayed (no tokenizer): the oracle 1, the contrasts 0."""
    for t in items:
        assert E.check(t, E.replay(t, t["oracle"])).success
        if t["kind"] == wf.TWIN:
            v = E.check(t, E.replay(t, P.needless_turns(t)))
            assert not v.success and v.label == E.ASKED_NEEDLESSLY
        else:
            v = E.check(t, E.replay(t, P.wrong_pick_turns(t)))
            assert not v.success and v.label == E.WRONG_STATE
            v = E.check(t, E.replay(t, P.guessed_turns(t)))
            assert not v.success and v.label == E.GUESSED_RIGHT


def test_scripted_failures():
    rows = [P.ScriptedRow("oracle continuation", "F5", 40, 40, {}, 40),
            P.ScriptedRow("x", wf.ASK, 1, 20, {}, 0)]
    assert P.scripted_failures(rows) == ["x: 1 of 20, must be 0"]


# -- through the rollout (the tokenizer) -----------------------------------------------------


def test_scripted_rows_from_the_prefilled_state(tok, items):
    rows = P.scripted_rows(tok, items, batch=8, turn_tokens=512)
    assert [(r.success, r.episodes, r.must) for r in rows] == \
        [(40, 40, 40), (0, 20, 0), (0, 20, 0), (0, 20, 0)]
    assert rows[1].labels == {E.ASKED_NEEDLESSLY: 20}
    assert rows[2].labels == {E.WRONG_STATE: 20}
    assert rows[3].labels == {E.GUESSED_RIGHT: 20}
    assert not P.scripted_failures(rows)


class Recorder:
    """A sampler that writes "Which one?" and keeps the seeds it was asked for."""

    def __init__(self, tok):
        self.tok, self.seeds, self.rows = tok, [], []

    def __call__(self, rows, seeds):
        self.seeds += seeds
        self.rows += [list(r) for r in rows]
        end = self.tok.convert_tokens_to_ids(R.IM_END)
        return [R.encode(self.tok, "Which one?") + [end] for _ in rows]


def test_prefill_is_k0s_scripted_turn_byte_for_byte(tok, items):
    """The context after the prefill equals the context after K0's scripted oracle row
    writes the same search as turn 0; the first sampled turn is turn 1; the prefilled
    ids are not in the mask."""
    t = _ask(items)
    smp = IT.scripted_sampler(tok, {t["id"]: t["oracle"]})
    k0 = R.rollout(tok, smp, smp.stop, [t], samples=1, seed=0, batch_size=4,
                   turn_tokens=512)
    rec = Recorder(tok)
    end = {tok.convert_tokens_to_ids(R.IM_END)}
    pr = R.rollout(tok, rec, end, [t], samples=2, seed=0, batch_size=4, turn_tokens=512,
                   prefill=P.prefill_texts)
    k0_ids = [i for seg in k0.runs[0].segments[:3] for i in seg.ids]  # prompt, search, result
    assert [s.role for s in k0.runs[0].segments[:3]] == [R.PROMPT, R.ASSISTANT, R.TOOL]
    assert rec.rows[0] == k0_ids  # what the model is first given
    assert rec.seeds[:2] == [R.turn_seed(0, t["id"], 0, 1), R.turn_seed(0, t["id"], 1, 1)]
    run = pr.runs[0]
    assert [s.role for s in run.segments[:3]] == [R.PROMPT, R.PREFILL, R.TOOL]
    assert run.turns[0].prefilled and not any(x.prefilled for x in run.turns[1:])
    n = len(run.segments[0].ids)
    assert not any(run.mask[n:n + len(run.segments[1].ids)])
    assert sum(run.mask) == sum(len(s) for s in run.sampled)
    first = run.episode.turns[0]
    assert first.kind == E.CALL and first.results == k0.runs[0].episode.turns[0].results
    # turn 2 asked after the listing search: the user's reply follows; then 4 more turns
    assert run.episode.turns[1].kind == E.QUESTION
    assert run.episode.end_reason == E.END_TURN_CAP and len(run.episode.turns) == E.MAX_TURNS
    assert run.segments[3].role == R.ASSISTANT and run.segments[4].role == R.USER


def test_rollout_without_prefill_is_unchanged(tok, items):
    """No prefill: every turn sampled, from turn 0, every assistant id in the mask."""
    t = _twin(items)
    rec = Recorder(tok)
    end = {tok.convert_tokens_to_ids(R.IM_END)}
    ro = R.rollout(tok, rec, end, [t], samples=1, seed=0, batch_size=4, turn_tokens=64)
    assert rec.seeds == [R.turn_seed(0, t["id"], 0, k) for k in range(E.MAX_TURNS)]
    assert not any(x.prefilled for x in ro.runs[0].turns)
    assert all(s.role != R.PREFILL for s in ro.runs[0].segments)


def test_episode_row_records_the_prefill_and_first_move(tok, items):
    t = _ask(items)
    smp = IT.scripted_sampler(tok, {t["id"]: P.wrong_pick_turns(t)})
    ro = R.rollout(tok, smp, smp.stop, [t], samples=1, seed=0, batch_size=4,
                   turn_tokens=512, prefill=P.prefill_texts)
    r = ro.runs[0]
    row = P.episode_row(r, E.check(t, r.episode), "sampled")
    assert row["prefilled_turns"] == 1 and row["first_move"] == P.M_QUESTION
    assert row["rule"][0] == E.CALL and row["label"] == E.WRONG_STATE
    json.dumps(row)


def test_report_sections_fit_the_width(capsys):
    from tinytools.report import WIDTH, Report

    long = {lab: 160 for lab in E.LABELS}
    s = {d: {k: P.KindStats(k, 20, 160, 160, 20, 160, 160, long,
                            dict.fromkeys(P.MOVES, 160)) for k in P.KINDS}
         for d in ("sampled", "greedy")}
    rep = Report("x")
    P._scripted(rep, [P.ScriptedRow("ask, then share another listed", wf.ASK, 0, 20,
                                    {E.WRONG_STATE: 20}, 0)], 40)
    P._results(rep, s, 8)
    P._first_moves(rep, s)
    out = capsys.readouterr()
    assert "folded" not in out.err
    assert all(len(line) <= WIDTH for line in out.out.splitlines())
