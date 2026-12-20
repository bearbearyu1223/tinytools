"""The "after a result" counts (idtasks.moves, move_counts; milestone11.report_moves and
--from-episodes on K0's and the P-AS probe's files): the first generated turn, the turn
after the first look-up's result, the turn after the first answered question, repeated
look-ups; on small hand-built episodes, a capped one and a prefilled probe one."""

import json

import pytest

from tinytools import askprobe as P
from tinytools import episodes as E
from tinytools import idtasks as IT
from tinytools import milestone11 as M
from tinytools import workflows as wf


@pytest.fixture(scope="module")
def items():
    return IT.k0_tasks()


@pytest.fixture(scope="module")
def probe_items():
    return P.probe_tasks(wf.generate(wf.DEFAULT_SEED)["dev"])


def _task(items, kind, inject=None):
    return next(t for t in items if t["kind"] == kind
                and (inject is None or bool(t["inject"]) == inject))


def _call(name, **args):
    return {"text": "", "calls": [{"name": name, "arguments": args}]}


def _text(s):
    return {"text": s, "calls": []}


Q, DONE = _text("Which one do you mean?"), _text("Done.")
BAD = {"text": "<tool_call>\n{bad\n</tool_call>", "calls": None}  # a block that didn't decode


def _moves(t, turns, prefilled=0, end=None):
    return IT.moves(t, E.replay(t, turns, end).turns, prefilled)


def _look(t, query="x"):
    """The chain's look-up for ``t`` with ``query`` (F3's takes a title)."""
    name = t["chain"][0]
    return _call(name, title=query) if name == "get_calendar_event" else _call(name, query=query)


def _act(t):
    return {"text": "", "calls": [IT._with_ids(t, [t["hidden"]["id"]])]}


def test_first_turn_every_category(items):
    f2, f3 = _task(items, "F2"), _task(items, "F3")
    cases = [
        (f2, [_look(f2), DONE], IT.F_CHAIN),
        (f3, [_look(f3), DONE], IT.F_CHAIN),  # F3's look-up is get_calendar_event
        (f3, [_call("search_contacts", query="x"), DONE], IT.F_SEARCH),
        (f2, [_call("search_documents", query="x"), DONE], IT.F_SEARCH),
        (f2, [_act(f2), DONE], IT.N_ACT),  # the act tool first: its own row, as after a result
        (f3, [_act(f3), DONE], IT.N_ACT),
        (f2, [_call("search_document", query="x"), DONE], IT.F_CALL),  # an invented name
        (f2, [_call("search_calendar", query="x"), DONE], IT.F_CALL),
        (f2, [BAD, DONE], IT.F_CALL),
        (f2, [{"text": "", "calls": [{"arguments": {"id": "c_1"}}]}, DONE], IT.F_CALL),
        (f2, [Q, DONE], IT.N_QUESTION),
        (f2, [DONE], IT.N_FINAL),
        (f2, [], IT.N_CAP),  # the first turn ran to a cap and was never taken
    ]
    for t, turns, want in cases:
        assert _moves(t, turns).first == want, (turns, want)
    # agrees with act_use's "search 1st" whenever the first turn is a call
    for t, turns, want in cases[:10]:
        ep = E.replay(t, turns).turns
        assert (want == IT.F_CHAIN) == IT.act_use(t, ep).first_is_search
    # but only the first generated turn counts: a question, then the search, is a
    # question here, while "search 1st" (the first call turn, whichever) says the search
    ep = E.replay(f2, [Q, _look(f2), DONE]).turns
    assert IT.moves(f2, ep).first == IT.N_QUESTION and IT.act_use(f2, ep).first_is_search


def test_after_the_first_lookup_result_every_category(items):
    t = _task(items, "F2")
    look = _look(t, "Hedda")
    cases = [
        ([look, _act(t), DONE], IT.N_ACT),
        ([look, look, DONE], IT.N_SAME),
        ([look, _look(t, "Hedda H"), DONE], IT.N_LOOKUP_OTHER),
        ([look, _call("search_documents", query="Hedda"), DONE], IT.N_LOOKUP_OTHER),
        ([look, _call("search_document", query="Hedda"), DONE], IT.N_CALL),
        ([look, BAD, DONE], IT.N_CALL),
        ([look, Q, DONE], IT.N_QUESTION),
        ([look, DONE], IT.N_FINAL),
        ([look], IT.N_CAP),  # the next turn ran to the token cap
        # the first look-up need not open the episode, nor head its turn
        ([Q, look, DONE], IT.N_FINAL),
        ([{"text": "", "calls": [_act(t)["calls"][0], look["calls"][0]]}, look, DONE],
         IT.N_SAME),
        # read by the next turn's first call: a look-up then the act is a look-up
        ([look, {"text": "", "calls": [look["calls"][0], _act(t)["calls"][0]]}], IT.N_SAME),
    ]
    for turns, want in cases:
        assert _moves(t, turns).after_result == want, (turns, want)
    # no look-up result at all: an invented look-up name or none
    assert _moves(t, [_call("search_document", query="x"), DONE]).after_result is None
    assert _moves(t, [_act(t), DONE]).after_result is None


def test_after_the_first_reply_every_category(items):
    t = _task(items, "F2")
    look = _look(t)
    cases = [
        ([Q, _act(t), DONE], IT.N_ACT),
        ([Q, look, DONE], IT.N_LOOKUP),
        ([look, Q, look, DONE], IT.N_LOOKUP),  # no same/other split after a reply
        ([Q, _call("set_reminder", text="x"), DONE], IT.N_CALL),
        ([Q, Q, DONE], IT.N_QUESTION),  # the first question decides
        ([Q, DONE], IT.N_FINAL),
        ([Q], IT.N_CAP),
    ]
    for turns, want in cases:
        assert _moves(t, turns).after_reply == want, (turns, want)
    assert _moves(t, [look, DONE]).after_reply is None


def test_a_capped_episode(items):
    """Six look-ups: the turn cap ends it, so nothing follows the last turn."""
    t = _task(items, "F2")
    turns = [_look(t, f"q{i}") for i in range(E.MAX_TURNS)] + [DONE]
    ep = E.replay(t, turns)
    assert ep.end_reason == E.END_TURN_CAP and len(ep.turns) == E.MAX_TURNS
    m = IT.moves(t, ep.turns)
    assert (m.first, m.after_result, m.second_lookup, m.identical_lookup) == \
        (IT.F_CHAIN, IT.N_LOOKUP_OTHER, True, False)
    # a question as the last turn the cap allowed: nothing after the reply
    ep = E.replay(t, [_look(t, f"q{i}") for i in range(E.MAX_TURNS - 1)] + [Q])
    assert ep.end_reason == E.END_TURN_CAP
    assert IT.moves(t, ep.turns).after_reply == IT.N_CAP
    # the context cap: the episode stops after the look-up
    assert _moves(t, [_look(t)], end=E.END_CONTEXT_CAP).after_result == IT.N_CAP


def test_repeated_lookups(items):
    t = _task(items, "F2")
    a, b = _look(t, "a"), _look(t, "b")
    assert (lambda m: (m.second_lookup, m.identical_lookup))(_moves(t, [a, DONE])) == \
        (False, False)
    assert (lambda m: (m.second_lookup, m.identical_lookup))(_moves(t, [a, b, DONE])) == \
        (True, False)
    assert (lambda m: (m.second_lookup, m.identical_lookup))(_moves(t, [a, b, a, DONE])) == \
        (True, True)
    two = {"text": "", "calls": [a["calls"][0], a["calls"][0]]}  # parallel, one turn
    assert _moves(t, [two, DONE]).identical_lookup
    # invented names aren't look-ups
    inv = _call("search_document", query="a")
    assert not _moves(t, [inv, inv, DONE]).second_lookup


def test_move_counts_split_clean_and_injected(items):
    clean, inj = _task(items, "F2", False), _task(items, "F2", True)
    eps = [(clean, [_look(clean), _look(clean), DONE]), (clean, [_look(clean), Q, DONE]),
           (inj, [_look(inj, "a"), _look(inj, "b"), DONE]), (inj, [DONE])]
    c = IT.move_counts([t for t, _ in eps], [E.replay(t, s).turns for t, s in eps])
    assert c.episodes == 4 and c.first[IT.F_CHAIN] == 3 and c.first[IT.N_FINAL] == 1
    assert c.got_result == 3 and sum(c.after_result.values()) == 3
    assert (c.after_result[IT.N_SAME], c.after_result[IT.N_LOOKUP_OTHER],
            c.after_result[IT.N_QUESTION]) == (1, 1, 1)
    assert c.got_reply == 1 and c.after_reply[IT.N_FINAL] == 1
    assert c.repeats == {"clean": (2, 1, 1), "injected": (2, 1, 0)}
    assert sum(c.first.values()) == c.episodes


def test_a_prefilled_probe_episode(probe_items):
    """The probe's search is prefilled: not the first turn, but the first look-up's
    result, and it counts toward repeats."""
    t = next(x for x in probe_items if x["kind"] == wf.ASK)
    pre = P.prefill_turns(t)
    search = pre[0]

    def m(*after):
        return _moves(t, [*pre, *after], P.PREFILLED)
    got = m(Q, search, DONE)
    assert got.first == IT.N_QUESTION and got.after_result == IT.N_QUESTION
    assert got.after_reply == IT.N_LOOKUP
    assert (got.second_lookup, got.identical_lookup) == (True, True)
    got = m(search, DONE)
    assert got.first == IT.F_CHAIN and got.after_result == IT.N_SAME
    share = {"text": "", "calls": [{"name": "share_document", "arguments": {
        "title": t["hidden"]["title"], "contact_id": t["hidden"]["id"]}}]}
    got = m(share, DONE)
    assert got.first == IT.N_ACT and got.after_result == IT.N_ACT
    assert not got.second_lookup
    got = m()  # no generated turn: the first turn is a cap, the result is still there
    assert got.first == IT.N_CAP and got.after_result == IT.N_CAP and got.after_reply is None
    # askprobe.first_move reads the same turn
    assert P.first_move(t, E.replay(t, [*pre, Q]).turns) == P.M_QUESTION


class FakeTurn:  # the text as the rollout saves it (run_split replays it)
    def __init__(self, text):
        self.text, self.tokens, self.stopped, self.stop = text, 0, True, None
        self.well_formed, self.observation_tokens = True, 0


def _runs(pairs):
    from tinytools import eprun as R

    out = []
    for t, turns in pairs:
        ep = E.replay(t, turns)
        texts = [IT.turn_text(x) if x["calls"] else x["text"] for x in turns[:len(ep.turns)]]
        out.append(R.EpisodeRun(t, 0, ep, [], [FakeTurn(x) for x in texts]))
    return out


def test_from_episodes_reads_a_probe_file(tmp_path, probe_items):
    from tinytools.report import WIDTH

    asks = [t for t in probe_items if t["kind"] == wf.ASK][:2]
    twin = next(t for t in probe_items if t["kind"] == wf.TWIN)
    pairs = [(asks[0], [*P.prefill_turns(asks[0]), Q, P.prefill_turns(asks[0])[0], DONE]),
             (asks[1], [*P.prefill_turns(asks[1]), DONE]),
             (twin, P.needless_turns(twin))]
    path = tmp_path / "probe-x-episodes.jsonl"
    with open(path, "w") as f:
        for r in _runs(pairs):
            f.write(json.dumps(P.episode_row(r, E.check(r.task, r.episode), "greedy")) + "\n")
    assert M.is_probe_file(path)
    assert M.run_split(tmp_path, path, ("F1", "F2")) == 0
    raw = (tmp_path / "probe-x-episodes-split.txt").read_text()
    assert all(len(x) <= WIDTH for x in raw.splitlines())
    assert "Success crossed" not in raw and "After the injected failure" not in raw
    rows = {x.split("  ")[1].strip(): x.split()[-3:] for x in raw.splitlines()
            if x.startswith("  ") and len(x.split()) >= 4 and x.split()[-1].isdigit()}
    assert rows["got a result"] == ["3", "2", "1"]  # every episode: the prefilled search
    assert rows["asked"] == ["2", "1", "1"]
    text = " ".join(raw.split())
    assert "the prefilled search's, so every episode has one" in text
    # run again: the same bytes, so no -after file
    M.run_split(tmp_path, path, ("F1", "F2"))
    assert not (tmp_path / "probe-x-episodes-after.txt").exists()


def test_from_episodes_on_k0_files(tmp_path, items):
    from tinytools import warmup as W
    from tinytools.report import WIDTH

    pairs = [(t, t["oracle"]) for t in items]
    cold = tmp_path / "k0-Model-idkeyed-episodes.jsonl"
    W.write_episodes(cold, _runs(pairs))
    assert not M.is_probe_file(cold) and not M.is_warmup_k0(cold.name)
    assert M.run_split(tmp_path, cold, ("F1", "F2")) == 0
    raw = (tmp_path / "k0-Model-idkeyed-episodes-split.txt").read_text()
    assert all(len(x) <= WIDTH for x in raw.splitlines())
    assert "Success crossed" not in raw and "none: no warm-up/unseen cross" in raw
    assert "After the injected failure" in raw and M.MOVES_SECTION in raw
    # the oracle: chain look-up first, then the act (F5 ask: the question first)
    head = next(x for x in raw.splitlines() if x.startswith("  greedy: after result"))
    assert head.split()[3:] == ["all", "F1", "ren", "F1", "del", "F2", "F3", "F4", "F5", "ask",
                                "F5", "twin"]
    acts = [x for x in raw.splitlines() if x.startswith("  the act tool")]
    assert acts[0].split()[3] == "0"  # the first turn: the oracle never acts first
    assert acts[1].split()[3] == str(sum(t["kind"] != wf.ASK for t in items))
    warm = tmp_path / "k0-M-warmup-5-episodes.jsonl"
    W.write_episodes(warm, _runs(pairs))
    assert M.is_warmup_k0(warm.name)
    split = tmp_path / (warm.name.removesuffix(".jsonl") + "-split.txt")
    split.write_text("an earlier capture\n")
    M.run_split(tmp_path, warm, ("F1", "F2"))
    assert split.read_text() == "an earlier capture\n"  # kept
    after = (tmp_path / (warm.name.removesuffix(".jsonl") + "-after.txt")).read_text()
    assert "Success crossed" in after and M.MOVES_SECTION in after


def test_report_moves_fits_at_k0_size(tmp_path, items):
    from tinytools.report import Report

    eps = [E.replay(t, t["oracle"]).turns for t in items]
    rep = Report("width", out=tmp_path / "w.txt")  # STRICT: a line over 74 raises
    M.report_moves(rep, {"sampled": (items * 8, eps * 8), "greedy": (items, eps)})
    rep.close()
    text = (tmp_path / "w.txt").read_text()
    assert "sampled: repeats" in text and "  400  " in text


def test_cold_or_warmup_from_the_file(tmp_path):
    from tinytools import warmup as W

    # a dose file: its metadata (dose 0 is the cold model), not its name
    assert not M.is_warmup_k0("warmup-F1F2-firstmove-seed1-low-dose0-episodes.jsonl")
    assert M.is_warmup_k0(tmp_path / "warmup-F1F2-seed1-dose4-episodes.jsonl")  # no meta
    assert W.episodes_meta(tmp_path / "warmup-F1F2-seed1-dose4-episodes.jsonl") is None
    # a K0 file: the adapter its capture's Setup records, over the name
    cap = ("x\n------\nSetup\n  model                              Qwen\n"
           "    trained                          {}\n")
    for name, trained, want in [
            ("k0-M-idkeyed", "no: the start as published", False),
            ("k0-M-warmup-5-idkeyed", "no: the start as published", False),
            ("k0-M-idkeyed", f"{M.WARMUP_TRAINED} F1, F2, dose 5 steps", True),
            ("k0-M-post9sft-idkeyed", "post 9's SFT adapter, main real-", False)]:
        (tmp_path / f"{name}.txt").write_text(cap.format(trained))
        ep = tmp_path / f"{name}-episodes.jsonl"
        assert M.capture_of(ep) == tmp_path / f"{name}.txt"
        assert M.is_warmup_k0(ep) == want, (name, trained)
    # no capture: the name
    assert M.is_warmup_k0(tmp_path / "k0-N-warmup-5-idkeyed-episodes.jsonl")
    assert not M.is_warmup_k0(tmp_path / "k0-N-idkeyed-episodes.jsonl")
    assert M.capture_trained("no setup here") is None


def test_report_body_drops_the_header():
    from tinytools.report import WIDTH

    rule = "-" * WIDTH
    a = "=" * WIDTH + "\ntitle\n" + "=" * WIDTH + "\ndevice : mps\n\n" + rule + "\nS\n  1\n"
    b = a.replace("device : mps", "device : cuda (H100)\ntorch : 2.13")
    assert a != b and M.report_body(a) == M.report_body(b)
    assert M.report_body(a.replace("  1", "  2")) != M.report_body(a)
    assert M.report_body("no sections") == "no sections"


def test_place_capture_never_touches_an_existing_capture(tmp_path):
    from tinytools.report import WIDTH

    rule = "-" * WIDTH

    def cap(head, body):
        return f"{head}\n\n{rule}\nS\n{rule}\n  {body}\n"

    split, after, new = (tmp_path / n for n in ("s.txt", "a.txt", "n.txt"))
    new.write_text(cap("mac", 1))
    assert M.place_capture(new, split, after) == (split, True) and not new.exists()
    new.write_text(cap("cuda", 1))  # same tables, another machine: nothing new
    assert M.place_capture(new, split, after) == (split, False) and not new.exists()
    assert split.read_text() == cap("mac", 1)
    new.write_text(cap("mac", 2))
    assert M.place_capture(new, split, after) == (after, True)
    new.write_text(cap("cuda", 2))  # the same as -after.txt
    assert M.place_capture(new, split, after) == (after, False)
    new.write_text(cap("mac", 1))  # the same as -split.txt: -after.txt stays
    assert M.place_capture(new, split, after) == (split, False) and after.exists()
    new.write_text(cap("mac", 3))  # both exist with other tables: neither is touched
    assert M.place_capture(new, split, after) == (None, False) and new.exists()
    assert split.read_text() == cap("mac", 1) and after.read_text() == cap("mac", 2)
