"""Post 11's ID-keyed K0 tasks (T2b): K0's tasks with one variable changed, the oracle at
100% (by replay and through the rollout), no id leakage, the checker's truth table for each
family, the observation-use counts on hand-built episodes, and the generator checks under
ID keys."""

import copy
import json

import pytest

from tinytools import episodes as E
from tinytools import eprun as R
from tinytools import idtasks as I
from tinytools import idtools
from tinytools import milestone11 as M
from tinytools import workflows as wf

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def splits():
    return wf.generate(0)


@pytest.fixture(scope="module")
def items(splits):
    return [I.convert(t) for t in I.select(splits["dev"])]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{MODEL}'s tokenizer is not in the local cache")


def of(items, kind):
    return next(t for t in items if t["kind"] == kind)


def call(name, /, **args):
    return {"name": name, "arguments": args}


def turn(*calls, text=""):
    return {"text": text, "calls": list(calls)}


def say(text):
    return {"text": text, "calls": []}


def world(t):
    return E.initial_state(t)


# -- K0's tasks, one variable changed -----------------------------------------------------------


def test_the_tasks_are_k0s(splits, items):
    k0 = M.k0_tasks(splits["dev"])
    assert [t["id"] for t in items] == [t["id"] for t in k0]
    for a, b in zip(items, k0, strict=True):
        for key in ("request", "tools", "slots", "chain", "state_tool", "extra_contacts",
                    "extra_documents", "extra_events", "ask_needed", "kind"):
            assert a[key] == b[key], (a["id"], key)
        assert a["tool_set"] == idtools.IDKEYED
        assert (a["inject"], a["error"]) == (b["inject"], b["error"])  # K0's injection
        assert a["min_calls"] == b["min_calls"] == len(a["chain"]) + a["inject"]
        assert a["oracle_turns"] == b["oracle_turns"] == 3 + a["ask_needed"] + a["inject"]
    assert len(items) == 50 and {t["family"] for t in items} == set(wf.TRAIN_FAMILIES)


def test_hidden_id_is_the_targets_in_its_world(items):
    for t in items:
        assert I.target(t, world(t))["id"] == t["hidden"]["id"]
        assert t["hidden"]["old_id"] in ("c-091", "c-092", "c-093", "doc-101", "evt-101")


def test_same_world_for_every_sample(items):
    t = items[0]
    assert idtools.world_ids(world(t)) == idtools.world_ids(world(t))


def test_oracle_scores_100_percent_and_the_guess_0(items):
    assert all(v.success for v in wf.score(items, lambda t: t["oracle"]))
    assert not any(v.success for v in wf.score(items, I.guessed_id_turns))


def test_oracle_through_the_rollout_scores_100_percent(tok, items):
    smp = I.scripted_sampler(tok, {t["id"]: t["oracle"] for t in items})
    out = R.rollout(tok, smp, smp.stop, items, samples=2, seed=0, batch_size=16)
    assert len(out.runs) == 100
    assert all(E.check(r.task, r.episode).success for r in out.runs)
    assert all(len(r.turns) == r.task["oracle_turns"] for r in out.runs)


def test_prompt_lists_the_id_keyed_schemas_and_no_id(tok, items, splits):
    for t in items:
        p = R.prompt_text(tok, t)
        assert t["hidden"]["id"] not in p and t["hidden"]["id"][-4:] not in t["request"]
        assert '"oracle"' not in p and '"hidden"' not in p
        assert "returns it." in p or "returns them." in p  # an id parameter's docs
    k0 = M.k0_tasks(splits["dev"])[0]
    assert "returns it" not in R.prompt_text(tok, k0)  # K0's own prompts are untouched


# -- ids: no leakage, every world its own ---------------------------------------------------------


def test_id_checks_pass(items):
    c = I.id_checks(items)
    assert c.ok and c.leaks == 0 and c.distinct_worlds == 50 and c.constant_ids == 0


def test_id_checks_catch_a_leak(items):
    t = copy.deepcopy(items[0])
    t["request"] += f" (it's {t['hidden']['id']})"
    assert I.id_checks([t]).leaks == 1


def test_id_checks_catch_a_constant_world(items):
    a, b = copy.deepcopy(items[0]), copy.deepcopy(items[1])
    b["id_seed"] = a["id_seed"]  # two tasks drawing the same ids
    c = I.id_checks([a, b])
    assert c.constant_ids == c.fixed_records and not c.ok


def test_targets_are_not_guessable_from_other_tasks(items):
    ids = [t["hidden"]["id"] for t in items]
    assert len(set(ids)) == len(ids)


# -- the checker's truth table ---------------------------------------------------------------------


def other_id(t, table):
    st = world(t)
    rec = {"documents": st.documents, "contacts": st.contacts, "calendar": st.calendar}[table]
    return next(r["id"] for r in rec if r["id"] != t["hidden"]["id"])


TABLES = {"F1 rename": "documents", "F1 delete": "documents", "F2": "contacts",
          "F3": "calendar", "F4": "contacts", "F5 ask": "contacts", "F5 twin": "contacts"}


def with_act_ids(t, ids):
    path = copy.deepcopy(t["oracle"])
    k = idtools.ID_ARGS[t["state_tool"]]
    for p in path:
        for c in p["calls"]:
            if c["name"] == t["state_tool"]:
                c["arguments"][k] = ids if k == "attendee_ids" else ids[0]
    return path


def label(t, path, end=None):
    return E.check(t, E.replay(t, path, end)).label


@pytest.mark.parametrize("kind", list(TABLES))
def test_truth_table(items, kind):
    t = of(items, kind)
    assert label(t, t["oracle"]) == E.SUCCESS
    # another record's id, an unknown id, a name where the id goes: wrong final state
    for ids in ([other_id(t, TABLES[kind])], ["c_00000"], [t["hidden"]["old_id"]]):
        assert label(t, with_act_ids(t, ids)) == E.WRONG_STATE
    # the right change, then no final message: the turn cap
    assert label(t, t["oracle"][:-1], E.END_TURN_CAP) == E.CAPPED[E.END_TURN_CAP]
    # the right change and one more: wrong final state
    extra = turn(call("delete_contact", id=other_id(t, "contacts")))
    assert label(t, [*t["oracle"][:-1], extra, say("Done.")]) == E.WRONG_STATE


def test_truth_table_asking(items):
    ask, twin = of(items, "F5 ask"), of(items, "F5 twin")
    no_q = [p for p in ask["oracle"] if p["calls"] or p is ask["oracle"][-1]]
    assert label(ask, no_q) == E.GUESSED_RIGHT
    q = say("Which one did you mean?")
    assert label(twin, [twin["oracle"][0], q, *twin["oracle"][1:]]) == E.ASKED_NEEDLESSLY


def test_f4_wrong_attendee_and_extra_attendee(items):
    t = of(items, "F4")
    assert label(t, with_act_ids(t, [t["hidden"]["id"], other_id(t, "contacts")])) == \
        E.WRONG_STATE


# -- how the act call got its id -----------------------------------------------------------------


def use(t, path):
    return I.act_use(t, E.replay(t, path).turns)


def test_act_use_right_from_the_observation(items):
    for t in items:
        u = use(t, t["oracle"])
        assert u == I.ActUse(True, I.SHOWN_RIGHT), t["id"]


def test_act_use_invented_when_acting_first_or_in_the_search_turn(items):
    t = of(items, "F2")
    act = t["oracle"][1]["calls"][0]
    assert use(t, [turn(act), say("Done.")]) == I.ActUse(False, I.INVENTED)
    # the search and the act in one turn: the id was written before the result came back
    both = turn(t["oracle"][0]["calls"][0], act)
    assert use(t, [both, say("Done.")]) == I.ActUse(True, I.INVENTED)


def test_act_use_shown_but_another_records(items):
    t = of(items, "F5 ask")
    st = world(t)
    other = next(c["id"] for c in st.contacts
                 if c["name"] in t["hidden"]["matches"] and c["id"] != t["hidden"]["id"])
    path = with_act_ids(t, [other])
    assert use(t, path) == I.ActUse(True, I.SHOWN_WRONG)
    assert label(t, path) == E.WRONG_STATE


def test_act_use_no_id_and_no_act(items):
    t = of(items, "F1 delete")
    path = [t["oracle"][0], turn(call("delete_document", title=t["hidden"]["title"])),
            say("Done.")]
    assert use(t, path) == I.ActUse(True, I.NO_ID)
    assert use(t, [t["oracle"][0], say("Done.")]) == I.ActUse(True, I.NO_ACT)
    assert use(t, [say("Which one?"), say("ok")]).use == I.NO_ACT


def test_act_use_counts_only_what_was_shown():
    # an id past the 10-hit cap was never shown
    t = {"state_tool": "update_contact", "chain": ["search_contacts", "update_contact"],
         "hidden": {"id": "c_0011"}}
    hits = {"contacts": [{"id": f"c_{k:04d}"} for k in range(12)]}
    t1 = E.Turn(0, "", [call("search_contacts", query="x")], E.CALL, results=[hits])
    t2 = E.Turn(1, "", [call("update_contact", id="c_0011", team="A")], E.CALL,
                results=[{}])
    assert I.act_use(t, [t1, t2]).use == I.INVENTED
    t2.calls[0]["arguments"]["id"] = " c_0003 "
    assert I.act_use(t, [t1, t2]).use == I.SHOWN_WRONG


def test_id_use_and_given_ids():
    assert I.given_ids("create_calendar_event", {"attendee_ids": ["a", " "]}) == ["a"]
    assert I.given_ids("share_document", {"contact_id": "x"}) == ["x"]
    assert I.given_ids("update_contact", {"name": "x"}) is None
    assert I.given_ids("update_contact", "nonsense") is None
    assert I.id_use(None, set(), "a") == I.NO_ID
    assert I.id_use(["a", "b"], {"a"}, "a") == I.INVENTED
    assert I.id_use(["a", "b"], {"a", "b"}, "a") == I.SHOWN_WRONG
    assert I.id_use(["a"], {"a", "b"}, "a") == I.SHOWN_RIGHT


def test_turn_text_parses_back(items):
    for t in items:
        for p in t["oracle"]:
            calls, _ = R.parse_turn(I.turn_text(p))
            assert calls == p["calls"] or (not p["calls"] and calls == [])


# -- generator checks under ID keys ---------------------------------------------------------------


def test_shortcut_calls_put_a_name_where_the_id_goes(items):
    t = of(items, "F2")
    c = I.no_lookup_call(t)
    assert c["name"] == "update_contact" and c["arguments"]["id"] == t["slots"]["first"]
    t4 = of(items, "F4")
    assert I.no_lookup_call(t4)["arguments"]["attendee_ids"] == [t4["slots"]["first"]]
    t5 = of(items, "F5 twin")
    a = I.no_lookup_call(t5)["arguments"]
    assert a == {"title": t5["hidden"]["title"], "contact_id": t5["slots"]["first"]}


def test_memo_tables_hold_train_oracle_ids(splits):
    train = [I.convert(t) for t in splits["train"][:300] if t["kind"] in I.KINDS]
    m = I.memo_tables(train)
    t = next(x for x in train if x["kind"] == "F2")
    assert m.ids[t["slots"]["first"]].startswith("c_")
    call_ = I.memo_call(t, m)
    assert call_["arguments"]["id"] == m.ids[t["slots"]["first"]]


def test_generator_checks_pass_under_id_keys(splits):
    g = I.generator_checks(splits)
    assert g.ok, g.over()
    assert all(not c.seen_in_training and c.new_edges for c in g.chains)
    assert ("search_documents", "share_document") in {e for c in g.chains for e in c.new_edges}
    for table in (g.no_lookup, g.memorised):
        assert set(table) == {"test", "train"}
    json.dumps(g.over())


# -- injected failures, as K0's (T2br, the decision) -----------------------------------------


def test_k0d_changes_one_variable_against_k0(splits, items):
    """(T2br review) K0d injects a failure on exactly K0's tasks."""
    k0 = M.k0_tasks(splits["dev"], I.PER_FAMILY)
    assert [bool(t.get("inject")) for t in k0] == [bool(t.get("inject")) for t in items]
    from collections import Counter

    assert Counter(t["family"] for t in items if t["inject"]) == \
        {"F1": 5, "F2": 2, "F3": 2, "F4": 1, "F5": 4}


def _injected_turns(ep):
    return [(k, r["error"]) for k, t in enumerate(ep.turns) for r in t.results
            if t.injected and "error" in r]


def test_injection_fires_on_the_same_call_as_k0s(splits, items):
    k0 = {t["id"]: t for t in M.k0_tasks(splits["dev"], I.PER_FAMILY)}
    injected = [t for t in items if t["inject"]]
    assert len(injected) == 14
    for t in injected:
        a = E.replay(k0[t["id"]], k0[t["id"]]["oracle"])
        b = E.replay(t, t["oracle"])
        assert _injected_turns(a) == _injected_turns(b) != [], t["id"]
        assert [c["name"] for x in a.turns for c in x.calls or []] == \
            [c["name"] for x in b.turns for c in x.calls or []]
        # whatever its arguments: a first act with an invented id meets it too
        bad = E.replay(t, [turn(I._with_ids(t, ["c_00000"])), say("Done.")])
        assert bad.turns[0].injected and bad.turns[0].results[0] == {"error": t["error"]}


def test_injected_oracle_scores_and_reads_right(items):
    for t in (x for x in items if x["inject"]):
        acts = [p for p in t["oracle"] if any(c["name"] == t["state_tool"] for c in p["calls"])]
        assert len(acts) == 2
        v = E.check(t, E.replay(t, t["oracle"]))
        assert v.success and v.unnecessary_calls == 0
        assert use(t, t["oracle"]) == I.ActUse(True, I.SHOWN_RIGHT)


# -- T2br review tests, moved here -------------------------------------------------------------


def test_search_first_is_not_credited_past_an_unparsed_first_call(items):
    """act_use's "search 1st": a first turn whose only <tool_call> block didn't decode
    is the episode's first call, and it isn't the search."""
    t = of(items, "F2")
    look = t["oracle"][0]
    act = next(p for p in t["oracle"] if any(c["name"] == t["state_tool"] for c in p["calls"]))
    turns = [{"text": "<tool_call>\n{not json\n</tool_call>", "calls": [None]},
             copy.deepcopy(look), copy.deepcopy(act), {"text": "Done.", "calls": []}]
    ep = E.replay(t, turns)
    assert ep.turns[0].kind == E.CALL and ep.turns[0].results == [{"error": E.PARSE_ERROR}]
    assert I.act_use(t, ep.turns).first_is_search is False
    # a tag with nothing decoded at all (calls None) is a first call too
    ep = E.replay(t, [{"text": "<tool_call>", "calls": None}, copy.deepcopy(look),
                      copy.deepcopy(act), say("Done.")])
    assert I.act_use(t, ep.turns).first_is_search is False


def test_oracle_search_shows_the_target_id_and_act_use_reads_it_right(items):
    for t in items:
        u = I.act_use(t, E.replay(t, t["oracle"]).turns)
        assert u == I.ActUse(True, I.SHOWN_RIGHT), t["id"]


def test_only_the_target_id_scores(items):
    """The oracle path with the act call's id swapped for every other id of the right
    table never scores 1 (and never reaches the goal state)."""
    for t in items:
        st = E.initial_state(t)
        goal = E.goal_key(t)
        for r in getattr(st, TABLES[t["kind"]]):
            if r["id"] == t["hidden"]["id"]:
                continue
            v = E.check(t, E.replay(t, with_act_ids(t, [r["id"]])), goal)
            assert not v.success and not v.right_state, (t["id"], r["id"])


# -- K0e: --id-errors search ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def search_items(splits):
    return [I.convert(t, id_errors="search") for t in I.select(splits["dev"])]


def test_search_mode_records_differ_only_by_the_flag(items, search_items):
    for a, b in zip(items, search_items, strict=True):
        assert "id_errors" not in a  # plain: K0d's record, key for key
        assert {k: v for k, v in b.items() if k != "id_errors"} == a
        assert b["id_errors"] == "search"
    with pytest.raises(ValueError):
        I.convert(I.select(wf.generate(0)["dev"])[0], id_errors="loud")


def test_search_mode_oracle_and_build_checks(tok, search_items):
    assert all(v.success for v in wf.score(search_items, lambda t: t["oracle"]))
    assert I.id_checks(search_items).ok
    assert M.oracle_uses(search_items) == {(True, I.SHOWN_RIGHT): len(search_items)}
    smp = I.scripted_sampler(tok, {t["id"]: t["oracle"] for t in search_items})
    out = R.rollout(tok, smp, smp.stop, search_items, samples=1, seed=0, batch_size=16)
    assert all(E.check(r.task, r.episode).success for r in out.runs)


def test_search_mode_in_an_episode(search_items, items):
    for kind in ("F2", "F4", "F5 ask"):
        t = next(x for x in search_items if x["kind"] == kind and not x["inject"])
        bad = E.replay(t, [t["oracle"][0], turn(I._with_ids(t, ["Yasmin"])), say("Done.")])
        assert bad.turns[1].results == [
            {"error": "no contact has id 'Yasmin'; search_contacts returns contact ids"}]
        assert "search_documents" not in json.dumps([x.results for x in bad.turns])
    # the injected failure's text is K0's in either mode
    for t in (x for x in search_items if x["inject"]):
        ep = E.replay(t, t["oracle"])
        assert [r for x in ep.turns if x.injected for r in x.results] == [{"error": t["error"]}]
        assert t["error"] == E.ERROR_SEEN


def _replay_saved(task, row):
    """A saved episode's turns, run again through ``task``'s environment, under the
    question rule the row was written under (K0d's: rule v0, D25)."""
    ep = E.Episode(task, rule=M.row_rule(row))
    for t in row["turns"]:
        if ep.done or not t["stopped"]:
            break
        calls, _ = R.parse_turn(t["text"])
        ep.assistant(t["text"], calls if calls else None)
    return ep


def test_plain_mode_reproduces_k0ds_recorded_results_byte_for_byte(splits, items):
    """Every K0d episode (cold 1.5B), replayed through plain mode, gets the very results
    the capture recorded; search mode changes only unknown-id errors (by the suffix)."""
    path = M.Path(__file__).resolve().parents[1] / "outputs" / \
        "k0-Qwen2.5-1.5B-Instruct-idkeyed-episodes.jsonl"
    if not path.exists():
        pytest.skip("K0d's episodes are not in outputs/")
    by_id = {t["id"]: t for t in items}
    search = {t["id"]: I.convert(t, id_errors="search") for t in I.select(splits["dev"])}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 450
    changed = 0
    for row in rows:
        plain = _replay_saved(by_id[row["id"]], row)
        got = [[R.cap_result(x) for x in t.results] for t in plain.turns]
        assert json.dumps(got) == json.dumps(row["results"]), (row["id"], row["sample"])
        loud = _replay_saved(search[row["id"]], row)
        for a, b in zip(plain.turns, loud.turns, strict=True):
            for x, y in zip(a.results, b.results, strict=True):
                if x != y:
                    changed += 1
                    assert x["error"].startswith("no ") and " has id " in x["error"]
                    assert y["error"].startswith(x["error"] + "; ")
    assert changed > 0


# -- the shortcut rows as played (review round 2, faccef7d9) ---------------------------------

def _rates(tasks, name, memo=None):
    goal = wf.goals(tasks)
    turns = (lambda t: t["oracle"]) if name == "oracle" else \
        (lambda t: I.shortcut_turns(name, t, memo))
    return wf.success_by(tasks, wf.score(tasks, turns, goal))


def test_played_all_converts_every_task(splits):
    played = I.played_all(splits)
    assert {s: len(played[s]) for s in ("test", "dev", "train")} == \
        {s: len(splits[s]) for s in ("test", "dev", "train")}
    h1 = next(t for t in played["test"] if t["kind"] == "H1")
    assert "search_contacts" in h1["tools"] and h1["chain"] == list(I.H1_CHAIN)


def test_shortcut_rows_as_played_on_test_kinds(splits):
    # one task per kind keeps it quick; each row's verdict as the generator report reads it
    test = I.played_all(splits)["test"]
    one = [next(t for t in test if t["kind"] == k.name) for k in wf.KINDS]
    memo = I.memo_tables([I.convert(t) for t in splits["train"][:400]])
    assert all(a == b for a, b in _rates(one, "oracle").values())
    for name in (wf.NO_LOOKUP, wf.MEMORISED, wf.HEAD):
        assert all(a == 0 for a, _ in _rates(one, name, memo).values()), name
    never = _rates(one, wf.NEVER_ASK)
    assert never[wf.ASK] == (0, 1) and never["H1"] == (1, 1)
    always = _rates(one, wf.ALWAYS_ASK)
    assert always[wf.TWIN] == (0, 1) and always[wf.ASK] == (1, 1)


def test_never_ask_by_id_labels_as_by_name(splits):
    # sharing with the first match's id scores each ask task as sharing with the first
    # match's name did (guessed right exactly when the first match is the hidden one)
    gen = [t for t in splits["test"] if t["kind"] == wf.ASK][:20]
    by_name = [E.check(t, E.replay(t, wf.shortcut_turns(wf.NEVER_ASK, t))).label for t in gen]
    by_id = [E.check(c, E.replay(c, I.shortcut_turns(wf.NEVER_ASK, c))).label
             for c in (I.convert(t) for t in gen)]
    assert by_id == by_name and E.GUESSED_RIGHT in by_id


def test_head_call_as_played_is_no_lookup_without_a_stated_time(splits):
    test = I.played_all(splits)["test"]
    for t in test[:200]:
        assert I.head_call(t) == I.no_lookup_call(t)
