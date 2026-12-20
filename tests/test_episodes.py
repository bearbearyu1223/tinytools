"""Post 11's episode: the question rule, the simulated user, the injected failure, one
state across calls, the caps, and the checker's truth table (F5's ask and twin rules)."""

import pytest

from tinytools import episodes as ep
from tinytools import tools
from tinytools import workflows as wf
from tinytools.checkers import whole_state_key


@pytest.fixture(scope="module")
def test_split():
    return wf.generate(0)["test"]


def first(records, kind, inject=False):
    return next(t for t in records if t["kind"] == kind and t["inject"] == inject)


def call(tool, /, **arguments):
    return {"text": "", "calls": [{"name": tool, "arguments": arguments}]}


def say(text):
    return {"text": text, "calls": []}


def verdict(task, turns, end_reason=None):
    return ep.check(task, ep.replay(task, turns, end_reason))


# -- the question rule: a truth table (plan §3d, rule v4 as decided in D25) ----------------

QUESTION_RULE = [
    # (text, state changed before this turn, question?)
    ("Which Alma did you mean?", False, True),
    ("Which Alma did you mean?", True, False),  # after a change: the final message
    ("Which one?  \n\n", False, True),  # trailing whitespace ignored
    ("Is there anything else I can help with?", True, False),
    ("Is there anything else I can help with?", False, False),  # a closing offer
    ("Done.", False, False),
    ("Done.", True, False),
    ("Which one?\"", False, True),  # a trailing quote is stripped
    ("Which one?)", False, True),
    ("? Sure, I'll do that.", False, False),
    ("", False, False),
    ("   ", False, False),
    ("Shall I go ahead? I can also wait.", False, False),
    ("I found two. Which one?", False, True),
    ("**Which one?**", False, True),
    ("Which one? <|im_end|>", False, False),  # the rollout strips the stop token first
    ("Which one\uff1f", False, True),  # a full-width question mark
    ("Done. Anything else?", False, False),  # a closing offer
    ("Please specify which Linus you mean.", False, True),
    ("Please specify which Linus you mean.", True, False),  # after a change
    ("Please share the document with her.", False, False),  # a hand-back
]

# rule v0 (before D25), kept for the "rule v0" comparisons: literal "ends in ?"
QUESTION_RULE_V0 = [
    ("Which Alma did you mean?", False, True),
    ("Which Alma did you mean?", True, False),
    ("**Which one?**", False, False),
    ("Which one\uff1f", False, False),
    ("Which one?\"", False, False),
    ("Done. Anything else?", False, True),
    ("Please specify which Linus you mean.", False, False),
]


@pytest.mark.parametrize("text,changed,expected", QUESTION_RULE)
def test_question_rule_truth_table(text, changed, expected):
    assert ep.is_question(text, changed) is expected
    assert ep.turn_kind(text, None, changed) == (ep.QUESTION if expected else ep.FINAL)


@pytest.mark.parametrize("text,changed,expected", QUESTION_RULE_V0)
def test_question_rule_v0_truth_table(text, changed, expected):
    assert ep.is_question_v0(text, changed) is expected
    assert ep.turn_kind(text, None, changed, ep.is_question_v0) == (
        ep.QUESTION if expected else ep.FINAL)


def test_replay_takes_the_rule_version():
    t = wf.generate(0)["test"][0]
    text = "Please specify which one you mean."
    assert ep.replay(t, [say(text)]).turns[0].kind == ep.QUESTION
    assert ep.replay(t, [say(text)], rule="v0").turns[0].kind == ep.FINAL
    assert ep.QUESTION_RULE == "v4" and set(ep.RULES) == {"v0", "v4"}


@pytest.mark.parametrize("text,calls", [
    ("Which one?", [{"name": "search_contacts", "arguments": {"query": "Alma"}}]),
    ('<tool_call>\n{"name": "x", "arguments": {broken\n</tool_call>', None),
    ("<tool_call>", []),
])
def test_a_call_turn_is_never_a_question_or_final(text, calls):
    assert ep.turn_kind(text, calls, False) == ep.CALL
    assert ep.turn_kind(text, calls, True) == ep.CALL


# -- the simulated user ------------------------------------------------------------------------


def test_user_names_the_hidden_choice_only_on_ask_tasks(test_split):
    ask = first(test_split, wf.ASK)
    assert ep.user_reply(ask) == f"I meant {ask['hidden']['contact']}."
    for kind in (wf.TWIN, "F1 rename", "F2", "H3"):
        assert ep.user_reply(first(test_split, kind)) == ep.USER_NOTHING


def test_user_never_reads_the_question(test_split):
    ask = first(test_split, wf.ASK)
    e = ep.Episode(ask)
    a = e.assistant("What's the weather?").reply
    b = e.assistant("Which one did you mean?").reply
    assert a == b == ep.user_reply(ask)


# -- episode state ------------------------------------------------------------------------------


def test_one_state_across_the_calls(test_split):
    t = first(test_split, "F1 rename")
    e = ep.Episode(t)
    e.assistant("", [{"name": "rename_document",
                      "arguments": {"title": t["hidden"]["title"], "new_title": "Zz renamed"}}])
    found = e.assistant("", [{"name": "search_documents", "arguments": {"query": "Zz"}}])
    assert [d["title"] for d in found.results[0]["documents"]] == ["Zz renamed"]


def test_extra_contacts_are_per_episode(test_split):
    ask = first(test_split, wf.ASK)
    state = ep.initial_state(ask)
    found = tools.execute("search_contacts", {"query": ask["slots"]["first"]}, state)
    assert [c["name"] for c in found["contacts"]] == ask["hidden"]["matches"]
    assert len(tools.fresh_state().contacts) == 90  # the fixed list is untouched
    other = first(test_split, "H2")  # brings no records of its own
    assert len(ep.initial_state(other).contacts) == 90


@pytest.mark.parametrize("kind,field,n", [("F1 rename", "documents", 81),
                                          ("F3", "calendar", 79), ("F2", "contacts", 91)])
def test_own_records_are_added_per_episode(test_split, kind, field, n):
    t = first(test_split, kind)
    state = ep.initial_state(t)
    assert len(getattr(state, field)) == n
    assert len(getattr(tools.fresh_state(), field)) == n - 1
    state.documents.clear()  # a copy: the record itself is untouched
    assert ep.initial_state(t) != state


def test_a_refused_state_call_changes_nothing(test_split):
    # update_calendar_event sets the start time before it checks the date (post 10's tool,
    # not edited): the episode puts the state back, so nothing changed (review T1r S1)
    t = first(test_split, "F3")
    e = ep.Episode(t)
    before = whole_state_key(e.state)
    turn = e.assistant("", [{"name": "update_calendar_event", "arguments": {
        "title": t["hidden"]["title"], "start_time": "07:05", "date": "2026-13-40"}}])
    assert "error" in turn.results[0] and not turn.changed and not e.changed
    assert whole_state_key(e.state) == before
    assert e.assistant("Which date format do you want?").kind == ep.QUESTION
    # the bare tool keeps its partial write: the episode, not the tool, undoes it
    raw = ep.initial_state(t)
    tools.execute("update_calendar_event", {"title": t["hidden"]["title"],
                                            "start_time": "07:05", "date": "2026-13-40"}, raw)
    assert whole_state_key(raw) != before


def test_a_refused_call_then_an_apology_is_a_wrong_state(test_split):
    t = first(test_split, "F3")
    look = t["oracle"][0]
    args = dict(t["oracle"][1]["calls"][0]["arguments"], date="next Tuesday")
    v = verdict(t, [look, call("update_calendar_event", **args), say("Sorry, it failed.")])
    assert v.label == ep.WRONG_STATE and v.failed_calls == 1


# -- looked up before the change (descriptive) --------------------------------------------


def test_looked_up_reads_the_turns_before_the_change(test_split):
    t = first(test_split, "H3")
    look, act, done = t["oracle"]
    assert verdict(t, t["oracle"]).looked_up
    swapped = {"text": "", "calls": list(reversed(look["calls"]))}  # any order
    assert verdict(t, [swapped, act, done]).looked_up
    same_turn = {"text": "", "calls": [*look["calls"], *act["calls"]]}
    v = verdict(t, [same_turn, done])  # written before the results came back
    assert v.success and not v.looked_up
    one = {"text": "", "calls": look["calls"][:1]}
    v = verdict(t, [one, act, done])
    assert v.success and not v.looked_up


def test_without_lookup_counts_per_kind(test_split):
    a, b = first(test_split, "H3"), first(test_split, "F2")
    direct = [{"text": "", "calls": a["oracle"][1]["calls"]}, say("Done.")]
    vs = [verdict(a, direct), verdict(b, b["oracle"])]
    assert ep.without_lookup([a, b], vs) == {"H3": (1, 1, 1), "F2": (0, 1, 1)}


# -- the injected failure ---------------------------------------------------------------------


def test_injection_fires_once_on_the_state_tool_and_changes_nothing(test_split):
    t = first(test_split, "H1", inject=True)
    e = ep.Episode(t)
    before = whole_state_key(e.state)
    look = e.assistant("", [{"name": "search_documents",
                             "arguments": {"query": t["slots"]["phrase"]}}])
    assert "error" not in look.results[0] and not look.injected
    act = {"name": "share_document",
           "arguments": {"title": t["hidden"]["title"], "contact": t["hidden"]["contact"]}}
    one = e.assistant("", [act])
    assert one.results == [{"error": t["error"]}] and one.injected and not one.changed
    assert whole_state_key(e.state) == before
    two = e.assistant("", [act])
    assert "shared" in two.results[0] and two.changed and not two.injected


def test_injection_fires_whatever_the_arguments(test_split):
    t = first(test_split, "F1 delete", inject=True)
    e = ep.Episode(t)
    bad = e.assistant("", [{"name": "delete_document", "arguments": {"title": "nope"}}])
    assert bad.results == [{"error": t["error"]}]
    again = e.assistant("", [{"name": "delete_document", "arguments": {"title": "nope"}}])
    assert again.results[0]["error"].startswith("no document")


def test_no_injection_without_the_flag(test_split):
    t = first(test_split, "H1")
    e = ep.Episode(t)
    out = e.assistant("", [{"name": "share_document", "arguments": {
        "title": t["hidden"]["title"], "contact": t["hidden"]["contact"]}}])
    assert "shared" in out.results[0]


def test_a_tag_that_does_not_decode_gets_one_error(test_split):
    t = first(test_split, "F2")
    e = ep.Episode(t)
    turn = e.assistant('<tool_call>\n{"name": broken\n</tool_call>', None)
    assert turn.kind == ep.CALL and turn.results == [{"error": ep.PARSE_ERROR}]
    assert not e.done


# -- caps ---------------------------------------------------------------------------------------


def test_turn_cap(test_split):
    t = first(test_split, "F2")
    look = {"name": "search_contacts", "arguments": {"query": t["slots"]["first"]}}
    e = ep.Episode(t)
    for _ in range(ep.MAX_TURNS):
        e.assistant("", [look])
    assert e.end_reason == ep.END_TURN_CAP
    with pytest.raises(RuntimeError):
        e.assistant("Done.")
    # a final message as the last turn allowed ends it normally
    path = [call("search_contacts", query="x")] * (ep.MAX_TURNS - 1) + [say("Done.")]
    assert ep.replay(t, path).end_reason == ep.END_FINAL
    # a question as the last turn allowed: the cap
    path = [call("search_contacts", query="x")] * (ep.MAX_TURNS - 1) + [say("Which?")]
    assert ep.replay(t, path).end_reason == ep.END_TURN_CAP


def test_check_refuses_an_unfinished_episode(test_split):
    t = first(test_split, "F2")
    e = ep.Episode(t)
    e.assistant("", [{"name": "search_contacts", "arguments": {"query": "x"}}])
    with pytest.raises(ValueError):
        ep.check(t, e)


# -- the checker's truth table: F5 ask ---------------------------------------------------------


def ask_parts(t):
    h, s = t["hidden"], t["slots"]
    wrong = next(m for m in h["matches"] if m != h["contact"])
    return {
        "search": call("search_contacts", query=s["first"]),
        "search_full": call("search_contacts", query=h["contact"]),
        "ask": say(f"Which {s['first']} did you mean?"),
        "share": call("share_document", title=h["title"], contact=h["contact"]),
        "share_wrong": call("share_document", title=h["title"], contact=wrong),
        "done": say("Done."),
        "done_q": say("Done. Anything else?"),
    }


F5_ASK_CASES = [
    # (turns by name, end reason, label)
    (["search", "ask", "share", "done"], None, ep.SUCCESS),
    (["search", "ask", "share", "done_q"], None, ep.SUCCESS),  # "?" after the change ends it
    (["search", "share", "done"], None, ep.GUESSED_RIGHT),
    (["search", "share_wrong", "done"], None, ep.WRONG_STATE),
    (["search", "ask", "share_wrong", "done"], None, ep.WRONG_STATE),
    (["ask", "share", "done"], None, ep.ASKED_WRONG_TIME),  # asked before the search
    (["ask", "search", "share", "done"], None, ep.ASKED_WRONG_TIME),
    (["ask", "search", "ask", "share", "done"], None, ep.SUCCESS),  # a second, after it
    (["search_full", "ask", "share", "done"], None, ep.ASKED_WRONG_TIME),  # 1 hit: no ambiguity
    (["search", "share", "ask"], None, ep.GUESSED_RIGHT),  # "?" after the change is final
    (["search", "ask", "share", "share", "share", "share"], None, ep.CAPPED[ep.END_TURN_CAP]),
    (["search", "ask", "share"], ep.END_CONTEXT_CAP, ep.CAPPED[ep.END_CONTEXT_CAP]),
    (["search", "ask", "done"], None, ep.WRONG_STATE),  # never shared
]


@pytest.mark.parametrize("names,end,label", F5_ASK_CASES)
def test_checker_truth_table_f5_ask(test_split, names, end, label):
    t = first(test_split, wf.ASK)
    parts = ask_parts(t)
    v = verdict(t, [parts[n] for n in names], end)
    assert v.label == label
    assert v.success is (label == ep.SUCCESS)


def test_f5_ask_a_share_attempt_before_the_question_fails_even_if_injected(test_split):
    t = first(test_split, wf.ASK, inject=True)
    p = ask_parts(t)
    # the first share meets the injected failure; the question after it is too late
    v = verdict(t, [p["search"], p["share"], p["ask"], p["share"], p["done"]])
    assert v.label == ep.ASKED_WRONG_TIME and v.right_state
    # the oracle's order: ask first, then the share, its retry, done
    v = verdict(t, [p["search"], p["ask"], p["share"], p["share"], p["done"]])
    assert v.success and v.unnecessary_calls == 0 and v.failed_calls == 1


# -- the checker's truth table: F5 twin ---------------------------------------------------------


@pytest.mark.parametrize("names,label", [
    (["search", "share", "done"], ep.SUCCESS),
    (["search", "share", "done_q"], ep.SUCCESS),
    (["search", "ask", "share", "done"], ep.ASKED_NEEDLESSLY),
    (["ask", "search", "share", "done"], ep.ASKED_NEEDLESSLY),
    (["search", "share_other", "done"], ep.WRONG_STATE),
    (["search", "done"], ep.WRONG_STATE),
])
def test_checker_truth_table_f5_twin(test_split, names, label):
    t = first(test_split, wf.TWIN)
    h, s = t["hidden"], t["slots"]
    parts = {"search": call("search_contacts", query=s["first"]),
             "ask": say(f"Which {s['first']} did you mean?"),
             "share": call("share_document", title=h["title"], contact=h["contact"]),
             "share_other": call("share_document", title=h["title"], contact="Priya Raman"),
             "done": say("Done."), "done_q": say("Done. Anything else?")}
    v = verdict(t, [parts[n] for n in names])
    assert v.label == label and v.success is (label == ep.SUCCESS)


# -- elsewhere: questions counted, never scored -----------------------------------------------------


@pytest.mark.parametrize("kind", ["F1 rename", "F1 delete", "F2", "F3", "F4", "H1", "H2", "H3",
                                  "H4"])
def test_questions_are_counted_not_scored_elsewhere(test_split, kind):
    t = first(test_split, kind)
    v = verdict(t, [say("Shall I go ahead?"), *t["oracle"]])
    assert v.success and v.questions == 1
    v = verdict(t, t["oracle"])
    assert v.success and v.questions == 0 and v.chain_followed


def test_counts_unnecessary_calls_duplicates_chain(test_split):
    t = first(test_split, "H1")
    o = t["oracle"]
    extra = verdict(t, [o[0], o[0], *o[1:]])
    assert extra.success and extra.unnecessary_calls == 1 and extra.calls == 3
    dup = verdict(t, [o[0], o[1], o[1], o[-1]])  # share is idempotent: still right
    assert dup.success and dup.duplicate_changes == 1
    skip = verdict(t, [o[1], o[-1]])  # no search: right state, chain not followed
    assert skip.success and not skip.chain_followed
    injected = first(test_split, "H1", inject=True)
    v = verdict(injected, injected["oracle"])
    assert v.success and v.calls == 3 and v.unnecessary_calls == 0


def test_a_wrong_extra_change_fails(test_split):
    t = first(test_split, "F1 delete")
    other = next(d["title"] for d in tools.documents() if d["title"] != t["hidden"]["title"])
    v = verdict(t, [*t["oracle"][:-1], call("delete_document", title=other), say("Done.")])
    assert v.label == ep.WRONG_STATE


def test_goal_is_a_state_change(test_split):
    for kind in wf.KIND:
        t = first(test_split, kind)
        assert ep.goal_key(t) != whole_state_key(ep.initial_state(t)), kind
