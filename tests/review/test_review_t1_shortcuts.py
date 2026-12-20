"""Review T1r (code-reviewer): look-ups the checker never requires.

Two policies that never read a tool result, scored by the T1 checker on the T1 test
split. Each fails here when it beats the plan's 10% no-look-up limit (critique M6), the
limit the capture reports as holding everywhere.

1. Mental arithmetic (F4, H4): the request states every number; compute the duration
   or start in the head and make the state-changing call directly.
2. Memorized look-ups (F1, F2, F3, H1, H3): every test document phrase, first name and
   event phrase occurs in train, and train's oracle paths write the whole title / full
   name / new start as assistant tokens (the tokens SFT trains on). A lookup table built
   from those calls only, then the state-changing call directly.

Kept as regression tests after the fixes (code-writer, 2026-12-06). B2 option (b)
replaced F4 and H4 (no calculator: F4 books a meeting with a contact named by first
name, H4 books one after a looked-up event), so ``_arith`` became ``_head``: every value
the request states, the contact as the request names them, no tool before the call.
B1 gave dev and test records of their own, so a phrase or name train never had falls
back to the request's own words (the table can't answer it).
"""

import pytest

from tinytools import workflows as W

SPLITS = W.generate()
TEST, TRAIN = SPLITS["test"], SPLITS["train"]


def _direct(t, call):
    turns = [W._turn(call)] * (2 if t["inject"] else 1)  # retry the injected failure
    return [*turns, W._say("Done.")]


def _rate(kind, turns_of):
    ts = [t for t in TEST if t["kind"] == kind]
    vs = W.score(ts, turns_of)
    return 100.0 * sum(v.success for v in vs) / len(ts)


def _head(t):
    s, h = t["slots"], t["hidden"]
    today = "2026-03-11"  # the clock's day: the event's day is in no request
    if t["kind"] == "F4":  # title, date, time and length are in the request
        return _direct(t, W._call("create_calendar_event", title=s["title"], date=h["date"],
                                  start_time=s["time"], duration_minutes=s["dur"],
                                  attendees=[s["first"]]))
    # H4: the request states the length and the gap, not when the event ends
    return _direct(t, W._call("create_calendar_event", title=s["title"], date=today,
                              start_time="10:00", duration_minutes=s["dur"],
                              attendees=[s["first"]]))


@pytest.mark.parametrize("kind", ["F4", "H4"])
def test_f4_and_h4_need_their_lookups(kind):
    # renamed in round 2 (was test_compute_kinds_need_the_calculator; no calculator now)
    rate = _rate(kind, _head)
    assert rate <= W.NO_LOOKUP_LIMIT, f"{kind}: {rate:.1f}% succeed from the request alone"


def _tables():
    doc, person, event = {}, {}, {}
    for t in TRAIN:
        act = next(c for p in t["oracle"] for c in p["calls"] if c["name"] == t["state_tool"])
        a, s = act["arguments"], t["slots"]
        if t["family"] == "F1":
            doc[s["phrase"]] = a["title"]
        elif t["kind"] == "F2":
            person[s["first"]] = a["name"]
        elif t["kind"] == "F3":
            old = W._minutes(a["start_time"]) - s["shift"]
            event[s["phrase"]] = (a["title"], old)
    return doc, person, event


DOC, PERSON, EVENT = _tables()


def _memo(t):
    s = t["slots"]
    k = t["kind"]
    doc = DOC.get(s.get("phrase"), s.get("phrase"))  # unknown: the request's words
    if k == "F1 rename":
        c = W._call("rename_document", title=doc, new_title=s["new"])
    elif k == "F1 delete":
        c = W._call("delete_document", title=doc)
    elif k == "F2":
        c = W._call("update_contact", name=PERSON.get(s["first"], s["first"]),
                    **{s["field"]: s["value"]})
    elif k == "F3":
        title, old = EVENT.get(s["phrase"], (s["phrase"], 600))
        c = W._call("update_calendar_event", title=title,
                    start_time=W._hhmm(old + s["shift"]))
    elif k == "H1":
        c = W._call("share_document", title=doc, contact=s["who"])
    else:  # H3: both look-ups replaced by train's tables
        c = W._call("share_document", title=doc, contact=PERSON.get(s["who"], s["who"]))
    return _direct(t, c)


@pytest.mark.parametrize("kind", ["F1 rename", "F1 delete", "F2", "F3", "H1", "H3"])
def test_test_lookups_are_not_answerable_from_train(kind):
    rate = _rate(kind, _memo)
    assert rate <= W.NO_LOOKUP_LIMIT, (
        f"{kind}: {rate:.1f}% succeed from a table of train's oracle calls, no look-up")
