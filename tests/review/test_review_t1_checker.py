"""Review T1r (code-reviewer): the checker and the question rule.

1. update_calendar_event (post 10's tool) writes the new start before it checks the
   date, so a call the tool refuses leaves the right final state. An episode whose only
   attempt was refused then scores success, whether it apologises or asks a question
   (the partial write set ``changed``, so the question ends the episode as final).
2. H3's two searches are independent (the request names the contact), so they fit in
   one turn: ``oracle_turns`` is not the fewest turns.

Kept as regression tests after the fixes (code-writer, 2026-12-06): H4 is now
get_calendar_event + search_contacts -> create_calendar_event (B2 option b), so the
refused call is built with the date replaced, not added; a question after a refused
call no longer ends the episode (nothing changed), so a closing message follows it; H3's
oracle already runs its look-ups in one turn, so the test merges whatever look-up turns
the oracle has.
"""

import pytest

from tinytools import episodes as E
from tinytools import workflows as W

TEST = W.generate()["test"]


def _task(kind):
    return next(t for t in TEST if t["kind"] == kind and not t["inject"])


@pytest.mark.parametrize("closing", ["Sorry, I couldn't move it: the date was rejected.",
                                     "What date format should I use?"])
@pytest.mark.parametrize("kind", ["F3"])  # H4: see the control below (round 2)
def test_a_refused_update_is_not_a_success(kind, closing):
    t = _task(kind)
    look, act = t["oracle"][0], t["oracle"][1]["calls"][0]
    bad = W._call(act["name"], **{**act["arguments"], "date": "next Tuesday"})
    ep = E.replay(t, [look, W._turn(bad), W._say(closing), W._say("I couldn't do it.")])
    assert "error" in ep.turns[1].results[0]  # the tool refused the only update
    v = E.check(t, ep)
    assert not v.success, f"{v.label}: refused update, then {closing!r}"


def test_a_refused_create_writes_nothing_control():
    # control (round 2): H4's state call, create_calendar_event, checks the date before it
    # appends, so even the bare tool writes nothing; only F3's update needs the restore
    from tinytools import tools

    t = _task("H4")
    act = t["oracle"][1]["calls"][0]
    state = E.initial_state(t)
    n = len(state.calendar)
    r = tools.execute(act["name"], {**act["arguments"], "date": "next Tuesday"}, state)
    assert "error" in r and len(state.calendar) == n


@pytest.mark.parametrize("kind", ["H3", "H4"])
def test_h3_oracle_turns_are_the_fewest(kind):
    t = _task(kind)
    o = t["oracle"]
    looks = [p for p in o if p["calls"] and p["calls"][0]["name"] != t["state_tool"]]
    both = {"text": "", "calls": [c for p in looks for c in p["calls"]]}  # one turn
    turns = [both, *o[len(looks):]]
    v = E.check(t, E.replay(t, turns))
    assert not (v.success and len(turns) < t["oracle_turns"]), (
        f"{len(turns)} turns succeed; oracle_turns says {t['oracle_turns']}")
