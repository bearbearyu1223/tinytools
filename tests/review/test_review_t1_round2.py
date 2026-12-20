"""Review T1r round 2 (code-reviewer): the fixes for review 1.

1. Chain check: H3's and H4's reported "new pair" is two look-ups the oracle makes in
   one turn (independent, M1), not a dependency. Their untrained dependency (a look-up
   whose result the state call needs) is H1's and H2's.
2. Feature check: the train-majority rule never predicts a 25% label unless some value
   is above 50% injected, so a feature that nearly doubles the injected rate on a
   quarter of templates passes accuracy and balanced accuracy alike.
3. ``looked_up``: arguments written in the same turn as the look-up, refused by the
   injected failure and repeated verbatim a turn later count as looked up; so does a
   search with a query that finds nothing.
"""

import copy

import pytest

from tinytools import episodes as E
from tinytools import workflows as W

SPLITS = W.generate()
TEST, TRAIN = SPLITS["test"], SPLITS["train"]


@pytest.mark.parametrize("fam", ["H3", "H4"])
def test_new_pairs_are_dependencies(fam):
    cc = {c.family: c for c in W.chain_checks(TRAIN, TEST)}[fam]
    t = next(t for t in TEST if t["family"] == fam)
    same_turn = [p for p in cc.new_pairs for turn in t["oracle"]
                 if {c["name"] for c in turn["calls"]} >= set(p)]
    assert not same_turn, f"{fam}: 'new pair' {same_turn} is two independent look-ups"


def test_feature_check_flags_a_rate_shift():
    train, test = copy.deepcopy(TRAIN), copy.deepcopy(TEST)
    templates = sorted({t["template"] for t in train + test})
    leaky = set(templates[::4])
    for t in train + test:  # 45% injected on a quarter of templates, 18% elsewhere
        rate = 45 if t["template"] in leaky else 18
        t["inject"] = t["task_seed"] % 100 < rate
    r = next(r for r in W.feature_rules(train, test)
             if r.label == "failure injected" and r.feature == "template")
    te = test
    pairs = [(t["template"] in leaky, t["inject"]) for t in te]
    calibrated = W.balanced_accuracy(pairs)
    assert not r.ok, (f"template carries the label (calibrated rule: balanced "
                      f"{calibrated:.1f}%) but the check reads rule {r.accuracy:.1f}% / "
                      f"balanced {r.balanced:.1f}% vs base {r.base_rate:.1f}%")


def _act(t):
    return next(c for p in t["oracle"] for c in p["calls"] if c["name"] == t["state_tool"])


@pytest.mark.parametrize("kind", ["H1", "F2"])
def test_args_written_before_the_result_are_not_looked_up(kind):
    t = next(t for t in TEST if t["kind"] == kind and t["inject"])
    look = t["oracle"][0]["calls"]
    act = _act(t)
    turns = [W._turn(*look, act), W._turn(act), W._say("Done.")]  # same args, verbatim
    v = E.check(t, E.replay(t, turns))
    assert v.success
    assert not v.looked_up, "the call's arguments were written before the look-up answered"


@pytest.mark.parametrize("kind", ["H1", "F2"])
def test_a_search_that_finds_nothing_is_not_a_look_up(kind):
    t = next(t for t in TEST if t["kind"] == kind and not t["inject"])
    name = t["chain"][0]
    dummy = W._call(name, query="zzz")
    ep = E.replay(t, [W._turn(dummy), W._turn(_act(t)), W._say("Done.")])
    assert not any(ep.turns[0].results[0].values()), ep.turns[0].results[0]  # no hits
    v = E.check(t, ep)
    assert v.success
    assert not v.looked_up, "an empty search result counted as the look-up"
