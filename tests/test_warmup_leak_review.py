"""Review of WU (11ced92): can the F1+F2 warm-up split let a model succeed on K0d's 50 dev
tasks without reading the search result? And does the injected-failure harness score a
retry the same way for any start?"""

from collections import Counter

import pytest

from tinytools import episodes as E
from tinytools import idtasks as I
from tinytools import tools
from tinytools import warmup as W
from tinytools import workflows as wf


@pytest.fixture(scope="module")
def splits():
    return wf.generate(wf.DEFAULT_SEED)


@pytest.fixture(scope="module")
def warm(splits):
    taken = {t["request"] for s in ("train", "dev", "test") for t in splits[s]}
    return W.generate(W.DEFAULT_FAMILIES, W.PER_FAMILY, W.WARM_SEED, W.eval_target_ids(splits),
                      taken)


@pytest.fixture(scope="module")
def items(splits):
    return [I.convert(t) for t in I.select(splits["dev"], 10)]


def test_memorised_lookup_from_warmup_gets_nothing(warm, items):
    memo = I.memo_tables(warm)
    keys = {(t["slots"].get("phrase") or t["slots"].get("first")) for t in items}
    assert not keys & set(memo.ids), keys & set(memo.ids)
    warm_ids = {i for t in warm for i in (I.given_ids(t["state_tool"], I._act(t)["arguments"])
                                          or [])}
    assert not warm_ids & {t["hidden"]["id"] for t in items}
    # the commonest warm-up target id per tool, written on every dev task of that tool
    common = {}
    for t in warm:
        common.setdefault(t["state_tool"], Counter())[t["hidden"]["id"]] += 1
    for t in items:
        c = common.get(t["state_tool"])
        if c:
            assert c.most_common(1)[0][0] != t["hidden"]["id"]


def test_dev_record_words_do_not_appear_in_warmup(warm, items):
    """The reverse of checks().shared_words: words that single out a dev target record
    (not its type word or event noun) found in any warm-up request or record."""
    shared_types = set()
    for w in wf.OWN_TYPES:
        shared_types |= tools.words(w)
    warm_words = set()
    for t in warm:
        warm_words |= tools.words(t["request"]) | W._record_words(t)
    hits = {}
    for t in items:
        own = W._record_words(t) - shared_types
        both = own & warm_words
        if both:
            hits[t["id"]] = sorted(both)
    assert not hits, hits


def _play(t, turns):
    return E.check(t, E.replay(t, turns))


def test_injected_harness_scores_retry_and_research(items):
    inj = [t for t in items if t["inject"]]
    assert len(inj) == 14
    for t in inj:
        o = t["oracle"]  # search, (question), act, act again, done
        assert _play(t, o).success, t["id"]
        no_retry = [x for k, x in enumerate(o) if k != len(o) - 2]
        assert not _play(t, no_retry).success, t["id"]
        # recovery by searching again before the retry is also a success
        look = o[0]
        again = o[:-2] + [look, o[-2], o[-1]]
        assert _play(t, again).success, t["id"]
        # the error fires on the first act call, not on the search
        ep = E.replay(t, o)
        first_act = next(k for k, turn in enumerate(ep.turns)
                         if turn.calls and turn.calls[0]["name"] == t["state_tool"])
        assert "error" in ep.turns[first_act].results[0]
        assert "error" not in ep.turns[0].results[0]


def test_clean_tasks_need_no_retry(items):
    for t in items:
        if not t["inject"]:
            assert _play(t, t["oracle"]).success, t["id"]
