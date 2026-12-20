"""Review of e33f090: WarmChecks.ok passes when the mix's ask or retry episodes are
missing, and on an empty split."""

import pytest

from tinytools import warmup as W
from tinytools import workflows as wf


@pytest.fixture(scope="module")
def ctx():
    splits = wf.generate(wf.DEFAULT_SEED)
    ev = W.eval_target_ids(splits)
    taken = {t["request"] for s in ("train", "dev", "test") for t in splits[s]}
    mixed = W.generate_mix("askretry", W.DEFAULT_FAMILIES, W.PER_FAMILY, W.WARM_SEED, ev,
                           taken)
    return splits, ev, mixed


def test_ok_fails_when_the_askretry_split_has_no_ask_or_retry(ctx):
    splits, ev, mixed = ctx
    only_clean = [t for t in mixed if W.shape_of(t) == W.CLEAN]
    assert not W.checks(only_clean, splits, ev).ok  # passes today: ok knows no mix


def test_ok_fails_on_an_empty_split(ctx):
    splits, ev, _ = ctx
    assert not W.checks([], splits, ev).ok  # every equality is 0 == 0
