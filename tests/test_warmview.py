"""warmup-example (tinytools.warmview): which rows a dose trained on, the split's size
from a checkpoint's metadata, the capture's name, and the default example itself."""

import pytest

from tinytools import warmup as W
from tinytools import warmview as WV
from tinytools import workflows as wf


def test_trained_rows_first_seen_order():
    steps = [(5, 2), (2, 7), (9, 5)]
    assert WV.trained_rows(steps, 1) == [(5, 1, 1), (2, 1, 2)]
    # a row seen again keeps its first step and position; steps past the dose are ignored
    assert WV.trained_rows(steps, 2) == [(5, 1, 1), (2, 1, 2), (7, 2, 2)]
    assert WV.trained_rows(steps, 3)[-1] == (9, 3, 1)
    assert WV.trained_rows(steps, 0) == []


def test_per_family():
    assert WV.per_family({"families": "F1,F2", "episodes": "320"}) == 160
    with pytest.raises(ValueError):
        WV.per_family({"families": "F1,F2", "episodes": "321"})


def test_capture_name():
    assert WV.capture_name(WV.DEFAULT_LABEL, WV.DEFAULT_DOSE, WV.DEFAULT_INDEX) == \
        "warmup-example.txt"
    assert WV.capture_name("F1F2-firstmove-seed2-low", 3, 1) == \
        "warmup-example-F1F2-firstmove-seed2-low-dose3-1.txt"


def test_default_example_is_the_chosen_starts_first_row():
    """WU4 (seed 1, dose 3): the plan's 24 rows hold the kinds its train.json records
    (F1 delete 7, F1 rename 5, F2 12), and example 1 is an F2 task. No tokenizer."""
    splits = wf.generate(wf.DEFAULT_SEED)
    taken = {t["request"] for sp in ("train", "dev", "test") for t in splits[sp]}
    warm = W.generate_mix(W.FIRSTMOVE, ("F1", "F2"), 160, W.WARM_SEED,
                          W.eval_target_ids(splits), taken)
    steps = W.train_plan(warm, W.FIRSTMOVE, 1, WV.DEFAULT_DOSE, W.BATCH_ROWS)
    got = WV.trained_rows(steps, WV.DEFAULT_DOSE)
    assert len(got) == 24
    kinds = [warm[i]["kind"] for i, _, _ in got]
    assert {k: kinds.count(k) for k in set(kinds)} == {"F1 delete": 7, "F1 rename": 5,
                                                       "F2": 12}
    first = warm[got[WV.DEFAULT_INDEX - 1][0]]
    assert (first["id"], first["kind"]) == ("wf-warmup-0292", "F2")


def test_capture_name_full():
    assert WV.capture_name(WV.DEFAULT_LABEL, WV.DEFAULT_DOSE, WV.DEFAULT_INDEX, True) == \
        "warmup-example-full.txt"
    assert WV.capture_name("F1F2-firstmove-seed2-low", 3, 1, full=True) == \
        "warmup-example-F1F2-firstmove-seed2-low-dose3-1-full.txt"
