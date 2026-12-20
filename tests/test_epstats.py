"""Post 11's reading rules (tinytools.epstats): one difference's words, the verdict table
in order with the precondition, the second dimension, the qualifiers, the slope
interval, G3, the tie picks and the budget fit."""

import math

import pytest

from tinytools import epstats as X
from tinytools import rlstats as S


def D(diff, lo, hi, pairs=None):
    """A Diff of ``diff`` points with the interval [lo, hi] and seed pairs (default:
    three pairs equal to ``diff``)."""
    return S.Diff("q", "a", "b", 50 + diff, 50.0, lo, hi,
                  tuple(pairs) if pairs is not None else (diff, diff, diff))


def test_reading_words():
    assert X.reading(D(10, 6, 14)) == X.DIFFERS_ABOVE
    assert X.reading(D(-10, -14, -6)) == X.DIFFERS_BELOW
    assert X.reading(D(10, 6, 14, (12, 9, -1))) == S.CANT_TELL  # seeds disagree
    assert X.reading(D(2, 0.5, 4)) == X.MATCHES_DIFFERS_ABOVE
    assert X.reading(D(2, 0.5, 4, (2, 3, -1))) == S.MATCHES
    assert X.reading(D(0.5, -3, 4)) == S.MATCHES
    assert X.reading(D(3, -2, 8)) == S.CANT_TELL  # crosses 0 and +M
    assert X.reading(None) == "missing"
    assert X.reading(D(1, math.nan, math.nan)) == "missing"


CONTROL_OK = D(15, 8, 22)
CONTROL_ZERO = D(3, -2, 8)


@pytest.mark.parametrize("rl_sft, rl_oracle, want", [
    (D(10, 6, 14), D(2, -3, 7), X.AHEAD_FREE),
    (D(10, 6, 14), D(9, 6, 12), X.AHEAD_ALWAYS),
    (D(2, 0.5, 4), D(-5, -9, -1), X.AHEAD_MARGIN),
    (D(0.5, -3, 4), D(-5, -9, -1), X.ENOUGH),
    (D(-10, -14, -6), D(-15, -20, -10), X.SFT_AHEAD),
    (D(3, -2, 8), D(0, -5, 5), X.CANT),
    (None, None, X.CANT),
])
def test_outcomes_in_order(rl_sft, rl_oracle, want):
    v = X.verdict(rl_sft, rl_oracle, CONTROL_OK, None)
    assert v.outcome == want and v.name == want


@pytest.mark.parametrize("rl_sft, rl_oracle", [
    (D(10, 6, 14), D(2, -3, 7)), (D(10, 6, 14), D(9, 6, 12)), (D(2, 0.5, 4), D(0, -1, 1))])
def test_precondition_replaces_every_rl_ahead_outcome(rl_sft, rl_oracle):
    v = X.verdict(rl_sft, rl_oracle, CONTROL_ZERO, None)
    assert v.outcome in X.RL_AHEAD and v.name == X.LOOP
    assert dict(v.held)["pre"] is False
    # a missing control leaves the precondition unread: "can't tell", with the reason,
    # never "the loop, not the reward" (D26 review)
    v = X.verdict(rl_sft, rl_oracle, None, None)
    assert v.outcome in X.RL_AHEAD and v.name == X.CANT and v.reason == X.PRE_UNREAD


def test_missing_control_makes_only_rl_ahead_outcomes_cant_tell():
    for control in (None, D(1, math.nan, math.nan)):
        for rl_sft in (D(10, 6, 14), D(2, 0.5, 4)):  # outcomes 1 and 3
            v = X.verdict(rl_sft, D(2, -3, 7), control, None)
            assert v.outcome in X.RL_AHEAD
            assert v.name == X.CANT and v.reason == X.PRE_UNREAD
        for rl_sft, want in ((D(0.5, -3, 4), X.ENOUGH), (D(-10, -14, -6), X.SFT_AHEAD),
                             (D(3, -2, 8), X.CANT)):  # no RL-ahead claim: they stand
            v = X.verdict(rl_sft, D(2, -3, 7), control, None)
            assert v.name == want and v.reason == ""
            assert dict(v.held)["pre"] is False
    assert X.verdict(D(0.5, -3, 4), None, CONTROL_ZERO, None).reason == ""


def test_precondition_leaves_the_other_outcomes():
    assert X.verdict(D(0.5, -3, 4), None, CONTROL_ZERO, None).name == X.ENOUGH
    assert X.verdict(D(-10, -14, -6), None, CONTROL_ZERO, None).name == X.SFT_AHEAD
    # decided 2026-12-11: the control ahead of RL fails the precondition too
    v = X.verdict(D(10, 6, 14), D(9, 6, 12), D(-9, -14, -4), None)
    assert v.outcome == X.AHEAD_ALWAYS and v.name == X.LOOP


def test_precondition_needs_every_seed_pair_to_agree():
    above_disagree = D(10, 4, 16, (14, 13, -1))
    assert not X.precondition(above_disagree)
    assert X.verdict(D(10, 6, 14), D(9, 6, 12), above_disagree, None).name == X.LOOP
    assert X.precondition(CONTROL_OK)
    assert not X.precondition(None) and not X.precondition(D(1, math.nan, math.nan))
    assert not X.precondition(D(-9, -14, -4))


def test_outcome_4_accepts_matches_differs_below():
    below = D(-2, -4, -0.5)  # inside +/-M, off 0 below, seeds agree
    assert X.reading(below) == X.MATCHES_DIFFERS_BELOW
    assert X.verdict(below, D(-5, -9, -1), CONTROL_OK, None).name == X.ENOUGH
    # above 0 inside the margin stays outcome 3
    assert X.verdict(D(2, 0.5, 4), D(-5, -9, -1), CONTROL_OK, None).name == X.AHEAD_MARGIN


def test_second_dimension():
    assert X.second_dimension(D(10, 6, 14)) == X.HELPED
    assert X.second_dimension(D(0.5, -3, 4)) == X.SOURCE_SAME
    assert X.second_dimension(D(2, 0.5, 4)) == X.SOURCE_SAME
    assert X.second_dimension(D(-2, -4, -0.5)) == X.SOURCE_SAME
    assert X.second_dimension(D(-10, -14, -6)) == X.CANT
    assert X.second_dimension(D(3, -2, 8)) == X.CANT
    assert X.second_dimension(None) == X.CANT


def test_qualifiers_and_line():
    p1_not, p2_above = D(3, -2, 8), D(10, 6, 14)
    assert X.qualifiers(p1_not, p2_above, None) == (X.TRAINED_ONLY,)
    assert X.qualifiers(D(10, 6, 14), p2_above, None) == ()  # both above: no qualifier
    up = (0.002, 0.001, 0.003)  # every seed's last-50 slope above 0
    assert X.qualifiers(None, None, (0.001, 0.01), up) == (X.STILL_IMPROVING,)
    assert X.qualifiers(None, None, (-0.001, 0.01), up) == ()
    v = X.verdict(D(0.5, -3, 4), None, CONTROL_OK, D(10, 6, 14), p2_above, (0.001, 0.01),
                  up)
    assert v.line == (f"{X.ENOUGH} ({X.HELPED}); {X.TRAINED_ONLY}; {X.STILL_IMPROVING}")


def test_still_improving_needs_every_seed_slope_to_agree():
    iv = (0.001, 0.01)
    assert X.still_improving(iv, (0.002, 0.001, 0.003))
    assert not X.still_improving(iv, (0.004, 0.003, -0.0005))  # one seed falling
    assert not X.still_improving(iv, (0.004, 0.003, 0.0))  # a flat seed doesn't agree
    assert not X.still_improving(iv, None)  # no per-seed slopes: unread, not fired
    assert X.unread_qualifiers(D(3, -2, 8), D(10, 6, 14), iv, None) == (X.STILL_IMPROVING,)
    assert X.unread_qualifiers(D(3, -2, 8), D(10, 6, 14), iv, (0.1, 0.2, 0.3)) == ()


def test_still_improving_is_unread_unless_every_seed_has_a_slope():
    iv = (0.001, 0.01)
    assert not X.still_improving(iv, (0.1, 0.2))  # two of three RL seeds
    assert X.unread_qualifiers(None, None, iv, (0.1, 0.2)) == (X.TRAINED_ONLY,
                                                                X.STILL_IMPROVING)
    assert X.still_improving(iv, (0.1,), n_seeds=1)  # a one-seed quick run
    v = X.verdict(None, None, CONTROL_OK, None, None, iv, (0.1, 0.2), n_seeds=3)
    assert X.STILL_IMPROVING in v.unread and X.STILL_IMPROVING not in v.qualifiers


def test_asks_unambiguous():
    assert X.asks_unambiguous(D(6, 1, 11))
    assert not X.asks_unambiguous(D(6, -1, 11))
    assert not X.asks_unambiguous(None)


def test_every_rule_names_known_conditions_and_the_last_needs_nothing():
    for name, need, not_all in X.VERDICT_RULES:
        assert name in X.OUTCOMES and set(need) | set(not_all) <= set(X.COND_KEYS)
    assert X.VERDICT_RULES[-1] == (X.CANT, (), ())
    assert [r[0] for r in X.VERDICT_RULES] == list(X.OUTCOMES)
    assert set(X.STORY) == set(X.OUTCOMES) | {X.LOOP}


def test_d15_is_the_only_branch_that_fired():
    assert [b for b, fired, _ in X.BRANCHES if fired] == [
        "injected tasks under 15% mixed from L (D15)"]


def test_slope_interval():
    rising = [0.1 * k for k in range(50)]
    b, lo, hi = X.slope_interval(rising)
    assert b == pytest.approx(0.1) and lo == pytest.approx(0.1) and hi == pytest.approx(0.1)
    flat = [0.5 + (0.1 if k % 2 else -0.1) for k in range(50)]
    b, lo, hi = X.slope_interval(flat)
    assert lo < 0 < hi
    assert X.slope_interval(flat) == X.slope_interval(flat)  # seeded
    b, lo, hi = X.slope_interval([0.1, 0.2])
    assert math.isnan(lo) and math.isnan(hi)


def rows(succ: dict[str, list[int]]):
    return [{"id": i, "success": s} for i, ss in succ.items() for s in ss]


def test_g3_pairs_by_task_and_passes_on_the_lower_bound():
    ids = [f"t{k}" for k in range(20)]
    start = rows({i: [0, 0, 0, 0] for i in ids})
    better = rows({i: [1, 1, 0, 0] if k < 15 else [0] * 4 for k, i in enumerate(ids)})
    g = X.g3(better, start, ids)
    assert g.tasks == 20 and g.arm == pytest.approx(37.5) and g.start == 0
    assert g.diff == pytest.approx(37.5) and g.lo > 0 and g.passed
    same = X.g3(start, start, ids)
    assert not same.passed and same.diff == 0
    with pytest.raises(ValueError):
        X.g3(better, start, ids + ["missing"])


def test_tie_pick_and_lr_forward():
    assert X.tie_pick({1e-5: 30, 2e-5: 33}, 1e-5)[0] == 1e-5  # 3 < 4: tie
    assert X.tie_pick({1e-5: 30, 2e-5: 34}, 1e-5)[0] == 2e-5
    assert X.tie_pick({1: 50, 3: 44}, 1)[0] == 1
    assert X.lr_forward({1e-5: True, 2e-5: True}, {1e-5: 30, 2e-5: 40})[0] == 2e-5
    assert X.lr_forward({1e-5: False, 2e-5: True}, {1e-5: 30, 2e-5: 20})[0] == 2e-5
    assert X.lr_forward({1e-5: False, 2e-5: False}, {1e-5: 30, 2e-5: 20})[0] is None


def test_fit_steps_fits_the_cap_and_reads_the_floor():
    b = X.fit_steps(median_step=60, p95_step=75, gen_step=30, s_scored=2.0)
    assert b.cost <= X.MAIN_CAP
    over = X.seed_hours(b.steps + 1, 60 * X.SIZING, 30 * X.SIZING, 2.0) * X.SEEDS * X.PRICE
    assert over > X.MAIN_CAP
    assert b.floor_holds == (b.steps >= X.FLOOR)
    assert b.max_hours > X.seed_hours(b.steps, 60, 30, 2.0)
    slow = X.fit_steps(median_step=200, p95_step=260, gen_step=100, s_scored=2.0)
    assert slow.steps < b.steps and not slow.floor_holds


def test_seed_hours_counts_each_part():
    base = X.seed_hours(0, 60, 30, 0)
    assert base == pytest.approx(X.SFT_TRAININGS_H + X.SETUP_H)
    # 100 steps: RL + control + SFT->RL's half = 250 steps, plus 100 sampling steps
    assert X.seed_hours(100, 60, 30, 0) - base == pytest.approx((250 * 60 + 100 * 30) / 3600)
    scored = X.SCORED_ARMS * 1350 + X.CHECKPOINTS * 600
    assert X.seed_hours(0, 60, 30, 1.0) - base == pytest.approx(scored / 3600)


# -- T3 review fixes: a missing reading is never "not above" ------------------------------------


def test_missing_oracle_reading_never_gives_outcome_1_or_2():
    ahead = D(10, 6, 14)
    for missing in (None, D(1, math.nan, math.nan)):
        v = X.verdict(ahead, missing, CONTROL_OK, None)
        assert v.name == X.CANT and v.outcome == X.CANT, v.line
        assert dict(v.held)["oracle_read"] is False
    # read and not above: outcome 1; read and above: outcome 2
    assert X.verdict(ahead, D(2, -3, 7), CONTROL_OK, None).name == X.AHEAD_FREE
    assert X.verdict(ahead, D(9, 6, 12), CONTROL_OK, None).name == X.AHEAD_ALWAYS
    # rules 1 and 2 both name the condition
    rules = {name: need for name, need, _ in X.VERDICT_RULES}
    assert "oracle_read" in rules[X.AHEAD_FREE] and "oracle_read" in rules[X.AHEAD_ALWAYS]


def test_every_other_condition_needs_its_reading():
    held = X.conditions(None, None, None)
    assert not any(held.values())
    assert X.verdict(None, D(2, -3, 7), CONTROL_OK, None).name == X.CANT


def test_trained_chains_qualifier_needs_primary_1_and_unread_ones_are_listed():
    p2_above = D(10, 6, 14)
    assert X.qualifiers(None, p2_above, None) == ()  # primary 1 missing: says nothing
    assert X.qualifiers(D(3, -2, 8), p2_above, None) == (X.TRAINED_ONLY,)
    assert X.unread_qualifiers(None, p2_above, None) == (X.TRAINED_ONLY, X.STILL_IMPROVING)
    assert X.unread_qualifiers(D(3, -2, 8), p2_above, (0.1, 0.2), (0.1, 0.1, 0.1)) == ()
    assert X.unread_qualifiers(D(3, -2, 8), p2_above, (math.nan, math.nan), (0.1,)) == (
        X.STILL_IMPROVING,)
    v = X.verdict(D(0.5, -3, 4), None, CONTROL_OK, None, None, None)
    assert v.unread == (X.TRAINED_ONLY, X.STILL_IMPROVING)


def test_asks_cell_prints_missing_not_no():
    assert X.asks_cell(None) == X.MISSING
    assert X.asks_cell(D(1, math.nan, math.nan)) == X.MISSING
    assert not X.asks_unambiguous(D(1, math.nan, math.nan))
    assert X.asks_cell(D(6, 1, 11)) == "fires"
    assert X.asks_cell(D(6, -1, 11)) == "-"


def test_ratio_diff_reads_a_share_over_items():
    # a: successes on all 4 tasks, 2 after a question (50%); b: 2 successes, 0 after (0%)
    a_num, a_den = [[1, 0, 1, 0]], [[1, 1, 1, 1]]
    b_num, b_den = [[0, 0, 0, 0]], [[1, 1, 0, 0]]
    d = X.ratio_diff("wins|q", "a", a_num, a_den, "b", b_num, b_den)
    assert d.value_a == pytest.approx(50.0) and d.value_b == pytest.approx(0.0)
    assert d.diff == pytest.approx(50.0) and d.pairs == pytest.approx((50.0,))
    assert d.lo <= d.diff <= d.hi
    # three seeds pair with one start seed; seed means of the per-seed shares
    d3 = X.ratio_diff("w", "a", [[1, 1], [1, 0], [0, 0]], [[1, 1], [1, 1], [1, 1]],
                      "b", [[0, 0]], [[1, 1]])
    assert d3.value_a == pytest.approx(100 * (1 + 0.5 + 0) / 3)
    assert d3.pairs == pytest.approx((100.0, 50.0, 0.0))
    # no successes on a side: no reading
    assert X.ratio_diff("w", "a", [[0, 0]], [[0, 0]], "b", b_num[:1], b_den[:1]) is None
    # deterministic (default_rng(0))
    again = X.ratio_diff("wins|q", "a", a_num, a_den, "b", b_num, b_den)
    assert (again.lo, again.hi) == (d.lo, d.hi)


def test_drop_within_is_the_difference_of_the_two_means():
    val, lo, hi, ps = X.drop_within("drop", ["a", "b", "c", "d"], ["e", "f"],
                                    [[1, 1, 0, 1, 0, 1], [1, 1, 1, 1, 0, 0]])
    assert ps == pytest.approx((75 - 50, 100 - 0))
    assert val == pytest.approx(100 * ((0.75 + 1) / 2 - (0.5 + 0) / 2))
    assert lo <= val <= hi
