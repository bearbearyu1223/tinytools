"""Post 10's reading rules (tinytools.rlstats): quantities, bootstrap, claims, margins, the
two-level verdict, stage 2's rule, Milestone 1's gate and lr pick, and the budget."""

import math

import numpy as np
import pytest

from tinytools import rlstats as S


def _d_quantity():
    # two jobs; job a: 2 fits, 2 doesn't; job b: 1 fits, 3 doesn't
    strata = ("a", "a", "a", "a", "b", "b", "b", "b")
    sides = ("+", "+", "-", "-", "+", "-", "-", "-")
    return S.Quantity("D", strata, sides)


def test_stratified_value_is_the_mean_over_jobs_of_c_plus_minus_c_minus():
    q = _d_quantity()
    calls = [1, 0, 0, 0, 1, 1, 0, 0]
    # a: 0.5 - 0 ; b: 1 - 1/3
    assert q.value(calls) == pytest.approx(((0.5 - 0) + (1 - 1 / 3)) / 2)
    plus = S.Quantity("c+", q.strata, q.sides, "plus")
    minus = S.Quantity("c-", q.strata, q.sides, "minus")
    assert plus.value(calls) - minus.value(calls) == pytest.approx(q.value(calls))
    # a stratum with one side only is left out
    q2 = S.Quantity("D", ("a", "a", "c"), ("+", "-", "+"))
    assert q2.strata_used() == ["a"] and q2.value([1, 0, 1]) == 1.0


def test_a_paired_difference_is_the_quantity_of_the_differences():
    q = _d_quantity()
    a = [1, 1, 0, 1, 1, 0, 0, 1]
    b = [0, 1, 0, 0, 1, 1, 0, 0]
    assert q.value(np.subtract(a, b)) == pytest.approx(q.value(a) - q.value(b))


def test_the_bootstrap_resamples_within_cells_and_is_seeded():
    q = _d_quantity()
    # every cell constant: every resample gives the same value, so the interval is a point
    vals = [1, 1, 0, 0, 1, 0, 0, 0]
    lo, hi = q.bootstrap(vals, resamples=200)
    assert lo == pytest.approx(hi) == pytest.approx(q.value(vals))
    rng = np.random.default_rng(3)
    v = rng.integers(0, 2, 8)
    assert q.bootstrap(v, resamples=500) == q.bootstrap(v, resamples=500)
    plain = S.Quantity("share", ("x",) * 4)
    assert plain.value([1, 0, 1, 1]) == 0.75
    lo, hi = plain.bootstrap([1, 0, 1, 1], resamples=500)
    assert 0 <= lo <= 0.75 <= hi <= 1


def test_without_drops_items_and_keeps_the_rest_aligned():
    q = _d_quantity()
    q2, keep = q.without({0, 4})
    assert keep == [1, 2, 3, 5, 6, 7] and q2.n == 6
    assert q2.strata == ("a", "a", "a", "b", "b", "b")


def test_signs_agree_and_claims():
    assert S.signs_agree([1.0, 2.0, 0.5], 1.2)
    assert not S.signs_agree([1.0, -2.0, 0.5], 0.1)
    assert not S.signs_agree([1.0, 0.0, 0.5], 0.5)
    assert not S.signs_agree([], 1.0)
    d = S.Diff("x", "RL", "start", 50, 40, 2.0, 18.0, (5.0, 12.0, 13.0))
    assert d.diff == 10 and d.excludes_zero and d.agree and d.claim
    assert d.half_width == 8.0
    d = S.Diff("x", "RL", "start", 50, 40, 2.0, 18.0, (5.0, -1.0, 26.0))
    assert d.excludes_zero and not d.claim


def test_compare_pairs_seeds_and_an_untrained_side_pairs_with_every_seed():
    q = S.Quantity("share", ("x",) * 4)
    a = [[1, 1, 0, 0], [1, 1, 1, 0]]
    b = [[0, 1, 0, 0]]
    d = S.compare(q, "RL", a, "start", b)
    assert d.pairs == (25.0, 50.0)
    assert d.value_a == pytest.approx(62.5) and d.value_b == 25.0


def test_margin_labels():
    def mk(lo, hi):
        return S.Diff("x", "RL", "SFT-same", 0, 0, lo, hi, (1.0,))
    assert S.margin_label(mk(-3, 4)) == S.MATCHES
    assert S.margin_label(mk(1, 4)) == "matches, differs"
    assert S.margin_label(mk(2, 9)) == S.DIFFERS
    assert S.margin_label(mk(-6, 4)) == S.CANT_TELL
    assert S.margin_label(mk(-5, 4)) == S.CANT_TELL  # the bound is strict


def _inputs(**kw):
    up = S.Diff("q", "RL", "start", 30, 10, 8, 30, (15.0, 20.0, 25.0))
    flat = S.Diff("q", "RL", "start", 10, 10, -5, 5, (1.0, -1.0, 0.5))
    base = dict(d_near_rl=(20.0, 8.0, 32.0, (18.0, 20.0, 22.0)), d_near_change=up,
                d_r_rl=(60.0, 50.0, 70.0, (58.0, 60.0, 62.0)), bar=41.5,
                declined_r_change=S.Diff("q", "RL", "start", 90, 92, -4, 1, (-2.0,) * 3),
                c_plus_r_change=up, d_r_change=up)
    base.update(kw)
    return S.VerdictInputs(**base), up, flat


def test_the_verdict_order():
    v, up, flat = _inputs()
    assert S.verdict(v).name == S.READ_TOOL
    # D_near not rising: reads the app
    v, up, flat = _inputs(d_near_change=S.Diff("q", "RL", "start", 1, 0, -3, 5, (1.0,) * 3))
    assert S.verdict(v).name == S.READS_APP
    # the guard fails (declining falls too far): not read, not app
    v, up, flat = _inputs(declined_r_change=S.Diff("q", "RL", "start", 80, 92, -16, -8,
                                                   (-12.0,) * 3))
    assert S.verdict(v).name not in (S.READ_TOOL, S.READS_APP)
    # c+ up, D_R flat, D_R at RL under the bar: flipped
    v, up, flat = _inputs(d_r_rl=(2.0, -5.0, 9.0, (1.0, 2.0, 3.0)), d_r_change=flat)
    assert S.verdict(v).name == S.FLIPPED
    # c+ flat: kept
    v, up, flat = _inputs(d_r_rl=(2.0, -5.0, 9.0, (1.0, 2.0, 3.0)), d_r_change=flat,
                          c_plus_r_change=flat)
    assert S.verdict(v).name == S.KEPT
    # c+ down, D_R up but under the bar: inconclusive
    down = S.Diff("q", "RL", "start", 0, 10, -15, -5, (-10.0,) * 3)
    v, up, flat = _inputs(d_r_rl=(2.0, -5.0, 9.0, (1.0, 2.0, 3.0)), c_plus_r_change=down)
    assert S.verdict(v).name == S.INCONCLUSIVE
    # one seed under the bar: not tool level
    v, up, flat = _inputs(d_r_rl=(60.0, 50.0, 70.0, (40.0, 60.0, 80.0)))
    assert S.verdict(v).name != S.READ_TOOL
    assert len(S.verdict(v).conditions) == 7


def _p5(**cant):
    """Primary 5's readings, every row "matches" unless named (D_R, D_near, c+R, c-R,
    c+n, c-n) as can't tell."""
    names = {"D_R": "D_R", "D_near": "D_near", "cpR": "c+ on R", "cmR": "c- on R",
             "cpn": "c+ near", "cmn": "c- near"}
    return {row: S.CANT_TELL if cant.get(k) else S.MATCHES for k, row in names.items()}


def test_stage2_rule_reaches_every_rule_and_every_design():
    r = S.stage2_rule(S.FLIPPED, 100, _p5(cpR=True), 0.0)
    assert (r.design, r.fired) == (S.PARTIAL, 1)
    r = S.stage2_rule(S.READS_APP, 900, _p5(), 0.5)
    assert (r.design, r.fired) == (S.G16, 2)
    assert S.stage2_rule(S.KEPT, S.THIN_GROUPS - 1, _p5(), 0.001).fired == 3  # thin
    assert S.stage2_rule(S.INCONCLUSIVE, 900, _p5(), 0.001).fired == 3
    r = S.stage2_rule(S.KEPT, 900, _p5(), 0.001)
    assert (r.design, r.fired) == (S.BETA0, 4)
    r = S.stage2_rule(S.READ_TOOL, 900, _p5(), 0.001)
    assert (r.design, r.fired) == (S.G16, 5)
    assert S.stage2_rule(S.KEPT, 900, _p5(), 0.5).fired == 5  # kept, but moved
    assert {S.stage2_rule(*a).design for a in [(S.FLIPPED, 900, _p5(), 0.5),
                                               (S.READ_TOOL, 900, _p5(), 0.5),
                                               (S.KEPT, 900, _p5(), 0.0)]} == \
        {S.PARTIAL, S.G16, S.BETA0}


def test_stage2_rule3_reads_only_the_c_rows():
    # D_R and D_near reading can't tell (expected) does not fire rule 3
    r = S.stage2_rule(S.KEPT, 900, _p5(D_R=True, D_near=True), 0.001)
    assert (r.design, r.fired) == (S.BETA0, 4)
    lines = dict(r.lines)
    assert lines["primary 5 rows read (one-tool)"] == "c+ on R, c- on R, c+ near, c- near"
    assert lines["  of them can't tell"] == "none"
    assert lines["  can't tell, rows not read"] == "D_R, D_near"
    assert S.stage2_rule(S.READ_TOOL, 900, _p5(D_R=True), 0.5).fired == 5
    # any c row can't tell: rule 3
    for k in ("cpR", "cmR", "cpn", "cmn"):
        r = S.stage2_rule(S.KEPT, 900, _p5(**{k: True}), 0.001)
        assert (r.design, r.fired) == (S.G16, 3), k
    r = S.stage2_rule(S.KEPT, 900, _p5(cpR=True, D_R=True), 0.001)
    assert dict(r.lines)["  of them can't tell"] == "c+ on R"
    # a "matches, differs" reading is not can't tell
    p = _p5()
    p["c+ on R"] = f"{S.MATCHES}, {S.DIFFERS}"
    assert S.stage2_rule(S.KEPT, 900, p, 0.001).fired == 4


def test_stage2_rule4_kl_boundary_and_missing():
    assert S.stage2_rule(S.KEPT, 900, _p5(), 0.0099999).fired == 4
    assert S.stage2_rule(S.KEPT, 900, _p5(), S.KL_MOVEMENT).fired == 5  # 0.01: not under
    assert S.KL_MOVEMENT == 0.01
    # missing fp32 KL: kept the habit is undecided (no design), never rule 5
    r = S.stage2_rule(S.KEPT, 900, _p5(), float("nan"))
    assert (r.fired, r.design) == (S.UNDECIDED, None)
    assert "undecided" in S.RULE_TEXT[r.fired]
    # ... but the rules before it still fire, and read the tool still gets its default
    assert S.stage2_rule(S.KEPT, S.THIN_GROUPS - 1, _p5(), float("nan")).fired == 3
    assert S.stage2_rule(S.READ_TOOL, 900, _p5(), float("nan")).fired == 5
    # the logged (bf16) KL is printed, never read
    r = S.stage2_rule(S.KEPT, 900, _p5(), 0.001, kl_logged=0.5)
    assert r.fired == 4 and dict(r.lines)["KL as logged by training, not used"] == "0.5"
    assert "missing" in dict(S.stage2_rule(S.KEPT, 900, _p5(), float("nan")).lines)[
        "KL fp32, last 50 steps (RL mean)"]
    # the gate: thin is under 400
    assert S.stage2_rule(S.KEPT, S.THIN_GROUPS - 1, _p5(), 0.001).fired == 3
    assert S.stage2_rule(S.KEPT, S.THIN_GROUPS, _p5(), 0.001).fired == 4


def test_rule_text_names_the_new_conditions():
    assert "c+ / c-" in S.RULE_TEXT[3] and "fp32 KL" in S.RULE_TEXT[4]
    assert "floor" not in " ".join(S.RULE_TEXT.values())
    assert f"under {S.KL_MOVEMENT:g}" in S.RULE_TEXT[4]
    assert f"above {S.KL_MOVEMENT:g}" in S.RULE_TEXT[5]


def test_stage2_rule_refuses_a_primary5_without_every_c_row():
    for row in S.CANT_TELL_ROWS:
        p = _p5()
        del p[row]
        with pytest.raises(ValueError, match="primary 5 lacks"):
            S.stage2_rule(S.KEPT, 900, p, 0.001)


def test_gate_figure_and_lr_pick():
    # 40% mixed, weight 15 of 100, 16 prompts, 200 steps: 192 (short of 200)
    assert S.expected_groups(0.4, 15, 100, 16, 200) == pytest.approx(192)
    assert S.expected_groups(0.4, 25, 110, 16, 200) == pytest.approx(0.4 * 25 / 110 * 3200)
    assert S.lr_pick({1e-5: 200, 3e-5: 203}) == (1e-5, "tie (3 under 4 dev tasks): 1e-05")
    assert S.lr_pick({1e-5: 200, 3e-5: 204})[0] == 3e-5
    assert S.lr_pick({1e-5: 210, 3e-5: 200})[0] == 1e-5
    assert S.quantile([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    assert math.isnan(S.quantile([], 0.5))


def test_the_budget_fits_every_cap_and_max_hours():
    for sps in (35.0, 45.0, 58.0):
        b = S.plan_budget(sps)
        assert b.steps % 10 == 0 and 0 < b.steps <= 200
        assert b.main_cost <= S.MAIN_CAP + 1e-9 and b.stage2_cost <= S.STAGE2_CAP + 1e-9
        for e in S.main_experiments() + S.stage2_experiments():
            assert S.run_hours(e, b.steps, sps) <= S.MAX_HOURS - S.RESERVE_H
        # ten more steps would break a limit (the steps are the most that fit)
        more = b.steps + 10
        if b.steps < 200:
            over = (sum(S.run_hours(e, more, sps) for e in S.main_experiments()) * b.price
                    > S.MAIN_CAP or
                    sum(S.run_hours(e, more, sps) for e in S.stage2_experiments()) * b.price
                    > S.STAGE2_CAP or
                    any(S.run_hours(e, more, sps) > S.MAX_HOURS - S.RESERVE_H
                        for e in S.main_experiments() + S.stage2_experiments()))
            assert over
    # slower steps never allow more of them
    assert S.plan_budget(58).steps <= S.plan_budget(35).steps


def test_an_empty_quantity_reads_nan_not_an_error():
    q = S.Quantity("empty", ())
    assert math.isnan(q.value([])) and all(math.isnan(x) for x in q.bootstrap([]))
    one_side = S.Quantity("D", ("a", "a"), ("+", "+"))
    assert math.isnan(one_side.value([1, 0]))
    assert all(math.isnan(x) for x in one_side.bootstrap([1, 0]))


def test_k3_cap_is_the_experiment_files():
    """grpo-report prints the K = 3 follow-up's spend against K3_CAP; the runner enforces
    experiments/post10-k3-seed1.toml's cap_usd. One number, so the two must agree."""
    from pathlib import Path

    from tinytools.lambda_run import load_experiment

    exp, _ = load_experiment(Path(__file__).resolve().parents[1], "post10-k3-seed1")
    assert S.K3_CAP == exp.cap_usd
