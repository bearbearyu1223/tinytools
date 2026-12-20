"""T2's start-state schedule: one list per seed, the same for every arm; the gate set
never in it; D14 (a)'s half/half L/R draw; D15's X on X-eligible injected tasks only
(never F5 ask); prefix-stable; no task twice before the pool is spent."""

from collections import Counter

import pytest

from tinytools import curriculum as C
from tinytools import epgrpo as P
from tinytools import gates as G
from tinytools import idtasks as IT
from tinytools import workflows as wf


@pytest.fixture(scope="module")
def splits():
    return wf.generate(wf.DEFAULT_SEED)


@pytest.fixture(scope="module")
def pool_gate(splits):
    return C.pool_and_gate(splits)


def test_same_pairs_for_every_arm_of_a_seed(pool_gate, splits):
    """The schedule takes no arm: RL, the control and the SFT arms of seed N all read
    the one list, whichever builds it (run_schedule is what ep-grpo reads)."""
    pool, _ = pool_gate
    for seed in G.SCHEDULE_SEEDS:
        by_arm = {arm: P.run_schedule(pool, seed, P.MAIN) for arm in (*P.ARMS, "sft")}
        digests = {a: s.digest() for a, s in by_arm.items()}
        assert len(set(digests.values())) == 1
        assert by_arm["rl"].steps == by_arm["control"].steps
        assert C.for_seed(seed, P.MAIN.steps, splits=splits).digest() == digests["rl"]
    assert len({P.run_schedule(pool, s, P.MAIN).digest() for s in (1, 2, 3)}) == 3


def test_no_gate_task_in_any_schedule(pool_gate):
    pool, gate_ids = pool_gate
    assert len(pool) == 4880 and len(gate_ids) == 120
    for seed in G.SCHEDULE_SEEDS:
        whole = C.build(pool, seed, 305)  # the whole pool, once
        assert C.gate_tasks_in(whole, gate_ids) == 0
        assert len({p.task_id for p in whole.pairs}) == 4880  # no repeats in a pass
    # the check counts what it should: a schedule over all of train meets gate tasks
    everything = [t for t in wf.generate(wf.DEFAULT_SEED)["train"] if t["kind"] in IT.KINDS]
    assert C.gate_tasks_in(C.build(everything, 1, 400), gate_ids) > 0


def test_starts_follow_d14_and_d15(pool_gate):
    pool, _ = pool_gate
    by_id = {t["id"]: t for t in pool}
    s = C.build(pool, 1, 170)
    assert C.x_problems(s) == []
    for p in s.pairs:
        t = by_id[p.task_id]
        if p.start == G.X:
            assert G.x_eligible(t) and t["kind"] != wf.ASK
        if G.x_eligible(t):
            assert p.start in (G.X, G.R)  # D15: an L draw became X
        if t["kind"] == wf.ASK and t["inject"]:
            assert p.start in (G.L, G.R)  # F5 ask keeps L (H7)
    # half/half: L or X on about half the groups, overall and per family (2,720 draws)
    c = Counter(p.start for p in s.pairs)
    assert abs((c[G.L] + c[G.X]) / len(s.pairs) - 0.5) < 0.04
    for f, row in C.family_counts(s).items():
        n = sum(row.values())
        assert abs((row[G.L] + row[G.X]) / n - 0.5) < 0.08, f
    assert {G.L, G.X, G.R} <= set(c)


def test_without_d15_x_never_appears(pool_gate):
    pool, _ = pool_gate
    on, off = C.build(pool, 2, 50), C.build(pool, 2, 50, d15=False)
    assert G.X not in {p.start for p in off.pairs}
    # the same draws: X exactly where an L landed on an X-eligible task
    assert [p.task_id for p in on.pairs] == [p.task_id for p in off.pairs]
    for a, b in zip(on.pairs, off.pairs, strict=True):
        assert (a.start == G.X) == (b.start == G.L and a.inject and a.kind != wf.ASK)


def test_near_all_branch_turns_l_into_r(pool_gate):
    pool, _ = pool_gate
    s = C.build(pool, 1, 60, near_all=("F2",))
    assert all(p.start == G.R for p in s.pairs if p.family == "F2")
    assert any(p.start == G.L for p in s.pairs if p.family != "F2")


def test_prefix_stable_and_distinct_within_a_step(pool_gate):
    pool, _ = pool_gate
    short, long_ = C.build(pool, 3, 70), C.build(pool, 3, 400)
    assert long_.steps[:70] == short.steps
    for st in long_.steps:  # 400 steps cross into the second pass
        assert len({p.task_id for p in st}) == len(st) == G.GROUPS_PER_STEP


def test_halves_and_counts(pool_gate):
    pool, _ = pool_gate
    s = C.build(pool, 1, 7, per_step=3)
    assert len(s.half(1)) == 3 and len(s.half(2)) == 4
    assert s.half(1) + s.half(2) == s.steps
    with pytest.raises(ValueError):
        s.half(3)
    rows = C.step_counts(s)
    assert all(sum(r.values()) == 3 for r in rows)
    assert sum(sum(r.values()) for r in C.family_counts(s).values()) == 21


def test_quick_schedule_is_the_same_order(pool_gate):
    """Quick mode's pairs are the same seed's order and draws, 4 a step."""
    pool, _ = pool_gate
    q = P.run_schedule(pool, 1, P.QUICK)
    main = C.build(pool, 1, 1)
    assert [p for p in q.pairs] == list(main.steps[0][:8])


def test_report_fits(pool_gate):
    from tinytools.report import Report

    pool, gate_ids = pool_gate
    rep = Report("t")
    C.report_schedule(rep, C.build(pool, 1, 3), gate_ids, per_step=True)  # strict width
