"""grpo-k3-compare (tinytools.k3compare) on small made-up runs: the refusal when anything
but the inner steps differs, the clipped-share recompute, window alignment, pairing by
task id, and the command end to end; figures10's k-compare loader, title and render."""

import dataclasses
import json
import random

import pytest

from tinytools import figures10 as F
from tinytools import grpo as G
from tinytools import k3compare as K
from tinytools import rlreport as RR
from tinytools import rlstats as S
from tinytools.figures import CaptureError
from tinytools.plotting import DARK, LIGHT, styled


def record(label: str, inner: int, ablation: str, steps: int = 25) -> dict:
    s = json.loads(json.dumps(dataclasses.asdict(G.MAIN)))
    s.update(inner_steps=inner, steps=steps)
    return {"label": label, "arm": "rl", "seed": 1, "start": "A", "ablation": ablation,
            "settings": s, "start_check": {"start": "A"}, "start_tensor_digest": "a" * 64,
            "dtype": "bfloat16", "reference_sha256": "b" * 64,
            "train_files": {"train.jsonl": "c" * 64}, "plan_sha256": "d" * 64,
            "init_sha256": "e" * 64, "engine_batch": 64, "device": "cuda",
            "tokenizer": "Qwen/Qwen2.5-1.5B-Instruct", "tokenizer_revision": "f" * 40,
            "adapter_sha256": label * 2, "seconds": 600.0 * inner, "resumed_after": None}


def step(n: int, inner: int, rng: random.Random, reward: float | None = None) -> dict:
    r = {"step": n, "reward": rng.random() if reward is None else reward, "groups": 16,
         "mixed": rng.randint(0, 16), "kl": 0.01 * n, "short_declines": [n % 2, 10],
         "gen_seconds": 10.0, "update_seconds": 5.0 * inner, "c_plus": [1, 2],
         "c_minus": [0, 2]}
    if inner > 1:
        r["inner"] = [{"kl": 0.0, "loss": 0.0, "ratio_min": 1.0, "ratio_max": 1.0,
                       "clipped": 0.0}] + [
            {"kl": 0.0, "loss": 0.0, "ratio_min": 0.9, "ratio_max": 1.1 + 0.01 * k,
             "clipped": 0.0 if n % 3 else 0.01 * k} for k in range(1, inner)]
    return r


def rollouts(n_steps: int, ids_offset: int = 0) -> list[dict]:
    """Two groups of two replies a step: group 0 mixed (advantages +-0.7), group 1 all
    equal (0); reply j of group g has 3 + g tokens (+ the offset, to make ids differ)."""
    out = []
    for st in range(1, n_steps + 1):
        for slot in (0, 1):
            for j in (0, 1):
                out.append({"step": st, "slot": slot, "sample": j, "task": f"t{st}-{slot}",
                            "advantage": (0.7 if j else -0.7) if slot == 0 else 0.0,
                            "ids": list(range(3 + slot + (ids_offset if st == 1 else 0)))})
    return out


def write_run(d, rec, steps, rolls) -> None:
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps(rec))
    (d / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in steps))
    (d / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rolls))


def tree(tmp_path, n1=25, n3=25, k3_rec=None, ids_offset=0, seeds=True):
    base = tmp_path / "outputs" / "grpo"
    rng = random.Random(1)
    write_run(base / "A-rl-seed1", record("A-rl-seed1", 1, "", n1),
              [step(i, 1, rng) for i in range(1, n1 + 1)], rollouts(n1))
    write_run(base / "A-rl-k3-seed1", k3_rec or record("A-rl-k3-seed1", 3, "k3", n3),
              [step(i, 3, rng) for i in range(1, n3 + 1)], rollouts(n3, ids_offset))
    if seeds:  # main RL seeds 2-3: section 3's control (seed 1 is the K = 1 run)
        for sd in (2, 3):
            write_run(base / f"A-rl-seed{sd}", record(f"A-rl-seed{sd}", 1, "", n1),
                      [step(i, 1, rng) for i in range(1, n1 + 1)], rollouts(n1))
    return base


# -- 1. the refusal -------------------------------------------------------------------------

def test_only_inner_steps_may_differ():
    k1, k3 = record("A-rl-seed1", 1, ""), record("A-rl-k3-seed1", 3, "k3")
    assert K.settings_problems(k1, k3) == []
    bad = dict(k3, settings=dict(k3["settings"], lr=1e-5))
    got = K.settings_problems(k1, bad)
    assert any(p.startswith("setting lr") for p in got)
    assert any("plan_sha256 differs" == p for p in
               K.settings_problems(k1, dict(k3, plan_sha256="0" * 64)))
    assert any("inner_steps are 1 and 1" in p for p in
               K.settings_problems(k1, dict(k3, settings=dict(k3["settings"], inner_steps=1),
                                            ablation="")))
    # the recorded ablation field must agree with the settings
    assert K.settings_problems(k1, dict(k3, ablation="g16"))


def test_the_command_refuses_mismatched_runs(tmp_path):
    rec = record("A-rl-k3-seed1", 3, "k3")
    rec["settings"]["beta"] = 0.0
    tree(tmp_path, k3_rec=rec)
    with pytest.raises(SystemExit, match="refuses: setting beta"):
        K.run_compare(tmp_path, out_capture=tmp_path / "x.txt")
    assert not (tmp_path / "x.txt").exists()


def test_step1_pairing():
    p = K.step1_pairing(rollouts(2), rollouts(2))
    assert (p.replies, p.same_task, p.same_ids, p.identical) == (4, 4, 4, True)
    p = K.step1_pairing(rollouts(2), rollouts(2, ids_offset=1))
    assert (p.same_task, p.same_ids, p.identical) == (4, 0, False)
    p = K.step1_pairing(rollouts(2), rollouts(2)[:3])
    assert (p.k3_replies, p.same_ids, p.identical) == (3, 3, False)


# -- 4. the clipped share -------------------------------------------------------------------

def test_clipped_nonzero_arithmetic():
    assert K.clipped_nonzero(0.1, 1000, 250) == pytest.approx(0.4)
    assert K.clipped_nonzero(0.0, 1000, 250) == 0.0
    assert K.clipped_nonzero(0.0, 1000, 0) is None
    with pytest.raises(K.CompareError, match="no nonzero-advantage"):
        K.clipped_nonzero(0.01, 1000, 0)
    with pytest.raises(K.CompareError, match="more than"):
        K.clipped_nonzero(0.5, 1000, 400)


def test_step_tokens_count_ids_and_nonzero_advantages():
    # per step: group 0 (mixed) 3 + 3 tokens, group 1 (all equal) 4 + 4
    assert K.step_tokens(rollouts(2)) == {1: (14, 6), 2: (14, 6)}


def test_inner_rows_two_ways():
    rng = random.Random(0)
    steps = [step(i, 3, rng) for i in range(1, 7)]  # step 3 and 6 clip 1% / 2%
    tok = {1: (14, 6), 2: (14, 0), 3: (14, 7), 4: (14, 6), 5: (14, 6), 6: (14, 7)}
    steps[1]["inner"] = [dict(x, clipped=0.0) for x in steps[1]["inner"]]  # no mixed group
    rows = K.inner_rows(steps, tok, every=3)
    r = next(x for x in rows if (x.first, x.inner) == (1, 3))
    assert r.clipped_all == pytest.approx(0.02 / 3)
    # (b) over steps 1 and 3 (step 2 has no nonzero-advantage token): (0 + 0.02 * 14/7) / 2
    assert r.clipped_nonzero == pytest.approx(0.02)
    assert (r.steps_nonzero, r.steps_clipped, r.steps) == (2, 1, 3)
    # pooled: clipped tokens 0.02 x 14 over nonzero tokens 6 + 0 + 7
    assert r.clipped_pooled == pytest.approx(0.02 * 14 / 13)
    assert next(x for x in rows if (x.first, x.inner) == (1, 1)).ratio_max == 1.0


# -- 2./3. windows --------------------------------------------------------------------------

def test_windows_align_by_steps():
    rng = random.Random(0)
    a = K.train_windows([step(i, 1, rng) for i in range(1, 26)])
    assert [(w.first, w.last) for w in a] == [(1, 10), (11, 20), (21, 25)]
    assert a[0].minutes == pytest.approx(10 * 15 / 60)
    assert a[-1].short == (3, 50)  # odd steps 21, 23, 25
    b = K.train_windows([step(i, 3, rng) for i in range(1, 21)])
    pairs = K.align(a, b)
    assert [(x.last, None if y is None else y.last) for x, y in pairs] == \
        [(10, 10), (20, 20), (25, None)]
    c = K.train_windows([step(i, 3, rng) for i in range(1, 31)])
    with pytest.raises(K.CompareError, match="do not line up"):
        K.align(a, c)


def test_wall_marks():
    rng = random.Random(0)
    steps = [step(i, 1, rng, reward=i / 10) for i in range(1, 9)]  # 15 s a step, 2 min
    ms = K.wall_marks(steps, 0.5, 2.0, trailing=3)
    assert [(m.minute, m.steps, m.ended) for m in ms] == \
        [(0.5, 2, False), (1.0, 4, False), (1.5, 6, False), (2.0, 8, True)]
    assert ms[1].reward == pytest.approx((0.2 + 0.3 + 0.4) / 3)


# -- 5. pairing by task id ------------------------------------------------------------------

def scored(label, ours, one, bfcl):
    return RR.Scored(label, ours, one, bfcl, None)


def test_bootstrap_pairs_by_task_id():
    # K = 3 replied exactly as K = 1 on every task, but its file lists them in another
    # order: paired by id the difference is 0 on every resample; paired by file position
    # it is not.
    rng = random.Random(3)
    ours = [{"id": f"o{i}", "outcome": rng.choice(["right", "wrong value"])} for i in range(40)]
    bfcl = [{"id": f"b{i}", "category": "simple", "outcome": "right"} for i in range(4)]
    k1 = scored("k1", ours, [], bfcl)
    shuffled = scored("k3", list(reversed(ours)), [], list(reversed(bfcl)))
    q = RR.Q("x", "ours", tuple(range(40)), RR.right, S.Quantity("x", ("x",) * 40))
    got = K.k_diff(q, k1, K.paired_scorings(k1, shuffled))
    assert (got.diff, got.lo, got.hi) == (0.0, 0.0, 0.0)
    raw = K.k_diff(q, k1, shuffled)
    assert raw.diff == 0.0 and raw.hi - raw.lo > 10
    with pytest.raises(K.CompareError, match="same items"):
        K.paired_scorings(k1, scored("k3", ours[:-1], [], bfcl))
    with pytest.raises(K.CompareError, match="same items"):
        K.paired_scorings(k1, scored("k3", ours[:-1] + [dict(ours[0], id="new")], [], bfcl))


def test_category_quantities_follow_r5a():
    ours_t = [{"id": "a", "kind": "choose+fill"}, {"id": "b", "kind": "no tool fits"}]
    one_t = [{"id": "c", "subkind": "plain"}]
    bfcl = [{"id": "d", "category": "irrelevance"}, {"id": "e", "category": "simple"}]
    got = dict(K.category_quantities(ours_t, one_t, bfcl))
    assert got["choose+fill"].idx == (0,) and got["no tool fits"].idx == (1,)
    assert got["BFCL irrelevance"].idx == (0,) and got["BFCL simple"].idx == (1,)
    assert [n for n, _ in K.category_quantities(ours_t, one_t, bfcl)][:7] == \
        [RR.r5a_label(src, v) for src, _, v in RR.R5A_ROWS]


# -- the command end to end -----------------------------------------------------------------

def test_the_command_prints_every_section(tmp_path):
    tree(tmp_path)
    out = tmp_path / "cmp.txt"
    assert K.run_compare(tmp_path, out_capture=out) == 0
    text = out.read_text()
    for head in ("1. The two runs", "2. Training per 10 steps", "3. Reward against wall",
                 "4. K = 3's inner steps", "5. Held-out results", "6. Drift from the start",
                 "7. Rewarded declines"):
        assert head in text
    assert "inner_steps 1 -> 3" in text
    assert "step 1, same reply token ids       4 of 4" in text
    assert "Not scored on the test sets yet" in text
    assert "kl32.json missing" in text
    assert "control: RL seeds 1-3, per step" in text and "the seed spread)" in text
    assert "claim" not in text.replace("no claim is read", "")
    assert all(len(line) <= 74 for line in text.splitlines())


def test_the_command_refuses_without_the_seed_control(tmp_path):
    tree(tmp_path, seeds=False)
    with pytest.raises(SystemExit, match="seed control needs A-rl-seed2"):
        K.run_compare(tmp_path, out_capture=tmp_path / "x.txt")


def test_the_command_says_when_step1_differs(tmp_path):
    tree(tmp_path, ids_offset=1)
    out = tmp_path / "cmp.txt"
    assert K.run_compare(tmp_path, out_capture=out) == 1
    assert "0 of 4 (NOT identical" in out.read_text()


# -- figures10: k-compare -------------------------------------------------------------------

def krun(rewards, step_s):
    steps = [{"step": i + 1, "reward": r, "gen_seconds": step_s, "update_seconds": 0.0,
              "mixed": 0, "groups": 1, "kl": 0.0, "short_declines": [0, 0]}
             for i, r in enumerate(rewards)]
    return F.k_run(steps)


def floor(step_spread, minute_spread):
    return K.Floor((1, 2, 3), 20, 20.0, (0.5, 0.5 + step_spread, 0.5),
                   (0.5, 0.5, 0.5 + minute_spread))


@pytest.mark.parametrize("k1, k3, s1, s3, want", [
    ([0.5] * 20, [0.6] * 20, 60, 60, "More GRPO updates improve learning per step and per minute"),
    # K = 3 takes 3 min a step: at K = 1's end (20 min) it has done 6 steps
    ([0.5] * 10 + [0.9] * 10, [0.6] * 6 + [0.95] * 14, 60, 180,
     "More GRPO updates improve learning per step, but slow it per minute"),
    # K = 3 at 2 min a step: 10 steps (0.95) by K = 1's end, same 20-step mean (0.7)
    ([0.5] * 10 + [0.9] * 10, [0.95] * 10 + [0.45] * 10, 60, 120,
     "More GRPO updates improve learning per minute, but not per step"),
    # ahead per step; at K = 1's end (20 min) K = 3's 10 steps of 0.9 match K = 1's 0.9
    ([0.5] * 10 + [0.9] * 10, [0.9] * 20, 60, 120,
     "More GRPO updates improve learning per step, but not per minute"),
    ([0.5] * 20, [0.505] * 20, 60, 60,
     "More GRPO updates change learning neither per step nor per minute"),
    ([0.6] * 20, [0.5] * 20, 60, 60, "More GRPO updates slow learning per step and per minute"),
])
def test_k_compare_title_picks_wording_from_the_numbers(k1, k3, s1, s3, want):
    kc = F.KCompare(krun(k1, s1), krun(k3, s3), floor(0.02, 0.02))
    assert F.k_compare_title(kc) == want


def test_k_compare_title_reads_the_seed_spread():
    kc = F.KCompare(krun([0.5] * 20, 60), krun([0.53] * 20, 60), floor(0.05, 0.05))
    assert F.k_compare_title(kc).startswith("More GRPO updates change learning neither")
    kc = F.KCompare(kc.k1, kc.k3, floor(0.02, 0.02))
    assert F.k_compare_title(kc).startswith("More GRPO updates improve learning per step")
    # only the per-minute spread covers the difference: no direction per minute
    kc = F.KCompare(kc.k1, kc.k3, floor(0.02, 0.05))
    assert F.k_compare_title(kc) == ("More GRPO updates improve learning per step, but not "
                                     "per minute")
    # a difference equal to the spread is within it (a seed against another reads level)
    assert K.within(-0.0125, 0.0125) and not K.within(0.0126, 0.0125)


def test_k_compare_subtitle_and_equal_time_note():
    r1, r3 = krun([0.5] * 10 + [0.9] * 10, 60), krun([0.7] * 4 + [0.3] * 2 + [0.1] * 14, 180)
    kc = F.KCompare(r1, r3, floor(0.0, 0.5), 128, True)
    assert F.k_compare_subtitle(kc) == ("K = 1 vs. K = 3 \u00b7 Same initial batch \u00b7 One "
                                        "seed per setting \u00b7 128 replies per batch")
    assert "Initial batches differ" in F.k_compare_subtitle(
        F.KCompare(r1, r3, floor(0.0, 0.5), 128, False))
    with pytest.raises(CaptureError, match="batch"):
        F.k_compare_subtitle(F.KCompare(r1, r3, floor(0.0, 0.5)))
    # level at minute 20: K = 1 0.9 (20 steps), K = 3 (0.7*4 + 0.3*2)/6 (6 steps)
    ld = F.k_equal_time(kc)
    assert (ld.k1_at.steps, ld.k3_at.steps) == (20, 6)
    d = (0.7 * 4 + 0.3 * 2) / 6 - 0.9
    assert F.k_equal_time_note(kc) == (f"Difference \u2212{abs(d):.3f}, within the seed "
                                       "spread (0.500)")
    kc = F.KCompare(r1, r3, floor(0.0, 0.1), 128, True)
    assert "outside the seed spread (0.100)" in F.k_equal_time_note(kc)


def test_k_leads_per_minute_is_the_level_section_3_prints():
    # K = 1: 20 steps of 1 min; K = 3: 3 min a step, so 6 steps by minute 20
    r1, r3 = krun([0.5] * 10 + [0.9] * 10, 60), krun([0.7] * 4 + [0.3] * 2 + [0.1] * 14, 180)
    ld = K.leads(r1.records, r3.records)
    assert ld.minute == pytest.approx(20) and (ld.k1_at.steps, ld.k3_at.steps) == (20, 6)
    assert ld.per_minute == pytest.approx((0.7 * 4 + 0.3 * 2) / 6 - 0.9)
    marks = {m.minute: m for m in K.wall_marks(r3.records, 10, 20)}
    assert marks[20].reward == ld.k3_at.reward
    assert ld.per_step == pytest.approx((0.7 * 4 + 0.3 * 2 + 0.1 * 14) / 20 - 0.7)
    kc = F.KCompare(r1, r3, floor(0.0, 0.0))
    assert F.k_leads(kc) == (ld.per_step, ld.per_minute, ld.minute)


def test_seed_floor_and_cum_minutes():
    def st(rs, sec):
        return [{"step": i + 1, "reward": r, "gen_seconds": sec, "update_seconds": 0.0}
                for i, r in enumerate(rs)]
    seeds = {1: st([0.5, 0.7, 0.9], 60), 2: st([0.4, 0.6, 0.8], 60), 3: st([0.6] * 3, 120)}
    assert K.cum_minutes(seeds[3]) == [2.0, 4.0, 6.0]
    fl = K.seed_floor(seeds, 3, 2.0)
    assert fl.per_step == pytest.approx((0.7, 0.6, 0.6))
    assert fl.per_minute == pytest.approx((0.6, 0.5, 0.6))  # seed 3 has 1 step by then
    assert fl.step_spread == pytest.approx(0.1) and fl.minute_spread == pytest.approx(0.1)
    with pytest.raises(K.CompareError):
        K.seed_floor(seeds, 4, 2.0)


def test_section4_agrees_with_r4a_inner_rows():
    rng = random.Random(0)
    steps = [step(i, 3, rng) for i in range(1, 13)]
    tok = {i: (14, 6) for i in range(1, 13)}
    rows = K.inner_rows(steps, tok)
    K.r4a_agrees(steps, rows)
    bad = [dataclasses.replace(r, clipped_all=r.clipped_all + 0.01) if r.inner == 3 else r
           for r in rows]
    with pytest.raises(K.CompareError, match="r4a"):
        K.r4a_agrees(steps, bad)


def test_k_compare_refuses_without_the_k3_run(tmp_path):
    base = tree(tmp_path)
    import shutil
    shutil.rmtree(base / "A-rl-k3-seed1")
    with pytest.raises(CaptureError, match="not in"):
        F.load_k_compare(base)
    with pytest.raises(CaptureError):
        F.figure_k_compare(LIGHT, None, out=tmp_path)


def test_k_compare_refuses_mismatched_runs(tmp_path):
    rec = record("A-rl-k3-seed1", 3, "k3")
    rec["seed"] = 2
    base = tree(tmp_path, k3_rec=rec)
    with pytest.raises(CaptureError, match="seed differs"):
        F.load_k_compare(base)


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_k_compare_renders(tmp_path, theme):
    base = tree(tmp_path, n1=25, n3=25)
    kc = F.load_k_compare(base)
    assert "k-compare" in F.NAMES
    with styled(theme):
        p = F.figure_k_compare(theme, kc, out=tmp_path / "fig")
    assert p.exists() and p.name == f"k-compare-{theme.name}.png"
    alt = F.k_compare_alt(kc)
    assert "One seed each" in alt and "blue" in alt and "diamonds" in alt
    assert alt.startswith(F.k_compare_title(kc))
    # the batch from run.json's settings; the step-1 check from the rollouts
    assert kc.batch == 16 * 8 and kc.same_first is True


def test_no_finished_step_by_the_shorter_runs_end():
    # quick runs: K = 1 ends at 3 min, K = 3's first step takes 4
    r1, r3 = krun([0.0] * 3, 60), krun([0.0] * 3, 240)
    ld = K.leads(r1.records, r3.records)
    assert ld.k3_at.steps == 0 and ld.per_minute is None
    with pytest.raises(CaptureError, match="no step"):
        F.k_leads(F.KCompare(r1, r3, floor(0.0, 0.0)))
    with pytest.raises(K.CompareError, match="no step"):
        K.seed_floor({1: r1.records, 3: r3.records}, 3, 3.0)
