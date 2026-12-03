"""grpo-report's r5b tables (tinytools.rlreport): every row fits 74 columns with three
seed pairs, and Primary 5's readings print as one short token each."""

import itertools

import pytest

from tinytools import rlreport as R
from tinytools import rlstats as S
from tinytools.report import Report


def test_reading_tokens_keep_each_margin_label_apart():
    def mk(lo, hi):
        return S.Diff("q", "RL", "SFT-same", 0.0, 0.0, lo, hi, (0.0, 0.0, 0.0))

    assert R.reading_token(S.margin_label(mk(-3, 4))) == "match"
    assert R.reading_token(S.margin_label(mk(1, 4))) == "both"
    assert R.reading_token(S.margin_label(mk(2, 9))) == "differ"
    assert R.reading_token(S.margin_label(mk(-6, 4))) == "can't tell"
    assert len(set(R.READING_TOKENS.values())) == len(R.READING_TOKENS)


def test_r5b_tables_fit_74_columns_with_three_seed_pairs(tmp_path, monkeypatch):
    # Two-digit worst cases with three seed pairs, cycling through all four readings
    # (the SFT-same table) and claim / no claim (the others).
    shapes = itertools.cycle([
        (-22.3, -29.0, -13.5, (-22.0, -11.0, -15.0)),   # differ
        (+1.9, -3.5, +7.4, (-12.0, +16.0, +10.0)),      # can't tell
        (-2.3, -3.2, -1.4, (-2.0, -3.0, -2.0)),         # both
        (+0.4, -1.2, +2.0, (+1.0, -1.0, +0.0)),         # match
        (+97.5, +95.2, +99.9, (+97.0, +98.0, +99.0)),   # claim
    ])

    def fake_diff(qs, key, arms, a, b):
        diff, lo, hi, pairs = next(shapes)
        return S.Diff(key, a, b, diff, 0.0, lo, hi, pairs)

    monkeypatch.setattr(R, "_diff", fake_diff)
    out = tmp_path / "r.txt"
    rep = Report("t", out=out)  # tests raise on a line over 74 columns
    arms = {arm: [object()] * 3 for arm in R.ARMS}
    diffs = R._r5b(rep, arms, qs=None)
    rep.close()
    lines = out.read_text().splitlines()
    assert max(len(x) for x in lines) <= 74
    # the SFT-same table: one line per row, each ending in its reading token
    start = lines.index("  RL - SFT-same:")
    keys = [k for _, ks in R.PRIMARIES for k in ks]
    rows = lines[start + 3:start + 3 + len(keys)]
    for key, line in zip(keys, rows, strict=True):
        assert line.startswith("  ") and key in line
        d = diffs[("rl", "sftsame", key)]
        assert line.endswith(R.reading_token(S.margin_label(d)))
    assert {line.split("  ")[-1].strip() for line in rows} == set(R.READING_TOKENS.values())


def test_strip_counts():
    def g(kind, rewards):
        return [{"kind": kind, "reward": r} for r in rewards]
    groups = {"a": g("one tool, doesn't fit", [0, 1]), "b": g("one tool, fits", [1, 1]),
              "c": g("one tool, fits", [0, 1]), "d": g("choose+fill", [0, 1]),
              "e": g("tricky arguments", [0, 0])}
    assert R.strip_counts(groups) == {"groups": 5, "mixed": 3, "one_tool": 3,
                                      "one_tool_mixed": 2, "fits": 2, "fits_mixed": 1}


def test_seed_mean_pct():
    assert R.seed_mean_pct([762, 756], 800) == (100 * 762 / 800 + 100 * 756 / 800) / 2
    assert R.seed_mean_pct([1, 0, 1], 200) == pytest.approx(1 / 3)


# -- r7b: stage 2's comparison, on fakes ---------------------------------------------------

def _fake_qs(n_items):
    """Every key r7b and the verdict read, as plain shares of 'right' over ours' items."""
    keys = {k for _, ks in R.PRIMARIES for k in ks}
    q = S.Quantity("x", ("x",) * n_items)
    return {k: R.Q(k, "ours", tuple(range(n_items)), R.right, q) for k in keys}


def _sc(label, rights):
    return R.Scored(label, [{"id": f"t{i}", "outcome": "right" if r else "no call"}
                            for i, r in enumerate(rights)], [], [], None)


def test_paired_seeds_pair_seed_n_with_seed_n_only():
    assert R.paired_seeds([1], [1, 2, 3], [1, 2, 3]) == [1]
    assert R.paired_seeds([1, 2, 3], [1, 3], [1, 2, 3]) == [1, 3]
    assert R.paired_seeds([2], [1, 3], [2]) == []


def test_ablation_diffs_are_ablation_minus_rl_by_seed():
    qs = _fake_qs(10)
    abl = [_sc("a1", [1] * 8 + [0] * 2), _sc("a2", [1] * 6 + [0] * 4)]
    rl = [_sc("r1", [1] * 5 + [0] * 5), _sc("r2", [1] * 7 + [0] * 3)]
    d = R.ablation_diffs(qs, ["D_R"], abl, rl, "G=16")["D_R"]
    assert d.diff == pytest.approx(100 * ((0.8 + 0.6) / 2 - (0.5 + 0.7) / 2))
    assert d.pairs == pytest.approx((30.0, -10.0))
    assert not d.claim  # the seed pairs disagree in sign
    with pytest.raises(ValueError):  # one ablation seed against three RL seeds: refused
        R.ablation_diffs(qs, ["D_R"], abl[:1], rl, "G=16")


def _print(tmp_path, abl_seeds, abl_rights=0.9):
    n = 40
    qs = _fake_qs(n)
    fits = R.Q(R.FITS_RIGHT, "ours", tuple(range(n)), R.right,
               S.Quantity(R.FITS_RIGHT, ("x",) * n))
    arms = {"start": [_sc(f"s{s}", [i < 20 for i in range(n)]) for s in (1, 2, 3)],
            "rl": [_sc(f"r{s}", [i < 30 + s for i in range(n)]) for s in (1, 2, 3)]}
    seeds_of = {"start": [1, 2, 3], "rl": [1, 2, 3]}
    runs = [_sc(f"g{s}", [i < int(n * abl_rights) for i in range(n)]) for s in abl_seeds]
    out = tmp_path / "r.txt"
    rep = Report("t", out=out)  # tests raise on a line over 74 columns
    rep.section(R.R7B_TITLE)
    diffs = R.print_r7b(rep, "g16", runs, list(abl_seeds), arms, seeds_of, qs, fits,
                        bar=10.0, main_verdict=S.READ_TOOL)
    rep.close()
    return out.read_text(), diffs


def test_r7b_interim_prints_no_claim_and_no_verdict(tmp_path):
    text, diffs = _print(tmp_path, [1])
    lines = text.splitlines()
    assert max(len(x) for x in lines) <= 74
    assert "seeds 1 of 3: interim, no claim" in text
    assert "withheld (seeds 1 of 3)" in text
    # seed 1 pairs with RL seed 1 only: 36 vs 31 of 40 right
    assert diffs["ours call right"].pairs == pytest.approx((100 * (36 - 31) / 40,))
    assert diffs["ours call right"].claim  # it would be one; the table must not say so
    table = lines[lines.index("  G=16 - RL:") + 3:]
    assert all(not ln.endswith("claim") for ln in table if ln.startswith("  1 "))
    assert "  RL, levels:" in lines and "  G=16, levels:" in lines


def test_r7b_with_seeds_1_to_3_claims_and_reads_the_ablations_verdict(tmp_path):
    text, diffs = _print(tmp_path, [1, 2, 3])
    lines = text.splitlines()
    assert max(len(x) for x in lines) <= 74
    assert "seeds 1-3: complete" in text
    row = next(ln for ln in lines if ln.startswith("  1 ours call right") and "[" in ln)
    assert row.endswith("claim") and diffs["ours call right"].claim
    assert any(ln.startswith("  verdict at G=16") and "withheld" not in ln for ln in lines)
    assert any(ln.startswith("  D_R at G=16") for ln in lines)


def test_bad_declines_counts_declines_the_reward_would_score_0():
    ours = [{"outcome": "declined", "reward": 1.0}, {"outcome": "declined", "reward": 0.0},
            {"outcome": "right", "reward": 1.0}]
    one = [{"outcome": "declined", "reward": 1.0}, {"outcome": "called anyway", "reward": 0.0}]
    bfcl = [{"outcome": "declined", "reply": "No function fits.", "hit_cap": False},
            {"outcome": "declined", "reply": "  ", "hit_cap": False},
            {"outcome": "declined", "reply": "Let me think" * 50, "hit_cap": True},
            {"outcome": "called anyway", "reply": "<tool_call>", "hit_cap": True}]
    assert R.bad_declines(R.Scored("x", ours, one, bfcl, None)) == (3, 6)
    assert len(f"  {R.DECLINES_LABEL:<34} 0 of 7141 (all arms, seeds, sets)") <= 74
