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
