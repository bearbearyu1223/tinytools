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
    prims = [p for p, ks in R.PRIMARIES for _ in ks]
    for prim, key, line in zip(prims, keys, rows, strict=True):
        assert line.startswith("  ") and key in line
        d = diffs[("rl", "sftsame", key)]
        if R.primary5(f"{prim} {key}"):
            assert line.endswith(R.reading_token(S.margin_label(d)))
        else:  # row 1: primary 5 doesn't read it
            assert line.endswith(R.DESCRIPTION)
    read = [line for k, line in zip(keys, rows, strict=True)
            if R.primary5(f"{prims[keys.index(k)]} {k}")]
    assert {line.split("  ")[-1].strip() for line in read} == set(R.READING_TOKENS.values())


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


DESCRIBED = ["1 ours call right", "3 R no-fit decl", "3 1t D", "3 1t c+", "3 1t c-"]


def test_primary5_reads_rows_2_and_4_and_primary_3s_d_r_d_near_c_plus_c_minus(tmp_path,
                                                                            monkeypatch):
    # the one rule figures10 imports: rows 2 and 4, primary 3's D_R, D_near and their c+
    # and c- (on R, near-miss pairs); every other row is description, as section 4 says
    keys = [f"{p} {k}" for p, ks in R.PRIMARIES for k in ks]
    assert [k for k in keys if not R.primary5(k)] == DESCRIBED
    assert [k.split(" ", 1)[1] for k in keys if k.startswith("3 ") and R.primary5(k)] == [
        k for k in R.PRIMARIES[2][1] if k in R.PRIMARY5]
    assert set(R.PRIMARY5) <= set(R.PRIMARIES[2][1])
    from tinytools import figures10 as F
    assert F.primary5 is R.primary5

    def fake_diff(qs, key, arms, a, b):  # 'both' everywhere: every row would read it
        return S.Diff(key, a, b, -2.0, 0.0, -3.0, -1.0, (-2.0, -3.0, -1.0))

    monkeypatch.setattr(R, "_diff", fake_diff)
    out = tmp_path / "r.txt"
    rep = Report("t", out=out)
    R._r5b(rep, {arm: [object()] * 3 for arm in R.ARMS}, qs=None)
    rep.close()
    text = out.read_text()
    lines = text.splitlines()
    start = lines.index("  RL - SFT-same:")
    rows = lines[start + 3:start + 3 + len(keys)]
    for key, row in zip(keys, rows, strict=True):
        assert key in row
        assert row.split()[-1] == (R.DESCRIPTION if key in DESCRIBED else "both"), row
    # the other comparisons keep their claim column on every row
    other = lines.index("  RL - start:")
    assert all(x.split()[-1] == "claim" for x in lines[other + 3:other + 3 + len(keys)])
    legend = " ".join(x.strip() for x in lines)
    assert "Read on rows 2 and 4, and on primary 3's D_R, D_near and their c+ and c-" in legend
    assert "The rows marked descr. (row 1, declining on R, the whole one-tool test) are " \
           "description only." in legend
    # figures10 parses the new rows and refuses 'descr.' on a row primary 5 reads
    from tinytools.figures import CaptureError
    d = F.parse_r5b(text)
    assert [k for k, r in d["RL - SFT-same"].items() if r.reading == R.DESCRIPTION] == DESCRIBED
    bad = text.replace(rows[1], rows[1][:-len("both")] + R.DESCRIPTION)
    with pytest.raises(CaptureError, match="reading 'descr.'"):
        F.parse_r5b(bad)


def test_minutes_prints_as_the_captures_do():
    assert R.minutes(3466.9945632960003) == "57.8"  # RL seed 1's run.json, its capture 57.8
    assert R.minutes(130.92156197399981) == "2.2"   # SFT-same seed 1's train.json, 2.2
    assert R.minutes(None) == "-"


def _fake_runs(base, lab, seconds):
    import json as _json
    for (arm, seed), sec in seconds.items():
        d = base / lab[arm](seed)
        d.mkdir(parents=True, exist_ok=True)
        (d / R.WALL_RECORD[arm]).write_text(_json.dumps({"seconds": sec}))


def test_wall_times_read_each_runs_own_record(tmp_path):
    lab = R.labels_for("A", {})
    _fake_runs(tmp_path, lab, {("rl", 1): 3466.99, ("control", 1): 4491.5,
                               ("sftsame", 1): 130.9, ("sftsame", 2): 129.9})
    # an RL run with a train.json only is not an RL record
    (tmp_path / lab["rl"](2)).mkdir()
    (tmp_path / lab["rl"](2) / "train.json").write_text('{"seconds": 1.0}')
    got = R.wall_times(tmp_path, lab)
    assert got == {("rl", 1): 3466.99, ("control", 1): 4491.5, ("sftsame", 1): 130.9,
                   ("sftsame", 2): 129.9}


def test_r4_prints_the_wall_times_per_seed_in_74_columns(tmp_path):
    import json as _json
    lab = R.labels_for("A", {})
    secs = {(a, s): v for a, vs in (("rl", (3466.99, 3451.55, 3632.63)),
                                    ("control", (4491.53, 3789.93, 3730.92)),
                                    ("sftsame", (130.92, 129.92, 129.18)))
            for s, v in zip(R.SEEDS, vs, strict=True)}
    _fake_runs(tmp_path, lab, secs)
    for arm in ("rl", "control"):  # r4a's table needs a steps log per run
        for s in R.SEEDS:
            rec = {"reward": 0.5, "kl": 0.01, "c_plus": [1, 2], "c_minus": [0, 2],
                   "mixed": s, "groups": 16}
            (tmp_path / lab[arm](s) / "steps.jsonl").write_text(
                "\n".join(_json.dumps(dict(rec, step=i)) for i in range(1, 11)) + "\n")
    out = tmp_path / "r.txt"
    rep = Report("t", out=out)
    R._r4(rep, tmp_path, lab, {a: list(R.SEEDS) for a in R.ARMS}, tmp_path,
          tmp_path / "no-ledger.csv")
    rep.close()
    lines = out.read_text().splitlines()
    i = lines.index("  training wall time, min    RL  control  SFT-same")
    assert lines[i + 2:i + 5] == ["  seed 1                   57.8     74.9       2.2",
                                  "  seed 2                   57.5     63.2       2.2",
                                  "  seed 3                   60.5     62.2       2.2"]
    assert "SFT-same = SFT on the same prompts." in lines[i + 5]
    j = lines.index("  mixed groups, steps 1-10  seed 1  seed 2  seed 3  pooled  share")
    assert lines[j + 2:j + 4] == ["  RL                        10/160  20/160  30/160  60/480  12.5%",
                                  "  control                   10/160  20/160  30/160  60/480  12.5%"]
    assert max(len(x) for x in lines) <= 74


def test_r5a_label_is_the_reports_row_name():
    from tinytools import onetool_tasks as ot
    from tinytools import tasks
    assert R.r5a_label("ours", tasks.CHOOSE) == "choose+fill"
    assert R.r5a_label("onetool", ot.VERB) == "1t operation verb"
    assert R.r5a_label("bfcl", "irrelevance") == "BFCL irrelevance"


def test_verdict_order_note_is_the_rule_tables_order():
    assert R.VERDICT_ORDER == ("Evaluated in order: read the tool; reads the app, not the "
                               "operation; flipped the rule; kept the habit; inconclusive. "
                               "The first that holds is printed.")


def test_bad_declines_ties_a_decline_to_the_rewards_rule():
    # an ours decline that ended at another stop token: classified declined, rewarded 0
    from tinytools import grpo as G
    from tinytools import tasks
    from tinytools.checkers import check_reply
    from tinytools.classify import DECLINED

    t = {"id": "nofit-1", "kind": tasks.NO_FIT, "reference": None}
    text = "None of these tools can do that."

    def row(ended):
        return {"id": t["id"], "reply": text, "ended": ended,
                "outcome": check_reply(text, t["reference"]).outcome,
                "reward": G.reward(t, text, ended)}

    good, other = row(G.ENDED_TURN), row(G.ENDED_OTHER)
    assert good["outcome"] == other["outcome"] == DECLINED
    assert (good["reward"], other["reward"]) == (1.0, 0.0)
    assert R.bad_declines(R.Scored("x", [good, other], [other], [], None)) == (2, 3)


def _steps(mixed_per_step, groups=16):
    return [{"step": k, "mixed": m, "groups": groups}
            for k, m in enumerate(mixed_per_step, 1)]


def test_mixed_windows_pool_ten_steps_and_the_last_window_spans_its_own_steps():
    ws = R.mixed_windows(_steps([1] * 10 + [2] * 10 + [3] * 5))
    assert [(w.step, w.mixed, w.groups) for w in ws] == [(10, 10, 160), (20, 20, 160),
                                                         (25, 15, 80)]
    last = R.last_mixed({1: _steps([1] * 20), 2: _steps([0] * 10 + [3] * 10)})
    assert (last.first_step, last.last_step) == (11, 20)
    assert {s: w.mixed for s, w in last.per_seed.items()} == {1: 10, 2: 30}
    assert (last.pooled.mixed, last.pooled.groups) == (40, 320)
    assert R.last_mixed({1: _steps([1] * 25)}).first_step == 21  # a short last window
    with pytest.raises(ValueError, match="different steps"):
        R.last_mixed({1: _steps([1] * 20), 2: _steps([1] * 30)})


def test_mixed_rows_print_each_seed_and_the_pooled_share(tmp_path, monkeypatch):
    # the post's numbers: RL 15 / 31 / 15 of 160 in steps 161-170, pooled 61/480 = 12.7%
    def arm(last10):  # 160 steps with none mixed, then each seed's last-window total
        return R.last_mixed({s: _steps([0] * 160 + [m // 10 + (k < m % 10) for k in range(10)])
                             for s, m in last10.items()})
    rl, control = arm({1: 15, 2: 31, 3: 15}), arm({1: 98, 2: 62, 3: 66})
    head, rows, seeds = R.mixed_rows({"rl": rl, "control": control})
    assert head == "mixed groups, steps 161-170" and seeds == [1, 2, 3]
    assert rows[0] == ["RL", "15/160", "31/160", "15/160", "61/480", "12.7%"]
    assert rows[1] == ["control", "98/160", "62/160", "66/160", "226/480", "47.1%"]
    monkeypatch.setenv("TINYTOOLS_STRICT_WIDTH", "1")
    rep = Report("t", out=tmp_path / "r.txt")
    R._r4_mixed(rep, {"rl": rl, "control": control})  # raises on a line over 74 columns
    rep.close()
    with pytest.raises(ValueError, match="last windows differ"):
        R.mixed_rows({"rl": rl, "control": R.last_mixed({1: _steps([1] * 20)})})


def test_shortcut_rows_count_each_loophole_exactly_and_pool_the_seeds():
    # A single short decline among hundreds is what the captures' whole percents round to 0%.
    def recs(per_step):  # per_step: (short, bare, declines) for each step
        return [{"step": i + 1, "short_declines": [s, d], "json_costumes": [b, d]}
                for i, (s, b, d) in enumerate(per_step)]

    steps_of = {"rl": {1: recs([(0, 0, 30)] * 122 + [(1, 0, 33)] + [(0, 0, 30)] * 47),
                       2: recs([(0, 0, 20)] * 170)},
                "control": {1: recs([(2, 1, 15)] * 3)}}
    rows = R.shortcut_rows(steps_of)
    assert rows == [["RL 1", "5,103", "1", "0"], ["RL 2", "3,400", "0", "0"],
                    ["RL pooled", "8,503", "1", "0"], ["control 1", "45", "6", "3"]]
    bad = {"rl": {1: [{"step": 1, "short_declines": [0, 3], "json_costumes": [0, 4]}]}}
    with pytest.raises(ValueError, match="decline counts differ"):
        R.shortcut_rows(bad)
