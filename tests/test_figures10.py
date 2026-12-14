"""Post 10's figure parsers and takeaways, on copies of the captures as they stood with
seeds 1-2 (tests/fixtures/post10/), and the palette checks."""

import json
import math
from pathlib import Path

import pytest

from tinytools import figures10 as F
from tinytools import rlreport as R
from tinytools.figures import CaptureError
from tinytools.plotting import DARK, LIGHT

FIX = Path(__file__).parent / "fixtures" / "post10"
REPORT = (FIX / "grpo-report-seeds12.txt").read_text()
# seeds 1-3, with the rows added for the figures (r1b's rule and strip, r4a's and r5a's
# seed means, r5c's domain identity read for F6)
REPORT3 = (FIX / "grpo-report-seeds123.txt").read_text()
TASKS = (FIX / "tasks-onetool.txt").read_text()


# -- the palette ---------------------------------------------------------------------

@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_palette_passes_both_themes(theme):
    assert F.palette_problems(theme) == []


def test_contrast_and_distance_basics():
    assert F.contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert F.distance("#2a78d6", "#2a78d6", "deutan") == 0
    # a mid grey next to the control's green is what the reference grey avoids
    assert F.distance("#898781", "#1baf7a", "deutan") < F.MIN_DISTANCE


def test_palette_check_catches_a_bad_grey(monkeypatch):
    monkeypatch.setitem(F.GREY, "light", "#898781")
    assert any("control and ref" in p for p in F.palette_problems(LIGHT))


# -- grpo-report ------------------------------------------------------------------------

def test_parse_r1():
    g = F.parse_r1(REPORT)
    assert (g.task, g.kind) == ("onetool-train-1313", "one tool, doesn't fit")
    assert g.request == "Create a new contact: Farid Tanaka, phone +1-555-171-8093."
    assert g.tools == ("get_calendar_event",)
    assert g.rule.startswith("1 if declined (non-empty, no tag, ends at <|im_end|>")
    assert [r.reward for r in g.replies] == [0, 1, 0, 0, 0, 0, 0, 0]
    assert g.replies[1].advantage == 2.47 and g.replies[0].advantage == -0.35
    assert (g.mean, g.std) == (0.125, 0.354)


def test_parse_r1_refuses_a_wrong_mean():
    bad = REPORT.replace("0.125, 0.354", "0.250, 0.354")
    with pytest.raises(CaptureError, match="mean"):
        F.parse_r1(bad)


def test_parse_r2b_and_start_rates():
    sc = F.parse_r2b(REPORT)
    assert sc.seeds == (1, 2)
    assert sc.rows["ours one tool, fits"] == ((458, 500), (487, 500))
    assert sc.rate(F.BFCL_PLUS, 0) == (34, 540)
    ours, bfcl, _ = F.start_rates(sc)
    assert ours[0].c_plus == pytest.approx(91.6) and ours[0].c_minus == pytest.approx(64.4)
    assert bfcl[1].c_minus == 0


def test_r2b_agrees_with_r5c():
    F.f3_check(F.parse_r2b(REPORT), F.parse_r5c(REPORT))


def test_f3_check_refuses_disagreement():
    text = REPORT.replace("start                94.5  76.3  +18.2",
                          "start                90.5  72.3  +18.2")
    with pytest.raises(CaptureError, match="r2b gives"):
        F.f3_check(F.parse_r2b(text), F.parse_r5c(text))


def test_parse_r5a():
    rc = F.parse_r5a(REPORT)
    assert rc.seeds["rl"] == (1, 2)
    assert rc.counts["start"]["choose+fill"] == (600, (562, 550))
    m, per = rc.level("rl", ("choose+fill", "tricky arguments"))
    assert per == [100 * 762 / 800, 100 * 756 / 800]
    assert rc.n(("1t plain", "1t operation verb")) == 500


def test_parse_r5b_and_levels_agree():
    d = F.parse_r5b(REPORT)
    row = d["RL - start"]["1 ours call right"]
    assert (row.diff, row.lo, row.hi, row.pairs, row.claim) == (8.5, 6.8, 10.4, (8, 9), True)
    assert d["RL - SFT-same"]["4 BFCL D"].reading == "can't tell"
    assert d["control - start"]["2 ours no-fit decl"].claim is False
    F.f5_check(F.parse_r5a(REPORT), d)


def test_parse_r5c():
    rf = F.parse_r5c(REPORT)
    assert rf.ours["rl"] == F.Rates(98.4, 3.0)
    assert rf.bfcl["sftsame"] == F.Rates(98.7, 22.5)
    assert rf.refs["untrained"] == F.Rates(99.8, 31.9)
    assert rf.refs["rerun"] == F.Rates(89.6, 5.7)


def test_parse_r5c_missing_reference_is_none():
    text = REPORT.replace("one-tool rerun               89.6             5.7  +83.9",
                          "one-tool rerun                  -               -      -")
    assert F.parse_r5c(text).refs["rerun"] is None


def test_setup_seeds():
    assert F.setup_seeds(REPORT) == {"start": [1, 2], "RL": [1, 2], "control": [1, 2],
                                     "SFT-same": [1, 2]}


def test_parse_examples():
    ex = F.parse_examples(TASKS)
    nm = ex["near miss"]
    assert (nm.offered, nm.needs) == ("cancel_calendar_event", "update_calendar_event")
    assert nm.request == 'Move "Coffee with Ben Carter" to March 21st.'


# -- the takeaways --------------------------------------------------------------------

def test_takeaways_from_the_fixture():
    rf = F.parse_r5c(REPORT)
    sc = F.parse_r2b(REPORT)
    ours, bfcl, _ = F.start_rates(sc)
    assert F.f3_title(ours, bfcl) == ("The start calls on most prompts whether the tool fits "
                                      "or not on our one-tool test, and rarely calls at all "
                                      "on BFCL's")
    assert F.f6_title(rf).startswith("After RL the model moved to calling where the tool fits")
    assert F.f5_title(F.parse_r5b(REPORT3)) == (
        "RL beat the start and the shuffle control on all three rows: primaries 1 and 2 and "
        "the one-tool $D_R$; SFT on the same prompts scored higher still")


@pytest.mark.parametrize("cp,cm,want", [(98, 3, F.READS), (94.5, 76.3, F.REGARDLESS),
                                        (9.9, 0, F.FEW), (60, 30, F.BETWEEN)])
def test_habit(cp, cm, want):
    assert F.habit(cp, cm) == want


def test_f6_title_when_rl_flips():
    rf = F.ReadOrFlip({"start": F.Rates(20, 5), "rl": F.Rates(95, 90)},
                      {"start": F.Rates(20, 5), "rl": F.Rates(95, 90)}, {})
    assert "regardless of the tool" in F.f6_title(rf)


def w(step, reward):
    return F.Window(step, reward, (0, 0), (0, 0))


def test_f4_title_branches():
    rl = [[w(10, 0.6), w(20, 0.9)], [[w(10, 0.6), w(20, 0.85)]][0]]
    flat = [[w(10, 0.6), w(20, 0.61)], [w(10, 0.6), w(20, 0.58)]]
    up = [[w(10, 0.6), w(20, 0.8)], [w(10, 0.6), w(20, 0.8)]]
    assert F.f4_title(rl, flat).endswith("and not under shuffled rewards")
    assert F.f4_title(rl, up).endswith("under shuffled rewards too")
    assert F.f4_title(flat[1:], flat).startswith("Mean reward did not rise")


def test_f5_title_when_rl_beats_sft():
    d = F.parse_r5b(REPORT3)
    for k in ("2 ours no-fit decl", "3 D_R"):
        r = d["RL - SFT-same"][k]
        d["RL - SFT-same"][k] = F.DiffRow(-r.diff, -r.hi, -r.lo, r.hw, r.pairs, "differ")
    assert F.f5_title(d).endswith("; it also scored above SFT on the same prompts")


def test_f5_title_reads_sft_only_on_primary5_rows():
    # primary 1's RL - SFT-same is description: a 'match' there changes nothing
    d = F.parse_r5b(REPORT3)
    r = d["RL - SFT-same"]["1 ours call right"]
    d["RL - SFT-same"]["1 ours call right"] = F.DiffRow(r.diff, r.lo, r.hi, r.hw, r.pairs,
                                                        "match")
    assert F.f5_title(d).endswith("SFT on the same prompts scored higher still")
    assert [F.primary5(k) for k in F.F5_KEYS] == [False, True, True]


def _no_claim(d, comp, key):
    r = d[comp][key]
    d[comp][key] = F.DiffRow(r.diff, min(r.lo, -0.1), max(r.hi, 0.1), r.hw, r.pairs, "-")


def test_f5_title_names_only_the_rows_rl_won():
    d = F.parse_r5b(REPORT3)
    assert all(d[c][k].claim for c in ("RL - start", "RL - control") for k in F.F5_KEYS)
    _no_claim(d, "RL - control", "2 ours no-fit decl")
    assert F.f5_title(d).startswith("RL beat the start and the shuffle control on the tasks "
                                    "that need a call and the one-tool $D_R$ only; ")
    for k in F.F5_KEYS:
        _no_claim(d, "RL - start", k)
    assert F.f5_title(d).startswith("RL did not beat both the start and the shuffle control "
                                    "on any of the three rows: primaries 1 and 2 and the "
                                    "one-tool $D_R$; ")


# -- F5's D_R row ---------------------------------------------------------------------

def test_parse_r5c_dr():
    means, bar = F.parse_r5c_dr(REPORT3)
    assert means == {"start": 9.7, "rl": 93.1, "control": 6.9, "sftsame": 99.3}
    assert bar == 41.5


def _dr(per):
    return F.MainDR(875, {a: round(sum(v) / len(v), 1) for a, v in per.items()}, per, 41.5)


def test_f5_dr_check_against_r5b():
    d = F.parse_r5b(REPORT3)
    # per-seed values whose means and pairs give REPORT3's r5c and r5b D_R rows
    start = [8.7, 9.7, 10.7]
    rl = [s + a for s, a in zip(start, (78.6, 89.0, 82.6), strict=True)]
    per = {"start": start, "rl": rl,
           "control": [s + c for s, c in zip(start, (-6.5, 1.1, -3.0), strict=True)],
           "sftsame": [r - p for r, p in zip(rl, (-4.0, -7.6, -7.0), strict=True)]}
    F.f5_dr_check(_dr(per), d)
    with pytest.raises(CaptureError, match="RL - start D_R"):
        F.f5_dr_check(_dr({**per, "rl": [x + 1 for x in rl]}), d)
    with pytest.raises(CaptureError, match="pairs"):
        F.f5_dr_check(_dr({**per, "rl": [rl[0] + 1, rl[1] - 1, rl[2]]}), d)


# -- the test-set map -----------------------------------------------------------------

@pytest.fixture(scope="module")
def onetool_test(tmp_path_factory):
    """The one-tool test split as tasks --onetool writes it (seed 0)."""
    from tinytools import onetool_tasks as ot
    from tinytools import tasks
    test = ot.generate(tasks.DEFAULT_SEED, post9=tasks.generate(tasks.DEFAULT_SEED))["test"]
    p = tmp_path_factory.mktemp("onetool") / "onetool-test.jsonl"
    p.write_text("".join(json.dumps(t) + "\n" for t in test))
    return p


def test_set_map_from_the_items(onetool_test):
    m = F.load_test_set_map(TASKS, onetool_test)
    assert m.counts == {"plain, explicit": 188, "plain, tricky": 62, "operation verb": 250,
                        "cross-domain, executable": 125, "cross-domain, distractor": 125,
                        "near miss": 250}
    assert (m.side(F.MAP_FITS, m.in_r), m.side(F.MAP_NOT_FIT, m.in_r)) == (500, 375)
    assert (m.in_near["operation verb"], m.in_near["near miss"]) == (250, 250)
    assert (m.jobs, m.families, m.total) == (17, 14, 1000)
    assert F.test_set_map_title(m) == ("R and the near-miss pairs are two slices of the same "
                                       "1,000 test items; the 125 distractor-job items are "
                                       "in neither")
    alt = F.test_set_map_alt(m)
    assert "(plain explicit 188, plain tricky 62, operation verb 250)" in alt
    assert "375 in all" in alt and "[" not in alt


def test_set_map_refuses_a_capture_that_disagrees(onetool_test):
    bad = TASKS.replace("D_R: on R, 375 reading-required", "D_R: on R, 376 reading-required")
    with pytest.raises(CaptureError, match="r2a-shortcuts"):
        F.load_test_set_map(bad, onetool_test)


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_figure_test_set_map_renders(theme, tmp_path, onetool_test):
    from tinytools.plotting import styled
    m = F.load_test_set_map(TASKS, onetool_test)
    with styled(theme):
        p = F.figure_test_set_map(theme, m, out=tmp_path)
    assert p.exists() and p.name == f"test-set-map-{theme.name}.png"


def test_close_pair():
    assert F.close_pair([(64.4, 91.6), (88.2, 97.4), (86.4, 98.4)]) == (1, 2)
    assert F.close_pair([(0, 0), (50, 50)]) is None


def test_f2_cells_and_title():
    tasks = [{"kind": "one tool, fits", "tools": ["update_calendar_event"],
              "tool": "update_calendar_event"},
             {"kind": "one tool, doesn't fit", "tools": ["cancel_calendar_event"],
              "tool": "update_calendar_event"},
             {"kind": "one tool, doesn't fit", "tools": ["create_calendar_event"],
              "tool": "delete_contact"}]
    cells = F.f2_cells(tasks)
    assert cells["domain identity"] == [True, True, False]
    assert F.f2_title(tasks, ["fits", "near miss", "cross-domain"]) == (
        'Same shape, different right answers: only "reads the tool" gets all 3 right; '
        '"domain identity" misses the near miss')


# -- the group, the windows ------------------------------------------------------------

def roll(slot, task, kind, rewards):
    return [{"slot": slot, "sample": i, "task": task, "kind": kind, "reward": r}
            for i, r in enumerate(rewards)]


def test_pick_group_prefers_a_mixed_fits_group():
    rows = (roll(0, "a", "one tool, doesn't fit", [0, 1]) + roll(1, "b", "one tool, fits", [1, 1])
            + roll(2, "c", "one tool, fits", [0, 1]))
    assert F.pick_group(F.groups_in_order(rows)) == "c"
    assert F.pick_group(F.groups_in_order(rows[:4])) == "a"


def test_group_state_and_called_name():
    assert [F.group_state(x) for x in ([1, 1], [0, 0], [0, 1])] == ["all right", "all wrong",
                                                                    "mixed"]
    assert F.called_name('<tool_call>\n{"name": "add_contact", "arguments": {}}\n</tool_call>') \
        == "add_contact"
    assert F.called_name("<tool_call> {oops") == "?"
    assert F.called_name("No tool fits.") is None


def test_windows_match_the_train_capture():
    steps = [json.loads(x) for x in (FIX / "steps-A-rl-seed2.jsonl").read_text().splitlines()]
    ws = F.windows(steps)
    assert [x.step for x in ws] == list(range(10, 171, 10))
    F.r4a_check(ws, (FIX / "grpo-train-A-rl-seed2.txt").read_text(), "seed 2")
    bad = [dict(s, reward=s["reward"] + 0.01) if s["step"] == 5 else s for s in steps]
    with pytest.raises(CaptureError, match="step 10"):
        F.r4a_check(F.windows(bad), (FIX / "grpo-train-A-rl-seed2.txt").read_text(), "seed 2")


def test_windows_pool_counts():
    steps = [{"step": i, "reward": 1.0 if i % 2 else 0.0, "c_plus": [1, 2], "c_minus": [0, 0]}
             for i in range(1, 21)]
    ws = F.windows(steps)
    assert ws[0].reward == 0.5 and ws[0].c_plus == (10, 20)
    assert F.Window.pct(ws[0].c_minus) is None


# -- the rows added for the figures (seeds 1-3 report) --------------------------------

def test_parse_r1_strip():
    rule, c = F.parse_r1_strip(REPORT3)
    assert rule == F.GROUP_RULE
    assert c == {"groups": 16, "mixed": 7, "one_tool": 4, "one_tool_mixed": 2, "fits": 1,
                 "fits_mixed": 0}


def test_parse_r1_strip_refuses_inconsistent_totals():
    bad = REPORT3.replace("    mixed                            7 of 16",
                          "    mixed                            7 of 15")
    with pytest.raises(CaptureError, match="counts 15"):
        F.parse_r1_strip(bad)


def test_one_group_title_from_the_report():
    assert F.one_group_title(F.parse_r1(REPORT3)) == (
        "Only a mixed group like this one gets a push from the reward: one decline in eight gets +2.47")


def test_one_group_title_not_mixed():
    g = F.parse_r1(REPORT3)
    flat = F.OneGroup(g.task, g.kind, g.request, g.tools, g.reference, g.rule,
                      tuple(F.Reply(r.sample, r.short, r.end, 0.0, 0.0) for r in g.replies),
                      0.0, 0.0)
    assert F.one_group_title(flat).startswith("This group is not mixed")


def _one_group_figure():
    """A GroupFigure from REPORT3's r1a/r1b alone (reply texts = the printed shorts)."""
    g = F.parse_r1(REPORT3)
    rule, counts = F.parse_r1_strip(REPORT3)
    n = len(g.replies)
    return F.GroupFigure(g, tuple(r.short for r in g.replies), ("stop",) * n, 1,
                         "Look up events.", (("choose+fill", "mixed"),), "rl-seed1",
                         rule, counts)


def test_one_group_subtitle_drops_the_rule():
    sub = F.one_group_subtitle(_one_group_figure())
    assert sub.endswith("1 of 8 replies scored 1; group mean 0.125, standard deviation "
                        "0.354, so the advantages are -0.35 and +2.47.")
    assert "picked" not in sub and F.GROUP_RULE not in sub
    # the post calls the start "the start" (round-5 review), never "base + SFT"
    assert sub.startswith("RL seed 1, step 1, sampled from the start. ")
    assert "base + SFT" not in sub.lower()


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_one_group_has_no_strip_or_key(tmp_path, monkeypatch, theme):
    from tinytools.plotting import styled
    gf = _one_group_figure()
    texts = _texts(monkeypatch)
    with styled(theme):
        assert F.figure_one_group(theme, gf, out=tmp_path).exists()
    assert "advantage" in texts and "8 replies (temperature 1)" in texts
    for gone in ("Every group of step", "all wrong", "mixed", "all right", "the group above",
                 "1 tool, fits", "1 tool, no fit", "choose+fill", "tricky"):
        # the title says "a mixed group"; nothing else may name a group state
        assert not any(gone in t for t in texts if t != F.one_group_title(gf.group)), gone
    alt = F.one_group_alt(gf)
    assert "strip" not in alt and "all wrong" not in alt


def test_parse_r5a_levels_and_check():
    lv = F.parse_r5a_levels(REPORT3)
    assert lv["ours, call right"] == (800, {"start": 86.6, "rl": 95.4, "control": 85.3,
                                             "sftsame": 97.2})
    F.f5_levels_check(F.parse_r5a(REPORT3), lv)
    lv["ours, call right"][1]["rl"] = 96.4
    with pytest.raises(CaptureError, match="not its counts"):
        F.f5_levels_check(F.parse_r5a(REPORT3), lv)


def test_parse_r4a_means():
    m = F.parse_r4a_means(REPORT3)
    assert (m.first, m.last) == ({"rl": "0.607", "control": "0.589"},
                                 {"rl": "0.934", "control": "0.603"})


def test_parse_r5c_domain_identity():
    assert F.parse_r5c(REPORT3).domain == F.Rates(100.0, 50.0)


def test_column_ys_keeps_order_and_gap():
    assert F.column_ys([10, 20, 30], 5, 0, 100) == [10, 20, 30]  # already apart
    ys = F.column_ys([6.3, 13.5, 10.6], 5, 0, 100)
    assert sorted(range(3), key=lambda i: ys[i]) == [0, 2, 1]
    assert min(abs(a - b) for a, b in [(ys[0], ys[2]), (ys[2], ys[1])]) == pytest.approx(5)
    assert sum(ys) / 3 == pytest.approx((6.3 + 13.5 + 10.6) / 3)
    assert min(F.column_ys([0, 1], 5, 2, 100)) == 2  # kept inside


def test_first_below():
    assert F.first_below([10, 20, 30], [50, 9.9, 3], 10) == 20
    assert F.first_below([10, 20], [None, 12], 10) is None


# -- F7: stage 2 (r7b), interim with seed 1 ---------------------------------------------

R7B = (FIX / "grpo-report-r7b-interim.txt").read_text()


def test_parse_r7b_interim():
    st = F.parse_r7b(R7B)
    assert (st.design, st.seeds, st.interim) == ("g16", (1,), True)
    assert st.verdict == "withheld (seeds 1 of 3)" and st.verdict_rl == "read the tool"
    assert st.levels["rl"]["3 D_R"].mean == 96.0 and st.levels["abl"]["3 D_R"].mean == 86.4
    d = st.diffs["3 D_near"]
    assert (d.diff, d.lo, d.hi, d.pairs, d.claim) == (-14.7, -18.8, -10.7, (-15.0,), False)
    assert set(F.F7_ROWS) <= set(st.diffs)


@pytest.mark.parametrize("old, new, match", [
    ("  3 D_R               875  +86.4   +86.4", "  3 D_R               875  +80.4   +80.4",
     "levels give"),
    ("+14.7  [+10.7, +18.8]  4.0    +15      -", "+14.7  [+10.7, +18.8]  4.0    +15  claim",
     "claim in an interim"),
    ("seeds 1 of 3: interim, no claim", "seeds 1-3: complete", "status"),
    ("[-0.3, +0.5]  0.4     +0", "[-0.3, +0.5]  0.4     +5", "seed pair"),
])
def test_parse_r7b_refuses_inconsistent_captures(old, new, match):
    assert R7B.count(old) == 1
    with pytest.raises(CaptureError, match=match):
        F.parse_r7b(R7B.replace(old, new))


def test_f7_title_interim_and_complete():
    st = F.parse_r7b(R7B)
    assert F.f7_title(st) == (r"After one seed of three, 16 replies per prompt puts $D_R$ and "
                              r"$D_{\mathrm{near}}$ below main RL and BFCL's $D$ above it")
    claims = {k: F.DiffRow(d.diff, d.lo, d.hi, d.hw, d.pairs * 3,
                           "claim" if k == "3 D_R" else "-") for k, d in st.diffs.items()}
    done = F.StageTwo("g16", (1, 2, 3), False, st.levels, claims, "read the tool",
                      "read the tool")
    assert F.f7_title(done) == "16 replies per prompt moved $D_R$ below main RL"
    none = F.StageTwo("g16", (1, 2, 3), False, st.levels,
                      {k: F.DiffRow(d.diff, d.lo, d.hi, d.hw, d.pairs, "-")
                       for k, d in st.diffs.items()}, "read the tool", "read the tool")
    assert F.f7_title(none) == "16 replies per prompt moved no measure off main RL"


def test_f7_check_against_r5a():
    rc = F.parse_r5a(REPORT3)
    st = F.parse_r7b(R7B)
    F.f7_check(st, rc)
    bad = F.StageTwo(st.design, st.seeds, st.interim,
                     {**st.levels, "rl": {**st.levels["rl"], "1 ours call right":
                                          F.Level7(800, 90.0, (90.0,))}},
                     st.diffs, st.verdict, st.verdict_rl)
    with pytest.raises(CaptureError, match="r5a"):
        F.f7_check(bad, rc)


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_the_darker_orange_is_apart_from_rls_in_every_vision(theme):
    pal = F.palette(theme)
    assert all(F.distance(pal["abl"], pal["rl"], v) >= F.MIN_DISTANCE for v in F.VISIONS)
    assert F.marker_style("abl", pal)["marker"] != F.marker_style("rl", pal)["marker"]


# -- review round 2: F5's render, the D_R axis, the map's shape, dr_per_seed, F3 ----------

# each seed's D_R as dr_per_seed computed it from the saved scorings behind REPORT3
# (seeds 1-3; every value inside the row's 0-100 axis)
PER_DR = {"start": [17.26, 3.11, 8.62], "rl": [96.03, 91.64, 91.59],
          "control": [10.62, 4.02, 5.96], "sftsame": [99.77, 99.55, 98.6]}


def _per(shift=0.0):
    """PER_DR, every value shifted by ``shift`` (differences and pairs unchanged)."""
    return {a: [v + shift for v in vs] for a, vs in PER_DR.items()}


def test_per_dr_gives_report3s_d_r_rows():
    F.f5_dr_check(_dr(_per()), F.parse_r5b(REPORT3))
    assert {a: round(sum(v) / 3, 1) for a, v in PER_DR.items()} == F.parse_r5c_dr(REPORT3)[0]


def _main_args():
    return F.parse_r5a(REPORT3), F.parse_r5b(REPORT3), F.parse_r5a_levels(REPORT3)


def _texts(monkeypatch):
    """Patch save_both to keep the figure's texts (and still save)."""
    got = []
    real = F.save_both

    def keep(fig, name, theme, out=None):
        got.extend(t.get_text() for ax in fig.axes for t in ax.texts)
        got.extend(t.get_text() for t in fig.texts)
        return real(fig, name, theme, out)
    monkeypatch.setattr(F, "save_both", keep)
    return got


def test_main_result_renders_with_the_dr_row(tmp_path, monkeypatch):
    from tinytools.plotting import styled
    rc, diffs, levels = _main_args()
    texts = _texts(monkeypatch)
    with styled(LIGHT):
        p = F.figure_main_result(LIGHT, rc, diffs, levels, _dr(_per()), out=tmp_path)
    assert p.exists()
    alt = F.main_result_alt(rc, diffs, levels, _dr(_per()))
    assert "description only" in alt and "[" not in alt
    # the figure spells the arm out: no "SFT-same" anywhere a reader sees
    assert not any("SFT-same" in t for t in texts) and "SFT-same" not in alt
    # one bracket label per row, RL - SFT on the same prompts: row 1 description only,
    # rows 2 and 3 their reading
    sft = [t for t in texts if t.startswith("RL - SFT on the same prompts ") and "[" in t]
    assert len(sft) == 3
    assert sft[0].endswith("], description only")
    assert sft[1].endswith("], differ") and sft[2].endswith("], differ")
    # the lanes from the start print only differences r5b has: none for SFT-same - start
    assert [t.split(" [")[0].rsplit(" ", 1)[0] for t in texts if "[" in t
            and not t.startswith("RL - SFT")] == ["RL - start", "RL - control"] * 3
    # the subtitle states each lane's bold rule
    joined = " ".join(texts)
    assert ("Bold for RL - start and RL - control: the interval excludes 0 and every seed "
            "pair agrees") in joined
    assert "a 'differ' or 'both' reading, read from the interval alone" in joined


def test_main_result_refuses_a_d_r_off_its_0_to_100_axis(tmp_path):
    # D_R runs from -100 to +100, the row's axis from 0 to 100: the same differences and
    # pairs shifted below 0 pass f5_dr_check but must not be drawn into the row labels
    from tinytools.plotting import styled
    rc, diffs, levels = _main_args()
    dr = _dr(_per(shift=-12.0))
    F.f5_dr_check(dr, diffs)  # the checks pass
    assert min(dr.per_seed["control"]) < 0
    with styled(LIGHT), pytest.raises(CaptureError, match="0-100 axis"):
        F.figure_main_result(LIGHT, rc, diffs, levels, dr, out=tmp_path)


def test_f5_dr_range():
    F.f5_dr_range(_dr(_per()))
    with pytest.raises(CaptureError, match="the bar"):
        F.f5_dr_range(F.MainDR(875, {"rl": 50.0}, {"rl": [50.0]}, 100.5))
    with pytest.raises(CaptureError, match="rl per-seed value 2"):
        F.f5_dr_range(F.MainDR(875, {"rl": 50.0}, {"rl": [50.0, -0.2]}, 41.5))


def test_parse_r5c_dr_refuses_a_bar_that_is_not_domain_identity():
    bad = REPORT3.replace("the bar (domain identity's D_R)    +41.5",
                          "the bar (domain identity's D_R)    +41.6")
    assert bad != REPORT3, "fixture line moved: update the replace"
    with pytest.raises(CaptureError, match="bar"):
        F.parse_r5c_dr(bad)


def _map(**in_r):
    counts = {"plain, explicit": 188, "plain, tricky": 62, "operation verb": 250,
              "cross-domain, executable": 125, "cross-domain, distractor": 125,
              "near miss": 250}
    r = {"plain, explicit": 188, "plain, tricky": 62, "operation verb": 250,
         "cross-domain, executable": 125, "cross-domain, distractor": 0, "near miss": 250}
    near = {k: (v if k in ("operation verb", "near miss") else 0) for k, v in counts.items()}
    r.update({k.replace("_", ", "): v for k, v in in_r.items()})
    return F.TestSetMap(counts, r, near, jobs=17, families=14)


def test_test_set_map_figure_refuses_an_r_it_would_outline_wrongly(tmp_path):
    # the outline goes round every fits block and the doesn't-fit blocks from the bottom:
    # an R without 'plain, explicit' and with the distractor block must not render
    from tinytools.plotting import styled
    m = F.TestSetMap(
        counts={"plain, explicit": 188, "plain, tricky": 62, "operation verb": 250,
                "cross-domain, executable": 125, "cross-domain, distractor": 125,
                "near miss": 250},
        in_r={"plain, explicit": 0, "plain, tricky": 62, "operation verb": 250,
              "cross-domain, executable": 0, "cross-domain, distractor": 125,
              "near miss": 250},
        in_near={"plain, explicit": 0, "plain, tricky": 0, "operation verb": 250,
                 "cross-domain, executable": 0, "cross-domain, distractor": 0,
                 "near miss": 250},
        jobs=17, families=14)
    with styled(LIGHT), pytest.raises(CaptureError):
        F.figure_test_set_map(LIGHT, m, out=tmp_path)


def test_test_set_map_shape():
    F.test_set_map_shape(_map())
    with pytest.raises(CaptureError, match="every fits block"):
        F.test_set_map_shape(_map(**{"plain, explicit": 0}))
    with pytest.raises(CaptureError, match="run from the bottom"):  # a gap above near miss
        F.test_set_map_shape(_map(**{"cross-domain, executable": 0,
                                     "cross-domain, distractor": 125}))
    with pytest.raises(CaptureError, match="run from the bottom"):  # no doesn't-fit block
        F.test_set_map_shape(_map(**{"cross-domain, executable": 0, "near miss": 0}))
    with pytest.raises(CaptureError, match="run from the bottom"):  # a partial block
        F.test_set_map_shape(_map(**{"cross-domain, executable": 100}))
    m = _map()
    bad = F.TestSetMap(m.counts, m.in_r, {**m.in_near, "plain, tricky": 62}, 17, 14)
    with pytest.raises(CaptureError, match="near-miss pairs hold 62 plain, tricky"):
        F.test_set_map_shape(bad)


def test_set_map_check_refuses_a_partial_block(onetool_test):
    # sums kept (so r2a's footer still matches), but R takes part of two blocks
    m = F.test_set_map([json.loads(x) for x in onetool_test.read_text().splitlines() if x])
    part = {**m.in_r, "cross-domain, executable": 115, "cross-domain, distractor": 10}
    bad = F.TestSetMap(m.counts, part, m.in_near, m.jobs, m.families)
    with pytest.raises(CaptureError, match="(115|10) of 125 in a slice"):
        F.test_set_map_check(bad, TASKS)


def test_set_map_check_refuses_a_missing_kinds_row(onetool_test):
    m = F.test_set_map([json.loads(x) for x in onetool_test.read_text().splitlines() if x])
    bad = TASKS.replace("near miss", "near-miss", 1)
    assert bad != TASKS
    with pytest.raises(CaptureError, match="no 'near miss' row"):
        F.test_set_map_check(m, bad)


def test_dr_per_seed_on_saved_scorings(tmp_path, onetool_test):
    # a tiny saved-scorings tree: each arm replies by a rule, so its D_R is known
    from tinytools import rlreport as R
    from tinytools import shortcuts as SC
    from tinytools.classify import TAG
    one = [json.loads(x) for x in onetool_test.read_text().splitlines() if x]
    ours = [{"id": "ours-1", "kind": "choose+fill"}, {"id": "ours-2", "kind": "no tool fits"}]
    d = tmp_path / "data" / "tasks"
    d.mkdir(parents=True)
    (d / "test.jsonl").write_text("".join(json.dumps(t) + "\n" for t in ours))
    (d / "onetool-test.jsonl").write_text(onetool_test.read_text())
    rules = {"start": SC.domain_identity_calls, "rl": SC.call_expected,
             "control": lambda t: False, "sftsame": lambda t: True}
    runs = tmp_path / "runs"
    lab = R.labels_for(F.START, {})
    seeds = {a: (1, 2) for a in F.ARMS}
    for arm, rule in rules.items():
        for seed in seeds[arm]:
            sd = runs / lab[arm](seed) / "score-test"
            sd.mkdir(parents=True)
            (sd / "score.json").write_text("{}")
            (sd / "ours.jsonl").write_text("".join(
                json.dumps({"id": t["id"], "reply": "", "outcome": "declined"}) + "\n"
                for t in ours))
            (sd / "onetool.jsonl").write_text("".join(
                json.dumps({"id": t["id"], "reply": TAG if rule(t) else "no"}) + "\n"
                for t in one))
            (sd / "bfcl.jsonl").write_text("")
    n, per = F.dr_per_seed(seeds, runs, tmp_path)
    dom = 100 * SC.rule_scores(one, SC.ALL_RULES["domain identity"]).reading.d
    assert n == 875
    assert per["rl"] == [100.0, 100.0]
    assert per["control"] == per["sftsame"] == [0.0, 0.0]
    assert per["start"] == pytest.approx([dom, dom])
    assert round(dom, 1) == 41.5  # r5c's bar in REPORT3
    # a missing scoring is refused
    import shutil
    shutil.rmtree(runs / lab["control"](2))
    with pytest.raises(CaptureError, match="no test scoring"):
        F.dr_per_seed(seeds, runs, tmp_path)


def test_leader_label_refuses_a_label_off_the_axes():
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    F._leader_label(fig, ax, 50, 50, "seed 1: 1/2, 1/2", "#000000", (-34, 6), "right",
                    "center")
    with pytest.raises(CaptureError, match="no room"):
        F._leader_label(fig, ax, 2, 50, "seed 1: 1/2, 1/2", "#000000", (-34, 6), "right",
                        "center")
    plt.close(fig)


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_figure_start_calls_renders_with_the_leader_pair(theme, tmp_path, monkeypatch):
    from tinytools.plotting import styled
    sc, rf = F.parse_r2b(REPORT3), F.parse_r5c(REPORT3)
    ours, _, _ = F.start_rates(sc)
    assert F.close_pair([(r.c_minus, r.c_plus) for r in ours]) is not None
    texts = _texts(monkeypatch)
    with styled(theme):
        p = F.figure_start_calls(theme, sc, rf, out=tmp_path)
    assert p.exists()
    assert any(t.endswith("the grey point: its two rates.") for t in texts)
    assert sum(t.startswith("seed ") for t in texts) == 2 * len(sc.seeds)


# -- main-result's bold rule, the map's footer, three new figures -------

def test_f5_bold_follows_each_lanes_rule():
    claim = F.DiffRow(-2.0, -3.0, -1.0, 1.0, (-2.0, -3.0, -1.0), "claim")
    split = F.DiffRow(-2.0, -3.0, -1.0, 1.0, (-2.0, -3.0, +1.0), "both")
    assert F.f5_bold("RL - start", "2 ours no-fit decl", claim)
    assert not F.f5_bold("RL - start", "2 ours no-fit decl",
                         F.DiffRow(-2.0, -3.0, -1.0, 1.0, (-2.0, -3.0, 1.0), "-"))
    # RL - SFT-same: bold by its reading (the interval alone), as the subtitle says
    assert F.f5_bold("RL - SFT-same", "2 ours no-fit decl", split)
    assert not F.f5_bold("RL - SFT-same", "1 ours call right", split)  # description only
    assert F.f5_sft_text(split, "1 ours call right").endswith("], description only")
    assert F.f5_sft_text(split, "3 D_R") == ("RL - SFT on the same prompts -2.0 [-3.0, -1.0], "
                                              "both")


def test_f5_subtitle_refuses_if_primary5_reads_row_1(monkeypatch):
    seeds = {a: (1, 2, 3) for a in F.ARMS}
    assert "on row 1 it is description only" in F.f5_subtitle(seeds)
    monkeypatch.setattr(F, "primary5", lambda key: True)
    with pytest.raises(CaptureError, match="row 1 alone"):
        F.f5_subtitle(seeds)


def test_test_set_map_footer_names_no_receipt_id():
    import re
    assert not re.search(r"\(r\d", F.MAP_FOOTER)
    assert F.MAP_FOOTER == ("Counts: the one-tool test set, as printed by tinytools tasks "
                            "--onetool.")


def test_design_counts_come_from_r5as_n_column():
    got = F.design_counts(F.parse_r5a(REPORT3))
    assert got == {"ours_call": 800, "ours_nofit": 200, "onetool_fits": 500,
                   "onetool_not": 500, "bfcl_call": 540, "bfcl_irr": 216, "bfcl_all": 1116}


def _design_runs(tmp, plans=None, group=8, rows=2720):
    import json as _json
    for s in (1, 2, 3):
        for arm in ("rl", "control"):
            d = tmp / f"A-{arm}-seed{s}"
            d.mkdir(parents=True)
            (d / "run.json").write_text(_json.dumps({
                "settings": {"group": group, "prompts": 16, "steps": 170},
                "plan_sha256": (plans or {}).get((arm, s), f"plan{s}")}))
        d = tmp / f"A-sftsame-seed{s}"
        d.mkdir(parents=True)
        (d / "train.json").write_text(_json.dumps({
            "rows": rows, "settings": {"batch_rows": 16, "epochs": 1},
            "plan_sha256": (plans or {}).get(("sftsame", s), f"plan{s}")}))


def test_load_design_reads_every_number_from_the_records(tmp_path):
    _design_runs(tmp_path)
    d = F.load_design(REPORT3, runs=tmp_path)
    assert (d.base_model, d.seeds, d.group, d.prompts, d.steps) == ("Qwen2.5-1.5B", (1, 2, 3),
                                                                    8, 16, 170)
    assert (d.sft_rows, d.sft_batch, d.sft_epochs, d.onetool) == (2720, 16, 1, 1000)
    t = F.design_texts(d)
    assert t["sftsame"][1] == "the 2,720 prompts RL drew,"
    assert t["rl"][1] == "8 replies per prompt;"
    assert F.design_strips(d) == {"control": "170 steps; batch: 16 prompts x 8 replies",
                                  "rl": "170 steps; batch: 16 prompts x 8 replies",
                                  "sftsame": "170 steps; batch: 16 rows (1 epoch)"}
    assert F.design_title(d) == "One start, three ways to train from it, three tests"
    alt = F.design_alt(d)
    assert "800 need a call, 200 no tool fits" in alt and "2,720" in alt


def test_load_design_refuses_records_that_disagree(tmp_path):
    _design_runs(tmp_path / "a", plans={("control", 2): "other"})
    with pytest.raises(CaptureError, match="prompt plans for seed 2"):
        F.load_design(REPORT3, runs=tmp_path / "a")
    _design_runs(tmp_path / "b", rows=2000)
    with pytest.raises(CaptureError, match="RL drew 16 x 170"):
        F.load_design(REPORT3, runs=tmp_path / "b")


def test_experiment_design_renders_in_both_themes(tmp_path, monkeypatch):
    from tinytools.plotting import styled
    _design_runs(tmp_path / "runs")
    d = F.load_design(REPORT3, runs=tmp_path / "runs")
    texts = _texts(monkeypatch)
    for theme in (LIGHT, DARK):
        with styled(theme):
            assert F.figure_experiment_design(theme, d, out=tmp_path).exists()
    assert "the 2,720 prompts RL drew," in texts and "did the reward matter?" in texts


def test_verdict_flow_steps_are_the_verdict_codes_rules_in_order():
    from tinytools import rlstats as S
    steps = F.verdict_steps(S.MARGIN)
    assert [name for name, _, _ in steps] == list(S.VERDICTS)
    assert steps[-1][1:] == ([], [])  # the last outcome needs nothing
    labels = S.condition_labels(S.MARGIN)
    # every condition drawn is one the report prints, in the verdict table's words
    drawn = {c for _, need, not_all in steps for c in need + not_all}
    assert drawn <= set(labels.values())


def test_each_flowchart_box_is_what_the_verdict_code_returns():
    # for every rule, conditions that make its box the first to hold give that verdict
    from tinytools import rlstats as S
    for k, (name, need, _not_all) in enumerate(S.VERDICT_RULES):
        held = dict.fromkeys(S.COND_KEYS, False)
        for key in need:
            held[key] = True
        earlier = [r for r in S.VERDICT_RULES[:k] if S.rule_holds(held, r[1], r[2])]
        assert not earlier, (name, earlier)
        first = next(n for n, nd, na in S.VERDICT_RULES if S.rule_holds(held, nd, na))
        assert first == name


def test_verdict_rules_drive_the_verdict(monkeypatch):
    # verdict() reads VERDICT_RULES: reordering the table reorders the verdict
    from tinytools import rlstats as S
    up = S.Diff("q", "RL", "start", 30, 10, 8, 30, (15.0, 20.0, 25.0))
    v = S.VerdictInputs((20.0, 8.0, 32.0, (18.0, 20.0, 22.0)), up,
                        (60.0, 50.0, 70.0, (58.0, 60.0, 62.0)), 41.5,
                        S.Diff("q", "RL", "start", 90, 92, -4, 1, (-2.0,) * 3), up, up)
    assert S.verdict(v).name == S.READ_TOOL
    monkeypatch.setattr(S, "VERDICT_RULES", (S.VERDICT_RULES[-1],) + S.VERDICT_RULES[:-1])
    assert S.verdict(v).name == S.INCONCLUSIVE


def test_mathify_and_the_flow_render(tmp_path, monkeypatch):
    from tinytools.plotting import styled
    assert F.mathify("declined on R falls by under 5 (lower bound)") == (
        "declined on $R$ falls by under 5 (lower bound)")
    assert F.mathify("D_R's RL - start interval") == "$D_R$'s RL - start interval"
    assert F.mathify("c+ on R rising") == "$c_+$ on $R$ rising"
    assert F.mathify("D_near at RL") == r"$D_{\mathrm{near}}$ at RL"
    texts = _texts(monkeypatch)
    for theme in (LIGHT, DARK):
        with styled(theme):
            assert F.figure_verdict_flow(theme, 41.5, 5.0, out=tmp_path).exists()
    assert "read the tool" in texts and "inconclusive" in texts
    alt = F.verdict_flow_alt(F.verdict_steps(5.0), 41.5, 5.0)
    assert alt.startswith("Flowchart of four tests in order") and "+41.5" in alt


def test_mixed_windows_match_the_train_capture():
    steps = [json.loads(x) for x in (FIX / "steps-A-rl-seed2.jsonl").read_text().splitlines()]
    ws = F.mixed_windows(steps)
    assert [x.step for x in ws] == list(range(10, 171, 10))
    assert all(x.groups == 160 for x in ws)
    F.mixed_check(ws, (FIX / "grpo-train-A-rl-seed2.txt").read_text(), "seed 2")
    bad = [dict(s, mixed=s["mixed"] + 3) if s["step"] == 5 else s for s in steps]
    with pytest.raises(CaptureError, match="step 10: capture mixed"):
        F.mixed_check(F.mixed_windows(bad), (FIX / "grpo-train-A-rl-seed2.txt").read_text(),
                      "seed 2")


def _mx(rl_last=1, c_last=8):
    def run(first, last):
        return [F.MixedWindow(10, first, 160), F.MixedWindow(20, 30, 160),
                F.MixedWindow(30, 25, 160), F.MixedWindow(40, 20, 160),
                F.MixedWindow(50, 15, 160), F.MixedWindow(60, 15, 160),
                F.MixedWindow(70, last, 160)]
    return F.Mixed({"rl": {1: run(90, 15 * rl_last), 2: run(80, 20)},
                    "control": {1: run(85, 80 * c_last // 8), 2: run(80, 75)}}, 16, 8)


def test_mixed_title_and_note():
    mx = _mx()
    assert F.mixed_title(mx).endswith("under shuffled rewards they didn't")
    assert F.mixed_note(mx) == "RL seed 1, steps 61-70: 15 of 160 groups mixed, 1.5 a step"
    assert F.mixed_title(_mx(c_last=2)).endswith("and under shuffled rewards too")
    assert "1.5 a step" in F.mixed_alt(mx)


def test_mixed_groups_renders_and_refuses_a_crowded_note(tmp_path):
    from tinytools.plotting import styled
    for theme in (LIGHT, DARK):
        with styled(theme):
            assert F.figure_mixed_groups(theme, _mx(), out=tmp_path).exists()
    crowded = F.Mixed({"rl": {1: [F.MixedWindow(10 * i, 80, 160) for i in range(1, 9)]},
                       "control": {1: [F.MixedWindow(10 * i, 85, 160) for i in range(1, 9)]}},
                      16, 8)
    with styled(LIGHT), pytest.raises(CaptureError, match="no room between the arms"):
        F.figure_mixed_groups(LIGHT, crowded, out=tmp_path)


def test_main_result_control_lane_prints_rl_minus_control():
    # the shuffle control's lane carries RL - control (r5b), bold by its claim column;
    # control - start stays in the alt text
    d = F.parse_r5b(REPORT3)
    assert dict(F.F5_START_LANES)["control"] == "RL - control"
    for key in F.F5_KEYS:
        row = d["RL - control"][key]
        assert F.f5_bold("RL - control", key, row) == row.claim
    assert F.control_within(d) == math.ceil(max(abs(d["control - start"][k].diff)
                                                for k in F.F5_KEYS))
    assert "Bold for RL - start and RL - control" in F.f5_subtitle({"rl": (1, 2, 3)})


def test_verdict_flow_key_and_subtitle():
    from tinytools import rlstats as S
    sub = F.verdict_flow_subtitle(41.5)
    assert "+41.5" in sub and "against the start or a fixed line" in sub
    key = F.verdict_flow_key(S.MARGIN)
    assert key[1].endswith(f"is above -{S.MARGIN:g}.")
    alt = F.verdict_flow_alt(F.verdict_steps(S.MARGIN), 41.5, S.MARGIN)
    assert key[0] in alt and key[1] in alt


def test_mixed_windows_are_rlreports():
    assert F.mixed_windows is R.mixed_windows and F.MixedWindow is R.MixedWindow


# -- advantage-steps (the GRPO loop, step by step) -------------------------------------

def _steps_figure():
    """REPORT3's group with full reply texts in the rollouts' shape (r1b prints shorts)."""
    import dataclasses
    gf = _one_group_figure()
    names = ["add_contact", None, "create_contact", "create_contact", "create_contact",
             "create_contact", "update_contact", "create_contact"]
    texts = tuple("The given question lacks the parameters the function needs." if n is None
                  else f'<tool_call>\n{{"name": "{n}", "arguments": {{"name": "Farid"}}}}\n'
                  "</tool_call>" for n in names)
    return dataclasses.replace(gf, texts=texts, ended=("im_end",) * len(texts))


def test_signed_uses_a_real_minus():
    assert F.signed(2.4718) == "+2.47"
    assert F.signed(-0.3535) == "−0.35"
    assert "-" not in F.signed(-1.0)


def test_advantage_steps_recomputes_r1b():
    s = F.advantage_steps(_steps_figure())
    assert s.rewards == (0, 1, 0, 0, 0, 0, 0, 0)
    assert (f"{s.mean:.3f}", f"{s.std:.3f}") == ("0.125", "0.354")
    assert [F.signed(a) for a in s.advantages] == ["−0.35", "+2.47"] + ["−0.35"] * 6
    # the sample std (n - 1): sqrt(8 * 0.125 * 0.875 / 7)
    assert s.std == pytest.approx(math.sqrt(0.875 / 7))
    assert s.words == ("called", "declined") + ("called",) * 6
    assert F.advantage_steps_lines(s) == [
        ("declined", "(1 − 0.125) / 0.354 = +2.47"),
        ("called", "(0 − 0.125) / 0.354 = −0.35")]
    assert F.advantage_steps_title(s) == (
        "The one right reply gets a big push; the seven wrong ones a small pull")


def test_advantage_steps_refuses_a_wrong_advantage():
    import dataclasses
    gf = _steps_figure()
    g = gf.group
    bad = dataclasses.replace(g, replies=(dataclasses.replace(g.replies[0], advantage=-0.4),)
                              + g.replies[1:])
    with pytest.raises(CaptureError, match="group_advantages"):
        F.advantage_steps(dataclasses.replace(gf, group=bad))


def test_advantage_steps_refuses_an_unexpected_reply():
    import dataclasses
    gf = _steps_figure()
    texts = list(gf.texts)
    texts[0] = '<tool_call>\n{"name": "get_calendar_event", "arguments": {}}\n</tool_call>'
    with pytest.raises(CaptureError, match="reply 0"):
        F.advantage_steps(dataclasses.replace(gf, texts=tuple(texts)))


def _adv(rewards):
    n, k = len(rewards), sum(rewards)
    return F.AdvantageSteps(tuple(rewards), k / n, 0.5, 1e-4, (0.0,) * n, ("x",) * n)


@pytest.mark.parametrize("rewards,want", [
    ([1, 1, 0, 0, 0, 0, 0, 0],
     "The two right replies get a big push; the six wrong ones a small pull"),
    ([1, 1, 1, 1, 1, 1, 1, 0],
     "The seven right replies get a small push; the one wrong one a big pull"),
    ([1, 1, 1, 1, 0, 0, 0, 0], "The four right replies get a push; the four wrong ones a pull of "
                               "the same size"),
    ([0] * 8, "When every reply scores the same, every advantage is 0"),
])
def test_advantage_steps_title_branches(rewards, want):
    assert F.advantage_steps_title(_adv(rewards)) == want


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_figure_advantage_steps_renders(tmp_path, monkeypatch, theme):
    from tinytools.plotting import styled
    s = F.advantage_steps(_steps_figure())
    texts = _texts(monkeypatch)
    with styled(theme):
        path = F.figure_advantage_steps(theme, s, out=tmp_path)
    assert path.name == f"advantage-steps-{theme.name}.png" and path.exists()
    for want in ("1  Rewards", "2  Compare with the group", "3  Advantages", "0.125", "0.354",
                 "+2.47", "−0.35", "declined"):
        assert want in texts, want
    assert texts.count("−0.35") == 7
    assert not any("-0.35" in t for t in texts)
    assert "advantage-steps" in F.NAMES


# -- read-or-flip: our panel's arrows (round-5 review) -----------------------------------

def test_read_or_flip_bows_rl_and_sft_apart_on_ours():
    # both bow below the top edge (negative rad on a right-to-left arrow), by different
    # amounts, so their arrows no longer lie on top of each other
    assert set(F.OURS_BOW) == {"rl", "sftsame"}
    assert all(b < 0 for b in F.OURS_BOW.values())
    assert abs(F.OURS_BOW["rl"] - F.OURS_BOW["sftsame"]) >= 0.1


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_read_or_flip_renders_with_bowed_arrows(tmp_path, monkeypatch, theme):
    from tinytools.plotting import styled
    rf = F.parse_r5c(REPORT3)
    rads = []
    real = F.save_both

    def keep(fig, name, theme_, out=None):
        for k, ax in enumerate(fig.axes):
            rads.extend((k, t.arrow_patch.get_connectionstyle().rad) for t in ax.texts
                        if getattr(t, "arrow_patch", None) is not None
                        and t.get_text() == "")  # the arrows from the start, not leaders
        return real(fig, name, theme_, out)
    monkeypatch.setattr(F, "save_both", keep)
    with styled(theme):
        assert F.figure_read_or_flip(theme, rf, 3, out=tmp_path).exists()
    ours = sorted({r for k, r in rads if k == 0})
    bfcl = {r for k, r in rads if k == 1}
    assert ours == sorted({0.0, *F.OURS_BOW.values()})  # the control's short arrow straight
    assert bfcl == {0.0}  # BFCL's panel unchanged


# -- execution-match -----------------------------------------------------------------

CHECK_DEMO_TEXT = (Path(__file__).parents[1] / "outputs" / "check-demo.txt").read_text()


def test_state_key_fields_follow_state_key():
    from tinytools.checkers import state_key
    ev = {"id": "evt-1", "date": "D", "start_time": "S", "duration_minutes": 7,
          "title": "T", "attendees": ["A"]}
    (row,) = state_key([ev])
    assert row == ("D", "S", 7, "t", ("a",))
    assert len(F.STATE_KEY_FIELDS) == len(row)
    assert F.STATE_KEY_FIELDS[:3] == ("date", "start time", "duration")


def test_load_execution_match_runs_both_calls():
    from tinytools import tools
    em = F.load_execution_match(CHECK_DEMO_TEXT)
    assert em.request.startswith('Put "Budget sync" on my calendar for 2026-03-17 at 15:00')
    ref, mod = em.calls["reference"]["arguments"], em.calls["model"]["arguments"]
    assert ref["start_time"] == "15:00" and mod["start_time"] == "16:00"
    assert {k: v for k, v in ref.items() if k != "start_time"} == \
        {k: v for k, v in mod.items() if k != "start_time"}
    assert (em.exact, em.execution, em.reward) == (False, False, 0.0)
    fresh = tools.fresh_state()
    assert em.world == {"calendar": len(fresh.calendar), "contacts": len(fresh.contacts),
                        "documents": len(fresh.documents)}
    assert em.same == len(fresh.calendar)  # every old event, untouched in both
    assert F.em_differences(em) == [("start time", "15:00", "16:00")]
    for lane, start in (("reference", "15:00"), ("model", "16:00")):
        new = [e for e in em.day_events[lane] if e["id"] == em.new_id[lane]]
        assert [(e["title"], e["start_time"]) for e in new] == [("Budget sync", start)]
        assert em.other_days + len(em.day_events[lane]) == len(fresh.calendar) + 1


def test_load_execution_match_refuses_a_change_that_is_no_change(monkeypatch):
    monkeypatch.setattr(F, "EM_CHANGE", ("start_time", "15:00"))
    with pytest.raises(CaptureError, match="no start_time other than"):
        F.load_execution_match(CHECK_DEMO_TEXT)


def test_em_call_text_is_the_call_and_spans_the_value():
    call = {"name": "create_calendar_event",
            "arguments": {"title": "Budget sync", "start_time": "16:00", "n": 90}}
    text = F.em_call_text(call)
    assert json.loads(text) == call
    a, b = F.em_value_span(text, "start_time", "16:00")
    assert text[a:b] == '"16:00"'
    with pytest.raises(CaptureError):
        F.em_value_span(text, "start_time", "15:00")


@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_execution_match_renders(tmp_path, monkeypatch, theme):
    from tinytools.plotting import styled
    em = F.load_execution_match(CHECK_DEMO_TEXT)
    texts = _texts(monkeypatch)
    with styled(theme):
        path = F.figure_execution_match(theme, em, out=tmp_path)
    assert path.name == f"execution-match-{theme.name}.png" and path.exists()
    assert F.em_title(em) in texts and "differ by one event" in F.em_title(em)
    for want in ("1  The reference call", "2  The model's call", "execution match: no",
                 "reward 0", "start time 15:00 vs 16:00", "Budget sync", "16:00", "15:00",
                 f"{em.same} events the same,", f"and {em.other_days} events on other days"):
        assert want in texts, want
    alt = F.execution_match_alt(em)
    assert "execution match is no and the reward is 0" in alt
    assert "execution-match" in F.NAMES
