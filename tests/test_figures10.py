"""Post 10's figure parsers and takeaways, on copies of the captures as they stood with
seeds 1-2 (tests/fixtures/post10/), and the palette checks."""

import json
from pathlib import Path

import pytest

from tinytools import figures10 as F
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
        "RL beat the start and the shuffle control on all three primaries on our tasks; SFT "
        "on the same prompts scored higher still")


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
        "Only a mixed group like this one teaches: one decline in eight gets +2.47")


def test_one_group_title_not_mixed():
    g = F.parse_r1(REPORT3)
    flat = F.OneGroup(g.task, g.kind, g.request, g.tools, g.reference, g.rule,
                      tuple(F.Reply(r.sample, r.short, r.end, 0.0, 0.0) for r in g.replies),
                      0.0, 0.0)
    assert F.one_group_title(flat).startswith("This group is not mixed")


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
