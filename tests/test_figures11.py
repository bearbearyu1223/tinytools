"""Post 11's figure parsers, title rules and renders, on the committed captures
(outputs/ep-report.txt, outputs/tasks-workflows.txt, Milestone 1's gate report and
episode view, the K0 / P-AS captures). The training figure also needs the GRPO step
records (outputs/epgrpo), and every render and alt-text test needs the scorings
(outputs/epscore) for held-out success by kind. Both are gathered by
scripts/gather_post11.sh, not committed; the tests that need them skip without them."""

import dataclasses
import inspect
import re
from pathlib import Path

import pytest

from tinytools import epscore as SC
from tinytools import epstats as ES
from tinytools import figures11 as F
from tinytools.figures import CaptureError
from tinytools.plotting import DARK, LIGHT
from tinytools.warmview import STOP_NOTE

REPORT = F.REPORT.read_text()
TASKS = F.TASKS_CAPTURE.read_text()
HAVE_RUNS = (F.RUNS / "rl-seed1" / "steps.jsonl").exists()
HAVE_SCORES = (SC.out_dir(F.ROOT, False) / SC.score_label("start", None, False)
               / "R.jsonl").exists()
needs_scores = pytest.mark.skipif(
    not HAVE_SCORES, reason="outputs/epscore's scorings are not here (run scripts/gather_post11.sh)")


# -- the palette ---------------------------------------------------------------------

@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_palette_passes_both_themes(theme):
    assert F.palette_problems(theme) == []


def test_palette_check_catches_a_clash(monkeypatch):
    # oracle-SFT drawn in RL's orange must fail the distance check
    monkeypatch.setitem(F.EXTRA["light"], "oracle", F.palette(LIGHT)["rl"])
    assert F.palette_problems(LIGHT)


# -- pure helpers --------------------------------------------------------------------

def test_spread_keeps_order_gap_and_bounds():
    ys = F.spread([10.0, 10.5, 11.0, 50.0], 3.0, 0, 52)
    assert ys[0] < ys[1] < ys[2]
    assert all(b - a >= 3.0 - 1e-9 for a, b in zip(sorted(ys), sorted(ys)[1:], strict=False))
    assert ys[3] == 50.0
    top = F.spread([50.0, 51.0], 4.0, 0, 52)
    assert max(top) <= 52 and abs(top[0] - top[1]) >= 4.0 - 1e-9


def test_pct_of_reads_counts_and_rejects_bad_cells():
    assert F.pct_of("37/160 (23.1%)", "x") == (37, 160)
    assert F.pct_of("35 of 120", "x") == (35, 120)
    for bad in ("23.1%", "37/160 (30.0%)", "5/4"):
        with pytest.raises(CaptureError):
            F.pct_of(bad, "x")


def test_plain_title_drops_internal_names():
    assert "H1" not in F.plain_title("held-out success (H1-H4)")


def test_windowed_weights_by_episodes():
    series = [(1, 1, 1), (2, 0, 3), (6, 2, 2)]
    assert F.windowed(series, 5) == [(3.0, 0.25), (8.0, 1.0)]


def test_start_series_reads_one_start():
    steps = [{"step": 1, "by_start": [{"start": "L", "success": 2, "episodes": 4},
                                      {"start": "R", "success": 0, "episodes": 0}]},
             {"step": 2, "schedule_step": 37,
              "by_start": [{"start": "L", "success": 1, "episodes": 2}]}]
    assert F.start_series(steps, "L") == [(1, 2, 4), (37, 1, 2)]
    assert F.start_series(steps, "R") == []


# -- ep-report -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def prim():
    return F.parse_primaries(REPORT)


@pytest.fixture(scope="module")
def settings():
    return F.parse_settings(REPORT)


def test_primaries(prim):
    assert set(prim) >= {"1", "2", "3", "3b", "4", "4b"}
    one = prim["1"]
    assert one.tasks == 600
    assert set(one.means) == set(F.ARMS)
    assert (one.means["start"], one.means["rl"], one.means["success"],
            one.means["oracle"]) == (7.2, 21.0, 1.1, 35.9)
    assert one.diffs["RL - SFT-s"].reading == "differs above"


def test_settings(settings):
    assert settings.e == 8960
    assert settings.seeds == (1, 2, 3)
    assert 2 * settings.half == settings.e


def test_budget(settings, prim):
    b = F.parse_budget(REPORT, settings, prim)
    assert [b.points[("rl", x)][0] for x in F.BUDGETS] == [19.9, 30.9, 21.0]
    assert [b.points[("success", x)][0] for x in F.BUDGETS] == [1.5, 4.0, 1.1]
    assert b.slope[1] > 0  # the training-reward slope's interval is above 0
    title = F.budget_title(b)
    assert title == ("RL's held-out success peaked at half the budget and fell by the full "
                     "one; filter-and-imitate stayed near zero")
    # round 7: the subtitle keys the marks; "still improving" moved to reward-vs-heldout
    assert F.budget_subtitle(b, prim["1"].means["start"]) == (
        "E = 8,960 tries. Bands: 95% intervals; thin lines: each seed. Dashed: the start, 7.2.")
    alt = F.budget_alt(b, prim["1"].means["start"], settings.seeds)
    assert "seed 1 8/28/13; seed 2 27/29/16; seed 3 24/36/34" in alt


def test_budget_reads_the_steps_the_runs_read(settings, prim):
    b = F.parse_budget(REPORT, settings, prim)
    assert b.read == {"E/4": (17, 2176), "E/2": (35, 4480), "E": (70, 8960)}
    assert b.window == 50
    assert F.e_vs_half(b) == "lower at E than at E/2 (the intervals do not overlap)"


def test_reward_vs_heldout_follows_the_verdict_line(settings, prim):
    b = F.parse_budget(REPORT, settings, prim)
    rows = F.parse_training(REPORT)
    assert F.improving_fires(b)
    assert F.reward_title(b, rows, settings.seeds) == F.REWARD_TITLE
    assert [(s, x, lab) for s, x, _, _, _, lab in F.reward_points(b)] == [
        (17, "E/4", "19.9%"), (35, "E/2", "30.9% (peak)"), (70, "E", "21.0%")]
    assert F.reward_caption(b, rows, settings.seeds) == (
        "Training reward (line) kept climbing to step 70, but held-out success (points) "
        "peaked at step 35 and fell by the end.")
    alt = F.reward_alt(b, prim["1"].means["start"], rows, settings.seeds)
    assert "from 0.19 in the first 10 steps to 0.63 in the last 10" in alt
    # a seed whose slope is not above 0 refuses the "still rising" note
    bad = F.Budget(b.e, b.points, b.slope, (0.0026, -0.001, 0.0024), b.window, b.line,
                   b.read)
    with pytest.raises(CaptureError):
        F.reward_title(bad, rows, settings.seeds)
    flat = {**rows, ("rl", 2, "R"): rows[("rl", 2, "R")][:2] + (-0.001,)}
    with pytest.raises(CaptureError, match="not all above 0"):
        F.reward_title(b, flat, settings.seeds)
    # held-out success still rising at E: the title's second half does not hold
    pts = {**b.points, ("rl", "E"): (40.0, 37.0, 43.0, (40.0, 40.0, 40.0))}
    with pytest.raises(CaptureError, match="peak"):
        F.reward_title(F.Budget(b.e, pts, b.slope, b.seed_slopes, b.window, b.line, b.read),
                       rows, settings.seeds)


def test_verdict_subtitle_quotes_the_qualifier_only_when_it_fired(prim):
    assert "still improving" in F.verdict_subtitle(prim, ES.STILL_IMPROVING, 50, 8960)
    assert "still improving" not in F.verdict_subtitle(prim, "RL ahead", 50)


def test_nice_top():
    assert F.nice_top(61.6, 25) == 75
    assert F.nice_top(23.1, 10) == 30
    assert F.nice_top(100, 25, room=1.0) == 100


def test_sftrl_records_must_carry_schedule_steps(settings):
    ok = [{"step": i, "schedule_step": 35 + i} for i in range(1, 36)]
    assert F.sftrl_steps_hold(ok, settings)
    assert not F.sftrl_steps_hold([{"step": i} for i in range(1, 36)], settings)


def test_verdict_matches_epstats():
    v = F.parse_verdict(REPORT)
    assert v.outcome == ES.outcome(v.held)
    assert v.line.startswith(v.outcome)
    assert F.verdict_flow_title(v).endswith(v.outcome)


def test_verdict_flow_renders_a_failed_precondition(tmp_path):
    v = F.parse_verdict(REPORT)
    held = dict(v.held, pre=False)
    nopre = F.VerdictRead(held, v.outcome, v.line, v.unread)
    with F.styled(LIGHT):
        p = F.figure_verdict_flow(LIGHT, nopre, 50, out=tmp_path)
    assert p.exists()


def test_asking_refuses_a_missing_seed_row():
    lines = REPORT.splitlines()
    cut = "\n".join(ln for ln in lines if not ln.startswith("  oracle      3     59.8%"))
    with pytest.raises(CaptureError):
        F.parse_asking(cut)


def test_asking():
    ask = F.parse_asking(REPORT)
    assert ask.guess_baseline == 41.3  # parsed, not drawn (its denominator is unprinted)
    assert ask.shortcut_zero
    assert ask.n_seeds["rl"] == 3


def test_beyond_checks_refuse_a_capture_that_contradicts_the_claims(prim):
    # round 7 split beyond-success into recovery and asking; both titles keep these checks
    assert F.recovery_title(prim) == F.RECOVERY_TITLE
    assert F.asking_title(prim) == F.ASKING_TITLE
    assert F.asks_well(prim, "oracle") and not F.asks_well(prim, "rl")
    F.beyond_checks(prim)  # the real capture passes

    def with_(key, **kw):
        return {**prim, key: dataclasses.replace(prim[key], **kw)}
    three = prim["3"]
    d = dataclasses.replace(three.diffs["RL - SFT-s"], reading="matches")
    with pytest.raises(CaptureError, match="almost never does"):
        F.beyond_checks(with_("3", diffs={**three.diffs, "RL - SFT-s": d}))
    with pytest.raises(CaptureError, match="almost never does"):
        F.beyond_checks(with_("3", means={**three.means, "success": ES.MARGIN}))
    # RL asking well in every seed: scripted demonstrations are no longer the only arm
    four, four_b = prim["4"], prim["4b"]
    with pytest.raises(CaptureError, match="not only scripted"):
        F.beyond_checks({**prim,
                         "4": dataclasses.replace(four, seeds={**four.seeds,
                                                               "rl": (99.0, 99.0, 99.0)}),
                         "4b": dataclasses.replace(four_b, seeds={**four_b.seeds,
                                                                  "rl": (0.0, 0.0, 0.0)})})
    # the subtitle says three seeds
    with pytest.raises(CaptureError, match="three seeds"):
        F.beyond_checks(prim, (1, 2))
    with pytest.raises(CaptureError, match="seeds, not 3"):
        F.beyond_checks(with_("4", seeds={**four.seeds, "rl": (89.0, 0.0)}))
    with pytest.raises(CaptureError, match="one model"):
        F.beyond_checks(with_("4", seeds={**four.seeds, "start": (10.7, 10.7, 10.7)}))


def test_training_text_points_to_the_x_rows_and_uses_the_posts_names():
    # review round 8, f6314cb57: the X rows are in §5's ep-training receipt
    sub = F.training_subtitle((1, 2, 3))
    assert sub.endswith("their reward is in §5's Validation and reproducibility.")
    assert "table below" not in sub and "SFT->RL" not in sub and "SFT then RL" in sub
    rows = F.parse_training(REPORT)
    alt = F.training_alt(rows, (1, 2, 3))
    assert "SFT->RL" not in alt and "SFT then RL from the request: first 10" in alt


def test_training_title_rule():
    up = {("rl", 1, "L"): (0.2, 0.7), ("rl", 1, "R"): (0.1, 0.6),
          ("control", 1, "L"): (0.1, 0.05), ("control", 1, "R"): (0.05, 0.01)}
    assert "falls for the shuffle control" in F.training_title(up)
    flat = dict(up)
    flat[("rl", 1, "R")] = (0.3, 0.2)
    assert F.training_title(flat).startswith("RL's reward does not rise")


# -- the other captures --------------------------------------------------------------

def test_episode_view():
    ep = F.parse_episode_view(F.EPISODE_VIEW.read_text())
    assert (ep.trained, ep.total, ep.masked) == (91, 634, 543)
    assert ep.success
    assert [s.tokens for s in ep.segments if s.mark == "trained"] == [39, 25, 27]


WARM_FULL, HEAD_FULL = F.WARMUP_FULL.read_text(), F.HEAD_START_FULL.read_text()
WARM_CUT, HEAD_CUT = F.WARMUP_EXAMPLE.read_text(), F.EPISODE_VIEW.read_text()


def test_scripted_help_parses_both_captures():
    wx = F.parse_warmup_example(WARM_CUT)
    assert (wx.id, wx.kind, wx.number, wx.examples) == ("wf-warmup-0292", "F2", 1, 24)
    assert wx.request == "Update Ursula's team to Legal."
    assert (wx.trained, wx.total) == (22, 491)
    assert [(s.role, s.tokens) for s in wx.segments] == [("prompt", 469), ("assistant", 22)]
    assert '"search_contacts"' in wx.segments[1].text
    sh = F.read_scripted()
    assert sh.wx.id == wx.id and sh.ep.trained == 91
    rows = F.scripted_rows(sh.wx, sh.ep)
    assert [h for h, _ in rows] == [F.WARMUP_HEADING, F.HEAD_START_HEADING]
    assert [(lab, s.tokens, s.mark) for lab, s in rows[0][1]] == [
        ("the prompt", 469, "context"), ("the search call", 22, "trained")]
    assert [(lab, s.tokens, s.mark) for lab, s in rows[1][1]] == [
        ("the prompt", 395, "context"),
        ("the look-up, given", 22, "given, not trained"),
        ("the tool's result", 56, "not trained"),
        ("the model's turn", 39, "trained")]
    # the full prompt: nothing cut, in its three parts
    assert " ..." not in sh.wx.segments[0].text
    assert F.tool_names(sh.warm_prompt) == ["search_contacts", "update_contact",
                                            "differentiate"]
    assert F.tool_names(sh.head_prompt) == ["delete_document", "rename_document",
                                            "search_documents"]
    assert F.request_of(sh.head_prompt) == "Remove the Q2 security file from the shared docs."
    alt = F.scripted_alt(sh)
    for bit in ("469 tokens, context", "22 tokens, trained", "56 tokens, not trained",
                "39 tokens, trained", "22 tokens, given, not trained", "395 tokens, context",
                F.WARMUP_STOP, F.HEAD_START_GO, "side by side", "nothing cut",
                "Update Ursula's team to Legal.", "Is this the document you want to delete?"):
        assert bit in alt
    assert "<|im_end|>" not in alt  # the markup is drawn, not read out


def test_scripted_help_refuses_what_it_cannot_draw():
    text = WARM_CUT
    with pytest.raises(CaptureError, match="stop note"):
        F.parse_warmup_example(text.replace("The example stops", "The example goes on"))
    with pytest.raises(CaptureError, match="printed"):
        F.parse_warmup_example(text.replace("22 of 491 (4.5%)", "22 of 491 (4.6%)"))
    with pytest.raises(CaptureError, match="not a search"):
        F.parse_warmup_example(text.replace('"name": "search_contacts"',
                                            '"name": "update_contact"'))
    ep = F.parse_episode_view(HEAD_CUT)
    with pytest.raises(CaptureError, match="not after the look-up"):
        F.head_start_rows(dataclasses.replace(ep, start="R: from the request"))
    with pytest.raises(CaptureError, match="rows"):
        F.head_start_rows(dataclasses.replace(ep, segments=ep.segments[:1] + ep.segments[2:]))


def test_scripted_help_full_captures_must_match_the_cut_ones():
    load = F.load_scripted
    with pytest.raises(CaptureError, match="--full"):  # the cut capture is not the full one
        load(WARM_CUT, WARM_CUT, HEAD_FULL, HEAD_CUT)
    with pytest.raises(CaptureError, match="--full"):
        load(WARM_FULL, WARM_CUT, HEAD_CUT, HEAD_CUT)
    # a different text in a segment the cut capture shows
    with pytest.raises(CaptureError, match="segment 3's full text"):
        load(WARM_FULL, WARM_CUT, HEAD_FULL.replace('"doc_5259"', '"doc_5260"', 1),
             HEAD_CUT)
    # a token count that differs
    with pytest.raises(CaptureError):
        load(WARM_FULL, WARM_CUT.replace("469 tokens", "468 tokens"), HEAD_FULL, HEAD_CUT)
    with pytest.raises(CaptureError, match="request"):
        load(WARM_FULL.replace("request                            Update Ursula's",
                               "request                            Update Ulla's"),
             WARM_CUT.replace("request                            Update Ursula's",
                              "request                            Update Ulla's"),
             HEAD_FULL, HEAD_CUT)



# -- warmup-compare: one scripted example, whole episode against first move ------------

WHOLE_FULL_PATH, WHOLE_CUT_PATH, _, _ = F.warmup_compare_paths()["whole5"]
WHOLE_FULL, WHOLE_CUT = WHOLE_FULL_PATH.read_text(), WHOLE_CUT_PATH.read_text()


def test_warmup_compare_reads_one_row_both_ways():
    wc = F.read_warmup_compare()
    assert wc.whole.id == wc.first.id == "wf-warmup-0292"
    assert wc.whole.request == "Update Ursula's team to Legal."
    assert wc.starts == ("whole episodes, 5 steps", "first move only, 3 steps")
    (ha, sa, a), (hb, sb, b) = F.warmup_compare_rows(wc)
    assert (ha, hb) == (F.WHOLE_HEADING, F.FIRST_HEADING)
    assert [(lab, s.tokens, s.mark) for lab, s in a] == [
        ("the prompt", 469, "context"), ("the search call", 22, "trained"),
        ("the tool's result", 79, "not trained"), ("the update call", 31, "trained"),
        ("the tool's result", 78, "not trained"), ("the final message", 12, "trained")]
    assert [(lab, s.tokens, s.mark) for lab, s in b] == [
        ("the prompt", 469, "context"), ("the search call", 22, "trained")]
    assert [s for _, s in b] == [s for _, s in a[:2]]  # the same rows, text and all
    assert F.warmup_tally(wc.whole) == "65 of 691 tokens trained (9.4%): 3 turns"
    assert F.warmup_tally(wc.first) == "22 of 491 tokens trained (4.5%): 1 turn"
    assert F.held_words(wc.prompt) == ("system message, 3 tool signatures; then the "
                                       "user's request:")
    cap = F.warmup_compare_caption(wc)
    assert ("three turns (the search call, the update call and the final message; 65 of "
            "691 tokens)") in cap and "the search call only (22 of 491)" in cap
    assert "§1's episode shows the head start" in cap
    assert "outputs/warmup-example-full.txt" in cap
    alt = F.warmup_compare_alt(wc)
    for bit in (F.WARMUP_COMPARE_TITLE, F.WARMUP_STOP, "update a contact",
                "6. the final message, 12 tokens, trained", "79 tokens, not trained",
                "the tool's result, the update call, the tool's result and the final "
                "message", "65 of 691", "22 of 491", "Update Ursula's team to Legal."):
        assert bit in alt
    assert "<|im_end|>" not in alt


def test_warmup_compare_refuses_two_rows_or_a_cut_example():
    first_full, first_cut = WARM_FULL, WARM_CUT
    with pytest.raises(CaptureError, match="not a whole episode"):  # first-move as whole
        F.load_warmup_compare(first_full, first_cut, first_full, first_cut)
    with pytest.raises(CaptureError, match="not one example"):
        F.load_warmup_compare(WHOLE_FULL, WHOLE_CUT,
                              first_full.replace("wf-warmup-0292", "wf-warmup-0293"),
                              first_cut.replace("wf-warmup-0292", "wf-warmup-0293"))
    with pytest.raises(CaptureError, match="first messages"):
        F.load_warmup_compare(WHOLE_FULL, WHOLE_CUT,
                              first_full.replace('     "Ursula"}}', '     "Ursul"}}'),
                              first_cut.replace('     "Ursula"}}', '     "Ursul"}}'))
    with pytest.raises(CaptureError, match="a stop note"):
        F._parse_warmup(WHOLE_CUT.replace("  assistant tokens (trained)",
                                          "  " + STOP_NOTE
                                          + "\n  assistant tokens (trained)"),
                        "t", first_move=False)


def test_whole_episode_rows_and_card_labels():
    S = F.Segment
    p = S("prompt", 5, "context", "p")
    call = S("assistant", 3, "trained", '<tool_call> {"name": "search_contacts"} </tool_call>')
    act = S("assistant", 3, "trained", '<tool_call> {"name": "update_contact"} </tool_call>')
    res = S("tool", 4, "not trained", "r")
    end = S("assistant", 2, "trained", "Done.")
    assert F.whole_episode_rows((p, call, res, act, res, end), "t")
    with pytest.raises(CaptureError, match="not a whole episode"):
        F.whole_episode_rows((p, call, end), "t")
    with pytest.raises(CaptureError, match="first call is not a search"):
        F.whole_episode_rows((p, act, res, end), "t")
    with pytest.raises(CaptureError, match="final message"):
        F.whole_episode_rows((p, call, res, act), "t")
    assert [F.warmup_card_label(s) for s in (p, call, res, act, end)] == [
        "the prompt", "the search call", "the tool's result", "the update call",
        "the final message"]


def test_warmup_compare_checkpoints_are_the_dose_figures():
    import json
    meta = json.loads((F.OUTPUTS / "warmup" / F.WHOLE_LABEL / "dose-005" / "train.json")
                      .read_text())
    k0 = (F.OUTPUTS / "k0-Qwen2.5-1.5B-Instruct-warmup-5-idkeyed.txt").read_text()
    trained = F.trained_line(k0, "k0")
    F.check_checkpoint(WHOLE_CUT, meta, trained, F.WHOLE_LABEL, 5, "t")
    with pytest.raises(CaptureError, match="not F1F2-seed1 at dose 10"):
        F.check_checkpoint(WHOLE_CUT, meta, trained, F.WHOLE_LABEL, 10, "t")
    with pytest.raises(CaptureError, match="data_sha256"):
        F.check_checkpoint(WHOLE_CUT, {**meta, "data_sha256": "0" * 64}, trained,
                           F.WHOLE_LABEL, 5, "t")
    with pytest.raises(CaptureError, match="dose figure's start"):
        F.check_checkpoint(WHOLE_CUT, {**meta, "adapter_sha256": "f" * 64}, trained,
                           F.WHOLE_LABEL, 5, "t")


def test_episode_masking_draws_the_full_episode():
    fe = F.read_masking()
    ep = fe.ep
    cut = F.parse_episode_view(HEAD_CUT)
    # every segment's role, tokens and mark is the cut capture's (the post's receipt)
    assert [(s.role, s.tokens, s.mark) for s in ep.segments] == [
        (s.role, s.tokens, s.mark) for s in cut.segments]
    assert [s.tokens for s in ep.segments] == [395, 22, 56, 39, 15, 25, 55, 27]
    assert (ep.trained, ep.total, ep.masked) == (91, 634, 543)
    assert " ..." not in ep.segments[0].text  # nothing cut
    assert F.tool_names(fe.prompt) == ["delete_document", "rename_document",
                                       "search_documents"]
    assert F.trained_turns(ep) == [4, 6, 8]
    assert F.reward_heading(ep) == "The episode's one reward, at the end: success"
    assert "turns 4, 6 and 8 (91 of 634 tokens, 14.4%)" in F.reward_note(ep)
    assert "The other 543 (85.6%) are context" in F.masking_subtitle(ep)
    assert F.CARD_LABEL["user"] == "the user's reply"
    alt = F.masking_alt(fe)
    for bit in ("nothing cut", "5. the user's reply, 15 tokens, not trained",
                "8. the model's turn, 27 tokens, trained", "turns 4, 6 and 8",
                "Remove the Q2 security file from the shared docs.",
                "Is this the document you want to delete?"):
        assert bit in alt
    assert "<|im_end|>" not in alt and "…" not in alt


def test_episode_masking_refuses_a_capture_off_the_cut_one():
    load = F.load_full_episode
    with pytest.raises(CaptureError, match="--full"):  # the cut capture is not the full one
        load(HEAD_CUT, HEAD_CUT)
    with pytest.raises(CaptureError, match="segment 4's full text"):
        load(HEAD_FULL.replace("Is this the document", "Is that the document"), HEAD_CUT)
    with pytest.raises(CaptureError, match="segments"):  # a mark that differs
        load(HEAD_FULL, HEAD_CUT.replace("15 tokens, not trained", "15 tokens, context"))
    with pytest.raises(CaptureError):  # a token count that differs
        load(HEAD_FULL.replace("25 tokens, trained", "26 tokens, trained"), HEAD_CUT)

def test_check_full():
    S = F.Segment
    cut = (S("prompt", 5, "context", "a b c ..."), S("assistant", 2, "trained", "x y"))
    F.check_full((S("prompt", 5, "context", "a bc d e"), S("assistant", 2, "trained", "xy")),
                 cut, "t")  # whitespace is the report's wrapping, not the text
    with pytest.raises(CaptureError, match="segment 2"):
        F.check_full((S("prompt", 5, "context", "a b c d"),
                      S("assistant", 2, "trained", "x y z")), cut, "t")
    with pytest.raises(CaptureError, match="segment 1"):
        F.check_full((S("prompt", 5, "context", "a b d"),
                      S("assistant", 2, "trained", "x y")), cut, "t")
    with pytest.raises(CaptureError, match="segments"):
        F.check_full((S("prompt", 5, "context", "a b c"),), cut, "t")


def test_split_prompt_and_template_runs():
    t1 = '{"type": "function", "function": {"name": "f"}}'
    t2 = '{"type": "function", "function": {"name": "g", "d": "a \\"q\\""}}'
    text = (f"<|im_start|>system Hi there. # Tools Use them. <tools> {t1} {t2} </tools> "
            "Reply.<|im_end|> <|im_start|>user Do it.<|im_end|> <|im_start|>assistant")
    pp = F.split_prompt(text, "t")
    assert pp.system == "<|im_start|>system Hi there."
    assert pp.tools == (t1, t2) and F.tool_names(pp) == ["f", "g"]
    assert F.request_of(pp) == "Do it."
    assert " ".join(pp.parts()) == text
    with pytest.raises(CaptureError, match="not JSON"):
        F.split_prompt(text.replace(t1, t1[:-1]), "t")
    with pytest.raises(CaptureError, match="printed function"):
        F.split_prompt(text.replace(t1, '{"type":"function"}'), "t")
    with pytest.raises(CaptureError, match="system, tools, request"):
        F.split_prompt(text.replace("<|im_start|>user", "<|im_start|>tool"), "t")
    assert F.template_runs("<tool_call> {} </tool_call><|im_end|>") == [
        (0, "<tool_call>", True), (11, " {} ", False), (15, "</tool_call>", True),
        (27, "<|im_end|>", True)]
    assert F.template_runs("plain") == [(0, "plain", False)]
    assert F.plain("<|im_start|>user Hi.<|im_end|> <|im_start|>assistant") == "Hi."


def test_start_share():
    sh = F.parse_start_share(REPORT)
    assert sh.groups == {"L": 1276, "X": 389, "R": 1695}
    assert sh.per_step == {"L": (12, 75), "X": (0, 31), "R": (12, 81)}
    assert sh.n_seeds == 3 and sh.default_l == (1, 2)


def _row(step, task, start, sample, reward, kind="F1 rename"):
    return {"step": step, "id": task, "start": start, "sample": sample, "reward": reward,
            "kind": kind}


def _group(step, task, start, rewards, kind="F1 rename"):
    return [_row(step, task, start, i, r, kind) for i, r in enumerate(rewards)]


def test_pick_shapes_takes_the_first_mixed_group_and_its_first_success():
    rows = (_group(1, "a", "R", [0] * 8)                       # not mixed
            + _group(1, "b", "R", [1] * 7 + [0])               # 7 of 8: not mixed
            + _group(1, "c", "L", [0, 0, 1, 0, 1, 0, 0, 0], kind="F2")  # another kind
            + _group(2, "d", "R", [0, 0, 0, 1, 0, 1, 0, 0])    # R: 2 of 8, sample 3
            + _group(2, "e", "L", [1, 0, 1, 1, 1, 1, 1, 0])    # L: 6 of 8, sample 0
            + _group(3, "f", "R", [0, 1, 1, 0, 0, 0, 0, 0])    # a later R: not taken
            + _group(4, "g", "X", [0, 0, 0, 0, 0, 0, 1, 1]))   # X: 2 of 8, sample 6
    got = F.pick_shapes(rows)
    assert [(p.start, p.task, p.sample, p.wins, p.order) for p in got.values()] == [
        ("R", "d", 3, 2, 4), ("L", "e", 0, 6, 5), ("X", "g", 6, 2, 7)]
    assert F.shapes_rule(got).startswith("For each start, the first F1 rename group in run "
                                         "order (step, then order within the step) in which "
                                         "2 to 6 of its 8 tries succeeded")


def test_pick_shapes_refuses_a_missing_start_and_a_split_group():
    with pytest.raises(CaptureError, match="no mixed"):
        F.pick_shapes(_group(1, "a", "R", [1, 1, 0, 0, 0, 0, 0, 0]))
    split = _group(1, "a", "R", [1, 0]) + _group(1, "b", "L", [1, 0]) + [_row(1, "a", "R", 2, 1)]
    with pytest.raises(CaptureError, match="split"):
        F.run_groups(split)
    with pytest.raises(CaptureError, match="step order"):
        F.run_groups(_group(2, "a", "R", [1, 0]) + _group(1, "b", "R", [1, 0]))


@pytest.fixture(scope="module")
def shapes():
    return F.read_shapes()


def test_episode_shapes_reads_the_run(shapes):
    assert [(c.pick.start, c.pick.step, c.pick.task, c.pick.sample, c.pick.wins)
            for c in shapes] == [("R", 2, "wf-train-2858", 4, 2), ("L", 3, "wf-train-2528", 1, 6),
                                 ("X", 28, "wf-train-1987", 0, 6)]
    assert [c.own for c in shapes] == [1, 3, 5]  # the rule steps down R, L, X
    assert [c.seed for c in shapes] == [1, 1, 1]
    labels = [[lab for lab, _ in F.shape_rows(c)] for c in shapes]
    assert labels[2][:6] == ["the prompt", "the search call", "the tool's result",
                             "the rename call", "the tool's error", "a question"]
    assert [F.shape_tally(c.fe.ep) for c in shapes] == [
        "200 of 914 tokens trained (21.9%)", "110 of 765 tokens trained (14.4%)",
        "134 of 827 tokens trained (16.2%)"]


def test_episode_shapes_refuses_a_capture_off_the_record(shapes):
    c = shapes[1]
    full, cut = F.shapes_paths(c.pick)
    row = next(r for r in F.run_rows(F.SHAPES_RUN / "episodes.jsonl")
               if r["id"] == c.pick.task and r["sample"] == c.pick.sample)
    names = (full.name, cut.name)
    F.shape_column(c.pick, row, full.read_text(), cut.read_text(), names)
    bad = dict(row, seg=[list(x) for x in row["seg"]])
    bad["seg"][3][1] += 1
    with pytest.raises(CaptureError, match="run record"):
        F.shape_column(c.pick, bad, full.read_text(), cut.read_text(), names)
    with pytest.raises(CaptureError, match="2 given calls"):
        F.shape_column(c.pick, dict(row, prefilled_turns=2), full.read_text(),
                       cut.read_text(), names)
    other = dataclasses.replace(c.pick, task="wf-train-0001")
    with pytest.raises(CaptureError, match="not wf-train-0001"):
        F.shape_column(other, row, full.read_text(), cut.read_text(), names)


def test_episode_shapes_text(shapes):
    assert F.shapes_subtitle(shapes) == ("Three real training episodes from the RL run "
                                         "(seed 1), the same kind of task: rename a document")
    alt = F.shapes_alt(shapes)
    assert alt.startswith(F.SHAPES_TITLE + ". ")
    assert ("falls in the R row after the prompt, in the L row after the result and in the "
            "X row after the error") in alt
    assert "hatched sand, turns given by the script, not trained" in alt
    assert "search (given) (given)" in alt and "its group: 2 of 8 tries succeeded" in alt
    cap = F.shapes_caption(shapes)
    assert cap.startswith("Three real RL training episodes (seed 1), one per start.")
    assert "context the model isn't trained on" in cap


@needs_scores
def test_alt_capture_keeps_the_shapes_receipt():
    lines = F.alt_capture_lines(F.figure_texts(REPORT))
    i = lines.index("Figure episode-shapes")
    j = lines.index("Figure task-map")
    block = lines[i:j]
    want = ["    RL groups from R (seeds pooled)  1,695 of 3,360 = 50.4%",
            "    RL groups from L (seeds pooled)  1,276 of 3,360 = 38.0%",
            "    RL groups from X (seeds pooled)  389 of 3,360 = 11.6%"]
    k = block.index(want[0])
    assert block[k:k + 3] == want


def test_task_map():
    tm = F.parse_task_map(TASKS, REPORT)
    F.task_map_check(tm, REPORT)
    assert F.task_map_title(tm) == ("Every call is made in training; what's held out is two "
                                    "new dependencies, documents -> share and event -> "
                                    "create")
    assert tm.cancel_offered == 126 and tm.cancel_in_chain == 0
    assert all(F.FAMILY.get(k) for k in tm.chains)  # every family has a plain label


def test_start_signal():
    ss = F.read_start_signal()
    assert ss.pooled_l == (35, 120)
    assert ss.pooled_r == (26, 120)
    assert ss.cold_l == {"F5 ask": (13, 20), "F5 twin": (8, 20)}
    assert ss.from_l == {"F1": (8, 20), "F2": (5, 20), "F3": (5, 20), "F4": (6, 20),
                         "F5 ask": (8, 20), "F5 twin": (3, 20)}
    # R's sharing split from the CUDA gate capture; its F5 sums to the report's "F5 9"
    assert ss.from_r == {"F1": (10, 20), "F2": (5, 20), "F3": (0, 20), "F4": (2, 20),
                         "F5 ask": (6, 20), "F5 twin": (3, 20)}
    assert F.signal_zeros(ss) == [("R", "F3")]


def test_start_signal_split_is_checked():
    gate = F.GATE_REPORT.read_text()
    split = F.GATE_SPLIT.read_text()
    # the laptop's capture of the same start is refused (a design check, not the receipt)
    laptop = (F.ROOT / "outputs" / "gate-1.5B-warmup-firstmove-low-3-seed1-R.txt").read_text()
    with pytest.raises(F.CaptureError, match="not the CUDA capture"):
        F.parse_start_signal(gate, laptop)
    # one R row moved between the sharing kinds still sums to F5 9; moved into F4 it doesn't
    bad = split.replace("  F4          20  160   2 (1%)    2 of 20",
                        "  F4          20  160   3 (2%)    3 of 20", 1)
    assert bad != split
    with pytest.raises(F.CaptureError, match="R's F4 sums to 3"):
        F.parse_start_signal(gate, bad)


def test_start_signal_split_hash_is_checked(tmp_path):
    copy = tmp_path / "split.txt"
    copy.write_text(F.GATE_SPLIT.read_text() + "\n")
    with pytest.raises(F.CaptureError, match="Milestone 1 recorded"):
        F.read_start_signal(split=copy)


def test_bar_label():
    assert F.bar_label(0, 20) == "0/20"
    assert F.bar_label(35, 120, True) == "35/120 (29.2%)"
    assert F.bar_label(26, 120, True) == "26/120 (21.7%)"


def test_start_signal_caption():
    ss = F.read_start_signal()
    assert F.signal_caption(ss) == (
        "Mixed-reward groups by task type and starting state. Each task was attempted "
        "eight times; a task is mixed if those attempts include both successes and "
        "failures. The pooled results exceeded the predefined thresholds (25% after the "
        "look-up, 15% from the request), but moving an event from the request produced no "
        "mixed groups. Each task type also needed at least 3 of 20 mixed after the look-up. "
        "GPU pilot, 120 gate tasks per starting state.")
    under = dataclasses.replace(ss, pooled_r=(18, 120))  # 15%: not over the line
    with pytest.raises(F.CaptureError, match="not over its line"):
        F.signal_caption(under)


def test_dose_dial():
    dots = {d.key: d for d in F.load_dose()}
    assert {k: (d.first, d.solved) for k, d in dots.items()} == {
        "cold": ((6, 400), (37, 160)),
        "whole5": ((298, 400), (0, 160)),
        "askretry5": ((300, 400), (0, 160)),
        "first5": ((317, 400), (5, 160)),
        "first3": ((300, 400), (16, 160)),
    }
    ss = F.read_start_signal()
    assert [k for k, d in dots.items() if ss.sha in d.trained] == ["first3"]
    line = F.g23_line(F.GATE_REPORT.read_text())
    assert line == 60
    assert F.dose_title(list(dots.values()), line) == (
        "Warm-ups taught the model to search first, but hurt what came next")
    assert {d.g for d in dots.values()} == {8}
    assert F.dose_chosen(list(dots.values()), F.GATE_REPORT.read_text()) == "first3"


def test_dose_caption_is_built_from_the_dots():
    dots = F.load_dose()
    assert F.dose_caption(dots, "first3") == (
        "Each point is a starting model tested on the laptop. The untrained model rarely "
        "searched first (6 of 400 tries) but solved the most ambiguous requests when given "
        "the search result (37 of 160). Warm-ups reversed that pattern: they made the model "
        "search first in about three tries out of four, but cut its success afterward. The "
        "whole-episode warm-ups solved none of the ambiguous requests. Among the warm-ups, "
        "the 3-step first-move one kept the most (16 of 160), so I chose it as the start. "
        "The two axes come from different tests, not from the same episodes. Searching "
        "first was read from the original request: 400 tries across 50 development tasks. "
        "Solving was read with episodes started after the search, on sharing requests whose "
        "name matches several people, which need a clarifying question: 160 tries across 20 "
        "development tasks. Each task was tried eight times.")


def test_dose_caption_refuses_claims_the_data_does_not_make():
    dots = F.load_dose()

    def swap(key, **kw):
        return [dataclasses.replace(d, **kw) if d.key == key else d for d in dots]
    with pytest.raises(CaptureError, match="solved some"):
        F.dose_caption(swap("whole5", solved=(1, 160)), "first3")
    with pytest.raises(CaptureError, match="kept the most"):
        F.dose_caption(swap("first5", solved=(20, 160)), "first3")
    with pytest.raises(CaptureError, match="cut success"):
        F.dose_caption(swap("first3", solved=(40, 160)), "first3")
    with pytest.raises(CaptureError, match="three"):
        F.dose_caption(swap("first5", first=(360, 400)), "first3")
    with pytest.raises(CaptureError, match="kept the most"):
        F.dose_caption(dots, "first5")


def test_dose_labels_one_per_cluster_the_start_named():
    dots = F.load_dose()
    assert F.dose_labels(dots, "first3") == [
        (["cold"], "No warm-up"),
        (["whole5", "askretry5"],
         "Whole episodes, 5 steps, with or without asking/retries (two dots)"),
        (["first5"], "First move only, 5 steps"),
        (["first3"], "First move only, 3 steps (the start)"),
    ]
    # the warm-up comparison figure names this start; the shared label must still say it
    assert "whole episodes, 5 steps" in F.dose_labels(dots, "first3")[1][1].lower()
    # one colour per approach, none of them RL's orange
    assert set(F.DOSE_COLOUR.values()) == {"control", "start", "oracle"}
    assert set(F.DOSE_APPROACH) == {k for k, _, _ in F.DOSE_STARTS}


def test_dose_alt_names_every_dot_and_the_overlap():
    dots = F.load_dose()
    alt = F.dose_alt(dots, 60, "first3")
    assert alt.startswith("Warm-ups taught the model to search first, but hurt what came "
                          "next. Each point is a starting model evaluated on the laptop. ")
    for d in dots:
        assert f"searched first {d.first[0]} of {d.first[1]}, solved {d.solved[0]} of " \
               f"{d.solved[1]}" in alt
    assert "(amber, two dots overlapping): searched first 298 of 400" in alt
    assert ("first move only, 3 steps (the start, blue with a thicker outline): searched "
            "first 300 of 400, solved 16 of 160.") in alt


def test_dose_labels_are_checked_against_the_trained_line():
    first3 = ("warm-up SFT on F1, F2 (firstmove mix), dose 3 steps, sha256 33061470823c")
    assert F.dose_label_holds("first3", first3)
    assert not F.dose_label_holds("first5", first3)
    assert not F.dose_label_holds("whole5", first3)
    assert F.dose_label_holds("whole5", "warm-up SFT on F1, F2, dose 5 steps, sha256 x")
    assert F.dose_label_holds("cold", "no: the start as published")


def test_ask_shortcuts():
    sc = F.parse_ask_shortcuts(TASKS)
    assert sc.never_ask == (0.0, 0.0)
    assert sc.always_ask == (100.0, 100.0)


# -- every figure renders, light and dark --------------------------------------------

@pytest.mark.parametrize("name", F.NAMES)
def test_every_figure_renders_in_both_themes(name, tmp_path: Path):
    if name in ("training", "rl-behaviour") and not HAVE_RUNS:
        pytest.skip("outputs/epgrpo's step records are not here")
    if not HAVE_SCORES:
        pytest.skip("outputs/epscore's scorings are not here")
    paths = F.make_figures(name, out=tmp_path)
    assert sorted(p.name for p in paths) == [f"{name}-dark.png", f"{name}-light.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)


def test_an_unknown_figure_is_refused():
    with pytest.raises(SystemExit, match="unknown figure"):
        F.make_figures("episode-shape")



# -- round 1 review fixes (post 11) --------------------------------------------------

@pytest.mark.parametrize("theme", [LIGHT, DARK])
def test_trained_ink_is_no_arm_colour(theme):
    # f4a4592b7: the episode figures' trained tokens are not RL's orange (or any arm's)
    assert F.trained_problems(theme) == []
    assert F.TRAINED[theme.name] not in F.palette(theme).values()


def test_trained_ink_check_catches_rl_orange(monkeypatch):
    monkeypatch.setitem(F.TRAINED, "light", F.palette(LIGHT)["rl"])
    assert F.trained_problems(LIGHT)


def test_task_map_rows_carry_the_printout_names():
    tm = F.parse_task_map(TASKS, REPORT)
    assert F.task_map_row("F5 ask") == "F5 ask: share, name matches several"
    assert F.task_map_row("H1") == "H1: share a document, contact named in full"
    alt = F.task_map_alt(tm)
    assert "cancel" not in alt and "injected" not in alt
    assert F.tool_header("get_calendar_event") == "get_calendar_\nevent"


def test_design_groups_the_main_methods_first(settings):
    # review round 8, fbd6203b1: the title's three main methods, then the controls
    (g1, main), (g2, rest) = F.DESIGN_GROUPS
    assert (g1, main) == ("main methods", ("rl", "success", "sftrl"))
    assert set(rest) == {"control", "unfiltered", "oracle"}
    alt = F.design_alt(settings)
    order = [alt.index(f" {x}:") for x in ("Main methods", "RL", "Filter-and-imitate",
                                           "SFT then RL", "Controls and reference",
                                           "Shuffle control", "SFT on unfiltered tries",
                                           "SFT on scripted demonstrations")]
    assert order == sorted(order)


def test_design_uses_the_prose_names(settings):
    alt = F.design_alt(settings)
    for name in ("SFT then RL", "Filter-and-imitate", "SFT on unfiltered tries",
                 "SFT on scripted demonstrations"):
        assert name in alt
    # the post's name for the filtered-SFT arm, not the printouts' (decided 2026-12-15)
    assert "own successes" not in alt and "SFT-success" not in alt
    assert "rows" not in alt and "samples" not in F.design_subtitle(settings)


def test_start_signal_title_is_plain():
    ss = F.read_start_signal()
    title = F.signal_title(ss)
    assert title == ("Every task type gave RL a learning signal except moving an event "
                     "from the request")
    assert F.signal_subtitle(ss) == ("Tasks whose 8 tries mixed successes and failures, by "
                                     "task type (GPU pilot, the start)")
    # with no bar at 0 the title says both starts; a kind at 0 from both refuses it
    full = dataclasses.replace(ss, from_r={**ss.from_r, "F3": (1, 20)})
    assert F.signal_title(full).endswith("from both starts")
    none = dataclasses.replace(ss, from_l={**ss.from_l, "F3": (0, 20)})
    with pytest.raises(F.CaptureError):
        F.signal_title(none)
    # the caption's "at least 3 of 20 after the look-up" is checked
    assert "at least 3 of 20" in F.signal_caption(ss)
    low = dataclasses.replace(ss, from_l={**ss.from_l, "F1": (2, 20)})
    with pytest.raises(F.CaptureError):
        F.signal_caption(low)
    alt = F.signal_alt(ss)
    assert "F3 move an event 0/20, no mixed groups" in alt
    assert "F5 ask (name matches several) 6/20; F5 twin (name matches one) 3/20" in alt
    assert "all tasks 35/120 (29.2%), against 25% required overall" in alt
    assert "13 of 20" not in alt  # the untrained model is the post's text, not the figure's


def test_dose_overlap_groups_only_the_two_whole_episode_marks():
    # every mark is drawn at its true values (none below 0%); the two whole-episode
    # starts (both 0 of 160) are drawn one inside the other
    dots = F.load_dose()
    assert F.overlap_groups(F.dose_points(dots), F.DOSE_NEAR) == [["whole5", "askretry5"]]
    assert all(y >= 0 for _, y in F.dose_points(dots).values())
    assert F.overlap_groups({"a": (0.0, 0.0), "b": (5.0, 0.0)}, 2.0) == []


def test_main_result_title_by_rule(prim):
    assert F.main_result_title(prim) == (
        "On held-out workflows, RL beat one round of filter-and-imitate; scripted "
        "demonstrations had the highest mean, though the seeds didn't separate them from RL")
    assert prim["1"].diffs["RL - oracle"].reading == "can't tell"
    assert F.versus_words("can't tell", "RL", "X") == "RL and X can't be told apart"
    assert F.every_seed(prim["1"].diffs["RL - SFT-s"])
    v = F.parse_verdict(REPORT)
    assert v.line in F.verdict_subtitle(prim, v.line, 50, 8960)
    # round 7: main-result draws no verdict and no E
    sub = F.main_result_subtitle(prim)
    assert v.line not in sub and "E" not in sub.split()
    assert F.main_result_caption(prim).startswith("Each arm's success on held-out workflows")


def test_verdict_flow_plain_words():
    assert "+/-M" not in F.plain_cond("sft_matches") and "+/-5 points" in F.plain_cond(
        "sft_matches")
    assert F.plain_cond("sft_above") == "RL - filter-and-imitate differs above"
    v = F.parse_verdict(REPORT)
    alt = F.verdict_flow_alt(v, 50)
    assert "was read" not in alt and "primary 1" not in alt


def test_budget_title_rules_and_tick(settings, prim):
    b = F.parse_budget(REPORT, settings, prim)
    assert F.budget_tick(b, "E/4") == "2,176\n(about E/4: 17 steps)"
    assert F.budget_tick(b, "E/2") == "4,480\n(E/2: 35 steps)"
    up = dict(b.points)
    up[("rl", "E")] = (40.0, 38.0, 42.0, (40.0,))
    rising = F.Budget(b.e, up, b.slope, b.seed_slopes, b.window, "", b.read)
    assert F.budget_title(rising).startswith("RL's held-out success rose up to the full")


def test_asking_alt_covers_the_guessing_panel(settings, prim):
    ask, sc = F.parse_asking(REPORT), F.parse_ask_shortcuts(TASKS)
    alt = F.asking_alt(prim, ask, sc, settings.seeds)
    # counts, not rounded percents (f8ff38e5d): SFT then RL's 1 + 1 has a visible bar
    assert "RL 60 + 18 of 225" in alt and "SFT on scripted demonstrations 9 + 7 of 225" in alt
    assert "SFT then RL 1 + 1 of 225" in alt and "filter-and-imitate 0 + 5 of 225" in alt
    assert "seed 1 solved 89, needless 25" in alt
    assert alt.startswith(F.ASKING_TITLE + ". ")
    for panel in F.ASKING_PANELS:
        assert panel in alt
    # RL guessed right on 60 of its 225 ambiguous tries (ep-errs: 0 + 27 + 33)
    assert F.rl_guessed(prim, ask) == (60, 225)
    assert "60 of its 225" in F.asking_caption(prim, ask)
    ralt = F.recovery_alt(prim)
    assert ralt.startswith(F.RECOVERY_TITLE + ". ")
    assert "1,008 test tasks" in ralt and "on 342 whose" in ralt
    assert "filter-and-imitate 35.0 to 0.7" in ralt


@needs_scores
def test_recovery_and_asking_captions_reach_the_alt_capture():
    body = "\n".join(F.alt_capture_lines(F.figure_texts(REPORT)))
    block = body.split("Figure asking")[1].split("Figure episode-compare")[0]
    assert "  caption" in block and "the upper left is best" in block
    block = body.split("Figure recovery")[1].split("Figure asking")[0]
    assert "  caption" in block and "hold at 61.6%" in block
    block = body.split("Figure reward-vs-heldout")[1].split("Figure turn-cap")[0]
    assert "  caption" in block and "peaked at step 35" in block


# -- episode-compare (f35d60450) -----------------------------------------------------

def test_episode_compare_parses_both_episodes():
    rl, sft = F.load_compare()
    assert (rl.task, rl.family, rl.seed, rl.success) == ("wf-test-0008", "H1", 1, True)
    assert (sft.verdict, sft.success) == ("hit the turn cap", False)
    assert [F.turn_head(t) for t in rl.turns] == [
        "call worked", "call failed", "question", "call worked", "call worked",
        "final message"]
    assert [F.turn_head(t) for t in sft.turns] == [
        "call worked", "question", "call failed", "question", "call worked", "question"]
    assert F.result_words(rl.turns[1].result) == "error: no document matches 'orchard'"
    assert F.result_words(rl.turns[4].result) == "shared with Ben Carter"
    assert F.turn_detail(sft.turns[1])[0] == "Would you like to share the orchard doc with him?"
    assert (F.after_search(rl), F.after_search(sft)) == (5, 6)


def test_episode_compare_title_by_rule():
    eps = F.load_compare()
    assert F.compare_title(eps) == (
        "RL recovers from the failed share by searching the documents and finishes; "
        "filter-and-imitate keeps asking and hits the turn cap")


def test_turn_view_refuses_a_question_without_its_reply():
    name = F.COMPARE[1][1]
    text = (F.OUTPUTS / name).read_text()
    lines = text.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.strip().startswith("user: "))
    cut = "\n".join(lines[:i] + lines[i + 1:])
    with pytest.raises(CaptureError):
        F.parse_turn_view(cut, "success", 1)


def test_turn_view_refuses_a_turn_count_off_the_cap():
    text = (F.OUTPUTS / F.COMPARE[1][1]).read_text()
    head, _, _ = text.partition("  turn 6 (question)")
    with pytest.raises(CaptureError, match="turn cap"):
        F.parse_turn_view(head, "success", 1)


# -- the alt-text capture (fd7803cf5) ------------------------------------------------

@needs_scores
def test_alt_capture_is_every_figure_and_fits():
    texts = F.figure_texts(REPORT)
    assert [f.name for f in texts] == list(F.NAMES)
    lines = F.alt_capture_lines(texts)
    paths = {f"    {s}" for f in texts for s in f.sources}
    assert all(len(x) <= 74 for x in lines if x not in paths)
    assert all(x == x.rstrip() for x in lines)
    body = "\n".join(lines)
    for f in texts:
        assert f"Figure {f.name}" in body
    # numbers that were in alt texts with no receipt behind them: now printed here
    assert "1,695 of 3,360 = 50.4%" in body
    assert "look-up first 298/400" in body


@needs_scores
def test_alt_capture_is_deterministic():
    a = F.alt_capture_lines(F.figure_texts(REPORT))
    b = F.alt_capture_lines(F.figure_texts(REPORT))
    assert a == b


@needs_scores
def test_make_figures_writes_the_alt_capture(tmp_path: Path):
    F.make_figures("task-map", out=tmp_path)
    got = (tmp_path / F.ALT_CAPTURE.name).read_text().splitlines()
    assert got == F.alt_capture_lines(F.figure_texts(REPORT))


# -- rl-behaviour (review round 2, f2cc7cc3e) ------------------------------------------

@pytest.fixture
def behaviour():
    settings = F.parse_settings(REPORT)
    return F.parse_behaviour(REPORT, settings, F.parse_primaries(REPORT)), settings


def test_behaviour_reads_ep_rates_and_ep_budget(behaviour):
    bh, _ = behaviour
    assert bh.bands == tuple((a, a + 9) for a in range(1, 70, 10))
    assert bh.rates["act_after"] == (28.1, 53.2, 74.7, 80.8, 77.6, 65.6, 64.2)
    assert bh.rates["lookup_after_reply"] == (26.9, 21.6, 36.6, 32.7, 27.6, 25.6, 19.8)
    assert bh.rates["f14_asked"] == (39.4, 38.8, 27.0, 25.5, 28.5, 34.7, 36.3)
    assert (bh.half_step, bh.half, bh.full, bh.peak) == (35, 30.9, 21.0, "E/2")


def test_behaviour_title_by_rule(behaviour):
    bh, settings = behaviour
    assert F.behaviour_title(bh) == ("Midway through training RL acted on results most and "
                                     "asked least; after step 40 both turned back")
    late = F.Behaviour(bh.bands, dict(bh.rates, act_after=tuple(range(7))), bh.half_step,
                       bh.half, bh.full, bh.peak)
    assert F.behaviour_title(late).startswith("RL acted on results most in steps 61-70")
    alt = F.behaviour_alt(bh, settings.seeds)
    assert "28.1, 53.2, 74.7, 80.8, 77.6, 65.6, 64.2%" in alt
    assert "E/2: held-out success peaked here (30.9%; 21.0% at E)" in alt


@pytest.mark.skipif(not HAVE_RUNS, reason="outputs/epgrpo's step records are not here")
def test_behaviour_from_the_runs_equals_ep_report(behaviour):
    # the figure draws from the runs (epreport.rate_bins, epreport.budget_point); its
    # numbers must print as ep-report's receipts ep-rates and ep-budget do
    printed, settings = behaviour
    drawn = F.load_behaviour(settings)
    assert F.behaviour_matches(drawn, printed)
    off = F.Behaviour(drawn.bands, dict(drawn.rates, f14_asked=(0.0,) * 7),
                      drawn.half_step, drawn.half, drawn.full, drawn.peak)
    assert not F.behaviour_matches(off, printed)


def test_compare_boxes_keep_section_ones_key():
    # every box is a turn the model wrote: one fill, the turn type as a label
    assert set(F.BOX_WORDS) == {"call worked", "call failed", "question", "final message"}
    assert "every one written by the model" in F.compare_subtitle(F.load_compare())


def test_verdict_flow_heading_counts_its_items():
    v = F.parse_verdict(REPORT)
    assert len(F.verdict_extras(v, 50)) == len(F.EXTRA_ROLES) == 3
    assert F.EXTRAS_HEAD.startswith("Then one more reading and two qualifiers")


def test_spell_names_the_filtered_arm_as_the_post_does():
    abbr = F.parse_abbreviations(REPORT)
    assert abbr["SFT-s"] == "SFT-success"  # the report's key is unchanged
    assert F.spell("RL - SFT-s", abbr) == "RL - filter-and-imitate"
    assert F.spell("oracle - SFT-s", abbr) == "oracle-SFT - filter-and-imitate"
    assert F.upfirst("filter-and-imitate") == "Filter-and-imitate"
    assert F.upfirst("SFT then RL") == "SFT then RL"


# -- held-out success by kind (Descriptive's per-kind table) --------------------------

@pytest.fixture(scope="module")
def kinds(settings, prim):
    if not HAVE_SCORES:
        pytest.skip("outputs/epscore's scorings are not here")
    return F.parse_heldout_kinds(REPORT, settings, prim)


def test_heldout_kinds_parse(kinds, prim):
    assert kinds.tasks == 150
    assert kinds.values["rl"]["H1"] == (23.3, 37.3, 67.3)
    assert kinds.values["rl"]["H3"] == (28.0, 28.7, 67.3)
    assert kinds.values["start"]["H3"] == (18.7,)
    assert kinds.values["success"]["H1"] == (0.7, 2.7, 3.3)
    # the four kinds' mean is primary 1
    for a in F.ARMS:
        got = F.mean(kinds.mean(a, k) for k in F.HELD_OUT)
        assert abs(got - prim["1"].means[a]) <= 0.1


def test_heldout_kinds_title_by_rule(kinds):
    assert F.zero_kinds(kinds) == ["H2", "H4"]
    assert F.heldout_kinds_title(kinds) == (
        "RL's held-out success came entirely from H1 and H3; on H2 and H4 every arm "
        "scored 0 on every seed")
    one = dict(kinds.values)
    one["oracle"] = {**one["oracle"], "H4": (0.0, 0.7, 0.0)}
    other = F.HeldOutKinds(kinds.tasks, kinds.seeds, one)
    assert F.zero_kinds(other) == ["H2"]
    assert F.heldout_kinds_title(other) == "On H2 every arm scored 0 on every seed"


def test_heldout_kinds_alt_carries_every_mean(kinds):
    alt = F.heldout_kinds_alt(kinds)
    for k in F.HELD_OUT:
        assert F.HELD_OUT_ASKS[k] in alt
    assert "RL 42.6" in alt and "SFT on scripted demonstrations 72.0" in alt
    # the post's names, as main-result's (review round 8, f4efce532)
    for name in ("the start 10.0", "SFT then RL 7.3", "SFT on unfiltered tries 8.7"):
        assert name in alt
    assert "oracle" not in alt and "SFT->RL" not in alt and "SFT-unfiltered" not in alt
    drawn = dict(F.heldout_kinds_drawn(kinds))
    assert "H1, SFT on scripted demonstrations" in drawn
    assert "SFT-success" not in alt and "filter-and-imitate 2.2" in alt


def test_heldout_kinds_refuse_a_cell_off_primary_1(settings, prim):
    bad = REPORT.replace("  RL          1  23.3%  0.0%  28.0%  0.0%",
                         "  RL          1  43.3%  0.0%  28.0%  0.0%")
    assert bad != REPORT
    with pytest.raises(CaptureError, match="primary 1"):
        F.parse_heldout_kinds(bad, settings, prim)


def test_heldout_kinds_refuse_a_cell_off_the_pooled_table(settings, prim):
    # 24.0 is still a count of 150 and keeps the seed's mean at 13, but H1+H3 says 25.7
    bad = REPORT.replace("  RL          1  23.3%  0.0%  28.0%  0.0%",
                         "  RL          1  24.0%  0.0%  28.0%  0.0%")
    with pytest.raises(CaptureError, match="H1\\+H3"):
        F.parse_heldout_kinds(bad, settings, prim)


def test_heldout_kinds_refuse_a_missing_seed(settings, prim):
    bad = REPORT.replace("  RL          2  37.3%  0.0%  28.7%  0.0%\n", "")
    assert bad != REPORT
    with pytest.raises(CaptureError, match="seeds"):
        F.parse_heldout_kinds(bad, settings, prim)


def test_pct_cell():
    assert F.pct_cell("12.3%", "x") == 12.3
    with pytest.raises(CaptureError):
        F.pct_cell("12.3", "x")


# -- review round 3 (post 11) ------------------------------------------------------

RL1 = "  RL          1  23.3%  0.0%  28.0%  0.0%"


@needs_scores
def test_heldout_kinds_catch_h1_h3_swapped_in_a_row(settings, prim):
    # f2bd6fde4: same row mean, same H1+H3 pool, every cell a count of 150; only the
    # scorings' own per-kind counts catch it
    bad = REPORT.replace(RL1, "  RL          1  28.0%  0.0%  23.3%  0.0%")
    assert bad != REPORT
    with pytest.raises(CaptureError, match="scored 35 of 150"):
        F.parse_heldout_kinds(bad, settings, prim)
    F.parse_heldout_kinds(bad, settings, prim, root=None)  # the pool checks alone pass


@needs_scores
def test_heldout_kinds_catch_offsetting_moves_inside_a_pool(settings, prim):
    bad = REPORT.replace(RL1, "  RL          1  25.3%  0.0%  26.0%  0.0%")
    with pytest.raises(CaptureError, match="not the scorings' own counts"):
        F.parse_heldout_kinds(bad, settings, prim)


def test_kind_cell_problems_is_per_cell():
    vals = {"rl": {"H1": (23.3,), "H3": (28.0,)}}
    ok = {"rl": {"H1": ((35, 150),), "H3": ((42, 150),)}}
    assert F.kind_cell_problems(vals, ok) == []
    swapped = {"rl": {"H1": ((42, 150),), "H3": ((35, 150),)}}
    assert len(F.kind_cell_problems(vals, swapped)) == 2


def test_seeds_did_not_separate_only_when_the_seeds_disagree(prim):
    # f13563354: "can't tell" from an interval straddling 0 (every seed agreeing) names
    # the interval, not the seeds
    p = prim["1"]
    d = p.diffs["RL - oracle"]
    assert F.cant_tell_cause(d) == "seeds"
    straddle = dataclasses.replace(d, lo=-20.0, hi=+3.0, pairs=(-20.0, -26.0, -1.0))
    assert F.cant_tell_cause(straddle) == "interval"
    p2 = dataclasses.replace(p, diffs={**p.diffs, "RL - oracle": straddle})
    title = F.main_result_title({**prim, "1": p2})
    assert "seeds didn't separate" not in title, title
    assert title.endswith("though the interval of their difference from RL includes 0")
    assert F.cant_tell_cause(p.diffs["RL - SFT-s"]) is None


def test_main_result_footer_explains_its_cant_tell(prim):
    abbr = F.parse_abbreviations(REPORT)
    got = F.verdict_diffs(prim["1"], abbr)
    assert got[2] == ("RL - oracle-SFT -14.9 [-17.7, -12.1] can't tell (seed pairs -20 -26 +1 "
                      "disagree in sign; 'differs' needs the interval off 0 and every seed "
                      "pair agreeing)")
    assert "seed pairs" not in got[1]


def test_verdict_subtitle_defines_e(prim):
    v = F.parse_verdict(REPORT)
    sub = F.verdict_subtitle(prim, v.line, 50, 8960)
    assert "(E: the full budget, 8,960 tries" in sub
    with pytest.raises(CaptureError, match="uses E"):
        F.verdict_subtitle(prim, "RL still improving at E", 50)
    assert "E:" not in F.verdict_subtitle(prim, "RL ahead", 50)


@needs_scores
def test_main_result_alt_uses_the_posts_names(settings, prim):
    hk = F.parse_heldout_kinds(REPORT, settings, prim)
    alt = F.main_result_alt(prim, hk)
    assert alt.count("SFT on scripted demonstrations 35.9") == 1
    assert "oracle" not in alt and "SFT->RL" not in alt
    assert "+19.9 [+17.5, +22.4], every seed" in alt
    assert F.main_result_note(hk) == "all from H1 and H3; H2 and H4 are 0 for every arm"


def test_heldout_kinds_panels_pair_by_dependency(kinds):
    assert F.PANEL_ORDER == ("H1", "H3", "H2", "H4")
    alt = F.heldout_kinds_alt(kinds)
    assert alt.index("H1 (") < alt.index("H3 (") < alt.index("H2 (") < alt.index("H4 (")
    assert "SFT on scripted demonstrations 71.6" in alt


# -- turn-cap (review round 3, f5910f64b) --------------------------------------------

@pytest.fixture(scope="module")
def turns():
    return F.parse_turn_strings(F.TURNCOST.read_text())


def test_turn_strings_parse(turns):
    t = turns.held[(1, "E")]
    assert (t.succeed, t.episodes) == (77, 300)
    assert t.rows[0] == ("CCQCQC", 0, 132)
    assert turns.train[1].count("CQCF", True) == 480


def test_turncap_bars_from_the_capture(turns):
    bars = F.turncap_bars(turns)
    assert [bars[(1, b)] for b in F.BUDGETS] == [(44, 37), (161, 38), (73, 132)]
    assert [bars[(2, b)] for b in F.BUDGETS] == [(127, 18), (173, 33), (85, 148)]
    assert F.second_note(turns) == ("seed 2 at E: CCQQCQ 39, CCQQCC 37, CCQCQC 37, "
                                    "CCQQQQ 35")
    assert F.held_note(turns) == ("Seed 3 held: 202 of 300 at E; at E/2 its most common "
                                  "string was CCCCF, 189 wins with no question.")
    F.turncap_checks(turns, F.turn_cap())


def test_second_question_rule():
    assert F.second_question("CCQCQC") and F.second_question("CCQQCQ")
    assert not F.second_question("CCQCCQ")  # asked at the last turn instead of finishing
    assert not F.second_question("CQCQCQ") and not F.second_question("CCQCCF")


def test_turncap_hatching_means_failure(turns):
    # review round 8, f0bbb2dc7: a question is a plain box; hatching is a failure only
    sub = F.turncap_subtitle(turns, F.turn_cap(), {"E": (70, 8960)})
    assert "Hatching marks a failure in both panels" in sub and "hatched bars, failed" in sub
    keys = [k for line in F.turncap_key() for k in line]
    assert [k[:2] for k in keys] == [("C", False), ("C", True), ("F", False), ("Q", False)]
    assert "'You have everything you need.'" in keys[3][2]
    src = inspect.getsource(F.figure_turn_cap)
    assert 'hatch="////" if ch == "Q"' not in src
    ws = F.win_slots(F.load_compare()[0], F.turncap_needed(REPORT), F.turn_cap())
    alt = F.turncap_alt(turns, F.turn_cap(), ws)
    assert "Seed 1: winning CCQCCF episodes 44, 161, 73" in alt and "{" not in alt
    assert "a plain box" in alt and "hatched bars, failures" in alt


@needs_scores
def test_no_alt_or_caption_keeps_a_format_field():
    # an f-string that lost its prefix leaves {name} behind; JSON braces hold quotes
    field = re.compile(r"\{[A-Za-z_][\w\[\], ]*\}")
    for f in F.figure_texts(REPORT):
        assert not field.search(f.alt + f.caption), f.name


def test_turncap_checks_refuse_a_winning_second_question(turns):
    held = dict(turns.held)
    t = held[(1, "E")]
    held[(1, "E")] = F.TurnTable(t.succeed, t.episodes, (("CCQCQC", 1, 131),) + t.rows[1:])
    with pytest.raises(CaptureError, match="succeeds"):
        F.turncap_checks(F.TurnStrings(held, turns.train), F.turn_cap())


# -- rollout-loop and grpo-step: one episode's loop, one step's update ---------------

def test_rollout_numbers_come_from_the_code():
    from tinytools import episodes, epgrpo, gates

    n = F.rollout_numbers()
    assert (n.group, n.tasks, n.max_turns) == (epgrpo.MAIN.group, gates.GROUPS_PER_STEP,
                                               episodes.MAX_TURNS)
    assert n.episodes == epgrpo.MAIN.episodes


def test_rollout_numbers_refuse_more_than_one_update_a_step(monkeypatch):
    from tinytools import epgrpo

    monkeypatch.setattr(epgrpo, "MAIN", dataclasses.replace(epgrpo.MAIN, inner_steps=2))
    with pytest.raises(CaptureError, match="inner_steps"):
        F.rollout_numbers()


def _seg(role, text):
    mark = {"prompt": "context", "prefill": "given, not trained", "assistant": "trained"}
    return F.Segment(role, 1, mark.get(role, "not trained"), text)


CALL = ('<tool_call> {"name": "search_documents", "arguments": {"query": "Q2"}} '
        '</tool_call><|im_end|>')
RESULT = ('<|im_start|>user <tool_response> {"documents": [{"id": "doc_1"}]} </tool_response>'
          '<|im_end|> <|im_start|>assistant')
REPLY = "<|im_start|>user You have everything you need.<|im_end|> <|im_start|>assistant"


def test_episode_moves_reads_calls_questions_and_the_final_message():
    segs = (_seg("prompt", "p"), _seg("prefill", CALL), _seg("tool", RESULT),
            _seg("assistant", "Which one?<|im_end|>"), _seg("user", REPLY),
            _seg("assistant", "Done.<|im_end|>"))
    ep = F.Episode("F1 delete", "L", "success", True, segs, 2, 6, 4)
    moves = F.episode_moves(ep)
    assert [(m.given, m.kind) for m in moves] == [(True, "call"), (False, "question"),
                                                  (False, "final")]
    assert moves[0].call == 'search_documents("Q2")' and moves[0].answer == "returns doc_1"
    assert moves[1].answer == "You have everything you need."
    with pytest.raises(CaptureError, match="final message"):
        F.episode_moves(dataclasses.replace(ep, segments=segs[:3]))


def test_tool_result_words():
    assert F.tool_result_words('{"deleted": {"id": "doc_9"}}', "t") == ("removes doc_9",
                                                                          "doc_9")
    assert F.tool_result_words('{"documents": []}', "t") == ("returns nothing", "")
    with pytest.raises(CaptureError):
        F.tool_result_words('{"error": "no"}', "t")


def _rows(rewards, *, task="t0", adv=None):
    import json

    import torch

    from tinytools.grpo import group_advantages

    out = []
    for slot, group in enumerate(rewards):
        a = adv or group_advantages(torch.tensor([group], dtype=torch.float64))[0].tolist()
        for k, r in enumerate(group):
            out.append(json.dumps({"id": task if slot == 0 else f"t{slot}", "step": 1,
                                   "slot": slot, "sample": k, "reward": r,
                                   "advantage": a[k], "rule": ["call", "final"]}))
    return out


def test_load_group_checks_the_step_and_the_advantages():
    n = F.RolloutNumbers(group=2, tasks=2, max_turns=6)
    g = F.load_group(_rows([[1.0, 0.0], [0.0, 0.0]]), "t0", n)
    assert (g.step, g.slot, g.rewards, g.mean) == (1, 0, (1.0, 0.0), 0.5)
    assert g.step_rewards == ((1.0, 0.0), (0.0, 0.0))
    with pytest.raises(CaptureError, match="advantages"):
        F.load_group(_rows([[1.0, 0.0], [0.0, 0.0]], adv=[0.5, -0.5]), "t0", n)
    with pytest.raises(CaptureError, match="groups"):
        F.load_group(_rows([[1.0, 0.0]]), "t0", n)


@pytest.fixture(scope="module")
def rollout():
    return F.read_rollout()


def test_rollout_chips_are_section_1s_episode(rollout):
    chips = F.episode_chips(rollout)
    assert [(c.side, c.tag) for c in chips] == [
        ("given", "given by the script"), ("env", "tool result"), ("model", "the model"),
        ("env", "user reply"), ("model", "the model"), ("env", "tool result"),
        ("model", "the model")]
    gone = [m.removed for m in rollout.moves if m.removed]
    assert chips[0].text.startswith("search_documents(")
    assert chips[1].text == '{"documents": [{"id": "%s", …}]}' % gone[0]
    assert chips[2].text == "asks a question"
    assert chips[3].text == "“You have everything you need.”"
    assert chips[4].text == f'delete_document("{gone[0]}")'
    assert chips[5].text == '{"deleted": {"id": "%s", …}}' % gone[0]
    assert chips[6].text == "final message"
    # every quoted chip is in the capture's own segments
    raw = " ".join(s.text for s in rollout.fe.ep.segments)
    assert "You have everything you need." in raw and gone[0] in raw
    assert rollout.group.rewards[rollout.mine] == 1.0


def test_rollout_task_words(rollout):
    gone = [m.removed for m in rollout.moves if m.removed]
    assert F.goal_words(rollout) == f"the workspace with {gone[0]} gone"
    assert F.workspace_words() == "contacts, calendar and documents"
    assert F.outcome_words(rollout).endswith("so its reward is 1")
    with pytest.raises(CaptureError, match="successful"):
        F.goal_words(dataclasses.replace(rollout, moves=rollout.moves[:1]))


def test_compact_result_cuts_but_adds_nothing():
    assert F.compact_result('{"documents": [{"id": "d1", "title": "x"}, {"id": "d2"}]}'
                            ) == '{"documents": [{"id": "d1", …}, …]}'
    assert F.compact_result('{"documents": []}') == '{"documents": []}'
    assert F.compact_result('{"deleted": {"id": "d9"}}') == '{"deleted": {"id": "d9"}}'
    for bad in ('{"a": 1}', '{"a": {"title": "x"}}', '{"a": [], "b": []}', "nope"):
        with pytest.raises(CaptureError):
            F.compact_result(bad)


def test_chip_rows_wrap_greedily():
    assert F.chip_rows([3, 3, 3], 10, 0.5) == [[0, 1, 2]]
    assert F.chip_rows([3, 3, 3, 3], 10, 0.5) == [[0, 1, 2], [3]]
    assert F.chip_rows([11, 2], 10, 0.5) == [[0], [1]]


def test_grpo_strip_follows_the_capture(rollout):
    roles = [s.role for s in rollout.fe.ep.segments]
    assert roles == ["prompt", "prefill", "tool", "assistant", "user", "assistant", "tool",
                     "assistant"]
    assert [s.mark == "trained" for s in rollout.fe.ep.segments] == [
        r == "assistant" for r in roles]
    assert F.context_words(rollout) == ("the prompt, the script's call, the tool results "
                                        "and the user's reply")


def test_check_rollout_refuses_another_episodes_turns(rollout):
    moves = rollout.moves[:1] + rollout.moves[2:]  # drop the question
    with pytest.raises(CaptureError, match="turns"):
        F.check_rollout(dataclasses.replace(rollout, moves=moves))


def test_rollout_alt_keeps_straight_quotes_for_the_model(rollout):
    # review round 8, f02d5ae46: the alt's own quotes are curly, so the post can paste it
    # as captured; the straight double quotes left are the calls' own
    alt = F.loop_alt(rollout)
    assert "(here “Remove the Q2 security file from the shared docs.”)" in alt
    assert "replied “You have everything you need.”" in alt
    assert 'search_documents("Q2 security")' in alt
    assert re.sub(r'\w+\("[^"]*"\)', "", alt).count('"') == 0


def test_rollout_texts_carry_the_numbers(rollout):
    n, g = rollout.n, rollout.group
    alt = F.loop_alt(rollout)
    assert f"up to {n.max_turns} turns" in alt and "given by the script" in alt
    assert str(n.episodes) in F.loop_next(rollout) and str(n.episodes) in alt
    tag = F.LOOP_TAG.format(turns=n.max_turns)
    assert tag == f"Multi-turn interaction (≤ {n.max_turns} turns)"
    step = F.step_alt(rollout)
    assert f"{n.tasks} tasks times {n.group} episodes equals {n.episodes}" in step
    assert F.STEP_LINE in step and "Updated LoRA adapter" in step
    for a in g.advantages:
        assert F.signed(a) in step
    assert F.step_title(rollout) == f"How {n.episodes} finished episodes become one GRPO update"


def test_signed_and_strip_widths():
    assert F.signed(2.474) == "+2.47" and F.signed(-0.3535) == "\u22120.35"
    w = F.strip_widths([400, 25, 100], 9.0)
    assert abs(sum(w) - 9.0) < 1e-9 and w[0] > w[2] > w[1]


@pytest.mark.parametrize("fn,name", [("figure_rollout_loop", "rollout-loop"),
                                     ("figure_grpo_step", "grpo-step")])
def test_rollout_figures_render_both_themes(tmp_path: Path, rollout, fn, name):
    from PIL import Image

    from tinytools.plotting import styled

    paths = []
    for t in (LIGHT, DARK):
        with styled(t):
            paths.append(getattr(F, fn)(t, rollout, out=tmp_path))
    assert [p.name for p in paths] == [f"{name}-light.png", f"{name}-dark.png"]
    sizes = {Image.open(p).size for p in paths}
    assert len(sizes) == 1
    w, h = sizes.pop()
    assert w == 2064 and 1000 * h / w <= 800


# -- verdict-path: the main text's short version of verdict-flow ---------------------

def test_verdict_path_reads_the_report(prim):
    vp = F.verdict_path(F.parse_verdict(REPORT), prim)
    assert vp.verdict == ES.AHEAD_FREE == ES.VERDICT_RULES[0][0]
    assert [s.answer for s in (vp.pre, *vp.test1)] == [True, True, False]
    assert [s.diff.name for s in (vp.pre, *vp.test1)] == ["RL - ctrl", "RL - SFT-s",
                                                          "RL - oracle"]
    # the card lines are the printed differences and pairs, as ep-report prints them
    one = prim["1"].diffs
    for s in (vp.pre, *vp.test1):
        assert s.diff is one[s.diff.name]
    assert F.step_numbers(vp.pre) == ("RL - control: +19.6 points, 95% interval "
                                      "[+17.2, +22.1]")
    assert F._pairs(vp.pre.diff) == "+13, +12, +34"
    assert F._pairs(vp.test1[1].diff) == "-20, -26, +1"
    for name, printed in (("RL - ctrl", "+13 +12 +34"), ("RL - SFT-s", "+12 +15 +32"),
                          ("RL - oracle", "-20 -26 +1")):
        assert name in REPORT and printed in REPORT
        assert F._pairs(one[name]).replace(",", "") == printed
    assert vp.test1[1].note.startswith("below on average, but one seed of three had RL "
                                       "ahead, so the rules read 'can't tell', not "
                                       "'differs below'")
    assert F.test1_label(vp) == "Test 1 (the first of five, in order)"


def test_verdict_path_text(prim):
    vp = F.verdict_path(F.parse_verdict(REPORT), prim)
    cap = F.verdict_path_caption(vp)
    # the post's caption (review round 8, fdd22dd45)
    assert cap == ("The path this experiment took through the pre-registered rules: RL beat "
                   "the shuffled-reward control and filter-and-imitate, but not SFT on "
                   "scripted demonstrations, so the first test held.")
    alt = F.verdict_path_alt(vp)
    for x in ("+19.6", "[+17.2, +22.1]", "+19.9", "[+17.5, +22.4]", "-14.9",
              "[-17.7, -12.1]", "-20, -26, +1", ES.AHEAD_FREE, "Test 1 (the first of five"):
        assert x in alt
    assert "scripted SFT" not in alt + cap
    assert "scripted ahead" not in alt
    assert "tests run" not in alt  # the precondition does not gate the tests


def _swap_reading(prim, name, reading=None, pairs=None):
    one = prim["1"]
    d = one.diffs[name]
    d2 = dataclasses.replace(d, reading=reading or d.reading, pairs=pairs or d.pairs)
    return {**prim, "1": dataclasses.replace(one, diffs={**one.diffs, name: d2})}


def test_verdict_path_refuses_any_other_path(prim):
    v = F.parse_verdict(REPORT)
    other = dataclasses.replace(v, outcome=ES.AHEAD_ALWAYS)
    with pytest.raises(CaptureError, match="not the first"):
        F.verdict_path(other, prim)
    with pytest.raises(CaptureError, match="precondition"):
        F.verdict_path(dataclasses.replace(v, held=dict(v.held, pre=False)), prim)
    with pytest.raises(CaptureError, match="Test 1"):
        F.verdict_path(dataclasses.replace(v, held=dict(v.held, oracle_above=True)), prim)
    # the differences must say what the cards say
    with pytest.raises(CaptureError, match="precondition"):
        F.verdict_path(v, _swap_reading(prim, "RL - ctrl", pairs=(13.0, -2.0, 34.0)))
    with pytest.raises(CaptureError, match="differ above"):
        F.verdict_path(v, _swap_reading(prim, "RL - SFT-s", reading="matches"))
    with pytest.raises(CaptureError, match="can't tell"):
        F.verdict_path(v, _swap_reading(prim, "RL - oracle", reading="differs below",
                                        pairs=(-20.0, -26.0, -1.0)))


def test_verdict_path_note_counts_the_seeds(prim):
    v = F.parse_verdict(REPORT)
    two = _swap_reading(prim, "RL - oracle", pairs=(-20.0, 2.0, 1.0))
    assert "two seeds of three had RL ahead" in F.verdict_path(v, two).test1[1].note


@needs_scores
def test_alt_capture_carries_the_verdict_path_caption():
    body = "\n".join(F.alt_capture_lines(F.figure_texts(REPORT)))
    block = body.split("Figure verdict-path")[1].split("Figure budget-curve")[0]
    assert "  caption" in block and "Validation and reproducibility" in block
