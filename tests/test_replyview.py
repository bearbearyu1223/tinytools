"""The readable view of r1b: breaks only after commas already there; the call-vs-reference table."""

import json
from pathlib import Path

import pytest

from tinytools import ours
from tinytools import replyview as rv

CAPTURE = (Path(__file__).resolve().parents[1] / "outputs"
           / "score-Qwen2.5-1.5B-Instruct-test-greedy-limitall.txt")

CALL = ('{"name": "create_calendar_event", "arguments": {"title": "Coffee chat", '
        '"date": "2026-04-04", "start_time": "14:30", "duration_minutes": 180, '
        '"attendees": []}}')
RESULT = ('{"created": {"id": "evt-079", "date": "2026-04-04", "start_time": "14:30", '
          '"duration_minutes": 180, "title": "Coffee chat", "attendees": []}}')


def test_r1s_call_breaks_as_the_accepted_layout():
    assert rv.break_after_commas(CALL, 70) == [
        '{"name": "create_calendar_event",',
        ' "arguments": {"title": "Coffee chat", "date": "2026-04-04",',
        '               "start_time": "14:30", "duration_minutes": 180,',
        '               "attendees": []}}',
    ]


def test_r1s_tool_result_breaks_as_the_accepted_layout():
    assert rv.break_after_commas(RESULT, 70) == [
        '{"created": {"id": "evt-079", "date": "2026-04-04",',
        '             "start_time": "14:30", "duration_minutes": 180,',
        '             "title": "Coffee chat", "attendees": []}}',
    ]


@pytest.mark.parametrize("width", [40, 50, 60, 70, 100])
def test_breaks_join_back_and_fit(width):
    for line in (CALL, RESULT):
        out = rv.break_after_commas(line, width)
        assert rv.unbreak(out) == line
        assert all(len(x) <= width for x in out)
        # every break is right after a comma, and the next line is only indented
        assert all(x.endswith(",") for x in out[:-1])


def test_a_line_that_fits_is_not_broken():
    assert rv.break_after_commas(CALL, len(CALL)) == [CALL]
    r = rv.readable("<tool_call>\n" + CALL + "\n</tool_call>", len(CALL))
    assert r.broken == 0 and rv.broken_note(r.broken, "the reply") is None


def test_the_note_counts_only_lines_actually_broken():
    r = rv.readable("<tool_call>\n" + CALL + "\n</tool_call>", 70)
    assert r.broken == 1 and r.lines[0] == "<tool_call>" and r.lines[-1] == "</tool_call>"
    assert rv.broken_note(1, "the reply") == "(one line in the reply; broken here after commas)"
    assert rv.readable(CALL + "\n" + RESULT, 70).broken == 2
    assert rv.broken_note(2, "x").startswith("(2 lines in x")


def test_commas_inside_strings_or_without_a_space_are_never_break_points():
    line = json.dumps({"a": "x, y, z, w, v, u, t, s", "b": 1})
    out = rv.break_after_commas(line, 32)
    assert out == ['{"a": "x, y, z, w, v, u, t, s",', ' "b": 1}']
    tight = json.dumps({"a": "x" * 20, "b": "y" * 20}, separators=(",", ": "))
    with pytest.raises(ValueError):
        rv.break_after_commas(tight, 30)


def test_an_unbreakable_or_non_json_line_raises():
    with pytest.raises(ValueError):
        rv.break_after_commas(json.dumps({"a": "x" * 80}), 40)
    with pytest.raises(ValueError):
        rv.break_after_commas("not json, at all, " * 5, 20)


REF = {"name": "create_calendar_event",
       "arguments": {"title": "Coffee chat", "date": "2026-04-04", "start_time": "14:30",
                     "duration_minutes": 180}}


def test_table_the_model_gives_an_argument_the_reference_leaves_out():
    call = ("create_calendar_event", json.loads(CALL)["arguments"])
    assert rv.call_table(call, REF, 70) == [
        "tool              create_calendar_event  create_calendar_event",
        "argument          model                  reference",
        'title             "Coffee chat"          "Coffee chat"',
        'date              "2026-04-04"           "2026-04-04"',
        'start_time        "14:30"                "14:30"',
        "duration_minutes  180                    180",
        "attendees         []                     (left out)",
    ]


def test_table_the_model_leaves_out_an_argument_the_reference_gives():
    call = ("create_calendar_event", {"date": "2026-04-04", "title": "Coffee chat",
                                      "start_time": "2:30 pm"})
    rows = rv.call_table(call, REF, 70)
    # the model's order first, then what it left out in the reference's order
    assert [r.split()[0] for r in rows[2:]] == ["date", "title", "start_time",
                                               "duration_minutes"]
    assert rows[-1].split() == ["duration_minutes", "(left", "out)", "180"]
    assert '"2:30 pm"' in rows[4] and '"14:30"' in rows[4]


def test_table_with_no_call():
    rows = rv.call_table(None, REF, 70)
    assert rows[0].split()[1:3] == ["(no", "single"]
    assert all("(left out)" in r for r in rows[2:])


def test_unwrap_backslashes_inverts_wrap_lines():
    for text in (CALL, "<tool_call>\n" + CALL + "\n</tool_call>", RESULT, "short"):
        assert rv.unwrap_backslashes(ours.wrap_lines(text, 70)) == text


def test_capture_blocks_reads_r1b():
    if not CAPTURE.exists():
        pytest.skip("the score capture is not present")
    from tinytools.cli import R1B_TITLE, section_lines

    blocks = rv.capture_blocks(section_lines(CAPTURE.read_text(), R1B_TITLE))
    assert blocks["raw reply (up to the end-of-turn token)"] == (
        "<tool_call>\n" + CALL + "\n</tool_call>")
    assert blocks["parsed call:"[:-1]] == CALL
    assert blocks["the tool's result, fed back as the next turn"].split("\n")[2] == RESULT
