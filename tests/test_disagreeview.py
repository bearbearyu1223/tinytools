"""The readable view of r2c and r2c-exact: argument diffs, grouping, the capture checks."""

from pathlib import Path

import pytest

from tinytools import disagreeview as dv
from tinytools.checkers import check_reply, call_text
from tinytools.cli import section_lines

CAPTURE = (Path(__file__).resolve().parents[1] / "outputs"
           / "score-Qwen2.5-1.5B-Instruct-test-greedy-limitall.txt")


def _reply(name, args):
    return f"<tool_call>\n{call_text(name, args)}\n</tool_call>"


# -- arg_diff ----------------------------------------------------------------------


def test_equal_arguments_are_not_shown():
    assert dv.arg_diff({"a": 1, "b": "x"}, {"b": "x", "a": 1}) == ()


def test_left_out_by_the_reference():
    (d,) = dv.arg_diff({"title": "t"}, {"title": "t", "attendees": []})
    assert (d.name, d.in_reference, d.in_model, d.model) == ("attendees", False, True, [])


def test_left_out_by_the_model():
    (d,) = dv.arg_diff({"title": "t", "attendees": ["Ann"]}, {"title": "t"})
    assert (d.name, d.in_reference, d.in_model, d.reference) == ("attendees", True, False, ["Ann"])


def test_values_differ_as_written():
    # 60 and 60.0 compare equal in Python but are written differently; "60" is a string
    diffs = dv.arg_diff({"a": 60, "b": 60, "c": "x"}, {"a": 60.0, "b": "60", "c": "x"})
    assert [d.name for d in diffs] == ["a", "b"]


def test_order_is_the_reference_then_the_models_extras():
    diffs = dv.arg_diff({"b": 1, "a": 1}, {"z": 2, "a": 2, "b": 2})
    assert [d.name for d in diffs] == ["b", "a", "z"]


# -- from a real check, grouping, the lines ------------------------------------------

CALC_REF = {"name": "calculator", "arguments": {"expression": "3438 * 48 / 100"}}
CAL_REF = {"name": "create_calendar_event",
           "arguments": {"title": "Coffee chat", "date": "2026-04-04", "start_time": "14:30",
                         "duration_minutes": 180}}


def _item(task_id, ref, args):
    c = check_reply(_reply(ref["name"], args), ref)
    assert c.execution and not c.exact
    return dv.from_check({"id": task_id, "reference": ref}, c)


def _items():
    return [_item("t-1", CAL_REF, {**CAL_REF["arguments"], "attendees": []}),
            _item("t-2", CALC_REF, {"expression": "0.48 * 3438"}),
            _item("t-3", CALC_REF, {"expression": "48 * 3438 / 100"})]


def test_groups_largest_first_items_in_order():
    groups = dv.group_by_tool(_items())
    assert [(t, [x.task_id for x in g]) for t, g in groups] == [
        ("calculator", ["t-2", "t-3"]), ("create_calendar_event", ["t-1"])]


def test_ties_keep_first_appearance():
    a, b, c = _items()
    assert [t for t, _ in dv.group_by_tool([a, b])] == ["create_calendar_event", "calculator"]


def test_descriptions_come_from_the_diffs():
    groups = dict(dv.group_by_tool(_items()))
    assert dv.describe(groups["calculator"]) == "the expression differs"
    assert dv.describe(groups["create_calendar_event"]) == "an argument the reference leaves out"
    model_out = _item("t-4", {**CAL_REF, "arguments": {**CAL_REF["arguments"], "attendees": []}},
                      CAL_REF["arguments"])
    assert dv.describe([model_out]) == "an argument the model leaves out"


def test_calculator_lines_show_raw_expressions_and_what_each_gives():
    groups = dict(dv.group_by_tool(_items()))
    lines = dv.group_lines("calculator", groups["calculator"])
    assert lines[0] == "  calculator: the expression differs (2)"
    assert lines[1].split() == ["task", "reference", "model"]
    assert "0.48 * 3438" in lines[2] and '"' not in lines[2]
    assert lines[3].split()[0] == "gives"
    assert all(len(x) <= 74 for x in lines)


def test_calendar_lines_say_left_out_and_the_calendar_comparison():
    groups = dict(dv.group_by_tool(_items()))
    lines = dv.group_lines("create_calendar_event", groups["create_calendar_event"])
    assert lines[2].split() == ["t-1", "attendees", "(left", "out)", "[]"]
    assert lines[-1] == "    both calls leave the same calendar"


def test_a_state_line_is_never_claimed_when_the_compared_values_differ():
    (x,) = [i for i in _items() if i.tool == "create_calendar_event"]
    bad = dv.Disagreement(x.task_id, x.tool, x.diffs, x.reference_result, x.model_result, False)
    with pytest.raises(ValueError):
        dv.group_lines(x.tool, [bad])


def test_tolerance_line_only_when_results_differ():
    same = [i for i in _items() if i.tool == "calculator"]
    assert dv.tolerance_line(same, 1e-6) is None
    x = same[0]
    off = dv.Disagreement(x.task_id, x.tool, x.diffs, {"result": 1.0}, {"result": 1.0000001}, False)
    assert dv.tolerance_line([off], 1e-6).startswith("one pair of results differs;")


def test_summary_labels_both_counts():
    assert dv.summary_lines(9, 0) == ["  execution match yes, exact match no  9 replies (below)",
                                      "  exact match yes, execution match no  0 replies"]


# -- the capture -----------------------------------------------------------------------


def test_parses_r2c_and_r2c_exact_from_the_capture():
    text = CAPTURE.read_text(encoding="utf-8")
    r2c = dv.parse_section(section_lines(text, dv.R2C_TITLE))
    exact = dv.parse_section(section_lines(text, dv.R2C_EXACT_TITLE))
    assert r2c.count == len(r2c.ids) == 9 and r2c.ids[0] == "test-0013"
    assert r2c.calls["test-0321"] == (
        call_text("calculator", {"expression": "2162.09 * 75 / 100"}),
        call_text("calculator", {"expression": "0.75 * 2162.09"}))
    assert exact.count == 0 and exact.ids == ()


def test_the_id_check_fails_on_any_mismatch():
    s = dv.CaptureSection(2, ("a", "b"), {})
    assert dv.same_ids(["b", "a"], s)
    assert not dv.same_ids(["a"], s)  # one missing
    assert not dv.same_ids(["a", "b", "c"], s)  # one extra
    assert not dv.same_ids(["a", "c"], s)  # one swapped
    assert not dv.same_ids(["a", "a"], s)  # one repeated
    assert not dv.same_ids(["a", "b"], dv.CaptureSection(3, ("a", "b"), {}))  # count line off
    assert dv.same_ids([], dv.CaptureSection(0, (), {}))
    assert not dv.same_ids(["a"], dv.CaptureSection(0, (), {}))


def test_the_command_exits_before_writing_on_a_mismatch(tmp_path, monkeypatch):
    """A capture whose r2c lists another task: the command exits non-zero, no file."""
    import argparse

    from tinytools import cli

    text = CAPTURE.read_text(encoding="utf-8").replace("  test-0964  calculator",
                                                       "  test-0965  calculator")
    capture = tmp_path / "capture.txt"
    capture.write_text(text, encoding="utf-8")
    monkeypatch.setattr(cli, "OUTPUTS", tmp_path / "outputs")
    with pytest.raises(SystemExit) as e:
        cli.cmd_disagree_view(argparse.Namespace(capture=capture, replies=cli.R1_REPLIES))
    assert e.value.code not in (0, None)
    assert not (tmp_path / "outputs").exists()
