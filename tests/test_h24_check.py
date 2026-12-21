"""scripts/h24_check.py's pure helpers: every turn is read, a last turn without a tool
result included (its calls still count), and its legends fit the report width."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("h24_check", ROOT / "scripts" / "h24_check.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)


def test_turn_results_keeps_a_last_turn_without_a_result():
    r = {"id": "t", "turns": [{"text": "a"}, {"text": "b"}], "results": [[{"events": [1]}]]}
    assert H.turn_results(r) == [({"text": "a"}, [{"events": [1]}]), ({"text": "b"}, None)]
    with pytest.raises(ValueError):
        H.turn_results({"id": "t", "turns": [], "results": [[]]})


def test_calls_reads_each_tool_call():
    text = ('<tool_call>{"name": "get_calendar_event", "arguments": {"date": "x"}}'
            '</tool_call> and <tool_call>not json</tool_call>')
    assert H.calls(text) == [{"name": "get_calendar_event", "arguments": {"date": "x"}}]


def test_say_wraps_to_the_report_width(capsys):
    H.say("word " * 40)
    assert all(len(x) <= 74 for x in capsys.readouterr().out.splitlines())


def _ep(*texts):
    return {"turns": [{"text": x} for x in texts]}


def test_lookup_flags_reads_whether_and_how_the_event_was_looked_up():
    look = '<tool_call>{"name": "get_calendar_event", "arguments": {"title": "x"}}</tool_call>'
    dated = ('<tool_call>{"name": "get_calendar_event", "arguments": '
             '{"date": "2026-03-11", "title": "x"}}</tool_call>')
    contact = '<tool_call>{"name": "search_contacts", "arguments": {"query": "Hedda"}}</tool_call>'
    book = '<tool_call>{"name": "create_calendar_event", "arguments": {}}</tool_call>'
    assert H.lookup_flags(_ep(contact, book)) == {
        "looked": False, "undated": False, "first": False, "contacts first": True}
    assert H.lookup_flags(_ep(look, "no call", book)) == {
        "looked": True, "undated": True, "first": True, "contacts first": False}
    # one dated look-up is enough to make the episode dated
    assert H.lookup_flags(_ep(contact, look, dated))["undated"] is False
    assert H.lookup_flags(_ep("only text")) == {
        "looked": False, "undated": False, "first": False, "contacts first": False}
