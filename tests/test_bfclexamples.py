"""bfcl-examples: the choosing rule, the value writing, BFCL's named argument (bfclexamples.py)."""

import pytest

from tinytools import bfclexamples as bx
from tinytools.classify import (NO_CALL, RIGHT, UNPARSEABLE, WRONG_ARGUMENTS, WRONG_COUNT,
                                WRONG_FUNCTION)


def test_most_common_wrong():
    counts = {RIGHT: 300, WRONG_ARGUMENTS: 32, UNPARSEABLE: 1, NO_CALL: 1}
    assert bx.most_common_wrong(counts) == (WRONG_ARGUMENTS, 32)


def test_tie_goes_to_table_order():
    counts = {RIGHT: 146, WRONG_COUNT: 15, WRONG_ARGUMENTS: 15, UNPARSEABLE: 4}
    assert bx.most_common_wrong(counts) == (WRONG_COUNT, 15)
    assert bx.tied_with(counts, WRONG_COUNT) == [WRONG_ARGUMENTS]
    assert bx.tied_with({WRONG_FUNCTION: 2, WRONG_ARGUMENTS: 5}, WRONG_ARGUMENTS) == []


def test_most_common_wrong_needs_a_wrong_reply():
    with pytest.raises(ValueError):
        bx.most_common_wrong({RIGHT: 10})


def test_first_with():
    rows = [{"id": "a", "outcome": RIGHT}, {"id": "b", "outcome": WRONG_ARGUMENTS},
            {"id": "c", "outcome": WRONG_ARGUMENTS}]
    assert bx.first_with(rows, WRONG_ARGUMENTS)["id"] == "b"
    with pytest.raises(ValueError):
        bx.first_with(rows, NO_CALL)


def test_call_line_python_style():
    assert (bx.call_line("f", {"a": "x", "b": [1, 2.5], "c": True, "d": None, "e": {"k": 1}})
            == 'f(a="x", b=[1, 2.5], c=True, d=None, e={"k": 1})')


def test_accepted_and_left_out():
    assert bx.accepted(["", True]) == "(may be left out) or True"
    assert bx.accepted([[1.0, 3.0]]) == "[1.0, 3.0]"
    assert bx.accepted(["x**2", "y=x**2"]) == '"x**2" or "y=x**2"'


def test_accepted_lines_split_only_when_too_wide():
    assert bx.accepted_lines("  a  ", ["x", "y"], 74) == ['  a  "x" or "y"']
    lines = bx.accepted_lines("  a  ", ["x" * 40, "y" * 40, ""], 74)
    assert lines == ['  a  "' + "x" * 40 + '"', '     or "' + "y" * 40 + '"',
                     "     or (may be left out)"]
    assert bx.accepted_lines("  a  ", ["z" * 80], 74) == ['  a  "' + "z" * 80 + '"']


def test_cut_request():
    assert bx.cut_request("short") == "short"
    cut = bx.cut_request("a" * 610, limit=600)
    assert cut == "a" * 600 + " [... 10 more characters]"


def test_failing_arguments_single_call():
    res = {"error": ["Invalid value for parameter 'db_name': 'x'. Expected one of ['y']."]}
    assert bx.failing_arguments(res) == [(None, "db_name", res["error"][0])]
    assert bx.failing_arguments({"error": ["Missing required parameter: 'n'."]})[0][1] == "n"
    assert bx.failing_arguments({"error": ["Wrong number of functions."]}) == []


def test_failing_arguments_parallel_skips_name_mismatches():
    msg = "Invalid value for parameter 'function': 'a'. Expected one of ['b']."
    res = {"error": [
        "Could not find a matching function among index [0, 1] of model output for index 0.",
        {"Model Result Index 0": {"sub_error": [msg],
                                  "model_output_item": {"f": {}},
                                  "possible_answer_item": {"f": {}}}},
        {"Model Result Index 1": {"sub_error": ["Function name 'f' not found in model output."],
                                  "model_output_item": {"g": {}},
                                  "possible_answer_item": {"f": {}}}},
    ]}
    assert bx.failing_arguments(res) == [(1, "function", msg)]
    assert bx.bfcl_messages(res) == [res["error"][0]]


def test_parse_need_call_table():
    body = ["  category     n  no call  unparse  wrong fn  wrong n  bad args  right",
            "  " + "-" * 70,
            "  simple     360        1        1         0        0        32    326",
            "  par_multi  180        0        1         4        7        29    139",
            "  total      900        1        6         6       22        99    766",
            "  wrong fn: names differ as a set; wrong n: the right names, too"]
    t = bx.parse_need_call_table(body)
    assert t["simple"] == {NO_CALL: 1, UNPARSEABLE: 1, WRONG_FUNCTION: 0, WRONG_COUNT: 0,
                           WRONG_ARGUMENTS: 32, RIGHT: 326}
    assert t["par_multi"][WRONG_COUNT] == 7
    assert bx.outcome_counts([{"outcome": RIGHT}, {"outcome": NO_CALL}]) == {
        NO_CALL: 1, UNPARSEABLE: 0, WRONG_FUNCTION: 0, WRONG_COUNT: 0, WRONG_ARGUMENTS: 0,
        RIGHT: 1}


def test_judge_detail_is_judge():
    from tinytools import bfcl

    h = bfcl.handler()
    item = bfcl.load_items("simple", 1, split="eval")[0]
    for raw in (bfcl.oracle_reply(item), "no call here"):
        v, res, decoded = bfcl.judge_detail(h, item, raw)
        assert v == bfcl.judge(h, item, raw)
        assert res["valid"] == v.bfcl_valid
    assert bfcl.judge_detail(h, item, bfcl.oracle_reply(item))[2][0].keys() == {
        item.expected_names()[0]}


def test_failing_arguments_swapped_parallel_reply_names_one_argument_in_bfcls_numbering():
    """A parallel reply with its calls in the other order and one wrong value: BFCL tries
    both model calls against its call 1 (index 0) and each fails on a different argument.
    The line names one, numbered by BFCL's expected call; every message is still kept."""
    a = "Invalid value for parameter 'artist': 'Maroon 5'. Expected one of ['Taylor Swift']."
    d = "Invalid value for parameter 'duration': 15. Expected one of [20]."
    want = {"spotify.play": {"artist": ["Taylor Swift"], "duration": [20]}}
    res = {"error": [
        "Could not find a matching function among index [0, 1] of model output for index 0 "
        "of possible answers.",
        {"Model Result Index 0": {"sub_error": [a], "possible_answer_item": want,
                                  "model_output_item": {"spotify.play": {}}}},
        {"Model Result Index 1": {"sub_error": [d], "possible_answer_item": want,
                                  "model_output_item": {"spotify.play": {}}}},
    ]}
    assert bx.failing_arguments(res) == [(1, "artist", a)]
    assert bx.argument_messages(res) == [a, d]


def test_failing_arguments_numbers_by_bfcls_expected_call():
    """The unmatched expected call is BFCL's index 1 (its call 2); the model's call tried
    first is its index 0. The number printed is BFCL's: 2."""
    msg = "Invalid value for parameter 'x': 1. Expected one of [2]."
    res = {"error": [
        "Could not find a matching function among index [0] of model output for index 1 "
        "of possible answers.",
        {"Model Result Index 0": {"sub_error": [msg], "model_output_item": {"f": {}},
                                  "possible_answer_item": {"f": {}}}},
    ]}
    assert bx.failing_arguments(res) == [(2, "x", msg)]


def test_failing_arguments_parallel_try_without_summary_raises():
    res = {"error": [{"Model Result Index 0": {
        "sub_error": ["Invalid value for parameter 'x': 1."],
        "model_output_item": {"f": {}}, "possible_answer_item": {"f": {}}}}]}
    import pytest

    with pytest.raises(ValueError):
        bx.failing_arguments(res)
