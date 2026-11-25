"""The example records `tinytools tasks` prints: the selection rule and the table."""

from tinytools import tools
from tinytools.data_examples import (CONTACT_COLUMNS, EVENT_COLUMNS, cell, example_lines,
                                     extra_fields, pick_contacts, table_lines)


def _c(i, tricky):
    return {"id": f"c-{i}", "name": f"N{i}", "team": "T", "email": "e", "phone": "p",
            "tricky_spelling": tricky}


def test_pick_first_two_plus_first_tricky():
    cs = [_c(1, False), _c(2, False), _c(3, False), _c(4, True), _c(5, True)]
    assert [c["id"] for c in pick_contacts(cs)] == ["c-1", "c-2", "c-4"]


def test_pick_tricky_already_among_first_two_not_repeated():
    cs = [_c(1, True), _c(2, False), _c(3, True)]
    assert [c["id"] for c in pick_contacts(cs)] == ["c-1", "c-2"]


def test_pick_no_tricky():
    assert len(pick_contacts([_c(1, False), _c(2, False), _c(3, False)])) == 2


def test_cell_lists():
    assert cell([]) == "(none)"
    assert cell(["A", "B"]) == "A, B"
    assert cell(60) == "60"
    assert cell(True) == "yes" and cell(False) == "no"


def test_table_columns_sized_to_content():
    lines = table_lines([("a", "a"), ("b", "bee")], [{"a": "xyz", "b": "1"}], indent=4)
    assert lines == ["    a    bee", "    xyz  1"]


def test_extra_fields_reported():
    recs = [dict(_c(1, False), birthday="x")]
    assert extra_fields(recs, CONTACT_COLUMNS) == ["birthday"]
    lines = example_lines(recs, [], [])
    assert lines[-1] == "  Contacts also have: birthday (not shown)."


def test_real_data_block():
    people, cal, docs = tools.contacts(), tools.calendar(), tools.documents()
    lines = example_lines(people, cal, docs)
    first_tricky = next(c for c in people if c["tricky_spelling"])
    assert lines[0] == (f"  contacts (3 of {len(people)}: the first two, and the first "
                        "with a tricky spelling)")
    assert first_tricky["email"] in lines[4]
    assert f"  calendar events (2 of {len(cal)})" in lines
    assert f"  documents (3 of {len(docs)})" in lines
    assert "phone" in lines[1] and "tricky spelling" in lines[1]
    assert lines[4].rstrip().endswith("yes") and lines[2].rstrip().endswith("no")
    for line in lines:
        assert line == line.rstrip()
    # every field of the real records is either shown or accounted for
    assert extra_fields(cal, EVENT_COLUMNS) == []
    assert not any("also have:" in x for x in lines)
