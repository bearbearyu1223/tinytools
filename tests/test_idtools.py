"""Post 11's ID-keyed tool set (T2b): post 9/10's tools stay byte-identical; the action
tools find a record by id (right id, unknown id, another record's id); ids are random per
world, distinct, and never a number the request writes."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from tinytools import checkers, episodes, idtools, tools

ROOT = Path(__file__).resolve().parents[1]

# post 9/10's tool module and registries, as committed before T2b (the ID-keyed set is a
# separate module: nothing here may move them)
TOOLS_FILE_SHA = "ffd6a19d0c4d68f85accbfc64a0af220ecd9293a69d2cda76fb26b8cfd27ff7d"
PINS = {"SCHEMAS": "95d3ccde11cdf3bb21b0602bef8d1ba481543930b30e28538979e82f4683962d",
        "OPERATIONS": "6a263a20a355a14f12a2ab1658b4bd14aadd56af25ea1270cc0c67793240a52c",
        "DISTRACTORS": "c96bcb92e07b9f432197f5fdf85764f200a84925ce949c058d1d68f90168a87a"}


def test_post9_and_post10_tools_are_byte_identical():
    path = ROOT / "src" / "tinytools" / "tools" / "__init__.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TOOLS_FILE_SHA
    for name, pin in PINS.items():
        got = json.dumps(getattr(tools, name), sort_keys=True).encode()
        assert hashlib.sha256(got).hexdigest() == pin, name


def test_old_tasks_still_run_post9_and_10s_tools():
    assert episodes.executor({"tool_set": None}) is tools.execute
    assert episodes.executor({}) is tools.execute
    assert episodes.executor({"tool_set": idtools.IDKEYED}) is idtools.execute


def test_id_schemas_take_an_id_and_no_name():
    for name, s in idtools.ID_SCHEMAS.items():
        props, req = s["parameters"]["properties"], s["parameters"]["required"]
        key = idtools.ID_ARGS[name]
        assert key in props, name
        assert "name" not in props and "contact" not in props, name
        if name == "share_document":  # the document by title on purpose
            assert req == ["title", "contact_id"]
        elif name == "create_calendar_event":
            assert "attendees" not in props and key not in req
        else:
            assert "title" not in props and key in req, name
    desc = idtools.ID_SCHEMAS["update_contact"]["parameters"]["properties"]["id"]["description"]
    assert desc == "The contact's id, as search_contacts returns it."
    # same names the model knows; the searches are post 9's
    assert set(idtools.ID_NAMES) <= set(tools.OPERATION_NAMES) | {"create_calendar_event"}
    assert idtools.schema("search_contacts") == tools.schema("search_contacts")


def world(seed="s"):
    st = tools.fresh_state()
    idtools.assign_ids(st, seed)
    return st


def contact(st, name):
    return next(c for c in st.contacts if c["name"] == name)


def test_assign_ids_is_random_distinct_and_seeded():
    a, b, a2 = world("a"), world("b"), world("a")
    ids = [r["id"] for rs in (a.contacts, a.calendar, a.documents) for r in rs]
    assert len(set(ids)) == len(ids) == 248
    assert len({i.split("_")[1] for i in ids}) == 248  # numbers distinct across tables
    assert all(c["id"].startswith("c_") and len(c["id"]) == 6 for c in a.contacts)
    assert all(e["id"].startswith("evt_") for e in a.calendar)
    assert all(d["id"].startswith("doc_") for d in a.documents)
    assert ids == [r["id"] for rs in (a2.contacts, a2.calendar, a2.documents) for r in rs]
    same = sum(x["id"] == y["id"] for x, y in zip(a.contacts, b.contacts, strict=True))
    assert same <= 1
    # not ordered by position
    nums = [int(c["id"][2:]) for c in a.contacts]
    assert nums != sorted(nums)


def test_assign_ids_avoids_numbers_in_the_request():
    text = "Update Ana's phone to +1-555-123-4821 by 2026."
    forbid = idtools.forbidden_numbers(text)
    assert forbid == {"4821", "2026"}
    for s in range(30):
        st = tools.fresh_state()
        idtools.assign_ids(st, f"x{s}", forbid)
        assert not {r["id"].split("_")[1] for r in st.contacts} & forbid


def test_right_id_changes_that_record():
    st = world()
    c = st.contacts[5]
    out = idtools.execute("update_contact", {"id": c["id"], "team": "Legal"}, st)
    assert out["updated"]["team"] == "Legal" and c["team"] == "Legal"


def test_unknown_id_is_a_neutral_error_and_changes_nothing():
    st = world()
    before = checkers.whole_state_key(st)
    for name, args, what in (("update_contact", {"id": "c_99999", "team": "Legal"}, "contact"),
                             ("delete_document", {"id": "doc-101"}, "document"),
                             ("update_calendar_event", {"id": "evt_x", "start_time": "10:00"},
                              "event")):
        out = idtools.execute(name, args, st)
        assert out == {"error": f"no {what} has id {args['id']!r}"}
        assert "search" not in out["error"]
    assert checkers.whole_state_key(st) == before


def test_a_name_where_the_id_goes_is_refused():
    st = world()
    out = idtools.execute("update_contact", {"name": st.contacts[0]["name"], "team": "Legal"}, st)
    assert out == {"error": "unknown argument(s): name"}
    out = idtools.execute("update_contact", {"id": st.contacts[0]["name"], "team": "Legal"}, st)
    assert out["error"].startswith("no contact has id")


def test_wrong_records_id_changes_the_wrong_record():
    st = world()
    a, b = st.documents[0], st.documents[1]
    out = idtools.execute("rename_document", {"id": b["id"], "new_title": "Fresh name"}, st)
    assert out["renamed"]["id"] == b["id"] and b["title"] == "Fresh name"
    assert a["title"] != "Fresh name"


def test_update_calendar_event_checks_before_writing():
    st = world()
    e = st.calendar[0]
    old = dict(e)
    out = idtools.execute("update_calendar_event",
                          {"id": e["id"], "start_time": "10:00", "date": "2026-02-30"}, st)
    assert "error" in out and e == old
    out = idtools.execute("update_calendar_event", {"id": e["id"]}, st)
    assert out == {"error": "give a new start_time, a new date, or both"}


def test_create_calendar_event_resolves_attendee_ids():
    st = world()
    c = st.contacts[3]
    out = idtools.execute("create_calendar_event",
                          {"title": "Sync", "date": "2026-04-01", "start_time": "10:00",
                           "attendee_ids": [c["id"]]}, st)
    ev = out["created"]
    assert ev["attendees"] == [c["name"]] and ev["id"].startswith("evt_")
    assert st.calendar[-1] == ev
    assert len({e["id"] for e in st.calendar}) == len(st.calendar)
    n = len(st.calendar)
    out = idtools.execute("create_calendar_event",
                          {"title": "Sync", "date": "2026-04-01", "start_time": "10:00",
                           "attendee_ids": ["c_00000"]}, st)
    assert out == {"error": "no contact has id 'c_00000'"} and len(st.calendar) == n
    out = idtools.execute("create_calendar_event",
                          {"title": "Sync", "date": "2026-04-01", "start_time": "10:00",
                           "attendees": [c["name"]]}, st)
    assert out == {"error": "unknown argument(s): attendees"}


def test_creators_mint_ids_in_the_worlds_style():
    st = world()
    real = [c["id"] for c in st.contacts]
    out = idtools.execute("add_contact", {"name": "Zed Newperson"}, st)
    assert out["added"]["id"].startswith("c_") and st.contacts[-1]["id"] == out["added"]["id"]
    assert [c["id"] for c in st.contacts[:-1]] == real  # the others keep their ids
    out = idtools.execute("create_document", {"title": "Brand new plan"}, st)
    assert out["created"]["id"].startswith("doc_")
    assert len(idtools.world_ids(st)) == 250


def test_share_document_by_title_and_contact_id():
    st = world()
    d, c = st.documents[0], st.contacts[0]
    out = idtools.execute("share_document", {"title": d["title"], "contact_id": c["id"]}, st)
    assert out["shared"]["shared_with"] == [c["name"]]
    out = idtools.execute("share_document", {"title": d["title"], "contact_id": c["name"]}, st)
    assert out["error"].startswith("no contact has id")


@pytest.mark.parametrize("name", ["search_contacts", "calculator", "send_email"])
def test_other_tools_are_post9s(name):
    args = {"search_contacts": {"query": "Ana"}, "calculator": {"expression": "1+1"},
            "send_email": {"to": "a", "subject": "b", "body": "c"}}[name]
    assert idtools.execute(name, args, tools.fresh_state()) == tools.execute(name, args)


# -- T2br review tests, moved here -------------------------------------------------------------


def test_create_restores_ids_after_an_exception(monkeypatch):
    st = world()
    before = [r["id"] for r in st.calendar]

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(tools, "execute", boom)
    with pytest.raises(RuntimeError):
        idtools._create("create_calendar_event", {"title": "x", "date": "2026-03-12",
                                                  "start_time": "10:00"}, st)
    assert [r["id"] for r in st.calendar] == before


def test_created_record_never_carries_post10_numbering():
    st = world()
    for name, args in (("add_contact", {"name": "Zz Review"}),
                       ("create_document", {"title": "Review probe document"}),
                       ("create_calendar_event", {"title": "probe", "date": "2026-03-12",
                                                  "start_time": "10:00"})):
        res = idtools.execute(name, args, st)
        assert "error" not in res, res
        assert all("-" not in i for i in idtools.world_ids(st)), name
        assert "x-" not in str(res) and "c-" not in str(res) and "evt-" not in str(res)


# -- K0e: unknown-id errors that say where ids come from -------------------------------------

SEARCH_CASES = [
    ("update_contact", {"id": "Yasmin", "team": "Legal"},
     "no contact has id 'Yasmin'; search_contacts returns contact ids"),
    ("delete_contact", {"id": "c_x"}, "no contact has id 'c_x'; search_contacts returns contact ids"),
    ("rename_document", {"id": "x", "new_title": "Fresh name"},
     "no document has id 'x'; search_documents returns document ids"),
    ("delete_document", {"id": "x"}, "no document has id 'x'; search_documents returns document ids"),
    ("update_calendar_event", {"id": "x", "start_time": "10:00"},
     "no event has id 'x'; get_calendar_event returns event ids"),
    ("cancel_calendar_event", {"id": "x"}, "no event has id 'x'; get_calendar_event returns event ids"),
    ("create_calendar_event", {"title": "Sync", "date": "2026-04-01", "start_time": "10:00",
                               "attendee_ids": ["Hedda"]},
     "no contact has id 'Hedda'; search_contacts returns contact ids"),
]


@pytest.mark.parametrize("name,args,want", SEARCH_CASES)
def test_search_mode_error_text_per_tool(name, args, want):
    st = world()
    before = checkers.whole_state_key(st)
    assert idtools.execute(name, args, st, "search") == {"error": want}
    assert idtools.executor("search")(name, args, st) == {"error": want}
    plain = want.split(";")[0]
    assert idtools.execute(name, args, st) == {"error": plain}  # the default: K0d's
    assert idtools.execute(name, args, st, "plain") == {"error": plain}
    assert checkers.whole_state_key(st) == before


def test_share_document_errors_never_point_at_search_documents():
    """F5 finds the document by title: its errors may name search_contacts only, so the
    held-out documents -> share dependency is never hinted (K0e)."""
    st = world()
    c, d = st.contacts[0], st.documents[0]
    seen = []
    for title in (d["title"], "no such document anywhere", ""):
        for cid in (c["id"], "c_0000x", "Yasmin", ""):
            out = idtools.execute("share_document", {"title": title, "contact_id": cid},
                                  copy.deepcopy(st), "search")
            seen.append(out.get("error", ""))
    assert not any("search_documents" in e for e in seen)
    assert "no contact has id 'Yasmin'; search_contacts returns contact ids" in seen
    assert any(e.startswith("no document matches") for e in seen)  # post 10's title error


def test_search_mode_changes_no_other_error():
    st = world()
    e = st.calendar[0]
    for name, args in (("update_contact", {"name": "Ana", "team": "x"}),
                       ("update_contact", {"id": st.contacts[0]["id"]}),
                       ("update_calendar_event", {"id": e["id"], "date": "2026-02-30"}),
                       ("rename_document", {"id": st.documents[0]["id"], "new_title": "the"}),
                       ("create_calendar_event", {"title": "x", "date": "bad",
                                                  "start_time": "10:00"}),
                       ("search_contacts", {"query": ""}),
                       ("send_email", {"to": "a", "subject": "b", "body": "c"})):
        assert idtools.execute(name, args, copy.deepcopy(st), "search") == \
            idtools.execute(name, args, copy.deepcopy(st)), (name, args)


def test_unknown_id_text_and_bad_modes():
    assert idtools.unknown_id_text("event", "e1") == "no event has id 'e1'"
    assert idtools.unknown_id_text("event", "e1", "search") == \
        "no event has id 'e1'; get_calendar_event returns event ids"
    for bad in (lambda: idtools.unknown_id_text("event", "e1", "loud"),
                lambda: idtools.execute("delete_contact", {"id": "x"}, None, "loud"),
                lambda: idtools.executor("loud")):
        with pytest.raises(ValueError):
            bad()
    assert idtools.executor("plain") is idtools.execute
