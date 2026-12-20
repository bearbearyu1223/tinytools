"""Post 11's ID-keyed tool set (T2b): the action tools find a record by an id that only a
search returns.

**Why.** K0, K0b and K0c (post 11's kill tests) read KILL: in about 95% of episodes the
first call was the state-changing tool with a guessed argument. Post 10's operation tools
(:data:`tools.OPERATIONS`) find a record by the name or title the user says
(``update_contact(name=...)``, ``rename_document(title=...)``), so the search is optional
and a guess looks like a valid call. Here the same tools, under the same names, take the
record's ``id`` instead, and every task's world gets ids drawn at random from the task's
seed (:func:`assign_ids`), so the id can't be read off the request, guessed from a
record's position, or carried over from another task.

**The set.** :data:`ID_SCHEMAS` replaces the post 10 operation tools that address an
existing record, and post 9's ``create_calendar_event`` (its attendees are contacts);
everything else is post 9/10's, unchanged:

    update_contact(id, phone?, email?, team?)      delete_contact(id)
    rename_document(id, new_title)                 delete_document(id)
    update_calendar_event(id, start_time?, date?)  cancel_calendar_event(id)
    share_document(title, contact_id)
    create_calendar_event(title, date, start_time, duration_minutes?, attendee_ids?)

**One deliberate exception: ``share_document`` takes the document by its title**, as post
10's does, and only the person by id. A document id would put ``search_documents`` before
every share in F5's training chain, and documents -> share is the dependency post 11
holds out (H1, H3); training must never make it. ``create_calendar_event``'s
``attendee_ids`` are contact ids; the tool resolves each to the contact's full name and
stores the names, so the event (and the checker's comparison of it) is post 9's.

Each id parameter says where the id comes from ("The contact's id, as search_contacts
returns it."), as ordinary API docs do. The searches (``search_contacts``,
``search_documents``, ``get_calendar_event``) are post 9's and already return ids. An
unknown id is refused in post 10's error style, neutrally: ``no contact has id
'c_1234'`` (in the default ``plain`` mode it does not point the model at a search; the
``search`` mode below does). The tools that create a record (``add_contact``,
``create_document``, ``create_calendar_event``) give the new record an id in this world's style
(:func:`mint_id`); the first two keep post 10's schemas. Post 9/10's :data:`tools.SCHEMAS`,
:data:`tools.OPERATIONS` and handlers are imported, never edited (a test pins their
bytes).

**Ids.** ``c_`` + 4 digits for contacts, ``evt_`` + 4 digits for events, ``doc_`` + 4
digits for documents; the 4-digit numbers are distinct across the whole world (the fixed
workspace's 248 records and the task's own), drawn without replacement from
``random.Random(seed)``, never a 4-digit number written in the request (a phone number's
last group, a year).

**Unknown-id errors, two modes** (K0e): ``plain`` (K0d's, the default) says only ``no
contact has id 'x'``; ``search`` (:data:`ID_ERRORS`, a task with ``"id_errors":
"search"``) appends where that kind of id comes from, in the same style: ``no contact has
id 'x'; search_contacts returns contact ids`` (:data:`ID_SOURCES`). Only the unknown-id
error changes; every other error, the injected failure and every schema stay as they are.
``share_document`` finds the document by title, so its errors can only ever point at
``search_contacts`` (documents -> share stays unhinted: post 11's held-out dependency).

A task uses this set when its record has ``"tool_set": "idkeyed"`` (:data:`IDKEYED`);
:mod:`tinytools.episodes` (state and execution) and :mod:`tinytools.eprun` (the prompt's
tool list) dispatch on it. Pure Python; tested in ``tests/test_idtools.py``.
"""

from __future__ import annotations

import copy
import random
import re
from typing import Any

from . import tools
from .tools import State, ToolError

IDKEYED = "idkeyed"
PREFIX = {"contacts": "c_", "calendar": "evt_", "documents": "doc_"}
DIGITS = 4

_CONTACT_ID = {"type": "string",
               "description": "The contact's id, as search_contacts returns it."}
_DOC_ID = {"type": "string",
           "description": "The document's id, as search_documents returns it."}
_EVENT_ID = {"type": "string",
             "description": "The event's id, as get_calendar_event returns it."}

ID_SCHEMAS: dict[str, dict] = {
    "cancel_calendar_event": {
        "name": "cancel_calendar_event",
        "description": "Cancel an event on the user's calendar, found by its id.",
        "parameters": {"type": "object", "properties": {"id": _EVENT_ID},
                       "required": ["id"]},
    },
    "update_calendar_event": {
        "name": "update_calendar_event",
        "description": "Move an event on the user's calendar to a new start time, a new day, "
                       "or both. The event is found by its id; its length stays the same.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": _EVENT_ID,
                "start_time": {"type": "string", "description": "The new start time, 24-hour HH:MM."},
                "date": {"type": "string", "description": "The new day, as YYYY-MM-DD."},
            },
            "required": ["id"],
        },
    },
    "update_contact": {
        "name": "update_contact",
        "description": "Change the phone number, email address or team of one of the user's "
                       "contacts. Give at least one new value.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": _CONTACT_ID,
                "phone": {"type": "string", "description": "The new phone number."},
                "email": {"type": "string", "description": "The new email address."},
                "team": {"type": "string", "description": "The new team."},
            },
            "required": ["id"],
        },
    },
    "delete_contact": {
        "name": "delete_contact",
        "description": "Delete one of the user's contacts.",
        "parameters": {"type": "object", "properties": {"id": _CONTACT_ID},
                       "required": ["id"]},
    },
    "delete_document": {
        "name": "delete_document",
        "description": "Delete a shared document, found by its id.",
        "parameters": {"type": "object", "properties": {"id": _DOC_ID}, "required": ["id"]},
    },
    "rename_document": {
        "name": "rename_document",
        "description": "Rename a shared document.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": _DOC_ID,
                "new_title": {"type": "string", "description": "The new title."},
            },
            "required": ["id", "new_title"],
        },
    },
    "share_document": {  # the document by title on purpose (module doc)
        "name": "share_document",
        "description": "Share a shared document with one of the user's contacts (edit access).",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string", "description": "The document's title."},
                           "contact_id": _CONTACT_ID},
            "required": ["title", "contact_id"],
        },
    },
    "create_calendar_event": {
        "name": "create_calendar_event",
        "description": "Add an event to the user's calendar.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "The event's title."},
                "date": {"type": "string", "description": "The day, as YYYY-MM-DD."},
                "start_time": {"type": "string",
                               "description": "Start time, 24-hour HH:MM."},
                "duration_minutes": {"type": "integer",
                                     "description": "Length in minutes. Default 60."},
                "attendee_ids": {"type": "array", "items": {"type": "string"},
                                 "description": "The invited contacts' ids, as "
                                                "search_contacts returns them."},
            },
            "required": ["title", "date", "start_time"],
        },
    },
}
ID_NAMES = tuple(ID_SCHEMAS)
CREATORS = ("add_contact", "create_document", "create_calendar_event")
# where each tool of the set takes record ids (for the observation-use diagnostics)
ID_ARGS = {n: ("attendee_ids" if n == "create_calendar_event" else
               "contact_id" if n == "share_document" else "id") for n in ID_NAMES}


def executor(id_errors: str = "plain"):
    """:func:`execute` in an ``id_errors`` mode (``plain``: :func:`execute` itself)."""
    if id_errors == "plain":
        return execute
    if id_errors not in ID_ERRORS:
        raise ValueError(f"id_errors must be one of {ID_ERRORS}, not {id_errors!r}")

    def run(name: str, arguments: Any, state: State | None = None) -> dict:
        return execute(name, arguments, state, id_errors)
    return run


def schema(name: str) -> dict:
    """A tool's schema in the ID-keyed set: :data:`ID_SCHEMAS`' or post 9/10's."""
    return copy.deepcopy(ID_SCHEMAS[name]) if name in ID_SCHEMAS else tools.schema(name)


def tool_list(task: dict) -> list[dict]:
    """The offered tools as the prompt lists them (``tasks.tool_list``'s shape)."""
    return [{"type": "function", "function": schema(n)} for n in task["tools"]]


# -- ids --------------------------------------------------------------------------------------


def forbidden_numbers(text: str) -> frozenset[str]:
    """Every run of exactly :data:`DIGITS` digits in ``text`` (a phone number's last group,
    a year): numbers a world's ids must not use, so no request contains an id's digits.
    Pure."""
    return frozenset(m for m in re.findall(r"\d+", text) if len(m) == DIGITS)


_NUMBERS = [f"{n:0{DIGITS}d}" for n in range(10 ** DIGITS)]


def assign_ids(state: State, seed: str, forbid: frozenset[str] = frozenset()) -> None:
    """Give every record in ``state`` a new id, in place: :data:`PREFIX` + a 4-digit
    number, the numbers distinct across the world and drawn without replacement from
    ``random.Random(seed)``, none in ``forbid``. Contacts first, then events, then
    documents, each in list order. Deterministic."""
    tables = [("contacts", state.contacts), ("calendar", state.calendar),
              ("documents", state.documents)]
    total = sum(len(rs) for _, rs in tables)
    pool = [n for n in _NUMBERS if n not in forbid] if forbid else _NUMBERS
    nums = iter(random.Random(seed).sample(pool, total))
    for table, records in tables:
        for r in records:
            r["id"] = PREFIX[table] + next(nums)


def world_ids(state: State) -> set[str]:
    return {r["id"] for rs in (state.contacts, state.calendar, state.documents) for r in rs}


def mint_id(state: State, table: str) -> str:
    """An id for a record a tool creates: :data:`PREFIX` + the smallest 4-digit number no
    record in the world uses. Deterministic (created records are never a task's target)."""
    used = {i.split("_", 1)[-1] for i in world_ids(state)}
    n = next(k for k in range(10 ** DIGITS) if f"{k:0{DIGITS}d}" not in used)
    return f"{PREFIX[table]}{n:0{DIGITS}d}"


# -- argument checking (post 9's rules, on this set's schemas) --------------------------------


def _check(name: str, args: Any) -> dict:
    """``tools._check`` on :data:`ID_SCHEMAS`: unknown, missing and mistyped arguments are
    refused with the same words; optional blanks count as omitted."""
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    params = ID_SCHEMAS[name]["parameters"]
    props, required = params["properties"], params["required"]
    unknown = sorted(set(args) - set(props))
    if unknown:
        raise ToolError(f"unknown argument(s): {', '.join(unknown)}")
    args = {k: v for k, v in args.items() if k in required or not tools.is_blank(v)}
    missing = [k for k in required if k not in args]
    if missing:
        raise ToolError(f"missing argument(s): {', '.join(missing)}")
    out = {}
    for key, value in args.items():
        kind = props[key]["type"]
        if kind == "string":
            out[key] = tools._clean_str(value, key)
        elif kind == "integer":
            out[key] = tools._clean_int(value, key)
        else:  # an array of strings
            if not isinstance(value, list):
                raise ToolError(f"{key} must be a list")
            out[key] = [tools._clean_str(v, key) for v in value]
    return out


ID_ERRORS = ("plain", "search")
# where each kind of id comes from (the search-mode suffix)
ID_SOURCES = {"contact": "search_contacts", "document": "search_documents",
              "event": "get_calendar_event"}


class UnknownId(ToolError):
    """No record of kind ``what`` has the id given (its text is K0d's plain error)."""

    def __init__(self, what: str, rid: str):
        super().__init__(unknown_id_text(what, rid))
        self.what, self.rid = what, rid


def unknown_id_text(what: str, rid: str, mode: str = "plain") -> str:
    """The unknown-id error in ``mode`` (module doc). Pure."""
    if mode not in ID_ERRORS:
        raise ValueError(f"id_errors must be one of {ID_ERRORS}, not {mode!r}")
    plain = f"no {what} has id {rid!r}"
    return plain if mode == "plain" else f"{plain}; {ID_SOURCES[what]} returns {what} ids"


def _by_id(records: list[dict], what: str, rid: str) -> dict:
    for r in records:
        if r["id"] == rid:
            return r
    raise UnknownId(what, rid)


_PUBLIC = ("id", "name", "email", "phone", "team")


def _update_contact(state: State, id: str, phone: str | None = None,
                    email: str | None = None, team: str | None = None) -> dict:
    new = {k: v for k, v in (("phone", phone), ("email", email), ("team", team))
           if v is not None}
    if not new:
        raise ToolError("give a new phone, email or team")
    contact = _by_id(state.contacts, "contact", id)
    contact.update(new)
    return {"updated": {k: contact[k] for k in _PUBLIC}}


def _delete_contact(state: State, id: str) -> dict:
    contact = _by_id(state.contacts, "contact", id)
    state.contacts.remove(contact)
    return {"deleted": {k: contact[k] for k in ("id", "name")}}


def _delete_document(state: State, id: str) -> dict:
    doc = _by_id(state.documents, "document", id)
    state.documents.remove(doc)
    return {"deleted": copy.deepcopy(doc)}


def _rename_document(state: State, id: str, new_title: str) -> dict:
    doc = _by_id(state.documents, "document", id)
    if not tools.words(new_title, drop_stopwords=True):
        raise ToolError("the new title has no words")
    if any(tools._same_title(d["title"], new_title) for d in state.documents if d is not doc):
        raise ToolError(f"a document titled {new_title!r} exists")
    doc["title"] = new_title
    return {"renamed": copy.deepcopy(doc)}


def _cancel_calendar_event(state: State, id: str) -> dict:
    event = _by_id(state.calendar, "event", id)
    state.calendar.remove(event)
    return {"cancelled": copy.deepcopy(event)}


def _update_calendar_event(state: State, id: str, start_time: str | None = None,
                           date: str | None = None) -> dict:
    if start_time is None and date is None:
        raise ToolError("give a new start_time, a new date, or both")
    event = _by_id(state.calendar, "event", id)
    new = {}  # checked before anything is written
    if start_time is not None:
        new["start_time"] = tools._time(start_time)
    if date is not None:
        new["date"] = tools._date(date)
    event.update(new)
    return {"updated": copy.deepcopy(event)}


def _share_document(state: State, title: str, contact_id: str) -> dict:
    doc = tools._document(state, title)  # by its whole title, as post 10's
    person = _by_id(state.contacts, "contact", contact_id)["name"]
    shared = doc.setdefault("shared_with", [])
    if person not in shared:
        shared.append(person)
    return {"shared": copy.deepcopy(doc)}


def _create_calendar_event(state: State, title: str, date: str, start_time: str,
                           duration_minutes: int = 60,
                           attendee_ids: list[str] | None = None) -> dict:
    """Post 9's checks and event, the attendees given by contact id (each resolved to the
    contact's full name, as post 9 stores attendees), the id in this world's style."""
    names = [_by_id(state.contacts, "contact", i)["name"] for i in attendee_ids or []]
    result = _create("create_calendar_event", {"title": title, "date": date,
                                               "start_time": start_time,
                                               "duration_minutes": duration_minutes,
                                               "attendees": names}, state)
    if "error" in result:
        raise ToolError(result["error"])
    return result


_IMPL = {
    "create_calendar_event": _create_calendar_event,
    "cancel_calendar_event": _cancel_calendar_event,
    "update_calendar_event": _update_calendar_event,
    "update_contact": _update_contact,
    "delete_contact": _delete_contact,
    "delete_document": _delete_document,
    "rename_document": _rename_document,
    "share_document": _share_document,
}
_TABLE_OF = {"add_contact": "contacts", "create_document": "documents",
             "create_calendar_event": "calendar"}  # the last runs through _IMPL first
_RESULT_KEY = {"add_contact": "added", "create_document": "created",
               "create_calendar_event": "created"}


def _create(name: str, arguments: Any, state: State) -> dict:
    """A creating tool, post 9/10's checks and record, with this world's kind of id.
    Post 10's ``_next_id`` reads ``c-NNN`` ids, so it runs on a stand-in id list."""
    table = _TABLE_OF[name]
    records = getattr(state, table)
    real = [r["id"] for r in records]
    new_id = mint_id(state, table)
    for k, r in enumerate(records):  # post 10's numbering, which this id replaces
        r["id"] = f"x-{k + 1:03d}"
    try:
        result = tools.execute(name, arguments, state)
    finally:
        for r, rid in zip(records, real, strict=False):
            r["id"] = rid
    if "error" in result:
        return result
    records[-1]["id"] = new_id
    result[_RESULT_KEY[name]]["id"] = new_id
    return result


def execute(name: str, arguments: Any, state: State | None = None,
            id_errors: str = "plain") -> dict:
    """Run one call in the ID-keyed set; returns the result or ``{"error": reason}``,
    as :func:`tools.execute` does. The searches, the calculator, the polynomial tools
    and the distractors are post 9/10's. ``id_errors``: how an unknown id is reported
    (:data:`ID_ERRORS`; module doc)."""
    if id_errors not in ID_ERRORS:
        raise ValueError(f"id_errors must be one of {ID_ERRORS}, not {id_errors!r}")
    state = state if state is not None else tools.fresh_state()
    if name in _IMPL:
        try:
            return _IMPL[name](state, **_check(name, arguments))
        except UnknownId as e:
            return {"error": unknown_id_text(e.what, e.rid, id_errors)}
        except ToolError as e:
            return {"error": str(e)}
    if name in _TABLE_OF:
        return _create(name, arguments, state)
    return tools.execute(name, arguments, state)
