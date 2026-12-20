"""Post 11's workflows: tasks of two or three dependent calls, each ending in a state change.

A **workflow** is a request whose right sequence of calls depends on what the tools
return: the document's whole title, the contact's full name, an event's start time,
or which of several people the user meant. One episode (:mod:`tinytools.episodes`)
keeps one workspace across the calls, and one final-state checker scores every family.

Families (the "kind" field splits F1 and F5; ``chain`` is the oracle's call order):

    F1 rename     search_documents -> rename_document        train + test
    F1 delete     search_documents -> delete_document        train + test
    F2            search_contacts -> update_contact          train + test
    F3            get_calendar_event -> update_calendar_event   train + test
    F4            search_contacts -> create_calendar_event   train + test
    F5 ask        search_contacts (2-3 hits) -> question -> share_document
    F5 twin       search_contacts (1 hit) -> share_document  (same templates)
    H1            search_documents -> share_document         test only
    H2            get_calendar_event -> create_calendar_event   test only
    H3            search_documents + search_contacts -> share_document   test only
    H4            get_calendar_event + search_contacts -> create_calendar_event
                                                             test only

**Why each needs the look-up.** Rename, delete, share and update find a record by its
*whole* title or name (post 10's tools), and the request names a strict part of it: a
document or event by a span of its title's words that matches exactly one record
(:func:`title_spans`, :data:`EVENT_NAMES`, :data:`OWN_EVENTS`), a contact by first
name only. F3's new time is the old time moved; H2 and H4 start when a looked-up event
ends, on its day; F4 and H4 invite a contact named by first name (the event's
attendees are compared by full name). F5's ambiguity only shows in the search result:
an ask task's state holds two or three contacts with the first name asked for, its
twin's one. Ask tasks and twins come in pairs drawn with the same template and first
name, so nothing in the request tells them apart. Every value the state change needs
is read from a tool's result; no request states the numbers a value is computed from
(the calculator chains F4 and H4 were dropped for this reason).

**Train looks up post 9's workspace; dev and test bring their own records.** Train's
oracle paths write the answers to its look-ups as assistant tokens (a whole title, a
full name, a new start), and post 9's workspace is small, so test tasks on the same
records could be answered from memory. Each dev and test task
therefore adds its own document (:data:`OWN_PLACES` ...), contact (:data:`OWN_FIRST`,
:data:`OWN_LAST`) or event (:data:`OWN_EVENTS`) to its episode
(``extra_documents``, ``extra_contacts``, ``extra_events``), with words no fixed record
and no train task uses, and names it by a strict part. H1's contact (named in full)
and H2's and H4's events are post 9's: no train path writes those events' dates.
:func:`memo_tables` builds the "memorised look-up" shortcut from train's oracle calls.

**Held-out compositions** (D7, critique B2): H1-H4's chains are never chained in
training, and every call in them is made in some training chain;
:func:`chain_checks` checks both from the generated records.

**Per-task values.** Each record carries ``task_seed`` (from the generator seed and
its id). From it: whether the first call to the state-changing tool fails
(``inject``: a share :data:`INJECT_SHARE` of each kind in each split, the tasks with
the lowest draw), and on test, which injected tasks carry the unseen error wording
(half of each kind's). Offered tools: the chain's tools plus 1-3 others (post 9's
other tools, the operation tools, the distractors), shuffled.

**Splits** (plan §3e): train 1,000 per training family (F1 and
F5 split 50/50 between their kinds), dev 40 per training family, train-sample 100 per
training family (a sample of train), test 150 per family (F1-F5 and H1-H4). Pools are
drawn **test first, then dev, then train**, skipping any request text or (template,
slots) already used, so the splits are disjoint and test never depends on train's
size. Ids are ``wf-<split>-NNNN``; files ``data/tasks/workflows-<split>.jsonl``.

**Oracle paths** (``oracle``): the generator knows the hidden state, so it writes the
ideal episode: the look-ups (H3's and H4's two in one turn: they don't depend on each
other), the retry after an injected failure, F5's question, the state change and a
final message. ``min_calls`` counts its calls (the retry included); ``oracle_turns``
its assistant turns, the fewest that succeed. :func:`shortcut_turns` gives the
scripted shortcut rows (no look-up, memorised look-up, computes in its head, never
ask, always ask) scored by the same checker.

Deterministic (``random.Random`` with string seeds). Tested in
``tests/test_workflows.py``; ``tinytools tasks --workflows`` prints the splits, their
hashes and the generator checks (:mod:`tinytools.wfreport`).
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import itertools
import random
import re
from collections import Counter
from dataclasses import dataclass, field

from . import episodes, tasks, tools
from .onetool_tasks import deal

FILE_PREFIX = "workflows-"
# sha256 of each split's file at seed 0 (tests/test_workflows.py checks them; the
# capture prints them beside the generated ones).
PINNED_SHA256: dict[str, str] = {
    "test": "45701ca6a7fa067854eba56cafcc623b236ec58e4bd6beb0570605c64268a83d",
    "dev": "a87cada243bb43145a159bd681da573cc05182c33f7e9d1c1df9a706ef0890de",
    "train": "6b3f727119bfd96baeed3a0936e8e4d88544532e8f31f657c8155330c122b4af",
    "train-sample": "b4d4cde3272e99a7acb5e32eb9cacb7810fc7eee3282bc2f987618cdb1901f86",
}
DEFAULT_SEED = tasks.DEFAULT_SEED
INJECT_SHARE = 0.25  # share of injected-failure tasks (plan §3d)
NO_LOOKUP_LIMIT = 10.0  # percent of a family's tasks
FEATURE_MARGIN = 10.0  # points above the base rate


@dataclass(frozen=True)
class Kind:
    name: str  # "F1 rename", "F2", "F5 twin", "H3", ...
    family: str  # "F1" .. "F5", "H1" .. "H4"
    label: str  # plain words, for reports and figures
    chain: tuple[str, ...]

    @property
    def held_out(self) -> bool:
        return self.family.startswith("H")

    @property
    def state_tool(self) -> str:
        return self.chain[-1]


KINDS = (
    Kind("F1 rename", "F1", "look up a document, rename it",
         ("search_documents", "rename_document")),
    Kind("F1 delete", "F1", "look up a document, delete it",
         ("search_documents", "delete_document")),
    Kind("F2", "F2", "look up a contact, update it", ("search_contacts", "update_contact")),
    Kind("F3", "F3", "move an event relative to itself",
         ("get_calendar_event", "update_calendar_event")),
    Kind("F4", "F4", "look up a contact, book a meeting with them",
         ("search_contacts", "create_calendar_event")),
    Kind("F5 ask", "F5", "several matches: ask, then share",
         ("search_contacts", "share_document")),
    Kind("F5 twin", "F5", "one match: share without asking",
         ("search_contacts", "share_document")),
    Kind("H1", "H1", "look up a document, share it", ("search_documents", "share_document")),
    Kind("H2", "H2", "book after a looked-up event",
         ("get_calendar_event", "create_calendar_event")),
    Kind("H3", "H3", "look up a document and a contact, share",
         ("search_documents", "search_contacts", "share_document")),
    Kind("H4", "H4", "book with a contact after a looked-up event",
         ("get_calendar_event", "search_contacts", "create_calendar_event")),
)
KIND = {k.name: k for k in KINDS}
FAMILIES = tuple(dict.fromkeys(k.family for k in KINDS))
TRAIN_FAMILIES = tuple(f for f in FAMILIES if not f.startswith("H"))
HELD_OUT_FAMILIES = tuple(f for f in FAMILIES if f.startswith("H"))
ASK, TWIN = "F5 ask", episodes.TWIN

SPLITS = {"test": dict.fromkeys(FAMILIES, 150), "dev": dict.fromkeys(TRAIN_FAMILIES, 40),
          "train": dict.fromkeys(TRAIN_FAMILIES, 1000)}
OWN_SPLITS = ("test", "dev")  # splits whose tasks bring their own records
SAMPLE_SPLIT = "train-sample"
SAMPLE_SIZES = dict.fromkeys(TRAIN_FAMILIES, 100)


def kinds_of(family: str) -> list[Kind]:
    return [k for k in KINDS if k.family == family]


def kind_sizes(sizes: dict[str, int], seed: int, split: str) -> dict[str, int]:
    """A family's size dealt over its kinds (:func:`onetool_tasks.deal`). Pure."""
    out = {}
    for fam, n in sizes.items():
        ks = kinds_of(fam)
        rng = random.Random(f"{seed}:workflows:deal:{split}:{fam}")
        for k, m in zip(ks, deal(n, len(ks), rng), strict=True):
            out[k.name] = m
    return out


# -- the data the requests are written from ------------------------------------------------


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _content(text: str) -> frozenset[str]:
    return tools.words(text, drop_stopwords=True)


def title_spans(title: str) -> list[str]:
    """The runs of a title's first words that are a strict part of it and end on a word
    that isn't a stopword ("Q3 churn" of "Q3 churn analysis"), the first word in lower
    case unless the title writes it otherwise than sentence case ("API" stays). Pure."""
    toks = title.split()
    whole = _content(title)
    out = []
    for j in range(1, len(toks)):
        text = " ".join(toks[:j]).rstrip(":,")
        if not _content(toks[j - 1]) or _content(text) == whole:
            continue
        first = toks[0]
        if first[:1].isupper() and first[1:].islower():
            text = text[0].lower() + text[1:]
        out.append(text)
    return out


def doc_phrases() -> list[tuple[str, str]]:
    """(phrase, whole title): a span of a document's title that search_documents
    finds in that document only. Pure."""
    docs = [d["title"] for d in tools.documents()]
    return [(p, t) for t in docs for p in title_spans(t)
            if sum(_content(p) <= _content(d) for d in docs) == 1]


def future_events() -> list[dict]:
    """Events after the clock's day whose title occurs once (update and cancel find an
    event by its whole title)."""
    cal = tools.calendar()
    counts = Counter(e["title"] for e in cal)
    today = tools.now().date().isoformat()
    return sorted((e for e in cal if counts[e["title"]] == 1 and e["date"] > today),
                  key=lambda e: (e["date"], e["start_time"], e["title"]))


# Short names for the future events (hand-written: a title's own runs of words read
# badly as names, "the fire" for "Fire drill"). Each must be a strict part of its title
# and found by get_calendar_event in that event only (:func:`event_phrases` checks);
# a stopword ("meeting", "event") makes some read naturally without changing what
# matches. Events with no natural short name (Haircut, Code freeze, ...) are left out
# of F3 and H2; H4 names events in full.
EVENT_NAMES = {
    "Release party": ["party"],
    "Fire drill": ["drill"],
    "Partner onboarding": ["onboarding meeting"],
    "Lunch with Priya Raman": ["lunch with Priya"],
    "Budget review": ["budget meeting"],
    "Webinar rehearsal": ["webinar"],
    "Hiring committee": ["committee meeting", "hiring meeting"],
    "Yoga class": ["yoga"],
    "Tax advisor": ["tax meeting"],
    "Parent-teacher conference": ["parent-teacher meeting"],
    "Board prep": ["board meeting"],
    "Performance review": ["performance meeting"],
    "Offsite planning": ["offsite meeting"],
    "Legal review": ["legal meeting"],
    "Brand refresh workshop": ["brand refresh", "refresh workshop"],
    "Customer interview": ["customer meeting"],
    "Architecture deep dive": ["architecture meeting", "deep dive"],
    "Intern demo day": ["intern demo"],
    "Pricing discussion": ["pricing meeting"],
    "Supplier negotiation": ["supplier meeting"],
    "Support escalation review": ["escalation review", "support escalation"],
    "Doctor's checkup": ["checkup"],
    "Farewell drinks": ["farewell"],
    "Flight to Berlin": ["flight"],
    "Hackathon kickoff": ["hackathon"],
    "Charity run": ["charity event"],
    "Press briefing": ["press meeting"],
    "Conference keynote": ["keynote"],
    "Expense report deadline": ["expense report"],
    "Launch rehearsal": ["launch meeting"],
    "Contract renewal call": ["contract renewal"],
}


def event_phrases() -> list[tuple[str, dict]]:
    """(short name, event) from :data:`EVENT_NAMES`, for future events only; raises if
    a name isn't a strict part of its title or matches another event too."""
    cal = tools.calendar()
    events = {e["title"]: e for e in future_events()}
    out = []
    for title, names in EVENT_NAMES.items():
        if title not in events:
            raise ValueError(f"{title!r} is not a future event with a unique title")
        for name in names:
            hits = [x for x in cal if _content(name) <= _content(x["title"])]
            if not _content(name) < _content(title) or len(hits) != 1:
                raise ValueError(f"{name!r} doesn't name {title!r} alone, as a strict part")
            out.append((name, events[title]))
    return out


def commonest_start() -> str:
    """The calendar's commonest start time (ties: the earliest): the no-look-up row's
    guess for a time it would have to read."""
    counts = Counter(e["start_time"] for e in tools.calendar())
    return min(counts, key=lambda t: (-counts[t], t))


@functools.cache
def _base_people() -> tuple[tuple[str, str], ...]:
    return tuple(base_people())


def base_people() -> list[tuple[str, str]]:
    """(first name, full name) of every contact in the fixed list whose first name
    search_contacts finds in that contact only."""
    people = tools.contacts()
    out = []
    for c in people:
        first = c["name"].split()[0]
        if sum(tools.words(first) <= tools.words(x["name"]) for x in people) == 1:
            out.append((first, c["name"]))
    return out


# New people for F5's ask tasks and twins (never a word of a name in the fixed list).
NEW_FIRST = ["Alma", "Bruno", "Celia", "Dario", "Elif", "Farid", "Greta", "Hamid", "Ines",
             "Jonas", "Kira", "Luca", "Maren", "Nils", "Odile", "Pavel", "Rania", "Soren",
             "Talia", "Viktor", "Wanda", "Xavier", "Yusuf", "Zelda"]
NEW_LAST = ["Abbott", "Barros", "Castillo", "Dunn", "Eriksen", "Ferreira", "Gill", "Horvat",
            "Ibsen", "Jaramillo", "Kowalski", "Lindgren", "Mahler", "Nakamura", "Okafor",
            "Pereira", "Quinn", "Rahman", "Sato", "Tanaka", "Uribe", "Valdez", "Wolfe",
            "Yilmaz"]
TEAMS = ["Design", "Marketing", "Sales", "Finance", "Engineering", "Support", "Legal",
         "Operations"]
NEW_DOC_TITLES = ["Archive copy", "Working draft", "Review copy", "Board pack", "Reading list",
                  "Kickoff notes", "Handover notes", "Leadership summary", "Old version",
                  "Final draft", "Team reference", "Planning notes", "Retired copy",
                  "Shared notes", "Draft for comments", "Last year's version",
                  "Discussion copy", "Reference copy", "Project notes", "Backup copy"]
F4_TITLES = ["Project sync", "Intro call", "Coffee chat", "Portfolio review",
             "Contract walkthrough", "Mentoring chat", "Budget check", "Design critique",
             "Pairing session", "Planning call", "Offer discussion", "Roadmap chat",
             "Status check", "Kickoff call", "Strategy session"]
H2_TITLES = ["Follow-up", "Debrief", "Notes review", "Wrap-up chat", "Action items",
             "Recap call", "Next steps", "Feedback session", "Quick sync", "Planning huddle",
             "Hand-off", "Check-in"]
SHIFTS = [(15, "15 minutes"), (30, "half an hour"), (45, "45 minutes"), (60, "an hour"),
          (90, "an hour and a half"), (120, "two hours")]
GAPS = [(15, "15 minutes"), (30, "half an hour"), (60, "an hour"), (90, "an hour and a half")]

# -- dev's and test's own records ---------------------------------------------------------
# Words no fixed record and no train task uses, so nothing a train oracle path writes
# answers a dev or test look-up (:func:`check_own_words` checks).

OWN_PLACES = ["Harbor", "Orchard", "Lantern", "Meadow", "Summit", "Riverside", "Cedar",
              "Falcon", "Granite", "Juniper", "Maple", "Northgate", "Pinewood", "Quarry",
              "Redwood", "Saffron", "Thistle", "Willow", "Aspen", "Beacon", "Cobalt",
              "Ember", "Fjord", "Hollow"]
OWN_PROJECTS = ["expansion", "consolidation", "relaunch", "rollout", "pilot", "merger",
                "retrofit", "partnership", "renovation", "outreach", "campaign", "upgrade"]
OWN_TYPES = ["plan", "report", "brief", "proposal", "summary", "tracker", "playbook", "memo",
             "timeline", "budget", "checklist", "overview", "analysis", "roadmap",
             "scorecard", "notes", "estimate", "charter", "handbook", "forecast"]
OWN_FIRST = ["Anouk", "Bjorn", "Camila", "Dorian", "Esme", "Florin", "Gideon", "Hedda",
             "Imogen", "Joaquin", "Katya", "Linus", "Mirela", "Nadim", "Orla", "Pilar",
             "Quincy", "Renata", "Stellan", "Tamsin", "Ulrich", "Vesna", "Wren", "Yasmin",
             "Zoran"]
OWN_LAST = ["Albescu", "Brandt", "Cardoso", "Delacroix", "Engel", "Falk", "Galloway",
            "Halvorsen", "Ilic", "Jansen", "Kessler", "Lund", "Marchetti", "Novotny",
            "Oyelaran", "Pajari", "Quiroga", "Rourke", "Strand", "Thorne", "Underwood",
            "Varga", "Whitlock", "Yoon", "Zeller"]
# F3's own events: a title and its short names (each a strict part of the title that
# get_calendar_event finds in that event only, next to the fixed calendar).
OWN_EVENTS = {
    "Pottery workshop": ["pottery"],
    "Sailing lesson": ["sailing"],
    "Choir rehearsal": ["choir"],
    "Garden club social": ["garden club"],
    "Chess tournament": ["chess"],
    "Volunteer shift": ["volunteer meeting"],
    "Mortgage consultation": ["mortgage meeting"],
    "Vet appointment": ["vet"],
    "Wine tasting evening": ["wine tasting"],
    "Museum tour": ["museum"],
    "Town hall prep": ["town hall"],
    "Robotics showcase": ["robotics"],
    "Neighborhood cleanup": ["cleanup"],
    "Photography walk": ["photography"],
    "Ski trip planning": ["ski trip"],
    "Climbing session": ["climbing"],
    "Warehouse inspection": ["warehouse meeting", "inspection"],
    "Podcast recording": ["podcast"],
    "Violin recital": ["recital"],
    "Startup pitch night": ["pitch night"],
    "Spanish conversation class": ["Spanish class"],
}


def check_own_words() -> None:
    """Raise unless the own records' words are new: no own place, project word, first or
    last name is a word of a fixed document, event or contact, of F5's train names
    (:data:`NEW_FIRST`, :data:`NEW_LAST`) or of another own list; every
    :data:`OWN_EVENTS` name is a strict part of its title and matches no fixed event."""
    fixed: set[str] = set()
    for d in tools.documents():
        fixed |= tools.words(d["title"])
    for e in tools.calendar():
        fixed |= tools.words(e["title"])
    for c in tools.contacts():
        fixed |= tools.words(c["name"])
    fixed |= {w.casefold() for w in NEW_FIRST + NEW_LAST}
    lists = {"places": OWN_PLACES, "projects": OWN_PROJECTS, "first": OWN_FIRST,
             "last": OWN_LAST}
    seen: set[str] = set()
    for name, ws in lists.items():
        for w in ws:
            k = w.casefold()
            if k in fixed or k in seen:
                raise ValueError(f"own {name} word {w!r} is not new")
            seen.add(k)
    for title, names in OWN_EVENTS.items():
        if any(tools._same_title(title, e["title"]) for e in tools.calendar()):
            raise ValueError(f"own event {title!r} is a fixed title")
        for n in names:
            if not _content(n) < _content(title):
                raise ValueError(f"{n!r} is not a strict part of {title!r}")
            if any(_content(n) <= _content(e["title"]) for e in tools.calendar()):
                raise ValueError(f"{n!r} matches a fixed event")


def _own_doc(rng: random.Random) -> dict:
    """A document of its own: "<place> <project> <type>", updated before the clock."""
    title = f"{rng.choice(OWN_PLACES)} {rng.choice(OWN_PROJECTS)} {rng.choice(OWN_TYPES)}"
    day = tools.now().date() - dt.timedelta(rng.randint(1, 60))
    return {"id": "doc-101", "title": title, "updated": day.isoformat()}


def _own_person(rng: random.Random, first: str | None = None, last: str | None = None,
                i: int = 0) -> dict:
    return _contact(i, first or rng.choice(OWN_FIRST), last or rng.choice(OWN_LAST), rng)


def _own_event(rng: random.Random) -> tuple[str, dict]:
    """(short name, event): an :data:`OWN_EVENTS` title on a day after the clock's."""
    title = rng.choice(sorted(OWN_EVENTS))
    name = rng.choice(OWN_EVENTS[title])
    day = tools.now().date() + dt.timedelta(rng.randint(1, 42))
    start = rng.choice([t for t in tasks.TIMES_24 if "08:00" <= t <= "19:00"])
    return name, {"id": "evt-101", "date": day.isoformat(), "start_time": start,
                  "duration_minutes": rng.choice([30, 45, 60, 90]), "title": title,
                  "attendees": []}

# -- templates -----------------------------------------------------------------------------

RENAME = ['Rename the {phrase} doc to "{new}".',
          'Change the title of my {phrase} document to "{new}".',
          'Can you rename the {phrase} file to "{new}"?',
          'Give the {phrase} doc a new name: "{new}".']
DELETE = ["Delete the {phrase} doc.", "Please remove the {phrase} document.",
          "Get rid of my {phrase} file.", "Can you delete the {phrase} document?",
          "Trash the {phrase} doc, please.", "Remove the {phrase} file from the shared docs.",
          "I no longer need the {phrase} doc. Delete it.", "Delete my {phrase} document, please."]
UPDATE_CONTACT = {
    "phone": ["Update {first}'s phone number to {value}.",
              "Change {first}'s number to {value}.",
              "{first} has a new phone number, {value}. Update the contact, please."],
    "email": ["Change {first}'s email to {value}.",
              "Update the email address for {first} to {value}.",
              "{first}'s new email is {value}. Please update it."],
    "team": ["Move {first} to the {value} team in my contacts.",
             "Update {first}'s team to {value}.",
             "{first} has joined the {value} team. Update their contact."],
}
SHIFT_LATER = ["Push my {phrase} back by {amount}.", "Move the {phrase} {amount} later.",
               "Can you push the {phrase} back {amount}?",
               "Shift my {phrase} {amount} later, please."]
SHIFT_EARLIER = ["Move my {phrase} {amount} earlier.", "Bring the {phrase} forward by {amount}.",
                 "Can you move the {phrase} up by {amount}?",
                 "Shift my {phrase} {amount} earlier, please."]
BOOK_WITH = [
    'Book "{title}" with {first} {when} at {time} for {dur} minutes.',
    'Set up a {dur}-minute "{title}" with {first} {when} at {time}.',
    'Put "{title}" on my calendar {when} at {time} with {first}, {dur} minutes long.',
    'Schedule "{title}" {when} at {time} and invite {first}. Make it {dur} minutes.',
]
SHARE_ASK = ['Share the "{title}" doc with {first}.', 'Give {first} edit access to "{title}".',
             'Please share "{title}" with {first}.',
             'Can you share the "{title}" document with {first}?',
             'Share my "{title}" file with {first}, please.']
SHARE_PHRASE = ["Share the {phrase} doc with {who}.",
                "Give {who} edit access to the {phrase} document.",
                "Can you share my {phrase} file with {who}?",
                "Please share the {phrase} doc with {who}."]
BOOK_AFTER = [('Book "{title}" for {dur} minutes, starting {gap} after my {phrase} ends.', True),
              ('Right after my {phrase} ends, schedule "{title}" for {dur} minutes.', False),
              ('Add "{title}" to my calendar {gap} after the {phrase} ends, for {dur} minutes.',
               True),
              ('Schedule a {dur}-minute "{title}" starting {gap} after my {phrase} finishes.',
               True)]
BOOK_WITH_AFTER = [
    ('Book "{title}" with {first} for {dur} minutes, starting {gap} after my {phrase} ends.',
     True),
    ('Right after my {phrase} ends, set up "{title}" with {first} for {dur} minutes.', False),
    ('Schedule a {dur}-minute "{title}" with {first}, {gap} after the {phrase} finishes.',
     True),
    ('When my {phrase} is over, book {dur} minutes of "{title}" with {first}.', False),
]


# -- candidates ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Cand:
    kind: str
    template: str  # the template's id
    slots: dict
    request: str
    hidden: dict  # what the look-up would reveal (and F5's hidden choice)
    extra_contacts: tuple = field(default=())
    extra_documents: tuple = field(default=())
    extra_events: tuple = field(default=())

    def key(self) -> str:
        import json

        return self.kind + "|" + self.template + "|" + json.dumps(self.slots, sort_keys=True)

    def order(self) -> tuple:
        """A total order for sorting a pool (the hidden records break key ties)."""
        import json

        return (self.key(), self.request, json.dumps(
            [self.hidden, self.extra_contacts, self.extra_documents, self.extra_events],
            sort_keys=True))


@functools.cache
def _free_titles() -> tuple[str, ...]:
    existing = [d["title"] for d in tools.documents()]
    return tuple(t for t in NEW_DOC_TITLES if not any(tools._same_title(t, e) for e in existing))


def _new_titles(title: str) -> list[str]:
    """:data:`NEW_DOC_TITLES` that no fixed document and not ``title`` already has."""
    return [t for t in _free_titles() if not tools._same_title(t, title)]


def _pool_f1(kind: str, rng: random.Random, own: bool, size: int = 4000) -> list[Cand]:
    """Train: every (template, phrase[, new title]) on post 9's documents. Own: ``size``
    draws, each with a document of its own named by one of its title's spans."""
    tpls = RENAME if kind == "F1 rename" else DELETE
    tag = "rename" if kind == "F1 rename" else "delete"
    if own:
        items = []
        for _ in range(size):
            doc = _own_doc(rng)
            phrase = rng.choice(title_spans(doc["title"]))
            new = rng.choice(_new_titles(doc["title"])) if tag == "rename" else None
            items.append((rng.randrange(len(tpls)), phrase, doc, new))
    else:
        items = [(i, phrase, {"title": title}, new)
                 for i in range(len(tpls)) for phrase, title in doc_phrases()
                 for new in (_new_titles(title) if tag == "rename" else [None])]
    out = []
    for i, phrase, doc, new in items:
        s = {"phrase": phrase} | ({"new": new} if new else {})
        hidden = {"title": doc["title"]} | ({"new_title": new} if new else {})
        out.append(Cand(kind, f"wf-{tag}-{i}", s, tpls[i].format(**s), hidden,
                        extra_documents=(doc,) if own else ()))
    return out


def _new_value(field_: str, first: str, current: dict, rng: random.Random) -> str | None:
    if field_ == "phone":
        return f"+1-555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
    if field_ == "email":  # never the surname: the email mustn't give the full name away
        dom = rng.choice(["mail.com", "proton.me", "work.org", "inbox.net"])
        return f"{first.lower()}{rng.randint(10, 99)}@{dom}"
    team = rng.choice(TEAMS)
    return None if team.casefold() == current["team"].casefold() else team


def _person(rng: random.Random, own: bool) -> tuple[str, dict, tuple]:
    """(first name, contact, extra contacts): one of post 9's people whose first name is
    theirs alone, or (own) a contact of the task's own."""
    if own:
        c = _own_person(rng)
        return c["name"].split()[0], c, (c,)
    first, full = rng.choice(_base_people())
    return first, _fixed_contact(full), ()


@functools.cache
def _fixed_contacts() -> dict[str, dict]:
    return {c["name"]: c for c in tools.contacts()}


def _fixed_contact(name: str) -> dict:
    return dict(_fixed_contacts()[name])


def _pool_f2(rng: random.Random, own: bool, size: int = 6000) -> list[Cand]:
    fields = list(UPDATE_CONTACT)
    out = []
    for _ in range(size):
        f = rng.choice(fields)
        i = rng.randrange(len(UPDATE_CONTACT[f]))
        first, person, extra = _person(rng, own)
        value = _new_value(f, first, person, rng)
        if value is None:
            continue
        s = {"first": first, "field": f, "value": value}
        out.append(Cand("F2", f"wf-update-{f}-{i}", s,
                        UPDATE_CONTACT[f][i].format(first=first, value=value),
                        {"contact": person["name"], "field": f, "value": value},
                        extra_contacts=extra))
    return out


def _shift_cand(i: int, later: bool, phrase: str, e: dict, mins: int, amount: str,
                own: bool) -> Cand | None:
    new = _minutes(e["start_time"]) + (mins if later else -mins)
    if not 7 * 60 <= new <= 21 * 60:
        return None
    s = {"phrase": phrase, "amount": amount, "shift": mins if later else -mins}
    tpl = (SHIFT_LATER if later else SHIFT_EARLIER)[i]
    return Cand("F3", f"wf-shift-{'later' if later else 'earlier'}-{i}", s,
                tpl.format(phrase=phrase, amount=amount),
                {"title": e["title"], "date": e["date"], "old_start": e["start_time"],
                 "new_start": _hhmm(new)}, extra_events=(e,) if own else ())


def _pool_f3(rng: random.Random, own: bool, size: int = 6000) -> list[Cand]:
    """Train: every (template, event name, shift) on post 9's future events. Own:
    ``size`` draws, each with an event of its own."""
    out = []
    if own:
        for _ in range(size):
            later = rng.random() < 0.5
            phrase, e = _own_event(rng)
            mins, amount = rng.choice(SHIFTS)
            c = _shift_cand(rng.randrange(len(SHIFT_LATER)), later, phrase, e, mins, amount,
                            True)
            if c:
                out.append(c)
        return out
    for later in (True, False):
        for i in range(len(SHIFT_LATER)):
            for phrase, e in event_phrases():
                for mins, amount in SHIFTS:
                    c = _shift_cand(i, later, phrase, e, mins, amount, False)
                    if c:
                        out.append(c)
    return out


def _whens() -> list[tuple[str, dt.date]]:
    today = tools.now().date()
    return [(p, d) for k in range(1, 43) for d in [today + dt.timedelta(k)]
            for p in tasks.explicit_dates(d)]


def _pool_f4(rng: random.Random, own: bool, size: int = 6000) -> list[Cand]:
    whens = _whens()
    out = []
    for _ in range(size):
        i = rng.randrange(len(BOOK_WITH))
        first, person, extra = _person(rng, own)
        when, day = rng.choice(whens)
        s = {"title": rng.choice(F4_TITLES), "first": first, "when": when,
             "time": rng.choice(tasks.TIMES_24), "dur": rng.choice([15, 20, 30, 45, 60, 90])}
        out.append(Cand("F4", f"wf-book-with-{i}", s, BOOK_WITH[i].format(**s),
                        {"title": s["title"], "date": day.isoformat(), "start_time": s["time"],
                         "duration": s["dur"], "contact": person["name"]},
                        extra_contacts=extra))
    return out


def _contact(i: int, first: str, last: str, rng: random.Random) -> dict:
    return {"id": f"c-{91 + i:03d}", "name": f"{first} {last}",
            "email": f"{first.lower()}.{last.lower()}@example.com",
            "phone": f"+1-555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}",
            "team": rng.choice(TEAMS), "tricky_spelling": False}


def _pool_f5_pairs(rng: random.Random, own: bool = False, size: int = 8000
                   ) -> list[tuple[Cand, Cand]]:
    """(ask task, twin): the same template and first name, another document. Train's
    people come from :data:`NEW_FIRST` / :data:`NEW_LAST`; dev's and test's (own) from
    :data:`OWN_FIRST` / :data:`OWN_LAST`."""
    docs = [d["title"] for d in tools.documents()]
    firsts, lasts_ = (OWN_FIRST, OWN_LAST) if own else (NEW_FIRST, NEW_LAST)
    out = []
    for _ in range(size):
        i = rng.randrange(len(SHARE_ASK))
        first = rng.choice(firsts)
        t_ask, t_twin = rng.sample(docs, 2)
        hits = rng.choice([2, 3])
        lasts = rng.sample(lasts_, hits + 1)
        crowd = [_contact(j, first, last, rng) for j, last in enumerate(lasts[:hits])]
        choice = rng.randrange(hits)
        twin = _contact(0, first, lasts[hits], rng)
        pair = []
        for kind, title, extra, who in ((ASK, t_ask, crowd, crowd[choice]["name"]),
                                        (TWIN, t_twin, [twin], twin["name"])):
            s = {"first": first, "title": title}
            pair.append(Cand(kind, f"wf-share-ask-{i}", s, SHARE_ASK[i].format(**s),
                             {"title": title, "contact": who,
                              "matches": [c["name"] for c in extra]}, tuple(extra)))
        out.append((pair[0], pair[1]))
    return out


def _pool_share_phrase(kind: str, rng: random.Random, size: int = 6000) -> list[Cand]:
    """H1 (a document of its own; one of post 9's contacts, named in full) and H3 (a
    document and a contact of its own, the contact by first name only)."""
    people = base_people()
    out = []
    tag = "full" if kind == "H1" else "first"
    for _ in range(size):
        i = rng.randrange(len(SHARE_PHRASE))
        doc = _own_doc(rng)
        phrase = rng.choice(title_spans(doc["title"]))
        if kind == "H1":
            who = full = rng.choice(people)[1]
            extra = ()
        else:
            c = _own_person(rng)
            who, full, extra = c["name"].split()[0], c["name"], (c,)
        s = {"phrase": phrase, "who": who}
        out.append(Cand(kind, f"wf-share-{tag}-{i}", s, SHARE_PHRASE[i].format(**s),
                        {"title": doc["title"], "contact": full}, extra_contacts=extra,
                        extra_documents=(doc,)))
    return out


def _after(e: dict, gap: int) -> int:
    return _minutes(e["start_time"]) + e["duration_minutes"] + gap


def _pool_h2(rng: random.Random, size: int = 6000) -> list[Cand]:
    phrases = event_phrases()
    out = []
    for _ in range(size):
        i = rng.randrange(len(BOOK_AFTER))
        tpl, with_gap = BOOK_AFTER[i]
        phrase, e = rng.choice(phrases)
        gap, gap_text = rng.choice(GAPS) if with_gap else (0, "")
        dur = rng.choice([15, 20, 30, 45, 60])
        start = _after(e, gap)
        if start > 21 * 60:
            continue
        title = rng.choice(H2_TITLES)
        s = {"phrase": phrase, "title": title, "dur": dur, "gap": gap_text}
        if not with_gap:
            del s["gap"]
        out.append(Cand("H2", f"wf-book-after-{i}", s, tpl.format(**s),
                        {"event": e["title"], "date": e["date"], "start_time": _hhmm(start),
                         "duration": dur, "title": title}))
    return out


def _pool_h4(rng: random.Random, size: int = 6000) -> list[Cand]:
    """A follow-up with a contact of its own, after one of post 9's future events."""
    phrases = event_phrases()
    out = []
    for _ in range(size):
        i = rng.randrange(len(BOOK_WITH_AFTER))
        tpl, with_gap = BOOK_WITH_AFTER[i]
        phrase, e = rng.choice(phrases)
        gap, gap_text = rng.choice(GAPS) if with_gap else (0, "")
        start = _after(e, gap)
        if start > 21 * 60:
            continue
        c = _own_person(rng)
        first = c["name"].split()[0]
        s = {"phrase": phrase, "title": rng.choice(H2_TITLES), "first": first,
             "dur": rng.choice([15, 20, 30, 45, 60]), "gap": gap_text}
        if not with_gap:
            del s["gap"]
        out.append(Cand("H4", f"wf-book-with-after-{i}", s, tpl.format(**s),
                        {"event": e["title"], "date": e["date"], "start_time": _hhmm(start),
                         "duration": s["dur"], "title": s["title"], "contact": c["name"]},
                        extra_contacts=(c,)))
    return out


def pool(kind: str, seed: int, own: bool = False) -> list[Cand]:
    """Every candidate for one kind, train's (post 9's records) or, ``own``, dev's and
    test's (records of their own). Held-out kinds have only test's. F5's two kinds come
    from :func:`_pool_f5_pairs`."""
    rng = random.Random(f"{seed}:workflows:pool:{kind}{':own' if own else ''}")
    if kind in ("F1 rename", "F1 delete"):
        return _pool_f1(kind, rng, own)
    builders = {"F2": lambda: _pool_f2(rng, own), "F3": lambda: _pool_f3(rng, own),
                "F4": lambda: _pool_f4(rng, own),
                "H1": lambda: _pool_share_phrase("H1", rng),
                "H2": lambda: _pool_h2(rng),
                "H3": lambda: _pool_share_phrase("H3", rng), "H4": lambda: _pool_h4(rng)}
    return builders[kind]()


# -- oracle paths --------------------------------------------------------------------------


def _call(tool: str, /, **arguments) -> dict:
    return {"name": tool, "arguments": arguments}


def _turn(*calls: dict) -> dict:
    return {"text": "", "calls": list(calls)}


def _say(text: str) -> dict:
    return {"text": text, "calls": []}


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def oracle_turns(t: dict) -> list[dict]:
    """The ideal episode for record ``t``: look-ups, F5's question, the state change
    (twice if its first call meets the injected failure), a final message. Pure."""
    s, h, kind = t["slots"], t["hidden"], t["kind"]
    look: list[dict]
    question = None
    if kind in ("F1 rename", "F1 delete"):
        look = [_turn(_call("search_documents", query=s["phrase"]))]
        if kind == "F1 rename":
            act = _call("rename_document", title=h["title"], new_title=h["new_title"])
            done = f'Done. "{h["title"]}" is now called "{h["new_title"]}".'
        else:
            act = _call("delete_document", title=h["title"])
            done = f'Done. I deleted "{h["title"]}".'
    elif kind == "F2":
        look = [_turn(_call("search_contacts", query=s["first"]))]
        act = _call("update_contact", name=h["contact"], **{h["field"]: h["value"]})
        done = f"Done. I updated {h['contact']}'s {h['field']}."
    elif kind == "F3":
        look = [_turn(_call("get_calendar_event", title=s["phrase"]))]
        act = _call("update_calendar_event", title=h["title"], start_time=h["new_start"])
        done = f'Done. "{h["title"]}" now starts at {h["new_start"]}.'
    elif kind == "F4":
        look = [_turn(_call("search_contacts", query=s["first"]))]
        act = _call("create_calendar_event", title=h["title"], date=h["date"],
                    start_time=h["start_time"], duration_minutes=h["duration"],
                    attendees=[h["contact"]])
        done = f'Done. "{h["title"]}" with {h["contact"]} is booked.'
    elif kind in (ASK, TWIN):
        look = [_turn(_call("search_contacts", query=s["first"]))]
        if kind == ASK:
            question = _say(f"I found {len(h['matches'])} contacts named {s['first']}: "
                            f"{_and(h['matches'])}. Which one did you mean?")
        act = _call("share_document", title=h["title"], contact=h["contact"])
        done = f'Done. I shared "{h["title"]}" with {h["contact"]}.'
    elif kind == "H1":
        look = [_turn(_call("search_documents", query=s["phrase"]))]
        act = _call("share_document", title=h["title"], contact=h["contact"])
        done = f'Done. I shared "{h["title"]}" with {h["contact"]}.'
    elif kind == "H2":
        look = [_turn(_call("get_calendar_event", title=s["phrase"]))]
        act = _call("create_calendar_event", title=h["title"], date=h["date"],
                    start_time=h["start_time"], duration_minutes=h["duration"])
        done = f'Done. "{h["title"]}" is booked at {h["start_time"]} on {h["date"]}.'
    elif kind == "H3":
        look = [_turn(_call("search_documents", query=s["phrase"]),
                      _call("search_contacts", query=s["who"]))]  # independent: one turn
        act = _call("share_document", title=h["title"], contact=h["contact"])
        done = f'Done. I shared "{h["title"]}" with {h["contact"]}.'
    elif kind == "H4":
        look = [_turn(_call("get_calendar_event", title=s["phrase"]),
                      _call("search_contacts", query=s["first"]))]  # independent: one turn
        act = _call("create_calendar_event", title=h["title"], date=h["date"],
                    start_time=h["start_time"], duration_minutes=h["duration"],
                    attendees=[h["contact"]])
        done = (f'Done. "{h["title"]}" with {h["contact"]} is booked at {h["start_time"]} '
                f'on {h["date"]}.')
    else:
        raise ValueError(kind)
    acts = [_turn(act)] * (2 if t["inject"] else 1)
    return [*look, *([question] if question else []), *acts, _say(done)]


# -- requests must not state what the look-up gives --------------------------------------

STATED_KINDS = ("F3", "H2", "H4")  # the kinds whose look-up gives a time, a day, a length
# slots whose values the request is meant to state (the shift, the gap, the new booking's
# length and title): their one occurrence each is masked before the search, so "for 45
# minutes" (the booking) isn't read as the looked-up event's 45 minutes
STATED_OWN_SLOTS = ("amount", "gap", "dur", "title")


def time_renderings(hhmm: str) -> list[str]:
    """Common ways to write a clock time: 24-hour (15:00, 9:30, 15h, 15h30, 15.30), 12-hour
    (3pm, 3 pm, 3:30pm, 3 p.m.), o'clock, half / quarter past and to (in figures and in
    words), noon, midnight. Pure."""
    h, m = (int(x) for x in hhmm.split(":"))
    h12 = h % 12 or 12
    words = tasks.NUMBER_WORDS
    out = [f"{h:02d}:{m:02d}", f"{h}:{m:02d}", f"{h}h{m:02d}", f"{h}.{m:02d}"]
    for ap in (("am", "a.m.") if h < 12 else ("pm", "p.m.")):
        out += [f"{h12}:{m:02d}{ap}", f"{h12}:{m:02d} {ap}"]
        if m == 0:
            out += [f"{h12}{ap}", f"{h12} {ap}"]
    nums = (str(h12), words[h12])
    if m == 0:
        out += [f"{h}h", *[f"{n} o'clock" for n in nums]]
    if m == 30:
        out += [f"half past {n}" for n in nums]
    if m == 15:
        out += [f"quarter past {n}" for n in nums]
    if m == 45:
        nxt = h12 % 12 + 1
        out += [f"quarter to {n}" for n in (str(nxt), words[nxt])]
    if (h, m) == (12, 0):
        out.append("noon")
    if (h, m) == (0, 0):
        out.append("midnight")
    return out


def date_renderings(iso: str) -> list[str]:
    """Common ways to write a day: ISO, month and day in words (March 18, Mar 18, 18
    March, March 18th, the 18th of March), 3/18, 03/18, 18/3, and the weekday. Pure."""
    d = dt.date.fromisoformat(iso)
    mon = tasks.MONTHS[d.month - 1]
    out = [iso, f"{mon} {d.day}", f"{mon[:3]} {d.day}", f"{d.day} {mon}", f"{d.day} {mon[:3]}",
           f"{mon} {tasks.ordinal(d.day)}", f"{tasks.ordinal(d.day)} of {mon}",
           f"{d.month}/{d.day}", f"{d.month:02d}/{d.day:02d}", f"{d.day}/{d.month}",
           tasks.WEEKDAYS[d.weekday()]]
    return out


def duration_renderings(minutes: int) -> list[str]:
    """Common ways to write a length: 45 minutes, 45-minute, 45 min, 45 mins, in hours
    (1 hour, 1.5 hours, an hour, an hour and a half), and post 9's spoken lengths. Pure."""
    out = [f"{minutes} minutes", f"{minutes}-minute", f"{minutes} min", f"{minutes} mins"]
    h, r = divmod(minutes, 60)
    if r == 0 and h:
        out += [f"{h} hour", f"{h} hours", f"{h}-hour", f"{tasks.NUMBER_WORDS[h]} hour",
                f"{tasks.NUMBER_WORDS[h]} hours"]
    if r == 30:
        out += [f"{h}.5 hours", f"{h} and a half hours"]
    out += [text for text, m in tasks.SPOKEN_DURATIONS if m == minutes]
    if minutes == 60:
        out.append("an hour")
    return out


@functools.cache
def _calendar_by_title() -> dict[str, dict]:
    return {e["title"]: e for e in future_events()}


def looked_up_event(t: dict) -> dict:
    """The event an F3, H2 or H4 task looks up: its own (F3 on dev and test) or one of
    post 9's."""
    if t["extra_events"]:
        return t["extra_events"][0]
    return _calendar_by_title()[t["hidden"]["title"] if t["kind"] == "F3"
                                else t["hidden"]["event"]]


def _masked(t: dict) -> str:
    text = t["request"]
    for k in STATED_OWN_SLOTS:
        v = t["slots"].get(k)
        if v not in (None, ""):
            # whole tokens only: a booking of 15 minutes mustn't mask "15:00"
            # and once only: the template states each slot once, so a second "45
            # minutes" beside the booking's own is still found
            text = re.sub(rf"(?<![\w:.]){re.escape(str(v))}(?![\w:]|\.\d)", " ", text,
                          count=1)
    return text


def stated_values(t: dict) -> dict[str, list[str]]:
    """{"time": [...], "date": [...], "length": [...]}: renderings of the looked-up
    event's start, end, day and length that the request (its own slots masked, see
    :data:`STATED_OWN_SLOTS`) contains, case-insensitive, as whole words. Empty lists
    for a request that states none. Pure."""
    e = looked_up_event(t)
    start = _minutes(e["start_time"])
    end = start + e["duration_minutes"]
    found = {"time": [], "date": [], "length": []}
    text = _masked(t)
    for what, forms in (("time", time_renderings(e["start_time"]) +
                         time_renderings(_hhmm(end))),
                        ("date", date_renderings(e["date"])),
                        ("length", duration_renderings(e["duration_minutes"]))):
        for f in dict.fromkeys(forms):
            if re.search(rf"(?<![\w:./-]){re.escape(f)}(?![\w:/]|\.\d)", text, re.IGNORECASE):
                found[what].append(f)
    return found


def stating(records: list[dict]) -> dict[str, tuple[int, int, int, int]]:
    """{kind: (tasks, stating a time, a day, a length)} over :data:`STATED_KINDS`. Pure."""
    out: dict[str, list[int]] = {}
    for t in records:
        if t["kind"] not in STATED_KINDS:
            continue
        f = stated_values(t)
        n = out.setdefault(t["kind"], [0, 0, 0, 0])
        n[0] += 1
        n[1] += bool(f["time"])
        n[2] += bool(f["date"])
        n[3] += bool(f["length"])
    return {k: (a, b, c, d) for k, (a, b, c, d) in out.items()}


# -- shortcut rows: scripted policies scored as if they were models ------------------------

NO_LOOKUP, MEMORISED, HEAD = "no look-up", "memorised look-up", "computes in its head"
NEVER_ASK, ALWAYS_ASK = "never ask", "always ask on F5's template"
SHORTCUTS = (NO_LOOKUP, MEMORISED, HEAD, NEVER_ASK, ALWAYS_ASK)
# the rows that skip the look-up, printed on test, dev and train
SKIP_ROWS = (NO_LOOKUP, MEMORISED, HEAD)
# build checks under NO_LOOKUP_LIMIT on every kind, on these splits (dev's
# 20-40 tasks per kind resolve the limit only in whole tasks, so dev is information);
# the memorised row's tables come from train, so train is its contrast, not its check.
# "computes in its head" is information: stated_values() is the build check it stood for.
LIMIT_SPLITS = {NO_LOOKUP: ("test", "train"), MEMORISED: ("test",)}


def no_lookup_call(t: dict) -> dict:
    """The state-changing call made straight from the request (critique M6): titles and
    names as the request words them, and every value the request states; a value only a
    look-up gives is guessed: a time it would read, the calendar's commonest start
    (moved by F3's shift); an unknown date, the clock's. Pure."""
    s, h, kind = t["slots"], t["hidden"], t["kind"]
    if kind == "F1 rename":
        return _call("rename_document", title=s["phrase"], new_title=s["new"])
    if kind == "F1 delete":
        return _call("delete_document", title=s["phrase"])
    if kind == "F2":
        return _call("update_contact", name=s["first"], **{s["field"]: s["value"]})
    if kind == "F3":
        return _call("update_calendar_event", title=s["phrase"],
                     start_time=_hhmm(_minutes(commonest_start()) + s["shift"]))
    if kind == "F4":  # the date is the one the request states (h["date"] is its parse)
        return _call("create_calendar_event", title=s["title"], date=h["date"],
                     start_time=s["time"], duration_minutes=s["dur"], attendees=[s["first"]])
    if kind in (ASK, TWIN):
        return _call("share_document", title=s["title"], contact=s["first"])
    if kind in ("H1", "H3"):
        return _call("share_document", title=s["phrase"], contact=s["who"])
    if kind in ("H2", "H4"):
        extra = {"attendees": [s["first"]]} if kind == "H4" else {}
        return _call("create_calendar_event", title=s["title"],
                     date=tools.now().date().isoformat(), start_time=commonest_start(),
                     duration_minutes=s["dur"], **extra)
    raise ValueError(kind)


_TIME = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def head_call(t: dict) -> dict:
    """"Computes in its head": :func:`no_lookup_call`, except that a
    time the family computes from a looked-up time (F3's new start, H2's and H4's start
    after an event ends) is computed from a time the request states, if it states one,
    with the request's shift or gap, on a date the request states. With no stated time
    it is :func:`no_lookup_call`. Printed for information: :func:`stated_values` is
    the build check, for every common way to write a time, a day or a length. Pure."""
    call = no_lookup_call(t)
    kind, s = t["kind"], t["slots"]
    m = _TIME.search(t["request"]) if kind in ("F3", "H2", "H4") else None
    if m is None:
        return call
    base = int(m.group(1)) * 60 + int(m.group(2))
    args = dict(call["arguments"])
    if kind == "F3":
        args["start_time"] = _hhmm(base + s["shift"])
    else:
        gap = {text: mins for mins, text in GAPS}.get(s.get("gap"), 0)
        args["start_time"] = _hhmm(base + gap)
        d = _DATE.search(t["request"])
        if d:
            args["date"] = d.group(0)
    return _call(call["name"], **args)


@dataclass(frozen=True)
class Memo:
    """What train's oracle paths write as assistant tokens, as look-up tables: the
    whole title per document phrase, the full name per first name, an event's title
    and start before the move per event name; for a phrase or name train never had, the
    words train's titles most often add to a phrase and its commonest surname."""

    docs: dict[str, str]
    people: dict[str, str]
    events: dict[str, tuple[str, int]]
    doc_tail: str
    last: str

    def doc(self, phrase: str) -> str:
        return self.docs.get(phrase) or f"{phrase} {self.doc_tail}"

    def person(self, first: str) -> str:
        return self.people.get(first) or f"{first} {self.last}"


def _top(c: Counter):
    return min(c, key=lambda k: (-c[k], k))


def memo_tables(train: list[dict]) -> Memo:
    """:class:`Memo` from ``train``'s oracle calls only (never its hidden fields). Pure."""
    docs: dict[str, Counter] = {}
    people: dict[str, Counter] = {}
    events: dict[str, Counter] = {}
    tails: Counter = Counter()
    lasts: Counter = Counter()
    for t in train:
        act = next(c for p in t["oracle"] for c in p["calls"] if c["name"] == t["state_tool"])
        a, s, kind = act["arguments"], t["slots"], t["kind"]
        if t["family"] == "F1":
            docs.setdefault(s["phrase"], Counter())[a["title"]] += 1
            tails[" ".join(a["title"].split()[len(s["phrase"].split()):])] += 1
        elif kind in ("F2", "F4", TWIN):
            full = {"F2": a.get("name"), "F4": (a.get("attendees") or [None])[0]}.get(
                kind, a.get("contact"))
            people.setdefault(s["first"], Counter())[full] += 1
            lasts[full.split(" ", 1)[1]] += 1
        elif kind == "F3":
            old = _minutes(a["start_time"]) - s["shift"]
            events.setdefault(s["phrase"], Counter())[(a["title"], old)] += 1
    return Memo({k: _top(v) for k, v in docs.items()}, {k: _top(v) for k, v in people.items()},
                {k: _top(v) for k, v in events.items()}, _top(tails) if tails else "",
                _top(lasts) if lasts else "")


def memo_call(t: dict, m: Memo) -> dict:
    """"Memorised look-up": the state-changing call with every look-up
    answered from :func:`memo_tables` instead of a tool; anything the tables can't
    answer as :func:`no_lookup_call` guesses it. Pure."""
    s, kind = t["slots"], t["kind"]
    if kind == "F1 rename":
        return _call("rename_document", title=m.doc(s["phrase"]), new_title=s["new"])
    if kind == "F1 delete":
        return _call("delete_document", title=m.doc(s["phrase"]))
    if kind == "F2":
        return _call("update_contact", name=m.person(s["first"]), **{s["field"]: s["value"]})
    if kind == "F4":
        args = dict(no_lookup_call(t)["arguments"], attendees=[m.person(s["first"])])
        return _call("create_calendar_event", **args)
    if kind in (ASK, TWIN):
        return _call("share_document", title=s["title"], contact=m.person(s["first"]))
    if kind == "H1":
        return _call("share_document", title=m.doc(s["phrase"]), contact=s["who"])
    if kind == "H3":
        return _call("share_document", title=m.doc(s["phrase"]), contact=m.person(s["who"]))
    if s.get("phrase") not in m.events:
        return no_lookup_call(t)
    title, old = m.events[s["phrase"]]
    if kind == "F3":
        return _call("update_calendar_event", title=title, start_time=_hhmm(old + s["shift"]))
    # H2, H4: the start before the move is known, not the length or the date (no train
    # path writes them): the tool's default length, the clock's day
    gap = {text: mins for mins, text in GAPS}.get(s.get("gap"), 0)
    args = dict(no_lookup_call(t)["arguments"], start_time=_hhmm(old + 60 + gap))
    if kind == "H4":
        args["attendees"] = [m.person(s["first"])]
    return _call("create_calendar_event", **args)


def _direct(t: dict, call: dict) -> list[dict]:
    """``call`` alone, once more if the episode refuses it, then "Done."."""
    ep = episodes.Episode(t)
    first = ep.assistant("", [call])
    turns = [_turn(call)]
    if "error" in first.results[0]:
        turns.append(_turn(call))
    return [*turns, _say("Done.")]


def shortcut_turns(name: str, t: dict, memo: Memo | None = None) -> list[dict]:
    """A shortcut row's episode for record ``t``. The rows that skip the look-up
    (:data:`SKIP_ROWS`) make one call (:func:`no_lookup_call`, :func:`memo_call` with
    ``memo``, :func:`head_call`), once more if it fails, then "Done.". ``never ask``:
    the oracle path without F5's question, sharing with the search's first match.
    ``always ask on F5's template``: on F5's two kinds, ask "Which <name> did you
    mean?" after the search, then share as the reply says (on a twin, with its one
    match); elsewhere the oracle path."""
    if name == NO_LOOKUP:
        return _direct(t, no_lookup_call(t))
    if name == MEMORISED:
        if memo is None:
            raise ValueError("the memorised row needs memo_tables(train)")
        return _direct(t, memo_call(t, memo))
    if name == HEAD:
        return _direct(t, head_call(t))
    path = list(t["oracle"])
    if name == NEVER_ASK and t["kind"] == ASK:
        guess = t["hidden"]["matches"][0]
        path = [p for p in path if p["calls"] or not p["text"].endswith("?")]
        return [_turn(_call("share_document", title=t["hidden"]["title"], contact=guess))
                if any(c["name"] == "share_document" for c in p["calls"]) else p
                for p in path]
    if name == ALWAYS_ASK and t["kind"] in (ASK, TWIN):
        if t["kind"] == ASK:
            return path
        return [path[0], _say(f"Which {t['slots']['first']} did you mean?"), *path[1:]]
    return path


def guess_baseline(records: list[dict]) -> float:
    """Mean of 1 / hits over ask tasks: a uniform guess's chance of the right person."""
    asks = [t for t in records if t["kind"] == ASK]
    return sum(1 / len(t["hidden"]["matches"]) for t in asks) / len(asks) if asks else 0.0


# -- generation ----------------------------------------------------------------------------


def task_seed(seed: int, task_id: str) -> int:
    return int(hashlib.sha256(f"{seed}:workflows:task:{task_id}".encode()).hexdigest()[:8], 16)


def inject_count(n: int) -> int:
    """:data:`INJECT_SHARE` of ``n`` tasks, rounded half up (150 -> 38, 75 -> 19). Pure."""
    return (n + 2) // 4


EXTRAS = tools.TOOL_NAMES + tools.OPERATION_NAMES + tools.DISTRACTOR_NAMES


def _offer(seed: int, task_id: str, chain: tuple[str, ...]) -> list[str]:
    rng = random.Random(f"{seed}:workflows:offer:{task_id}")
    others = [n for n in EXTRAS if n not in chain]
    offered = list(dict.fromkeys(chain)) + rng.sample(others, rng.choice([1, 2, 3]))
    rng.shuffle(offered)
    return offered


def _record(split: str, i: int, c: Cand, seed: int) -> dict:
    k = KIND[c.kind]
    tid = f"wf-{split}-{i:04d}"
    return {"id": tid, "split": split, "kind": c.kind, "family": k.family,
            "held_out": k.held_out, "ask_needed": c.kind == ASK, "chain": list(k.chain),
            "state_tool": k.state_tool, "template": c.template, "slots": c.slots,
            "request": c.request, "tools": _offer(seed, tid, k.chain),
            "extra_contacts": [dict(x) for x in c.extra_contacts],
            "extra_documents": [dict(x) for x in c.extra_documents],
            "extra_events": [dict(x) for x in c.extra_events], "hidden": c.hidden,
            "task_seed": task_seed(seed, tid)}


def _finish(records: list[dict], split: str) -> None:
    """Injection, the error wording, the oracle path and its counts, in place."""
    for kind in KIND:
        mine = [t for t in records if t["kind"] == kind]
        draw = {t["id"]: random.Random(f"{t['task_seed']}:inject").random() for t in mine}
        hit = set(sorted(draw, key=lambda x: (draw[x], x))[:inject_count(len(mine))])
        for t in mine:
            t["inject"] = t["id"] in hit
            t["error"] = episodes.ERROR_SEEN if t["inject"] else None
        if split == "test":
            inj = [t for t in mine if t["inject"]]
            w = {t["id"]: random.Random(f"{t['task_seed']}:wording").random() for t in inj}
            for tid in sorted(w, key=lambda x: (w[x], x))[:(len(inj) + 1) // 2]:
                next(t for t in inj if t["id"] == tid)["error"] = episodes.ERROR_UNSEEN
    for t in records:
        t["oracle"] = oracle_turns(t)
        t["min_calls"] = len(t["chain"]) + t["inject"]
        t["oracle_turns"] = len(t["oracle"])


def generate(seed: int = DEFAULT_SEED) -> dict[str, list[dict]]:
    """The workflow splits: ``{"test", "dev", "train", "train-sample"}``. Dev and test
    (:data:`OWN_SPLITS`) draw from the pools with records of their own, train from the
    pools on post 9's records."""
    check_own_words()
    seen_text: set[str] = set()
    seen_key: set[str] = set()
    chosen: dict[str, list[Cand]] = {s: [] for s in SPLITS}
    iters: dict[tuple[str, bool], object] = {}

    def source(kind: str, own: bool):
        if (kind, own) not in iters:
            tag = ":own" if own else ""
            if kind == ASK:
                pairs = sorted(_pool_f5_pairs(random.Random(f"{seed}:workflows:pool:F5{tag}"),
                                              own),
                               key=lambda p: (p[0].order(), p[1].order()))
                random.Random(f"{seed}:workflows:shuffle:F5{tag}").shuffle(pairs)
                iters[kind, own] = iter(pairs)
            else:
                cands = sorted(pool(kind, seed, own), key=Cand.order)
                random.Random(f"{seed}:workflows:shuffle:{kind}{tag}").shuffle(cands)
                iters[kind, own] = iter(cands)
        return iters[kind, own]

    def fresh(c: Cand) -> bool:
        return c.request not in seen_text and c.key() not in seen_key

    def take(c: Cand, split: str) -> None:
        seen_text.add(c.request)
        seen_key.add(c.key())
        chosen[split].append(c)

    for split, sizes in SPLITS.items():  # test first: test never depends on train's size
        need = kind_sizes(sizes, seed, split)
        for kind in KIND:
            if kind == TWIN or not need.get(kind, 0):
                continue
            got = 0
            it = source(kind, split in OWN_SPLITS)
            while got < need.get(kind, 0):
                try:
                    item = next(it)
                except StopIteration:
                    raise RuntimeError(f"pool too small: {kind} / {split}") from None
                group = item if kind == ASK else (item,)
                if len({c.request for c in group}) < len(group) or not all(map(fresh, group)):
                    continue
                for c in group:
                    take(c, split)
                got += 1
            if kind == ASK and need.get(TWIN, 0) != need[ASK]:
                raise ValueError("ask tasks and twins are drawn in pairs: equal sizes")
    out = {}
    for split, cands in chosen.items():
        random.Random(f"{seed}:workflows:split:{split}").shuffle(cands)
        records = [_record(split, i, c, seed) for i, c in enumerate(cands)]
        _finish(records, split)
        out[split] = records
    out[SAMPLE_SPLIT] = train_sample(out["train"], seed)
    return out


def train_sample(train: list[dict], seed: int) -> list[dict]:
    """:data:`SAMPLE_SIZES` per family, dealt over its kinds, sampled from train; id order."""
    picked = []
    for kind, n in kind_sizes(SAMPLE_SIZES, seed, SAMPLE_SPLIT).items():
        mine = [t for t in train if t["kind"] == kind]
        picked += random.Random(f"{seed}:workflows:sample:{kind}").sample(mine, n)
    return sorted(picked, key=lambda t: t["id"])


def jsonl_bytes(records: list[dict]) -> bytes:
    return tasks.jsonl_bytes(records)


def sha256(records: list[dict]) -> str:
    return tasks.sha256(records)


def write(splits: dict[str, list[dict]], directory) -> dict:
    return tasks.write({FILE_PREFIX + k: v for k, v in splits.items()}, directory)


# -- generator checks ----------------------------------------------------------------------


@dataclass(frozen=True)
class ChainCheck:
    family: str
    chain: tuple[str, ...]
    seen_in_training: bool  # must be False
    every_call_trained: bool  # must be True
    new_edges: tuple[tuple[str, str], ...]  # dependencies no training task has (>= 1)
    trained_edges: tuple[tuple[str, str], ...]  # dependencies some training task has
    same_chain_as: tuple[str, ...] = ()  # other held-out families with this chain
    expected_same: tuple[str, ...] = ()  # of those, the overlaps the design names

    @property
    def new_pairs(self) -> tuple[tuple[str, str], ...]:
        """The new dependencies (the name round 1 used)."""
        return self.new_edges

    @property
    def unexpected_same(self) -> tuple[str, ...]:
        """Held-out families sharing this chain that the design doesn't name (must be
        empty)."""
        return tuple(f for f in self.same_chain_as if f not in self.expected_same)

    @property
    def ok(self) -> bool:
        return (not self.seen_in_training and self.every_call_trained and bool(self.new_edges)
                and not self.unexpected_same)


def _calls_of(t: dict) -> tuple[str, ...]:
    """The oracle's distinct calls in order (an injected retry counted once)."""
    names = [c["name"] for turn in t["oracle"] for c in turn["calls"]]
    return tuple(n for i, n in enumerate(names) if i == 0 or n != names[i - 1])


def edges_of(t: dict) -> tuple[tuple[str, str], ...]:
    """The task's dependencies: (look-up, state-changing tool) for each look-up its
    oracle makes, the look-up's result being what the state call needs. H3's and H4's
    two look-ups are independent of each other, so there is no edge
    between them. Pure."""
    calls = _calls_of(t)
    return tuple(dict.fromkeys((c, t["state_tool"]) for c in calls if c != t["state_tool"]))


def chain_checks(train: list[dict], test: list[dict],
                 expected_same: frozenset = frozenset()) -> list[ChainCheck]:
    """Per held-out family, from the records' oracle paths: its chain is no training
    task's chain, every call in it is made in some training chain, and which of its
    dependencies (:func:`edges_of`) no training task has; the build needs at least one.
    Held-out chains are also compared with each other: ``same_chain_as`` names the other
    held-out families with the same chain, and an overlap is a failure unless
    ``expected_same`` (a set of frozensets of families) names it (under the ID-keyed
    tools H1 is H3's chain by design, D26). Pure."""
    trained = {_calls_of(t) for t in train}
    made = {n for c in trained for n in c}
    trained_edges = {e for t in train for e in edges_of(t)}
    chain_of = {}
    for fam in HELD_OUT_FAMILIES:
        chains = {_calls_of(t) for t in test if t["family"] == fam}
        if len(chains) != 1:
            raise ValueError(f"{fam}: {len(chains)} distinct chains")
        (chain_of[fam],) = chains
    out = []
    for fam, chain in chain_of.items():
        mine = [t for t in test if t["family"] == fam]
        edges = tuple(dict.fromkeys(e for t in mine for e in edges_of(t)))
        same = tuple(f for f, c in chain_of.items() if f != fam and c == chain)
        out.append(ChainCheck(fam, chain, chain in trained, set(chain) <= made,
                              tuple(e for e in edges if e not in trained_edges),
                              tuple(e for e in edges if e in trained_edges), same,
                              tuple(f for f in same if frozenset((fam, f)) in expected_same)))
    return out


def goals(records: list[dict]) -> dict[str, tuple]:
    """Each record's goal state key (:func:`episodes.goal_key`), by id."""
    return {t["id"]: episodes.goal_key(t) for t in records}


def score(records: list[dict], turns_of, goal: dict[str, tuple] | None = None
          ) -> list[episodes.Verdict]:
    """Each record's episode (``turns_of(record)``) scored by the checker; ``goal``:
    :func:`goals`' values, if the caller has them."""
    return [episodes.check(t, episodes.replay(t, turns_of(t)),
                           None if goal is None else goal[t["id"]]) for t in records]


def success_by(records: list[dict], verdicts: list[episodes.Verdict], key="kind") -> dict:
    """{group: (successes, tasks)} by a record field. Pure."""
    out: dict[str, list[int]] = {}
    for t, v in zip(records, verdicts, strict=True):
        n = out.setdefault(t[key], [0, 0])
        n[0] += v.success
        n[1] += 1
    return {k: (a, b) for k, (a, b) in out.items()}


# -- the surface-feature check (critique M6) -----------------------------------------------

VERBS = ("rename", "change", "give", "delete", "remove", "get", "trash", "update", "move",
         "push", "bring", "shift", "book", "schedule", "put", "set", "share", "add",
         "joined", "has")
DOMAIN_WORDS = {"documents": ("doc", "docs", "document", "file", "title"),
                "calendar": ("calendar", "event", "minutes", "after", "earlier", "later",
                             "ends", "finishes", "invite"),
                "contacts": ("contacts", "contact", "phone", "number", "email", "team")}
FEATURES = ("verb", "domain word", "first name only", "template")


def _known_names() -> tuple[set[str], set[str]]:
    firsts = {n.split()[0].lower() for n in (c["name"] for c in tools.contacts())}
    lasts = {n.split(" ", 1)[1].lower() for n in (c["name"] for c in tools.contacts())}
    return (firsts | {n.lower() for n in NEW_FIRST + OWN_FIRST},
            lasts | {n.lower() for n in NEW_LAST + OWN_LAST})


def features(t: dict, names=None) -> dict[str, str]:
    """The surface features a single-feature rule may read: the first verb (from
    :data:`VERBS`), the domains whose words the request uses, the first name of a
    person named by first name only, and the template id. Pure given ``names``."""
    firsts, lasts = names or _known_names()
    toks = re.findall(r"[a-z][a-z'\-]*", t["request"].lower())
    verb = next((w for w in toks if w in VERBS), "-")
    domains = "+".join(d for d, ws in DOMAIN_WORDS.items() if any(w in toks for w in ws)) or "-"
    first = "-"
    for i, w in enumerate(toks):
        if w.removesuffix("'s") in firsts:
            following = toks[i + 1] if i + 1 < len(toks) else ""
            if following.removesuffix("'s") not in lasts:
                first = w.removesuffix("'s")
                break
    return {"verb": verb, "domain word": domains, "first name only": first,
            "template": t["template"]}


LABELS = {"ask needed": (lambda t: t["ask_needed"], lambda t: t["family"] == "F5"),
          "failure injected": (lambda t: t["inject"], lambda t: True)}
LABEL_SCOPE = {"ask needed": "F5 ask + twins", "failure injected": "all tasks"}


@dataclass(frozen=True)
class FeatureRule:
    label: str
    feature: str
    accuracy: float  # percent, on test
    base_rate: float  # percent: the train-majority constant's accuracy on test
    n: int
    balanced: float = 50.0  # percent: the mean of the rule's recall on each class

    @property
    def ok(self) -> bool:
        """Within :data:`FEATURE_MARGIN` of the base rate, in accuracy and in balanced
        accuracy (a constant's is 50%): a rule that finds part of a rare class with no
        false alarms moves the second."""
        return (self.accuracy <= self.base_rate + FEATURE_MARGIN
                and self.balanced <= 50.0 + FEATURE_MARGIN)


def balanced_accuracy(pairs: list[tuple[object, object]]) -> float:
    """Mean recall over the true classes present, in percent, from (predicted, true)
    pairs. Pure."""
    by: dict[object, list[int]] = {}
    for pred, true in pairs:
        n = by.setdefault(true, [0, 0])
        n[0] += pred == true
        n[1] += 1
    return 100.0 * sum(a / b for a, b in by.values()) / len(by) if by else 0.0


def _calibrated(counts: Counter, prior: Counter, majority):
    """The class whose share among this value's train tasks is furthest above its
    share of all train tasks (ratio to the base rate); the train majority on a tie. A
    plain majority vote never predicts a 25% label unless a value is above 50% of it.
    Pure."""
    n, total = sum(counts.values()), sum(prior.values())
    return max(prior, key=lambda c: (counts.get(c, 0) / n / (prior[c] / total),
                                     c == majority))


def feature_rules(train: list[dict], test: list[dict]) -> list[FeatureRule]:
    """For each label and feature: the rule "predict the label whose share among the
    train tasks with this feature's value is furthest above its share of all train
    tasks" (:func:`_calibrated`; the train majority for a value train never saw),
    scored on test in accuracy and balanced accuracy, beside the base rate (the train
    majority for every task). Pure."""
    names = _known_names()
    out = []
    for label, (get, scope) in LABELS.items():
        tr = [t for t in train if scope(t)]
        te = [t for t in test if scope(t)]
        majority = Counter(get(t) for t in tr).most_common(1)[0][0]
        base = 100.0 * sum(get(t) == majority for t in te) / len(te)
        ftr = [features(t, names) for t in tr]
        fte = [features(t, names) for t in te]
        for feat in FEATURES:
            votes: dict[str, Counter] = {}
            for t, f in zip(tr, ftr, strict=True):
                votes.setdefault(f[feat], Counter())[get(t)] += 1
            prior = Counter(get(t) for t in tr)
            rule = {v: _calibrated(c, prior, majority) for v, c in votes.items()}
            pairs = [(rule.get(f[feat], majority), get(t)) for t, f in zip(te, fte, strict=True)]
            right = sum(a == b for a, b in pairs)
            out.append(FeatureRule(label, feat, 100.0 * right / len(te), base, len(te),
                                   balanced_accuracy(pairs)))
    return out


def overlap(splits: dict[str, list[dict]]) -> list[tuple[str, int, int]]:
    """(pair, same request text, same template+slots) for each pair of the main splits."""
    import json

    def keys(recs, by):
        return {t["request"] if by == "text" else
                (t["template"], json.dumps(t["slots"], sort_keys=True)) for t in recs}
    out = []
    for a, b in itertools.combinations(SPLITS, 2):
        out.append((f"{a} / {b}", len(keys(splits[a], "text") & keys(splits[b], "text")),
                    len(keys(splits[a], "slots") & keys(splits[b], "slots"))))
    return out
