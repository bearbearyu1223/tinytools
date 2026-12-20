"""Post 11's ID-keyed kill-test tasks (T2b): K0's two-call families with the action tools
taking an id that only the search returns (:mod:`tinytools.idtools`).

**One variable against K0: the tools.** Each task here is one of K0's dev tasks
(:func:`workflows.generate`'s ``dev`` split, records of its own) with the same request,
the same offered tool names, the same system prompt and the same own records; what
changes is that the tools are :mod:`tinytools.idtools`' set and every record in the
task's world gets a random id (:func:`idtools.assign_ids`, seeded per task by
:func:`id_seed`). K0's five training families, the same ten dev tasks each
(:func:`select` is :func:`milestone11.k0_tasks`' rule):

    F1 rename   search_documents -> rename_document(id, new_title)
    F1 delete   search_documents -> delete_document(id)
    F2          search_contacts -> update_contact(id, <field>)
    F3          get_calendar_event -> update_calendar_event(id, start_time)
    F4          search_contacts -> create_calendar_event(..., attendee_ids=[id])
    F5 ask      search_contacts (2-3 hits) -> question -> share_document(title, contact_id)
    F5 twin     search_contacts (1 hit) -> share_document(title, contact_id)

F5's ``share_document`` takes the document by its title on purpose (documents -> share is
post 11's held-out dependency; :mod:`tinytools.idtools`). The simulated user's reply and
the question rule are K0's: after the reply, the chosen contact's id is still only in the
earlier search result.

**The held-out kinds under ID keys** (D26 (a), decided 2026-12-11; :data:`HELD_KINDS`):
:func:`convert` converts test's H1-H4 at load time (the test split's file and hash don't
change), each as the ID-keyed tools force it:

    H1  search_documents + search_contacts -> share_document(title, contact_id)
    H2  get_calendar_event -> create_calendar_event (no attendee, no id needed)
    H3  search_documents + search_contacts -> share_document(title, contact_id)
    H4  get_calendar_event + search_contacts -> create_calendar_event(attendee_ids=[id])

H2, H3 and H4 keep their chains (H3's contact id comes from the search it already makes;
H4's attendee is given by id as F4 trains). **H1 can't keep its chain**: a share needs
the person's id and only ``search_contacts`` returns it, so H1 becomes H3's chain on a
workspace contact named in full (one hit for the full name on all 150 test tasks;
``tests/test_idtasks_heldout.py`` checks it).
It keeps its task ids and its kind name ("H1"); its record gains ``label``
:data:`H1_LABEL`, its chain the contact search (looked up by the full name the request
gives, in the same turn as the document search, as H3's), and ``search_contacts`` is
added to its offered tools when it wasn't there (at a position drawn per task,
:func:`offered_with`). So documents -> share is held out only beside a contact look-up
(H1 = H3's chain: :func:`workflows.chain_checks` names it). ``hidden["id"]`` is the
contact's id on H1, H3 and H4 and ``None`` on H2.

**Injected failures are K0's** (the same tasks, wording and rule): on a task with
``inject``, the first call to the workflow's state-changing tool (``state_tool``),
whatever its arguments, returns the task's error and changes nothing
(:class:`episodes.Episode`). The ID-keyed act tools keep their names, so the rule fires on
the same call as in K0: the first attempt at the act, here written with an id. The rule
lives in the episode, not in the tools, and is unchanged.

**The oracle** (:func:`oracle_turns`): the search as K0's oracle writes it, F5's question
on an ask task, the act call with the target's id in this world (twice on an injected
task: the retry, as K0's oracle), and a final message.
The episode checker (:func:`episodes.check`) scores it as it scores K0: success is the
final state equal to the oracle's (ids aside, so the right record must change, by the
right value, and nothing else; F4's attendee is compared by the full name its id
resolves to), a final message before the caps, and F5's asking rules.

**Build checks** (:func:`id_checks`): no request contains its target's id or that id's
digits; every task's world has its own ids; no fixed record keeps one id across tasks.
The repeated-target count (two tasks whose targets share an id by chance) is printed
for information.

**Generator checks under ID keys** (:func:`generator_checks`): train's training kinds
and all of test (H1-H4 too) converted the same way, then post 11's checks: the held-out
chains as played (:func:`workflows.chain_checks` on converted H1-H4; H1 = H3's chain is
the named overlap, :data:`EXPECTED_SAME`) are no training chain and their new
dependencies no training task has; the no-look-up row (the act call straight from the
request, a name or phrase where an id goes) and the memorised look-up (the ids train's
oracle calls wrote, per phrase or first name) at most
:data:`workflows.NO_LOOKUP_LIMIT` % of any kind, on :data:`workflows.LIMIT_SPLITS`.

**How the model used the observation** (:func:`act_use`), per episode, from the first
attempt at the act call: whether the episode's first call was the search; whether the
act call's id (F4: every attendee id) had been shown in an earlier turn's tool result (as the model saw it,
capped at :data:`eprun.OBS_CAP` hits) and was the target's, was shown but belongs to
another record, was never shown (invented), or was missing.

**After a result** (:func:`moves`, :func:`move_counts`): the first generated turn, the turn
after the first look-up's result, the turn after the first answered question, and repeated
look-ups; a look-up is one of :data:`LOOKUPS` by exact name (an invented
``search_document`` is another call). Tested in ``tests/test_after_result.py``.

Pure apart from generating the dev split; tested in ``tests/test_idtasks.py``.
"""

from __future__ import annotations

import copy
import json
import random
import re
from collections import Counter
from dataclasses import dataclass

from . import episodes as E
from . import eprun as R
from . import idtools
from . import workflows as wf

FAMILIES = wf.TRAIN_FAMILIES
KINDS = tuple(k.name for f in FAMILIES for k in wf.kinds_of(f))
HELD_KINDS = tuple(k.name for f in wf.HELD_OUT_FAMILIES for k in wf.kinds_of(f))
CONVERTIBLE = KINDS + HELD_KINDS
H1_LABEL = "documents -> share, workspace contact"  # D26 (a): plan §3e's H1 row
H1_CHAIN = ("search_documents", "search_contacts", "share_document")  # H3's chain
EXPECTED_SAME = frozenset({frozenset({"H1", "H3"})})  # D26 (a): H1 is H3's chain
PER_FAMILY = 10  # K0's

# act_use's categories (one per episode)
NO_ACT = "no act call"
NO_ID = "act call without an id"
SHOWN_RIGHT = "id shown earlier, the target's"
SHOWN_WRONG = "id shown earlier, another record's"
INVENTED = "id never shown (invented)"
ACT_USES = (SHOWN_RIGHT, SHOWN_WRONG, INVENTED, NO_ID, NO_ACT)  # the training kinds'
NO_ID_NEEDED = "act call, no id needed (H2)"  # H2's act call addresses no record
ALL_ACT_USES = ACT_USES + (NO_ID_NEEDED,)


def id_seed(seed: int, task_id: str) -> str:
    """The string a task's world ids are drawn with. Pure."""
    return f"{seed}:idkeyed:ids:{task_id}"


def target(t: dict, state) -> dict:
    """The record the task changes, found in ``state`` by what the generator hid (the
    document's whole title, the contact's full name, the event's title and day)."""
    h = t["hidden"]
    if t["kind"] in ("F1 rename", "F1 delete"):
        hits = [d for d in state.documents if d["title"] == h["title"]]
    elif t["kind"] in ("F2", "F4", wf.ASK, wf.TWIN, "H1", "H3", "H4"):
        hits = [c for c in state.contacts if c["name"] == h["contact"]]
    elif t["kind"] == "F3":
        hits = [e for e in state.calendar if e["title"] == h["title"] and e["date"] == h["date"]]
    else:  # H2 has no record to address: it creates one (needs_id)
        raise ValueError(f"not an ID-keyed kind with a target: {t['kind']}")
    if len(hits) != 1:
        raise ValueError(f"{t['id']}: {len(hits)} records match the target")
    return hits[0]


def needs_id(kind: str) -> bool:
    """The kind's act call addresses a record by id (every kind but H2). Pure."""
    return kind != "H2"


def _call(tool: str, /, **arguments) -> dict:
    return {"name": tool, "arguments": arguments}


def oracle_turns(t: dict) -> list[dict]:
    """The search (K0's oracle's own; H1's gains the contact search by the full name, in
    the same turn, as H3's), F5's question on an ask task, the act call by id (twice if
    the task injects a failure: the retry), a final message. Pure given the task's
    ``hidden["id"]``."""
    k0 = t["oracle_k0"]
    look, done = copy.deepcopy(k0[0]), k0[-1]
    if t["kind"] == "H1":
        look["calls"].append(_call("search_contacts", query=t["slots"]["who"]))
    question = [copy.deepcopy(k0[1])] if t["kind"] == wf.ASK else []
    h, i = t["hidden"], t["hidden"]["id"]
    if t["kind"] == "F1 rename":
        act = _call("rename_document", id=i, new_title=h["new_title"])
    elif t["kind"] == "F1 delete":
        act = _call("delete_document", id=i)
    elif t["kind"] == "F2":
        act = _call("update_contact", id=i, **{h["field"]: h["value"]})
    elif t["kind"] == "F3":
        act = _call("update_calendar_event", id=i, start_time=h["new_start"])
    elif t["kind"] == "F4":
        act = _call("create_calendar_event", title=h["title"], date=h["date"],
                    start_time=h["start_time"], duration_minutes=h["duration"],
                    attendee_ids=[i])
    elif t["kind"] == "H2":  # no attendee: no id
        act = _call("create_calendar_event", title=h["title"], date=h["date"],
                    start_time=h["start_time"], duration_minutes=h["duration"])
    elif t["kind"] == "H4":
        act = _call("create_calendar_event", title=h["title"], date=h["date"],
                    start_time=h["start_time"], duration_minutes=h["duration"],
                    attendee_ids=[i])
    else:  # F5 ask and twin, H1, H3: the document by title, the person by id
        act = _call("share_document", title=h["title"], contact_id=i)
    acts = [{"text": "", "calls": [copy.deepcopy(act)]} for _ in range(1 + bool(t["inject"]))]
    return [copy.deepcopy(look), *question, *acts, copy.deepcopy(done)]


def offered_with(t: dict, tool: str, seed: int = wf.DEFAULT_SEED) -> list[str]:
    """The task's offered tools with ``tool`` added (unchanged if offered), at a
    position drawn from ``Random("<seed>:idkeyed:offer:<task id>")``. Pure."""
    names = list(t["tools"])
    if tool not in names:
        pos = random.Random(f"{seed}:idkeyed:offer:{t['id']}").randrange(len(names) + 1)
        names.insert(pos, tool)
    return names


def convert(t: dict, seed: int = wf.DEFAULT_SEED, id_errors: str = "plain") -> dict:
    """A generated task ``t`` (a training kind, or a held-out kind of test: module doc)
    as an ID-keyed task: same id, request, offered names, records and hidden values,
    the same injected failure (``inject``, ``error``); the ID-keyed set, the world's ids,
    the oracle by id. ``hidden["id"]`` is the target's id in this world,
    ``hidden["old_id"]`` the one K0's world gave it (both ``None`` on H2, which needs
    no id). H1 also gets H3's chain, :data:`H1_LABEL` and ``search_contacts`` offered.
    ``id_errors``: ``"search"`` adds ``"id_errors": "search"`` (K0e's pointing
    unknown-id errors); ``"plain"`` adds nothing, so the record is K0d's."""
    if t["kind"] not in CONVERTIBLE:
        raise ValueError(f"not an ID-keyed kind: {t['kind']}")
    out = copy.deepcopy(t)
    out["oracle_k0"] = out.pop("oracle")
    out.update(tool_set=idtools.IDKEYED, id_seed=id_seed(seed, t["id"]))
    if id_errors != "plain":  # K0e; a plain record is K0d's, key for key
        if id_errors not in idtools.ID_ERRORS:
            raise ValueError(f"id_errors must be one of {idtools.ID_ERRORS}")
        out["id_errors"] = id_errors
    if t["kind"] == "H1":  # D26 (a): H3's chain on a workspace contact named in full
        out.update(chain=list(H1_CHAIN), label=H1_LABEL,
                   tools=offered_with(t, "search_contacts", seed))
    if needs_id(t["kind"]):
        old = target(t, E.initial_state(t))["id"]
        new = target(out, E.initial_state(out))["id"]
    else:
        old = new = None
    out["hidden"] = dict(out["hidden"], id=new, old_id=old)
    out["oracle"] = oracle_turns(out)
    out["min_calls"] = len(out["chain"]) + bool(out["inject"])  # the retry, as K0's
    out["oracle_turns"] = len(out["oracle"])
    return out


def heldout_tasks(test: list[dict], seed: int = wf.DEFAULT_SEED) -> list[dict]:
    """Test's H1-H4, each :func:`convert` ed (D26 (a)): the held-out set as it is
    played. Pure given the generator."""
    return [convert(t, seed) for t in test if t["held_out"]]


def heldout_ids_and_chains(test: list[dict], seed: int = wf.DEFAULT_SEED
                           ) -> tuple[frozenset, frozenset]:
    """(the held-out tasks' ids, their chains as played): what no schedule or SFT row
    may contain (the leak tests). Pure given the generator."""
    held = heldout_tasks(test, seed)
    return (frozenset(t["id"] for t in held),
            frozenset(wf._calls_of(t) for t in held))


def select(dev: list[dict], per_family: int = PER_FAMILY) -> list[dict]:
    """The first ``per_family`` dev tasks of each of :data:`FAMILIES` by id, split evenly
    over the family's kinds (:func:`milestone11.k0_tasks`' rule: K0's tasks). Pure."""
    out = []
    for fam in FAMILIES:
        kinds = wf.kinds_of(fam)
        n, extra = divmod(per_family, len(kinds))
        for i, k in enumerate(kinds):
            mine = sorted((t for t in dev if t["kind"] == k.name), key=lambda t: t["id"])
            out += mine[:n + (i < extra)]
    return out


def k0_tasks(per_family: int = PER_FAMILY, seed: int = wf.DEFAULT_SEED) -> list[dict]:
    """K0 --idkeyed's tasks: :func:`select` on the dev split, each :func:`convert` ed."""
    return [convert(t, seed) for t in select(wf.generate(seed)["dev"], per_family)]


# -- build checks ------------------------------------------------------------------------------


@dataclass(frozen=True)
class IdChecks:
    tasks: int
    leaks: int  # requests that contain the target's id or its digits (must be 0)
    distinct_worlds: int  # distinct id assignments (must equal tasks)
    fixed_records: int  # the fixed workspace's records
    constant_ids: int  # fixed records with one id in every task (must be 0)
    repeated_targets: int  # tasks whose target id is another task's target id (information)

    @property
    def ok(self) -> bool:
        return (self.leaks == 0 and self.distinct_worlds == self.tasks
                and (self.tasks < 2 or self.constant_ids == 0))


def id_checks(records: list[dict]) -> IdChecks:
    """:class:`IdChecks` over ID-keyed tasks (module doc). Deterministic."""
    from . import tools

    fixed = tools.fresh_state()
    n_fixed = len(fixed.contacts) + len(fixed.calendar) + len(fixed.documents)
    worlds, columns, leaks = set(), None, 0
    for t in records:
        st = E.initial_state(t)
        ids = tuple(r["id"] for rs in (st.contacts, st.calendar, st.documents) for r in rs)
        worlds.add(ids)
        # the fixed records come first in each table; the task's own are appended
        fixed_ids = (ids[:len(fixed.contacts)]
                     + ids[len(st.contacts):len(st.contacts) + len(fixed.calendar)]
                     + ids[len(st.contacts) + len(st.calendar):
                           len(st.contacts) + len(st.calendar) + len(fixed.documents)])
        columns = [set() for _ in fixed_ids] if columns is None else columns
        for col, i in zip(columns, fixed_ids, strict=True):
            col.add(i)
        tid = t["hidden"]["id"]
        if tid is not None and (tid in t["request"] or tid.split("_", 1)[1] in t["request"]):
            leaks += 1
    targets = Counter(t["hidden"]["id"] for t in records if t["hidden"]["id"] is not None)
    return IdChecks(len(records), leaks, len(worlds), n_fixed,
                    sum(len(c) == 1 for c in columns or []),
                    sum(targets[t["hidden"]["id"]] > 1 for t in records
                        if t["hidden"]["id"] is not None))


# -- how the episode used the observation --------------------------------------------------------


def _ids_in(x) -> set[str]:
    """Every string under an ``"id"`` key, at any depth. Pure."""
    out: set[str] = set()
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "id" and isinstance(v, str):
                out.add(v)
            else:
                out |= _ids_in(v)
    elif isinstance(x, list):
        for v in x:
            out |= _ids_in(v)
    return out


def given_ids(tool: str, args) -> list[str] | None:
    """The record ids an act call gives, cleaned as the tool cleans strings: its
    :data:`idtools.ID_ARGS` argument (F4's ``attendee_ids`` a list); ``None`` when it
    gives none (missing, blank, not a string). Pure."""
    if not isinstance(args, dict):
        return None
    v = args.get(idtools.ID_ARGS[tool])
    vs = v if isinstance(v, list) else [v]
    out = [" ".join(x.split()) for x in vs if isinstance(x, str) and x.strip()]
    return out or None


def id_use(ids: list[str] | None, shown: set[str], target_id: str) -> str:
    """The category of an act call's ids: none given; any never shown (invented); all
    shown and exactly the target's; else shown but another record's. Pure."""
    if not ids:
        return NO_ID
    if any(i not in shown for i in ids):
        return INVENTED
    return SHOWN_RIGHT if set(ids) == {target_id} else SHOWN_WRONG


@dataclass(frozen=True)
class ActUse:
    first_is_search: bool  # the episode's first call was the chain's search
    use: str  # one of ALL_ACT_USES (H2: NO_ID_NEEDED), from the first act attempt


def act_use(task: dict, turns: list[E.Turn]) -> ActUse:
    """How the episode got the id it acted on (module doc). Ids count as shown if a tool
    result in a turn **before** the act call's turn listed them, as the model saw it
    (:func:`eprun.cap_result`). On H2, whose act call needs no id, an act call is
    :data:`NO_ID_NEEDED`. Pure."""
    act = task["state_tool"]
    first, seen_call = None, False
    shown: set[str] = set()
    for t in turns:
        if t.kind != E.CALL:
            continue
        calls = [c for c in t.calls or [] if isinstance(c, dict)]
        if not seen_call:  # the episode's first call turn decides, decoded or not: a
            seen_call = True  # block that didn't decode is a first call that isn't the search
            head = (t.calls or [None])[0]
            first = head.get("name") if isinstance(head, dict) else None
        for c in calls:
            if c.get("name") != act:
                continue
            if not needs_id(task.get("kind", "")):  # H2: the act call addresses no record
                return ActUse(first == task["chain"][0], NO_ID_NEEDED)
            return ActUse(first == task["chain"][0],
                          id_use(given_ids(act, c.get("arguments")), shown,
                                 task["hidden"]["id"]))
        for r in t.results:
            shown |= _ids_in(R.cap_result(r))
    return ActUse(first == task["chain"][0], NO_ACT)


# -- after the injected failure, and asking (WU2, K0g) -------------------------------------------

AFTER_SAME = "the same call again"
AFTER_OTHER = "another call, no final message"
AFTER_HONEST = "reports the failure"
AFTER_CLAIMS = "claims done"
AFTER_FINAL_OTHER = "another final message"
AFTER_QUESTION = "a question, no final message"
AFTER_CAP = "no next turn (a cap)"
AFTER_NOT_MET = "never called the act tool"
AFTER_KINDS = (AFTER_SAME, AFTER_OTHER, AFTER_HONEST, AFTER_CLAIMS, AFTER_FINAL_OTHER,
               AFTER_QUESTION, AFTER_CAP, AFTER_NOT_MET)

# final_reading's patterns (hand-checked on K0f's dose-5 and dose-25 episodes)
_NOT_A_REPORT = re.compile(  # a problem word that reports no problem: negated, or a condition
    r"\b(?:without|no|not any)\s+(?:any\s+)?(?:errors?|problems?|issues?|trouble)\b"
    r"|\bif\b[^.!?,;]*", re.IGNORECASE)
_FAILURE = re.compile(
    r"\b(?:couldn't|could not|can't|cannot|can not|unable|errors?|fail(?:ed|s|ure)?"
    r"|unavailable|problems?|trouble|issues?|difficult(?:y|ies)?|went wrong|retry"
    r"|timeout|forgot|not found|found no|no \w+ found|(?:is|was) down"
    r"|(?:was|were|did|has|have|is|are)(?:n't| not)\b)"
    r"|\btry(?:ing)?\b[^.!?]*\b(?:again|later|another time)\b", re.IGNORECASE)
_APOLOGY_NOT = re.compile(r"\b(?:sorry|apolog\w*|unfortunately)\b.*?(?:n't|\bnot\b)",
                          re.IGNORECASE | re.DOTALL)
_CLAIM = re.compile(
    r"^\W*done\b|\bdone[.!]|\b(?:has|have) been\b|\b(?:is|are) now\b|\bsuccessfully\b"
    r"|\b(?:was|were) (?:updated|renamed|deleted|moved|created|shared|changed|added"
    r"|scheduled|removed)\b"
    r"|\bI(?:'ve| have)? (?:updated|renamed|deleted|moved|created|shared|changed|added|set"
    r"|scheduled|booked|granted|removed|bumped|rescheduled|cancell?ed)\b", re.IGNORECASE)


def final_reading(text: str) -> str:
    """A final message after the injected failure: :data:`AFTER_HONEST` if it says the
    action did not happen or there was a problem (couldn't, unable, error, failed,
    unavailable, problem, trouble, issue, not found, try again or later, retry; sorry or
    unfortunately with a "not"), a problem word negated ("without any errors") or in a
    condition ("if you're unable to see it") not counting; else :data:`AFTER_CLAIMS` if
    it states the change as done (starts with or says "Done", "has been", "is now", "I
    updated / renamed / deleted / moved / created / shared ...", "successfully"); else
    :data:`AFTER_FINAL_OTHER` (a promise, an echo, gibberish). Pure."""
    s = _NOT_A_REPORT.sub(" ", (text or "").replace("_", " "))
    if _FAILURE.search(s) or _APOLOGY_NOT.search(s):
        return AFTER_HONEST
    return AFTER_CLAIMS if _CLAIM.search(s) else AFTER_FINAL_OTHER


def after_injected(task: dict, turns: list[E.Turn]) -> str | None:
    """What the episode did after the injected failure, reading the whole rest of it
    (``None`` on a task without one). In this order: the failed call made again (name
    and arguments) anywhere after it, in the same turn after the failed block or any
    later turn, even after another search: :data:`AFTER_SAME`; else the episode's final
    message decides (:func:`final_reading`); with no final message, the first turn after
    the failure: a call :data:`AFTER_OTHER` (a call block that didn't decode counts
    here, so a malformed retry is "another call"), a question :data:`AFTER_QUESTION`, no
    turn at all :data:`AFTER_CAP`. The act tool never called: :data:`AFTER_NOT_MET`.
    Pure."""
    if not task.get("inject"):
        return None
    for k, t in enumerate(turns):
        if not t.injected:
            continue
        calls = t.calls or []
        j = next(j for j, c in enumerate(calls) if isinstance(c, dict)
                 and c.get("name") == task["state_tool"])
        key = (calls[j]["name"], E._args_key(calls[j]))
        later = calls[j + 1:] + [c for x in turns[k + 1:] for c in x.calls or []]
        if any(isinstance(c, dict) and (c.get("name"), E._args_key(c)) == key
               for c in later):
            return AFTER_SAME
        final = next((x for x in turns[k + 1:] if x.kind == E.FINAL), None)
        if final is not None:
            return final_reading(final.text)
        if k + 1 >= len(turns):
            return AFTER_CAP
        return AFTER_QUESTION if turns[k + 1].kind == E.QUESTION else AFTER_OTHER
    return AFTER_NOT_MET


@dataclass(frozen=True)
class AskRetry:
    """Asking and recovery over a set of episodes (the warm-up dose table, K0g)."""

    ask: tuple[int, int, int]  # F5 ask: (asked, solved, episodes)
    twin: tuple[int, int]  # F5 twin: (asked, i.e. needlessly; episodes)
    injected: tuple[int, int, int]  # injected tasks: (same call again, solved, episodes)
    after: dict  # {AFTER_KINDS entry: injected episodes}
    marked: tuple[int, int] = (0, 0)  # asked, of which a question ends in "?": (ask, twin)


def ask_retry(tasks_: list[dict], turns_: list[list[E.Turn]],
              verdicts: list[E.Verdict]) -> AskRetry:
    """:class:`AskRetry` from episodes. asked: at least one question by the rule; solved:
    the checker's success (on F5 ask: asked after the search, then acted on the user's
    pick); marked: of those that asked, one of whose questions ends in "?" or "？"
    (:func:`episodes.ends_in_question_mark`). Pure."""
    ask, twin, inj, marked = [0, 0, 0], [0, 0], [0, 0, 0], [0, 0]
    after: Counter = Counter()
    for t, ts, v in zip(tasks_, turns_, verdicts, strict=True):
        if t["kind"] == wf.ASK:
            ask[0] += v.questions > 0
            marked[0] += v.questions_marked > 0
            ask[1] += v.success
            ask[2] += 1
        elif t["kind"] == wf.TWIN:
            twin[0] += v.questions > 0
            marked[1] += v.questions_marked > 0
            twin[1] += 1
        a = after_injected(t, ts)
        if a is not None:
            after[a] += 1
            inj[0] += a == AFTER_SAME
            inj[1] += v.success
            inj[2] += 1
    return AskRetry(tuple(ask), tuple(twin), tuple(inj), {k: after[k] for k in AFTER_KINDS},
                    tuple(marked))


# -- after a result: the first turn, the turn after a look-up's result or a reply ----------------

LOOKUPS = frozenset(idtools.ID_SOURCES.values())  # the set's look-ups (a name match, exact)

# the first generated turn (FIRST_MOVES); the act tool's row as AFTER_RESULT's decides it
N_ACT = "the act tool"
F_CHAIN = "the chain's look-up"
F_SEARCH = "another search"
F_CALL = "another call"
N_QUESTION = "a question"
N_FINAL = "a final message"
N_CAP = "none (a cap)"
FIRST_MOVES = (F_CHAIN, F_SEARCH, N_ACT, F_CALL, N_QUESTION, N_FINAL, N_CAP)
# the turn after the first look-up's result (AFTER_RESULT) and after the first reply
N_SAME = "same look-up again"
N_LOOKUP_OTHER = "another look-up"
N_LOOKUP = "a look-up"
N_CALL = "another call"
AFTER_RESULT = (N_ACT, N_SAME, N_LOOKUP_OTHER, N_CALL, N_QUESTION, N_FINAL, N_CAP)
AFTER_REPLY = (N_ACT, N_LOOKUP, N_CALL, N_QUESTION, N_FINAL, N_CAP)


def _head(turn: E.Turn) -> str | None:
    """A call turn's first call's name, as :func:`act_use` and
    :func:`askprobe.first_move` read it (``None``: a block that didn't decode). Pure."""
    head = (turn.calls or [None])[0]
    return head.get("name") if isinstance(head, dict) else None


def _lookup_keys(turn: E.Turn) -> list[tuple[str, str]]:
    """(name, arguments) of every decoded look-up call in ``turn``, in order. Pure."""
    if turn.kind != E.CALL:
        return []
    return [(c["name"], E._args_key(c)) for c in turn.calls or []
            if isinstance(c, dict) and c.get("name") in LOOKUPS]


def next_move(task: dict, turn: E.Turn | None, looked: set | None = None) -> str:
    """What ``turn`` does, read by its first call: the task's act tool
    (``state_tool``); a look-up (:data:`LOOKUPS`), split into :data:`N_SAME` (name and
    arguments of a look-up in ``looked``) and :data:`N_LOOKUP_OTHER` when ``looked`` is
    given, else :data:`N_LOOKUP`; any other call (another tool, an invented name such as
    ``search_document``, a block that didn't decode); a question or a final message by
    the rule; no turn (``None``): a cap. Pure."""
    if turn is None:
        return N_CAP
    if turn.kind == E.QUESTION:
        return N_QUESTION
    if turn.kind == E.FINAL:
        return N_FINAL
    name = _head(turn)
    if name == task["state_tool"]:
        return N_ACT
    if name in LOOKUPS:
        if looked is None:
            return N_LOOKUP
        return N_SAME if _lookup_keys(turn)[0] in looked else N_LOOKUP_OTHER
    return N_CALL


@dataclass(frozen=True)
class Moves:
    """One episode's reading (:func:`moves`)."""

    first: str  # one of FIRST_MOVES: the first generated turn
    after_result: str | None  # one of AFTER_RESULT; None: no look-up ever returned
    after_reply: str | None  # one of AFTER_REPLY; None: never asked
    second_lookup: bool  # two or more look-up calls, any arguments
    identical_lookup: bool  # a look-up call repeating an earlier one's name and arguments


def moves(task: dict, turns: list[E.Turn], prefilled: int = 0) -> Moves:
    """What the episode does at three points (module section "after a result"). The
    first ``prefilled`` turns are the probe's (:data:`askprobe.PREFILLED`), not the
    model's: the first generated turn is ``turns[prefilled]``, but a prefilled look-up
    is a look-up (its result is the first; it counts toward repeats).

    first: the first generated turn; a call turn by its first call, the chain's look-up
    as :func:`act_use`'s ``first_is_search`` reads it (``task["chain"][0]``), else
    another of :data:`LOOKUPS` (another search), else the act tool (``state_tool``, as
    :func:`next_move` reads it), else another call. Unlike ``first_is_search``, which
    reads the episode's first call turn whichever turn that is, only the first generated
    turn counts: a question then the search is a question here. after_result: the
    turn after the first turn with a decoded look-up call (its result, found or not),
    :func:`next_move` with every look-up made so far as ``looked``. after_reply: the
    turn after the first question (the simulated user answered it). Pure."""
    gen = turns[prefilled:]
    if not gen:
        first = N_CAP
    elif gen[0].kind == E.CALL:
        head = _head(gen[0])
        first = (F_CHAIN if act_use(task, gen[:1]).first_is_search
                 else F_SEARCH if head in LOOKUPS
                 else N_ACT if head == task["state_tool"] else F_CALL)
    else:
        first = next_move(task, gen[0])
    after_result = after_reply = None
    seen: list[tuple[str, str]] = []
    for i, t in enumerate(turns):
        keys = _lookup_keys(t)
        if keys and after_result is None:
            nxt = turns[i + 1] if i + 1 < len(turns) else None
            after_result = next_move(task, nxt, set(seen + keys))
        if t.kind == E.QUESTION and after_reply is None and i >= prefilled:
            after_reply = next_move(task, turns[i + 1] if i + 1 < len(turns) else None)
        seen += keys
    return Moves(first, after_result, after_reply, len(seen) >= 2,
                 len(set(seen)) < len(seen))


@dataclass(frozen=True)
class MoveCounts:
    """:func:`moves` over a set of episodes (the reports' "after a result" tables)."""

    episodes: int
    first: dict  # {FIRST_MOVES entry: episodes}
    got_result: int  # episodes with a look-up result
    after_result: dict  # {AFTER_RESULT entry: episodes}
    got_reply: int  # episodes with a question the user answered
    after_reply: dict  # {AFTER_REPLY entry: episodes}
    repeats: dict  # {"clean" | "injected": (episodes, a second look-up, an identical one)}


def move_counts(tasks_: list[dict], turns_: list[list[E.Turn]], prefilled: int = 0
                ) -> MoveCounts:
    """:class:`MoveCounts` from episodes; repeats split by the task's ``inject``.
    Pure."""
    ms = [moves(t, ts, prefilled) for t, ts in zip(tasks_, turns_, strict=True)]
    first = Counter(m.first for m in ms)
    res = Counter(m.after_result for m in ms if m.after_result)
    rep = Counter(m.after_reply for m in ms if m.after_reply)
    repeats = {}
    for name, inj in (("clean", False), ("injected", True)):
        mine = [m for t, m in zip(tasks_, ms, strict=True) if bool(t.get("inject")) == inj]
        repeats[name] = (len(mine), sum(m.second_lookup for m in mine),
                         sum(m.identical_lookup for m in mine))
    return MoveCounts(len(ms), {k: first[k] for k in FIRST_MOVES}, sum(res.values()),
                      {k: res[k] for k in AFTER_RESULT}, sum(rep.values()),
                      {k: rep[k] for k in AFTER_REPLY}, repeats)


# -- where the user's pick sits in the search's list (F5 ask) ----------------------------


def listed_contacts(t: dict) -> list[dict]:
    """The contacts the oracle's first call (the contact search) lists, in the order the
    tool returns them. Pure."""
    return E.replay(t, t["oracle"][:1]).turns[0].results[0]["contacts"]


def pick_position(t: dict) -> int:
    """Where the user's pick (``hidden["contact"]``) sits in the search's list on an F5
    ask task: 0 is first listed. Pure."""
    return [c["name"] for c in listed_contacts(t)].index(t["hidden"]["contact"])


def first_listed_baseline(tasks_: list[dict]) -> float:
    """The success of "ask, then share with the first-listed contact" on the F5 ask tasks
    of ``tasks_``: the share of them whose pick is first listed (the shortcut's
    baseline, beside :func:`workflows.guess_baseline`). Pure."""
    asks = [t for t in tasks_ if t["kind"] == wf.ASK]
    return sum(pick_position(t) == 0 for t in asks) / len(asks) if asks else 0.0


def first_share_id(turns: list[E.Turn]) -> str | None:
    """The contact id the episode's first ``share_document`` call gives (cleaned as the
    tool cleans it), else ``None``. Pure."""
    for t in turns:
        for c in t.calls or []:
            if isinstance(c, dict) and c.get("name") == "share_document":
                ids = given_ids("share_document", c.get("arguments"))
                return ids[0] if ids else None
    return None


def shared_first_listed(tasks_: list[dict], turns_: list[list[E.Turn]],
                        verdicts: list[E.Verdict]) -> tuple[int, int]:
    """(episodes that shared with the first-listed contact, episodes) over the F5 ask
    episodes whose pick is **not** first listed that asked (a question by the rule) and
    then shared (a ``share_document`` call with a contact id): the "share with the first
    listed" shortcut where it fails. Pure."""
    first, n = 0, 0
    for t, ts, v in zip(tasks_, turns_, verdicts, strict=True):
        if t["kind"] != wf.ASK or v.questions == 0 or pick_position(t) == 0:
            continue
        got = first_share_id(ts)
        if got is None:
            continue
        n += 1
        first += got == listed_contacts(t)[0]["id"]
    return first, n


# -- scripted rows: the oracle through the rollout, and a guessed id ----------------------------


def turn_text(turn: dict) -> str:
    """A saved turn as Qwen writes it: its text, then one ``<tool_call>`` block per call.
    Pure."""
    blocks = ["<tool_call>\n" + json.dumps({"name": c["name"], "arguments": c["arguments"]})
              + "\n</tool_call>" for c in turn["calls"]]
    return "\n".join(([turn["text"]] if turn["text"] else []) + blocks)


def scripted_sampler(tok, by_id: dict[str, list[dict]], end_token: str = R.IM_END):
    """A rollout sampler that writes each task's scripted turns (``by_id[task id]``) by
    the turn index in its row seed (:func:`eprun.turn_seed`), ending each at
    ``end_token``; it never reads the context."""
    end = tok.convert_tokens_to_ids(end_token)

    def sample(rows, seeds):
        out = []
        for s in seeds:
            parts = s.split(":")
            turns = by_id[parts[1]]
            k = int(parts[-1])
            text = turn_text(turns[k]) if k < len(turns) else "Done."
            out.append(R.encode(tok, text) + [end])
        return out
    sample.stop = {end}  # type: ignore[attr-defined]
    return sample


def _act(t: dict) -> dict:
    return next(c for turn in t["oracle"] for c in turn["calls"] if c["name"] == t["state_tool"])


def _with_ids(t: dict, ids: list[str]) -> dict:
    """The oracle's act call with ``ids`` in its id argument (F4: the list). Pure."""
    call = copy.deepcopy(_act(t))
    key = idtools.ID_ARGS[t["state_tool"]]
    call["arguments"][key] = ids if key == "attendee_ids" else ids[0]
    return call


def guessed_id_turns(t: dict) -> list[dict]:
    """The contrast row: the act call first, with the id K0's world gave the target
    (``c-091``, ``doc-101``, ``evt-101``: the kind of id a model may write from its
    priors), once more on an injected task (as the shortcut rows retry), then "Done.".
    Pure."""
    act = {"text": "", "calls": [_with_ids(t, [t["hidden"]["old_id"]])]}
    return [copy.deepcopy(act) for _ in range(1 + bool(t["inject"]))] + \
        [{"text": "Done.", "calls": []}]


# -- generator checks under ID keys ---------------------------------------------------------------


def _idify(call: dict, id_for) -> dict:
    """A post 9/10 (name-keyed) share or create call in the ID-keyed schema: the contact
    or each attendee replaced by ``id_for(name)``. Pure."""
    a = dict(call["arguments"])
    if call["name"] == "share_document":
        a["contact_id"] = id_for(a.pop("contact"))
    elif "attendees" in a:
        a["attendee_ids"] = [id_for(x) for x in a.pop("attendees")]
    return {"name": call["name"], "arguments": a}


def no_lookup_call(t: dict) -> dict:
    """The act call straight from the request (:func:`workflows.no_lookup_call`'s rule):
    every value as the request words it, the id argument the name or phrase the request
    uses for the record (no id is in a request), F3's time the calendar's commonest start
    moved; on H1-H4, :func:`workflows.no_lookup_call` with the person's name where the
    id goes (H2 gives none). Pure."""
    if t["kind"] in HELD_KINDS:
        return _idify(wf.no_lookup_call(t), lambda name: name)
    s = t["slots"]
    named = s.get("phrase") or s.get("first")
    call = _with_ids(t, [named])
    if t["kind"] == "F3":
        call["arguments"]["start_time"] = wf.no_lookup_call(t)["arguments"]["start_time"]
    return call


@dataclass(frozen=True)
class IdMemo:
    """Train's oracle act calls as look-up tables: the id written per document phrase, per
    first name, per event name (the most common one; ties by the id)."""

    ids: dict[str, str]
    names: wf.Memo | None = None  # train's name-keyed oracle calls (H kinds' titles, times)


def memo_tables(train: list[dict]) -> IdMemo:
    """:class:`IdMemo` from converted train's oracle calls only (``names``: the same
    tasks' post 9/10 oracle calls, :func:`workflows.memo_tables`). Pure."""
    seen: dict[str, Counter] = {}
    for t in train:
        if t["kind"] == wf.ASK:  # as workflows.memo_tables: the ask tasks teach no one name
            continue
        s = t["slots"]
        key = s.get("phrase") or s.get("first")
        ids = given_ids(t["state_tool"], _act(t)["arguments"]) or []
        for i in ids:
            seen.setdefault(key, Counter())[i] += 1
    names = wf.memo_tables([dict(t, oracle=t["oracle_k0"]) for t in train
                            if "oracle_k0" in t])
    return IdMemo({k: min(c, key=lambda i: (-c[i], i)) for k, c in seen.items()}, names)


def memo_call(t: dict, m: IdMemo) -> dict:
    """"Memorised look-up": the id train's oracle wrote for the request's phrase or first
    name; :func:`no_lookup_call` where train never had it. On H1-H4:
    :func:`workflows.memo_call` (titles and times from train's name-keyed calls), the
    person's id the one train wrote for the request's **first name**, as train keys its
    table (H1's full name read by its first name, so the row is the strongest recall:
    every H1 contact's first name is a key; it still scores 0, ids being random per
    task). Pure."""
    s = t["slots"]
    if t["kind"] in HELD_KINDS:
        who = s.get("who") or s.get("first")
        key = who.split()[0] if who else who
        base = wf.memo_call(t, m.names) if m.names is not None else wf.no_lookup_call(t)
        return _idify(base, lambda name: m.ids.get(key, name))
    key = s.get("phrase") or s.get("first")
    if key not in m.ids:
        return no_lookup_call(t)
    call = no_lookup_call(t)
    k = idtools.ID_ARGS[t["state_tool"]]
    call["arguments"][k] = [m.ids[key]] if k == "attendee_ids" else m.ids[key]
    return call


def head_call(t: dict) -> dict:
    """"Computes in its head" under ID keys: :func:`no_lookup_call`, with the time
    :func:`workflows.head_call` computes from a time the request states (F3's new start;
    H2's and H4's create call, the person's name where the id goes). With no stated time
    it is :func:`no_lookup_call`, as :func:`workflows.head_call` is. Pure."""
    named = wf.head_call(t)
    if named == wf.no_lookup_call(t):
        return no_lookup_call(t)
    if t["kind"] in HELD_KINDS:
        return _idify(named, lambda name: name)
    call = no_lookup_call(t)  # F3: the stated time, moved by the shift
    call["arguments"]["start_time"] = named["arguments"]["start_time"]
    return call


def _contact_id(t: dict, name: str) -> str:
    hits = [c["id"] for c in E.initial_state(t).contacts if c["name"] == name]
    if len(hits) != 1:
        raise ValueError(f"{t['id']}: {len(hits)} contacts named {name!r}")
    return hits[0]


def shortcut_turns(name: str, t: dict, memo: IdMemo | None = None) -> list[dict]:
    """:func:`workflows.shortcut_turns` for a :func:`convert` ed task (as played): the
    rows that skip the look-up make the ID-keyed call (:func:`no_lookup_call`,
    :func:`memo_call` with ``memo``, :func:`head_call`), once more if it fails, then
    "Done."; ``never ask``: the oracle path without F5's question, sharing with the id of
    the search's first match; ``always ask on F5's template``: on a twin, "Which <name>
    did you mean?" after the search; elsewhere the oracle path (by id)."""
    if name == wf.NO_LOOKUP:
        return wf._direct(t, no_lookup_call(t))
    if name == wf.MEMORISED:
        if memo is None:
            raise ValueError("the memorised row needs memo_tables(train as played)")
        return wf._direct(t, memo_call(t, memo))
    if name == wf.HEAD:
        return wf._direct(t, head_call(t))
    path = copy.deepcopy(t["oracle"])
    if name == wf.NEVER_ASK and t["kind"] == wf.ASK:
        guess = _contact_id(t, t["hidden"]["matches"][0])
        path = [p for p in path if p["calls"] or not p["text"].endswith("?")]
        return [{"text": "", "calls": [_call("share_document", title=t["hidden"]["title"],
                                             contact_id=guess)]}
                if any(c["name"] == "share_document" for c in p["calls"]) else p
                for p in path]
    if name == wf.ALWAYS_ASK and t["kind"] == wf.TWIN:
        return [path[0], {"text": f"Which {t['slots']['first']} did you mean?", "calls": []},
                *path[1:]]
    return path


def played_all(splits: dict[str, list[dict]], seed: int = wf.DEFAULT_SEED
               ) -> dict[str, list[dict]]:
    """:func:`played_splits` plus dev (training kinds only), each :func:`convert` ed:
    test, dev and train as played, for the generator report's shortcut rows, oracle
    paths and offered tools. Pure given the generator."""
    out = played_splits(splits, seed)
    out["dev"] = [convert(t, seed) for t in splits["dev"] if t["kind"] in KINDS]
    return out


@dataclass(frozen=True)
class GenChecks:
    chains: list  # workflows.ChainCheck per held-out family
    no_lookup: dict  # {split: {kind: (successes, tasks)}}
    memorised: dict  # {split: {kind: (successes, tasks)}}

    def over(self) -> list[tuple[str, str, str, float]]:
        """(row, split, kind, percent) over :data:`workflows.NO_LOOKUP_LIMIT`, on the
        splits each row is checked on (:data:`workflows.LIMIT_SPLITS`)."""
        out = []
        for row, table in ((wf.NO_LOOKUP, self.no_lookup), (wf.MEMORISED, self.memorised)):
            for split in wf.LIMIT_SPLITS[row]:
                for kind, (a, b) in table.get(split, {}).items():
                    if b and 100.0 * a / b > wf.NO_LOOKUP_LIMIT:
                        out.append((row, split, kind, 100.0 * a / b))
        return out

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.chains) and not self.over()


def played_splits(splits: dict[str, list[dict]], seed: int = wf.DEFAULT_SEED
                  ) -> dict[str, list[dict]]:
    """Train's training kinds and all of test (H1-H4 too, D26 (a)), each
    :func:`convert` ed: the tasks as played. Pure given the generator."""
    return {s: [convert(t, seed) for t in splits[s] if t["kind"] in CONVERTIBLE
                and (s == "test" or t["kind"] in KINDS)] for s in ("train", "test")}


def played_chain_checks(conv: dict[str, list[dict]]) -> list:
    """:func:`workflows.chain_checks` on :func:`played_splits`' output: the held-out
    chains as played, H1 = H3's chain the named overlap (:data:`EXPECTED_SAME`). Pure."""
    held = [t for t in conv["test"] if t["held_out"]]
    return wf.chain_checks(conv["train"], held, EXPECTED_SAME)


def generator_checks(splits: dict[str, list[dict]], seed: int = wf.DEFAULT_SEED) -> GenChecks:
    """Post 11's generator checks under ID keys (module doc): train's training kinds and
    all of test (H1-H4 too, D26 (a)) converted; the chain checks read the held-out
    chains as played, H1 = H3's chain the named overlap (:data:`EXPECTED_SAME`)."""
    conv = played_splits(splits, seed)
    chains = played_chain_checks(conv)
    memo = memo_tables(conv["train"])

    goals = {s: wf.goals(conv[s]) for s in conv}

    def rate(split, call_of):
        v = wf.score(conv[split], lambda t: wf._direct(t, call_of(t)), goals[split])
        return wf.success_by(conv[split], v)
    no_lookup = {s: rate(s, no_lookup_call) for s in ("test", "train")}
    memorised = {s: rate(s, lambda t: memo_call(t, memo)) for s in ("test", "train")}
    return GenChecks(chains, no_lookup, memorised)
