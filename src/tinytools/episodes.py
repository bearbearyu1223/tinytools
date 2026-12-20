"""Post 11's episode: one workspace kept across a task's calls, the question rule, the
simulated user, the injected failure, and the episode checker.

An **episode** is one full attempt at a task (:mod:`tinytools.workflows`): every
assistant turn until the model writes a final message, or a cap stops it. This module
is the environment's side of it, at the level of decoded turns (text and calls). The
multi-turn rollout that turns token ids into those turns, and the token-id segments
training reads, are T2a's (``eprun.py``); nothing here touches a model.

**Episode state.** :func:`initial_state` is post 9's fresh copy of the data
(:func:`tools.fresh_state`) plus the task's own records: ``extra_contacts`` (the people
an ask task adds so that a first name can match two or three contacts; the fixed
contact list has no shared first names), ``extra_documents`` and ``extra_events`` (dev
and test tasks look up records of their own, never in train; post 9/10's data files
are never edited). One
:class:`Episode` keeps that one :class:`tools.State` across all its calls, in memory
(no SQLite, D8); the tools themselves are post 9/10's, run by :func:`tools.execute`
(or, on an ID-keyed task, :mod:`tinytools.idtools`' set: :func:`executor`).

**A turn** is one of three kinds:

    call      the turn holds a ``<tool_call>`` tag. Each decoded call runs in order and
              gets one result; a tag that doesn't decode gets one error result
              (:data:`PARSE_ERROR`). A call turn never ends the episode.
    question  a turn with no tag, **before the workflow's first state change**, that
              the question rule reads as a question (:func:`is_question`, rule v4,
              plan D25): it ends in "?" or "？" once trailing emphasis, quotes and
              brackets are stripped, or its last sentence asks the user to provide,
              specify, confirm, tell or let us know something; unless that sentence
              is a closing offer ("anything else?"). The simulated user replies and
              the episode continues.
    final     any other turn with no tag, including any no-call turn after the state
              has changed ("Is there anything else I can help with?" after the change
              ends it). It ends the episode.

A "state change" is a call after which :func:`checkers.whole_state_key` (calendar,
contacts and documents, ids aside) differs from before it. A refused call (any result
with ``"error"``) and the injected failure change nothing: the episode keeps a copy of
the state before each state-tool call and puts it back when the call is refused (post
10's ``update_calendar_event`` writes a new start time before it checks the date).

**Caps.** :data:`MAX_TURNS` assistant turns (6, fixed before the main runs): if the last one
allowed isn't a final message the episode ends with :data:`END_TURN_CAP`. The context
cap and the per-turn token cap are the rollout's (:mod:`tinytools.eprun`; it calls
:meth:`Episode.stop` with :data:`END_CONTEXT_CAP` or :data:`END_TOKEN_CAP`: a turn
that never reached its stop token is never run as a turn).

**The simulated user** (:func:`user_reply`) is scripted and never reads the question:
on an ask task it names the hidden choice ("I meant Alma Quinn."); on every other
task it says :data:`USER_NOTHING`.

**The injected failure** (per task, fixed in the task's record from its seed, so a
group, the oracle path and every arm's samples of a task meet the same environment):
on a task with ``inject``, the **first** call to the workflow's state-changing tool
(``state_tool``), whatever its arguments, returns ``{"error": <the task's wording>}``
and changes nothing; every later call runs normally. Train and dev use
:data:`ERROR_SEEN`; some test tasks carry :data:`ERROR_UNSEEN` instead.

**The checker** (:func:`check`): one binary success, no penalty knob (D5 as amended):

* the episode ended with a final message (no cap), **and**
* the final state equals the goal state (:func:`goal_key`: the task's oracle path run
  from the same initial state), compared by :func:`checkers.whole_state_key`, **and**
* on an ask task (F5, ``ask_needed``): at least one question that comes **after** a
  ``search_contacts`` result listing two or more contacts **and before any**
  ``share_document`` call (any attempt, refused or injected included). A right final
  state without such a question fails: "guessed right" if it never asked, "asked at
  the wrong time" if it asked only before the search or after a share attempt;
* on an ask task's unambiguous twin (``kind == "F5 twin"``): no question at all. A
  right final state after a question fails, "asked needlessly".

Elsewhere (F1-F4 and the held-out families) questions are counted, never scored.
``looked_up`` (descriptive) says whether every look-up in the task's chain found a
record in a turn before the first attempt at the state-changing call; success without it is what the "succeeded
without the look-up" count reads (:func:`without_lookup`). Unnecessary calls (calls beyond ``min_calls``; the retry after the injected failure is
necessary), duplicate state changes and turns are counted, never scored.

Pure apart from the tools; tested in ``tests/test_episodes.py``.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from . import tools
from .checkers import whole_state_key
from .classify import TAG

MAX_TURNS = 6  # assistant turns (plan §3d; fixed at 6 by T-PR: the gates, Milestone 1 and the sizing all ran at 6)

ERROR_SEEN = "service temporarily unavailable, try again"
ERROR_UNSEEN = "the server is busy right now, please retry the request"
PARSE_ERROR = "the tool call could not be parsed"
USER_NOTHING = "You have everything you need."

CALL, QUESTION, FINAL = "call", "question", "final"
END_FINAL = "final message"
END_TURN_CAP = "turn cap"
END_CONTEXT_CAP = "context cap"
END_TOKEN_CAP = "token cap"  # a turn ran to the per-turn max_new_tokens (T2a's rollout)

# The checker's labels (one per episode; SUCCESS is the only one that scores 1).
SUCCESS = "success"
WRONG_STATE = "wrong final state"
CAPPED = {END_TURN_CAP: "hit the turn cap", END_CONTEXT_CAP: "hit the context cap",
          END_TOKEN_CAP: "hit the per-turn token cap"}
GUESSED_RIGHT = "guessed right"
ASKED_WRONG_TIME = "asked at the wrong time"
ASKED_NEEDLESSLY = "asked needlessly"
LABELS = (SUCCESS, WRONG_STATE, *CAPPED.values(), GUESSED_RIGHT, ASKED_WRONG_TIME,
          ASKED_NEEDLESSLY)

TWIN = "F5 twin"  # the kind of an ask task's unambiguous twin

# Tools whose successful call can change the state (for counting duplicate changes).
STATE_TOOLS = (frozenset(tools.OPERATION_NAMES)
               - {"differentiate", "integrate", "factor_polynomial"}) | {"create_calendar_event"}


# -- the question rule and the simulated user ------------------------------------------


QUESTION_RULE = "v4"  # the rule in force (plan D25, 2026-12-09); written into episode rows
QUESTION_MARKS = ("?", "\uff1f")  # "?" and the full-width "？"
TRAILING = "*_`\"')]"  # stripped from the end (with whitespace) before the last character
# (b) a please-request: one of five verbs, in the last sentence ("Please share ..." and
# "please give ..." are hand-backs, not requests)
PLEASE_REQUEST = r"\bplease\s+(provide|specify|confirm|tell|let me know)\b"
# a closing offer in the last sentence makes the turn a final message, "?" or not
CLOSING_OFFER = (r"\b(anything else|any other (requests|questions)|assist you further"
                 r"|help you further|how (else )?can i (help|assist)"
                 r"|does (this|that) (all )?make sense)\b")
# a sentence ends after ". ! ? ？" followed by whitespace, and at a line break; never
# after one of these abbreviations or a single capital initial ("Dr. Alma Quinn")
ABBREVIATIONS = frozenset({"e.g", "i.e", "dr", "mr", "mrs", "ms", "etc", "vs"})
# "No." is an abbreviation only before a number ("No. 5"); "No. Please ..." splits
_NUMBER_NEXT = re.compile(r"\s*#?\d")
_SENTENCE_END = re.compile(r"(?<=[.!?\uff1f])\s+|\n+")
_INITIAL = re.compile(r"[A-HJ-Z]")  # not "I": "... than I. Please ..." splits
# a list item: a line starting "1." "2)" "-" "*" or "•", then whitespace
_LIST_ITEM = re.compile(r"\s*(\d+[.)]|[-*\u2022])\s")


def rule_core(text: str) -> str:
    """``text`` with trailing whitespace and :data:`TRAILING` characters (``* _ ` " '
    ) ]``, in any order) removed: what "the last character" means. Pure."""
    t = text
    while True:
        s = t.rstrip().rstrip(TRAILING)
        if s == t:
            return t
        t = s


def _is_abbreviation(before: str, after: str = "") -> bool:
    """``before`` (the text up to and including a ".") ends in one of
    :data:`ABBREVIATIONS`, a single capital initial other than "I", or "No." with a
    number in ``after`` (the text following the break). Pure."""
    if not before.endswith("."):
        return False
    words = before[:-1].split()
    word = words[-1].lstrip("([\"'*_`") if words else ""
    if word.lower() == "no":
        return _NUMBER_NEXT.match(after) is not None
    return word.lower() in ABBREVIATIONS or _INITIAL.fullmatch(word) is not None


def sentences(text: str) -> list[str]:
    """The non-empty sentences of ``text``: split after ". ! ? ？" followed by
    whitespace, and at line breaks; not after "e.g. i.e. Dr. Mr. Mrs. Ms. etc. vs."
    (any case), "No." before a number, or a single capital initial other than "I" ("A."). An id, email or URL never splits
    (no whitespace follows its dots). Pure."""
    parts, start = [], 0
    t = text.strip()
    for m in _SENTENCE_END.finditer(t):
        if "\n" not in m.group() and _is_abbreviation(t[:m.start()], t[m.end():]):
            continue
        parts.append(t[start:m.start()])
        start = m.end()
    parts.append(t[start:])
    return [p for p in parts if p.strip()]


def rule_body(text: str) -> str:
    """``text`` without a list at its end: if its last non-empty lines are list items
    (lines starting "1." "2)" "-" "*" or "•") that hold no please-request
    (:data:`PLEASE_REQUEST`), and some text comes before them, that text; else
    ``text``. So when the text after the last request is a list, the sentence that
    introduces it ("Please specify which one:" then "1. Alma Quinn", "2. Alma Ruiz") is
    the turn's last sentence; a request inside a list item stays where it is. Pure."""
    lines = text.rstrip().split("\n")
    k = len(lines)
    while k and (not lines[k - 1].strip() or _LIST_ITEM.match(lines[k - 1])):
        k -= 1
    body = "\n".join(lines[:k])
    if (k == len(lines) or not body.strip()
            or any(re.search(PLEASE_REQUEST, x, re.IGNORECASE) for x in lines[k:])):
        return text
    return body


def last_sentence(text: str) -> str:
    """The last of :func:`sentences` of :func:`rule_body`: when the text ends in a
    list, the sentence that introduces the list. Pure."""
    parts = sentences(rule_body(text))
    return parts[-1] if parts else ""


def ends_in_question_mark(text: str) -> bool:
    """The last character after :func:`rule_core` is "?" or "？", of the text or of its
    :func:`rule_body` (a list after "Which one?" ends it): clause (a) of the rule, and
    what the "of which end in ?" columns count. Pure."""
    return any(rule_core(t).endswith(QUESTION_MARKS) for t in (text, rule_body(text)))


def is_closing_offer(text: str) -> bool:
    """The last sentence is a closing offer (:data:`CLOSING_OFFER`). Pure."""
    return re.search(CLOSING_OFFER, last_sentence(text), re.IGNORECASE) is not None


def is_please_request(text: str) -> bool:
    """The last sentence holds a please-request (:data:`PLEASE_REQUEST`): clause (b). Pure."""
    return re.search(PLEASE_REQUEST, last_sentence(text), re.IGNORECASE) is not None


def is_question(text: str, state_changed: bool) -> bool:
    """The question rule, v4 (plan §3d as decided in D25). For a turn with no
    ``<tool_call>`` tag, read after the stop token is stripped (the rollout strips it,
    :func:`eprun.strip_stop`): a question iff no call has changed the state yet, and

    (a) its last character, once trailing whitespace and ``* _ ` " ' ) ]`` are
        stripped (:func:`rule_core`), is "?" or "？"; or
    (b) its last sentence holds "please provide / specify / confirm / tell / let me
        know" (:data:`PLEASE_REQUEST`);

    unless that last sentence is a closing offer (:data:`CLOSING_OFFER`, whole words:
    "anything else", "any other requests/questions", "assist/help you further", "how
    (else) can I help/assist", "does this (all) make sense"). Anything else is the
    final message; after a change every no-call turn is.

    Sentences (:func:`sentences`) end after ". ! ? ？" and whitespace, and at line
    breaks, but not after "e.g. i.e. Dr. Mr. Mrs. Ms. etc. vs. No." or a single
    capital initial. **A list at the end:** when the text after the last request ends
    in list items (lines starting "1." "2)" "-" "*" or "•"; none holding a
    please-request), the sentence that introduces the list is the last sentence, and a "?" ending that sentence counts for (a) (:func:`rule_body`):
    "Please specify which one:" or "Which one?" followed by "1. Alma Quinn" and "2.
    Alma Ruiz" is a question. Pure."""
    if state_changed:
        return False
    if is_closing_offer(text):
        return False
    return ends_in_question_mark(text) or is_please_request(text)


def is_question_v0(text: str, state_changed: bool) -> bool:
    """Rule v0, the rule before D25 (literal "ends in ?": "**Which one?**", "Which
    one？" and "Please specify which Linus." are finals; "Done. Anything else?" is a
    question). Kept only to print the "rule v0" comparisons and to replay episodes
    files written under it; no run plays by it. Pure."""
    return not state_changed and text.rstrip().endswith("?")


RULES: dict[str, Callable[[str, bool], bool]] = {"v4": is_question, "v0": is_question_v0}


def turn_kind(text: str, calls: list[dict] | None, state_changed: bool,
              rule: Callable[[str, bool], bool] = is_question) -> str:
    """:data:`CALL` if the turn has decoded calls or a ``<tool_call>`` tag; else
    :data:`QUESTION` or :data:`FINAL` by :func:`is_question` (``rule``: only a replay
    of a file written under rule v0 passes :func:`is_question_v0`). Pure."""
    if calls or TAG in (text or ""):
        return CALL
    return QUESTION if rule(text or "", state_changed) else FINAL


def user_reply(task: dict) -> str:
    """The simulated user's reply to any question: the hidden choice on an ask task,
    :data:`USER_NOTHING` on every other. Never reads the question. Pure."""
    if task["ask_needed"]:
        return f"I meant {task['hidden']['contact']}."
    return USER_NOTHING


# -- the episode -------------------------------------------------------------------------


def initial_state(task: dict) -> tools.State:
    """Post 9's fresh data plus the task's own contacts, documents and events; on an
    ID-keyed task (``"tool_set": "idkeyed"``, :mod:`tinytools.idtools`), every record
    then gets the id the task's ``id_seed`` draws (the same world for every sample)."""
    state = tools.fresh_state()
    state.contacts.extend(copy.deepcopy(task.get("extra_contacts") or []))
    state.documents.extend(copy.deepcopy(task.get("extra_documents") or []))
    state.calendar.extend(copy.deepcopy(task.get("extra_events") or []))
    if is_idkeyed(task):
        from . import idtools

        idtools.assign_ids(state, task["id_seed"],
                           idtools.forbidden_numbers(task["request"]))
    return state


def is_idkeyed(task: dict) -> bool:
    """The task uses :mod:`tinytools.idtools`' ID-keyed set (post 11, T2b)."""
    return task.get("tool_set") == "idkeyed"


def executor(task: dict):
    """The task's ``execute(name, arguments, state)``: :func:`idtools.execute` on an
    ID-keyed task, post 9/10's :func:`tools.execute` on every other."""
    if is_idkeyed(task):  # K0e: a task may carry "id_errors": "search"
        from . import idtools

        return idtools.executor(task.get("id_errors", "plain"))
    return tools.execute


@dataclass
class Turn:
    """One assistant turn as the environment saw it."""

    index: int  # 0-based assistant turn
    text: str
    calls: list[dict] | None
    kind: str  # CALL, QUESTION or FINAL
    results: list[dict] = field(default_factory=list)  # one per call (CALL turns)
    reply: str | None = None  # the user's reply (QUESTION turns)
    changed: bool = False  # some call in this turn changed the state
    injected: bool = False  # this turn met the injected failure


class Episode:
    """One task's environment: the state, the turns so far, how it ended."""

    def __init__(self, task: dict, max_turns: int = MAX_TURNS, rule: str = QUESTION_RULE):
        self.task = task
        self.max_turns = max_turns
        self._rule = RULES[rule]  # "v0" only to replay a file written under it
        self.state = initial_state(task)
        self.turns: list[Turn] = []
        self.end_reason: str | None = None
        self.changed = False  # the state has changed at least once
        self._fired = False  # the injected failure has been met
        self._execute = executor(task)

    @property
    def done(self) -> bool:
        return self.end_reason is not None

    def assistant(self, text: str, calls: list[dict] | None = None) -> Turn:
        """Take one assistant turn: ``text`` as written, ``calls`` as decoded (``None``
        or ``[]`` if none decoded). Returns the turn with its results or the user's
        reply. Raises once the episode has ended."""
        if self.done:
            raise RuntimeError(f"the episode has ended ({self.end_reason})")
        kind = turn_kind(text, calls, self.changed, self._rule)
        turn = Turn(len(self.turns), text, copy.deepcopy(calls), kind)
        if kind == CALL:
            if not calls:
                turn.results.append({"error": PARSE_ERROR})
            for call in calls or []:
                result, changed, injected = self._run(call)
                turn.results.append(result)
                turn.changed |= changed
                turn.injected |= injected
            self.changed |= turn.changed
        elif kind == QUESTION:
            turn.reply = user_reply(self.task)
        self.turns.append(turn)
        if kind == FINAL:
            self.end_reason = END_FINAL
        elif len(self.turns) >= self.max_turns:
            self.end_reason = END_TURN_CAP
        return turn

    def stop(self, reason: str) -> None:
        """End the episode from outside (the rollout's context cap)."""
        if reason not in CAPPED:
            raise ValueError(f"not a cap: {reason!r}")
        if not self.done:
            self.end_reason = reason

    def _run(self, call: dict) -> tuple[dict, bool, bool]:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return {"error": PARSE_ERROR}, False, False
        name, args = call["name"], call.get("arguments")
        if self.task.get("inject") and name == self.task["state_tool"] and not self._fired:
            self._fired = True
            return {"error": self.task["error"]}, False, True
        if name not in STATE_TOOLS:  # the look-ups and the calculator never write
            return self._execute(name, args, self.state), False, False
        before = whole_state_key(self.state)
        snapshot = copy.deepcopy(self.state)
        result = self._execute(name, args, self.state)
        if "error" in result:  # refused: undo any part it wrote (update_calendar_event
            self.state = snapshot  # sets the start time before it checks the date)
            return result, False, False
        return result, whole_state_key(self.state) != before, False


def replay(task: dict, turns: list[dict], end_reason: str | None = None,
           max_turns: int = MAX_TURNS, rule: str = QUESTION_RULE) -> Episode:
    """Run saved assistant turns (``{"text", "calls"}``) through a new episode;
    ``end_reason`` (the rollout's context cap) ends it if the turns didn't. Turns after
    the episode ends are ignored. ``rule``: the question rule's version (``"v0"`` only
    for a file written under it). Deterministic."""
    ep = Episode(task, max_turns, rule)
    for t in turns:
        if ep.done:
            break
        ep.assistant(t.get("text") or "", t.get("calls"))
    if end_reason is not None:
        ep.stop(end_reason)
    return ep


def goal_key(task: dict) -> tuple:
    """The goal state's key: the task's oracle path run from its initial state."""
    ep = replay(task, task["oracle"])
    if ep.end_reason != END_FINAL:
        raise ValueError(f"{task['id']}: the oracle path ends with {ep.end_reason}")
    return whole_state_key(ep.state)


# -- the checker -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    success: bool
    label: str  # one of LABELS
    end_reason: str | None
    right_state: bool
    questions: int
    asked_after_search: bool  # a question after an ambiguous search, before any share
    calls: int  # call attempts (a tag that didn't decode counts as one)
    failed_calls: int  # results that were errors (the injected one included)
    unnecessary_calls: int  # calls beyond the task's min_calls
    duplicate_changes: int  # a state-changing call repeated with the same arguments
    assistant_turns: int
    chain_followed: bool  # the chain's tools succeeded in order (descriptive)
    looked_up: bool  # every look-up found a record before the state call's first try
    questions_marked: int  # questions that end in "?" or "？" (ends_in_question_mark)


def _args_key(call: dict) -> str:
    return json.dumps(call.get("arguments"), sort_keys=True, default=str)


def asked_after_search(turns: list[Turn]) -> bool:
    """A question after a ``search_contacts`` result listing two or more contacts (any
    such search, not only one for the request's name) and before any ``share_document``
    call. Pure."""
    searched = shared = False
    for t in turns:
        if t.kind == QUESTION and searched and not shared:
            return True
        if t.kind != CALL:
            continue
        for call, result in zip(t.calls or [], t.results, strict=False):
            name = call.get("name") if isinstance(call, dict) else None
            if name == "share_document":
                shared = True
            elif (name == "search_contacts" and not shared
                  and len(result.get("contacts", [])) >= 2):
                searched = True
    return False


def _chain_followed(chain: list[str], turns: list[Turn]) -> bool:
    done = [c.get("name") for t in turns if t.kind == CALL
            for c, r in zip(t.calls or [], t.results, strict=False)
            if isinstance(c, dict) and "error" not in r]
    it = iter(done)
    return all(any(n == step for n in it) for step in chain)


def _found(result: dict) -> bool:
    """A look-up's result that names at least one record (an error, or ``{"documents":
    []}``, names none). Pure."""
    return "error" not in result and any(isinstance(v, list) and v for v in result.values())


def _looked_up(chain: list[str], turns: list[Turn]) -> bool:
    """Every look-up in ``chain`` (its tools but the last) found at least one record in
    a turn before the first turn that **attempts** the state-changing tool (``chain[-1]``),
    refused or injected included: arguments written in that turn, or repeated from it,
    were written before the result came back. Any order: H3's and
    H4's two look-ups are independent. Pure."""
    need, act = set(chain[:-1]), chain[-1]
    for t in turns:
        if t.kind != CALL:
            continue
        names = [c.get("name") if isinstance(c, dict) else None for c in t.calls or []]
        if act in names:
            break
        for name, r in zip(names, t.results, strict=False):
            if name in need and _found(r):
                need.discard(name)
    return not need


def unneeded_questions(turns: list[Turn]) -> int:
    """Questions the simulated user answered :data:`USER_NOTHING` ("You have everything
    you need."): the episode's own record of a question that bought nothing (each
    QUESTION turn's ``reply``, set by :func:`user_reply`). On an ask task the reply names
    the hidden choice, so none count there. Pure."""
    return sum(t.kind == QUESTION and t.reply == USER_NOTHING for t in turns)


def without_lookup(records: list[dict], verdicts: list[Verdict], key: str = "kind"
                   ) -> dict[str, tuple[int, int, int]]:
    """{group: (successes without the look-up, successes, tasks)}: the episodes that
    scored success though some look-up in the chain never found a record before the
    first try at the state-changing call. Pure; any arm's verdicts."""
    out: dict[str, list[int]] = {}
    for t, v in zip(records, verdicts, strict=True):
        n = out.setdefault(t[key], [0, 0, 0])
        n[0] += v.success and not v.looked_up
        n[1] += v.success
        n[2] += 1
    return {k: (a, b, c) for k, (a, b, c) in out.items()}


def check(task: dict, ep: Episode, goal: tuple | None = None) -> Verdict:
    """Score one episode (see the module docstring). ``goal``: :func:`goal_key`'s value,
    if the caller has it already."""
    if not ep.done:
        raise ValueError("check() needs an ended episode (a final message or a cap)")
    goal = goal_key(task) if goal is None else goal
    turns = ep.turns
    right = whole_state_key(ep.state) == goal
    questions = sum(t.kind == QUESTION for t in turns)
    after = asked_after_search(turns)
    calls = sum(max(1, len(t.calls or [])) for t in turns if t.kind == CALL)
    failed = sum("error" in r for t in turns if t.kind == CALL for r in t.results)
    seen: set[tuple[str, str]] = set()
    dups = 0
    for t in turns:
        if t.kind != CALL:
            continue
        for c, r in zip(t.calls or [], t.results, strict=False):
            if not isinstance(c, dict) or c.get("name") not in STATE_TOOLS or "error" in r:
                continue
            key = (c["name"], _args_key(c))
            dups += key in seen
            seen.add(key)
    if ep.end_reason != END_FINAL:
        label = CAPPED[ep.end_reason]
    elif not right:
        label = WRONG_STATE
    elif task["ask_needed"]:
        label = SUCCESS if after else (GUESSED_RIGHT if questions == 0 else ASKED_WRONG_TIME)
    elif task["kind"] == TWIN:
        label = SUCCESS if questions == 0 else ASKED_NEEDLESSLY
    else:
        label = SUCCESS
    return Verdict(
        success=label == SUCCESS, label=label, end_reason=ep.end_reason, right_state=right,
        questions=questions, asked_after_search=after, calls=calls, failed_calls=failed,
        unnecessary_calls=max(0, calls - task["min_calls"]), duplicate_changes=dups,
        assistant_turns=len(turns), chain_followed=_chain_followed(task["chain"], turns),
        looked_up=_looked_up(task["chain"], turns),
        questions_marked=sum(t.kind == QUESTION and ends_in_question_mark(t.text)
                             for t in turns))
