"""toolace-overlap: how close ToolACE (the SFT training data) is to our two test sets.

Post 9 (section 4) says the test sets' requests never appear in training. This module
measures that, and how far the *tools* overlap, from saved files only (no model):

1. **Requests, verbatim.** A request is normalized by :func:`norm_text` (runs of
   whitespace collapsed to one space, lowercased) and looked up among every user
   turn of the real SFT set (``data/sft/real.jsonl``). Asked of our 1,000 test
   requests and of every BFCL eval item's user turn(s).
2. **Our 11 tools by name.** A tool name is normalized by :func:`norm_name`
   (lowercased, everything but a-z and 0-9 removed), so ``get_stock_price`` and
   ``Get Stock Price`` are the same name. For each of our tools: the training rows
   whose tool list has that exact normalized name, and the rows whose tool list has
   a name containing the tool's keyword (:data:`KEYWORDS`), a rough "same kind" signal.
3. **BFCL eval items offering a function ToolACE also names.** A BFCL function's
   name is taken as its last dotted part (``math.factorial`` -> ``factorial``),
   normalized the same way (:func:`bfcl_name`); ToolACE's names are kept whole.

Pure helpers are unit-tested in ``tests/test_overlap.py``; :func:`run` is the command.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# Our tool -> the keyword whose presence in a ToolACE tool name counts as "same kind".
# A stem where the word has forms (calculate/calculator, translate/translation).
KEYWORDS: dict[str, str] = {
    "calculator": "calculat",
    "search_contacts": "contact",
    "get_calendar_event": "calendar",
    "create_calendar_event": "calendar",
    "search_documents": "document",
    "send_email": "email",
    "delete_calendar_event": "calendar",
    "get_weather": "weather",
    "set_reminder": "reminder",
    "get_stock_price": "stock",
    "translate_text": "translat",
}
N_EXAMPLES = 4  # example names printed per keyword: the most-offered first
N_SHARED = 8  # shared BFCL/ToolACE names printed: those in the most BFCL items first


# -- normalization ---------------------------------------------------------------------


def norm_name(name: str) -> str:
    """A tool name lowercased, with everything but a-z and 0-9 removed."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def bfcl_name(name: str) -> str:
    """A BFCL function name's last dotted part, normalized (``math.factorial`` -> ``factorial``)."""
    return norm_name(name.split(".")[-1])


def norm_text(text: str) -> str:
    """A request with runs of whitespace collapsed to one space, trimmed, lowercased."""
    return " ".join(text.split()).lower()


def read_jsonl(path: Path) -> list[dict]:
    """One record per line; split on "\\n" only (``splitlines`` also splits on U+0085)."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()]


def user_texts(messages: list[dict]) -> list[str]:
    """The normalized text of each user turn whose content is a string."""
    return [norm_text(m["content"]) for m in messages
            if m.get("role") == "user" and isinstance(m.get("content"), str)]


# -- the training side -----------------------------------------------------------------


@dataclass(frozen=True)
class Training:
    """What every section reads from the training rows, computed once."""

    rows: int
    row_names: tuple[frozenset[str], ...]  # each row's normalized tool names
    name_rows: Counter  # normalized name -> rows offering it
    spelling: dict[str, str]  # normalized name -> its most common original spelling
    users: frozenset[str]  # every user turn, normalized
    repeated_firsts: int  # rows whose first user turn is also another row's first
    repeated_texts: int  # distinct first user turns that occur in 2+ rows


def index(rows: list[dict]) -> Training:
    """Index training rows (each with ``tools`` and ``messages``)."""
    row_names = []
    raw: dict[str, Counter] = defaultdict(Counter)
    users: set[str] = set()
    firsts: Counter = Counter()
    for r in rows:
        names = set()
        for t in r["tools"]:
            name = t["function"]["name"]
            raw[norm_name(name)][name] += 1
            names.add(norm_name(name))
        row_names.append(frozenset(names))
        texts = user_texts(r["messages"])
        users.update(texts)
        if texts:
            firsts[texts[0]] += 1
    name_rows = Counter(n for names in row_names for n in names)
    spelling = {n: min(c, key=lambda s: (-c[s], s)) for n, c in raw.items()}
    return Training(len(rows), tuple(row_names), name_rows, spelling, frozenset(users),
                    sum(c for c in firsts.values() if c > 1),
                    sum(1 for c in firsts.values() if c > 1))


def verbatim_hits(texts: list[str], users: frozenset[str]) -> int:
    """How many of ``texts`` (raw) are, normalized, one of ``users`` (normalized)."""
    return sum(norm_text(t) in users for t in texts)


def items_with_verbatim(items_users: list[list[str]], users: frozenset[str]) -> int:
    """Items (each a list of normalized user texts) with any text among ``users``."""
    return sum(any(u in users for u in texts) for texts in items_users)


@dataclass(frozen=True)
class KindCount:
    keyword: str
    names: tuple[str, ...]  # normalized names containing the keyword, most-offered first
    rows: int  # rows offering at least one of them (a row counts once)


def kind_count(train: Training, keyword: str) -> KindCount:
    """The training names containing ``keyword`` and the rows offering any of them."""
    names = sorted((n for n in train.name_rows if keyword in n),
                   key=lambda n: (-train.name_rows[n], n))
    rows = sum(any(keyword in n for n in names_) for names_ in train.row_names)
    return KindCount(keyword, tuple(names), rows)


def items_sharing(items_names: list[list[str]], names: Counter | set | frozenset) -> int:
    """Items (each a list of raw BFCL function names) offering any name in ``names``."""
    return sum(any(bfcl_name(n) in names for n in fns) for fns in items_names)


def shared_names(items_names: list[list[str]], names: Counter | set | frozenset
                 ) -> list[tuple[str, int]]:
    """(normalized name, items offering it) for each BFCL name ToolACE also has, the
    most items first, then by name. An item counts once per name."""
    c: Counter = Counter()
    for fns in items_names:
        c.update({bfcl_name(n) for n in fns if bfcl_name(n) in names})
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))


# -- the command -----------------------------------------------------------------------


def check_real_set(sha: str, expected: str, path: Path) -> None:
    """Stop (non-zero exit, nothing written) unless ``path`` is sft-data's real set: the
    overlap counts are only about the set the models were trained on."""
    if sha != expected:
        raise SystemExit(f"toolace-overlap: {path} has sha256 {sha[:16]}, not sft-data's "
                         f"real set ({expected[:16]}); regenerate it with "
                         "`tinytools sft-data` before counting overlap")


def run(root: Path) -> None:
    import hashlib

    from . import bfcl, tasks, tools
    from .cli import _load_or_make_tasks
    from .report import Report
    from .sft import SET_SHA256

    real_path = root / "data" / "sft" / "real.jsonl"
    sha = hashlib.sha256(real_path.read_bytes()).hexdigest()
    check_real_set(sha, SET_SHA256["real.jsonl"], real_path)
    train = index(read_jsonl(real_path))
    splits = _load_or_make_tasks(tasks.DEFAULT_SEED)
    test, ours_train = splits["test"], splits["train"]
    items = {cat: bfcl.load_items(cat, None, split="eval") for cat in bfcl.CATEGORIES}

    rep = Report("tinytools toolace-overlap", out=root / "outputs" / "toolace-overlap.txt")
    rep.header()

    rep.section("The training data")
    rep.kv("file", str(real_path.relative_to(root)))
    rep.kv("sha256", sha[:16])
    rep.kv("  is sft-data's real set", sha == SET_SHA256["real.jsonl"])
    rep.kv("rows", train.rows)
    rep.kv("distinct tool names (normalized)", len(train.name_rows))
    rep.kv("distinct user turns (normalized)", len(train.users))

    rep.section("Training requests vs test requests")
    rep.note("Rule: a request is found if, with runs of whitespace collapsed to")
    rep.note("one space and lowercased, it equals a user turn of a training row.")
    rep.blank()
    rep.kv(f"our test requests (n={len(test)})",
           f"{verbatim_hits([t['request'] for t in test], train.users)} found")
    rows = []
    for cat, its in items.items():
        n = items_with_verbatim([user_texts(it.messages) for it in its], train.users)
        rows.append([cat, len(its), n])
    rep.blank()
    rep.note("BFCL eval items, by category (found: any of its user turns):")
    rep.table(["category", "items", "found"], rows)
    rep.blank()
    rep.note("Contrast: the same rule where repeats exist, and where our task")
    rep.note("generator keeps them out:")
    rep.kv("  ToolACE rows repeating a request", f"{train.repeated_firsts} (first user turns; "
           f"{train.repeated_texts} texts)")
    trs = frozenset(norm_text(t["request"]) for t in ours_train)
    rep.kv(f"  test in our train (n={len(ours_train)})",
           f"{verbatim_hits([t['request'] for t in test], trs)} found")

    rep.section("Our 11 tools by name in the training data")
    rep.note("same name: rows offering a tool with exactly this normalized name")
    rep.note("(lowercased, all but a-z and 0-9 removed: Get Stock Price is")
    rep.note("get_stock_price). rows: rows offering any tool whose normalized")
    rep.note("name contains the keyword (a row counts once); names: how many")
    rep.note(f"distinct such names. Out of {train.rows} rows.")
    rep.blank()
    kinds = {kw: kind_count(train, kw) for kw in dict.fromkeys(KEYWORDS.values())}
    table = []
    for name in list(tools.TOOL_NAMES) + list(tools.DISTRACTOR_NAMES):
        k = kinds[KEYWORDS[name]]
        role = "task tool" if name in tools.TOOL_NAMES else "distractor"
        table.append([name, role, train.name_rows.get(norm_name(name), 0), k.keyword,
                      k.rows, len(k.names)])
    rep.table(["tool", "role", "same name", "keyword", "rows", "names"], table)
    rep.blank()
    rep.note("A keyword match is a rough \"same kind\" signal: it also catches")
    rep.note("tools of another kind that share the word. The most-offered names")
    rep.note("per keyword, as spelled in ToolACE, so a reader can judge:")
    for kw, k in kinds.items():
        shown = "; ".join(train.spelling[n] for n in k.names[:N_EXAMPLES])
        rep.kv(f"  {kw}", shown, width=10, wrap=True)

    rep.section("BFCL eval items offering a function ToolACE also names")
    rep.note("A BFCL function's name: its last dotted part (math.factorial is")
    rep.note("factorial), normalized as above; found if a training row offers a")
    rep.note("tool with that normalized name.")
    rep.blank()
    items_names = {cat: [[f["name"] for f in it.prompt_functions] for it in its]
                   for cat, its in items.items()}
    rows = [[cat, items_sharing(names, train.name_rows), len(names)]
            for cat, names in items_names.items()]
    rows.append(["all", sum(r[1] for r in rows), sum(r[2] for r in rows)])
    rep.table(["category", "items sharing a name", "items"], rows)
    every = [fns for names in items_names.values() for fns in names]
    shared = shared_names(every, train.name_rows)
    rep.blank()
    rep.kv("distinct shared names", len(shared))
    rep.note(f"The {N_SHARED} in the most BFCL items (BFCL items / ToolACE rows):")
    rep.table(["name (normalized)", "BFCL items", "ToolACE rows"],
              [[n, c, train.name_rows[n]] for n, c in shared[:N_SHARED]])
    rep.close()
