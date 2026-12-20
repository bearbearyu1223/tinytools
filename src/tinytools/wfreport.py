"""``tinytools tasks --workflows``: post 11's workflow splits, their hashes and the
generator checks (plan §3e, §6).

Writes ``data/tasks/workflows-<split>.jsonl`` and the capture
``outputs/tasks-workflows.txt``. Prints the split sizes by family and kind, the
records each task brings, the injected share per kind and split, the ask tasks and
their twins, the chains and the held-out chains and their dependencies as played (under
the ID-keyed tools, D26 (a): :func:`idtasks.played_splits`; H1 is H3's chain), the shortcut rows
(no look-up, memorised look-up, computes in its head, never ask, always ask) scored by
the episode checker (as played too), the successes without the look-up, the requests that state a
looked-up value, the single-feature rules against the base rate, the offered tools, an
example per kind, the splits' overlap, the pools and the files' hashes.

**The build fails** (exit status 1, after the whole report prints) unless every check
holds: each held-out chain is no training chain, every call in it is made in some
training chain, and it has a dependency (look-up -> the call that needs its result)
no training task has; the no-look-up row (on test and train) and the memorised
look-up row (built from train's oracle calls, on test) succeed on at most 10% of every
kind's tasks (dev and "computes in its head" are printed as information); no F3, H2 or
H4 request states the looked-up event's time, day or length in a common format; every
single-feature rule is within 10 points of its label's base rate in accuracy and
balanced accuracy; every oracle path passes the checker and looks up before it
changes the state; the splits share no request and no template + slots. The files' hashes are printed beside the pinned ones
(:data:`workflows.PINNED_SHA256`, which ``tests/test_workflows.py`` keeps).
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

from . import episodes, progress, tasks, tools
from . import idtasks as IT
from . import workflows as wf
from .bfclfuncs import count_pct
from .report import WIDTH, Report


def _pct(a: int, b: int) -> str:
    return f"{100.0 * a / b:.1f}%" if b else "-"


def _chain_lines(rep: Report, label: str, chain: tuple[str, ...] | list[str]) -> None:
    """``label`` then the chain, broken at an arrow to fit the width."""
    lead = f"  {label:<10} "
    line = lead
    for i, name in enumerate(chain):
        piece = name if i == 0 else f" -> {name}"
        if len(line) + len(piece) > WIDTH and line.strip():
            rep.print(line.rstrip())
            line = " " * len(lead) + piece.lstrip()
        else:
            line += piece
    rep.print(line.rstrip())


def run(root: Path, tasks_dir: Path, outputs: Path, seed: int = wf.DEFAULT_SEED) -> int:
    """Generate, write and report; 0 if every generator check holds, else 1."""
    progress.status("generating the workflow splits")
    splits = wf.generate(seed)
    directory = tasks_dir if seed == wf.DEFAULT_SEED else tasks_dir / f"seed{seed}"
    paths = wf.write(splits, directory)
    suffix = "" if seed == wf.DEFAULT_SEED else f"-seed{seed}"
    rep = Report("tinytools tasks --workflows", out=outputs / f"tasks-workflows{suffix}.txt")
    rep.header()
    names = list(splits)
    main = list(wf.SPLITS)
    train, test = splits["train"], splits["test"]
    checks: list[tuple[str, bool]] = []

    rep.section("Workflows: tasks by family and split")
    rows = []
    for k in wf.KINDS:
        rows.append([k.name, *[sum(t["kind"] == k.name for t in splits[s]) for s in names]])
    rows.append(["total", *[len(splits[s]) for s in names]])
    rep.table(["kind", *names], rows)
    rep.note(f"seed {seed}. {wf.SAMPLE_SPLIT} is a seeded sample of train. F1-F5 train "
             "and test; H1-H4 (held-out chains) test only. Dev holds the training "
             "families only. From the kinds' calls and chains on, the tasks are as "
             "played, under the ID-keyed tools (D26 (a), idtasks.played_all): H1 is "
             f"{IT.H1_LABEL}, H3's chain, with search_contacts offered. The held-out "
             "chains, the shortcut rows, the oracle paths and the offered tools read "
             "them; the requests, records, injected failures and asking are the same "
             "either way.", wrap=True)

    rep.section("Records each task brings (tasks with any)")
    rows = []
    for s in names:
        rows.append([s, *[sum(bool(t[f]) for t in splits[s]) for f in
                          ("extra_documents", "extra_contacts", "extra_events")]])
    rep.table(["split", "documents", "contacts", "events"], rows)
    rep.note("Train looks up post 9's workspace. Each dev and test task adds the record "
             "it looks up (a document, a contact, an event), with words no fixed record "
             "and no train task uses, so no train oracle call holds its answer; H1's "
             "contact (named in full) and H2's and H4's events are post 9's (no train "
             "path writes those events' days). F5's added contacts make its ask tasks "
             "(train's from other names than dev's and test's).", wrap=True)

    rep.section("What each kind asks for, and its oracle path")
    progress.status("converting test, dev and train to the ID-keyed tools (as played)")
    played = IT.played_all(splits, seed)
    rows, chains = [], {}
    for k in wf.KINDS:  # each kind's first test task, as played
        rec = next(t for t in played["test"] if t["kind"] == k.name)
        chains[k.name] = rec["chain"]
        rows.append([k.name, len(rec["chain"]), rec["oracle_turns"] - rec["inject"],
                     rec.get("label", k.label)])
    rep.table(["kind", "calls", "turns", "what the request needs"], rows)
    rep.note("calls: the fewest calls (the oracle's); an injected failure adds a "
             "retry (min_calls counts it). turns: the fewest assistant turns that "
             "succeed, the oracle's, without a failure: the look-ups (H1's, H3's and "
             "H4's two are independent, so one turn), the change, a final message, and "
             "F5's question.", wrap=True)
    rep.blank()
    for k in wf.KINDS:
        _chain_lines(rep, k.name, chains[k.name])

    rep.section("The injected failure (per task, from the task's seed)")
    rows = []
    for k in wf.KINDS:
        rows.append([k.name, *[_injected(splits[s], k.name) for s in main]])
    rows.append(["all", *[count_pct(sum(t["inject"] for t in splits[s]), len(splits[s]))
                          for s in main]])
    rep.table(["kind", *main], rows)
    rep.note("the first call to the kind's last tool returns {\"error\": ...} and")
    rep.note("changes nothing; a retry runs normally. A share of 25% of each kind")
    rep.note("in each split (rounded half up), the tasks with the lowest draw from")
    rep.note("their seed: a group, its oracle path and every arm meet the same one.")
    inj = [t for t in test if t["inject"]]
    unseen = sum(t["error"] == episodes.ERROR_UNSEEN for t in inj)
    rep.kv("train and dev wording", f'"{episodes.ERROR_SEEN}"', wrap=True)
    rep.kv("test: unseen wording", f"{unseen} of {len(inj)} injected tasks", wrap=True)
    rep.kv("  the unseen wording", f'"{episodes.ERROR_UNSEEN}"', wrap=True)

    rep.section("Asking: the ask tasks (F5) and their twins")
    rows = []
    for s in names:
        mine = [t for t in splits[s] if t["family"] == "F5"]
        asks = [t for t in mine if t["ask_needed"]]
        rows.append([s, len(asks), len(mine) - len(asks),
                     sum(len(t["hidden"]["matches"]) == 2 for t in asks),
                     sum(len(t["hidden"]["matches"]) == 3 for t in asks)])
    rep.table(["split", "ask", "twin", "2 matches", "3 matches"], rows)
    rep.kv("guess baseline on test (1/hits)", f"{100 * wf.guess_baseline(test):.1f}%")
    rep.note("ask: the first name matches 2 or 3 contacts the task adds to the")
    rep.note("episode's contacts (the fixed list has no shared first names); twin:")
    rep.note("it matches one. Each ask task is drawn with a twin of the same")
    rep.note("template and first name (another document), so the request alone")
    rep.note("can't tell them apart. The user names the hidden choice when asked")
    rep.note(f'on an ask task, and says "{episodes.USER_NOTHING}" otherwise.')
    rep.note("guess baseline: a uniform guess's chance of the right person.")

    rep.section("Held-out chains and their dependencies (a build check)")
    cc = IT.played_chain_checks(played)  # as played (D26 (a)), as idtasks checks them
    rows = [[c.family, c.seen_in_training, c.every_call_trained, len(c.new_edges),
             len(c.trained_edges)] for c in cc]
    rep.table(["held out", "chain trained", "every call trained", "new deps",
               "trained deps"], rows)
    rep.blank()
    for c in cc:
        line = "new " + ", ".join(_edge(e) for e in c.new_edges)
        if c.trained_edges:
            line += "; beside trained " + ", ".join(
                f"{_edge(e)} ({_trained_by(played['train'], e)})" for e in c.trained_edges)
        if c.same_chain_as:
            line += "; the same chain as " + ", ".join(c.same_chain_as) + (
                " (by design)" if c.same_chain_as == c.expected_same else "")
        rep.note(f"{c.family}  {line}", wrap=True)
    rep.note("a dependency: a look-up whose result the state-changing call needs "
             "(look-up -> call). Under the ID-keyed tools a share needs the contact's "
             "id, which only search_contacts returns, so H1 is H3's chain on a "
             "workspace contact named in full (D26 (a)). A family's two look-ups don't "
             "depend on each other (the oracle makes them in one turn), so each such "
             "family pairs one new dependency with one trained in F4 or F5. "
             f"{_dependency_summary(cc)} chain trained: some training task makes the "
             "same calls in order. Every call is offered in posts 9-10's tool lists; "
             "what's new is the dependency.", wrap=True)
    ok = all(c.ok for c in cc)
    checks.append(("held-out: chain untrained, calls trained, a new dependency", ok))

    rep.section("Shortcut rows on test (scored by the episode checker)")
    progress.status("scoring the oracle paths and the shortcut rows")
    memo = IT.memo_tables(played["train"])
    goal = {s: wf.goals(played[s]) for s in main}
    oracle_all = {s: wf.score(played[s], lambda t: t["oracle"], goal[s]) for s in main}
    sc = {name: {s: wf.score(played[s], lambda t, n=name: IT.shortcut_turns(n, t, memo),
                             goal[s])
                 for s in main if s in wf.OWN_SPLITS or name != wf.MEMORISED}
          for name in wf.SHORTCUTS}
    heads = ["oracle", "no look-up", "memorised", "in head", "never ask", "always ask"]
    by_row = [oracle_all, *[sc[n] for n in wf.SHORTCUTS]]

    def rate(vs, kind, s="test"):
        a, b = wf.success_by(played[s], vs[s]).get(kind, (0, 0))
        return _pct(a, b)
    rows = [[k.name, *[rate(vs, k.name) for vs in by_row]] for k in wf.KINDS]
    rep.table(["kind", *heads], rows)
    asks = [(t, v) for t, v in zip(played["test"], sc[wf.NEVER_ASK]["test"], strict=True)
            if t["kind"] == wf.ASK]
    guessed = sum(v.label == episodes.GUESSED_RIGHT for _, v in asks)
    rep.kv("never ask on F5 ask: guessed right", f"{count_pct(guessed, len(asks))}")
    rep.kv("  guess baseline (1/hits)", f"{100 * wf.guess_baseline(test):.1f}%")
    rep.note("no look-up: the state-changing call straight from the request (titles "
             "as the request words them, the name or phrase it uses where the id goes "
             "(no request holds an id), every value it states; a time it "
             f"would read: the calendar's commonest start, {wf.commonest_start()}, moved "
             "by F3's shift; an unknown date: the clock's), once more if it fails, then "
             "\"Done.\". memorised: the same, with the id train's oracle calls wrote "
             "for the request's phrase or first name (the commonest; for one train "
             "never had, as no look-up); on H1-H4 also the whole title per phrase and "
             "the event's title and start per event name. Ids are drawn per task, so a "
             "remembered id names another task's record. in head (computes in its head): as the first row, but a time "
             "the request states is moved by its shift or gap; no request here states "
             "one, so the two rows agree, and a template that stated one would fail "
             "the build. never ask: the oracle path without F5's question, sharing with the "
             "first match's id. always ask (F5's template only): asks after the search, then "
             "shares.", wrap=True)

    rep.section("Skipping the look-up (build checks on test and train)")
    rows = []
    for name in wf.SKIP_ROWS:
        for s in main:
            if s not in sc[name]:
                continue
            got = wf.success_by(played[s], sc[name][s])
            worst = max(((100.0 * a / b, k) for k, (a, b) in got.items()),
                        key=lambda x: (x[0], x[1]))
            role = "check" if s in wf.LIMIT_SPLITS.get(name, ()) else "info"
            rows.append([name, s, f"{worst[0]:.1f}%", worst[1] if worst[0] else "-", role])
    rep.table(["row", "split", "largest", "kind", "role"], rows)
    lim = f"{wf.NO_LOOKUP_LIMIT:g}%"
    for name, where in wf.LIMIT_SPLITS.items():
        worst = max(100.0 * a / b for s in where
                    for a, b in wf.success_by(played[s], sc[name][s]).values())
        ok = worst <= wf.NO_LOOKUP_LIMIT
        rep.kv(f"at most {lim}: {SHORT[name]}", ok)
        checks.append((f"{name} at most {lim} of any kind", ok))
    contrast = wf.score(played["train"], lambda t: IT.shortcut_turns(wf.MEMORISED, t, memo),
                        goal["train"])
    trained = [k.name for k in wf.KINDS if not k.held_out]
    got = wf.success_by(played["train"], contrast)
    rep.kv("memorised, on train itself", ", ".join(
        f"{k} {100.0 * got[k][0] / got[k][1]:.0f}%" for k in trained), wrap=True)
    memo_names = wf.memo_tables(train)  # the contrast by name: the tables can recall
    by_name = wf.success_by(train, wf.score(
        train, lambda t: wf.shortcut_turns(wf.MEMORISED, t, memo_names), wf.goals(train)))
    rep.kv("  by name (as generated)", ", ".join(
        f"{k} {100.0 * by_name[k][0] / by_name[k][1]:.0f}%" for k in trained), wrap=True)
    rep.note("largest: the kind where the row succeeds most, per split. check: the "
             "build needs it at most the limit; info: printed only. Dev's 20-40 tasks "
             "per kind resolve the limit only in whole tasks (2 of 20 passes, 3 fails), "
             "so dev is information. The memorised row's tables come from train: on "
             "train it is the contrast. By name, each train task's answer is in the "
             "table (F5's twins share first names, F5's ask tasks need the user's "
             "reply); as played, a phrase's id is the one train's oracle wrote most, "
             "and each task draws its own ids, so it rarely names this task's record. "
             "in head is information; the next section is the check it stood for.",
             wrap=True)
    rep.blank()
    rep.print("  Succeeded without the look-up (test): of the successes, those whose")
    rep.print("  look-ups did not all answer before the state changed (eval prints it")
    rep.print("  per arm, episodes.without_lookup)")
    rep.blank()
    wl = [episodes.without_lookup(played["test"], vs["test"]) for vs in by_row[:4]]
    rows = [[k.name, *[f"{w[k.name][0]} of {w[k.name][1]}" for w in wl]] for k in wf.KINDS]
    rep.table(["kind", *heads[:4]], rows)
    n_or = sum(len(v) for v in oracle_all.values())
    good = sum(x.success for v in oracle_all.values() for x in v)
    rep.kv("oracle paths that pass the checker", f"{good:,} of {n_or:,} (test, dev, train)")
    checks.append(("every oracle path passes the checker", good == n_or))
    looked = sum(x.looked_up for v in oracle_all.values() for x in v)
    rep.kv("oracle paths that look up first", f"{looked:,} of {n_or:,}")
    checks.append(("every oracle path looks up first", looked == n_or))

    rep.section("Requests that state what the look-up gives (a build check)")
    rows = []
    bad = 0
    for s in main:
        got = wf.stating(splits[s])
        for kind in (k for k in wf.STATED_KINDS if k in got):
            n, tm, dy, ln = got[kind]
            rows.append([kind, s, n, tm, dy, ln])
            bad += tm + dy + ln
    rep.table(["kind", "split", "tasks", "a time", "a day", "a length"], rows)
    rep.note("F3, H2 and H4 look up an event: its start, its end, its day and its "
             "length must come from the result. Each request is searched (its own "
             "shift, gap, length and title masked) for every common way to write them: "
             "15:00, 3:00pm, 3pm, 3 pm, 3 p.m., 15h, 15h30, 15.30, three o'clock, half "
             "past three, quarter to four, noon; 2026-03-18, March 18, Mar 18, 18 March, "
             "March 18th, the 18th of March, 3/18, 03/18, 18/3, Wednesday; 45 minutes, "
             "45-minute, 45 min, an hour, 1.5 hours, an hour and a half.", wrap=True)
    rep.kv("requests that state one", bad)
    checks.append(("no F3/H2/H4 request states the looked-up value", bad == 0))

    rep.section("Single-feature rules vs the base rate (a build check)")
    rules = wf.feature_rules(train, test)
    rows = [[r.label, r.feature, f"{r.accuracy:.1f}", f"{r.base_rate:.1f}",
             f"{r.balanced:.1f}", r.ok] for r in rules]
    rep.table(["label", "feature", "rule %", "base %", "balanced %", "within 10"], rows)
    for label, scope in wf.LABEL_SCOPE.items():
        n = next(r.n for r in rules if r.label == label)
        rep.note(f"{label}: on {scope} ({n} test tasks)", wrap=True)
    rep.note("rule: for each value of the feature, the label whose share among")
    rep.note("train's tasks with that value is furthest above its share of all of")
    rep.note("train (so a rate shift on a 25% label shows); the train majority for")
    rep.note("a value train never had. Scored on test.")
    rep.note("base: the train majority for every task. balanced: the mean of the")
    rep.note("rule's recall on each class (any constant's is 50%). within 10: both")
    rep.note("at most 10 points above the base (50% for balanced). features: the")
    rep.note("first verb, the domains named (documents, calendar, contacts), the")
    rep.note("first name of someone named by first name only, the template.")
    ok = all(r.ok for r in rules)
    checks.append(("every single-feature rule within base + 10", ok))

    rep.section("Offered tools")
    rows = []
    for s in main:
        n = [len(t["tools"]) for t in played[s]]
        rows.append([s, min(n), max(n), f"{sum(n) / len(n):.2f}",
                     sum(any(x in tools.DISTRACTOR_NAMES for x in t["tools"])
                         for t in played[s]),
                     sum("cancel_calendar_event" in t["tools"] for t in played[s])])
    rep.table(["split", "min", "max", "mean", "a distractor", "cancel offered"], rows)
    in_chain = sum("cancel_calendar_event" in t["chain"] for s in main for t in played[s])
    rep.kv("cancel_calendar_event in a chain", in_chain)
    rep.note("offered: the chain's tools and 1-3 others (post 9's other tools,")
    rep.note("the operation tools, the distractors), shuffled.")

    rep.section("Examples from test (the first of each kind, by id)")
    by_id = sorted(test, key=lambda t: t["id"])
    for k in wf.KINDS:
        t = next(x for x in by_id if x["kind"] == k.name)
        rep.note(f"{k.name} ({t['id']}{', injected' if t['inject'] else ''}):")
        rep.note(f"  {t['request']}", wrap=True)

    rep.section("The splits are disjoint")
    rows = [[pair, a, b] for pair, a, b in wf.overlap(splits)]
    progress.status("post 9's and post 10's splits, for the text overlap")
    from . import onetool_tasks as ot

    post9 = tasks.generate(seed)
    one = ot.generate(seed, post9=post9)
    p9 = {t["request"] for s in tasks.SPLITS for t in post9[s]}
    p10 = {t["request"] for s in ot.SPLITS for t in one[s]}
    for s in main:
        mine = {t["request"] for t in splits[s]}
        rows.append([f"{s} / posts 9, 10", f"{len(mine & p9)}, {len(mine & p10)}", "-"])
    rep.table(["splits", "same text", "same template+slots"], rows)
    ok = all(a == 0 and b == 0 for _, a, b in wf.overlap(splits))
    checks.append(("splits share no request, no template+slots", ok))

    rep.section("Pools: big enough for test + dev + train")
    rows = []
    for kind, cands, drawn in _pools(splits, seed):
        rows.append([kind, cands, drawn, f"{cands / drawn:.2f}"])
    rep.table(["pool", "candidates", "drawn", "ratio"], rows)
    rep.note("candidates: distinct requests; F5: (ask, twin) pairs. train: the pool")
    rep.note("on post 9's records, drawn by train; own: the pool with records of")
    rep.note("their own, drawn by test then dev; test: a held-out family's. Test is")
    rep.note("drawn first, so it never depends on train's size.")

    rep.section("Files (regenerated byte for byte from the seed)")
    rows = []
    for s in names:
        h = wf.sha256(splits[s])
        pinned = wf.PINNED_SHA256.get(s) if seed == wf.DEFAULT_SEED else None
        rows.append([s, len(splits[s]), h[:16], "-" if pinned is None else h == pinned])
    rep.table(["split", "tasks", "sha256 (first 16)", "pinned"], rows)
    rep.note(f"files: {_rel(paths[wf.FILE_PREFIX + 'test'].parent, root)}/"
             f"{wf.FILE_PREFIX}<split>.jsonl")
    if seed == wf.DEFAULT_SEED:
        post9_ok = all(hashlib.sha256(tasks.jsonl_bytes(post9[s])).hexdigest() == h
                       for s, h in ot.POST9_SHA256.items())
        rep.kv("post 9's split hashes unchanged", post9_ok)

    rep.section("Generator checks (the build fails unless all hold)")
    rep.table(["check", "holds"], [[name, ok] for name, ok in checks])
    failed = [name for name, ok in checks if not ok]
    rep.kv("all hold", not failed)
    rep.close()
    if failed:
        progress.status("generator checks failed: " + "; ".join(failed))
        return 1
    return 0


EDGE_NAMES = {"search_documents": "documents", "search_contacts": "contacts",
              "get_calendar_event": "event", "share_document": "share",
              "create_calendar_event": "create", "update_calendar_event": "update",
              "rename_document": "rename", "delete_document": "delete",
              "update_contact": "update contact"}


def _edge(e: tuple[str, str]) -> str:
    return f"{EDGE_NAMES.get(e[0], e[0])} -> {EDGE_NAMES.get(e[1], e[1])}"


def _dependency_summary(cc: list) -> str:
    """Each new dependency and the held-out families that test it, alone (no trained
    dependency beside it) or beside a trained look-up, from the chain checks. Pure."""
    edges = list(dict.fromkeys(e for c in cc for e in c.new_edges))
    parts = []
    for e in edges:
        alone = [c.family for c in cc if e in c.new_edges and not c.trained_edges]
        beside = [c.family for c in cc if e in c.new_edges and c.trained_edges]
        how = ([f"alone ({', '.join(alone)})"] if alone else []) + \
            ([f"beside a trained look-up ({', '.join(beside)})"] if beside else [])
        parts.append(f"{_edge(e)}, {' and '.join(how)}")
    n = {1: "One new dependency", 2: "Two new dependencies"}.get(
        len(edges), f"{len(edges)} new dependencies")
    return f"{n} in all: " + "; ".join(parts) + "."


def _trained_by(train: list[dict], e: tuple[str, str]) -> str:
    return "/".join(sorted({t["family"] for t in train if e in wf.edges_of(t)}))


SHORT = {wf.NO_LOOKUP: "no look-up", wf.MEMORISED: "memorised",
         wf.HEAD: "in head"}


def _injected(records: list[dict], kind: str) -> str:
    mine = [t for t in records if t["kind"] == kind]
    return count_pct(sum(t["inject"] for t in mine), len(mine)) if mine else "-"


def _pools(splits: dict[str, list[dict]], seed: int) -> list[tuple[str, int, int]]:
    """(pool, distinct candidates, drawn) for train's pools (post 9's records) and dev's
    and test's (records of their own)."""
    out = []
    for own in (False, True):
        drawn_from = [s for s in wf.SPLITS if (s in wf.OWN_SPLITS) == own]
        for kind in wf.KIND:
            if kind == wf.TWIN or (wf.KIND[kind].held_out and not own):
                continue
            if kind == wf.ASK:
                tag = ":own" if own else ""
                pairs = wf._pool_f5_pairs(random.Random(f"{seed}:workflows:pool:F5{tag}"), own)
                cands = len({(a.request, b.request) for a, b in pairs})
                label = "F5 (pairs)"
            else:
                cands = len({c.request for c in wf.pool(kind, seed, own)})
                label = kind
            drawn = sum(t["kind"] == kind for s in drawn_from for t in splits[s])
            where = "test" if wf.KIND[kind].held_out else "own" if own else "train"
            out.append((f"{label}, {where}", cands, drawn))
    return out


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
