"""Post 11's workflow generator: pinned splits, sizes, the F5 pairs, the phrases, the
per-task injection, the oracle paths, the generator checks (each with a contrast case
that must fail) and ``tasks --workflows``'s capture."""

import copy
import random
from collections import Counter

import pytest

from tinytools import episodes as ep
from tinytools import tools
from tinytools import workflows as wf


@pytest.fixture(scope="module")
def splits():
    return wf.generate(0)


def test_pinned_and_deterministic(splits):
    again = wf.generate(0)
    for name, records in splits.items():
        assert wf.sha256(records) == wf.sha256(again[name]) == wf.PINNED_SHA256[name], name


def test_sizes(splits):
    for split, sizes in wf.SPLITS.items():
        fam = Counter(t["family"] for t in splits[split])
        assert dict(fam) == {f: n for f, n in sizes.items() if n}, split
    sample = Counter(t["family"] for t in splits[wf.SAMPLE_SPLIT])
    assert dict(sample) == wf.SAMPLE_SIZES
    for split in (*wf.SPLITS, wf.SAMPLE_SPLIT):
        k = Counter(t["kind"] for t in splits[split])
        assert k["F1 rename"] == k["F1 delete"] and k[wf.ASK] == k[wf.TWIN], split
    assert len(splits["test"]) == 1350 and len(splits["train"]) == 5000
    assert not any(t["held_out"] for s in ("train", "dev", wf.SAMPLE_SPLIT) for t in splits[s])


def test_train_sample_is_a_sample_of_train(splits):
    train = {t["id"]: t for t in splits["train"]}
    assert all(train[t["id"]] == t for t in splits[wf.SAMPLE_SPLIT])


def test_ids_and_task_seeds(splits):
    for split in wf.SPLITS:
        ids = [t["id"] for t in splits[split]]
        assert ids == [f"wf-{split}-{i:04d}" for i in range(len(ids))]
        assert all(t["task_seed"] == wf.task_seed(0, t["id"]) for t in splits[split])


# -- the F5 pairs: the request can't tell an ask task from its twin -----------------------------


def test_ask_and_twin_share_templates_and_first_names(splits):
    for split in (*wf.SPLITS,):
        ask = Counter((t["template"], t["slots"]["first"]) for t in splits[split]
                      if t["kind"] == wf.ASK)
        twin = Counter((t["template"], t["slots"]["first"]) for t in splits[split]
                       if t["kind"] == wf.TWIN)
        assert ask == twin, split


OWN_CONTACT_KINDS = {"F2", "F4", "H3", "H4"}  # dev's and test's own contact (F5: always)


def test_matches_come_from_the_episode_state(splits):
    base_words = {w for c in tools.contacts() for w in tools.words(c["name"])}
    for t in splits["test"] + splits["train"]:
        if t["family"] != "F5":
            own = t["split"] in wf.OWN_SPLITS and t["kind"] in OWN_CONTACT_KINDS
            assert len(t["extra_contacts"]) == own, t["id"]
            continue
        first = t["slots"]["first"]
        assert first.lower() not in base_words
        hits = tools.execute("search_contacts", {"query": first}, ep.initial_state(t))
        names = [c["name"] for c in hits["contacts"]]
        assert names == t["hidden"]["matches"]
        assert len(names) in ((2, 3) if t["ask_needed"] else (1,))
        assert t["hidden"]["contact"] in names


# -- phrases: a strict part of the title, found alone --------------------------------------------


def test_doc_phrases_are_strict_parts_found_alone():
    docs = [d["title"] for d in tools.documents()]
    for phrase, title in wf.doc_phrases():
        assert wf._content(phrase) < wf._content(title)
        hits = tools.execute("search_documents", {"query": phrase})["documents"]
        assert [d["title"] for d in hits] == [title]
        assert not any(tools._same_title(phrase, d) for d in docs)


def test_event_names_are_strict_parts_found_alone():
    for phrase, e in wf.event_phrases():
        hits = tools.execute("get_calendar_event", {"title": phrase})["events"]
        assert [x["id"] for x in hits] == [e["id"]]
        assert wf._content(phrase) < wf._content(e["title"])


@pytest.mark.parametrize("bad", [{"Release party": ["release party"]},  # the whole title
                                 {"Release party": ["review"]},  # not in the title
                                 {"Haircut": ["hair"]}])  # not a word of it
def test_event_names_refuse_a_bad_name(monkeypatch, bad):
    monkeypatch.setattr(wf, "EVENT_NAMES", bad)
    with pytest.raises(ValueError):
        wf.event_phrases()


def test_every_lookup_in_an_oracle_path_finds_one_record(splits):
    for t in splits["test"]:
        e = ep.Episode(t)
        for turn in t["oracle"]:
            out = e.assistant(turn["text"], turn["calls"])
            for c, r in zip(turn["calls"], out.results, strict=True):
                if c["name"] in ("search_documents", "get_calendar_event"):
                    assert len(next(iter(r.values()))) == 1, t["id"]
                elif c["name"] == "search_contacts":
                    n = len(t["hidden"]["matches"]) if t["family"] == "F5" else 1
                    assert len(r["contacts"]) == n, t["id"]


# -- per-task injection -----------------------------------------------------------------------


def test_injection_share_and_wording(splits):
    for split in wf.SPLITS:
        for kind in wf.KIND:
            mine = [t for t in splits[split] if t["kind"] == kind]
            if not mine:
                continue
            inj = [t for t in mine if t["inject"]]
            assert len(inj) == wf.inject_count(len(mine)), (split, kind)
            assert all(t["error"] is None for t in mine if not t["inject"])
            unseen = sum(t["error"] == ep.ERROR_UNSEEN for t in inj)
            if split == "test":
                assert unseen == (len(inj) + 1) // 2
            else:
                assert unseen == 0


def test_injection_follows_the_task_seed(splits):
    # the injected tasks of a kind are the ones with the lowest draw from their own seed
    for kind in wf.KIND:
        mine = [t for t in splits["test"] if t["kind"] == kind]
        draw = sorted(mine, key=lambda t: (random.Random(f"{t['task_seed']}:inject").random(),
                                           t["id"]))
        n = wf.inject_count(len(mine))
        assert all(t["inject"] for t in draw[:n]) and not any(t["inject"] for t in draw[n:])


@pytest.mark.parametrize("n,want", [(150, 38), (75, 19), (1000, 250), (500, 125), (40, 10),
                                    (20, 5), (2, 1), (1, 0)])
def test_inject_count(n, want):
    assert wf.inject_count(n) == want


def test_oracle_counts(splits):
    for t in splits["test"]:
        assert t["min_calls"] == len(t["chain"]) + t["inject"]
        calls = sum(len(turn["calls"]) for turn in t["oracle"])
        assert calls == t["min_calls"]
        # one look-up turn (H3's and H4's two look-ups are independent), the change, a
        # final message; a retry; F5's question
        assert t["oracle_turns"] == 3 + t["inject"] + t["ask_needed"]
        look = t["oracle"][0]["calls"]
        assert [c["name"] for c in look] == t["chain"][:-1]


def test_offered_tools(splits):
    for t in splits["test"] + splits["train"]:
        offered = t["tools"]
        assert len(offered) == len(set(offered))
        assert set(t["chain"]) <= set(offered)
        assert 1 <= len(offered) - len(set(t["chain"])) <= 3
        assert all(n in wf.EXTRAS for n in offered)
    assert not any("cancel_calendar_event" in t["chain"] for t in splits["train"])
    assert any("cancel_calendar_event" in t["tools"] for t in splits["train"])


# -- generator checks, each with a case that must fail ---------------------------------------------


def test_every_oracle_path_passes(splits):
    for split in wf.SPLITS:
        vs = wf.score(splits[split], lambda t: t["oracle"])
        assert all(v.success for v in vs), split


def test_held_out_chains(splits):
    cc = wf.chain_checks(splits["train"], splits["test"])
    assert [c.family for c in cc] == list(wf.HELD_OUT_FAMILIES)
    assert all(c.ok for c in cc)
    docs, event = ("search_documents", "share_document"), ("get_calendar_event",
                                                           "create_calendar_event")
    got = {c.family: (c.new_edges, c.trained_edges) for c in cc}
    assert got == {"H1": ((docs,), ()), "H2": ((event,), ()),
                   "H3": ((docs,), (("search_contacts", "share_document"),)),
                   "H4": ((event,), (("search_contacts", "create_calendar_event"),))}


def test_held_out_check_needs_a_new_dependency(splits):
    # with H1 trained, H3's only untrained link is the order of two independent look-ups:
    # no new dependency, so the check fails (review T1r R2-1)
    leaked = copy.deepcopy(next(t for t in splits["test"] if t["family"] == "H1"))
    cc = {c.family: c for c in wf.chain_checks(splits["train"] + [leaked], splits["test"])}
    assert not cc["H3"].seen_in_training and cc["H3"].every_call_trained
    assert cc["H3"].new_edges == () and not cc["H3"].ok


def test_held_out_chain_check_catches_a_trained_chain(splits):
    leaked = copy.deepcopy(next(t for t in splits["test"] if t["family"] == "H1"))
    cc = wf.chain_checks(splits["train"] + [leaked], splits["test"])
    assert not next(c for c in cc if c.family == "H1").ok
    # and a held-out call no training chain makes
    trimmed = [t for t in splits["train"] if t["kind"] != "F4"]  # create, never made
    cc = wf.chain_checks(trimmed, splits["test"])
    assert not next(c for c in cc if c.family == "H4").every_call_trained
    assert not next(c for c in cc if c.family == "H2").every_call_trained


@pytest.mark.parametrize("row", list(wf.LIMIT_SPLITS))
def test_rows_that_skip_the_lookup_are_low_where_checked(splits, row):
    memo = wf.memo_tables(splits["train"])
    for split in wf.LIMIT_SPLITS[row]:  # dev is information (review T1r R2-4)
        vs = wf.score(splits[split], lambda t: wf.shortcut_turns(row, t, memo))
        for kind, (a, b) in wf.success_by(splits[split], vs).items():
            assert 100.0 * a / b <= wf.NO_LOOKUP_LIMIT, (split, kind)
        assert not any(v.looked_up for v in vs)


def test_memorised_row_catches_test_on_train_records(monkeypatch):
    # the contrast (review T1r B1): test drawn on post 9's records, as T1 first had it
    monkeypatch.setattr(wf, "OWN_SPLITS", ())
    sp = wf.generate(0)
    memo = wf.memo_tables(sp["train"])
    test = [t for t in sp["test"] if t["kind"] in ("F1 rename", "F1 delete", "F2", "F3", "F4")]
    vs = wf.score(test, lambda t: wf.shortcut_turns(wf.MEMORISED, t, memo))
    got = wf.success_by(test, vs)
    assert all(100.0 * a / b > 90 for a, b in got.values()), got
    assert not any(v.looked_up for v in vs)


def test_memorised_tables_read_only_the_oracle_calls(splits):
    train = copy.deepcopy(splits["train"][:400])
    memo = wf.memo_tables(train)
    for t in train:
        t["hidden"] = {}
    assert wf.memo_tables(train) == memo
    assert memo.docs and memo.people and memo.events and memo.doc_tail and memo.last


def test_no_train_oracle_call_holds_a_dev_or_test_answer(splits):
    # every argument value train's oracle paths write, against the records dev and test
    # tasks bring: no title, no full name (review T1r B1)
    said = set()
    for t in splits["train"]:
        for turn in t["oracle"]:
            for c in turn["calls"]:
                for v in c["arguments"].values():
                    said |= {x.casefold() for x in (v if isinstance(v, list) else [v])
                             if isinstance(x, str)}
    own = [x for s in wf.OWN_SPLITS for t in splits[s]
           for x in ([d["title"] for d in t["extra_documents"]]
                     + [c["name"] for c in t["extra_contacts"]]
                     + [e["title"] for e in t["extra_events"]])]
    assert own and not {x.casefold() for x in own} & said


def test_own_words_are_checked(monkeypatch):
    wf.check_own_words()
    monkeypatch.setattr(wf, "OWN_PLACES", [*wf.OWN_PLACES, "Sales"])  # a fixed title's word
    with pytest.raises(ValueError):
        wf.check_own_words()
    monkeypatch.undo()
    monkeypatch.setattr(wf, "OWN_EVENTS", {"Sailing lesson": ["lesson"]})  # Piano lesson
    with pytest.raises(ValueError):
        wf.check_own_words()


@pytest.mark.parametrize("hhmm,some", [
    ("15:00", ["15:00", "3pm", "3 pm", "3 p.m.", "15h", "three o'clock", "3:00pm"]),
    ("09:30", ["09:30", "9:30", "9:30am", "half past nine", "9h30", "9.30"]),
    ("12:00", ["noon", "12pm"]), ("16:45", ["quarter to five", "4:45 pm"])])
def test_time_renderings(hhmm, some):
    assert set(some) <= set(wf.time_renderings(hhmm))


def test_date_and_length_renderings():
    d = wf.date_renderings("2026-03-18")
    assert {"2026-03-18", "March 18", "Mar 18", "18 March", "March 18th", "3/18",
            "Wednesday"} <= set(d)
    assert {"45 minutes", "45-minute", "45 min"} <= set(wf.duration_renderings(45))
    assert {"an hour", "1 hour", "60 minutes"} <= set(wf.duration_renderings(60))
    assert "an hour and a half" in wf.duration_renderings(90)


def test_no_request_states_the_looked_up_value(splits):
    for split in wf.SPLITS:
        for kind, (n, *found) in wf.stating(splits[split]).items():
            assert n and found == [0, 0, 0], (split, kind)


@pytest.mark.parametrize("kind", wf.STATED_KINDS)
@pytest.mark.parametrize("say", ["time12", "time24", "end", "day", "iso", "length"])
def test_stated_value_check_catches_a_leak(splits, kind, say):
    # the contrast (review T1r R2-5): each kind of value, written a common way
    t = copy.deepcopy(next(x for x in splits["test"] if x["kind"] == kind))
    e = wf.looked_up_event(t)
    start = wf._minutes(e["start_time"])
    end = wf._hhmm(start + e["duration_minutes"])
    h12 = (start // 60) % 12 or 12
    ap = "am" if start < 720 else "pm"
    mins = f":{start % 60:02d}" if start % 60 else ""
    import datetime as dt
    day = dt.date.fromisoformat(e["date"])
    t["request"] += {"time12": f" It starts at {h12}{mins} {ap}.",
                     "time24": f" It's at {e['start_time']}.",
                     "end": f" It ends at {end}.",
                     "day": f" It's on {day:%B} {day.day}.",
                     "iso": f" ({e['date']})",
                     "length": f" It lasts {e['duration_minutes']} minutes."}[say]
    n, *found = wf.stating([t])[kind]
    assert sum(found) == 1, (say, t["request"])


def test_the_masked_slots_hide_only_whole_tokens():
    t = {"request": "Push it back 15 minutes. It starts at 15:00.",
         "slots": {"amount": "15 minutes", "dur": 15}}
    assert "15:00" in wf._masked(t) and "15 minutes" not in wf._masked(t)
    t = {"request": "Book it for 45 minutes. It lasts 45 minutes.", "slots": {"dur": 45}}
    assert wf._masked(t).count("45 minutes") == 1  # the booking's only


def test_head_row_catches_a_request_that_states_the_time(splits):
    # the contrast (review T1r B2): F3 requests that say when the event starts
    tasks_ = [copy.deepcopy(t) for t in splits["test"] if t["kind"] == "F3"][:30]
    for t in tasks_:  # named in full, and its start stated
        t["slots"]["phrase"] = t["hidden"]["title"]
        t["request"] += f" It starts at {t['hidden']['old_start']}."
    vs = wf.score(tasks_, lambda t: wf.shortcut_turns(wf.HEAD, t))
    assert all(v.success for v in vs)
    vs = wf.score(tasks_, lambda t: wf.shortcut_turns(wf.NO_LOOKUP, t))
    assert sum(v.success for v in vs) <= 3


def test_no_lookup_row_catches_a_request_that_names_the_whole_title(splits):
    tasks_ = [copy.deepcopy(t) for t in splits["test"] if t["kind"] == "F1 delete"][:20]
    for t in tasks_:
        t["slots"]["phrase"] = t["hidden"]["title"]  # the request names it in full
    vs = wf.score(tasks_, lambda t: wf.shortcut_turns(wf.NO_LOOKUP, t))
    assert all(v.success for v in vs)


def test_shortcut_rows_on_f5(splits):
    test = splits["test"]
    never = wf.score(test, lambda t: wf.shortcut_turns(wf.NEVER_ASK, t))
    always = wf.score(test, lambda t: wf.shortcut_turns(wf.ALWAYS_ASK, t))
    by = {k: wf.success_by(test, v) for k, v in (("never", never), ("always", always))}
    assert by["never"][wf.ASK][0] == 0 and by["never"][wf.TWIN] == (75, 75)
    assert by["always"][wf.ASK] == (75, 75) and by["always"][wf.TWIN][0] == 0
    guessed = [v.label for t, v in zip(test, never, strict=True) if t["kind"] == wf.ASK]
    assert set(guessed) <= {ep.GUESSED_RIGHT, ep.WRONG_STATE}
    assert 0.33 < wf.guess_baseline(test) < 0.5


def test_feature_rules_within_the_margin(splits):
    rules = wf.feature_rules(splits["train"], splits["test"])
    assert {(r.label, r.feature) for r in rules} == {(lab, f) for lab in wf.LABELS
                                                     for f in wf.FEATURES}
    assert all(r.ok for r in rules)


def test_feature_rule_check_catches_a_leak(splits):
    # an injected flag the template predicts (a quarter of the templates) must fail
    train, test = copy.deepcopy(splits["train"]), copy.deepcopy(splits["test"])
    templates = sorted({t["template"] for t in train + test})
    leaky = set(templates[::4])
    for t in train + test:
        t["inject"] = t["template"] in leaky
    rules = {r.feature: r for r in wf.feature_rules(train, test)
             if r.label == "failure injected"}
    assert rules["template"].accuracy > rules["template"].base_rate + 10
    assert not rules["template"].ok
    for t in train + test:  # an ask label the template predicts
        t["ask_needed"] = t["family"] == "F5" and t["template"] < "wf-share-ask-2"
    rules = {r.feature: r for r in wf.feature_rules(train, test) if r.label == "ask needed"}
    assert not rules["template"].ok


def test_feature_rule_check_reads_balanced_accuracy():
    # a rule that finds 40% of a 25% class with no false alarms: accuracy 85 (base 75,
    # within 10), balanced 70: the check fails (review T1r M2)
    pairs = [(True, True)] * 10 + [(False, True)] * 15 + [(False, False)] * 75
    assert wf.balanced_accuracy(pairs) == pytest.approx(70.0)
    rule = wf.FeatureRule("failure injected", "x", 85.0, 75.0, 100, 70.0)
    assert not rule.ok
    assert wf.FeatureRule("failure injected", "x", 85.0, 75.0, 100, 55.0).ok
    assert wf.balanced_accuracy([(1, 1), (1, 0)]) == pytest.approx(50.0)


@pytest.mark.parametrize("request_,want", [
    ("Share the \"Q1 sales report\" doc with Alma.", ("share", "documents", "alma")),
    ("Give Priya Raman edit access to the Q1 sales document.", ("give", "documents", "-")),
    ("Update Priya's team to Sales.", ("update", "contacts", "priya")),
    ("Push my lunch with Priya back by an hour.", ("push", "-", "priya")),
])
def test_features(request_, want):
    f = wf.features({"request": request_, "template": "x"})
    assert (f["verb"], f["domain word"], f["first name only"]) == want


def test_splits_are_disjoint(splits):
    assert all(a == 0 and b == 0 for _, a, b in wf.overlap(splits))


# -- the capture ------------------------------------------------------------------------------------


def test_tasks_workflows_capture(tmp_path, monkeypatch, capsys):
    from tinytools import cli

    monkeypatch.setattr(cli, "TASKS_DIR", tmp_path / "tasks")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "OUTPUTS", tmp_path / "outputs")
    with pytest.raises(SystemExit) as done:
        cli.main(["tasks", "--workflows"])
    assert done.value.code == 0
    out = capsys.readouterr().out
    assert (tmp_path / "outputs" / "tasks-workflows.txt").read_text() == out
    for split, h in wf.PINNED_SHA256.items():
        assert (tmp_path / "tasks" / f"workflows-{split}.jsonl").exists()
        assert f"{h[:16]}     yes" in out, split
    assert "  all hold                           yes" in out
    assert "post 9's split hashes unchanged    yes" in out
    assert not (tmp_path / "tasks" / "test.jsonl").exists()  # post 9's files untouched
    assert all(len(line) <= 74 and line == line.rstrip() for line in out.splitlines())


def test_tasks_workflows_fails_the_build_when_a_check_fails(tmp_path, monkeypatch, capsys):
    from tinytools import cli

    monkeypatch.setattr(cli, "TASKS_DIR", tmp_path / "tasks")
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(wf, "NO_LOOKUP_LIMIT", -1.0)  # any rate now fails
    monkeypatch.setattr(wf, "SPLITS", {"test": dict.fromkeys(wf.FAMILIES, 12),  # quick
                                       "dev": dict.fromkeys(wf.TRAIN_FAMILIES, 4),
                                       "train": dict.fromkeys(wf.TRAIN_FAMILIES, 40)})
    monkeypatch.setattr(wf, "SAMPLE_SIZES", dict.fromkeys(wf.TRAIN_FAMILIES, 8))
    with pytest.raises(SystemExit) as done:
        cli.main(["tasks", "--workflows"])
    assert done.value.code == 1
    out = capsys.readouterr().out
    for row in ("no look-up", "memorised"):
        assert f"at most -1%: {row}" in out
    assert "  at most -1%: no look-up            no" in out
    assert "  all hold                           no" in out
