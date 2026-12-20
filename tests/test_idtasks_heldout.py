"""D26 (a), decided 2026-12-11: H1-H4 converted to the ID-keyed tools at load time. Every
converted test task's oracle succeeds (by replay and through the rollout), H1 is H3's
chain on a contact named in full (one hit) under its new label, the chain checks read
the chains as played and name H1 = H3, the shortcut rows stay under the limit, and no
held-out id or chain is in any schedule, the gate set or the SFT arms' rows."""

from collections import Counter

import pytest

from tinytools import curriculum as C
from tinytools import episodes as E
from tinytools import epgrpo as P
from tinytools import epscore as SC
from tinytools import epsft as F
from tinytools import eprun as R
from tinytools import gates as G
from tinytools import idtasks as I
from tinytools import workflows as wf

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def splits():
    return wf.generate(wf.DEFAULT_SEED)


@pytest.fixture(scope="module")
def held(splits):
    return I.heldout_tasks(splits["test"])


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{MODEL}'s tokenizer is not in the local cache")


def test_sizes_ids_and_chains(splits, held):
    raw = [t for t in splits["test"] if t["held_out"]]
    assert [t["id"] for t in held] == [t["id"] for t in raw]  # task ids kept
    assert Counter(t["kind"] for t in held) == dict.fromkeys(I.HELD_KINDS, 150)
    chains = {t["kind"]: tuple(t["chain"]) for t in held}
    assert chains["H1"] == chains["H3"] == I.H1_CHAIN
    assert chains["H2"] == ("get_calendar_event", "create_calendar_event")
    assert chains["H4"] == ("get_calendar_event", "search_contacts", "create_calendar_event")
    assert all(t.get("label") == I.H1_LABEL for t in held if t["kind"] == "H1")
    assert all("label" not in t for t in held if t["kind"] != "H1")
    assert all("search_contacts" in t["tools"] for t in held if t["kind"] == "H1")
    assert all(t["tool_set"] == "idkeyed" for t in held)
    # H2, H3, H4 keep their offered tools; H1 only gains search_contacts
    by = {t["id"]: t for t in raw}
    for t in held:
        extra = set(t["tools"]) - set(by[t["id"]]["tools"])
        assert extra <= ({"search_contacts"} if t["kind"] == "H1" else set())


def test_the_test_split_file_is_unchanged(splits):
    """Conversion happens at load: the generated test split still hashes as pinned, and
    converting doesn't touch the records it reads."""
    I.heldout_tasks(splits["test"])
    assert wf.sha256(splits["test"]) == wf.PINNED_SHA256["test"]


def test_oracle_scores_100_percent_by_replay(held):
    goals = wf.goals(held)
    v = wf.score(held, lambda t: t["oracle"], goals)
    assert all(x.success for x in v)
    assert all(x.looked_up for x in v)


def test_oracle_through_the_rollout_scores_100_percent(tok, held):
    # every converted held-out task, the same path the scorer plays
    smp = I.scripted_sampler(tok, {t["id"]: t["oracle"] for t in held})
    out = R.rollout(tok, smp, smp.stop, held, samples=1, seed=0, batch_size=64)
    assert len(out.runs) == len(held)
    assert all(E.check(r.task, r.episode).success for r in out.runs)


def test_h1_is_h3s_chain_on_a_contact_named_in_full(held):
    for t in (x for x in held if x["kind"] == "H1"):
        look = t["oracle"][0]["calls"]
        assert [c["name"] for c in look] == ["search_documents", "search_contacts"]
        assert look[1]["arguments"]["query"] == t["slots"]["who"] == t["hidden"]["contact"]
        res = E.replay(t, t["oracle"][:1]).turns[0].results[1]["contacts"]
        assert [c["id"] for c in res] == [t["hidden"]["id"]]  # one hit, the target


def test_ids_and_act_use(held):
    assert I.id_checks(held).ok
    for t in held:
        use = I.act_use(t, E.replay(t, t["oracle"]).turns)
        assert use.first_is_search
        assert use.use == (I.NO_ID_NEEDED if t["kind"] == "H2" else I.SHOWN_RIGHT)
        if t["kind"] == "H2":
            assert t["hidden"]["id"] is None
        else:
            assert t["hidden"]["id"].startswith("c_")
    # an H2 act call never reads as an invented or missing id
    h2 = next(t for t in held if t["kind"] == "H2")
    act = next(c for p in h2["oracle"] for c in p["calls"] if c["name"] == h2["state_tool"])
    assert "attendee_ids" not in act["arguments"]


def test_converting_twice_raises_nothing_and_unknown_kinds_raise(splits):
    t = next(x for x in splits["test"] if x["kind"] == "H1")
    assert I.convert(t) == I.convert(t)
    with pytest.raises(ValueError):
        I.convert(dict(t, kind="H9"))


def test_chain_checks_read_the_played_chains_and_name_h1_eq_h3(splits):
    pool, _ = C.pool_and_gate(splits)
    checks = {c.family: c for c in G.trained_chain_checks(pool, splits["test"])}
    assert checks["H1"].chain == I.H1_CHAIN and checks["H1"].same_chain_as == ("H3",)
    assert checks["H3"].same_chain_as == ("H1",) and checks["H3"].expected_same == ("H1",)
    assert all(c.ok for c in checks.values())
    assert G.same_cell(checks["H1"]) == "H3 named" and G.same_cell(checks["H2"]) == "-"
    # without the named overlap, the same chain is a failure
    bare = {c.family: c for c in wf.chain_checks(
        [t for t in pool if t["kind"] in I.KINDS], I.heldout_tasks(splits["test"]))}
    assert not bare["H1"].ok and bare["H1"].unexpected_same == ("H3",)
    # as generated (post 9/10's tools), no two held-out chains are the same
    raw = wf.chain_checks(pool, [t for t in splits["test"] if t["held_out"]])
    assert all(not c.same_chain_as for c in raw)


def test_shortcut_rows_stay_under_the_limit_on_converted_h(splits):
    g = I.generator_checks(splits)
    assert g.ok, g.over()
    for kind in I.HELD_KINDS:
        a, b = g.no_lookup["test"][kind]
        m, n = g.memorised["test"][kind]
        assert b == n == 150
        assert 100 * a / b <= wf.NO_LOOKUP_LIMIT and 100 * m / n <= wf.NO_LOOKUP_LIMIT
    h1 = next(t for t in I.heldout_tasks(splits["test"]) if t["kind"] == "H1")
    assert I.no_lookup_call(h1)["arguments"]["contact_id"] == h1["slots"]["who"]
    h2 = next(t for t in I.heldout_tasks(splits["test"]) if t["kind"] == "H2")
    assert "attendee_ids" not in I.no_lookup_call(h2)["arguments"]


def test_epscore_plays_the_converted_set_in_main_and_quick_mode(splits):
    assert SC.heldout_mode(False) == SC.heldout_mode(True) == "idkeyed"
    full = SC.heldout_items(splits, False)
    assert Counter(t["kind"] for t in full) == dict.fromkeys(I.HELD_KINDS, 150)
    assert all(t["tool_set"] == "idkeyed" for t in full)
    q = SC.heldout_items(splits, True, limit=1)
    assert sorted(t["kind"] for t in q) == list(I.HELD_KINDS)
    assert all(t["tool_set"] == "idkeyed" for t in q)


def test_no_heldout_id_or_chain_in_any_schedule_gate_or_sft_rows(splits):
    ids, chains = I.heldout_ids_and_chains(splits["test"])
    assert len(ids) == 600 and I.H1_CHAIN in chains
    pool, gate = C.pool_and_gate(splits)
    assert not ids & {t["id"] for t in pool} and not ids & set(gate)
    conv_pool = [I.convert(t) for t in pool]
    assert not chains & {wf._calls_of(t) for t in conv_pool}
    by_id = {t["id"]: t for t in pool}
    for seed in G.SCHEDULE_SEEDS:
        sched = P.run_schedule(pool, seed, P.MAIN)
        assert not ids & {p.task_id for p in sched.pairs}
        # oracle-SFT's rows come from the schedule's pairs: every kind and start it holds
        counts = Counter((p.kind, p.start) for p in sched.pairs)
        plan = F.oracle_plan(sched.pairs, counts, seed)
        assert not ids & {t for t, _ in plan}
        assert not chains & {wf._calls_of(I.convert(by_id[t])) for t, _ in plan}
