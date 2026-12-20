"""T3's SFT arms (tinytools.epsft): which rows each arm trains on (SFT-success's distinct
successes, SFT-unfiltered's matched random draw, oracle-SFT's plan matched per family
and start), the budget's steps, the oracle turns used as context, and the encoding
(assistant tokens trained, prefilled turns masked) on real oracle episodes from L and X."""

from collections import Counter

import pytest

from tinytools import curriculum as C
from tinytools import eprun as R
from tinytools import epsft as F
from tinytools import gates as G
from tinytools import idtasks as IT
from tinytools import workflows as wf


def row(tid, step, start, success, ids=(1, 2), family="F1", slot=0, turns=2):
    return {"id": tid, "step": step, "start": start, "success": success, "family": family,
            "slot": slot, "turns": [{}] * turns,
            "segments": [[R.PROMPT, [9, 9]], [R.ASSISTANT, list(ids)]]}


def test_budget_tags_and_steps():
    assert F.budget_tag("E") == "" and F.budget_tag("E/2") == "-E2"
    assert F.budget_tag("E/4") == "-E4"
    with pytest.raises(ValueError):
        F.budget_tag("E/3")
    assert [F.steps_upto(10, b) for b in ("E", "E/2", "E/4")] == [10, 5, 2]
    assert F.sft_label("success", 2, True, "E/2", "m1") == "quick-success-seed2-E2-m1"
    assert F.sample_label(3, False) == "sample-seed3"


def test_success_rows_are_distinct_wins_up_to_the_budget():
    rows = [row("a", 1, "R", 1, (1, 2)), row("a", 1, "R", 1, (1, 2)),  # a repeat
            row("a", 1, "R", 1, (1, 3)), row("b", 1, "L", 0),
            row("b", 2, "L", 1), row("c", 3, "R", 1)]
    got = F.success_rows(rows, 2)
    assert [(r["id"], r["step"]) for r in got] == [("a", 1), ("a", 1), ("b", 2)]
    assert F.assistant_key(got[0]) != F.assistant_key(got[1])
    assert F.per_start(got) == Counter({"R": 2, "L": 1})


def test_unfiltered_rows_match_counts_per_start_and_are_seeded():
    rows = [row(f"t{i}", 1 + i % 3, "R" if i % 2 else "L", i % 4 == 0) for i in range(40)]
    counts = Counter({"R": 5, "L": 3})
    a = F.unfiltered_rows(rows, 2, counts, seed=1)
    assert Counter(r["start"] for r in a) == counts
    assert all(r["step"] <= 2 for r in a)
    assert a == F.unfiltered_rows(rows, 2, counts, seed=1)
    assert a != F.unfiltered_rows(rows, 2, counts, seed=2)
    assert [rows.index(r) for r in a] == sorted(rows.index(r) for r in a)  # sample order
    with pytest.raises(ValueError):
        F.unfiltered_rows(rows, 2, Counter({"X": 1}), seed=1)


def pair(tid, fam, start):
    return C.Pair(tid, fam, fam, False, start)


def test_oracle_plan_matches_family_and_start_and_reshuffles():
    pairs = [pair("f1a", "F1", "R"), pair("f1b", "F1", "R"), pair("f2a", "F2", "L")]
    counts = Counter({("F1", "R"): 5, ("F2", "L"): 2})
    plan = F.oracle_plan(pairs, counts, seed=1)
    assert Counter((t[:2].upper(), s) for t, s in plan) == counts
    first_pass = [t for t, _ in plan[:2]]
    assert sorted(first_pass) == ["f1a", "f1b"]  # each task once before any repeats
    assert plan == F.oracle_plan(pairs, counts, seed=1)
    with pytest.raises(ValueError):
        F.oracle_plan(pairs, Counter({("F3", "R"): 1}), seed=1)


def test_oracle_turns_used():
    rows = [row("a", 1, "R", 1, turns=3), row("b", 1, "L", 1, turns=4),
            row("c", 1, "X", 1, turns=5)]
    assert F.oracle_turns_used(rows) == (0 + 1 + 2, 12)


def test_yield_rows():
    rows = [row("a", 1, "R", 1, (1,), slot=0), row("a", 1, "R", 0, slot=0),
            row("b", 1, "L", 0, slot=1), row("b", 1, "L", 0, slot=1)]
    y = {r[0]: r for r in F.yield_rows(rows, 2)}
    assert y["R"] == ["R", 2, 1, 1, "1/1", "1.00"]
    assert y["L"] == ["L", 2, 0, 0, "0/1", "-"]
    assert y["all"][1:5] == [4, 1, 1, "1/2"]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")


def test_oracle_episodes_from_l_and_x_mask_the_prefilled_turns(tok):
    train = [t for t in wf.generate(wf.DEFAULT_SEED)["train"] if t["kind"] in IT.KINDS]
    xs = [t for t in train if G.x_eligible(t)][:2]
    ls = [t for t in train if t["family"] == "F2"][:2]
    items = {t["id"]: IT.convert(t, wf.DEFAULT_SEED) for t in xs + ls}
    plan = [(t["id"], "X") for t in xs] + [(t["id"], "L") for t in ls] + \
        [(ls[0]["id"], "R")]
    rows = F.oracle_episodes(tok, plan, items, batch=8, turn_tokens=512)
    assert [(r["id"], r["start"]) for r in rows] == plan
    assert all(r["success"] for r in rows)
    for r in rows:
        pre = [s for s in r["segments"] if s[0] == R.PREFILL]
        assert len(pre) == G.PREFILLED[r["start"]]
    enc = F.encode_rows(rows)
    for r, mask in zip(rows, enc.masks, strict=True):
        flat = [role for role, ids in r["segments"] for _ in ids]
        assert all(m == (role == R.ASSISTANT) for m, role in zip(mask, flat, strict=True))
    assert enc.scored == [sum(len(ids) for role, ids in r["segments"] if role == R.ASSISTANT)
                          for r in rows]


def test_oracle_plan_matches_each_kind_and_start_not_the_family():
    """Decided 2026-12-11: oracle-SFT matches SFT-success per kind (F1 rename and delete
    apart, F5 ask and twin apart) and start state."""
    pairs = ([C.Pair(f"ren{i}", "F1 rename", "F1", False, "R") for i in range(5)]
             + [C.Pair(f"del{i}", "F1 delete", "F1", False, "R") for i in range(5)]
             + [C.Pair(f"ask{i}", "F5 ask", "F5", False, "L") for i in range(5)]
             + [C.Pair(f"twin{i}", "F5 twin", "F5", False, "L") for i in range(5)])
    kind = {p.task_id: p.kind for p in pairs}
    wins = ([{"kind": "F1 delete", "family": "F1", "start": "R"}] * 3
            + [{"kind": "F5 twin", "family": "F5", "start": "L"}] * 2)
    counts = F.kind_start_counts(wins)
    assert counts == Counter({("F1 delete", "R"): 3, ("F5 twin", "L"): 2})
    plan = F.oracle_plan(pairs, counts, seed=1)
    assert Counter((kind[t], s) for t, s in plan) == counts
    assert F.per_family_start(wins) == Counter({("F1", "R"): 3, ("F5", "L"): 2})
    with pytest.raises(ValueError):  # no F1 rename pair from L
        F.oracle_plan(pairs, Counter({("F1 rename", "L"): 1}), seed=1)
