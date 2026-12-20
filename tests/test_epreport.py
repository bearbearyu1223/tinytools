"""ep-report (tinytools.epreport) on a synthetic set of saved runs: it regenerates byte
for byte (hardware lines aside), prints every section and the §6 rows it owns, reads the
verdict from VERDICT_RULES, and handles missing arms; and its pure helpers."""

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from tinytools import curriculum as C
from tinytools import epgrpo as P
from tinytools import epreport as ER
from tinytools import epstats as X
from tinytools import gates as G
from tinytools import idtasks as IT
from tinytools import workflows as wf



def body(text: str) -> list[str]:
    """The report without its hardware lines (as test_post10_unchanged reads one)."""
    lines = text.splitlines()
    assert lines[0] == lines[2] == "=" * 74
    blank = lines.index("")
    return lines[:3] + lines[blank:]

SEEDS = (1, 2, 3)
# success probability per arm (held-out; trained a bit higher): RL clearly ahead
P_SUCC = {"start": 0.1, "rl": 0.7, "control": 0.15, "sftrl": 0.6, "success": 0.3,
          "unfiltered": 0.2, "oracle": 0.35}


class FakeChecks:
    no_lookup = {"test": {k: (1, 10) for k in IT.KINDS}}
    memorised = {"test": {k: (0, 10) for k in IT.KINDS}}


def _tasks():
    test = wf.generate(wf.DEFAULT_SEED)["test"]
    out, n = [], {}
    for t in test:
        if n.get(t["kind"], 0) < 6:
            n[t["kind"]] = n.get(t["kind"], 0) + 1
            out.append(t)
    return out


def _score_row(t, arm, seed, rng):
    p = P_SUCC[arm] + (0.1 if not t["held_out"] else 0.0)
    ok = rng.random() < p
    asked = t["kind"] == "F5 ask" and rng.random() < 0.5
    return {"id": t["id"], "kind": t["kind"], "family": t["family"],
            "set": "heldout" if t["held_out"] else "trained", "inject": bool(t["inject"]),
            "error": t.get("error"), "success": ok, "label": "solved" if ok else "wrong",
            "rule": ["question", "call", "final"] if asked else ["call", "call", "final"],
            "turns": [{"text": "x", "tokens": 5}] * 3, "generated_tokens": 40 + seed,
            "verdict": {"looked_up": True, "unnecessary_calls": 0,
                        "duplicate_changes": 0},
            "act_use": IT.SHOWN_RIGHT if ok else IT.INVENTED}


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def build_samples(root: Path, seed: int, steps: int = 60, group: int = 8) -> None:
    """The start's samples for ``seed``: ``steps`` step records of 4 pairs, ``group``
    episode rows per pair, 10 generated tokens each, 2 s of generation a step."""
    from tinytools import epsft as F

    pool, _ = C.pool_and_gate()
    ids = [t["id"] for t in pool[:40]]
    fam = {t["id"]: t["family"] for t in pool}
    d = F.out_dir(root, False) / F.sample_label(seed, False)
    recs, rows = [], []
    for k in range(steps):
        pairs = [[ids[(k + j) % 40], G.STARTS[(k + j) % 3]] for j in range(4)]
        recs.append({"step": k + 1, "pairs": pairs, "gen_seconds": 2.0})
        for slot, (tid, st) in enumerate(pairs):
            for i in range(group):
                rows.append({"id": tid, "start": st, "step": k + 1, "slot": slot,
                             "sample": i, "family": fam[tid], "success": i == 0,
                             "generated_tokens": 10,
                             "segments": [["assistant", [k, slot, i]]]})
    _write_jsonl(d / "steps.jsonl", recs)
    _write_jsonl(d / "episodes.jsonl", rows)
    (d / "run.json").write_text(json.dumps({
        "episodes": len(rows), "generated_tokens": 10 * len(rows),
        "gen_seconds": 2.0 * steps, "settings": {"group": group, "steps": steps},
        "schedule_sha256": f"sha{seed}" * 4, "gate_tasks_in_schedule": 0}))


def build(root: Path, arms=ER.ARMS, row_ids: bool = False) -> None:
    from tinytools import epgrpo as P
    from tinytools import epscore as SC
    from tinytools import epsft as F

    tasks = _tasks()
    pool, _ = C.pool_and_gate()
    pool_ids = [t["id"] for t in pool[:40]]
    for arm in arms:
        for seed in ((None,) if arm == "start" else SEEDS):
            budgets = ("E", "E/2", "E/4") if arm in ("rl", "success") else ("E",)
            for b in budgets:
                rng = random.Random(f"{arm}{seed}{b}")
                d = SC.out_dir(root, False) / SC.score_label(arm, seed, False, b)
                ts = tasks if b == "E" else [t for t in tasks if t["held_out"]]
                _write_jsonl(d / "R.jsonl", [_score_row(t, arm, seed or 0, rng) for t in ts])
                _write_jsonl(d / "L.jsonl", [_score_row(t, arm, seed or 0, rng)
                                             for t in ts if t["family"] == "F5"])
                (d / "score.json").write_text(json.dumps({
                    "seconds": {"R": 120.0, "L": 30.0}, "tasks": {"R": len(ts)},
                    "heldout_mode": "idkeyed"}))
            if arm in ("rl", "control", "sftrl"):
                d = P.out_dir(root, False) / P.label_of(arm, seed, False)
                steps = []
                for k in range(60 if arm != "sftrl" else 30):
                    rng = random.Random(f"{arm}{seed}{k}")
                    pairs = [[pool_ids[(k + j) % 40], G.STARTS[(k + j) % 3]] for j in range(4)]
                    steps.append({
                        "step": k + 1, "reward": 0.2 + 0.005 * k + 0.05 * rng.random(),
                        "groups": 4, "pairs": pairs,
                        "tokens": {"prompt": 900, "assistant": 300, "tool": 200, "user": 0,
                                   "prefill": 40},
                        "by_start": [{"start": s, "episodes": 8, "success": 3,
                                      "act_after": [2, 4], "lookup_after_reply": [0, 1],
                                      "f14_asked": [1, 6]} for s in (*G.STARTS, "all")],
                        "shape_by_start": {s: {"episodes": 8, "gen_turns": 20, "calls": 15,
                                               "short": 1, "gen_seconds": 12.0}
                                           for s in G.STARTS},
                        "gen_seconds": 40.0, "update_seconds": 10.0})
                _write_jsonl(d / "steps.jsonl", steps)
                (d / "run.json").write_text(json.dumps({
                    "settings": {"group": 8, "tasks": 4, "steps": 60, "lr": 3e-5},
                    "steps_run": len(steps), "schedule_sha256": f"sha{seed}" * 4,
                    "gate_tasks_in_schedule": 0, "first_step": 30 if arm == "sftrl" else 0,
                    "gen_seconds": 2400.0, "update_seconds": 600.0}))
            if arm in F.ARMS:
                for b in (("E", "E/2", "E/4") if arm == "success" else ("E",)):
                    d = F.out_dir(root, False) / F.sft_label(arm, seed, False, b)
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "train.json").write_text(json.dumps({
                        "rows": 50, "steps": 4, "settings": {"lr": 2e-4, "epochs": 1},
                        "oracle_turns": [10, 120], "scored": 3000, "tokens": 12000,
                        "rows_by": {"F1|R": 20, "F2|L": 20, "F3|X": 10}, "seconds": 300.0}
                        | ({"row_ids": pool_ids[:5]} if row_ids else {})))


@pytest.fixture
def no_gc(monkeypatch):
    monkeypatch.setattr(ER, "_generator_checks", lambda: FakeChecks)


def test_report_regenerates_byte_identical_and_prints_every_section(tmp_path, no_gc):
    build(tmp_path)
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    ledger = tmp_path / "ledger.csv"
    # the real ledger's columns (runs/ledger.csv); the cost table reads run, hours, status
    ledger.write_text(
        "run,experiment,post,commit,instance_type,price_usd_per_hour,launched_at,ended_at,"
        "hours,cost_usd,status\n"
        "run-a,post11-seed1-rl,11,abc,gpu,1.99,t0,t1,0.5528,1.10,ok\n"
        "run-b,post11-seed1-control,11,abc,gpu,1.99,t1,t2,1.1106,2.21,"
        "\"failed: setup timeout\"\n"
        "run-c,followup-turncost-seed1-turnpen,11,abc,gpu,1.99,t2,t3,5.0,9.95,ok\n"
        "run-d,post10-seed1,10,abc,gpu,1.99,t3,t4,4.5,9,ok\n")
    assert ER.run_report(tmp_path, False, out_capture=a, ledger=ledger) == 0
    assert ER.run_report(tmp_path, False, out_capture=b, ledger=ledger) == 0
    text = a.read_text()
    assert body(text) == body(b.read_text())
    for title in ("Settings", "Schedule", "Training", "Primaries 1-4",
                  "Asking on unambiguous requests (M3)", "Budget curve (held-out success)",
                  "The verdict (VERDICT_RULES)", "Descriptive", "Cost"):
        assert f"\n{title}\n" in text, title
    for row in ("Oracle turns used as context", "How the act call got its id",
                "also asks on unambiguous", "RL slope, last 50 steps", "H1+H3",
                "Lambda total for the post", "$3.31", "Guess baseline", "masked",
                # T3 review: §6 / §3f / D25 rows
                "3c. recovery's drop (3b - 3)", "wins|q", "end ?", "asked",
                "Rows per family per SFT arm", "The chain checks (gates.trained_chain_checks)",
                "Rows per kind per SFT arm", "documents -> share, beside a contact look-up",
                "short L", "per 10 steps", "SFT gate", "qualifiers not read"):
        assert row in text, row
    assert all(len(x) <= 74 for x in text.splitlines())
    # the ledger table: the post11-* rows only (cents sum to the $3.31 total), the full
    # status of the row that isn't ok; the follow-up's and post 10's rows left out
    lines = text.splitlines()
    assert any(x.split()[:4] == ["run-a", "0.5528", "1.10", "ok"] for x in lines)
    assert any(x.split()[:4] == ["run-b", "1.1106", "2.21", "failed"] for x in lines)
    assert "run-b: failed: setup timeout" in text
    # the follow-up's row is left out of the table and the total, and named as left out
    assert "run-c" not in text and "run-d" not in text and "post10-seed1" not in text
    assert "followup-turncost-seed1-turnpen, $9.95" in " ".join(text.split())
    # the recovery drop comes right after 3b, before primary 4
    assert text.index("3b. un-injected") < text.index("3c. recovery's drop") < \
        text.index("4. asking: F5")


def test_the_verdict_line_comes_from_verdict_rules(tmp_path, no_gc):
    build(tmp_path)
    out = tmp_path / "r.txt"
    ER.run_report(tmp_path, False, out_capture=out, ledger=tmp_path / "none.csv")
    text = out.read_text()
    line = next(x for x in text.splitlines() if x.strip().startswith("verdict"))
    assert any(name in line for name in (*X.OUTCOMES, X.LOOP))
    assert "no post 11 run in the ledger yet" in text


def test_missing_arms_print_as_missing(tmp_path, no_gc):
    build(tmp_path, arms=("start", "rl"))
    out = tmp_path / "r.txt"
    assert ER.run_report(tmp_path, False, out_capture=out,
                         ledger=tmp_path / "none.csv") == 0
    text = out.read_text()
    assert "missing" in text
    line = next(x for x in text.splitlines() if x.strip().startswith("verdict"))
    assert X.CANT in line or X.LOOP in line


def test_pure_helpers():
    steps = [{"pairs": [["a", "R"], ["b", "L"]]}, {"pairs": [["a", "R"], ["c", "R"]]}]
    sh = ER.start_shares(steps)
    assert sh["R"] == (0.5, 1.0, 0.75) and sh["L"] == (0.0, 0.5, 0.25)
    recs = [{"shape_by_start": {"L": {"episodes": 2, "gen_turns": 5},
                                "X": {"episodes": 1, "gen_turns": 2}}}]
    assert ER.oracle_context(recs) == (2 * 1 + 1 * 2, 5 + 2 + 2 + 2)
    assert ER.masked_share([{"tokens": {"assistant": 25, "prompt": 75}}]) == 0.75
    assert ER.masked_share([]) is None
    assert ER.seed_mean_rewards([[{"reward": 0.2}, {"reward": 0.4}],
                                 [{"reward": 0.4}]]) == pytest.approx([0.3])
    rows = [{"id": "a", "x": 1}, {"id": "b", "x": 1}]
    assert ER.item_ids([rows, rows[:1]], lambda r: True) == ["a"]
    assert ER.diff_cells(None) == ["-", "-", "-", "-", "missing"]


# -- T3 review fixes ----------------------------------------------------------------------------


def _cost_rows(text: str) -> dict[tuple[str, str], list[str]]:
    block = text[text.index("\nCost\n"):].splitlines()
    head = next(i for i, x in enumerate(block) if x.strip().startswith("arm "))
    out = {}
    for x in block[head + 2:]:
        if not x.strip() or not x.startswith("  ") or x.startswith("   "):
            break
        c = x.split()
        out[(c[0], c[1])] = c
    return out


def test_sftrl_cost_counts_both_halves_and_pts_per_dollar_is_the_seeds(tmp_path, no_gc):
    build(tmp_path)
    for seed in SEEDS:
        build_samples(tmp_path, seed)
    out = tmp_path / "r.txt"
    ER.run_report(tmp_path, False, out_capture=out, ledger=tmp_path / "none.csv")
    text = out.read_text()
    rows = _cost_rows(text)
    # SFT->RL: 30 RL steps x 4 groups x 8, plus the samples' first 30 steps x 4 pairs x 8
    sftrl = rows[("SFT->RL", "1")]
    assert sftrl[2] == f"{30 * 4 * 8 + 30 * 4 * 8:,}"
    assert sftrl[3] == f"{30 * 300 + 30 * 4 * 8 * 10:,}"  # RL half's tokens + first half's
    # sampling minutes: the RL half's 2400 s + the first half's 30 x 2 s
    assert sftrl[4] == f"{(2400 + 60) / 60:.1f}"
    assert "*" not in sftrl[0]
    # RL's episodes and SFT->RL's sum to the same E
    assert rows[("RL", "1")][2] == sftrl[2]
    # pts/$: the seed's own held-out success over the seed's dollars
    saved = ER.Saved(tmp_path, False)
    lists = [saved.r_rows(a, s) for a in ER.ARMS for s in ((None,) if a == "start"
                                                           else saved.seeds)]
    held = ER.item_ids(lists, lambda r: r.get("set") == "heldout")
    for seed in SEEDS:
        pts = ER.seed_success(saved.r_rows("rl", seed), held)
        dollars = float(rows[("RL", str(seed))][-2])
        got = float(rows[("RL", str(seed))][-1])
        assert got == pytest.approx(pts / dollars, abs=0.6)
    assert len({rows[("RL", str(s))][-1] for s in SEEDS}) > 1  # not one mean for all


def test_cost_rows_flag_missing_samples(tmp_path, no_gc):
    build(tmp_path)
    out = tmp_path / "r.txt"
    ER.run_report(tmp_path, False, out_capture=out, ledger=tmp_path / "none.csv")
    rows = _cost_rows(out.read_text())
    assert ("SFT->RL*", "1") in rows and ("SFT-s*", "1") in rows
    assert "part of the row's record is missing" in out.read_text()


def test_sft_gate_rows():
    assert ER.sft_gate_rows([], {"a"}) == "-"
    assert ER.sft_gate_rows([{"rows": 3}], {"a"}) == "unrecorded"  # never read as 0
    assert ER.sft_gate_rows([{"row_ids": ["a", "b", "a"]}, {"row_ids": ["c"]}], {"a"}) == 2
    assert ER.sft_gate_rows([{"row_ids": ["a"]}, {"rows": 1}], {"x"}) == "unrecorded"


def test_d20_reads_the_sft_rows(tmp_path, no_gc, monkeypatch):
    build(tmp_path, row_ids=True)
    gate = set(ER._gate_ids())
    saved = ER.Saved(tmp_path, False)
    assert ER._d20(saved, 1)[4] == 0  # pool ids are never gate ids
    monkeypatch.setattr(ER, "_gate_ids", lambda: frozenset(gate | {saved.sft[
        ("success", 1, "E")]["row_ids"][0]}))
    assert ER._d20(saved, 1)[4] == 5  # 5 SFT runs of seed 1 each with that row


def test_mini_sft_is_labelled_never_sft_success(tmp_path, no_gc):
    build(tmp_path)
    out = tmp_path / "r.txt"
    ER.run_report(tmp_path, False, out_capture=out, ledger=tmp_path / "none.csv",
                  mini_sft=True)
    text = out.read_text()
    assert ER.MINI_LABEL == "Milestone 1 mini SFT (gate-set wins, not an arm)"
    assert ER.MINI_LABEL in text
    # no table row names the mini SFT SFT-success (or SFT-s)
    rows = [x.split()[0] for x in text.splitlines() if x.startswith("  ") and x.split()]
    assert not any(r.startswith(("SFT-success", "SFT-s")) for r in rows)
    assert any(x.startswith(f"  {ER.MINI_SHORT}") for x in text.splitlines())
    assert any(x.strip().startswith("mini - start") for x in text.splitlines())
    assert all(len(x) <= 74 for x in text.splitlines())


def test_step_bins_and_series():
    assert ER.step_bins(3) == [(1, 1), (2, 2), (3, 3)]
    assert ER.step_bins(20) == [(k, k) for k in range(1, 21)]
    assert ER.step_bins(25) == [(1, 10), (11, 20), (21, 25)]
    rec = {"shape_by_start": {"L": {"episodes": 8, "short": 2}, "R": {"episodes": 8,
                                                                       "short": 0}},
           "by_start": [{"start": "L", "act_after": [9, 9]},
                        {"start": "all", "act_after": [3, 8], "lookup_after_reply": [0, 1],
                         "f14_asked": [2, 4], "f14_marked": [1, 2]}]}
    old = {"shape_by_start": {}, "by_start": [{"start": "all", "act_after": [1, 8],
                                               "lookup_after_reply": [0, 0],
                                               "f14_asked": [0, 4]}]}
    got = ER.binned_series([[rec, rec, old], [rec]], [(1, 2), (3, 3)])
    assert got[0]["short"]["L"] == 6 and got[0]["episodes"]["L"] == 24
    assert got[0]["act_after"] == [9, 24] and got[0]["f14_marked"] == [3, 6]
    assert got[1]["act_after"] == [1, 8] and got[1]["f14_marked"] is None  # predates it


def test_asked_marked_and_rows_per_family():
    r = {"rule": ["call", "question", "final"],
         "turns": [{"text": "[x]"}, {"text": "Please confirm the name."}, {"text": "Done?"}]}
    assert ER.asked(r) and not ER.asked_marked(r)  # the final's "?" doesn't count
    r2 = r | {"turns": [{"text": "[x]"}, {"text": "Which **Alma?**"}, {"text": "ok"}]}
    assert ER.asked_marked(r2)
    assert ER.marked_cell([r, r2, {"rule": ["final"], "turns": [{"text": "?"}]}]) == "1/2"
    assert ER.marked_cell([]) == "-"
    assert ER.rows_per_family({"F1|R": 2, "F1|L": 3, "F5|X": 1}) == [5, 0, 0, 0, 1]


# -- the 2026-12-11 decisions --------------------------------------------------------------


def test_same_schedule_reads_runs_of_different_lengths_step_by_step():
    s1 = [[["a", "L"], ["b", "R"]]]
    s2 = s1 + [[["c", "R"], ["d", "R"]]]
    assert ER.same_schedule({}, {}) == "-"
    assert ER.same_schedule({"rl": "x", "control": "x"}, {}) == "yes"
    # Milestone 1: RL ran 1 step, SFT->RL's handover a 2-step schedule (second half)
    assert ER.same_schedule({"rl": "x", "sftrl": "y"}, {"rl": s1, "sftrl": s2},
                            main=False) == ER.PREFIX
    other = [[["a", "R"], ["b", "R"]]]
    assert ER.same_schedule({"rl": "x", "sftrl": "y"}, {"rl": other, "sftrl": s2},
                            main=False) == "NO: rl"
    assert ER.same_schedule({"rl": "x", "sftrl": "y"}, {"rl": s1, "sftrl": None},
                            main=False) == "NO: sftrl"


def test_same_schedule_in_main_mode_reads_other_lengths_as_a_budget_mismatch():
    s1 = [[["a", "L"], ["b", "R"]]]
    s2 = s1 + [[["c", "R"], ["d", "R"]]]
    other = [[["a", "R"], ["b", "R"]], [["c", "R"], ["d", "R"]]]
    shas = {"rl": "x", "sftrl": "y"}
    assert ER.same_schedule({"rl": "x", "control": "x"}, {}) == "yes"
    assert ER.same_schedule(shas, {"rl": s2, "sftrl": s1}) == "NO: sftrl (budget mismatch)"
    # same length, other pairs: not a budget, just NO (read against the longest, rl's)
    assert ER.same_schedule(shas, {"rl": other, "sftrl": s2}) == "NO: sftrl"
    assert ER.same_schedule(shas, {"rl": s2, "sftrl": None}) == "NO: sftrl"
    assert ER.same_schedule(shas, {"rl": s2, "sftrl": s2}) == "NO: the digests differ"


def test_steps_against_e():
    assert ER.steps_against_e({}) == "-"
    full = {"rl": (200, 200), "control": (200, 200), "sftrl": (200, 100),
            "samples": (200, 200)}
    assert ER.steps_against_e(full) == "yes (E = 200)"
    assert ER.steps_against_e(full | {"control": (200, 150)}) == \
        "NO: control 150 of 200 (budget mismatch)"
    assert ER.steps_against_e(full | {"samples": (100, 100)}) == \
        "NO: samples schedule 100 of 200 (budget mismatch)"
    assert ER.steps_against_e({"rl": (5, 5), "sftrl": (5, 3)}) == "yes (E = 5)"  # odd E


def test_d20_reads_the_quick_milestone_runs_as_one_schedule():
    """outputs/m1-quick's case: the RL and control runs read seed 1's 1-step schedule,
    SFT->RL a 2-step one whose first step is theirs (it plays step 2)."""
    pool, _ = C.pool_and_gate()
    one = P.run_schedule(pool, 1, replace(P.QUICK, steps=1, tasks=2))
    two = P.run_schedule(pool, 1, replace(P.QUICK, steps=2, tasks=2))
    assert one.digest() != two.digest() and two.steps[:1] == one.steps
    pairs = {k: [[[p.task_id, p.start] for p in st] for st in s.steps]
             for k, s in (("rl", one), ("control", one), ("sftrl", two))}
    shas = {"rl": one.digest(), "control": one.digest(), "sftrl": two.digest()}
    assert ER.same_schedule(shas, pairs, main=False) == ER.PREFIX


def test_rows_per_kind_and_kind_columns():
    assert ER.KINDS7 == IT.KINDS and len(ER.KIND_COLS) == 7
    assert ER.rows_per_kind({"F1 rename|R": 2, "F1 delete|L": 1, "F5 twin|L": 3,
                             "F5 twin|R": 1}) == [2, 1, 0, 0, 0, 0, 4]
    assert ER.rows_per_kind(None) == ["-"] * 7


def test_chain_rows_label_the_quick_runs_kinds():
    pool, _ = C.pool_and_gate()
    test = wf.generate(wf.DEFAULT_SEED)["test"]
    quick = ER.chain_rows(pool, test, ("F1 delete", "F1 rename", "F4"), True)
    assert quick[0][0] == "every kind (D16)" and quick[4][0] == "quick run's kinds"
    assert [r[-1] for r in quick[:4]] == ["pass"] * 4  # the design's check
    assert "FAIL" not in {r[-1] for r in quick} and "quick run" in {r[-1] for r in quick}
    main = ER.chain_rows(pool, test, ("F1 delete", "F1 rename", "F4"), False)
    assert "FAIL" in {r[-1] for r in main[4:]}
    full = ER.chain_rows(pool, test, IT.KINDS, False)
    assert len(full) == 4 and [r[5] for r in full] == ["H3 named", "-", "H1 named", "-"]


def test_act_use_sets_split_trained_and_heldout():
    rows = ([{"set": "trained", "kind": "F2", "act_use": IT.SHOWN_RIGHT}] * 2
            + [{"set": "heldout", "kind": "H1", "act_use": IT.INVENTED},
               {"set": "heldout", "kind": "H3", "act_use": IT.SHOWN_RIGHT},
               {"set": "heldout", "kind": "H2", "act_use": IT.NO_ID_NEEDED},
               {"set": "heldout", "kind": "H2", "act_use": IT.NO_ACT}])
    sets = ER.act_use_sets(rows)
    assert [n for n, _, _ in sets] == ["trained", "held out"]
    assert sets[1][2] == (1, 2) and len(sets[1][1]) == 2
    row = ER.act_use_row("RL", 1, *sets[1])
    assert row[2:] == ["held out", "50.0%", "0.0%", "50.0%", "0.0%", 2, "1/2"]


def test_seed_slopes_are_each_seeds_own():
    up = [{"reward": 0.01 * k} for k in range(60)]
    down = [{"reward": 1 - 0.01 * k} for k in range(60)]
    a, b = ER.seed_slopes([up, down])
    assert a > 0 > b


def test_seed_slopes_read_the_interval_window():
    """A longer run is read over the shortest run's last 50 steps, as the interval."""
    rise = [{"reward": 0.01 * k} for k in range(60)]
    longer = rise + [{"reward": 0.6 - 0.01 * k} for k in range(40)]
    a, b = ER.seed_slopes([longer, rise])
    assert a == pytest.approx(b) and a > 0
    assert ER.seed_slopes([]) == ()


def test_the_posts_total_counts_post11_experiments_only():
    """decided 2026-12-14: the turn-cost follow-up's runs (post 11 in the ledger, for the
    runner's cap) are not part of the post's Lambda total."""
    assert ER.is_post11_cost_row({"post": "11", "experiment": "post11-seed1-rl"})
    assert ER.is_post11_cost_row({"post": "11", "experiment": "post11-milestone1"})
    assert not ER.is_post11_cost_row({"post": "11",
                                      "experiment": "followup-turncost-seed1-turnpen"})
    assert not ER.is_post11_cost_row({"post": "10", "experiment": "post11-seed1-rl"})
    assert not ER.is_post11_cost_row({"post": "11"})


def _ledger_row(run, hours, cost, price="1.99"):
    return {"run": run, "hours": hours, "cost_usd": cost, "price_usd_per_hour": price}


def test_ledger_cent_note_says_which_way_the_cents_go():
    """review f8e2545c7: the half-cent rows are found by a pure helper, and the note
    says under or over by the rows' actual direction."""
    # the real seed2-sftrl row: 1.8719 h x $1.99 = 3.725081 -> 373 cents; stored 3.725 -> 372
    under = _ledger_row("2026-12-13-post11-seed2-sftrl", "1.8719", "3.7250")
    # stored rounds up past hours x price: 1.0 h x $1.99 = 199 cents; stored 1.9951 -> 200
    over = _ledger_row("over", "1.0000", "1.9951")
    fine = _ledger_row("fine", "1.0000", "1.9900")
    got = ER.cent_mismatches([under, fine])
    assert [(m.run, m.cents_stored, m.cents_from_hours) for m in got] == [
        ("2026-12-13-post11-seed2-sftrl", 372, 373)]
    assert ER.cent_direction(got) == "under"
    assert ER.cent_direction(ER.cent_mismatches([over, fine])) == "over"
    assert ER.cent_direction(ER.cent_mismatches([under, over])) == "off"
    assert ER.cent_mismatches([fine]) == [] and ER.cent_direction([]) == "off"


def test_main_mode_refuses_when_no_seed_run_is_found(tmp_path, capsys):
    """A fresh clone (runs/ but no outputs/ links): a refusal naming gather_post11.sh, not
    an all-"missing" reading, and the capture isn't written."""
    out = tmp_path / "r.txt"
    with pytest.raises(SystemExit) as e:
        ER.run_report(tmp_path, False, out_capture=out, ledger=tmp_path / "none.csv")
    assert "scripts/gather_post11.sh" in str(e.value) and str(e.value).startswith("refused")
    assert "outputs/epgrpo" in str(e.value)
    assert not out.exists()
