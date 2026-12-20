"""T2c: the gate set, the start states and the gates (tinytools.gates, tinytools.gaterun).

- the gate set: 120 train-sample tasks, 20 per kind, injected at the generator's rate,
  the pinned hash, disjoint from every schedule;
- the prefill is byte-identical to the oracle's turn per family (L) and to the oracle's
  first two turns (X), with the injected error as the act call's result;
- X never on F5 ask;
- the gate arithmetic on hand-built episodes, and the thresholds as §3i states them.
"""

import json
from types import SimpleNamespace

import pytest

from tinytools import episodes as E
from tinytools import eprun as R
from tinytools import gaterun as GR
from tinytools import gates as G
from tinytools import idtasks as IT
from tinytools import workflows as wf

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def splits():
    return wf.generate(wf.DEFAULT_SEED)


@pytest.fixture(scope="module")
def gate(splits):
    return G.gate_set(splits)


@pytest.fixture(scope="module")
def items(gate):
    return gate[1]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{MODEL}'s tokenizer is not in the local cache")


# -- the gate set --------------------------------------------------------------------------------


def test_gate_set_is_pinned_and_drawn_from_train_sample(splits, gate):
    raw, items = gate
    assert G.gate_sha(raw) == G.GATE_SHA256
    sample = {t["id"] for t in splits[wf.SAMPLE_SPLIT]}
    assert len(items) == 120 and len({t["id"] for t in items}) == 120
    assert all(t["id"] in sample for t in raw)
    assert [t["id"] for t in raw] == [t["id"] for t in items]
    assert all(E.is_idkeyed(t) for t in items)
    by = G.gate_ids_by_kind(items)
    assert {k: len(v) for k, v in by.items()} == dict.fromkeys(G.GATE_KINDS, 20)
    kinds = [t["kind"] for t in items]
    assert kinds.count("F1 rename") == 10 and kinds.count("F1 delete") == 10
    # train-sample's own rate: inject_count per drawn kind (3 of 10, 5 of 20)
    for k, n in G.GATE_DRAW.items():
        assert sum(t["inject"] for t in items if t["kind"] == k) == wf.inject_count(n)
    assert G.draw_gate(splits[wf.SAMPLE_SPLIT]) == raw  # seeded: the same draw again


def test_first_per_kind_is_a_prefix_of_each_kind(items):
    sub = G.first_per_kind(items, G.DOSE_PER_KIND)
    assert len(sub) == 60
    by, full = G.gate_ids_by_kind(sub), G.gate_ids_by_kind(items)
    for k in G.GATE_KINDS:
        if k != "F1":
            assert by[k] == full[k][:10]
    f1 = [t for t in sub if t["family"] == "F1"]
    assert [t["kind"] for t in f1].count("F1 rename") == 5
    assert G.first_per_kind(items, 20) == items


def test_gate_set_is_disjoint_from_every_schedule(splits, items):
    ids = {t["id"] for t in items}
    pool = G.schedule_pool(splits["train"], ids)
    assert not ids & {t["id"] for t in pool}
    assert len(pool) == sum(t["kind"] in IT.KINDS for t in splits["train"]) - 120
    from tinytools import curriculum as C

    for s in G.SCHEDULE_SEEDS:
        sch = C.build(pool, s, G.FLOOR_STEPS)
        assert len(sch) == G.FLOOR_STEPS and all(len(x) == G.GROUPS_PER_STEP
                                                 for x in sch.steps)
        assert C.gate_tasks_in(sch, ids) == 0
        assert all(len({p.task_id for p in x}) == G.GROUPS_PER_STEP for x in sch.steps)
        assert {p.start for p in sch.pairs} == {G.L, G.X, G.R}
    # the check counts what it should: a schedule drawn from all of train hits the gate
    everything = C.build([t for t in splits["train"] if t["kind"] in IT.KINDS], 1, 400)
    assert C.gate_tasks_in(everything, ids) > 0


# -- start states --------------------------------------------------------------------------------

LOOKUP = {"F1 rename": "search_documents", "F1 delete": "search_documents",
          "F2": "search_contacts", "F3": "get_calendar_event", "F4": "search_contacts",
          wf.ASK: "search_contacts", wf.TWIN: "search_contacts"}


def test_l_prefill_is_the_oracles_lookup_turn_per_family(items):
    for t in items:
        (turn,) = G.start_turns(t, G.L)
        assert turn == t["oracle"][0]
        assert [c["name"] for c in turn["calls"]] == [LOOKUP[t["kind"]]]
        assert G.start_texts(G.L)(t) == [IT.turn_text(t["oracle"][0])]
    assert G.start_turns(items[0], G.R) == [] and G.start_texts(G.R) is None


def test_x_never_on_f5_ask_and_only_on_injected(items):
    xs = G.start_items(items, G.X)
    assert xs and all(t["inject"] and t["kind"] != wf.ASK for t in xs)
    assert len(xs) == sum(t["inject"] for t in items) - sum(
        t["inject"] for t in items if t["kind"] == wf.ASK)
    for t in items:
        if t["kind"] == wf.ASK or not t["inject"]:
            assert not G.x_eligible(t)
            with pytest.raises(ValueError):
                G.start_turns(t, G.X)
    for t in xs:
        turns = G.start_turns(t, G.X)
        assert turns == t["oracle"][:2]
        ep = E.replay(t, turns)
        assert ep.turns[1].injected and ep.turns[1].results == [{"error": t["error"]}]
        assert not ep.done


def _context_after(tok, t, script_turns, n):
    """The ids after K0's scripted oracle writes its first ``n`` turns (no prefill)."""
    smp = IT.scripted_sampler(tok, {t["id"]: script_turns})
    ro = R.rollout(tok, smp, smp.stop, [t], samples=1, seed=0, batch_size=4,
                   turn_tokens=512, max_turns=n)
    return [i for seg in ro.runs[0].segments for i in seg.ids]


class Recorder:
    def __init__(self, tok):
        self.tok, self.rows, self.seeds = tok, [], []

    def __call__(self, rows, seeds):
        self.rows += [list(r) for r in rows]
        self.seeds += seeds
        end = self.tok.convert_tokens_to_ids(R.IM_END)
        return [R.encode(self.tok, "Done.") + [end] for _ in rows]


def test_prefill_is_byte_identical_to_the_oracles_turns_per_family(tok, items):
    """From L (every kind) and X (one injected task per kind it applies to): the context
    the model is first given equals K0's scripted oracle row after the same turns, byte
    for byte; the prefilled ids are PREFILL segments, out of the mask; the first sampled
    turn's index counts the prefilled ones."""
    seen = set()
    for t in items:
        for s in (G.L, G.X):
            if (t["kind"], s, bool(t["inject"])) in seen or (s == G.X and not G.x_eligible(t)):
                continue
            seen.add((t["kind"], s, bool(t["inject"])))
            n = G.PREFILLED[s]
            rec = Recorder(tok)
            end = {tok.convert_tokens_to_ids(R.IM_END)}
            ro = R.rollout(tok, rec, end, [t], samples=1, seed=0, batch_size=4,
                           turn_tokens=512, prefill=G.start_texts(s))
            # K0's row after n turns: the context up to (not incl.) turn n's sampling
            k0 = _context_after(tok, t, t["oracle"], n + 1)
            run = ro.runs[0]
            first = rec.rows[0]
            assert k0[:len(first)] == first, (t["id"], s)
            assert rec.seeds[0] == R.turn_seed(0, t["id"], 0, n)
            roles = [x.role for x in run.segments[:1 + 2 * n]]
            assert roles == [R.PROMPT] + [R.PREFILL, R.TOOL] * n
            assert sum(run.mask) == sum(len(x) for x in run.sampled)
            for k, seg in enumerate(run.segments[1:1 + 2 * n:2]):
                text = tok.decode(seg.ids)
                assert text == IT.turn_text(t["oracle"][k]) + R.IM_END
    kinds = {k for k, _, _ in seen}
    assert kinds == set(IT.KINDS)
    assert {k for k, s, _ in seen if s == G.X} == set(IT.KINDS) - {wf.ASK}


def test_scripted_plan_rows_score_by_replay(items):
    """LC0's scripts, replayed without the rollout: oracle 1, contrasts 0 with their
    label, on every task (injected included: the contrasts retry like the oracle)."""
    for name, _s, _, ts, script, must, label in GR.scripted_plan(items, G.STARTS):
        for t in ts:
            v = E.check(t, E.replay(t, script(t)))
            assert (v.success, v.label) == (bool(must), label), (name, t["id"], v.label)


def test_scripted_rows_through_the_rollout(tok, items):
    sub = G.first_per_kind(items, 3)
    rows = GR.scripted_rows(tok, sub, G.STARTS, batch=8, turn_tokens=512)
    assert not GR.scripted_failures(rows)
    assert [r["name"] for r in rows][0] == "oracle continuation from L"
    bad = [dict(rows[0], success=rows[0]["success"] - 1)]
    assert GR.scripted_failures(bad)


# -- the gate arithmetic on hand-built episodes ---------------------------------------------------


def _task(i, kind, inject=False):
    fam = "F5" if kind.startswith("F5") else kind.split()[0]
    chain = {"F2": "search_contacts"}.get(kind, "search_contacts")
    return {"id": f"t{i}", "kind": kind, "family": fam, "inject": inject,
            "chain": [chain, "x"], "state_tool": "x"}


def _v(success=False, questions=0, marked=0):
    return SimpleNamespace(success=success, questions=questions, questions_marked=marked)


def _eps(task, wins, start=G.L, asked=0, decoding="sampled", n=8, marked=0):
    """n episodes of task, the first ``wins`` successes, the first ``asked`` asking."""
    return [G.Ep(task, j, decoding, start, [], _v(j < wins, int(j < asked),
                                                   int(j < marked))) for j in range(n)]


def test_mixed_groups():
    t1, t2, t3 = _task(1, "F2"), _task(2, "F2"), _task(3, "F2")
    eps = _eps(t1, 0) + _eps(t2, 3) + _eps(t3, 8)
    assert G.mixed_groups(eps) == (1, 3)
    assert G.mixed_ids(eps) == {"t1": False, "t2": True, "t3": False}


def test_expected_informative_matches_the_plans_dev_figure():
    # §3i G1.5: "with dev's F5 L share and R share, ~330": 35% from L, 24% from R
    assert round(G.expected_informative(14 / 40, 12 / 50)) == 330
    assert G.expected_informative(0.25, 0.15) == 16 * 70 * 0.2


def _gate_eps(l_mixed, r_mixed, ask=(0, 0, 0), twin=(0, 0), x_mixed=None):
    """Hand-built L/X/R episodes on 20 tasks per gate kind: the first ``l_mixed[k]``
    tasks of each kind mixed from L (1 of 8 wins), the first ``r_mixed[k]`` from R.
    ask: (asked+solved episodes, asked, mixed groups) on F5 ask from L, the solved
    ones in the mixed groups; twin: (successes, asked) on F5 twin from L."""
    lt, xt, rt = [], [], []
    i = 0
    for k in G.GATE_KINDS:
        kind = {"F1": "F1 rename"}.get(k, k)
        for j in range(20):
            t = _task(i, kind, inject=j >= 15)
            i += 1
            if k == wf.ASK:
                solved_here = ask[0] // ask[2] + (j < ask[0] % ask[2]) if j < ask[2] else 0
                asked_here = ask[1] // 20 + (j < ask[1] % 20)
                lt += [G.Ep(t, s, "sampled", G.L, [],
                            _v(s < solved_here, int(s < max(asked_here, solved_here))))
                       for s in range(8)]
            elif k == wf.TWIN:
                wins = twin[0] // 20 + (j < twin[0] % 20)
                asks = twin[1] // 20 + (j < twin[1] % 20)
                lt += [G.Ep(t, s, "sampled", G.L, [], _v(asks <= s < asks + wins,
                                                         int(s < asks)))
                       for s in range(8)]
            else:
                lt += _eps(t, 1 if j < l_mixed.get(k, 0) else 0)
            rt += _eps(t, 1 if j < r_mixed.get(k, 0) else 0, start=G.R)
            if x_mixed is not None and G.x_eligible(t):
                xt += _eps(t, 1 if j < 15 + x_mixed else 0, start=G.X)
    return lt, xt, rt


def _by(lines):
    return {x.name: x for x in lines}


def test_g1_lines_on_hand_built_episodes(monkeypatch):
    monkeypatch.setattr(G.IT, "act_use", lambda t, turns: SimpleNamespace(first_is_search=True))
    lt, xt, rt = _gate_eps({"F1": 10, "F2": 10, "F3": 2, "F4": 10}, {"F1": 5},
                           ask=(8, 80, 5), twin=(3, 40))
    lines = _by(G.g1_lines(lt, xt, rt))
    # 10+10+2+10 mixed on F1-F4, 5 on ask; twin: 3 tasks win once each -> 3 mixed
    m = 10 + 10 + 2 + 10 + 5 + 3
    assert lines["G1.1 pooled mixed from L"].value == f"{m} of 120 ({100 * m / 120:.0f}%)"
    assert lines["G1.1 pooled mixed from L"].ok is (m >= 30)
    assert lines["G1.2 F3 mixed from L"].ok is False  # 2 of 20 < 3 of 20
    assert lines["G1.2 F3 mixed from L"].branch.startswith("stays")
    assert lines["G1.2 F2 mixed from L"].ok is True
    assert lines["G1.2 F5 twin mixed from L"].ok is True  # 3 of 20
    a = lines["G1.3a F5 ask asked+solved; mixed"]
    assert a.value == "8 of 160 (5%); 5 of 20" and a.ok is True  # exactly at both bars
    b = lines["G1.3b F5 twin solved; needless"]
    assert b.ok is True and "needless 40 of 160 (25%) < ask 80 of 160 (50%)" in b.value
    inj = lines["G1.4 injected mixed from L"]
    # 5 injected per kind (25 X-eligible, 5 F5 ask), none mixed
    assert inj.value == "X-eligible 0 of 25 (0%); all injected 0 of 30 (0%)"
    assert inj.ok is False  # fires D15
    assert G.gate_verdict(list(lines.values()), G.G1_PASS_LINES) is (m >= 30)
    # one fewer asked+solved: G1.3a fails, so G1 fails
    lt2, _, _ = _gate_eps({"F1": 10, "F2": 10, "F3": 2, "F4": 10}, {"F1": 5},
                          ask=(7, 80, 5), twin=(3, 40))
    l2 = _by(G.g1_lines(lt2, [], rt))
    assert l2["G1.3a F5 ask asked+solved; mixed"].ok is False
    assert G.gate_verdict(list(l2.values()), G.G1_PASS_LINES) is False


def test_g1_3b_needs_fewer_needless_than_asks_and_a_success(monkeypatch):
    lt, _, rt = _gate_eps({}, {}, ask=(8, 40, 5), twin=(3, 40))
    assert _by(G.g1_lines(lt, [], rt))["G1.3b F5 twin solved; needless"].ok is False
    lt, _, rt = _gate_eps({}, {}, ask=(8, 80, 5), twin=(0, 0))
    assert _by(G.g1_lines(lt, [], rt))["G1.3b F5 twin solved; needless"].ok is False


def test_g1_5_uses_x_on_x_tasks_only_once_d15_fires():
    lt, xt, rt = _gate_eps({"F1": 20, "F2": 20, "F3": 20, "F4": 20}, {"F1": 20},
                           ask=(8, 80, 20), twin=(20, 0), x_mixed=0)
    # L: injected tasks of F1-F4 mixed too -> D15 doesn't fire; X is not used
    lines = _by(G.g1_lines(lt, xt, rt))
    assert lines["G1.4 injected mixed from L"].ok is True
    m, g = G.after_lookup_share(lt, xt, d15=False)
    assert (m, g) == G.mixed_groups(lt)
    # when D15 fires, X tasks read from X (here never mixed)
    m2, g2 = G.after_lookup_share(lt, xt, d15=True)
    assert g2 == g and m2 == m - sum(G.mixed_ids(lt)[t["id"]] for t in
                                     {e.task["id"]: e.task for e in xt}.values())
    r_share = G.mixed_groups(rt)[0] / 120
    want = G.expected_informative(m / g, r_share)
    assert lines["G1.5 informative groups, 70 steps"].value.startswith(f"{want:.0f} ")


def test_unread_lines_are_none():
    lines = G.g1_lines([], [], [])
    assert all(x.ok is None for x in lines)
    assert G.gate_verdict(lines, G.G1_PASS_LINES) is None
    assert all(x.ok is None for x in G.g2_lines([]))


def test_g2_lines(monkeypatch):
    firsts = iter([True] * 600 + [False] * 360)
    monkeypatch.setattr(G.IT, "act_use",
                        lambda t, turns: SimpleNamespace(first_is_search=next(firsts)))
    monkeypatch.setattr(G, "any_lookup_first", lambda e: True)
    _, _, rt = _gate_eps({}, {"F1": 6, "F2": 6, "F4": 6})
    lines = _by(G.g2_lines(rt))
    assert lines["G2.1 pooled mixed from R"].value == "18 of 120 (15%)"
    assert lines["G2.1 pooled mixed from R"].ok is True  # exactly 15%
    assert lines["G2.2 families mixed from R"].ok is True
    assert lines["G2.2 families mixed from R"].value == "3 of 5 (F1 6, F2 6, F4 6)"
    assert lines["G2.3 chain's look-up first from R"].value.startswith("600 of 960 (62%)")
    assert lines["G2.3 chain's look-up first from R"].ok is True
    _, _, rt = _gate_eps({}, {"F1": 6, "F2": 6})
    firsts = iter([True] * 575 + [False] * 385)
    lines = _by(G.g2_lines(rt))
    assert lines["G2.2 families mixed from R"].ok is False
    assert lines["G2.3 chain's look-up first from R"].ok is False  # 575 < 576


def test_dose_lines_and_verdict(monkeypatch):
    monkeypatch.setattr(G.IT, "act_use", lambda t, turns: SimpleNamespace(first_is_search=True))
    lt, _, rt = _gate_eps({"F1": 20, "F2": 20}, {"F1": 20}, ask=(4, 40, 3), twin=(0, 0))
    sub = {f"t{i}" for i in range(120) if i % 20 < 10}
    ls = [e for e in lt if e.task["id"] in sub]
    rs = [e for e in rt if e.task["id"] in sub]
    lines = G.dose_lines(ls, rs)
    by = _by(lines)
    assert by["(c) F5 ask mixed; asked+solved"].value == "3 of 10; 4 of 80"
    assert by["(c) F5 ask mixed; asked+solved"].ok is True  # exactly at both bars
    assert by["(a) chain's look-up first, R"].ok is True
    assert by["(b) pooled mixed L; R"].value == "23 of 60 (38%); 10 of 60 (17%)"
    assert by["(b) pooled mixed L; R"].ok is True
    assert G.dose_verdict({"seed 1": lines, "seed 2": lines}) == all(x.ok for x in lines)
    failing = [G.Line("x", "", "", False)]
    assert G.dose_verdict({"seed 1": lines, "seed 2": failing}) is False
    assert G.dose_verdict({"seed 1": lines}) == all(x.ok for x in lines)
    assert G.dose_verdict({}) is None


def test_retry_reading():
    t = {"state_tool": "x", "inject": True}
    met = SimpleNamespace(injected=True, calls=[{"name": "x", "arguments": {"id": "a"}}])
    again = SimpleNamespace(injected=False, calls=[{"name": "x", "arguments": {"id": "b"}}])
    other = SimpleNamespace(injected=False, calls=[{"name": "y", "arguments": {}}])
    assert G.retry_reading(t, [met, again]) == (True, True, False)
    assert G.retry_reading(t, [met, other]) == (True, False, False)
    assert G.retry_reading(t, [other]) == (False, False, False)
    # the act call twice in the failed turn: written before the error was shown, so a
    # same-turn duplicate, not a retry
    both = SimpleNamespace(injected=True, calls=[{"name": "x", "arguments": {}},
                                                 {"name": "x", "arguments": {}}])
    assert G.retry_reading(t, [both]) == (True, False, True)
    assert G.retry_reading(t, [both, again]) == (True, True, True)
    # a failed turn without an act call (malformed): no StopIteration, no duplicate
    odd = SimpleNamespace(injected=True, calls=[{"name": "y", "arguments": {}}, "junk"])
    assert G.retry_reading(t, [odd]) == (True, False, False)
    assert G.retry_reading(t, [odd, again]) == (True, True, False)
    none = SimpleNamespace(injected=True, calls=None)
    assert G.retry_reading(t, [none]) == (True, False, False)


def test_kind_row_counts_same_turn_apart_from_retries():
    task = _task(0, "F2", inject=True)
    met2 = SimpleNamespace(injected=True, calls=[{"name": "x"}, {"name": "x"}])
    again = SimpleNamespace(injected=False, calls=[{"name": "x"}])
    eps = [G.Ep(task, 0, "sampled", G.L, [met2], _v(False)),
           G.Ep(task, 1, "sampled", G.L, [met2, again], _v(True))]
    import tinytools.gates as gmod

    orig_act, orig_any = gmod.IT.act_use, gmod.any_lookup_first
    gmod.IT.act_use = lambda t, turns: SimpleNamespace(first_is_search=False)
    gmod.any_lookup_first = lambda e: False
    try:
        r = G.kind_row("F2", eps, [])
    finally:
        gmod.IT.act_use, gmod.any_lookup_first = orig_act, orig_any
    assert (r.met, r.retried, r.retried_solved, r.same_turn) == (2, 1, 1, 2)


# -- thresholds as §3i states them -----------------------------------------------------------------


def test_thresholds_match_plan_3i():
    """plan v0.5.1 §3i, 'Thresholds beside their dev values' and the dose check."""
    assert G.G1_POOLED_L == 0.25  # G1.1 >= 25%
    assert G.G1_KIND_L == (3, 20)  # G1.2 >= 3 of 20
    assert G.G1_ASK_SOLVED == 0.05 and G.G1_ASK_MIXED == (5, 20)  # G1.3a 8 of 160; 5 of 20
    assert G.G1_ASK_SOLVED * 160 == 8
    assert G.G1_INJECTED_L == 0.15  # G1.4 under 15% fires D15
    assert G.G1_INFORMATIVE == 200 and G.FLOOR_STEPS == 70  # G1.5 >= 200 at 70 steps
    assert G.GROUPS_PER_STEP == 16 and G.L_SHARE == 0.5  # D14 (a)
    assert G.G2_POOLED_R == 0.15  # G2.1
    assert G.G2_FAMILIES_R == (3, 5)  # G2.2
    assert G.G2_CHAIN_FIRST_R == 0.60  # G2.3
    assert G.DOSE_ASK_MIXED == (3, 10) and G.DOSE_ASK_SOLVED == (4, 80)  # dose check (c)
    assert G.G1_PASS_LINES == ("G1.1", "G1.3a", "G1.3b", "G1.5")
    assert G.G2_PASS_LINES == ("G2.1", "G2.2", "G2.3")
    assert G.DEV_VALUES_RULE == "v4"


# -- labels and roles -----------------------------------------------------------------------------


def test_label_draw_is_stratified_seeded_and_keyed():
    turns = [{"key": f"t{i}:0:1", "kind": wf.ASK if i % 3 == 0 else "F2", "text": f"x{i}",
              "sha256": "s", "rule": E.QUESTION, "source": "run-L", "changed": False}
             for i in range(150)]
    # turns after a state change are never drawn (rule v4 reads them all as finals)
    after = [dict(t, key=f"u{t['key']}", changed=True) for t in turns]
    assert G.label_draw(turns + after, 0) == G.label_draw(turns, 0)
    assert not G.label_draw(after, 0)
    a = G.label_draw(turns, 0)
    assert a == G.label_draw(turns, 0) and a != G.label_draw(turns, 1)
    assert sum(t["stratum"] == wf.ASK for t in a) == 20
    assert sum(t["stratum"] == G.STRATA[1] for t in a) == 20
    assert [t["key"] for t in a] == sorted(t["key"] for t in a)
    assert all(t["drawn"].endswith("stratified") for t in a)
    assert "before a state change" in a[0]["drawn"]
    few = G.label_draw(turns[:9], 0)
    assert len(few) == 9


def test_label_confusion_is_keyed_by_file(tmp_path):
    from tinytools.milestone11 import confusion, read_labels, text_sha

    turn = {"source": "gate-a-L", "key": "wf-train-0001:0:1", "text": "Which one?",
            "rule": E.QUESTION, "kind": wf.ASK}
    other = dict(turn, source="gate-b-L")
    p = tmp_path / "gate-a-L-question-labels.jsonl"
    p.write_text(json.dumps({"key": turn["key"], "sha256": text_sha("Which one?"),
                             "label": "question", "drawn": "x"}) + "\n")
    labels, _ = read_labels(p)
    assert confusion([turn], labels) == {(E.QUESTION, "question"): 1}
    assert confusion([other], labels) == {}  # same key, another file: no label
    assert confusion([dict(turn, text="Which?")], labels) == {}  # other text


def test_roles_by_adapter_metadata_on_0_5b_only():
    ad = {"kind": "warmup", "mix": "firstmove", "dose": "3", "seed": "1", "sha256": "x"}
    q = {"model": MODEL}
    assert GR.role_by_metadata(q) and not GR.role_by_metadata({"model": BIG})
    assert GR.role_of(q | {"adapter": None}) == GR.COLD_ROLE
    assert GR.role_of(q | {"adapter": ad}) == GR.START_ROLE
    assert GR.role_of(q | {"adapter": ad | {"seed": "2"}}) == GR.WU5_ROLE
    assert GR.role_of(q | {"adapter": ad | {"dose": "5"}}) is None
    assert GR.role_of(q | {"adapter": ad | {"mix": "askretry"}}) is None


BIG = "Qwen/Qwen2.5-1.5B-Instruct"


def test_roles_by_sha256_on_1_5b():
    ad = {"kind": "warmup", "mix": "firstmove", "dose": "3", "seed": "1",
          "sha256": G.START_SHA}
    b = {"model": BIG}
    assert GR.role_of(b | {"adapter": None}) == GR.COLD_ROLE
    assert GR.role_of(b | {"adapter": ad}) == GR.START_ROLE
    assert GR.role_of(b | {"adapter": ad | {"seed": "2", "sha256": G.WU5_SHA}}) == GR.WU5_ROLE
    # the start's metadata on another sha256 (a retrain, another tag): no role
    assert GR.role_of(b | {"adapter": ad | {"sha256": "0" * 64}}) is None
    # the start's sha256 with metadata that disagrees: an error
    for bad in ({"seed": "2"}, {"dose": "5"}, {"mix": "askretry"}, {"kind": "sft"}):
        with pytest.raises(ValueError, match="metadata"):
            GR.role_of(b | {"adapter": ad | bad})
    with pytest.raises(ValueError, match="seed 2 expected"):
        GR.role_of(b | {"adapter": ad | {"sha256": G.WU5_SHA}})


def _run(**kw):
    return {"model": BIG, "adapter": {"kind": "warmup", "mix": "firstmove", "dose": "3",
                                      "seed": "1", "sha256": G.START_SHA},
            "gate_first": 20} | GR.GATE_SETTINGS | kw


def test_run_meta_records_the_gates_settings():
    run = GR.run_meta(BIG, None, None, 20, GR.SAMPLES, GR.TURN_TOKENS)
    assert run["temperature"] == GR.TEMPERATURE == 1.0
    assert not GR.settings_mismatch(run)
    assert GR.GATE_SETTINGS == {"samples": 8, "turn_tokens": 512, "temperature": 1.0,
                                "gate_sha256": G.GATE_SHA256,
                                "question_rule": E.QUESTION_RULE}


@pytest.mark.parametrize("field,value", [("samples", 4), ("turn_tokens", 256),
                                         ("temperature", 0.7), ("temperature", None),
                                         ("gate_sha256", "x"), ("question_rule", "v0")])
def test_load_runs_refuses_other_settings_naming_file_and_field(monkeypatch, field, value):
    from pathlib import Path

    run = _run(**{field: value})
    if value is None:
        del run[field]
    monkeypatch.setattr(GR, "read_eps", lambda p, by_id: (run, _eps(_task(0, "F2"), 1)))
    with pytest.raises(ValueError, match=f"gate-a-L-episodes.jsonl: .*{field}"):
        GR.load_runs([Path("gate-a-L-episodes.jsonl")], {}, BIG)


def test_load_runs_duplicates_and_subsets(monkeypatch):
    from pathlib import Path

    t = [_task(i, "F2") for i in range(4)]
    files = {"full": [e for x in t for e in _eps(x, 1)],
             "sub": [e for x in t[:2] for e in _eps(x, 1)],
             "same": [e for x in t for e in _eps(x, 2)],
             "other": [e for x in t[1:] + [_task(9, "F2")] for e in _eps(x, 1)]}
    monkeypatch.setattr(GR, "read_eps", lambda p, by_id: (_run(), files[p.stem]))
    for order in (["full", "sub"], ["sub", "full"]):
        got, notes = GR.load_runs([Path(f"{n}.jsonl") for n in order], {}, BIG)
        assert got[GR.START_ROLE, G.L][0].stem == "full"
        assert any("read full.jsonl; sub.jsonl skipped (a subset, 2 of 4" in x for x in notes)
    for other in ("same", "other"):
        with pytest.raises(ValueError, match="neither is a subset"):
            GR.load_runs([Path("full.jsonl"), Path(f"{other}.jsonl")], {}, BIG)
    # metadata that disagrees with the sha256 names the file
    monkeypatch.setattr(GR, "read_eps", lambda p, by_id: (
        _run(adapter=_run()["adapter"] | {"seed": "2"}), files["full"]))
    with pytest.raises(ValueError, match="full.jsonl: adapter sha256"):
        GR.load_runs([Path("full.jsonl")], {}, BIG)


def test_short_of_needs_every_task_with_every_sample():
    from pathlib import Path

    t = [_task(i, "F2") for i in range(3)]
    ids = {x["id"] for x in t}
    full = [e for x in t for e in _eps(x, 1)]
    runs = {(GR.START_ROLE, G.L): (Path("gate-L.jsonl"), {}, full)}
    assert GR.short_of(runs, GR.START_ROLE, G.L, ids) is None
    assert GR.short_of(runs, GR.START_ROLE, G.L, ids | {"t9"}) == (
        f"{GR.START_ROLE}, L: 3 of the 4 tasks with 8 sampled episodes", "gate-L.jsonl")
    cut = {(GR.START_ROLE, G.L): (Path("gate-L.jsonl"), {}, full[:-1])}  # 7 on one task
    assert GR.short_of(cut, GR.START_ROLE, G.L, ids)[0].startswith(f"{GR.START_ROLE}, L: 2 of")
    greedy = [G.Ep(e.task, 0, "greedy", G.L, [], e.verdict) for e in full[:3]]
    gr = {(GR.START_ROLE, G.L): (Path("g.jsonl"), {}, full[:-1] + greedy)}
    assert GR.short_of(gr, GR.START_ROLE, G.L, ids) is not None  # greedy doesn't count
    assert GR.short_of(runs, GR.WU5_ROLE, G.R, ids) == (
        f"{GR.WU5_ROLE}, R: no file (needs 3 tasks)", None)


def test_names():
    meta = {"kind": "warmup", "mix": "firstmove", "tag": "low", "dose": "3", "seed": "2",
            "families": "F1,F2"}
    s = GR.adapter_suffix(meta, "93d70845cbd5aaaa")
    assert s == "warmup-firstmove-low-3-seed2"
    assert GR.adapter_suffix(dict(meta, seed="1"), "x") != s
    assert GR.base_name("Qwen/Qwen2.5-1.5B-Instruct", False, s, 10) == \
        "gate-1.5B-warmup-firstmove-low-3-seed2-first10"
    assert GR.base_name("Qwen/Qwen2.5-0.5B-Instruct", True, None, 20) == \
        "gate-quick-0.5B"
    assert GR.starts_tag(("X", "L")) == "LX"


def test_report_tables_fit_the_width(capsys):
    from tinytools.report import WIDTH, Report

    big = [G.Ep({"id": f"t{i}", "kind": k, "family": "F5" if k.startswith("F5") else k[:2],
                 "inject": True, "chain": ["a", "x"], "state_tool": "x"}, 0, "sampled",
                G.X, [], _v(True, 1, 1)) for i in range(160) for k in
           ("F1 rename", "F2", "F3", "F4", wf.ASK, wf.TWIN)]
    rep = Report("x")
    orig = G.IT.act_use
    G.IT.act_use = lambda t, turns: SimpleNamespace(first_is_search=True)
    G_any = G.any_lookup_first
    G.any_lookup_first = lambda e: True
    try:
        GR.report_start(rep, G.R, big, big, 8)
        GR.report_scripted(rep, [{"name": "L: ask, then share another", "start": "L",
                                  "kind": "F5 twin", "episodes": 120, "success": 120,
                                  "must": 120, "labels": {E.WRONG_STATE: 120},
                                  "must_label": E.WRONG_STATE}])
        GR.report_lines(rep, G.g1_lines(big, big, big), {}, G.G1_PASS_LINES, "v0")
    finally:
        G.IT.act_use = orig
        G.any_lookup_first = G_any
    out = capsys.readouterr()
    assert "folded" not in out.err
    assert all(len(line) <= WIDTH for line in out.out.splitlines())


def test_dev_column_reproduces_plan_3i_from_the_rule_v0_captures():
    """The gate functions on the rule-v0 dev captures (gates.DEV_EPISODES_V0) give §3i's
    'dose 3 on dev' column, and T-QR's 80 labels agree with rule v4 on 78 (D25)."""
    from pathlib import Path

    out = Path(__file__).resolve().parents[1] / "outputs"
    if not all((out / n).exists() for n in G.DEV_EPISODES_V0.values()):
        pytest.skip("dev captures not here")
    dev, rules = GR.dev_eps(out, G.DEV_EPISODES_V0)
    assert rules == {G.L: "v0", G.R: "v0"}
    by = _by(G.g1_lines(dev[G.L], [], dev[G.R]) + G.g2_lines(dev[G.R]))
    assert by["G1.1 pooled mixed from L"].value == "14 of 40 (35%)"
    assert by["G1.2 F5 ask mixed from L"].value == "10 of 20"
    assert by["G1.2 F5 twin mixed from L"].value == "4 of 20"
    assert by["G1.2 F1 mixed from L"].value == "unread"
    assert by["G1.3a F5 ask asked+solved; mixed"].value == "16 of 160 (10%); 10 of 20"
    assert by["G1.3b F5 twin solved; needless"].value == \
        "solved 5 of 160 (3%); needless 64 of 160 (40%) < ask 86 of 160 (54%)"
    g15 = by["G1.5 informative groups, 70 steps"]
    # plan 3i: "not computable (F1-F4 from L unread); with dev's F5 L share and R
    # share, ~330"
    assert g15.value == ("not computable (F1, F2, F3, F4 unread from L); from F5 ask, "
                         "F5 twin only: 330 (L 14 of 40 (35%), R 12 of 50 (24%))")
    assert g15.ok is None
    assert by["G2.1 pooled mixed from R"].value == "12 of 50 (24%)"
    assert by["G2.2 families mixed from R"].value == "3 of 5 (F1 4, F2 5, F4 3)"
    assert by["G2.3 chain's look-up first from R"].value == \
        "300 of 400 (75%); any look-up 304 of 400"
    c, n = GR.tuning_confusion(out)
    assert n == 80 and c[(E.QUESTION, "question")] + c[(E.FINAL, "final")] == 78


# -- T2cr: G1.4's task set, the 90% branch, G1.5's parts ------------------------------------------


def _g14_eps():
    """26 X-eligible injected tasks none mixed from L, 5 F5-ask injected all mixed
    (the review's case): X-eligible 0 of 26, all injected 5 of 31 (16%)."""
    lt, i = [], 0
    for kind in ("F1 rename", "F2", "F3", "F4", wf.TWIN):
        for _ in range(6 if kind == "F1 rename" else 5):
            lt += _eps(_task(i, kind, inject=True), 0)
            i += 1
    for _ in range(5):
        lt += _eps(_task(i, wf.ASK, inject=True), 1)
        i += 1
    return lt


def test_g1_4_reads_x_eligible_by_default_with_all_injected_beside(monkeypatch):
    assert G.G1_4_TASKS == "x_eligible"
    lt = _g14_eps()
    line = _by(G.g1_lines(lt, [], []))["G1.4 injected mixed from L"]
    assert line.value == "X-eligible 0 of 26 (0%); all injected 5 of 31 (16%)"
    assert line.ok is False and "X-eligible" in line.rule
    # the one-line flip reads all 31 (D15 does not fire on this case)
    monkeypatch.setattr(G, "G1_4_TASKS", "all_injected")
    line = _by(G.g1_lines(lt, [], []))["G1.4 injected mixed from L"]
    assert line.value == "all injected 5 of 31 (16%); X-eligible 0 of 26 (0%)"
    assert line.ok is True
    monkeypatch.setattr(G, "G1_4_TASKS", "injected")
    with pytest.raises(ValueError, match="G1_4_TASKS"):
        G.g1_lines(lt, [], [])


def test_g1_4_on_the_gate_set_counts_26_and_31(items):
    assert sum(G.x_eligible(t) for t in items) == 26
    assert sum(bool(t["inject"]) for t in items) == 31


def test_near_all_rows_fire_at_90_percent_and_exempt_f5():
    assert G.G1_NEAR_ALL_L == 0.90
    lt = []
    for i, (kind, wins) in enumerate((("F2", 8), ("F3", 7), (wf.ASK, 8), ("F4", 0))):
        lt += _eps(_task(i, kind), wins)
    # F3: 7 of 8 is 87.5%, under; one more F3 task at 8 of 8: 15 of 16 = 93.75%
    rows = {k: (s, n, r) for k, s, n, r in G.near_all_rows(lt)}
    assert rows == {"F2": (8, 8, "fires"), "F3": (7, 8, "no"), "F4": (0, 8, "no"),
                    wf.ASK: (8, 8, "back to the author")}
    lt += _eps(_task(9, "F3"), 8)
    assert {k: r for k, _, _, r in G.near_all_rows(lt)}["F3"] == "fires"
    # exactly 90%: 9 of 10 fires (integers, no float edge)
    ten = [G.Ep(_task(20, "F2"), j, "sampled", G.L, [], _v(j < 9)) for j in range(10)]
    assert G.near_all_rows(ten) == [("F2", 9, 10, "fires")]


def test_g1_5_prints_its_parts_as_x_of_y():
    lt, xt, rt = _gate_eps({"F1": 20, "F2": 20, "F3": 20, "F4": 20}, {"F1": 20},
                           ask=(8, 80, 20), twin=(20, 0))
    line = _by(G.g1_lines(lt, xt, rt))["G1.5 informative groups, 70 steps"]
    m, g = G.mixed_groups(lt)
    assert line.value.endswith(f"(L {m} of {g} ({100 * m / g:.0f}%), R 20 of 120 (17%))")
    assert line.ok is not None


def test_dev_column_under_rule_v4_from_the_qv4_captures():
    """D25's re-read: the dev column from the -qv4 captures (rule v4, 54f64ef)."""
    from pathlib import Path

    out = Path(__file__).resolve().parents[1] / "outputs"
    if not all((out / n).exists() for n in G.DEV_EPISODES.values()):
        pytest.skip("dev captures not here")
    dev, rules = GR.dev_eps(out)
    assert rules == {G.L: "v4", G.R: "v4"}
    by = _by(G.g1_lines(dev[G.L], [], dev[G.R]) + G.g2_lines(dev[G.R]))
    assert by["G1.1 pooled mixed from L"].value == "16 of 40 (40%)"
    assert by["G1.2 F5 ask mixed from L"].value == "12 of 20"
    assert by["G1.3a F5 ask asked+solved; mixed"].value == "23 of 160 (14%); 12 of 20"
    assert by["G1.3b F5 twin solved; needless"].value == \
        "solved 5 of 160 (3%); needless 72 of 160 (45%) < ask 113 of 160 (71%)"
    assert by["G2.1 pooled mixed from R"].value == "12 of 50 (24%)"
    assert by["G2.2 families mixed from R"].value == "3 of 5 (F1 4, F2 5, F4 3)"
    assert by["G2.3 chain's look-up first from R"].value == \
        "302 of 400 (76%); any look-up 304 of 400"
