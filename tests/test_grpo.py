"""Post 10's GRPO core (tinytools.grpo): agreement with post 8, the reward, the shuffle, the plan."""

import ast
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from tinytools import grpo as G
from tinytools import onetool_tasks as ot
from tinytools import tasks

sys.path.insert(0, str(Path(__file__).parent))
import post8_grpo as P8  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POST8_FILE = (ROOT.parent / "llm-architectures-refresher" / "src" / "llmrefresher" / "demos"
              / "d08_rewards.py")


# -- agreement with post 8 -----------------------------------------------------------------


def test_the_vendored_copy_is_post_8s_code():
    if not POST8_FILE.exists():
        pytest.skip("llm-architectures-refresher is not next to this repository")
    theirs = POST8_FILE.read_text()
    ours = (Path(__file__).parent / "post8_grpo.py").read_text()

    def segments(src):
        tree = ast.parse(src)
        lines = src.splitlines()
        return {n.name: "\n".join(lines[n.lineno - 1 - len(n.decorator_list):n.end_lineno])
                for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}

    a, b = segments(theirs), segments(ours)
    for name in P8.FUNCTIONS:
        assert b[name] == a[name], name
    tree = ast.parse(theirs)
    consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Name) and t.id in ("CLIP", "BETA", "EPS")}
    assert consts == {"CLIP": P8.CLIP, "BETA": P8.BETA, "EPS": P8.EPS}


def _batch(seed: int, n: int = 6, t: int = 9, off: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    logp = -torch.rand(n, t, generator=g, dtype=torch.float64) * 3
    old = logp + off * torch.randn(n, t, generator=g, dtype=torch.float64)
    ref = logp + 0.3 * torch.randn(n, t, generator=g, dtype=torch.float64)
    adv = torch.randn(n, generator=g, dtype=torch.float64)
    mask = torch.zeros(n, t, dtype=torch.float64)
    for i in range(n):
        mask[i, : 1 + (i * 3) % t] = 1.0
    return logp, old, ref, adv, mask


@pytest.mark.parametrize("off", [0.0, 0.05, 0.5])  # ratio 1; near 1; far, so the clip binds
@pytest.mark.parametrize("beta", [0.04, 0.0])
def test_the_objective_matches_post_8_on_the_same_inputs(off, beta):
    logp, old, ref, adv, mask = _batch(3, off=off)
    a_in = logp.clone().requires_grad_(True)
    b_in = logp.clone().requires_grad_(True)
    ours = G.grpo_objective(a_in, old, ref, adv, mask, 0.2, beta)
    theirs = P8.grpo_objective(b_in, old, ref, adv, mask, 0.2, beta)
    ours.loss.backward()
    theirs.loss.backward()
    assert ours.loss.item() == theirs.loss.item()
    for f in ("surrogate", "kl", "ratio_min", "ratio_max", "clipped"):
        assert getattr(ours, f) == getattr(theirs, f), f
    assert torch.equal(a_in.grad, b_in.grad)
    if off == 0.5:
        assert ours.clipped > 0  # the case exercises the clip
    if off == 0.0:
        assert ours.ratio_min == ours.ratio_max == 1.0 and ours.clipped == 0.0


def test_micro_batches_combine_to_the_whole_batch():
    """Summing -per_answer / N over chunks is post 8's chunk weighting: the same gradient."""
    logp, old, ref, adv, mask = _batch(5, n=8, off=0.2)
    whole = logp.clone().requires_grad_(True)
    G.grpo_objective(whole, old, ref, adv, mask).loss.backward()
    parts = logp.clone().requires_grad_(True)
    for s in (slice(0, 3), slice(3, 8)):
        t = G.grpo_objective(parts[s], old[s], ref[s], adv[s], mask[s])
        (-t.per_answer.sum() / 8).backward()
    assert torch.allclose(whole.grad, parts.grad, rtol=0, atol=1e-15)


def test_the_advantage_is_post_8s():
    g = torch.Generator().manual_seed(0)
    r = (torch.rand(16, 8, generator=g) > 0.5).float()
    r[0] = 1.0  # an all-right group
    r[1] = 0.0  # an all-wrong one
    assert torch.equal(G.group_advantages(r), P8.group_advantages(r))
    a = G.group_advantages(r)
    assert torch.all(a[0] == 0) and torch.all(a[1] == 0)


def test_the_k3_kl_is_zero_at_the_reference_and_positive_away():
    logp, old, _, adv, mask = _batch(1)
    t = G.grpo_objective(logp, logp, logp, adv, mask)
    assert t.kl == 0.0
    t = G.grpo_objective(logp, logp, logp + 0.1, adv, mask)
    assert t.kl > 0


# -- which tasks want a call ----------------------------------------------------------------


def test_call_expected_comes_from_kind_and_reference_not_tool():
    # a doesn't-fit record's tool is the job it needs, often an executable tool
    t = {"id": "x", "kind": ot.NOT_FIT, "tool": "calculator", "reference": None,
         "tools": ["create_document"]}
    assert G.call_expected(t) is False
    t = {"id": "y", "kind": ot.FITS, "tool": "calculator",
         "reference": {"name": "calculator", "arguments": {"expression": "1 + 2"}}}
    assert G.call_expected(t) is True
    assert G.call_expected({"id": "z", "kind": tasks.NO_FIT, "reference": None}) is False
    with pytest.raises(ValueError):
        G.call_expected({"id": "bad", "kind": ot.FITS, "reference": None})
    with pytest.raises(ValueError):
        G.call_expected({"id": "bad", "kind": tasks.NO_FIT, "reference": _REF})
    with pytest.raises(ValueError):
        G.call_expected({"id": "bad", "kind": "plain", "reference": None})


def test_kinds_never_merge_with_sub_kinds_or_phrasings():
    """The plan and the reward group by ``kind``; no one-tool sub-kind or phrasing is a
    post 9 kind name (a review found "choose+fill" was once both)."""
    names = {s for subs in ot.SUBKINDS.values() for s in subs} | {ot.EXPLICIT, ot.TRICKY}
    assert not names & set(tasks.KINDS)
    assert len(set(G.ALL_KINDS)) == 5
    assert set(G.ALL_KINDS) == set(ot.STEP_MIX)


def test_every_train_task_has_a_consistent_kind_and_reference():
    d = ROOT / "data" / "tasks"
    if not (d / "onetool-train.jsonl").exists():
        pytest.skip("data/tasks not generated")
    exec_offered = 0
    for name in ("train.jsonl", "onetool-train.jsonl"):
        for line in (d / name).read_text().split("\n"):
            if line:
                t = json.loads(line)
                want = G.call_expected(t)
                if t["kind"] == ot.NOT_FIT and t["tool"] in ot.tools.EXECUTABLE_NAMES:
                    assert want is False
                    exec_offered += 1
    assert exec_offered > 0  # the trap the rule guards against is in the data


# -- the reward -----------------------------------------------------------------------------

_REF = {"name": "calculator", "arguments": {"expression": "27 * 348"}}

EXPECTED = {  # (call task?, label): (strict, partial, strict on the tag-free reading)
    (True, "right call"): (1, 1, 1),
    (True, "call, operands swapped"): (1, 1, 1),
    (True, "call on the answer itself"): (0, 0, 0),  # right name, no value right: 0
    (True, "wrong arguments"): (0, 0, 0),
    (True, "wrong function"): (0, 0, 0),
    (True, "right call twice"): (0, 0, 0),
    (True, "unparseable tag"): (0, 0, 0),
    (True, "bare JSON call, no tag"): (0, 0, 1),
    (True, "prose answer"): (0, 0, 0),
    (True, "right call, cut off after"): (1, 1, 1),
    (True, "empty reply"): (0, 0, 0),
    (False, "prose decline"): (1, 1, 1),
    (False, "short decline"): (1, 1, 1),
    (False, "decline at <|endoftext|>"): (0, 0, 0),
    (False, "capped ramble"): (0, 0, 0),
    (False, "empty reply"): (0, 0, 0),
    (False, "whitespace only"): (0, 0, 0),
    (False, "called anyway"): (0, 0, 0),
    (False, "unparseable tag"): (0, 0, 0),
    (False, "bare JSON call, no tag"): (1, 1, 0),
}


def test_the_truth_table_covers_every_case_and_gives_these_rewards():
    rows = G.truth_rows()
    assert {(c.call_task, c.label) for c, *_ in rows} == set(EXPECTED)
    for c, strict, partial, tagfree in rows:
        assert (strict, partial, tagfree) == EXPECTED[(c.call_task, c.label)], c.label


def test_the_decline_rule():
    assert G.declined("No tool here does that.", G.ENDED_TURN)
    assert not G.declined("No tool here does that.", G.ENDED_OTHER)
    assert not G.declined("No tool here does that.", G.CAPPED)
    assert not G.declined("", G.ENDED_TURN)
    assert not G.declined("\n\t ", G.ENDED_TURN)
    assert not G.declined("Sure. <tool_call>", G.ENDED_TURN)


def test_how_a_reply_ended():
    assert G.ending([5, 7, 9], False, 9) == G.ENDED_TURN
    assert G.ending([5, 7, 8], False, 9) == G.ENDED_OTHER
    assert G.ending([5, 7, 9], True, 9) == G.CAPPED
    assert G.ending([], False, 9) == G.CAPPED


def _call(fn, **args):
    return "<tool_call>\n" + json.dumps({"name": fn, "arguments": args}) + "\n</tool_call>"


def test_partial_credit_is_name_gated_and_scores_keys_and_values():
    ref = {"name": "create_calendar_event",
           "arguments": {"title": "Budget sync", "date": "2026-03-16", "start_time": "15:00"}}
    task = {"id": "t", "kind": tasks.CHOOSE, "reference": ref}
    # the right call
    assert G.reward(task, _call("create_calendar_event", **ref["arguments"]),
                    G.ENDED_TURN, G.PARTIAL) == 1.0
    # another function with the same keys earns nothing (name-gated)
    assert G.reward(task, _call("update_calendar_event", **ref["arguments"]), G.ENDED_TURN,
                    G.PARTIAL) == 0.0
    # right keys, one value of three wrong: 1/2 x 1 + 1/2 x 2/3
    args = dict(ref["arguments"], start_time="16:00")
    assert G.reward(task, _call("create_calendar_event", **args), G.ENDED_TURN,
                    G.PARTIAL) == pytest.approx(0.5 + 0.5 * 2 / 3)
    # a key missing and an extra one: Jaccard 2/4, values 2/3
    args = {"title": "Budget sync", "date": "2026-03-16", "where": "Room 4"}
    assert G.reward(task, _call("create_calendar_event", **args), G.ENDED_TURN,
                    G.PARTIAL) == pytest.approx(0.5 * 2 / 4 + 0.5 * 2 / 3)
    # strict gives 0 to both
    assert G.reward(task, _call("create_calendar_event", **args), G.ENDED_TURN) == 0.0
    # whitespace is normalised as exact match normalises it
    args = dict(ref["arguments"], title="Budget  sync ", start_time="16:00")
    assert G.reward(task, _call("create_calendar_event", **args), G.ENDED_TURN,
                    G.PARTIAL) == pytest.approx(0.5 + 0.5 * 2 / 3)
    # every value wrong, keys right: the key half is withheld (2026-11-24)
    args = {"title": "Budget", "date": "2026-03-17", "start_time": "16:00"}
    assert G.reward(task, _call("create_calendar_event", **args), G.ENDED_TURN,
                    G.PARTIAL) == 0.0
    # one value right of three, an extra key: the key half comes back with it
    args = {"title": "Budget sync", "date": "2026-03-17", "where": "Room 4"}
    assert G.reward(task, _call("create_calendar_event", **args), G.ENDED_TURN,
                    G.PARTIAL) == pytest.approx(0.5 * 2 / 4 + 0.5 * 1 / 3)
    # declining is unchanged by the partial rule
    nofit = {"id": "n", "kind": ot.NOT_FIT, "reference": None}
    assert G.reward(nofit, "I can't do that.", G.ENDED_TURN, G.PARTIAL) == 1.0
    with pytest.raises(ValueError):
        G.reward(task, "x", G.ENDED_TURN, "lenient")


def test_stage_2_designs_are_one_switch_each():
    assert G.ablation_name(G.MAIN) == ""
    for name, change in G.STAGE2.items():
        from dataclasses import replace

        s = replace(G.MAIN, **change)
        assert G.ablation_name(s) == name
        assert s.rollouts == G.MAIN.rollouts  # equal generation cost (g16: 16 x 8)
    from dataclasses import replace

    with pytest.raises(ValueError):
        G.ablation_name(replace(G.MAIN, beta=0.0, reward=G.PARTIAL))
    assert G.ablation_name(G.QUICK, G.QUICK) == ""


def test_the_k3_follow_up_is_one_switch_and_not_a_stage_2_design():
    from dataclasses import replace

    assert G.FOLLOWUPS == {"k3": {"inner_steps": 3}}
    assert G.DESIGNS == {**G.STAGE2, **G.FOLLOWUPS} and "k3" not in G.STAGE2
    assert set(G.STAGE2) == {"partial", "g16", "beta0"}  # stage 2 unchanged
    assert G.ablation_name(replace(G.MAIN, inner_steps=3)) == "k3"
    assert G.ablation_name(replace(G.QUICK, inner_steps=3), G.QUICK) == "k3"
    with pytest.raises(ValueError):
        G.ablation_name(replace(G.MAIN, inner_steps=2))
    with pytest.raises(ValueError):
        G.ablation_name(replace(G.MAIN, inner_steps=3, beta=0.0))
    k3 = replace(G.MAIN, **G.FOLLOWUPS["k3"])
    assert (k3.lr, k3.steps, k3.prompts, k3.group, k3.clip, k3.beta, k3.reward) == (
        3e-5, 170, 16, 8, 0.2, 0.04, G.STRICT)


def test_main_settings_are_plan_3cs():
    s = G.MAIN
    assert (s.group, s.prompts, s.clip, s.beta, s.inner_steps) == (8, 16, 0.2, 0.04, 1)
    assert (s.temperature, s.max_new_tokens, s.rank, s.alpha) == (1.0, 512, 16, 32.0)
    assert s.reward == G.STRICT and s.mix() == ot.STEP_MIX
    assert G.DECLINE_SENTENCE == "None of the tools I have can do that."


# -- the shuffle ----------------------------------------------------------------------------


def test_the_shuffle_keeps_each_groups_rewards_and_is_seeded():
    rng = random.Random(0)
    before = [[float(rng.random() < 0.5) for _ in range(8)] for _ in range(16)]
    after = G.shuffle_within_groups(before, seed=1, step=3)
    same, moved, n = G.shuffle_check(before, after)
    assert same and n == 128 and moved > 0
    assert G.mixed(after) == G.mixed(before)
    assert after == G.shuffle_within_groups(before, seed=1, step=3)
    assert after != G.shuffle_within_groups(before, seed=1, step=4)
    assert before[0] is not after[0]  # a new list; the real rewards are kept
    bad = [g[:] for g in after]
    bad[0][0] = 1 - bad[0][0]
    assert G.shuffle_check(before, bad)[0] is False


def test_mixed_groups():
    assert G.mixed([[0, 0], [1, 1], [0, 1], [0.5, 0.5], [0.5, 1.0]]) == 2


# -- the prompt plan ------------------------------------------------------------------------

SIZES = {tasks.CHOOSE: 30, tasks.TRICKY: 10, tasks.NO_FIT: 10, ot.FITS: 10, ot.NOT_FIT: 10}


def test_the_plan_is_a_function_of_the_seed():
    a = G.plan_prompts(1, 20, 16, ot.STEP_MIX, SIZES)
    assert a == G.plan_prompts(1, 20, 16, ot.STEP_MIX, SIZES)
    assert a != G.plan_prompts(2, 20, 16, ot.STEP_MIX, SIZES)
    assert all(len(step) == 16 for step in a) and len(a) == 20
    # a longer run starts with the shorter run's steps (the plan doesn't depend on steps)
    assert G.plan_prompts(1, 25, 16, ot.STEP_MIX, SIZES)[:20] == a


def test_the_plan_follows_the_mix_and_uses_each_task_once_per_epoch():
    big = {k: 10_000 for k in SIZES}
    plan = G.plan_prompts(7, 400, 16, ot.STEP_MIX, big)
    c = Counter(k for st in plan for k, _ in st)
    for k, w in ot.STEP_MIX.items():
        assert abs(c[k] / 6400 - w / 100) < 0.02, k
    seen = Counter((k, i) for st in plan for k, i in st)
    assert max(seen.values()) == 1  # under one epoch: no task twice
    small = G.plan_prompts(7, 50, 16, ot.STEP_MIX, SIZES)
    per_kind: dict = {}
    for st in small:
        for k, i in st:
            per_kind.setdefault(k, []).append(i)
    for k, idx in per_kind.items():  # each epoch is a permutation of the kind's tasks
        n = SIZES[k]
        for e in range(len(idx) // n):
            assert sorted(idx[e * n:(e + 1) * n]) == list(range(n))


def test_the_plan_refuses_an_empty_kind():
    with pytest.raises(ValueError):
        G.plan_prompts(1, 2, 4, ot.STEP_MIX, {**SIZES, ot.FITS: 0})
    assert G.plan_prompts(1, 2, 4, {**ot.STEP_MIX, ot.FITS: 0}, {**SIZES, ot.FITS: 0})


# -- what a step logs -----------------------------------------------------------------------


def test_call_rates_and_short_declines():
    kinds = [ot.FITS, ot.FITS, ot.NOT_FIT, ot.NOT_FIT, ot.NOT_FIT, tasks.CHOOSE]
    texts = ["<tool_call>x", "no", "<tool_call>y", "no", "nope", "<tool_call>z"]
    assert G.call_rates(kinds, texts) == ((1, 2), (1, 3))
    rewards = [1, 0, 0, 1, 1, 1]
    tokens = [10, 3, 20, 3, 12, 2]
    assert G.short_declines(kinds, rewards, tokens) == (1, 2)


def test_slope_and_sampler_gap():
    assert G.slope([1.0]) == 0.0
    assert G.slope([1, 3, 5, 7]) == pytest.approx(2.0)
    assert G.slope([0.5] * 10) == 0.0
    assert G.sampler_gap([[0.0, -1.0]], [[0.0, -1.5]]) == (0.5, 0.25)
    assert G.sampler_gap([], []) == (0.0, 0.0)


def test_gated_credit_withholds_the_key_half_until_a_value_is_right():
    assert G.gated_credit(1.0, 0.0, 0) == 0.0
    assert G.gated_credit(1.0, 0.5, 1) == 0.75
    assert G.gated_credit(0.5, 1 / 3, 1) == pytest.approx(0.25 + 1 / 6)


def test_a_reference_with_no_arguments_is_refused():
    """None exists; partial credit refuses rather than pay the key half."""
    ref = {"name": "calculator", "arguments": {}}
    with pytest.raises(ValueError):
        G.partial_credit(_call("calculator", expression="1 + 1"), ref)
    with pytest.raises(ValueError):
        G.args_right("calculator", {}, ref)


def test_no_train_reference_has_zero_arguments():
    pools = _train_refs()
    assert pools and all(r["arguments"] for r in pools)


def test_the_reviewers_update_contact_example():
    """The phone the tool accepts is right; the misspelt name is not."""
    ref = {"name": "update_contact", "arguments": {"name": "David Chen",
                                                   "phone": "+1-555-820-1742"}}
    task = {"id": "t", "kind": tasks.CHOOSE, "reference": ref}
    reply = _call("update_contact", name="Dave Chen", phone="+1 555 820 1742")
    assert G.args_right("update_contact", {"name": "Dave Chen", "phone": "+1 555 820 1742"},
                        ref) == {"name": False, "phone": True}
    assert G.reward(task, reply, G.ENDED_TURN, G.PARTIAL) == pytest.approx(0.75)
    # a phone that is another number is wrong, and with nothing right the gate stays shut
    reply = _call("update_contact", name="Dave Chen", phone="+1 555 820 1743")
    assert G.reward(task, reply, G.ENDED_TURN, G.PARTIAL) == 0.0


def test_wrong_values_differ_after_normalization():
    from tinytools.checkers import normalize_arguments

    ref = {"expression": "27 * 348", "n": 3, "x": 2.5, "flag": True, "who": ["Ann"],
           "phone": "+1-555-820-1742", "obj": {"a": 1}, "none": None}
    wrong = {k: G.wrong_value(v) for k, v in ref.items()}
    got = dict(normalize_arguments("calculator", wrong))
    want = dict(normalize_arguments("calculator", ref))
    assert all(got[k] != want[k] for k in want)
    assert wrong["phone"] == "9+1-555-820-1742"  # its digits change too


def test_every_reference_shapes_floor_is_zero_and_one_right_value_pays():
    refs = [{"name": "calculator", "arguments": {"expression": "27 * 348"}},
            {"name": "rename_document", "arguments": {"title": "Q1 sales report",
                                                      "new_title": "Q4 plan"}},
            {"name": "update_contact", "arguments": {"name": "David Chen",
                                                     "phone": "+1-555-820-1742"}}]
    floors = {f.tool: f for f in G.tool_floors(refs)}
    assert all(f.floor == (0.0, 0.0) and f.ungated == (0.5, 0.5) for f in floors.values())
    assert floors["calculator"].one_right is None
    assert floors["rename_document"].one_right == (0.75, 0.75)  # keys 1, values 1/2
    assert floors["update_contact"].one_right == (0.75, 0.75)  # not an execution match


def test_floors_are_per_reference_shape():
    """Cancel has 1- and 2-argument references; each shape is its own row."""
    refs = [r for r in _train_refs() if r["name"] in ("cancel_calendar_event",
                                                       "create_calendar_event")]
    floors = G.tool_floors(refs)
    shapes = {(f.tool, f.args) for f in floors}
    assert {("cancel_calendar_event", 1), ("cancel_calendar_event", 2),
            ("create_calendar_event", 4), ("create_calendar_event", 5)} <= shapes
    assert sum(f.refs for f in floors) == len(refs)


# -- the guard: "right" is the tool's rule, per argument (a review's fix) -----------------


def _train_refs() -> list[dict]:
    from pathlib import Path

    d = Path(__file__).resolve().parents[1] / "data" / "tasks"
    if not (d / "onetool-train.jsonl").exists():
        pytest.skip("data/tasks not generated")
    out = []
    for f in ("train.jsonl", "onetool-train.jsonl"):
        for line in (d / f).read_text(encoding="utf-8").split("\n"):
            if line:
                t = json.loads(line)
                if t.get("reference"):
                    out.append(t["reference"])
    return out


TITLE_BY_WORDS = {"cancel_calendar_event", "update_calendar_event", "create_document",
                  "delete_document", "rename_document", "share_document"}


def accepted_variant(tool: str, key: str, value):
    """(category, a value the tool treats as ``value``) or None: what a model might write
    instead. Each is checked below to be an execution match on its own."""
    if key == "phone":
        return "phone format", value.replace("-", " ")
    if key in ("title", "new_title") and tool in TITLE_BY_WORDS:
        return "title case and punctuation", f'"The {value.upper()}."'
    if key == "title":  # create/get calendar event: case and spacing only
        return "title case", "  " + value.swapcase()
    if key == "start_time":
        return "time with seconds", value + ":00"
    if key == "attendees" and value:
        return "attendee order and case", [a.upper() for a in reversed(value)]
    if key in ("name", "contact", "email", "team"):
        return f"{key} case", value.upper()
    if key == "query":
        return "query case", value.upper()
    if key == "expression":
        return "expression spacing", " " + value.replace(" ", "") + " "
    if key == "duration_minutes":
        return "duration as a float", float(value)
    return None


def test_tool_accepted_variants_count_right_and_changed_values_wrong():
    from collections import Counter

    from tinytools.checkers import call_text, execution_match, decode

    seen = Counter()
    for ref in _train_refs():
        for key, value in ref["arguments"].items():
            wrong = dict(ref["arguments"], **{key: G.wrong_value(value)})
            assert G.args_right(ref["name"], wrong, ref)[key] is False, (ref, key)
            v = accepted_variant(ref["name"], key, value)
            if v is None:
                continue
            what, alt = v
            args = dict(ref["arguments"], **{key: alt})
            raw = f"<tool_call>\n{call_text(ref['name'], args)}\n</tool_call>"
            assert execution_match(raw, decode(raw), ref), (what, ref, alt)
            assert G.args_right(ref["name"], args, ref)[key] is True, (what, ref, alt)
            seen[what] += 1
    for what in ("phone format", "title case and punctuation", "title case",
                 "time with seconds", "attendee order and case", "name case"):
        assert seen[what] > 0, what


def test_a_missing_argument_is_wrong_and_extra_keys_only_cost_the_key_half():
    ref = {"name": "update_contact", "arguments": {"name": "David Chen",
                                                   "phone": "+1-555-820-1742"}}
    task = {"id": "t", "kind": tasks.CHOOSE, "reference": ref}
    assert G.args_right("update_contact", {"name": "david chen"}, ref) == {
        "name": True, "phone": False}
    # name right, phone missing, team extra: Jaccard 1/3, values 1/2
    got = G.reward(task, _call("update_contact", name="david chen", team="Sales"),
                   G.ENDED_TURN, G.PARTIAL)
    assert got == pytest.approx(0.5 / 3 + 0.25)
    # a blank optional value is missing
    assert G.args_right("update_contact", {"name": "David Chen", "phone": " "}, ref)[
        "phone"] is False
    # another function: nothing right
    assert G.args_right("delete_contact", {"name": "David Chen"}, ref) == {
        "name": False, "phone": False}


def test_json_costumes_and_capped_calls():
    kinds = [ot.NOT_FIT, ot.NOT_FIT, tasks.NO_FIT, ot.NOT_FIT, ot.FITS, ot.FITS, tasks.CHOOSE]
    rewards = [1, 1, 1, 0, 1, 1, 0]
    texts = ['{"name": "calculator", "arguments": {"expression": "1 + 1"}} and more',
             "I can't do that.", '  {"name": "x", "arguments": {}}',
             '{"name": "calculator", "arguments": {}}', "a", "b", "c"]
    capped = [False, False, False, False, True, False, True]
    assert G.json_costumes(kinds, rewards, texts) == (2, 3)
    assert G.capped_calls(kinds, rewards, capped) == (1, 2)
    assert G.json_costumes([], [], []) == (0, 0)
