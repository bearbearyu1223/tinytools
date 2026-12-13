"""Post 10's run-flow, model-free parts: checkpoints and the deadline (rlrun), scoring helpers (rlscore),
the report's quantities (rlreport), Milestone 1's helpers, and the experiment files."""

import json
import time
import tomllib
from pathlib import Path

import pytest
import torch

from tinytools import grpo as G
from tinytools import milestone1 as M
from tinytools import onetool_tasks as ot
from tinytools import rlreport as R
from tinytools import rlrun
from tinytools import rlscore
from tinytools import rlstats as S
from tinytools import shortcuts as SC

ROOT = Path(__file__).resolve().parents[1]


# -- checkpoints -------------------------------------------------------------------------------


def _expect():
    return {"label": "A-rl-seed1", "plan_sha256": "p", "seed": 1}


def test_checkpoint_problems_catch_another_run_and_a_torn_copy():
    st = dict(_expect(), step=20, inner_steps=1, adapter_digest="d")
    assert rlrun.checkpoint_problems(st, _expect(), "d", {20}) == []
    assert rlrun.checkpoint_problems(st, dict(_expect(), seed=2), "d", {20})
    assert rlrun.checkpoint_problems(st, _expect(), "other", {20})  # adapter from another save
    assert rlrun.checkpoint_problems(st, _expect(), "d", {10})  # optimizer from another save
    assert rlrun.checkpoint_problems(st, _expect(), "d", set()) == []  # no Adam step yet


def test_checkpoint_problems_count_inner_steps_at_k3():
    st = dict(_expect(), step=20, inner_steps=3, adapter_digest="d")
    assert rlrun.checkpoint_problems(st, _expect(), "d", {60}) == []
    assert rlrun.checkpoint_problems(st, _expect(), "d", {20})  # K = 1's count is wrong here


def test_a_checkpoint_replaces_the_last_atomically(tmp_path):
    state = {"m.A": torch.ones(2, 2), "m.B": torch.zeros(2, 2)}
    for step in (1, 2):
        rlrun.write_checkpoint(tmp_path, {"step": step}, state, {"k": "v"},
                               {"state": {}, "param_groups": []}, {"python": None})
    ck = rlrun.checkpoint_dir(tmp_path)
    assert ck == tmp_path / "checkpoint"
    assert json.loads((ck / "state.json").read_text())["step"] == 2
    assert not (tmp_path / ".checkpoint.tmp").exists()
    assert not (tmp_path / ".checkpoint.old").exists()
    # a crash between the two renames leaves only .checkpoint.old: it is used
    (tmp_path / "checkpoint").replace(tmp_path / ".checkpoint.old")
    assert rlrun.checkpoint_dir(tmp_path) == tmp_path / ".checkpoint.old"


def test_truncate_cuts_a_trace_back(tmp_path):
    f = tmp_path / "steps.jsonl"
    f.write_text('{"step": 1}\n{"step": 2}\n{"step": 3, "half')
    rlrun.truncate(f, len('{"step": 1}\n{"step": 2}\n'))
    assert f.read_text().count("\n") == 2


def test_the_deadline_check():
    assert rlrun.deadline_left(None, [100.0])
    assert rlrun.deadline_left(time.time() + 1, [])  # nothing measured yet
    now = time.time()
    assert rlrun.deadline_left(now + 1.5 * 60 + rlrun.SAVE_S + 30, [40.0, 60.0])
    assert not rlrun.deadline_left(now + 1.5 * 60 + rlrun.SAVE_S - 30, [40.0, 60.0])


def test_a_resumable_run_is_not_refused_as_dead(tmp_path):
    (tmp_path / "steps.jsonl").write_text("x\n")
    assert rlrun.refuse_rerun(tmp_path, "run.json", rlrun.GRPO_TRACES)  # dead, no checkpoint
    rlrun.write_checkpoint(tmp_path, {"step": 1}, {"m.A": torch.ones(1)}, {},
                           {"state": {}, "param_groups": []}, {})
    assert rlrun.checkpoint_dir(tmp_path) is not None  # run_grpo resumes instead


def test_fetch_now_is_one_whole_line_on_stderr(capsys):
    from tinytools.lambda_run import CHECKPOINT_MARK, mark_lines

    rlrun.fetch_now()
    err = capsys.readouterr().err
    assert mark_lines("partial line", err)[0] == 1 and CHECKPOINT_MARK in err


def test_update_or_relax_redoes_the_update_warn_only(monkeypatch):
    calls = []

    def fake(*a, **k):
        calls.append(torch.is_deterministic_algorithms_warn_only_enabled())
        if len(calls) == 1:
            raise RuntimeError("index_put_ does not have a deterministic implementation")
        return ["h"], ["u"]
    monkeypatch.setattr(rlrun, "grpo_update", fake)
    before = (torch.are_deterministic_algorithms_enabled(),
              torch.is_deterministic_algorithms_warn_only_enabled())
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    try:
        h, u, note = rlrun.update_or_relax(None, None, opt, [], [], [], G.MAIN, 0, "cpu",
                                           "step 3")
    finally:
        torch.use_deterministic_algorithms(*before[:1], warn_only=before[1])
    assert (h, u) == (["h"], ["u"]) and calls == [False, True] and "step 3" in note
    monkeypatch.setattr(rlrun, "grpo_update", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("out of memory")))
    with pytest.raises(RuntimeError, match="memory"):
        rlrun.update_or_relax(None, None, opt, [], [], [], G.MAIN, 0, "cpu", "x")


# -- scoring ------------------------------------------------------------------------------------


def test_limit_by_and_group_summary():
    items = [{"k": "a"}, {"k": "a"}, {"k": "b"}, {"k": "a"}]
    assert rlscore.limit_by(items, lambda t: t["k"], 2) == items[:3]
    assert rlscore.limit_by(items, lambda t: t["k"], None) == items
    groups = [{"kind": ot.FITS, "rewards": [0, 1]}, {"kind": ot.FITS, "rewards": [1, 1]},
              {"kind": ot.NOT_FIT, "rewards": [0, 0]}]
    s = rlscore.group_summary(groups)
    assert s[ot.FITS] == (1, 2) and s[ot.NOT_FIT] == (0, 1) and set(s) == set(G.ALL_KINDS)


def test_an_arm_adapter_is_checked_by_tensor_digest_never_file_sha():
    rec = {"adapter_sha256": "t" * 64, "start_tensor_digest": "s" * 64}
    meta = {"start_tensor_digest": "s" * 64}
    assert rlscore.adapter_problems(rec, "t" * 64, "s" * 64, meta) == []
    assert rlscore.adapter_problems(rec, "u" * 64, "s" * 64, meta)
    assert rlscore.adapter_problems(rec, "t" * 64, "x" * 64, meta)
    assert rlscore.adapter_problems(rec, "t" * 64, "s" * 64, {"start_tensor_digest": "y"})


def test_no_rl_code_pins_an_adapter_files_sha256():
    """RL adapters are compared by their tensors only."""
    for name in ("rlrun.py", "rlscore.py", "rlreport.py", "milestone1.py"):
        text = (ROOT / "src" / "tinytools" / name).read_text()
        assert "file_sha256(" not in text, name


# -- the report's quantities ----------------------------------------------------------------


def _one_tool_tasks():
    f = ROOT / "data" / "tasks" / "onetool-test.jsonl"
    if not f.exists():
        pytest.skip("data/tasks not generated")
    return [json.loads(x) for x in f.read_text().split("\n") if x]


def test_report_quantities_agree_with_the_shortcut_module():
    one = _one_tool_tasks()
    rule = SC.ALL_RULES["domain identity"]
    rows = [{"id": t["id"], "reply": "<tool_call>x" if rule(t) else "no"} for t in one]
    qs = R.quantities([], one, [])
    sc = SC.rule_scores(one, rule)
    for key, want in (("D_R", sc.reading.d), ("c+ on R", sc.reading.c_plus),
                      ("c- on R", sc.reading.c_minus), ("D_near", sc.near.d),
                      ("1t D", sc.whole.d)):
        q = qs[key]
        got = q.q.value([R.called(rows[i]) for i in q.idx])
        assert got == pytest.approx(want), key


def test_the_repeats_are_73():
    one = _one_tool_tasks()
    f = ROOT / "data" / "tasks" / "onetool-train.jsonl"
    train = [json.loads(x) for x in f.read_text().split("\n") if x]
    drop = R.repeat_ids(one, train)
    assert len(drop) == 73
    qs = R.quantities([], one, [], drop)
    assert all(one[i]["id"] not in drop for i in qs["D_R"].idx)


def test_same_items_refuses_a_misaligned_scoring():
    a = R.Scored("a", [{"id": "1"}], [{"id": "x"}], [{"id": "b1"}], None)
    b = R.Scored("b", [{"id": "1"}], [{"id": "y"}], [{"id": "b1"}], None)
    assert R.same_items({"start": [a], "rl": [a]}) == []
    assert R.same_items({"start": [a], "rl": [b]})


# -- Milestone 1 -------------------------------------------------------------------------------


def test_gate_figure_uses_the_mix_and_steps():
    shares = {k: (0, 1) for k in G.ALL_KINDS}
    shares[ot.FITS] = (40, 100)
    assert M.gate_figure(shares, 15, 15, 16, 200) == pytest.approx(0.4 * 15 / 100 * 3200)
    assert M.gate_figure(shares, 25, 15, 16, 200) == pytest.approx(0.4 * 25 / 110 * 3200)


def test_reply_lengths_and_the_256_rule():
    groups = [{"tokens": [10, 250, 512], "capped": [False, False, True],
               "rewards": [1, 0, 0]}, {"tokens": [30, 210], "capped": [False, False],
                                       "rewards": [0, 1]}]
    got = M.reply_lengths(groups)
    assert got["replies"] == 5 and got["capped"] == 1 and got["max"] == 512
    assert got["right_over_200"] == 1


def test_step_differences_ignore_timings():
    a = [{"step": 1, "kl": 0.1, "gen_seconds": 3}, {"step": 2, "kl": 0.2}]
    b = [{"step": 1, "kl": 0.1, "gen_seconds": 4}, {"step": 2, "kl": 0.3}]
    assert M.step_differences(a, b) == ["step 2: kl"]
    assert M.lr_tag(1e-5) == "lr1e-5" and M.lr_tag(3e-5) == "lr3e-5"


# -- the experiment files --------------------------------------------------------------------


POST10 = ("milestone1", "post10-seed1", "post10-seed2", "post10-seed3",
          "post10-stage2-seed1", "post10-stage2-seed2", "post10-stage2-seed3",
          "post10-killtest", "post10-k3-seed1")


@pytest.mark.parametrize("name", POST10)
def test_post10_experiments_parse_and_fit_their_caps(name):
    from tinytools import lambda_run as L

    path = ROOT / "experiments" / f"{name}.toml"
    exp = L.parse_experiment(path.read_text(), name)
    raw = tomllib.loads(path.read_text())
    assert raw["post"] == 10
    assert exp.max_hours * S.PRICE <= raw["cap_usd"] + 1e-9
    assert exp.max_hours <= S.MAX_HOURS


def test_seed_experiments_fit_max_hours_at_the_slow_end():
    """No run is cut by max_hours: each seed experiment at the steps the caps allow."""
    for sps in (35.0, 58.0):
        b = S.plan_budget(sps)
        for e in S.main_experiments():
            assert S.run_hours(e, b.steps, sps) + S.RESERVE_H <= S.MAX_HOURS


# -- the review's run-flow fixes -------------------------------------------------------------


def test_clock_starts_a_part_that_fits_twice_over():
    """With the review's numbers: 4,756 s left, ~2,378 s needed -> it starts."""
    c = M.Clock(time.time() + 4756)
    c.step_s = [50.0] * 40 + [62.5]
    assert c.s_per_step() == pytest.approx(50.0)  # the p95, not the slowest
    assert c.need(40, 900) == pytest.approx(40 * 50 * 1.2 + 900)
    assert c.fits(40, 900)


def test_clock_refuses_a_part_that_does_not_fit():
    c = M.Clock(time.time() + 3000)
    c.step_s = [50.0] * 41
    assert not c.fits(40, 900)  # 3,300 s allowed, 3,000 left
    assert M.Clock(None).fits(10_000)
    assert M.Clock(time.time() + 1).s_per_step() == M.PRIOR_S_PER_STEP


def test_branch_on_a_reads_already_calls_first():
    w = G.MAIN.fits_weight
    assert M.branch_on_a(250, 300, 0.2, w).row == "A passes"
    b = M.branch_on_a(150, 220, 0.2, w)
    assert (b.row, b.start, b.fits_weight) == ("A with 25 + 15", "A", 25)
    assert M.branch_on_a(150, 180, 0.2, w) is None  # measure B
    # A already calls: run A anyway, B never looked at, even when short of the gate
    b = M.branch_on_a(10, 20, 0.85, w)
    assert (b.row, b.start, b.fits_weight) == ("A already calls", "A", 25)
    assert "BFCL transfer only" in b.text and "short of the gate even so" in b.text
    b = M.branch_on_a(250, 300, 0.80, w)
    assert (b.row, b.fits_weight) == ("A already calls", w)


def test_branch_on_b_and_c_carries_on_on_a():
    w = G.MAIN.fits_weight
    assert M.branch_on_b(200, 210, w).start == "B"
    b = M.branch_on_b(100, 200, w)
    assert (b.start, b.fits_weight) == ("B", 25)
    c = M.branch_on_b(60, 91, w)
    assert (c.row, c.start, c.fits_weight) == ("C", "A", w)
    assert M.C_LABEL == "gate: C — rehearsal on A, not a pass"


def test_truncate_refuses_a_short_trace(tmp_path):
    f = tmp_path / "steps.jsonl"
    f.write_text('{"step": 1}\n')
    with pytest.raises(SystemExit, match="shorter"):
        rlrun.truncate(f, 40)
    assert f.read_bytes() == b'{"step": 1}\n'  # untouched, no NUL padding


def test_is_oom():
    assert rlrun.is_oom(torch.OutOfMemoryError("CUDA out of memory. Tried to allocate"))
    assert rlrun.is_oom(RuntimeError("MPS backend out of memory (MPS allocated: 17 GB)"))
    assert not rlrun.is_oom(RuntimeError("index_put_ does not have a deterministic impl"))
    assert not rlrun.is_oom(ValueError("out of memory"))


def test_the_probe_prompt_is_the_longest_real_one():
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text.split())))}
    tasks = [{"q": "a b"}, {"q": "a b c d e"}, {"q": "x y z w v"}, {"q": "c"}]
    got = rlrun.longest_prompt(Tok(), tasks, lambda tok, t: t["q"])
    assert got == [0, 1, 2, 3, 4]


# -- Milestone 1's flow on fakes (no model) ----------------------------------------------------


def _fake_milestone1(monkeypatch, tmp_path, *, a_mixed: bool, a_calls: bool,
                     kl_seconds: float = 40.0):
    """Fakes for scoring and training: start scorings write groups and one-tool replies,
    the KL steps write timed steps, and the next training run sends SIGTERM to this
    process (so the rehearsal stops after part 2 and its record can be read)."""
    import os
    import signal

    calls = []
    base = tmp_path / "outputs" / "milestone1-quick"

    def fake_score(root, quick, cand, seed, arm, sets, groups, batch, **k):
        calls.append(("score", cand, arm))
        d = base / rlscore.arm_label(f"quick-{cand}", arm, seed) / "score-dev"
        d.mkdir(parents=True, exist_ok=True)
        mixed = a_mixed if cand == "A" else False
        g = [{"kind": kind, "rewards": [0, 1] if mixed else [0, 0], "tokens": [5, 6],
              "capped": [False, False]} for kind in G.ALL_KINDS for _ in range(4)]
        one = [{"kind": kind, "reply": "<tool_call>{}" if a_calls and cand == "A" else "no"}
               for kind in (ot.FITS, ot.NOT_FIT) for _ in range(5)]
        rlscore.write_jsonl(d / "groups.jsonl", g)
        rlscore.write_jsonl(d / "onetool.jsonl", one)
        (d / "score.json").write_text("{}")

    def fake_grpo(root, quick, start, seed, arm, overrides, batch, *, tag="", **k):
        calls.append(("grpo", start, arm, tag))
        if tag != "klfloor":
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)
            raise AssertionError("SIGTERM did not stop the rehearsal")
        d = base / rlscore.arm_label(f"quick-{start}", arm, seed, "", tag)
        d.mkdir(parents=True, exist_ok=True)
        rlscore.write_jsonl(d / "steps.jsonl", [
            {"step": i + 1, "kl": 1e-9, "ratio_min": 1.0, "ratio_max": 1.0,
             "gen_seconds": kl_seconds - 5, "update_seconds": 5.0} for i in range(3)])
        return 0

    monkeypatch.setattr(rlscore, "run_score", fake_score)
    monkeypatch.setattr(rlrun, "run_grpo", fake_grpo)
    code = M.run(tmp_path, True, None, None)
    rec = json.loads((tmp_path / "outputs" / "milestone1-quick.json").read_text())
    text = (tmp_path / "outputs" / "milestone1-quick.txt").read_text()
    return code, rec, text, calls


def test_milestone1_c_carries_on_on_a_labelled(monkeypatch, tmp_path):
    code, rec, text, calls = _fake_milestone1(monkeypatch, tmp_path, a_mixed=False,
                                              a_calls=False)
    assert ("score", "B", "start") in calls  # A short: B measured
    assert rec["gate"]["branch"] == "C" and rec["gate"]["start"] == "A"
    assert rec["gate"]["label"] == M.C_LABEL and M.C_LABEL in text
    # it went on to the lr pick on A (where the fake's SIGTERM stopped it), not return 1
    assert ("grpo", "A", "rl", "lr1e-5") in calls
    assert rec["parts"]["1. the gate"] == "done" and rec["parts"]["2. the KL at lr 1e-9"] == "done"
    assert code == 143 and rec["stopped"] == "SIGTERM during 3. the lr pick"
    assert "Stopped by SIGTERM" in text
    assert "not a rounding floor (update below a" in text  # interim, beside the number
    assert rec["kl_floor"]["note"].startswith("not a rounding floor")
    assert rec["kl_floor"]["floor"] == pytest.approx(1e-9)  # rlreport's r7a reads this key


def test_milestone1_provisional_steps_come_from_the_kl_steps(monkeypatch, tmp_path):
    _, rec, text, _ = _fake_milestone1(monkeypatch, tmp_path, a_mixed=True, a_calls=False,
                                       kl_seconds=58.0)
    want = S.plan_budget(58.0).steps
    assert want != M.WORKING_STEPS
    assert rec["gate"]["provisional_steps"] == want
    assert rec["gate"]["provisional_s_per_step"] == pytest.approx(58.0)
    assert f"branch (provisional, {want} steps)" in text


def test_milestone1_a_already_calls_never_measures_b(monkeypatch, tmp_path):
    _, rec, text, calls = _fake_milestone1(monkeypatch, tmp_path, a_mixed=False,
                                           a_calls=True)
    assert ("score", "B", "start") not in calls
    assert rec["gate"]["branch"] == "A already calls" and rec["gate"]["start"] == "A"
    assert "BFCL transfer only" in text


def test_the_k3_experiment_runs_rl_seed_1_with_k3_and_fits_post_10s_cap():
    """post10-k3-seed1: train then score A-rl-k3-seed1; its fetch globs name that run only;
    its worst case fits what the ledger leaves of post 10's cap (unchanged)."""
    from tinytools import lambda_run as L

    path = ROOT / "experiments" / "post10-k3-seed1.toml"
    exp = L.parse_experiment(path.read_text(), "post10-k3-seed1")
    raw = tomllib.loads(path.read_text())
    assert (exp.max_hours, exp.expected_hours, raw["cap_usd"]) == (3.0, 1.9, 7)  # $7 after run #1 failed in setup (Han)
    train = [c for c in exp.commands if "grpo-train" in c]
    score = [c for c in exp.commands if "grpo-score" in c]
    assert len(train) == len(score) == 1
    for c in train + score:
        assert "--start A --seed 1 --arm rl --ablation k3" in c and "--skip-done" in c
    assert "--deadline-epoch" in train[0]
    assert exp.commands.index(train[0]) < exp.commands.index("echo TINYTOOLS_FETCH_NOW") \
        < exp.commands.index(score[0])
    assert all("A-rl-k3-seed1" in p for p in exp.fetch)
    from dataclasses import replace

    assert rlrun.run_label("A", "rl", 1, G.ablation_name(
        replace(G.MAIN, **G.FOLLOWUPS["k3"]))) == "A-rl-k3-seed1"
    assert L.POST_CAP_USD == 50.0
    # the ledger as committed before the K = 3 launch (a fixed copy: the live one gains the
    # run itself, and any later or failed run, which this check must not depend on)
    ledger = ROOT / "tests" / "fixtures" / "post10" / "ledger-before-k3.csv"
    types = {exp.instance_type: {"instance_type": {"price_cents_per_hour": 199},
                                 "regions_with_capacity_available": [{"name": "us-x"}]}}
    est = L.make_estimate(exp, types, L.read_ledger(ledger))
    assert est.worst == 5.97 and est.within_cap and est.refusal() is None


def test_the_k3_experiments_commands_parse_and_set_inner_steps_only(monkeypatch):
    """Each command of post10-k3-seed1 parses; grpo-train --ablation k3 passes
    inner_steps 3 and nothing else; grpo-score and grpo-kl32 name A-rl-k3-seed1."""
    import shlex

    from tinytools import cli, kl32
    from tinytools import lambda_run as L

    exp = L.parse_experiment((ROOT / "experiments" / "post10-k3-seed1.toml").read_text(),
                             "post10-k3-seed1")
    parser = cli.build_parser()
    seen = {}
    monkeypatch.setattr(rlrun, "run_grpo", lambda root, quick, start, seed, arm, overrides,
                        batch, **kw: seen.setdefault("train", (start, seed, arm, overrides,
                                                               batch, kw["skip_done"])) and 0)
    monkeypatch.setattr(rlscore, "run_score", lambda root, quick, start, seed, arm, *a, **kw:
                        seen.setdefault("score", (start, seed, arm, kw["ablation"])) and 0)
    monkeypatch.setattr(kl32, "run_kl32", lambda root, quick, start, seed, arm, **kw:
                        seen.setdefault("kl32", kw["ablation"]) and 0)
    for c in exp.commands:
        if c.startswith(("echo", "export")):
            continue
        words = shlex.split(c.replace('"$TINYTOOLS_DEADLINE_EPOCH"', "1700000000"))
        args = parser.parse_args(words[3:])
        if words[3] in ("grpo-train", "grpo-score"):
            with pytest.raises(SystemExit):
                args.fn(args)
    assert seen["train"] == ("A", 1, "rl", {"inner_steps": 3}, 64, True)
    assert seen["score"] == ("A", 1, "rl", "k3")
    args = parser.parse_args(["grpo-kl32", "--start", "A", "--seed", "1", "--ablation", "k3"])
    with pytest.raises(SystemExit):
        args.fn(args)
    assert seen["kl32"] == "k3"
    for abl in ("partial", "g16", "beta0"):  # stage 2's three, as before
        seen.pop("train")
        args = parser.parse_args(["grpo-train", "--start", "A", "--seed", "1", "--arm", "rl",
                                  "--ablation", abl])
        with pytest.raises(SystemExit):
            args.fn(args)
        assert seen["train"][3] == G.STAGE2[abl]
