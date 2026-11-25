"""T3's model-free parts: checkpoints and the deadline (rlrun), scoring helpers (rlscore),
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
    """T2b review L6: RL adapters are compared by their tensors only."""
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


def test_the_repeats_are_the_t1d_reviews_73():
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
          "post10-killtest")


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
