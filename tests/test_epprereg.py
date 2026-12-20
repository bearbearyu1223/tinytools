"""T-PR (tinytools.epprereg): the defaults it fixes (E = 70 steps, epochs 1, quick mode
unchanged); the twelve experiment files (each parses with the runner's loader, is
experiment_toml's text, fits 6 h, and every command parses with the real CLI with the
defaults it relies on; the fetch patterns cover each command's outputs); the twelve worst
cases against what is left of post 11's cap; the schedules (deterministic, one per seed);
the gate report's readings; the sha check SFT->RL's input goes through; and ep-prereg end
to end in a temporary root.

What was pre-registered is the snapshot ``outputs/prereg.json`` (committed with T-PR): the
sizing, the cap, what was left and the totals are checked against it, not against the live
ledger and cap, which move as the runs are launched. The one amendment since is
:data:`AMENDED`."""

import json
import shlex
import shutil
from pathlib import Path

import pytest

from tinytools import curriculum as C
from tinytools import epgrpo as P
from tinytools import epprereg as E
from tinytools import epscore as SC
from tinytools import epsft as F
from tinytools import epstats as X
from tinytools import lambda_run as L
from tinytools import rlstats as S
from tinytools.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
DEADLINE = "1700000000"
SNAP = json.loads((ROOT / "outputs" / "prereg.json").read_text())  # the pre-registration
SNAP_EXP = {x["name"]: x for x in SNAP["experiments"]}
# T-PR's commit time (fa6ab4a): the ledger rows launched before it are the ones it read
PREREG_AT = "2026-12-12T22:52:29+00:00"
# Changed after pre-registration, on purpose: post11-seed1-control's cap went from $8 to $9
# after its first launch failed in setup ($1.03; the relaunch was approved, 9bb0dcc). Its
# file differs from the generated text in the two lines that state the cap, and only there.
AMENDED = {"post11-seed1-control": {"cap_usd": 9}}
CAP_LINES = ("#   scripts/lambda.sh run ", "cap_usd = ")


def _prereg_ledger_rows() -> list[dict]:
    """runs/ledger.csv as T-PR read it: the rows launched before its commit."""
    rows = L.read_ledger(ROOT / "runs" / "ledger.csv")
    return [r for r in rows if r["launched_at"] < PREREG_AT]


def _write_prereg_ledger(path: Path) -> None:
    import csv

    rows = _prereg_ledger_rows()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def prereg_cap(monkeypatch):
    """lambda_run.post_cap as it was at pre-registration (post 11's cap was raised after,
    for the turn-cost follow-up)."""
    real = L.post_cap
    monkeypatch.setattr(L, "post_cap",
                        lambda post: SNAP["post_cap_usd"] if post == 11 else real(post))


@pytest.fixture(scope="module")
def m1():
    every, files = E.m1_step_seconds([ROOT / E.M1_RUN, ROOT / E.M1_EARLIER])
    assert len(files) == len(E.M1_FP32_RUNS) and len(every) == 98  # every timed fp32 step
    rec = json.loads((ROOT / E.M1_RUN / E.M1_RECORD).read_text())["parts"]
    return {"median": S.quantile(every, 0.5), "p95": S.quantile(every, 0.95),
            "gen": rec["(5) throughput and memory"]["fp32"]["gen"],
            "scored": rec["(9) one scoring of a trained adapter"]["s_per_episode"],
            "steps": len(every), "files": files}


@pytest.fixture(scope="module")
def sizes(m1):
    l_eps = E._l_episodes()
    return [E.sizing(k, n, P.MAIN.steps, m1["median"], m1["p95"], m1["gen"], m1["scored"],
                     l_eps=l_eps) for n in E.SEEDS for k in E.KINDS]


def _experiment(name):
    return L.parse_experiment((ROOT / "experiments" / f"{name}.toml").read_text(), name)


# -- the defaults -------------------------------------------------------------------------------


def test_defaults_fixed_by_t_pr():
    assert P.E_STEPS == 70 and P.MAIN.steps == 70
    assert P.MAIN.episodes * P.MAIN.steps == 8960
    assert P.MAIN.lr == 3e-5 and P.MAIN.group == 8 and P.MAIN.tasks == 16
    assert P.MAIN.token_budget == 2048 == F.SFT_TOKEN_BUDGET
    assert F.EPOCHS == 1 and F.sft_settings(False).epochs == 1
    # quick mode as before
    q = P.QUICK
    assert (q.steps, q.tasks, q.turn_tokens, q.token_budget, q.lr) == (2, 4, 128, 4096, 1e-5)
    assert F.sft_settings(True).epochs == 1
    # budget checkpoints at E/4 and E/2; SFT->RL's halves
    assert P.budget_steps(70) == (17, 35)
    assert (F.steps_upto(70, "E/4"), F.steps_upto(70, "E/2")) == (17, 35)


def test_cli_defaults_follow_the_modules():
    p = build_parser()
    a = p.parse_args(["ep-grpo", "--arm", "rl", "--seed", "1"])
    assert a.steps is None and a.lr is None  # -> epgrpo.MAIN
    a = p.parse_args(["ep-sample", "--seed", "1"])
    assert a.steps is None and a.tasks is None  # -> epgrpo.MAIN, as ep-grpo
    a = p.parse_args(["ep-sft", "--arm", "success", "--seed", "1"])
    assert a.epochs is None  # -> epsft.EPOCHS
    assert p.parse_args(["ep-prereg"]).fn.__name__ == "cmd_ep_prereg"


# -- the experiment files ------------------------------------------------------------------------


def test_every_experiment_parses_fits_six_hours_and_is_the_generated_text(sizes):
    assert len(sizes) == 12 and set(SNAP_EXP) == {s.name for s in sizes}
    for s in sizes:
        snap = SNAP_EXP[s.name]  # the sizing today is the pre-registered one
        for k in ("median_hours", "p95_hours", "expected_hours", "max_hours", "worst_usd",
                  "cap_usd"):
            assert getattr(s, k) == snap[k], (s.name, k)
        e = _experiment(s.name)
        assert (e.post, e.instance_type) == (11, E.INSTANCE)
        assert e.max_hours == s.max_hours <= E.MAX_EXPERIMENT_H
        assert 0 < e.expected_hours == s.expected_hours <= e.max_hours
        assert e.cap_usd == AMENDED.get(s.name, {}).get("cap_usd", s.cap_usd) >= s.worst_usd
        assert e.setup_record == E.setup_record(s.kind, s.seed)
        text = (ROOT / "experiments" / f"{s.name}.toml").read_text()
        want = E.experiment_toml(s, P.MAIN.steps)
        if s.name in AMENDED:
            have, gen = text.splitlines(), want.splitlines()
            assert len(have) == len(gen), s.name
            changed = [g for h, g in zip(have, gen, strict=True) if h != g]
            assert len(changed) == 2 and all(g.startswith(CAP_LINES) for g in changed)
        else:
            assert text == want, s.name
        assert f"scripts/lambda.sh run {s.name} --share-laptop-key --approve {s.cap_usd}" \
            in text


def test_the_twelve_expected_costs_fit_whats_left_of_the_cap(sizes):
    """The hard check is the expected (median) spend; the 12 worst cases ($90.78) pass what is
    left by $2.27, and the runner checks each launch's worst case against what is left then."""
    expected = round(sum(s.median_hours for s in sizes) * X.PRICE, 2)
    total = round(sum(s.worst_usd for s in sizes), 2)
    spent = L.spent_on_post(_prereg_ledger_rows(), 11)
    assert spent == SNAP["post_spent_usd"]  # Milestone 1's three attempts
    left = round(SNAP["post_cap_usd"] - spent, 2)
    assert left == SNAP["post_left_usd"] == 88.51
    assert expected == SNAP["expected_total_usd"] and expected <= left
    assert total == pytest.approx(90.78, abs=0.01)
    # the worst case is the runner's own (Estimate.worst) for each file
    for s in sizes:
        e = _experiment(s.name)
        est = L.Estimate(e.name, e.instance_type, X.PRICE, e.max_hours, e.expected_hours,
                         0.0, e.cap_usd, ())
        assert est.worst == s.worst_usd and est.worst <= e.cap_usd


def test_sizing_matches_the_plan_figures(sizes):
    """The hours T-PR was briefed with (p95, plus 0.4 h setup: rl ~4.15, control ~3.94,
    sft ~4.18, seed 1 +0.25 for the start, sftrl ~2.29), plus ep-score's L set (302
    episodes, +0.055 h) beside each scoring at E."""
    by = {(s.kind, s.seed): s for s in sizes}
    ell = 302 * 0.6549 / 3600
    for n in E.SEEDS:
        assert by[("rl", n)].p95_hours == pytest.approx(4.15 + ell, abs=0.01)
        assert by[("control", n)].p95_hours == pytest.approx(3.94 + ell, abs=0.01)
        assert by[("sftrl", n)].p95_hours == pytest.approx(2.29 + ell, abs=0.01)
        assert by[("sft", n)].p95_hours == pytest.approx(
            4.18 + 3 * ell + ((0.25 + ell) if n == 1 else 0), abs=0.01)
    assert [by[(k, 1)].max_hours for k in E.KINDS] == [4.3, 4.0, 4.7, 2.4]


def test_experiment_parts_arithmetic():
    rl = E.experiment_parts("rl", 2, 70, 10.0, 5.0, 1.0)
    assert rl["grpo_steps"] == 70 and rl["sampled_steps"] == 0
    assert rl["scored_episodes"] == 1350 + 600 + 600
    assert rl["hours"] == pytest.approx((700 + 2550) / 3600 + E.SETUP_H)
    sft1 = E.experiment_parts("sft", 1, 70, 10.0, 5.0, 1.0)
    sft2 = E.experiment_parts("sft", 2, 70, 10.0, 5.0, 1.0)
    assert sft2["scored_episodes"] == 3 * 1350 + 2 * 600
    assert sft1["scored_episodes"] - sft2["scored_episodes"] == 1350  # the start, once
    assert sft2["hours"] == pytest.approx((350 + 5250) / 3600 + X.SFT_TRAININGS_H + E.SETUP_H)
    assert E.experiment_parts("sftrl", 1, 70, 10.0, 5.0, 0.0)["grpo_steps"] == 35
    assert E.experiment_parts("sftrl", 1, 71, 10.0, 5.0, 0.0)["grpo_steps"] == 36
    with pytest.raises(ValueError):
        E.experiment_parts("other", 1, 70, 1.0, 1.0, 1.0)
    assert E.ceil_to(4.154, 0.1) == 4.2 and E.ceil_to(4.0, 0.1) == 4.0
    assert E.ceil_to(3.9000000001, 0.1) == 3.9


def _tinytools_args(cmd):
    words = shlex.split(cmd.replace('"$TINYTOOLS_DEADLINE_EPOCH"', DEADLINE))
    assert words[:3] == ["uv", "run", "tinytools"], cmd
    return build_parser().parse_args(words[3:])


def test_every_command_parses_with_the_cli_and_relies_on_the_defaults():
    for n in E.SEEDS:
        for k in E.KINDS:
            e = _experiment(E.experiment_name(n, k))
            assert e.commands[0] == E.EXPORT and e.commands[1] == E.START_CHECK
            tt = [c for c in e.commands if c.startswith("uv run tinytools ")]
            assert tt
            for c in tt:
                a = _tinytools_args(c)
                assert not a.quick, c
                if a.command in ("ep-grpo", "ep-sample", "ep-sft", "ep-score"):
                    assert a.skip_done, c
                if a.command in ("ep-grpo", "ep-sample"):
                    assert a.deadline_epoch == float(DEADLINE), c
                    assert a.steps is None and a.tasks is None, c  # E = 70 from epgrpo.MAIN
                    assert a.seed == n
                if a.command == "ep-grpo":
                    assert a.lr is None and a.save_at is None, c  # 3e-5; E/4, E/2 for rl
                    assert a.arm == k
                    assert (a.sft_adapter == E.sft_input(n)) == (k == "sftrl")
                if a.command == "ep-sft":
                    assert a.epochs is None and a.seed == n, c  # epsft.EPOCHS
                if a.command == "ep-score" and a.arm != "start":
                    assert a.seed == n, c
            scored = {(a.arm, a.budget) for a in map(_tinytools_args, tt)
                      if a.command == "ep-score"}
            want = {"rl": {("rl", "E"), ("rl", "E/4"), ("rl", "E/2")},
                    "control": {("control", "E")}, "sftrl": {("sftrl", "E")},
                    "sft": {("success", "E"), ("success", "E/4"), ("success", "E/2"),
                            ("unfiltered", "E"), ("oracle", "E")}
                    | ({("start", "E")} if n == 1 else set())}[k]
            assert scored == want, e.name
    sftrl = _experiment("post11-seed2-sftrl").commands
    i = sftrl.index(E.sft_check_command(2))
    assert "ep-grpo --arm sftrl" in sftrl[i + 1]  # the sha check comes right before


def test_sft_trainings_are_the_five_and_e2_comes_first():
    e = _experiment("post11-seed3-sft")
    runs = [(a.arm, a.budget) for a in map(_tinytools_args, [c for c in e.commands
                                                             if " ep-sft " in c])]
    assert runs == [("success", "E/2"), ("success", "E"), ("success", "E/4"),
                    ("unfiltered", "E"), ("oracle", "E")]
    sample = next(i for i, c in enumerate(e.commands) if " ep-sample " in c)
    first_sft = next(i for i, c in enumerate(e.commands) if " ep-sft " in c)
    assert sample < first_sft


def _written(kind, seed):
    """Files the experiment's commands write, from the modules' own label functions."""
    out = []
    if kind in ("rl", "control", "sftrl"):
        lab = P.label_of(kind, seed, False)
        d = f"outputs/epgrpo/{lab}"
        out += [f"{d}/{x}" for x in ("schedule.json", "steps.jsonl", "episodes.jsonl",
                                     "adapter.safetensors", "run.json", "checkpoints.jsonl",
                                     "checkpoint/state.json", "checkpoint/adapter.safetensors",
                                     "checkpoint/optimizer.pt", "checkpoint/rng.pt")]
        out.append(f"outputs/ep-grpo-{lab}.txt")
        if kind == "rl":
            out += [f"{d}/adapter-step-{k:03d}.safetensors" for k in P.budget_steps(70)]
        for b in (("E", "E/4", "E/2") if kind == "rl" else ("E",)):
            sl = SC.score_label(kind, seed, False, b)
            out += [f"outputs/epscore/{sl}/{x}" for x in ("R.jsonl", "L.jsonl", "score.json")]
            out.append(f"outputs/ep-score-{sl}.txt")
    else:
        s = F.sample_label(seed, False)
        out += [f"outputs/epsft/{s}/{x}" for x in ("schedule.json", "steps.jsonl",
                                                   "episodes.jsonl", "run.json")]
        out.append(f"outputs/ep-sample-{s}.txt")
        for a, b in [("success", "E"), ("success", "E/2"), ("success", "E/4"),
                     ("unfiltered", "E"), ("oracle", "E")]:
            lab = F.sft_label(a, seed, False, b)
            out += [f"outputs/epsft/{lab}/{x}" for x in ("adapter.safetensors", "train.json",
                                                         "losses.jsonl")]
            out.append(f"outputs/ep-sft-{lab}.txt")
            sl = SC.score_label(a, seed, False, b)
            out += [f"outputs/epscore/{sl}/{x}" for x in ("R.jsonl", "L.jsonl", "score.json")]
            out.append(f"outputs/ep-score-{sl}.txt")
        if seed == 1:
            out += ["outputs/epscore/start/R.jsonl", "outputs/epscore/start/score.json",
                    "outputs/ep-score-start.txt"]
    return out


def test_fetch_covers_every_file_the_commands_write():
    import fnmatch

    for n in E.SEEDS:
        for k in E.KINDS:
            e = _experiment(E.experiment_name(n, k))
            for f in _written(k, n):
                # the runner's fetch is a bash glob: '*' stays inside one directory
                assert any(fnmatch.fnmatch(f, p) and f.count("/") == p.count("/")
                           for p in e.fetch), (e.name, f)
            other = 2 if n != 2 else 3  # no pattern names another seed's runs
            assert not any(f"seed{other}" in p for p in e.fetch), e.name


# -- schedules -----------------------------------------------------------------------------------


def test_schedules_are_deterministic_and_differ_between_seeds():
    pool, gate_ids = C.pool_and_gate()
    recs = {n: E.schedule_record(P.run_schedule(pool, n, P.MAIN), gate_ids) for n in E.SEEDS}
    again = {n: E.schedule_record(P.run_schedule(pool, n, P.MAIN), gate_ids)
             for n in E.SEEDS}
    assert {n: r["sha256"] for n, r in recs.items()} == \
        {n: r["sha256"] for n, r in again.items()}
    assert len({r["sha256"] for r in recs.values()}) == 3
    for r in recs.values():
        assert r["steps"] == 70 and sum(r["starts"].values()) == 70 * 16
        assert r["gate_tasks_in"] == 0 and r["start_problems"] == []
        assert len(r["pairs"]) == 70 and all(len(s) == 16 for s in r["pairs"])
        assert r["sftrl_steps"] == [36, 70] and r["budget_checkpoint_steps"] == [17, 35]


# -- the gate report and the rules ------------------------------------------------------------------


def test_gate_readings_from_milestone_1s_cuda_report():
    g = E.gate_readings((ROOT / E.M1_RUN / E.M1_GATE_REPORT).read_text())
    assert g["verdicts"]["G1"].startswith("PASS") and g["verdicts"]["G2"].startswith("PASS")
    d15 = g["items"]["G1.4 injected mixed from L"]
    assert d15["reading"].startswith("X-eligible 1 of 26")
    assert d15["status"] == "D15 fires: X starts on injected tasks (not F5 ask)"
    assert g["items"]["G1.1 pooled mixed from L"] == {
        "threshold": ">= 25%", "reading": "35 of 120 (29%)", "status": "pass",
        "dev": "16 of 40 (40%)"}
    assert set(g["near_all"].values()) == {"no"} and len(g["near_all"]) == 6
    assert sum(k.startswith("G2.") for k in g["items"]) == 3
    assert all(ok for _, _, ok in E.gate_checks(g))
    # a report whose D15 did not fire disagrees with the code
    flipped = dict(g, items=dict(g["items"], **{"G1.4 injected mixed from L":
                                                dict(d15, status="does not fire")}))
    assert not all(ok for _, _, ok in E.gate_checks(flipped))


def test_verdict_rules_text_carries_every_rule_and_is_stable():
    t = E.verdict_rules_text()
    assert t == E.verdict_rules_text()
    for name, _, _ in X.VERDICT_RULES:
        assert name in t
    for k in X.COND_KEYS:
        assert f"condition {k}:" in t
    assert X.LOOP in t and X.ASKS_UNAMBIGUOUS in t and X.STILL_IMPROVING in t


def test_verdict_rules_are_the_pre_registered_ones_but_for_the_wording():
    """The rules as pre-registered (the snapshot's text and sha256), with one change since:
    a gate branch's "back to <name>" now reads "back to the author" (wording only, decided
    2026-12-14); outputs/prereg.json's sha256 is of the old wording."""
    import hashlib

    old = SNAP["verdict_rules"]
    assert hashlib.sha256(old.encode()).hexdigest() == SNAP["verdict_rules_sha256"]
    branch = "fails its line: not fired: back to "
    i = old.index(branch) + len(branch)
    name = old[i:old.index("\n", i)]
    assert E.verdict_rules_text() == old.replace(branch + name, branch + "the author")
    assert old.count(branch + name) == 1


def test_check_sha_file(tmp_path):
    f = tmp_path / "sftrl-sft-adapter.safetensors"
    f.write_bytes(b"weights")
    with pytest.raises(SystemExit, match="no "):
        E.check_sha_file(f)
    (tmp_path / "sftrl-sft-adapter.sha256").write_text(
        f"{E.sha256_file(f)}  sftrl-sft-adapter.safetensors\n")
    E.check_sha_file(f)
    f.write_bytes(b"other")
    with pytest.raises(SystemExit, match="refused"):
        E.check_sha_file(f)


# -- the command -----------------------------------------------------------------------------------


def test_ep_prereg_writes_both_files_in_a_tmp_root(tmp_path, m1, prereg_cap):
    for rel in (E.M1_RECORD, E.M1_PRICES, E.M1_GATE_REPORT):
        dst = tmp_path / E.M1_RUN / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / E.M1_RUN / rel, dst)
    for f in m1["files"]:
        dst = tmp_path / f.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
    (tmp_path / "runs").mkdir(exist_ok=True)
    _write_prereg_ledger(tmp_path / "runs" / "ledger.csv")  # the ledger T-PR read
    from tinytools.fp32start import start_adapter

    sa = start_adapter(tmp_path, False)
    sa.parent.mkdir(parents=True)
    sa.symlink_to(start_adapter(ROOT, False))
    assert E.run_prereg(tmp_path) == 0
    txt = (tmp_path / "outputs" / "prereg.txt").read_text()
    rec = json.loads((tmp_path / "outputs" / "prereg.json").read_text())
    assert rec["ok"] and all(c["holds"] for c in rec["checks"])
    assert [x["name"] for x in rec["experiments"]] == \
        [E.experiment_name(n, k) for n in E.SEEDS for k in E.KINDS]
    assert rec["expected_total_usd"] == SNAP["expected_total_usd"]
    assert rec["expected_total_usd"] <= rec["post_left_usd"] == SNAP["post_left_usd"]
    assert rec["worst_total_usd"] == SNAP["worst_total_usd"]
    assert rec["schedules"] == SNAP["schedules"]
    assert rec["l_set_episodes_sized"] > 0
    assert rec["verdict_rules_sha256"] in json.dumps(rec)
    assert len(rec["schedules"]["1"]["pairs"]) == 70
    assert "episode-view's selection rule" in txt and E.EPISODE_VIEW_RULE.split()[0] in txt
    assert all(len(line) <= 74 for line in txt.splitlines())
    # without the start's file the start check fails, the files are still written
    sa.unlink()
    assert E.run_prereg(tmp_path, force=True) == 1
    assert not json.loads((tmp_path / "outputs" / "prereg.json").read_text())["ok"]


def test_ep_prereg_refuses_to_overwrite_the_record(tmp_path):
    """The pre-registration is a record made before the main runs: with prereg.json or
    prereg.txt there, ep-prereg exits before writing anything, unless --force."""
    out = tmp_path / "outputs"
    out.mkdir()
    rec = out / "prereg.json"
    rec.write_text('{"recorded": "before the main runs"}\n')
    with pytest.raises(SystemExit) as e:
        E.run_prereg(tmp_path)
    assert "refused" in str(e.value) and "--force" in str(e.value)
    assert rec.read_text() == '{"recorded": "before the main runs"}\n'
    assert not (out / "prereg.txt").exists()
    assert E.existing_record([rec, out / "prereg.txt"], force=False) == [rec]
    assert E.existing_record([rec, out / "prereg.txt"], force=True) == []
    # the capture alone is protected too
    rec.unlink()
    (out / "prereg.txt").write_text("capture\n")
    with pytest.raises(SystemExit):
        E.run_prereg(tmp_path)
    assert (out / "prereg.txt").read_text() == "capture\n"


def test_ep_prereg_takes_force_on_the_command_line():
    from tinytools import cli

    p = cli.build_parser() if hasattr(cli, "build_parser") else None
    if p is None:
        pytest.skip("no parser factory")
    assert p.parse_args(["ep-prereg"]).force is False
    assert p.parse_args(["ep-prereg", "--force"]).force is True
