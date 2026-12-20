"""Milestone 1's orchestration (tinytools.epmilestone): item (0) runs first and stops
it on a fail, the order of the items, the record comparison behind determinism and
resume, the masking check, the timing summary, the gate rows as yield input, and the
quick sizes."""

import inspect
import json
from pathlib import Path

import pytest

from tinytools import epmilestone as M
from tinytools import epsft as F
from tinytools import eprun as R


def test_items_run_in_the_plans_order_and_item_0_first():
    src = inspect.getsource(M._milestone)
    names = ["(0) item (0)", "(0b) preflight", "(1) G1 and G2", "(2) yield", "(3) lr and G3",
             "(4) SFT epochs", "(5) throughput", "(6) determinism", "(7) the shuffle",
             "(8) the SFT->RL", "(9) one scoring", "(10) masking", "(11) ep-report",
             "(12) steps"]
    at = [src.index(f'part("{n}') for n in names]
    assert at == sorted(at)
    zero = src[src.index('part("(0)'):src.index('part("(1)')]
    assert "run_logprob_check" in zero and "return 1" in zero
    assert 'device.type != "cuda"' in zero  # skipped off CUDA, with a note


def test_sizes():
    q, m = M.sizes(True), M.sizes(False)
    assert set(q) == set(m)
    assert all(q[k] <= m[k] for k in q if m[k] is not None)
    assert (q["group"], q["tasks"], q["probe_rows"]) == (2, 2, 2)
    assert m["lr_steps"] == m["contrast_steps"] == 20 and m["g3_per_kind"] == 10
    assert m["samples"] == q["samples"] == 8  # the gate's G (the gate report refuses others)
    assert M.lr_tag(3e-5) == "lr3e-5" and M.lr_tag(1e-5) == "lr1e-5"


def test_record_differences_ignores_timings_at_every_depth():
    a = [{"step": 1, "reward": 0.5, "gen_seconds": 3.0,
          "shape_by_start": {"L": {"episodes": 8, "gen_seconds": 1.0}}}]
    b = [{"step": 1, "reward": 0.5, "gen_seconds": 9.0,
          "shape_by_start": {"L": {"episodes": 8, "gen_seconds": 7.0}}}]
    assert M.record_differences(a, b) == []
    b[0]["shape_by_start"]["L"]["episodes"] = 7
    b[0]["reward"] = 0.6
    assert M.record_differences(a, b) == ["step 1: reward", "step 1: shape_by_start"]
    assert M.record_differences(a, a + a) == ["1 steps against 2"]


def test_mask_check_counts_roles_and_wrong_tokens():
    rows = [{"segments": [[R.PROMPT, [1, 2]], [R.PREFILL, [3]], [R.TOOL, [4]],
                          [R.ASSISTANT, [5, 6]]]},
            {"segments": [[R.PROMPT, [1]], [R.ASSISTANT, [7]]]}]
    mc = M.mask_check(rows)
    assert mc["tokens"] == {R.PROMPT: 3, R.PREFILL: 1, R.TOOL: 1, R.ASSISTANT: 3}
    assert mc["scored"] == 3 and mc["wrong"] == 0 and mc["prefilled_episodes"] == 1


def test_timing_summary():
    recs = [{"gen_seconds": g, "update_seconds": 1.0, "sampler_seconds": g - 1,
             "env_seconds": 1.0} for g in (10.0, 20.0, 30.0)]
    t = M.timing_summary(recs)
    assert t["steps"] == 3 and t["median"] == 21.0 and t["gen"] == 20.0
    assert t["p95"] == 30.0 and t["update"] == 1.0 and t["sampler"] == 19.0
    assert M.timing_summary([]) == {}


def test_yield_input():
    by_id = {"a": {"family": "F2"}, "b": {"family": "F5"}}
    rows = [{"id": "a", "start": "R", "decoding": "sampled"},
            {"id": "a", "start": "R", "decoding": "greedy"},
            {"id": "a", "start": "L", "decoding": "sampled"},
            {"id": "b", "start": "R", "decoding": "sampled"},
            {"id": "a", "start": "R", "decoding": "sampled"}]
    got = M.yield_input(rows, by_id)
    assert [(r["id"], r["start"], r["slot"]) for r in got] == [
        ("a", "R", 0), ("a", "L", 1), ("b", "R", 2), ("a", "R", 0)]
    assert all(r["step"] == 1 for r in got) and got[2]["family"] == "F5"


# -- T3 review fixes ----------------------------------------------------------------------------

def test_main_mode_is_refused_off_cuda(tmp_path):
    assert M.main_mode_refusal(False, "cuda") is None
    assert M.main_mode_refusal(True, "mps") is None  # quick: the laptop's pipeline check
    why = M.main_mode_refusal(False, "mps")
    assert why.startswith("refused") and "item (0)" in why
    with pytest.raises(SystemExit) as e:
        M.run(tmp_path, False, device_name="cpu")
    assert "refused" in str(e.value.code)
    assert not (tmp_path / "outputs").exists()  # nothing written, no capture overwritten


def test_lr_pick_stops_in_main_mode_unless_both_ran_and_were_scored():
    assert M.lr_stop({}, set(M.LRS)) is None
    why = M.lr_stop({3e-5: "not started: it can't finish before the deadline"}, {1e-5})
    assert why == "lr 3e-05: not started: it can't finish before the deadline"
    assert M.lr_stop({1e-5: "no adapter (exit 1)"}, {3e-5}) == "lr 1e-05: no adapter (exit 1)"
    assert M.lr_stop({}, set()) == "lr 3e-05: not run; lr 1e-05: not run"
    src = inspect.getsource(M._milestone)
    three = src[src.index('part("(3)'):src.index('part("(4)')]
    assert "lr_stop(" in three and "stops here, back to the author" in three
    assert "if stop and not quick" in three and "return 1" in three


def test_epochs_pick_stops_in_main_mode_without_wins_or_both_readings():
    assert "no successes" in M.epochs_stop(0, {1: 3, 3: 4}, {})
    assert M.epochs_stop(5, {1: 3, 3: 4}, {}) is None
    assert M.epochs_stop(5, {1: 3}, {3: "no adapter (exit 1)"}) == \
        "3 epoch(s): no adapter (exit 1)"
    src = inspect.getsource(M._milestone)
    four = src[src.index('part("(4)'):src.index('part("(5)')]
    assert "if not wins and not quick" in four and "epochs_stop(" in four
    assert four.count("return 1") == 2 and "back to the author" in four
    assert "one or no run finished: the default" not in four


def test_a_resumed_runs_steps_are_timed_once():
    timed = {}
    first = [{"gen_seconds": 1.0, "update_seconds": 1.0}] * 2
    whole = first + [{"gen_seconds": 3.0, "update_seconds": 1.0}] * 3
    assert M.untimed_steps(first, timed, "d") == [2.0, 2.0]
    assert M.untimed_steps(whole, timed, "d") == [4.0, 4.0, 4.0]
    assert M.untimed_steps(whole, timed, "d") == []  # skip_done re-read: nothing new
    assert M.untimed_steps(first, timed, "other") == [2.0, 2.0]


def test_item_6_compares_the_adapters(tmp_path):
    dirs = {}
    for name, sha in (("a", "f" * 64), ("b", "f" * 64), ("r", "e" * 64)):
        d = tmp_path / name
        d.mkdir()
        (d / "run.json").write_text(json.dumps({"adapter_sha256": sha}))
        dirs[name] = d
    dirs["gone"] = tmp_path / "gone"
    shas = M.adapter_shas(dirs)
    assert shas["gone"] is None
    assert M.sha_line({k: shas[k] for k in ("a", "b")}) == f"identical ({'f' * 12})"
    assert M.sha_line({k: shas[k] for k in ("a", "r")}).startswith("DIFFER: a ffff")
    assert M.sha_line(shas) == "missing for gone"
    src = inspect.getsource(M._milestone)
    six = src[src.index('part("(6)'):src.index('part("(7)')]
    assert "adapter_shas(" in six and "sha_line(" in six


def test_milestone_report_labels_the_mini_sft():
    src = inspect.getsource(M._milestone)
    eleven = src[src.index('part("(11)'):src.index('part("(12)')]
    assert "mini_sft=True" in eleven


def test_sft_runs_record_their_row_ids():
    from tinytools import epsft as F

    assert '"row_ids": [r["id"] for r in rows]' in inspect.getsource(F.train_rows)


# -- pre-launch fixes: the preflight, out of memory, the fit check's estimate ------------------

OOM_MSG = "CUDA out of memory. Tried to allocate 2.00 GiB"


def _probe(oom=None, seconds=40.0, nbytes=30 * 2**30, sft_oom=None):
    def fake(root, quick, device_name, rows, cap, scored, seed=M.SEED, kind="rl"):
        return {"rows": rows, "tokens": cap, "scored": scored, "seconds": seconds,
                "bytes": nbytes, "token_budget": 2048, "measure": "peak memory (allocated)",
                "oom": sft_oom if kind == "sft" else oom, "kind": kind}
    return fake


def _main_on_cpu(monkeypatch):
    """Main mode on the CPU: the refusal sees CUDA, item (0) is skipped (device cpu)."""
    monkeypatch.setattr(M, "_device_type", lambda name: "cuda")
    monkeypatch.setenv("TINYTOOLS_QUIET", "1")


def test_preflight_stop():
    oom = {"oom": OOM_MSG, "bytes": 1}
    assert M.preflight_stop(False, {"oom": None, "bytes": 1}) is None
    assert M.preflight_stop(False, oom) == "the preflight ran out of memory: " + OOM_MSG
    assert M.preflight_stop(False, "exit 2").startswith("the preflight did not run")
    assert M.preflight_stop(True, oom) is None  # quick mode goes on, labelled


def test_preflight_oom_stops_main_mode_before_any_long_item(tmp_path, monkeypatch):
    from tinytools import gaterun as GR

    _main_on_cpu(monkeypatch)
    monkeypatch.setattr(M, "memory_at_cap", _probe(oom=OOM_MSG))

    def no_gate(*a, **k):
        raise AssertionError("item (1) ran after a failed preflight")
    monkeypatch.setattr(GR, "run_gate", no_gate)
    assert M.run(tmp_path, False, device_name="cpu") == 1
    rec = json.loads((tmp_path / "outputs" / "milestone11-m1.json").read_text())
    pf = rec["parts"]["(0b) preflight: one worst-case update"]
    assert pf["status"] == "stopped" and pf["oom"] == OOM_MSG and pf["bytes"] == 30 * 2**30
    assert pf["rows"] == 128 and pf["tokens"] == 2048 and "token budget 2048" in pf["settings"]
    assert list(rec["parts"]) == ["(0) item (0): the fp32 merge on CUDA",
                                  "(0b) preflight: one worst-case update"]
    txt = (tmp_path / "outputs" / "milestone11-m1.txt").read_text()
    assert "back to the author" in txt and "30.0 GiB when it ran out" in txt
    assert max(len(x) for x in txt.splitlines()) <= 74


def _through_item_2(monkeypatch, timing):
    from tinytools import gaterun as GR

    def gate(*a, timing=None, **k):
        if timing is not None:
            timing.extend(timing_rows)
        return 0
    timing_rows = timing
    monkeypatch.setattr(GR, "run_gate", gate)
    monkeypatch.setattr(GR, "run_gate_report", lambda *a, **k: 0)


GATE_TIMING = [{"start": s, "decoding": "sampled", "seconds": 10.0, "episodes": 8,
                "turn_tokens": 512, "context_cap": 2048, "dtype": "float32", "batch": 64}
               for s in ("L", "X")]


def test_a_training_step_oom_ends_milestone_1_cleanly(tmp_path, monkeypatch):
    import torch

    from tinytools import epgrpo as P

    _main_on_cpu(monkeypatch)
    monkeypatch.setattr(M, "memory_at_cap", _probe(seconds=10.0))
    _through_item_2(monkeypatch, GATE_TIMING)

    def oom(*a, **k):
        raise torch.OutOfMemoryError(OOM_MSG + " (GPU 0; 39.4 GiB total)\nmore")
    monkeypatch.setattr(P, "run_epgrpo", oom)
    assert M.run(tmp_path, False, device_name="cpu") == 1  # no traceback
    rec = json.loads((tmp_path / "outputs" / "milestone11-m1.json").read_text())
    assert rec["stopped"] == "out of memory during (3) lr and G3"
    three = rec["parts"]["(3) lr and G3"]
    assert three["status"] == "out of memory" and three["error"].startswith(OOM_MSG)
    assert "128 episodes" in three["settings"]
    # (1)'s estimate: 20 s over 16 gate episodes x 128 episodes + the 10 s preflight update
    assert rec["parts"]["(1) G1 and G2 on the gate set"]["step_estimate"] == 170.0
    txt = (tmp_path / "outputs" / "milestone11-m1.txt").read_text()
    assert "Stopped: out of memory" in txt and "back to the author" in txt
    flat = " ".join(txt.split())
    assert "20 steps x 170 s/step x 1.2 + 5 min: no deadline; estimate:" in flat
    assert max(len(x) for x in txt.splitlines()) <= 74
    assert "170 s: the fit checks use it until a step is measured" in flat


def test_other_errors_still_raise(tmp_path, monkeypatch):
    from tinytools import epgrpo as P

    _main_on_cpu(monkeypatch)
    monkeypatch.setattr(M, "memory_at_cap", _probe())
    _through_item_2(monkeypatch, GATE_TIMING)

    def bad(*a, **k):
        raise RuntimeError("shape mismatch")
    monkeypatch.setattr(P, "run_epgrpo", bad)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        M.run(tmp_path, False, device_name="cpu")


def test_quick_mode_goes_on_after_a_preflight_oom(tmp_path, monkeypatch):
    from tinytools import gaterun as GR

    class Reached(Exception):
        pass

    monkeypatch.setenv("TINYTOOLS_QUIET", "1")
    monkeypatch.setattr(M, "memory_at_cap", _probe(oom=OOM_MSG))

    def gate(*a, **k):
        raise Reached()
    monkeypatch.setattr(GR, "run_gate", gate)
    with pytest.raises(Reached):
        M.run(tmp_path, True, device_name="cpu")
    rec = json.loads((tmp_path / "outputs" / "milestone11-m1-quick.json").read_text())
    assert rec["parts"]["(0b) preflight: one worst-case update"]["status"] == "done"
    assert rec["parts"]["(0b) preflight: one worst-case update"]["rows"] == 2  # probe_rows


def test_gen_rate_reads_float32_sampled_rollouts_at_the_runs_caps():
    rate, why = M.gen_rate(GATE_TIMING, 512, 2048)
    assert rate == 20.0 / 16 and why == "20 s over 16 gate episodes from L, X"
    other = [t | {"turn_tokens": 128} for t in GATE_TIMING]
    assert M.gen_rate(other + GATE_TIMING, 512, 2048)[0] == rate  # other caps left out
    none, why = M.gen_rate([t | {"dtype": "bfloat16"} for t in GATE_TIMING], 512, 2048)
    assert none is None and "bfloat16" in why
    assert M.gen_rate([], 512, 2048) == (None, "no gate rollout timed")
    assert M.step_estimate(1.25, 128, 10.0) == 170.0
    assert M.step_estimate(None, 128, 10.0) is None
    assert M.step_estimate(1.25, 128, None) is None


def test_the_fit_check_uses_the_estimate_then_measured_steps_and_the_prior_last():
    import time

    c = M.Clock(time.time() + 3600)  # an hour left
    assert c.basis() == (M.PRIOR_S_PER_STEP, "prior (no measurement)")
    assert not c.fits(20)  # 20 x 600 x 1.2 + 5 min: the old refusal
    assert "does not fit; prior" in c.line(20)
    c.estimate, c.estimate_why = 100.0, "generation x episodes + update"
    assert c.fits(20)  # 20 x 100 x 1.2 + 5 min = 45 min
    assert c.line(20) == ("20 steps x 100 s/step x 1.2 + 5 min: fits; estimate: "
                          "generation x episodes + update")
    c.step_s += [90.0, 220.0]  # the first lr's real steps replace the estimate
    assert c.basis()[0] > 200  # the p95 of 90 and 220
    assert c.basis()[1] == "measured: p95 of 2 fp32 steps"
    assert not c.fits(20)  # 20 x ~220 x 1.2 > an hour: the second lr re-checks
    d = M.Clock(None, None, "no gate rollout timed")
    assert d.line(20).endswith("no deadline; prior (no measurement: no gate rollout timed)")
    src = inspect.getsource(M._milestone)
    for item, nxt in (("(3)", "(4)"), ("(7)", "(8)")):
        part = src[src.index(f'part("{item}'):src.index(f'part("{nxt}')]
        assert "clock.check(" in part and "if not ok:" in part


# -- attempt 2's fixes: the SFT token budget, the preflight's SFT step, resume -----------------


def test_sft_settings_main_token_budget_is_one_row_at_the_cap():
    from tinytools import epgrpo as P
    from tinytools import train as T

    s = F.sft_settings(False)
    assert s.token_budget == F.SFT_TOKEN_BUDGET == 2048 == P.MAIN.context_cap
    assert s.batch_rows == T.MAIN.batch_rows and s.lr == T.MAIN.lr
    assert F.sft_settings(True).token_budget == T.QUICK.token_budget  # quick unchanged


def test_preflight_sft_oom_stops_main_mode_before_any_long_item(tmp_path, monkeypatch):
    from tinytools import gaterun as GR

    _main_on_cpu(monkeypatch)
    monkeypatch.setattr(M, "memory_at_cap", _probe(sft_oom=OOM_MSG))

    def no_gate(*a, **k):
        raise AssertionError("item (1) ran after a failed preflight")
    monkeypatch.setattr(GR, "run_gate", no_gate)
    assert M.run(tmp_path, False, device_name="cpu") == 1
    rec = json.loads((tmp_path / "outputs" / "milestone11-m1.json").read_text())
    pf = rec["parts"]["(0b) preflight: one worst-case update"]
    assert pf["status"] == "stopped" and pf["oom"] is None
    assert pf["sft"]["oom"] == OOM_MSG and pf["why"].startswith("the preflight's SFT step")
    assert "16 rows a step" in pf["sft_settings"] and "token budget 2048" in pf["sft_settings"]


def _fake_run(src: Path) -> Path:
    out = src / "outputs"
    for rel, body in {"m1/gates/gate-1.5B-x-L-episodes.jsonl": "{}\n",
                      "m1/gates/gate-1.5B-x-LXR.txt": "report",
                      "m1/g3-lr3e-5.jsonl": "{}\n",
                      "m1/ep-grpo-rl-lr3e-5.txt": "capture",
                      "m1/ep-sft-e1.txt": "attempt 2's failed SFT",
                      "m1/gate-report.txt": "old report",
                      "m1-epgrpo/rl-seed1-lr3e-5/run.json": "{}",
                      "m1-epgrpo/rl-seed1-lr3e-5/adapter.safetensors": "w",
                      "m1-epgrpo/rl-seed1-lr3e-5/checkpoint/optimizer.pt": "o",
                      "m1-epgrpo/rl-seed1-det-a/run.json": "{}",
                      "milestone11-m1.json": "{}"}.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(body)
    return src


def test_resume_files_keep_items_1_to_3_only(tmp_path):
    src = _fake_run(tmp_path / "run")
    assert sorted(M.resume_files(src / "outputs", False)) == sorted([
        "m1/g3-lr3e-5.jsonl", "m1/gates/gate-1.5B-x-L-episodes.jsonl",
        "m1/gates/gate-1.5B-x-LXR.txt", "m1/ep-grpo-rl-lr3e-5.txt",
        "m1-epgrpo/rl-seed1-lr3e-5/adapter.safetensors",
        "m1-epgrpo/rl-seed1-lr3e-5/run.json"])


def test_copy_resume_copies_and_refuses_other_bytes(tmp_path):
    src = _fake_run(tmp_path / "run")
    root = tmp_path / "root"
    shas = M.copy_resume(src / "outputs", root, False)
    assert (root / "outputs/m1-epgrpo/rl-seed1-lr3e-5/run.json").exists()
    assert not (root / "outputs/m1-epgrpo/rl-seed1-lr3e-5/checkpoint").exists()
    assert not (root / "outputs/m1/ep-sft-e1.txt").exists()
    assert M.copy_resume(src / "outputs", root, False) == shas  # same bytes: fine
    (root / "outputs/m1/g3-lr3e-5.jsonl").write_text("other")
    with pytest.raises(SystemExit, match="other bytes"):
        M.copy_resume(src / "outputs", root, False)
    empty = tmp_path / "empty" / "outputs"
    empty.mkdir(parents=True)
    with pytest.raises(SystemExit, match="no finished ep-grpo lr run"):
        M.copy_resume(empty, tmp_path / "root2", False)


class _ReportReached(Exception):
    pass


def test_resume_reads_the_gate_episodes_instead_of_sampling(tmp_path, monkeypatch):
    from tinytools import gaterun as GR

    _main_on_cpu(monkeypatch)
    monkeypatch.setattr(M, "memory_at_cap", _probe(seconds=10.0))
    src = _fake_run(tmp_path / "run")

    def no_gate(*a, **k):
        raise AssertionError("item (1) sampled again on a resume")

    def report(root, quick, files, out):
        assert [Path(f).name for f in files] == ["gate-1.5B-x-L-episodes.jsonl"]
        raise _ReportReached()
    monkeypatch.setattr(GR, "run_gate", no_gate)
    monkeypatch.setattr(GR, "run_gate_report", report)
    root = tmp_path / "root"
    with pytest.raises(_ReportReached):
        M.run(root, False, device_name="cpu", resume_from=src)
    rec = json.loads((root / "outputs" / "milestone11-m1.json").read_text())
    assert rec["resumed_from"]["run"] == str(src)
    assert "m1/g3-lr3e-5.jsonl" in rec["resumed_from"]["files"]
