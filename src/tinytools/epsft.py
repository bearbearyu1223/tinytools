"""Post 11's SFT arms (plan §3a, §3b, D1, D20): SFT-success, SFT-unfiltered,
oracle-SFT, and SFT->RL's SFT phase.

Commands (``cli.py``): ``tinytools ep-sample --seed N`` (the start's samples on the
seed's schedule) and ``tinytools ep-sft --arm success|unfiltered|oracle --seed N
[--budget E|E/2|E/4]`` (one SFT run on them).

**The samples (``ep-sample``)** are SFT-success's tries in the environment: the start
(the fp32 path, :func:`fp32start.load_chain`, as ep-grpo trains) played at T = 1, G = 8,
on **exactly the (task, start state) pairs RL seed N draws, in its order** (the seed's
schedule, :mod:`tinytools.curriculum`; D20), with RL's turn seeds
(:func:`epgrpo.step_seed`): the start with a fresh LoRA (B = 0) is the start, so the
samples of step 1 are RL seed N's step-1 episodes token for token (``ep-report`` checks
it). E episodes, the same count as RL's. Rows are written per step (``episodes.jsonl``,
with each episode's segments: roles and token ids as sampled); a step's line in
``steps.jsonl`` records the episodes file's size after it, so a run stopped by a
deadline resumes at the next step (generation is a function of the turn seeds, so the
resumed samples are the uninterrupted run's).

**The arms' rows** (pure, tested in ``tests/test_epsft.py``), each from the samples of
the first ``steps // b`` schedule steps (``--budget E/b``; E/2 is
:meth:`curriculum.Schedule.half` (1), SFT->RL's SFT phase, D20):

- **SFT-success** (:func:`success_rows`): every **distinct** successful episode (two
  episodes of one task are the same if their assistant ids are), in sample order.
- **SFT-unfiltered** (:func:`unfiltered_rows`): the same number of rows **per start
  state**, drawn at random (seeded) from the same samples regardless of success.
- **oracle-SFT** (:func:`oracle_plan`): the same number of rows **per kind and per
  start state** (decided 2026-12-11; §3a v0.5 said per family), over the seven kinds F1
  rename, F1 delete, F2, F3, F4, F5 ask and F5 twin, so oracle-SFT's ask/twin and
  rename/delete mix is SFT-success's (a per-family draw could turn SFT-success's twin
  rows into ask rows, each a scripted question, and move primary 4 by construction); one
  scripted oracle episode each, for tasks drawn at random (seeded) from the pairs of that
  kind and start in those steps: drawn without
  replacement, the list reshuffled when it runs out (an oracle path is one per task, so a
  second pass repeats rows). An L or X row is the oracle's path from that start, its
  prefilled turns masked; injected tasks carry their failure and the retry, F5 ask its
  question and the user's reply (:func:`idtasks.oracle_turns`).

**Training** (:func:`train_rows`): a new LoRA r16 (alpha 32, every layer, A from a CPU
generator seeded N) on the merged start in fp32, post 9's optimizer (AdamW 2e-4, cosine
with 3% warmup, 16 rows a step, shuffled epochs, :func:`train.plan_steps`), the loss on
assistant tokens only: the prompt, tool results, user replies and **prefilled turns are
masked** (the segments' roles, :func:`eptrain.segment_mask`). Epochs: :data:`EPOCHS`, 1
(T-PR: Milestone 1 item 4's 1 and 3 epochs tied on dev, the tie rule picks 1). Writes
``outputs/epsft/<arm>-seedN[-E2|-E4]/`` (``adapter.safetensors``, metadata ``kind: epsft``,
``train.json``, with each training row's task id for ``ep-report``'s gate-exclusion
check) and the capture ``outputs/ep-sft-<label>.txt``. Milestone 1's mini
SFT-success trains on the gate set's successes through the same function.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from . import curriculum as C
from . import episodes as E
from . import eprun as R
from . import gates as G
from . import idtasks as IT
from . import workflows as wf

ARMS = ("success", "unfiltered", "oracle")
ARM_NAMES = {"success": "SFT-success", "unfiltered": "SFT-unfiltered",
             "oracle": "oracle-SFT"}
BUDGETS = {"E": 1, "E/2": 2, "E/4": 4}
# T-PR (2026-12-12): Milestone 1 item (4) scored 1 and 3 epochs from R on dev, 36 and 36
# of 70: a tie, and post 10's tie rule gives the default, 1.
EPOCHS = 1
SAMPLE_TRACES = ("steps.jsonl", "episodes.jsonl")
SFT_TRACES = (".losses.jsonl.tmp", "losses.jsonl", "adapter.safetensors")
QUICK_BATCH_ROWS = 4  # quick mode: 4 rows a step (a few rows in all)


def budget_tag(budget: str) -> str:
    """``""`` for E, ``-E2`` / ``-E4`` for the budget checkpoints. Pure."""
    if budget not in BUDGETS:
        raise ValueError(f"budget {budget!r}: one of {list(BUDGETS)}")
    return "" if budget == "E" else "-E" + str(BUDGETS[budget])


def steps_upto(total: int, budget: str) -> int:
    """Schedule steps whose samples a budget reads: ``total // b`` (E/2 is
    :meth:`curriculum.Schedule.half` (1)'s count). Pure."""
    return total // BUDGETS[budget]


def sample_label(seed: int, quick: bool) -> str:
    return ("quick-" if quick else "") + f"sample-seed{seed}"


def sft_label(arm: str, seed: int, quick: bool, budget: str = "E", tag: str = "") -> str:
    return (("quick-" if quick else "") + f"{arm}-seed{seed}{budget_tag(budget)}"
            + (f"-{tag}" if tag else ""))


def out_dir(root: Path, quick: bool, tree: str = "epsft") -> Path:
    return root / "outputs" / (f"{tree}-quick" if quick else tree)


# -- the rows (pure) -----------------------------------------------------------------------------


def assistant_key(row: dict) -> tuple:
    """An episode's identity for "distinct": its task and its assistant segments' ids
    (prefilled turns are the oracle's, the same for every episode of a pair). Pure."""
    return (row["id"], tuple(tuple(ids) for role, ids in row["segments"]
                             if role == R.ASSISTANT))


def success_rows(rows: list[dict], upto: int) -> list[dict]:
    """SFT-success's rows: every distinct successful episode of steps 1..``upto``, in
    sample order (module doc). Pure."""
    seen, out = set(), []
    for r in rows:
        if r["step"] > upto or not r["success"]:
            continue
        k = assistant_key(r)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def per_start(rows: list[dict]) -> Counter:
    """Rows per start state. Pure."""
    return Counter(r["start"] for r in rows)


def unfiltered_rows(rows: list[dict], upto: int, counts: Counter, seed: int) -> list[dict]:
    """SFT-unfiltered's rows: per start state, ``counts[start]`` episodes of steps
    1..``upto`` drawn at random (``Random("<seed>:post11:unfiltered:<start>")``, without
    replacement), success or not; in sample order. Pure."""
    keep: set[int] = set()
    for s in G.STARTS:
        pool = [i for i, r in enumerate(rows) if r["step"] <= upto and r["start"] == s]
        n = counts.get(s, 0)
        if n > len(pool):
            raise ValueError(f"{n} rows from {s}, only {len(pool)} samples")
        keep |= set(random.Random(f"{seed}:post11:unfiltered:{s}").sample(pool, n))
    return [rows[i] for i in sorted(keep)]


def kind_start_counts(rows: list[dict]) -> Counter:
    """Rows per (kind, start state): oracle-SFT's matching cells (module doc). Pure."""
    return Counter((r["kind"], r["start"]) for r in rows)


def per_family_start(rows: list[dict]) -> Counter:
    """Rows per (family, start state): the run's table and ``train.json``'s ``rows_by``.
    Pure."""
    return Counter((r["family"], r["start"]) for r in rows)


def oracle_plan(pairs: list[C.Pair], counts: Counter, seed: int) -> list[tuple[str, str]]:
    """oracle-SFT's (task id, start) rows: for each (kind, start) in ``counts``
    (:func:`kind_start_counts`), that many tasks drawn from ``pairs`` of that kind and
    start (``Random("<seed>:post11:oracle:<kind>:<start>")``: a shuffled pass,
    reshuffled when it runs out), in (kind, start) order. Raises if a cell has no pair to
    draw from. Pure."""
    out = []
    for (kind, start) in sorted(counts):
        n = counts[(kind, start)]
        pool = sorted({p.task_id for p in pairs if p.kind == kind and p.start == start})
        if n and not pool:
            raise ValueError(f"no {kind} pair from {start} to draw oracle rows from")
        rng = random.Random(f"{seed}:post11:oracle:{kind}:{start}")
        order: list[str] = []
        for _ in range(n):
            if not order:
                order = list(pool)
                rng.shuffle(order)
            out.append((order.pop(0), start))
    return out


def oracle_turns_used(rows: list[dict]) -> tuple[int, int]:
    """(prefilled oracle turns, all assistant turns, prefilled included) over rows: the
    "oracle turns used as context" line (B1). Pure."""
    pre = sum(G.PREFILLED[r["start"]] for r in rows)
    turns = sum(len(r["turns"]) for r in rows)
    return pre, turns


# -- encoding ------------------------------------------------------------------------------------


def segments_of(row: dict) -> list[R.Segment]:
    return [R.Segment(role, list(ids)) for role, ids in row["segments"]]


def encode_rows(rows: list[dict]):
    """Rows as post 9's :class:`train.Encoded`: their ids exactly as saved, the mask on
    assistant segments only (:func:`eptrain.segment_mask`: prefilled turns masked)."""
    from . import eptrain as P
    from . import train as T

    enc = T.Encoded([], [], [], [])
    for r in rows:
        segs = segments_of(r)
        mask = P.segment_mask(segs)
        P.target_keep(mask)
        enc.ids.append([i for s in segs for i in s.ids])
        enc.masks.append(mask)
        enc.lengths.append(len(mask))
        enc.scored.append(sum(mask))
    return enc


def oracle_episodes(tok, plan: list[tuple[str, str]], items: dict[str, dict],
                    batch: int = 64, turn_tokens: int = 512) -> list[dict]:
    """oracle-SFT's rows: each planned (task, start) played by the oracle's scripted turns
    through the rollout (prefilled turns from its start, PREFILL segments), as rows with
    segments. Raises if an oracle episode fails the checker."""
    from .epgrpo import prefill_for
    from .gaterun import episode_row

    out = []
    by_start: dict[str, list[str]] = {}
    for tid, start in plan:
        by_start.setdefault(start, []).append(tid)
    played: dict[tuple[str, str], dict] = {}
    for start, ids in by_start.items():
        uniq = sorted(set(ids))
        ts = [items[i] for i in uniq]
        smp = IT.scripted_sampler(tok, {t["id"]: t["oracle"] for t in ts})
        ro = R.rollout(tok, smp, smp.stop, ts, samples=1, seed="oracle", batch_size=batch,
                       turn_tokens=turn_tokens, prefill=prefill_for(dict.fromkeys(uniq,
                                                                                  start)))
        for r in ro.runs:
            v = E.check(r.task, r.episode)
            if not v.success:
                raise ValueError(f"the oracle fails {r.task['id']} from {start}: {v.label}")
            played[(r.task["id"], start)] = episode_row(r, v, "oracle", start, {}) | {
                "family": r.task["family"],
                "segments": [[s.role, s.ids] for s in r.segments]}
    for tid, start in plan:
        out.append(played[(tid, start)])
    return out


# -- the samples (ep-sample) ---------------------------------------------------------------------


def _write(f, obj) -> None:
    f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    f.flush()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x] \
        if path.exists() else []


def resume_point(steps_path: Path, episodes_path: Path) -> tuple[list[dict], int]:
    """(the step records written, the episodes file's size after the last of them): a
    stopped sampling run resumes after its last whole step. Pure apart from reading."""
    recs = read_jsonl(steps_path)
    return recs, (recs[-1]["episodes_bytes"] if recs else 0)


def run_sample(root: Path, quick: bool, seed: int, overrides: dict | None = None,
               batch_size: int | None = None, device_name: str | None = None, *,
               deadline: float | None = None, stop_after: int | None = None,
               tree: str = "epsft", out_capture: Path | None = None,
               skip_done: bool = False) -> int:
    """``ep-sample`` (module doc). Exit :data:`rlrun.STOPPED` when stopped before a
    deadline (the same command resumes)."""
    import torch

    from . import engine, progress
    from . import epgrpo as P
    from . import train as T
    from .cli import _quiet_hf
    from .device import device_label, get_device, set_determinism
    from .fp32start import MODELS, check_chain, load_chain, start_adapter, start_refusal
    from .gaterun import episode_row
    from .report import Report
    from .rlrun import STOPPED, deadline_left, fetch_now, truncate

    s = replace(P.QUICK if quick else P.MAIN, **(overrides or {}))
    label = sample_label(seed, quick)
    out = out_dir(root, quick, tree) / label
    if skip_done and (out / "run.json").exists():
        sys.stderr.write(f"{label}: finished already (run.json); skipped\n")
        return 0
    if (out / "run.json").exists():
        sys.exit(f"{out} already holds finished samples; move it aside to run again")
    _quiet_hf()
    device = get_device(device_name)
    determinism = set_determinism(device)
    batch = batch_size or engine.default_batch_size(device.type)
    model_id = MODELS[quick]
    adapter = start_adapter(root, quick)
    try:
        (_, _, digest), = check_chain(model_id, [adapter])
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"refused: {e}")
    why = start_refusal(digest, quick)
    if why:
        sys.exit(f"refused: {adapter}: {why}")
    pool, gate_ids = C.pool_and_gate()
    sched = P.run_schedule(pool, seed, s)
    in_gate = C.gate_tasks_in(sched, gate_ids)
    if in_gate or C.x_problems(sched):
        sys.exit(f"refused: the schedule holds {in_gate} gate tasks or a bad start")
    by_id = {t["id"]: t for t in pool}
    items = {p.task_id: IT.convert(by_id[p.task_id], wf.DEFAULT_SEED) for p in sched.pairs}
    records, size = resume_point(out / "steps.jsonl", out / "episodes.jsonl")
    if records and records[0].get("schedule_sha256") != sched.digest():
        sys.exit(f"{out}: its steps were sampled on another schedule; move it aside")
    first = len(records)

    progress.status(f"loading {model_id} in fp32, merging the start, on "
                    f"{device_label(device)}")
    tok, lm, merged, matmul = load_chain(model_id, [adapter], device, torch.float32)
    run_meta = {"model": model_id, "adapters": [m.sha256 for m in merged],
                "arm": "sample", "seed": seed, "question_rule": E.QUESTION_RULE,
                "turn_tokens": s.turn_tokens, "temperature": s.temperature}
    rep = Report(f"tinytools ep-sample ({label})" + (" --quick" if quick else ""),
                 out=out_capture or root / "outputs" / f"ep-sample-{label}.txt")
    rep.header()
    rep.section("Settings (fixed before the run)")
    rep.kv("run", label)
    rep.kv("what", "the start at T = 1 on RL seed N's (task, start) pairs, in its order, "
           "with RL's turn seeds (D20): SFT-success's tries", wrap=True)
    rep.kv("G episodes per pair, pairs", f"{s.group}, {s.tasks} ({s.episodes} a step)")
    rep.kv("steps", f"{s.steps} ({s.episodes * s.steps} episodes: E)")
    rep.kv("caps", f"{s.max_turns} turns (prefilled ones counted), {s.turn_tokens} tokens "
           f"a turn, {s.context_cap} context", wrap=True)
    rep.kv("start", f"{model_id} + {adapter.parent.name} (sha256 {digest[:12]}), fp32, "
           "merged on the CPU", wrap=True)
    rep.kv("matmuls", matmul)
    rep.kv("determinism", determinism, wrap=True)
    if first:
        rep.kv("resumed", f"after step {first} (its episodes file cut to {size:,} bytes)")
    rep.section("The schedule")
    C.report_schedule(rep, sched, gate_ids, per_step=False)

    out.mkdir(parents=True, exist_ok=True)
    (out / "schedule.json").write_text(json.dumps({
        "seed": seed, "steps": len(sched), "per_step": sched.per_step,
        "sha256": sched.digest(), "pairs": [[[p.task_id, p.start] for p in st]
                                            for st in sched.steps]}) + "\n")
    if first:
        truncate(out / "episodes.jsonl", size)
    on_step = progress.training(label, s.steps)
    t0 = time.perf_counter()
    elapsed0 = sum(r["gen_seconds"] for r in records)
    stopped = None
    with open(out / "steps.jsonl", "a" if first else "w", encoding="utf-8") as steps_f, \
            open(out / "episodes.jsonl", "a" if first else "w", encoding="utf-8") as eps_f:
        for k in range(first, s.steps):
            if (stop_after is not None and k - first >= stop_after) or \
                    not deadline_left(deadline, [r["gen_seconds"] for r in records]):
                stopped = k
                fetch_now()
                break
            pairs = sched.steps[k]
            starts = {p.task_id: p.start for p in pairs}
            smp = R.engine_sampler(lm, tok, temperature=s.temperature,
                                   turn_tokens=s.turn_tokens)
            ro = R.rollout(tok, smp, smp.stop, [items[p.task_id] for p in pairs],
                           samples=s.group, seed=P.step_seed(seed, k + 1), batch_size=batch,
                           turn_tokens=s.turn_tokens, context_cap=s.context_cap,
                           max_turns=s.max_turns, prefill=P.prefill_for(starts))
            wins = Counter()
            for i, r in enumerate(ro.runs):
                v = E.check(r.task, r.episode)
                st = starts[r.task["id"]]
                wins[st] += v.success
                _write(eps_f, episode_row(r, v, "sampled", st, run_meta) | {
                    "step": k + 1, "slot": i // s.group, "family": r.task["family"],
                    "generated_tokens": sum(len(x.ids) for x in r.segments
                                            if x.role == R.ASSISTANT),
                    "segments": [[x.role, x.ids] for x in r.segments]})
            rec = {"step": k + 1, "schedule_sha256": sched.digest(),
                   "pairs": [[p.task_id, p.start] for p in pairs],
                   "successes": dict(wins), "gen_seconds": ro.seconds,
                   "episodes_bytes": (out / "episodes.jsonl").stat().st_size}
            records.append(rec)
            _write(steps_f, rec)
            on_step(k, sum(wins.values()) / len(ro.runs))
    if stopped is not None:
        rep.section("Stopped before the deadline")
        rep.kv("steps done", f"{stopped} of {s.steps} (the same command resumes)")
        rep.close()
        return STOPPED
    rows = read_jsonl(out / "episodes.jsonl")
    report_yield(rep, rows, s.group)
    seconds = elapsed0 + time.perf_counter() - t0
    rep.section("Files and time")
    rep.kv("run directory", "/".join(out.parts[out.parts.index("outputs"):]), wrap=True)
    rep.kv("generation", f"{sum(r['gen_seconds'] for r in records):.0f} s")
    rep.kv("wall", f"{seconds / 60:.1f} min")
    T.write_json(out / "run.json", {
        "label": label, "seed": seed, "quick": quick,
        "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(s).items()},
        "schedule_sha256": sched.digest(), "gate_tasks_in_schedule": in_gate,
        "model": model_id, "merged": [asdict(m) for m in merged], "device": device.type,
        "matmul": matmul, "episodes": len(rows), "gen_seconds":
        sum(r["gen_seconds"] for r in records), "seconds": seconds,
        "generated_tokens": sum(r["generated_tokens"] for r in rows),
        "resumed_after": first or None})
    rep.close()
    lm = None  # noqa: F841
    from .rlrun import _free

    _free(device)
    return 0


def yield_rows(rows: list[dict], group: int) -> list[list]:
    """Per start state and pooled: episodes, successes, distinct successes, groups with
    any success, distinct successes per task (of tasks with one). Pure."""
    out = []
    for s in (*G.STARTS, "all"):
        rs = [r for r in rows if s == "all" or r["start"] == s]
        if not rs:
            continue
        d = success_rows(rs, max(r["step"] for r in rs))
        tasks = Counter(r["id"] for r in d)
        groups = {(r["step"], r["slot"]) for r in rs}
        won = {(r["step"], r["slot"]) for r in rs if r["success"]}
        out.append([s, len(rs), sum(r["success"] for r in rs), len(d),
                    f"{len(won)}/{len(groups)}",
                    f"{len(d) / len(tasks):.2f}" if tasks else "-"])
    return out


def report_yield(rep, rows: list[dict], group: int) -> None:
    """Filter-and-imitate's yield (§6): per start state, and per family."""
    rep.section("Filter-and-imitate yield")
    rep.table(["start", "episodes", "wins", "distinct", "won grp", "per task"],
              yield_rows(rows, group))
    rep.note("wins: successful episodes; distinct: of them, distinct per task (SFT-"
             "success's rows at E); won grp: groups with a success; per task: distinct "
             "successes per task that has one.", wrap=True)
    fam = Counter((r["family"], r["start"]) for r in success_rows(rows, 10**9))
    rep.blank()
    rep.table(["family", *G.STARTS, "all"],
              [[f, *[fam[(f, s)] for s in G.STARTS], sum(fam[(f, s)] for s in G.STARTS)]
               for f in C.FAMILIES])
    rep.note("Distinct successes per family and start state.", wrap=True)


# -- training --------------------------------------------------------------------------------------


# Main mode's update micro-batches: 2,048 tokens, one row at the context cap. Post 9's 8,192
# ran out of the 40 GB A100 in fp32 at the first step (Milestone 1 attempt 2, 2026-12-11);
# the step is the same up to rounding (micro-batches accumulate), only slower.
SFT_TOKEN_BUDGET = 2048


def sft_settings(quick: bool, epochs: int = EPOCHS, **over):
    """Post 9's SFT settings on post 11's start (module doc), main mode's token budget
    :data:`SFT_TOKEN_BUDGET`. Pure."""
    from . import train as T

    base = T.QUICK if quick else T.MAIN
    s = replace(base, epochs=epochs, rows=None,
                batch_rows=QUICK_BATCH_ROWS if quick else base.batch_rows,
                token_budget=base.token_budget if quick else SFT_TOKEN_BUDGET)
    return replace(s, **over)


def arm_rows(root: Path, quick: bool, seed: int, arm: str, budget: str, tok=None,
             tree: str = "epsft") -> tuple[list[dict], dict]:
    """(an arm's rows, what they came from) from seed ``seed``'s samples (module doc)."""
    from . import epgrpo as P

    sd = out_dir(root, quick, tree) / sample_label(seed, quick)
    if not (sd / "steps.jsonl").exists():
        raise FileNotFoundError(f"{sd} has no samples: run ep-sample --seed {seed} first")
    run = json.loads((sd / "run.json").read_text()) if (sd / "run.json").exists() else None
    sched_rec = json.loads((sd / "schedule.json").read_text())
    total = sched_rec["steps"]
    upto = steps_upto(total, budget)
    recs = read_jsonl(sd / "steps.jsonl")
    if len(recs) < upto:
        raise ValueError(f"{sd}: {len(recs)} steps sampled, {budget} needs {upto}")
    rows = [r for r in read_jsonl(sd / "episodes.jsonl") if r["step"] <= upto]
    wins = success_rows(rows, upto)
    src = {"samples": "/".join(sd.parts[sd.parts.index("outputs"):]), "steps": upto,
           "of": total, "episodes": len(rows), "finished": run is not None,
           "schedule_sha256": sched_rec["sha256"],
           "episodes_sha256": hashlib.sha256((sd / "episodes.jsonl").read_bytes())
           .hexdigest()[:16]}
    if arm == "success":
        return wins, src
    if arm == "unfiltered":
        return unfiltered_rows(rows, upto, per_start(wins), seed), src
    if arm != "oracle":
        raise ValueError(f"no arm {arm!r}")
    pool, _ = C.pool_and_gate()
    by_id = {t["id"]: t for t in pool}
    pairs = [C.Pair(t, by_id[t]["kind"], by_id[t]["family"], bool(by_id[t]["inject"]), s)
             for st in sched_rec["pairs"][:upto] for t, s in st]
    plan = oracle_plan(pairs, kind_start_counts(wins), seed)
    items = {t: IT.convert(by_id[t], wf.DEFAULT_SEED) for t, _ in plan}
    if tok is None:
        from .train import load_tokenizer
        from .fp32start import MODELS

        tok = load_tokenizer(MODELS[quick])
    return oracle_episodes(tok, plan, items, turn_tokens=P.MAIN.turn_tokens), src


def train_rows(root: Path, quick: bool, rows: list[dict], label: str, seed: int, arm: str,
               budget: str, source: dict, *, epochs: int = EPOCHS, lr: float | None = None,
               device_name: str | None = None, tree: str = "epsft",
               out_capture: Path | None = None, skip_done: bool = False,
               title: str = "ep-sft") -> int:
    """One SFT run on ``rows`` (module doc): a new LoRA on the merged fp32 start."""
    import torch

    from . import progress
    from . import train as T
    from .cli import _quiet_hf
    from .device import device_label, get_device, set_determinism
    from .fp32start import MODELS, check_chain, load_chain, start_adapter, start_refusal
    from .lora import ATTENTION_MLP, adapter_state, inject_lora, save_adapter, \
        trainable_parameters
    from .report import Report
    from .rlrun import _free, _write_jsonl_line, refuse_rerun

    s = sft_settings(quick, epochs, **({} if lr is None else {"lr": lr}))
    out = out_dir(root, quick, tree) / label
    if skip_done and (out / "train.json").exists():
        sys.stderr.write(f"{label}: finished already (train.json); skipped\n")
        return 0
    why = refuse_rerun(out, "train.json", SFT_TRACES)
    if why:
        sys.exit(why)
    if not rows:
        sys.exit(f"{label}: no rows to train on")
    _quiet_hf()
    device = get_device(device_name)
    determinism = set_determinism(device)
    model_id = MODELS[quick]
    adapter = start_adapter(root, quick)
    (_, _, digest), = check_chain(model_id, [adapter])
    why = start_refusal(digest, quick)
    if why:
        sys.exit(f"refused: {adapter}: {why}")
    enc = encode_rows(rows)
    if max(enc.lengths) > s.token_budget:
        sys.exit(f"token budget {s.token_budget} < the longest row ({max(enc.lengths)})")
    steps = T.plan_steps(len(rows), seed, s.epochs, s.batch_rows)
    warm = T.warmup_steps(len(steps), s.warmup_ratio)
    progress.status(f"loading {model_id} in fp32, merging the start, on "
                    f"{device_label(device)}")
    tok, lm, merged, matmul = load_chain(model_id, [adapter], device, torch.float32)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    wrapped = inject_lora(lm, ATTENTION_MLP, rank=s.rank, alpha=s.alpha,
                          generator=torch.Generator().manual_seed(seed))
    init_sha = T.tensors_sha256({k: v for k, v in adapter_state(wrapped).items()
                                 if k.endswith(".A")})
    opt = torch.optim.AdamW(trainable_parameters(lm), lr=s.lr, betas=s.betas, eps=s.eps,
                            weight_decay=s.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: T.lr_multiplier(k, warm, len(steps)))
    fam = per_family_start(rows)
    kinds = kind_start_counts(rows)
    pre, turns = oracle_turns_used(rows)

    rep = Report(f"tinytools {title} ({label})" + (" --quick" if quick else ""),
                 out=out_capture or root / "outputs" / f"ep-sft-{label}.txt")
    rep.header()
    rep.section("Settings (fixed before the run)")
    rep.kv("run", label)
    rep.kv("arm", f"{ARM_NAMES.get(arm, arm)}, budget {budget}")
    for k, v in source.items():
        rep.kv(f"  {k}", v, wrap=True)
    rep.kv("rows", f"{len(rows):,}")
    rep.kv("tokens, tokens trained", f"{sum(enc.lengths):,}, {sum(enc.scored):,}")
    rep.kv("oracle turns as context", f"{pre} of {turns} assistant turns ("
           + (f"{100 * pre / turns:.1f}%" if turns else "-") + "), prefilled, masked",
           wrap=True)
    rep.kv("epochs, rows a step", f"{s.epochs}, {s.batch_rows}")
    rep.kv("optimizer steps", f"{len(steps)}, warmup {warm}")
    rep.kv("optimizer", f"AdamW lr {s.lr:g} cosine, betas {s.betas[0]:g}/"
           f"{s.betas[1]:g}, wd {s.weight_decay:g}", wrap=True)
    rep.kv("new LoRA", f"r{s.rank}, alpha {s.alpha:g}, every layer, fp32; A init "
           f"{init_sha[:16]}", wrap=True)
    rep.kv("scored tokens", "assistant turns only; prompt, tool results, user replies "
           "and prefilled turns masked", wrap=True)
    rep.kv("start", f"{model_id} + {adapter.parent.name} (sha256 {digest[:12]}), fp32, "
           "merged on the CPU", wrap=True)
    rep.kv("device, matmuls", f"{device.type}, {matmul}")
    rep.kv("determinism", determinism, wrap=True)
    rep.blank()
    rep.table(["family", *G.STARTS, "all"],
              [[f, *[fam[(f, x)] for x in G.STARTS], sum(fam[(f, x)] for x in G.STARTS)]
               for f in C.FAMILIES])
    rep.note("Rows per family and start state.", wrap=True)

    out.mkdir(parents=True, exist_ok=True)
    on_step = progress.training(label, len(steps))
    t0 = time.perf_counter()
    losses, note = [], ""
    restore = (torch.are_deterministic_algorithms_enabled(),
               torch.is_deterministic_algorithms_warn_only_enabled())
    lm.train()
    try:
        with open(out / ".losses.jsonl.tmp", "w", encoding="utf-8") as log:
            for k, st in enumerate(steps):
                mbs = T.micro_batches(st.rows, enc.lengths, s.token_budget)
                n_scored = sum(enc.scored[i] for i in st.rows)
                total, why = T.accumulate_or_relax(lm, opt, enc, mbs, n_scored, pad, device,
                                                   f"step {k + 1}")
                note = note or why
                lr_now = opt.param_groups[0]["lr"]
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                losses.append(total / n_scored)
                _write_jsonl_line(log, {"step": k + 1, "epoch": st.epoch, "loss": losses[-1],
                                        "lr": lr_now, "rows": len(st.rows),
                                        "scored": n_scored})
                on_step(k, losses[-1])
    finally:
        torch.use_deterministic_algorithms(restore[0], warn_only=restore[1])
    (out / ".losses.jsonl.tmp").replace(out / "losses.jsonl")
    state = adapter_state(wrapped)
    meta = {"base_model": model_id, "kind": "epsft", "arm": arm, "seed": str(seed),
            "budget": budget, "rows": str(len(rows)), "label": label,
            "rank": str(s.rank), "alpha": str(s.alpha), "targets": ",".join(ATTENTION_MLP),
            "start": digest, "epochs": str(s.epochs)}
    save_adapter(out / ".adapter.safetensors.tmp", state, meta)
    (out / ".adapter.safetensors.tmp").replace(out / "adapter.safetensors")
    seconds = time.perf_counter() - t0
    rep.section("Training")
    show = sorted({0, 1, len(losses) - 1}) if len(losses) > 3 else list(range(len(losses)))
    rep.table(["step", "loss"], [[i + 1, f"{losses[i]:.4f}"] for i in show])
    if note:
        rep.kv("determinism note", note, wrap=True)
    rep.kv("run directory", "/".join(out.parts[out.parts.index("outputs"):]), wrap=True)
    rep.kv("wall", f"{seconds / 60:.1f} min")
    T.write_json(out / "train.json", {
        "label": label, "arm": arm, "seed": seed, "budget": budget, "quick": quick,
        "source": source, "settings": {k: (list(v) if isinstance(v, tuple) else v)
                                       for k, v in asdict(s).items()},
        "rows": len(rows), "rows_by": {f"{f}|{x}": n for (f, x), n in sorted(fam.items())},
        "rows_by_kind": {f"{k}|{x}": n for (k, x), n in sorted(kinds.items())},
        "tokens": sum(enc.lengths), "scored": sum(enc.scored), "steps": len(steps),
        "warmup": warm, "oracle_turns": [pre, turns], "init_sha256": init_sha,
        "adapter_sha256": T.tensors_sha256(state), "start_sha256": digest,
        "losses": losses, "seconds": seconds, "note": note, "device": device.type,
        "rows_sha256": hashlib.sha256(json.dumps([r["segments"] for r in rows])
                                      .encode()).hexdigest()[:16],
        "row_ids": [r["id"] for r in rows]})  # ep-report's gate-exclusion check (D20)
    rep.close()
    lm = opt = wrapped = None  # noqa: F841
    _free(device)
    return 0


def run_sft(root: Path, quick: bool, seed: int, arm: str, budget: str = "E", *,
            epochs: int = EPOCHS, device_name: str | None = None, tree: str = "epsft",
            skip_done: bool = False) -> int:
    """``ep-sft --arm ARM --seed N --budget B`` (module doc)."""
    if arm not in ARMS:
        sys.exit(f"--arm is one of {ARMS}")
    label = sft_label(arm, seed, quick, budget)
    if skip_done and (out_dir(root, quick, tree) / label / "train.json").exists():
        sys.stderr.write(f"{label}: finished already (train.json); skipped\n")
        return 0
    try:
        rows, src = arm_rows(root, quick, seed, arm, budget, tree=tree)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"refused: {e}")
    return train_rows(root, quick, rows, label, seed, arm, budget, src, epochs=epochs,
                      device_name=device_name, tree=tree, skip_done=skip_done)
