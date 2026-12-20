"""Post 11's scorings (plan §3f): ``tinytools ep-score``.

**What is scored.** Every scored test episode starts **from the request** (R) and is
greedy (one episode per task), for every arm and the start (§3f v0.5):

- **trained chains on new records** (primary 2): test's training kinds, F1-F5 and the
  twins (750), ID-keyed (:func:`idtasks.convert`, as the arms trained);
- **held-out workflows** (primary 1): H1-H4 (600), ID-keyed (D26 (a), decided 2026-12-11;
  :data:`HELDOUT_TOOLS`, :func:`idtasks.heldout_tasks`) in main and quick mode alike:
  H2-H4 keep their chains; H1 becomes H3's chain (search_documents + search_contacts ->
  share_document) on a workspace contact named in full, since a share needs the
  person's id, and keeps its task ids under :data:`idtasks.H1_LABEL`.

Beside them, descriptive, greedy **from L** (after the oracle's look-up): F5's test tasks
(ask and twin) and the injected training-family test tasks (§3f).

**Budget checkpoints** (``--budget E/4|E/2``) score held-out only (§3b), so in main mode
they wait on the same decision.

**Models.** The start and every arm load through the fp32 path ep-grpo trains on
(:func:`fp32start.load_chain`: the start, then SFT->RL's SFT adapter, then the arm's
adapter, merged on the CPU in float32): ``start``; ``rl``, ``control``, ``sftrl``, and the turn-cost follow-up's ``turnpen`` and
``turncap`` (their ``outputs/epgrpo/<arm>-seedN/``; E/4 and E/2 their
``adapter-step-NNN``); ``success``,
``unfiltered``, ``oracle`` (``outputs/epsft/<arm>-seedN[-E2|-E4]/``).

**Turns.** Every arm is scored with :data:`episodes.MAX_TURNS` (6), whatever cap it
trained with (turncap trains with 4).

Writes ``outputs/epscore/<label>/`` (``R.jsonl``, ``L.jsonl``: every episode's row with
its verdict's counts; ``score.json``) and the capture ``outputs/ep-score-<label>.txt``.
:func:`score_items` is also Milestone 1's G3 scorer (from R, G = 8 at T = 1, on gate
tasks).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from . import episodes as E
from . import eprun as R
from . import gates as G
from . import idtasks as IT
from . import workflows as wf

ARMS = ("start", "rl", "control", "sftrl", "success", "unfiltered", "oracle", "turnpen",
        "turncap")
GRPO_ARMS = ("rl", "control", "sftrl", "turnpen", "turncap")
FOLLOWUP_ARMS = ("turnpen", "turncap")  # the turn-cost follow-up's (epgrpo.FOLLOWUP_ARMS)
SFT_ARMS = ("success", "unfiltered", "oracle")
HELDOUT_TOOLS = "idkeyed"  # D26 (a): H1-H4 converted at load time, main and quick mode
QUICK_LIMIT = 1  # tasks per kind in quick mode
TRAINED, HELDOUT = "trained", "heldout"
SEED = 0  # turn seeds of scored episodes (greedy reads none; G3's sampled ones do)


def score_label(arm: str, seed: int | None, quick: bool, budget: str = "E",
                tag: str = "") -> str:
    from .epsft import budget_tag

    core = "start" if arm == "start" else f"{arm}-seed{seed}{budget_tag(budget)}"
    return ("quick-" if quick else "") + core + (f"-{tag}" if tag else "")


def out_dir(root: Path, quick: bool, tree: str = "epscore") -> Path:
    return root / "outputs" / (f"{tree}-quick" if quick else tree)


# -- the test items (pure given the generator) ----------------------------------------------------


def limit_per_kind(items: list[dict], limit: int | None) -> list[dict]:
    """The first ``limit`` items of each kind, in id order (all with None). Pure."""
    if limit is None:
        return list(items)
    n: Counter = Counter()
    out = []
    for t in sorted(items, key=lambda t: t["id"]):
        if n[t["kind"]] < limit:
            n[t["kind"]] += 1
            out.append(t)
    return out


def trained_items(splits: dict, limit: int | None = None) -> list[dict]:
    """Test's training kinds, ID-keyed (primary 2's 750). Pure."""
    raw = [t for t in splits["test"] if t["kind"] in IT.KINDS]
    return [IT.convert(t, wf.DEFAULT_SEED) for t in limit_per_kind(raw, limit)]


def heldout_mode(quick: bool) -> str:
    """How H1-H4 are played: :data:`HELDOUT_TOOLS`, the same in main and quick mode
    (``quick`` is kept for callers). Pure."""
    return HELDOUT_TOOLS


def heldout_items(splits: dict, quick: bool, limit: int | None = None) -> list[dict]:
    """Test's H1-H4 converted to the ID-keyed tools (:func:`idtasks.heldout_tasks`), the
    first ``limit`` per kind. Pure."""
    raw = limit_per_kind([t for t in splits["test"] if t["held_out"]], limit)
    return IT.heldout_tasks(raw, wf.DEFAULT_SEED)


def l_items(trained: list[dict]) -> list[dict]:
    """The descriptive L set: F5's test tasks and the injected training-family ones.
    Pure."""
    return [t for t in trained if t["family"] == "F5" or t["inject"]]


HELDOUT_NOTE = "H1-H4 not scored in these runs."
PLAYED_NOTE = ("H1-H4 are played under the ID-keyed tools (D26 (a)): H1 is "
               + IT.H1_LABEL + ", H3's chain on a contact named in full.")


# -- scoring -------------------------------------------------------------------------------------


def verdict_counts(v: E.Verdict) -> dict:
    return {k: getattr(v, k) for k in ("questions", "calls", "failed_calls",
                                       "unnecessary_calls", "duplicate_changes",
                                       "assistant_turns", "looked_up", "right_state")}


def score_items(tok, lm, items: list[dict], start: str, *, samples: int, temperature: float,
                turn_tokens: int, batch: int, run_meta: dict, seed: int | str = SEED,
                label: str = "") -> tuple[list[dict], float]:
    """(rows, seconds): ``items`` from ``start`` (R: nothing prefilled; L, X: the oracle's
    turns, :func:`gates.start_texts`), ``samples`` each at ``temperature``; one row per
    episode (:func:`gaterun.episode_row` + family, set, injected, verdict counts,
    generated tokens)."""
    from . import progress
    from .gaterun import episode_row

    if not items:
        return [], 0.0
    smp = R.engine_sampler(lm, tok, temperature=temperature, turn_tokens=turn_tokens)

    def on_turn(turn, running):
        progress.status(f"  {label} {start}, turn {turn + 1}: {running} episodes running")
    ro = R.rollout(tok, smp, smp.stop, items, samples=samples, seed=seed, batch_size=batch,
                   turn_tokens=turn_tokens, max_turns=E.MAX_TURNS, on_turn=on_turn,
                   prefill=G.start_texts(start))
    rows = []
    for r in ro.runs:
        v = E.check(r.task, r.episode)
        rows.append(episode_row(r, v, "greedy" if temperature == 0 else "sampled", start,
                                run_meta) | {
            "family": r.task["family"], "set": HELDOUT if r.task["held_out"] else TRAINED,
            "inject": bool(r.task["inject"]), "error": r.task.get("error"),
            "verdict": verdict_counts(v),
            "generated_tokens": sum(len(s.ids) for s in r.segments if s.role == R.ASSISTANT)})
    return rows, ro.seconds


def arm_chain(root: Path, quick: bool, arm: str, seed: int | None, budget: str = "E",
              grpo_tree: str = "epgrpo", sft_tree: str = "epsft") -> tuple[list[Path], dict]:
    """(the adapters to merge after the base, in order; the arm's record) for an arm.
    Raises ``FileNotFoundError`` when a run is missing."""
    from . import epgrpo as P
    from .epsft import out_dir as sft_dir
    from .epsft import sft_label
    from .fp32start import start_adapter

    start = start_adapter(root, quick)
    if arm == "start":
        return [start], {}
    if arm in GRPO_ARMS:
        d = P.out_dir(root, quick, grpo_tree) / P.label_of(arm, seed, quick)
        if not (d / "run.json").exists():
            raise FileNotFoundError(f"{d} has no finished run")
        run = json.loads((d / "run.json").read_text())
        chain = [Path(m["path"]) for m in run["merged"]]
        if budget == "E":
            ad = d / "adapter.safetensors"
        else:
            from .epsft import steps_upto

            k = steps_upto(run["settings"]["steps"], budget)
            ad = d / f"adapter-step-{k:03d}.safetensors"
            if not ad.exists():
                raise FileNotFoundError(f"{ad} (the {budget} checkpoint) is missing")
        return [*chain, ad], run
    if arm in SFT_ARMS:
        d = sft_dir(root, quick, sft_tree) / sft_label(arm, seed, quick, budget)
        if not (d / "train.json").exists():
            raise FileNotFoundError(f"{d} has no finished run")
        return [start, d / "adapter.safetensors"], json.loads((d / "train.json").read_text())
    raise ValueError(f"no arm {arm!r}")


def run_score(root: Path, quick: bool, arm: str, seed: int | None, budget: str = "E", *,
              limit: int | None = None, batch_size: int | None = None,
              device_name: str | None = None, tree: str = "epscore",
              grpo_tree: str = "epgrpo", sft_tree: str = "epsft", tag: str = "",
              chain: list[Path] | None = None, out_capture: Path | None = None,
              skip_done: bool = False, with_l: bool = True) -> int:
    """``ep-score`` (module doc). ``chain``: score these adapters (after the base)
    instead of an arm's (Milestone 1's rehearsal runs)."""
    import torch

    from . import engine, progress
    from . import epgrpo as P
    from . import train as T
    from .cli import _quiet_hf
    from .device import device_label, get_device
    from .fp32start import MODELS, check_chain, load_chain
    from .report import Report

    if arm not in ARMS:
        sys.exit(f"--arm is one of {ARMS}")
    if arm != "start" and seed is None:
        sys.exit("--seed is needed for a trained arm")
    label = score_label(arm, seed, quick, budget, tag)
    out = out_dir(root, quick, tree) / label
    if skip_done and (out / "score.json").exists():
        sys.stderr.write(f"{label}: scored already (score.json); skipped\n")
        return 0
    limit = QUICK_LIMIT if (quick and limit is None) else limit
    model_id = MODELS[quick]
    try:
        paths, record = (chain, {}) if chain is not None else \
            arm_chain(root, quick, arm, seed, budget, grpo_tree, sft_tree)
        merged_check = check_chain(model_id, paths)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"refused: {e}")
    splits = wf.generate(wf.DEFAULT_SEED)
    trained = trained_items(splits, limit)
    held = heldout_items(splits, quick, limit)
    checkpoint = budget != "E"
    sets = {R_SET: ([] if checkpoint else trained) + held}
    if with_l and not checkpoint:
        sets[L_SET] = l_items(trained)
    s = P.QUICK if quick else P.MAIN
    _quiet_hf()
    device = get_device(device_name)
    batch = batch_size or engine.default_batch_size(device.type)
    progress.status(f"loading {model_id} in fp32, merging {len(paths)} adapter(s), on "
                    f"{device_label(device)}")
    tok, lm, merged, matmul = load_chain(model_id, paths, device, torch.float32)
    run_meta = {"model": model_id, "adapters": [m.sha256 for m in merged], "arm": arm,
                "seed": seed, "budget": budget, "question_rule": E.QUESTION_RULE,
                "turn_tokens": s.turn_tokens, "temperature": 0.0}
    out.mkdir(parents=True, exist_ok=True)
    secs = {}
    rows_by = {}
    for name, items in sets.items():
        start = G.R if name == R_SET else G.L
        progress.status(f"{label}: {len(items)} tasks from {start}, greedy")
        rows, secs[name] = score_items(tok, lm, items, start, samples=1, temperature=0.0,
                                       turn_tokens=s.turn_tokens, batch=batch,
                                       run_meta=run_meta, label=label)
        rows_by[name] = rows
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = Report(f"tinytools ep-score ({label})" + (" --quick" if quick else ""),
                 out=out_capture or root / "outputs" / f"ep-score-{label}.txt")
    rep.header()
    rep.section("Setup")
    rep.kv("arm", f"{arm}" + ("" if arm == "start" else f", seed {seed}, budget {budget}"))
    for i, m in enumerate(merged):
        rep.kv("merged" if i == 0 else "then merged", f"{Path(m.path).parent.name}/"
               f"{Path(m.path).name}, sha256 {m.sha256[:12]}", wrap=True)
    rep.kv("device, matmuls", f"{device.type}, {matmul}")
    rep.kv("decoding", f"greedy, one episode per task, {s.turn_tokens} tokens a turn")
    if arm in FOLLOWUP_ARMS:
        st = record.get("settings", {})
        rep.kv("turn cap", f"{E.MAX_TURNS} turns (episodes.MAX_TURNS), as every arm; "
               f"trained with {st.get('max_turns')}", wrap=True)
        if st.get("question_penalty"):
            rep.kv("trained with", f"a penalty of {st['question_penalty']:g} per unneeded "
                   "question on F1-F4", wrap=True)
    rep.kv("sets", f"from R: {len(sets[R_SET])} tasks" + (
        f"; from L (descriptive): {len(sets[L_SET])}" if L_SET in sets else ""), wrap=True)
    if limit is not None:
        rep.kv("limit", f"the first {limit} task(s) per kind")
    if not held:
        rep.note(HELDOUT_NOTE, wrap=True)
    else:
        rep.note(PLAYED_NOTE, wrap=True)
    rep.section("Success per kind")
    tab = []
    for name, rows in rows_by.items():
        by = Counter()
        for r in rows:
            by[(r["kind"], "n")] += 1
            by[(r["kind"], "s")] += r["success"]
        for k in sorted({r["kind"] for r in rows}):
            tab.append([k, "R" if name == R_SET else "L", by[(k, "s")], by[(k, "n")]])
    rep.table(["kind", "from", "success", "tasks"], tab)
    T.write_json(out / "score.json", {
        "label": label, "arm": arm, "seed": seed, "budget": budget, "quick": quick,
        "model": model_id, "merged": [asdict(m) for m in merged],
        "chain_sha256": [d for _, _, d in merged_check], "limit": limit,
        "heldout_mode": heldout_mode(quick), "device": device.type, "seconds": secs,
        "max_turns": E.MAX_TURNS,
        "generated_tokens": {k: sum(r["generated_tokens"] for r in v)
                             for k, v in rows_by.items()},
        "tasks": {k: len(v) for k, v in rows_by.items()}})
    rep.kv("wall", ", ".join(f"{k} {v:.0f} s" for k, v in secs.items()))
    rep.close()
    lm = None  # noqa: F841
    from .rlrun import _free

    _free(device)
    return 0


R_SET, L_SET = "R", "L"
