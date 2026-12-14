"""Post 10's scoring (``grpo-score``): a start, or an arm trained from it, on the held-out
sets, greedy; and the start's train-sample groups.

**Models.** ``--arm start``: the verified start (``rlstart.load_start``: SFT adapter and
embedding rows merged). ``--arm rl | control | sftsame``: the same start with the arm's
new LoRA merged on top (float32 sum, cast once: ``lora.merge_into``), the adapter checked
first **by its tensor digest** against the run's own record (run.json or train.json;
never by the file's sha256, which safetensors' metadata order makes unstable)
and its recorded start against the loaded start's digest.

**Sets** (``--sets test``): our test (1,000: 600 choose+fill, 200 tricky, 200
no tool fits), our one-tool test (1,000: fits plain / operation verb, doesn't fit
cross-domain / near miss) and BFCL eval (1,116 items, the dev slice out). ``--sets
dev`` (Milestone 1): our dev (200), one-tool dev (80) and BFCL's dev slice. All greedy,
512 new tokens, the batched engine; every reply's text, how it ended, its outcome
(post 9's checker; execution match decides "right") and, on our two sets, its strict
reward (:func:`grpo.reward`: a decline must end at ``<|im_end|>``).

**Groups** (``--groups``): the train-sample tasks of all five kinds (post 9's 500 and
the one-tool 200), 8 replies each at T = 1 (generation seed 0, per reply from the task
id and the sample number), each rewarded as GRPO rewards it: the mixed groups per kind
(the gate, r2c) and the reply lengths (Milestone 1's planning inputs).

Writes ``<run dir>/score-<sets>/`` (``ours.jsonl``, ``onetool.jsonl``, ``bfcl.jsonl``,
``groups.jsonl``, ``score.json`` last) and a capture. Quick mode scores 2 items per kind
(per sub-kind, per BFCL category).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import grpo as G
from . import onetool_tasks as ot
from . import train as T

SETS = ("test", "dev")
ARMS = ("start", "rl", "control", "sftsame")
GROUP_SAMPLES = 8
GROUP_SEED = 0
QUICK_LIMIT = 2
ONE_TOOL_SUBKINDS = (ot.PLAIN, ot.VERB, ot.CROSS, ot.NEAR)


def arm_label(start_name: str, arm: str, seed: int, ablation: str = "", tag: str = "") -> str:
    from .rlrun import run_label

    if arm == "start":
        return f"{start_name}-start-seed{seed}"
    return run_label(start_name, arm, seed, ablation) + (f"-{tag}" if tag else "")


def limit_by(items: list[dict], key, limit: int | None) -> list[dict]:
    """The first ``limit`` items of each ``key(item)`` value, in order (None: all). Pure."""
    if limit is None:
        return list(items)
    seen: dict = {}
    out = []
    for t in items:
        k = key(t)
        if seen.get(k, 0) < limit:
            out.append(t)
            seen[k] = seen.get(k, 0) + 1
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                   encoding="utf-8")
    tmp.replace(path)


def task_sets(root: Path, sets: str, quick: bool) -> dict[str, list[dict]]:
    """Our tasks for ``sets``: {"ours": [...], "onetool": [...]} (quick: 2 per kind)."""
    d = root / "data" / "tasks"
    ours_split = "test" if sets == "test" else "dev"
    lim = QUICK_LIMIT if quick else None
    ours = limit_by(read_jsonl(d / f"{ours_split}.jsonl"), lambda t: t["kind"], lim)
    one = limit_by(read_jsonl(d / f"onetool-{ours_split}.jsonl"), lambda t: t["subkind"], lim)
    return {"ours": ours, "onetool": one}


def group_tasks(root: Path, quick: bool) -> list[dict]:
    """The train-sample tasks of all five kinds (post 9's and the one-tool ones)."""
    d = root / "data" / "tasks"
    lim = QUICK_LIMIT if quick else None
    return (limit_by(read_jsonl(d / "train-sample.jsonl"), lambda t: t["kind"], lim)
            + limit_by(read_jsonl(d / "onetool-train-sample.jsonl"), lambda t: t["subkind"],
                       lim))


def bfcl_items(sets: str, quick: bool) -> dict[str, list]:
    from . import bfcl

    return {cat: bfcl.load_items(cat, QUICK_LIMIT if quick else None,
                                 "eval" if sets == "test" else "dev")
            for cat in bfcl.CATEGORIES}


# -- loading a model ---------------------------------------------------------------------------


def adapter_problems(record: dict, adapter_digest: str, start_digest: str,
                     meta: dict) -> list[str]:
    """An arm's adapter against its run's record: the tensor digest it recorded and the
    start it trained from (never the file's sha256). Pure."""
    out = []
    if record.get("adapter_sha256") != adapter_digest:
        out.append(f"its tensors' digest {adapter_digest[:16]} is not the recorded "
                   f"{str(record.get('adapter_sha256'))[:16]}")
    if record.get("start_tensor_digest") != start_digest:
        out.append("it was trained from another start")
    if meta.get("start_tensor_digest") != start_digest:
        out.append("its metadata names another start")
    return out


def load_arm(root: Path, quick: bool, start: str, seed: int, arm: str, run_dir: Path | None,
             device):
    """(tokenizer, model, lines to print, adapter digest or None)."""
    from .lora import load_adapter, merge_into
    from .rlstart import load_start, start_for

    loaded = load_start(start_for(root, start, seed, quick), device)
    lines = list(loaded.verified.lines())
    digest = None
    if arm != "start":
        rec_file = run_dir / ("train.json" if arm == "sftsame" else "run.json")
        if not rec_file.exists():
            sys.exit(f"{rec_file} is missing: the {arm} run has not finished")
        rec = json.loads(rec_file.read_text())
        state, meta = load_adapter(run_dir / "adapter.safetensors")
        digest = T.tensors_sha256(state)
        problems = adapter_problems(rec, digest, loaded.verified.tensor_digest, meta)
        if problems:
            sys.exit(f"{run_dir}: refused: " + "; ".join(problems))
        n = merge_into(loaded.model, state, float(meta["alpha"]) / int(meta["rank"]))
        lines.append((f"{arm} adapter (tensor digest)", f"{digest[:16]}... matches its "
                      f"record; {n} modules merged"))
    return loaded.tok, loaded.model, lines, digest


# -- scoring ---------------------------------------------------------------------------------


def score_tasks(tok, lm, items: list[dict], batch: int, label: str,
                max_new_tokens: int = 512) -> list[dict]:
    """Greedy replies to our tasks, each checked and rewarded (strict)."""
    from . import ours, progress
    from .checkers import check_reply
    from .engine import generate

    end_id = tok.convert_tokens_to_ids(G.END)
    run = generate(tok, lm, [t["id"] for t in items], [ours.prompt(tok, t) for t in items],
                   samples=1, temperature=0.0, seed=GROUP_SEED, batch_size=batch,
                   max_new_tokens=max_new_tokens, keep_ids=True,
                   on_done=progress.items(label, len(items)))
    out = []
    for t, g in zip(items, run.items, strict=True):
        text, ids, capped = g.texts[0], g.ids[0], g.capped[0]
        ended = G.ending(ids, capped, end_id)
        out.append({"id": t["id"], "kind": t["kind"], "subkind": t.get("subkind"),
                    "reply": text, "ended": ended, "tokens": g.new_tokens[0],
                    "capped": capped, "outcome": check_reply(text, t["reference"]).outcome,
                    "reward": G.reward(t, text, ended)})
    return out


def score_groups(tok, lm, items: list[dict], batch: int, max_new_tokens: int = 512) -> list[dict]:
    """8 replies at T = 1 per task, rewarded as GRPO rewards them (strict)."""
    from . import ours, progress
    from .engine import generate

    end_id = tok.convert_tokens_to_ids(G.END)
    run = generate(tok, lm, [t["id"] for t in items], [ours.prompt(tok, t) for t in items],
                   samples=GROUP_SAMPLES, temperature=1.0, seed=GROUP_SEED, batch_size=batch,
                   max_new_tokens=max_new_tokens, keep_ids=True,
                   on_done=progress.items(f"train-sample groups, {GROUP_SAMPLES} at T=1",
                                          len(items)))
    out = []
    for t, g in zip(items, run.items, strict=True):
        ends = [G.ending(i, c, end_id) for i, c in zip(g.ids, g.capped, strict=True)]
        out.append({"id": t["id"], "kind": t["kind"], "subkind": t.get("subkind"),
                    "texts": g.texts, "tokens": g.new_tokens, "ended": ends,
                    "capped": g.capped,
                    "rewards": [G.reward(t, x, e) for x, e in zip(g.texts, ends, strict=True)]})
    return out


def score_bfcl(tok, lm, items: dict[str, list], batch: int, setup: dict) -> list[dict]:
    from . import bfcl, progress

    records: list[dict] = []
    for cat, its in items.items():
        bfcl.score(tok, lm, its, samples=1, temperature=0.0, seed=GROUP_SEED, batch_size=batch,
                   on_item=progress.items(f"BFCL {cat}, greedy", len(its)), records=records,
                   setup=setup)
    return records


def group_summary(groups: list[dict]) -> dict[str, tuple[int, int]]:
    """Per kind (the step mix's five): (mixed groups, groups). Pure."""
    out = {k: [0, 0] for k in G.ALL_KINDS}
    for g in groups:
        out[g["kind"]][1] += 1
        out[g["kind"]][0] += max(g["rewards"]) != min(g["rewards"])
    return {k: (m, n) for k, (m, n) in out.items()}


def call_rate(rows: list[dict], kind: str) -> tuple[int, int]:
    """(replies with a ``<tool_call>`` tag, replies) among ``rows`` of ``kind``."""
    from .classify import TAG

    mine = [r for r in rows if r["kind"] == kind]
    return sum(TAG in r["reply"] for r in mine), len(mine)


def run_score(root: Path, quick: bool, start: str, seed: int, arm: str, sets: str,
              groups: bool, batch_size: int | None, *, tree: str = "grpo", ablation: str = "",
              tag: str = "", out_capture: Path | None = None, skip_done: bool = False) -> int:
    """``grpo-score`` (module doc)."""
    from . import engine, progress
    from .cli import _quiet_hf
    from .device import dtype_name, get_device, preferred_dtype, set_determinism
    from .report import Report
    from .rlrun import tree_capture, tree_dir

    if arm not in ARMS or sets not in SETS:
        sys.exit(f"--arm is one of {ARMS}; --sets one of {SETS}")
    start_name = f"quick-{start}" if quick else start
    label = arm_label(start_name, arm, seed, ablation, tag)
    run_dir = tree_dir(root, tree, quick) / label
    out = run_dir / f"score-{sets}"
    if (out / "score.json").exists():
        if skip_done:
            sys.stderr.write(f"{label}: scored already ({out.name}); skipped\n")
            return 0
        sys.exit(f"{out} already holds a finished scoring; move it aside to score again")
    _quiet_hf()
    device = get_device()
    determinism = set_determinism(device)
    batch = batch_size or engine.default_batch_size(device.type)
    progress.status(f"loading {label}")
    tok, lm, lines, digest = load_arm(root, quick, start, seed, arm, run_dir, device)
    setup = {"dtype": dtype_name(preferred_dtype(device)), "device": device.type,
             "engine": engine.ENGINE, "batch_size": batch}
    rep = Report(f"tinytools grpo-score ({label}, {sets})" + (" --quick" if quick else ""),
                 out=out_capture or tree_capture(root, tree, quick, "grpo-score",
                                                 f"{label}-{sets}"))
    rep.header()
    rep.section("Setup")
    for k, v in lines:
        rep.kv(k, v, wrap=True)
    rep.kv("decoding", f"greedy, {G.QUICK.max_new_tokens if quick else 512} new tokens "
           "(BFCL 512)" + (f"; groups {GROUP_SAMPLES} at T=1" if groups else ""), wrap=True)
    rep.kv("engine batch", batch)
    rep.kv("determinism", determinism, wrap=True)
    out.mkdir(parents=True, exist_ok=True)
    mnt = G.QUICK.max_new_tokens if quick else 512  # quick: a pipeline check (96)
    t0 = time.perf_counter()
    walls = {}
    mine = task_sets(root, sets, quick)
    for name, items in mine.items():
        t = time.perf_counter()
        rows = score_tasks(tok, lm, items, batch, f"{label}: {name} {sets}, greedy", mnt)
        write_jsonl(out / f"{name}.jsonl", rows)
        walls[name] = time.perf_counter() - t
    t = time.perf_counter()
    bf = score_bfcl(tok, lm, bfcl_items(sets, quick), batch, setup)
    write_jsonl(out / "bfcl.jsonl", bf)
    walls["bfcl"] = time.perf_counter() - t
    gs = None
    if groups:
        t = time.perf_counter()
        gs = score_groups(tok, lm, group_tasks(root, quick), batch, mnt)
        write_jsonl(out / "groups.jsonl", gs)
        walls["groups"] = time.perf_counter() - t
    wall = time.perf_counter() - t0
    rep.section("Scored")
    from .classify import is_right

    for name in mine:
        rows = read_jsonl(out / f"{name}.jsonl")
        rep.kv(f"{name}, right or declined", f"{sum(is_right(r['outcome']) for r in rows)} of "
               f"{len(rows)}")
        rep.kv(f"{name}, strict reward", f"{sum(r['reward'] for r in rows):g} of {len(rows)}")
    one = read_jsonl(out / "onetool.jsonl")
    rep.kv("one-tool calls where needed (c+)", "{} of {}".format(*call_rate(one, ot.FITS)))
    rep.kv("one-tool calls where not (c-)", "{} of {}".format(*call_rate(one, ot.NOT_FIT)))
    rep.kv("BFCL, right", f"{sum(is_right(r['outcome']) for r in bf)} of {len(bf)}")
    if gs is not None:
        for k, (m, n) in group_summary(gs).items():
            rep.kv(f"groups mixed: {k[:20]}", f"{m} of {n}")
    for k, v in walls.items():
        rep.kv(f"wall: {k}", f"{v / 60:.1f} min")
    T.write_json(out / "score.json", {
        "label": label, "arm": arm, "seed": seed, "start": start_name, "sets": sets,
        "adapter_tensor_digest": digest, "check": dict(lines), "groups": groups,
        "walls": walls, "wall_s": wall, **setup, "quick": quick})
    rep.close()
    lm = None  # noqa: F841 - free the model
    from .rlrun import _free

    _free(device)
    return 0
