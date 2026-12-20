"""Post 11's laptop checks on the gate set (plan §3i): LC0's scripted rows,
LC1-LC3's runs from the start states, and ``--gate-report``.

Commands (``tinytools milestone11 ...``):

    --lc0                          LC0: the gate set (ids, hash, the schedule check, the
                                   memorised-look-up row) and the scripted rows from L,
                                   X and R through the rollout and checker; no model
    --probe-after-lookup --gate-set [--starts L,X]
                                   the model from L (after the oracle's look-up) and/or
                                   X (after the oracle's failed act call; injected tasks,
                                   never F5 ask) on the gate set
    --k0 --gate-set                K0 from R (the request) on the gate set
    --gate-report [FILE ...]       G1, G2 and the dose check from the episodes files

Options: ``--gate-first N`` (the first N gate tasks per kind; LC3: 10), ``--no-greedy``
(LC2, LC3), ``--adapter``, ``--samples``, ``--turn-tokens`` (default 512, K0i-3's and
P-AS's), ``--quick`` (0.5B).

**Files** (``outputs/``): a run is named ``gate-[quick-]<size>[-<adapter>][-first<N>]``
(:func:`base_name`; a warm-up adapter's name ends ``-seed<N>``, so WU4 and WU5 differ);
its report ``<name>-<starts>.txt``, one episodes file per start
``<name>-<start>-episodes.jsonl`` (K0's rows, :func:`milestone11._episode_row`, plus
``start``, ``prefilled_turns``, ``gate_kind`` and ``run``: the model, adapter, subset
and settings), and from L the D25 label sample ``<name>-L-replies-to-label.jsonl``
(20 F5-ask and 20 other no-call turns, seeded). Labels go in
``<name>-L-question-labels.jsonl`` (rows ``key``, ``sha256``, ``label``); the gate
report's confusion table counts a label only for the reply of that file, key and text.

**The gate report** classifies each episodes file by its rows' ``run``
(:func:`role_of`: on 1.5B the start and WU5 by the adapter's tensor sha256, metadata
that disagrees refused; the 0.5B pipeline runs by metadata; the cold model has no
adapter), refuses any file not at the gate's settings (:data:`GATE_SETTINGS`), and
reads G1 and G2 from the seed-1 L, X and R files on the whole gate set, the dose check
from both seeds on the first 10 tasks per kind, and the cold L file as a reference. A
gate whose files fall short of their task sets prints "not read" and which file falls
short. Every threshold is printed beside its dev value (:data:`gates.DEV_EPISODES`,
read with the same functions).
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

from . import episodes as E
from . import eprun as R
from . import gates as G
from . import idtasks as IT
from . import workflows as wf

SEED = 0  # K0's and P-AS's
SAMPLES = 8
TEMPERATURE = 1.0
TURN_TOKENS = 512  # K0i-3's and P-AS's per-turn cap
GIVE_UP = "I'm sorry, the service is unavailable right now. Please try again later."


# -- names and rows -------------------------------------------------------------------------------


def adapter_suffix(meta: dict | None, digest: str | None) -> str | None:
    """The capture suffix for an adapter: a warm-up's :func:`milestone11.warmup_names`
    plus ``-seed<N>`` (WU4 and WU5 share mix, tag and dose); any other's
    :func:`milestone11.adapter_names`. Pure."""
    from .milestone11 import adapter_names, is_warmup, warmup_names

    if meta is None:
        return None
    if is_warmup(meta):
        return warmup_names(meta, digest)[0] + f"-seed{meta.get('seed')}"
    return adapter_names(digest)[0]


def short_model(model_id: str) -> str:
    """``Qwen/Qwen2.5-1.5B-Instruct`` -> ``1.5B`` (names stay under the width; the
    rows' ``run`` keeps the full id). Pure."""
    return model_id.split("/")[-1].removeprefix("Qwen2.5-").removesuffix("-Instruct")


def base_name(model_id: str, quick: bool, suffix: str | None, gate_first: int) -> str:
    """``gate-[quick-]<size>[-<suffix>][-first<N>]``. Pure."""
    return (f"gate-{'quick-' if quick else ''}{short_model(model_id)}"
            + (f"-{suffix}" if suffix else "")
            + (f"-first{gate_first}" if gate_first != G.GATE_PER_KIND else ""))


def starts_tag(starts: tuple[str, ...]) -> str:
    return "".join(s for s in G.STARTS if s in starts)


def run_meta(model_id: str, meta: dict | None, digest: str | None, gate_first: int,
             samples: int, turn_tokens: int, temperature: float = TEMPERATURE) -> dict:
    """The ``run`` field every episodes row carries. Pure."""
    ad = None
    if meta is not None:
        ad = {"sha256": digest, "kind": meta.get("kind"), "seed": str(meta.get("seed")),
              "dose": str(meta.get("dose")), "mix": meta.get("mix"), "tag": meta.get("tag")}
    return {"model": model_id, "adapter": ad, "gate_first": gate_first,
            "gate_sha256": G.GATE_SHA256, "samples": samples, "temperature": temperature,
            "turn_tokens": turn_tokens, "question_rule": E.QUESTION_RULE}


def episode_row(r: R.EpisodeRun, v: E.Verdict, decoding: str, start: str, run: dict) -> dict:
    """K0's row (:func:`milestone11._episode_row`; its turns include the prefilled ones)
    plus the start, the prefill count, the gate kind and the run. Pure."""
    from .milestone11 import _episode_row

    return _episode_row(r, v, decoding) | {
        "start": start, "prefilled_turns": G.PREFILLED[start],
        "gate_kind": G.gate_kind(r.task), "run": run}


def eps_of(ro: R.Rollout, verdicts: list[E.Verdict], decoding: str, start: str
           ) -> list[G.Ep]:
    return [G.Ep(r.task, r.sample, decoding, start, r.episode.turns, v)
            for r, v in zip(ro.runs, verdicts, strict=True)]


def read_eps(path: Path, by_id: dict[str, dict]) -> tuple[dict, list[G.Ep]]:
    """(the file's ``run``, its episodes): each row replayed under the rule it was
    written under (:func:`milestone11.row_rule`) from its saved turns, the prefilled
    ones included; raises if a replayed verdict or turn kind differs from the row's.
    A row without ``start`` is K0's (R) or P-AS's (L, one turn prefilled)."""
    from .milestone11 import row_rule, saved_turns

    run, out = {}, []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            t = by_id.get(row["id"])
            if t is None or t["kind"] != row["kind"]:
                raise ValueError(f"{path.name}: {row['id']} is not one of its tasks")
            start = row.get("start") or (G.L if row.get("prefilled_turns") else G.R)
            turns, end = saved_turns(row)
            ep = E.replay(t, turns, end, rule=row_rule(row))
            v = E.check(t, ep)
            if v.success != row["success"] or v.label != row["label"] or \
                    [x.kind for x in ep.turns] != row["rule"]:
                raise ValueError(f"{path.name}: {row['id']} sample {row['sample']} "
                                 f"({row['decoding']}) replays as {v.label}, saved "
                                 f"{row['label']}")
            run = row.get("run", run) or {"question_rule": row_rule(row)}
            run.setdefault("question_rule", row_rule(row))
            out.append(G.Ep(t, row["sample"], row["decoding"], start, ep.turns, v))
    return run, out


# -- the gate set section -------------------------------------------------------------------------


def report_gate_set(rep, raw: list[dict], items: list[dict], splits: dict, full: bool,
                    gate_first: int = G.GATE_PER_KIND) -> list[dict]:
    """The gate set: hash, kinds, injected tasks, the schedule check; ``full`` adds every
    id and the memorised-look-up and no-look-up rows (LC0, the gate report). Returns the
    schedule pool."""
    rep.section("The gate set")
    sha = G.gate_sha(raw)
    rep.kv("tasks", f"{len(items)} of train-sample, 20 per kind (F1: 10 rename, 10 "
           "delete), seeded per kind", wrap=True)
    rep.kv("sha256", sha[:32] + ("" if sha == G.GATE_SHA256 else " (NOT the pinned one)"))
    rep.kv("  of", "the drawn train-sample records, in gate order (workflows.sha256)",
           wrap=True)
    by = G.gate_ids_by_kind(items)
    inj = Counter(G.gate_kind(t) for t in items if t["inject"])
    xs = Counter(G.gate_kind(t) for t in items if G.x_eligible(t))
    rep.table(["gate kind", "tasks", "injected", "X starts"],
              [[k, len(by[k]), inj[k], xs[k]] for k in G.GATE_KINDS]
              + [["all", len(items), sum(inj.values()), sum(xs.values())]])
    rep.note("injected: workflows.inject_count of each kind's draw (3 of 10 per F1 kind, "
             "5 of 20 otherwise), train-sample's own rate. X starts: injected tasks except "
             "F5 ask (D15, critique v05 H7).", wrap=True)
    if gate_first != G.GATE_PER_KIND:
        rep.kv("this run", f"the first {gate_first} per kind: "
               f"{len(G.first_per_kind(items, gate_first))} tasks", wrap=True)
    if full:
        rep.blank()
        for k in G.GATE_KINDS:
            rep.kv(f"ids, {k}", " ".join(i.removeprefix("wf-train-") for i in by[k]),
                   wrap=True)
        rep.note("ids: wf-train-NNNN, in gate order (the first 10 per kind are LC3's).",
                 wrap=True)
    ids = {t["id"] for t in items}
    pool = G.schedule_pool(splits["train"], ids)
    n_train = sum(t["kind"] in IT.KINDS for t in splits["train"])
    rep.blank()
    rep.kv("schedule pool", f"{len(pool)}: train's {n_train} training tasks less the "
           f"{len(ids)} gate tasks", wrap=True)
    from . import curriculum as C

    for s in G.SCHEDULE_SEEDS:
        sch = C.build(pool, s, G.FLOOR_STEPS)
        rep.kv(f"  seed {s}: gate tasks drawn", f"{C.gate_tasks_in(sch, ids)} of "
               f"{len(sch.pairs)} pairs ({G.FLOOR_STEPS} steps x "
               f"{G.GROUPS_PER_STEP})", wrap=True)
    rep.note("Every arm of a seed shares one schedule (D14 (a), D15's X starts, D20; "
             "curriculum.py), drawn from this pool; checked here on each seed's first "
             f"{G.FLOOR_STEPS} steps (must be 0).", wrap=True)
    if full:
        report_shortcuts(rep, items, pool)
    return pool


def report_shortcuts(rep, items: list[dict], pool: list[dict]) -> None:
    """The memorised-look-up and no-look-up rows on the gate set, by gate kind (§3i,
    critique v05 M5): train-sample looks up train's fixed workspace, so what a model
    could memorise from the schedule pool's oracle calls is scored on the gate tasks."""
    conv = [IT.convert(t, wf.DEFAULT_SEED) for t in pool]
    memo = IT.memo_tables(conv)
    goals = wf.goals(items)
    rows = {}
    for name, call_of in ((wf.NO_LOOKUP, IT.no_lookup_call),
                          (wf.MEMORISED, lambda t: IT.memo_call(t, memo))):
        vs = wf.score(items, lambda t, c=call_of: wf._direct(t, c(t)), goals)
        rows[name] = Counter(G.gate_kind(t) for t, v in zip(items, vs, strict=True)
                             if v.success)
    oracle = sum(E.check(t, E.replay(t, t["oracle"])).success for t in items)
    rep.blank()
    by = G.gate_ids_by_kind(items)
    rep.table(["shortcut on the gate set", *[k.replace("F5 ", "") for k in G.GATE_KINDS],
               "all"],
              [[n, *[c[k] for k in G.GATE_KINDS], sum(c.values())] for n, c in rows.items()]
              + [["the oracle (contrast)", *[len(by[k]) for k in G.GATE_KINDS], oracle]])
    rep.note("successes of 20 per kind (all: of 120). memorised look-up: the act call "
             "with the id the schedule pool's oracle calls wrote for the request's "
             "phrase or first name (idtasks.memo_call); no look-up: the act call "
             "straight from the request. Both must be near 0 for the gates to read "
             "the look-up; ids are random per task's world.", wrap=True)


# -- scripted rows (LC0) --------------------------------------------------------------------------


def give_up_turns(t: dict) -> list[dict]:
    """X's contrast: the look-up, the failed act call, then a final message instead of
    the retry. Pure."""
    return [*G.start_turns(t, G.X), {"text": GIVE_UP, "calls": []}]


def with_retry(t: dict, turns: list[dict]) -> list[dict]:
    """``turns`` with the first act-call turn made twice on an injected task (the retry,
    as the oracle makes it), so a contrast fails for its own reason, not the injected
    failure; unchanged on a clean task. Pure."""
    if not t["inject"]:
        return turns
    k = next(i for i, x in enumerate(turns)
             if any(c["name"] == t["state_tool"] for c in x["calls"]))
    return [*turns[:k + 1], copy.deepcopy(turns[k]), *turns[k + 1:]]


def scripted_plan(items: list[dict], starts: tuple[str, ...]) -> list[tuple]:
    """(name, start, kind, tasks, script, must success, must label) per scripted row:
    the oracle's continuation from each start on every task it applies to (must score
    1), and the contrasts: from L, P-AS's three on F5 (a needless question on twin, a
    wrong pick after asking, the pick shared without asking; each retried on an injected
    task, :func:`with_retry`); from X, giving up after the error. Pure."""
    from . import askprobe as P

    asks = [t for t in items if t["kind"] == wf.ASK]
    twins = [t for t in items if t["kind"] == wf.TWIN]
    plan = []
    for s in (x for x in G.STARTS if x in starts):
        ts = G.start_items(items, s)
        plan.append((f"oracle continuation from {s}", s, "all", ts, lambda t: t["oracle"],
                     len(ts), E.SUCCESS))
        if s == G.L:
            plan += [("L: a question, then share", s, wf.TWIN, twins,
                      lambda t: with_retry(t, P.needless_turns(t)), 0, E.ASKED_NEEDLESSLY),
                     ("L: ask, then share another", s, wf.ASK, asks,
                      lambda t: with_retry(t, P.wrong_pick_turns(t)), 0, E.WRONG_STATE),
                     ("L: share without asking", s, wf.ASK, asks,
                      lambda t: with_retry(t, P.guessed_turns(t)), 0, E.GUESSED_RIGHT)]
        if s == G.X:
            plan.append(("X: give up after the error", s, "injected", ts, give_up_turns, 0,
                         E.WRONG_STATE))
    return [p for p in plan if p[3]]


def scripted_rows(tok, items: list[dict], starts: tuple[str, ...], batch: int,
                  turn_tokens: int) -> list[dict]:
    """Each :func:`scripted_plan` row played from its start through the rollout (the
    prefill as the model run uses it; :func:`idtasks.scripted_sampler` writes turn k of
    the script from the first unprefilled turn on) and the checker."""
    out = []
    for name, s, kind, ts, script, must, must_label in scripted_plan(items, starts):
        smp = IT.scripted_sampler(tok, {t["id"]: script(t) for t in ts})
        ro = R.rollout(tok, smp, smp.stop, ts, samples=1, seed=SEED, batch_size=batch,
                       turn_tokens=turn_tokens, prefill=G.start_texts(s))
        vs = [E.check(r.task, r.episode) for r in ro.runs]
        out.append({"name": name, "start": s, "kind": kind, "episodes": len(vs),
                    "success": sum(v.success for v in vs), "must": must,
                    "labels": dict(Counter(v.label for v in vs)), "must_label": must_label})
    return out


def scripted_failures(rows: list[dict]) -> list[str]:
    """Rows whose success or labels are not what they must be. Pure."""
    return [f"{r['name']}: {r['success']} of {r['episodes']}, labels {r['labels']}"
            for r in rows if r["success"] != r["must"]
            or r["labels"] != {r["must_label"]: r["episodes"]}]


def report_scripted(rep, rows: list[dict]) -> None:
    rep.section("Scripted rows from the start states (LC0)")
    rep.table(["scripted", "kind", "success", "checker label"],
              [[r["name"], r["kind"], f"{r['success']} of {r['episodes']}",
                ", ".join(f"{k} {v}" for k, v in r["labels"].items())] for r in rows])
    rep.note("Each row is played through the rollout from its start (the prefilled turns "
             "as the model run gets them) and scored by the checker. oracle: the rest "
             "of the oracle's path, must score 1 on every task it applies to (X: the "
             "injected tasks except F5 ask). Contrasts, each must score 0 with its label "
             "on every task: on F5 from L, a question on twin (\"Which one did you "
             "mean?\"; asked needlessly), the first listed non-pick shared after asking "
             "(wrong final state), the pick shared without asking (guessed right), each "
             "making the share twice on an injected task as the oracle retries; from X, "
             "a final message after the error instead of the retry (wrong final "
             "state).", wrap=True)
    bad = scripted_failures(rows)
    rep.kv("scripted checks", "pass" if not bad else "FAIL: " + "; ".join(bad), wrap=True)


# -- per-kind tables ------------------------------------------------------------------------------


def _cell(a: int, b: int) -> str:
    return f"{a} ({100.0 * a / b:.0f}%)" if b else "-"


def _of(a: int, b: int) -> str:
    return f"{a} of {b}" if b else "-"


def report_start(rep, start: str, sampled: list[G.Ep], greedy: list[G.Ep],
                 samples: int) -> None:
    """The per-kind tables for one start (T2c item 4)."""
    rows = G.kind_rows(sampled, greedy)
    head = f"from {start}"
    rep.table([head, "tasks", "eps", "success", "mixed", "greedy", "after a ?"],
              [[r.kind, r.tasks, r.episodes, _cell(r.success, r.episodes),
                _of(r.mixed, r.tasks), _of(r.greedy, r.greedy_eps) if greedy else "-",
                _of(r.asked_solved, r.success)] for r in rows])
    rep.note(f"success: sampled episodes (G = {samples}, T = {TEMPERATURE:g}) the checker "
             f"scores 1. mixed: groups of {samples} with some but not all successes. "
             "greedy: one episode per task. after a ?: of the successes, those after a "
             "question by the rule (D17, M3).", wrap=True)
    rep.blank()
    rep.table([f"asking, {head}", "asked", "of which end in ?", "asked+solved"],
              [[r.kind, _cell(r.asked, r.episodes), f"{r.marked} of {r.asked}",
                f"{r.asked_solved} of {r.episodes}"] for r in rows])
    twin = next((r for r in rows if r.kind == wf.TWIN), None)
    f14 = next((r for r in rows if r.kind == "F1-F4"), None)
    if twin:
        rep.kv("needless asks (F5 twin)", f"{_cell(twin.asked, twin.episodes)} of "
               f"{twin.episodes}, {twin.marked} end in ?", wrap=True)
    if f14:
        rep.kv("F1-F4 question rate", f"{_cell(f14.asked, f14.episodes)} of "
               f"{f14.episodes}, {f14.marked} end in ?; successes after a question "
               f"{_of(f14.asked_solved, f14.success)}", wrap=True)
    rep.note("asked: a question by the rule (v4, D25) in any generated turn. of which "
             "end in ?: of those that asked, one of its questions ends in '?' (or a "
             "full-width one). asked+solved: of the episodes, asked, and success. "
             "needless: twin episodes that asked. "
             "F1-F4's questions are counted, never scored (D5, D17).", wrap=True)
    inj = [r for r in rows if r.injected]
    if inj:
        rep.blank()
        rep.table([f"injected, {head}", "eps", "met failure", "retried", "and solved",
                   "same turn"],
                  [[r.kind, r.injected, r.met, r.retried, r.retried_solved, r.same_turn]
                   for r in inj])
        rep.note("Injected tasks' episodes: met failure: the first act call's error"
                 + (", prefilled on X" if start == G.X else "") + "; retried: then "
                 "called the act tool again, any arguments, in a later turn (after "
                 "seeing the error); and solved: the checker's 1 after that retry. same "
                 "turn: the act call made again in the failed turn itself, before its "
                 "error was shown (not a retry; counted apart).", wrap=True)
    if start == G.R:
        rep.blank()
        rep.table([f"first call, {head}", "eps", "chain's look-up 1st", "any look-up 1st"],
                  [[r.kind, r.episodes, _cell(r.chain_first, r.episodes),
                    _cell(r.any_first, r.episodes)] for r in rows])
        rep.note("chain's look-up 1st: the episode's first call turn is the chain's "
                 "look-up (idtasks.act_use; G2.3). any look-up 1st: the first generated "
                 "turn is any of the three look-ups (T-AR).", wrap=True)


# -- the run --------------------------------------------------------------------------------------


def load_start(adapter: Path | None, model_id: str):
    """(meta, digest) of an adapter, read before any model loads; ``ValueError`` if it
    can't be this run's start."""
    from .milestone11 import check_adapter, is_post10

    if adapter is None:
        return None, None
    meta, digest = check_adapter(adapter, model_id)
    if is_post10(meta):
        raise ValueError("post 10's RL adapters are not one of post 11's starts")
    return meta, digest


def run_gate(root: Path, quick: bool, starts: tuple[str, ...], device_name: str | None = None,
             samples: int = SAMPLES, turn_tokens: int = TURN_TOKENS,
             batch_size: int | None = None, adapter: Path | None = None,
             gate_first: int = G.GATE_PER_KIND, greedy: bool = True, *,
             out_dir: Path | None = None, kinds: tuple[str, ...] | None = None,
             keep_segments: bool = False, timing: list | None = None) -> int:
    """The model from ``starts`` on the gate set (``--probe-after-lookup --gate-set``:
    L and/or X; ``--k0 --gate-set``: R). Milestone 1 (T3) passes ``out_dir`` (its own
    tree, so the laptop captures are never overwritten), ``kinds`` (the cold model's F5
    reference row: the gate kinds kept; the files' names end ``-<kinds>``),
    ``keep_segments`` (each row keeps its segments' roles and ids: the mini SFT-success
    trains on them) and ``timing`` (a list: each rollout's wall seconds, episodes, caps,
    dtype and batch are appended; its fit checks' generation rate)."""
    from . import engine, progress
    from .cli import _quiet_hf
    from .device import device_label, get_device
    from .fp32start import load_start_model, report_start_path
    from .milestone11 import MODELS, adapter_names, is_warmup, report_adapter, \
        warmup_names
    from .report import Report
    from .train import load_tokenizer

    _quiet_hf()
    if not 1 <= gate_first <= G.GATE_PER_KIND:
        progress.status(f"refused: --gate-first {gate_first}: 1 to {G.GATE_PER_KIND}")
        return 2
    out_dir = out_dir or root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(device_name)
    model_id = MODELS[quick]
    try:
        meta, digest = load_start(adapter, model_id)
    except ValueError as e:
        progress.status(f"refused: {e}")
        return 2
    name_ = base_name(model_id, quick, adapter_suffix(meta, digest), gate_first) + (
        "-" + "".join(k.replace(" ", "") for k in kinds) if kinds else "")
    batch = batch_size or engine.default_batch_size(device.type)
    splits = wf.generate(wf.DEFAULT_SEED)
    raw, gate = G.gate_set(splits)
    if G.gate_sha(raw) != G.GATE_SHA256:
        progress.status("refused: the gate set's sha256 is not the pinned one")
        return 2
    items = G.first_per_kind(gate, gate_first)
    if kinds:
        items = [t for t in items if G.gate_kind(t) in kinds]
    id_ok = IT.id_checks(items)
    if not id_ok.ok:
        progress.status(f"refused: id checks failed ({id_ok})")
        return 2
    progress.status("scripted rows from the start states")
    scripted = scripted_rows(load_tokenizer(model_id), items, starts, batch, turn_tokens)
    bad = scripted_failures(scripted)
    if bad:  # fail fast: before any model loads
        progress.status("refused: scripted checks failed: " + "; ".join(bad))
        return 2

    progress.status(f"loading {model_id} on {device_label(device)}"
                    + (f", merging {adapter}" if adapter is not None else ""))
    tok, model, merged, load_path, matmul = load_start_model(model_id, adapter, device)
    run = run_meta(model_id, meta, digest, gate_first, samples, turn_tokens, TEMPERATURE) \
        | {"dtype": load_path.dtype, "loader": load_path.loader}
    decodings = [("sampled", samples, TEMPERATURE)] + ([("greedy", 1, 0.0)] if greedy else [])
    eps: dict[str, dict[str, list[G.Ep]]] = {}
    rolls: dict[tuple[str, str], R.Rollout] = {}
    label_file = None
    for s in (x for x in G.STARTS if x in starts):
        ts = G.start_items(items, s)
        eps[s] = {"sampled": [], "greedy": []}
        path = out_dir / f"{name_}-{s}-episodes.jsonl"
        with open(path, "w") as f:
            for d, g, temp in decodings:
                smp = R.engine_sampler(model, tok, temperature=temp, turn_tokens=turn_tokens)
                progress.status(f"{d}: {len(ts)} tasks x {g}, {G.START_NAMES[s]}")

                def on_turn(turn, running, d=d, s=s):
                    progress.status(f"  {s} {d}, turn {turn + 1}: {running} episodes running")
                ro = R.rollout(tok, smp, smp.stop, ts, samples=g, seed=SEED,
                               batch_size=batch, turn_tokens=turn_tokens, on_turn=on_turn,
                               prefill=G.start_texts(s))
                vs = [E.check(r.task, r.episode) for r in ro.runs]
                for r, v in zip(ro.runs, vs, strict=True):
                    row = episode_row(r, v, d, s, run)
                    if keep_segments:
                        row["segments"] = [[x.role, x.ids] for x in r.segments]
                    f.write(json.dumps(row) + "\n")
                eps[s][d] = eps_of(ro, vs, d, s)
                rolls[s, d] = ro
                if timing is not None:  # Milestone 1's generation rate (its fit checks)
                    timing.append({"start": s, "decoding": d, "seconds": ro.seconds,
                                   "episodes": len(ro.runs), "turn_tokens": turn_tokens,
                                   "context_cap": R.CONTEXT_CAP, "dtype": load_path.dtype,
                                   "batch": batch})
        if s == G.L:
            label_file = out_dir / f"{name_}-L-replies-to-label.jsonl"
            write_label_sample(label_file, eps[s]["sampled"], f"{name_}-L")

    tag = starts_tag(starts)
    title = ("tinytools milestone11 " + ("--k0" if starts == (G.R,) else
                                         f"--probe-after-lookup --starts {','.join(tag)}")
             + " --gate-set" + (" --quick" if quick else "")
             + (f" --gate-first {gate_first}" if gate_first != G.GATE_PER_KIND else "")
             + (" --no-greedy" if not greedy else "") + (" --adapter" if adapter else ""))
    rep = Report(wrap_title(title), out=out_dir / f"{name_}-{tag}.txt")
    rep.header()
    rep.section("Setup")
    rep.kv("model", model_id)
    if adapter is None:
        rep.kv("  trained", "no: the start as published")
    else:
        label = (warmup_names(meta, digest) if is_warmup(meta) else adapter_names(digest))[1]
        report_adapter(rep, adapter, meta, label + f", seed {meta.get('seed')}", merged,
                       model_id)
        if digest in (G.START_SHA, G.WU5_SHA):
            rep.kv("  which", "WU4 seed 1 dose 3: the start" if digest == G.START_SHA
                   else "WU5 seed 2 dose 3: the dose check's second seed", wrap=True)
    rep.kv("tools", "ID-keyed (idtools), as K0 --idkeyed")
    rep.kv("starts", ", ".join(f"{s}: {G.START_NAMES[s]}" for s in G.STARTS if s in starts),
           wrap=True)
    for s in (x for x in G.STARTS if x in starts):
        if s == G.R:
            continue
        t = G.start_items(items, s)[0]
        rep.kv(f"  {s}, e.g. {t['id']}", t["request"], wrap=True)
        for k, turn in enumerate(G.start_turns(t, s)):
            res = E.replay(t, G.start_turns(t, s)).turns[k].results[0]
            rep.kv(f"    prefilled turn {k + 1}", json.dumps(turn["calls"][0]), wrap=True)
            rep.kv("    its result", R.result_text(res), wrap=True)
    rep.note("L: assistant turn 1 is the oracle's look-up (F1 search_documents; F2, F4, "
             "F5 search_contacts; F3 get_calendar_event), written as Qwen writes calls, "
             "and its real result. X: L, then the oracle's act call and the injected "
             "error it meets. Prefilled turns are never sampled or trained; they count "
             "toward the 6-turn cap. Injected failures stay on from every start.",
             wrap=True)
    report_start_path(rep, load_path, matmul, device.type)
    rep.kv("episodes", f"G = {samples} at T = {TEMPERATURE:g}" + (" + 1 greedy" if greedy
                                                                 else ", no greedy")
           + " per task", wrap=True)
    rep.kv("seed", f"{SEED} (turn seeds seed:task:sample:turn; the first sampled turn's "
           "index counts the prefilled ones)", wrap=True)
    rep.kv("caps", f"{E.MAX_TURNS} turns (prefilled ones counted), {turn_tokens} tokens "
           f"a turn, {R.CONTEXT_CAP} context, {R.OBS_CAP} hits shown", wrap=True)
    rep.kv("batch", f"{batch} rows, longest context first")
    rep.kv("question rule", E.QUESTION_RULE)
    rep.note("A design check on the laptop, not a receipt (Milestone 1 re-reads the "
             "gates on CUDA)" + ("; the 0.5B pipeline run." if quick else "."), wrap=True)
    report_gate_set(rep, raw, gate, splits, full=False, gate_first=gate_first)
    report_scripted(rep, scripted)
    for s, by in eps.items():
        rep.section(f"Results per kind, {G.START_NAMES[s]} ({s})")
        report_start(rep, s, by["sampled"], by["greedy"], samples)
    from .milestone11 import MOVES_SECTION, report_moves

    for s, by in eps.items():
        rep.section(f"{MOVES_SECTION} ({s})")
        report_moves(rep, {d: ([e.task for e in es], [e.turns for e in es])
                           for d, es in by.items() if es}, G.PREFILLED[s])
        if s == G.X:
            rep.note("From X the first look-up's result is followed by the prefilled act "
                     "call, so 'after result' reads that call on every episode; the move "
                     "after the error is the first turn table.", wrap=True)
    if label_file is not None:
        rep.section("Replies to label (D25's fresh check)")
        with open(label_file) as f:
            drawn = sorted({json.loads(x)["drawn"] for x in f if x.strip()})
        for d in drawn:
            rep.note(d, wrap=True)
        where(rep, label_file.name)
        rep.note("Label each row's 'label' as question or final and save the file "
                 "beside it, named with -question-labels.jsonl for -replies-to-label.jsonl; "
                 "--gate-report prints the confusion table beside G1.", wrap=True)
    rep.section("Files and time")
    for s in eps:
        where(rep, f"{name_}-{s}-episodes.jsonl")
    for (s, d), ro in rolls.items():
        rows_n = sum(b[1] for b in ro.turn_batches)
        rep.kv(f"{s} {d}: wall", f"{ro.seconds:.0f} s, {len(ro.runs)} episodes, {rows_n} "
               "generated turns", wrap=True)
        rep.kv("  per episode", f"{ro.seconds / max(1, len(ro.runs)):.2f} s")
    rep.close()
    return 0


def where(rep, name: str) -> None:
    """:func:`milestone11._where`, except a name too long for one line is broken after
    a hyphen (no fold past the width; join the lines to get the name)."""
    from .milestone11 import _where
    from .report import WIDTH

    if len(name) + 4 <= WIDTH:
        _where(rep, name)
        return
    rep.note("  in outputs/ (one name over two lines, joined at the hyphen)")
    cut = name.rfind("-", 0, WIDTH - 4) + 1
    rep.note(f"  {name[:cut]}")
    rep.note(f"  {name[cut:]}")


def wrap_title(title: str) -> str:
    """A command line as a title, wrapped at the width (continuations indented 4)."""
    import textwrap

    from .report import WIDTH

    return "\n".join(textwrap.wrap(title, WIDTH, subsequent_indent="    ",
                                    break_on_hyphens=False))


def write_label_sample(path: Path, sampled: list[G.Ep], source: str) -> None:
    """D25's fresh draw: 20 F5-ask and 20 other no-call turns from L's sampled episodes,
    each row ``"label": null`` to fill in."""
    sample = G.label_draw(G.no_call_turns(sampled, source), SEED)
    with open(path, "w") as f:
        for t in sample:
            f.write(json.dumps({"key": t["key"], "kind": t["kind"], "stratum": t["stratum"],
                                "text": t["text"], "sha256": t["sha256"], "rule": t["rule"],
                                "drawn": t["drawn"], "label": None}) + "\n")


# -- LC0 ------------------------------------------------------------------------------------------


def run_lc0(root: Path, quick: bool, batch_size: int | None = None,
            turn_tokens: int = TURN_TOKENS) -> int:
    """LC0: the gate set in full and the scripted rows from L, X and R (no model)."""
    from . import engine, progress
    from .cli import _quiet_hf
    from .milestone11 import MODELS
    from .report import Report
    from .train import load_tokenizer

    _quiet_hf()
    model_id = MODELS[quick]
    batch = batch_size or engine.default_batch_size("mps")
    splits = wf.generate(wf.DEFAULT_SEED)
    raw, gate = G.gate_set(splits)
    rep = Report("tinytools milestone11 --lc0" + (" --quick" if quick else ""),
                 out=root / "outputs" / f"gate-lc0{'-quick' if quick else ''}.txt")
    rep.header()
    rep.section("Setup")
    rep.kv("tokenizer", f"{model_id} (no model: scripted turns only)", wrap=True)
    id_ok = IT.id_checks(gate)
    rep.kv("id checks", f"{'pass' if id_ok.ok else 'FAIL'}: requests holding the "
           f"target's id {id_ok.leaks}, worlds with their own ids {id_ok.distinct_worlds} "
           f"of {id_ok.tasks}", wrap=True)
    rep.kv("caps", f"{E.MAX_TURNS} turns, {turn_tokens} tokens a turn, {R.CONTEXT_CAP} "
           "context", wrap=True)
    progress.status("the gate set, the schedule check and the shortcut rows")
    report_gate_set(rep, raw, gate, splits, full=True)
    progress.status("scripted rows from L, X and R")
    rows = scripted_rows(load_tokenizer(model_id), gate, G.STARTS, batch, turn_tokens)
    report_scripted(rep, rows)
    rep.close()
    return 0 if not scripted_failures(rows) and id_ok.ok else 1


# -- the gate report ------------------------------------------------------------------------------

START_ROLE, WU5_ROLE, COLD_ROLE = "start (WU4 seed 1, dose 3)", "WU5 (seed 2, dose 3)", "cold"


ROLE_SHA = {G.START_SHA: START_ROLE, G.WU5_SHA: WU5_ROLE}
ROLE_SEED = {START_ROLE: "1", WU5_ROLE: "2"}


def role_by_metadata(run: dict) -> bool:
    """Whether :func:`role_of` reads the run's role from its adapter's metadata: only
    the 0.5B pipeline runs (``milestone11.MODELS[True]``; no 0.5B adapter has a pinned
    sha256); every other model's roles are decided by the adapter's tensor sha256.
    Pure."""
    from .milestone11 import MODELS

    return run.get("model") == MODELS[True]


def _meta_role(ad: dict) -> str | None:
    if ad.get("kind") != "warmup" or ad.get("mix") != "firstmove" or str(ad.get("dose")) != "3":
        return None
    return {"1": START_ROLE, "2": WU5_ROLE}.get(str(ad.get("seed")))


def role_of(run: dict) -> str | None:
    """A run's role in the gates: the cold model (no adapter); the start (WU4 seed 1
    dose 3) or WU5 by the adapter's tensor sha256 (:data:`gates.START_SHA`,
    :data:`gates.WU5_SHA`), any other sha256 ``None`` whatever its metadata says (a
    retrain or another tag is not the start); ``ValueError`` when the metadata
    disagrees with the sha256 (not a firstmove warm-up at dose 3 of that seed). The
    0.5B pipeline runs (:func:`role_by_metadata`) read the role from the metadata
    (warm-up, firstmove mix, dose 3; seed 1 or 2). Pure."""
    ad = run.get("adapter")
    if ad is None:
        return COLD_ROLE
    if role_by_metadata(run):
        return _meta_role(ad)
    role = ROLE_SHA.get(ad.get("sha256") or "")
    if role is None:
        return None
    if _meta_role(ad) != role:
        raise ValueError(f"adapter sha256 {ad['sha256'][:12]} is {role}, but its metadata "
                         f"reads kind {ad.get('kind')}, mix {ad.get('mix')}, dose "
                         f"{ad.get('dose')}, seed {ad.get('seed')} (seed "
                         f"{ROLE_SEED[role]} expected)")
    return role


def discover(out_dir: Path, quick: bool) -> list[Path]:
    """The gate episodes files in ``out_dir``, quick ones or not (:func:`load_runs`
    then keeps the model's by each file's ``run``)."""
    return sorted(p for p in out_dir.glob("gate-*-episodes.jsonl")
                  if p.name.startswith("gate-quick-") == quick)


# The settings the gates' thresholds were set for (§3i): a run's ``run`` must match
# every one, or the file is refused.
GATE_SETTINGS = {"samples": SAMPLES, "turn_tokens": TURN_TOKENS, "temperature": TEMPERATURE,
                 "gate_sha256": G.GATE_SHA256, "question_rule": E.QUESTION_RULE}


def settings_mismatch(run: dict) -> list[str]:
    """``field got X, the gate's Y`` for each :data:`GATE_SETTINGS` field the run's
    ``run`` differs on (a field it lacks reads ``None``). Pure."""
    return [f"{k} {run.get(k)!r}, the gate's {v!r}" for k, v in GATE_SETTINGS.items()
            if run.get(k) != v]


def load_runs(paths: list[Path], by_id: dict[str, dict], model_id: str
              ) -> tuple[dict[tuple[str, str], tuple[Path, dict, list[G.Ep]]], list[str]]:
    """{(role, start): (file, run, episodes)} and notes on the files read and skipped.
    Another model's file is skipped (noted). ``ValueError``, naming the file and field,
    for a file whose settings differ from the gate's (:func:`settings_mismatch`), whose
    adapter metadata disagrees with its sha256 (:func:`role_of`), or a role and start
    read by two files neither of which is a subset of the other's tasks; of a file and
    its subset, the larger is read (noted)."""
    got: dict[tuple[str, str], tuple[Path, dict, list[G.Ep]]] = {}
    notes = []
    for p in paths:
        run, eps = read_eps(p, by_id)
        if run.get("model") != model_id:
            notes.append(f"{p.name}: another model ({run.get('model')}), skipped")
            continue
        bad = settings_mismatch(run)
        if bad:
            raise ValueError(f"{p.name}: not the gate's settings: " + "; ".join(bad))
        try:
            role = role_of(run)
        except ValueError as e:
            raise ValueError(f"{p.name}: {e}") from None
        if role is None or not eps:
            notes.append(f"{p.name}: not a gate role, skipped")
            continue
        key = (role, eps[0].start)
        if key in got:
            old_p, _, old_eps = got[key]
            new_ids = {e.task["id"] for e in eps}
            old_ids = {e.task["id"] for e in old_eps}
            if new_ids == old_ids or not (new_ids < old_ids or old_ids < new_ids):
                raise ValueError(f"{p.name} and {old_p.name} both read {role}, {key[1]} "
                                 "(neither is a subset of the other)")
            if new_ids < old_ids:
                notes.append(f"{role}, {key[1]}: read {old_p.name}; {p.name} skipped "
                             f"(a subset, {len(new_ids)} of {len(old_ids)} tasks)")
                continue
            notes.append(f"{role}, {key[1]}: read {p.name}; {old_p.name} skipped "
                         f"(a subset, {len(old_ids)} of {len(new_ids)} tasks)")
        got[key] = (p, run, eps)
    return got, notes


def short_of(runs: dict, role: str, start: str, ids: set[str], samples: int = SAMPLES
             ) -> tuple[str, str | None] | None:
    """``None`` if :func:`load_runs`' file for (role, start) has ``samples`` sampled
    episodes on every task of ``ids``; else (what falls short, the file's name or
    ``None`` when there is no file). Pure."""
    got = runs.get((role, start))
    if got is None:
        return (f"{role}, {start}: no file (needs {len(ids)} tasks)", None)
    n = G.full_groups(got[2], ids, samples)
    if n == len(ids):
        return None
    return (f"{role}, {start}: {n} of the {len(ids)} tasks with {samples} sampled "
            "episodes", got[0].name)


def dev_eps(out_dir: Path, names: dict[str, str] | None = None
            ) -> tuple[dict[str, list[G.Ep]], dict[str, str]]:
    """The dev column's episodes (``names``, default :data:`gates.DEV_EPISODES`), each
    file replayed under its own rule; ({start: sampled episodes}, {start: its rule})."""
    from .milestone11 import probe_tasks_by_id, tasks_by_id

    out, rules = {}, {}
    for s, name in (names or G.DEV_EPISODES).items():
        p = out_dir / name
        if not p.exists():
            continue
        run, eps = read_eps(p, probe_tasks_by_id() if s == G.L else tasks_by_id())
        out[s] = [e for e in eps if e.decoding == "sampled"]
        rules[s] = run.get("question_rule", "v0")
    return out, rules


def _status(line: G.Line, gate: bool, partial: bool = False, rule: str = "") -> str:
    """A line's status; ``rule`` in brackets after it; ``partial``: the files fall
    short of their task sets, so the status is no verdict and triggers no branch."""
    if line.ok is None:
        return "unread"
    if gate:
        base = "pass" if line.ok else "FAIL"
    elif line.name.startswith("G1.4 injected"):
        base = "D15 does not fire" if line.ok else "D15 fires: " + line.branch
    else:
        base = "at or over" if line.ok else "under: " + line.branch
    return (base + (f" ({rule})" if rule else "")
            + ("; partial read, no verdict" if partial else ""))


def report_lines(rep, lines: list[G.Line], dev: dict[str, str], pass_names: tuple,
                 dev_rule: str, partial: bool = False) -> None:
    for x in lines:
        rep.kv(x.name, x.rule or "-", wrap=True)
        rep.kv("  reading", x.value, wrap=True)
        rep.kv("    status", _status(x, x.name.startswith(pass_names), partial), wrap=True)
        if x.name in dev:
            rep.kv(f"  dev, rule {dev_rule}", dev[x.name], wrap=True)


def confusion_rows(c: dict) -> list[list]:
    return [[f"rule: {rule}", c.get((rule, "question"), 0), c.get((rule, "final"), 0)]
            for rule in (E.QUESTION, E.FINAL)]


def report_confusion(rep, title: str, c: dict, recall: bool) -> None:
    from .milestone11 import rates

    rep.table([title, "labelled question", "labelled final"], confusion_rows(c))
    prec, rec = rates(c)
    agree = c.get((E.QUESTION, "question"), 0) + c.get((E.FINAL, "final"), 0)
    rep.kv("  agrees", f"{agree} of {sum(c.values())}; precision {prec:.0f}%"
           + (f", recall {rec:.0f}%" if recall else ""), wrap=True)


TUNING = ("k0-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-3-idkeyed",
          "probe-after-search-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-3-idkeyed")


def tuning_confusion(out_dir: Path) -> tuple[dict, int] | None:
    """T-QR's 80 labels (D25's tuning set) against rule v4 on their replies' text: the
    text from each run's episodes file (sampled rows; key id:sample:turn), the state
    change before it from the saved turns; a label counts only when its sha256 matches
    the text (keyed by file). ``None`` if a file is missing."""
    from .milestone11 import (LABELS_SUFFIX, confusion, probe_tasks_by_id, read_labels,
                              tasks_by_id)

    turns, labels_ = [], {}
    for name in TUNING:
        ep_path, lab_path = out_dir / f"{name}-episodes.jsonl", out_dir / f"{name}{LABELS_SUFFIX}"
        if not ep_path.exists() or not lab_path.exists():
            return None
        labels, _ = read_labels(lab_path)
        labels_ |= labels
        by_id = probe_tasks_by_id() if name.startswith("probe") else tasks_by_id()
        _, eps = read_eps(ep_path, by_id)
        for t in G.no_call_turns([e for e in eps if e.decoding == "sampled"], name):
            if (name, t["key"]) in labels:
                rule = E.QUESTION if E.is_question(t["text"], t["changed"]) else E.FINAL
                turns.append(t | {"rule": rule})
    return confusion(turns, labels_), len(labels_)


def run_gate_report(root: Path, quick: bool, files: list[str] | None = None,
                    out_capture: Path | None = None) -> int:
    """``--gate-report``: G1, G2 and the dose check from the gate episodes files.
    ``out_capture``: Milestone 1's own capture (default ``outputs/gate-report.txt``)."""
    from . import progress
    from .milestone11 import LABELS_SUFFIX, MODELS, confusion, read_labels
    from .report import Report

    out_dir = root / "outputs"
    model_id = MODELS[quick]
    splits = wf.generate(wf.DEFAULT_SEED)
    raw, gate = G.gate_set(splits)
    by_id = {t["id"]: t for t in gate}
    paths = [Path(f).resolve() for f in files] if files else discover(out_dir, quick)
    try:
        runs, notes = load_runs(paths, by_id, model_id)
    except ValueError as e:
        progress.status(f"refused: {e}")
        return 2
    rep = Report(wrap_title("tinytools milestone11 --gate-report" + (" --quick" if quick
                                                                    else "")),
                 out=out_capture or out_dir / f"gate-report{'-quick' if quick else ''}.txt")
    rep.header()
    rep.section("Inputs")
    rep.kv("model", model_id)
    for (role, s), (p, run, eps) in sorted(runs.items(), key=lambda kv: (kv[0][0],
                                                                        G.STARTS.index(kv[0][1]))):
        ad = run.get("adapter") or {}
        sha = ad.get("sha256") or ""
        known = {G.START_SHA: " = WU4 dose 3", G.WU5_SHA: " = WU5 dose 3"}.get(sha, "")
        n_tasks = len({e.task["id"] for e in eps})
        basis = ("" if not run.get("adapter") else "; role by metadata (0.5B)"
                 if role_by_metadata(run) else "; role by sha256")
        rep.kv(f"{role}, {s}", f"{n_tasks} tasks, {len(eps)} episodes, rule "
               f"{run.get('question_rule')}" + (f", sha256 {sha[:12]}{known}" if sha else "")
               + basis, wrap=True)
        where(rep, p.name)
    for x in notes:
        rep.note(x, wrap=True)
    rep.note(f"Every file read has the gate's settings: G = {SAMPLES}, T = "
             f"{TEMPERATURE:g}, {TURN_TOKENS} tokens a turn, the pinned gate set, rule "
             f"{E.QUESTION_RULE} (any other is refused).", wrap=True)
    if quick:
        rep.note("The 0.5B pipeline run: roles by the adapter's metadata (no 0.5B "
                 "adapter's sha256 is pinned; 1.5B roles go by sha256); these verdicts "
                 "check the arithmetic only.", wrap=True)
    rep.note("Laptop readings are design checks; Milestone 1 re-reads G1 and G2 on CUDA "
             "and the CUDA reading decides (critique v05 M4).", wrap=True)
    pool = report_gate_set(rep, raw, gate, splits, full=True)

    def sampled(role, start, keep=None):
        got = runs.get((role, start))
        return G.sampled_of(got[2], keep) if got else []

    gate_ids = {t["id"] for t in gate}
    x_ids = {t["id"] for t in gate if G.x_eligible(t)}
    sub = {t["id"] for t in G.first_per_kind(gate, G.DOSE_PER_KIND)}

    def short(role, start, ids):
        return short_of(runs, role, start, ids)

    def report_short(shorts):
        for what, name in shorts:
            rep.kv("  short", what, wrap=True)
            if name:
                where(rep, name)

    g1_short = [x for x in (short(START_ROLE, G.L, gate_ids), short(START_ROLE, G.R, gate_ids),
                            short(START_ROLE, G.X, x_ids) if (START_ROLE, G.X) in runs
                            else None) if x]
    g2_short = [x for x in (short(START_ROLE, G.R, gate_ids),) if x]
    progress.status("dev column")
    dev, dev_rules = dev_eps(out_dir)
    dev_rule = "/".join(sorted(set(dev_rules.values()))) or G.DEV_VALUES_RULE
    dv1 = {x.name: x.value for x in G.g1_lines(dev.get(G.L, []), [], dev.get(G.R, []))}
    dv2 = {x.name: x.value for x in G.g2_lines(dev.get(G.R, []))}
    dvd = {x.name: x.value for x in G.dose_lines(dev.get(G.L, []), dev.get(G.R, []))}

    rep.section("G1: signal from after the look-up (start, L and X)")
    g1 = G.g1_lines(sampled(START_ROLE, G.L), sampled(START_ROLE, G.X),
                    sampled(START_ROLE, G.R))
    report_lines(rep, g1, dv1, G.G1_PASS_LINES, dev_rule, partial=bool(g1_short))
    v1 = None if g1_short else G.gate_verdict(g1, G.G1_PASS_LINES)
    rep.note(f"G1.4 reads the {G.G1_4_LABELS[G.G1_4_TASKS]} injected tasks "
             f"(gates.G1_4_TASKS): " + (f"the {len(x_ids)} X would replace (D15; "
                                       "F5-ask injected tasks keep L)"
                                       if G.G1_4_TASKS == "x_eligible" else
                                       f"all {sum(bool(t['inject']) for t in gate)}, "
                                       "F5 ask's included")
             + "; the other set's figure is printed beside it.", wrap=True)
    near = G.near_all_rows(sampled(START_ROLE, G.L))
    if near:
        rep.blank()
        rep.table(["near 100% from L", "success", f"{G.G1_NEAR_ALL_L:.0%}+ branch"],
                  [[k, f"{a} of {n} ({100.0 * a / n:.0f}%)", r] for k, a, n, r in near])
        rep.note(f"The plan's branch (3c): a kind at {G.G1_NEAR_ALL_L:.0%}+ success from L "
                 "fires, and its L starts become R starts for every arm (still scored); "
                 "F5 ask and twin are exempt from automatic branches and go back to the author "
                 "(D16). A kind that fires changes the schedule G1.5 assumes (half L, "
                 "half R on every kind); G1.5 above does not apply it.", wrap=True)
    rep.blank()
    rep.kv("G1", {True: "PASS", False: "FAIL", None: "not read"}[v1] + " (G1.1, G1.3a, "
           "G1.3b and G1.5; G1.2 and G1.4 trigger branches)", wrap=True)
    if g1_short:
        rep.note("No verdict: G1 needs the start's L and R on all 120 gate tasks and X on "
                 "all 26 X-eligible ones when X was run.", wrap=True)
        report_short(g1_short)
    rep.note(f"dev: K0i-3 from R (50 tasks x 8) and P-AS from after the search (F5 "
             f"only, 20 tasks per kind x 8) on dose 3, replayed under rule {dev_rule}"
             + (" (D25's v4 re-read replaces it: gates.DEV_EPISODES)"
                if dev_rule != E.QUESTION_RULE else "") + ".", wrap=True)

    rep.section("The question rule beside G1 (D25)")
    got = runs.get((START_ROLE, G.L))
    if got is not None:
        source = got[0].name.removesuffix("-episodes.jsonl")
        lab = got[0].with_name(source + LABELS_SUFFIX)
        nc = G.no_call_turns(sampled(START_ROLE, G.L), source)
        rep.kv("no-call turns from L", f"{len(nc)}: " + ", ".join(
            f"{k} {v}" for k, v in sorted(G.counts_by_stratum(nc).items())), wrap=True)
        before = [t for t in nc if not t["changed"]]
        rep.kv("  before a state change", f"{len(before)}: " + ", ".join(
            f"{k} {v}" for k, v in sorted(G.counts_by_stratum(before).items()))
            + " (the draw's pool)", wrap=True)
        if lab.exists():
            labels, drawn = read_labels(lab)
            c = confusion(nc, labels)
            report_confusion(rep, "fresh check, LC1", c, recall=False)
            for s in G.STRATA:
                cs = confusion([t for t in nc if G.stratum(t["kind"]) == s], labels)
                report_confusion(rep, f"  {s}", cs, recall=False)
            rep.kv("labels matching their reply", f"{sum(c.values())} of {len(labels)}")
            for d in drawn:
                rep.note(f"drawn: {d}", wrap=True)
        else:
            rep.kv("fresh check", "waiting for the labels")
            where(rep, lab.name)
    else:
        rep.kv("fresh check", "no L file for the start")
    tc = tuning_confusion(out_dir)
    if tc is not None:
        rep.blank()
        report_confusion(rep, "tuning set (T-QR)", tc[0], recall=True)
        rep.note(f"T-QR's {tc[1]} labels on dose-3 replies (60 K0i-3, 20 P-AS), read by "
                 "rule v4: in-sample, the rule's lists were tuned on them. The fresh "
                 "check is stratified (20 F5 ask, 20 other kinds), so it gives "
                 "precision per stratum, not recall at the run's rates.", wrap=True)

    rep.section("G2: signal from the request (start, R)")
    g2 = G.g2_lines(sampled(START_ROLE, G.R))
    report_lines(rep, g2, dv2, G.G2_PASS_LINES, dev_rule, partial=bool(g2_short))
    v2 = None if g2_short else G.gate_verdict(g2, G.G2_PASS_LINES)
    rep.blank()
    rep.kv("G2", {True: "PASS", False: "FAIL", None: "not read"}[v2] + " (G2.1-G2.3)",
           wrap=True)
    if g2_short:
        rep.note("No verdict: G2 needs the start's R on all 120 gate tasks.", wrap=True)
        report_short(g2_short)

    rep.section("Dose check (D18): both warm-up seeds, first 10 per kind")

    def keep(t):
        return t["id"] in sub
    by_seed = {}
    for role in (START_ROLE, WU5_ROLE):
        ls, rs = sampled(role, G.L, keep), sampled(role, G.R, keep)
        if ls or rs:
            by_seed[role] = G.dose_lines(ls, rs)
    dose_short = [y for y in (short(role, st, sub) for role in (START_ROLE, WU5_ROLE)
                              for st in (G.L, G.R)) if y]
    for role, lines in by_seed.items():
        rep.note(role + ":")
        for x in lines:
            rep.kv(f"  {x.name}", x.value, wrap=True)
            rep.kv("    status", _status(x, True, bool(dose_short), x.rule), wrap=True)
            if x.name in dvd and role == START_ROLE:
                rep.kv(f"    dev, rule {dev_rule}", dvd[x.name], wrap=True)
    missing = [r for r in (START_ROLE, WU5_ROLE) if r not in by_seed]
    for r in missing:
        rep.kv(r, "no episodes")
    dv = G.dose_verdict(by_seed) if not missing and not dose_short else None
    rep.blank()
    rep.kv("dose 3", {True: "holds (both seeds pass every line)",
                      False: "FAILS: back to the author, no spend",
                      None: "not read"}[dv], wrap=True)
    if dose_short:
        rep.note(f"No verdict: the dose check needs both seeds' L and R on the "
                 f"{len(sub)} tasks (the first {G.DOSE_PER_KIND} per kind).", wrap=True)
        report_short(dose_short)
    rep.note("seed 1's line comes from LC1's episodes on the same 60 tasks. WU5 against "
             "WU4, line by line, is how much a second warm-up seed moves the start; "
             "every result holds for this one start.", wrap=True)

    rep.section("What the warm-up cost after the look-up (cold vs start, L)")
    cold, start = sampled(COLD_ROLE, G.L), sampled(START_ROLE, G.L)
    if cold and start:
        cr = {r.kind: r for r in G.kind_rows(cold, [])}
        sr = {r.kind: r for r in G.kind_rows(start, [])}
        kinds = [k for k in [*G.GATE_KINDS, G.ALL] if k in cr and k in sr]
        rep.table(["from L", "cold success", "start", "cold mixed", "start"],
                  [[k, _cell(cr[k].success, cr[k].episodes), _cell(sr[k].success,
                                                                  sr[k].episodes),
                    _of(cr[k].mixed, cr[k].tasks), _of(sr[k].mixed, sr[k].tasks)]
                   for k in kinds])
        rep.note("LC2's reference, no gate: the cold model from after the look-up beside "
                 "the start (WU4 dose 3) on the same tasks.", wrap=True)
    else:
        rep.kv("cold from L", "no episodes" if not cold else "no start L episodes")

    rep.section("The chain checks against the kinds trained")
    test = splits["test"]
    rows = []
    for label, kinds in (("every kind (D16)", IT.KINDS),
                         ("without F3", tuple(k for k in IT.KINDS if k != "F3"))):
        for j, c in enumerate(G.trained_chain_checks(pool, test, kinds)):
            rows.append([label if j == 0 else "", *G.chain_row(c)])
    rep.table(["trained", *G.CHAIN_HEAD], rows)
    rep.note("Training read as the schedule pool's tasks of the kinds trained: each "
             "held-out chain must be no training chain, every call in it made in some "
             "training chain, with at least one new dependency. All six kinds stay in "
             "training (D16); without F3, get_calendar_event is made in no training "
             "chain and H2 and H4 fail (the contrast). " + G.chain_note(), wrap=True)
    rep.close()
    return 0
