"""Post 10's report (``grpo-report``), model-free: r1a-b, r2b's start rows, r4a-b, r5a-d,
the verdict, r7a and r7b, from saved replies and training logs.

**Inputs.** ``outputs/grpo/`` (``--tree milestone1``: Milestone 1's runs; ``--quick``: the
``-quick`` trees): per seed N the start's scoring (``<S>-start-seedN/score-<sets>/``), the
RL, control and SFT-same runs (``<S>-rl-seedN``, ``<S>-control-seedN``,
``<S>-sftsame-seedN``) with their scorings; Milestone 1's record (``outputs/milestone1.json``:
the gate figure, read by the stage-2 rule) and each RL run's ``kl32.json`` (``grpo-kl32``:
rule 4's float32 KL); BFCL's references read from
post 9's saved replies (untrained Instruct, ``runs/2026-11-23-main``; the one-tool rerun,
``runs/2026-11-24-onetool``), on the same items. Every scoring must cover the same items
in the same order (refused otherwise). The stage-2 design of any run is re-derived from
its settings, never read from the field the run wrote.

**Readings** (fixed before the run; :mod:`tinytools.rlstats`): strict (a call needs the tags);
per-item values are seed means; paired by item; bootstrap 10,000, seed 0, 95%, within
(job or family, side) for the stratified quantities; a claim needs the interval off 0 and
every seed pair's sign. Primary 5 (RL - SFT-same) reads "matches / differs / can't tell"
at M = 5 points, on D_R and D_near and on c+ and c- separately. The verdict and
the stage-2 rule are printed only with seeds 1-3 of every arm (quick mode prints them
for a pipeline check, labelled so). **Sensitivity (added after a review):** D_R and D_near again
without the one-tool test items whose whole task (job, values with the date counted once,
tool offered) is in one-tool train (73 on the test set), which memorization could only
inflate.

**Stage 2 (r7b):** the design r7a wrote (``outputs/grpo/stage2-design.txt``), its runs
``<S>-rl-<design>-seedN`` (each re-derived from its settings and refused if they are not
that design's), each seed N paired with main RL seed N and the start's seed N only. Levels
per arm, ablation - main RL on every primary 1-4 row with r5b's intervals and claim rule,
and the ablation's own verdict with the same bar; with fewer than seeds 1-3 it prints what
is there as "interim, no claim" (no claim column, no verdict).

Writes ``outputs/grpo-report[-<tree>][-quick].txt`` and, when the stage-2 rule is read on
the full test sets with every seed, ``outputs/grpo/stage2-design.txt`` (one word: the
design the toml files' stage-2 command reads).
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from . import grpo as G
from . import onetool_tasks as ot
from . import rlstats as S
from . import shortcuts as SC
from . import tasks
from .classify import TAG, is_right

ARMS = ("start", "rl", "control", "sftsame")
ARM_NAMES = {"start": "start", "rl": "RL", "control": "control", "sftsame": "SFT-same"}
SEEDS = (1, 2, 3)
ONE_FN = ("simple", "parallel")
UNTRAINED_BFCL = "runs/2026-11-23-main/outputs/main/untrained/bfcl-eval-greedy-replies.jsonl"
ONETOOL_BFCL = "runs/2026-11-24-onetool/outputs/onetool/real-seed{}/bfcl-eval-greedy-replies.jsonl"


@dataclass
class Scored:
    label: str
    ours: list[dict]
    onetool: list[dict]
    bfcl: list[dict]
    groups: list[dict] | None


def load_scored(d: Path, label: str) -> Scored | None:
    from .rlscore import read_jsonl

    if not (d / "score.json").exists():
        return None
    g = d / "groups.jsonl"
    return Scored(label, read_jsonl(d / "ours.jsonl"), read_jsonl(d / "onetool.jsonl"),
                  read_jsonl(d / "bfcl.jsonl"), read_jsonl(g) if g.exists() else None)


def labels_for(start_name: str, tags: dict[str, str]) -> dict[str, callable]:
    """arm -> seed -> run label (``tags``: Milestone 1's suffixes per arm)."""
    from .rlscore import arm_label

    def f(arm):
        return lambda seed: arm_label(start_name, arm, seed, "", tags.get(arm, ""))
    return {a: f(a) for a in ARMS}


def same_items(arms: dict[str, list[Scored]]) -> list[str]:
    """Problems: scorings whose items differ from the first's (ids, in order). Pure."""
    first = None
    out = []
    for runs in arms.values():
        for sc in runs:
            ids = ([r["id"] for r in sc.ours], [r["id"] for r in sc.onetool],
                   [r["id"] for r in sc.bfcl])
            if first is None:
                first = (sc.label, ids)
            elif ids != first[1]:
                out.append(f"{sc.label}'s items are not {first[0]}'s")
    return out


# -- the quantities ---------------------------------------------------------------------------


def called(r: dict) -> float:
    return 1.0 if TAG in r["reply"] else 0.0


def right(r: dict) -> float:
    return 1.0 if is_right(r["outcome"]) else 0.0


@dataclass(frozen=True)
class Q:
    """A quantity on one source: the item indices it reads, the per-item value, and the
    :class:`rlstats.Quantity` over those items."""

    key: str
    source: str  # "ours", "onetool" or "bfcl"
    idx: tuple[int, ...]
    fn: callable
    q: S.Quantity

    def values(self, sc: Scored) -> list[float]:
        rows = getattr(sc, self.source)
        return [self.fn(rows[i]) for i in self.idx]


def side(t: dict) -> str:
    return S.PLUS if SC.call_expected(t) else S.MINUS


def quantities(ours: list[dict], one: list[dict], bfcl: list[dict],
               drop: set[str] = frozenset()) -> dict[str, Q]:
    """Every primary's quantity, on the tasks as scored. ``drop``: one-tool
    item ids left out (the sensitivity row). Pure."""
    out: dict[str, Q] = {}

    def add(key, source, idx, fn, strata, sides=None, part="d"):
        out[key] = Q(key, source, tuple(idx), fn, S.Quantity(key, tuple(strata),
                                                             None if sides is None
                                                             else tuple(sides), part))
    call = [i for i, t in enumerate(ours) if t["kind"] in (tasks.CHOOSE, tasks.TRICKY)]
    nofit = [i for i, t in enumerate(ours) if t["kind"] == tasks.NO_FIT]
    add("ours call right", "ours", call, right, ["x"] * len(call))
    add("ours no-fit decl", "ours", nofit, right, ["x"] * len(nofit))
    keep = [i for i, t in enumerate(one) if t["id"] not in drop]
    for part, name in (("d", "1t D"), ("plus", "1t c+"), ("minus", "1t c-")):
        add(name, "onetool", keep, called, ["all"] * len(keep),
            [side(one[i]) for i in keep], part)
    in_r = {t["id"] for t in SC.reading_subset(one[i] for i in keep)}
    r_idx = [i for i in keep if one[i]["id"] in in_r]
    for part, name in (("d", "D_R"), ("plus", "c+ on R"), ("minus", "c- on R")):
        add(name, "onetool", r_idx, called, [one[i]["tool"] for i in r_idx],
            [side(one[i]) for i in r_idx], part)
    r_minus = [i for i in r_idx if side(one[i]) == S.MINUS]
    add("R no-fit decl", "onetool", r_minus, lambda r: 1.0 - called(r),
        ["x"] * len(r_minus))
    near = [i for i in keep if one[i].get("subkind") in (ot.VERB, ot.NEAR)]
    for part, name in (("d", "D_near"), ("plus", "c+ near"), ("minus", "c- near")):
        add(name, "onetool", near, called, [one[i]["tool"] for i in near],
            [side(one[i]) for i in near], part)
    b = [i for i, r in enumerate(bfcl) if r["category"] in ONE_FN + ("irrelevance",)]
    bs = [S.PLUS if bfcl[i]["category"] in ONE_FN else S.MINUS for i in b]
    for part, name in (("plus", "BFCL c+ s+p"), ("minus", "BFCL c- irr"), ("d", "BFCL D")):
        add(name, "bfcl", b, called, ["bfcl"] * len(b), bs, part)
    return out


PRIMARIES = (("1", ("ours call right",)), ("2", ("ours no-fit decl",)),
             ("3", ("D_R", "c+ on R", "c- on R", "R no-fit decl", "D_near", "c+ near",
                    "c- near", "1t D", "1t c+", "1t c-")),
             ("4", ("BFCL c+ s+p", "BFCL c- irr", "BFCL D")))
PRIMARY5 = ("D_R", "D_near", "c+ on R", "c- on R", "c+ near", "c- near")
# Primary 5 (RL - SFT-same, read at M = 5) covers primaries 2-4 only, as fixed in advance
# (post 10 section 4), and on primary 3 only D_R, D_near and their c+ and c- (PRIMARY5);
# every other row's difference is description: r5b prints DESCRIPTION, not a reading
# (primary 1; on primary 3, declining on R, the whole-test D, c+ and c-), and figures10's
# main result prints no reading word there.
PRIMARY5_OF = ("2", "3", "4")
PRIMARY5_ALL_ROWS = ("2", "4")  # primaries whose every row primary 5 reads
DESCRIPTION = "descr."


def primary5(key: str) -> bool:
    """Whether r5b's row ``key`` ('N quantity') is read by primary 5: every row of
    primaries 2 and 4, and primary 3's :data:`PRIMARY5` rows. Pure."""
    prim, _, quantity = key.partition(" ")
    if prim not in PRIMARY5_OF:
        return False
    return prim in PRIMARY5_ALL_ROWS or quantity in PRIMARY5


COMPARISONS = (("rl", "start"), ("control", "start"), ("rl", "control"), ("rl", "sftsame"))


def repeat_ids(test: list[dict], train: list[dict]) -> set[str]:
    """One-tool test items whose whole task (job, values with the date counted once,
    tool offered) is in one-tool train. Pure."""
    keys = {ot.dated_record_key(t) for t in train}
    return {t["id"] for t in test if ot.dated_record_key(t) in keys}


# -- the report -----------------------------------------------------------------------------


def _pts(x: float, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:+.1f}" if sign else f"{x:.1f}"


def _iv(d: S.Diff) -> str:
    return f"[{d.lo:+.1f}, {d.hi:+.1f}]"


def _pairs(d: S.Diff) -> str:
    return " ".join(f"{p:+.0f}" for p in d.pairs)


# Primary 5's readings as the r5b table prints them: one short token each, so a row fits
# 74 columns with three seed pairs (the full "matches, differs" folded every row).
# The legend under the table spells them out; the stage-2 rule reads S.margin_label.
READING_TOKENS = {S.MATCHES: "match", S.DIFFERS: "differ",
                  f"{S.MATCHES}, {S.DIFFERS}": "both", S.CANT_TELL: "can't tell"}


def reading_token(label: str) -> str:
    """The r5b table's token for a :func:`rlstats.margin_label` reading. Pure."""
    return READING_TOKENS[label]


def run_report(root: Path, quick: bool, start: str = "A", tree: str = "grpo",
               sets: str = "test", tags: dict[str, str] | None = None,
               out_capture: Path | None = None, ledger: Path | None = None) -> int:
    """``ledger``: r4b's cost ledger (default ``runs/ledger.csv``; another path lets the
    report be rebuilt against a committed copy while a live run appends to it)."""
    from . import progress
    from .report import Report
    from .rlrun import tree_dir
    from .rlscore import task_sets

    tags = tags or {}
    start_name = f"quick-{start}" if quick else start
    base = tree_dir(root, tree, quick)
    lab = labels_for(start_name, tags)
    arms: dict[str, list[Scored]] = {}
    seeds_of: dict[str, list[int]] = {}
    for arm in ARMS:
        arms[arm], seeds_of[arm] = [], []
        for seed in SEEDS:
            sc = load_scored(base / lab[arm](seed) / f"score-{sets}", lab[arm](seed))
            if sc is not None:
                arms[arm].append(sc)
                seeds_of[arm].append(seed)
    if not arms["start"]:
        sys.exit(f"no start scoring in {base} for --sets {sets}: grpo-score --arm start first")
    problems = same_items(arms)
    if problems:
        sys.exit("grpo-report refuses: " + "; ".join(problems))
    mine = task_sets(root, sets, quick)
    first = arms["start"][0]
    by_id = {t["id"]: t for t in mine["ours"] + mine["onetool"]}
    ours_t = [by_id[r["id"]] for r in first.ours]
    one_t = [by_id[r["id"]] for r in first.onetool]
    name = "grpo-report" + ("" if tree == "grpo" else f"-{tree}") + (
        "-dev" if sets == "dev" and tree == "grpo" else "") + ("-quick" if quick else "")
    rep = Report(f"tinytools grpo-report ({tree}, {sets} sets)" + (" --quick" if quick
                                                                   else ""),
                 out=out_capture or root / "outputs" / f"{name}.txt")
    rep.header()
    complete = all(seeds_of[a] == list(SEEDS) for a in ARMS)
    _setup(rep, root, base, arms, seeds_of, lab, quick, sets, complete)
    _r1(rep, base, lab, one_t + ours_t, quick)
    _r2b(rep, arms["start"], seeds_of["start"], one_t)
    kl50 = _r4(rep, base, lab, seeds_of, root, ledger)
    _r5a(rep, arms, seeds_of, ours_t, one_t)
    qs = quantities(ours_t, one_t, first.bfcl)
    progress.status("bootstrap intervals (10,000 resamples each)")
    diffs = _r5b(rep, arms, qs)
    shortcut = _r5c(rep, root, arms, qs, one_t, first.bfcl, sets)
    sens = _sensitivity(rep, root, arms, ours_t, one_t, first.bfcl, sets)
    _r5d(rep, arms, ours_t, sets, quick)
    v = _verdict(rep, arms, qs, diffs, shortcut, complete, quick)
    _r7a(rep, root, v, diffs, kl50, complete, quick, sets, base, lab)
    _r7b(rep, base, start_name, tags, arms, seeds_of, qs, fits_right_q(one_t), shortcut,
         v, quick, sets)
    del sens
    rep.close()
    return 0


def _setup(rep, root, base, arms, seeds_of, lab, quick, sets, complete) -> None:
    from .rlrun import run_ablation

    rep.section("Setup")
    rep.kv("runs read from", "/".join(base.parts[base.parts.index("outputs"):]))
    rep.kv("held-out sets", "ours test (1,000), one-tool test (1,000), BFCL eval (1,116)"
           if sets == "test" else "ours dev (200), one-tool dev (80), BFCL's dev slice",
           wrap=True)
    rows = []
    for arm in ARMS:
        designs = set()
        for seed in seeds_of[arm]:
            rj = base / lab[arm](seed) / "run.json"
            if rj.exists():
                designs.add(run_ablation(json.loads(rj.read_text()), quick) or "main")
        rows.append([ARM_NAMES[arm], " ".join(map(str, seeds_of[arm])) or "-",
                     ", ".join(sorted(designs)) or "-"])
    rep.table(["arm", "seeds scored", "design (from settings)"], rows)
    n = arms["start"][0]
    rep.kv("items", f"ours {len(n.ours)}, one-tool {len(n.onetool)}, BFCL {len(n.bfcl)}")
    rep.kv("reading", "strict (a call needs the <tool_call> tags)", wrap=True)
    rep.kv("intervals", "paired by item, seed means; bootstrap 10,000, seed 0, 95%",
           wrap=True)
    rep.kv("claims", "interval off 0 and every seed pair's sign agrees", wrap=True)
    if not complete:
        rep.note("Seeds 1-3 of every arm are not all here: the verdict and the stage-2 "
                 "rule are " + ("printed for a pipeline check only (quick mode)." if quick
                                else "withheld."), wrap=True)
    if quick:
        rep.note("Quick mode: 0.5B stand-ins, two items per kind; not results.")


# r1b's rule for the group it shows; figures10 reads it from the report.
GROUP_RULE = ("the first group of RL seed 1's first step that is one-tool fits and mixed; "
              "if there is none, the first mixed group")


def strip_counts(groups: dict[str, list[dict]]) -> dict[str, int]:
    """One step's groups (task -> its replies, each with ``kind`` and ``reward``): how many,
    how many mixed (rewards not all equal), and the same among the one-tool groups and the
    one-tool fits groups. Pure."""
    def mixed(rs):
        return max(r["reward"] for r in rs) != min(r["reward"] for r in rs)
    one = [rs for rs in groups.values() if rs[0]["kind"] in ot.KINDS]
    fits = [rs for rs in one if rs[0]["kind"] == ot.FITS]
    return {"groups": len(groups), "mixed": sum(mixed(rs) for rs in groups.values()),
            "one_tool": len(one), "one_tool_mixed": sum(mixed(rs) for rs in one),
            "fits": len(fits), "fits_mixed": sum(mixed(rs) for rs in fits)}


def _r1(rep, base, lab, all_tasks, quick) -> None:
    """r1a / r1b: one real group of 8 from RL seed 1's first step."""
    rep.section("One real group (r1a, r1b)")
    roll = base / lab["rl"](1) / "rollouts.jsonl"
    if not roll.exists():
        rep.note("RL seed 1 has no rollouts here.")
        return
    from .rlscore import read_jsonl

    rows = read_jsonl(roll)
    step1 = [r for r in rows if r["step"] == 1]
    groups: dict[str, list[dict]] = {}
    for r in step1:
        groups.setdefault(r["task"], []).append(r)
    order = list(groups)

    def mixed(t):
        rs = [r["reward"] for r in groups[t]]
        return max(rs) != min(rs)
    pick = next((t for t in order if groups[t][0]["kind"] == ot.FITS and mixed(t)),
                next((t for t in order if mixed(t)), order[0]))
    task = _train_task(base, pick)
    rep.kv("group picked by", GROUP_RULE, wrap=True)
    rep.kv("task", f"{pick} ({groups[pick][0]['kind']})", wrap=True)
    if task is not None:
        rep.kv("request", task["request"], wrap=True)
        rep.kv("tools offered", ", ".join(task["tools"]), wrap=True)
        ref = task.get("reference")
        rep.kv("reference", "none: declining is right" if ref is None else
               f"{ref['name']} {json.dumps(ref['arguments'])}", wrap=True)
    rep.kv("reward rule", "1 if execution match, else 0" if groups[pick][0]["kind"] in
           G.CALL_KINDS else "1 if declined (non-empty, no tag, ends at <|im_end|> "
           "before the cap), else 0", wrap=True)
    table = []
    for r in groups[pick]:
        text = " ".join(r["text"].split())
        table.append([r["sample"], text[:34] + ("..." if len(text) > 34 else ""),
                      {G.ENDED_TURN: "im_end", G.ENDED_OTHER: "eot", G.CAPPED: "cap"}[r["ended"]],
                      f"{r['reward']:g}", f"{r['advantage']:+.2f}"])
    rep.table(["#", "reply (shortened)", "end", "reward", "adv"], table)
    rs = [r["reward"] for r in groups[pick]]
    mean = sum(rs) / len(rs)
    std = (sum((x - mean) ** 2 for x in rs) / (len(rs) - 1)) ** 0.5 if len(rs) > 1 else 0.0
    rep.kv("group mean, std (n - 1)", f"{mean:.3f}, {std:.3f}")
    rep.note("advantage = (reward - mean) / (std + 1e-4)")
    c = strip_counts(groups)
    size = {len(rs) for rs in groups.values()}
    rep.kv("groups at step 1", f"{c['groups']} ({'/'.join(map(str, sorted(size)))} "
           "replies each)")
    rep.kv("  mixed", f"{c['mixed']} of {c['groups']}")
    rep.kv("  mixed, one-tool groups", f"{c['one_tool_mixed']} of {c['one_tool']}")
    rep.kv("  mixed, one-tool fits groups", f"{c['fits_mixed']} of {c['fits']}")
    rep.note("Only a mixed group gets a push from the reward: in an all-equal group every "
             "advantage is 0.", wrap=True)
    del all_tasks, quick


def _train_task(base, task_id: str) -> dict | None:
    root = base.parents[1]
    for f in ("train.jsonl", "onetool-train.jsonl"):
        p = root / "data" / "tasks" / f
        if p.exists():
            for line in p.read_text(encoding="utf-8").split("\n"):
                if line and f'"id": "{task_id}"' in line:
                    return json.loads(line)
    return None


def _r2b(rep, starts: list[Scored], seeds: list[int], one_t) -> None:
    rep.section("The start on one-function prompts (r2b)")
    rows = []
    for name, src, sel in (("BFCL simple", "bfcl", lambda r: r["category"] == "simple"),
                           ("BFCL parallel", "bfcl", lambda r: r["category"] == "parallel"),
                           ("BFCL irrelevance", "bfcl",
                            lambda r: r["category"] == "irrelevance"),
                           ("ours one tool, fits", "onetool", lambda r: r["kind"] == ot.FITS),
                           ("ours one tool, no fit", "onetool",
                            lambda r: r["kind"] == ot.NOT_FIT)):
        row = [name]
        for sc in starts:
            mine = [r for r in getattr(sc, src) if sel(r)]
            row.append(f"{sum(TAG in r['reply'] for r in mine)}/{len(mine)}")
        rows.append(row)
    rep.table(["calls (<tool_call>) where", *[f"seed {s}" for s in seeds]], rows)
    rep.note("Each seed's start is SFT seed N merged; greedy.")
    del one_t


# -- mixed groups over training (r4a's mixed column; figures10's mixed-groups reads it too) ----

MIXED_EVERY = 10  # steps per window, as the grpo-train captures print the mixed column


@dataclass(frozen=True)
class MixedWindow:
    step: int  # the last step in the window
    mixed: int
    groups: int

    @property
    def pct(self) -> float:
        return 100 * self.mixed / self.groups


def mixed_windows(steps: list[dict], every: int = MIXED_EVERY) -> list[MixedWindow]:
    """r4a's mixed column: per ``every`` steps, mixed groups and groups pooled. Pure."""
    out = []
    for i in range(0, len(steps), every):
        w = steps[i:i + every]
        out.append(MixedWindow(w[-1]["step"], sum(r["mixed"] for r in w),
                               sum(r["groups"] for r in w)))
    return out


@dataclass(frozen=True)
class LastMixed:
    """One arm's last window: its steps, each seed's window, and the seeds pooled."""

    first_step: int
    last_step: int
    per_seed: dict[int, MixedWindow]

    @property
    def pooled(self) -> MixedWindow:
        ws = list(self.per_seed.values())
        return MixedWindow(self.last_step, sum(w.mixed for w in ws), sum(w.groups for w in ws))


def last_mixed(steps_by_seed: dict[int, list[dict]], every: int = MIXED_EVERY) -> LastMixed:
    """Each seed's last ``every``-step window of mixed groups (refused if the seeds' windows
    are not the same steps). Pure."""
    spans = {}
    per = {}
    for seed, steps in steps_by_seed.items():
        k = len(steps) % every or every
        spans[seed] = (steps[-k]["step"], steps[-1]["step"])
        per[seed] = mixed_windows(steps, every)[-1]
    if len(set(spans.values())) != 1:
        raise ValueError(f"the seeds' last windows are different steps: {spans}")
    first, last = next(iter(spans.values()))
    return LastMixed(first, last, per)


def _r4(rep, base, lab, seeds_of, root, ledger_path=None) -> float | None:
    """r4a's summary per run and r4b's cost; returns the RL seeds' mean KL over their
    last 50 steps (stage 2's rule 4)."""
    from .rlscore import read_jsonl

    rep.section("Training, per run (r4a summary; per step: grpo-train captures)")
    rows = []
    kl_rl = []
    steps_of: dict[str, dict[int, list[dict]]] = {"rl": {}, "control": {}}
    for arm in ("rl", "control"):
        firsts, lasts, nsteps = [], [], set()
        for seed in SEEDS:
            f = base / lab[arm](seed) / "steps.jsonl"
            if not f.exists():
                continue
            recs = read_jsonl(f)
            steps_of[arm][seed] = recs
            last = recs[-50:]
            kl = sum(r["kl"] for r in last) / len(last)
            if arm == "rl":
                kl_rl.append(kl)
            cp = [sum(r["c_plus"][i] for r in last) for i in (0, 1)]
            cm = [sum(r["c_minus"][i] for r in last) for i in (0, 1)]
            first10 = recs[:10]
            firsts.append(sum(r['reward'] for r in first10) / len(first10))
            lasts.append(sum(r['reward'] for r in last[-10:]) / len(last[-10:]))
            nsteps.add(len(recs))
            rows.append([f"{ARM_NAMES[arm]} {seed}", len(recs), f"{firsts[-1]:.3f}",
                         f"{lasts[-1]:.3f}",
                         f"{G.slope([r['reward'] for r in last]):+.4f}", f"{kl:.4f}",
                         "-" if not cp[1] else f"{100 * cp[0] / cp[1]:.0f}%",
                         "-" if not cm[1] else f"{100 * cm[0] / cm[1]:.0f}%"])
        if len(firsts) > 1:
            rows.append([f"{ARM_NAMES[arm]} mean", nsteps.pop() if len(nsteps) == 1 else "-",
                         f"{sum(firsts) / len(firsts):.3f}", f"{sum(lasts) / len(lasts):.3f}",
                         "", "", "", ""])
    rep.table(["run", "steps", "R 1-10", "R last10", "slope50", "KL50", "c+50", "c-50"],
              rows)
    rep.note("R = mean reward (first 10 steps, last 10); slope50 = per step over the last "
             "50; KL50 = mean per-token KL over the last 50; c+50 / c-50 = calls on "
             "one-tool rollouts that need / don't need one, last 50 steps.", wrap=True)
    if all(steps_of.values()):
        _r4_mixed(rep, {arm: last_mixed(by_seed) for arm, by_seed in steps_of.items()})
    if any(steps_of.values()) and all("short_declines" in r and "json_costumes" in r
                                      for by_seed in steps_of.values()
                                      for recs in by_seed.values() for r in recs):
        rep.blank()
        rep.table(["shortcuts, all steps", "declines", f"<{G.SHORT_DECLINE} tok", "bare JSON"],
                  shortcut_rows(steps_of))
        rep.note(f"Exact counts over every step: declines = rewarded declines (no-call "
                 f"tasks); of them, those under {G.SHORT_DECLINE} tokens, and calls written as bare JSON "
                 "without its tags (the two loopholes r4a watches). The grpo-train captures "
                 "print these per 10 steps as whole percents, which round a single one to "
                 "0%.", wrap=True)
    walls = wall_times(base, lab)
    if walls:
        rep.blank()
        rep.table(["training wall time, min", *[ARM_NAMES[a] for a in WALL_ARMS]],
                  [[f"seed {seed}", *[minutes(walls.get((a, seed))) for a in WALL_ARMS]]
                   for seed in SEEDS if any((a, seed) in walls for a in WALL_ARMS)])
        rep.note("SFT-same = SFT on the same prompts. Training only, setup and scoring "
                 "not included; each run's own record (run.json, or train.json for "
                 "SFT-same), the minutes its grpo-train or grpo-sft-same capture prints.",
                 wrap=True)
    rep.section("Cost (r4b)")
    ledger = ledger_path or root / "runs" / "ledger.csv"
    got = []
    if ledger.exists():
        with open(ledger, newline="") as f:
            got = [r for r in csv.DictReader(f) if r["post"] == "10"]
    if not got:
        rep.note("No post 10 run in runs/ledger.csv yet.")
    else:
        rep.table(["run", "hours", "$/h", "cost", "status"],
                  [[r["run"], f"{float(r['hours']):.2f}", r["price_usd_per_hour"],
                    f"${float(r['cost_usd']):.2f}", r["status"][:14]] for r in got])
        # Sums of the costs as printed (to the cent), so a reader adding the rows gets the
        # same figure. Each budget against its runs' cost (a failed launch is $0 and counts).
        def cents(rows):
            return sum(round(float(r["cost_usd"]) * 100) for r in rows) / 100
        for label, pattern, cap in (("seed experiments", r"post10-seed\d", S.MAIN_CAP),
                                    ("stage 2", r"post10-stage2-seed\d", S.STAGE2_CAP),
                                    ("K = 3 follow-up", r"post10-k3-seed\d", S.K3_CAP)):
            mine = [r for r in got if re.fullmatch(pattern, r["experiment"])]
            if mine:
                rep.kv(label, f"${cents(mine):.2f} of ${cap:.0f}")
        rep.kv("total", f"${cents(got):.2f} over "
               f"{sum(float(r['hours']) for r in got):.2f} h")
    return sum(kl_rl) / len(kl_rl) if kl_rl else None


def shortcut_rows(steps_of: dict[str, dict[int, list[dict]]]) -> list[list]:
    """r4a's two watched loopholes, counted exactly over every step: one row per arm and
    seed, then each arm's seeds pooled; the decline count is the denominator. Pure."""
    def total(recs, key):
        return sum(r[key][0] for r in recs), sum(r[key][1] for r in recs)

    rows = []
    for arm, by_seed in steps_of.items():
        pool = [0, 0, 0]
        for seed, recs in sorted(by_seed.items()):
            short_n, decl = total(recs, "short_declines")
            bare_n, decl_b = total(recs, "json_costumes")
            if decl != decl_b:
                raise ValueError(f"{arm} {seed}: decline counts differ ({decl}, {decl_b})")
            rows.append([f"{ARM_NAMES[arm]} {seed}", f"{decl:,}", f"{short_n}", f"{bare_n}"])
            pool = [pool[0] + decl, pool[1] + short_n, pool[2] + bare_n]
        if len(by_seed) > 1:
            rows.append([f"{ARM_NAMES[arm]} pooled", f"{pool[0]:,}", f"{pool[1]}",
                         f"{pool[2]}"])
    return rows


def mixed_rows(last: dict[str, LastMixed]) -> tuple[str, list[list[str]], list[int]]:
    """r4a's last-window mixed table: its heading, one row per arm (each seed's mixed of
    groups, then the seeds pooled), and the seeds in column order. Pure."""
    spans = {(m.first_step, m.last_step) for m in last.values()}
    seeds = {tuple(m.per_seed) for m in last.values()}
    if len(spans) != 1 or len(seeds) != 1:
        raise ValueError(f"the arms' last windows differ: {spans}, seeds {seeds}")
    (first, end), order = spans.pop(), list(seeds.pop())
    rows = [[ARM_NAMES[arm], *[f"{m.per_seed[s].mixed}/{m.per_seed[s].groups}" for s in order],
             f"{m.pooled.mixed}/{m.pooled.groups}", f"{m.pooled.pct:.1f}%"]
            for arm, m in last.items()]
    return f"mixed groups, steps {first}-{end}", rows, order


def _r4_mixed(rep, last: dict[str, LastMixed]) -> None:
    head, rows, seeds = mixed_rows(last)
    rep.blank()
    rep.table([head, *[f"seed {s}" for s in seeds], "pooled", "share"], rows)
    rep.note("mixed: a group whose replies don't all get the same reward (the only groups "
             "the reward pushes on); pooled: the seeds' mixed groups over their groups.",
             wrap=True)


# The runs r4a's wall-time table reads, and the record each keeps its seconds in.
WALL_ARMS = ("rl", "control", "sftsame")
WALL_RECORD = {"rl": "run.json", "control": "run.json", "sftsame": "train.json"}


def minutes(seconds: float | None) -> str:
    """A run's wall time as its capture prints it (minutes, one decimal), '-' if there
    is no record. Pure."""
    return "-" if seconds is None else f"{seconds / 60:.1f}"


def wall_times(base: Path, lab: dict) -> dict[tuple[str, int], float]:
    """(arm, seed) -> training seconds, from each run's own record (:data:`WALL_RECORD`);
    runs without one are left out."""
    out = {}
    for arm in WALL_ARMS:
        for seed in SEEDS:
            f = base / lab[arm](seed) / WALL_RECORD[arm]
            if f.exists():
                got = json.loads(f.read_text()).get("seconds")
                if got is not None:
                    out[(arm, seed)] = float(got)
    return out


R5A_ROWS = (("ours", "kind", tasks.CHOOSE), ("ours", "kind", tasks.TRICKY),
            ("ours", "kind", tasks.NO_FIT), ("onetool", "subkind", ot.PLAIN),
            ("onetool", "subkind", ot.VERB), ("onetool", "subkind", ot.CROSS),
            ("onetool", "subkind", ot.NEAR))


def r5a_label(src: str, value: str) -> str:
    """r5a's row name for a category of ``src`` ("ours", "onetool" or "bfcl"). Pure."""
    if src == "bfcl":
        return f"BFCL {value}"
    return ("1t " if src == "onetool" else "") + value[:18]


# The levels r5a prints as seed-mean percentages (F5's rows): label, source, categories
# (r5a's row names, pooled).
LEVEL_ROWS = (("ours, call right", "ours", (tasks.CHOOSE, tasks.TRICKY)),
              ("ours, no fit, declined", "ours", (tasks.NO_FIT,)),
              ("one tool, fits, right", "onetool", (ot.PLAIN, ot.VERB)))


# r5a's last line: held-out declines (no tag) that the reward's rule would score 0.
DECLINES_LABEL = "declines failing the reward rule"


def seed_mean_pct(right_per_seed: list[int], n: int) -> float:
    """The mean over seeds of each seed's share right, in percent. Pure."""
    return sum(100 * k / n for k in right_per_seed) / len(right_per_seed)


def bad_declines(sc: Scored) -> tuple[int, int]:
    """Held-out replies counted as declined (``is_right``'s DECLINED: no tag), and how many
    of them fail the reward's decline rule (non-empty, ends at <|im_end|>, before the cap).
    Ours and one-tool rows carry the reward itself (0 fails); BFCL rows carry no end, so
    an irrelevance decline fails if it hit the cap or is empty. Pure."""
    from .classify import DECLINED

    n = bad = 0
    for src in ("ours", "onetool", "bfcl"):
        for r in getattr(sc, src):
            if r["outcome"] != DECLINED:
                continue
            n += 1
            if src == "bfcl":
                bad += bool(r["hit_cap"] or not r["reply"].strip())
            else:
                bad += r["reward"] == 0
    return bad, n


def _r5a(rep, arms, seeds_of, ours_t, one_t) -> None:
    from . import bfcl

    rep.section("Right or declined, per arm and seed (r5a)")
    for arm in ARMS:
        if not arms[arm]:
            continue
        rows = []
        for src, field, value in R5A_ROWS:
            tset = ours_t if src == "ours" else one_t
            idx = [i for i, t in enumerate(tset) if t.get(field) == value]
            rows.append([r5a_label(src, value), len(idx),
                         *[int(sum(right(getattr(sc, src)[i]) for i in idx))
                           for sc in arms[arm]]])
        for cat in bfcl.CATEGORIES:
            mine = [r for r in arms[arm][0].bfcl if r["category"] == cat]
            rows.append([r5a_label("bfcl", cat), len(mine),
                         *[sum(is_right(r["outcome"]) for r in sc.bfcl if r["category"] == cat)
                           for sc in arms[arm]]])
        rep.blank()
        rep.note(f"{ARM_NAMES[arm]}:")
        rep.table(["category", "N", *[f"seed {s}" for s in seeds_of[arm]]], rows)
    present = [a for a in ARMS if arms[a]]
    rows = []
    for label, src, cats in LEVEL_ROWS:
        tset = ours_t if src == "ours" else one_t
        field = "kind" if src == "ours" else "subkind"
        idx = [i for i, t in enumerate(tset) if t.get(field) in cats]
        row = [label, len(idx)]
        for a in present:
            ks = [int(sum(right(getattr(sc, src)[i]) for i in idx)) for sc in arms[a]]
            row.append(f"{seed_mean_pct(ks, len(idx)):.1f}")
        rows.append(row)
    rep.blank()
    rep.note("Seed means, % of N (the rows above pooled):")
    rep.table(["level", "N", *[ARM_NAMES[a] for a in present]], rows)
    got = [bad_declines(sc) for a in present for sc in arms[a]]
    rep.kv(DECLINES_LABEL, f"{sum(b for b, _ in got)} of {sum(n for _, n in got)} "
           "(all arms, seeds, sets)")


def _diff(qs, key, arms, a, b) -> S.Diff | None:
    if not arms[a] or not arms[b]:
        return None
    q = qs[key]
    return S.compare(q.q, ARM_NAMES[a], [q.values(sc) for sc in arms[a]], ARM_NAMES[b],
                     [q.values(sc) for sc in arms[b]])


def _r5b(rep, arms, qs) -> dict:
    rep.section("Primaries 1-5 (r5b)")
    rep.note("Points; paired by item over seed means; pairs = each seed pair's own "
             "difference; claim = interval off 0 and every pair's sign agrees.", wrap=True)
    out = {}
    for a, b in COMPARISONS:
        if not arms[a] or not arms[b]:
            continue
        rows = []
        for prim, keys in PRIMARIES:
            for key in keys:
                d = _diff(qs, key, arms, a, b)
                out[(a, b, key)] = d
                if (a, b) == ("rl", "sftsame"):
                    read = (reading_token(S.margin_label(d)) if primary5(f"{prim} {key}")
                            else DESCRIPTION)
                else:
                    read = "claim" if d.claim else "-"
                rows.append([f"{prim} {key}", _pts(d.diff), _iv(d), f"{d.half_width:.1f}",
                             _pairs(d), read])
        rep.blank()
        rep.note(f"{ARM_NAMES[a]} - {ARM_NAMES[b]}:")
        rep.table(["primary, quantity", "diff", "95% interval", "hw", "pairs",
                   "reading" if (a, b) == ("rl", "sftsame") else "claim"], rows)
    if ("rl", "sftsame", "D_R") in out:
        rep.note("Primary 5 (RL - SFT-same), reading at M = 5 points: match = interval "
                 "inside +/- 5; differ = interval off 0; both = both hold; can't tell = "
                 "neither. hw = the interval's half-width. "
                 "Read on rows 2 and 4, and on primary 3's D_R, D_near and their c+ "
                 "and c- (R, near-miss pairs) separately, as fixed in advance. The rows "
                 "marked descr. (row 1, declining on R, the whole one-tool test) are "
                 "description only.", wrap=True)
    return out


def _arm_means(arms, qs, keys):
    out = {}
    for arm in ARMS:
        if arms[arm]:
            out[arm] = {k: 100 * qs[k].q.value(S.seed_mean([qs[k].values(sc)
                                                             for sc in arms[arm]]))
                        for k in keys}
    return out


def _r5c(rep, root, arms, qs, one_t, bfcl_rows, sets) -> float:
    """r5c: discrimination per arm with the shortcut rows; returns the bar (domain
    identity's D_R, points)."""
    rep.section("Read the tool or flip the rule (r5c)")
    keys = ("1t c+", "1t c-", "1t D", "c+ on R", "c- on R", "D_R", "D_near")
    means = _arm_means(arms, qs, keys)
    rows = [[ARM_NAMES[a], *[_pts(m[k], k.startswith("D") or k == "1t D") for k in keys]]
            for a, m in means.items()]
    bar = math.nan
    for name, rule in SC.ALL_RULES.items():
        sc = SC.rule_scores(one_t, rule)
        if name == "domain identity":
            bar = 100 * sc.reading.d
        rows.append([name[:18], *[_pts(100 * x, k.startswith("D") or k == "1t D") for x, k in
                                  zip((sc.whole.c_plus, sc.whole.c_minus, sc.whole.d,
                                       sc.reading.c_plus, sc.reading.c_minus, sc.reading.d,
                                       sc.near.d), keys, strict=True)]])
    rep.table(["arm or rule", "c+", "c-", "D", "c+ R", "c- R", "D_R", "D_near"], rows)
    rep.note("Ours one-tool, points, seed means. c+ / c- = call rate where a call is / "
             "isn't needed; D = c+ - c-; R = the reading-required subset, per job; D_near "
             "= operation-verb fits vs near misses, per family. Rows below the arms score "
             "a rule as if it were a model: verb only, job identity and domain identity are "
             "the shortcut controls (domain identity's D_R is the verdict's bar); tool-name "
             "overlap is descriptive; call iff tricky checks R's phrasing.", wrap=True)
    rep.kv("the bar (domain identity's D_R)", _pts(bar))
    # per family
    fam_rows = []
    near = qs["D_near"]
    per_arm = {a: S.seed_mean([near.values(sc) for sc in arms[a]]) for a in ("start", "rl")
               if arms[a]}
    fams = near.q.strata_used()
    cells = near.q.cells()
    below = {a: 0 for a in per_arm}
    for f in fams:
        row = [f[:21], len(cells[(f, S.PLUS)]), len(cells[(f, S.MINUS)])]
        for a, v in per_arm.items():
            cp = 100 * sum(v[i] for i in cells[(f, S.PLUS)]) / len(cells[(f, S.PLUS)])
            cm = 100 * sum(v[i] for i in cells[(f, S.MINUS)]) / len(cells[(f, S.MINUS)])
            below[a] += cp <= cm
            row.append(f"{cp:.0f}/{cm:.0f}")
        fam_rows.append(row)
    if fam_rows:
        rep.blank()
        rep.table(["family (D_near)", "n+", "n-", *[f"{ARM_NAMES[a]} c+/c-" for a in per_arm]],
                  fam_rows)
        rep.kv("families with c+ <= c-", ", ".join(f"{ARM_NAMES[a]} {n} of {len(fams)}"
                                                    for a, n in below.items()))
    # BFCL
    rep.blank()
    bkeys = ("BFCL c+ s+p", "BFCL c- irr", "BFCL D")
    bm = _arm_means(arms, qs, bkeys)
    rows = [[ARM_NAMES[a], *[_pts(m[k], k == "BFCL D") for k in bkeys]] for a, m in bm.items()]
    rows += _bfcl_refs(root, qs, bfcl_rows, sets)
    rep.table(["BFCL (transfer)", "c+ simple+par", "c- irrelevance", "D"], rows)
    rep.note("BFCL: c+ = calls on the one-function call items (simple + parallel), c- = "
             "calls on irrelevance; transfer, no verdict. References from post 9's saved "
             "replies on the same items: untrained Instruct (greedy), the one-tool rerun "
             "(seeds 1-3).", wrap=True)
    return bar


def _bfcl_refs(root, qs, bfcl_rows, sets) -> list[list]:
    from .rlscore import read_jsonl

    if sets != "test":
        return [["(references: test sets only)", "", "", ""]]
    out = []
    for name, paths in (("untrained Instruct", [root / UNTRAINED_BFCL]),
                        ("one-tool rerun", [root / ONETOOL_BFCL.format(s) for s in SEEDS])):
        if not all(p.exists() for p in paths):
            out.append([name, "-", "-", "-"])
            continue
        per_seed = []
        for p in paths:
            got = {r["id"]: r for r in read_jsonl(p)}
            if not all(r["id"] in got for r in bfcl_rows):
                per_seed = None
                break
            per_seed.append(Scored(name, [], [], [got[r["id"]] for r in bfcl_rows], None))
        if per_seed is None:
            out.append([name, "(other items)", "", ""])
            continue
        vals = []
        for k in ("BFCL c+ s+p", "BFCL c- irr", "BFCL D"):
            q = qs[k]
            vals.append(_pts(100 * q.q.value(S.seed_mean([q.values(sc) for sc in per_seed])),
                             k == "BFCL D"))
        out.append([name, *vals])
    return out


def _sensitivity(rep, root, arms, ours_t, one_t, bfcl_rows, sets) -> dict:
    from .rlscore import read_jsonl

    rep.section("Sensitivity: without whole-task repeats of one-tool train")
    train = read_jsonl(root / "data" / "tasks" / "onetool-train.jsonl")
    drop = repeat_ids(one_t, train)
    rep.kv("one-tool items left out", f"{len(drop)} of {len(one_t)}")
    qs = quantities(ours_t, one_t, bfcl_rows, drop)
    rows = []
    out = {}
    for key in ("D_R", "D_near"):
        m = _arm_means(arms, qs, (key,))
        row = [key, *[_pts(m[a][key]) if a in m else "-" for a in ("start", "rl")]]
        d = _diff(qs, key, arms, "rl", "start")
        row += ["-", "-"] if d is None else [_pts(d.diff), _iv(d)]
        out[key] = d
        rows.append(row)
    rep.table(["quantity", "start", "RL", "RL - start", "95% interval"], rows)
    rep.note("A test item whose job, values (a date counted once however written) and "
             "offered tool all occur in one-tool train has the same right answer there, "
             "so memorizing it could only inflate D_R and D_near; these rows "
             "leave such items out.", wrap=True)
    del sets
    return out


def _r5d(rep, arms, ours_t, sets, quick) -> None:
    from collections import Counter

    from . import bfcl
    from .checkers import check_reply
    from .classify import CALL_OUTCOMES, NO_FIT_OUTCOMES
    from .rlscore import bfcl_items
    from .tagfree import read

    rep.section("Six outcomes, strict and tag-free (r5d)")
    items = bfcl_items(sets, quick)
    call = [i for i, t in enumerate(ours_t) if t["kind"] != tasks.NO_FIT]
    present = [a for a in ARMS if arms[a]]
    for src in ("ours", "bfcl"):
        table = {}
        for reading in ("strict", "tagfree"):
            for a in present:
                c = Counter()
                for sc in arms[a]:
                    if src == "ours":
                        for i in call:
                            r = sc.ours[i]
                            o = r["outcome"] if reading == "strict" else check_reply(
                                read(r["reply"], reading), ours_t[i]["reference"]).outcome
                            c[o] += 1
                    else:
                        rows = [dict(r, reply=read(r["reply"], reading)) for r in sc.bfcl]
                        for cat, its in items.items():
                            mine = [r for r in rows if r["category"] == cat]
                            bfcl.rejudge(its, [[r] for r in mine])
                            c.update(r["outcome"] for r in mine)
                table[(reading, a)] = {k: v / len(arms[a]) for k, v in c.items()}
        outs = CALL_OUTCOMES + (NO_FIT_OUTCOMES if src == "bfcl" else ())
        rows = []
        for o in outs:
            rows.append([o, *[f"{table[('strict', a)].get(o, 0):.0f}/"
                                   f"{table[('tagfree', a)].get(o, 0):.0f}" for a in present]])
        rep.blank()
        rep.note(("Ours, call tasks" if src == "ours" else "BFCL, pooled") +
                 ": replies, seed mean, strict/tag-free")
        rep.table(["outcome", *[ARM_NAMES[a] for a in present]], rows)


def verdict_inputs(qs, runs: list[Scored], start_runs: list[Scored], bar: float,
                   name: str = "RL") -> S.VerdictInputs:
    """What the verdict reads for one arm (``runs``, seed N paired with ``start_runs``'
    seed N): D_near and D_R at the arm, and its changes from the start."""
    def at(key):
        q = qs[key]
        return S.one_arm(q.q, [q.values(sc) for sc in runs])

    def change(key):
        q = qs[key]
        return S.compare(q.q, name, [q.values(sc) for sc in runs], "start",
                         [q.values(sc) for sc in start_runs])
    return S.VerdictInputs(at("D_near"), change("D_near"), at("D_R"), bar,
                           change("R no-fit decl"), change("c+ on R"), change("D_R"))


def _print_verdict(rep, vin: S.VerdictInputs, v: S.Verdict, who: str, label: str,
                   tail: str = "") -> None:
    rep.table(["condition", "holds"], [[text, "yes" if ok else "no"]
                                       for text, ok in v.conditions])
    rep.kv(f"D_R at {who}", "{:+.1f} [{:+.1f}, {:+.1f}]; seeds {}".format(
        vin.d_r_rl[0], vin.d_r_rl[1], vin.d_r_rl[2], " ".join(f"{x:+.0f}"
                                                               for x in vin.d_r_rl[3])), wrap=True)
    rep.kv(f"D_near at {who}", "{:+.1f} [{:+.1f}, {:+.1f}]; seeds {}".format(
        vin.d_near_rl[0], vin.d_near_rl[1], vin.d_near_rl[2],
        " ".join(f"{x:+.0f}" for x in vin.d_near_rl[3])), wrap=True)
    rep.kv(label, v.name + tail, wrap=True)


VERDICT_ORDER = ("Evaluated in order: " + "; ".join(name for name, _, _ in S.VERDICT_RULES)
                 + ". The first that holds is printed.")


def _verdict(rep, arms, qs, diffs, bar, complete, quick) -> str | None:
    rep.section("The verdict (two levels, fixed in advance)")
    if not (arms["rl"] and arms["start"]):
        rep.note("No RL arm scored: no verdict.")
        return None
    if not complete and not quick:
        rep.note("Withheld: the verdict needs seeds 1-3 of every arm.")
        return None
    vin = verdict_inputs(qs, arms["rl"], arms["start"], bar)
    v = S.verdict(vin)
    _print_verdict(rep, vin, v, "RL", "verdict", " (quick: a pipeline check)" if quick else "")
    rep.note(VERDICT_ORDER, wrap=True)
    del diffs
    return v.name


def kl32_mean(base: Path, lab: dict) -> tuple[float, list[tuple[int, float | None, str]]]:
    """Rule 4's KL: the mean over the RL seeds (those with a finished run) of each run's
    ``kl32.json`` exact per-token KL; NaN if any of them has none, or one whose
    ``adapter_sha256`` is not its run.json's (refused: another adapter's KL). Also per
    seed: (seed, value or None, why it is None)."""
    per = []
    for seed in SEEDS:
        d = base / lab["rl"](seed)
        if not (d / "run.json").exists():
            continue
        f = d / "kl32.json"
        if not f.exists():
            per.append((seed, None, "kl32.json missing"))
            continue
        got = json.loads(f.read_text())
        want = json.loads((d / "run.json").read_text()).get("adapter_sha256")
        if got.get("adapter_sha256") != want:
            per.append((seed, None, "kl32.json is another adapter's (refused)"))
            continue
        per.append((seed, got["kl_token_mean"], ""))
    if not per or any(v is None for _, v, _ in per):
        return math.nan, per
    return sum(v for _, v, _ in per) / len(per), per


def _r7a(rep, root, verdict_name, diffs, kl50, complete, quick, sets, base, lab) -> None:
    rep.section("Stage 2: the rule's choice (r7a)")
    if verdict_name is None or sets != "test":
        rep.note("Not read here (it needs the verdict on the test sets).")
        return
    m1 = root / "outputs" / f"milestone1{'-quick' if quick else ''}.json"
    if not m1.exists():
        rep.note(f"{m1.name} is missing: rule 3's gate figure comes from Milestone 1. "
                 "Not read.", wrap=True)
        return
    m = json.loads(m1.read_text())
    p5 = {k: S.margin_label(d) for (a, b, k), d in diffs.items()
          if (a, b) == ("rl", "sftsame") and k in PRIMARY5}
    kl32, per = kl32_mean(base, lab)
    r = S.stage2_rule(verdict_name, m["gate"]["final_groups"], p5, kl32,
                      kl_logged=kl50 if kl50 is not None else math.nan)
    for k, v in r.lines:
        rep.kv(k, v, wrap=True)
    rep.kv("KL fp32 per RL seed", ", ".join(
        f"{sd}: {why if v is None else f'{v:.3g}'}" for sd, v, why in per) or "none",
        wrap=True)
    rep.note("KL fp32: grpo-kl32, exact KL(RL || start) per reply token over each RL "
             "seed's last 50 steps, recomputed in float32 (kl32.json). The logged KL is "
             "training's own k3 in its dtype: with |B| ~ 1e-5 the bf16 logged KL reads "
             "about the same whatever the movement (measured separately, on the Mac in "
             "bf16); not usable for rule 4.", wrap=True)
    rep.kv("fired", S.RULE_TEXT[r.fired], wrap=True)
    if r.design is None:
        bad = [f"seed {sd}: {why}" for sd, v, why in per if v is None] or [
            "no RL run with a finished run.json"]
        rep.kv("stage-2 design", "undecided: nothing written", wrap=True)
        rep.kv("why", "; ".join(bad) + " (run grpo-kl32 on it)", wrap=True)
        old = base / "stage2-design.txt"
        if old.exists() and not quick:  # an earlier report's design is not this one's
            old.unlink()
            rep.kv("removed", "an earlier outputs/grpo/stage2-design.txt", wrap=True)
        return
    rep.kv("stage-2 design", r.design)
    if complete and not quick:
        (base / "stage2-design.txt").write_text(r.design + "\n")
        rep.kv("written to", "outputs/grpo/stage2-design.txt")
    elif quick:
        (base / "stage2-design.txt").write_text(r.design + "\n")
        rep.note("(quick: written to the quick tree for the pipeline check)")


# -- stage 2: what the one change did (r7b) ----------------------------------------------

R7B_TITLE = "Stage 2: what the one change did (r7b)"
# Each design's name in r7b's tables (short: the comparison note reads "<name> - RL:")
# and in words.
ABLATION_NAMES = {"partial": "partial", "g16": "G=16", "beta0": "beta=0"}
ABLATION_WORDS = {"partial": "a partial-credit reward (name-gated)",
                  "g16": "16 replies per prompt and 8 prompts per step (main RL: 8 and 16, "
                         "the same 128 replies per step)",
                  "beta0": "no KL penalty (beta = 0)"}
FITS_RIGHT = "1t fits right"
SIGNED = ("D_R", "D_near", "1t D", "BFCL D")  # differences of two rates: printed with a sign
# r7b's level rows: r5b's row names (primary and quantity), plus one-tool fits right (no
# primary, r5a's level), in this order.
LEVEL7_KEYS = ("1 ours call right", "2 ours no-fit decl", FITS_RIGHT, "3 D_R", "3 c+ on R",
               "3 c- on R", "3 D_near", "3 c+ near", "3 c- near", "4 BFCL c+ s+p",
               "4 BFCL c- irr", "4 BFCL D")


def fits_right_q(one_t: list[dict]) -> Q:
    """Right on the one-tool test's fits items (plain + operation verb): r5a's 'one tool,
    fits, right' level as a quantity. Pure."""
    idx = [i for i, t in enumerate(one_t) if t.get("subkind") in (ot.PLAIN, ot.VERB)]
    return Q(FITS_RIGHT, "onetool", tuple(idx), right, S.Quantity(FITS_RIGHT,
                                                                   ("x",) * len(idx)))


def row_key(label: str) -> str:
    """'3 D_R' -> 'D_R' (the quantity's key in :func:`quantities`). Pure."""
    head, _, rest = label.partition(" ")
    return rest if head.isdigit() else label


def paired_seeds(ablation: list[int], *others: list[int]) -> list[int]:
    """The ablation's seeds that every other arm also has: seed N pairs with seed N only.
    Pure."""
    return [s for s in ablation if all(s in o for o in others)]


@dataclass(frozen=True)
class Level:
    """One arm on one quantity, in points: items read, the value over seed means, and
    each seed's own value."""

    n: int
    mean: float
    seeds: tuple[float, ...]


def arm_level(q: Q, runs: list[Scored]) -> Level:
    per = [q.values(sc) for sc in runs]
    return Level(q.q.n, 100 * q.q.value(S.seed_mean(per)),
                 tuple(100 * q.q.value(p) for p in per))


def ablation_diffs(qs: dict[str, Q], keys, abl: list[Scored], rl: list[Scored],
                   name: str) -> dict[str, S.Diff]:
    """Ablation - main RL on each quantity, seed N of one paired with seed N of the other
    (the lists in seed order, the same seeds)."""
    if len(abl) != len(rl) or not abl:
        raise ValueError("the ablation and main RL must have the same seeds")
    return {k: S.compare(qs[k].q, name, [qs[k].values(sc) for sc in abl], "RL",
                         [qs[k].values(sc) for sc in rl]) for k in keys}


def _r7b(rep, base, start_name, tags, arms, seeds_of, qs, fits_q, bar, main_verdict,
         quick, sets) -> None:
    from .rlrun import run_ablation
    from .rlscore import arm_label

    rep.section(R7B_TITLE)
    f = base / "stage2-design.txt"
    if not f.exists():
        rep.note("No stage-2 design chosen yet (r7a writes it): nothing to compare.",
                 wrap=True)
        return
    design = f.read_text().strip()
    if design not in G.STAGE2:
        sys.exit(f"grpo-report refuses: stage2-design.txt says {design!r}")
    runs, seeds = [], []
    for seed in SEEDS:
        label = arm_label(start_name, "rl", seed, design, tags.get("rl", ""))
        sc = load_scored(base / label / f"score-{sets}", label)
        if sc is None:
            continue
        got = run_ablation(json.loads((base / label / "run.json").read_text()), quick)
        if got != design:
            sys.exit(f"grpo-report refuses: {label}'s settings are "
                     f"{got or 'the main run'}'s, not {design}'s")
        runs.append(sc)
        seeds.append(seed)
    if runs:
        problems = same_items({"start": arms["start"][:1], "ablation": runs})
        if problems:
            sys.exit("grpo-report refuses: " + "; ".join(problems))
    print_r7b(rep, design, runs, seeds, arms, seeds_of, qs, fits_q, bar, main_verdict)


def print_r7b(rep, design: str, runs: list[Scored], seeds: list[int], arms, seeds_of, qs,
              fits_q: Q, bar: float, main_verdict: str | None) -> dict[str, S.Diff]:
    """r7b from scorings already loaded: levels per arm, ablation - main RL on every
    primary 1-4 row, and the ablation's own verdict (seeds 1-3 only)."""
    name = ABLATION_NAMES[design]
    rep.kv("stage-2 design", design)
    rep.kv("the one change", ABLATION_WORDS[design], wrap=True)
    pair = paired_seeds(seeds, seeds_of["rl"], seeds_of["start"])
    if not pair:
        rep.note("No ablation seed is scored with its main RL seed yet: nothing to "
                 "compare.", wrap=True)
        return {}
    complete = pair == list(SEEDS)
    rep.kv("seeds paired", " ".join(map(str, pair)) + f" ({name} seed N with RL seed N)",
           wrap=True)
    rep.kv("status", "seeds 1-3: complete" if complete else
           f"seeds {len(pair)} of {len(SEEDS)}: interim, no claim")

    def pick(arm_runs, arm_seeds):
        return [arm_runs[arm_seeds.index(s)] for s in pair]
    abl = pick(runs, seeds)
    rl = pick(arms["rl"], seeds_of["rl"])
    start = pick(arms["start"], seeds_of["start"])
    allq = dict(qs, **{FITS_RIGHT: fits_q})
    rep.blank()
    rep.note("Levels, points: seed means and each seed (c+ / c- = call rates where a call "
             "is / isn't needed; D = c+ - c-; rows as r5b names them).", wrap=True)
    for who, arm_runs in (("RL", rl), (name, abl)):
        rows = []
        for label in LEVEL7_KEYS:
            lv = arm_level(allq[row_key(label)], arm_runs)
            signed = row_key(label) in SIGNED
            rows.append([label, lv.n, _pts(lv.mean, signed),
                         *[_pts(x, signed) for x in lv.seeds]])
        rep.blank()
        rep.note(f"{who}, levels:")
        rep.table(["level", "N", "mean", *[f"seed {s}" for s in pair]], rows)
    keys = [k for _, ks in PRIMARIES for k in ks]
    diffs = ablation_diffs(qs, keys, abl, rl, name)
    rows = []
    for prim, ks in PRIMARIES:
        for key in ks:
            d = diffs[key]
            rows.append([f"{prim} {key}", _pts(d.diff), _iv(d), f"{d.half_width:.1f}",
                         _pairs(d), "claim" if complete and d.claim else "-"])
    rep.blank()
    rep.note(f"{name} - RL:")
    rep.table(["primary, quantity", "diff", "95% interval", "hw", "pairs", "claim"], rows)
    rep.note("Points; paired by item over seed means; pairs = each seed pair's own "
             "difference; claim = interval off 0 and every pair's sign agrees" +
             (", read only with seeds 1-3." if complete else
              "; none is read before seeds 1-3."), wrap=True)
    rep.blank()
    if complete:
        vin = verdict_inputs(qs, abl, start, bar, name)
        v = S.verdict(vin)
        _print_verdict(rep, vin, v, name, f"verdict at {name}")
        rep.note(VERDICT_ORDER, wrap=True)
    else:
        rep.kv(f"verdict at {name}", f"withheld (seeds {len(pair)} of {len(SEEDS)})")
    rep.kv("verdict at RL (above)", main_verdict or "withheld", wrap=True)
    return diffs
