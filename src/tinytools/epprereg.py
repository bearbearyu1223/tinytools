"""Post 11's pre-registration (plan §3b, §3f, §3h, §3i, §6): ``tinytools ep-prereg``. No
model is loaded. It refuses to overwrite an existing ``outputs/prereg.json`` or
``outputs/prereg.txt`` (the record made before the main runs) unless ``--force``
(:func:`existing_record`).

**What it records**, each value with its source, before any main run: E (steps and
episodes), G, pairs a step, lr, SFT epochs, the token budgets, the LoRA settings, KL beta
and clip (:data:`epgrpo.MAIN`, :func:`epsft.sft_settings`); the start adapter's tensors
sha256 (:data:`gates.START_SHA`, checked against the file when it is there); each seed's
schedule at E (:func:`curriculum.for_seed`: the (task, start state) pairs per step, its
sha256 and L/X/R counts, the budget checkpoints' steps and SFT->RL's halves); the gate
readings and branches of Milestone 1's CUDA gate report (:func:`gate_readings`, parsed
from the capture, beside the code's branch constants, each compared); the Milestone 1
measurements the sizing uses (:func:`m1_step_seconds` over the fp32 step records,
item (5)'s generation, item (9)'s seconds an episode scored), with every file's sha256;
the experiment split (:func:`sizing`, :func:`experiment_toml`) with each experiment's
hours at the median and the p95, ``max_hours``, the cap, the worst case and the sum over
all twelve against what is left of post 11's Lambda cap; the verdict rules' text and its
sha256 (:func:`verdict_rules_text`); episode-view's selection rule
(:data:`EPISODE_VIEW_RULE`); and what is still open (:data:`OPEN`).

**The experiment split** (§3h, D9: launched one at a time, ``sft`` before ``sftrl`` for
each seed): per seed N, ``post11-seedN-rl`` (RL, then its scorings at E, E/4, E/2),
``-control`` (the shuffle control, scored at E), ``-sft`` (the start sampled on seed N's
pairs, the five SFT trainings, their scorings; seed 1 also scores the start once) and
``-sftrl`` (SFT->RL's RL half from ``inputs/post11/seedN/sftrl-sft-adapter.safetensors``,
SFT-success at E/2 from the ``sft`` experiment, committed between launches; scored at E).
Hours per experiment (:func:`experiment_parts`, epstats' cost model): its GRPO steps x
s/step, the sampling's steps x generation s/step, :data:`epstats.SFT_TRAININGS_H` for the
five SFT trainings, its scored episodes (:data:`epstats.SCORED_TRAINED` +
:data:`epstats.SCORED_HELDOUT` an arm at E, :data:`epstats.SCORED_HELDOUT` a budget
checkpoint) x s an episode, plus :data:`SETUP_H` setup. At the median: s/step the fp32
median, generation item (5)'s; at the p95: s/step the p95, generation scaled by p95 /
median (as :func:`epstats.fit_steps`). ``max_hours`` is the p95 hours rounded up to 0.1 h
(at most :data:`MAX_EXPERIMENT_H`), ``expected_hours`` the median's rounded up to 0.1 h,
``cap_usd`` the worst case (``max_hours`` x price, :class:`lambda_run.Estimate`'s cents
rounding) rounded up to the dollar.

**Exit 1** (after writing both files) when a check fails: a schedule holds a gate task
or a bad start, the gate report disagrees with the code's branches, a pinned setting
disagrees with Milestone 1's pick, an experiment's ``max_hours`` passes 6 h, or the
twelve worst cases pass what is left of the cap.

Pure parts (:func:`experiment_parts`, :func:`sizing`, :func:`ceil_to`,
:func:`experiment_commands`, :func:`experiment_fetch`, :func:`experiment_toml`,
:func:`gate_readings`, :func:`verdict_rules_text`, :func:`schedule_record`) are tested in
``tests/test_epprereg.py``, which also checks every committed experiment file is
:func:`experiment_toml`'s text.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path

from . import curriculum as C
from . import epgrpo as P
from . import epsft as F
from . import epstats as X
from . import gates as G

# Milestone 1's records (attempt 3, resumed from attempt 2's items (1)-(3)).
M1_RUN = "runs/2026-12-12-post11-milestone1"
M1_EARLIER = "runs/2026-12-11-post11-milestone1-2"
M1_RECORD = "outputs/milestone11-m1.json"
M1_PRICES = "outputs/m1/prices.txt"
M1_GATE_REPORT = "outputs/m1/gate-report.txt"
# Every fp32 ep-grpo run Milestone 1 timed (scripts/m1_prices.py reads the same list).
M1_FP32_RUNS = ("rl-seed1-lr3e-5", "rl-seed1-lr1e-5", "rl-seed1-det-a", "rl-seed1-det-b",
                "rl-seed1-det-resume", "control-seed1-m1", "rl-seed1-lonly-m1",
                "sftrl-seed1-m1")

POST = 11
INSTANCE = "gpu_1x_a100_sxm4"  # 40 GB; Milestone 1 measured on it
SETUP_H = 0.4  # per experiment (§3h: "+0.4 h setup each")
MAX_EXPERIMENT_H = 6.0  # every experiment fits 6 h at the p95 (§3h)
BATCH = 64  # rows per decode batch, as Milestone 1 timed
SEEDS = G.SCHEDULE_SEEDS
KINDS = ("rl", "control", "sft", "sftrl")  # launch order within a seed (D9)
START_SCORED_SEED = 1  # the start is scored once, in this seed's sft experiment
SFT_INPUT = "inputs/post11/seed{seed}/sftrl-sft-adapter"  # + .safetensors / .sha256
EPISODE_VIEW_RULE = ("the first held-out task in id order where RL and SFT-success "
                     "differ, seed 1")
# Comments in the code that named T-PR and what T-PR did with each.
TPR_FIXED = (
    ("epgrpo.Settings.steps", "20 (Milestone 1's runs) -> E_STEPS = 70"),
    ("epsft.EPOCHS", "1, the placeholder's value, now Milestone 1 item (4)'s pick"),
    ("cli ep-grpo/ep-sample --steps help", "default E = 70"),
    ("cli ep-sft --epochs", "default epsft.EPOCHS (was a literal 1, 'until T-PR')"),
    ("episodes.MAX_TURNS", "6, the placeholder's value: the gates, Milestone 1 and the "
     "sizing all ran at 6 turns"),
)
OPEN: tuple = ()
DEADLINE = '"$TINYTOOLS_DEADLINE_EPOCH"'
EXPORT = "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
# The start (force-added, D24 (ii)) must be the real file with the pinned tensors (an LFS
# pointer fails here, before any download); post11-milestone1.toml's check.
START_CHECK = ("uv run python -c \"from pathlib import Path; from tinytools import fp32start "
               "as S, gates as G, train as T; from tinytools.lora import load_adapter; d = "
               "T.tensors_sha256(load_adapter(S.start_adapter(Path.cwd(), False))[0]); "
               "print('start adapter tensors sha256', d[:12]); assert d == G.START_SHA, d\"")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def m1_step_seconds(dirs: list[Path]) -> tuple[list[float], list[Path]]:
    """(every fp32 step's generation + update seconds, the files read): each of
    :data:`M1_FP32_RUNS` from the first run directory that holds it."""
    out, files = [], []
    for name in M1_FP32_RUNS:
        for d in dirs:
            p = d / "outputs" / "m1-epgrpo" / name / "steps.jsonl"
            if p.exists():
                out += [r["gen_seconds"] + r["update_seconds"]
                        for r in map(json.loads, p.read_text().splitlines())]
                files.append(p)
                break
    return out, files


# -- sizing (pure) ---------------------------------------------------------------------------


def ceil_to(x: float, step: float) -> float:
    """``x`` rounded up to a multiple of ``step`` (float noise ignored). Pure."""
    k = math.ceil(round(x / step, 6))
    return round(k * step, 6)


def experiment_parts(kind: str, seed: int, steps: int, s_step: float, s_gen: float,
                     s_scored: float, l_eps: int = 0) -> dict:
    """One experiment's work (module doc): GRPO steps, sampled steps, SFT hours, scored
    episodes (and their list), and its hours. ``l_eps``: ep-score's descriptive L set,
    scored beside every scoring at E (:func:`_l_episodes`). Pure."""
    arm = X.SCORED_TRAINED + X.SCORED_HELDOUT + l_eps
    checkpoint = X.SCORED_HELDOUT
    grpo = sampled = 0
    sft_h = 0.0
    scorings: list[tuple[str, int]] = []
    if kind in ("rl", "control"):
        grpo = steps
        scorings = [(f"{kind} E", arm)]
        if kind == "rl":
            scorings += [(f"rl {b}", checkpoint) for b in ("E/4", "E/2")
                         if F.steps_upto(steps, b) in P.budget_steps(steps)]
    elif kind == "sft":
        sampled = steps
        sft_h = X.SFT_TRAININGS_H
        scorings = [("success E", arm), ("success E/4", checkpoint),
                    ("success E/2", checkpoint), ("unfiltered E", arm), ("oracle E", arm)]
        if seed == START_SCORED_SEED:
            scorings.append(("start", arm))
    elif kind == "sftrl":
        grpo = steps - steps // 2  # the schedule's second half (curriculum.Schedule.half)
        scorings = [("sftrl E", arm)]
    else:
        raise ValueError(f"no experiment kind {kind!r}")
    episodes = sum(n for _, n in scorings)
    seconds = grpo * s_step + sampled * s_gen + sft_h * 3600 + episodes * s_scored
    return {"grpo_steps": grpo, "sampled_steps": sampled, "sft_hours": sft_h,
            "scorings": scorings, "scored_episodes": episodes,
            "hours": seconds / 3600 + SETUP_H}


@dataclass(frozen=True)
class Sizing:
    name: str
    kind: str
    seed: int
    median_hours: float
    p95_hours: float
    expected_hours: float
    max_hours: float
    worst_usd: float
    cap_usd: int
    grpo_steps: int
    sampled_steps: int
    scored_episodes: int


def worst_usd(price: float, max_hours: float) -> float:
    """The runner's worst case (:attr:`lambda_run.Estimate.worst`: price x max_hours,
    rounded up to the cent). Pure."""
    from .lambda_run import Estimate

    return Estimate("", "", price, max_hours, max_hours, 0.0, 1.0, ()).worst


def experiment_name(seed: int, kind: str) -> str:
    return f"post11-seed{seed}-{kind}"


def sizing(kind: str, seed: int, steps: int, median: float, p95: float, gen: float,
           s_scored: float, price: float = X.PRICE, l_eps: int = 0) -> Sizing:
    """One experiment's hours and dollars (module doc). Pure."""
    at_med = experiment_parts(kind, seed, steps, median, gen, s_scored, l_eps)
    at_p95 = experiment_parts(kind, seed, steps, p95, gen * p95 / max(median, 1e-9),
                              s_scored, l_eps)
    mh = ceil_to(at_p95["hours"], 0.1)
    w = worst_usd(price, mh)
    return Sizing(experiment_name(seed, kind), kind, seed, at_med["hours"],
                  at_p95["hours"], ceil_to(at_med["hours"], 0.1), mh, w,
                  math.ceil(round(w, 6)), at_p95["grpo_steps"], at_p95["sampled_steps"],
                  at_p95["scored_episodes"])


# -- the experiment files (pure) -----------------------------------------------------------


def _tt(*words: str) -> str:
    return "uv run tinytools " + " ".join(words)


def sft_input(seed: int) -> str:
    return SFT_INPUT.format(seed=seed) + ".safetensors"


def sft_check_command(seed: int) -> str:
    """The command that refuses SFT->RL's input unless its bytes match the committed
    sha256 (:func:`check_sha_file`; an LFS pointer fails here too). Pure."""
    return ("uv run python -c \"from pathlib import Path; from tinytools.epprereg import "
            f"check_sha_file; check_sha_file(Path('{sft_input(seed)}'))\"")


def check_sha_file(path: Path) -> None:
    """Exit with a message unless ``path``'s sha256 is the first word of ``path`` with
    ``.sha256`` for its suffix (``shasum -a 256`` output)."""
    want_path = path.with_suffix(".sha256")
    for p in (path, want_path):
        if not p.exists():
            sys.exit(f"refused: no {p}")
    want = want_path.read_text().split()[0].lower() if want_path.read_text().split() else ""
    got = sha256_file(path)
    if got != want:
        sys.exit(f"refused: {path} sha256 {got[:12]}, {want_path.name} says {want[:12]}")
    print(f"{path.name} sha256 {got[:12]} matches {want_path.name}")


def experiment_commands(kind: str, seed: int) -> list[str]:
    """The experiment's command list (module doc). Pure."""
    n = str(seed)
    b = ("--batch-size", str(BATCH), "--skip-done")
    out = [EXPORT, START_CHECK]
    if kind in ("rl", "control"):
        out += [_tt("ep-grpo", "--arm", kind, "--seed", n, *b, "--deadline-epoch", DEADLINE),
                "echo TINYTOOLS_FETCH_NOW",
                _tt("ep-score", "--arm", kind, "--seed", n, *b)]
        if kind == "rl":
            out += [_tt("ep-score", "--arm", "rl", "--seed", n, "--budget", x, *b)
                    for x in ("E/4", "E/2")]
    elif kind == "sft":
        out += [_tt("ep-sample", "--seed", n, *b, "--deadline-epoch", DEADLINE),
                "echo TINYTOOLS_FETCH_NOW"]
        # E/2 first: SFT->RL's SFT phase, the one the next launch needs
        out += [_tt("ep-sft", "--arm", "success", "--seed", n, "--budget", x, "--skip-done")
                for x in ("E/2", "E", "E/4")]
        out += [_tt("ep-sft", "--arm", a, "--seed", n, "--skip-done")
                for a in ("unfiltered", "oracle")]
        out.append("echo TINYTOOLS_FETCH_NOW")
        out += [_tt("ep-score", "--arm", "success", "--seed", n, *(("--budget", x) if x != "E"
                                                                    else ()), *b)
                for x in ("E", "E/4", "E/2")]
        out += [_tt("ep-score", "--arm", a, "--seed", n, *b) for a in ("unfiltered", "oracle")]
        if seed == START_SCORED_SEED:
            out.append(_tt("ep-score", "--arm", "start", *b))
    elif kind == "sftrl":
        out += [sft_check_command(seed),
                _tt("ep-grpo", "--arm", "sftrl", "--seed", n, "--sft-adapter", sft_input(seed),
                    *b, "--deadline-epoch", DEADLINE),
                "echo TINYTOOLS_FETCH_NOW",
                _tt("ep-score", "--arm", "sftrl", "--seed", n, *b)]
    else:
        raise ValueError(f"no experiment kind {kind!r}")
    return out


def _grpo_fetch(label: str) -> list[str]:
    d = f"outputs/epgrpo/{label}"
    return [f"{d}/*.json", f"{d}/*.jsonl", f"{d}/*.safetensors", f"{d}/checkpoint/*",
            f"outputs/ep-grpo-{label}.txt"]


def _score_fetch(label: str) -> list[str]:
    return [f"outputs/epscore/{label}/*", f"outputs/ep-score-{label}.txt"]


def experiment_fetch(kind: str, seed: int) -> list[str]:
    """Every file the experiment's commands write (each command's output paths: ep-grpo's
    run directory, adapters and resume checkpoint, ep-sample's, ep-sft's, ep-score's,
    and each capture). Pure."""
    from .epscore import score_label

    out: list[str] = []
    if kind in ("rl", "control", "sftrl"):
        out += _grpo_fetch(P.label_of(kind, seed, False))
        budgets = ("E", "E/4", "E/2") if kind == "rl" else ("E",)
        for x in budgets:
            out += _score_fetch(score_label(kind, seed, False, x))
    elif kind == "sft":
        s = F.sample_label(seed, False)
        out += [f"outputs/epsft/{s}/*.json", f"outputs/epsft/{s}/*.jsonl",
                f"outputs/ep-sample-{s}.txt"]
        runs = [("success", x) for x in ("E/2", "E", "E/4")] + \
            [("unfiltered", "E"), ("oracle", "E")]
        for a, x in runs:
            lab = F.sft_label(a, seed, False, x)
            out += [f"outputs/epsft/{lab}/*.json", f"outputs/epsft/{lab}/*.jsonl",
                    f"outputs/epsft/{lab}/adapter.safetensors", f"outputs/ep-sft-{lab}.txt"]
        for a, x in [("success", "E"), ("success", "E/4"), ("success", "E/2"),
                     ("unfiltered", "E"), ("oracle", "E")]:
            out += _score_fetch(score_label(a, seed, False, x))
        if seed == START_SCORED_SEED:
            out += _score_fetch(score_label("start", None, False))
    else:
        raise ValueError(f"no experiment kind {kind!r}")
    return out


def setup_record(kind: str, seed: int) -> str:
    """The run record the runner merges into its run.json: the experiment's first run's.
    Pure."""
    if kind == "sft":
        return f"outputs/epsft/{F.sample_label(seed, False)}/run.json"
    return f"outputs/epgrpo/{P.label_of(kind, seed, False)}/run.json"


WHAT = {
    "rl": "RL (ep-grpo --arm rl: GRPO over episodes, real reward, E steps; adapters saved "
          "at E/4 and E/2), then RL scored at E (trained chains, held-out, L) and at its "
          "E/4 and E/2 checkpoints (held-out)",
    "control": "the shuffle control (ep-grpo --arm control: rewards permuted within "
               "each group, the same schedule), then scored at E",
    "sft": "the start sampled at T = 1 on exactly RL seed N's (task, start) pairs, in its "
           "order (ep-sample); the five SFT trainings (SFT-success at E/2, the SFT->RL "
           "input, then E and E/4; SFT-unfiltered; oracle-SFT); then each scored "
           "(SFT-success at E, E/4, E/2; SFT-unfiltered; oracle-SFT)",
    "sftrl": "SFT->RL's RL half (ep-grpo --arm sftrl: SFT-success at E/2 merged onto the "
             "start in fp32, GRPO on the schedule's second half), its input checked "
             "against the committed sha256 first, then scored at E",
}


def _fmt_h(h: float) -> str:
    return f"{h:.2f}"


def experiment_toml(s: Sizing, steps: int, price: float = X.PRICE) -> str:
    """The experiment file's text (module doc). Pure."""
    what = WHAT[s.kind].replace("seed N", f"seed {s.seed}")
    if s.kind == "sft" and s.seed == START_SCORED_SEED:
        what += "; and the start scored once (every seed's reading pairs with it)"
    lines = [
        f"# Post 11's main run, seed {s.seed}, {s.kind} (T-PR, written by tinytools ep-prereg's",
        "# epprereg.experiment_toml; tests/test_epprereg.py checks this file is its text):",
    ]
    lines += ["# " + x for x in textwrap.wrap(what + ".", 86)]
    lines += [
        f"# Settings are epgrpo.MAIN's and epsft's as T-PR fixed them (E = {steps} steps, lr "
        f"{P.MAIN.lr:g}, epochs {F.EPOCHS}, fp32);",
        "# no command passes them, so the commit is the recipe (outputs/prereg.txt).",
        f"# Hours (Milestone 1's fp32 step times, plus {SETUP_H:g} h setup): median "
        f"{_fmt_h(s.median_hours)} h, p95 {_fmt_h(s.p95_hours)} h.",
        f"# Worst case: max_hours x price, {s.max_hours:g} h x ${price:.2f} = "
        f"${s.worst_usd:.2f}.",
        "# Resume: ep-grpo and ep-sample stop before the deadline with a checkpoint (exit "
        "75). Copy the",
        "# fetched runs/<run>/outputs/... into outputs/ (with checkpoint/), commit them and "
        "launch again:",
        "# --skip-done passes what finished. The runner then ends EXIT 1 ('nothing they "
        "wrote matched')",
        "# for the skipped runs' patterns: expected after a relaunch. Never commit a "
        "finished run's",
        "# stale checkpoint/ (.gitignore).",
    ]
    if s.kind == "sftrl":
        lines += [
            f"# Input: {sft_input(s.seed)}, post11-seed{s.seed}-sft's",
            f"# outputs/epsft/{F.sft_label('success', s.seed, False, 'E/2')}/adapter."
            "safetensors, committed with its .sha256 after that",
            "# experiment's fetch (inputs/post11/README.md). Launch after the sft "
            "experiment (D9).",
        ]
    lines += [
        f"#   scripts/lambda.sh estimate {s.name}, then",
        f"#   scripts/lambda.sh run {s.name} --share-laptop-key --approve {s.cap_usd}",
        f'name = "{s.name}"',
        f"post = {POST}",
        f'instance_type = "{INSTANCE}"  # 40 GB, as Milestone 1',
        f"max_hours = {s.max_hours:g}  # the p95's {_fmt_h(s.p95_hours)} h, rounded up to 0.1",
        f"expected_hours = {s.expected_hours:g}  # the median's {_fmt_h(s.median_hours)} h, "
        "rounded up to 0.1",
        f"cap_usd = {s.cap_usd}  # the worst case ${s.worst_usd:.2f}, rounded up",
        "commands = [",
    ]
    for c in experiment_commands(s.kind, s.seed):
        lines.append(f"  {_toml_str(c)},")
    lines += ["]", "fetch = ["]
    lines += [f'  "{p}",' for p in experiment_fetch(s.kind, s.seed)]
    lines += ["]", f'setup_record = "{setup_record(s.kind, s.seed)}"', ""]
    return "\n".join(lines)


def _toml_str(c: str) -> str:
    """A TOML string for a command: literal ('...') unless it holds a single quote."""
    if "'" not in c:
        return f"'{c}'"
    return json.dumps(c)


# -- the gate report (pure) ------------------------------------------------------------------

_VALUE_AT = 37  # Report.kv's value column (2 + 34 + 1)
_ITEM = re.compile(r"^(G[12](\.\d[a-z]?)?)( |$)")
_BRANCH_ROW = re.compile(r"^  (F1|F2|F3|F4|F5 ask|F5 twin) +(.+?) +(yes|no)$")


def gate_readings(text: str) -> dict:
    """The gate report's G1 and G2 items ({label: {threshold, reading, status, dev}}), the
    two verdict lines and the 90%+ branch rows, read from :meth:`Report.kv`'s layout.
    Pure."""
    items: dict[str, dict] = {}
    verdicts: dict[str, str] = {}
    near: dict[str, str] = {}
    cur: dict | None = None
    last: tuple[dict, str] | None = None
    for line in text.splitlines():
        m = _BRANCH_ROW.match(line)
        if m:
            near[m.group(1)] = m.group(3)
            cur = last = None
            continue
        if set(line.strip()) == {"-"}:
            cur = last = None
            continue
        label, value = line[:_VALUE_AT].strip(), line[_VALUE_AT:].strip()
        if not label:
            if last is not None and value:
                d, k = last
                d[k] = f"{d[k]} {value}"
            continue
        im = _ITEM.match(label)
        if im and line.startswith("  G") and line[35:37] == "  ":
            if im.group(1) in ("G1", "G2") and label == im.group(1):
                verdicts[label] = value
                cur, last = None, (verdicts, label)
            else:
                cur = items.setdefault(label, {"threshold": value})
                last = (cur, "threshold")
            continue
        if cur is not None and label in ("reading", "status", "dev, rule v4"):
            key = "dev" if label.startswith("dev") else label
            cur[key] = value
            last = (cur, key)
            continue
        cur = last = None
    return {"items": items, "verdicts": verdicts, "near_all": near}


def gate_checks(g: dict) -> list[tuple[str, str, bool]]:
    """(check, what the report reads, agrees) for the gates and the branches the code
    applies (:data:`curriculum.D15_FIRED`, :data:`curriculum.NEAR_ALL_KINDS`). Pure."""
    v, it = g["verdicts"], g["items"]
    d15 = next((x for k, x in it.items() if k.startswith("G1.4 injected")), {})
    out = [("G1 passes", v.get("G1", "missing"), v.get("G1", "").startswith("PASS")),
           ("G2 passes", v.get("G2", "missing"), v.get("G2", "").startswith("PASS")),
           ("D15 fires (curriculum.D15_FIRED " + str(C.D15_FIRED) + ")",
            d15.get("status", "missing"),
            ("D15 fires" in d15.get("status", "")) == C.D15_FIRED and bool(d15)),
           ("no 90% branch (curriculum.NEAR_ALL_KINDS empty)",
            ", ".join(f"{k} {x}" for k, x in g["near_all"].items()) or "missing",
            len(g["near_all"]) == 6 and
            sorted(k for k, x in g["near_all"].items() if x == "yes") ==
            sorted(C.NEAR_ALL_KINDS))]
    return out


# -- the verdict rules (pure) ----------------------------------------------------------------


def verdict_rules_text() -> str:
    """The pre-registered reading as :mod:`tinytools.epstats` codes it, one rule a line:
    the margin, the conditions, the outcomes in order (first that holds), the
    precondition, the second dimension, the qualifiers and the gate branches. Its sha256
    pins it. Pure."""
    lines = [f"margin M = {X.MARGIN:g} points; bootstrap {X.S.RESAMPLES} resamples, "
             f"{X.S.LEVEL}%, seed {X.S.BOOT_SEED}; seeds {X.N_SEEDS}"]
    lines += [f"condition {k}: {X.COND_TEXT[k]}" for k in X.COND_KEYS]
    for i, (name, need, not_all) in enumerate(X.VERDICT_RULES, 1):
        cond = " and ".join(need) or "nothing"
        if not_all:
            cond += " and not " + " and ".join(not_all)
        lines.append(f"outcome {i}: {name} <- {cond}: {X.STORY[name]}")
    lines.append(f"precondition fails (pre false) on outcomes {', '.join(X.RL_AHEAD)}: "
                 f"{X.LOOP}: {X.STORY[X.LOOP]}")
    lines.append(f"precondition unread: an RL-ahead outcome reads {X.CANT} ({X.PRE_UNREAD})")
    lines.append(f"second dimension (oracle-SFT - SFT-success): differs above -> "
                 f"{X.HELPED}; matches or matches, differs -> {X.SOURCE_SAME}; else "
                 f"{X.CANT}")
    lines.append(f"qualifier: {X.TRAINED_ONLY} <- RL - SFT-success differs above on "
                 "primary 2 and not on primary 1")
    lines.append(f"qualifier: {X.STILL_IMPROVING} <- last-50 slope interval above 0 and "
                 "every seed's slope above 0")
    lines.append(f"qualifier (asking line): {X.ASKS_UNAMBIGUOUS} <- the arm's F1-F4/H1-H4 "
                 "question rate minus the start's, interval above 0")
    for b, fired, what in X.BRANCHES:
        lines.append(f"branch: {b}: {'fired' if fired else 'not fired'}: {what}")
    return "\n".join(lines) + "\n"


# -- the schedules (pure given the pool) ----------------------------------------------------


def schedule_record(sched: C.Schedule, gate_ids: set[str]) -> dict:
    """A seed's schedule as the prereg records it. Pure."""
    from collections import Counter

    c = Counter(p.start for p in sched.pairs)
    n = len(sched)
    return {"seed": sched.seed, "steps": n, "per_step": sched.per_step,
            "l_share": sched.l_share, "d15": sched.d15, "near_all": list(sched.near_all),
            "sha256": sched.digest(), "starts": {s: c[s] for s in G.STARTS},
            "families": C.family_counts(sched),
            "gate_tasks_in": C.gate_tasks_in(sched, gate_ids),
            "start_problems": C.x_problems(sched),
            "budget_checkpoint_steps": list(P.budget_steps(n)),
            "sft_steps": {b: F.steps_upto(n, b) for b in F.BUDGETS},
            "sftrl_steps": [n // 2 + 1, n],
            "pairs": [[[p.task_id, p.start] for p in st] for st in sched.steps]}


# -- the command ------------------------------------------------------------------------------


def existing_record(paths: list[Path], force: bool) -> list[Path]:
    """The pre-registration files among ``paths`` that exist and would be overwritten:
    empty with ``force``. Pure apart from checking existence."""
    return [] if force else [p for p in paths if p.exists()]


def run_prereg(root: Path, out_capture: Path | None = None,
               out_json: Path | None = None, force: bool = False) -> int:
    """``ep-prereg`` (module doc). Refuses (SystemExit, nothing written) if the record's
    json or capture exists, unless ``force``."""
    there = existing_record([out_json or root / "outputs" / "prereg.json",
                             out_capture or root / "outputs" / "prereg.txt"], force)
    if there:
        sys.exit(f"refused: {', '.join(str(p) for p in there)} exists: the pre-registration "
                 "was recorded before the main runs and is kept as it is; --force "
                 "overwrites it")
    from . import lambda_run as L
    from . import rlstats as S
    from .fp32start import START_ADAPTER, start_adapter
    from .lora import ATTENTION_MLP
    from .report import Report

    m1, earlier = root / M1_RUN, root / M1_EARLIER
    rec_path, prices_path, gate_path = m1 / M1_RECORD, m1 / M1_PRICES, m1 / M1_GATE_REPORT
    for p in (rec_path, prices_path, gate_path):
        if not p.exists():
            sys.exit(f"refused: no {p}")
    rec = json.loads(rec_path.read_text())["parts"]
    t5, t9 = rec["(5) throughput and memory"], rec["(9) one scoring of a trained adapter"]
    t3, t4 = rec["(3) lr and G3"], rec["(4) SFT epochs"]
    t12 = rec["(12) steps and the floor"]
    every, step_files = m1_step_seconds([m1, earlier])
    if len(step_files) != len(M1_FP32_RUNS):
        sys.exit(f"refused: {len(step_files)} of {len(M1_FP32_RUNS)} Milestone 1 fp32 runs' "
                 "steps.jsonl found (epprereg.M1_FP32_RUNS); the sizing needs all of them")
    med, p95 = S.quantile(every, 0.5), S.quantile(every, 0.95)
    gen, s_scored = t5["fp32"]["gen"], t9["s_per_episode"]
    prices_text = prices_path.read_text()
    prices_agree = f"median {med:.1f} s, p95 {p95:.1f} s" in prices_text
    files = {str(p.relative_to(root)): sha256_file(p)
             for p in (rec_path, prices_path, gate_path, *step_files)}
    steps = P.MAIN.steps
    s = P.MAIN
    sft = F.sft_settings(False)

    checks: list[tuple[str, bool]] = []
    settings = [  # (name, value, source)
        ("E (RL steps)", steps, "epgrpo.E_STEPS; the floor decision 2026-12-12 "
         "(plan 3h: fp32 at 70 steps, post 11 cap $100)"),
        ("E (episodes per arm per seed)", f"{steps * s.episodes:,}",
         f"{steps} steps x {s.tasks} pairs x G {s.group}"),
        ("G (episodes per pair)", s.group, "epgrpo.MAIN.group; plan 3b"),
        ("pairs a step", s.tasks, "epgrpo.MAIN.tasks = gates.GROUPS_PER_STEP; plan 3b"),
        ("lr (GRPO, AdamW, constant)", f"{s.lr:g}", "epgrpo.MAIN.lr; Milestone 1 item (3): "
         f"{t3['why']}"),
        ("SFT epochs", F.EPOCHS, "epsft.EPOCHS; Milestone 1 item (4): dev successes "
         + ", ".join(f"{k} epoch(s) {v}" for k, v in t4["dev"].items())
         + f", the tie rule gives {t4['epochs']}"),
        ("SFT lr, rows a step", f"{sft.lr:g}, {sft.batch_rows}", "post 9's (train.MAIN) "
         "via epsft.sft_settings"),
        ("token budget, GRPO update", s.token_budget, "epgrpo.MAIN.token_budget (1 row at "
         "the context cap; Milestone 1 attempt 1's OOM at 8,192)"),
        ("token budget, SFT", sft.token_budget, "epsft.SFT_TOKEN_BUDGET (Milestone 1 "
         "attempt 2's OOM at 8,192)"),
        ("LoRA (every arm)", f"r{s.rank}, alpha {s.alpha:g}, {','.join(ATTENTION_MLP)}",
         "epgrpo.MAIN, epsft.sft_settings; post 10's"),
        ("KL beta, clip, inner steps", f"{s.beta:g}, {s.clip:g}, {s.inner_steps}",
         "epgrpo.MAIN; post 10's"),
        ("temperature, turn tokens", f"{s.temperature:g}, {s.turn_tokens}",
         "epgrpo.MAIN (the gate runs' 512)"),
        ("context cap, turn cap", f"{s.context_cap}, {s.max_turns}",
         "eprun.CONTEXT_CAP, episodes.MAX_TURNS (T-PR)"),
        ("precision", "fp32 on CUDA, every arm", "decided (plan 3c, B3); "
         "fp32start.load_chain"),
        ("L share, D15", f"{G.L_SHARE:g}, X on X-eligible tasks" if C.D15_FIRED else
         f"{G.L_SHARE:g}, off", "gates.L_SHARE (D14 (a)); curriculum.D15_FIRED"),
        ("seeds", ", ".join(map(str, SEEDS)), "gates.SCHEDULE_SEEDS; plan 3b"),
        ("price, instance", f"${X.PRICE:.2f}/h, {INSTANCE}", "epstats.PRICE; the runner "
         "reads the live price at launch"),
    ]
    checks.append(("lr is Milestone 1's pick", s.lr == t3["chosen"]))
    checks.append(("epochs are Milestone 1's pick", F.EPOCHS == t4["epochs"]))
    checks.append(("prices capture shows the same median and p95", prices_agree))

    # the start
    sa = start_adapter(root, False)
    start_file = "missing"
    if sa.exists():
        if sa.stat().st_size < 1024:
            start_file = "an LFS pointer, not the file"
        else:
            from . import train as T
            from .lora import load_adapter

            d = T.tensors_sha256(load_adapter(sa)[0])
            start_file = "matches" if d == G.START_SHA else f"DIFFERS: {d[:12]}"
    checks.append(("the start adapter's tensors are gates.START_SHA", start_file == "matches"))

    # schedules
    pool, gate_ids = C.pool_and_gate()
    scheds = {n: schedule_record(P.run_schedule(pool, n, P.MAIN), gate_ids) for n in SEEDS}
    for n, r in scheds.items():
        checks.append((f"seed {n}: no gate task, no bad start",
                       r["gate_tasks_in"] == 0 and not r["start_problems"]))

    # gates
    gate_text = gate_path.read_text()
    g = gate_readings(gate_text)
    gc = gate_checks(g)
    checks += [(f"gate report: {k}", ok) for k, _, ok in gc]

    # sizing
    l_eps = _l_episodes()
    sz = [sizing(k, n, steps, med, p95, gen, s_scored, l_eps=l_eps) for n in SEEDS
          for k in KINDS]
    worst_total = round(sum(x.worst_usd for x in sz), 2)
    expected_total = round(sum(x.median_hours for x in sz) * X.PRICE, 2)
    ledger = L.read_ledger(root / "runs" / "ledger.csv")
    spent = L.spent_on_post(ledger, POST)
    left = round(L.post_cap(POST) - spent, 2)
    checks.append((f"every max_hours <= {MAX_EXPERIMENT_H:g} h",
                   all(x.max_hours <= MAX_EXPERIMENT_H for x in sz)))
    # The hard check is the expected spend; each launch's worst case is checked by the
    # runner against what is left at that launch (it refuses rather than overspend).
    checks.append(("the 12 experiments' expected cost fits what is left of the cap",
                   expected_total <= left))

    rules = verdict_rules_text()
    rules_sha = hashlib.sha256(rules.encode()).hexdigest()
    epstats_sha = sha256_file(Path(X.__file__))

    rep = Report("tinytools ep-prereg", out=out_capture or root / "outputs" / "prereg.txt")
    rep.header()
    rep.section("Settings fixed before the main runs")
    for name, value, src in settings:
        rep.kv(name, value, wrap=True)
        rep.kv("  source", src, wrap=True)
    rep.kv("start adapter", str(START_ADAPTER), wrap=True)
    rep.kv("  tensors sha256 (gates.START_SHA)", G.START_SHA[:16])
    rep.kv("  the file here", start_file)

    rep.section("The schedules (curriculum.build, one per seed)")
    rep.table(["seed", "steps", "pairs", "L", "X", "R", "gate", "sha256"],
              [[n, r["steps"], r["steps"] * r["per_step"], r["starts"]["L"], r["starts"]["X"],
                r["starts"]["R"], r["gate_tasks_in"], r["sha256"][:16]]
               for n, r in scheds.items()])
    r1 = scheds[SEEDS[0]]
    rep.note(f"Every arm of a seed reads its list (D20); pairs per step in "
             f"outputs/prereg.json. Budget checkpoints (RL adapters, SFT-success's samples): "
             f"steps {', '.join(map(str, r1['budget_checkpoint_steps']))} (E/4, E/2); "
             f"SFT->RL plays steps {r1['sftrl_steps'][0]}-{r1['sftrl_steps'][1]} after SFT "
             f"on steps 1-{r1['sft_steps']['E/2']}. gate: gate tasks in it (must be 0).",
             wrap=True)

    rep.section("Gates and branches (Milestone 1's CUDA gate report)")
    rep.kv("report", f"{M1_RUN}/{M1_GATE_REPORT}", wrap=True)
    rep.kv("  sha256", files[f"{M1_RUN}/{M1_GATE_REPORT}"][:16])
    for k in g["items"]:
        it = g["items"][k]
        rep.kv(k, it.get("threshold", ""), wrap=True)
        rep.kv("  reading", it.get("reading", "-"), wrap=True)
        rep.kv("  status", it.get("status", "-"), wrap=True)
    for k, v in g["verdicts"].items():
        rep.kv(k, v, wrap=True)
    rep.blank()
    rep.table(["check", "code agrees"], [[k, "yes" if ok else "NO"] for k, _, ok in gc])
    rep.note("The CUDA reading decides (critique v05 M4); the code's branches "
             "(curriculum.D15_FIRED, NEAR_ALL_KINDS, epstats.BRANCHES) must agree with it.",
             wrap=True)

    rep.section("Milestone 1 measurements used for sizing")
    rep.kv("fp32 s/step", f"median {med:.1f}, p95 {p95:.1f} ({len(every)} steps)")
    rep.kv("generation s/step (item (5))", f"{gen:.2f} (at the median)")
    rep.kv("scoring s an episode (item (9))", f"{s_scored:.3f} (greedy)")
    rep.kv("item (12)", f"{t12['steps']} steps fit $52; floor "
           f"{'holds' if t12['floor'] else 'fired'} (decided: fp32 at 70)", wrap=True)
    rep.kv("prices capture agrees", "yes" if prices_agree else "NO")
    for f, d in files.items():
        rep.kv("file", f, wrap=True)
        rep.kv("  sha256", d[:16])

    rep.section("The experiment split (launched one at a time, D9)")
    rep.table(["experiment", "median h", "p95 h", "max_hours", "cap $", "worst $"],
              [[x.name, f"{x.median_hours:.2f}", f"{x.p95_hours:.2f}", f"{x.max_hours:g}",
                x.cap_usd, f"{x.worst_usd:.2f}"] for x in sz])
    rep.kv("worst case, all 12", f"${worst_total:.2f} = sum of max_hours x ${X.PRICE:.2f}")
    rep.kv(f"post {POST} cap, spent, left", f"${L.post_cap(POST):.2f}, ${spent:.2f} "
           f"(runs/ledger.csv), ${left:.2f}", wrap=True)
    rep.kv("expected, all 12", f"${expected_total:.2f} = sum of the median hours x "
           f"${X.PRICE:.2f}: " + ("fits" if expected_total <= left else "does NOT fit"),
           wrap=True)
    rep.kv("worst case fits", "yes" if worst_total <= left else
           f"no, by ${worst_total - left:.2f}: if every experiment ran to its p95, the "
           "runner would refuse the last launches (each launch's worst case is checked "
           "against what is left then); nothing is spent past the cap", wrap=True)
    rep.note(f"Hours: GRPO steps x s/step, sampling steps x generation s/step, "
             f"{X.SFT_TRAININGS_H:g} h for the five SFT trainings, scored episodes x "
             f"{s_scored:.3f} s ({X.SCORED_TRAINED} + {X.SCORED_HELDOUT} an arm at E, "
             f"{X.SCORED_HELDOUT} a budget checkpoint), plus {SETUP_H:g} h setup; at the "
             "p95, generation scales by p95 / median. max_hours: the p95 rounded up to "
             "0.1 h; expected_hours: the median rounded up to 0.1 h; cap: the worst case "
             "rounded up to the dollar. Launch order per seed: rl, control, sft, sftrl "
             "(sftrl after sft: its input is sft's E/2 adapter).", wrap=True)
    rep.kv("L set in the sizing", f"ep-score's descriptive L set, {l_eps} episodes beside "
           f"each scoring at E (+{l_eps * s_scored / 3600:.3f} h each)", wrap=True)

    rep.section("The reading (epstats.VERDICT_RULES and the rules around it)")
    for line in rules.splitlines():
        rep.note(line, wrap=True)
    rep.kv("sha256 of this text", rules_sha[:16])
    rep.kv("sha256 of src/tinytools/epstats.py", epstats_sha[:16])
    rep.kv("episode-view's selection rule", EPISODE_VIEW_RULE, wrap=True)

    rep.section("T-PR comments in the code")
    for k, v in TPR_FIXED:
        rep.kv(k, "fixed: " + v, wrap=True)
    for k, v in OPEN:
        rep.kv(k, "OPEN: " + v, wrap=True)

    rep.section("Checks")
    rep.table(["check", "holds"], [[k, "yes" if ok else "NO"] for k, ok in checks])
    ok = all(v for _, v in checks)
    rep.close()

    out = out_json or root / "outputs" / "prereg.json"
    from . import train as T

    T.write_json(out, {
        "settings": [{"name": n, "value": v, "source": src} for n, v, src in settings],
        "epgrpo_main": {k: (list(v) if isinstance(v, tuple) else v)
                        for k, v in asdict(s).items()},
        "sft_settings": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in asdict(sft).items()},
        "start": {"path": str(START_ADAPTER), "tensors_sha256": G.START_SHA, "file": start_file},
        "schedules": {str(n): r for n, r in scheds.items()},
        "gates": g | {"checks": [{"check": k, "reads": v, "agrees": a} for k, v, a in gc],
                      "branches": [list(b) for b in X.BRANCHES]},
        "milestone1": {"median_s_step": med, "p95_s_step": p95, "steps_timed": len(every),
                       "gen_s_step": gen, "s_per_episode_scored": s_scored,
                       "lr": t3, "epochs": t4, "steps_and_floor": t12, "files": files},
        "experiments": [asdict(x) | {"commands": experiment_commands(x.kind, x.seed),
                                     "fetch": experiment_fetch(x.kind, x.seed),
                                     "setup_record": setup_record(x.kind, x.seed)}
                        for x in sz],
        "worst_total_usd": worst_total, "post_cap_usd": L.post_cap(POST),
        "post_spent_usd": spent, "post_left_usd": left,
        "l_set_episodes_sized": l_eps, "expected_total_usd": expected_total,
        "verdict_rules": rules, "verdict_rules_sha256": rules_sha,
        "epstats_sha256": epstats_sha, "episode_view_rule": EPISODE_VIEW_RULE,
        "tpr_fixed": [list(x) for x in TPR_FIXED], "open": [list(x) for x in OPEN],
        "checks": [{"check": k, "holds": v} for k, v in checks], "ok": ok})
    return 0 if ok else 1


def _l_episodes() -> int:
    """ep-score's descriptive L set at E (F5's test tasks and the injected
    training-family ones)."""
    from . import epscore as SC
    from . import workflows as wf

    return len(SC.l_items(SC.trained_items(wf.generate(wf.DEFAULT_SEED))))
