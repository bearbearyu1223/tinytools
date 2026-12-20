"""The turn-cost follow-up's experiment files (post 11 §5): one
Lambda experiment per (arm, seed), written as :mod:`tinytools.epprereg` writes post 11's.
No model is loaded.

**An experiment** ``followup-turncost-seedN-<arm>`` (arm ``turnpen`` or ``turncap``,
:data:`epgrpo.FOLLOWUP_ARMS`) has post 11's rl command shape: the start adapter's
sha256 assert, ``ep-grpo --arm <arm>`` with the arm's setting passed explicitly
(``--question-penalty 0.1`` or ``--train-max-turns 4``, so the file states it), the
fetch marker, then ``ep-score`` at E, E/4 and E/2. Its fetch patterns are the arm's own
directories and captures (``outputs/epgrpo/<arm>-seedN/``, ``outputs/epscore/<arm>-
seedN[-E4|-E2]/``), so nothing collides with rl's receipts. ``post = 11``: the follow-up's
$45 is part of post 11's raised cap (:data:`lambda_run.POST_CAPS_USD`).

**Sizing** comes from post11-seed1-rl's measured run (:data:`RL_MEASURED_H`, 3.13 h,
$6.22): ``expected_hours`` that rounded up to 0.1 h; ``max_hours`` rl's own
pre-registered 4.3 h (its p95), which also sets ep-grpo's deadline; the worst case is
``max_hours`` x :data:`epstats.PRICE`, ``cap_usd`` that rounded up to the dollar. Arm B's
episodes are shorter, so its numbers are an upper bound.

Only seed 1's turnpen ran (:data:`RAN`); the other five files start with :data:`NOT_RUN`.
Write the files with ``uv run python -m tinytools.turncost`` (seeds 1-3, both arms);
``tests/test_turncost.py`` checks every committed file is :func:`experiment_toml`'s
text, parses with the runner's loader, and its commands parse with the real CLI.
"""

from __future__ import annotations

import math
from pathlib import Path

from . import epgrpo as P
from . import epprereg as PR
from . import epstats as X
from .epscore import score_label

POST = 11
PREFIX = "followup-turncost"
SEEDS = (1, 2, 3)
ARMS = P.FOLLOWUP_ARMS
FOLLOWUP_CAP_USD = 45.0  # decided 2026-12-14 (the turn-cost follow-up, post 11 §5)
RL_MEASURED_H = 3.1266  # runs/2026-12-12-post11-seed1-rl/run.json "hours"
RL_MEASURED_USD = 6.2219  # its "cost_usd"
MAX_HOURS = 4.3  # post11-seed1-rl.toml's max_hours (its p95 4.21 h, rounded up)
BUDGETS = ("E", "E/4", "E/2")
# the one follow-up experiment launched (runs/ledger.csv); the other five files carry NOT_RUN
RAN = frozenset({(P.TURNPEN, 1)})
NOT_RUN = "# Not run; see post 11 §5."
REWORDED = ("# Comments reworded after the run; the file as launched is at run.json's "
            "commit.")


def experiment_name(seed: int, arm: str) -> str:
    return f"{PREFIX}-seed{seed}-{arm}"


def arm_flag(arm: str) -> tuple[str, str]:
    """The flag that states the arm's setting in its command. Pure."""
    if arm == P.TURNPEN:
        return "--question-penalty", f"{P.QUESTION_PENALTY:g}"
    if arm == P.TURNCAP:
        return "--train-max-turns", str(P.TRAIN_MAX_TURNS)
    raise ValueError(f"no follow-up arm {arm!r}")


def experiment_commands(arm: str, seed: int) -> list[str]:
    """post11-seedN-rl's commands with the arm (and its flag) in place of rl. Pure."""
    n = str(seed)
    b = ("--batch-size", str(PR.BATCH), "--skip-done")
    out = [PR.EXPORT, PR.START_CHECK,
           PR._tt("ep-grpo", "--arm", arm, "--seed", n, *arm_flag(arm), *b,
                  "--deadline-epoch", PR.DEADLINE),
           "echo TINYTOOLS_FETCH_NOW"]
    out += [PR._tt("ep-score", "--arm", arm, "--seed", n,
                   *(("--budget", x) if x != "E" else ()), *b) for x in BUDGETS]
    return out


def experiment_fetch(arm: str, seed: int) -> list[str]:
    """Every file the commands write: ep-grpo's run directory, adapters, checkpoint and
    capture; each scoring's directory and capture. Pure."""
    out = PR._grpo_fetch(P.label_of(arm, seed, False))
    for x in BUDGETS:
        out += PR._score_fetch(score_label(arm, seed, False, x))
    return out


def setup_record(arm: str, seed: int) -> str:
    return f"outputs/epgrpo/{P.label_of(arm, seed, False)}/run.json"


def expected_hours() -> float:
    return PR.ceil_to(RL_MEASURED_H, 0.1)


def worst_usd(price: float = X.PRICE) -> float:
    return PR.worst_usd(price, MAX_HOURS)


def cap_usd(price: float = X.PRICE) -> int:
    return math.ceil(round(worst_usd(price), 6))


WHAT = {
    P.TURNPEN: "arm A (ep-grpo --arm turnpen: rl's GRPO and 0/1 reward; after "
               "normalisation each F1-F4 episode's advantage gets 0.1 x (its group's "
               "mean - its own count of questions the user answered \"You have "
               "everything you need.\"); F5 ask and twin keep rl's advantage)",
    P.TURNCAP: "arm B (ep-grpo --arm turncap: rl's GRPO and reward, training episodes "
               "capped at 4 turns)",
}


def experiment_toml(arm: str, seed: int, price: float = X.PRICE) -> str:
    """The experiment file's text (module doc). Pure."""
    import textwrap

    name = experiment_name(seed, arm)
    what = (f"The turn-cost follow-up to post 11, seed {seed}, {WHAT[arm]}; then scored "
            "at E (trained chains, held-out, L) and at its E/4 and E/2 checkpoints "
            "(held-out), every scoring at 6 turns.")
    lines = [REWORDED] if (arm, seed) in RAN else [NOT_RUN]
    lines += [f"# {line}" for line in textwrap.wrap(what, 86, break_on_hyphens=False)]
    lines += [
        "# Written by tinytools.turncost.experiment_toml (uv run python -m tinytools.turncost;",
        "# tests/test_turncost.py checks this file is its text). Everything else is",
        "# post11-seed1-rl's: start, lr, schedule, E = 70, adapters at E/4 and E/2",
        "# (the turn-cost follow-up, post 11 §5).",
        f"# Hours from post11-seed1-rl's measured run ({RL_MEASURED_H:.2f} h, "
        f"${RL_MEASURED_USD:.2f}): expected that",
        f"# rounded up to 0.1; max_hours rl's own {MAX_HOURS:g} h. Worst case: "
        f"{MAX_HOURS:g} h x ${price:.2f} = ${worst_usd(price):.2f}.",
        "# Resume: ep-grpo stops before the deadline with a checkpoint (exit 75). Copy the",
        "# fetched runs/<run>/outputs/... into outputs/ (with checkpoint/), commit them and "
        "launch again:",
        "# --skip-done passes what finished. The runner then ends EXIT 1 ('nothing they "
        "wrote matched')",
        "# for the skipped runs' patterns: expected after a relaunch. Never commit a "
        "finished run's",
        "# stale checkpoint/ (.gitignore).",
        f"#   scripts/lambda.sh estimate {name}, then",
        f"#   scripts/lambda.sh run {name} --share-laptop-key --approve {cap_usd(price)}",
        f'name = "{name}"',
        f"post = {POST}",
        f'instance_type = "{PR.INSTANCE}"  # 40 GB, as post 11',
        f"max_hours = {MAX_HOURS:g}  # post11-seed1-rl's",
        f"expected_hours = {expected_hours():g}  # post11-seed1-rl's measured "
        f"{RL_MEASURED_H:.2f} h, rounded up to 0.1",
        f"cap_usd = {cap_usd(price)}  # the worst case ${worst_usd(price):.2f}, rounded up",
        "commands = [",
    ]
    lines += [f"  {PR._toml_str(c)}," for c in experiment_commands(arm, seed)]
    lines += ["]", "fetch = ["]
    lines += [f'  "{p}",' for p in experiment_fetch(arm, seed)]
    lines += ["]", f'setup_record = "{setup_record(arm, seed)}"', ""]
    return "\n".join(lines)


def write_all(root: Path) -> list[Path]:
    """Write every follow-up experiment file (both arms, seeds 1-3)."""
    out = []
    for arm in ARMS:
        for seed in SEEDS:
            p = root / "experiments" / f"{experiment_name(seed, arm)}.toml"
            p.write_text(experiment_toml(arm, seed), encoding="utf-8")
            out.append(p)
    return out


if __name__ == "__main__":
    for p in write_all(Path.cwd()):
        print(p.relative_to(Path.cwd()))
