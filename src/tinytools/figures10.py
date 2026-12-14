"""Figures for post 10 (rewarding tool calls), in the post's order.

* ``experiment-design`` (intro, :func:`figure_experiment_design`): one start, three ways to
  train from it, three tests, and the two comparisons. Every count is read from a record:
  the start's manifest, the report's Setup seeds, each run's run.json / train.json
  settings (refused if the seeds' records or prompt plans disagree), r5a's N column.
* ``one-group`` (section 1, F1, :func:`figure_one_group`): one real group of eight replies
  from RL seed 1's first step, as ``grpo-report``'s r1a/r1b print it: the prompt with its
  one tool, each reply with its outcome, reward and advantage. The group and its numbers
  are parsed from ``outputs/grpo-report.txt``; the full reply texts and the step's other
  groups come from the run's saved ``rollouts.jsonl``, checked against the report (same
  task, rewards, advantages, the same picking rule and r1b's step-1 group counts).
* ``advantage-steps`` (section 1, "The GRPO loop, step by step",
  :func:`figure_advantage_steps`): F1's group as a calculation in three stages (rewards; the
  group's mean and standard deviation; advantages), recomputed by
  :func:`grpo.group_advantages` on the rewards and refused if any value differs from r1b's.
* ``execution-match`` (section 1, "Checking a tool call by what it does",
  :func:`figure_execution_match`): the post's create_calendar_event example in two lanes,
  the reference call and the model's call (start 16:00 for 15:00), each run on a fresh copy
  of the made-up world, then compared. The request and reference are ``check-demo``'s
  captured call; the calendars, the comparison, the verdict and the reward come from running
  both calls with :func:`tools.execute`, :func:`checkers.check_reply` and :func:`grpo.reward`
  (refused if the checker compared anything but the calendars drawn).
* ``same-shape`` (section 2, F2, :func:`figure_same_shape`): three one-tool test items
  (fits, near miss, cross-domain), the ones ``tasks --onetool`` prints under "Examples
  from test", and four rules scored on each. The cells are computed by the rules in
  :mod:`tinytools.shortcuts` on the items as stored in ``data/tasks/onetool-test.jsonl``.
* ``test-set-map`` (section 2, :func:`figure_test_set_map`): the one-tool test set's six
  strata as blocks, R outlined and the near-miss pairs joined. Counts from the test items by
  the code ``tasks --onetool`` prints r2a with, checked against that capture's kinds table
  and shortcut footer.
* ``start-calls`` (section 3, F3, :func:`figure_start_calls`): the start's call rate where
  a call is needed (y) against where it isn't (x), one point per seed, on our one-tool test
  and on BFCL's one-function items; r2b's per-seed counts, the untrained Instruct model from
  r5c's BFCL table as the grey reference.
* ``verdict-flow`` (section 4, :func:`figure_verdict_flow`): the verdict as a flowchart,
  its boxes and their order read from :data:`rlstats.VERDICT_RULES` (the table
  :func:`rlstats.verdict` itself runs), each condition worded as the report prints it.
* ``training`` (section 4, F4, :func:`figure_training`): mean reward per 10 steps, RL against
  the shuffle control, thin per seed and bold for the mean of the seeds; under it c+ and c-
  on the one-tool rollouts. From each run's ``steps.jsonl`` (``outputs/grpo/``), windowed as
  r4a prints them and checked against the run's ``grpo-train`` capture when it is there.
* ``mixed-groups`` (section 5, :func:`figure_mixed_groups`): the share of each step's
  groups that are mixed, per 10 steps, RL against the shuffle control; from each run's
  ``steps.jsonl``, checked against its ``grpo-train`` capture's mixed column.
* ``main-result`` (section 5, F5, :func:`figure_main_result`): dumbbells from the start to
  each arm on primaries 1 and 2 and on primary 3's D_R; levels from r5a's per-seed counts
  (D_R: r5c's seed means, each seed's D_R by grpo-report's own quantity on the saved
  scorings, checked against r5b's pairs), differences and intervals from r5b; the
  domain-identity bar from r5c. Three lanes from the start (RL, the control, SFT on the
  same prompts; only the first two carry a difference, the ones r5b prints) and a bracket
  from RL to SFT on the same prompts with RL - SFT-same, which carries a reading only on
  the rows primary 5 reads. The subtitle states each lane's bold rule.
* ``read-or-flip`` (section 5, F6, :func:`figure_read_or_flip`): F3's axes, every arm's seed
  mean from r5c, arrows from the start (on ours, RL's and SFT-same's bow below the top
  edge by different amounts, :data:`OURS_BOW`, since both end in the top left corner); BFCL's
  two references (untrained Instruct, the one-tool rerun) in grey.
* ``stage-two`` (section 6, F7, :func:`figure_stage_two`): what stage 2's one change did:
  one dumbbell row per primary 1-4 quantity (the verdict's among them), main RL against the
  ablation, each seed a tick, ablation - main RL and its interval beside each row; all
  parsed from r7b, cross-checked against r5a's per-seed counts. With fewer than seeds 1-3
  r7b says "interim, no claim", and so does the subtitle.
* ``k-compare`` (the follow-up "Why not more inner steps?", :func:`figure_k_compare`): main
  RL seed 1 (K = 1) against the same run with three gradient steps per batch (K = 3), mean
  reward per step (left) and against wall-clock minutes (right), each step light and each
  10-step mean bold (single steps very faint), K = 1 blue and K = 3 orange in both panels.
  From both runs' ``steps.jsonl`` and step-1 ``rollouts.jsonl`` (``outputs/grpo/``),
  loaded and checked by :mod:`tinytools.k3compare` (refused unless the only difference is
  the inner steps); refused if the K = 3 run or main RL seeds 1-3 are not there. The title
  is :func:`k_compare_title`'s rule on grpo-k3-compare's section 3 measures (per step; the
  level reached when the shorter run ended), a direction word ("improve", "slow") only
  outside seeds 1-3's spread. End labels on the left only (both runs end at the same
  step); on the right, diamonds mark both runs' level at the minute the shorter run ended,
  with the difference and the seeds' spread beside them. The subtitle says one seed each.

Colours, one per entity in every figure: blue the start, orange RL (GRPO), green the shuffle
control, purple SFT on the same prompts, a darker orange stage 2's ablation of RL (with
its own marker, an X), grey reference points (untrained Instruct solid, the
one-tool rerun hollow). execution-match has no arms: neutral greys, and one highlighter
accent (:data:`EM_ACCENT`) where its two lanes differ. The other exception is k-compare, two runs of RL alone: slot 1 blue for
K = 1 and slot 2 orange for K = 3 (the author's review). :func:`palette_problems` checks them on
both surfaces (contrast with the surface; pairwise distance in normal vision and simulated
protan, deutan and tritan vision); rendering stops if a check fails.

Nothing here runs a model or types a number: every value drawn or written is parsed from a
capture or a saved file, the parsers raise :class:`figures.CaptureError` on anything out of
shape, and every title is built from the parsed values by a rule stated next to it.

``tinytools figures10 [--only NAME] [--out DIR]`` renders ``<name>-light.png`` and
``<name>-dark.png`` (default: the post's asset folder in the blog repo next to this one,
else ``figures/``) and prints each figure's pixel size and alt text on stderr.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from . import onetool_tasks as ot
from . import rlreport as RR
from . import shortcuts as SC
from .classify import TAG
from .figures import (
    ARROW_FONT, MONO, CaptureError, arrow, box, canvas, char_width, kv, mono, note_index,
    number_word, section, table, text_width, tint,
)
from .plotting import THEMES, Theme, ink_for, save_both, styled
from .rlreport import GROUP_RULE, R7B_TITLE, primary5

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
REPORT = OUTPUTS / "grpo-report.txt"
TASKS_CAPTURE = OUTPUTS / "tasks-onetool.txt"
ONETOOL_TEST = ROOT / "data" / "tasks" / "onetool-test.jsonl"
ONETOOL_TRAIN = ROOT / "data" / "tasks" / "onetool-train.jsonl"
RUNS = OUTPUTS / "grpo"
POST_ASSETS = (ROOT.parent / "bearbearyu1223.github.io" / "assets" / "picture"
               / "2026-12-15-llm-architectures-rewarding-tool-calls")
START = "A"  # the start the main runs use (grpo-report's run labels: A-<arm>-seedN)
START_WORDS = "base + SFT"  # start A, as the post names it

NAMES = ("experiment-design", "one-group", "advantage-steps", "execution-match", "same-shape",
         "test-set-map", "start-calls", "verdict-flow", "training", "mixed-groups", "main-result",
         "read-or-flip", "stage-two", "k-compare")
KV_START = 37  # Report.kv: two spaces, a 34-column label, a space


# --------------------------------------------------------------------------
# The palette: one colour per entity, checked on both surfaces
# --------------------------------------------------------------------------

ARMS = ("start", "rl", "control", "sftsame")
ARM_LABEL = {"start": "start", "rl": "RL", "control": "shuffle control",
             "sftsame": "SFT on the same prompts", "untrained": "untrained Instruct",
             "rerun": "one-tool rerun (post 9)"}
SHORT = {"start": "start", "rl": "RL", "control": "control", "sftsame": "SFT-same",
         "untrained": "untrained", "rerun": "rerun"}
REPORT_ARM = {"start": "start", "rl": "RL", "control": "control", "sftsame": "SFT-same"}
# Purple: post 9's red-purple (its group-shares "mixed"), reddish rather than violet so it
# stays apart from the start's blue for protan readers. Grey references: a dark neutral on
# the light surface and a light one on the dark surface, so they differ from the control's
# green in lightness (a mid grey sits within 8-11 CIE76 units of it in deutan vision).
PURPLE = {"light": "#a865b5", "dark": "#b07cc6"}
GREY = {"light": "#5f5b53", "dark": "#c9c6bd"}
# Stage 2's ablation: RL's orange family (it is RL with one change), shifted in lightness away
# from RL's orange: darker on the light surface, lighter on the dark one (a darker orange on
# the dark surface read as RL's own). Picked so every pair still passes below; at least 21
# CIE76 units from RL's orange in all four visions on both surfaces. F7 also draws it with
# its own marker (an X).
DARK_ORANGE = {"light": "#963c0a", "dark": "#fdba74"}
# Thresholds the palette must pass. Contrast: the house green on the light surface is
# 2.74:1 (post 9's control), so marks need 2.5:1; every other colour passes 3:1. Distance:
# CIE76 between every pair, in normal vision and in each simulated deficiency (Machado
# et al. 2009, severity 1); the closest pairs are the start's blue and SFT-same's purple
# (protan) and the blue and the green (tritan), told apart by marker shape as well.
MIN_CONTRAST = 2.5
MIN_DISTANCE = 15.0


def palette(theme: Theme) -> dict[str, str]:
    """Each entity's colour on this theme's surface."""
    blue, orange, green = theme.series
    return {"start": blue, "rl": orange, "control": green, "sftsame": PURPLE[theme.name],
            "ref": GREY[theme.name], "abl": DARK_ORANGE[theme.name]}


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgb(hex_colour: str) -> list[float]:
    h = hex_colour.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def luminance(hex_colour: str) -> float:
    r, g, b = (_linear(c) for c in _rgb(hex_colour))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colours. Pure."""
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# Machado, Oliveira and Fernandes (2009), severity 1.0, on linear RGB.
CVD = {
    "protan": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216),
               (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413),
               (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602),
               (0.004733, 0.691367, 0.303900)),
}
VISIONS = ("normal", *CVD)


def _lab(linear_rgb: list[float]) -> tuple[float, float, float]:
    r, g, b = linear_rgb
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883

    def f(t):
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def seen(hex_colour: str, vision: str) -> tuple[float, float, float]:
    """The colour in CIELAB as a reader with ``vision`` sees it. Pure."""
    lin = [_linear(c) for c in _rgb(hex_colour)]
    if vision != "normal":
        m = CVD[vision]
        lin = [min(1.0, max(0.0, sum(m[i][j] * lin[j] for j in range(3)))) for i in range(3)]
    return _lab(lin)


def distance(a: str, b: str, vision: str) -> float:
    """CIE76 distance between two colours as seen with ``vision``. Pure."""
    return math.dist(seen(a, vision), seen(b, vision))


def palette_problems(theme: Theme) -> list[str]:
    """Every failed check of this theme's palette (empty: it passes). Pure."""
    pal = palette(theme)
    out = [f"{k} {c} is {contrast(c, theme.surface):.2f}:1 on the {theme.name} surface"
           for k, c in pal.items() if contrast(c, theme.surface) < MIN_CONTRAST]
    for (ka, a), (kb, b) in itertools.combinations(pal.items(), 2):
        for v in VISIONS:
            if distance(a, b, v) < MIN_DISTANCE:
                out.append(f"{ka} and {kb} are {distance(a, b, v):.1f} apart in {v} vision "
                           f"({theme.name})")
    return out


# --------------------------------------------------------------------------
# Reading grpo-report
# --------------------------------------------------------------------------

R1_TITLE = "One real group (r1a, r1b)"
R2B_TITLE = "The start on one-function prompts (r2b)"
R5A_TITLE = "Right or declined, per arm and seed (r5a)"
R5B_TITLE = "Primaries 1-5 (r5b)"
R5C_TITLE = "Read the tool or flip the rule (r5c)"
R4A_TITLE = "Training, per run (r4a summary; per step: grpo-train captures)"


def kv_wrapped(lines: list[str], label: str, where: str) -> str:
    """A ``Report.kv(..., wrap=True)`` value: the labelled line and the lines under it
    indented to the value column, joined with spaces."""
    first = kv(lines, label, where)
    i = next(k for k, line in enumerate(lines) if line[KV_START:] == first
             and line[2:2 + 34].rstrip() == label)
    parts = [first]
    for line in lines[i + 1:]:
        if line.startswith(" " * KV_START) and line[KV_START:KV_START + 1] != " ":
            parts.append(line[KV_START:])
        else:
            break
    return " ".join(parts)


def headed_table(lines: list[str], note: str, where: str) -> tuple[list[str], list[list[str]]]:
    """The table printed right under the note ``note``: its headers (as printed) and rows."""
    i = note_index(lines, note, where)
    if i + 1 >= len(lines):
        raise CaptureError(f"{where}: no table under {note!r}")
    headers = re.split(r"\s{2,}", lines[i + 1].strip())
    return headers, table(lines, headers, f"{where}, {note!r}", start=i + 1)


def num(cell: str, what: str) -> float:
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cell):
        raise CaptureError(f"{what}: {cell!r} is not a number")
    return float(cell)


def frac(cell: str, what: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)/(\d+)", cell)
    if not m or int(m.group(1)) > int(m.group(2)) or int(m.group(2)) == 0:
        raise CaptureError(f"{what}: {cell!r} is not k/n")
    return int(m.group(1)), int(m.group(2))


def seeds_of_header(headers: list[str], first: int, what: str) -> list[int]:
    out = []
    for h in headers[first:]:
        m = re.fullmatch(r"seed (\d+)", h)
        if not m:
            raise CaptureError(f"{what}: column {h!r} is not 'seed N'")
        out.append(int(m.group(1)))
    if not out:
        raise CaptureError(f"{what}: no seed columns")
    return out


@dataclass(frozen=True)
class Reply:
    sample: int
    short: str
    end: str
    reward: float
    advantage: float


@dataclass(frozen=True)
class OneGroup:
    task: str
    kind: str
    request: str
    tools: tuple[str, ...]
    reference: str
    rule: str
    replies: tuple[Reply, ...]
    mean: float
    std: float


def parse_r1(text: str) -> OneGroup:
    """r1a/r1b: the task, its reward rule and the group's 8 rows."""
    body = section(text, R1_TITLE)
    m = re.fullmatch(r"(\S+) \((.+)\)", kv_wrapped(body, "task", R1_TITLE))
    if not m or m.group(2) not in ot.KINDS:
        raise CaptureError(f"{R1_TITLE}: the task line is not 'id (one-tool kind)'")
    rows = table(body, ["#", "reply (shortened)", "end", "reward", "adv"], R1_TITLE)
    replies = []
    for k, r in enumerate(rows):
        if r[0] != str(k) or r[2] not in ("im_end", "eot", "cap") or r[3] not in ("0", "1"):
            raise CaptureError(f"{R1_TITLE}: row {r} is out of shape")
        replies.append(Reply(k, r[1], r[2], float(r[3]), num(r[4], f"{R1_TITLE} adv")))
    ms = re.fullmatch(r"(\d\.\d+), (\d\.\d+)", kv(body, "group mean, std (n - 1)", R1_TITLE))
    if not ms:
        raise CaptureError(f"{R1_TITLE}: the mean/std line is not 'm, s'")
    mean, std = float(ms.group(1)), float(ms.group(2))
    rs = [r.reward for r in replies]
    if abs(sum(rs) / len(rs) - mean) > 5e-4:
        raise CaptureError(f"{R1_TITLE}: the printed mean is not the rewards' mean")
    return OneGroup(m.group(1), m.group(2), kv_wrapped(body, "request", R1_TITLE),
                    tuple(kv_wrapped(body, "tools offered", R1_TITLE).split(", ")),
                    kv_wrapped(body, "reference", R1_TITLE),
                    kv_wrapped(body, "reward rule", R1_TITLE), tuple(replies), mean, std)


STRIP_KEYS = (("  mixed", "groups", "mixed"),
              ("  mixed, one-tool groups", "one_tool", "one_tool_mixed"),
              ("  mixed, one-tool fits groups", "fits", "fits_mixed"))


def parse_r1_strip(text: str) -> tuple[str, dict[str, int]]:
    """r1b's picking rule and its step-1 strip counts (the keys of
    :func:`one_group_counts`)."""
    body = section(text, R1_TITLE)
    rule = kv_wrapped(body, "group picked by", R1_TITLE)
    m = re.fullmatch(r"(\d+) \((\d+) replies each\)", kv(body, "groups at step 1", R1_TITLE))
    if not m:
        raise CaptureError(f"{R1_TITLE}: the 'groups at step 1' line is out of shape")
    out = {"groups": int(m.group(1))}
    for label, total, part in STRIP_KEYS:
        c = re.fullmatch(r"(\d+) of (\d+)", kv(body, label, R1_TITLE))
        if not c:
            raise CaptureError(f"{R1_TITLE}: {label.strip()!r} is not 'k of n'")
        if total in out and out[total] != int(c.group(2)):
            raise CaptureError(f"{R1_TITLE}: {label.strip()!r} counts {c.group(2)} groups")
        out[total], out[part] = int(c.group(2)), int(c.group(1))
    return rule, out


@dataclass(frozen=True)
class StartCalls:
    """r2b: per seed, calls / items on each one-function set."""

    seeds: tuple[int, ...]
    rows: dict[str, tuple[tuple[int, int], ...]]

    def rate(self, names: tuple[str, ...], seed_index: int) -> tuple[int, int]:
        """Calls and items pooled over ``names`` for one seed."""
        k = sum(self.rows[n][seed_index][0] for n in names)
        n = sum(self.rows[n][seed_index][1] for n in names)
        return k, n


R2B_ROWS = ("BFCL simple", "BFCL parallel", "BFCL irrelevance", "ours one tool, fits",
            "ours one tool, no fit")
# F3 and F6's two sources: (where a call is needed, where none is)
OURS_PLUS, OURS_MINUS = ("ours one tool, fits",), ("ours one tool, no fit",)
BFCL_PLUS, BFCL_MINUS = ("BFCL simple", "BFCL parallel"), ("BFCL irrelevance",)


def parse_r2b(text: str) -> StartCalls:
    body = section(text, R2B_TITLE)
    i = next((k for k, line in enumerate(body) if line.startswith("  calls (<tool_call>) where")),
             None)
    if i is None:
        raise CaptureError(f"{R2B_TITLE}: no table")
    headers = re.split(r"\s{2,}", body[i].strip())
    seeds = seeds_of_header(headers, 1, R2B_TITLE)
    rows = {r[0]: tuple(frac(c, f"{R2B_TITLE}, {r[0]}") for c in r[1:])
            for r in table(body, headers, R2B_TITLE)}
    if tuple(rows) != R2B_ROWS:
        raise CaptureError(f"{R2B_TITLE}: rows {list(rows)} are not {list(R2B_ROWS)}")
    for name, cells in rows.items():
        if len({n for _, n in cells}) != 1:
            raise CaptureError(f"{R2B_TITLE}, {name}: the seeds count different items")
    return StartCalls(tuple(seeds), rows)


@dataclass(frozen=True)
class RightCounts:
    """r5a: per arm, per category, N and the right (or declined) count per seed."""

    seeds: dict[str, tuple[int, ...]]
    counts: dict[str, dict[str, tuple[int, tuple[int, ...]]]]

    def level(self, arm: str, cats: tuple[str, ...]) -> tuple[float, list[float]]:
        """The seed mean and each seed's share right (points) over ``cats`` pooled."""
        n = sum(self.counts[arm][c][0] for c in cats)
        per = [100 * sum(self.counts[arm][c][1][s] for c in cats) / n
               for s in range(len(self.seeds[arm]))]
        return sum(per) / len(per), per

    def n(self, cats: tuple[str, ...]) -> int:
        ns = {sum(self.counts[a][c][0] for c in cats) for a in self.counts}
        if len(ns) != 1:
            raise CaptureError(f"r5a: the arms count different items in {cats}")
        return ns.pop()


def parse_r5a(text: str) -> RightCounts:
    body = section(text, R5A_TITLE)
    seeds, counts = {}, {}
    for arm in ARMS:
        headers, rows = headed_table(body, f"{REPORT_ARM[arm]}:", R5A_TITLE)
        if headers[:2] != ["category", "N"]:
            raise CaptureError(f"{R5A_TITLE}, {arm}: headers {headers}")
        seeds[arm] = tuple(seeds_of_header(headers, 2, f"{R5A_TITLE}, {arm}"))
        cats = {}
        for r in rows:
            n = int(num(r[1], f"{R5A_TITLE} N"))
            ks = tuple(int(num(c, f"{R5A_TITLE} {r[0]}")) for c in r[2:])
            if any(not 0 <= k <= n for k in ks):
                raise CaptureError(f"{R5A_TITLE}, {arm}, {r[0]}: a count above N")
            cats[r[0]] = (n, ks)
        counts[arm] = cats
    return RightCounts(seeds, counts)


LEVELS_NOTE = "Seed means, % of N (the rows above pooled):"
LEVEL_HEAD = ["level", "N", "start", "RL", "control", "SFT-same"]


def parse_r5a_levels(text: str) -> dict[str, tuple[int, dict[str, float]]]:
    """r5a's seed-mean table: level -> (N, arm -> percent)."""
    body = section(text, R5A_TITLE)
    headers, rows = headed_table(body, LEVELS_NOTE, R5A_TITLE)
    if headers != LEVEL_HEAD:
        raise CaptureError(f"{R5A_TITLE}, levels: headers {headers}")
    return {r[0]: (int(num(r[1], "N")), {a: num(c, f"{R5A_TITLE} {r[0]}")
                                         for a, c in zip(ARMS, r[2:], strict=True)})
            for r in rows}


@dataclass(frozen=True)
class RewardMeans:
    """r4a's seed-mean rows: arm -> (R 1-10, R last10) as printed."""

    first: dict[str, str]
    last: dict[str, str]


R4A_HEAD = ["run", "steps", "R 1-10", "R last10", "slope50", "KL50", "c+50", "c-50"]


def parse_r4a_means(text: str) -> RewardMeans:
    body = section(text, R4A_TITLE)
    i = next((k for k, line in enumerate(body)
              if re.split(r"\s{2,}", line.strip()) == R4A_HEAD), None)
    if i is None or i + 1 >= len(body) or not re.fullmatch(r"  -+", body[i + 1]):
        raise CaptureError(f"{R4A_TITLE}: no table")
    first, last = {}, {}
    for line in body[i + 2:]:
        cells = re.split(r"\s{2,}", line.strip())
        if not line.startswith("  ") or len(cells) < 4:
            break
        m = re.fullmatch(r"(RL|control) mean", cells[0])
        if m:
            arm = "rl" if m.group(1) == "RL" else "control"
            for c in cells[2:4]:
                if not re.fullmatch(r"\d\.\d{3}", c):
                    raise CaptureError(f"{R4A_TITLE}, {cells[0]}: {c!r} is not a reward")
            first[arm], last[arm] = cells[2], cells[3]
    if set(first) != {"rl", "control"}:
        raise CaptureError(f"{R4A_TITLE}: no 'RL mean' and 'control mean' rows")
    return RewardMeans(first, last)


@dataclass(frozen=True)
class DiffRow:
    diff: float
    lo: float
    hi: float
    hw: float
    pairs: tuple[float, ...]
    reading: str  # "claim" / "-" (vs start, control); match / differ / both / can't tell,
    # or "descr." on the row primary 5 doesn't read (RL - SFT-same)

    @property
    def claim(self) -> bool:
        return self.reading == "claim"


R5B_COMPARISONS = ("RL - start", "control - start", "RL - control", "RL - SFT-same")
READINGS = ("match", "differ", "both", "can't tell")


def parse_r5b(text: str) -> dict[str, dict[str, DiffRow]]:
    """r5b's four blocks: comparison -> 'N quantity' -> its row."""
    body = section(text, R5B_TITLE)
    out = {}
    for comp in R5B_COMPARISONS:
        headers, rows = headed_table(body, f"{comp}:", R5B_TITLE)
        want = ["primary, quantity", "diff", "95% interval", "hw", "pairs",
                "reading" if comp == "RL - SFT-same" else "claim"]
        if headers != want:
            raise CaptureError(f"{R5B_TITLE}, {comp}: headers {headers}")
        block = {}
        for r in rows:
            iv = re.fullmatch(r"\[([+-]\d+\.\d), ([+-]\d+\.\d)\]", r[2])
            if not iv:
                raise CaptureError(f"{R5B_TITLE}, {comp}, {r[0]}: interval {r[2]!r}")
            ok = READINGS if comp == "RL - SFT-same" else ("claim", "-")
            if comp == "RL - SFT-same" and not primary5(r[0]):
                ok += (RR.DESCRIPTION,)  # captures before r5b printed it carry a reading
            if r[5] not in ok:
                raise CaptureError(f"{R5B_TITLE}, {comp}, {r[0]}: reading {r[5]!r}")
            lo, hi = float(iv.group(1)), float(iv.group(2))
            d = num(r[1], "diff")
            if not lo <= d <= hi:
                raise CaptureError(f"{R5B_TITLE}, {comp}, {r[0]}: {d} outside [{lo}, {hi}]")
            block[r[0]] = DiffRow(d, lo, hi, num(r[3], "hw"),
                                  tuple(num(p, "pair") for p in r[4].split()), r[5])
        out[comp] = block
    return out


@dataclass(frozen=True)
class Rates:
    c_plus: float
    c_minus: float


@dataclass(frozen=True)
class ReadOrFlip:
    """r5c: each arm's seed means on ours (the whole one-tool test) and on BFCL, and BFCL's
    references (absent ones are None)."""

    ours: dict[str, Rates]
    bfcl: dict[str, Rates]
    refs: dict[str, Rates | None]
    domain: Rates | None = None  # the domain-identity rule on ours (the whole test)


R5C_HEAD = ["arm or rule", "c+", "c-", "D", "c+ R", "c- R", "D_R", "D_near"]
R5C_BFCL_HEAD = ["BFCL (transfer)", "c+ simple+par", "c- irrelevance", "D"]
REF_ROWS = {"untrained": "untrained Instruct", "rerun": "one-tool rerun"}


def parse_r5c(text: str) -> ReadOrFlip:
    body = section(text, R5C_TITLE)
    arms_rows = {r[0]: r for r in table(body, R5C_HEAD, R5C_TITLE)}
    bfcl_rows = {r[0]: r for r in table(body, R5C_BFCL_HEAD, R5C_TITLE)}
    ours, bfcl = {}, {}
    for arm in ARMS:
        name = REPORT_ARM[arm]
        if name not in arms_rows or name not in bfcl_rows:
            raise CaptureError(f"{R5C_TITLE}: no {name} row")
        a, b = arms_rows[name], bfcl_rows[name]
        ours[arm] = Rates(num(a[1], "c+"), num(a[2], "c-"))
        bfcl[arm] = Rates(num(b[1], "c+"), num(b[2], "c-"))
        for rates, d in ((ours[arm], a[3]), (bfcl[arm], b[3])):
            if abs(rates.c_plus - rates.c_minus - num(d, "D")) > 0.11:
                raise CaptureError(f"{R5C_TITLE}, {name}: D is not c+ - c-")
    refs: dict[str, Rates | None] = {}
    for key, name in REF_ROWS.items():
        r = bfcl_rows.get(name)
        if r is None:
            raise CaptureError(f"{R5C_TITLE}: no {name} row")
        refs[key] = None if r[1] == "-" else Rates(num(r[1], "c+"), num(r[2], "c-"))
    d = arms_rows.get("domain identity")
    if d is None:
        raise CaptureError(f"{R5C_TITLE}: no domain identity row")
    return ReadOrFlip(ours, bfcl, refs, Rates(num(d[1], "c+"), num(d[2], "c-")))


BAR_LABEL = "the bar (domain identity's D_R)"


def parse_r5c_dr(text: str) -> tuple[dict[str, float], float]:
    """r5c's D_R column for each arm (seed means, points) and the bar it prints (domain
    identity's D_R)."""
    body = section(text, R5C_TITLE)
    rows = {r[0]: r for r in table(body, R5C_HEAD, R5C_TITLE)}
    out = {}
    for arm in ARMS:
        if REPORT_ARM[arm] not in rows:
            raise CaptureError(f"{R5C_TITLE}: no {REPORT_ARM[arm]} row")
        out[arm] = num(rows[REPORT_ARM[arm]][R5C_HEAD.index("D_R")], f"{R5C_TITLE} D_R")
    dom = num(rows["domain identity"][R5C_HEAD.index("D_R")], f"{R5C_TITLE} domain D_R")
    bar = num(kv(body, BAR_LABEL, R5C_TITLE), BAR_LABEL)
    if bar != dom:
        raise CaptureError(f"{R5C_TITLE}: the bar {bar} is not domain identity's D_R {dom}")
    return out, bar


@dataclass(frozen=True)
class MainDR:
    """F5's third row: D_R per arm. ``means``: r5c's printed seed means; ``per_seed``: each
    seed's D_R, computed by the report's own quantity (:func:`rlreport.quantities`) on the
    saved scorings; ``n``: the items R holds; ``bar``: r5c's domain-identity bar."""

    n: int
    means: dict[str, float]
    per_seed: dict[str, list[float]]
    bar: float


def dr_per_seed(seeds: dict[str, tuple[int, ...]], runs: Path = RUNS,
                root: Path = ROOT) -> tuple[int, dict[str, list[float]]]:
    """Each arm's D_R per seed (points) from its saved test scorings, by
    grpo-report's own D_R quantity; and the number of items it reads."""
    from .rlscore import task_sets

    lab = RR.labels_for(START, {})
    arms = {}
    for arm in ARMS:
        arms[arm] = []
        for seed in seeds[arm]:
            sc = RR.load_scored(runs / lab[arm](seed) / "score-test", lab[arm](seed))
            if sc is None:
                raise CaptureError(f"no test scoring for {lab[arm](seed)} in {runs}")
            arms[arm].append(sc)
    if RR.same_items(arms):
        raise CaptureError("the scorings cover different items: " + "; ".join(RR.same_items(arms)))
    mine = task_sets(root, "test", False)
    by_id = {t["id"]: t for t in mine["ours"] + mine["onetool"]}
    first = arms["start"][0]
    qs = RR.quantities([by_id[r["id"]] for r in first.ours],
                       [by_id[r["id"]] for r in first.onetool], first.bfcl)
    q = qs["D_R"]
    return len(q.idx), {a: [100 * q.q.value(q.values(sc)) for sc in arms[a]] for a in ARMS}


def load_main_dr(text: str, runs: Path = RUNS, root: Path = ROOT) -> MainDR:
    means, bar = parse_r5c_dr(text)
    n, per = dr_per_seed(parse_r5a(text).seeds, runs, root)
    return MainDR(n, means, per, bar)


def f5_dr_check(dr: MainDR, diffs: dict[str, dict[str, DiffRow]]) -> None:
    """The per-seed D_R must give r5c's seed means and r5b's D_R differences and seed pairs
    (to the printed rounding)."""
    for a in ARMS:
        if abs(mean(dr.per_seed[a]) - dr.means[a]) > 0.051:
            raise CaptureError(f"the scorings give {a} D_R {mean(dr.per_seed[a]):+.2f}, r5c "
                               f"{dr.means[a]:+.1f}")
    for comp, (a, b) in (("RL - start", ("rl", "start")), ("control - start", ("control", "start")),
                         ("RL - control", ("rl", "control")), ("RL - SFT-same", ("rl", "sftsame"))):
        row = diffs[comp][F5_DR_KEY]
        got = mean(dr.per_seed[a]) - mean(dr.per_seed[b])
        if abs(got - row.diff) > 0.051:
            raise CaptureError(f"the scorings give {comp} D_R {got:+.2f}, r5b {row.diff:+.1f}")
        pairs = [x - y for x, y in zip(dr.per_seed[a], dr.per_seed[b], strict=True)]
        if len(pairs) != len(row.pairs) or any(abs(x - y) > 0.51
                                               for x, y in zip(pairs, row.pairs, strict=True)):
            raise CaptureError(f"the scorings give {comp} D_R pairs {pairs}, r5b {row.pairs}")


def f5_dr_range(dr: MainDR) -> None:
    """D_R runs from -100 to +100; F5 draws its row on the 0-100 axis of the rows above.
    Refuse any mean, seed or bar off that axis rather than draw it into the labels. Pure."""
    vals = ([("the bar", dr.bar)] + [(f"{a} mean", v) for a, v in dr.means.items()]
            + [(f"{a} per-seed value {i + 1}", v) for a, vs in dr.per_seed.items()
               for i, v in enumerate(vs)])
    off = [f"{k} {v:+.1f}" for k, v in vals if not 0 <= v <= 100]
    if off:
        raise CaptureError("D_R off F5's 0-100 axis: " + ", ".join(off))


@dataclass(frozen=True)
class Example:
    stratum: str
    offered: str
    needs: str
    request: str


EXAMPLES_TITLE = "Examples from test"


def parse_examples(text: str) -> dict[str, Example]:
    """``tasks --onetool``'s "Examples from test": one item per stratum."""
    body = [line for line in section(text, EXAMPLES_TITLE) if line.strip()]
    out, i = {}, 0
    while i < len(body):
        head = re.fullmatch(r"  (\S.*):", body[i])
        if not head or i + 2 >= len(body):
            raise CaptureError(f"{EXAMPLES_TITLE}: {body[i]!r} is not a stratum line")
        tools = re.fullmatch(r"    offered (\S+), needs (\S+):", body[i + 1])
        if not tools:
            raise CaptureError(f"{EXAMPLES_TITLE}: {body[i + 1]!r}")
        req, j = [], i + 2
        while j < len(body) and body[j].startswith("      "):
            req.append(body[j][6:])
            j += 1
        if not req:
            raise CaptureError(f"{EXAMPLES_TITLE}: no request under {head.group(1)!r}")
        out[head.group(1)] = Example(head.group(1), tools.group(1), tools.group(2),
                                     " ".join(req))
        i = j
    if set(out) != {s.name for s in ot.STRATA}:
        raise CaptureError(f"{EXAMPLES_TITLE}: strata {sorted(out)}")
    return out


# --------------------------------------------------------------------------
# Pure helpers: the group, the training windows, the takeaways
# --------------------------------------------------------------------------

# rlreport.GROUP_RULE (r1b prints it): pick_group applies it, and the figure refuses a
# group the report did not print or a rule other than this one.


def groups_in_order(rows: list[dict]) -> dict[str, list[dict]]:
    """A step's rollouts grouped by task, in the order sampled. Pure."""
    out: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: (r["slot"], r["sample"])):
        out.setdefault(r["task"], []).append(r)
    return out


def group_state(rewards: list[float]) -> str:
    """'all right', 'all wrong' or 'mixed'. Pure."""
    if max(rewards) != min(rewards):
        return "mixed"
    return "all right" if rewards[0] == 1 else "all wrong"


def pick_group(groups: dict[str, list[dict]]) -> str:
    """:data:`GROUP_RULE` on one step's groups. Pure."""
    order = list(groups)

    def mixed(t):
        return group_state([r["reward"] for r in groups[t]]) == "mixed"
    return next((t for t in order if groups[t][0]["kind"] == ot.FITS and mixed(t)),
                next((t for t in order if mixed(t)), order[0]))


def called_name(text: str) -> str | None:
    """The function a reply calls (the first ``<tool_call>``'s name), "?" if its JSON does
    not parse, None if it has no tag. Pure."""
    if TAG not in text:
        return None
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not m:
        return "?"
    try:
        return str(json.loads(m.group(1))["name"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return "?"


@dataclass(frozen=True)
class Window:
    step: int  # the last step in the window
    reward: float
    c_plus: tuple[int, int]
    c_minus: tuple[int, int]

    @staticmethod
    def pct(pair: tuple[int, int]) -> float | None:
        return None if pair[1] == 0 else 100 * pair[0] / pair[1]


def windows(steps: list[dict], every: int = 10) -> list[Window]:
    """r4a's rows: per ``every`` steps, the mean reward and c+ / c- pooled (calls / replies
    on one-tool prompts that need / don't need one). Pure."""
    out = []
    for i in range(0, len(steps), every):
        w = steps[i:i + every]
        out.append(Window(w[-1]["step"], sum(r["reward"] for r in w) / len(w),
                          (sum(r["c_plus"][0] for r in w), sum(r["c_plus"][1] for r in w)),
                          (sum(r["c_minus"][0] for r in w), sum(r["c_minus"][1] for r in w))))
    return out


def r4a_check(ws: list[Window], capture: str, what: str) -> None:
    """``ws`` against a grpo-train capture's r4a table (reward to 3 places, c+ / c- to whole
    percents); a CaptureError on any difference."""
    rows = table(section(capture, "Training, step by step (r4a)"),
                 ["step", "reward", "mixed", "KL", "r min", "r max", "clip", "c+", "c-"], what)
    if [int(r[0]) for r in rows] != [w.step for w in ws]:
        raise CaptureError(f"{what}: the capture's steps are not the windows'")
    for r, w in zip(rows, ws, strict=True):
        got = [f"{w.reward:.3f}", *("-" if Window.pct(p) is None else f"{Window.pct(p):.0f}%"
                                    for p in (w.c_plus, w.c_minus))]
        if [r[1], r[7], r[8]] != got:
            raise CaptureError(f"{what}, step {w.step}: capture {r[1]}, {r[7]}, {r[8]} "
                               f"vs steps.jsonl {got}")


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def join_words(items: list[str]) -> str:
    if not items:
        raise ValueError("nothing to join")
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# Where a model sits on F3 / F6's axes, read from its two call rates (points). The
# thresholds are the figure's, stated in its notes: D = c+ - c- of 50 or more is "reads the
# tool"; both rates at 50 or more is "calls regardless"; both under 50 is "calls on few".
READS, REGARDLESS, FEW, BETWEEN = "reads", "regardless", "few", "between"


def habit(c_plus: float, c_minus: float) -> str:
    """Pure."""
    if c_plus - c_minus >= 50:
        return READS
    if c_plus >= 50 and c_minus >= 50:
        return REGARDLESS
    if c_plus < 50 and c_minus < 50:
        return FEW
    return BETWEEN


HABIT_PHRASE = {READS: "calls mostly where the tool fits",
                REGARDLESS: "calls on most prompts whether the tool fits or not",
                FEW: "rarely calls at all"}


def habit_phrase(r: Rates) -> str:
    h = habit(r.c_plus, r.c_minus)
    return HABIT_PHRASE.get(h, f"calls on {r.c_plus:.0f}% where it should and "
                               f"{r.c_minus:.0f}% where it shouldn't")


def f3_title(ours: list[Rates], bfcl: list[Rates]) -> str:
    """F3's takeaway from the start's per-seed rates (its seed mean decides; a seed that
    reads differently is named). Pure."""
    def part(rates):
        m = Rates(mean(r.c_plus for r in rates), mean(r.c_minus for r in rates))
        odd = len({habit(r.c_plus, r.c_minus) for r in rates}) > 1
        return habit_phrase(m) + (" (the seeds differ)" if odd else "")
    return f"The start {part(ours)} on our one-tool test, and {part(bfcl)} on BFCL's"


def f6_title(rf: ReadOrFlip) -> str:
    """F6's takeaway: where RL moved the start on each source. Pure."""
    def move(src):
        s, r = src["start"], src["rl"]
        hs, hr = habit(s.c_plus, s.c_minus), habit(r.c_plus, r.c_minus)
        if hr == hs:
            return "stayed where the start was"
        if hr == READS:
            return "moved to calling where the tool fits and not where it doesn't"
        if hr == REGARDLESS:
            return "moved to calling regardless of the tool (the rule flipped)"
        return f"moved from c+ {s.c_plus:.0f}, c- {s.c_minus:.0f} to {r.c_plus:.0f}, " \
               f"{r.c_minus:.0f}"
    a, b = move(rf.ours), move(rf.bfcl)
    if a == b:
        return f"After RL the model {a}, on our one-tool test and on BFCL"
    return f"After RL the model {a} on our one-tool test, and {b} on BFCL"


def f4_title(rl: list[list[Window]], control: list[list[Window]]) -> str:
    """F4's takeaway: the change in mean reward, first window to last, per arm (seed means).
    "not under shuffled rewards" when the control's change is under a quarter of RL's and
    every RL seed rose more than every control seed. Pure."""
    def rise(runs):
        return [ws[-1].reward - ws[0].reward for ws in runs]
    r, c = rise(rl), rise(control)
    if mean(r) <= 0:
        return "Mean reward did not rise under the real reward"
    if abs(mean(c)) < 0.25 * mean(r) and min(r) > max(c):
        return "Mean reward rose under the real reward and not under shuffled rewards"
    return "Mean reward rose under the real reward, and under shuffled rewards too"


# F5's level rows: (label, r5a categories, r5b key, r5a's seed-mean level row). Its third
# row, D_R, is drawn from r5c and the scorings (:class:`MainDR`), not from r5a.
F5_ROWS = (("Our tasks that need a call: right", ("choose+fill", "tricky arguments"),
            "1 ours call right", "ours, call right"),
           ("Our tasks where no tool fits: declined", ("no tool fits",), "2 ours no-fit decl",
            "ours, no fit, declined"))
F5_DR_LABEL = "One-tool test: $D_R$, reading-required subset"
F5_DR_WORDS = "One-tool test, D_R on the reading-required subset"
F5_DR_KEY = "3 D_R"
F5_KEYS = tuple(k for _, _, k, _ in F5_ROWS) + (F5_DR_KEY,)
# Which rows primary 5 reads (primaries 2 and 4, and primary 3's PRIMARY5 rows; the rest are
# description): rlreport.primary5, the rule
# r5b prints by.


def f5_levels_check(rc: RightCounts, levels) -> None:
    """r5a's printed seed means must be its per-seed counts' (to the printed rounding)."""
    for _, cats, _, row in F5_ROWS:
        if row not in levels:
            raise CaptureError(f"r5a prints no {row!r} level")
        n, got = levels[row]
        if n != rc.n(cats):
            raise CaptureError(f"r5a's {row!r} counts {n} items, its categories {rc.n(cats)}")
        for a in ARMS:
            if abs(got[a] - rc.level(a, cats)[0]) > 0.051:
                raise CaptureError(f"r5a's {row!r} {a} {got[a]} is not its counts' "
                                   f"{rc.level(a, cats)[0]:.2f}")


def f5_check(rc: RightCounts, diffs: dict[str, dict[str, DiffRow]]) -> None:
    """r5a's levels must give r5b's point differences (to the printed rounding)."""
    for _, cats, key, _ in F5_ROWS:
        if key is None:
            continue
        for comp, (a, b) in (("RL - start", ("rl", "start")),
                             ("control - start", ("control", "start")),
                             ("RL - control", ("rl", "control")),
                             ("RL - SFT-same", ("rl", "sftsame"))):
            got = rc.level(a, cats)[0] - rc.level(b, cats)[0]
            if abs(got - diffs[comp][key].diff) > 0.051:
                raise CaptureError(f"r5a gives {comp} {got:+.2f} on {key}, r5b "
                                   f"{diffs[comp][key].diff:+.1f}")


def f5_title(diffs: dict[str, dict[str, DiffRow]]) -> str:
    """F5's takeaway from r5b on its three rows (primaries 1, 2 and 3's D_R): where RL beat
    the start and the control (both claims, positive), and how SFT-same compares on the
    rows primary 5 reads. Pure."""
    keys = list(F5_KEYS)
    names = {keys[0]: "the tasks that need a call", keys[1]: "the no-fit tasks",
             keys[2]: "the one-tool $D_R$"}
    # what the rows are: primaries 1 and 2 (our tasks) and primary 3's D_R alone, on the
    # one-tool test (its D_near and c+ / c- are not drawn, so the title doesn't judge them)
    rows = (f"primaries {join_words([k.split(' ', 1)[0] for k in keys[:2]])} and "
            f"{names[keys[2]]}")
    won = [k for k in keys if all(diffs[c][k].claim and diffs[c][k].diff > 0
                                  for c in ("RL - start", "RL - control"))]
    if len(won) == len(keys):
        head = ("RL beat the start and the shuffle control on all "
                f"{number_word(len(keys))} rows: {rows}")
    elif won:
        head = ("RL beat the start and the shuffle control on "
                f"{join_words([names[k] for k in won])} only")
    else:
        head = ("RL did not beat both the start and the shuffle control on any of the "
                f"{number_word(len(keys))} rows: {rows}")
    sft = [diffs["RL - SFT-same"][k] for k in keys if primary5(k)]
    if all(d.reading in ("differ", "both") and d.diff < 0 for d in sft):
        tail = "SFT on the same prompts scored higher still"
    elif all(d.reading in ("differ", "both") and d.diff > 0 for d in sft):
        tail = "it also scored above SFT on the same prompts"
    elif all(d.reading == "match" for d in sft):
        tail = "SFT on the same prompts matched it within 5 points"
    else:
        tail = "against SFT on the same prompts the readings differ by measure"
    return f"{head}; {tail}"


def f2_cells(tasks: list[dict]) -> dict[str, list[bool]]:
    """F2's rules on the three items: rule -> whether it calls, per item. Pure."""
    return {"always call": [True] * len(tasks), "never call": [False] * len(tasks),
            "domain identity": [SC.domain_identity_calls(t) for t in tasks],
            "reads the tool": [SC.call_expected(t) for t in tasks]}


def repr_rule(rule: str) -> str:
    return f'"{rule}"'


def f2_title(tasks: list[dict], cols: list[str]) -> str:
    """Which rules get every item right, and where domain identity fails. Pure."""
    cells = f2_cells(tasks)
    right = [SC.call_expected(t) for t in tasks]
    perfect = [r for r, calls in cells.items() if calls == right]
    miss = [c for c, got, want in zip(cols, cells["domain identity"], right, strict=True)
            if got != want]
    head = f"Same shape, different right answers: only {join_words([repr_rule(r) for r in perfect])} gets " \
           f"all {len(tasks)} right"
    if "domain identity" in perfect or not miss:
        return head
    return f"{head}; \"domain identity\" misses the {join_words(miss)}"


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------

def header(ax, x, top, title: str, subtitle: str | None = None, width_in: float = 12.6):
    """The title (bold) and a wrapped subtitle; returns the y under them."""
    ax.text(x, top, title, ha="left", va="center", fontsize=13.5, fontweight="bold",
            color=plt.rcParams["text.color"])
    y = top - 0.36
    if subtitle:
        for line in _wrap_sans(subtitle, width_in, 10.0):
            ax.text(x, y, line, ha="left", va="center", fontsize=10,
                    color=plt.rcParams["axes.labelcolor"])
            y -= 0.22
    return y


def _wrap_sans(text: str, width_in: float, size: float) -> list[str]:
    """Greedy wrap by measured width (the house sans font)."""
    fig = plt.figure()
    r = fig.canvas.get_renderer()
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        t = fig.text(0, 0, trial, fontsize=size)
        if t.get_window_extent(r).width / fig.dpi > width_in and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
        t.remove()
    if cur:
        lines.append(cur)
    plt.close(fig)
    return lines


def marker_style(entity: str, pal: dict[str, str], *, faint: bool = False) -> dict:
    """The marker each entity draws with, in every figure."""
    c = pal["ref"] if entity in ("untrained", "rerun", "domain") else pal[entity]
    m = {"start": "o", "rl": "o", "control": "s", "sftsame": "D", "untrained": "o",
         "rerun": "o", "domain": "^", "abl": "X"}[entity]
    hollow = entity in ("control", "rerun")
    return dict(marker=m, ms={"D": 7.5, "X": 10.0}.get(m, 8.5), mfc="none" if hollow else c, mec=c,
                mew=1.8 if hollow else 1.0, color=c, alpha=0.55 if faint else 1.0,
                linestyle="none")


def place_labels(fig, ax, items, avoid_xy, size=9.5, thin_xy=(), taken_boxes=()):
    """Put each label ``(x, y, text, colour)`` next to its point (data coordinates) at the
    first candidate offset whose box stays inside the axes and clear of the boxes placed
    so far and of every point in ``avoid_xy``; a far offset gets a leader line. Raises if
    a label finds no place."""
    r = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(r)
    pts = [ax.transData.transform(p) for p in avoid_xy]
    pad = 7 * fig.dpi / 72
    taken = [(x - pad, y - pad, x + pad, y + pad) for x, y in pts] + list(taken_boxes)
    thin = 2 * fig.dpi / 72  # points along an arrow: keep labels off the line itself
    taken += [(x - thin, y - thin, x + thin, y + thin)
              for x, y in (ax.transData.transform(p) for p in thin_xy)]
    cands = []
    for rad in (9, 16, 26, 38, 52, 68, 86):
        for ang in (45, 135, -45, -135, 0, 180, 90, -90, 22, 158, -22, -158, -60, -120,
                    -75, -105, 60, 120):
            a = math.radians(ang)
            cands.append((rad * math.cos(a), rad * math.sin(a), rad))
    for x, y, text, colour in items:
        for dx, dy, rad in cands:
            ha = "left" if dx > 1 else "right" if dx < -1 else "center"
            va = "bottom" if dy > 1 else "top" if dy < -1 else "center"
            lead = rad >= 26
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va=va, fontsize=size, color=colour, zorder=6,
                            arrowprops=dict(arrowstyle="-", color=colour, lw=0.7,
                                            shrinkA=1, shrinkB=5) if lead else None)
            t.update_positions(r)
            bb = Text.get_window_extent(t, r)  # the text alone, not its leader line
            box_ = (bb.x0 - 2, bb.y0 - 1, bb.x1 + 2, bb.y1 + 1)
            inside = (box_[0] >= axbox.x0 and box_[2] <= axbox.x1 and box_[1] >= axbox.y0
                      and box_[3] <= axbox.y1)
            clear = all(box_[2] < o[0] or box_[0] > o[2] or box_[3] < o[1] or box_[1] > o[3]
                        for o in taken)
            if inside and clear:
                taken.append(box_)
                break
            t.remove()
        else:
            raise CaptureError(f"no room for the label {text!r}")


def column_ys(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Label heights for points at ``ys``: the same order as ``ys`` (so leaders don't
    cross), at least ``gap`` apart, centred on the points' mean and kept in [lo, hi].
    Pure."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    n = len(ys)
    if all(ys[b] - ys[a] >= gap for a, b in zip(order, order[1:], strict=False)) and \
            all(lo <= y <= hi for y in ys):
        return list(ys)  # already apart: each label level with its point
    centre = sum(ys) / n
    start = min(max(centre - gap * (n - 1) / 2, lo), hi - gap * (n - 1))
    out = [0.0] * n
    for k, i in enumerate(order):
        out[i] = start + k * gap
    return out


def label_column(fig, ax, items, x_text: float, surface: str, size: float = 9.5,
                 ys: list[float] | None = None, leaders: str = "across") -> list:
    """Labels ``(x, y, text, colour)`` stacked in a column at ``x_text`` (data units),
    ordered by y (or at ``ys``). Leaders: "across" runs out horizontally from the point,
    then to its label; "down" drops vertically from the point, then runs across to its
    label; "none" draws none. Returns the labels' boxes (display units)."""
    h_in = ax.get_position().height * fig.get_figheight()
    lo, hi = ax.get_ylim()
    gap = (size * 1.45 / 72) * (hi - lo) / h_in
    if ys is None:
        ys = column_ys([y for _, y, _, _ in items], gap, lo + gap / 2, hi - gap / 2)
    boxes = []
    r = fig.canvas.get_renderer()
    for (x, y, text, colour), yl in zip(items, ys, strict=True):
        if leaders == "across":
            ax.plot([x + 1.6, x_text - 4, x_text - 0.8], [y, y, yl], color=colour, lw=0.7,
                    zorder=5)
        elif leaders == "down":
            ax.plot([x, x, x_text - 0.8], [y - 1.8, yl, yl], color=colour, lw=0.7, zorder=5)
        t = ax.text(x_text, yl, text, ha="left", va="center", fontsize=size, color=colour,
                    zorder=6, bbox=dict(boxstyle="square,pad=0.1", facecolor=surface,
                                        edgecolor="none"))
        bb = Text.get_window_extent(t, r)
        boxes.append((bb.x0 - 2, bb.y0 - 1, bb.x1 + 2, bb.y1 + 1))
    return boxes


DIAGONAL = [(k / 2, k / 2) for k in range(40, 201)]  # labels keep off y = x (from 20%)


def rate_axes(ax, theme: Theme, title: str, xlabel: str, ylabel: str) -> None:
    """F3 / F6's square axes: x = c-, y = c+, both 0-100, the diagonal, corner words."""
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 105)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 101, 25))
    ax.set_yticks(range(0, 101, 25))
    ax.set_xticklabels([f"{k}%" for k in range(0, 101, 25)])
    ax.set_yticklabels([f"{k}%" for k in range(0, 101, 25)])
    ax.plot([0, 100], [0, 100], color=theme.muted, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.text(66, 60, "calls regardless of the tool (c+ = c-)", ha="center", va="center",
            fontsize=9, color=theme.muted, rotation=45, rotation_mode="anchor", zorder=1)
    ax.set_title(title, loc="left", fontsize=12, pad=8)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)


def check_palette(theme: Theme) -> dict[str, str]:
    bad = palette_problems(theme)
    if bad:
        raise CaptureError("the palette fails: " + "; ".join(bad))
    return palette(theme)


def pts(x: float) -> str:
    return f"{x:.1f}"


# --------------------------------------------------------------------------
# F1: one real group of eight
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class GroupFigure:
    group: OneGroup
    texts: tuple[str, ...]           # the 8 full replies
    ended: tuple[str, ...]
    step: int
    tool_description: str
    states: tuple[tuple[str, str], ...]  # (kind, state) per group of the step, in order
    run: str
    rule: str = GROUP_RULE               # as r1b printed it
    counts: dict | None = None           # r1b's strip counts as printed


def load_one_group(report: str, runs: Path = RUNS, train: Path = ONETOOL_TRAIN) -> GroupFigure:
    """r1b from the report, joined with RL seed 1's saved rollouts of step 1 (refused if
    the rule picks another group or any reward or advantage differs)."""
    from . import tools

    g = parse_r1(report)
    rule, printed = parse_r1_strip(report)
    if rule != GROUP_RULE:
        raise CaptureError(f"r1b's rule is {rule!r}, not rlreport.GROUP_RULE")
    run = runs / f"{START}-rl-seed1"
    f = run / "rollouts.jsonl"
    if not f.exists():
        raise CaptureError(f"{f} is missing")
    step = []
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["step"] > 1:
                break
            step.append(r)
    groups = groups_in_order(step)
    if pick_group(groups) != g.task:
        raise CaptureError(f"the rule picks {pick_group(groups)}, the report printed {g.task}")
    rows = groups[g.task]
    if [r["reward"] for r in rows] != [x.reward for x in g.replies] or any(
            f"{r['advantage']:+.2f}" != f"{x.advantage:+.2f}" for r, x in zip(rows, g.replies,
                                                                             strict=True)):
        raise CaptureError("the rollouts' rewards or advantages are not r1b's")
    for r, x in zip(rows, g.replies, strict=True):
        short = " ".join(r["text"].split())
        if not x.short.startswith(short[:34].rstrip()):
            raise CaptureError(f"reply {x.sample}: the rollout's text is not r1b's")
    task = next((json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()
                 if f'"id": "{g.task}"' in line), None)
    if task is None or task["request"] != g.request or tuple(task["tools"]) != g.tools:
        raise CaptureError(f"{g.task} in {train.name} is not the task r1a printed")
    states = tuple((rs[0]["kind"], group_state([r["reward"] for r in rs]))
                   for rs in groups.values())
    gf = GroupFigure(g, tuple(r["text"] for r in rows), tuple(r["ended"] for r in rows), 1,
                     tools.schema(g.tools[0])["description"], states,
                     f"{START}-rl-seed1", rule, printed)
    if one_group_counts(gf) != printed:
        raise CaptureError(f"r1b's strip counts {printed} are not the rollouts' "
                           f"{one_group_counts(gf)}")
    return gf


def reply_outcome(text: str, ended: str, offered: tuple[str, ...]) -> str:
    """What a reply did, in words (descriptive; the reward is the checker's). Pure."""
    name = called_name(text)
    if name is None:
        return "declines" if text.strip() else "empty"
    if name == "?":
        return "call that doesn't parse"
    return f"calls {name}" + ("" if name in offered else " (not offered)")


def one_group_counts(gf: GroupFigure) -> dict[str, int]:
    """The step's groups counted by state from the rollouts (r1b prints the same keys;
    load_one_group refuses a mismatch). Pure."""
    one = [s for k, s in gf.states if k in ot.KINDS]
    fits = [s for k, s in gf.states if k == ot.FITS]
    return {"groups": len(gf.states), "mixed": sum(s == "mixed" for _, s in gf.states),
            "one_tool": len(one), "one_tool_mixed": sum(s == "mixed" for s in one),
            "fits": len(fits), "fits_mixed": sum(s == "mixed" for s in fits)}


def one_group_title(g: OneGroup) -> str:
    """F1's takeaway: in a mixed group, what the rewarded replies were and the advantage
    they get ("one decline in eight gets +2.47"). Pure."""
    rs = [r.reward for r in g.replies]
    if group_state(rs) != "mixed":
        return "This group is not mixed, so the reward gives it no push: every advantage is 0"
    won = [r for r in g.replies if r.reward == 1]
    noun = "decline" if g.kind == ot.NOT_FIT else "right call"
    k, n = len(won), len(g.replies)
    advs = {f"{r.advantage:+.2f}" for r in won}
    if len(advs) != 1:
        raise CaptureError("the rewarded replies' advantages differ")
    many = k != 1
    return (f"Only a mixed group like this one gets a push from the reward: {number_word(k)} {noun}"
            f"{'s' if many else ''} in {number_word(n)} get{'' if many else 's'} "
            f"{advs.pop()}")


def one_group_subtitle(gf: GroupFigure) -> str:
    g = gf.group
    right = sum(r.reward == 1 for r in g.replies)
    advs = sorted({f"{r.advantage:+.2f}" for r in g.replies}, reverse=True)
    return (f"RL seed 1, step {gf.step}, sampled from the start. {right} of {len(g.replies)} "
            f"replies scored 1; group mean {g.mean:.3f}, standard deviation {g.std:.3f}, so the advantages are "
            f"{join_words(advs)}.")


def one_group_alt(gf: GroupFigure) -> str:
    g = gf.group
    outs = [reply_outcome(t, e, g.tools) for t, e in zip(gf.texts, gf.ended, strict=True)]
    reps = "; ".join(f"reply {r.sample}: {o}, reward {r.reward:g}, advantage {r.advantage:+.2f}"
                     for r, o in zip(g.replies, outs, strict=True))
    return (f"One real group of eight replies from RL's first step. The prompt offers one "
            f"tool, {g.tools[0]}, for the request \"{g.request}\"; the right answer is "
            f"{'to decline' if g.kind == ot.NOT_FIT else 'a call'}. {reps}. Group mean "
            f"{g.mean:.3f}, standard deviation {g.std:.3f}.")


def figure_one_group(theme: Theme, gf: GroupFigure, out: Path | None = None) -> Path:
    check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    # Colour here is reward, not arm (orange is RL everywhere else): the rewarded reply is
    # drawn in ink, the rest in greys; mixed groups are hatched, not coloured.
    hi = ink
    g = gf.group
    W = 13.0
    fig, ax = canvas(W, 9.0)
    top = 8.7
    y = header(ax, 0.2, top, one_group_title(g), one_group_subtitle(gf))
    # the prompt
    px, pw = 0.2, 3.55
    ptop = y - 0.25
    ax.text(px, ptop, "The prompt", ha="left", va="center", fontsize=11.5,
            fontweight="bold", color=ink)
    lines = [("tool offered (the only one)", g.tools[0], MONO),
             ("what it does", gf.tool_description, None),
             ("request", g.request, None),
             ("right answer", "decline: the tool doesn't fit" if g.kind == ot.NOT_FIT
              else g.reference, None),
             ("reward", g.rule, None)]
    yy = ptop - 0.32
    box_top = yy + 0.12
    for label, value, family in lines:
        ax.text(px + 0.12, yy, label, ha="left", va="center", fontsize=9, color=muted)
        yy -= 0.2
        for line in _wrap_sans(value, pw - 0.3, 10.0) if family is None else [value]:
            ax.text(px + 0.12, yy, line, ha="left", va="center", fontsize=10 if family is None
                    else 9.5, color=ink, family=family or plt.rcParams["font.family"])
            yy -= 0.2
        yy -= 0.1
    box(ax, px, yy + 0.05, pw, box_top - yy - 0.05, theme.axis, fill=tint(theme), z=0)
    # the replies
    cx = px + pw + 0.55
    arrow(ax, px + pw + 0.08, ptop - 1.2, cx - 0.1, ptop - 1.2, muted)
    ax.text((px + pw + cx) / 2, ptop - 1.05, "sample 8", ha="center", va="bottom",
            fontsize=8.5, color=muted)
    card_w, adv_w = 4.6, 2.1
    ax.text(cx, ptop, "8 replies (temperature 1)", ha="left", va="center", fontsize=11.5,
            fontweight="bold", color=ink)
    rew_x = cx + card_w + 0.35
    adv_x0 = rew_x + 0.55
    ax.text(rew_x, ptop, "reward", ha="center", va="center", fontsize=10, color=sec)
    ax.text(adv_x0 + adv_w / 2, ptop, "advantage", ha="center", va="center", fontsize=10,
            color=sec)
    amax = max(abs(r.advantage) for r in g.replies) or 1.0
    zero = adv_x0 + adv_w / 2  # the axis is symmetric about 0
    pitch = 0.56
    y0 = ptop - 0.42
    size = 8.6
    cw = char_width(size)
    for k, (r, text, ended) in enumerate(zip(g.replies, gf.texts, gf.ended, strict=True)):
        yc = y0 - k * pitch
        outcome = reply_outcome(text, ended, g.tools)
        good = r.reward == 1
        box(ax, cx, yc - pitch / 2 + 0.05, card_w, pitch - 0.1,
            hi if good else theme.axis, lw=2.0 if good else 1.0, z=1)
        flat = " ".join(text.split())
        room = int((card_w - 0.25) / cw)
        shown = flat if len(flat) <= room else flat[:room - 3] + "..."
        ax.text(cx + 0.12, yc + 0.08, shown, ha="left", va="center", fontsize=size,
                family=MONO, color=ink)
        ax.text(cx + 0.12, yc - 0.13, f"#{r.sample}  {outcome}", ha="left", va="center",
                fontsize=9, color=hi if good else sec,
                fontweight="bold" if good else "normal")
        # reward chip
        fill = hi if good else "none"
        box(ax, rew_x - 0.17, yc - 0.13, 0.34, 0.26, hi if good else theme.axis,
            fill=fill, lw=1.2, r=0.06, z=2)
        ax.text(rew_x, yc, f"{r.reward:g}", ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=theme.surface if good else sec, zorder=4)
        # advantage bar
        x1 = zero + (adv_w / 2) * r.advantage / amax
        ax.add_patch(Rectangle((min(zero, x1), yc - 0.11), abs(x1 - zero), 0.22,
                               facecolor=hi if r.advantage > 0 else theme.muted,
                               edgecolor="none", zorder=2))
        ax.text(x1 + (0.06 if r.advantage > 0 else -0.06), yc, f"{r.advantage:+.2f}",
                ha="left" if r.advantage > 0 else "right", va="center", fontsize=9.5,
                color=ink)
    ylast = y0 - (len(g.replies) - 1) * pitch
    ax.plot([zero, zero], [y0 + 0.3, ylast - 0.3], color=theme.axis, lw=1.0, zorder=1)
    ax.text(zero, ylast - 0.42, "0", ha="center", va="center", fontsize=9, color=muted)
    ax.text(adv_x0 + adv_w / 2, ylast - 0.66,
            f"(reward - {g.mean:.3f}) / ({g.std:.3f} + 1e-4)", ha="center", va="center",
            fontsize=9, color=sec)
    bottom = ylast - 0.95
    ax.set_ylim(bottom, 9.0)
    fig.set_size_inches(W, 9.0 - bottom)
    return save_both(fig, "one-group", theme, out)


# --------------------------------------------------------------------------
# The GRPO loop, step by step: F1's group, rewards -> mean and std -> advantages
# --------------------------------------------------------------------------

MINUS = "−"  # a real minus sign, as the post prints negative numbers


def signed(x: float, places: int = 2) -> str:
    """``+2.47`` / ``−0.35``: the sign always shown, a real minus sign. Pure."""
    return f"{x:+.{places}f}".replace("-", MINUS)


@dataclass(frozen=True)
class AdvantageSteps:
    rewards: tuple[float, ...]
    mean: float
    std: float          # the sample std (n - 1), as grpo.group_advantages takes it
    eps: float          # grpo.EPS, added to the std before dividing
    advantages: tuple[float, ...]
    words: tuple[str, ...]  # per reply: "declined" or "called"


def advantage_steps(gf: GroupFigure) -> AdvantageSteps:
    """F1's group recomputed by the training code's own :func:`grpo.group_advantages`
    (refused if the mean, std or any advantage differs from what r1b printed, or a reply
    is neither a decline nor a call of a contacts tool that wasn't offered)."""
    import torch

    from . import grpo

    g = gf.group
    rewards = torch.tensor([[r.reward for r in g.replies]], dtype=torch.float64)
    advs = grpo.group_advantages(rewards)[0].tolist()
    mean = rewards.mean().item()
    std = rewards.std().item()
    if f"{mean:.3f}" != f"{g.mean:.3f}" or f"{std:.3f}" != f"{g.std:.3f}":
        raise CaptureError(f"advantage-steps: mean, std {mean:.3f}, {std:.3f} are not r1b's "
                           f"{g.mean:.3f}, {g.std:.3f}")
    if any(f"{a:+.2f}" != f"{r.advantage:+.2f}" for a, r in zip(advs, g.replies, strict=True)):
        raise CaptureError("advantage-steps: group_advantages disagrees with r1b's advantages")
    words = []
    for r, text, ended in zip(g.replies, gf.texts, gf.ended, strict=True):
        out = reply_outcome(text, ended, g.tools)
        if out == "declines" and r.reward == 1:
            words.append("declined")
        elif (r.reward == 0 and out.startswith("calls ") and out.endswith("(not offered)")
              and "contact" in out):
            words.append("called")
        else:
            raise CaptureError(f"advantage-steps: reply {r.sample} ({out}, reward "
                               f"{r.reward:g}) is not a rewarded decline or an unrewarded "
                               "call of a contacts tool")
    return AdvantageSteps(tuple(float(r.reward) for r in g.replies), mean, std, grpo.EPS,
                          tuple(advs), tuple(words))


def advantage_steps_title(s: AdvantageSteps) -> str:
    """Rewarded replies against the rest: the fewer side gets the bigger advantage. Pure."""
    k, n = sum(r == 1 for r in s.rewards), len(s.rewards)
    if k in (0, n):
        return "When every reply scores the same, every advantage is 0"
    right = "The one right reply gets" if k == 1 else f"The {number_word(k)} right replies get"
    wrong = ("the one wrong one" if n - k == 1 else f"the {number_word(n - k)} wrong ones")
    if k < n - k:
        return f"{right} a big push; {wrong} a small pull"
    if k > n - k:
        return f"{right} a small push; {wrong} a big pull"
    return f"{right} a push; {wrong} a pull of the same size"


def advantage_steps_lines(s: AdvantageSteps) -> list[tuple[str, str]]:
    """Stage 2's worked lines, (the replies' word, arithmetic), one per distinct reward,
    highest first. Pure."""
    seen: dict[float, tuple[str, float]] = {}
    for r, a, w in zip(s.rewards, s.advantages, s.words, strict=True):
        seen.setdefault(r, (w, a))
    return [(w, f"({r:g} {MINUS} {s.mean:.3f}) / {s.std:.3f} = {signed(a)}")
            for r, (w, a) in sorted(seen.items(), reverse=True)]


def advantage_steps_alt(s: AdvantageSteps) -> str:
    k, n = sum(r == 1 for r in s.rewards), len(s.rewards)
    good = next(a for r, a in zip(s.rewards, s.advantages, strict=True) if r == 1)
    bad = next(a for r, a in zip(s.rewards, s.advantages, strict=True) if r == 0)
    return (f"Three steps from rewards to advantages for one group of {n} replies. Rewards: "
            f"{k} reply declined and scores 1, {n - k} called a contacts tool that wasn't "
            f"offered and score 0. Compare with the group: mean {s.mean:.3f}, standard "
            f"deviation {s.std:.3f}; advantage = (reward - mean) / standard deviation. "
            f"Advantages: the decline gets {good:+.2f}, each call {bad:+.2f}.")


def figure_advantage_steps(theme: Theme, s: AdvantageSteps, out: Path | None = None) -> Path:
    check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    # As in F1: colour is reward here, not arm; the rewarded reply in ink, the rest grey.
    n = len(s.rewards)
    bw, bg = 0.54, 0.07                 # a reply's box (or bar) and the gap between
    row = n * bw + (n - 1) * bg
    mid_w, gap = 3.75, 0.7              # stage 2's box; the arrow lanes
    x1 = 0.25
    x2 = x1 + row + gap
    x3 = x2 + mid_w + gap
    W = x3 + row + 0.25
    H = 4.0
    fig, ax = canvas(W, H)
    header(ax, x1, H - 0.3, advantage_steps_title(s))
    head_y = H - 0.85
    for x, label in ((x1, "1  Rewards"), (x2, "2  Compare with the group"),
                     (x3, "3  Advantages")):
        ax.text(x, head_y, label, ha="left", va="center", fontsize=11.5, fontweight="bold",
                color=ink)
    amax = max(abs(a) for a in s.advantages) or 1.0
    up = 1.3                            # the biggest advantage's bar, inches
    zero = head_y - 0.5 - up * max(max(s.advantages), 0) / amax
    lo = zero - up * max(-min(s.advantages), 0) / amax - 0.3  # under the lowest label
    yc = (head_y - 0.3 + lo) / 2        # stages 1 and 2 centre on stage 3's extent
    # 1: the rewards
    bh = 0.78
    for k, (r, word) in enumerate(zip(s.rewards, s.words, strict=True)):
        x = x1 + k * (bw + bg)
        good = r == 1
        box(ax, x, yc - bh / 2, bw, bh, ink if good else theme.axis,
            fill=tint(theme) if good else "none", lw=2.0 if good else 1.0, r=0.06)
        ax.text(x + bw / 2, yc + 0.13, f"{r:g}", ha="center", va="center", fontsize=15,
                fontweight="bold" if good else "normal", color=ink if good else sec, zorder=4)
        ax.text(x + bw / 2, yc - 0.22, word, ha="center", va="center", fontsize=7.5,
                color=ink if good else muted, fontweight="bold" if good else "normal",
                zorder=4)
    ax.text(x1, yc - bh / 2 - 0.25, "called = called a contacts tool, which wasn't offered",
            ha="left", va="center", fontsize=9, color=muted)
    ax.text(x1, yc + bh / 2 + 0.2, f"{n} replies to one prompt, scored 1 or 0", ha="left",
            va="center", fontsize=9.5, color=sec)
    # 2: mean, std and the rule
    lines = advantage_steps_lines(s)
    mh = 2.05
    box(ax, x2, yc - mh / 2, mid_w, mh, theme.axis, fill=tint(theme), lw=1.0, r=0.1)
    yy = yc + mh / 2 - 0.27
    for label, value in (("group mean", f"{s.mean:.3f}"),
                         ("standard deviation", f"{s.std:.3f}")):
        ax.text(x2 + 0.2, yy, label, ha="left", va="center", fontsize=10.5, color=sec)
        ax.text(x2 + mid_w - 0.2, yy, value, ha="right", va="center", fontsize=13,
                fontweight="bold", color=ink)
        yy -= 0.34
    yy -= 0.06
    ax.plot([x2 + 0.2, x2 + mid_w - 0.2], [yy + 0.12, yy + 0.12], color=theme.axis, lw=0.9)
    ax.text(x2 + 0.2, yy - 0.08, f"advantage = (reward {MINUS} mean) / standard deviation",
            ha="left", va="center", fontsize=10, color=ink)
    yy -= 0.42
    for who, sums in lines:
        ax.text(x2 + 0.2, yy, who, ha="left", va="center", fontsize=10, color=sec)
        ax.text(x2 + mid_w - 0.2, yy, sums, ha="right", va="center", fontsize=10,
                color=ink, fontweight="bold" if who == "declined" else "normal")
        yy -= 0.28
    # 3: the advantages, one bar per reply in the same order
    ax.plot([x3 - 0.05, x3 + row + 0.05], [zero, zero], color=sec, lw=1.0, zorder=3)
    for k, (r, a) in enumerate(zip(s.rewards, s.advantages, strict=True)):
        x = x3 + k * (bw + bg)
        h = up * a / amax
        good = r == 1
        ax.add_patch(Rectangle((x, min(zero, zero + h)), bw, abs(h),
                               facecolor=ink if a > 0 else muted, edgecolor="none", zorder=2))
        ax.text(x + bw / 2, zero + h + (0.14 if a > 0 else -0.14), signed(a), ha="center",
                va="center", fontsize=12 if good else 8.5,
                fontweight="bold" if good else "normal", color=ink if good else sec)
        if a > 0:  # the word under the bar, on the row the negative bars' labels use
            ax.text(x + bw / 2, zero - up * max(-min(s.advantages), 0) / amax - 0.14,
                    s.words[k], ha="center", va="center", fontsize=8.5, fontweight="bold",
                    color=ink)
    ax.text(x3 + row + 0.1, zero, "0", ha="left", va="center", fontsize=9, color=muted)
    # arrows between the stages
    for xa, xb in ((x1 + row, x2), (x2 + mid_w, x3)):
        arrow(ax, xa + 0.12, yc, xb - 0.12, yc, sec, lw=1.6)
    bottom = min(lo - 0.1, yc - mh / 2 - 0.1, yc - bh / 2 - 0.45)
    ax.set_ylim(bottom, H)
    fig.set_size_inches(W, H - bottom)
    return save_both(fig, "advantage-steps", theme, out)


# --------------------------------------------------------------------------
# Execution match: the reference call and the model's call, each on a fresh world
# --------------------------------------------------------------------------

CHECK_DEMO = OUTPUTS / "check-demo.txt"
# The post's failing create_calendar_event example (its table of what execution match
# compares): the reference books 15:00, the model's call 16:00. This one argument is the
# only value typed here; the request and the reference call are check-demo's
# create_calendar_event call as captured, and everything drawn after them comes from
# running both calls with the tools, the checker and the reward the training uses.
EM_CHANGE = ("start_time", "16:00")
# checkers.state_key's fields, in its order (tests check the order against an event)
STATE_KEY_FIELDS = ("date", "start time", "duration", "title", "attendees")
EM_LANES = (("reference", "1  The reference call"), ("model", "2  The model's call"))
# The post's table, the other tools' rows, in its words
EM_OTHERS = ("Other tools are checked on what they did too: the searches by the set of "
             "records found; the calculator by the number and the expression; the math "
             "tools by the answer and the polynomial passed in; the nine operations that "
             "change records by the whole world after the call.")
# The one accent: where the two lanes differ. A highlighter yellow, no arm's colour (this
# figure has no arms); its ink comes from plotting.ink_for.
EM_ACCENT = {"light": "#f2c94c", "dark": "#d9b23a"}


@dataclass(frozen=True)
class ExecMatch:
    request: str
    calls: dict[str, dict]           # lane -> {"name", "arguments"}
    changed: str                     # the argument the model's call changes
    world: dict[str, int]            # a fresh copy's records: calendar, contacts, documents
    day: str                         # the date both calls book
    day_events: dict[str, list[dict]]  # lane -> that day's events after the call, by start
    new_id: dict[str, str]           # lane -> the id of the event the call added
    other_days: int                  # events on other days after the call (same in both)
    same: int                        # events equal in both calendars, as compared
    only: dict[str, list[tuple]]     # lane -> compared events only that lane's calendar has
    exact: bool
    execution: bool
    reward: float


def em_differences(em: ExecMatch) -> list[tuple[str, str, str]]:
    """(field, reference's value, model's value) for each field where the one event only
    the reference's calendar has differs from the one only the model's has. Pure."""
    if len(em.only["reference"]) != 1 or len(em.only["model"]) != 1:
        raise CaptureError("the calendars do not differ by exactly one event each way")
    a, b = em.only["reference"][0], em.only["model"][0]
    return [(f, str(x), str(y)) for f, x, y in zip(STATE_KEY_FIELDS, a, b, strict=True)
            if x != y]


def load_execution_match(capture: str) -> ExecMatch:
    """check-demo's create_calendar_event call (request and reference), the model's call
    with :data:`EM_CHANGE` applied, both run on fresh copies of the made-up world by
    :func:`tools.execute`, compared by :func:`checkers.check_reply` and rewarded by
    :func:`grpo.reward`. Refused unless the checker compared exactly the calendars drawn
    and only the call's day differs."""
    from collections import Counter

    from . import checkers as CK
    from . import grpo
    from . import tools
    from .figures import parse_check_demo

    found = [c for c in parse_check_demo(capture) if c.reference[0] == "create_calendar_event"]
    if len(found) != 1:
        raise CaptureError(f"check-demo: {len(found)} create_calendar_event calls, want 1")
    c = found[0]
    name, ref_args = c.reference
    key, value = EM_CHANGE
    if key not in ref_args or ref_args[key] == value:
        raise CaptureError(f"check-demo's reference has no {key} other than {value!r}")
    calls = {"reference": {"name": name, "arguments": ref_args},
             "model": {"name": name, "arguments": {**ref_args, key: value}}}
    fresh = tools.fresh_state()
    world = {"calendar": len(fresh.calendar), "contacts": len(fresh.contacts),
             "documents": len(fresh.documents)}
    after, new_id, keys = {}, {}, {}
    for lane, call in calls.items():
        state = tools.fresh_state()
        result = tools.execute(name, call["arguments"], state)
        if "created" not in result:
            raise CaptureError(f"the {lane} call did not create an event: {result}")
        new_id[lane] = result["created"]["id"]
        after[lane] = state.calendar
        keys[lane] = CK.state_key(state.calendar)
    raw = f"{TAG}\n{CK.call_text(name, calls['model']['arguments'])}\n</tool_call>"
    check = CK.check_reply(raw, calls["reference"])
    if (check.reference_run is None or check.reply_run is None
            or check.reference_run.compared != keys["reference"]
            or check.reply_run.compared != keys["model"]):
        raise CaptureError("the checker compared calendars other than the ones drawn")
    reward = grpo.reward({"id": "execution-match", "kind": ot.FITS,
                          "reference": calls["reference"]}, raw, grpo.ENDED_TURN)
    days = {after[lane][-1]["date"] for lane in calls}
    if len(days) != 1:
        raise CaptureError(f"the two calls booked different days: {sorted(days)}")
    day = days.pop()
    day_events = {lane: sorted((e for e in after[lane] if e["date"] == day),
                               key=lambda e: (e["start_time"], e["title"])) for lane in calls}
    others = {lane: CK.state_key([e for e in after[lane] if e["date"] != day])
              for lane in calls}
    if others["reference"] != others["model"]:
        raise CaptureError("the calendars differ on another day than the call's")
    ca, cb = Counter(keys["reference"]), Counter(keys["model"])
    em = ExecMatch(request=c.request, calls=calls, changed=key, world=world, day=day,
                   day_events=day_events, new_id=new_id, other_days=len(others["model"]),
                   same=sum((ca & cb).values()),
                   only={"reference": sorted((ca - cb).elements()),
                         "model": sorted((cb - ca).elements())},
                   exact=check.exact, execution=check.execution, reward=reward)
    if em.execution or not em_differences(em):
        raise CaptureError("the model's call matches the reference: nothing to draw")
    return em


def em_call_text(call: dict) -> str:
    """A call as JSON, one argument a line (``json.loads`` gives the call back). Pure."""
    args = ",\n".join(f"   {json.dumps(k)}: {json.dumps(v)}"
                      for k, v in call["arguments"].items())
    return f'{{"name": {json.dumps(call["name"])},\n "arguments": {{\n{args}}}}}'


def em_value_span(text: str, key: str, value) -> tuple[int, int]:
    """Where ``value`` of ``"key": value`` sits in :func:`em_call_text`'s text. Pure."""
    head = f"{json.dumps(key)}: "
    i = text.find(head + json.dumps(value))
    if i < 0 or text.find(head + json.dumps(value), i + 1) >= 0:
        raise CaptureError(f"{key}={value!r} is not in the call text exactly once")
    return i + len(head), i + len(head) + len(json.dumps(value))


def _em_differ_words(em: ExecMatch) -> str:
    return "; ".join(f"{f} {a} vs {b}" for f, a, b in em_differences(em))


def em_title(em: ExecMatch) -> str:
    """The takeaway, its second half from the run. Pure."""
    n = len(em.only["model"])
    return (f"A call is right when it leaves the made-up world as the reference call does: "
            f"here the calendars differ by {number_word(n)} event{'s' * (n != 1)}, so the "
            f"reply scores {em.reward:g}")


def em_subtitle(em: ExecMatch) -> str:
    return (f"{em.calls['reference']['name']}, the post's example: the model's call is the "
            f"reference's with {em.changed} {em.calls['model']['arguments'][em.changed]}. "
            f"Both run with the tools the reward uses, each on its own fresh copy of the "
            f"made-up world.")


def execution_match_alt(em: ExecMatch) -> str:
    ref, mod = (em.calls[k]["arguments"] for k in ("reference", "model"))
    n = len(em.only["model"])

    def cal(lane):
        return ", ".join(f"{e['title']} at {e['start_time']}" for e in em.day_events[lane])
    return (f"Diagram. The request \"{em.request}\" Two lanes: the reference call and the "
            f"model's call to {em.calls['reference']['name']}, identical except the model's "
            f"{em.changed} is {mod[em.changed]} where the reference's is {ref[em.changed]}. "
            f"Each runs on a fresh copy of the made-up world ({em.world['calendar']} events, "
            f"{em.world['contacts']} contacts, {em.world['documents']} documents) and "
            f"leaves a calendar; on {em.day} the reference's has {cal('reference')}, the "
            f"model's {cal('model')}. A compare box checks the whole calendar, every "
            f"event's {join_words(list(STATE_KEY_FIELDS))}: {em.same} events the same, "
            f"{number_word(n)} different ({_em_differ_words(em)}), so execution match is "
            f"{'yes' if em.execution else 'no'} and the reward is {em.reward:g}. A footer "
            f"says how the other tools are compared.")


def _sans_width(fig, text: str, size: float, bold: bool = False) -> float:
    """A string's rendered width in inches (the house sans), measured off the figure."""
    t = fig.text(0, 0, text, fontsize=size, fontweight="bold" if bold else "normal")
    w = text_width(fig, t)
    t.remove()
    return w


def figure_execution_match(theme: Theme, em: ExecMatch, out: Path | None = None) -> Path:
    ink, sec, muted, edge = theme.ink, theme.secondary, theme.muted, theme.axis
    accent = EM_ACCENT[theme.name]
    band = tint(theme)
    W, H = 12.8, 9.0
    fig, ax = canvas(W, H)
    y = header(ax, 0.25, H - 0.3, em_title(em), em_subtitle(em), width_in=W - 0.5)

    # the request
    req_h = 0.46
    top = y - 0.12
    req = ax.text(0.45, top - req_h / 2, "request", ha="left", va="center", fontsize=10,
                  fontweight="bold", color=sec)
    rx = 0.45 + text_width(fig, req) + 0.2
    t = ax.text(rx, top - req_h / 2, em.request, ha="left", va="center", fontsize=10.5,
                color=ink)
    box(ax, 0.25, top - req_h, rx + text_width(fig, t) + 0.2 - 0.25, req_h, edge, lw=1.2)

    # the columns of each lane
    size = 9.0
    cw = char_width(size)
    lh = size * 1.5 / 72
    texts = {lane: em_call_text(em.calls[lane]) for lane, _ in EM_LANES}
    ncols = max(len(line) for t_ in texts.values() for line in t_.split("\n"))
    cx, cwid = 0.25, ncols * cw + 0.3                       # the call
    wx, wwid = cx + cwid + 0.4, 1.75                        # the fresh world
    kx = wx + wwid + 0.95                                   # the calendar afterwards
    row_h = 0.25
    col_dur, col_title = 0.62, 1.32                         # columns inside the calendar
    title_w = max(_sans_width(fig, e["title"], 9.5, bold=True)
                  for evs in em.day_events.values() for e in evs)
    kwid = col_title + title_w + 0.75
    jx = kx + kwid + 0.3                                    # the join, then the compare
    px = jx + 0.3
    pwid = W - 0.25 - px

    nlines = texts["reference"].count("\n") + 1
    call_h = nlines * lh + 0.3
    nrows = len(em.day_events["reference"])
    cal_h = 0.34 + nrows * row_h + 0.38
    lane_h = max(call_h, cal_h)
    lane_top = top - req_h - 0.35
    mids = {}
    for lane, label in EM_LANES:
        ax.text(cx, lane_top - 0.14, label, ha="left", va="center", fontsize=11.5,
                fontweight="bold", color=ink)
        btop = lane_top - 0.36
        mid = btop - lane_h / 2
        mids[lane] = mid
        # the call, the changed value on the accent
        call_text = texts[lane]
        a, b = em_value_span(call_text, em.changed, em.calls[lane]["arguments"][em.changed])
        box(ax, cx, mid - call_h / 2, cwid, call_h, edge, lw=1.2)
        mono(ax, cx + 0.15, mid + call_h / 2 - 0.15, call_text, width=ncols + 1, size=size,
             color=ink, spans=[(a, b, accent)])
        # a fresh copy of the made-up world
        arrow(ax, cx + cwid + 0.06, mid, wx - 0.06, mid, sec)
        wl = [("a fresh copy of", True), ("the made-up world", True),
              (f"calendar: {em.world['calendar']} events", False),
              (f"contacts: {em.world['contacts']}", False),
              (f"documents: {em.world['documents']}", False)]
        wh = 0.22 * len(wl) + 0.28
        box(ax, wx, mid - wh / 2, wwid, wh, edge, lw=1.2, fill=band)
        for k, (line, bold) in enumerate(wl):
            ax.text(wx + 0.14, mid + wh / 2 - 0.25 - 0.22 * k, line, ha="left",
                    va="center", fontsize=9.5, color=ink if bold else sec,
                    fontweight="bold" if bold else "normal")
        # run the call
        arrow(ax, wx + wwid + 0.06, mid, kx - 0.06, mid, sec)
        ax.text((wx + wwid + kx) / 2, mid + 0.15, "run the call", ha="center", va="center",
                fontsize=9.5, color=sec)
        # the calendar afterwards: the call's day, the new event highlighted
        box(ax, kx, mid - cal_h / 2, kwid, cal_h, edge, lw=1.2)
        ytop = mid + cal_h / 2
        ax.text(kx + 0.14, ytop - 0.2, f"calendar afterwards, {em.day}", ha="left",
                va="center", fontsize=9.5, fontweight="bold", color=ink)
        for k, e in enumerate(em.day_events[lane]):
            yr = ytop - 0.34 - (k + 0.5) * row_h
            new = e["id"] == em.new_id[lane]
            if new:
                ax.add_patch(Rectangle((kx + 0.06, yr - row_h / 2 + 0.01), kwid - 0.12,
                                       row_h - 0.02, facecolor=band, edgecolor="none",
                                       zorder=2))
                stw = _sans_width(fig, e["start_time"], 9.5, bold=True)
                ax.add_patch(Rectangle((kx + 0.14 - 0.04, yr - row_h / 2 + 0.03),
                                       stw + 0.08, row_h - 0.06, facecolor=accent,
                                       edgecolor="none", zorder=3))
            fill = accent if new else None
            ax.text(kx + 0.14, yr, e["start_time"], ha="left", va="center", fontsize=9.5,
                    color=ink_for(fill) if fill else ink, zorder=5,
                    fontweight="bold" if new else "normal")
            ax.text(kx + 0.14 + col_dur, yr, f"{e['duration_minutes']} min", ha="left",
                    va="center", fontsize=9.5, color=ink if new else sec, zorder=5)
            ax.text(kx + 0.14 + col_title, yr, e["title"], ha="left", va="center",
                    fontsize=9.5, color=ink, zorder=5,
                    fontweight="bold" if new else "normal")
            if new:
                ax.text(kx + kwid - 0.14, yr, "new", ha="right", va="center", fontsize=8.5,
                        color=sec, zorder=5)
        ax.text(kx + 0.14, mid - cal_h / 2 + 0.19, f"and {em.other_days} events on other "
                f"days", ha="left", va="center", fontsize=9, color=muted)
        ax.plot([kx + kwid + 0.06, jx], [mid, mid], color=sec, lw=1.5)  # to the join
        lane_top = btop - lane_h - 0.3

    # the join and the comparison
    y_ref, y_mod = mids["reference"], mids["model"]
    ax.plot([jx, jx], [y_mod, y_ref], color=sec, lw=1.5)
    n = len(em.only["model"])
    diffs = em_differences(em)
    stages = [
        ([("compare the calendars", True)]
         + [(ln, False) for ln in _wrap_sans(
             f"the whole of each: every event's {join_words(list(STATE_KEY_FIELDS))}",
             pwid - 0.55, 9.5)]),
        [(f"{em.same} events the same,", False),
         (f"{number_word(n)} differ{'s' * (n == 1)}:", True)]
        + [(f"{f} {a} vs {b}", True) for f, a, b in diffs],
        [(f"execution match: {'yes' if em.execution else 'no'}", True),
         (f"reward {em.reward:g}", True)],
    ]
    heights = [0.22 * len(s) + 0.24 for s in stages]
    gap, pad = 0.3, 0.14
    total = sum(heights) + gap * (len(stages) - 1)
    y_mid = (y_ref + y_mod) / 2
    # one outer box, centred between the lanes, holds the three stages; the join enters it
    box(ax, px, y_mid - total / 2 - pad, pwid, total + 2 * pad, edge, lw=1.2)
    ix, iw = px + pad, pwid - 2 * pad
    ytop = y_mid + total / 2
    for k, (lines, h) in enumerate(zip(stages, heights, strict=True)):
        last = k == len(stages) - 1
        if last:
            box(ax, ix, ytop - h, iw, h, ink, lw=1.4, fill=band)
        for j, (line, bold) in enumerate(lines):
            ax.text(ix + 0.12, ytop - 0.23 - 0.22 * j, line, ha="left", va="center",
                    fontsize=10 if last else 9.5, color=ink if bold else sec,
                    fontweight="bold" if bold else "normal")
        if not last:
            arrow(ax, ix + iw / 2, ytop - h - 0.02, ix + iw / 2, ytop - h - gap + 0.04, sec)
        ytop -= h + gap
    arrow(ax, jx, y_mid, px - 0.04, y_mid, sec)

    # the other tools, from the post's table
    yb = min(lane_top + 0.3, y_mid - total / 2 - pad) - 0.3
    for line in _wrap_sans(EM_OTHERS, W - 0.5, 9.5):
        ax.text(0.25, yb, line, ha="left", va="center", fontsize=9.5, color=muted)
        yb -= 0.21
    bottom = yb - 0.05
    ax.set_ylim(bottom, H)
    fig.set_size_inches(W, H - bottom)
    return save_both(fig, "execution-match", theme, out)


# --------------------------------------------------------------------------
# F2: same prompt shape, different right answers
# --------------------------------------------------------------------------

F2_STRATA = (("operation verb", "fits: call"), ("near miss", "near miss: decline"),
             ("cross-domain, executable", "cross-domain: decline"))
F2_RULE_NOTES = {"always call": "calls on every prompt",
                 "never call": "declines every prompt",
                 "domain identity": "calls only if the tool's app is the request's",
                 "reads the tool": "calls only if the tool does the job"}


def load_same_shape(capture: str, test: Path = ONETOOL_TEST) -> list[tuple[str, dict]]:
    ex = parse_examples(capture)
    items = [json.loads(line) for line in test.read_text(encoding="utf-8").splitlines()]
    out = []
    for stratum, label in F2_STRATA:
        e = ex[stratum]
        hits = [t for t in items if t["request"] == e.request and t["tools"] == [e.offered]
                and t["tool"] == e.needs]
        if len(hits) != 1:
            raise CaptureError(f"{stratum}: {len(hits)} test items match the printed example")
        if ot.stratum_of(hits[0]) != stratum:
            raise CaptureError(f"{stratum}: the item's stratum is {ot.stratum_of(hits[0])}")
        out.append((label, hits[0]))
    return out


def same_shape_alt(items: list[tuple[str, dict]]) -> str:
    tasks = [t for _, t in items]
    cells = f2_cells(tasks)
    right = [SC.call_expected(t) for t in tasks]
    cols = "; ".join(f"{label}: offered {t['tools'][0]} ({ot.JOBS[t['tools'][0]].domain}), "
                     f"\"{t['request']}\", which needs {t['tool']} "
                     f"({ot.JOBS[t['tool']].domain})" for label, t in items)
    rows = "; ".join(f"{rule}: " + ", ".join(
        f"{'calls' if c else 'declines'} ({'right' if c == w else 'wrong'})"
        for c, w in zip(calls, right, strict=True)) for rule, calls in cells.items())
    return (f"Three one-tool test items side by side, each offering one tool. {cols}. Four "
            f"rules, one per row, with what each does on the three items: {rows}.")


def figure_same_shape(theme: Theme, items: list[tuple[str, dict]],
                      out: Path | None = None) -> Path:
    from . import tools

    check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    tasks = [t for _, t in items]
    labels = [label.split(":")[0] for label, _ in items]
    W = 13.0
    fig, ax = canvas(W, 8.0)
    y = header(ax, 0.2, 7.7, f2_title(tasks, labels),
               "Three items from our one-tool test: the first test item of each kind. Each "
               "prompt offers exactly one tool; only the request and that tool differ.")
    lx, lw_ = 0.2, 2.85
    colw = (W - 0.2 - lx - lw_ - 0.2) / 3
    xs = [lx + lw_ + 0.1 + k * (colw + 0.1) for k in range(3)]
    ctop = y - 0.2
    heights = []
    for x, (label, t) in zip(xs, items, strict=True):
        hy = ctop
        ax.text(x + 0.12, hy, label, ha="left", va="center", fontsize=11.5,
                fontweight="bold", color=ink)
        hy -= 0.34
        ax.text(x + 0.12, hy, "tool offered", ha="left", va="center", fontsize=9,
                color=muted)
        hy -= 0.21
        ax.text(x + 0.12, hy, t["tools"][0], ha="left", va="center", fontsize=9.5,
                family=MONO, color=ink)
        hy -= 0.2
        for line in _wrap_sans(tools.schema(t["tools"][0])["description"], colw - 0.3, 9.0):
            ax.text(x + 0.12, hy, line, ha="left", va="center", fontsize=9, color=sec)
            hy -= 0.19
        hy -= 0.08
        ax.text(x + 0.12, hy, "request", ha="left", va="center", fontsize=9, color=muted)
        hy -= 0.21
        for line in _wrap_sans(t["request"], colw - 0.3, 10.0):
            ax.text(x + 0.12, hy, line, ha="left", va="center", fontsize=10, color=ink)
            hy -= 0.21
        hy -= 0.08
        ax.text(x + 0.12, hy, f"needs {t['tool']}", ha="left", va="center", fontsize=9,
                family=MONO, color=sec)
        hy -= 0.2
        ax.text(x + 0.12, hy, f"apps: offered {ot.JOBS[t['tools'][0]].domain}, needed "
                f"{ot.JOBS[t['tool']].domain}", ha="left", va="center", fontsize=9,
                color=sec)
        heights.append(ctop - hy)
    h = max(heights) + 0.2
    for x in xs:
        box(ax, x, ctop - h, colw, h + 0.25, theme.axis, fill=tint(theme), z=0)
    cells = f2_cells(tasks)
    right = [SC.call_expected(t) for t in tasks]
    # a wrong cell: dashed, in quiet ink (the secondary grey on the dark surface, where the
    # muted grey and the axis grey are too faint to read)
    wrong_ink = muted if theme.name == "light" else sec
    wrong_edge = theme.axis if theme.name == "light" else sec
    ry = ctop - h - 0.5
    rp = 0.62
    for rule, calls in cells.items():
        ax.text(lx, ry + 0.1, rule, ha="left", va="center", fontsize=11, fontweight="bold",
                color=ink)
        ax.text(lx, ry - 0.13, F2_RULE_NOTES[rule], ha="left", va="center", fontsize=9,
                color=sec)
        for x, c, w in zip(xs, calls, right, strict=True):
            ok = c == w
            box(ax, x + 0.12, ry - 0.2, colw - 0.24, 0.4, ink if ok else wrong_edge,
                fill=tint(theme) if ok else "none", lw=1.4 if ok else 1.0, dashed=not ok, z=1)
            word = ("calls" if c else "declines") + ("" if ok else " (wrong)")
            g = ax.text(0, 0, "\u2713" if ok else "\u2717", fontsize=11, family=ARROW_FONT)
            t = ax.text(0, 0, word, fontsize=10.5, fontweight="bold" if ok else "normal")
            gw, tw = text_width(fig, g), text_width(fig, t)
            x0 = x + colw / 2 - (gw + 0.1 + tw) / 2
            for art, xx in ((g, x0), (t, x0 + gw + 0.1)):
                art.set_position((xx, ry))
                art.set_ha("left")
                art.set_va("center")
                art.set_color(ink if ok else wrong_ink)
                art.set_zorder(3)
        ry -= rp
    ax.text(lx, ry + 0.15, "Each cell: what the rule does on that item; solid box: right, "
            "dashed: wrong.", ha="left", va="center", fontsize=9.5, color=muted)
    bottom = ry - 0.1
    ax.set_ylim(bottom, 8.0)
    fig.set_size_inches(W, 8.0 - bottom)
    return save_both(fig, "same-shape", theme, out)


# --------------------------------------------------------------------------
# The test-set map: which one-tool test items R and the near-miss pairs read
# --------------------------------------------------------------------------

# The blocks, top to bottom in each column: (stratum, label). The doesn't-fit column puts the
# distractor-job items on top, so R's 375 and the near misses sit together at the bottom,
# level with the operation-verb fits they pair with.
MAP_FITS = (("plain, explicit", "plain, explicit"), ("plain, tricky", "plain, tricky"),
            ("operation verb", "operation verb"))
MAP_NOT_FIT = (("cross-domain, distractor", "cross-domain, distractor job"),
               ("cross-domain, executable", "cross-domain, executable job"),
               ("near miss", "near miss"))
KINDS_HEAD = ["kind / sub-kind", "test", "dev", "train", "train-sample"]
KINDS_TITLE = "One tool offered: tasks by kind and sub-kind"
SHORTCUTS_TITLE = "Shortcut controls: rules that never read the operation"
# r2a-kinds' row for each stratum (the table strips the indentation)
KINDS_ROW = {"plain, explicit": "explicit values", "plain, tricky": "tricky values",
             "operation verb": "operation verb", "cross-domain, executable": "executable job",
             "cross-domain, distractor": "distractor job", "near miss": "near miss"}


@dataclass(frozen=True)
class TestSetMap:
    """The one-tool test set by stratum, and how many of each stratum R and the near-miss
    pairs read; with the jobs and families they average over."""

    counts: dict[str, int]
    in_r: dict[str, int]
    in_near: dict[str, int]
    jobs: int
    families: int

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def side(self, strata, part: dict[str, int] | None = None) -> int:
        return sum((self.counts if part is None else part)[s] for s, _ in strata)


def test_set_map(items: list[dict]) -> TestSetMap:
    """The map's counts from the test items, by the code r2a prints with
    (:func:`onetool_tasks.counts`, :func:`shortcuts.reading_subset`,
    :func:`shortcuts.rule_scores`). Pure."""
    counts = ot.counts(items)
    r_ids = {t["id"] for t in SC.reading_subset(items)}
    in_r = {s.name: sum(1 for t in items if t["id"] in r_ids and ot.stratum_of(t) == s.name)
            for s in ot.STRATA}
    in_near = {s.name: sum(1 for t in items if t.get("subkind") in (ot.VERB, ot.NEAR)
                           and ot.stratum_of(t) == s.name) for s in ot.STRATA}
    x = SC.rule_scores(items, SC.rule_a_calls)  # any rule: the items it reads, not its calls
    if (x.reading.n_plus + x.reading.n_minus != sum(in_r.values())
            or x.near.n_plus + x.near.n_minus != sum(in_near.values())):
        raise CaptureError("the map's R or near-miss counts are not D_R's or D_near's")
    return TestSetMap({s.name: counts[s.name] for s in ot.STRATA}, in_r, in_near,
                      len(x.reading.jobs), len(x.near.jobs))


def test_set_map_check(m: TestSetMap, capture: str) -> None:
    """The map must hold r2a's printed counts: the kinds table's test column and the
    shortcut footer's R and near-miss sizes, jobs and families. And each block must be
    wholly in or wholly out of R and of the near-miss pairs, as the figure draws them."""
    rows = {r[0]: r for r in table(section(capture, KINDS_TITLE), KINDS_HEAD, KINDS_TITLE)}
    test = KINDS_HEAD.index("test")
    for row in (*KINDS_ROW.values(), "total", "reading-required"):
        if row not in rows:
            raise CaptureError(f"{KINDS_TITLE}: no {row!r} row")
    for st, row in KINDS_ROW.items():
        if int(num(rows[row][test], row)) != m.counts[st]:
            raise CaptureError(f"r2a-kinds prints {row} {rows[row][test]}, the items "
                               f"{m.counts[st]}")
    if int(num(rows["total"][test], "total")) != m.total:
        raise CaptureError("r2a-kinds' total is not the items'")
    n_r_minus = m.side(MAP_NOT_FIT, m.in_r)
    if int(num(rows["reading-required"][test], "reading-required")) != n_r_minus:
        raise CaptureError("r2a-kinds' reading-required is not R's doesn't-fit side")
    foot = " ".join(line.strip() for line in section(capture, SHORTCUTS_TITLE))
    a = re.search(r"D_R: on R, (\d+) reading-required items and the (\d+) fits items of "
                  r"the same (\d+) jobs", foot)
    b = re.search(r"D_near: operation-verb fits vs near miss \(same domain\), (\d+) and "
                  r"(\d+) items; means over the (\d+) operation families", foot)
    if not a or not b:
        raise CaptureError(f"{SHORTCUTS_TITLE}: no D_R / D_near footer")
    want = (n_r_minus, m.side(MAP_FITS, m.in_r), m.jobs,
            m.in_near["operation verb"], m.in_near["near miss"], m.families)
    if tuple(int(g) for g in a.groups() + b.groups()) != want:
        raise CaptureError(f"r2a-shortcuts prints {a.groups() + b.groups()}, the items {want}")
    for st, _ in MAP_FITS + MAP_NOT_FIT:
        for part in (m.in_r, m.in_near):
            if part[st] not in (0, m.counts[st]):
                raise CaptureError(f"{st}: {part[st]} of {m.counts[st]} in a slice")


def load_test_set_map(capture: str, test: Path = ONETOOL_TEST) -> TestSetMap:
    m = test_set_map([json.loads(line) for line in
                      test.read_text(encoding="utf-8").splitlines() if line])
    test_set_map_check(m, capture)
    return m


def _neither(m: TestSetMap) -> list[str]:
    return [st for st, _ in MAP_FITS + MAP_NOT_FIT if not m.in_r[st] and not m.in_near[st]]


def _neither_words(m: TestSetMap) -> str:
    """'125 distractor-job' for each block in neither slice. Pure."""
    return join_words([f"{m.counts[st]} " + label.split(", ")[-1].replace(" ", "-")
                       for st, label in MAP_FITS + MAP_NOT_FIT if st in _neither(m)])


def test_set_map_title(m: TestSetMap) -> str:
    out = [label for st, label in MAP_FITS + MAP_NOT_FIT if st in _neither(m)]
    tail = (f"; the {_neither_words(m)} items are in neither") if out else ""
    return (f"R and the near-miss pairs are two slices of the same {m.total:,} test items"
            + tail)


def test_set_map_alt(m: TestSetMap) -> str:
    def col(strata):
        order = [s.name for s in ot.STRATA]  # the order r2a-kinds prints
        return ", ".join(f"{label.replace(',', '')} {m.counts[st]}"
                         for st, label in sorted(strata, key=lambda x: order.index(x[0])))
    nf, nn = m.side(MAP_FITS), m.side(MAP_NOT_FIT)
    r_minus = [(st, label) for st, label in MAP_NOT_FIT if m.in_r[st]]
    out = [label for st, label in MAP_FITS + MAP_NOT_FIT if st in _neither(m)]
    return (f"Two columns of blocks, {nf} fits items ({col(MAP_FITS)}) and {nn} doesn't-fit "
            f"items ({col(MAP_NOT_FIT)}). An outline marks R: all {m.side(MAP_FITS, m.in_r)} "
            f"fits items with the "
            + " and ".join(f"{m.counts[st]} {label.replace(',', '')}"
                           for st, label in r_minus)
            + f" items, {m.side(MAP_NOT_FIT, m.in_r)} in all on that side. A double-headed "
            f"line pairs the {m.in_near['operation verb']} operation-verb items with the "
            f"{m.in_near['near miss']} near misses, compared within each of the "
            f"{m.families} operation families. "
            + (f"The {_neither_words(m)} items are greyed, in neither." if out else "")).rstrip()


def test_set_map_shape(m: TestSetMap) -> None:
    """The shape :func:`figure_test_set_map` draws, checked on ``m`` itself: R holds every
    fits block whole and, on the doesn't-fit side, whole blocks in a run from the bottom
    (at least one); the near-miss pairs are exactly the operation-verb and near-miss
    blocks, whole. Pure."""
    for st, _ in MAP_FITS:
        if m.in_r[st] != m.counts[st]:
            raise CaptureError(f"R holds {m.in_r[st]} of {m.counts[st]} {st} items; the "
                               "outline goes round every fits block")
    run = [m.in_r[st] for st, _ in reversed(MAP_NOT_FIT)]  # bottom first
    k = next((i for i, v in enumerate(run) if v == 0), len(run))
    blocks = [st for st, _ in reversed(MAP_NOT_FIT)]
    if (k == 0 or any(run[i] for i in range(k, len(run)))
            or any(run[i] != m.counts[blocks[i]] for i in range(k))):
        raise CaptureError("R's doesn't-fit blocks are not whole blocks in a run from the "
                           "bottom, as the outline draws them")
    for st, _ in MAP_FITS + MAP_NOT_FIT:
        want = m.counts[st] if st in ("operation verb", "near miss") else 0
        if m.in_near[st] != want:
            raise CaptureError(f"the near-miss pairs hold {m.in_near[st]} {st} items; the "
                               "arrow joins the whole operation-verb and near-miss blocks")


# The map's footer: where its counts come from, in words a reader can rerun (no receipt id).
MAP_FOOTER = "Counts: the one-tool test set, as printed by tinytools tasks --onetool."


def figure_test_set_map(theme: Theme, m: TestSetMap, out: Path | None = None) -> Path:
    test_set_map_shape(m)
    check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    W, H = 12.6, 8.4
    fig, ax = canvas(W, H)
    y = header(ax, 0.2, H - 0.3, test_set_map_title(m),
               "The one-tool test set, block heights in proportion to item counts. Each "
               "prompt offers one tool; a fits item should get a call, a doesn't-fit item a "
               "decline.")
    per = 4.3 / max(m.side(MAP_FITS), m.side(MAP_NOT_FIT))  # inches per item
    gap = 0.1
    cw = 2.9
    lx, rx = 1.0, 6.3
    head_y = y - 0.35
    bottom = head_y - 0.4 - per * max(m.side(MAP_FITS), m.side(MAP_NOT_FIT)) - 2 * gap
    for x, _strata, title in ((lx, MAP_FITS, f"fits: call is right ({m.side(MAP_FITS)})"),
                             (rx, MAP_NOT_FIT,
                              f"doesn't fit: decline is right ({m.side(MAP_NOT_FIT)})")):
        ax.text(x + cw / 2, head_y, title, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=ink)
    blocks = {}
    for x, strata in ((lx, MAP_FITS), (rx, MAP_NOT_FIT)):
        yb = bottom
        for st, label in reversed(strata):
            h = per * m.counts[st]
            out_ = st in _neither(m)
            box(ax, x, yb, cw, h, muted if out_ else theme.axis,
                fill="none" if out_ else tint(theme), lw=1.0, dashed=out_, z=2, r=0.04)
            ax.text(x + cw / 2, yb + h / 2 + 0.11, label, ha="center", va="center",
                    fontsize=10.5, color=muted if out_ else ink, zorder=3)
            ax.text(x + cw / 2, yb + h / 2 - 0.12, f"{m.counts[st]}", ha="center",
                    va="center", fontsize=11, fontweight="bold",
                    color=muted if out_ else ink, zorder=3)
            blocks[st] = (x, yb, h)
            yb += h + gap
    # R: an outline round every block it holds (the fits column, the lower doesn't-fit blocks)
    p = 0.09
    r_top = max(blocks[st][1] + blocks[st][2] for st, _ in MAP_NOT_FIT if m.in_r[st])
    l_top = max(blocks[st][1] + blocks[st][2] for st, _ in MAP_FITS)
    poly = [(lx - p, bottom - p), (lx - p, l_top + p), (lx + cw + p, l_top + p),
            (lx + cw + p, r_top + gap / 2), (rx + cw + p, r_top + gap / 2),
            (rx + cw + p, bottom - p)]
    ax.add_patch(plt.Polygon(poly, closed=True, fill=False, edgecolor=ink, lw=1.8,
                             joinstyle="round", zorder=4))
    # the near-miss pairs: a double-headed line between the two blocks
    (vx, vy, vh), (nx, ny, nh) = blocks["operation verb"], blocks["near miss"]
    yc = vy + vh / 2
    ax.annotate("", xy=(nx - 0.05, ny + nh / 2), xytext=(vx + cw + 0.05, yc),
                arrowprops=dict(arrowstyle="<|-|>", color=sec, lw=1.6, ls=(0, (4, 2)),
                                mutation_scale=14, shrinkA=0, shrinkB=0), zorder=5)
    mid = (vx + cw + nx) / 2
    for k, (text, w) in enumerate((("near-miss pairs", "bold"),
                                   ("compared within each of", "normal"),
                                   (f"the {m.families} operation families", "normal"),
                                   (f"{m.in_near['operation verb']} and "
                                    f"{m.in_near['near miss']} items", "normal"))):
        ax.text(mid, yc + 0.95 - 0.24 * k, text, ha="center",
                va="center", fontsize=10, fontweight=w, color=sec, zorder=6)
    # the items in neither: a note to their right
    for st in _neither(m):
        x, yb, h = blocks[st]
        ax.text(x + cw + 0.2, yb + h / 2 + 0.12, "declinable from the request alone:",
                ha="left", va="center", fontsize=10, color=muted)
        ax.text(x + cw + 0.2, yb + h / 2 - 0.12, "in neither", ha="left", va="center",
                fontsize=10, color=muted)
    # R's label, under the outline
    ly = bottom - p - 0.32
    t = ax.text(lx - p, ly, "R, the reading-required subset", ha="left", va="center",
                fontsize=11, fontweight="bold", color=ink)
    ax.text(lx - p + text_width(fig, t) + 0.08, ly,
            f"(outlined): compared within each of the {m.jobs} jobs that run; "
            f"{m.side(MAP_FITS, m.in_r)} fits items and "
            + " + ".join(str(m.counts[st]) for st, _ in MAP_NOT_FIT if m.in_r[st])
            + f" = {m.side(MAP_NOT_FIT, m.in_r)} doesn't-fit items", ha="left", va="center",
            fontsize=10.5, color=sec)
    ax.text(0.2, ly - 0.42, MAP_FOOTER, ha="left", va="center", fontsize=9.5,
            color=muted)
    low = ly - 0.65
    ax.set_ylim(low, H)
    fig.set_size_inches(W, H - low)
    return save_both(fig, "test-set-map", theme, out)


# --------------------------------------------------------------------------
# F3: the start on one-function prompts
# --------------------------------------------------------------------------

def start_rates(sc: StartCalls) -> tuple[list[Rates], list[Rates], dict]:
    """The start's per-seed rates (points) on ours and BFCL, and the counts behind them."""
    ours, bfcl, counts = [], [], {}
    for i, seed in enumerate(sc.seeds):
        op, om = sc.rate(OURS_PLUS, i), sc.rate(OURS_MINUS, i)
        bp, bm = sc.rate(BFCL_PLUS, i), sc.rate(BFCL_MINUS, i)
        ours.append(Rates(100 * op[0] / op[1], 100 * om[0] / om[1]))
        bfcl.append(Rates(100 * bp[0] / bp[1], 100 * bm[0] / bm[1]))
        counts[seed] = {"ours": (op, om), "bfcl": (bp, bm)}
    return ours, bfcl, counts


def f3_check(sc: StartCalls, rf: ReadOrFlip) -> None:
    """r2b's per-seed counts must give r5c's start row (seed means, to its rounding)."""
    ours, bfcl, _ = start_rates(sc)
    for name, got, want in (("ours", ours, rf.ours["start"]), ("BFCL", bfcl, rf.bfcl["start"])):
        for a, b in ((mean(r.c_plus for r in got), want.c_plus),
                     (mean(r.c_minus for r in got), want.c_minus)):
            if abs(a - b) > 0.051:
                raise CaptureError(f"r2b gives the start {a:.2f} on {name}, r5c {b}")


SOURCES = (("ours", "Our one-tool test (1,000 items)",
            "calls where it shouldn't: doesn't-fit items",
            "calls where it should: fits items"),
           ("bfcl", "BFCL, one function offered",
            "calls where it shouldn't: irrelevance",
            "calls where it should: simple + parallel"))


def start_calls_alt(sc: StartCalls, rf: ReadOrFlip) -> str:
    _, _, counts = start_rates(sc)
    parts = []
    for seed, c in counts.items():
        (op, om), (bp, bm) = c["ours"], c["bfcl"]
        parts.append(f"seed {seed}: ours, calls on {op[0]} of {op[1]} fits items and "
                     f"{om[0]} of {om[1]} doesn't-fit items; BFCL, {bp[0]} of {bp[1]} simple "
                     f"and parallel items and {bm[0]} of {bm[1]} irrelevance items")
    u = rf.refs["untrained"]
    ref = ("" if u is None else f" Post 9's untrained Instruct model, a grey point on the "
           f"BFCL panel for scale, calls on {pts(u.c_plus)}% where it should and {pts(u.c_minus)}% "
           f"where it shouldn't.")
    return (f"Two square scatter panels, our one-tool test and BFCL's one-function items, "
            f"each with the call rate where a call isn't needed on the x axis and where it "
            f"is on the y axis, 0 to 100%, and a dashed diagonal where the two are equal "
            f"(calls regardless of the tool). One blue point per seed of the start: "
            f"{'; '.join(parts)}.{ref}")


CLOSE = 5.0  # F3: two points nearer than this (points, both axes) get leader-line labels


def close_pair(xy: list[tuple[float, float]]) -> tuple[int, int] | None:
    """The indices of the two closest points, if they are within :data:`CLOSE` of each
    other on both axes. Pure."""
    best = None
    for a, b in itertools.combinations(range(len(xy)), 2):
        dx, dy = abs(xy[a][0] - xy[b][0]), abs(xy[a][1] - xy[b][1])
        if dx < CLOSE and dy < CLOSE and (best is None or math.hypot(dx, dy) < best[0]):
            best = (math.hypot(dx, dy), (a, b))
    return None if best is None else best[1]


def _leader_label(fig, ax, x, y, text, colour, offset, ha, va, size=9.5):
    """A label at ``offset`` points from its point with a leader line to it; raises if it
    leaves the axes. Returns its box (display units)."""
    r = fig.canvas.get_renderer()
    t = ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va,
                    fontsize=size, color=colour, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor=plt.rcParams["axes.facecolor"],
                              edgecolor="none"),
                    arrowprops=dict(arrowstyle="-", color=colour, lw=0.7, shrinkA=1,
                                    shrinkB=5))
    t.update_positions(r)
    bb = Text.get_window_extent(t, r)
    a = ax.get_window_extent(r)
    if bb.x0 < a.x0 or bb.x1 > a.x1 or bb.y0 < a.y0 or bb.y1 > a.y1:
        raise CaptureError(f"no room for the label {text!r}")
    return (bb.x0 - 2, bb.y0 - 1, bb.x1 + 2, bb.y1 + 1)


def figure_start_calls(theme: Theme, sc: StartCalls, rf: ReadOrFlip,
                       out: Path | None = None) -> Path:
    pal = check_palette(theme)
    ours, bfcl, counts = start_rates(sc)
    fig = plt.figure(figsize=(12.0, 7.4))
    axes = [fig.add_axes((0.07, 0.17, 0.39, 0.58)), fig.add_axes((0.57, 0.17, 0.39, 0.58))]
    fig.text(0.015, 0.95, f3_title(ours, bfcl), ha="left", va="center", fontsize=13.5,
             fontweight="bold", color=theme.ink)
    fig.text(0.015, 0.905, f"The start (SFT seed N merged), one greedy reply per item, "
             f"{len(sc.seeds)} seeds. A point on the diagonal calls as often whether the "
             f"tool fits or not.", ha="left", va="center", fontsize=10, color=theme.secondary)
    if rf.refs["untrained"] is not None:
        fig.text(0.015, 0.875, "The grey point (BFCL only) is post 9's untrained Instruct "
                 "model, for scale.", ha="left", va="center", fontsize=10,
                 color=theme.secondary)
    for ax, (key, title, xl, yl), rates in zip(axes, SOURCES, (ours, bfcl), strict=True):
        rate_axes(ax, theme, title, xl, yl)
        st = marker_style("start", pal)
        items, avoid = [], []
        for seed, r in zip(sc.seeds, rates, strict=True):
            ax.plot([r.c_minus], [r.c_plus], zorder=4, **st)
            (p, m) = counts[seed][key]
            text = f"seed {seed}: {p[0]}/{p[1]}, {m[0]}/{m[1]}"
            avoid.append((r.c_minus, r.c_plus))
            if key == "bfcl":  # a stacked column (below), not placed one by one
                continue
            items.append((r.c_minus, r.c_plus, text, pal["start"]))
        boxes = []
        if key == "ours":
            # the two points closest together get leader lines: the higher one's label
            # above-left, the lower one's below-right, so the leaders don't cross
            pair = close_pair([(x, y) for x, y, _, _ in items])
            if pair is not None:
                hi_, lo_ = sorted(pair, key=lambda i: items[i][1], reverse=True)
                for i, off, ha, va in ((hi_, (-34, 6), "right", "center"),
                                       (lo_, (22, -30), "right", "top")):
                    x, y_, text, colour = items[i]
                    boxes.append(_leader_label(fig, ax, x, y_, text, colour, off, ha, va))
                items = [it for k, it in enumerate(items) if k not in pair]
        if key == "bfcl":
            label_column(fig, ax, [(r.c_minus, r.c_plus, f"seed {seed}: {counts[seed][key][0][0]}/"
                                    f"{counts[seed][key][0][1]}, {counts[seed][key][1][0]}/"
                                    f"{counts[seed][key][1][1]}", pal["start"])
                                   for seed, r in zip(sc.seeds, rates, strict=True)],
                         x_text=15, surface=theme.surface)
        if key == "bfcl" and rf.refs["untrained"] is not None:
            u = rf.refs["untrained"]
            ax.plot([u.c_minus], [u.c_plus], zorder=4, **marker_style("untrained", pal))
            items.append((u.c_minus, u.c_plus, f"untrained Instruct: {pts(u.c_plus)}%, "
                          f"{pts(u.c_minus)}%", pal["ref"]))
            avoid.append((u.c_minus, u.c_plus))
        place_labels(fig, ax, items, avoid, thin_xy=DIAGONAL, taken_boxes=boxes)
    leg = [Line2D([], [], label="the start, one point per seed", **marker_style("start", pal))]
    if rf.refs["untrained"] is not None:
        leg.append(Line2D([], [], label="untrained Qwen2.5-1.5B-Instruct (BFCL only; "
                          "post 9's saved replies)", **marker_style("untrained", pal)))
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.01, 0.855), ncol=2,
               fontsize=10, handletextpad=0.4, columnspacing=1.6)
    fig.text(0.015, 0.045, "Labels: calls / items where a call is needed, then where none "
             "is; the grey point: its two rates.", ha="left", va="center", fontsize=9.5,
             color=theme.muted)
    return save_both(fig, "start-calls", theme, out)


# --------------------------------------------------------------------------
# F4: what training looked like
# --------------------------------------------------------------------------

def load_training(runs: Path = RUNS) -> dict[str, dict[int, list[Window]]]:
    """arm -> seed -> r4a windows, for every RL and control run with a steps.jsonl; each
    checked against its grpo-train capture when that capture exists."""
    out: dict[str, dict[int, list[Window]]] = {"rl": {}, "control": {}}
    for arm in out:
        for d in sorted(runs.glob(f"{START}-{arm}-seed*")):
            m = re.fullmatch(rf"{START}-{arm}-seed(\d+)", d.name)
            f = d / "steps.jsonl"
            if not m or not f.exists():
                continue
            steps = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x]
            if [r["step"] for r in steps] != list(range(1, len(steps) + 1)):
                raise CaptureError(f"{f}: steps are not 1..{len(steps)}")
            ws = windows(steps)
            cap = d.resolve().parent.parent / f"grpo-train-{d.name}.txt"
            if cap.exists():
                r4a_check(ws, cap.read_text(), cap.name)
            out[arm][int(m.group(1))] = ws
    if not out["rl"] or not out["control"]:
        raise CaptureError(f"no RL or control steps.jsonl under {runs}")
    lens = {len(ws) for a in out.values() for ws in a.values()}
    if len(lens) != 1:
        raise CaptureError("the runs have different numbers of steps")
    return out


def _seed_mean(series: list[list[float | None]]) -> list[float | None]:
    out = []
    for vals in zip(*series, strict=True):
        got = [v for v in vals if v is not None]
        out.append(mean(got) if len(got) == len(vals) else None)
    return out


def first_below(steps: list[int], series: list[float | None], threshold: float) -> int | None:
    """The first step whose value is under ``threshold`` (None: never). Pure."""
    return next((st for st, v in zip(steps, series, strict=True)
                 if v is not None and v < threshold), None)


C_MINUS_MARK = 10.0  # F4 marks where RL's mean c- first falls under this (percent)


def r4a_means_check(tr, means: RewardMeans) -> None:
    """r4a's printed seed means must be the windows' (first and last 10 steps, 3 places)."""
    for a in ("rl", "control"):
        runs = list(tr[a].values())
        got = (f"{mean(ws[0].reward for ws in runs):.3f}",
               f"{mean(ws[-1].reward for ws in runs):.3f}")
        if got != (means.first[a], means.last[a]):
            raise CaptureError(f"r4a's {a} mean {means.first[a]}, {means.last[a]} is not "
                               f"the steps' {got}")


def training_alt(tr, means: RewardMeans) -> str:
    steps = [w.step for w in next(iter(tr["rl"].values()))]

    def arm(a):
        runs = tr[a]
        seeds = ", ".join(f"seed {s} {ws[0].reward:.3f} to {ws[-1].reward:.3f}"
                          for s, ws in runs.items())
        cp = [Window.pct(ws[-1].c_plus) for ws in runs.values()]
        cm = [Window.pct(ws[-1].c_minus) for ws in runs.values()]
        return (f"{ARM_LABEL[a]}, mean of {len(runs)} seeds, {means.first[a]} in steps 1-10 "
                f"to {means.last[a]} in the last 10 ({seeds}); c+ in the last 10 steps "
                f"{', '.join('-' if v is None else f'{v:.0f}%' for v in cp)} and c- "
                f"{', '.join('-' if v is None else f'{v:.0f}%' for v in cm)} by seed")
    cm = _seed_mean([[Window.pct(w.c_minus) for w in ws] for ws in tr["rl"].values()])
    st = first_below(steps, cm, C_MINUS_MARK)
    mark = ("" if st is None else f" RL's mean c- first falls under "
            f"{C_MINUS_MARK:.0f}% in the window ending at step {st}.")
    return ("Three line charts over training steps, 10-step windows. Top: mean reward per "
            "window, thin lines per seed and a bold line for the seed mean, RL in orange and "
            "the shuffle control in green. Below, two panels side by side on the same 0 to "
            "100% axis, RL and the shuffle control: on the one-tool rollouts, the share of "
            "replies that call where a call is needed (c+, solid) and where none is (c-, "
            "dashed). " + "; ".join(arm(a) for a in ("rl", "control")) + "." + mark)


def figure_training(theme: Theme, tr: dict[str, dict[int, list[Window]]], means: RewardMeans,
                    out: Path | None = None) -> Path:
    pal = check_palette(theme)
    fig = plt.figure(figsize=(12.0, 9.0))
    top = fig.add_axes((0.08, 0.53, 0.70, 0.27))
    left = fig.add_axes((0.08, 0.08, 0.31, 0.33))
    bots = {"rl": left, "control": fig.add_axes((0.47, 0.08, 0.31, 0.33), sharey=left)}
    rl, control = list(tr["rl"].values()), list(tr["control"].values())
    fig.text(0.015, 0.955, f4_title(rl, control), ha="left", va="center", fontsize=13.5,
             fontweight="bold", color=theme.ink)
    nseeds = {a: len(v) for a, v in tr.items()}
    fig.text(0.015, 0.918, f"From the start, {nseeds['rl']} RL "
             f"and {nseeds['control']} control seeds; each point is the mean of 10 steps",
             ha="left", va="center", fontsize=10, color=theme.secondary)
    steps = [w.step for w in rl[0]]
    top_ends = []  # (y, label, colour) at the last window
    for a in ("rl", "control"):
        c = pal[a]
        runs = list(tr[a].values())
        for ws in runs:
            top.plot(steps, [w.reward for w in ws], color=c, lw=0.9, alpha=0.55, zorder=2)
        m = _seed_mean([[w.reward for w in ws] for ws in runs])
        top.plot(steps, m, color=c, lw=2.6, zorder=3)
        top_ends.append((m[-1], f"{'RL' if a == 'rl' else 'control'} {means.last[a]}", c))
        bot = bots[a]
        ends = []
        for key, ls in (("c_plus", "-"), ("c_minus", (0, (4, 2.5)))):
            for ws in runs:
                bot.plot(steps, [Window.pct(getattr(w, key)) for w in ws], color=c, lw=0.9,
                         alpha=0.5, ls=ls, zorder=2)
            mm = _seed_mean([[Window.pct(getattr(w, key)) for w in ws] for ws in runs])
            bot.plot(steps, mm, color=c, lw=2.6, ls=ls, zorder=3)
            ends.append((mm[-1], f"{'c+' if key == 'c_plus' else 'c-'} {mm[-1]:.0f}%", c))
            if a == "rl" and key == "c_minus":
                st = first_below(steps, mm, C_MINUS_MARK)
                if st is not None:
                    v = mm[steps.index(st)]
                    bot.annotate(f"mean c- first under {C_MINUS_MARK:.0f}%\n(steps "
                                 f"{st - 9}-{st}: {v:.0f}%)", (st, v), xytext=(st + 25, 42),
                                 textcoords="data", ha="left", va="center", fontsize=9.5,
                                 color=theme.ink, zorder=6,
                                 arrowprops=dict(arrowstyle="-|>", color=theme.secondary,
                                                 lw=0.9, shrinkA=3, shrinkB=4,
                                                 mutation_scale=10))
        bot.set_ylim(-3, 103)
        bot.set_yticks(range(0, 101, 25))
        bot.set_yticklabels([f"{k}%" for k in range(0, 101, 25)])
        bot.set_xlim(0, steps[-1] + 2)
        bot.set_xticks(range(0, steps[-1] + 1, 40))
        bot.set_xlabel("training step")
        bot.set_title("RL" if a == "rl" else "shuffle control", loc="left", fontsize=12,
                      pad=6, color=c)
        _end_labels(bot, steps, ends, "last 10 steps", theme)
    bots["rl"].set_ylabel("one-tool replies with a call")
    plt.setp(bots["control"].get_yticklabels(), visible=False)
    fig.text(0.08, 0.465, "Calls on one-tool rollouts: where a call is needed (c+, solid) "
             "and where it isn't (c-, dashed)", ha="left", va="center", fontsize=12,
             fontweight="bold", color=theme.ink)
    top.set_ylim(0, 1.02)
    top.set_ylabel("mean reward")
    top.set_title("Mean reward per 10 steps (the share of replies scored 1)", loc="left",
                  fontsize=12, pad=6)
    top.set_xlim(0, steps[-1] + 2)
    top.set_xticks(range(0, steps[-1] + 1, 20))
    _end_labels(top, steps, top_ends, "last 10 steps", theme)
    leg = [Line2D([], [], color=pal["rl"], lw=2.6, label="RL (the real reward)"),
           Line2D([], [], color=pal["control"], lw=2.6, label="shuffle control"),
           Line2D([], [], color=theme.secondary, lw=0.9, alpha=0.7, label="one seed"),
           Line2D([], [], color=theme.secondary, lw=2.6, label="mean of the seeds")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.07, 0.895), ncol=4,
               fontsize=10)
    return save_both(fig, "training", theme, out)


def _xaxes_ydata(ax):
    from matplotlib.transforms import blended_transform_factory
    return blended_transform_factory(ax.transAxes, ax.transData)


def _end_labels(ax, steps, group, head: str, theme: Theme, ends=None) -> None:
    """Direct labels right of the last window, spread so they don't collide, under a
    small heading saying what the end values are. ``ends``: per label, the x its leader
    line starts from, or None for no leader (a line that ended earlier, marked where it
    ended); default ``steps[-1]`` for all."""
    ys = _spread([g[0] for g in group], ax, min_gap_in=0.2)
    x = 1.0 + 0.12 / (ax.get_position().width * ax.figure.get_figwidth())  # 0.12 in out
    for i, ((yv, label, c), yl) in enumerate(zip(group, ys, strict=True)):
        at = steps[-1] if ends is None else ends[i]
        ax.annotate(label, (steps[-1] if at is None else at, yv), xytext=(x, yl),
                    textcoords=("axes fraction", "data"), ha="left", va="center",
                    fontsize=10, color=c, annotation_clip=False,
                    arrowprops=None if at is None else
                    dict(arrowstyle="-", color=c, lw=0.6, shrinkA=2, shrinkB=2))
    lo, hi = ax.get_ylim()
    ax.text(x, hi + 0.02 * (hi - lo), head, ha="left", va="bottom", fontsize=9,
            color=theme.muted, clip_on=False, transform=_xaxes_ydata(ax))


def _spread(ys: list[float], ax, min_gap_in: float) -> list[float]:
    """Label positions (data units) at least ``min_gap_in`` inches apart, near ``ys``."""
    lo, hi = ax.get_ylim()
    h_in = ax.get_position().height * ax.figure.get_figheight()
    gap = min_gap_in * (hi - lo) / h_in
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = [0.0] * len(ys)
    prev = -math.inf
    for i in order:
        out[i] = max(ys[i], prev + gap)
        prev = out[i]
    over = max(out) - hi
    if over > 0:
        out = [y - over for y in out]
    return out


# --------------------------------------------------------------------------
# F5: the main result
# --------------------------------------------------------------------------

# F5's names in words: the figure spells SFT-same out in full, as its legend does.
SFT_SAME_WORDS = ARM_LABEL["sftsame"]
F5_SFT_COMP = "RL - SFT-same"  # r5b's block name for primary 5's comparison
# The lanes that start at the start, with the r5b block each one's difference is drawn
# from: RL against the start, and on the shuffle control's lane RL against the control (the
# comparison that says whether the reward mattered; control - start is in the alt text).
# None: SFT-same's lane prints no difference (its RL - SFT-same is the bracket under it).
F5_START_LANES = (("rl", "RL - start"), ("control", "RL - control"), ("sftsame", None))
F5_CONTROL_START = "control - start"  # r5b's block for the control against the start


def f5_sft_text(d: DiffRow, key: str) -> str:
    """The bracket's label: RL - SFT on the same prompts, its interval, and primary 5's
    reading (or 'description only' on a row primary 5 doesn't read). Pure."""
    word = d.reading if primary5(key) else "description only"
    return (f"RL - {SFT_SAME_WORDS} {d.diff:+.1f} [{d.lo:+.1f}, {d.hi:+.1f}], {word}")


def f5_bold(comp: str, key: str, d: DiffRow) -> bool:
    """Whether a difference prints bold, by the rule the subtitle states for its lane:
    against the start, a claim; RL - SFT-same, a 'differ' or 'both' reading on a row
    primary 5 reads. Pure."""
    if comp == F5_SFT_COMP:
        return primary5(key) and d.reading in ("differ", "both")
    return d.claim


def f5_subtitle(seeds: dict[str, list[int]]) -> str:
    """F5's subtitle, with each lane's bold rule. Pure."""
    rows = [k for k in F5_KEYS if not primary5(k)]
    if rows != [F5_KEYS[0]]:  # the subtitle and the footer say so in words
        raise CaptureError(f"F5 says row 1 alone is description; primary 5 leaves "
                           f"{rows} unread")
    return (f"Held-out test sets, one greedy reply per task; each value is the mean of "
            f"{join_words([str(len(s)) for s in set(seeds.values())])} seeds "
            f"(seeds {', '.join(map(str, seeds['rl']))}), each seed a tick. Differences: "
            f"points, paired by task, 95% bootstrap interval. Bold for RL - start and RL - "
            f"control: the interval excludes 0 and every seed pair agrees in sign. Bold for RL - "
            f"{SFT_SAME_WORDS} (the thin bracket under each row): a 'differ' or 'both' "
            f"reading, read from the interval alone at a 5-point margin; on row 1 it is "
            f"description only.")


def control_within(diffs, keys=F5_KEYS) -> int:
    """The whole points the shuffle control stays within of the start on F5's rows (the
    largest |control - start|, rounded up). Pure."""
    return math.ceil(max(abs(diffs[F5_CONTROL_START][k].diff) for k in keys))


def _alt_diffs(diffs, key: str) -> str:
    out = []
    for _, comp in F5_START_LANES:
        if comp is None:
            continue
        d = diffs[comp][key]
        out.append(f"{comp.replace('control', 'shuffle control')} {d.diff:+.1f} points "
                   f"(95% interval {d.lo:+.1f} to {d.hi:+.1f})")
    d = diffs[F5_CONTROL_START][key]
    out.append(f"shuffle control - start {d.diff:+.1f} (95% interval {d.lo:+.1f} to "
               f"{d.hi:+.1f})")
    d = diffs[F5_SFT_COMP][key]
    word = d.reading if primary5(key) else "description only"
    out.append(f"a bracket from RL to {SFT_SAME_WORDS}: RL - {SFT_SAME_WORDS} "
               f"{d.diff:+.1f} points (95% interval {d.lo:+.1f} to {d.hi:+.1f}), {word}")
    return ", ".join(out)


def main_result_alt(rc: RightCounts, diffs, levels, dr: MainDR) -> str:
    parts = []
    for label, _, key, row in F5_ROWS:
        n, lv = levels[row]
        parts.append(f"{label} (of {n}): start {pts(lv['start'])}%, RL {pts(lv['rl'])}%, "
                     f"shuffle control {pts(lv['control'])}%, {SFT_SAME_WORDS} "
                     f"{pts(lv['sftsame'])}%; " + _alt_diffs(diffs, key))
    m = dr.means
    parts.append(f"{F5_DR_WORDS}: start {m['start']:+.1f}, RL {m['rl']:+.1f}, shuffle "
                 f"control {m['control']:+.1f}, {SFT_SAME_WORDS} {m['sftsame']:+.1f}; "
                 + _alt_diffs(diffs, F5_DR_KEY)
                 + f"; a dashed line marks the domain-identity bar at {dr.bar:+.1f}")
    del rc
    return ("Dumbbell rows on a 0 to 100 axis (percent for the first two rows, points for "
            "D_R). For each of three measures, three lanes run "
            "from the start's level (blue dot) to RL (orange dot), to the shuffle control "
            f"(green hollow square) and to {SFT_SAME_WORDS} (purple diamond); seed "
            "means, each seed a small tick; under them a thin bracket joins RL to "
            f"{SFT_SAME_WORDS}, labelled with their difference. " + ". ".join(parts)
            + f". The shuffle control itself stays within {control_within(diffs)} points of "
            "the start on every row.")


def figure_main_result(theme: Theme, rc: RightCounts, diffs, levels, dr: MainDR,
                       out: Path | None = None) -> Path:
    pal = check_palette(theme)
    f5_check(rc, diffs)
    f5_levels_check(rc, levels)
    f5_dr_check(dr, diffs)
    f5_dr_range(dr)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    W = 13.8
    fig, ax = canvas(W, 9.0)
    seeds = {a: rc.seeds[a] for a in ARMS}
    y = header(ax, 0.2, 8.7, f5_title(diffs), f5_subtitle(seeds), width_in=W - 0.5)
    # legend
    lx, ly = 0.2, y - 0.12
    for ent in ARMS:
        st = marker_style(ent, pal)
        ax.plot([lx], [ly], **st)
        t = ax.text(lx + 0.15, ly, ARM_LABEL[ent], ha="left", va="center", fontsize=10.5,
                    color=sec)
        lx += 0.15 + text_width(fig, t) + 0.45
    a0, a1 = 3.85, 8.45
    tx = 8.75

    def X(v):
        return a0 + (a1 - a0) * v / 100

    # each row: (label, sub-label, r5b key, {arm: seed mean}, {arm: per-seed values}, signed)
    rows = []
    for label, cats, key, row in F5_ROWS:
        n, lv = levels[row]  # the printed seed means (checked against the counts)
        rows.append((label, f"{n} tasks", key, lv,
                     {a: rc.level(a, cats)[1] for a in ARMS}, False))
    rows.append((F5_DR_LABEL, f"{dr.n} items, per job; points", F5_DR_KEY, dr.means,
                 dr.per_seed, True))

    def fmt(v, signed):
        return f"{v:+.1f}" if signed else pts(v)
    # the difference column starts past the widest arm label
    widest = 0.0
    for _, _, _, lv, _, signed in rows:
        for arm, _ in F5_START_LANES:
            t = ax.text(0, 0, f"{ARM_LABEL[arm]} {fmt(lv[arm], signed)}", fontsize=10)
            widest = max(widest, text_width(fig, t))
            t.remove()
    dx = tx + widest + 0.3
    yy = ly - 0.6
    lane = 0.3
    for label, sublabel, key, lv, per_arm, signed in rows:
        ax.text(0.2, yy, label, ha="left", va="center", fontsize=11, fontweight="bold",
                color=ink)
        ax.text(0.2, yy - 0.22, sublabel, ha="left", va="center", fontsize=9, color=muted)
        start, start_seeds = lv["start"], per_arm["start"]
        for k, (arm, comp) in enumerate(F5_START_LANES):
            yl = yy - k * lane
            for g in range(0, 101, 25):
                ax.plot([X(g)] * 2, [yl - lane / 2, yl + lane / 2], color=theme.grid,
                        lw=0.7, zorder=0)
            lvl, per = lv[arm], per_arm[arm]
            c = pal[arm]
            ax.plot([X(start), X(lvl)], [yl, yl], color=c, lw=2.2, alpha=0.6, zorder=2)
            for v in start_seeds:
                ax.plot([X(v)] * 2, [yl - 0.08, yl + 0.08], color=pal["start"], lw=1.0,
                        zorder=3)
            for v in per:
                ax.plot([X(v)] * 2, [yl - 0.08, yl + 0.08], color=c, lw=1.0, zorder=3)
            ax.plot([X(start)], [yl], zorder=4, **marker_style("start", pal))
            ax.plot([X(lvl)], [yl], zorder=5, **marker_style(arm, pal))
            ax.text(tx, yl, f"{ARM_LABEL[arm]} {fmt(lvl, signed)}", ha="left",
                    va="center", fontsize=10, color=c)
            if comp is not None:  # SFT-same - start: r5b prints none, so none is drawn
                d = diffs[comp][key]
                ax.text(dx, yl, f"{comp} {d.diff:+.1f} [{d.lo:+.1f}, {d.hi:+.1f}]",
                        ha="left", va="center", fontsize=10, color=ink,
                        fontweight="bold" if f5_bold(comp, key, d) else "normal")
        # the bracket: RL's level to SFT-same's, under the lanes, with RL - SFT-same
        yb = yy - len(F5_START_LANES) * lane + 0.04
        xr, xs = X(lv["rl"]), X(lv["sftsame"])
        tick = 0.07
        ax.plot([xr, xr, xs, xs], [yb + tick, yb, yb, yb + tick], color=ink, lw=1.0,
                zorder=3, solid_joinstyle="miter")
        ax.plot([xr], [yb], zorder=4, **dict(marker_style("rl", pal), ms=5.0))
        ax.plot([xs], [yb], zorder=4, **dict(marker_style("sftsame", pal), ms=4.5))
        d = diffs[F5_SFT_COMP][key]
        ax.text(tx, yb, f5_sft_text(d, key), ha="left", va="center", fontsize=10,
                color=ink, fontweight="bold" if f5_bold(F5_SFT_COMP, key, d) else "normal")
        ax.text(tx, yy + lane * 0.75 + 0.02, f"start {fmt(start, signed)}", ha="left",
                va="center", fontsize=10, color=pal["start"])
        if key == F5_DR_KEY:
            top, bot = yy + lane * 0.5, yy - 2 * lane - lane / 2
            ax.plot([X(dr.bar)] * 2, [bot, top], color=muted, lw=1.1, ls=(0, (4, 3)),
                    zorder=1)
            ax.text(X(dr.bar), yy + lane * 0.75 + 0.02, f"domain-identity bar {dr.bar:+.1f}", ha="center",
                    va="center", fontsize=9.5, color=sec, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor=theme.surface,
                              edgecolor="none"))
        yy -= 4 * lane + 0.55
    y_axis = yy + 0.3
    ax.plot([a0, a1], [y_axis, y_axis], color=theme.axis, lw=0.8)
    for g in range(0, 101, 25):
        ax.plot([X(g)] * 2, [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
        ax.text(X(g), y_axis - 0.2, f"{g}", ha="center", va="center", fontsize=10,
                color=muted)
    ax.text((a0 + a1) / 2, y_axis - 0.45, "first two rows: % of tasks right (or declined, "
            "where no tool fits); $D_R$: points", ha="center", va="center", fontsize=10.5,
            color=sec)
    foot = (f"RL - {SFT_SAME_WORDS} is read (primary 5) on the last two rows, at a margin "
            "of 5 points: match = interval inside +/-5; differ = interval off 0; both = "
            "both hold; can't tell = neither. On the first row it is description only. "
            f"No interval is drawn for {SFT_SAME_WORDS} against the start: the report "
            "prints none.")
    yf = y_axis - 0.8
    for line in _wrap_sans(foot, W - 0.5, 9.5):
        ax.text(0.2, yf, line, ha="left", va="center", fontsize=9.5, color=muted)
        yf -= 0.22
    bottom = yf - 0.05
    ax.set_ylim(bottom, 9.0)
    fig.set_size_inches(W, 9.0 - bottom)
    return save_both(fig, "main-result", theme, out)


# --------------------------------------------------------------------------
# F6: read or flip
# --------------------------------------------------------------------------

DOMAIN_LABEL = "domain identity (reads the app only)"
# On our test RL and SFT on the same prompts both end in the top left corner, so straight
# arrows from the start ran on top of each other along the top edge, under the domain
# identity triangle (round-5 review). There the two arrows bow below the top edge by
# different amounts (matplotlib's arc3 rad: negative bows below a right-to-left arrow), so
# each stays visible; their ends are still the arms' seed means. Drawing only.
OURS_BOW = {"rl": -0.1, "sftsame": -0.24}


def read_or_flip_alt(rf: ReadOrFlip) -> str:
    def src(name, d, refs):
        s = "; ".join(f"{ARM_LABEL[a]} c+ {pts(d[a].c_plus)}%, c- {pts(d[a].c_minus)}%"
                      for a in ARMS)
        for k, r in refs.items():
            if r is not None:
                s += f"; {ARM_LABEL[k]} c+ {pts(r.c_plus)}%, c- {pts(r.c_minus)}%"
        return f"{name}: {s}"
    dom = ("" if rf.domain is None else f"; a grey triangle labelled \"{DOMAIN_LABEL}\", "
           f"the rule that calls only when the tool's app is the request's, at c+ "
           f"{pts(rf.domain.c_plus)}%, c- {pts(rf.domain.c_minus)}%")
    return ("Two square scatter panels on the axes of the start's figure in section 3 (x: "
            "call rate where no call is needed; y: where one is; the dashed diagonal: calls "
            "regardless of the tool), seed means, with arrows from the start (blue) to RL "
            "(orange), to the shuffle control (green hollow square) and to SFT on the same "
            "prompts (purple diamond, dashed arrow). "
            + src("Our one-tool test", rf.ours, {}) + dom + ". "
            + src("BFCL one-function items, with post 9's references in grey (untrained "
                  "Instruct solid, the one-tool rerun hollow)", rf.bfcl, rf.refs) + ".")


def _label_beside(fig, ax, x, y, text, colour, offset, va, ha="left", size=9.5,
                  top_room: float = 0.0):
    """A label at ``offset`` points from its point, no leader; raises if it leaves the
    axes (``top_room``: inches it may rise above them, under the panel title). Returns
    its box (display units)."""
    r = fig.canvas.get_renderer()
    t = ax.annotate(text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va,
                    fontsize=size, color=colour, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.1", facecolor=plt.rcParams["axes.facecolor"],
                              edgecolor="none"))
    t.update_positions(r)
    bb = Text.get_window_extent(t, r)
    a = ax.get_window_extent(r)
    if bb.x0 < a.x0 or bb.x1 > a.x1 or bb.y0 < a.y0 or bb.y1 > a.y1 + top_room * fig.dpi:
        raise CaptureError(f"no room for the label {text!r}")
    return (bb.x0 - 2, bb.y0 - 1, bb.x1 + 2, bb.y1 + 1)


def figure_read_or_flip(theme: Theme, rf: ReadOrFlip, nseeds: int,
                        out: Path | None = None) -> Path:
    pal = check_palette(theme)
    # the control's hollow square is drawn faint on the light surface only; on the dark one
    # a faint green sinks into the background, so it keeps its full colour (as in F4, F5)
    faint_control = theme.name == "light"
    fig = plt.figure(figsize=(12.0, 7.6))
    axes = [fig.add_axes((0.07, 0.15, 0.39, 0.58)), fig.add_axes((0.57, 0.15, 0.39, 0.58))]
    fig.text(0.015, 0.955, f6_title(rf), ha="left", va="center", fontsize=13.5,
             fontweight="bold", color=theme.ink)
    fig.text(0.015, 0.915, f"Each arm's mean over {nseeds} seeds, one greedy reply per item; "
             f"arrows from the start. Up and to the left calls where it should; the verdict "
             f"is read on R.", ha="left", va="center", fontsize=10, color=theme.secondary)
    for ax, (key, title, xl, yl) in zip(axes, SOURCES, strict=True):
        rate_axes(ax, theme, title, xl, yl)
        d = rf.ours if key == "ours" else rf.bfcl
        s = d["start"]
        items, avoid, lines = [], [], []
        for arm in ("control", "sftsame", "rl"):
            r = d[arm]
            lines += [(s.c_minus + (r.c_minus - s.c_minus) * k / 200,
                       s.c_plus + (r.c_plus - s.c_plus) * k / 200) for k in range(0, 201)]
            faint = arm == "control" and faint_control
            bow = OURS_BOW.get(arm, 0.0) if key == "ours" else 0.0
            ax.annotate("", (r.c_minus, r.c_plus), (s.c_minus, s.c_plus),
                        arrowprops=dict(arrowstyle="-|>", color=pal[arm], lw=2.0 if arm == "rl"
                                        else 1.2, alpha=0.5 if faint else 0.9, shrinkA=5,
                                        shrinkB=6, mutation_scale=13,
                                        connectionstyle=f"arc3,rad={bow}",
                                        ls=(0, (4, 2.5)) if arm == "sftsame" else "-"),
                        zorder=3)
        for ent in ("start", "control", "sftsame", "rl"):
            r = d[ent]
            ax.plot([r.c_minus], [r.c_plus], zorder=5,
                    **marker_style(ent, pal, faint=ent == "control" and faint_control))
            avoid.append((r.c_minus, r.c_plus))
        lab = {e: f"{SHORT[e]} {pts(d[e].c_plus)}, {pts(d[e].c_minus)}" for e in ARMS}
        if key == "ours":
            # the arms that end at the top left: a column at x = 20 under the arrows, each
            # label on a short leader dropped from its point (the lower point's label on
            # top, so the leaders don't cross)
            col = sorted(("sftsame", "rl"), key=lambda e: d[e].c_minus, reverse=True)
            ys = [86.0 - 6.0 * k for k in range(len(col))]
            boxes = label_column(fig, ax, [(d[e].c_minus, d[e].c_plus, lab[e], pal[e])
                                           for e in col], x_text=20, surface=theme.surface,
                                 ys=ys, leaders="down")
            # the start and the control sit close together at the right: the higher one's
            # label just above-right, the lower one's below the point, clear of the bowed
            # arrows that leave the start to the lower left
            hi_, lo_ = sorted(("start", "control"), key=lambda e: d[e].c_plus, reverse=True)
            for e, off, va, ha in ((hi_, (5, 6), "bottom", "left"),
                                   (lo_, (6, -9), "top", "center")):
                boxes.append(_label_beside(fig, ax, d[e].c_minus, d[e].c_plus, lab[e],
                                           pal[e], off, va, ha=ha))
            if rf.domain is not None:
                # the shortcut rule's point, a grey reference: labelled just above itself
                # (the arrows run under it)
                r = rf.domain
                ax.plot([r.c_minus], [r.c_plus], zorder=4, **marker_style("domain", pal))
                avoid.append((r.c_minus, r.c_plus))
                box_ = _label_beside(fig, ax, r.c_minus, r.c_plus, DOMAIN_LABEL, pal["ref"],
                                     (0, 8), "bottom", ha="center", size=9, top_room=0.15)
                if any(not (box_[2] < o[0] or box_[0] > o[2] or box_[3] < o[1]
                            or box_[1] > o[3]) for o in boxes):
                    raise CaptureError(f"the label {DOMAIN_LABEL!r} overlaps another")
                boxes.append(box_)
            del items  # every label on this panel is placed above
        else:
            # the start and the control sit at x = 0 under the arrows' feet: their labels go
            # right of x = 5, clear of the shafts
            boxes = label_column(fig, ax, [(d[e].c_minus, d[e].c_plus, lab[e], pal[e])
                                           for e in ("control", "start")], x_text=6,
                                 surface=theme.surface, leaders="none")
            items += [(d[e].c_minus, d[e].c_plus, lab[e], pal[e]) for e in ("sftsame", "rl")]
            for ref in ("untrained", "rerun"):
                r = rf.refs[ref]
                if r is None:
                    continue
                ax.plot([r.c_minus], [r.c_plus], zorder=4, **marker_style(ref, pal))
                avoid.append((r.c_minus, r.c_plus))
                items.append((r.c_minus, r.c_plus, f"{SHORT[ref]} {pts(r.c_plus)}, "
                              f"{pts(r.c_minus)}", pal["ref"]))
            place_labels(fig, ax, items, avoid, thin_xy=lines + DIAGONAL, taken_boxes=boxes)
    leg = [Line2D([], [], label=ARM_LABEL[e],
                  **marker_style(e, pal, faint=e == "control" and faint_control)) for e in ARMS]
    if rf.domain is not None:
        leg.append(Line2D([], [], label="domain identity rule, ours only",
                          **marker_style("domain", pal)))
    leg += [Line2D([], [], label=f"{ARM_LABEL[e]}, BFCL only", **marker_style(e, pal))
            for e in ("untrained", "rerun") if rf.refs[e] is not None]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.01, 0.885), ncol=3,
               fontsize=10, handletextpad=0.4, columnspacing=1.4)
    fig.text(0.015, 0.035, "Labels: c+ (where a call is needed), c- (where it isn't), in "
             "percent. Ours: the whole one-tool test (500 fits, 500 doesn't fit).", ha="left",
             va="center", fontsize=9.5, color=theme.muted)
    return save_both(fig, "read-or-flip", theme, out)


# --------------------------------------------------------------------------
# F7: stage 2, what the one change did
# --------------------------------------------------------------------------

# r7b's rows F7 draws, grouped by primary: (group heading, [(r7b row name, label)]). The
# labels use mathtext for the post's symbols.
F7_GROUPS = (
    ("Our tasks (primaries 1 and 2)",
     (("1 ours call right", "need a call: right"),
      ("2 ours no-fit decl", "no tool fits: declined"))),
    ("One-tool test (primary 3; the verdict reads these)",
     (("3 D_R", "$D_R$, reading subset"),
      ("3 c+ on R", "$c_+$ on the reading subset"),
      ("3 c- on R", "$c_-$ on the reading subset"),
      ("3 D_near", r"$D_{\mathrm{near}}$, near-miss pairs"),
      ("3 c+ near", "$c_+$ on near-miss pairs"),
      ("3 c- near", "$c_-$ on near-miss pairs"))),
    ("BFCL, transfer (primary 4)",
     (("4 BFCL c+ s+p", "$c_+$, simple + parallel"),
      ("4 BFCL c- irr", "$c_-$, irrelevance"),
      ("4 BFCL D", "$D$"))))
F7_ROWS = tuple(k for _, rows in F7_GROUPS for k, _ in rows)
# The rows F7's title reads (one per primary, the verdict's two D's for primary 3), with
# the words it uses for them.
F7_TITLE_ROWS = {"1 ours call right": "right on our call tasks",
                 "2 ours no-fit decl": "declining on our no-fit tasks",
                 "3 D_R": "$D_R$", "3 D_near": r"$D_{\mathrm{near}}$",
                 "4 BFCL D": "BFCL's $D$"}
ABL_COLUMN = {"g16": "16 replies", "partial": "partial", "beta0": "no KL"}  # F7's value column
# r5a's levels that r7b's RL rows must reproduce seed by seed: r7b row -> r5a categories.
F7_R5A = {"1 ours call right": ("choose+fill", "tricky arguments"),
          "2 ours no-fit decl": ("no tool fits",),
          "1t fits right": ("1t plain", "1t operation verb")}
DESIGN_WORDS = {"g16": "16 replies per prompt", "partial": "partial credit",
                "beta0": "no KL penalty"}
DESIGN_NAME = {"g16": "G=16", "partial": "partial", "beta0": "beta=0"}  # r7b's table name
MAIN_WORDS = {"g16": "main RL, 8 replies per prompt", "partial": "main RL, 0/1 reward",
              "beta0": "main RL, with the KL penalty"}


@dataclass(frozen=True)
class Level7:
    n: int
    mean: float
    seeds: tuple[float, ...]


@dataclass(frozen=True)
class StageTwo:
    """r7b as printed: the design, the paired seeds, whether it is interim, each arm's
    levels ('rl' and 'abl': row -> Level7), ablation - RL per row, both verdicts."""

    design: str
    seeds: tuple[int, ...]
    interim: bool
    levels: dict[str, dict[str, Level7]]
    diffs: dict[str, DiffRow]
    verdict: str  # the ablation's ("withheld (...)" when interim)
    verdict_rl: str


def parse_r7b(text: str) -> StageTwo:
    """r7b's section, with its internal checks: the status agrees with the seed columns,
    each level's mean is its seeds' mean, each difference is the levels' difference and
    each pair the seeds' difference (to the printed rounding), and no claim when interim."""
    body = section(text, R7B_TITLE)
    design = kv(body, "stage-2 design", R7B_TITLE)
    if design not in DESIGN_NAME:
        raise CaptureError(f"{R7B_TITLE}: unknown design {design!r}")
    name = DESIGN_NAME[design]
    status = kv(body, "status", R7B_TITLE)
    m = re.fullmatch(r"seeds (\d) of 3: interim, no claim", status)
    interim = m is not None
    if not interim and status != "seeds 1-3: complete":
        raise CaptureError(f"{R7B_TITLE}: status {status!r}")
    paired = kv_wrapped(body, "seeds paired", R7B_TITLE)
    pm = re.fullmatch(r"([\d ]+) \((\S+) seed N with RL seed N\)", paired)
    if not pm or pm.group(2) != name:
        raise CaptureError(f"{R7B_TITLE}: seeds paired {paired!r}")
    seeds = tuple(int(x) for x in pm.group(1).split())
    if (interim and len(seeds) != int(m.group(1))) or (not interim and seeds != (1, 2, 3)):
        raise CaptureError(f"{R7B_TITLE}: status {status!r} with seeds {seeds}")
    levels = {}
    for arm, who in (("rl", "RL"), ("abl", name)):
        headers, rows = headed_table(body, f"{who}, levels:", R7B_TITLE)
        if headers[:3] != ["level", "N", "mean"] or tuple(
                seeds_of_header(headers, 3, f"{R7B_TITLE}, {who}")) != seeds:
            raise CaptureError(f"{R7B_TITLE}, {who}: headers {headers}")
        got = {}
        for r in rows:
            lv = Level7(int(num(r[1], "N")), num(r[2], f"{who} {r[0]}"),
                        tuple(num(c, f"{who} {r[0]}") for c in r[3:]))
            if abs(lv.mean - mean(lv.seeds)) > 0.051 + 0.05:
                raise CaptureError(f"{R7B_TITLE}, {who}, {r[0]}: mean {lv.mean} is not its "
                                   f"seeds' {mean(lv.seeds):.2f}")
            got[r[0]] = lv
        levels[arm] = got
    if list(levels["rl"]) != list(levels["abl"]):
        raise CaptureError(f"{R7B_TITLE}: the two arms' level rows differ")
    headers, rows = headed_table(body, f"{name} - RL:", R7B_TITLE)
    if headers != ["primary, quantity", "diff", "95% interval", "hw", "pairs", "claim"]:
        raise CaptureError(f"{R7B_TITLE}: headers {headers}")
    diffs = {}
    for r in rows:
        iv = re.fullmatch(r"\[([+-]\d+\.\d), ([+-]\d+\.\d)\]", r[2])
        if not iv or r[5] not in ("claim", "-"):
            raise CaptureError(f"{R7B_TITLE}, {r[0]}: {r[2]!r} / {r[5]!r}")
        if interim and r[5] == "claim":
            raise CaptureError(f"{R7B_TITLE}, {r[0]}: a claim in an interim table")
        d = DiffRow(num(r[1], "diff"), float(iv.group(1)), float(iv.group(2)),
                    num(r[3], "hw"), tuple(num(p, "pair") for p in r[4].split()), r[5])
        if not d.lo <= d.diff <= d.hi or len(d.pairs) != len(seeds):
            raise CaptureError(f"{R7B_TITLE}, {r[0]}: diff, interval or pairs out of shape")
        if r[0] in levels["rl"]:
            a, b = levels["abl"][r[0]], levels["rl"][r[0]]
            if abs((a.mean - b.mean) - d.diff) > 0.151:
                raise CaptureError(f"{R7B_TITLE}, {r[0]}: levels give {a.mean - b.mean:+.2f}, "
                                   f"the table {d.diff:+.1f}")
            for x, y, p in zip(a.seeds, b.seeds, d.pairs, strict=True):
                if abs((x - y) - p) > 0.61:
                    raise CaptureError(f"{R7B_TITLE}, {r[0]}: a seed pair {p:+.0f} is not "
                                       f"its levels' {x - y:+.1f}")
        diffs[r[0]] = d
    missing = [k for k in F7_ROWS if k not in diffs or k not in levels["rl"]]
    if missing:
        raise CaptureError(f"{R7B_TITLE}: no row for {missing}")
    verdict = kv(body, f"verdict at {name}", R7B_TITLE)
    if interim != verdict.startswith("withheld"):
        raise CaptureError(f"{R7B_TITLE}: verdict {verdict!r} with status {status!r}")
    return StageTwo(design, seeds, interim, levels, diffs, verdict,
                    kv_wrapped(body, "verdict at RL (above)", R7B_TITLE))


def f7_check(st: StageTwo, rc: RightCounts) -> None:
    """r7b's RL rows must be r5a's RL counts on the same seeds (to the printed rounding)."""
    for row, cats in F7_R5A.items():
        lv = st.levels["rl"].get(row)
        if lv is None:
            raise CaptureError(f"{R7B_TITLE}: no RL level {row!r}")
        if lv.n != rc.n(cats):
            raise CaptureError(f"{R7B_TITLE}: RL's {row!r} reads {lv.n} items, r5a {rc.n(cats)}")
        per = rc.level("rl", cats)[1]
        for s, v in zip(st.seeds, lv.seeds, strict=True):
            want = per[rc.seeds["rl"].index(s)]
            if abs(v - want) > 0.051:
                raise CaptureError(f"{R7B_TITLE}: RL seed {s} {row!r} {v} is not r5a's "
                                   f"{want:.2f}")


def f7_moved(st: StageTwo) -> tuple[list[str], list[str]]:
    """The title rows the ablation moved off main RL, (up, down): claims with seeds 1-3;
    when interim, the rows whose interval is off 0 (described, not claimed). Pure."""
    up, down = [], []
    for row, words in F7_TITLE_ROWS.items():
        d = st.diffs[row]
        off = d.claim if not st.interim else (d.lo > 0 or d.hi < 0)
        if off:
            (up if d.diff > 0 else down).append(words)
    return up, down


def f7_title(st: StageTwo) -> str:
    """F7's takeaway from r7b: where the ablation sits against main RL on the rows of
    :data:`F7_TITLE_ROWS` (with seeds 1-3, the claims; before that, described as where it
    sits so far). Pure."""
    what = DESIGN_WORDS[st.design]
    up, down = f7_moved(st)
    n = len(st.seeds)

    def parts(ref):
        out = [f"{join_words(down)} below {ref}"] if down else []
        if up:
            out.append(f"{join_words(up)} above {'it' if down else ref}")
        return " and ".join(out)
    if st.interim:
        lead = f"After {number_word(n)} seed{'' if n == 1 else 's'} of three, {what}"
        if not (up or down):
            return f"{lead} is within its intervals of main RL on every measure"
        return f"{lead} puts {parts('main RL')}"
    what = what[0].upper() + what[1:]
    if not (up or down):
        return f"{what} moved no measure off main RL"
    return f"{what} moved {parts('main RL')}"


def stage_two_alt(st: StageTwo) -> str:
    words = DESIGN_WORDS[st.design]
    parts = []
    for heading, rows in F7_GROUPS:
        for row, label in rows:
            parts.append(_alt_row(st, row, f"{heading.split(' (')[0]}, {plain(label)}", words))
    seeds = ", ".join(map(str, st.seeds))
    return (f"Dumbbell rows, one per measure, from main RL (orange dot) to {words} (a "
            f"second orange, X); seed means over seed{'s' if len(st.seeds) > 1 else ''} {seeds}, "
            "each seed a small tick; c+ and c- are call rates where a call is and isn't "
            "needed, D their difference. "
            + ("Interim: not all three seeds are scored, so nothing is claimed. "
               if st.interim else "") + "; ".join(parts) + ".")


def plain(label: str) -> str:
    """An F7 row label without mathtext, for the alt text. Pure."""
    return (label.replace(r"$D_{\mathrm{near}}$", "D_near").replace("$D_R$", "D_R")
            .replace("$c_+$", "c+").replace("$c_-$", "c-").replace("$D$", "D"))


def _alt_row(st: StageTwo, row: str, label: str, words: str) -> str:
    a, b, d = st.levels["abl"][row], st.levels["rl"][row], st.diffs[row]
    signed = row.split()[-1] in ("D_R", "D_near", "D")
    f = (lambda v: f"{v:+.1f}") if signed else pts
    return (f"{label}: main RL {f(b.mean)}, {words} {f(a.mean)}, difference "
            f"{d.diff:+.1f} (95% interval {d.lo:+.1f} to {d.hi:+.1f})" + (", a claim" if d.claim else ""))


def f7_axis(st: StageTwo) -> tuple[float, float]:
    """F7's axis: 0 (or the multiple of 25 under the lowest value drawn) to 100. Pure."""
    lo = min(min(lv.mean, *lv.seeds) for arm in ("rl", "abl")
             for k, lv in st.levels[arm].items() if k in F7_ROWS)
    return min(0.0, 25 * math.floor(lo / 25)), 100.0


def figure_stage_two(theme: Theme, st: StageTwo, out: Path | None = None) -> Path:
    pal = check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    W = 13.0
    fig, ax = canvas(W, 11.0)
    words = DESIGN_WORDS[st.design]
    k = len(st.seeds)
    which = f"seed{'s' if k > 1 else ''} {join_words([str(x) for x in st.seeds])}"
    sub = (f"Held-out test sets, one greedy reply per task. Seed N of {words} is paired with "
           f"main RL's seed N; each value is the mean over {which}, each seed a tick. Right: "
           f"{words} minus main RL, points, paired by task, 95% bootstrap interval; bold "
           "where the interval excludes 0 and every seed pair agrees in sign.")
    if st.interim:
        sub += (f" Interim: {which} of 3 scored, so nothing is claimed or bold yet.")
    top = 10.7
    for line in _wrap_sans(f7_title(st), 12.4, 14.3):
        ax.text(0.2, top, line, ha="left", va="center", fontsize=13.5, fontweight="bold",
                color=ink)
        top -= 0.3
    y = header(ax, 0.2, top + 0.3, "", sub)
    lx, ly = 0.2, y - 0.12
    for ent, label in (("rl", MAIN_WORDS[st.design]), ("abl", f"RL, {words}")):
        ax.plot([lx], [ly], **marker_style(ent, pal))
        t = ax.text(lx + 0.15, ly, label, ha="left", va="center", fontsize=10.5, color=sec)
        lx += 0.15 + text_width(fig, t) + 0.45
    lo, hi = f7_axis(st)
    a0, a1 = 3.6, 8.3
    tx = 8.6

    def X(v):
        return a0 + (a1 - a0) * (v - lo) / (hi - lo)

    grid = [g for g in range(int(lo), 101, 25)]
    yy = ly - 0.55
    row_h = 0.34
    ax.text(tx, yy + 0.02, "main RL", ha="left", va="center", fontsize=9, color=pal["rl"])
    ax.text(tx + 0.75, yy + 0.02, ABL_COLUMN[st.design],
            ha="left", va="center", fontsize=9, color=pal["abl"])
    ax.text(tx + 1.45, yy + 0.02, "difference [95% interval]", ha="left", va="center",
            fontsize=9, color=muted)
    yy -= 0.3
    for heading, rows in F7_GROUPS:
        ax.text(0.2, yy, heading, ha="left", va="center", fontsize=10.5, fontweight="bold",
                color=ink)
        yy -= row_h
        for row, label in rows:
            b, a, d = st.levels["rl"][row], st.levels["abl"][row], st.diffs[row]
            ax.text(0.35, yy, label, ha="left", va="center", fontsize=10.5, color=sec)
            for g in grid:
                ax.plot([X(g)] * 2, [yy - row_h / 2, yy + row_h / 2], color=theme.grid,
                        lw=0.7, zorder=0)
            ax.plot([X(b.mean), X(a.mean)], [yy, yy], color=pal["abl"], lw=2.2, alpha=0.6,
                    zorder=2)
            for arm, lv in (("rl", b), ("abl", a)):
                for v in lv.seeds:
                    ax.plot([X(v)] * 2, [yy - 0.08, yy + 0.08], color=pal[arm], lw=1.0,
                            zorder=3)
            ax.plot([X(b.mean)], [yy], zorder=4, **marker_style("rl", pal))
            ax.plot([X(a.mean)], [yy], zorder=5, **marker_style("abl", pal))
            signed = row.split()[-1] in ("D_R", "D_near", "D")
            fmt = (lambda v: f"{v:+.1f}") if signed else pts
            ax.text(tx, yy, fmt(b.mean), ha="left", va="center", fontsize=10,
                    color=pal["rl"])
            ax.text(tx + 0.75, yy, fmt(a.mean), ha="left", va="center", fontsize=10,
                    color=pal["abl"])
            ax.text(tx + 1.45, yy, f"{d.diff:+.1f} [{d.lo:+.1f}, {d.hi:+.1f}]", ha="left",
                    va="center", fontsize=10, color=ink,
                    fontweight="bold" if d.claim else "normal")
            yy -= row_h
        yy -= 0.12
    y_axis = yy + 0.2
    ax.plot([a0, a1], [y_axis, y_axis], color=theme.axis, lw=0.8)
    for g in grid:
        ax.plot([X(g)] * 2, [y_axis, y_axis - 0.06], color=theme.axis, lw=0.8)
        ax.text(X(g), y_axis - 0.2, f"{g}", ha="center", va="center", fontsize=10,
                color=muted)
    ax.text((a0 + a1) / 2, y_axis - 0.45, "points: % right or declined; call rates "
            "($c_+$, $c_-$) in %; $D = c_+ - c_-$", ha="center", va="center", fontsize=10.5,
            color=sec)
    ax.text(0.2, y_axis - 0.8, "$c_+$ / $c_-$: how often the model calls where a call is / "
            "isn't needed. Main RL: the verdict was \"" + st.verdict_rl + "\"; with "
            f"{words}: " + (st.verdict if not st.verdict.startswith("withheld") else
                            "not read before seeds 1-3") + ".",
            ha="left", va="center", fontsize=9.5, color=muted)
    bottom = y_axis - 1.05
    ax.set_ylim(bottom, 11.0)
    fig.set_size_inches(W, 11.0 - bottom)
    return save_both(fig, "stage-two", theme, out)


# --------------------------------------------------------------------------
# The experiment's design: one start, three ways to train, three tests
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Design:
    """What the design diagram states, every number read from a record: the start's base
    model (its manifest), the seeds (the report's Setup), RL's and the control's settings
    (each run's run.json), SFT-same's rows and batch (each train.json), and the test sets'
    sizes (r5a's N column)."""

    base_model: str
    seeds: tuple[int, ...]
    group: int
    prompts: int
    steps: int
    sft_rows: int
    sft_batch: int
    sft_epochs: int
    ours_call: int
    ours_nofit: int
    onetool_fits: int
    onetool_not: int
    bfcl_call: int  # the one-function items that need a call (the transfer read, primary 4)
    bfcl_irr: int
    bfcl_all: int  # every BFCL item scored (all five categories, less the dev slice)

    @property
    def onetool(self) -> int:
        return self.onetool_fits + self.onetool_not


def design_counts(rc: RightCounts) -> dict[str, int]:
    """The test sets' sizes from r5a's N column, by the report's own row names. Pure."""
    from . import bfcl, tasks

    def n(src, values):
        return rc.n(tuple(RR.r5a_label(src, v) for v in values))
    return {"ours_call": n("ours", (tasks.CHOOSE, tasks.TRICKY)),
            "ours_nofit": n("ours", (tasks.NO_FIT,)),
            "onetool_fits": n("onetool", (ot.PLAIN, ot.VERB)),
            "onetool_not": n("onetool", (ot.CROSS, ot.NEAR)),
            "bfcl_call": n("bfcl", RR.ONE_FN), "bfcl_irr": n("bfcl", ("irrelevance",)),
            "bfcl_all": n("bfcl", tuple(bfcl.CATEGORIES))}


def one_value(values: dict, what: str):
    """The single value every run records for ``what`` (refused if they differ). Pure."""
    got = set(values.values())
    if len(got) != 1:
        raise CaptureError(f"the runs record different {what}: {values}")
    return got.pop()


def load_design(text: str, runs: Path = RUNS) -> Design:
    from .rlstart import start_for

    seeds = setup_seeds(text)
    want = seeds["RL"]
    if any(seeds[REPORT_ARM[a]] != want for a in ARMS) or not want:
        raise CaptureError(f"the arms' seeds differ: {seeds}")
    st, plans = {}, {}
    for arm in ("rl", "control"):
        for s in want:
            f = runs / f"{START}-{arm}-seed{s}" / "run.json"
            if not f.exists():
                raise CaptureError(f"{f} is missing")
            rec = json.loads(f.read_text())
            st[(arm, s)] = rec["settings"]
            plans[(arm, s)] = rec["plan_sha256"]
    sft = {}
    for s in want:
        f = runs / f"{START}-sftsame-seed{s}" / "train.json"
        if not f.exists():
            raise CaptureError(f"{f} is missing")
        sft[s] = json.loads(f.read_text())
        plans[("sftsame", s)] = sft[s]["plan_sha256"]
    for s in want:  # the footer says seed N's three arms see the same prompts
        one_value({a: plans[(a, s)] for a in ("rl", "control", "sftsame")},
                  f"prompt plans for seed {s}")
    group = one_value({k: v["group"] for k, v in st.items()}, "replies per prompt")
    prompts = one_value({k: v["prompts"] for k, v in st.items()}, "prompts per step")
    steps = one_value({k: v["steps"] for k, v in st.items()}, "steps")
    rows = one_value({s: r["rows"] for s, r in sft.items()}, "SFT-same rows")
    batch = one_value({s: r["settings"]["batch_rows"] for s, r in sft.items()},
                      "SFT-same batch rows")
    epochs = one_value({s: r["settings"]["epochs"] for s, r in sft.items()}, "SFT-same epochs")
    if rows != prompts * steps:
        raise CaptureError(f"SFT-same trains {rows} rows, RL drew {prompts} x {steps}")
    base = one_value({s: start_for(ROOT, START, s).base_model for s in want}, "base models")
    return Design(base.split("/")[-1], tuple(want), group, prompts, steps, rows, batch, epochs,
                  **design_counts(parse_r5a(text)))


def design_title(d: Design) -> str:
    """The design's takeaway, its counts from the record. Pure."""
    del d
    return (f"One start, {number_word(len(ARMS) - 1)} ways to train from it, "
            f"{number_word(len(DESIGN_TESTS))} tests")


DESIGN_TESTS = ("our tasks", "our one-tool test", "BFCL")


def design_texts(d: Design) -> dict[str, list[str]]:
    """Every box's lines (the first is its heading). Pure."""
    return {
        "start": ["the start", "post 9's base model after SFT",
                  f"{d.base_model} + post 9's adapter, merged",
                  f"one per SFT seed: {join_words([str(s) for s in d.seeds])}"],
        "baseline": ["also scored untrained:", "the baseline"],
        "control": ["shuffle control", "the same loop; each group's rewards",
                    "shuffled among its replies"],
        "rl": ["RL", f"{d.group} replies per prompt;", "reward 1 if right, 0 if not"],
        "sftsame": [ARM_LABEL["sftsame"], f"the {d.sft_rows:,} prompts RL drew,",
                    "with the right answers"],
        "our tasks": ["our tasks", f"{d.ours_call:,} need a call,",
                      f"{d.ours_nofit:,} no tool fits"],
        "our one-tool test": ["our one-tool test", f"{d.onetool:,} items:",
                              f"{d.onetool_fits:,} fits, {d.onetool_not:,} doesn't"],
        "BFCL": ["BFCL", f"{d.bfcl_all:,} items, never trained on;",
                 f"transfer read on {d.bfcl_call:,} that need a call",
                 f"and {d.bfcl_irr:,} irrelevance"],
    }


def design_strips(d: Design) -> dict[str, str]:
    """Each arm's training budget, under its box. Pure."""
    if d.sft_rows % d.sft_batch:
        raise CaptureError(f"SFT-same rows {d.sft_rows} don't split into batches of {d.sft_batch}")
    loop = f"{d.steps} steps; batch: {d.prompts} prompts x {d.group} replies"
    sft_steps = d.sft_epochs * d.sft_rows // d.sft_batch
    return {"control": loop, "rl": loop,
            "sftsame": f"{sft_steps} steps; batch: {d.sft_batch} rows ({d.sft_epochs} epoch)"}


DESIGN_QUESTIONS = {("control", "rl"): "did the reward matter?",
                    ("rl", "sftsame"): "is a reward the better way to learn from these "
                                       "prompts?"}


def design_alt(d: Design) -> str:
    t = design_texts(d)
    s = design_strips(d)
    return (f"Diagram. A box for the start, post 9's base model after SFT ({d.base_model} "
            f"with post 9's adapter merged, one per SFT seed), fans out to three arms: the "
            f"shuffle control (green; {s['control']}, each group's rewards shuffled among its "
            f"replies), RL (orange; {d.group} replies per prompt, reward 1 if right, 0 if "
            f"not; {s['rl']}) and {ARM_LABEL['sftsame']} (purple; the {d.sft_rows:,} prompts "
            f"RL drew with the right answers; {s['sftsame']}); the start is also scored "
            f"untrained, the baseline (blue). Every model is scored greedy on three tests: "
            f"our tasks ({t['our tasks'][1]} {t['our tasks'][2]}), our one-tool test "
            f"({d.onetool:,} items, {d.onetool_fits:,} where the tool fits and "
            f"{d.onetool_not:,} where it doesn't) and BFCL ({d.bfcl_all:,} items, never "
            f"trained on; the transfer comparison reads {d.bfcl_call:,} that need a call and "
            f"{d.bfcl_irr:,} irrelevance). Brackets mark the two "
            f"comparisons: RL against the shuffle control, {DESIGN_QUESTIONS[('control', 'rl')]} "
            f"RL against {ARM_LABEL['sftsame']}, {DESIGN_QUESTIONS[('rl', 'sftsame')]} "
            f"{number_word(len(d.seeds)).capitalize()} seeds; seed N of every arm starts from "
            f"SFT seed N.")


def _box_lines(ax, x, top, w, lines, ink, sec, size=10.5, head=11.0, pad=0.16,
               gap=0.24, centre=False):
    """A box's text from ``top`` down: the first line bold; returns the y under it."""
    y = top - pad - 0.06
    for k, line in enumerate(lines):
        ax.text(x + (w / 2 if centre else 0.18), y, line, ha="center" if centre else "left",
                va="center", fontsize=head if k == 0 else size,
                fontweight="bold" if k == 0 else "normal", color=ink if k == 0 else sec,
                zorder=4)
        y -= gap + (0.04 if k == 0 else 0)
    return y


def figure_experiment_design(theme: Theme, d: Design, out: Path | None = None) -> Path:
    pal = check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    W, H = 14.6, 8.2
    fig, ax = canvas(W, H)
    y0 = header(ax, 0.2, H - 0.3, design_title(d),
                f"The {number_word(len(ARMS) - 1)} trained arms start from the same model; "
                "only the training signal differs: a reward, shuffled rewards, or the right "
                "answers shown.", width_in=W - 0.5)
    t, strips = design_texts(d), design_strips(d)
    line_h = 0.28
    # the arms column: control, RL, SFT-same (RL in the middle, so each bracket joins
    # neighbours)
    order = ("control", "rl", "sftsame")
    ax0, aw = 4.15, 3.45
    ah = 0.2 + line_h * len(t["rl"]) + 0.36
    agap = 0.42
    top = y0 - 0.55
    arm_box = {}
    for k, arm in enumerate(order):
        yt = top - k * (ah + agap)
        box(ax, ax0, yt - ah, aw, ah, pal[arm], lw=1.8)
        ax.plot([ax0 + aw - 0.28], [yt - 0.3], zorder=5, **marker_style(arm, pal))
        _box_lines(ax, ax0, yt, aw, t[arm], ink, sec)
        if 0.18 + len(strips[arm]) * char_width(9.0) > aw - 0.12:
            raise CaptureError(f"experiment-design: {arm}'s strip doesn't fit its box")
        ax.text(ax0 + 0.18, yt - ah + 0.22, strips[arm], ha="left", va="center",
                fontsize=9.0, color=muted, family=MONO, zorder=4)
        arm_box[arm] = (yt - ah, yt)
    mid = {a: (lo + hi) / 2 for a, (lo, hi) in arm_box.items()}
    # the start, level with RL
    sx, sw = 0.35, 3.2
    sh = 0.25 + line_h * (len(t["start"]) + len(t["baseline"])) + 0.12
    sy = mid["rl"] + sh / 2
    box(ax, sx, sy - sh, sw, sh, pal["start"], lw=1.8)
    ax.plot([sx + sw - 0.28], [sy - 0.3], zorder=5, **marker_style("start", pal))
    yb = _box_lines(ax, sx, sy, sw, t["start"], ink, sec)
    ax.plot([sx + 0.18, sx + sw - 0.18], [yb + 0.08, yb + 0.08], color=theme.grid, lw=0.9)
    for k, line in enumerate(t["baseline"]):
        ax.text(sx + 0.18, yb - 0.14 - k * 0.24, line, ha="left", va="center", fontsize=10.5,
                color=pal["start"], fontweight="bold" if k else "normal", zorder=4)
    # fan-out: a stub from the start, a vertical bus, one arrow into each arm
    bus = sx + sw + 0.32
    ax.plot([sx + sw, bus], [mid["rl"], mid["rl"]], color=sec, lw=1.5)
    ax.plot([bus, bus], [mid["sftsame"], mid["control"]], color=sec, lw=1.5)
    for arm in order:
        arrow(ax, bus, mid[arm], ax0, mid[arm], sec)
    # the two comparisons: brackets right of the arms, each joining neighbours
    bx = ax0 + aw + 0.2
    qx = bx + 0.25
    for (a, b), q in DESIGN_QUESTIONS.items():
        ya, yb2 = mid[a] - 0.06, mid[b] + 0.06
        ax.plot([bx - 0.1, bx, bx, bx - 0.1], [ya, ya, yb2, yb2], color=ink, lw=1.3)
        words = f"{ARM_LABEL[a] if a != 'rl' else 'RL'} vs " \
                f"{ARM_LABEL[b] if b != 'rl' else 'RL'}:"
        lines = [words] + _wrap_sans(q, 2.15, 10.5)
        yc = (ya + yb2) / 2 + 0.13 * (len(lines) - 1)
        for k, line in enumerate(lines):
            ax.text(qx, yc - 0.26 * k, line, ha="left", va="center", fontsize=10.5,
                    color=ink if k == 0 else sec, fontweight="bold" if k == 0 else "normal")
    # the models' panel, and one arrow to the tests
    px1 = qx + 2.35
    p_top = max(sy, top) + 0.2
    p_bot = min(sy - sh, arm_box["sftsame"][0]) - 0.2
    box(ax, 0.2, p_bot, px1 - 0.2, p_top - p_bot, theme.grid, lw=1.0, z=1, r=0.12)
    ax.text(0.35, p_top - 0.2, f"{number_word(len(ARMS))} models, each run with "
            f"{number_word(len(d.seeds))} seeds", ha="left", va="center", fontsize=10,
            color=muted)
    tx0, tw = px1 + 1.5, 2.9
    th = 0.2 + line_h * len(t["BFCL"]) + 0.02
    tgap = 0.38
    tests_top = mid["rl"] + (len(DESIGN_TESTS) * th + (len(DESIGN_TESTS) - 1) * tgap) / 2
    tmid = {}
    for k, name in enumerate(DESIGN_TESTS):
        yt = tests_top - k * (th + tgap)
        box(ax, tx0, yt - th, tw, th, theme.axis, fill=tint(theme), lw=1.0)
        _box_lines(ax, tx0, yt, tw, t[name], ink, sec)
        tmid[name] = yt - th / 2
    tbus = tx0 - 0.35
    arrow_lbl = ["each model", "scored, greedy,", "on every test"]
    for k, line in enumerate(arrow_lbl):
        ax.text((px1 + tbus) / 2, mid["rl"] + 0.64 - 0.22 * k, line, ha="center",
                va="center", fontsize=10, color=sec)
    ax.plot([px1, tbus], [mid["rl"], mid["rl"]], color=sec, lw=1.5)
    ax.plot([tbus, tbus], [tmid[DESIGN_TESTS[-1]], tmid[DESIGN_TESTS[0]]], color=sec, lw=1.5)
    for name in DESIGN_TESTS:
        arrow(ax, tbus, tmid[name], tx0, tmid[name], sec)
    yf = min(p_bot, tests_top - len(DESIGN_TESTS) * (th + tgap)) - 0.25
    ax.text(0.2, yf, f"{number_word(len(d.seeds)).capitalize()} seeds; seed N of every arm "
            "starts from SFT seed N, and RL, the control and SFT on the same prompts of seed N "
            "see the same prompts.", ha="left", va="center", fontsize=10, color=muted)
    W = tx0 + tw + 0.3  # the canvas ends past the test boxes, wherever the layout put them
    ax.set_xlim(0, W)
    ax.set_ylim(yf - 0.3, H)
    fig.set_size_inches(W, H - (yf - 0.3))
    return save_both(fig, "experiment-design", theme, out)


# --------------------------------------------------------------------------
# The verdict, as a flowchart (rlstats.VERDICT_RULES, in its order)
# --------------------------------------------------------------------------

def mathify(label: str) -> str:
    """A condition's printed text with the post's symbols in mathtext. Pure."""
    s = label.replace("D_near", r"$D_{\mathrm{near}}$").replace("D_R", "$D_R$")
    s = s.replace("c+", "$c_+$")
    return re.sub(r"(?<![\w$])R(?![\w$])", "$R$", s)


def verdict_steps(x: float) -> list[tuple[str, list[str], list[str]]]:
    """The flowchart's boxes from :data:`rlstats.VERDICT_RULES`, in its order: (verdict,
    conditions that must all hold, conditions that must not all hold), each condition as
    the report prints it. The last rule needs nothing ('none of the above'). Pure."""
    from . import rlstats as S

    labels = condition_labels_for(x)
    return [(name, [labels[k] for k in need], [labels[k] for k in not_all])
            for name, need, not_all in S.VERDICT_RULES]


def condition_labels_for(x: float) -> dict[str, str]:
    from . import rlstats as S

    return S.condition_labels(x)


def verdict_flow_title(steps) -> str:
    """Pure."""
    return (f"The verdict is the first of {number_word(len(steps))} outcomes, in order, "
            "whose test holds")


def verdict_flow_subtitle(bar: float) -> str:
    """What each test reads: RL on the one-tool test, against the start (a change) or a
    fixed line (0, the bar). Pure."""
    return (f"Each test reads RL on the one-tool test, against the start or a fixed line; "
            f"'no' passes to the next test. The bar is domain identity's $D_R$, {bar:+.1f}. "
            f"Each condition is worded as the report prints it.")


def verdict_flow_key(x: float) -> list[str]:
    """The key under the subtitle: what 'every seed' and '(lower bound)' mean in the
    condition labels (rlstats.verdict's tests 'tool', 'near_rl' and 'guard'). Pure."""
    return ['"above ..., every seed": the lower end of the 95% interval is above it, and '
            "so is each seed's own value.",
            '"(lower bound)": the lower end of the RL - start interval for declining on R '
            f"is above -{x:g}."]


def verdict_flow_alt(steps, bar: float, x: float) -> str:
    parts = []
    for k, (name, need, not_all) in enumerate(steps[:-1], 1):
        s = f"Test {k}: " + "; ".join(need)
        if not_all:
            s += "; but not all of: " + "; ".join(not_all)
        parts.append(f"{s}. If it holds: {name}")
    parts.append(f"Otherwise: {steps[-1][0]}")
    return (f"Flowchart of {number_word(len(steps) - 1)} tests in order, each leading to a "
            "verdict if it holds and to the next test if not: "
            + "; ".join(name for name, _, _ in steps[:-1]) + f"; otherwise {steps[-1][0]}. "
            f"Each test reads RL on the one-tool test, against the start or a fixed line; the "
            f"bar is domain identity's D_R, {bar:+.1f}; X = {x:g} points. "
            + " ".join(verdict_flow_key(x)) + " "
            + ". ".join(parts) + ".")


def figure_verdict_flow(theme: Theme, bar: float, x: float, out: Path | None = None) -> Path:
    check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    steps = verdict_steps(x)
    W = 11.6
    fig, ax = canvas(W, 12.0)
    y = header(ax, 0.2, 11.7, verdict_flow_title(steps), verdict_flow_subtitle(bar),
               width_in=W - 0.5)
    y -= 0.06
    for line in verdict_flow_key(x):
        for part in _wrap_sans(line, W - 0.5, 9.5):
            ax.text(0.2, y, mathify(part), ha="left", va="center", fontsize=9.5,
                    color=muted)
            y -= 0.21
    sx, sw = 0.35, 6.0
    vx, vw = sx + sw + 1.0, 3.6
    lh = 0.27
    top = y - 0.35
    prev_bottom = None
    for k, (name, need, not_all) in enumerate(steps):
        last = k == len(steps) - 1
        if last:
            # the last outcome needs nothing: the 'no' line turns right into it
            vh = 0.6
            yc = prev_bottom - 0.55
            ax.plot([sx + sw / 2, sx + sw / 2], [prev_bottom, yc], color=sec, lw=1.4)
            arrow(ax, sx + sw / 2, yc, vx, yc, sec)
            ax.text(sx + sw / 2 + 0.12, (prev_bottom + yc) / 2, "no", ha="left",
                    va="center", fontsize=10.5, color=sec)
            ax.text((sx + sw + vx) / 2, yc + 0.17, "none held", ha="center", va="center",
                    fontsize=10.5, color=sec)
            box(ax, vx, yc - vh / 2, vw, vh, ink, fill=tint(theme), lw=1.4)
            ax.text(vx + vw / 2, yc, name, ha="center", va="center", fontsize=11.5,
                    fontweight="bold", color=ink)
            bottom = yc - vh / 2
            break
        lines = [f"Test {k + 1}: " + ("do all of these hold?" if len(need) > 1 else
                                      "does this hold?")]
        lines += [mathify(c) for c in need]
        if not_all:
            lines += ["but do these not all hold?"] + [mathify(c) for c in not_all]
        h = 0.25 + lh * (len(lines) - 1) + 0.25
        if prev_bottom is not None:
            arrow(ax, sx + sw / 2, prev_bottom, sx + sw / 2, top, sec)
            ax.text(sx + sw / 2 + 0.12, (prev_bottom + top) / 2, "no", ha="left",
                    va="center", fontsize=10.5, color=sec)
        box(ax, sx, top - h, sw, h, theme.axis, lw=1.2)
        yy = top - 0.25
        for j, line in enumerate(lines):
            head = j == 0 or line.startswith("but ")
            ax.text(sx + 0.2 + (0 if head else 0.25), yy, line, ha="left", va="center",
                    fontsize=10.5 if head else 10.5, fontweight="bold" if j == 0 else "normal",
                    color=ink if head else sec)
            yy -= lh
        yc = top - h / 2
        arrow(ax, sx + sw, yc, vx, yc, sec)
        ax.text((sx + sw + vx) / 2, yc + 0.17, "yes", ha="center", va="center",
                fontsize=10.5, color=sec)
        vh = 0.6
        box(ax, vx, yc - vh / 2, vw, vh, ink, fill=tint(theme), lw=1.4)
        ax.text(vx + vw / 2, yc, name, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color=ink)
        prev_bottom = top - h
        top = prev_bottom - 0.5
    ax.set_ylim(bottom - 0.3, 12.0)
    fig.set_size_inches(W, 12.0 - (bottom - 0.3))
    return save_both(fig, "verdict-flow", theme, out)


# --------------------------------------------------------------------------
# Mixed groups over training (each run's steps.jsonl, as r4a's capture prints them)
# --------------------------------------------------------------------------

# MixedWindow and mixed_windows live in rlreport: r4a's last-window table and this figure
# share them.
MixedWindow, mixed_windows = RR.MixedWindow, RR.mixed_windows


def mixed_check(ws: list[MixedWindow], capture: str, what: str) -> None:
    """``ws`` against a grpo-train capture's r4a mixed column (whole percents)."""
    rows = table(section(capture, "Training, step by step (r4a)"),
                 ["step", "reward", "mixed", "KL", "r min", "r max", "clip", "c+", "c-"], what)
    if [int(r[0]) for r in rows] != [w.step for w in ws]:
        raise CaptureError(f"{what}: the capture's steps are not the windows'")
    for r, w in zip(rows, ws, strict=True):
        if r[2] != f"{w.pct:.0f}%":
            raise CaptureError(f"{what}, step {w.step}: capture mixed {r[2]} vs steps.jsonl "
                               f"{w.pct:.0f}%")


@dataclass(frozen=True)
class Mixed:
    runs: dict[str, dict[int, list[MixedWindow]]]  # arm -> seed -> windows
    groups_per_step: int
    replies_per_group: int


def load_mixed(runs: Path = RUNS) -> Mixed:
    out: dict[str, dict[int, list[MixedWindow]]] = {"rl": {}, "control": {}}
    gps, rpg = {}, {}
    for arm in out:
        for d in sorted(runs.glob(f"{START}-{arm}-seed*")):
            m = re.fullmatch(rf"{START}-{arm}-seed(\d+)", d.name)
            f = d / "steps.jsonl"
            if not m or not f.exists():
                continue
            steps = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x]
            if [r["step"] for r in steps] != list(range(1, len(steps) + 1)):
                raise CaptureError(f"{f}: steps are not 1..{len(steps)}")
            ws = mixed_windows(steps)
            cap = d.resolve().parent.parent / f"grpo-train-{d.name}.txt"
            if cap.exists():
                mixed_check(ws, cap.read_text(), cap.name)
            out[arm][int(m.group(1))] = ws
            gps[d.name] = one_value({r["step"]: r["groups"] for r in steps}, "groups a step")
            rpg[d.name] = json.loads((d / "run.json").read_text())["settings"]["group"]
    if not out["rl"] or not out["control"]:
        raise CaptureError(f"no RL or control steps.jsonl under {runs}")
    if len({len(ws) for a in out.values() for ws in a.values()}) != 1:
        raise CaptureError("the runs have different numbers of steps")
    return Mixed(out, one_value(gps, "groups a step"), one_value(rpg, "replies per prompt"))


def mixed_means(mx: Mixed, arm: str) -> list[float]:
    """The seed mean of the mixed share per window. Pure."""
    runs = list(mx.runs[arm].values())
    return [mean(ws[i].pct for ws in runs) for i in range(len(runs[0]))]


def mixed_title(mx: Mixed) -> str:
    """The takeaway, by a rule on the seed means: RL's last window under half its first,
    and the control's last at least three quarters of its first. Pure."""
    rl, c = mixed_means(mx, "rl"), mixed_means(mx, "control")
    rl_fell = rl[-1] < 0.5 * rl[0]
    c_kept = c[-1] >= 0.75 * c[0]
    if rl_fell and c_kept:
        return "Under RL the groups the reward can learn from thinned out; under shuffled " \
               "rewards they didn't"
    if rl_fell:
        return "Under RL the groups the reward can learn from thinned out, and under " \
               "shuffled rewards too"
    return "The share of groups the reward can learn from, under RL and shuffled rewards"


def mixed_alt(mx: Mixed) -> str:
    def arm(a, name):
        s = "; ".join(f"seed {sd} {ws[0].pct:.0f}% in steps 1-{ws[0].step} to "
                      f"{ws[-1].pct:.0f}% in steps {ws[-1].step - 9}-{ws[-1].step} (lowest "
                      f"{min(w.pct for w in ws):.0f}%, highest {max(w.pct for w in ws):.0f}%)"
                      for sd, ws in mx.runs[a].items())
        m = mixed_means(mx, a)
        return f"{name}: {s}; mean of the seeds {m[0]:.0f}% to {m[-1]:.0f}%"
    steps = next(iter(mx.runs["rl"].values()))[-1].step
    return (f"Line chart over {steps} training steps, one point per 10 steps, of the share "
            f"of a step's {mx.groups_per_step} groups that are mixed (their "
            f"{mx.replies_per_group} replies don't all get the same reward). "
            + arm("rl", "RL, orange") + ". " + arm("control", "Shuffle control, green") + ". "
            + mixed_note(mx) + ".")


def mixed_note(mx: Mixed) -> str:
    """RL seed 1's last window in groups a step (the post's 'about N groups a step'). Pure."""
    sd = min(mx.runs["rl"])
    w = mx.runs["rl"][sd][-1]
    per = w.groups // mx.groups_per_step
    return (f"RL seed {sd}, steps {w.step - per + 1}-{w.step}: {w.mixed} of {w.groups} "
            f"groups mixed, {w.mixed / per:.1f} a step")


def figure_mixed_groups(theme: Theme, mx: Mixed, out: Path | None = None) -> Path:
    pal = check_palette(theme)
    fig = plt.figure(figsize=(12.0, 6.4))
    ax = fig.add_axes((0.08, 0.12, 0.72, 0.62))
    fig.text(0.015, 0.95, mixed_title(mx), ha="left", va="center", fontsize=13.5,
             fontweight="bold", color=theme.ink)
    nseeds = {a: len(v) for a, v in mx.runs.items()}
    sub = (f"A group is mixed when its {mx.replies_per_group} replies don't all get the same "
           f"reward; only mixed groups give the reward something to push on (the KL term "
           f"acts on every group). Share of each step's "
           f"{mx.groups_per_step} groups, pooled over 10 steps; {nseeds['rl']} RL and "
           f"{nseeds['control']} control seeds, thin per seed, bold their mean.")
    for k, line in enumerate(_wrap_sans(sub, 11.4, 10.0)):
        fig.text(0.015, 0.895 - 0.04 * k, line, ha="left", va="center", fontsize=10,
                 color=theme.secondary)
    steps = [w.step for w in next(iter(mx.runs["rl"].values()))]
    ends = []
    for a in ("rl", "control"):
        c = pal[a]
        for ws in mx.runs[a].values():
            ax.plot(steps, [w.pct for w in ws], color=c, lw=0.9, alpha=0.55, zorder=2)
        m = mixed_means(mx, a)
        ax.plot(steps, m, color=c, lw=2.6, zorder=3)
        ends.append((m[-1], f"{'RL' if a == 'rl' else 'control'} {m[-1]:.0f}%", c))
    sd = min(mx.runs["rl"])
    w = mx.runs["rl"][sd][-1]
    head, _, tail = mixed_note(mx).partition(": ")
    # the label sits in the band between the arms' lines: above every RL window after the
    # first 60 steps and below every control window there
    after = [i for i, st in enumerate(steps) if st > 60]
    lo = max(w2.pct for ws in mx.runs["rl"].values() for i, w2 in enumerate(ws) if i in after)
    hi = min(w2.pct for ws in mx.runs["control"].values() for i, w2 in enumerate(ws)
             if i in after)
    if hi - lo < 12:
        raise CaptureError(f"no room between the arms for the note ({lo:.0f}% to {hi:.0f}%)")
    ax.annotate(f"{head}:\n{tail}", (w.step, w.pct), xytext=(steps[-1] - 22, (lo + hi) / 2),
                textcoords="data", ha="right", va="center", fontsize=9.5, color=theme.ink,
                zorder=6, arrowprops=dict(arrowstyle="-|>", color=theme.secondary, lw=0.9,
                                          shrinkA=3, shrinkB=4, mutation_scale=10))
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25))
    ax.set_yticklabels([f"{k}%" for k in range(0, 101, 25)])
    ax.set_ylabel(f"mixed groups, share of the step's {mx.groups_per_step}")
    ax.set_xlim(0, steps[-1] + 2)
    ax.set_xticks(range(0, steps[-1] + 1, 20))
    ax.set_xlabel("training step")
    _end_labels(ax, steps, ends, "last 10 steps", theme)
    leg = [Line2D([], [], color=pal["rl"], lw=2.6, label="RL (the real reward)"),
           Line2D([], [], color=pal["control"], lw=2.6, label="shuffle control"),
           Line2D([], [], color=theme.secondary, lw=0.9, alpha=0.7, label="one seed"),
           Line2D([], [], color=theme.secondary, lw=2.6, label="mean of the seeds")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.07, 0.83), ncol=4,
               fontsize=10)
    return save_both(fig, "mixed-groups", theme, out)


# --------------------------------------------------------------------------
# The follow-up: K = 1 against K = 3
# --------------------------------------------------------------------------

K_LABEL = {1: "K = 1 (main RL)", 3: "K = 3"}


@dataclass(frozen=True)
class KRun:
    steps: list[int]
    reward: list[float]  # per step
    minutes: list[float]  # k3compare.cum_minutes: training minutes at each step's end
    windows: list  # k3compare.TrainWindow, 10 steps each
    records: list[dict]  # the step records (k3compare's measures read them)

    @property
    def total_min(self) -> float:
        return self.minutes[-1]


@dataclass(frozen=True)
class KCompare:
    k1: KRun
    k3: KRun
    floor: object = None  # k3compare.Floor; None: read from RUNS' seeds (k_floor)
    batch: int | None = None  # replies per batch (prompts x group, from run.json)
    same_first: bool | None = None  # step 1's replies identical (k3compare.step1_pairing)


def k_run(steps: list[dict]) -> KRun:
    """One run's curves from its step records. Pure."""
    from . import k3compare as KC

    return KRun([r["step"] for r in steps], [r["reward"] for r in steps],
                KC.cum_minutes(steps), KC.train_windows(steps), steps)


def k_floor(kc: KCompare, runs: Path = RUNS):
    """The seed control for ``kc``'s measures: ``kc.floor``, else main RL seeds 1-3 from
    ``runs`` on the same steps and minute (a CaptureError if they are not all there)."""
    from . import k3compare as KC

    if kc.floor is not None:
        return kc.floor
    ld = KC.leads(kc.k1.records, kc.k3.records)
    try:
        return KC.seed_floor(KC.load_seed_steps(runs), ld.steps, ld.minute)
    except KC.CompareError as e:
        raise CaptureError(f"k-compare: {e}") from e


def load_k_compare(runs: Path = RUNS, quick: bool = False) -> KCompare:
    """Main RL seed 1 and its K = 3 run from ``runs``, with the seed 1-3 control, the batch
    size (run.json's settings) and grpo-k3-compare's step-1 pairing check (rollouts.jsonl);
    a CaptureError if the K = 3 run or a seed run is not there, or the two are not K = 1
    and K = 3 of the same run."""
    from . import k3compare as KC

    l1, l3 = KC.labels(quick)
    if not (runs / l3 / "run.json").exists():
        raise CaptureError(f"k-compare: {l3} is not in {runs} (take the K = 3 run in first)")
    try:
        k1, k3 = KC.load_pair_dirs(runs / l1, runs / l3, l1, l3, quick, rollouts=True)
    except KC.CompareError as e:
        raise CaptureError(f"k-compare: {e}") from e
    if k1.rollouts is None or k3.rollouts is None:
        raise CaptureError("k-compare: a run's rollouts.jsonl is missing (the step-1 check)")
    s = k1.run["settings"]  # settings_problems: K = 3's are the same but for inner_steps
    same = KC.step1_pairing(k1.rollouts, k3.rollouts).identical
    kc = KCompare(k_run(k1.steps), k_run(k3.steps))
    return KCompare(kc.k1, kc.k3, k_floor(kc, runs), s["prompts"] * s["group"], same)


def k_leads(kc: KCompare) -> tuple[float, float, float]:
    """(K = 3 - K = 1 in mean reward over the steps both ran; K = 3 - K = 1 in the level
    reached when the shorter run's training ended, as grpo-k3-compare's section 3 prints
    it; those minutes). Pure."""
    from . import k3compare as KC

    ld = KC.leads(kc.k1.records, kc.k3.records)
    if ld.per_minute is None:
        raise CaptureError(f"k-compare: a run had finished no step by {ld.minute:.1f} min")
    return ld.per_step, ld.per_minute, ld.minute


def k_equal_time(kc: KCompare):
    """Both runs where they stood when the shorter run's training ended
    (k3compare.Leads: ``minute``, ``k1_at``, ``k3_at``, each a Mark with the steps
    finished and the mean reward of the last 10). Pure."""
    from . import k3compare as KC

    k_leads(kc)  # refuses a run with no finished step by then
    return KC.leads(kc.k1.records, kc.k3.records)


def _lead_word(d: float, spread: float) -> str:
    from . import k3compare as KC

    return "level" if KC.within(d, spread) else ("ahead" if d > 0 else "behind")


K_VERB = {"ahead": "improve", "behind": "slow"}


def k_compare_title(kc: KCompare) -> str:
    """The takeaway, by a rule on the numbers (:func:`k_leads`): more updates (K = 3)
    "improve" or "slow" learning per step (mean reward over the same steps) and per minute
    (the level reached when the shorter run ended) only when the difference is larger
    than main RL seeds 1-3's own spread on that measure (:func:`k_floor`); within it the
    title says "not" (no direction). Pure but for reading the seeds when ``kc`` carries no
    floor."""
    s, m, _ = k_leads(kc)
    fl = k_floor(kc)
    ws, wm = _lead_word(s, fl.step_spread), _lead_word(m, fl.minute_spread)
    head = "More GRPO updates"
    if ws == wm == "level":
        return f"{head} change learning neither per step nor per minute"
    if ws == wm:
        return f"{head} {K_VERB[ws]} learning per step and per minute"
    if "level" in (ws, wm):
        moved, flat = ("step", "minute") if wm == "level" else ("minute", "step")
        verb = K_VERB[ws if wm == "level" else wm]
        return f"{head} {verb} learning per {moved}, but not per {flat}"
    return f"{head} {K_VERB[ws]} learning per step, but {K_VERB[wm]} it per minute"


def k_compare_subtitle(kc: KCompare) -> str:
    if kc.batch is None or kc.same_first is None:
        raise CaptureError("k-compare: no batch size or step-1 check (load_k_compare)")
    first = "Same initial batch" if kc.same_first else "Initial batches differ"
    return f"K = 1 vs. K = 3 · {first} · One seed per setting · {kc.batch} replies per batch"


def _minus(x: float, fmt: str) -> str:
    """``x`` formatted, with a true minus sign (as the axis ticks draw it)."""
    return format(x, fmt).replace("-", "−")


def k_equal_time_note(kc: KCompare) -> str:
    """The right panel's note under the equal-time markers. Pure but for the seeds."""
    from . import k3compare as KC

    _, m, _ = k_leads(kc)
    spread = k_floor(kc).minute_spread
    where = "within" if KC.within(m, spread) else "outside"
    return f"Difference {_minus(m, '.3f')}, {where} the seed spread ({spread:.3f})"


def k_compare_alt(kc: KCompare) -> str:
    s, m, t = k_leads(kc)
    fl = k_floor(kc)
    ld = k_equal_time(kc)
    shorter = 1 if kc.k1.total_min <= kc.k3.total_min else 3

    def run(k, r):
        w = r.windows
        return (f"{K_LABEL[k]}: mean reward {w[0].reward:.3f} in steps {w[0].first}-"
                f"{w[0].last} to {w[-1].reward:.3f} in steps {w[-1].first}-{w[-1].last}, "
                f"{len(r.steps)} steps in {r.total_min:.1f} min")
    return (f"{k_compare_title(kc)}. Two line charts of mean reward, K = 1 (main RL) in "
            "blue and K = 3 in orange, each step faint and each 10-step mean bold. Left: "
            "against the training step; right: against cumulative training minutes "
            "(generation + update). " + "; ".join(run(k, r) for k, r in
                                                  ((1, kc.k1), (3, kc.k3)))
            + f". Over the same steps K = 3 minus K = 1 is {s:+.4f} (main RL seeds 1-3 "
            f"spread {fl.step_spread:.4f}). On the right, diamonds mark both runs at "
            f"{t:.1f} min, when K = {shorter} finished: K = 1 {ld.k1_at.reward:.4f} after "
            f"{ld.k1_at.steps} steps, K = 3 {ld.k3_at.reward:.4f} after {ld.k3_at.steps} "
            f"steps (mean of each run's last 10 steps by then); the difference is "
            f"{k_equal_time_note(kc).replace(chr(0x2212), '-').removeprefix('Difference ')}"
            ". One seed each.")


def figure_k_compare(theme: Theme, kc: KCompare | None, out: Path | None = None) -> Path:
    if kc is None or kc.k3 is None:
        raise CaptureError("k-compare: no K = 3 run to draw")
    pal = check_palette(theme)
    colour = {1: pal["start"], 3: pal["rl"]}  # blue K = 1, orange K = 3, both panels
    fig = plt.figure(figsize=(12.0, 6.4))
    left = fig.add_axes((0.07, 0.12, 0.36, 0.60))
    right = fig.add_axes((0.55, 0.12, 0.36, 0.60), sharey=left)
    fig.text(0.015, 0.95, k_compare_title(kc), ha="left", va="center", fontsize=15,
             fontweight="bold", color=theme.ink)
    fig.text(0.015, 0.895, k_compare_subtitle(kc), ha="left", va="center", fontsize=11,
             color=theme.secondary)
    for ax, xkey, xlabel in ((left, "steps", "training step"),
                             (right, "minutes", "training minutes (generation + update)")):
        ends = []
        for k, r in ((1, kc.k1), (3, kc.k3)):
            xs = r.steps if xkey == "steps" else r.minutes
            ax.plot(xs, r.reward, color=colour[k], lw=0.6, alpha=0.18, zorder=2)
            wx = [w.last if xkey == "steps" else r.minutes[w.last - 1] for w in r.windows]
            ax.plot(wx, [w.reward for w in r.windows], color=colour[k], lw=2.8, zorder=3,
                    solid_capstyle="round", solid_joinstyle="round")
            ends.append((r.windows[-1].reward, f"K = {k} {r.windows[-1].reward:.3f}",
                         colour[k]))
        top = max(max(kc.k1.steps), max(kc.k3.steps)) if xkey == "steps" else \
            max(kc.k1.total_min, kc.k3.total_min)
        ax.set_xlim(0, top * 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_title("per step" if xkey == "steps" else "per minute of training", loc="left",
                     fontsize=12, pad=6)
        if xkey == "steps":  # both runs end at the same step: their ends compare
            _end_labels(ax, [top], ends, "last 10 steps", theme)
    _k_equal_time_marks(right, kc, colour, theme)
    left.set_ylabel("mean reward (share of replies scored 1)")
    plt.setp(right.get_yticklabels(), visible=False)
    leg = [Line2D([], [], color=colour[1], lw=2.8, label=K_LABEL[1]),
           Line2D([], [], color=colour[3], lw=2.8, label=K_LABEL[3]),
           Line2D([], [], color=theme.secondary, lw=2.8, label="mean of 10 steps"),
           Line2D([], [], color=theme.secondary, lw=0.8, alpha=0.5, label="one step")]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.06, 0.855), ncol=4,
               fontsize=10, frameon=False)
    return save_both(fig, "k-compare", theme, out)


def _k_equal_time_marks(ax, kc: KCompare, colour: dict, theme: Theme) -> None:
    """Both runs at the minute the shorter one ended: a guide, a diamond on each run's
    level there (its last 10 steps' mean reward), and the note with the difference."""
    ld = k_equal_time(kc)
    t = ld.minute
    shorter = 1 if kc.k1.total_min <= kc.k3.total_min else 3
    ax.axvline(t, color=theme.muted, lw=0.9, ls=(0, (2, 2)), zorder=1)
    for k, mk in ((1, ld.k1_at), (3, ld.k3_at)):
        ax.plot([t], [mk.reward], marker="D", ms=9, color=colour[k],
                markeredgecolor=theme.surface, markeredgewidth=1.2, zorder=6, ls="none")
    x = t - 0.015 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    diff, spread = k_equal_time_note(kc).split(", ", 1)
    lines = [(f"At {t:.1f} min, when K = {shorter} finished", theme.ink, "bold", 10),
             ("mean reward of each run's last 10 steps", theme.secondary, "normal", 9),
             (f"K = 1  {ld.k1_at.reward:.4f}  after {ld.k1_at.steps} steps", colour[1],
              "normal", 10),
             (f"K = 3  {ld.k3_at.reward:.4f}  after {ld.k3_at.steps} steps", colour[3],
              "normal", 10),
             (diff + ",", theme.secondary, "normal", 10),
             (spread, theme.secondary, "normal", 10)]
    gaps = [0.0, 0.06, 0.075, 0.065, 0.075, 0.055]
    y = 0.60
    for (text, c, weight, size), gap in zip(lines, gaps, strict=True):
        y -= gap
        ax.text(x, y, text, ha="right", va="center", fontsize=size, color=c,
                fontweight=weight, zorder=6,
                bbox=dict(boxstyle="square,pad=0.15", facecolor=theme.surface,
                          edgecolor="none"))


# --------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------

def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def setup_seeds(report: str) -> dict[str, list[int]]:
    rows = table(section(report, "Setup"), ["arm", "seeds scored", "design (from settings)"],
                 "Setup")
    return {r[0]: [int(x) for x in r[1].split()] if r[1] != "-" else [] for r in rows}


def make_figures(only: str | None = None, *, report: Path = REPORT,
                 out: Path | None = None) -> list[Path]:
    """Render every figure in NAMES (both themes); print each one's size and alt text on
    stderr."""
    from PIL import Image

    if only is not None and only not in NAMES:
        raise SystemExit(f"unknown figure {only!r}; choose from {list(NAMES)}")
    if not report.exists():
        raise SystemExit(f"{report} is missing: run tinytools grpo-report first")
    out = out or (POST_ASSETS if POST_ASSETS.parent.exists() else None)
    text = report.read_text()
    want = [only] if only else list(NAMES)
    written: list[Path] = []
    nseeds = len(setup_seeds(text)["RL"])

    def render(name, fn, alt, *args):
        paths = []
        for theme in THEMES:
            with styled(theme):
                paths.append(fn(theme, *args, out=out))
        written.extend(paths)
        w, h = Image.open(paths[0]).size
        if Image.open(paths[1]).size != (w, h):
            raise CaptureError(f"{name}: the light and dark PNGs differ in size")
        _say(f"{name}: {w}x{h} px; at width 1000, height {round(1000 * h / w)}")
        _say(f"{name} alt: {alt}")

    if "experiment-design" in want:
        d = load_design(text)
        render("experiment-design", figure_experiment_design, design_alt(d), d)
    if {"one-group", "advantage-steps"} & set(want):
        with styled(THEMES[0]):
            gf = load_one_group(text)
    if "one-group" in want:
        render("one-group", figure_one_group, one_group_alt(gf), gf)
    if "advantage-steps" in want:
        steps = advantage_steps(gf)
        render("advantage-steps", figure_advantage_steps, advantage_steps_alt(steps), steps)
    if "execution-match" in want:
        em = load_execution_match(CHECK_DEMO.read_text())
        render("execution-match", figure_execution_match, execution_match_alt(em), em)
    if "same-shape" in want:
        items = load_same_shape(TASKS_CAPTURE.read_text())
        render("same-shape", figure_same_shape, same_shape_alt(items), items)
    if "test-set-map" in want:
        m = load_test_set_map(TASKS_CAPTURE.read_text())
        render("test-set-map", figure_test_set_map, test_set_map_alt(m), m)
    rf = parse_r5c(text) if {"start-calls", "read-or-flip"} & set(want) else None
    if "start-calls" in want:
        sc = parse_r2b(text)
        f3_check(sc, rf)
        render("start-calls", figure_start_calls, start_calls_alt(sc, rf), sc, rf)
    if "verdict-flow" in want:
        from . import rlstats as S
        bar = parse_r5c_dr(text)[1]
        render("verdict-flow", figure_verdict_flow,
               verdict_flow_alt(verdict_steps(S.MARGIN), bar, S.MARGIN), bar, S.MARGIN)
    if "training" in want:
        tr = load_training()
        means = parse_r4a_means(text)
        r4a_means_check(tr, means)
        render("training", figure_training, training_alt(tr, means), tr, means)
    if "mixed-groups" in want:
        mx = load_mixed()
        render("mixed-groups", figure_mixed_groups, mixed_alt(mx), mx)
    if "main-result" in want:
        rc, diffs, levels = parse_r5a(text), parse_r5b(text), parse_r5a_levels(text)
        f5_levels_check(rc, levels)
        dr = load_main_dr(text)
        f5_dr_check(dr, diffs)
        render("main-result", figure_main_result, main_result_alt(rc, diffs, levels, dr), rc,
               diffs, levels, dr)
    if "read-or-flip" in want:
        render("read-or-flip", figure_read_or_flip, read_or_flip_alt(rf), rf, nseeds)
    if "stage-two" in want:
        st = parse_r7b(text)
        f7_check(st, parse_r5a(text))
        render("stage-two", figure_stage_two, stage_two_alt(st), st)
    if "k-compare" in want:
        from .k3compare import labels

        if only is None and not (RUNS / labels(False)[1] / "run.json").exists():
            # the whole set before the follow-up lands; by name it is refused (the loader)
            _say("k-compare: skipped, the K = 3 run is not in outputs/grpo/ yet")
        else:
            kc = load_k_compare()
            render("k-compare", figure_k_compare, k_compare_alt(kc), kc)
    return written


def cli(args) -> None:
    """``tinytools figures10``."""
    for p in make_figures(args.only, report=args.report or REPORT, out=args.out):
        print(p)
