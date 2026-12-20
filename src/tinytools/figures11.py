"""Figures for post 11 (SFT vs RL on multi-step tool use), in the post's order (plan §5): the
section numbers are the published post's; every name in :data:`NAMES` is here.

* ``rollout-loop`` (§1, :func:`figure_rollout_loop`): one episode in three numbered
  stages: sample a task (§1's request, the workspace's parts, the hidden goal read from
  the episode), run one episode (the model and the environment in a loop, up to
  ``episodes.MAX_TURNS`` turns, then §1's episode from ``episode-view --full`` as a row of
  chips, its search given by the script, results cut by :func:`compact_result`), check the
  final outcome (1 or 0).
* ``episode-masking`` (§1, F1, :func:`figure_episode_masking`): one real episode from
  Milestone 1 (``episode-view --full`` on a deletion started after the look-up, checked
  against the cut capture the post pastes: :func:`load_full_episode`) as a chat
  transcript in ``scripted-help``'s cards, one full-width column, every message in full;
  the trained turns in a neutral slate (:data:`TRAINED`, no arm's colour), the context in
  sand; after the last card the episode's one reward, its line up the right margin into
  every trained card. Segments, token counts, the masked share and the verdict are parsed
  from the capture and checked against each other.
* ``experiment-design`` (§1, F4, :func:`figure_experiment_design`): one bar per
  arm, its length the tries in the environment, split into sampling and RL; what each arm
  learns from. Episodes, rows and steps from ``ep-report``'s Settings.
* ``task-map`` (§2, F3, :func:`figure_task_map`): families x tools, filled dot = in the
  family's chain, each look-up linked to the call that needs it; the held-out links no
  training chain has are bold and named. Chains, counts and the dependency names from
  ``tasks --workflows``; H1's chain as played (ID-keyed) from ``ep-report``'s chain note.
* ``scripted-help`` (§3, "What stays scripted", :func:`figure_scripted_help`): the two
  helps every arm gets as two chat transcripts side by side, a card per message with its
  full text (nothing cut; the chat template's markup dimmed), each card's header its role,
  tokens, mark and a bar on one token scale, in ``episode-masking``'s fills: the warm-up's
  first scripted example (``warmup-example --full``: the prompt in its three parts, the
  one trained search call, where it stops) and Milestone 1's episode started after the
  look-up (``episode-view --full`` of ``episode-masking``'s episode, its first four
  messages: up to the model's first turn). Both uncut captures are checked against the
  cut ones the post pastes (:func:`load_scripted`).
* ``warmup-compare`` (§3, :func:`figure_warmup_compare`): one scripted example as the
  whole-episode warm-up trains it (six messages, three trained) beside the first-move-only
  one (the prompt and the search call, then ``scripted-help``'s stop marker), each message
  level with its match, in ``scripted-help``'s cards on one token scale; the prompt card
  compact (what it holds, the request in full). Both from ``warmup-example --full``
  captures checked against the cut ones, against each other (one row) and against the
  checkpoints: rows hashing to each ``train.json``'s data_sha256, adapters the dose
  figure's "whole episodes, 5 steps" and "first move only, 3 steps" starts
  (:func:`read_warmup_compare`). Its caption is built here and written to the alt capture.
* ``dose-dial`` (§3, F12, :func:`figure_dose_dial`): one filled dot per start tried,
  coloured by approach (no warm-up, first move only, whole episodes) and labelled directly,
  the chosen start with a thicker ink outline; x = the chain's look-up as the first call
  from the request (K0's "search 1st" table), y = F5 ask solved from after the search
  (P-AS); laptop readings on dev. Each K0 capture is paired with its P-AS capture by the
  setup's "trained" line. The two whole-episode dots overlap and share one label. Its
  caption is built here (:func:`dose_caption`) and written to the alt capture.
* ``episode-shapes`` (§3, F2, :func:`figure_episode_shapes`): three real training episodes
  from the main RL run (seed 1), one per start (R, L, X), all F1 rename, picked by
  :data:`SHAPES_RULE` (:func:`pick_shapes`: the first mixed group, its first success) and
  drawn from their ``episode-view --file`` captures (cut and ``--full``, checked against
  the run's record) as three rows of chips, one per message (:func:`shape_chips`: the
  model's turns slate, context sand, the script's given turns hatched sand), a rule where
  the model starts, its group's successes right of each row's heading; sized to read at
  the post's 1,000 px. The alt text keeps every message in full. Its caption is built
  here; the alt capture keeps the RL start-share lines (receipt fig-shapes-groups) under
  it, from ``ep-report``'s Schedule section.
* ``start-signal`` (§3, F5, :func:`figure_start_signal`): Milestone 1's gate report: per
  kind, the share of gate tasks whose 8 tries mix wins and losses, as bars, after the
  look-up and from the request on the same six rows (R's sharing split from the gate
  capture the report read, :func:`read_start_signal`), and all tasks against G1's and
  G2's pooled lines; rows by the post's task names, the title naming the bars at 0
  (:func:`signal_title`).
* ``main-result`` (§4, F7, :func:`figure_main_result`): primaries 1 and 2, a dumbbell from
  the start to each arm, the arm's 95% interval (start + the arm - start interval), seed
  ticks, a +/-M band around the start, a bracket for RL - filter-and-imitate, a note in
  panel 1 on the held-out kinds the success came from (:func:`main_result_note`); arms by
  the post's names; the title is built from the readings (:func:`main_result_title`). No
  verdict: §4 reaches it later, in ``verdict-path``.
* ``verdict-path`` (§4, :func:`figure_verdict_path`): the main text's short version of
  ``verdict-flow``: only the path this experiment took, as three question cards (the
  precondition, then Test 1's two conditions framed together as one test) and the verdict,
  each card with primary 1's difference, interval and seed pairs. :func:`verdict_path`
  raises unless the verdict is the first test with the precondition holding. Its caption
  is built here and written to the alt capture.
* ``heldout-by-kind`` (§4, F14, :func:`figure_heldout_by_kind`): held-out success per kind
  (H1-H4, one panel each, headed by the post's section 2 table), every arm's seed mean
  with each seed as a tick; parsed from ep-report's Descriptive per-kind table and checked
  against primary 1 and the pooled H1+H3 / H2+H4 table. The title says which kinds RL's
  held-out success came from and on which every arm scored 0 (:func:`heldout_kinds_title`).
* ``budget-curve`` (§5, F10, :func:`figure_budget_curve`): held-out success at E/4, E/2 and
  E, RL and filter-and-imitate with their intervals, each seed a thin line (RL's labelled
  at its end), the start as a flat line. The title states where RL peaked by rule
  (:func:`budget_title`).
* ``reward-vs-heldout`` (§5, :func:`figure_reward_vs_heldout`): RL's training reward from
  the request (``training``'s checked per-step data) and its held-out success at E/4, E/2
  and E on one axis against the training step; the title and the "still rising" note
  checked by epstats' rule and each seed's slope (:func:`reward_rising`).
* ``training`` (§5, F6, :func:`figure_training`): per-step mean reward after the look-up
  and from the request, RL, the shuffle control and SFT->RL's RL half, three seeds (band:
  their range; line: their mean), from each run's ``steps.jsonl`` and checked against
  ``ep-report``'s first-10/last-10 rows.
* ``rl-behaviour`` (§5, F13, :func:`figure_rl_behaviour`): RL's act-after-a-result and
  F1-F4 question rates per 10 training steps (the questions drawn strongest; the
  search-after-a-reply rate read and checked, not drawn), seeds pooled, with a dashed line
  at E/2's step. Drawn from the runs through ep-report's own code
  (:func:`epreport.rate_bins`, :func:`epreport.budget_point`); the title and alt text
  read the same numbers from ep-report's rates table and budget curve, and the render
  refuses when the two differ.
* ``turn-cap`` (§5, F15, :func:`figure_turn_cap`): a reading after the results, from
  ``turncost_diagnose.py``'s capture (:data:`TURNCOST`): left, :data:`CAP_ROWS`' three turn
  strings as slots against the 6-turn cap (a trained kind that fits, RL's held-out winning
  shape that fills it, the same with a second question that fails), each checked against
  the capture; right, per seed whose held-out success fell from E/2 to E
  (:data:`TURNCAP_SEEDS`), the winning shape's successes and the failures with a second
  question at each budget (:func:`turncap_bars`); under it the seed that held
  (:func:`held_note`, :func:`second_note`). The winning row's slots are labelled with §6's
  RL episode's turns (:func:`win_slots`, its failed share cross-hatched).
* ``recovery`` (§6, :func:`figure_recovery`): un-injected against injected success per arm.
* ``asking`` (§6, :func:`figure_asking`): ambiguous success against asked needlessly, RL's
  three seeds as its marks and its mean hollow, the scripted never-ask / always-ask rows;
  beside it, guessed right and asked at the wrong time. (``recovery`` and ``asking`` were
  one figure, ``beyond-success``, before round 7.)
* ``episode-compare`` (§6, F11, :func:`figure_episode_compare`): the pre-registered episode
  (wf-test-0008, seed 1), RL against filter-and-imitate, turn by turn, parsed from the two
  ``episode-view`` captures; the title by :func:`compare_story`'s rule.
* ``grpo-step`` (technical notes, "GRPO on whole episodes", :func:`figure_grpo_step`): how
  a step's episodes become one update: a banner, tasks x episodes (the code's constants);
  §1's episode's group, its rewards
  and stored advantages (the run's ``episodes.jsonl``, checked against
  :func:`grpo.group_advantages`); §1's episode as a token strip in the capture's segment
  order, its advantage on the model's tokens; a closing bar, the updated adapter. It and
  ``rollout-loop`` both read :func:`read_rollout` and share one visual language
  (:data:`LOOK`, numbered
  panels; the model slate with a robot icon, the environment sand with a gear).
* ``verdict-flow`` (not drawn in the post, whose technical notes give the same rules
  as a table; F8, :func:`figure_verdict_flow`): :data:`epstats.VERDICT_RULES` as
  a flowchart, each condition worded as :data:`epstats.COND_TEXT` (the report's own
  table), the path the report took highlighted.

Colours, one per entity across the post (plan §5): the start blue and filter-and-imitate
purple (post 10's), RL post 10's orange, the shuffle control grey, SFT->RL teal, oracle-SFT amber,
SFT-unfiltered a lighter purple drawn with filter-and-imitate's purple edge ("same method, no
checker"); masked context sand, hatched where it is a tool result, a user reply or a
given turn. :func:`palette_problems` checks them on both surfaces; seven entities cannot
all stay :data:`MIN_DISTANCE` apart in every simulated vision, so the closest pairs (the
start and SFT->RL in tritan, RL and oracle-SFT in protan) also differ in marker shape and
every mark carries a direct label.

Nothing here runs a model or types a number: every value drawn or written is parsed from a
capture or a saved run record; the parsers raise :class:`figures.CaptureError` on anything
out of shape, and every title is built from parsed values by a rule stated next to it.

``tinytools figures11 [--only NAME] [--out DIR]`` renders ``<name>-light.png`` and
``<name>-dark.png`` (default ``figures/post11/``) and prints each figure's pixel size and
alt text on stderr. Every run also writes every figure's title, the captures it reads, the
numbers it draws (derived ones with how) and its alt text to ``outputs/figures11-alt.txt``
(74 columns but the source paths; into ``DIR`` with ``--out``), so the post can cite them.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from . import epstats as ES
from .figures import (
    CaptureError, arrow, box, canvas, join_names, kv, number_word, section, table, text_width,
    tint,
)
from .figures10 import (
    VISIONS, _wrap_sans, contrast, distance, kv_wrapped, num,
)
from .plotting import THEMES, Theme, save_both, styled

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
REPORT = OUTPUTS / "ep-report.txt"
TASKS_CAPTURE = OUTPUTS / "tasks-workflows.txt"
M1 = ROOT / "runs" / "2026-12-12-post11-milestone1" / "outputs" / "m1"
GATE_REPORT = M1 / "gate-report.txt"
EPISODE_VIEW = M1 / "episode-view-F1-wf-train-3092.txt"
RUNS = OUTPUTS / "epgrpo"
FIGURES = ROOT / "figures" / "post11"

NAMES = ("rollout-loop", "grpo-step",
         "episode-masking", "episode-shapes", "task-map", "experiment-design",
         "scripted-help", "start-signal",
         "warmup-compare", "dose-dial",
         "training", "rl-behaviour", "main-result", "heldout-by-kind", "verdict-flow",
         "verdict-path", "budget-curve", "reward-vs-heldout", "turn-cap", "recovery",
         "asking", "episode-compare")

# F12's starts, in the order they were tried: (key, plain label, capture stem). K0 is
# ``<stem>.txt``; P-AS is the same stem with ``k0-`` replaced by ``probe-after-search-``.
DOSE_STARTS = (
    ("cold", "no warm-up", "k0-Qwen2.5-1.5B-Instruct-idkeyed"),
    ("whole5", "whole episodes, 5 steps", "k0-Qwen2.5-1.5B-Instruct-warmup-5-idkeyed"),
    ("askretry5", "whole episodes with asking\nand retries, 5 steps",
     "k0-Qwen2.5-1.5B-Instruct-warmup-askretry5-low-5-idkeyed"),
    ("first5", "first move only, 5 steps",
     "k0-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-5-idkeyed"),
    ("first3", "first move only, 3 steps",
     "k0-Qwen2.5-1.5B-Instruct-warmup-firstmove-low-3-idkeyed"),
)

# --------------------------------------------------------------------------
# Entities, plain labels, the palette
# --------------------------------------------------------------------------

ARMS = ("start", "rl", "control", "sftrl", "success", "unfiltered", "oracle")
LABEL = {"start": "start", "rl": "RL", "control": "shuffle control", "sftrl": "SFT->RL",
         "success": "filter-and-imitate", "unfiltered": "SFT-unfiltered",
         "oracle": "oracle-SFT"}
# the names ep-report's tables print, per table family
REPORT_ARM = {"start": "start", "rl": "RL", "control": "control", "sftrl": "SFT->RL",
              "success": "SFT-success", "unfiltered": "SFT-unfiltered",
              "oracle": "oracle-SFT"}
SHORT_ARM = {"start": "start", "rl": "RL", "control": "ctrl", "sftrl": "SFT->RL",
             "success": "SFT-s", "unfiltered": "SFT-u", "oracle": "oracle"}
# the arms as the post's prose names them (its intro; the technical notes' "Budgets and
# equal tries" table maps them to the printout names above); the opening figure and the
# episode comparison use these
PROSE_ARM = {"start": "the start", "rl": "RL", "control": "shuffle control",
             "sftrl": "SFT then RL", "success": "filter-and-imitate",
             "unfiltered": "SFT on unfiltered tries",
             "oracle": "SFT on scripted demonstrations"}
GRPO_ARMS = ("rl", "control", "sftrl")
RUN_PREFIX = {"rl": "rl", "control": "control", "sftrl": "sftrl"}

# Families in plain words (plan §5: no internal names on figures).
FAMILY = {"F1 rename": "rename a document", "F1 delete": "delete a document",
          "F2": "update a contact", "F3": "move an event", "F4": "book with a contact",
          "F5 ask": "share, name matches several", "F5 twin": "share, name matches one",
          "H1": "share a document, contact\nnamed in full",
          "H2": "book after an event",
          "H3": "share a document with\na contact",
          "H4": "book with a contact\nafter an event",
          # the gate report's per-family rows (F1's two kinds and F5's two pooled)
          "F1": "documents: rename, delete", "F5": "share (several or one match)"}
TRAIN_KINDS = ("F1 rename", "F1 delete", "F2", "F3", "F4", "F5 ask", "F5 twin")
HELD_OUT = ("H1", "H2", "H3", "H4")

# Teal (SFT->RL), amber (oracle-SFT, a dark bronze on the light surface so it keeps
# away from RL's orange in protan vision) and the lighter purple (SFT-unfiltered) were
# picked by searching for the largest smallest CIE76 distance to post 10's four colours
# in normal, protan, deutan and tritan vision, on each surface.
EXTRA = {"light": {"sftrl": "#0b9488", "oracle": "#7c5c00", "unfiltered": "#c79ad0"},
         "dark": {"sftrl": "#22a39a", "oracle": "#e5b02e", "unfiltered": "#7c5a88"}}
PURPLE = {"light": "#a865b5", "dark": "#b07cc6"}
GREY = {"light": "#5f5b53", "dark": "#c9c6bd"}
SAND = {"light": "#e6d8b8", "dark": "#5b5040"}
# Turns the model wrote (trained) in the episode figures: a neutral slate no arm uses, so
# RL's orange keeps one meaning in the post; checked by trained_problems
TRAINED = {"light": "#26323f", "dark": "#e3e7ec"}
SAND_EDGE = {"light": "#b5a37c", "dark": "#8f7f62"}
MIN_CONTRAST = 2.5
UNFILTERED_CONTRAST = 2.2  # its marks carry filter-and-imitate's purple edge
MIN_DISTANCE = 12.0
MARKER = {"start": "o", "rl": "o", "control": "s", "sftrl": "^", "success": "D",
          "unfiltered": "D", "oracle": "*"}
MARKER_SIZE = {"o": 8.5, "s": 8.0, "^": 9.0, "D": 7.5, "*": 12.5}


def palette(theme: Theme) -> dict[str, str]:
    """Each entity's colour on this theme's surface."""
    blue, orange, _ = theme.series
    return {"start": blue, "rl": orange, "control": GREY[theme.name],
            "success": PURPLE[theme.name], **EXTRA[theme.name]}


def palette_problems(theme: Theme) -> list[str]:
    """Every failed check of this theme's palette (empty: it passes). Pure."""
    pal = palette(theme)
    out = []
    for k, c in pal.items():
        need = UNFILTERED_CONTRAST if k == "unfiltered" else MIN_CONTRAST
        if contrast(c, theme.surface) < need:
            out.append(f"{k} {c} is {contrast(c, theme.surface):.2f}:1 on the {theme.name} "
                       "surface")
    for (ka, a), (kb, b) in itertools.combinations(pal.items(), 2):
        for v in VISIONS:
            if distance(a, b, v) < MIN_DISTANCE:
                out.append(f"{ka} and {kb} are {distance(a, b, v):.1f} apart in {v} vision "
                           f"({theme.name})")
    return out


def trained_problems(theme: Theme) -> list[str]:
    """The trained-token ink against every arm colour, in every vision, and its contrast
    with the surface and the sand it sits beside. Pure."""
    c = TRAINED[theme.name]
    out = [f"trained ink and {k} are {distance(c, v, vis):.1f} apart in {vis} vision "
           f"({theme.name})" for k, v in palette(theme).items() for vis in VISIONS
           if distance(c, v, vis) < MIN_DISTANCE]
    for what, bg in (("surface", theme.surface), ("sand", SAND[theme.name])):
        if contrast(c, bg) < 3.0:
            out.append(f"trained ink is {contrast(c, bg):.2f}:1 on the {what}")
    return out


def check_palette(theme: Theme) -> dict[str, str]:
    problems = palette_problems(theme) + trained_problems(theme)
    if problems:
        raise CaptureError("palette: " + "; ".join(problems))
    return palette(theme)


def text_colour(arm: str, pal: dict[str, str]) -> str:
    """Text in an arm's colour; SFT-unfiltered's pale fill reads in filter-and-imitate's
    purple."""
    return pal["success"] if arm == "unfiltered" else pal[arm]


def marker(arm: str, pal: dict[str, str], *, faint: bool = False, size: float | None = None
           ) -> dict:
    """The marker each arm draws with, in every figure."""
    c = pal[arm]
    m = MARKER[arm]
    hollow = arm == "control"
    edge = pal["success"] if arm == "unfiltered" else c
    return dict(marker=m, ms=size or MARKER_SIZE[m], mfc="none" if hollow else c, mec=edge,
                mew=1.8 if hollow or arm == "unfiltered" else 1.0, color=c,
                alpha=0.45 if faint else 1.0, linestyle="none")


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def pct_of(cell: str, what: str) -> tuple[int, int]:
    """``k/n (p%)`` or ``k of n`` (optionally followed by `` (p%)``) as (k, n). Pure."""
    m = re.fullmatch(r"(\d+)(?:/| of )(\d+)(?: \((\d+(?:\.\d+)?)%\))?", cell.strip())
    if not m:
        raise CaptureError(f"{what}: {cell!r} is not k/n or k of n")
    k, n = int(m.group(1)), int(m.group(2))
    if n == 0 or k > n:
        raise CaptureError(f"{what}: {cell!r} is not a share")
    if m.group(3) is not None and abs(100 * k / n - float(m.group(3))) > 0.5 + 1e-9:
        raise CaptureError(f"{what}: {cell!r} prints the wrong percent")
    return k, n


def interval(cell: str, what: str) -> tuple[float, float]:
    m = re.fullmatch(r"\[([+-]?\d+(?:\.\d+)?), ([+-]?\d+(?:\.\d+)?)\]", cell.strip())
    if not m:
        raise CaptureError(f"{what}: {cell!r} is not an interval")
    lo, hi = float(m.group(1)), float(m.group(2))
    if lo > hi:
        raise CaptureError(f"{what}: {cell!r} runs backwards")
    return lo, hi


def seeds_cell(cell: str, what: str) -> tuple[float, ...]:
    parts = cell.split()
    return tuple(num(p, what) for p in parts)


def note_after(lines: list[str], first: str, where: str) -> str:
    """The note paragraph whose first line starts ``"  " + first``, unwrapped."""
    hits = [i for i, line in enumerate(lines) if line.startswith("  " + first)]
    if len(hits) != 1:
        raise CaptureError(f"{where}: expected one note starting {first!r}, found {len(hits)}")
    out = []
    for line in lines[hits[0]:]:
        if not line.strip() or not line.startswith("  ") or line.startswith("   "):
            break
        out.append(line.strip())
    return " ".join(out)


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def top_text(fig, title: str, subtitle: str | None, theme: Theme, *, x_in: float = 0.1,
             width_in: float | None = None, gap_in: float = 0.15) -> None:
    """The title (bold, wrapped) and a wrapped subtitle above the highest axes (and the
    panel titles over it)."""
    W, H = fig.get_size_inches()
    width = width_in or W - 0.3
    tl = _wrap_sans(title, width * 0.92, 13.5)
    sl = _wrap_sans(subtitle, width, 10.0) if subtitle else []
    top = max(a.get_position().y1 for a in fig.axes) * H
    titled = any(a.get_title(loc="left") or a.get_title() for a in fig.axes)
    top += 0.45 if titled else 0.1
    y = top + gap_in + 0.22 * len(sl) + 0.27 * len(tl)
    for line in tl:
        fig.text(x_in / W, y / H, line, ha="left", va="top", fontsize=13.5,
                 fontweight="bold", color=theme.ink)
        y -= 0.27
    y -= 0.05
    for line in sl:
        fig.text(x_in / W, y / H, line, ha="left", va="top", fontsize=10,
                 color=theme.secondary)
        y -= 0.22


def header(ax, x, top, title: str, subtitle: str | None, theme: Theme,
           width_in: float) -> float:
    """Canvas figures: the title and subtitle from ``top`` down; returns the y under them."""
    y = top
    for line in _wrap_sans(title, width_in * 0.92, 13.5):
        ax.text(x, y, line, ha="left", va="center", fontsize=13.5, fontweight="bold",
                color=theme.ink)
        y -= 0.28
    y -= 0.06
    for line in (_wrap_sans(subtitle, width_in, 10.0) if subtitle else []):
        ax.text(x, y, line, ha="left", va="center", fontsize=10, color=theme.secondary)
        y -= 0.22
    return y


def nice_top(peak: float, step: float, room: float = 1.1) -> float:
    """An axis top: ``peak`` with ``room`` to spare, rounded up to a multiple of ``step``.
    Pure."""
    return step * max(1, -(-peak * room // step))


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Label heights for points at ``ys``: same order, at least ``gap`` apart, each as
    near its point as that allows, kept in [lo, hi]. Pure."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [min(max(ys[i], lo), hi) for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    over = pos[-1] - hi if pos else 0
    if over > 0:
        pos = [p - over for p in pos]
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - gap)
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


# --------------------------------------------------------------------------
# Reading ep-report
# --------------------------------------------------------------------------

PRIMARIES = "Primaries 1-4"
BUDGET = "Budget curve (held-out success)"
VERDICT = "The verdict (VERDICT_RULES)"
DESCRIPTIVE = "Descriptive"


@dataclass(frozen=True)
class Diff:
    name: str  # as printed, e.g. "RL - SFT-s"
    pts: float
    lo: float
    hi: float
    reading: str
    pairs: tuple[float, ...]


@dataclass(frozen=True)
class Primary:
    key: str  # "1", "2", "3", "3b", "4", "4b"
    title: str
    tasks: int
    means: dict[str, float]
    seeds: dict[str, tuple[float, ...]]
    extra: dict[str, dict[str, str]]  # e.g. primary 4's "asked" and "end ?"
    diffs: dict[str, Diff]


def arm_of(name: str, names: dict[str, str], what: str) -> str:
    inv = {v: k for k, v in names.items()}
    if name not in inv:
        raise CaptureError(f"{what}: unknown arm {name!r}")
    return inv[name]


def parse_primaries(text: str) -> dict[str, Primary]:
    """Every "N. title  K tasks" block of the Primaries section: the arm table, the
    differences with their intervals and readings, and the seed pairs; each arm -
    start difference checked against the two means."""
    lines = section(text, PRIMARIES)
    out = {}
    for i, line in enumerate(lines):
        m = re.fullmatch(r"  (\d[a-z]?)\. (.+?)\s{2,}(\d+) tasks", line)
        if not m:
            continue
        key, title, tasks = m.group(1), m.group(2), int(m.group(3))
        where = f"primary {key}"
        heads = re.split(r"\s{2,}", lines[i + 1].strip())
        if heads[:3] != ["arm", "mean", "per seed"]:
            raise CaptureError(f"{where}: arm table headed {heads}")
        rows = table(lines, heads, where, start=i + 1)
        means, seeds, extra = {}, {}, {}
        for r in rows:
            a = arm_of(r[0], REPORT_ARM, where)
            means[a] = num(r[1], f"{where}, {r[0]} mean")
            seeds[a] = seeds_cell(r[2], f"{where}, {r[0]} per seed")
            extra[a] = dict(zip(heads[3:], r[3:], strict=True))
            if abs(mean(seeds[a]) - means[a]) > 0.5 + 1e-9:
                raise CaptureError(f"{where}: {r[0]}'s seeds {r[2]} don't give {r[1]}")
        drows = table(lines, ["difference", "pts", "95% interval", "reading"], where,
                      start=i + 1)
        prows = table(lines, ["difference", "half-width", "seed pairs"], where, start=i + 1)
        pairs = {r[0]: seeds_cell(r[2], f"{where}, {r[0]} pairs") for r in prows}
        diffs = {}
        for r in drows:
            lo, hi = interval(r[2], f"{where}, {r[0]}")
            if r[0] not in pairs:
                raise CaptureError(f"{where}: no seed pairs for {r[0]!r}")
            diffs[r[0]] = Diff(r[0], num(r[1], f"{where}, {r[0]}"), lo, hi, r[3], pairs[r[0]])
        for a in ARMS[1:]:
            d = diffs.get(f"{SHORT_ARM[a]} - start")
            if d is not None and abs(means[a] - means["start"] - d.pts) > 0.11:
                raise CaptureError(f"{where}: {d.name} {d.pts:+.1f} is not "
                                   f"{means[a]:.1f} - {means['start']:.1f}")
        out[key] = Primary(key, title, tasks, means, seeds, extra, diffs)
    for need in ("1", "2", "3", "3b", "4", "4b"):
        if need not in out:
            raise CaptureError(f"{PRIMARIES}: no primary {need}")
    return out


def parse_abbreviations(text: str) -> dict[str, str]:
    """The Primaries section's key: "SFT-s: SFT-success; ...; ctrl: the shuffle control"."""
    note = note_after(section(text, PRIMARIES), "SFT-s: SFT-success", PRIMARIES)
    head = note.split(". ")[0]
    out = {}
    for part in head.split("; "):
        m = re.fullmatch(r"(\S+): (.+)", part.strip())
        if not m:
            raise CaptureError(f"{PRIMARIES}: key part {part!r}")
        out[m.group(1)] = m.group(2)
    return out


def upfirst(text: str) -> str:
    """A name opening a sentence: its first letter upper case, the rest as written (unlike
    str.capitalize, which would turn "SFT then RL" into "Sft then rl"). Pure."""
    return text[:1].upper() + text[1:]


def spell(name: str, abbr: dict[str, str]) -> str:
    """A printed difference name with the report's own abbreviations spelled out, the
    filtered-SFT arm under the post's name for it (LABEL) rather than the report's."""
    def one(p: str) -> str:
        full = abbr.get(p, p).removeprefix("the ")
        return LABEL["success"] if full == REPORT_ARM["success"] else full
    return " - ".join(one(p) for p in name.split(" - "))


@dataclass(frozen=True)
class Settings:
    e: int  # the episode budget E (RL, the control and the samples, every seed)
    seeds: tuple[int, ...]
    rl_steps: int
    half: int  # SFT->RL's RL half, episodes
    half_steps: int
    rows: dict[str, tuple[int, ...]]  # SFT arm -> rows per seed (E budget)
    sft_steps: dict[str, tuple[int, ...]]
    rows_e2: tuple[int, ...]
    steps_e2: tuple[int, ...]


def parse_settings(text: str) -> Settings:
    lines = section(text, "Settings")
    rows = table(lines, ["arm", "seed", "episodes", "steps", "lr", "epochs"], "Settings")
    by = {}
    for r in rows:
        by.setdefault(r[0], []).append(r)
    seeds = tuple(int(r[1]) for r in by["RL"])

    def eps(arm):
        vals = {int(r[2].replace(",", "")) for r in by[arm]}
        if len(vals) != 1:
            raise CaptureError(f"Settings: {arm}'s episodes differ by seed: {vals}")
        return vals.pop()

    def steps(arm):
        vals = {int(r[3]) for r in by[arm]}
        if len(vals) != 1:
            raise CaptureError(f"Settings: {arm}'s steps differ by seed: {vals}")
        return vals.pop()

    e = eps("RL")
    for arm in ("control", "samples"):
        if eps(arm) != e:
            raise CaptureError(f"Settings: {arm} ran {eps(arm)} episodes, RL {e}")
    if 2 * eps("SFT->RL") != e:
        raise CaptureError("Settings: SFT->RL's RL half is not E/2")

    def rowcount(arm):
        out = []
        for r in by[arm]:
            m = re.fullmatch(r"(\d+) rows", r[2])
            if not m:
                raise CaptureError(f"Settings: {arm} {r[2]!r} is not rows")
            out.append(int(m.group(1)))
        return tuple(out)

    sft = ("SFT-success", "SFT-unfiltered", "oracle-SFT")
    return Settings(e, seeds, steps("RL"), eps("SFT->RL"), steps("SFT->RL"),
                    {a: rowcount(a) for a in sft},
                    {a: tuple(int(r[3]) for r in by[a]) for a in sft},
                    rowcount("SFT-success E/2"), tuple(int(r[3]) for r in by["SFT-success E/2"]))


@dataclass(frozen=True)
class Budget:
    e: int
    points: dict[tuple[str, str], tuple[float, float, float, tuple[float, ...]]]
    slope: tuple[float, float, float]  # RL's training-reward slope and its interval
    seed_slopes: tuple[float, ...]
    window: int = 0  # the slope's last steps, as the report labels it
    line: str = ""  # the report's verdict line ("" : unread)
    # budget -> (schedule steps read, tries read): RL's saved adapter's step and SFT's
    # samples up to it
    read: dict[str, tuple[int, int]] = field(default_factory=dict)


BUDGETS = ("E/4", "E/2", "E")


def parse_budget(text: str, settings: Settings, prim: dict[str, Primary]) -> Budget:
    lines = section(text, BUDGET)
    rows = table(lines, ["arm", "budget", "success", "95% interval", "per seed"], BUDGET)
    pts = {}
    for r in rows:
        a = arm_of(r[0], REPORT_ARM, BUDGET)
        if r[1] not in BUDGETS:
            raise CaptureError(f"{BUDGET}: budget {r[1]!r}")
        lo, hi = interval(r[3], f"{BUDGET}, {r[0]} {r[1]}")
        pts[(a, r[1])] = (num(r[2], BUDGET), lo, hi, seeds_cell(r[4], BUDGET))
    for a in ("rl", "success"):
        for b in BUDGETS:
            if (a, b) not in pts:
                raise CaptureError(f"{BUDGET}: no {REPORT_ARM[a]} at {b}")
        if pts[(a, "E")][0] != prim["1"].means[a]:
            raise CaptureError(f"{BUDGET}: {REPORT_ARM[a]} at E is not primary 1's mean")
    wm = [re.match(r"  RL slope, last (\d+) steps ", ln) for ln in lines]
    wm = [x for x in wm if x]
    if len(wm) != 1:
        raise CaptureError(f"{BUDGET}: no 'RL slope, last N steps' line")
    window = int(wm[0].group(1))
    s = kv_wrapped(lines, f"RL slope, last {window} steps", BUDGET)
    m = re.match(r"([+-]\d+\.\d+) per step, 95% \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]", s)
    if not m:
        raise CaptureError(f"{BUDGET}: slope {s!r}")
    per = kv_wrapped(lines, "  per seed", BUDGET)
    seed_slopes = tuple(float(x) for x in re.findall(r"[+-]\d+\.\d+", per.split("(")[0]))
    return Budget(settings.e, pts, (float(m.group(1)), float(m.group(2)), float(m.group(3))),
                  seed_slopes, window, parse_verdict(text).line, budget_read(settings))


def budget_read(settings: Settings) -> dict[str, tuple[int, int]]:
    """(schedule steps, tries) each budget's runs read: RL's adapters are saved at
    epgrpo.budget_steps; SFT-success reads the samples of epsft.steps_upto steps; the two
    must agree. Pure given the settings."""
    from . import epgrpo, epsft

    n = settings.rl_steps
    if settings.e % n:
        raise CaptureError(f"{BUDGET}: {settings.e} tries do not split into {n} steps")
    per = settings.e // n
    rl = dict(zip(("E/4", "E/2"), epgrpo.budget_steps(n), strict=True)) | {"E": n}
    out = {}
    for b in BUDGETS:
        if epsft.steps_upto(n, b) != rl[b]:
            raise CaptureError(f"{BUDGET}: at {b} RL reads {rl[b]} steps, SFT-success "
                               f"{epsft.steps_upto(n, b)}")
        out[b] = (rl[b], rl[b] * per)
    return out


@dataclass(frozen=True)
class VerdictRead:
    held: dict[str, bool]  # COND_KEYS -> holds
    outcome: str
    line: str  # the verdict string
    unread: str


def parse_verdict(text: str) -> VerdictRead:
    lines = section(text, VERDICT)
    # the kv lines under the table split into two cells too: keep the conditions' rows
    rows = table(lines, ["condition (primary 1)", "holds"], VERDICT)[:len(ES.COND_KEYS)]
    texts = [ES.COND_TEXT[k] for k in ES.COND_KEYS]
    if [r[0] for r in rows] != texts:
        raise CaptureError(f"{VERDICT}: the conditions are not epstats.COND_TEXT's, in order")
    held = {k: r[1] == "yes" for k, r in zip(ES.COND_KEYS, rows, strict=True)}
    if any(r[1] not in ("yes", "no") for r in rows):
        raise CaptureError(f"{VERDICT}: a holds cell is not yes or no")
    out = kv_wrapped(lines, "outcome (first that holds)", VERDICT)
    if out != ES.outcome(held):
        raise CaptureError(f"{VERDICT}: printed outcome {out!r}, VERDICT_RULES give "
                           f"{ES.outcome(held)!r}")
    line = kv_wrapped(lines, "verdict", VERDICT)
    name = ES.LOOP if out in ES.RL_AHEAD and not held["pre"] else out
    if not line.startswith(name + " ("):
        raise CaptureError(f"{VERDICT}: verdict {line!r} does not start with {name!r}")
    return VerdictRead(held, out, line, kv_wrapped(lines, "qualifiers not read", VERDICT))


def parse_training(text: str) -> dict[tuple[str, int, str], tuple[float, float, float]]:
    rows = table(section(text, "Training"),
                 ["arm", "seed", "st", "first10", "last10", "slope50", "turns", "calls",
                  "short"], "Training")
    return {(arm_of(r[0], REPORT_ARM, "Training"), int(r[1]), r[2]):
            (num(r[3], "first10"), num(r[4], "last10"), num(r[5], "slope50")) for r in rows}


@dataclass(frozen=True)
class Asking:
    guessed: dict[str, int]  # summed over seeds
    wrong_time: dict[str, int]
    n_seeds: dict[str, int]
    guess_baseline: float
    shortcut_zero: bool  # every scripted shortcut row on every kind is 0.0%


def parse_asking(text: str) -> Asking:
    lines = section(text, DESCRIPTIVE)
    rows = table(lines, ["arm", "seed", "err seen", "unseen", "guessed", "wrong time",
                         "needless"], DESCRIPTIVE)
    want = {str(x) for x in parse_settings(text).seeds}
    seen: dict[str, list[str]] = {}
    for r in rows:
        seen.setdefault(arm_of(r[0], SHORT_ARM, DESCRIPTIVE), []).append(r[1])
    for a in ARMS:
        got = seen.get(a, [])
        ok = got == ["-"] if a == "start" else sorted(got) == sorted(want)
        if not ok:
            raise CaptureError(f"{DESCRIPTIVE}: {LABEL[a]}'s seed rows are {got}, the runs' "
                               f"seeds {sorted(want)}")
    g, w, n = {}, {}, {}
    for r in rows:
        a = arm_of(r[0], SHORT_ARM, DESCRIPTIVE)
        g[a] = g.get(a, 0) + int(r[4])
        w[a] = w.get(a, 0) + int(r[5])
        n[a] = n.get(a, 0) + 1
    note = note_after(lines, "Injected success by error wording", DESCRIPTIVE)
    m = re.search(r"Guess baseline \(1/hits\) on test's ask tasks: (\d+(?:\.\d+)?)%", note)
    if not m:
        raise CaptureError(f"{DESCRIPTIVE}: no guess baseline")
    cells = []
    for head in (["shortcut", "delete", "rename", "F2", "F3", "F4", "F5 ask", "F5 twin"],
                 ["shortcut", "H1", "H2", "H3", "H4"]):
        for r in table(lines, head, DESCRIPTIVE):
            cells += r[1:]
    return Asking(g, w, n, float(m.group(1)), all(c == "0.0%" for c in cells))


# --------------------------------------------------------------------------
# F1: one real episode, what the update trains on
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Segment:
    role: str  # prompt, prefill, tool, assistant, user
    tokens: int
    mark: str  # as printed: "context", "given, not trained", "not trained", "trained"
    text: str


@dataclass(frozen=True)
class Episode:
    kind: str
    start: str
    verdict: str
    success: bool
    segments: tuple[Segment, ...]
    trained: int
    total: int
    masked: int


def parse_segments(lines: list[str], where: str) -> tuple[Segment, ...]:
    """The numbered segments ``episode-view`` (and ``warmup-example``) print: role, tokens,
    the mark as printed, and the token text joined from the indented lines under it."""
    segs, cur = [], None
    for line in lines:
        sm = re.fullmatch(r"  (\d+)\. (\w+)\s{2,}(\d+) tokens, (.+)", line)
        if sm:
            if int(sm.group(1)) != len(segs) + 1:
                raise CaptureError(f"{where}: segments out of order")
            cur = [sm.group(2), int(sm.group(3)), sm.group(4), []]
            segs.append(cur)
        elif cur is not None and line.startswith("     ") and line.strip():
            cur[3].append(line.strip())
        elif cur is not None:
            cur = None
    if not segs:
        raise CaptureError(f"{where}: no segments")
    return tuple(Segment(r, t, mk, " ".join(tx)) for r, t, mk, tx in segs)


def parse_episode_view(text: str) -> Episode:
    hits = [(t, b) for t, b in _sections(text) if t.startswith("Episode ")]
    if len(hits) != 1:
        raise CaptureError(f"episode-view: expected one Episode section, found {len(hits)}")
    title, lines = hits[0]
    m = re.fullmatch(r"Episode \S+ \((.+)\)", title)
    if not m:
        raise CaptureError(f"episode-view: title {title!r}")
    kind = m.group(1)
    start = kv(lines, "start", "episode-view")
    verdict = kv(lines, "verdict", "episode-view")
    vm = re.fullmatch(r"(.+) \(success: (yes|no)\)", verdict)
    if not vm:
        raise CaptureError(f"episode-view: verdict {verdict!r}")
    segments = parse_segments(lines, "episode-view")
    tm = re.fullmatch(r"(\d+) of (\d+) \((\d+\.\d)%\)",
                      kv(lines, "assistant tokens (trained)", "episode-view"))
    mm = re.fullmatch(r"(\d+) \((\d+\.\d)%\)", kv(lines, "masked", "episode-view"))
    if not tm or not mm:
        raise CaptureError("episode-view: trained / masked lines")
    trained, total, masked = int(tm.group(1)), int(tm.group(2)), int(mm.group(1))
    for k, pct, what in ((trained, tm.group(3), "trained"), (masked, mm.group(2), "masked")):
        if f"{100 * k / total:.1f}" != pct:
            raise CaptureError(f"episode-view: {what} {k} of {total} is not the printed "
                               f"{pct}%")
    if sum(s.tokens for s in segments) != total:
        raise CaptureError("episode-view: the segments don't sum to the total")
    if sum(s.tokens for s in segments if s.mark == "trained") != trained:
        raise CaptureError("episode-view: the trained segments don't sum to the trained count")
    if trained + masked != total:
        raise CaptureError("episode-view: trained + masked is not the total")
    if any((s.role == "assistant") != (s.mark == "trained") for s in segments):
        raise CaptureError("episode-view: a segment other than the assistant's is trained")
    return Episode(kind, start, vm.group(1), vm.group(2) == "yes", segments, trained, total,
                   masked)


def _sections(text: str):
    from .figures import sections
    return sections(text)


def masking_title(ep: Episode) -> str:
    """Pure."""
    return (f"The update trains only what the model wrote: {ep.trained} of {ep.total} "
            "tokens, all pushed by the episode's one reward")


def masking_subtitle(ep: Episode) -> str:
    """Pure."""
    start = ep.start.split(": ", 1)[-1]
    outcome = "success" if ep.success else "failure"
    return (f"One real training episode from Milestone 1: {FAMILY[ep.kind].replace(chr(10), ' ')}, "
            f"started {start} (the look-up turn given), ended in {outcome}; every message in "
            f"full. The other {ep.masked} ({100 * ep.masked / ep.total:.1f}%) are context: "
            "they condition the update but get no loss.")


def trained_turns(ep: Episode) -> list[int]:
    """The trained segments' numbers, as the capture numbers them. Pure."""
    return [k for k, s in enumerate(ep.segments, 1) if s.mark == "trained"]


def reward_heading(ep: Episode) -> str:
    """Pure. The capture prints the verdict, not the reward's value: the verdict is drawn."""
    return f"The episode's one reward, at the end: {ep.verdict}"


def reward_note(ep: Episode) -> str:
    """Pure."""
    turns = trained_turns(ep)
    return (f"It pushes every token of turns {join_names([str(k) for k in turns])} "
            f"({ep.trained} of {ep.total} tokens, {100 * ep.trained / ep.total:.1f}%) by the "
            "same amount: the episode's reward against its group's (the advantage).")


def masking_alt(fe: FullEpisode) -> str:
    ep = fe.ep
    cards = []
    for k, s in enumerate(ep.segments, 1):
        what = prompt_words(fe.prompt) if s.role == "prompt" else f"“{plain(s.text)}”"
        cards.append(f"{k}. {CARD_LABEL[s.role]}, {s.tokens} tokens, {s.mark}: {what}")
    return (masking_title(ep) + ". " + masking_subtitle(ep) + " Drawn as a chat transcript: "
            "one card per message, top to bottom, each with its full text in monospace, "
            "nothing cut, the chat template's markup dimmed. Each card's header gives its "
            "role, its tokens and whether it is trained, with a bar whose length is its "
            "tokens, on one scale; the trained cards (the model's own turns) are solid slate "
            "and outlined. Cards: " + "; ".join(cards) + ". After the last card, a box: "
            f"“{reward_heading(ep)}. {reward_note(ep)}” A line from it runs up the right "
            "margin with an arrow into each trained card.")


def _clip(text: str, chars: int) -> str:
    return text if len(text) <= chars else text[:chars - 1].rstrip() + "…"


# --------------------------------------------------------------------------
# What stays scripted: the warm-up's scripted example and a head start, on one scale
# --------------------------------------------------------------------------

WARMUP_EXAMPLE = OUTPUTS / "warmup-example.txt"
HEAD_START_ROWS = 4  # the head start's rows drawn: up to the model's first turn


@dataclass(frozen=True)
class WarmupExample:
    id: str
    kind: str  # the family, as printed ("F2")
    request: str
    examples: int  # the distinct examples the checkpoint trained on
    number: int  # this one's place among them
    segments: tuple[Segment, ...]
    trained: int
    total: int


def parse_warmup_example(text: str) -> WarmupExample:
    """``warmup-example``'s capture (:func:`warmview.warmup_example_view`): a first-move
    example, so the prompt (context) then one trained search call, and the stop note."""
    return _parse_warmup(text, "warmup-example", first_move=True)


def _parse_warmup(text: str, where: str, *, first_move: bool) -> WarmupExample:
    """A ``warmup-example`` capture, refused unless it is a first-move example (the prompt,
    one trained search call, :data:`warmview.STOP_NOTE`) or, ``first_move`` false, a whole
    episode (:func:`whole_episode_rows`) with no stop note."""
    from .warmview import STOP_NOTE

    hits = [(t, b) for t, b in _sections(text) if t.startswith("Warm-up example ")]
    if len(hits) != 1:
        raise CaptureError(f"{where}: expected one Warm-up example section, found "
                           f"{len(hits)}")
    title, lines = hits[0]
    m = re.fullmatch(r"Warm-up example (\S+) \((\S+)\)", title)
    if not m:
        raise CaptureError(f"{where}: title {title!r}")
    em = re.fullmatch(r"(\d+) \(\d+ steps of \d+\)", kv(lines, "trained examples", where))
    nm = re.fullmatch(r"number (\d+): step \d+, row \d+", kv(lines, "this one", where))
    if not em or not nm:
        raise CaptureError(f"{where}: trained examples / this one lines")
    if kv(lines, "rebuilt rows' sha256", where) != "the checkpoint's data_sha256: yes":
        raise CaptureError(f"{where}: the rebuilt rows don't hash to the checkpoint's")
    segments = parse_segments(lines, where)
    noted = " ".join(STOP_NOTE.split()) in " ".join(" ".join(lines).split())
    if not first_move:
        whole_episode_rows(segments, where)
        if noted:
            raise CaptureError(f"{where}: a stop note (a first-move example)")
    else:
        if [(s.role, s.mark) for s in segments] != [("prompt", "context"),
                                                    ("assistant", "trained")]:
            raise CaptureError(f"{where}: expected the prompt then one trained call, got "
                               f"{[(s.role, s.mark) for s in segments]}")
        if not re.match(r'<tool_call> \{"name": "search_\w+"', segments[1].text):
            raise CaptureError(f"{where}: the trained call is not a search")
        if not noted:
            raise CaptureError(f"{where}: no stop note (not a first-move example)")
    tm = re.fullmatch(r"(\d+) of (\d+) \((\d+\.\d)%\)",
                      kv(lines, "assistant tokens (trained)", where))
    if not tm:
        raise CaptureError(f"{where}: trained line")
    trained, total = int(tm.group(1)), int(tm.group(2))
    if f"{100 * trained / total:.1f}" != tm.group(3):
        raise CaptureError(f"{where}: {trained} of {total} is not the printed "
                           f"{tm.group(3)}%")
    if (sum(s.tokens for s in segments) != total
            or sum(s.tokens for s in segments if s.mark == "trained") != trained):
        raise CaptureError(f"{where}: the segments don't sum to the printed counts")
    return WarmupExample(m.group(1), m.group(2), kv(lines, "request", where),
                         int(em.group(1)), int(nm.group(1)), segments, trained, total)


def head_start_rows(ep: Episode) -> tuple[Segment, ...]:
    """The head start's rows drawn: the prompt, the given look-up (a search), its result,
    the model's first turn; refuses any other opening. Pure."""
    rows = ep.segments[:HEAD_START_ROWS]
    if not ep.start.startswith("L:"):
        raise CaptureError(f"head start: the episode starts {ep.start!r}, not after the "
                           "look-up")
    want = [("prompt", "context"), ("prefill", "given, not trained"),
            ("tool", "not trained"), ("assistant", "trained")]
    if [(s.role, s.mark) for s in rows] != want:
        raise CaptureError(f"head start: rows {[(s.role, s.mark) for s in rows]}")
    if not re.match(r'<tool_call> \{"name": "search_\w+"', rows[1].text):
        raise CaptureError("head start: the given turn is not a search")
    return rows


SCRIPTED_TITLE = "The scripts supply the first search; every turn after it is the model's own"
# no colour word: the trained slate is dark on the light surface and light on the dark one
SCRIPTED_SUBTITLE = ("The two helps every arm gets: real training rows, every message in full. "
                     "Only the model's own tokens are trained.")
WARMUP_HEADING = "The warm-up: one scripted example"
HEAD_START_HEADING = "A head start: an episode that begins after the look-up"
WARMUP_STOP = "stops here: no search result, no change, no final message"
HEAD_START_GO = "the model takes it from here (§1 shows the whole episode)"
# the uncut captures the figure draws; the cut ones (WARMUP_EXAMPLE, EPISODE_VIEW) are the
# post's receipts and must hold the same rows (check_full)
WARMUP_FULL = OUTPUTS / "warmup-example-full.txt"
HEAD_START_FULL = OUTPUTS / "episode-view-rl-seed1-lr3e-5-wf-train-3092-0-full.txt"
CARD_LABEL = {"prompt": "the prompt", "prefill": "the look-up, given",
              "tool": "the tool's result", "assistant": "the model's turn",
              "user": "the user's reply"}
# the chat template's markup, drawn dimmed: the model reads it, the words are the message
TEMPLATE = re.compile(r"<\|im_start\|>(?:system|user|assistant)|<\|im_end\|>"
                      r"|</?tool_call>|</?tool_response>|</?tools>")


def full_command(text: str, command: str, where: str) -> None:
    """Refuse a capture not printed by ``tinytools <command> --full``."""
    if f"tinytools {command} --full" not in text.splitlines()[:3]:
        raise CaptureError(f"{where}: not a `tinytools {command} --full` capture")


def check_full(full: tuple[Segment, ...], cut: tuple[Segment, ...], where: str) -> None:
    """The uncut segments are the cut capture's: the same roles, tokens and marks, and
    each cut text (its whitespace dropped, a trailing " ..." cut mark removed) is the start
    of the uncut text, all of it where nothing was cut. Pure."""
    if [(s.role, s.tokens, s.mark) for s in full] != [(s.role, s.tokens, s.mark)
                                                       for s in cut]:
        raise CaptureError(f"{where}: the full capture's segments are not the cut one's")
    for k, (f, c) in enumerate(zip(full, cut, strict=True), 1):
        ct = c.text[:-4] if c.text.endswith(" ...") else c.text
        a, b = "".join(f.text.split()), "".join(ct.split())
        if not (a.startswith(b) if c.text.endswith(" ...") else a == b):
            raise CaptureError(f"{where}: segment {k}'s full text is not the cut one's")


@dataclass(frozen=True)
class PromptParts:
    system: str  # the system turn up to the tools section
    tools_head: str  # "# Tools ... <tools>"
    tools: tuple[str, ...]  # each tool's signature, its JSON as printed
    tools_tail: str  # "</tools> For each function call ... <|im_end|>"
    request: str  # the user's turn and the assistant header that follows it

    def parts(self) -> tuple[str, ...]:
        return (self.system, self.tools_head, *self.tools, self.tools_tail, self.request)


def split_prompt(text: str, where: str) -> PromptParts:
    """A prompt segment's three parts: the system message, the tool signatures (each a
    JSON object, re-serialised to check it is printed exactly) and the user's request.
    Joining the parts with one space gives ``text`` back. Pure."""
    m = re.fullmatch(r"(<\|im_start\|>system .+?) (# Tools .+? <tools>) (.+?) "
                     r"(</tools> .+?<\|im_end\|>) (<\|im_start\|>user .+?<\|im_end\|> "
                     r"<\|im_start\|>assistant)", text)
    if not m:
        raise CaptureError(f"{where}: the prompt is not system, tools, request")
    dec, raw, tools, i = json.JSONDecoder(), m.group(3), [], 0
    while i < len(raw):
        try:
            obj, j = dec.raw_decode(raw, i)
        except json.JSONDecodeError as e:
            raise CaptureError(f"{where}: a tool signature is not JSON ({e})") from e
        if (not isinstance(obj, dict) or obj.get("type") != "function"
                or json.dumps(obj, ensure_ascii=False) != raw[i:j]):
            raise CaptureError(f"{where}: tool {len(tools) + 1} is not a printed function")
        tools.append(raw[i:j])
        i = j + 1 if raw[j:j + 1] == " " else j
        if i < len(raw) and raw[i - 1] != " ":
            raise CaptureError(f"{where}: tool signatures not one space apart")
    if not tools:
        raise CaptureError(f"{where}: no tool signatures")
    pp = PromptParts(m.group(1), m.group(2), tuple(tools), m.group(4), m.group(5))
    if " ".join(pp.parts()) != text:
        raise CaptureError(f"{where}: the prompt's parts don't join back to it")
    return pp


def tool_names(pp: PromptParts) -> list[str]:
    """Pure."""
    return [json.loads(t)["function"]["name"] for t in pp.tools]


def request_of(pp: PromptParts) -> str:
    """The user's words, the template's markup taken out. Pure."""
    return plain(pp.request)


def plain(text: str) -> str:
    """A message's words without the chat template's markup. Pure."""
    return " ".join(TEMPLATE.sub(" ", text).split())


def template_runs(line: str) -> list[tuple[int, str, bool]]:
    """(column, piece, is template markup) covering ``line`` in order. Pure."""
    out, at = [], 0
    for m in TEMPLATE.finditer(line):
        if m.start() > at:
            out.append((at, line[at:m.start()], False))
        out.append((m.start(), m.group(0), True))
        at = m.end()
    if at < len(line):
        out.append((at, line[at:], False))
    return out


def mono_lines(text: str, chars: int) -> list[str]:
    """``text`` in lines of at most ``chars``, broken only at spaces (nothing is cut);
    raises on a word wider than a line. Pure."""
    from .epview import full_lines

    try:
        return full_lines(text, chars)
    except ValueError as e:
        raise CaptureError(f"transcript: {e}") from e


@dataclass(frozen=True)
class FullEpisode:
    """An uncut ``episode-view --full`` capture, checked against the cut one, its prompt
    split into its three parts."""
    ep: Episode
    prompt: PromptParts


def load_full_episode(full: str, cut: str, where: str = "episode-view --full"
                      ) -> FullEpisode:
    """The uncut episode, refused unless it is the cut capture's: the same episode, the
    same sections, every segment's role, tokens and mark, each cut text the start of the
    uncut one. Pure."""
    full_command(full, "episode-view", where)
    ep, ec = parse_episode_view(full), parse_episode_view(cut)
    if dataclasses.replace(ep, segments=()) != dataclasses.replace(ec, segments=()):
        raise CaptureError(f"{where}: not the cut capture's episode")
    if [t for t, _ in _sections(full)] != [t for t, _ in _sections(cut)]:
        raise CaptureError(f"{where}: not the cut capture's sections")
    check_full(ep.segments, ec.segments, where)
    return FullEpisode(ep, split_prompt(ep.segments[0].text, where))


def read_masking() -> FullEpisode:
    return load_full_episode(HEAD_START_FULL.read_text(), EPISODE_VIEW.read_text())


@dataclass(frozen=True)
class ScriptedHelp:
    wx: WarmupExample
    ep: Episode
    warm_prompt: PromptParts
    head_prompt: PromptParts


def load_warmup_full(full: str, cut: str, *, first_move: bool = True
                     ) -> tuple[WarmupExample, PromptParts]:
    """An uncut ``warmup-example --full`` capture, refused unless it is the cut capture's
    example (the same fields and sections, every segment's role, tokens and mark, each cut
    text the start of the uncut one), its prompt split into its three parts. Pure."""
    where = "warmup-example --full"
    full_command(full, "warmup-example", where)
    wx = _parse_warmup(full, "warmup-example", first_move=first_move)
    wc = _parse_warmup(cut, "warmup-example", first_move=first_move)
    if dataclasses.replace(wx, segments=()) != dataclasses.replace(wc, segments=()):
        raise CaptureError(f"{where}: not the cut capture's example")
    if [t for t, _ in _sections(full)] != [t for t, _ in _sections(cut)]:
        raise CaptureError(f"{where}: not the cut capture's sections")
    check_full(wx.segments, wc.segments, where)
    marks = [[kv(b, "checkpoint", where) for t, b in _sections(x)
              if t.startswith("Warm-up example ")] + [printed_sha(x, where)]
             for x in (full, cut)]
    if marks[0] != marks[1]:
        raise CaptureError(f"{where}: not the cut capture's checkpoint")
    wp = split_prompt(wx.segments[0].text, where)
    if request_of(wp) != wx.request:
        raise CaptureError(f"{where}: the prompt's request is not the printed request")
    return wx, wp


def load_scripted(warm_full: str, warm_cut: str, head_full: str, head_cut: str
                  ) -> ScriptedHelp:
    """The two uncut captures, checked against the cut ones the post pastes. Pure."""
    wx, wp = load_warmup_full(warm_full, warm_cut)
    head = load_full_episode(head_full, head_cut)
    head_start_rows(head.ep)
    return ScriptedHelp(wx, head.ep, wp, head.prompt)


def read_scripted() -> ScriptedHelp:
    return load_scripted(WARMUP_FULL.read_text(), WARMUP_EXAMPLE.read_text(),
                         HEAD_START_FULL.read_text(), EPISODE_VIEW.read_text())


def warmup_sub(wx: WarmupExample) -> str:
    """Pure."""
    return (f"Example {wx.number} of the {wx.examples} the start trained on "
            f"({FAMILY[wx.kind]}): {wx.trained} of {wx.total} tokens trained "
            f"({100 * wx.trained / wx.total:.1f}%).")


def head_start_sub(ep: Episode) -> str:
    """Pure."""
    return (f"A Milestone 1 training episode ({FAMILY[ep.kind]}), its first "
            f"{HEAD_START_ROWS} of {len(ep.segments)} messages.")


def scripted_rows(wx: WarmupExample, ep: Episode) -> list[tuple[str, list[tuple[str, Segment]]]]:
    """(heading, [(card label, segment)]) per column, in drawing order. Pure."""
    a = [(CARD_LABEL["prompt"], wx.segments[0]), ("the search call", wx.segments[1])]
    b = [(CARD_LABEL[s.role], s) for s in head_start_rows(ep)]
    return [(WARMUP_HEADING, a), (HEAD_START_HEADING, b)]


def prompt_words(pp: PromptParts) -> str:
    """Pure."""
    names = tool_names(pp)
    return (f"in three parts: the system message, the tool signatures ({len(names)} tools: "
            f"{join_names(names)}, each as its full JSON) and the user's request "
            f"(“{request_of(pp)}”)")


def scripted_alt(sh: ScriptedHelp) -> str:
    def cards(sec, pp):
        out = []
        for k, (lab, s) in enumerate(sec, 1):
            what = prompt_words(pp) if s.role == "prompt" else f"“{plain(s.text)}”"
            out.append(f"{k}. {lab}, {s.tokens} tokens, {s.mark}: {what}")
        return "; ".join(out)
    (ha, a), (hb, b) = scripted_rows(sh.wx, sh.ep)
    return (f"{SCRIPTED_TITLE}. The two helps every arm gets, from real training rows, drawn "
            "as two chat transcripts side by side: one card per message, top to bottom, "
            "each with its full text in monospace, nothing cut, the chat template's markup "
            "dimmed. Each card's header gives its role, its tokens and whether it is "
            "trained, with a bar whose length is its tokens, on one scale for both columns; "
            "the trained cards (the model's own tokens) are solid slate and outlined. "
            f"Left column, {ha}. {warmup_sub(sh.wx)} Cards: {cards(a, sh.warm_prompt)}; then "
            f"a dashed marker: “{WARMUP_STOP}.” Right column, {hb}. "
            f"{head_start_sub(sh.ep)} Cards: {cards(b, sh.head_prompt)}; then a dashed "
            f"marker: “{HEAD_START_GO}.”")


# the transcript's type: inches and points (the canvas is in inches)
MONO = "DejaVu Sans Mono"
MONO_SIZE = 9.0
LINE = 1.3  # line height, in ems
RULER = 200  # characters measured for the monospace advance


def _mono_layout(fig, ax, size: float) -> tuple[float, float]:
    """(a character's width as rendered, a line's height) in inches: the width measured
    on a long run of characters, so pieces placed by column land where one string would."""
    t = ax.text(0, 0, "x" * RULER, fontsize=size, family=MONO)
    cw = text_width(fig, t) / RULER
    t.remove()
    return cw, LINE * size / 72


HATCH_OF = {"tool": "////", "user": "////", "prefill": "\\\\\\\\"}


def transcript_key(fig, ax, theme: Theme, y: float, hatched: str, scale_words: str,
                   *, given: bool = True,
                   trained: str = "trained (the model wrote it)",
                   given_label: str = "given, not trained: the prefilled look-up") -> float:
    """The transcripts' key: the four fills (three without ``given``: no prefilled turn
    drawn), then what the bars and the dimmed markup mean. Returns the y under it."""
    tr = TRAINED[theme.name]
    sand, sand_edge = SAND[theme.name], SAND_EDGE[theme.name]
    keys = [(trained, tr, None),
            ("context: the prompt", sand, None),
            (hatched, sand, "////"),
            (given_label, sand, "\\\\\\\\")]
    if not given:
        keys = keys[:3]
    kx = 0.2
    for label, fill, hatch in keys:
        ax.add_patch(Rectangle((kx, y - 0.09), 0.34, 0.18, facecolor=fill, hatch=hatch,
                               edgecolor=sand_edge if fill == sand else fill, lw=0.8))
        t = ax.text(kx + 0.42, y, label, ha="left", va="center", fontsize=9.5,
                    color=theme.secondary)
        kx += 0.42 + text_width(fig, t) + 0.4
    y -= 0.3
    t = ax.text(0.2, y, f"{scale_words} Dimmed: ", ha="left", va="center", fontsize=9.5,
                color=theme.secondary)
    x_ = 0.2 + text_width(fig, t)
    t = ax.text(x_, y, "<|im_start|> <|im_end|> <tool_call>", ha="left", va="center",
                fontsize=MONO_SIZE, family=MONO, color=theme.muted)
    ax.text(x_ + text_width(fig, t) + 0.06, y, "and the like, the chat template's markup "
            "(the model reads it too).", ha="left", va="center", fontsize=9.5,
            color=theme.secondary)
    return y - 0.25


@dataclass(frozen=True)
class Transcript:
    """A transcript's drawing kit: the axes, a card's width, the monospace advance and
    line height (inches), the characters a line holds and the token bar's inches a
    token."""
    fig: object
    ax: object
    theme: Theme
    colw: float
    cw: float
    lh: float
    chars: int
    scale: float
    edge: float = 0.15
    pad: float = 0.12
    band_h: float = 0.32
    bar_h: float = 0.2

    @property
    def text_x(self) -> float:
        return self.edge + self.pad  # text from the card's left


def transcript(fig, ax, theme: Theme, colw: float, most: int) -> Transcript:
    """The kit for cards ``colw`` wide whose longest message is ``most`` tokens."""
    edge, pad = Transcript.edge, Transcript.pad
    text_x = edge + pad
    cw, lh = _mono_layout(fig, ax, MONO_SIZE)
    return Transcript(fig, ax, theme, colw, cw, lh, int((colw - text_x - pad) / cw),
                      (colw - text_x - pad) / most)


def transcript_lines(tk: Transcript, x: float, top: float, text: str, colour: str,
                     bold: bool) -> float:
    """``text`` in full, wrapped at spaces, its template markup dimmed; returns the y under
    it."""
    yy = top
    for line in mono_lines(text, tk.chars):
        for col, piece, dim in template_runs(line):
            tk.ax.text(x + col * tk.cw, yy - tk.lh / 2, piece, ha="left", va="center",
                       fontsize=MONO_SIZE, family=MONO,
                       color=tk.theme.muted if dim else colour,
                       fontweight="bold" if bold and not dim else "normal", zorder=5)
        yy -= tk.lh
    return yy


def transcript_card(tk: Transcript, x: float, top: float, k: int, label: str, s: Segment,
                    pp: PromptParts | None, *, held: str | None = None) -> float:
    """One message's card: a header (number, label, tokens and mark), its token bar, its
    full text (a prompt in its three parts; with ``held``, that line in place of the
    system message and the tools, then the request in full); returns the card's bottom."""
    ax, theme = tk.ax, tk.theme
    tr = TRAINED[theme.name]
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    sand, sand_edge = SAND[theme.name], SAND_EDGE[theme.name]
    colw, edge, pad, band_h, bar_h = tk.colw, tk.edge, tk.pad, tk.band_h, tk.bar_h
    trained = s.mark == "trained"
    colour = ink if trained else sec
    yy = top - band_h - bar_h - 0.06
    tx = x + tk.text_x
    if pp is None:
        yy = transcript_lines(tk, tx, yy, s.text, colour, trained)
    elif held is not None:
        ax.text(tx, yy - 0.1, held, ha="left", va="center", fontsize=9.5,
                fontstyle="italic", color=muted)
        yy = transcript_lines(tk, tx, yy - 0.23, pp.request, colour, False) - 0.07
    else:
        names = tool_names(pp)
        for sub, paras in (("system message", [pp.system]),
                           (f"tool signatures: {len(names)} tools, in full",
                            [pp.tools_head, *pp.tools, pp.tools_tail]),
                           ("the user's request", [pp.request])):
            ax.text(tx, yy - 0.1, sub, ha="left", va="center", fontsize=9.5,
                    fontstyle="italic", color=muted)
            yy -= 0.23
            for p in paras:
                yy = transcript_lines(tk, tx, yy, p, colour, False) - 0.03
            yy -= 0.04
    bottom = yy - 0.1
    h = top - bottom
    # the card, its left edge in the mark's fill, a header band, the token bar
    ax.add_patch(Rectangle((x, bottom), colw, h, facecolor=theme.surface,
                           edgecolor=tr if trained else sand_edge,
                           lw=2.0 if trained else 0.9, zorder=2))
    ax.add_patch(Rectangle((x, bottom), edge, h, facecolor=tr if trained else sand,
                           hatch=HATCH_OF.get(s.role), lw=0, zorder=3))
    if trained:
        ax.add_patch(Rectangle((x, top - band_h), colw, band_h, facecolor=tr, lw=0,
                               zorder=3))
    else:
        ax.plot([x + edge, x + colw], [top - band_h, top - band_h], color=sand_edge,
                lw=0.6, zorder=3)
    hc = theme.surface if trained else ink
    ax.text(tx, top - band_h / 2, f"{k}. {label}", ha="left", va="center",
            fontsize=10.5 if trained else 10, fontweight="bold", color=hc, zorder=4)
    ax.text(x + colw - pad, top - band_h / 2, f"{s.tokens} tokens, {s.mark}",
            ha="right", va="center", fontsize=10 if trained else 9.5,
            fontweight="bold" if trained else "normal",
            color=hc if trained else muted, zorder=4)
    by = top - band_h - bar_h / 2 - 0.02
    ax.add_patch(Rectangle((tx, by - 0.045), s.tokens * tk.scale, 0.09,
                           facecolor=tr if trained else sand, hatch=HATCH_OF.get(s.role),
                           edgecolor=tr if trained else sand_edge, lw=0.6, zorder=4))
    return bottom


def figure_scripted_help(theme: Theme, sh: ScriptedHelp, out: Path | None = None) -> Path:
    """The two helps as chat transcripts: a card per message, its full text, a header with
    its role, tokens, mark and a bar on one token scale; the episode figures' fills."""
    check_palette(theme)
    ink, sec = theme.ink, theme.secondary
    W, TOP = 12.4, 30.0
    fig, ax = canvas(W, TOP)
    y = header(ax, 0.2, TOP - 0.2, SCRIPTED_TITLE, SCRIPTED_SUBTITLE, theme, W - 0.4)
    y = transcript_key(fig, ax, theme, y - 0.12, "context, not trained: tool results",
                       "Each card's bar is its tokens, on one scale for both columns.")
    gap = 0.35
    colw = (W - 0.4 - gap) / 2
    sections_ = scripted_rows(sh.wx, sh.ep)
    tk = transcript(fig, ax, theme, colw,
                    max(s.tokens for _, rows in sections_ for _, s in rows))
    subs = (warmup_sub(sh.wx), head_start_sub(sh.ep))
    prompts = (sh.warm_prompt, sh.head_prompt)
    ends = (WARMUP_STOP, HEAD_START_GO)
    lows = []
    for c, ((heading, rows), sub, pp, end) in enumerate(zip(sections_, subs, prompts, ends,
                                                             strict=True)):
        x = 0.2 + c * (colw + gap)
        yy = y - 0.2
        ax.text(x, yy, heading, ha="left", va="center", fontsize=11, fontweight="bold",
                color=ink)
        yy -= 0.24
        for line in _wrap_sans(sub, colw, 9.5):
            ax.text(x, yy, line, ha="left", va="center", fontsize=9.5, color=sec)
            yy -= 0.2
        yy -= 0.1
        for k, (label, s) in enumerate(rows, 1):
            yy = transcript_card(tk, x, yy, k, label, s,
                                 pp if s.role == "prompt" else None) - 0.14
        # the end marker: a dashed box with what it means
        mh = 0.36
        box(ax, x, yy - mh, colw, mh, ink, lw=1.3, dashed=True, z=3, r=0.04)
        ax.text(x + colw / 2, yy - mh / 2, end, ha="center", va="center", fontsize=10,
                fontstyle="italic", color=ink, zorder=4)
        lows.append(yy - mh)
    bottom = min(lows) - 0.15
    ax.set_ylim(bottom, TOP)
    fig.set_size_inches(W, TOP - bottom)
    return save_both(fig, "scripted-help", theme, out)


# --------------------------------------------------------------------------
# warmup-compare (§3): one scripted example as the whole-episode warm-up trains it and as
# the first-move-only one does (warmup-example's rebuilt, hash-checked rows)
# --------------------------------------------------------------------------

# the whole-episode warm-up's checkpoint (the dose figure's "whole episodes, 5 steps");
# the first-move one is warmview's defaults (the chosen start, "first move only, 3 steps")
WHOLE_LABEL, WHOLE_DOSE, WHOLE_INDEX = "F1F2-seed1", 5, 1
COMPARE_KEYS = ("whole5", "first3")  # DOSE_STARTS' keys for the two columns' checkpoints
WARMUP_COMPARE_TITLE = "The first-move warm-up keeps only the search call"
WHOLE_HEADING = "Whole-episode warm-up"
FIRST_HEADING = "First-move-only warm-up"
WARMUP_TRAINED_KEY = "trained: the scripted assistant turns"


def whole_episode_rows(segments: tuple[Segment, ...], where: str) -> tuple[Segment, ...]:
    """A whole scripted episode's rows: the prompt (context), then a trained call and its
    untrained result, one or more times, the first call a search, then a trained final
    message (no call); refuses any other shape. Pure."""
    shape = [(s.role, s.mark) for s in segments]
    k = (len(shape) - 2) // 2
    want = ([("prompt", "context")] + [("assistant", "trained"), ("tool", "not trained")] * k
            + [("assistant", "trained")])
    if k < 1 or shape != want:
        raise CaptureError(f"{where}: not a whole episode (prompt, call and result pairs, a "
                           f"final message): {shape}")
    calls = [s for s in segments[1:-1] if s.role == "assistant"]
    if not all(s.text.startswith("<tool_call> ") for s in calls):
        raise CaptureError(f"{where}: a trained turn before the last is not a call")
    if not re.match(r'<tool_call> \{"name": "search_\w+"', calls[0].text):
        raise CaptureError(f"{where}: the first call is not a search")
    if "<tool_call>" in segments[-1].text:
        raise CaptureError(f"{where}: the last turn is a call, not a final message")
    return segments


def warmup_card_label(s: Segment) -> str:
    """A card's label in plain words: the prompt, a call by its tool's verb ("the search
    call"), the tool's result, the final message. Pure."""
    if s.role == "assistant":
        m = re.match(r'<tool_call> \{"name": "([a-z]+)_\w+"', s.text)
        return f"the {m.group(1)} call" if m else "the final message"
    return CARD_LABEL[s.role]


@dataclass(frozen=True)
class WarmupCompare:
    whole: WarmupExample
    first: WarmupExample
    prompt: PromptParts  # the two examples' prompt: one text
    starts: tuple[str, str]  # the dose figure's labels for the two checkpoints


def load_warmup_compare(whole_full: str, whole_cut: str, first_full: str, first_cut: str,
                        starts: tuple[str, str] = ("", "")) -> WarmupCompare:
    """Both examples (each uncut capture checked against its cut one), refused unless they
    are one scripted row: the same example, request and prompt, the first-move one the
    whole one's first two messages exactly. Pure."""
    wx, wp = load_warmup_full(whole_full, whole_cut, first_move=False)
    fx, fp = load_warmup_full(first_full, first_cut)
    if (wx.id, wx.kind, wx.request) != (fx.id, fx.kind, fx.request):
        raise CaptureError(f"warmup-compare: {wx.id} and {fx.id} are not one example")
    if fx.segments != wx.segments[:len(fx.segments)] or wp != fp:
        raise CaptureError("warmup-compare: the first-move example is not the whole "
                           "one's first messages")
    return WarmupCompare(wx, fx, wp, starts)


def printed_sha(text: str, where: str) -> str:
    """The rebuilt rows' sha256 a ``warmup-example`` capture prints. Pure."""
    m = re.search(r"^  rebuilt rows' sha256 .*\n +([0-9a-f]{64})$", text, re.M)
    if not m:
        raise CaptureError(f"{where}: no rebuilt rows' sha256")
    return m.group(1)


def check_checkpoint(cut: str, meta: dict, trained: str, label: str, dose: int,
                     where: str) -> None:
    """A capture is ``label`` at ``dose``: its checkpoint line, its rows' sha256 the
    checkpoint's ``data_sha256`` (``train.json``), and that checkpoint's adapter the one a
    dose-figure start was read from (``trained``: the K0 capture's "trained" line). Pure."""
    lines = next(b for t, b in _sections(cut) if t.startswith("Warm-up example "))
    if kv(lines, "checkpoint", where) != f"{label}, dose {dose}":
        raise CaptureError(f"{where}: not {label} at dose {dose}")
    if printed_sha(cut, where) != meta["data_sha256"] or int(meta["dose"]) != dose:
        raise CaptureError(f"{where}: its rows are not {label}'s data_sha256")
    if f"sha256 {meta['adapter_sha256'][:12]}" not in trained:
        raise CaptureError(f"{where}: {label}'s adapter is not the dose figure's start "
                           f"({trained!r})")


def warmup_compare_paths() -> dict[str, tuple[Path, Path, str, int]]:
    """Per column (DOSE_STARTS' key): the uncut and cut captures, the label and dose."""
    from . import warmview as WV

    out = {}
    for key, (label, dose, index) in zip(
            COMPARE_KEYS, ((WHOLE_LABEL, WHOLE_DOSE, WHOLE_INDEX),
                           (WV.DEFAULT_LABEL, WV.DEFAULT_DOSE, WV.DEFAULT_INDEX)), strict=True):
        out[key] = (OUTPUTS / WV.capture_name(label, dose, index, True),
                    OUTPUTS / WV.capture_name(label, dose, index), label, dose)
    return out


def read_warmup_compare(outputs: Path = OUTPUTS) -> WarmupCompare:
    paths = warmup_compare_paths()
    stems = {key: stem for key, _, stem in DOSE_STARTS}
    labels = {key: lab for key, lab, _ in DOSE_STARTS}
    texts = {}
    for key, (full, cut, label, dose) in paths.items():
        for p in (full, cut):
            if not p.exists():
                raise CaptureError(f"warmup-compare: {_rel(p)} is missing (tinytools "
                                   f"warmup-example --label {label} --dose {dose}"
                                   f"{' --full' if p == full else ''})")
        k0 = outputs / f"{stems[key]}.txt"
        meta = json.loads((outputs / "warmup" / label / f"dose-{dose:03d}" / "train.json")
                          .read_text())
        check_checkpoint(cut.read_text(), meta, trained_line(k0.read_text(), k0.name),
                         label, dose, cut.name)
        texts[key] = (full.read_text(), cut.read_text())
    (wf, wc), (ff, fc) = (texts[k] for k in COMPARE_KEYS)
    return load_warmup_compare(wf, wc, ff, fc,
                               tuple(labels[k].replace("\n", " ") for k in COMPARE_KEYS))


def warmup_compare_subtitle(wc: WarmupCompare) -> str:
    """Pure."""
    return f"One scripted example ({FAMILY[wc.whole.kind]}), as each warm-up trains it"


def warmup_tally(wx: WarmupExample) -> str:
    """Pure."""
    n = sum(s.mark == "trained" for s in wx.segments)
    return (f"{wx.trained} of {wx.total} tokens trained ({100 * wx.trained / wx.total:.1f}%): "
            f"{n} turn{'' if n == 1 else 's'}")


def held_words(pp: PromptParts) -> str:
    """The compact prompt card's line: what the prompt holds besides the request. Pure."""
    return f"system message, {len(tool_names(pp))} tool signatures; then the user's request:"


def warmup_compare_rows(wc: WarmupCompare) -> list[tuple[str, str, list[tuple[str, Segment]]]]:
    """(heading, the dose figure's start, [(card label, segment)]) per column. Pure."""
    return [(h, f"In the dose figure: “{st}”", [(warmup_card_label(s), s) for s in x.segments])
            for h, st, x in ((WHOLE_HEADING, wc.starts[0], wc.whole),
                             (FIRST_HEADING, wc.starts[1], wc.first))]


def warmup_compare_caption(wc: WarmupCompare) -> str:
    """Pure."""
    w, f = wc.whole, wc.first
    turns = [warmup_card_label(s) for s in w.segments if s.mark == "trained"]
    kept = [warmup_card_label(s) for s in f.segments if s.mark == "trained"]
    return (f"The same scripted example as each warm-up trains it: the whole-episode warm-up "
            f"trains {number_word(len(turns))} turns ({join_names(turns)}; {w.trained} of "
            f"{w.total} tokens), the first-move-only warm-up {join_names(kept)} only "
            f"({f.trained} of {f.total}). §1's episode shows the head start; the first-move "
            f"example's full prompt is in the repo's capture {first_full_name()}.")


def first_full_name() -> str:
    """The first-move column's uncut capture, as the repo names it."""
    return _rel(warmup_compare_paths()[COMPARE_KEYS[1]][0])


def warmup_compare_alt(wc: WarmupCompare) -> str:
    def cards(rows):
        out = []
        for k, (lab, s) in enumerate(rows, 1):
            what = ("the system message and "
                    f"{len(tool_names(wc.prompt))} tool signatures, then the request "
                    f"“{request_of(wc.prompt)}”" if s.role == "prompt"
                    else f"“{plain(s.text)}”")
            out.append(f"{k}. {lab}, {s.tokens} tokens, {s.mark}: {what}")
        return "; ".join(out)
    (ha, _, a), (hb, _, b) = warmup_compare_rows(wc)
    gone = join_names([lab for lab, _ in a[len(b):]])
    return (f"{WARMUP_COMPARE_TITLE}. {warmup_compare_subtitle(wc)}, drawn as two chat "
            "transcripts side by side, the matching messages level with each other: one "
            "card per message, its header giving its role, its tokens and whether it is "
            "trained, with a bar whose length is its tokens, on one scale for both columns; "
            "the trained cards are solid slate and outlined, the chat template's markup "
            "dimmed. The prompt card shows what the prompt holds and the request (the full "
            f"prompt is in the repo's capture {first_full_name()}). Left column, {ha}: {cards(a)}; under it, "
            f"{warmup_tally(wc.whole)}. Right column, {hb}: {cards(b)}; then a dashed "
            f"marker, “{WARMUP_STOP},” and empty space where the left column has {gone}; "
            f"under it, {warmup_tally(wc.first)}.")


def figure_warmup_compare(theme: Theme, wc: WarmupCompare, out: Path | None = None) -> Path:
    """The two warm-ups' versions of one example as transcripts side by side (scripted-help's
    cards), each message level with its match; the first-move column stops at the marker."""
    check_palette(theme)
    ink, sec = theme.ink, theme.secondary
    W, TOP = 12.4, 30.0
    fig, ax = canvas(W, TOP)
    y = header(ax, 0.2, TOP - 0.2, WARMUP_COMPARE_TITLE, warmup_compare_subtitle(wc), theme,
               W - 0.4)
    y = transcript_key(fig, ax, theme, y - 0.12, "context, not trained: tool results",
                       "Each card's bar is its tokens, on one scale for both columns.",
                       given=False, trained=WARMUP_TRAINED_KEY)
    gap = 0.35
    colw = (W - 0.4 - gap) / 2
    cols = warmup_compare_rows(wc)
    tk = transcript(fig, ax, theme, colw,
                    max(s.tokens for _, _, rows in cols for _, s in rows))
    xs = [0.2 + c * (colw + gap) for c in range(2)]
    yy = y - 0.2
    for x, (heading, start, _) in zip(xs, cols, strict=True):
        ax.text(x, yy, heading, ha="left", va="center", fontsize=11, fontweight="bold",
                color=ink)
        ax.text(x, yy - 0.24, start, ha="left", va="center", fontsize=9.5, color=sec)
    yy -= 0.24 + 0.3
    held = held_words(wc.prompt)
    # row by row, so a message sits level with its match in the other column
    for k in range(max(len(rows) for _, _, rows in cols)):
        lows = []
        for x, (_, _, rows) in zip(xs, cols, strict=True):
            if k < len(rows):
                label, s = rows[k]
                lows.append(transcript_card(tk, x, yy, k + 1, label, s,
                                            wc.prompt if s.role == "prompt" else None,
                                            held=held))
            elif k == len(rows):  # the marker scripted-help ends its warm-up column with
                mh = 0.36
                box(ax, x, yy - mh, colw, mh, ink, lw=1.3, dashed=True, z=3, r=0.04)
                ax.text(x + colw / 2, yy - mh / 2, WARMUP_STOP, ha="center", va="center",
                        fontsize=10, fontstyle="italic", color=ink, zorder=4)
        yy = min(lows) - 0.14
    # the tallies, one level under both columns
    yy -= 0.06
    for x, wx in zip(xs, (wc.whole, wc.first), strict=True):
        ax.plot([x, x + colw], [yy, yy], color=theme.grid, lw=0.8)
        ax.text(x, yy - 0.22, warmup_tally(wx), ha="left", va="center", fontsize=10.5,
                fontweight="bold", color=ink)
    bottom = yy - 0.22 - 0.2
    ax.set_ylim(bottom, TOP)
    fig.set_size_inches(W, TOP - bottom)
    return save_both(fig, "warmup-compare", theme, out)


MASKING_HATCHED = "context, not trained: tool results, the user's reply"
REWARD_ROOM = 0.6  # the right margin the reward's line runs up


def figure_episode_masking(theme: Theme, fe: FullEpisode, out: Path | None = None) -> Path:
    """One episode as a chat transcript (scripted-help's cards, one full-width column),
    then its one reward, with a line up the right margin into each trained card."""
    check_palette(theme)
    ep = fe.ep
    tr = TRAINED[theme.name]  # not RL's orange: every arm's update trains these tokens
    ink, sec = theme.ink, theme.secondary
    W, TOP = 12.4, 40.0
    fig, ax = canvas(W, TOP)
    y = header(ax, 0.2, TOP - 0.2, masking_title(ep), masking_subtitle(ep), theme, W - 0.4)
    y = transcript_key(fig, ax, theme, y - 0.12, MASKING_HATCHED,
                       "Each card's bar is its tokens, on one scale.")
    x, colw = 0.2, W - 0.4 - REWARD_ROOM
    tk = transcript(fig, ax, theme, colw, max(s.tokens for s in ep.segments))
    yy = y - 0.15
    anchors = []
    for k, s in enumerate(ep.segments, 1):
        if s.mark == "trained":
            anchors.append(yy - tk.band_h / 2)
        yy = transcript_card(tk, x, yy, k, CARD_LABEL[s.role], s,
                             fe.prompt if s.role == "prompt" else None) - 0.14
    # the reward: a box after the last card, its line up the margin to every trained card
    yy -= 0.06
    note = _wrap_sans(reward_note(ep), colw - 2 * tk.text_x, 9.5)
    rh = 0.24 + 0.27 + 0.2 * len(note) + 0.1
    box(ax, x, yy - rh, colw, rh, tr, fill=tint(theme), lw=1.6, z=3)
    ax.text(x + tk.text_x, yy - 0.24, reward_heading(ep), ha="left", va="center",
            fontsize=10.5, fontweight="bold", color=ink, zorder=4)
    ly = yy - 0.24 - 0.27
    for line in note:
        ax.text(x + tk.text_x, ly, line, ha="left", va="center", fontsize=9.5, color=sec,
                zorder=4)
        ly -= 0.2
    ymid = yy - rh / 2
    bus = x + colw + REWARD_ROOM / 2
    ax.plot([x + colw, bus, bus], [ymid, ymid, max(anchors)], color=tr, lw=1.6,
            solid_joinstyle="miter", zorder=3)
    for a in anchors:
        arrow(ax, bus, a, x + colw + 0.02, a, tr, lw=1.4)
    bottom = yy - rh - 0.2
    ax.set_ylim(bottom, TOP)
    fig.set_size_inches(W, TOP - bottom)
    return save_both(fig, "episode-masking", theme, out)


# --------------------------------------------------------------------------
# rollout-loop and grpo-step: one episode's loop, and how a step's episodes become one
# update (no model: the code's constants, §1's episode capture, its group's run record)
# --------------------------------------------------------------------------

# §1's episode was played in Milestone 1's main RL run, step 1; its group is read from the
# run's record. HEAD_START_FULL is the group's sample 0 (its file name's "-0-full").
GROUP_RUN = (ROOT / "runs" / "2026-12-11-post11-milestone1-2" / "outputs" / "m1-epgrpo"
             / "rl-seed1-lr3e-5")
SECTION1_SAMPLE = 0
ADVANTAGE_TOLERANCE = 1e-5  # the record's float32 advantage against grpo.group_advantages


@dataclass(frozen=True)
class RolloutNumbers:
    """Every code constant the two figures print (:func:`rollout_numbers`), never typed."""
    group: int  # epgrpo.MAIN.group: G, episodes per task
    tasks: int  # epgrpo.MAIN.tasks (= gates.GROUPS_PER_STEP): tasks per step
    max_turns: int  # episodes.MAX_TURNS (= MAIN.max_turns)

    @property
    def episodes(self) -> int:
        return self.group * self.tasks


def rollout_numbers() -> RolloutNumbers:
    """The constants the main GRPO run played under; refuses if the settings and the
    modules they default from disagree, or if a step changes the model more than once
    (the figures say "the model changes once")."""
    from . import episodes as EP
    from . import epgrpo as EG
    from . import gates as GT

    m = EG.MAIN
    if (m.tasks, m.max_turns) != (GT.GROUPS_PER_STEP, EP.MAX_TURNS):
        raise CaptureError("rollout-loop: epgrpo.MAIN differs from the module constants")
    if m.inner_steps != 1:
        raise CaptureError("grpo-step: one update a step needs epgrpo.MAIN.inner_steps 1")
    return RolloutNumbers(group=m.group, tasks=m.tasks, max_turns=EP.MAX_TURNS)


@dataclass(frozen=True)
class Move:
    """One turn of an episode as the figures tell it."""
    given: bool  # the script's turn (a prefill), not the model's
    kind: str  # "call", "question" or "final" (the run record's ``rule`` words)
    call: str  # a call as name("arg", ...); "" for a question or a final message
    answer: str  # what came back: "returns doc_5259", "removes doc_5259", the user's reply
    removed: str = ""  # the id a call removed, if it removed one
    result: str = ""  # a call's tool result, its JSON as in the capture


CALL_TEXT = re.compile(r"<tool_call> (\{.*\}) </tool_call><\|im_end\|>")
RESPONSE_TEXT = re.compile(r"<\|im_start\|>user <tool_response> (\{.*\}) </tool_response>"
                           r"<\|im_end\|> <\|im_start\|>assistant")


def call_words(raw: str, where: str) -> str:
    """A tool call's JSON as ``name("arg", ...)``. Pure."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise CaptureError(f"{where}: a call is not JSON ({e})") from e
    if set(obj) != {"name", "arguments"} or not isinstance(obj["arguments"], dict):
        raise CaptureError(f"{where}: a call is not name and arguments")
    args = ", ".join(json.dumps(v, ensure_ascii=False) for v in obj["arguments"].values())
    return f"{obj['name']}({args})"


def tool_result_words(raw: str, where: str) -> tuple[str, str]:
    """A tool result's JSON in words, and the id it removed ("" if none). Pure."""
    obj = json.loads(raw)
    if set(obj) == {"documents"}:
        ids = [d["id"] for d in obj["documents"]]
        return ("returns " + ", ".join(ids) if ids else "returns nothing"), ""
    if set(obj) == {"deleted"}:
        return f"removes {obj['deleted']['id']}", obj["deleted"]["id"]
    raise CaptureError(f"{where}: a tool result the figure cannot word: {sorted(obj)}")


def episode_moves(ep: Episode, where: str = "episode-view") -> tuple[Move, ...]:
    """The episode's turns after the prompt, each with what came back. A call is followed
    by its tool result, a question by the user's reply; the last turn is the final
    message. Pure."""
    segs, moves, i = ep.segments[1:], [], 0
    while i < len(segs):
        s = segs[i]
        if s.role not in ("prefill", "assistant"):
            raise CaptureError(f"{where}: segment {i + 2} ({s.role}) answers no turn")
        given, nxt = s.role == "prefill", segs[i + 1] if i + 1 < len(segs) else None
        m = CALL_TEXT.fullmatch(s.text)
        if m:
            r = RESPONSE_TEXT.fullmatch(nxt.text) if nxt and nxt.role == "tool" else None
            if r is None:
                raise CaptureError(f"{where}: a call with no tool result after it")
            words, removed = tool_result_words(r.group(1), where)
            moves.append(Move(given, "call", call_words(m.group(1), where), words, removed,
                              r.group(1)))
            i += 2
        elif nxt is None:
            moves.append(Move(given, "final", "", ""))
            i += 1
        elif nxt.role == "user":
            moves.append(Move(given, "question", "", plain(nxt.text)))
            i += 2
        else:
            raise CaptureError(f"{where}: a turn that is no call is followed by {nxt.role}")
    if not moves or moves[-1].kind != "final":
        raise CaptureError(f"{where}: the episode does not end on a final message")
    return tuple(moves)


def episode_id(text: str) -> str:
    """The task id in an ``episode-view`` capture's Episode section title. Pure."""
    ids = [m.group(1) for t, _ in _sections(text)
           if (m := re.fullmatch(r"Episode (\S+) \(.+\)", t))]
    if len(ids) != 1:
        raise CaptureError(f"episode-view: expected one Episode section, found {len(ids)}")
    return ids[0]


@dataclass(frozen=True)
class GrpoGroup:
    """One task's group in one step of a GRPO run, from the run's ``episodes.jsonl``."""
    task: str
    step: int
    slot: int  # the group's place among the step's groups
    rewards: tuple[float, ...]  # by sample
    advantages: tuple[float, ...]  # as the run stored them
    rules: tuple[tuple[str, ...], ...]  # each episode's turn kinds, by sample
    step_rewards: tuple[tuple[float, ...], ...]  # every group of the step, by slot

    @property
    def mean(self) -> float:
        return sum(self.rewards) / len(self.rewards)


def load_group(lines, task: str, n: RolloutNumbers, where: str = "episodes.jsonl"
               ) -> GrpoGroup:
    """``task``'s group and its step's rewards from a run's episode records, refused
    unless the step holds ``n.tasks`` groups of ``n.group`` and the stored advantages are
    :func:`grpo.group_advantages` of the rewards. Pure but for the torch arithmetic."""
    import torch

    from .grpo import group_advantages

    rows = [json.loads(x) for x in lines if x.strip()]
    mine = [r for r in rows if r["id"] == task]
    if len({(r["step"], r["slot"]) for r in mine}) != 1:
        raise CaptureError(f"{where}: {task} is not one group in one step")
    step, slot = mine[0]["step"], mine[0]["slot"]
    groups: dict[int, list[dict]] = {}
    for r in rows:
        if r["step"] == step:
            groups.setdefault(r["slot"], []).append(r)
    if sorted(groups) != list(range(n.tasks)):
        raise CaptureError(f"{where}: step {step} holds {len(groups)} groups, not {n.tasks}")
    step_rewards = []
    for s in sorted(groups):
        g = sorted(groups[s], key=lambda r: r["sample"])
        if [r["sample"] for r in g] != list(range(n.group)):
            raise CaptureError(f"{where}: step {step}'s group {s} is not {n.group} samples")
        step_rewards.append(tuple(float(r["reward"]) for r in g))
    g = sorted(groups[slot], key=lambda r: r["sample"])
    if any(r["id"] != task for r in g):
        raise CaptureError(f"{where}: {task}'s slot holds another task")
    rewards = tuple(float(r["reward"]) for r in g)
    stored = tuple(float(r["advantage"]) for r in g)
    adv = group_advantages(torch.tensor([rewards], dtype=torch.float64))[0].tolist()
    if any(abs(a - b) > ADVANTAGE_TOLERANCE for a, b in zip(adv, stored, strict=True)):
        raise CaptureError(f"{where}: {task}'s stored advantages are not its rewards' "
                           "group advantages")
    return GrpoGroup(task, step, slot, rewards, stored,
                     tuple(tuple(r["rule"]) for r in g), tuple(step_rewards))


@dataclass(frozen=True)
class Rollout:
    """What both figures draw: the constants, §1's episode and its group."""
    n: RolloutNumbers
    fe: FullEpisode
    task: str
    moves: tuple[Move, ...]
    group: GrpoGroup
    run: str = ""  # the group's run in words, from its run.json

    @property
    def mine(self) -> int:
        """§1's episode's place in its group."""
        return SECTION1_SAMPLE


def check_rollout(r: Rollout) -> None:
    """§1's capture must be its group's sample: the same turns and the same reward. Pure."""
    rule = r.group.rules[r.mine]
    if tuple(m.kind for m in r.moves) != rule:
        raise CaptureError(f"rollout: §1's episode's turns {[m.kind for m in r.moves]} are "
                           f"not the run record's {list(rule)}")
    if r.group.rewards[r.mine] != float(r.fe.ep.success):
        raise CaptureError("rollout: §1's verdict is not the run record's reward")


def read_rollout() -> Rollout:
    n = rollout_numbers()
    if f"-{SECTION1_SAMPLE}-full" not in HEAD_START_FULL.name:
        raise CaptureError("rollout: §1's capture is not the group's sample "
                           f"{SECTION1_SAMPLE}")
    record = json.loads((GROUP_RUN / "run.json").read_text())
    settings = record["settings"]
    if (settings["group"], settings["tasks"], settings["max_turns"]) != (
            n.group, n.tasks, n.max_turns):
        raise CaptureError("rollout: §1's run played under other settings than epgrpo.MAIN")
    fe = read_masking()
    task = episode_id(HEAD_START_FULL.read_text())
    with (GROUP_RUN / "episodes.jsonl").open() as fh:
        group = load_group(fh, task, n, _rel(GROUP_RUN / "episodes.jsonl"))
    run = f"Milestone 1's {LABEL[record['arm']]} run, seed {record['seed']}"
    r = Rollout(n, fe, task, episode_moves(fe.ep, _rel(HEAD_START_FULL)), group, run)
    check_rollout(r)
    return r


def signed(x: float) -> str:
    """An advantage as printed in the figures: two decimals, a sign, a true minus. Pure."""
    return f"{x:+.2f}".replace("-", "−")


def reward_word(x: float) -> str:
    """Pure."""
    if x not in (0.0, 1.0):
        raise CaptureError(f"a reward of {x} is not 0 or 1")
    return str(int(x))


def compact_result(raw: str, where: str = "tool result") -> str:
    """A tool result's JSON cut to fit a chip: its one key, the first record's id, and
    "…" for every field and record left out. Nothing is added that the JSON lacks. Pure."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise CaptureError(f"{where}: a tool result is not JSON ({e})") from e
    if not isinstance(obj, dict) or len(obj) != 1:
        raise CaptureError(f"{where}: a tool result is not one key")
    ((key, val),) = obj.items()

    def record(d) -> str:
        if not isinstance(d, dict) or "id" not in d:
            raise CaptureError(f"{where}: a record without an id")
        more = ", …" if len(d) > 1 else ""
        return "{" + f"\"id\": {json.dumps(d['id'], ensure_ascii=False)}{more}" + "}"

    if isinstance(val, list):
        inner = ("[" + (record(val[0]) if val else "") + (", …" if len(val) > 1 else "")
                 + "]")
    elif isinstance(val, dict):
        inner = record(val)
    else:
        raise CaptureError(f"{where}: {key!r} holds neither records nor a record")
    return "{" + json.dumps(key, ensure_ascii=False) + ": " + inner + "}"


@dataclass(frozen=True)
class Chip:
    """One turn of §1's episode in rollout-loop's chip row."""
    side: str  # "given" (the script's turn), "model" or "env" (a tool result, a reply)
    tag: str  # who: "given by the script", "the model", "tool result", "user reply"
    text: str  # from the capture: a call, a cut tool result, the reply; or a label
    mono: bool  # code (a call, a result) in the monospace font


def episode_chips(r: Rollout) -> list[Chip]:
    """§1's episode as chips, in its order: each turn, then what answered it. Calls and
    results are the capture's (a result cut by :func:`compact_result`), the reply is the
    user's words; a question and the final message are labelled, not quoted. Pure."""
    out = []
    for m in r.moves:
        side, who = ("given", "given by the script") if m.given else ("model", "the model")
        if m.kind == "call":
            out.append(Chip(side, who, m.call, True))
            out.append(Chip("env", "tool result", compact_result(m.result), True))
        elif m.kind == "question":
            out.append(Chip(side, who, "asks a question", False))
            out.append(Chip("env", "user reply", f"“{m.answer}”", False))
        else:
            out.append(Chip(side, who, "final message", False))
    return out


def workspace_words() -> str:
    """The workspace's parts, from the tools' state (``tools.State``'s fields). Pure."""
    from .tools import State

    return join_names([f.name for f in dataclasses.fields(State)])


def goal_words(r: Rollout) -> str:
    """The hidden goal of §1's task in words. Read from the episode: it succeeded (its
    final workspace is the goal's), and its one change was a removal (every call is a
    search or a deletion, or :func:`tool_result_words` refuses). Pure."""
    gone = [m.removed for m in r.moves if m.removed]
    if not r.fe.ep.success or len(gone) != 1:
        raise CaptureError("rollout: the goal is read from a successful episode with one "
                           "removal")
    return f"the workspace with {gone[0]} gone"


def outcome_words(r: Rollout) -> str:
    """Pure."""
    gone = [m.removed for m in r.moves if m.removed]
    return (f"§1's episode: {', '.join(gone)} is gone, as the goal says, so its reward "
            f"is {reward_word(float(r.fe.ep.success))}")


def loop_title(r: Rollout) -> str:
    return "One episode: played to the end, then scored once, 1 or 0"


LOOP_TAG = "Multi-turn interaction (≤ {turns} turns)"
LOOP_CONTEXT = "updated context (history + tool results + user replies)"


def loop_next(r: Rollout) -> str:
    return (f"then the update, once all {r.n.episodes} episodes of the step are scored "
            "(technical notes: GRPO on whole episodes)")


PAST = {"returns": "returned", "removes": "removed"}  # tool_result_words' verbs


def example_sentence(r: Rollout) -> str:
    """The stateful example in prose, for the alt text. Pure."""
    out, gone = [], [m.removed for m in r.moves if m.removed]
    for m in r.moves:
        who = "the script's" if m.given else "the model's"
        if m.kind == "call":
            verb, _, rest = m.answer.partition(" ")
            out.append(f"{who} {m.call} {PAST[verb]} {rest}")
        elif m.kind == "question":
            out.append(f"the model asked a question and the simulated user replied "
                       f"“{m.answer}”")
        else:
            seen = f" saw {', '.join(gone)} gone:" if gone else ""
            out.append(f"the model wrote a final message and the checker{seen} reward "
                       f"{int(r.fe.ep.success)}")
    return "; ".join(out)


def loop_alt(r: Rollout) -> str:
    return (
        f"{loop_title(r)}. Three numbered stages, top to bottom. 1, sample a task: a "
        f"request (here “{request_of(r.fe.prompt)}”), a workspace of "
        f"{workspace_words()} that the tools read and change, and a hidden goal held back "
        f"for the checker (here {goal_words(r)}). 2, run one episode, up to "
        f"{r.n.max_turns} turns: the model (a robot icon) writes the next turn, a tool call, "
        "a question or a final message; the environment (a gear icon) runs the tool on the "
        "workspace or the simulated user replies; the loop returns to the model with the "
        "updated context: the history, the tool results and the user's replies. Under the "
        "loop, section 1's episode as a row of chips, the model's in slate, the "
        "environment's in sand, its first call given by the script, not written by the "
        f"model: {example_sentence(r)}. 3, check the final outcome: the final workspace is "
        "compared with the hidden goal; success scores 1, failure 0. Then, once all "
        f"{r.n.episodes} episodes of the step are scored, the update (in the technical notes).")


def step_title(r: Rollout) -> str:
    return f"How {r.n.episodes} finished episodes become one GRPO update"


STEP_LINE = "One episode advantage applies across its generated turns"
STEP_BAR = ("Updated LoRA adapter", "next GRPO step")  # joined by a drawn arrow
CONTEXT_WORDS = {"prompt": "the prompt", "prefill": "the script's call",
                 "tool": "the tool results", "user": "the user's reply"}
STRIP_LABEL = {"prompt": "prompt", "prefill": "given\ncall", "tool": "result",
               "user": "reply", "assistant": "model turn"}


def context_words(r: Rollout) -> str:
    """The untrained segments' kinds, in their order in §1's episode. Pure."""
    return join_names(list(dict.fromkeys(CONTEXT_WORDS[s.role] for s in r.fe.ep.segments
                                         if s.mark != "trained")))


def step_alt(r: Rollout) -> str:
    n, g = r.n, r.group
    rewards = ", ".join(reward_word(x) for x in g.rewards)
    advs = ", ".join(signed(a) for a in g.advantages)
    ep = r.fe.ep
    trained = sum(1 for s in ep.segments if s.mark == "trained")
    order = ", ".join(STRIP_LABEL[s.role].replace("\n", " ") for s in ep.segments)
    return (
        f"{step_title(r)}. A banner: {n.tasks} tasks times {n.group} episodes equals "
        f"{n.episodes} episodes per update, all played by the same model before it changes. "
        f"Stage 1, compare each reward with its group: the {n.group} episodes of section "
        f"1's task ({r.task}, step {g.step} of {r.run}) scored {rewards}; their advantages, "
        f"each reward against the group's mean ({g.mean:g}) divided by the group's spread, "
        f"read from the run's record, are {advs}. Section 1's episode is episode "
        f"{r.mine + 1}, whose advantage is {signed(g.advantages[r.mine])}. Stage 2, put the "
        "advantage on "
        "the model's tokens: section 1's episode as a strip of segments in order ("
        f"{order}); its {trained} model turns are trained and each carries "
        f"{signed(g.advantages[r.mine])}; {context_words(r)} are context, not trained. "
        f"{STEP_LINE}. A closing bar: {STEP_BAR[0]}, an arrow, {STEP_BAR[1]}: the adapter "
        f"changes once, and the next step plays its {n.episodes} episodes with it.")


# -- drawing: rollout-loop's and grpo-step's shared visual language ---------------------

X0, X1 = 0.2, 12.2  # the panels' left and right edges (12.4 in wide: 2064 px at 160 dpi)
LOOK = {  # fills and edges in both themes: the model slate, the environment sand
    "light": dict(model_fill="#e3e8ee", model_edge="#26323f", env_fill="#f4ecd9",
                  env_edge="#b5a37c", panel_fill="#f6f5f1", panel_edge="#d6d4ca",
                  note_fill="#ebe9e2", given_fill="#fcfcfb", given_edge="#898781"),
    "dark": dict(model_fill="#2a323c", model_edge="#a9b7c7", env_fill="#3a3327",
                 env_edge="#8f7f62", panel_fill="#232322", panel_edge="#46453f",
                 note_fill="#2f2f2c", given_fill="#1a1a19", given_edge="#898781"),
}


def _measure(fig, ax, text: str, size: float, *, bold: bool = False,
             mono: bool = False, italic: bool = False) -> float:
    t = ax.text(0, 0, text, fontsize=size, fontweight="bold" if bold else "normal",
                family=MONO if mono else None, fontstyle="italic" if italic else "normal")
    w = text_width(fig, t)
    t.remove()
    return w


def _runs(fig, ax, x: float, y: float, parts: list[tuple[str, bool]], size: float,
          colour: str, *, center: bool = False, z: int = 6) -> float:
    """Words in mixed weights on one line, a space apart; returns the line's width."""
    gap = 0.28 * size / 72
    ws = [_measure(fig, ax, t, size, bold=b) for t, b in parts]
    total = sum(ws) + gap * (len(parts) - 1)
    xx = x - total / 2 if center else x
    for (t, b), w in zip(parts, ws, strict=True):
        ax.text(xx, y, t, ha="left", va="center", fontsize=size,
                fontweight="bold" if b else "normal", color=colour, zorder=z)
        xx += w + gap
    return total


def _panel(ax, theme: Theme, top: float, h: float, number: int, title: str,
           sub: str | None) -> None:
    """A numbered stage: a rounded panel, a filled numbered circle, a bold title and one
    subtitle line."""
    from matplotlib.patches import Circle

    from .plotting import ink_for

    lk, tr = LOOK[theme.name], TRAINED[theme.name]
    box(ax, X0, top - h, X1 - X0, h, lk["panel_edge"], fill=lk["panel_fill"], lw=1.3, z=1,
        r=0.16)
    cx, cy = X0 + 0.5, top - 0.46
    ax.add_patch(Circle((cx, cy), 0.23, facecolor=tr, edgecolor="none", zorder=4))
    ax.text(cx, cy - 0.01, str(number), ha="center", va="center", fontsize=14,
            fontweight="bold", color=ink_for(tr), zorder=5)
    ax.text(X0 + 0.92, cy, title, ha="left", va="center", fontsize=16, fontweight="bold",
            color=theme.ink, zorder=4)
    if sub:
        ax.text(X0 + 0.92, cy - 0.4, sub, ha="left", va="center", fontsize=12,
                color=theme.secondary, zorder=4)


def _pill(ax, x: float, y: float, w: float, h: float, fill: str, edge: str = "none",
          lw: float = 1.2, z: int = 3) -> None:
    box(ax, x, y - h / 2, w, h, edge, fill=fill, lw=lw, z=z, r=h / 2)


def _down(ax, theme: Theme, y0: float, y1: float, x: float = (X0 + X1) / 2) -> None:
    arrow(ax, x, y0, x, y1, theme.ink, lw=1.8)


def _robot(ax, cx: float, cy: float, s: float, edge: str, fill: str) -> None:
    """A small robot head (the model), drawn from primitives."""
    from matplotlib.patches import Circle

    lw = 1.7
    box(ax, cx - 0.5 * s, cy - 0.4 * s, s, 0.72 * s, edge, fill=fill, lw=lw, z=6,
        r=0.16 * s)
    for dx in (-0.2, 0.2):
        ax.add_patch(Circle((cx + dx * s, cy - 0.02 * s), 0.085 * s, facecolor=edge,
                            edgecolor="none", zorder=7))
    ax.plot([cx - 0.14 * s, cx + 0.14 * s], [cy - 0.22 * s] * 2, color=edge, lw=lw,
            solid_capstyle="round", zorder=7)
    ax.plot([cx, cx], [cy + 0.32 * s, cy + 0.5 * s], color=edge, lw=lw, zorder=6)
    ax.add_patch(Circle((cx, cy + 0.54 * s), 0.07 * s, facecolor=edge, edgecolor="none",
                        zorder=7))
    for side in (-1, 1):
        ax.add_patch(Rectangle((cx + side * 0.5 * s - (0.1 * s if side < 0 else 0),
                                cy - 0.17 * s), 0.1 * s, 0.26 * s, facecolor=edge,
                               edgecolor="none", zorder=6))


def _gear(ax, cx: float, cy: float, s: float, edge: str, fill: str) -> None:
    """A small gear (the environment), drawn from primitives."""
    import math

    from matplotlib.patches import Circle, Polygon

    ro, ri, teeth = 0.5 * s, 0.37 * s, 8
    pts = []
    for k in range(teeth):
        a = 2 * math.pi * k / teeth
        for da, rr in ((-0.3, ri), (-0.17, ro), (0.17, ro), (0.3, ri)):
            pts.append((cx + rr * math.cos(a + da), cy + rr * math.sin(a + da)))
    ax.add_patch(Polygon(pts, closed=True, facecolor=fill, edgecolor=edge, lw=1.7,
                         joinstyle="round", zorder=6))
    ax.add_patch(Circle((cx, cy), 0.15 * s, facecolor=fill, edgecolor=edge, lw=1.7,
                        zorder=7))


def _tick(ax, x: float, y: float, s: float, colour: str) -> None:
    ax.plot([x - 0.5 * s, x - 0.12 * s, x + 0.5 * s], [y + 0.02 * s, y - 0.36 * s,
            y + 0.42 * s], color=colour, lw=2.6, solid_capstyle="round",
            solid_joinstyle="round", zorder=6)


def _cross(ax, x: float, y: float, s: float, colour: str) -> None:
    for d in (1, -1):
        ax.plot([x - 0.4 * s, x + 0.4 * s], [y - 0.4 * s * d, y + 0.4 * s * d],
                color=colour, lw=2.6, solid_capstyle="round", zorder=6)


CHIP_H, CHIP_PAD, CHIP_GAP = 0.64, 0.13, 0.36  # chip height, inner pad, arrow gap
CHIP_TAG, CHIP_TEXT, CHIP_MONO = 9.5, 11.0, 10.0  # font sizes


def chip_rows(widths: list[float], room: float, gap: float) -> list[list[int]]:
    """Greedy rows of chips: as many as fit in ``room`` with ``gap`` between. Pure."""
    rows: list[list[int]] = [[]]
    used = 0.0
    for i, w in enumerate(widths):
        need = w if not rows[-1] else used + gap + w
        if rows[-1] and need > room:
            rows.append([i])
            used = w
        else:
            rows[-1].append(i)
            used = need
    return rows


def _chips(fig, ax, theme: Theme, chips: list[Chip], x: float, top: float,
           room: float, end_words: str) -> float:
    """§1's episode as chips in rows, arrows between them, a bent arrow from each row's
    end to the next row's start; ``end_words`` after the last. Returns the y under them."""
    lk = LOOK[theme.name]
    fill = {"model": lk["model_fill"], "env": lk["env_fill"], "given": lk["given_fill"]}
    edge = {"model": lk["model_edge"], "env": lk["env_edge"], "given": lk["given_edge"]}
    widths = [2 * CHIP_PAD + max(
        _measure(fig, ax, c.tag, CHIP_TAG),
        _measure(fig, ax, c.text, CHIP_MONO if c.mono else CHIP_TEXT, mono=c.mono))
        for c in chips]
    end_w = 0.5 + _measure(fig, ax, end_words, CHIP_TAG + 1, italic=True)
    rows = chip_rows(widths[:-1] + [widths[-1] + CHIP_GAP + end_w], room, CHIP_GAP)
    row_gap = 0.38
    y = top
    prev_end = None
    for row in rows:
        xx = x
        for j, i in enumerate(row):
            c, w = chips[i], widths[i]
            if j:
                arrow(ax, xx - CHIP_GAP + 0.06, y - CHIP_H / 2, xx - 0.06, y - CHIP_H / 2,
                      theme.ink, lw=1.4)
            elif prev_end is not None:  # from the last row's end to this row's start
                px, py = prev_end
                mid = py - row_gap / 2
                ax.plot([px, px, xx + w / 2], [py, mid, mid], color=theme.ink, lw=1.4,
                        zorder=2, solid_joinstyle="miter")
                arrow(ax, xx + w / 2, mid, xx + w / 2, y + 0.03, theme.ink, lw=1.4)
            box(ax, xx, y - CHIP_H, w, CHIP_H, edge[c.side], fill=fill[c.side],
                lw=1.6 if c.side == "model" else 1.3, dashed=c.side == "given", z=3,
                r=0.1)
            ax.text(xx + CHIP_PAD, y - 0.19, c.tag, ha="left", va="center",
                    fontsize=CHIP_TAG, color=theme.secondary, zorder=5)
            ax.text(xx + CHIP_PAD, y - 0.45, c.text, ha="left", va="center",
                    fontsize=CHIP_MONO if c.mono else CHIP_TEXT,
                    family=MONO if c.mono else None, color=theme.ink, zorder=5)
            xx += w + CHIP_GAP
            prev_end = (xx - CHIP_GAP - w / 2, y - CHIP_H)
        if row[-1] == len(chips) - 1:
            ex = xx - CHIP_GAP
            arrow(ax, ex + 0.06, y - CHIP_H / 2, ex + 0.4, y - CHIP_H / 2, theme.muted,
                  lw=1.4)
            ax.text(ex + 0.48, y - CHIP_H / 2, end_words, ha="left", va="center",
                    fontsize=CHIP_TAG + 1, fontstyle="italic", color=theme.secondary)
        y -= CHIP_H + row_gap
    return y + row_gap


def _actor(ax, theme: Theme, x: float, top: float, w: float, h: float, who: str,
           name: str, lines: list[str]) -> None:
    lk = LOOK[theme.name]
    fill, edge = lk[f"{who}_fill"], lk[f"{who}_edge"]
    box(ax, x, top - h, w, h, edge, fill=fill, lw=2.0, z=3, r=0.14)
    (_robot if who == "model" else _gear)(ax, x + 0.55, top - h / 2, 0.6, edge, fill)
    ax.text(x + 1.05, top - 0.3, name, ha="left", va="center", fontsize=14,
            fontweight="bold", color=theme.ink, zorder=5)
    for i, line in enumerate(lines):
        ax.text(x + 1.05, top - 0.62 - 0.26 * i, line, ha="left", va="center",
                fontsize=11, color=theme.secondary, zorder=5)


def figure_rollout_loop(theme: Theme, r: Rollout | None = None,
                        out: Path | None = None) -> Path:
    """One episode in three numbered stages: sample a task, run the episode (the model
    and the environment in a loop, §1's episode as chips), check the final outcome."""
    check_palette(theme)
    r = r or read_rollout()
    lk, ink, sec = LOOK[theme.name], theme.ink, theme.secondary
    W, TOP = X1 + X0, 12.0
    fig, ax = canvas(W, TOP)
    y = header(ax, X0, TOP - 0.2, loop_title(r), None, theme, W - 0.4)

    # 1: sample a task, its parts beside it
    top, h = y - 0.15, 1.25
    _panel(ax, theme, top, h, 1, "Sample a task", "a request, a workspace, a hidden goal")
    nx = 5.2
    box(ax, nx, top - h + 0.15, X1 - 0.15 - nx, h - 0.3, "none", fill=lk["note_fill"],
        z=2, r=0.1)
    for i, (label, words) in enumerate((
            ("Request:", f"“{request_of(r.fe.prompt)}”"),
            ("Workspace:", workspace_words()),
            ("Hidden goal:", f"{goal_words(r)}, held back for the checker"))):
        yy = top - 0.36 - 0.27 * i
        ax.text(nx + 0.2, yy, "•", ha="left", va="center", fontsize=11, color=sec, zorder=4)
        _runs(fig, ax, nx + 0.42, yy, [(label, True), (words, False)], 11, ink, z=4)
    y = top - h

    # 2: run one episode: the loop, then §1's episode as chips
    _down(ax, theme, y - 0.04, y - 0.32)
    top = y - 0.36
    tag = LOOP_TAG.format(turns=r.n.max_turns)
    tw = _measure(fig, ax, tag, 11.5) + 0.5
    _pill(ax, X1 - 0.25 - tw, top - 0.46, tw, 0.44, lk["note_fill"])
    ax.text(X1 - 0.25 - tw / 2, top - 0.46, tag, ha="center", va="center", fontsize=11.5,
            color=ink, zorder=4)
    a_top, a_h, aw = top - 0.85, 1.05, 4.3
    mx, ex = 1.25, X1 - 1.05 - aw
    _actor(ax, theme, mx, a_top, aw, a_h, "model", "Model",
           ["writes the next turn: a tool call,", "a question, or a final message"])
    _actor(ax, theme, ex, a_top, aw, a_h, "env", "Environment",
           ["runs the tool on the workspace,", "or the simulated user replies"])
    ay = a_top - a_h / 2
    arrow(ax, mx + aw + 0.08, ay, ex - 0.08, ay, ink, lw=2.0)
    ax.text((mx + aw + ex) / 2, ay + 0.2, "call or question", ha="center", va="center",
            fontsize=10, color=sec)
    ly, lx0, lx1 = a_top - a_h - 0.38, X0 + 0.45, X1 - 0.45
    ax.plot([ex + aw, lx1, lx1, lx0, lx0], [ay, ay, ly, ly, ay], color=ink, lw=2.0,
            zorder=2, solid_joinstyle="round")
    arrow(ax, lx0, ay, mx - 0.04, ay, ink, lw=2.0)
    cw = _measure(fig, ax, LOOP_CONTEXT, 11.5) + 0.6
    _pill(ax, (X0 + X1 - cw) / 2, ly, cw, 0.46, lk["note_fill"], z=3)
    ax.text((X0 + X1) / 2, ly, LOOP_CONTEXT, ha="center", va="center", fontsize=11.5,
            color=ink, zorder=4)
    et = ly - 0.46
    _runs(fig, ax, X0 + 0.45, et, [("Example:", True), ("§1's episode, turn by turn", False)],
          12, ink)
    bottom = _chips(fig, ax, theme, episode_chips(r), X0 + 0.45, et - 0.26,
                    X1 - X0 - 0.9, "episode ends")
    h = top - bottom + 0.25
    _panel(ax, theme, top, h, 2, "Run one episode", None)
    y = top - h

    # 3: check the final outcome
    _down(ax, theme, y - 0.04, y - 0.32)
    top, h = y - 0.36, 1.35
    _panel(ax, theme, top, h, 3, "Check the final outcome",
           "Compare the final workspace with the hidden goal")
    ax.text(X0 + 0.92, top - 1.1, outcome_words(r), ha="left", va="center", fontsize=11,
            fontstyle="italic", color=sec, zorder=4)
    px = X1 - 0.3
    for draw, words in ((_cross, "Failure: 0"), (_tick, "Success: 1")):
        pw = _measure(fig, ax, words, 13, bold=True) + 0.95
        px -= pw
        _pill(ax, px, top - h / 2, pw, 0.56, lk["note_fill"], edge=sec, lw=1.3)
        draw(ax, px + 0.36, top - h / 2, 0.24, ink)
        ax.text(px + 0.64, top - h / 2, words, ha="left", va="center", fontsize=13,
                fontweight="bold", color=ink, zorder=5)
        px -= 0.3
    y = top - h

    _down(ax, theme, y - 0.04, y - 0.32)
    ax.text((X0 + X1) / 2, y - 0.52, loop_next(r), ha="center", va="center", fontsize=12,
            fontstyle="italic", color=sec)

    bottom = y - 0.7
    ax.set_ylim(bottom, TOP)
    fig.set_size_inches(W, TOP - bottom)
    return save_both(fig, "rollout-loop", theme, out)


def strip_widths(tokens: list[int], total: float) -> list[float]:
    """Segment widths for a token strip, the square root of each count scaled to
    ``total``: every segment readable, longer ones still longer. Pure."""
    roots = [t ** 0.5 for t in tokens]
    return [total * x / sum(roots) for x in roots]


def figure_grpo_step(theme: Theme, r: Rollout | None = None,
                     out: Path | None = None) -> Path:
    """A step's episodes become one update: the banner (tasks x episodes), one group's
    rewards and advantages, §1's episode's tokens with its advantage on the model's, the
    updated adapter."""
    from .plotting import ink_for

    check_palette(theme)
    r = r or read_rollout()
    n, g, ep = r.n, r.group, r.fe.ep
    lk, ink, sec = LOOK[theme.name], theme.ink, theme.secondary
    tr, sand, sand_edge = TRAINED[theme.name], SAND[theme.name], SAND_EDGE[theme.name]
    W, TOP = X1 + X0, 12.0
    fig, ax = canvas(W, TOP)
    y = header(ax, X0, TOP - 0.2, step_title(r), None, theme, W - 0.4)
    mid = (X0 + X1) / 2

    # the banner
    by = y - 0.55
    parts = [(str(n.tasks), True), ("tasks", False), ("×", False), (str(n.group), True),
             ("episodes", False), ("=", False), (str(n.episodes), True),
             ("episodes per update", False)]
    bw = sum(_measure(fig, ax, t, 18, bold=b) for t, b in parts) + 0.07 * len(parts) + 1.0
    _pill(ax, mid - bw / 2, by, bw, 0.68, lk["model_fill"])
    _runs(fig, ax, mid, by, parts, 18, ink, center=True)
    ax.text(mid, by - 0.62, "all played by the same model before it changes", ha="center",
            va="center", fontsize=12.5, fontstyle="italic", color=sec)
    y = by - 0.8

    # 1: one group's rewards and advantages
    _down(ax, theme, y - 0.04, y - 0.32)
    top, h = y - 0.36, 2.6
    _panel(ax, theme, top, h, 1, "Compare each reward with its group",
           "advantage = (reward − the group's mean) / the group's spread")
    ax.text(X0 + 0.92, top - 1.18, f"§1's task, its {n.group} episodes ({r.run}, step "
            f"{g.step})", ha="left", va="center", fontsize=11, fontstyle="italic",
            color=sec, zorder=4)
    cx0, cw = X0 + 2.45, 1.02
    head_y, rew_y, adv_y = top - 1.6, top - 1.94, top - 2.28
    for label, yy in (("episode", head_y), ("reward", rew_y), ("advantage", adv_y)):
        ax.text(cx0 - 0.2, yy, label, ha="right", va="center", fontsize=11.5,
                color=sec if label == "episode" else ink, zorder=4)
    k = r.mine
    box(ax, cx0 + k * cw + 0.06, adv_y - 0.24, cw - 0.12, head_y - adv_y + 0.48,
        lk["model_edge"], fill=lk["model_fill"], lw=1.8, z=2, r=0.1)
    for j in range(n.group):
        cx = cx0 + (j + 0.5) * cw
        ax.text(cx, head_y, str(j + 1) + (" (§1's)" if j == k else ""), ha="center",
                va="center", fontsize=10.5, color=sec, zorder=4)
        ax.text(cx, rew_y, reward_word(g.rewards[j]), ha="center", va="center",
                fontsize=14, fontweight="bold", color=ink, zorder=4)
        ax.text(cx, adv_y, signed(g.advantages[j]), ha="center", va="center", fontsize=13,
                fontweight="bold" if j == k else "normal", color=ink, zorder=4)
    ax.text(cx0 + n.group * cw + 0.3, rew_y, f"mean {g.mean:g}", ha="left", va="center",
            fontsize=11, color=sec, zorder=4)
    y = top - h

    # 2: §1's episode as tokens, the advantage on the model's
    _down(ax, theme, y - 0.04, y - 0.32)
    top, h = y - 0.36, 3.05
    mine_adv = signed(g.advantages[k])
    _panel(ax, theme, top, h, 2, "Put the advantage on the model's tokens",
           f"§1's episode, its segments in order (widths not to scale): every model token "
           f"gets {mine_adv}")
    sx0, sx1 = X0 + 0.45, X1 - 0.45
    sy, sh = top - 1.5, 0.78
    xx = sx0
    for s, w_ in zip(ep.segments, strip_widths([s.tokens for s in ep.segments], sx1 - sx0),
                     strict=True):
        trained = s.mark == "trained"
        fill = tr if trained else sand
        ax.add_patch(Rectangle((xx, sy - sh / 2), w_, sh, facecolor=fill,
                               edgecolor=lk["panel_fill"], lw=2.0, zorder=3))
        t_ink = ink_for(fill)
        if trained:
            ax.text(xx + w_ / 2, sy + 0.15, STRIP_LABEL[s.role], ha="center", va="center",
                    fontsize=9.5, color=t_ink, zorder=5)
            ax.text(xx + w_ / 2, sy - 0.15, mine_adv, ha="center", va="center",
                    fontsize=12.5, fontweight="bold", color=t_ink, zorder=5)
        else:
            ax.text(xx + w_ / 2, sy, STRIP_LABEL[s.role], ha="center", va="center",
                    fontsize=10, color=t_ink, linespacing=1.1, zorder=5)
        xx += w_
    ky = sy - sh / 2 - 0.32
    kx = sx0
    for label, fill in (("model tokens: trained", tr),
                        ("context: not trained", sand)):
        ax.add_patch(Rectangle((kx, ky - 0.1), 0.36, 0.2, facecolor=fill,
                               edgecolor=sand_edge if fill == sand else fill, lw=0.8,
                               zorder=3))
        t = ax.text(kx + 0.48, ky, label, ha="left", va="center", fontsize=11, color=sec,
                    zorder=4)
        kx += 0.48 + text_width(fig, t) + 0.55
    others = sorted({signed(a) for j, a in enumerate(g.advantages) if j != k})
    rest = (f"the group's other {n.group - 1} episodes: the same, with "
            + (f"{others[0]} on their model tokens" if len(others) == 1
               else "their own advantages"))
    ax.text(sx1, ky, rest, ha="right", va="center", fontsize=11,
            fontstyle="italic", color=sec, zorder=4)
    ly = top - h + 0.42
    lw_ = _measure(fig, ax, STEP_LINE, 13, bold=True) + 0.8
    _pill(ax, mid - lw_ / 2, ly, lw_, 0.5, lk["model_fill"])
    ax.text(mid, ly, STEP_LINE, ha="center", va="center", fontsize=13, fontweight="bold",
            color=ink, zorder=4)
    y = top - h

    # the closing bar: the update
    _down(ax, theme, y - 0.04, y - 0.32)
    top, h = y - 0.36, 0.72
    box(ax, X0, top - h, X1 - X0, h, "none", fill=tr, z=2, r=0.14)
    b_ink, cy = ink_for(tr), top - h / 2
    w0 = _measure(fig, ax, STEP_BAR[0], 17, bold=True)
    w1 = _measure(fig, ax, STEP_BAR[1], 17, bold=True)
    aw = 0.55
    x = mid - (w0 + w1 + aw + 0.36) / 2
    ax.text(x, cy, STEP_BAR[0], ha="left", va="center", fontsize=17, fontweight="bold",
            color=b_ink, zorder=4)
    x += w0 + 0.18
    arrow(ax, x, cy, x + aw, cy, b_ink, lw=2.2)
    ax.text(x + aw + 0.18, cy, STEP_BAR[1], ha="left", va="center", fontsize=17,
            fontweight="bold", color=b_ink, zorder=4)

    bottom = top - h - 0.15
    ax.set_ylim(bottom, TOP)
    fig.set_size_inches(W, TOP - bottom)
    return save_both(fig, "grpo-step", theme, out)


# --------------------------------------------------------------------------
# F2: start states, three real training episodes (the main RL run's record; tokenizer only)
# --------------------------------------------------------------------------

# The main RL run, seed 1: its record keeps every training episode's segments. The figure
# picks one episode per start by SHAPES_RULE (pick_shapes) and draws it from its
# episode-view captures (cut and --full), checked against the record.
SHAPES_RUN = (ROOT / "runs" / "2026-12-12-post11-seed1-rl" / "outputs" / "epgrpo"
              / "rl-seed1")
SHAPES_KIND = "F1 rename"  # one kind for all three columns, so only the start differs
SHAPES_MIXED = (2, 6)  # a mixed group: this many of its tries (inclusive) succeeded
SHAPES_STARTS = ("R", "L", "X")
SHAPES_RULE = ("For each start, the first {kind} group in run order (step, then order "
               "within the step) in which {lo} to {hi} of its {g} tries succeeded; in it, "
               "the successful try with the lowest sample index.")
SHAPES_TITLE = "Training starts some episodes partway in; test always starts from the request"
SHAPES_HEADING = {"R": "From the request (R)", "L": "After the look-up (L)",
                  "X": "After the failure (X)"}
SHAPES_WHERE = {"R": "every test episode starts here", "L": "training only",
                "X": "training only"}
SHAPES_PLACE = {"R": "from the request", "L": "after the look-up", "X": "after the failure"}
SHAPES_GIVEN = "given by the script, not trained"
SHAPES_GO = "the model starts here"
SHAPES_MAX_LINES = 10  # a card's text lines; a longer message would need a cut rule


@dataclass(frozen=True)
class ShapePick:
    start: str
    step: int
    task: str
    sample: int
    wins: int  # tries in its group that succeeded
    size: int  # tries in its group
    order: int  # the group's place in the run (1-based, run order)
    groups: int  # the run's groups


def run_groups(rows: list[dict]) -> list[list[dict]]:
    """The run's groups in run order: runs of consecutive rows sharing (step, task, start).
    Refuses rows out of step order, a group split in two, or a group whose samples are not
    0 to its size - 1. Pure."""
    out: list[tuple[tuple, list[dict]]] = []
    seen: set[tuple] = set()
    last = None
    for r in rows:
        if last is not None and r["step"] < last:
            raise CaptureError("episodes.jsonl: rows out of step order")
        last = r["step"]
        key = (r["step"], r["id"], r["start"])
        if out and out[-1][0] == key:
            out[-1][1].append(r)
            continue
        if key in seen:
            raise CaptureError(f"episodes.jsonl: group {key} is split")
        seen.add(key)
        out.append((key, [r]))
    for key, g in out:
        if sorted(r["sample"] for r in g) != list(range(len(g))):
            raise CaptureError(f"episodes.jsonl: group {key}'s samples are not 0-{len(g) - 1}")
    return [g for _, g in out]


def pick_shapes(rows: list[dict], kind: str = SHAPES_KIND,
                mixed: tuple[int, int] = SHAPES_MIXED,
                starts: tuple[str, ...] = SHAPES_STARTS) -> dict[str, ShapePick]:
    """SHAPES_RULE: per start, the first group of ``kind`` in run order with ``mixed``
    successes (inclusive), and in it the successful try with the lowest sample index.
    Refuses a reward other than 0 or 1. Pure."""
    groups = run_groups(rows)
    out: dict[str, ShapePick] = {}
    for i, g in enumerate(groups, 1):
        s = g[0]["start"]
        if s not in starts or s in out or g[0]["kind"] != kind:
            continue
        if any(r["reward"] not in (0, 1) for r in g):
            raise CaptureError(f"episodes.jsonl: {g[0]['id']}'s rewards are not 0 or 1")
        wins = sum(r["reward"] == 1 for r in g)
        if not mixed[0] <= wins <= mixed[1]:
            continue
        first = min((r for r in g if r["reward"] == 1), key=lambda r: r["sample"])
        out[s] = ShapePick(s, first["step"], first["id"], first["sample"], wins, len(g), i,
                           len(groups))
    missing = [s for s in starts if s not in out]
    if missing:
        raise CaptureError(f"episodes.jsonl: no mixed {kind} group from {missing}")
    return {s: out[s] for s in starts}


def shapes_rule(picks: dict[str, ShapePick], kind: str = SHAPES_KIND,
                mixed: tuple[int, int] = SHAPES_MIXED) -> str:
    """Pure."""
    sizes = {p.size for p in picks.values()}
    if len(sizes) != 1:
        raise CaptureError(f"episode shapes: groups of {sorted(sizes)} tries")
    return SHAPES_RULE.format(kind=kind, lo=mixed[0], hi=mixed[1], g=sizes.pop())


@dataclass(frozen=True)
class ShapeColumn:
    pick: ShapePick
    fe: FullEpisode
    rule: tuple[str, ...]  # the run's word per turn written (given or the model's)
    seed: int
    cut: str  # the captures' names, as the alt capture lists them
    full: str

    @property
    def own(self) -> int:
        """The model's first segment (0-based): every segment before it is the prompt or
        given."""
        return next(i for i, s in enumerate(self.fe.ep.segments) if s.role == "assistant")


def episode_task(text: str) -> str:
    """The task id an ``episode-view`` capture's Episode section names. Pure."""
    m = re.search(r"^Episode (\S+) \(", text, re.M)
    if not m:
        raise CaptureError("episode-view: no Episode title")
    return m.group(1)


def shape_column(pick: ShapePick, row: dict, full: str, cut: str, names: tuple[str, str]
                 ) -> ShapeColumn:
    """One column: the uncut capture checked against the cut one (load_full_episode), then
    against the run's record (``row``): the same task, start and kind, a success, every
    segment's role and tokens; the turns before the model's first are the record's
    prefilled turns, each a given call and its result (a search first; after the failure,
    the last result an error). Pure."""
    where = names[1]
    fe = load_full_episode(full, cut, where)
    ep = fe.ep
    if episode_task(full) != pick.task or ep.start[:1] != pick.start:
        raise CaptureError(f"{where}: not {pick.task} from {pick.start}")
    if ep.kind != row["kind"] or not ep.success or row["reward"] != 1:
        raise CaptureError(f"{where}: not a successful {row['kind']} episode")
    if [(s.role, s.tokens) for s in ep.segments] != [tuple(x) for x in row["seg"]]:
        raise CaptureError(f"{where}: its segments are not the run record's")
    segs = ep.segments
    own = next((i for i, s in enumerate(segs) if s.role == "assistant"), None)
    if own is None:
        raise CaptureError(f"{where}: no turn the model wrote")
    given = segs[1:own]
    if [s.role for s in given] != ["prefill", "tool"] * row["prefilled_turns"]:
        raise CaptureError(f"{where}: the turns before the model's are not "
                           f"{row['prefilled_turns']} given calls and results")
    if any(s.role == "prefill" for s in segs[own:]):
        raise CaptureError(f"{where}: a given turn after the model's first")
    want = {"R": 0, "L": 1, "X": 2}[pick.start]
    if row["prefilled_turns"] != want:
        raise CaptureError(f"{where}: {row['prefilled_turns']} given turns from {pick.start}")
    if given and not re.match(r'<tool_call> \{"name": "search_\w+"', given[0].text):
        raise CaptureError(f"{where}: the first given call is not a search")
    if pick.start == "X" and '"error"' not in given[-1].text:
        raise CaptureError(f"{where}: the last given result is not the failure")
    wrote = [s for s in segs if s.role in ("prefill", "assistant")]
    if len(row["rule"]) != len(wrote):
        raise CaptureError(f"{where}: the record's turn words don't match its turns")
    return ShapeColumn(pick, fe, tuple(row["rule"]), row["seed"], names[1], names[0])


def shape_card_label(s: Segment, rule: str | None) -> str:
    """A card's label: the prompt, a call by its tool's verb, the run's own word for a
    turn that is not a call (a question, the final message), the tool's result or error,
    the user's reply. Pure."""
    if s.role in ("prefill", "assistant"):
        if rule == "call":
            m = re.match(r'<tool_call> \{"name": "([a-z]+)_\w+"', s.text)
            if not m:
                raise CaptureError(f"episode shapes: a call that is not one: {s.text[:40]!r}")
            return f"the {m.group(1)} call"
        if rule in ("question", "final"):
            return {"question": "a question", "final": "the final message"}[rule]
        raise CaptureError(f"episode shapes: turn word {rule!r}")
    if s.role == "tool":
        return "the tool's error" if '"error"' in s.text else CARD_LABEL["tool"]
    return CARD_LABEL[s.role]


def shape_rows(col: ShapeColumn) -> list[tuple[str, Segment]]:
    """(card label, segment) per message, in order. Pure."""
    words = iter(col.rule)
    return [(shape_card_label(s, next(words) if s.role in ("prefill", "assistant")
                              else None), s) for s in col.fe.ep.segments]


def shape_tally(ep: Episode) -> str:
    """Pure."""
    return f"{ep.trained} of {ep.total} tokens trained ({100 * ep.trained / ep.total:.1f}%)"


def shape_group(p: ShapePick) -> str:
    """Pure."""
    return f"its group: {p.wins} of {p.size} tries succeeded"


def shape_where(p: ShapePick) -> str:
    """Pure."""
    return f"step {p.step}, {p.task}, sample {p.sample}"


def shapes_subtitle(cols: list[ShapeColumn]) -> str:
    """Pure."""
    seeds = {c.seed for c in cols}
    kinds = {c.fe.ep.kind for c in cols}
    if len(seeds) != 1 or len(kinds) != 1:
        raise CaptureError("episode shapes: the columns are not one run's, one kind's")
    return (f"{number_word(len(cols)).capitalize()} real training episodes from the RL run "
            f"(seed {seeds.pop()}), the same kind of task: {FAMILY[kinds.pop()]}")


def shapes_caption(cols: list[ShapeColumn]) -> str:
    """Pure. Its claims checked: one episode per start, R, L and X in that order, one
    run's; the script's given turns are never trained (:func:`shape_chips` refuses a given
    turn marked trained)."""
    if tuple(c.pick.start for c in cols) != SHAPES_STARTS:
        raise CaptureError("episode shapes: not one episode per start, R, L, X")
    seeds = {c.seed for c in cols}
    if len(seeds) != 1:
        raise CaptureError("episode shapes: the episodes are not one run's")
    for c in cols:
        shape_chips(c)
    return (f"{number_word(len(cols)).capitalize()} real RL training episodes (seed "
            f"{seeds.pop()}), one per start. Test always starts from the request; training "
            "also starts some episodes after the look-up or after a failed call, with the "
            "script's turns as context the model isn't trained on.")


def shapes_alt(cols: list[ShapeColumn]) -> str:
    def cards(c):
        out = []
        for k, (lab, s) in enumerate(shape_rows(c), 1):
            what = ("the system message and "
                    f"{len(tool_names(c.fe.prompt))} tool signatures, then the request "
                    f"“{request_of(c.fe.prompt)}”" if s.role == "prompt"
                    else f"“{plain(s.text)}”")
            out.append(f"{k}. {lab}, {s.tokens} tokens, {s.mark}: {what}")
        return "; ".join(out)
    rules = join_names([f"in the {c.pick.start} row {shapes_starts_after(c)}" for c in cols])
    parts = []
    for c in cols:
        p = c.pick
        chips = ", ".join(f"{ch.text} ({ch.side})" for ch in shape_chips(c))
        parts.append(f"{SHAPES_HEADING[p.start]}: {SHAPES_ROW[p.start]}; "
                     f"{shape_group(p)}. Its chips: {chips}. The full transcript "
                     f"({shape_where(p)}; {shape_tally(c.fe.ep)}): {cards(c)}.")
    return (f"{SHAPES_TITLE}. {shapes_subtitle(cols)}, drawn as {number_word(len(cols))} rows "
            "of chips, one row per start, one chip per message in order, labelled by what "
            "it is (a call by its tool's name): slate, the model's own turns, which are "
            "trained; sand, context (the prompt, tool results, user replies); hatched sand, "
            "turns given by the script, not trained. Right of each row's heading, how many of "
            f"its group's tries succeeded. A rule labelled “{SHAPES_GO}” falls {rules}. The "
            f"episodes are chosen by a rule. {shapes_rule({c.pick.start: c.pick for c in cols})} "
            + " ".join(parts))


# RL's groups by start over the run (ep-report's Schedule): no longer drawn, but the alt
# capture keeps the post's receipt fig-shapes-groups under episode-shapes
@dataclass(frozen=True)
class StartShare:
    groups: dict[str, int]  # start -> RL's groups over the run, seeds pooled
    per_step: dict[str, tuple[int, int]]  # start -> lowest and highest share of a step
    n_seeds: int
    default_l: tuple[int, int]  # the schedule's L probability (X takes L's place)
    g: int = 0  # tries a group: RL's episodes over its groups, per seed and start


def parse_start_share(text: str) -> StartShare:
    s = "Schedule"
    lines = section(text, s)
    groups = {"L": 0, "X": 0, "R": 0}
    by = {}
    for r in table(lines, ["arm", "seed", "family", "L", "X", "R"], s):
        by.setdefault(r[0], []).append(r[1:])
        if r[0] == "RL":
            for k, v in zip("LXR", r[3:], strict=True):
                groups[k] += int(v)
    if by.get("control") != by.get("RL"):
        raise CaptureError(f"{s}: the control's groups are not RL's")
    seeds = {r[0] for r in by["RL"]}
    per = {}
    for r in table(lines, ["arm", "seed", "start", "per step", "overall"], s):
        if r[0] != "RL":
            continue
        m = re.fullmatch(r"(\d+)-(\d+)%", r[3])
        if not m:
            raise CaptureError(f"{s}: per step {r[3]!r}")
        lo, hi = per.get(r[2], (100, 0))
        per[r[2]] = (min(lo, int(m.group(1))), max(hi, int(m.group(2))))
    note = " ".join(lines)
    m = re.search(r"L with probability (\d+)/(\d+)", note)
    if not m:
        raise CaptureError(f"{s}: no L probability in the note")
    # the yield table's "all" rows count the same groups
    won = sum(int(r[5].split("/")[1]) for r in
              table(lines, ["seed", "start", "episodes", "wins", "distinct", "won grp",
                            "per task"], s) if r[1] == "all")
    if won != sum(groups.values()):
        raise CaptureError(f"{s}: {sum(groups.values())} groups, the yield table {won}")
    # a group's size: RL's episodes per (seed, start) over its groups, the same everywhere
    grp: dict[tuple[str, str], int] = {}
    for r in table(lines, ["arm", "seed", "family", "L", "X", "R"], s):
        if r[0] == "RL":
            for k, v in zip("LXR", r[3:], strict=True):
                grp[(r[1], k)] = grp.get((r[1], k), 0) + int(v)
    sizes = set()
    for r in table(lines, ["arm", "seed", "start", "episodes", "gen s/ep"], s):
        if r[0] == "RL":
            n_grp = grp.get((r[1], r[2]), 0)
            if not n_grp or int(r[3]) % n_grp:
                raise CaptureError(f"{s}: RL seed {r[1]} {r[2]}: {r[3]} episodes are not "
                                   f"whole groups of {n_grp}")
            sizes.add(int(r[3]) // n_grp)
    if len(sizes) != 1:
        raise CaptureError(f"{s}: RL's groups hold {sorted(sizes)} tries")
    return StartShare(groups, per, len(seeds), (int(m.group(1)), int(m.group(2))),
                      sizes.pop())


_RUN_ROWS: dict[Path, list[dict]] = {}


def run_rows(path: Path) -> list[dict]:
    """The run record's rows, each cut to what the figure reads (segments as their role
    and length); read once per path."""
    if path not in _RUN_ROWS:
        rows = []
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                rows.append({"step": r["step"], "id": r["id"], "start": r["start"],
                             "kind": r["kind"], "sample": r["sample"], "reward": r["reward"],
                             "prefilled_turns": r["prefilled_turns"], "rule": r["rule"],
                             "seed": r["run"]["seed"],
                             "seg": [(role, len(ids)) for role, ids in r["segments"]]})
        _RUN_ROWS[path] = rows
    return _RUN_ROWS[path]


def shapes_paths(p: ShapePick, run: Path = SHAPES_RUN, outputs: Path = OUTPUTS
                 ) -> tuple[Path, Path]:
    """(uncut, cut) capture: ``episode-view --file``'s names for the pick."""
    name = f"episode-view-{run.name}-{p.task}-{p.sample}"
    return outputs / f"{name}-full.txt", outputs / f"{name}.txt"


def read_shapes(run: Path = SHAPES_RUN, outputs: Path = OUTPUTS) -> list[ShapeColumn]:
    rows = run_rows(run / "episodes.jsonl")
    picks = pick_shapes(rows)
    cols = []
    for s, p in picks.items():
        full, cut = shapes_paths(p, run, outputs)
        for q in (full, cut):
            if not q.exists():
                raise CaptureError(
                    f"episode shapes: {_rel(q)} is missing (tinytools episode-view --file "
                    f"{_rel(run / 'episodes.jsonl')} --task {p.task} --sample {p.sample}"
                    f"{' --full' if q == full else ''})")
        row = next(r for r in rows if r["id"] == p.task and r["sample"] == p.sample
                   and r["start"] == s)
        cols.append(shape_column(p, row, full.read_text(), cut.read_text(),
                                 (full.name, cut.name)))
    return cols


SHAPES_ROW = {"R": "every test episode", "L": "training only", "X": "training only"}
SHAPES_SIDE_WORDS = {"model": "the model's turn (trained)",
                     "context": "context: prompt, results, replies",
                     "given": "given by the script (not trained)"}


@dataclass(frozen=True)
class ShapeChip:
    side: str  # "model", "context" or "given"
    text: str  # what the message is: its kind, or a call's tool name
    mono: bool  # a tool name, in the monospace font


def shape_chips(col: ShapeColumn) -> list[ShapeChip]:
    """One chip per message, in order: the model's calls by their tool's name, the
    script's given calls by their verb and "(given)", every other message by its kind
    (the run's own word for a turn that is not a call). Refuses a given turn that is not
    a call, or a mark that is not the role's. Pure."""
    words = iter(col.rule)
    out = []
    for s in col.fe.ep.segments:
        if s.role == "prompt":
            out.append(ShapeChip("context", "prompt", False))
        elif s.role in ("prefill", "assistant"):
            w = next(words)
            given = s.role == "prefill"
            if given != s.mark.startswith("given") or given == (s.mark == "trained"):
                raise CaptureError(f"episode shapes: a {s.role} turn marked {s.mark!r}")
            if w == "call":
                m = re.match(r'<tool_call> \{"name": "(\w+)"', s.text)
                if not m:
                    raise CaptureError(f"episode shapes: a call that is not one: "
                                       f"{s.text[:40]!r}")
                out.append(ShapeChip("given", f"{m.group(1).split('_')[0]} (given)", False)
                           if given else ShapeChip("model", m.group(1), True))
            elif w in ("question", "final") and not given:
                out.append(ShapeChip("model", w, False))
            else:
                raise CaptureError(f"episode shapes: a {s.role} turn {w!r}")
        elif s.role == "tool":
            out.append(ShapeChip("context", "error" if '"error"' in s.text else "result",
                                 False))
        elif s.role == "user":
            out.append(ShapeChip("context", "reply", False))
        else:
            raise CaptureError(f"episode shapes: a {s.role} message")
        if s.role in ("prompt", "tool", "user") and s.mark == "trained":
            raise CaptureError(f"episode shapes: a trained {s.role} message")
    return out


def shapes_starts_after(col: ShapeColumn) -> str:
    """Pure: where the model starts, in words: after the chip before its first turn."""
    return f"after the {shape_chips(col)[col.own - 1].text}"


SH_H, SH_PAD, SH_GAP, SH_ROWGAP = 0.46, 0.13, 0.36, 0.66  # chip height, pad, gaps (in)
SH_TEXT, SH_MONO = 11.5, 10.5  # chip font sizes


def figure_episode_shapes(theme: Theme, cols: list[ShapeColumn], out: Path | None = None
                          ) -> Path:
    """Three training episodes, one per start, each a row of chips (one per message, in
    rollout-loop's look: the model's turns slate, context sand, the script's given turns
    hatched sand), wrapped to the width; a rule where the model starts, the group's
    successes right of each row's heading."""
    check_palette(theme)
    ink, sec = theme.ink, theme.secondary
    lk = LOOK[theme.name]
    sand, sand_edge = SAND[theme.name], SAND_EDGE[theme.name]
    fill = {"model": lk["model_fill"], "context": lk["env_fill"], "given": sand}
    edge = {"model": lk["model_edge"], "context": lk["env_edge"], "given": sand_edge}
    W, TOP = 10.4, 12.0
    fig, ax = canvas(W, TOP)
    y = header(ax, 0.2, TOP - 0.2, SHAPES_TITLE, shapes_subtitle(cols), theme, W - 0.4)

    def chip(x, top, w, side, text="", mono=False):
        box(ax, x, top - SH_H, w, SH_H, edge[side], fill=fill[side],
            lw=1.6 if side == "model" else 1.2, z=3, r=0.08)
        if side == "given":
            ax.add_patch(Rectangle((x, top - SH_H), w, SH_H, facecolor="none",
                                   hatch="\\\\\\\\", edgecolor=sand_edge, lw=0, zorder=3.5))
        if text:
            ax.text(x + w / 2, top - SH_H / 2, text, ha="center", va="center",
                    fontsize=SH_MONO if mono else SH_TEXT, family=MONO if mono else None,
                    color=ink, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.08", facecolor=fill[side],
                              edgecolor="none") if side == "given" else None)

    # the key: one small chip per side
    y -= 0.2
    kx = 0.2
    for side in ("model", "context", "given"):
        chip(kx, y, 0.5, side)
        t = ax.text(kx + 0.62, y - SH_H / 2, SHAPES_SIDE_WORDS[side], ha="left",
                    va="center", fontsize=10.5, color=sec)
        kx += 0.62 + text_width(fig, t) + 0.38
    y -= SH_H + 0.3
    room = W - 0.4
    for c in cols:
        s = c.pick.start
        chips = shape_chips(c)
        y -= 0.12
        ax.plot([0.2, W - 0.2], [y + 0.12, y + 0.12], color=theme.grid, lw=0.8)
        ax.text(0.2, y - 0.16, f"{SHAPES_HEADING[s]}: {SHAPES_ROW[s]}", ha="left",
                va="center", fontsize=12.5, fontweight="bold", color=ink)
        ax.text(W - 0.2, y - 0.16, shape_group(c.pick), ha="right", va="center",
                fontsize=11.5, color=ink)
        y -= 0.42 + 0.3  # the heading, then room for the rule's label
        widths = [2 * SH_PAD + _measure(fig, ax, ch.text, SH_MONO if ch.mono else SH_TEXT,
                                        mono=ch.mono) for ch in chips]
        rows = chip_rows(widths, room, SH_GAP)
        prev_end = None
        for row in rows:
            xx = 0.2
            for j, i in enumerate(row):
                w = widths[i]
                if i == c.own:  # where the model starts: a rule before its first turn
                    rx = xx - (SH_GAP / 2 if j else 0.1)
                    ax.plot([rx, rx], [y + 0.12, y - SH_H - 0.06], color=ink, lw=2.4,
                            solid_capstyle="butt", zorder=6)
                    ax.text(rx + 0.06, y + 0.2, SHAPES_GO, ha="left", va="center",
                            fontsize=10.5, fontweight="bold", color=ink, zorder=6)
                elif j:
                    arrow(ax, xx - SH_GAP + 0.05, y - SH_H / 2, xx - 0.05, y - SH_H / 2,
                          theme.muted, lw=1.2)
                if not j and prev_end is not None:  # from the last row's end
                    px, py = prev_end
                    mid = py - 0.16
                    ax.plot([px, px, xx + w / 2], [py, mid, mid], color=theme.muted,
                            lw=1.2, zorder=2, solid_joinstyle="miter")
                    arrow(ax, xx + w / 2, mid, xx + w / 2, y + 0.02, theme.muted, lw=1.2)
                ch = chips[i]
                chip(xx, y, w, ch.side, ch.text, ch.mono)
                xx += w + SH_GAP
                prev_end = (xx - SH_GAP - w / 2, y - SH_H)
            y -= SH_H + SH_ROWGAP
        y += SH_ROWGAP - 0.3
    bottom = y + 0.1
    ax.set_ylim(bottom, TOP)
    fig.set_size_inches(W, TOP - bottom)
    return save_both(fig, "episode-shapes", theme, out)


# --------------------------------------------------------------------------
# F3: the task map (tasks --workflows, H1 as played from ep-report)
# --------------------------------------------------------------------------

LOOKUPS = ("search_documents", "search_contacts", "get_calendar_event")
ACTS = ("rename_document", "delete_document", "update_contact", "update_calendar_event",
        "create_calendar_event", "share_document")
OFFERED_ONLY = ("cancel_calendar_event",)
TOOL_WORDS = {"search_documents": "search\ndocuments", "search_contacts": "search\ncontacts",
              "get_calendar_event": "get\nevent", "rename_document": "rename\ndocument",
              "delete_document": "delete\ndocument", "update_contact": "update\ncontact",
              "update_calendar_event": "update\nevent",
              "create_calendar_event": "create\nevent", "share_document": "share\ndocument",
              "cancel_calendar_event": "cancel\nevent"}


@dataclass(frozen=True)
class TaskMap:
    chains: dict[str, tuple[str, ...]]  # kind -> calls (look-ups first, the act last)
    test: dict[str, int]
    injected: dict[str, int]
    new_names: dict[str, str]  # held-out kind -> its new dependency, as printed
    cancel_offered: int
    cancel_in_chain: int
    h1_played: bool  # H1's chain was replaced by ep-report's as-played chain

    def links(self, kind: str) -> list[tuple[str, str]]:
        c = self.chains[kind]
        return [(t, c[-1]) for t in c[:-1]]

    def trained_links(self) -> set[tuple[str, str]]:
        return {lk for k in TRAIN_KINDS for lk in self.links(k)}

    def new_links(self, kind: str) -> list[tuple[str, str]]:
        return [lk for lk in self.links(kind) if lk not in self.trained_links()]


def parse_task_map(tasks: str, report: str) -> TaskMap:
    w1 = "Workflows: tasks by family and split"
    rows = table(section(tasks, w1), ["kind", "test", "dev", "train", "train-sample"], w1)
    test = {r[0]: int(r[1]) for r in rows if r[0] != "total"}
    w2 = "What each kind asks for, and its oracle path"
    lines = section(tasks, w2)
    chains, cur = {}, None
    for line in lines:
        m = re.fullmatch(r"  (F\d(?: \w+)?|H\d)\s{2,}([a-z_]+(?: -> [a-z_]+)*)", line)
        if m:
            cur = m.group(1)
            chains[cur] = m.group(2).split(" -> ")
        elif cur and re.fullmatch(r"\s{13}-> [a-z_]+(?: -> [a-z_]+)*", line):
            chains[cur] += line.strip().removeprefix("-> ").split(" -> ")
        else:
            cur = None
    if set(chains) != set(TRAIN_KINDS) | set(HELD_OUT):
        raise CaptureError(f"{w2}: chains for {sorted(chains)}")
    # ep-report's chain note: H1 as played is H3's chain (ID-keyed, D26 (a))
    note = " ".join(x.strip() for x in section(report, "Schedule"))
    m = re.search(r"H1 \(([^)]*)\) is H3's chain, ([a-z_]+(?: \+ [a-z_]+)*) -> ([a-z_]+)",
                  note)
    if not m:
        raise CaptureError("ep-report Schedule: no H1 chain-as-played note")
    played = tuple(m.group(2).split(" + ")) + (m.group(3),)
    if set(played) != set(chains["H3"]) or played[-1] != chains["H3"][-1]:
        raise CaptureError(f"ep-report: H1 as played {played} is not H3's chain "
                           f"{chains['H3']}")
    chains["H1"] = list(played)
    for k, c in chains.items():
        if c[-1] not in ACTS or any(t not in LOOKUPS for t in c[:-1]):
            raise CaptureError(f"{w2}: {k}'s chain {c} is not look-ups then one act")
    w3 = "The injected failure (per task, from the task's seed)"
    inj = {}
    for r in table(section(tasks, w3), ["kind", "test", "dev", "train"], w3):
        if r[0] != "all":
            inj[r[0]] = int(r[1].split()[0])
    w4 = "Held-out chains and their dependencies (a build check)"
    names = {}
    for line in section(tasks, w4):
        nm = re.fullmatch(r"  (H\d)  new ([a-z]+ -> [a-z]+)(?:;.*)?", line)
        if nm:
            names[nm.group(1)] = nm.group(2)
    if set(names) != set(HELD_OUT):
        raise CaptureError(f"{w4}: new dependency names for {sorted(names)}")
    w5 = "Offered tools"
    offered = table(section(tasks, w5), ["split", "min", "max", "mean", "a distractor",
                                         "cancel offered"], w5)
    cancel = int(next(r[5] for r in offered if r[0] == "test"))
    in_chain = int(kv(section(tasks, w5), "cancel_calendar_event in a chain", w5))
    tm = TaskMap({k: tuple(v) for k, v in chains.items()}, test, inj, names, cancel,
                 in_chain, True)
    task_map_check(tm, report)
    return tm


def task_map_check(tm: TaskMap, report: str) -> None:
    """Every held-out call is made in some training chain and each held-out family has
    exactly one new link, as ep-report's chain table prints ("calls yes", "new deps 1")."""
    rows = table(section(report, "Schedule"),
                 ["trained", "held", "new chain", "calls", "new deps", "same as", "check"],
                 "ep-report chain checks")
    trained_calls = {t for k in TRAIN_KINDS for t in tm.chains[k]}
    for r in rows:
        h = r[1]
        calls_ok = set(tm.chains[h]) <= trained_calls
        if (r[3] == "yes") != calls_ok:
            raise CaptureError(f"task map: {h}'s calls disagree with ep-report")
        if len(tm.new_links(h)) != int(r[4]):
            raise CaptureError(f"task map: {h} has {len(tm.new_links(h))} new links, "
                               f"ep-report says {r[4]}")


def link_words(link: tuple[str, str]) -> str:
    """A link in the capture's words: search_documents -> share_document is
    "documents -> share". Pure."""
    a, b = link
    word = {"search_documents": "documents", "search_contacts": "contacts",
            "get_calendar_event": "event"}[a]
    return f"{word} -> {b.split('_')[0]}"


def task_map_title(tm: TaskMap) -> str:
    """Pure. The new links' names are the capture's ("new documents -> share")."""
    names = sorted({link_words(lk) for h in HELD_OUT for lk in tm.new_links(h)})
    for h in HELD_OUT:
        for lk in tm.new_links(h):
            if link_words(lk) != tm.new_names[h]:
                raise CaptureError(f"task map: {h}'s new link {link_words(lk)!r} is not the "
                                   f"capture's {tm.new_names[h]!r}")
    return (f"Every call is made in training; what's held out is {number_word(len(names))} "
            "new dependencies, " + " and ".join(names))


def task_map_row(kind: str) -> str:
    """A row's label: the printout's name (the post's tables), then the plain words. Pure."""
    return f"{kind}: {FAMILY[kind].replace(chr(10), ' ')}"


def task_map_subtitle(tm: TaskMap) -> str:
    return ("Columns: the tools, by the names the calls use. A dot: the kind's chain makes "
            "that call. A line joins each look-up to the call that needs its result: thin "
            "above the rule, where a training kind has the link; bold below it, where none "
            "does. A capsule around two look-ups: they don't depend on each other, so the "
            "script makes them in one turn. Right: test tasks of each kind.")


def task_map_alt(tm: TaskMap) -> str:
    parts = []
    for k in TRAIN_KINDS + HELD_OUT:
        new = tm.new_links(k) if k in HELD_OUT else []
        parts.append(f"{task_map_row(k)}: " + ", then ".join(tm.chains[k])
                     + f"; {tm.test[k]} test tasks"
                     + (f" (new: {', '.join(link_words(lk) for lk in new)})" if new else ""))
    return (task_map_title(tm) + ". " + task_map_subtitle(tm) + " A grid of task kinds by "
            "tools; training kinds above, held-out below. " + "; ".join(parts) + ".")


def tool_header(name: str) -> str:
    """A tool's name broken after an underscore into lines of at most 15 characters, the
    underscore kept, so the column reads as the call's name. Pure."""
    parts = name.split("_")
    lines, cur = [], ""
    for i, p in enumerate(parts):
        piece = p + ("_" if i < len(parts) - 1 else "")
        if cur and len(cur) + len(piece) > 15:
            lines.append(cur)
            cur = piece
        else:
            cur += piece
    lines.append(cur)
    return "\n".join(lines)


def figure_task_map(theme: Theme, tm: TaskMap, out: Path | None = None) -> Path:
    check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    cols = LOOKUPS + ACTS
    W = 14.2
    fig, ax = canvas(W, 10.0)
    y = header(ax, 0.2, 9.8, task_map_title(tm), task_map_subtitle(tm), theme, W - 0.4)
    x0, cw = 4.2, 1.02
    cx = {t: x0 + i * cw + (0.3 if t in ACTS else 0) for i, t in enumerate(cols)}
    ytop = y - 1.0
    for t in cols:
        ax.text(cx[t], ytop + 0.05, tool_header(t), ha="center", va="bottom", fontsize=7.8,
                family="DejaVu Sans Mono", color=sec, linespacing=1.15)
    ax.text((cx[LOOKUPS[0]] + cx[LOOKUPS[-1]]) / 2, ytop + 0.62, "look-ups", ha="center",
            fontsize=9.5, color=muted, fontweight="bold")
    ax.text((cx[ACTS[0]] + cx[ACTS[-1]]) / 2, ytop + 0.62, "state changes", ha="center",
            fontsize=9.5, color=muted, fontweight="bold")
    rx = cx[cols[-1]] + 0.95
    ax.text(rx, ytop + 0.05, "test\ntasks", ha="center", va="bottom", fontsize=8.8,
            color=sec, linespacing=1.1)
    yy = ytop - 0.3
    for block, kinds in (("trained", TRAIN_KINDS), ("held out (test only)", HELD_OUT)):
        ax.text(0.2, yy, block, ha="left", va="center", fontsize=10,
                fontweight="bold", color=muted)
        yy -= 0.45
        for k in kinds:
            label = _wrap_sans(task_map_row(k), x0 - 0.75, 9.5)
            for j, line in enumerate(label):
                ax.text(0.35 + (0 if j == 0 else 0.15), yy + 0.1 * (len(label) - 1)
                        - 0.2 * j, line, ha="left", va="center", fontsize=9.5, color=ink)
            ax.plot([cx[cols[0]] - 0.4, cx[cols[-1]] + 0.4], [yy, yy], color=theme.grid,
                    lw=0.8, zorder=0)
            c = tm.chains[k]
            new = set(tm.new_links(k)) if k in HELD_OUT else set()
            for t in cols:
                if t in c:
                    ax.plot(cx[t], yy, "o", ms=9, color=ink, zorder=4)
            for a, b in tm.links(k):
                bold = (a, b) in new
                bend = -0.2 if bold else 0.2
                xs = [cx[a], cx[a], cx[b], cx[b]]
                ys = [yy, yy + bend, yy + bend, yy]
                ax.plot(xs, ys, color=ink if bold else sec, lw=2.6 if bold else 1.0,
                        zorder=3, solid_capstyle="round")
                if bold:
                    ax.text((cx[a] + cx[b]) / 2, yy - 0.36, "new: " + link_words((a, b)),
                            ha="center", va="center", fontsize=9, color=ink,
                            fontweight="bold")
            looks = c[:-1]
            if len(looks) > 1:
                xa, xb = min(cx[t] for t in looks), max(cx[t] for t in looks)
                box(ax, xa - 0.17, yy - 0.12, xb - xa + 0.34, 0.24, muted, lw=1.0, z=5,
                    r=0.12)
            ax.text(rx, yy, f"{tm.test[k]}", ha="center", va="center", fontsize=9.5,
                    color=sec)
            yy -= 0.72 if k in HELD_OUT else 0.5
        if block == "trained":
            yy -= 0.05
            ax.plot([0.2, rx + 0.4], [yy + 0.22, yy + 0.22], color=theme.axis, lw=1.2)
    ax.set_ylim(yy + 0.3, 10.0)
    fig.set_size_inches(W, 10.0 - (yy + 0.3))
    return save_both(fig, "task-map", theme, out)


# --------------------------------------------------------------------------
# F4: the experiment's design (ep-report's Settings)
# --------------------------------------------------------------------------

def span(vals: tuple[int, ...]) -> str:
    lo, hi = min(vals), max(vals)
    return f"{lo}" if lo == hi else f"{lo}-{hi}"


def design_title(s: Settings) -> str:
    """Pure: the Settings parser refuses arms whose tries differ."""
    return (f"The three main methods get the same {s.e:,} tries; they differ in what they "
            "learn from")


def design_subtitle(s: Settings) -> str:
    return (f"Bar length: tries in the environment, per seed ({len(s.seeds)} seeds). Blue: "
            "tries sampled once from the model every arm starts from, before any arm "
            "trains, then filtered for SFT; the arm's colour: tries an arm trains on with GRPO, the RL method. "
            "Examples and optimiser steps differ slightly by seed; ranges cover all seeds.")


# the figure's two groups of rows, in order: the three main methods its title names, then
# the controls and the reference
DESIGN_GROUPS = (("main methods", ("rl", "success", "sftrl")),
                 ("controls and reference", ("control", "unfiltered", "oracle")))


def design_alt(s: Settings) -> str:
    r = span(s.rows["SFT-success"])
    P = PROSE_ARM
    return (design_title(s) + ". " + design_subtitle(s) + " The arms in two groups. Main "
            f"methods: {P['rl']}: {s.e:,} tries, GRPO on all of them ({s.rl_steps} optimiser "
            f"steps). {upfirst(P['success'])}: {s.e:,} sampled tries, successes kept, "
            f"{r} examples ({span(s.sft_steps['SFT-success'])} steps). {P['sftrl']}: "
            f"{s.e - s.half:,} sampled tries, successes kept for SFT ({span(s.rows_e2)} "
            f"examples), then {s.half:,} tries of GRPO ({span(s.steps_e2)} SFT steps, then "
            f"{s.half_steps} GRPO steps). Controls and reference: "
            f"{P['control'].capitalize()}: as {P['rl']}, rewards shuffled. {P['unfiltered']}: "
            f"{P['success']}'s tries, {span(s.rows['SFT-unfiltered'])} picked at random. "
            f"{P['oracle']}: no tries, the script's episodes, matched in number "
            f"({span(s.rows['oracle-SFT'])} examples), not counted.")


def figure_experiment_design(theme: Theme, s: Settings, out: Path | None = None) -> Path:
    from .plotting import ink_for

    pal = check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    W = 13.6
    fig, ax = canvas(W, 8.0)
    y = header(ax, 0.2, 7.8, design_title(s), design_subtitle(s), theme, W - 0.4)
    lx, bx, bw = 0.2, 3.05, 5.6
    scale = bw / s.e
    rows_s, steps_s = span(s.rows["SFT-success"]), span(s.sft_steps["SFT-success"])
    samp = pal["start"]
    lanes = [
        ("rl", [(s.e, pal["rl"], None, f"{s.e:,} tries")],
         "all tries -> GRPO", f"{s.rl_steps}"),
        ("control", [(s.e, pal["control"], "////", f"{s.e:,} tries")],
         "shuffled rewards -> GRPO", f"{s.rl_steps}"),
        ("sftrl", [(s.e - s.half, samp, None, f"the first {s.e - s.half:,} tries"),
                   (s.half, pal["sftrl"], None, f"{s.half:,} tries")],
         f"keep successes -> SFT ({span(s.rows_e2)} examples), then GRPO",
         f"{span(s.steps_e2)} SFT, then {s.half_steps} GRPO"),
        ("success", [(s.e, samp, None, f"{s.e:,} tries")],
         f"keep successes -> SFT ({rows_s} examples)", f"{steps_s}"),
        ("unfiltered", [(s.e, samp, "dashed",
                         f"{PROSE_ARM['success']}'s tries, picked at random")],
         f"random tries -> SFT ({span(s.rows['SFT-unfiltered'])} examples)",
         f"{span(s.sft_steps['SFT-unfiltered'])}"),
    ]
    lane = {ln[0]: ln[1:] for ln in lanes}
    if sorted(a for _, g in DESIGN_GROUPS for a in g) != sorted([*lane, "oracle"]):
        raise CaptureError("experiment-design: the groups are not every trained arm once")
    yy = y - 0.6
    ax.text(bx, yy + 0.36, "tries in the environment", ha="left", va="center", fontsize=9.5,
            color=muted)
    ax.text(bx + bw + 0.35, yy + 0.36, "what it learns from (optimiser steps)", ha="left",
            va="center", fontsize=9.5, color=muted)

    def name(arm, yc):  # the post's name; the printouts' are in the technical notes' table
        ax.text(lx, yc, PROSE_ARM[arm], ha="left", va="center", fontsize=11,
                fontweight="bold", color=text_colour(arm, pal))

    def group_head(text, yc):
        ax.text(lx, yc, text, ha="left", va="center", fontsize=9.5, fontweight="bold",
                color=sec)

    def lane_row(arm, segs, learn, steps):
        x = bx
        for n, fill, hatch, word in segs:
            w = n * scale
            if hatch == "dashed":
                ax.add_patch(Rectangle((x, yy - 0.17), w, 0.34, facecolor="none",
                                       edgecolor=fill, lw=1.4, ls=(0, (4, 3)), zorder=3))
                tcol = fill
            else:
                ax.add_patch(Rectangle((x, yy - 0.17), w, 0.34, facecolor=fill, hatch=hatch,
                                       edgecolor=fill, lw=0.8, alpha=0.9, zorder=3))
                tcol = ink_for(fill)
            if hatch == "////":
                ax.text(x + w / 2, yy, word, ha="center", va="center", fontsize=9.5,
                        color=ink_for(fill), zorder=5,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor=fill, edgecolor="none"))
            else:
                ax.text(x + w / 2, yy, word, ha="center", va="center", fontsize=9.5,
                        color=tcol, zorder=5)
            x += w
        ax.text(bx + bw + 0.35, yy + 0.1, learn, ha="left", va="center", fontsize=10,
                color=ink)
        ax.text(bx + bw + 0.35, yy - 0.15, f"{steps} steps", ha="left", va="center",
                fontsize=9, color=sec)

    def oracle_row():  # the scripted demonstrations: no tries
        ax.text(bx, yy, "no tries: the script's episodes, matched in number, not counted",
                ha="left", va="center", fontsize=9.5, color=sec, style="italic")
        ax.text(bx + bw + 0.35, yy + 0.1, f"free demonstrations -> SFT "
                f"({span(s.rows['oracle-SFT'])} examples)", ha="left", va="center",
                fontsize=10, color=ink)
        ax.text(bx + bw + 0.35, yy - 0.15, f"{span(s.sft_steps['oracle-SFT'])} steps",
                ha="left", va="center", fontsize=9, color=sec)

    # the main methods' heading shares the column heads' line; the second group starts
    # under a thin rule, its heading on a line of its own
    for gi, (gname, arms) in enumerate(DESIGN_GROUPS):
        if gi == 0:
            group_head(gname, yy + 0.36)
        else:
            yy += 0.78 - 0.5  # half a gap under the last row, then the rule
            ax.plot([lx, W - 0.3], [yy, yy], color=theme.axis, lw=1.0)
            group_head(gname, yy - 0.28)
            yy -= 0.28 + 0.48
        for arm in arms:
            name(arm, yy)
            if arm == "oracle":
                oracle_row()
            else:
                lane_row(arm, *lane[arm])
            yy -= 0.78
    yy += 0.78
    bottom = yy - 0.45
    ax.set_ylim(bottom, 8.0)
    fig.set_size_inches(W, 8.0 - bottom)
    return save_both(fig, "experiment-design", theme, out)


# --------------------------------------------------------------------------
# F5: the start's signal (Milestone 1's gate report)
# --------------------------------------------------------------------------

def gate_items(lines: list[str]) -> list[tuple[str, str, dict[str, str]]]:
    """The gate report's kv lines, top level with their indented sub-lines: (label,
    value, {sub label: value}); wrapped values joined. Pure."""
    out: list[tuple[str, str, dict[str, str]]] = []
    last = None
    for line in lines:
        if len(line) > 37 and line.startswith(" " * 37) and line[37] != " " and last:
            last[1].append(line[37:])
            continue
        if len(line) <= 37 or not line.startswith("  ") or line[36] != " ":
            last = None
            continue
        label, value = line[2:36].rstrip(), line[37:]
        if not label.strip():
            last = None
            continue
        if not label.startswith(" "):
            out.append((label, [value], {}))
            last = (label, out[-1][1])
        elif out:
            sub = [value]
            out[-1][2][label.strip()] = sub
            last = (label, sub)
    return [(lab, " ".join(v), {k: " ".join(x) for k, x in subs.items()})
            for lab, v, subs in out]


@dataclass(frozen=True)
class StartSignal:
    from_l: dict[str, tuple[int, int]]  # kind -> (mixed, tasks), the start, after the look-up
    from_r: dict[str, tuple[int, int]]  # kind -> (mixed, tasks), from the request
    pooled_l: tuple[int, int]
    pooled_r: tuple[int, int]
    cold_l: dict[str, tuple[int, int]]  # the cold model after the look-up (F5 only; not drawn)
    kind_line: tuple[int, int]  # G1.2's per-kind line (k of n)
    pooled_l_line: float  # G1.1, percent
    pooled_r_line: float  # G2.1, percent
    g1: str
    g2: str
    sha: str
    g: int  # tries a task (the gate's G)


GATE_KINDS = ("F1", "F2", "F3", "F4", "F5 ask", "F5 twin")
GATE_FAMILIES = ("F1", "F2", "F3", "F4", "F5")
# the gate report prints R by family (F5's two kinds pooled); the per-kind split is the
# capture the gate report read, from the run Milestone 1 resumed from (its episodes and
# this capture copied in, each sha256 recorded in milestone11-m1.json)
GATE_SPLIT_NAME = "m1/gates/gate-1.5B-warmup-firstmove-low-3-seed1-LXR.txt"
GATE_SPLIT = ROOT / "runs" / "2026-12-11-post11-milestone1-2" / "outputs" / GATE_SPLIT_NAME
M1_JSON = M1.parent / "milestone11-m1.json"
SPLIT_HEADERS = ["tasks", "eps", "success", "mixed", "greedy", "after a ?"]
SPLIT_SECTIONS = {"L": "Results per kind, after the look-up (L)",
                  "R": "Results per kind, from the request (R)"}


def start_sha(text: str) -> str:
    """The start's adapter sha256 (12 hex) the gate report's Inputs name. Pure."""
    ins = "Inputs"
    sha = re.search(r"sha256 ([0-9a-f]{12})",
                    kv_wrapped(section(text, ins), "start (WU4 seed 1, dose 3), L", ins))
    if not sha:
        raise CaptureError(f"{ins}: no start sha256")
    return sha.group(1)


def parse_gate_split(text: str) -> dict[str, dict[str, tuple[int, int]]]:
    """The gate capture's mixed tasks per kind, from L and from R (CUDA only). Pure."""
    if not re.search(r"^device\s+: cuda ", text, re.M):
        raise CaptureError("gate split: not the CUDA capture")
    out = {}
    for start, title in SPLIT_SECTIONS.items():
        rows = table(section(text, title), [f"from {start}"] + SPLIT_HEADERS, title)
        got = {r[0]: pct_of(r[4], f"{title}, {r[0]}") for r in rows if r[0] in GATE_KINDS}
        if tuple(got) != GATE_KINDS:
            raise CaptureError(f"{title}: kinds {list(got)}")
        out[start] = got
    return out


def parse_start_signal(text: str, split: str) -> StartSignal:
    """The gate report's readings, R's per-kind split from ``split`` (the gate capture the
    report read), each checked against the report. Pure."""
    g1s = "G1: signal from after the look-up (start, L and X)"
    items = {lab: (v, subs) for lab, v, subs in gate_items(section(text, g1s))}
    from_l, kind_line = {}, None
    for k in GATE_KINDS:
        v, subs = items[f"G1.2 {k} mixed from L"]
        line = re.fullmatch(r">= (\d+) of (\d+)", v)
        if not line:
            raise CaptureError(f"{g1s}: G1.2 {k}'s line {v!r}")
        kl = (int(line.group(1)), int(line.group(2)))
        if kind_line not in (None, kl):
            raise CaptureError(f"{g1s}: G1.2's line differs by kind")
        kind_line = kl
        from_l[k] = pct_of(subs["reading"], f"G1.2 {k}")
    v, subs = items["G1.1 pooled mixed from L"]
    pooled_l = pct_of(subs["reading"], "G1.1")
    if sum(a for a, _ in from_l.values()) != pooled_l[0] or \
            sum(b for _, b in from_l.values()) != pooled_l[1]:
        raise CaptureError(f"{g1s}: G1.2's kinds don't sum to G1.1")
    l_line = float(re.fullmatch(r">= (\d+)%", v).group(1))
    g1 = items["G1"][0].split(" (")[0]
    g2s = "G2: signal from the request (start, R)"
    items2 = {lab: (v, subs) for lab, v, subs in gate_items(section(text, g2s))}
    v, subs = items2["G2.1 pooled mixed from R"]
    pooled_r = pct_of(subs["reading"], "G2.1")
    r_line = float(re.fullmatch(r">= (\d+)%", v).group(1))
    fam = re.fullmatch(r"\d+ of \d+ \((.+)\)", items2["G2.2 families mixed from R"][1]["reading"])
    if not fam:
        raise CaptureError(f"{g2s}: G2.2's reading")
    counts = {m.group(1): int(m.group(2)) for m in re.finditer(r"(F\d) (\d+)", fam.group(1))}
    gs = "The gate set"
    sizes = {r[0]: int(r[1]) for r in table(section(text, gs),
                                            ["gate kind", "tasks", "injected", "X starts"], gs)}
    g2 = items2["G2"][0].split(" (")[0]
    # R per kind from the capture; it must be the report's: L kind by kind, R by family
    sp = parse_gate_split(split)
    if sp["L"] != from_l:
        raise CaptureError(f"gate split: its L rows {sp['L']} are not G1.2's {from_l}")
    from_r = sp["R"]
    for k, (_, b) in from_r.items():
        if b != sizes[k]:
            raise CaptureError(f"gate split: R's {k} has {b} tasks, the gate set {sizes[k]}")
    for f in GATE_FAMILIES:
        got = sum(a for k, (a, _) in from_r.items() if k.split()[0] == f)
        if got != counts.get(f, 0):
            raise CaptureError(f"gate split: R's {f} sums to {got}, G2.2 reads "
                               f"{counts.get(f, 0)}")
    if (sum(a for a, _ in from_r.values()), sum(b for _, b in from_r.values())) != pooled_r:
        raise CaptureError(f"{g2s}: the split's kinds don't sum to G2.1")
    cs = "What the warm-up cost after the look-up (cold vs start, L)"
    rows = table(section(text, cs), ["from L", "cold success", "start", "cold mixed", "start"],
                 cs)
    cold = {}
    for r in rows:
        if r[0] in ("F5 ask", "F5 twin"):
            cold[r[0]] = pct_of(r[3], f"{cs}, {r[0]}")
            if pct_of(r[4], cs) != from_l[r[0]]:
                raise CaptureError(f"{cs}: the start's {r[0]} row is not G1.2's")
    gm = re.findall(r"\bG = (\d+), T = ", text)
    if len(set(gm)) != 1:
        raise CaptureError(f"gate report: the gate's G reads {gm}")
    return StartSignal(from_l, from_r, pooled_l, pooled_r, cold, kind_line, l_line, r_line,
                       g1, g2, start_sha(text), int(gm[0]))


def read_start_signal(gate: Path | None = None, split: Path | None = None,
                      record: Path | None = None) -> StartSignal:
    """The gate report and its per-kind capture, the capture's sha256 checked against the
    one Milestone 1 recorded when it copied the capture in."""
    import hashlib

    gate, split, record = gate or GATE_REPORT, split or GATE_SPLIT, record or M1_JSON
    want = json.loads(record.read_text())["resumed_from"]["files"].get(GATE_SPLIT_NAME)
    got = hashlib.sha256(split.read_bytes()).hexdigest()
    if want != got:
        raise CaptureError(f"gate split: {split} hashes {got[:12]}, Milestone 1 recorded "
                           f"{str(want)[:12]}")
    return parse_start_signal(gate.read_text(), split.read_text())


SIGNAL_TITLE = "Every task type gave RL a learning signal"  # then where none did, by rule
SIGNAL_LABEL = {"F1": "F1 rename/delete", "F2": "F2 update a contact",
                "F3": "F3 move an event", "F4": "F4 book with a contact",
                "F5 ask": "F5 ask (name matches several)",
                "F5 twin": "F5 twin (name matches one)"}  # the post's task names
SIGNAL_DOING = {"F1": "renaming or deleting a document", "F2": "updating a contact",
                "F3": "moving an event", "F4": "booking with a contact",
                "F5 ask": "sharing when the name matches several",
                "F5 twin": "sharing when the name matches one"}
SIGNAL_X = "Tasks with mixed outcomes"


def signal_panels(ss: StartSignal):
    """Per panel: (start, name, per-kind counts, pooled, pooled line). Pure."""
    return (("L", "After the look-up", ss.from_l, ss.pooled_l, ss.pooled_l_line),
            ("R", "From the request", ss.from_r, ss.pooled_r, ss.pooled_r_line))


def signal_zeros(ss: StartSignal) -> list[tuple[str, str]]:
    """(start, kind) of every bar at 0 mixed tasks, in drawing order. Pure."""
    return [(s, k) for s, _, rows, _, _ in signal_panels(ss) for k, (a, _) in rows.items()
            if a == 0]


SIGNAL_WHERE = {"L": "after the look-up", "R": "from the request"}


def signal_title(ss: StartSignal) -> str:
    """Pure: the title, once its claim is checked: every gate printed as passing clears its
    pooled line, and every kind is mixed on some tasks from at least one start; the bars at
    0 (kind and start) are named after "except", or "from both starts" when there are
    none."""
    for (k, n), line, printed, name in ((ss.pooled_l, ss.pooled_l_line, ss.g1, "G1"),
                                        (ss.pooled_r, ss.pooled_r_line, ss.g2, "G2")):
        # the gate's pass needs its pooled line among other tests: a pass below it is wrong
        if printed.lower() == "pass" and not 100 * k / n >= line:
            raise CaptureError(f"gate report: {name} prints {printed}, its pooled share "
                               f"{k} of {n} against {line:g}% says otherwise")
    none = [k for k in GATE_KINDS if ss.from_l[k][0] == 0 and ss.from_r[k][0] == 0]
    if none:
        raise CaptureError(f"start-signal: the title says every task type gave a signal; "
                           f"{', '.join(none)} had no mixed task from either start")
    zeros = signal_zeros(ss)
    if not zeros:
        return f"{SIGNAL_TITLE} from both starts"
    return f"{SIGNAL_TITLE} except " + join_names(
        [f"{SIGNAL_DOING[k]} {SIGNAL_WHERE[s]}" for s, k in zeros])


def signal_subtitle(ss: StartSignal) -> str:
    return (f"Tasks whose {ss.g} tries mixed successes and failures, by task type "
            "(GPU pilot, the start)")


def bar_label(k: int, n: int, pooled: bool = False) -> str:
    """A bar's label: ``k/n``, the pooled row's with its percent. Pure."""
    return f"{k}/{n} ({100 * k / n:.1f}%)" if pooled else f"{k}/{n}"


def signal_caption(ss: StartSignal) -> str:
    """The post's caption; its claims (both pooled shares over their lines, which bars are
    0) checked against the counts. Pure."""
    over = [100 * k / n > line for (k, n), line in ((ss.pooled_l, ss.pooled_l_line),
                                                   (ss.pooled_r, ss.pooled_r_line))]
    if not all(over):
        raise CaptureError("start-signal caption: a pooled share is not over its line")
    if ss.pooled_l[1] != ss.pooled_r[1]:
        raise CaptureError("start-signal caption: the two starts read different task counts")
    zeros = join_names([f"{SIGNAL_DOING[k]} {SIGNAL_WHERE[s]}" for s, k in signal_zeros(ss)])
    k, n = ss.kind_line
    short = [kd for kd, (a, b) in ss.from_l.items() if a < k or b != n]
    if short:  # "needed at least k of n" reads as met by every type
        raise CaptureError(f"start-signal caption: {', '.join(short)} had fewer than {k} of "
                           f"{n} mixed after the look-up")
    return ("Mixed-reward groups by task type and starting state. Each task was attempted "
            f"{number_word(ss.g)} times; a task is mixed if those attempts include both "
            "successes and failures. The pooled results exceeded the predefined thresholds "
            f"({ss.pooled_l_line:g}% after the look-up, {ss.pooled_r_line:g}% from the "
            f"request), but {zeros} produced no mixed groups. Each task type also needed at "
            f"least {k} of {n} mixed after the look-up. GPU pilot, {ss.pooled_l[1]} gate "
            "tasks per starting state.")


def signal_alt(ss: StartSignal) -> str:
    parts = []
    for _, name, rows, (k, n), line in signal_panels(ss):
        bars = "; ".join(f"{SIGNAL_LABEL[kd]} {bar_label(a, b)}"
                         + (", no mixed groups" if a == 0 else "")
                         for kd, (a, b) in rows.items())
        parts.append(f"{name}: {bars}; all tasks {bar_label(k, n, True)}, against "
                     f"{line:g}% required overall.")
    return (signal_title(ss) + ". " + signal_subtitle(ss) + ". Horizontal bars in two "
            "panels, the same six task types in the same order and all tasks below them; a "
            "bar is the share of a type's tasks that were mixed. " + " ".join(parts))


def figure_start_signal(theme: Theme, ss: StartSignal, out: Path | None = None) -> Path:
    pal = check_palette(theme)
    blue, ink = pal["start"], theme.ink
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True,
                             gridspec_kw=dict(wspace=0.14))
    nk = len(GATE_KINDS)
    ys = {k: nk - i + 1.0 for i, k in enumerate(GATE_KINDS)}  # 7 (top) .. 2
    y_all = 0.45
    shares = [100 * a / b for _, _, rows, p, _ in signal_panels(ss)
              for a, b in list(rows.values()) + [p]]
    top = nice_top(max(shares + [ss.pooled_l_line, ss.pooled_r_line]), 20, room=1.15)
    h = 0.62
    for ax, (_, name, rows, pooled, line) in zip(axes, signal_panels(ss), strict=True):
        for k, (a, b) in rows.items():
            x = 100 * a / b
            ax.barh(ys[k], x, height=h, color=blue, zorder=3)
            if a == 0:
                ax.text(top * 0.012, ys[k], f"{bar_label(a, b)}: no mixed groups",
                        ha="left", va="center", fontsize=9.5, fontweight="bold", color=ink)
            else:
                ax.text(x + top * 0.012, ys[k], bar_label(a, b), ha="left", va="center",
                        fontsize=9.5, color=ink)
        a, b = pooled
        x = 100 * a / b
        ax.barh(y_all, x, height=h, color=blue, zorder=3)
        ax.text(x + top * 0.012, y_all, bar_label(a, b, True), ha="left", va="center",
                fontsize=9.5, fontweight="bold", color=ink)
        # the pooled line, on the all-tasks row only, labelled under it
        ax.plot([line, line], [y_all - h / 2 - 0.14, y_all + h / 2 + 0.14], color=ink, lw=1.6,
                ls=(0, (3, 2)), zorder=4)
        ax.text(line, y_all - h / 2 - 0.2, f"{line:g}% required overall", ha="center",
                va="top", fontsize=9, color=ink)
        ax.axhline((y_all + min(ys.values())) / 2 + 0.05, color=theme.axis, lw=0.9)
        ax.set_xlim(0, top)
        ticks = range(0, int(top) + 1, 20)
        ax.set_xticks(list(ticks))
        ax.set_xticklabels([f"{t}%" for t in ticks])
        ax.set_xlabel(SIGNAL_X, fontsize=10)
        ax.set_title(name, loc="left", fontsize=12)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True, color=theme.grid, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([ys[k] for k in GATE_KINDS] + [y_all])
    axes[0].set_yticklabels([SIGNAL_LABEL[k] for k in GATE_KINDS] + ["All tasks"],
                            fontsize=10)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    axes[0].set_ylim(y_all - h / 2 - 0.75, max(ys.values()) + 0.55)
    fig.subplots_adjust(left=0.215, right=0.98)
    top_text(fig, signal_title(ss), signal_subtitle(ss), theme, width_in=11.2)
    return save_both(fig, "start-signal", theme, out)


# --------------------------------------------------------------------------
# F12: the dose dial (K0 and P-AS captures)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class DoseDot:
    key: str
    label: str
    first: tuple[int, int]  # the chain's look-up as the first call, from the request
    solved: tuple[int, int]  # F5 ask solved, from after the search
    trained: str  # the setup's "trained" line (pairs K0 with P-AS)
    g: int = 0  # tries a task, from the captures' episodes line (0: unread)


# What each DOSE_STARTS label claims about the start: (the warm-up's mix word in the
# "trained" line, or "" for a warm-up on whole episodes, None for no warm-up; its steps)
DOSE_CLAIMS = {"cold": (None, None), "whole5": ("", 5), "askretry5": ("askretry", 5),
               "first5": ("firstmove", 5), "first3": ("firstmove", 3)}


def dose_label_holds(key: str, trained: str) -> bool:
    """Pure: the "trained" line says what DOSE_STARTS' label for ``key`` says."""
    mix, steps = DOSE_CLAIMS[key]
    if mix is None:
        return trained.startswith("no:")
    m = re.search(r"dose (\d+) steps", trained)
    mixes = re.findall(r"\((\w+?)\d* mix\)", trained)
    return (trained.startswith("warm-up SFT") and m is not None and int(m.group(1)) == steps
            and (mixes == [mix] if mix else mixes == []))


def episodes_g(text: str, where: str) -> tuple[int, int]:
    """(sampled tries, G) from a capture's Setup "episodes" line. Pure."""
    m = re.match(r"(\d+) sampled \(G = (\d+),", kv_wrapped(section(text, "Setup"),
                                                           "episodes", where))
    if not m:
        raise CaptureError(f"{where}: no sampled episodes line")
    return int(m.group(1)), int(m.group(2))


def g23_line(gate: str) -> float:
    """G2.3's line (the chain's look-up first from R, a percent) from the gate report."""
    m = re.search(r"^  G2\.3 chain's look-up first from R\s+>= (\d+(?:\.\d+)?)%$", gate, re.M)
    if not m:
        raise CaptureError("gate report: no G2.3 line")
    return float(m.group(1))


def search_first(text: str, where: str) -> tuple[int, int]:
    """K0's "search 1st" over its sampled episodes: each kind's printed percent times its
    episodes, which must land on a whole count. Pure."""
    sec_ = "How the act call got its id"
    rows = table(section(text, sec_), ["kind", "eps", "search 1st", "right", "other",
                                       "invented", "no id", "no act"], where)
    kinds = [r[0] for r in rows]
    if sorted(kinds) != sorted(TRAIN_KINDS):
        raise CaptureError(f"{where}: the search-first table has {kinds}, not every "
                           f"training kind {list(TRAIN_KINDS)}")
    k = n = 0
    for r in rows:
        eps = int(r[1])
        v = float(r[2].rstrip("%")) * eps / 100
        if abs(v - round(v)) > eps * 0.05 / 100 + 1e-9:
            raise CaptureError(f"{where}: {r[0]}'s {r[2]} of {eps} is no whole count")
        k += round(v)
        n += eps
    return k, n


def trained_line(text: str, where: str) -> str:
    return kv_wrapped(section(text, "Setup"), "  trained", where)


def pas_solved(text: str, where: str) -> tuple[int, int]:
    lines = None
    for _, body in _sections(text):
        for line in body:
            if re.split(r"\s{2,}", line.strip()) == ["sampled", "eps", "success", "mixed",
                                                     "asked", "asked+solved"]:
                lines = body
                break
        if lines:
            break
    if not lines:
        raise CaptureError(f"{where}: no sampled F5 table")
    rows = table(lines, ["sampled", "eps", "success", "mixed", "asked", "asked+solved"], where)
    row = next((r for r in rows if r[0] == "F5 ask"), None)
    if row is None:
        raise CaptureError(f"{where}: no F5 ask row")
    s = pct_of(row[2], f"{where}, success")
    if pct_of(row[5], f"{where}, asked+solved") != s:
        raise CaptureError(f"{where}: F5 ask success is not asked+solved")
    return s


def load_dose(outputs: Path = OUTPUTS) -> list[DoseDot]:
    dots = []
    for key, label, stem in DOSE_STARTS:
        k0 = outputs / f"{stem}.txt"
        pas = outputs / f"{stem.replace('k0-', 'probe-after-search-', 1)}.txt"
        for p in (k0, pas):
            if not p.exists():
                raise CaptureError(f"dose dial: {p.name} is missing")
        kt, pt = k0.read_text(), pas.read_text()
        if "--k0" not in kt.splitlines()[1] or "--probe-after-search" not in pt.splitlines()[1]:
            raise CaptureError(f"dose dial: {stem}'s captures are not K0 and P-AS")
        tk, tp = trained_line(kt, k0.name), trained_line(pt, pas.name)
        if tk != tp:
            raise CaptureError(f"dose dial: {k0.name} and {pas.name} read different starts")
        if not dose_label_holds(key, tk):
            raise CaptureError(f"dose dial: {k0.name}'s start is {tk!r}, not {label!r}")
        first = search_first(kt, k0.name)
        (kn, kg), (_, pg) = episodes_g(kt, k0.name), episodes_g(pt, pas.name)
        if kn != first[1] or kg != pg:
            raise CaptureError(f"dose dial: {stem}'s episodes line disagrees with its table")
        dots.append(DoseDot(key, label, first, pas_solved(pt, pas.name), tk, kg))
    for what, i in (("look-up first", 0), ("solved", 1)):
        dens = {(d.first, d.solved)[i][1] for d in dots}
        if len(dens) != 1 or len({d.g for d in dots}) != 1:
            raise CaptureError(f"dose dial: the starts' {what} counts differ in size: {dens}")
    return dots


def dose_title(dots: list[DoseDot], line: float) -> str:
    """Pure. "Hurt what came next": no start searches first at least as often as G2.3's
    line (``line``, percent, from the gate report) while solving after the search at
    least as often as no warm-up."""
    cold = next(d for d in dots if d.key == "cold")
    c = cold.solved[0] / cold.solved[1]
    both = [d for d in dots if 100 * d.first[0] / d.first[1] >= line
            and d.solved[0] / d.solved[1] >= c]
    if both:
        return "A start tried keeps both halves: " + ", ".join(
            d.label.replace("\n", " ") for d in both)
    return DOSE_TITLE


def overlap_groups(points: dict[str, tuple[float, float]], near: float) -> list[list[str]]:
    """The clusters of two or more marks closer than ``near`` (both axes, data units), in
    the points' order. Every mark is drawn at its true values; a cluster's marks overlap
    and share one label. Pure."""
    keys = list(points)
    out, seen = [], set()
    for k in keys:
        if k in seen:
            continue
        group = [j for j in keys if j not in seen and abs(points[j][0] - points[k][0]) < near
                 and abs(points[j][1] - points[k][1]) < near]
        seen.update(group)
        if len(group) > 1:
            out.append(group)
    return out


def dose_points(dots: list[DoseDot]) -> dict[str, tuple[float, float]]:
    return {d.key: (100 * d.first[0] / d.first[1], 100 * d.solved[0] / d.solved[1])
            for d in dots}


DOSE_NEAR = 2.0  # percent points on both axes: closer marks overlap and share a label
DOSE_FLOOR = -2.0  # the y axis's floor (percent): room for marks at 0, no tick below it
DOSE_TITLE = "Warm-ups taught the model to search first, but hurt what came next"
DOSE_SUBTITLE = "Each point is a starting model evaluated on the laptop."
DOSE_X = "Searched first (%)"
DOSE_Y = "Solved ambiguous requests after search (%)"
# F12's approaches: each start's colour (check_palette's key) and the approach's words
DOSE_APPROACH = {"cold": "none", "whole5": "whole", "askretry5": "whole",
                 "first5": "first", "first3": "first"}
DOSE_COLOUR = {"none": "control", "first": "start", "whole": "oracle"}
DOSE_COLOUR_WORD = {"none": "grey", "first": "blue", "whole": "amber"}


def dose_chosen(dots: list[DoseDot], gate: str) -> str:
    """The key of the start the gate report names (its sha in the "trained" line)."""
    sha = start_sha(gate)
    chosen = [d.key for d in dots if sha in d.trained]
    if len(chosen) != 1:
        raise CaptureError("dose dial: the gate report's start matches "
                           f"{len(chosen)} of the starts")
    return chosen[0]


def dose_labels(dots: list[DoseDot], chosen: str) -> list[tuple[list[str], str]]:
    """The figure's direct labels: (the keys a label names, its words), one per cluster
    of overlapping marks, in the dots' order. Pure."""
    groups = overlap_groups(dose_points(dots), DOSE_NEAR)
    inside = {j for g in groups for j in g[1:]}
    by = {d.key: d for d in dots}
    out = []
    for d in dots:
        if d.key in inside:
            continue
        keys = next((g for g in groups if g[0] == d.key), [d.key])
        if len(keys) == 1:
            words = d.label.replace("\n", " ")
            words = words[0].upper() + words[1:]
        elif keys == ["whole5", "askretry5"]:
            if by["whole5"].label != "whole episodes, 5 steps" or not by["askretry5"].label \
                    .replace("\n", " ").startswith("whole episodes with asking and retries"):
                raise CaptureError("dose dial: the overlapping marks are not the two "
                                   "whole-episode starts")
            words = "Whole episodes, 5 steps, with or without asking/retries (two dots)"
        else:
            raise CaptureError(f"dose dial: no shared label for the overlapping {keys}")
        if chosen in keys:
            if len(keys) > 1:
                raise CaptureError("dose dial: the start overlaps another mark")
            words += " (the start)"
        out.append((keys, words))
    return out


def dose_caption(dots: list[DoseDot], chosen: str) -> str:
    """The post's caption, each count from the dots; every claim it makes is checked."""
    by = {d.key: d for d in dots}
    cold = by["cold"]
    warm = [d for d in dots if d.key != "cold"]
    whole = [d for d in dots if DOSE_APPROACH[d.key] == "whole"]
    rate = (lambda kn: kn[0] / kn[1])
    if not all(rate(d.first) > rate(cold.first) for d in warm):
        raise CaptureError("dose caption: a warm-up searched first less than no warm-up")
    if not all(rate(d.solved) < rate(cold.solved) for d in warm):
        raise CaptureError("dose caption: a warm-up did not cut success after the search")
    if not all(0.70 <= rate(d.first) < 0.80 for d in warm):
        raise CaptureError("dose caption: not every warm-up searched first in about three "
                           "tries of four")
    if any(d.solved[0] for d in whole) or len(whole) != 2:
        raise CaptureError("dose caption: the whole-episode warm-ups solved some")
    best = max(warm, key=lambda d: rate(d.solved))
    if sum(d.solved == best.solved for d in warm) != 1 or best.key != chosen \
            or chosen != "first3":
        raise CaptureError("dose caption: the start is not the 3-step first-move warm-up "
                           "that kept the most")
    g = cold.g

    def tasks(n):
        if not g or n % g:
            raise CaptureError(f"dose caption: {n} tries are not whole tasks of {g}")
        return f"{n} tries across {n // g} development tasks"
    return ("Each point is a starting model tested on the laptop. The untrained model rarely "
            f"searched first ({cold.first[0]} of {cold.first[1]} tries) but solved the most "
            "ambiguous requests when given the search result "
            f"({cold.solved[0]} of {cold.solved[1]}). Warm-ups reversed that pattern: they "
            "made the model search first in about three tries out of four, but cut its "
            "success afterward. The whole-episode warm-ups solved none of the ambiguous "
            "requests. Among the warm-ups, the 3-step first-move one kept the most "
            f"({best.solved[0]} of {best.solved[1]}), so I chose it as the start. The two "
            "axes come from different tests, not from the same episodes. Searching first "
            f"was read from the original request: {tasks(cold.first[1])}. Solving was read "
            "with episodes started after the search, on sharing requests whose name matches "
            "several people, which need a clarifying question: "
            f"{tasks(cold.solved[1])}. Each task was tried {number_word(g)} times.")


def dose_top(dots: list[DoseDot]) -> float:
    """The y axis's top (percent), read by the figure and its alt text. Pure."""
    return nice_top(max(y for _, y in dose_points(dots).values()), 10)


def dose_alt(dots: list[DoseDot], line: float, chosen: str) -> str:
    """Pure."""
    by = {d.key: d for d in dots}
    parts = []
    for keys, words in dose_labels(dots, chosen):
        name = words.removesuffix(" (two dots)").removesuffix(" (the start)")
        name = name[0].lower() + name[1:]
        how = DOSE_COLOUR_WORD[DOSE_APPROACH[keys[0]]]
        if chosen in keys:
            how = f"the start, {how} with a thicker outline"
        if len(keys) > 1:
            how += f", {number_word(len(keys))} dots overlapping"
        counts = ", and ".join(f"searched first {by[k].first[0]} of {by[k].first[1]}, "
                               f"solved {by[k].solved[0]} of {by[k].solved[1]}" for k in keys)
        parts.append(f"{name} ({how}): {counts}")
    return (f"{dose_title(dots, line)}. {DOSE_SUBTITLE} A scatter plot with one filled "
            "circle per starting model, coloured by warm-up approach and labelled directly: "
            f"across, {DOSE_X[:-4].lower()}, 0 to 100 percent; up, {DOSE_Y[:-4].lower()}, "
            f"0 to {dose_top(dots):g} percent. " + "; ".join(parts)[0].upper() + "; ".join(parts)[1:] + ".")


def figure_dose_dial(theme: Theme, dots: list[DoseDot], chosen: str, line: float,
                     out: Path | None = None) -> Path:
    pal = check_palette(theme)
    colour = {k: pal[DOSE_COLOUR[a]] for k, a in DOSE_APPROACH.items()}
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    xy = dose_points(dots)  # every mark at its true values
    for d in dots:
        x, y = xy[d.key]
        pick = d.key == chosen
        ax.plot(x, y, "o", ms=11, mfc=colour[d.key], mec=theme.ink if pick else colour[d.key],
                mew=2.4 if pick else 0.8, zorder=5 if pick else 4, alpha=0.9)
    top = dose_top(dots)
    labels = dose_labels(dots, chosen)
    # the warm-ups' labels in a column at the left of their cluster; no warm-up's at its right
    left = [(keys, w) for keys, w in labels if keys != ["cold"]]
    anchor = [min(xy[k][1] for k in keys) for keys, _ in left]
    lab_y = spread(anchor, top * 0.11, 0, top)
    tx = min(xy[k][0] for keys, _ in left for k in keys) - 3.5
    for (keys, words), ly, ay in zip(left, lab_y, anchor, strict=True):
        x = min(xy[k][0] for k in keys)
        if abs(ly - ay) > 0.3 or x - tx > 5:
            ax.plot([tx + 0.8, x - 1.6], [ly, ay], color=theme.muted, lw=0.7, zorder=2)
        ax.text(tx, ly, words, ha="right", va="center", fontsize=10,
                color=colour[keys[0]], fontweight="bold" if chosen in keys else "normal")
    cx_, cy_ = xy["cold"]
    cold_words = next(w for keys, w in labels if keys == ["cold"])
    ax.text(cx_ + 3, cy_, cold_words, ha="left", va="center", fontsize=10,
            color=colour["cold"], fontweight="bold" if chosen == "cold" else "normal")
    ax.set_xlim(-3, 100)
    ax.set_ylim(DOSE_FLOOR, top)
    ax.set_xticks(range(0, 101, 25))
    ax.set_yticks(range(0, int(top) + 1, 10))
    ax.set_xlabel(DOSE_X, fontsize=10.5)
    ax.set_ylabel(DOSE_Y, fontsize=10.5)
    top_text(fig, dose_title(dots, line), DOSE_SUBTITLE, theme, width_in=8.3)
    return save_both(fig, "dose-dial", theme, out)


# --------------------------------------------------------------------------
# F6: training reward by start state (each run's steps.jsonl)
# --------------------------------------------------------------------------

SERIES_STARTS = (("L", "after the look-up"), ("R", "from the request"))


def run_steps(arm: str, seed: int, runs: Path = RUNS) -> list[dict]:
    p = runs / f"{RUN_PREFIX[arm]}-seed{seed}" / "steps.jsonl"
    if not p.exists():
        raise CaptureError(f"training: {p} is missing (run scripts/gather_post11.sh)")
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def start_series(steps: list[dict], start: str) -> list[tuple[int, int, int]]:
    """(schedule step, ``start``'s successes, its episodes) per step that had any. Pure."""
    out = []
    for rec in steps:
        x = rec.get("schedule_step", rec["step"])
        for r in rec["by_start"]:
            if r["start"] == start and r["episodes"]:
                out.append((x, r["success"], r["episodes"]))
    return out


WINDOW = 5  # F6 draws the reward per 5 schedule steps (one step's ~60 tries are noisy)


def windowed(series: list[tuple[int, int, int]], every: int = WINDOW
             ) -> list[tuple[float, float]]:
    """(window centre, mean reward over the window's episodes) for steps 1-5, 6-10, ...
    Pure."""
    acc: dict[int, list[int]] = {}
    for x, k, n in series:
        a = acc.setdefault((x - 1) // every, [0, 0])
        a[0] += k
        a[1] += n
    return [(w * every + (every + 1) / 2, k / n) for w, (k, n) in sorted(acc.items())]


def sftrl_steps_hold(steps: list[dict], settings: Settings) -> bool:
    """Pure: SFT->RL's records each carry a schedule_step, and they run the schedule's
    second half, steps rl_steps - half_steps + 1 to rl_steps."""
    if any("schedule_step" not in r for r in steps):
        return False
    first = settings.rl_steps - settings.half_steps + 1
    return [r["schedule_step"] for r in steps] == list(range(first, settings.rl_steps + 1))


def load_training(settings: Settings, report_rows, runs: Path = RUNS):
    """Per (arm, start): {seed: series}; each run's first-10/last-10 means checked against
    ep-report's Training table."""
    from .epreport import first_last

    out = {}
    for arm in GRPO_ARMS:
        for seed in settings.seeds:
            st = run_steps(arm, seed, runs)
            if arm == "sftrl" and not sftrl_steps_hold(st, settings):
                raise CaptureError(f"training: SFT->RL seed {seed}'s records are not schedule "
                                   f"steps {settings.rl_steps - settings.half_steps + 1}-"
                                   f"{settings.rl_steps}, each with its schedule_step")
            if arm != "sftrl" and [r["step"] for r in st] != list(
                    range(1, settings.rl_steps + 1)):
                raise CaptureError(f"training: {arm} seed {seed} is not steps 1-"
                                   f"{settings.rl_steps}")
            for s, _ in SERIES_STARTS:
                f, la = first_last(st, s)
                want = report_rows.get((arm, seed, s))
                if want is None or round(f, 3) != want[0] or round(la, 3) != want[1]:
                    raise CaptureError(f"training: {arm} seed {seed} {s} reads {f:.3f}/"
                                       f"{la:.3f}, ep-report {want}")
                out.setdefault((arm, s), {})[seed] = windowed(start_series(st, s))
    return out


def training_title(rows) -> str:
    """Pure: RL rises when every seed's last-10 mean is above its first-10 in both start
    states; the control falls when every seed's is below."""
    def all_(arm, cmp):
        return all(cmp(v[1], v[0]) for (a, _, s), v in rows.items()
                   if a == arm and s in ("L", "R"))
    rl_up = all_("rl", lambda last, first: last > first)
    ctrl_down = all_("control", lambda last, first: last < first)
    if rl_up and ctrl_down:
        return ("The reward rises for RL from both start states, and falls for the shuffle "
                "control")
    if rl_up:
        return "The reward rises for RL from both start states"
    return "RL's reward does not rise in every seed and start state"


# where the post prints the after-the-failure (X) rows: only the ep-training receipt in §5's
# Validation and reproducibility (the technical notes' table prints the "all" rows)
TRAINING_X_WHERE = "§5's Validation and reproducibility"


def training_subtitle(seeds) -> str:
    return (f"Mean reward (the share of tries that succeed), "
            f"{number_word(len(seeds))} seeds: the line is their mean, the band their range. "
            f"Per {WINDOW} steps. {PROSE_ARM['sftrl']}'s RL half runs the second half of the same "
            "schedule. Tries started after the failure (X) are not drawn; their reward is in "
            f"{TRAINING_X_WHERE}.")


def training_alt(rows, seeds) -> str:
    parts = []
    for arm in GRPO_ARMS:
        for s, name in SERIES_STARTS:
            f = mean(rows[(arm, sd, s)][0] for sd in seeds)
            la = mean(rows[(arm, sd, s)][1] for sd in seeds)
            parts.append(f"{PROSE_ARM[arm]} {name}: first 10 steps {f:.2f}, last 10 "
                         f"{la:.2f}")
    return training_title(rows) + ". " + training_subtitle(seeds) + " " + "; ".join(parts) + "."


def figure_training(theme: Theme, tr, rows, settings: Settings,
                    out: Path | None = None) -> Path:
    seeds, n = settings.seeds, settings.rl_steps
    split = n - settings.half_steps + 0.5
    pal = check_palette(theme)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True,
                             gridspec_kw=dict(wspace=0.12))
    for ax, (s, name) in zip(axes, SERIES_STARTS, strict=True):
        ends = []
        for arm in GRPO_ARMS:
            by_seed = tr[(arm, s)]
            xs = sorted({x for ser in by_seed.values() for x, _ in ser})
            lo, hi, mid = [], [], []
            for x in xs:
                v = [y for ser in by_seed.values() for xx, y in ser if xx == x]
                lo.append(min(v))
                hi.append(max(v))
                mid.append(mean(v))
            ax.fill_between(xs, lo, hi, color=pal[arm], alpha=0.18, lw=0)
            ax.plot(xs, mid, color=pal[arm], lw=1.8,
                    ls=(0, (1.5, 1.5)) if arm == "control" else "-")
            ax.plot(xs, mid, "o", ms=3.5, color=pal[arm])
            ends.append((xs[-1], mid[-1], arm))
        ys = spread([e[1] for e in ends], 0.075, 0.02, 1.0)
        for (x, _, arm), ly in zip(ends, ys, strict=True):
            ax.text(x + n * 0.02, ly, PROSE_ARM[arm], color=pal[arm], fontsize=10, va="center",
                    fontweight="bold")
        ax.set_xlim(0, n * 1.26)
        ticks = [1, *range(10, n + 1, 10)]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.axvline(split, color=theme.axis, lw=1.0, ls=(0, (3, 3)), zorder=0)
        ax.set_title(name, loc="left", fontsize=12)
        ax.set_xlabel("training step", fontsize=10)
    axes[0].set_ylabel("reward (share of tries that succeed)", fontsize=10)
    axes[0].set_ylim(0, 1.0)
    axes[0].text(split + n * 0.01, 0.97, f"{PROSE_ARM['sftrl']}'s RL half starts", fontsize=8.5,
                 color=theme.muted, va="top")
    top_text(fig, training_title(rows), training_subtitle(seeds), theme, width_in=11.6)
    return save_both(fig, "training", theme, out)


# --------------------------------------------------------------------------
# F13: what RL changed in its episodes over training (ep-rates' RL rows, ep-budget's E/2)
# --------------------------------------------------------------------------

RATES_HEAD = ["arm", "steps", "act|res", "look|rep", "F1-4 q", "end ?"]
# (binned_series key, the rates table's column, the line's label, its width; None: read
# and checked against the runs but not drawn). §5's argument is the F1-F4 questions, so
# that line is the strongest; searching again after a reply is not in the prose.
BEHAVIOUR_SERIES = (
    ("act_after", "act|res", "acted right after the look-up's result", 2.0),
    ("lookup_after_reply", "look|rep", "searched again after the user's reply", None),
    ("f14_asked", "F1-4 q", "asked a question on kinds that need none (F1-F4)", 3.6),
)


def behaviour_drawn() -> tuple[tuple[str, str, str, float], ...]:
    """The series the figure draws, in BEHAVIOUR_SERIES' order. Pure."""
    return tuple(s for s in BEHAVIOUR_SERIES if s[3] is not None)


@dataclass(frozen=True)
class Behaviour:
    bands: tuple[tuple[int, int], ...]  # (first, last) step of each printed row
    rates: dict[str, tuple[float, ...]]  # series key -> percent per band
    half_step: int  # the step E/2's adapter was saved at
    half: float  # RL's held-out success at E/2 (ep-budget)
    full: float  # and at E
    peak: str  # the budget with RL's highest held-out mean


def _band(cell: str, where: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", cell)
    if not m:
        raise CaptureError(f"{where}: steps {cell!r}")
    return int(m.group(1)), int(m.group(2) or m.group(1))


def _pct_cell(cell: str, where: str) -> float:
    if not cell.endswith("%"):
        raise CaptureError(f"{where}: {cell!r} is not a percent")
    return num(cell[:-1], where)


def parse_behaviour(text: str, settings: Settings, prim: dict[str, Primary]) -> Behaviour:
    """RL's rows of ep-report's per-band rates table (receipt ep-rates; seeds pooled) and
    RL's held-out success at E/2 and E from the budget curve (receipt ep-budget)."""
    rows = [r for r in table(section(text, "Training"), RATES_HEAD, "Training")
            if arm_of(r[0], REPORT_ARM, "Training") == "rl"]
    if not rows:
        raise CaptureError("Training: no RL rows in the per-band rates table")
    bands = tuple(_band(r[1], "Training") for r in rows)
    rates = {key: tuple(_pct_cell(r[RATES_HEAD.index(col)], f"Training, RL {r[1]}")
                        for r in rows) for key, col, _, _ in BEHAVIOUR_SERIES}
    b = parse_budget(text, settings, prim)
    peak = max(BUDGETS, key=lambda x: b.points[("rl", x)][0])
    return Behaviour(bands, rates, b.read["E/2"][0], b.points[("rl", "E/2")][0],
                     b.points[("rl", "E")][0], peak)


def load_behaviour(settings: Settings, root: Path = ROOT) -> Behaviour:
    """The same numbers from the gathered runs, by ep-report's own code: RL's step records
    through :func:`epreport.rate_bins` (each rate's counts, as ep-rates prints them) and
    its held-out scorings through :func:`epreport.budget_point` (E/2 and E)."""
    from . import epreport as R

    saved = R.Saved(root, False)
    got = R.rate_bins(saved, "rl")
    if not got:
        raise CaptureError("rl-behaviour: RL's step records are missing (run "
                           "scripts/gather_post11.sh)")
    for o in got:
        for key, *_ in BEHAVIOUR_SERIES:
            if o[key] is None or not o[key][1]:
                raise CaptureError(f"rl-behaviour: RL steps {o['steps']} lack {key}")
    rates = {key: tuple(100.0 * o[key][0] / o[key][1] for o in got)
             for key, *_ in BEHAVIOUR_SERIES}
    ids = R.heldout_ids(saved)
    pts = {x: R.budget_point(saved, "rl", x, ids) for x in BUDGETS}
    if any(v is None for v in pts.values()):
        raise CaptureError("rl-behaviour: an RL held-out scoring is missing")
    peak = max(BUDGETS, key=lambda x: pts[x][0])
    return Behaviour(tuple(o["steps"] for o in got), rates, budget_read(settings)["E/2"][0],
                     pts["E/2"][0], pts["E"][0], peak)


def behaviour_matches(drawn: Behaviour, printed: Behaviour) -> bool:
    """Whether the runs' numbers print as the capture's (rates to 0.1 points as
    ``epreport.pct`` writes them, success to 0.1). Pure."""
    def r1(xs):
        return tuple(f"{x:.1f}" for x in xs)
    return (drawn.bands == printed.bands and drawn.half_step == printed.half_step
            and all(r1(drawn.rates[k]) == r1(printed.rates[k]) for k in drawn.rates)
            and r1((drawn.half, drawn.full)) == r1((printed.half, printed.full))
            and drawn.peak == printed.peak)


def band_word(band: tuple[int, int]) -> str:
    return f"{band[0]}-{band[1]}"


def behaviour_title(bh: Behaviour) -> str:
    """Pure. When acting on the result is highest and F1-F4 questions lowest in the same
    band, neither first nor last, the title says so and that both turned back after it;
    otherwise it names the band of each."""
    act, ask = bh.rates["act_after"], bh.rates["f14_asked"]
    hi = max(range(len(act)), key=lambda i: act[i])
    lo = min(range(len(ask)), key=lambda i: ask[i])
    if hi == lo and 0 < hi < len(act) - 1:
        return ("Midway through training RL acted on results most and asked least; after "
                f"step {bh.bands[hi][1]} both turned back")
    return (f"RL acted on results most in steps {band_word(bh.bands[hi])} and asked least "
            f"on kinds that need no question in steps {band_word(bh.bands[lo])}")


def behaviour_subtitle(bh: Behaviour, seeds) -> str:
    width = bh.bands[0][1] - bh.bands[0][0] + 1
    return (f"RL, {number_word(len(seeds))} seeds pooled, per {width} training steps. On "
            "F1-F4 a question costs nothing in the reward.")


def half_words(bh: Behaviour) -> str:
    """The E/2 marker's label. Pure."""
    head = "held-out success peaked here" if bh.peak == "E/2" else "held-out success"
    return f"E/2: {head} ({bh.half:.1f}%; {bh.full:.1f}% at E)"


def behaviour_alt(bh: Behaviour, seeds) -> str:
    bands = f"steps {band_word(bh.bands[0])} to {band_word(bh.bands[-1])}"
    drawn = behaviour_drawn()
    strong = max(drawn, key=lambda s: s[3])
    parts = [label + (" (the thick line)" if key == strong[0] else "") + ": "
             + ", ".join(f"{v:.1f}" for v in bh.rates[key]) + "%"
             for key, _, label, _ in drawn]
    return (behaviour_title(bh) + ". " + behaviour_subtitle(bh, seeds) + " "
            f"{number_word(len(drawn)).capitalize()} solid lines, share of RL's episodes per "
            f"band, {bands}: " + "; ".join(parts) + ". A dashed "
            f"line at step {bh.half_step} marks {half_words(bh)}.")


def figure_rl_behaviour(theme: Theme, bh: Behaviour, seeds, out: Path | None = None) -> Path:
    pal = check_palette(theme)
    c = pal["rl"]
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    fig.subplots_adjust(left=0.08, right=0.64, bottom=0.13, top=0.80)
    xs = [(a + b) / 2 for a, b in bh.bands]
    last = bh.bands[-1][1]
    ends = []
    for key, _, label, lw in behaviour_drawn():
        ys = bh.rates[key]
        ax.plot(xs, ys, color=c, lw=lw, solid_capstyle="round", zorder=3 + lw)
        ax.plot(xs, ys, "o", ms=2.0 * lw, color=c, zorder=3 + lw)
        ends.append((ys[-1], f"{label}, {ys[-1]:.1f}%", lw))
    ax.set_ylim(0, 100)
    ax.set_xlim(0, last)
    ax.axvline(bh.half_step, color=theme.muted, lw=1.0, ls=(0, (3, 3)), zorder=0)
    ax.text(bh.half_step + last * 0.012, 97, "\n".join(_wrap_sans(half_words(bh), 1.9, 8.5)),
            fontsize=8.5, color=theme.muted, va="top", ha="left")
    ax.set_xticks(xs)
    ax.set_xticklabels([band_word(b) for b in bh.bands])
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)])
    ax.set_xlabel("training steps", fontsize=10)
    ax.set_ylabel("share of RL's episodes", fontsize=10)
    ax.grid(axis="x", visible=False)
    # direct end labels in the right margin, wrapped, kept apart
    ly = spread([e[0] for e in ends], 13.0, 4, 96)
    for (y, text, lw), yy in zip(ends, ly, strict=True):
        ax.annotate("\n".join(_wrap_sans(text, 2.9, 10)), xy=(xs[-1], y),
                    xytext=(last * 1.04, yy), textcoords="data", color=c, fontsize=10,
                    fontweight="bold" if lw == max(e[2] for e in ends) else "normal",
                    va="center", ha="left", annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": c, "lw": 0.6, "shrinkA": 0, "shrinkB": 4})
    top_text(fig, behaviour_title(bh), behaviour_subtitle(bh, seeds), theme, width_in=9.3)
    return save_both(fig, "rl-behaviour", theme, out)


# --------------------------------------------------------------------------
# F7: the main result (primaries 1 and 2; the title is the verdict string)
# --------------------------------------------------------------------------

def versus_words(reading: str, a: str, b: str) -> str:
    """Pure: a difference's reading (``a`` - ``b``) in words."""
    words = {"differs above": f"{a} beat {b}", "differs below": f"{b} beat {a}",
             "matches": f"{a} matched {b}"}
    if reading in words:
        return words[reading]
    if reading.startswith("matches"):
        return f"{a} matched {b}"
    return f"{a} and {b} can't be told apart"


def cant_tell_cause(d: Diff) -> str | None:
    """Pure: why a difference reads "can't tell" (epstats.reading): "seeds" when its
    interval is off 0 but the seed pairs disagree in sign, "interval" when the interval
    includes 0; None when it reads anything else."""
    if d.reading != ES.S.CANT_TELL:
        return None
    if d.lo > 0 or d.hi < 0:
        if every_seed(d):
            raise CaptureError(f"{d.name}: interval off 0, every seed pair agreeing, yet "
                               "read can't tell")
        return "seeds"
    return "interval"


def main_result_title(prim: dict[str, Primary]) -> str:
    """Pure: held-out RL against one round of filter-and-imitate by the report's reading
    of their difference, then the arm with the highest held-out mean, and, when that is
    not RL and the report reads their difference "can't tell", why (:func:`cant_tell_cause`):
    the seeds didn't separate the two, or the interval of the difference includes 0."""
    p = prim["1"]
    head = versus_words(p.diffs["RL - SFT-s"].reading, "RL",
                        f"one round of {PROSE_ARM['success']}")
    best = max((a for a in ARMS if a != "start"), key=lambda a: p.means[a])
    who = ("scripted demonstrations" if best == "oracle" else PROSE_ARM[best])
    out = f"On held-out workflows, {head}; {who} had the highest mean"
    if best != "rl":
        d = (p.diffs.get(f"RL - {SHORT_ARM[best]}")
             or p.diffs.get(f"{SHORT_ARM[best]} - RL"))
        if d is None:
            raise CaptureError(f"{PRIMARIES}: no difference between RL and {LABEL[best]}")
        them = "them" if best == "oracle" else "it"
        cause = cant_tell_cause(d)
        if cause == "seeds":
            out += f", though the seeds didn't separate {them} from RL"
        elif cause == "interval":
            out += (f", though the interval of {'their' if best == 'oracle' else 'its'} "
                    "difference from RL includes 0")
    return out


# main-result's rows: the post's names, the two long ones on two lines
MAIN_ROW = {**PROSE_ARM, "unfiltered": "SFT on\nunfiltered tries",
            "oracle": "SFT on scripted\ndemonstrations"}
# main-result's panels: (the primary's printed title, as it starts; the post's name for it,
# the What I found table's headers)
MAIN_PANEL = {"1": ("held-out success", "held-out workflows"),
              "2": ("trained chains on new records", "trained workflows, new records")}


def main_panel_title(p: Primary) -> str:
    """Pure: ``1. held-out workflows (600 tasks)``, once the primary is that one."""
    printed, words = MAIN_PANEL[p.key]
    if not p.title.startswith(printed):
        raise CaptureError(f"{PRIMARIES}: primary {p.key} is {p.title!r}, not {printed!r}")
    return f"{p.key}. {words} ({p.tasks:,} tasks)"


def main_result_subtitle(prim: dict[str, Primary]) -> str:
    """How to read the marks; no verdict (§4 reaches it later, in verdict-path). Pure."""
    n = {len(prim[k].seeds[a]) for k in ("1", "2") for a in ARMS if a != "start"}
    if len(n) != 1:
        raise CaptureError(f"{PRIMARIES}: the arms' seed counts differ ({sorted(n)})")
    return (f"Success on test tasks, from the request. Marker: mean of {n.pop()} seeds; "
            "short ticks: each seed; dark bar: 95% interval of the arm's difference from "
            f"the start. Shaded band: within {ES.MARGIN:g} points of the start.")


def main_result_note(hk: HeldOutKinds) -> str:
    """Pure: panel 1's note, where held-out success came from: the kinds with any success
    and those where every arm scored 0 on every seed ("" when there are none)."""
    zero = zero_kinds(hk)
    if not zero:
        return ""
    some = [k for k in HELD_OUT if k not in zero]
    if not some:
        raise CaptureError("heldout-by-kind: every held-out kind is 0 for every arm")
    are = "is" if len(zero) == 1 else "are"
    return f"all from {join_names(some)}; {join_names(zero)} {are} 0 for every arm"


def verdict_subtitle(prim: dict[str, Primary], line: str, window: int,
                     e: int = 0) -> str:
    """The verdict line, E defined when the line uses it (``e``: the budget in tries),
    then how to read the marks (main-result's subtitle before round 7; not drawn)."""
    defined = []
    if re.search(r"\bE\b", line):
        if not e:
            raise CaptureError("main-result: the verdict line uses E; pass the budget")
        defined.append(f"E: the full budget, {e:,} tries")
    if ES.STILL_IMPROVING in line:
        defined.append(f"'improving': its training reward, last {window} steps")
    note = f" ({'; '.join(defined)})" if defined else ""
    return (f"The report's verdict: {line}{note}. Success on test, from the request, "
            "mean of the seeds (short ticks: each seed). Dark bar: the 95% interval of the "
            "arm's difference from the start (paired by task), placed at the start plus that "
            f"difference. Band: within {ES.MARGIN:g} points of the start, which reads "
            f"'matches'. Left: {prim['1'].tasks} tasks whose chains no training task makes; "
            f"right: {prim['2'].tasks} tasks of the trained chains, on records training never "
            "saw.")


def every_seed(d: Diff) -> bool:
    """Pure: every seed pair on the same side of 0 as the difference."""
    return all((x > 0) == (d.pts > 0) and x != 0 for x in d.pairs)


def plain_title(title: str) -> str:
    """A primary's printed title without the family names (plan §5). Pure."""
    return re.sub(r" \((?:H1-H4|F\d[^)]*)\)", "", title)


def pairs_words(d: Diff) -> str:
    """Pure: a difference's seed pairs as the report prints them (``-20 -26 +1``)."""
    return " ".join(f"{x:+g}" for x in d.pairs)


def verdict_diffs(prim: Primary, abbr) -> list[str]:
    """Pure: the four differences the verdict reads, each with its interval and reading;
    a "can't tell" whose interval is off 0 also carries its seed pairs, which is why."""
    out = []
    for name in ("RL - ctrl", "RL - SFT-s", "RL - oracle", "oracle - SFT-s"):
        d = prim.diffs[name]
        why = (f" (seed pairs {pairs_words(d)} disagree in sign; 'differs' needs the "
               "interval off 0 and every seed pair agreeing)"
               if cant_tell_cause(d) == "seeds" else "")
        out.append(f"{spell(name, abbr)} {d.pts:+.1f} [{d.lo:+.1f}, {d.hi:+.1f}] "
                   f"{d.reading}{why}")
    return out


def main_result_caption(prim: dict[str, Primary]) -> str:
    """The post's caption, its two claims checked: RL beat filter-and-imitate on held-out
    workflows, every seed pair agreeing; scripted demonstrations had the highest held-out
    mean. Pure."""
    p = prim["1"]
    d = p.diffs["RL - SFT-s"]
    if d.reading != "differs above" or not every_seed(d):
        raise CaptureError(f"main-result caption: RL - {LABEL['success']} reads "
                           f"{d.reading!r}, seed pairs {pairs_words(d)}")
    if max((a for a in ARMS if a != "start"), key=lambda a: p.means[a]) != "oracle":
        raise CaptureError("main-result caption: scripted demonstrations' held-out mean is "
                           "not the highest")
    return ("Each arm's success on held-out workflows (left) and trained workflows on new "
            f"records (right). RL beat {PROSE_ARM['success']} on held-out workflows in every "
            "seed; scripted demonstrations had the highest mean.")


def main_result_alt(prim, hk: HeldOutKinds) -> str:
    rows = [f"{main_panel_title(prim[key])}: " + "; ".join(
        f"{PROSE_ARM[a]} {prim[key].means[a]:.1f}" for a in ARMS) for key in ("1", "2")]
    d = prim["1"].diffs["RL - SFT-s"]
    note = main_result_note(hk)
    return (main_result_title(prim) + ". " + main_result_subtitle(prim)
            + f" Bracket: RL - {PROSE_ARM['success']} {d.pts:+.1f} [{d.lo:+.1f}, "
            f"{d.hi:+.1f}]" + (", every seed" if every_seed(d) else "") + ". "
            + ". ".join(rows) + "." + (f" A note in panel 1: held-out success comes {note}."
                                       if note else ""))


def figure_main_result(theme: Theme, prim: dict[str, Primary], hk: HeldOutKinds,
                       out: Path | None = None) -> Path:
    pal = check_palette(theme)
    muted = theme.muted
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), sharey=True,
                             gridspec_kw=dict(wspace=0.2))
    order = list(ARMS)
    ypos = {a: len(order) - 1 - i for i, a in enumerate(order)}
    for ax, key in zip(axes, ("1", "2"), strict=True):
        p = prim[key]
        s0 = p.means["start"]
        ax.axvspan(s0 - ES.MARGIN, s0 + ES.MARGIN, color=pal["start"],
                   alpha=0.08 if theme.name == "light" else 0.16, lw=0)
        ax.axvline(s0, color=pal["start"], lw=1.0, alpha=0.6, zorder=1)
        for a in order:
            y = ypos[a]
            m = p.means[a]
            if a != "start":
                # the interval: a solid dark bar; seeds: short light ticks (no connector, so
                # nothing long reads as an interval)
                d = p.diffs[f"{SHORT_ARM[a]} - start"]
                ax.plot([s0 + d.lo, s0 + d.hi], [y, y], color=text_colour(a, pal), lw=5,
                        alpha=0.85, solid_capstyle="butt", zorder=2)
                for sv in p.seeds[a]:
                    ax.plot([sv, sv], [y - 0.1, y + 0.1], color=pal[a], lw=1.2, alpha=0.55,
                            zorder=3)
            ax.plot(m, y, zorder=4, **marker(a, pal))
            ax.text(1.015, y, f"{m:.1f}", transform=ax.get_yaxis_transform(), va="center",
                    ha="left", fontsize=9.5, color=text_colour(a, pal))
        ax.set_xlim(-3, 105)
        ax.set_xticks(range(0, 101, 25))
        ax.set_xticklabels([f"{t}%" for t in range(0, 101, 25)])
        ax.set_title(main_panel_title(p), loc="left", fontsize=12)
        ax.text(1.015, len(order) - 0.45, "mean", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8.5, color=muted)
        ax.set_xlabel("success on test", fontsize=10)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([ypos[a] for a in order])
    axes[0].set_yticklabels([MAIN_ROW[a] for a in order], fontsize=10.5, linespacing=1.15)
    for tick, a in zip(axes[0].get_yticklabels(), order, strict=True):
        tick.set_color(pal[a] if a != "unfiltered" else pal["success"])
    axes[0].set_ylim(-0.7, len(order) - 0.15)
    note = main_result_note(hk)
    if note:  # where held-out success came from (heldout-by-kind): panel 1's empty right
        axes[0].text(98, ypos["unfiltered"], note.replace("; ", ";\n"), ha="right",
                     va="center", fontsize=9, color=muted, linespacing=1.3, zorder=6,
                     bbox=dict(boxstyle="square,pad=0.2", facecolor=theme.surface,
                               edgecolor="none"))
    for tick, a in zip(axes[0].get_yticklabels(), order, strict=True):
        if a in ("rl", "success"):
            tick.set_fontweight("bold")
    # the comparison the post is about: RL against filter-and-imitate, held-out
    d = prim["1"].diffs["RL - SFT-s"]
    bx = max(prim["1"].means["rl"], prim["1"].means["success"],
             *prim["1"].seeds["rl"], *prim["1"].seeds["success"]) + 8
    ya, yb = ypos["rl"], ypos["success"]
    axes[0].plot([bx - 1.5, bx, bx, bx - 1.5], [ya, ya, yb, yb], color=theme.ink, lw=1.2,
                 zorder=5)
    lab = (f"RL - {PROSE_ARM['success']}\n{d.pts:+.1f} [{d.lo:+.1f}, {d.hi:+.1f}]"
           + (",\nevery seed" if every_seed(d) else ""))
    axes[0].text(bx + 2, (ya + yb) / 2, lab, ha="left", va="center", fontsize=9.5,
                 color=theme.ink, fontweight="bold", linespacing=1.3)
    top_text(fig, main_result_title(prim), main_result_subtitle(prim), theme, width_in=12.0)
    return save_both(fig, "main-result", theme, out)


# --------------------------------------------------------------------------
# F14: held-out success by kind (Descriptive's per-kind table; seed ticks)
# --------------------------------------------------------------------------

# The held-out kinds in the post's words: section 2's table ("What it asks", "New
# dependency"), copied from the post, not reworded
HELD_OUT_ASKS = {
    "H1": "share a document found by search with a contact named in full",
    "H2": "book something starting a set time after an event ends",
    "H3": "share a document found by search with a contact named by first name",
    "H4": "book with a contact after an event"}
HELD_OUT_DEPENDENCY = {
    "H1": "documents -> share, beside a contact search",
    "H2": "event -> create, alone",
    "H3": "documents -> share, beside a contact search",
    "H4": "event -> create, beside a contact search"}
KIND_HEADS = ["arm", "seed", *HELD_OUT]
POOLED_HEADS = ["arm", "seed", "H1+H3", "H2+H4"]
# the panels in pairs by the new dependency each kind tests: the
# pair's heading, then its kinds
KIND_GROUPS = (("documents -> share", ("H1", "H3")), ("event -> create", ("H2", "H4")))
PANEL_ORDER = tuple(k for _, ks in KIND_GROUPS for k in ks)


@dataclass(frozen=True)
class HeldOutKinds:
    tasks: int  # per kind
    seeds: tuple[int, ...]
    values: dict[str, dict[str, tuple[float, ...]]]  # arm -> kind -> per seed (start: one)

    def mean(self, arm: str, kind: str) -> float:
        return mean(self.values[arm][kind])


def pct_cell(cell: str, what: str) -> float:
    """``12.3%`` as 12.3. Pure."""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)%", cell.strip())
    if not m:
        raise CaptureError(f"{what}: {cell!r} is not a percent")
    return float(m.group(1))


def _seed_rows(rows: list[list[str]], seeds: tuple[int, ...], where: str
               ) -> dict[str, list[list[str]]]:
    """A per-seed table's rows by arm: the start once (seed "-"), every other arm once
    per seed, in seed order."""
    out: dict[str, list[list[str]]] = {}
    for r in rows:
        a = arm_of(r[0], SHORT_ARM, where)
        out.setdefault(a, []).append(r)
    if list(out) != list(ARMS):
        raise CaptureError(f"{where}: arms {[REPORT_ARM[a] for a in out]}, not every arm "
                           "in order")
    for a, rs in out.items():
        got = [r[1] for r in rs]
        want = ["-"] if a == "start" else [str(s) for s in seeds]
        if got != want:
            raise CaptureError(f"{where}: {REPORT_ARM[a]}'s seeds {got}, not {want}")
    return out


def kind_successes(settings: Settings, root: Path = ROOT
                   ) -> dict[str, dict[str, tuple[tuple[int, int], ...]]]:
    """Per arm, per held-out kind, per seed: (successes, episodes) counted straight from
    each scoring's ``outputs/epscore/<run>/R.jsonl`` (the files ep-report reads, counted
    here on their own, not through its code)."""
    from . import epscore as SC

    base = SC.out_dir(root, False)
    out: dict[str, dict[str, tuple[tuple[int, int], ...]]] = {}
    for a in ARMS:
        per: dict[str, list[tuple[int, int]]] = {k: [] for k in HELD_OUT}
        for seed in ((None,) if a == "start" else settings.seeds):
            path = base / SC.score_label(a, seed, False) / "R.jsonl"
            if not path.exists():
                raise CaptureError(f"held-out by kind: {_rel(path)} is missing (run "
                                   "scripts/gather_post11.sh)")
            n = dict.fromkeys(HELD_OUT, 0)
            won = dict.fromkeys(HELD_OUT, 0)
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r["kind"] in n:
                    n[r["kind"]] += 1
                    won[r["kind"]] += bool(r["success"])
            for k in HELD_OUT:
                per[k].append((won[k], n[k]))
        out[a] = {k: tuple(v) for k, v in per.items()}
    return out


def kind_cell_problems(values: dict[str, dict[str, tuple[float, ...]]],
                       counted: dict[str, dict[str, tuple[tuple[int, int], ...]]]
                       ) -> list[str]:
    """Pure: every printed per-kind cell that isn't its own kind's successes over its
    episodes, to the printed 0.1 (so H1 and H3 swapped, or moved against each other,
    in one row is caught)."""
    out = []
    for a, kinds in values.items():
        for k, vs in kinds.items():
            got = counted[a][k]
            if len(got) != len(vs):
                out.append(f"{REPORT_ARM[a]} {k}: {len(vs)} seeds printed, {len(got)} scored")
                continue
            for i, (v, (won, n)) in enumerate(zip(vs, got, strict=True)):
                if not n or abs(v - 100 * won / n) > 0.05 + 1e-9:
                    out.append(f"{REPORT_ARM[a]} seed {i + 1} {k}: printed {v:g}%, "
                               f"scored {won} of {n}")
    return out


def parse_heldout_kinds(text: str, settings: Settings, prim: dict[str, Primary],
                        root: Path | None = ROOT) -> HeldOutKinds:
    """Descriptive's per-kind held-out table (``arm seed H1 H2 H3 H4``). Each cell is
    checked to be k of the kind's tasks (primary 1's tasks over the four kinds), each
    seed's four kinds against primary 1's seed value, and H1+H3 and H2+H4 against the
    pooled table above it. Those three are sums over a pool, so each cell is also
    checked against its own kind's successes counted from the scorings under ``root``
    (:func:`kind_successes`, :func:`kind_cell_problems`; ``root=None`` skips it)."""
    lines = section(text, DESCRIPTIVE)
    where = f"{DESCRIPTIVE}, held-out by kind"
    p = prim["1"]
    if p.tasks % len(HELD_OUT):
        raise CaptureError(f"{where}: {p.tasks} tasks don't split over {len(HELD_OUT)} kinds")
    n = p.tasks // len(HELD_OUT)
    by_arm = _seed_rows(table(lines, KIND_HEADS, where), settings.seeds, where)
    pooled = _seed_rows(table(lines, POOLED_HEADS, where), settings.seeds, where)
    values: dict[str, dict[str, tuple[float, ...]]] = {}
    for a, rs in by_arm.items():
        cells = {k: tuple(pct_cell(r[2 + j], f"{where}, {r[0]} {r[1]} {k}") for r in rs)
                 for j, k in enumerate(HELD_OUT)}
        for k, vs in cells.items():
            for v in vs:
                if abs(v - 100 * round(v * n / 100) / n) > 0.05 + 1e-9:
                    raise CaptureError(f"{where}: {REPORT_ARM[a]} {k} {v}% is no count of {n}")
        for i, r in enumerate(rs):
            four = [cells[k][i] for k in HELD_OUT]
            if abs(mean(four) - p.seeds[a][i]) > 0.55 + 1e-9:
                raise CaptureError(f"{where}: {r[0]} {r[1]}'s kinds {four} don't give "
                                   f"primary 1's {p.seeds[a][i]:g}")
            q = pooled[a][i]
            for name, (x, y), cell in (("H1+H3", ("H1", "H3"), q[2]),
                                       ("H2+H4", ("H2", "H4"), q[3])):
                got = pct_cell(cell, f"{where}, {r[0]} {r[1]} {name}")
                if abs((cells[x][i] + cells[y][i]) / 2 - got) > 0.1 + 1e-9:
                    raise CaptureError(f"{where}: {r[0]} {r[1]}'s {x} and {y} don't give "
                                       f"{name} {got}%")
        if abs(mean(mean(cells[k]) for k in HELD_OUT) - p.means[a]) > 0.1 + 1e-9:
            raise CaptureError(f"{where}: {REPORT_ARM[a]}'s kinds don't give primary 1's "
                               f"mean {p.means[a]}")
        values[a] = cells
    if root is not None:
        bad = kind_cell_problems(values, kind_successes(settings, root))
        if bad:
            raise CaptureError(f"{where}: not the scorings' own counts: " + "; ".join(bad))
    return HeldOutKinds(n, settings.seeds, values)


def zero_kinds(hk: HeldOutKinds) -> list[str]:
    """Pure: the kinds where every arm scored 0 on every seed."""
    return [k for k in HELD_OUT if all(v == 0 for a in ARMS for v in hk.values[a][k])]


def heldout_kinds_title(hk: HeldOutKinds) -> str:
    """Pure. When every kind RL scored on is outside the all-zero kinds and those are
    the rest: RL's held-out success came entirely from the kinds it scored on, and on the
    others every arm scored 0 on every seed."""
    zero = zero_kinds(hk)
    rl = [k for k in HELD_OUT if hk.mean("rl", k) > 0]
    if zero and rl and sorted(zero + rl) == sorted(HELD_OUT):
        return (f"RL's held-out success came entirely from {join_names(rl)}; on "
                f"{join_names(zero)} every arm scored 0 on every seed")
    if zero:
        return f"On {join_names(zero)} every arm scored 0 on every seed"
    best = max(HELD_OUT, key=lambda k: hk.mean("rl", k))
    return f"RL's held-out success by kind: highest on {best}"


def heldout_kinds_subtitle(hk: HeldOutKinds) -> str:
    return (f"Success on test, from the request, {hk.tasks} tasks per kind. Mark: the mean "
            f"of the {number_word(len(hk.seeds))} seeds (the start is one model); short "
            "ticks: each seed. Held-out success is the mean of the four kinds. H1 and H3 "
            "test the new dependency documents -> share; H2 and H4, event -> create."
            + (" Shaded: a kind where every arm scored 0 on every seed." if zero_kinds(hk)
               else ""))


def kind_head(k: str) -> str:
    return f"{k}: {HELD_OUT_DEPENDENCY[k]}"


def heldout_kinds_alt(hk: HeldOutKinds) -> str:
    parts = [f"{k} ({HELD_OUT_ASKS[k]}; {HELD_OUT_DEPENDENCY[k]}): "
             + "; ".join(f"{PROSE_ARM[a]} {hk.mean(a, k):.1f}" for a in ARMS)
             for k in PANEL_ORDER]
    return (heldout_kinds_title(hk) + ". " + heldout_kinds_subtitle(hk) + " Seed means, "
            "percent. " + ". ".join(parts) + ".")


def heldout_kinds_drawn(hk: HeldOutKinds) -> tuple[tuple[str, str], ...]:
    out = []
    for k in PANEL_ORDER:
        for a in ARMS:
            vs = hk.values[a][k]
            out.append((f"{k}, {PROSE_ARM[a]}", f"{hk.mean(a, k):.1f}" if a == "start" else
                        f"{hk.mean(a, k):.1f} (seed mean of "
                        + ", ".join(f"{v:.1f}" for v in vs) + ")"))
    return tuple(out)


ZERO_NOTE = "every arm 0.0, every seed"


def figure_heldout_by_kind(theme: Theme, hk: HeldOutKinds, out: Path | None = None) -> Path:
    pal = check_palette(theme)
    W = 12.4
    # two pairs of panels (KIND_GROUPS), a gap column between them
    fig, grid = plt.subplots(1, 5, figsize=(W, 5.3), sharey=True,
                             gridspec_kw=dict(wspace=0.16, width_ratios=[1, 1, 0.2, 1, 1]))
    grid[2].set_visible(False)
    axes = [grid[0], grid[1], grid[3], grid[4]]
    order = list(ARMS)
    ypos = {a: len(order) - 1 - i for i, a in enumerate(order)}
    zeros = zero_kinds(hk)
    for ax, k in zip(axes, PANEL_ORDER, strict=True):
        zero = k in zeros
        if zero:
            ax.axvspan(-4, 108, color=theme.muted, alpha=0.07 if theme.name == "light"
                       else 0.12, lw=0)
        for a in order:
            y = ypos[a]
            vs = hk.values[a][k]
            m = hk.mean(a, k)
            if a != "start":
                for sv in vs:
                    ax.plot([sv, sv], [y - 0.16, y + 0.16], color=text_colour(a, pal),
                            lw=1.0, alpha=0.5, zorder=3)
            ax.plot(m, y, zorder=4, **marker(a, pal))
            if not zero:
                # the mean's value right above its own mark, clear of the seed ticks
                ax.annotate(f"{m:.1f}", (m, y), xytext=(0, 8.5), textcoords="offset points",
                            va="bottom", ha="center", fontsize=9, color=text_colour(a, pal),
                            fontweight="bold")
        if zero:
            ax.text(54, -0.45, ZERO_NOTE, ha="center", va="center", fontsize=9.5,
                    color=theme.secondary, style="italic")
        ax.set_xlim(-4, 108)
        ax.set_xticks(range(0, 101, 50))
        ax.set_xticklabels([f"{t}%" for t in range(0, 101, 50)])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("success on test", fontsize=9.5)
    # each panel's head, from the post's section 2 table: the kind and its new
    # dependency (bold), then what it asks; every head's first line on one baseline
    panel_in = axes[0].get_position().width * W
    heads = {k: [(x, 10.5, True) for x in _wrap_sans(kind_head(k), panel_in, 10.5)]
             + [(x, 9.0, False) for x in _wrap_sans(HELD_OUT_ASKS[k], panel_in, 9.0)]
             for k in PANEL_ORDER}
    tallest = max(sum(size * 1.35 for _, size, _ in h) for h in heads.values()) + 6.0
    for ax, k in zip(axes, PANEL_ORDER, strict=True):
        y = tallest
        for text_, size, bold in heads[k]:
            y -= size * 1.35
            ax.annotate(text_, (0, 1), xycoords="axes fraction", xytext=(0, y),
                        textcoords="offset points", ha="left", va="bottom", fontsize=size,
                        fontweight="bold" if bold else "normal",
                        color=theme.ink if bold else theme.secondary)
    # the pair's heading over its two panels, with a rule under it
    group_pt = 22.0
    for gi, (name, _) in enumerate(KIND_GROUPS):
        left, right = axes[2 * gi], axes[2 * gi + 1]
        x0 = left.get_position().x0
        x1 = right.get_position().x1
        top = left.get_position().y1 * fig.get_size_inches()[1] * 72 + tallest
        H = fig.get_size_inches()[1] * 72
        fig.text(x0, (top + 9) / H, f"new dependency: {name}", ha="left", va="bottom",
                 fontsize=11, fontweight="bold", color=theme.ink)
        fig.add_artist(Line2D([x0, x1], [(top + 5) / H] * 2, color=theme.secondary, lw=0.8))
    axes[0].set_yticks([ypos[a] for a in order])
    # the post's names, as main-result's rows
    axes[0].set_yticklabels([MAIN_ROW[a] for a in order], fontsize=10.5, linespacing=1.15)
    for tick, a in zip(axes[0].get_yticklabels(), order, strict=True):
        tick.set_color(text_colour(a, pal))
        if a == "rl":
            tick.set_fontweight("bold")
    axes[0].set_ylim(-0.75, len(order) - 0.3)
    top_text(fig, heldout_kinds_title(hk), heldout_kinds_subtitle(hk), theme, width_in=12.0,
             gap_in=0.15 + (tallest + group_pt) / 72)
    return save_both(fig, "heldout-by-kind", theme, out)


# --------------------------------------------------------------------------
# F8: the verdict as a flowchart (epstats.VERDICT_RULES; the path the report took)
# --------------------------------------------------------------------------

def verdict_steps() -> list[tuple[str, list[str], list[str]]]:
    """(outcome, conditions that must hold, conditions that must not all hold), in
    VERDICT_RULES' order, each as COND_TEXT words it. Pure."""
    return [(name, list(need), list(not_all)) for name, need, not_all in ES.VERDICT_RULES]


# conditions the flowchart leaves out: existence checks ("a reading was made"), not tests
# a reader weighs
FLOW_HIDDEN = ("oracle_read",)


def plain_cond(key: str) -> str:
    """A condition as the flowchart words it: epstats.COND_TEXT with the report's margin
    spelled out, "(held-out)" dropped (every test reads held-out success) and the
    filtered-SFT arm under the post's name for it (LABEL). Pure."""
    t = ES.COND_TEXT[key].replace("+/-M", f"+/-{ES.MARGIN:g} points")
    t = t.replace(REPORT_ARM["success"], LABEL["success"])
    return t.replace(" (held-out)", "").removeprefix("precondition: ")


def verdict_flow_title(v: VerdictRead) -> str:
    return ("The tests run in a fixed order and the first that holds is the verdict; here, "
            f"{v.outcome}")


def verdict_flow_subtitle() -> str:
    return ("Every test reads held-out success. 'differs' needs the 95% interval off 0 and "
            f"every seed pair agreeing; 'matches': inside +/-{ES.MARGIN:g} points. "
            "Highlighted: the path this result took, with each test's reading as the report "
            "prints it.")


EXTRAS_HEAD = "Then one more reading and two qualifiers, added to any outcome:"
EXTRA_ROLES = ("reading", "qualifier", "qualifier")  # verdict_extras' items, in order


def verdict_extras(v: VerdictRead, window: int) -> list[tuple[str, str]]:
    """The reading and the two qualifiers added beside any outcome (EXTRA_ROLES), in
    plain words, each with the key it shows in the verdict string. Pure."""
    second = v.line[len(v.line.split(" (")[0]) + 2:].split(")")[0]
    return [(f"Scripted demonstrations against {PROSE_ARM['success']} (oracle-SFT - "
             f"{LABEL['success']}): differs above adds '{ES.HELPED}'; matches adds "
             f"'{ES.SOURCE_SAME}'; otherwise '{ES.CANT}'", second),
            (f"'{ES.TRAINED_ONLY}': added when RL - {LABEL['success']} differs above on the "
             "trained chains but not on held-out", ES.TRAINED_ONLY),
            (f"'{ES.STILL_IMPROVING}': added when RL's training reward still rises over its "
             f"last {window} steps (the slope's 95% interval and every seed above 0)",
             ES.STILL_IMPROVING)]


def verdict_flow_alt(v: VerdictRead, window: int) -> str:
    parts = []
    for k, (name, need, not_all) in enumerate(verdict_steps()[:-1], 1):
        need = [c for c in need if c not in FLOW_HIDDEN]
        s = f"Test {k}: " + "; ".join(plain_cond(c) for c in need)
        if not_all:
            s += "; and not: " + "; ".join(plain_cond(c) for c in not_all)
        parts.append(f"{s}; if it holds, {name}")
    extras = "; ".join(t for t, _ in verdict_extras(v, window))
    return (verdict_flow_title(v) + ". " + verdict_flow_subtitle() + " First the "
            f"precondition ({plain_cond('pre')}); if it fails, an RL-ahead outcome reads "
            f"'{ES.LOOP}'. " + ". ".join(parts) + f". Otherwise {ES.CANT}. {EXTRAS_HEAD} "
            f"{extras}. The report's verdict: {v.line}.")


def figure_verdict_flow(theme: Theme, v: VerdictRead, window: int,
                        out: Path | None = None) -> Path:
    pal = check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    hi = ink  # the path taken: ink, heavier (orange is RL's, not a highlight)
    del pal
    W = 12.0
    fig, ax = canvas(W, 14.0)
    y = header(ax, 0.2, 13.8, verdict_flow_title(v), verdict_flow_subtitle(), theme, W - 0.4)
    sx, sw = 0.35, 6.6
    vx, vw = sx + sw + 1.05, 3.6
    lh = 0.27

    def mark(k):
        return "yes" if v.held[k] else "no"

    # the precondition
    top = y - 0.35
    h = 0.25 + lh + 0.25
    box(ax, sx, top - h, sw, h, hi, lw=2.0)
    ax.text(sx + 0.2, top - 0.25, "First: the precondition", ha="left", va="center",
            fontsize=10.5, fontweight="bold", color=ink)
    ax.text(sx + 0.45, top - 0.25 - lh, plain_cond("pre") + f"   [{mark('pre')}]",
            ha="left", va="center", fontsize=10, color=sec)
    yc = top - h / 2
    pre_no = not v.held["pre"]
    arrow(ax, sx + sw, yc, vx, yc, hi if pre_no else muted, lw=2.0 if pre_no else 1.5)
    ax.text((sx + sw + vx) / 2, yc + 0.17, "no", ha="center", fontsize=10,
            color=hi if pre_no else muted)
    box(ax, vx, yc - 0.45, vw, 0.9, hi if pre_no else muted, fill=tint(theme) if pre_no
        else "none", lw=2.6 if pre_no else 1.2)
    for j, line in enumerate(_wrap_sans(f"an RL-ahead outcome reads '{ES.LOOP}'", vw - 0.3,
                                        10)):
        ax.text(vx + vw / 2, yc + 0.12 - 0.24 * j, line, ha="center", va="center",
                fontsize=10, color=ink if pre_no else sec,
                fontweight="bold" if pre_no else "normal")
    prev = top - h
    taken_outcome = v.outcome
    steps = verdict_steps()
    reached = v.held["pre"]
    top = prev - 0.55
    arrow(ax, sx + sw / 2, prev, sx + sw / 2, top, hi if v.held["pre"] else muted,
          lw=2.0 if v.held["pre"] else 1.4)
    ax.text(sx + sw / 2 + 0.12, (prev + top) / 2, "yes", ha="left", va="center",
            fontsize=10, color=hi if v.held["pre"] else muted)
    bottom = top
    for k, (name, need, not_all) in enumerate(steps):
        last = k == len(steps) - 1
        on_path = reached
        holds = name == taken_outcome
        if last:
            yc = prev - 0.55
            col = hi if on_path else sec
            ax.plot([sx + sw / 2, sx + sw / 2], [prev, yc], color=col,
                    lw=2.0 if on_path else 1.4)
            arrow(ax, sx + sw / 2, yc, vx, yc, col, lw=2.0 if on_path else 1.4)
            ax.text((sx + sw + vx) / 2, yc + 0.17, "none held", ha="center", fontsize=10,
                    color=col)
            box(ax, vx, yc - 0.3, vw, 0.6, hi if holds else theme.axis,
                fill=tint(theme) if holds else "none", lw=2.6 if holds else 1.1)
            ax.text(vx + vw / 2, yc, name, ha="center", va="center", fontsize=11,
                    fontweight="bold", color=ink if holds else sec)
            bottom = yc - 0.3
            break
        need = [c for c in need if c not in FLOW_HIDDEN]
        lines = [(f"Test {k + 1}: " + ("do all of these hold?" if len(need) > 1 else
                                       "does this hold?"), None)]
        lines += [(plain_cond(c), c) for c in need]
        if not_all:
            lines += [("and does this not hold?", None)] + [(plain_cond(c), c)
                                                             for c in not_all]
        h = 0.25 + lh * (len(lines) - 1) + 0.25
        if k:
            col = hi if on_path else sec
            arrow(ax, sx + sw / 2, prev, sx + sw / 2, top, col, lw=2.0 if on_path else 1.4)
            ax.text(sx + sw / 2 + 0.12, (prev + top) / 2, "no", ha="left", va="center",
                    fontsize=10, color=col)
        box(ax, sx, top - h, sw, h, hi if on_path else theme.axis,
            lw=2.2 if on_path else 1.1)
        yy = top - 0.25
        for j, (line, c) in enumerate(lines):
            headline = c is None
            text = line + (f"   [{mark(c)}]" if c and on_path else "")
            ax.text(sx + 0.2 + (0 if headline else 0.25), yy, text, ha="left", va="center",
                    fontsize=10.2, fontweight="bold" if j == 0 else "normal",
                    color=ink if headline else sec)
            yy -= lh
        yc = top - h / 2
        col = hi if (on_path and holds) else sec
        arrow(ax, sx + sw, yc, vx, yc, col, lw=2.0 if on_path and holds else 1.4)
        ax.text((sx + sw + vx) / 2, yc + 0.17, "yes", ha="center", fontsize=10, color=col)
        lines_o = _wrap_sans(name, vw - 0.3, 10.5)
        vh = 0.3 + 0.24 * len(lines_o)
        box(ax, vx, yc - vh / 2, vw, vh, hi if holds and on_path else theme.axis,
            fill=tint(theme) if holds and on_path else "none",
            lw=2.6 if holds and on_path else 1.1)
        for j, line in enumerate(lines_o):
            ax.text(vx + vw / 2, yc + 0.12 * (len(lines_o) - 1) - 0.24 * j, line,
                    ha="center", va="center", fontsize=10.5, fontweight="bold",
                    color=ink if holds and on_path else sec)
        if holds:
            reached = False
        prev = top - h
        top = prev - 0.5
    # the second dimension and the qualifiers
    yy = bottom - 0.6
    ax.text(0.2, yy, EXTRAS_HEAD, ha="left",
            va="center", fontsize=10.5, fontweight="bold", color=ink)
    yy -= 0.32
    items = verdict_extras(v, window)
    second = items[0][1]
    if len(items) != len(EXTRA_ROLES):
        raise CaptureError("verdict flow: the extras and their roles differ in number")
    for role, (text, key) in zip(EXTRA_ROLES, items, strict=True):
        on = key in v.line
        lines = _wrap_sans(f"{role}: " + text + (f"   [here: {key}]" if on and key == second else
                                   "   [added]" if on else "   [not added]"), W - 0.9,
                           10)
        for j, line in enumerate(lines):
            ax.text(0.45, yy - 0.22 * j, line, ha="left", va="center", fontsize=10,
                    color=hi if on else sec, fontweight="bold" if on else "normal")
        yy -= 0.22 * len(lines) + 0.12
    yy -= 0.1
    for j, line in enumerate(_wrap_sans(f"The report's verdict: {v.line}", W - 0.6, 10.5)):
        ax.text(0.2, yy - 0.24 * j, line, ha="left", va="center", fontsize=10.5,
                fontweight="bold", color=ink)
    yy -= 0.24 * j + 0.3
    ax.set_ylim(yy, 14.0)
    fig.set_size_inches(W, 14.0 - yy)
    return save_both(fig, "verdict-flow", theme, out)


# --------------------------------------------------------------------------
# verdict-path: the main text's short version of F8, only the path this experiment took
# (the full rules are in the appendix, as a table)
# --------------------------------------------------------------------------

PATH_TITLE = "How was the verdict reached?"
PATH_SUBTITLE = "Each rule reads held-out success; the first test that holds decides"
PATH_PRE = "required before any 'RL ahead' verdict"
PATH_FREE = "'free': demonstrations a script wrote at no cost in tries"
PATH_WHERE = "Validation and reproducibility"
PATH_FOOTER = f"The path this experiment took. Tests 2–5 and the other outcomes: {PATH_WHERE}."
CONTROL_PROSE = "shuffled-reward control"  # the post's name for it in prose
PATH_BOTH = "holds only with both answers as shown"
# the precondition does not gate the tests (they run either way): it decides whether an
# RL-ahead outcome stands or reads epstats.LOOP
PATH_ALLOWED = "yes, so an 'RL ahead' verdict is allowed"


@dataclass(frozen=True)
class PathStep:
    question: str
    answer: bool  # the condition as the verdict table read it
    label: str  # the difference, e.g. "RL - control"
    diff: Diff
    pairs_note: str  # what the seed pairs say
    note: str = ""


@dataclass(frozen=True)
class VerdictPath:
    pre: PathStep  # the precondition
    test1: tuple[PathStep, PathStep]  # Test 1's two conditions, read together
    tests: int  # VERDICT_RULES' tests before "none held"
    verdict: str


def _pairs(d: Diff) -> str:
    return ", ".join(f"{x:+.0f}" for x in d.pairs)


def verdict_path(v: VerdictRead, prim: dict[str, Primary]) -> VerdictPath:
    """The path this experiment took through VERDICT_RULES: the precondition, then Test 1's
    two conditions (RL - filter-and-imitate differs above; RL - oracle-SFT does not), each
    with primary 1's difference. The figure draws only this path, so anything else in the
    verdict table or the differences raises. Pure."""
    first, need, not_all = ES.VERDICT_RULES[0]
    if (first, need, not_all) != (ES.AHEAD_FREE, ("sft_above", "oracle_read"),
                                  ("oracle_above",)):
        raise CaptureError("verdict-path: VERDICT_RULES' first test is not the one drawn")
    if v.outcome != first:
        raise CaptureError(f"verdict-path: the outcome is {v.outcome!r}, not the first "
                           f"test's {first!r}; this figure draws only that path")
    if not v.held["pre"]:
        raise CaptureError("verdict-path: the precondition does not hold")
    if not (v.held["sft_above"] and v.held["oracle_read"]) or v.held["oracle_above"]:
        raise CaptureError("verdict-path: Test 1's conditions are not as drawn")
    one = prim["1"]

    def diff(a: str, b: str) -> Diff:
        name = f"{SHORT_ARM[a]} - {SHORT_ARM[b]}"
        if name not in one.diffs:
            raise CaptureError(f"verdict-path: primary 1 has no {name!r}")
        return one.diffs[name]

    ctrl, sft, orc = diff("rl", "control"), diff("rl", "success"), diff("rl", "oracle")
    if not (ctrl.lo > 0 and every_seed(ctrl)):  # epstats.precondition, on the printout
        raise CaptureError(f"verdict-path: {ctrl.name} does not meet the precondition")
    if not (sft.reading == ES.DIFFERS_ABOVE and every_seed(sft)):
        raise CaptureError(f"verdict-path: {sft.name} does not differ above")
    ahead = sum(x > 0 for x in orc.pairs)
    if not (orc.pts < 0 and orc.reading == ES.S.CANT_TELL and ahead):
        raise CaptureError(f"verdict-path: {orc.name} is not below on average with a seed "
                           "ahead, read 'can't tell'")
    n = len(orc.pairs)
    note = (f"below on average, but {number_word(ahead)} seed{'s' if ahead > 1 else ''} of "
            f"{number_word(n)} had RL ahead, so the rules read '{orc.reading}', not "
            f"'{ES.DIFFERS_BELOW}'")
    pre = PathStep(f"Did RL beat the {CONTROL_PROSE}?", v.held["pre"], "RL - control", ctrl,
                   f"every seed pair ahead ({_pairs(ctrl)})")
    t_sft = PathStep(f"Did RL beat {PROSE_ARM['success']}?", v.held["sft_above"],
                     f"RL - {PROSE_ARM['success']}", sft,
                     f"every seed pair ahead ({_pairs(sft)})")
    t_orc = PathStep(f"Did RL also beat {PROSE_ARM['oracle']}?", v.held["oracle_above"],
                     "RL - scripted", orc, f"seed pairs {_pairs(orc)}", note)
    return VerdictPath(pre, (t_sft, t_orc), len(ES.VERDICT_RULES) - 1, v.outcome)


def yes_no(held: bool) -> str:
    return "Yes" if held else "No"


def step_numbers(s: PathStep) -> str:
    """A step's difference as the card prints it. Pure."""
    d = s.diff
    return f"{s.label}: {d.pts:+.1f} points, 95% interval [{d.lo:+.1f}, {d.hi:+.1f}]"


def test1_label(vp: VerdictPath) -> str:
    return f"Test 1 (the first of {number_word(vp.tests)}, in order)"


def verdict_path_caption(vp: VerdictPath) -> str:
    """The post's caption, from the path: which comparisons RL won. Pure."""
    won = [s for s in (vp.pre, *vp.test1) if s.answer]
    lost = [s for s in vp.test1 if not s.answer]
    if [s.diff for s in won] != [vp.pre.diff, vp.test1[0].diff] or lost != [vp.test1[1]]:
        raise CaptureError("verdict-path caption: the path is not two yeses and a no")
    return ("The path this experiment took through the pre-registered rules: RL beat the "
            f"{CONTROL_PROSE} and {PROSE_ARM['success']}, but not {PROSE_ARM['oracle']}, so "
            "the first test held.")


def verdict_path_alt(vp: VerdictPath) -> str:
    def step(s: PathStep) -> str:
        out = f"{s.question} {yes_no(s.answer)}: {step_numbers(s)}; {s.pairs_note}"
        return out + (f"; {s.note}" if s.note else "") + "."

    a, b = vp.test1
    return (f"{PATH_TITLE} {PATH_SUBTITLE}. Three questions down a path, then the verdict. "
            f"The precondition, {PATH_PRE}: {step(vp.pre)} Then {test1_label(vp)}, two "
            f"questions read together: {step(a)} {step(b)} So Test 1 holds. Verdict: "
            f"{vp.verdict} ({PATH_FREE}). {PATH_FOOTER}")


def figure_verdict_path(theme: Theme, vp: VerdictPath, out: Path | None = None) -> Path:
    pal = check_palette(theme)
    del pal
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    W, H = 10.0, 12.0
    fig, ax = canvas(W, H)
    y = header(ax, 0.2, H - 0.2, PATH_TITLE, PATH_SUBTITLE, theme, W - 0.4)
    lh = 0.26
    cx = W / 2

    def card(x, top, w, s: PathStep, tag: str | None = None) -> float:
        """One question card from ``top`` down; returns its bottom."""
        lines = [(f"{step_numbers(s)}; {s.pairs_note}", sec)]
        if s.note:
            lines += [(x_, muted) for x_ in _wrap_sans(s.note, w - 0.7, 9.5)]
        h = 0.25 + (0.26 if tag else 0) + 0.34 + lh * (len(lines) - 1) + 0.25
        box(ax, x, top - h, w, h, ink, lw=1.8)
        yy = top - 0.25
        if tag:
            ax.text(x + 0.22, yy + 0.02, tag, ha="left", va="center", fontsize=9.5,
                    color=muted)
            yy -= 0.26
        ax.text(x + 0.22, yy, s.question, ha="left", va="center", fontsize=11.5,
                fontweight="bold", color=ink)
        aw, ah = 0.62, 0.32
        ay = top - h / 2  # the answer, centred on the card's right
        box(ax, x + w - 0.22 - aw, ay - ah / 2, aw, ah, ink, fill=tint(theme), lw=1.2,
            r=0.06)
        ax.text(x + w - 0.22 - aw / 2, ay, yes_no(s.answer), ha="center", va="center",
                fontsize=11, fontweight="bold", color=ink)
        yy -= 0.34
        for t, c in lines:
            ax.text(x + 0.42, yy, t, ha="left", va="center",
                    fontsize=10 if c == sec else 9.5, color=c,
                    fontstyle="normal" if c == sec else "italic")
            yy -= lh
        return top - h

    def down(y0, y1, label):
        arrow(ax, cx, y0, cx, y1, ink, lw=2.0)
        ax.text(cx + 0.14, (y0 + y1) / 2, label, ha="left", va="center", fontsize=10,
                color=sec)

    # the precondition
    x0, w0 = 0.45, W - 0.9
    top = y - 0.12
    bottom = card(x0, top, w0, vp.pre, tag=f"Precondition: {PATH_PRE}")
    # Test 1: one frame round its two conditions, read together
    ftop = bottom - 0.45
    down(bottom, ftop, PATH_ALLOWED)
    fx, fw = 0.25, W - 0.5
    ax.text(fx + 0.2, ftop - 0.24, test1_label(vp), ha="left", va="center", fontsize=10.5,
            fontweight="bold", color=ink)
    ax.text(fx + fw - 0.2, ftop - 0.24, PATH_BOTH, ha="right", va="center",
            fontsize=9.5, color=muted)
    a, b = vp.test1
    bottom = card(x0, ftop - 0.48, w0, a)
    ax.text(cx, bottom - 0.17, "and", ha="center", va="center", fontsize=10,
            fontweight="bold", color=sec)
    bottom = card(x0, bottom - 0.34, w0, b)
    fbottom = bottom - 0.18
    box(ax, fx, fbottom, fw, ftop - fbottom, sec, lw=1.2, dashed=True, r=0.1)
    # the verdict
    vtop = fbottom - 0.45
    down(fbottom, vtop, "Test 1 holds")
    vh = 0.78
    box(ax, x0, vtop - vh, w0, vh, ink, fill=tint(theme), lw=2.6)
    ax.text(cx, vtop - 0.28, f"Verdict: {vp.verdict}", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=ink)
    ax.text(cx, vtop - 0.56, PATH_FREE, ha="center", va="center", fontsize=9.5,
            color=muted)
    yy = vtop - vh - 0.25
    ax.text(0.2, yy, PATH_FOOTER, ha="left", va="center", fontsize=9.5, color=muted)
    yy -= 0.2
    ax.set_ylim(yy, H)
    fig.set_size_inches(W, H - yy)
    return save_both(fig, "verdict-path", theme, out)


# --------------------------------------------------------------------------
# F9: beyond success (primaries 3-4, the descriptive asking rows)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class AskShortcuts:
    never_ask: tuple[float, float]  # (F5 ask success, F5 twin needless %) of the scripted row
    always_ask: tuple[float, float]


def parse_ask_shortcuts(tasks: str) -> AskShortcuts:
    s = "Shortcut rows on test (scored by the episode checker)"
    rows = {r[0]: r for r in table(section(tasks, s), ["kind", "oracle", "no look-up",
                                                       "memorised", "in head", "never ask",
                                                       "always ask"], s)}

    def p(cell):
        return float(cell.rstrip("%"))
    # a scripted row's twin "success" is never asking; asked needlessly is 100 - that
    return AskShortcuts((p(rows["F5 ask"][5]), 100 - p(rows["F5 twin"][5])),
                        (p(rows["F5 ask"][6]), 100 - p(rows["F5 twin"][6])))


def asks_well(prim, arm: str) -> bool:
    """Pure: every seed of ``arm`` solved more several-match requests than the start and
    asked needlessly on the twins less than the start."""
    s4, s4b = prim["4"].means["start"], prim["4b"].means["start"]
    return all(y > s4 and x < s4b for x, y in zip(prim["4b"].seeds[arm], prim["4"].seeds[arm],
                                                  strict=True))


# §6's two figures (round 7 split beyond-success's three panels in two, each placed under
# the paragraph that introduces it; the arms by the post's names)
RECOVERY_TITLE = ("Filter-and-imitate finished familiar tasks but almost never recovered from "
                  "a failed call")
ASKING_TITLE = "Asking without knowing when: most methods asked on the twins too"
ASKING_PANELS = ("Knowing when to ask", "Guessing versus clarifying")
RL_MEAN_WORDS = "RL mean (no seed sits here)"


def beyond_checks(prim, seeds: tuple[int, ...] = (1, 2, 3)) -> None:
    """Raise :class:`CaptureError` unless the capture says what the figure and its prose
    say: RL is above filter-and-imitate on injected success (the report's reading of RL -
    SFT-s) while filter-and-imitate stays within the margin of 0 ("RL recovers;
    filter-and-imitate almost never does"); scripted demonstrations are the only arm for
    which :func:`asks_well` holds in every seed; and every trained arm's small marks are
    the three seeds the subtitle names, the start's a single model."""
    r3 = prim["3"].diffs["RL - SFT-s"].reading
    sft = PROSE_ARM["success"]
    if r3 != "differs above" or prim["3"].means["success"] >= ES.MARGIN:
        raise CaptureError(f"beyond-success: after a failure, {versus_words(r3, 'RL', sft)} "
                           f"({sft} {prim['3'].means['success']:.1f}); the figure says RL "
                           f"recovers and {sft} almost never does")
    good = [a for a in ARMS if a != "start" and asks_well(prim, a)]
    if good != ["oracle"]:
        raise CaptureError(f"beyond-success: the arms that asked better than the start in "
                           f"every seed are {good}, not only scripted demonstrations")
    if len(seeds) != 3:
        raise CaptureError(f"beyond-success: the subtitle says three seeds, the run has "
                           f"{len(seeds)}")
    for k in ("3", "3b", "4", "4b"):
        if len(prim[k].seeds["start"]) != 1:
            raise CaptureError(f"beyond-success: primary {k}, the start has "
                               f"{len(prim[k].seeds['start'])} runs; the subtitle says one "
                               "model")
        for a in ARMS:
            if a != "start" and len(prim[k].seeds[a]) != len(seeds):
                raise CaptureError(f"beyond-success: primary {k}, {LABEL[a]} has "
                                   f"{len(prim[k].seeds[a])} seeds, not {len(seeds)}")


def ask_errors(prim, ask: Asking) -> dict[str, tuple[float, float]]:
    """(guessed right, asked at the wrong time) as percents of each arm's several-match
    tries, seeds pooled. Pure."""
    n = prim["4"].tasks
    return {a: (100 * ask.guessed[a] / (n * ask.n_seeds[a]),
                100 * ask.wrong_time[a] / (n * ask.n_seeds[a])) for a in ARMS}


def recovery_title(prim) -> str:
    """Pure: RECOVERY_TITLE once its claims hold: filter-and-imitate finished more
    un-injected tasks than the start (the report's reading of SFT-s - start, primary 3b),
    and :func:`beyond_checks`' recovery claim (it stays within the margin of 0 after a
    failure; RL is above it)."""
    d = prim["3b"].diffs["SFT-s - start"]
    if d.reading != "differs above":
        raise CaptureError(f"recovery: {PROSE_ARM['success']} - the start without a failure "
                           f"reads {d.reading!r}; the title says it finished familiar tasks")
    beyond_checks(prim)
    return RECOVERY_TITLE


def recovery_subtitle(prim) -> str:
    return (f"Success on {prim['3b'].tasks:,} test tasks with no failure and on "
            f"{prim['3'].tasks} whose first state change fails once (the arm must retry). "
            "Each arm's mean of three seeds (the start is one model).")


def recovery_caption(prim) -> str:
    """The post's caption, from the means; "hold" checked (scripted demonstrations within
    the margin of their no-failure success, or above it). Pure."""
    def fall(a):
        return f"from {prim['3b'].means[a]:.1f}% to {prim['3'].means[a]:.1f}%"
    o3, o3b = prim["3"].means["oracle"], prim["3b"].means["oracle"]
    if o3 < o3b - ES.MARGIN:
        raise CaptureError(f"recovery caption: scripted demonstrations fell {o3b} -> {o3}")
    return (f"Success without and with one injected failure. {upfirst(PROSE_ARM['success'])} "
            f"falls {fall('success')}; RL {fall('rl')}; scripted demonstrations, which show "
            f"retries, hold at {o3:.1f}%.")


def recovery_alt(prim) -> str:
    rec = "; ".join(f"{PROSE_ARM[a]} {prim['3b'].means[a]:.1f} to {prim['3'].means[a]:.1f}"
                    for a in ARMS)
    return (f"{recovery_title(prim)}. {recovery_subtitle(prim)} A line per arm from its "
            f"success with no failure (left) to its success with the failure injected "
            f"(right), each labelled at its right end. No failure to injected failure: {rec}.")


def figure_recovery(theme: Theme, prim, out: Path | None = None) -> Path:
    pal = check_palette(theme)
    fig, ax1 = plt.subplots(figsize=(8.0, 5.4))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.12, top=0.80)
    ends = []
    for a in ARMS:
        y0, y1 = prim["3b"].means[a], prim["3"].means[a]
        ax1.plot([0, 1], [y0, y1], color=pal[a], lw=1.8,
                 ls=(0, (4, 2)) if a == "unfiltered" else "-", zorder=2)
        ax1.plot([0, 1], [y0, y1], zorder=3, **marker(a, pal, size=7))
        ends.append((y1, a))
    t1 = nice_top(max(max(prim["3b"].means.values()), max(prim["3"].means.values())), 25)
    ys = spread([e[0] for e in ends], t1 * 0.06, -1, t1 * 0.96)
    for (y1, a), ly in zip(ends, ys, strict=True):
        ax1.plot([1.05, 1.13, 1.2], [y1, ly, ly], color=pal[a], lw=0.6)
        ax1.text(1.23, ly, f"{PROSE_ARM[a]} {y1:.1f}", va="center", fontsize=10,
                 color=text_colour(a, pal),
                 fontweight="bold" if a in ("rl", "success") else "normal")
    ax1.set_xlim(-0.15, 2.3)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["no failure", "failure\ninjected"])
    ax1.set_ylim(-t1 * 0.04, t1)
    ax1.set_yticks(range(0, int(t1) + 1, 25))
    ax1.set_yticklabels([f"{t}%" for t in range(0, int(t1) + 1, 25)])
    ax1.set_ylabel("success on test", fontsize=10)
    ax1.grid(axis="x", visible=False)
    top_text(fig, recovery_title(prim), recovery_subtitle(prim), theme, width_in=7.7)
    return save_both(fig, "recovery", theme, out)


def asking_title(prim) -> str:
    """Pure: ASKING_TITLE once "most methods asked on the twins" holds: more than half of
    the arms asked needlessly on at least half the twins (primary 4b's means); and
    :func:`beyond_checks`' claim that only scripted demonstrations asked well."""
    many = [a for a in ARMS if prim["4b"].means[a] >= 50]
    if not 2 * len(many) > len(ARMS):
        raise CaptureError(f"asking: {len(many)} of {len(ARMS)} arms asked needlessly on "
                           "half the twins or more; the title says most")
    beyond_checks(prim)
    return ASKING_TITLE


def asking_subtitle(prim) -> str:
    return (f"Test tasks: {prim['4'].tasks} sharing requests whose name matches several "
            f"people (asking first is required) and their {prim['4b'].tasks} one-match "
            "twins. Large marks: mean of three seeds (the start is one model); small marks: "
            "each seed. RL: its three seeds, its mean hollow.")


def rl_mean_apart(prim) -> None:
    """RL_MEAN_WORDS' claim: no RL seed within the report's margin of RL's mean on both
    axes."""
    mx, my = prim["4b"].means["rl"], prim["4"].means["rl"]
    for x, y in zip(prim["4b"].seeds["rl"], prim["4"].seeds["rl"], strict=True):
        if abs(x - mx) <= ES.MARGIN and abs(y - my) <= ES.MARGIN:
            raise CaptureError(f"asking: an RL seed ({x:g}, {y:g}) sits at its mean "
                               f"({mx:g}, {my:g})")


def rl_guessed(prim, ask: Asking) -> tuple[int, int]:
    """(RL's several-match tries that guessed the right person, its several-match tries):
    the Descriptive table's guessed column summed over RL's seeds (receipt ep-errs), of
    primary 4's tasks (receipt ep-p4) times the seeds, which must be primary 4b's twins'
    count too. Pure."""
    if prim["4"].tasks != prim["4b"].tasks:
        raise CaptureError("asking: the several-match tasks and their twins differ in count")
    if ask.n_seeds["rl"] != len(prim["4"].seeds["rl"]):
        raise CaptureError("asking: RL's Descriptive rows are not its primary-4 seeds")
    return ask.guessed["rl"], prim["4"].tasks * ask.n_seeds["rl"]


def asking_caption(prim, ask: Asking) -> str:
    rl_mean_apart(prim)
    g, n = rl_guessed(prim, ask)
    return ("Success on ambiguous requests against unnecessary questions on their "
            "unambiguous twins; the upper left is best. RL's three seeds landed far apart, "
            "so no seed sits at its mean. Right: how the ambiguous tries went instead; RL "
            f"guessed the right person on {g} of its {n} ambiguous tries without asking, "
            "which never counts as solved.")


def asking_alt(prim, ask, sc, seeds: tuple[int, ...] = (1, 2, 3)) -> str:
    asking = "; ".join(f"{PROSE_ARM[a]} solved {prim['4'].means[a]:.1f}, needless "
                       f"{prim['4b'].means[a]:.1f}" for a in ARMS)
    rl = "; ".join(f"seed {sd} solved {y:g}, needless {x:g}" for sd, x, y in
                   zip(seeds, prim["4b"].seeds["rl"], prim["4"].seeds["rl"], strict=True))
    n = prim["4"].tasks
    errs = "; ".join(f"{PROSE_ARM[a]} {ask.guessed[a]} + {ask.wrong_time[a]} of "
                     f"{n * ask.n_seeds[a]}" for a in ARMS)
    rl_mean_apart(prim)
    p1, p2 = ASKING_PANELS
    return (f"{asking_title(prim)}. {asking_subtitle(prim)} Left, {p1}: solved (up) against "
            "asked needlessly (across); the upper left is best. Each arm's mean, RL's three "
            f"seeds drawn as its main marks and labelled, its mean a hollow mark labelled "
            f"“{RL_MEAN_WORDS}”; scripted rows that never ask and always ask as grey "
            f"crosses. Means: {asking}. RL by seed: {rl}. Scripted never-ask: solved "
            f"{sc.never_ask[0]:g}%, needless {sc.never_ask[1]:g}%; always-ask: solved "
            f"{sc.always_ask[0]:g}%, needless {sc.always_ask[1]:g}%. Right, {p2}: how the "
            "several-match tries went instead, guessed right (solid) and asked at the wrong "
            f"time (hatched), as a share of those tries: {errs}.")


def figure_asking(theme: Theme, prim, ask: Asking, sc: AskShortcuts,
                  seeds: tuple[int, ...] = (1, 2, 3), out: Path | None = None) -> Path:
    beyond_checks(prim, seeds)
    rl_mean_apart(prim)
    pal = check_palette(theme)
    sec, muted = theme.secondary, theme.muted
    fig = plt.figure(figsize=(13.2, 6.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 0.95], wspace=0.62)
    ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(2))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.11, top=0.78)
    # asking: solved (y) against needless (x)
    (nx, ny), (ax_, ay) = sc.never_ask[::-1], sc.always_ask[::-1]
    for x, y in ((nx, ny), (ax_, ay)):
        ax2.plot(x, y, "x", ms=9, mew=2.0, color=muted, zorder=3)
    ax2.text(nx + 2, ny + 9, "scripted: never ask", ha="left", va="bottom", fontsize=9,
             color=muted)
    ax2.text(ax_ - 3, ay + 1, "scripted: always ask", ha="right", va="center",
             fontsize=9, color=muted)
    pts = {}
    for a in ARMS:
        x, y = prim["4b"].means[a], prim["4"].means[a]
        if a == "rl":  # its seeds are the marks; its mean, hollow, sits where none is
            for k, (sx_, sy_) in enumerate(zip(prim["4b"].seeds[a], prim["4"].seeds[a],
                                               strict=True)):
                ax2.plot(sx_, sy_, zorder=4, **marker(a, pal))
                low = sy_ < 20 and sx_ > 10  # a low mark away from the y axis: above it
                ax2.annotate(f"RL seed {seeds[k]}", (sx_, sy_),
                             xytext=(0 if low else 9, 9 if low else 6),
                             textcoords="offset points", ha="center" if low else "left",
                             va="bottom", fontsize=9.5, fontweight="bold", color=pal["rl"])
            ax2.plot(x, y, "o", ms=MARKER_SIZE["o"], mfc="none", mec=pal["rl"], mew=1.8,
                     zorder=4)
            ax2.annotate(RL_MEAN_WORDS, (x, y), xytext=(9, 0), textcoords="offset points",
                         ha="left", va="center", fontsize=9.5, color=pal["rl"])
            continue
        if len(prim["4"].seeds[a]) > 1:
            for sx_, sy_ in zip(prim["4b"].seeds[a], prim["4"].seeds[a], strict=True):
                ax2.plot(sx_, sy_, zorder=2, **marker(a, pal, faint=True, size=5))
        ax2.plot(x, y, zorder=4, **marker(a, pal))
        pts[a] = (x, y)
    # labels left of their marks; the ones that share a corner go to a spread column
    crowd = sorted((a for a in pts if pts[a][0] > 50 and pts[a][1] < 30),
                   key=lambda a: pts[a][1])
    for a, ly in zip(crowd, spread([pts[a][1] for a in crowd], 5.5, 2, 30), strict=True):
        x, y = pts[a]
        ax2.plot([x - 2, 56, 54], [y, ly, ly], color=pal[a], lw=0.6)  # left of 56%'s seed
        ax2.text(53, ly, PROSE_ARM[a], ha="right", va="center", fontsize=9.5,
                 color=text_colour(a, pal))
    for a in pts:
        if a in crowd:
            continue
        x, y = pts[a]
        if a == "oracle":  # under its mark, two lines, clear of RL seed 1 to its right
            ax2.text(x + 5, y - 4, MAIN_ROW[a], ha="left", va="top", fontsize=9.5,
                     color=text_colour(a, pal), zorder=5, linespacing=1.15)
            continue
        ax2.text(x + (3 if x < 50 else -3), y + {"success": -6}.get(a, 0), PROSE_ARM[a],
                 ha="left" if x < 50 else "right", va="center", fontsize=9.5,
                 color=text_colour(a, pal), zorder=5)
    every = [v for a in ARMS for k in ("4", "4b") for v in (prim[k].means[a],
                                                             *prim[k].seeds[a])]
    t2 = nice_top(max(every + [*sc.never_ask, *sc.always_ask]), 25, room=1.0)
    ax2.set_xlim(-t2 * 0.04, t2 * 1.04)
    ax2.set_ylim(-t2 * 0.04, t2 * 1.06)
    for setter in (ax2.set_xticks, ax2.set_yticks):
        setter(range(0, int(t2) + 1, 25))
    ax2.set_xticklabels([f"{t}%" for t in range(0, int(t2) + 1, 25)])
    ax2.set_yticklabels([f"{t}%" for t in range(0, int(t2) + 1, 25)])
    ax2.set_xlabel("asked needlessly (one-match twins)", fontsize=10)
    ax2.set_ylabel("solved (name matches several)", fontsize=10)
    ax2.set_title(ASKING_PANELS[0], loc="left", fontsize=12, pad=20)
    ax2.text(0.035, 0.985, "best: upper left", transform=ax2.transAxes, ha="left", va="top",
             fontsize=9, color=muted)
    # guessed right / asked at the wrong time, % of the several-match tries
    rl_guessed(prim, ask)
    n = prim["4"].tasks
    order = list(ARMS)[::-1]
    t3 = nice_top(max(100 * (ask.guessed[a] + ask.wrong_time[a]) / (n * ask.n_seeds[a])
                      for a in ARMS), 10, room=1.4)
    for i, a in enumerate(order):
        tot = n * ask.n_seeds[a]
        g, w = 100 * ask.guessed[a] / tot, 100 * ask.wrong_time[a] / tot
        col = pal[a]
        ax3.barh(i, g, color=col, height=0.6, alpha=0.9)
        ax3.barh(i, w, left=g, color=col, height=0.6, alpha=0.35, hatch="///",
                 edgecolor=col, lw=0)
        # counts, not rounded percents: a 1-of-225 bar shows ink, and so does its label
        ax3.text(g + w + 1, i, f"{ask.guessed[a]} + {ask.wrong_time[a]} of {tot}",
                 va="center", fontsize=9, color=sec)
    ax3.set_yticks(range(len(order)))
    ax3.set_yticklabels([PROSE_ARM[a] for a in order], fontsize=9.5)
    for tick, a in zip(ax3.get_yticklabels(), order, strict=True):
        tick.set_color(text_colour(a, pal))
    ax3.set_xlim(0, t3)
    ax3.set_xticks(range(0, int(t3) + 1, 20))
    ax3.set_xticklabels([f"{t}%" for t in range(0, int(t3) + 1, 20)])
    ax3.set_xlabel("share of several-match tries", fontsize=10)
    ax3.set_title(ASKING_PANELS[1], loc="left", fontsize=12, pad=20)
    ax3.text(0, 1.015, "solid: guessed right; hatched: asked at the wrong time",
             transform=ax3.transAxes, ha="left", va="bottom", fontsize=9, color=muted)
    ax3.grid(axis="y", visible=False)
    top_text(fig, asking_title(prim), asking_subtitle(prim), theme, width_in=12.8)
    return save_both(fig, "asking", theme, out)


# --------------------------------------------------------------------------
# F10: the budget curve (held-out success at E/4, E/2, E)
# --------------------------------------------------------------------------

BUDGET_WORDS = {"E/4": "a quarter of the budget", "E/2": "half the budget",
                "E": "the full budget"}


def budget_title(b: Budget) -> str:
    """Pure. RL: where its held-out mean peaked, and whether the full budget's interval
    sits below the peak's. filter-and-imitate: 'stayed near zero' when every budget's mean is
    under the report's margin."""
    rl = {x: b.points[("rl", x)] for x in BUDGETS}
    peak = max(BUDGETS, key=lambda x: rl[x][0])
    if peak == "E":
        head = "RL's held-out success rose up to the full budget"
    elif rl["E"][2] < rl[peak][1]:
        head = f"RL's held-out success peaked at {BUDGET_WORDS[peak]} and fell by the full one"
    else:
        head = (f"RL's held-out success had its highest mean at {BUDGET_WORDS[peak]}, "
                "within the intervals of the full one")
    sft = [b.points[("success", x)][0] for x in BUDGETS]
    tail = (f"{PROSE_ARM['success']} stayed near zero" if max(sft) < ES.MARGIN else
            f"{PROSE_ARM['success']} reached {max(sft):.1f}")
    return f"{head}; {tail}"


def budget_tick(b: Budget, n: str) -> str:
    """Pure: a budget's x tick; 'about' when the steps read are not exactly that budget's
    share of E."""
    steps, tries = b.read[n]
    share = {"E/4": 4, "E/2": 2, "E": 1}[n]
    about = "" if tries * share == b.e else "about "
    return f"{tries:,}\n({about}{n}: {steps} steps)"


def improving_fires(b: Budget) -> bool:
    """The "still improving" qualifier by epstats' own rule on the parsed slopes; when the
    verdict line was read, it must agree. Pure."""
    fires = ES.still_improving(b.slope[1:], b.seed_slopes, len(b.seed_slopes))
    if b.line and (ES.STILL_IMPROVING in b.line) != fires:
        raise CaptureError(f"{BUDGET}: the slopes say still improving is {fires}, the "
                           f"verdict line {b.line!r}")
    return fires


def e_vs_half(b: Budget) -> str:
    """Pure: how held-out RL at E compares with E/2. 'lower' only when the intervals do
    not overlap; 'its mean lower' when only the means differ."""
    m, lo, hi, _ = b.points[("rl", "E")]
    m2, lo2, hi2, _ = b.points[("rl", "E/2")]
    if hi < lo2:
        return "lower at E than at E/2 (the intervals do not overlap)"
    if lo > hi2:
        return "higher at E than at E/2 (the intervals do not overlap)"
    return ("its mean lower at E than at E/2, the intervals overlapping" if m < m2 else
            "its mean no lower at E than at E/2")


def budget_subtitle(b: Budget, start: float) -> str:
    """Pure. The training reward's slope (the verdict's "still improving") is drawn in
    reward-vs-heldout, not here."""
    return (f"E = {b.e:,} tries. Bands: 95% intervals; thin lines: each seed. Dashed: the "
            f"start, {start:.1f}.")


def budget_seeds(b: Budget, arm: str, seeds: tuple[int, ...]
                 ) -> list[tuple[int, tuple[float, ...]]]:
    """Per seed, its held-out success at E/4, E/2 and E (the report's per-seed cells, in
    the seeds' order). Pure."""
    cells = [b.points[(arm, x)][3] for x in BUDGETS]
    if any(len(c) != len(seeds) for c in cells):
        raise CaptureError(f"{BUDGET}: {REPORT_ARM[arm]}'s per-seed cells are not "
                           f"{len(seeds)} seeds")
    return [(sd, tuple(c[i] for c in cells)) for i, sd in enumerate(seeds)]


def budget_seed_label(sd: int, vals: tuple[float, ...]) -> str:
    return f"s{sd} {vals[-1]:g}"


def budget_alt(b: Budget, start: float, seeds: tuple[int, ...]) -> str:
    parts = [f"{LABEL[a]} at {x}: {b.points[(a, x)][0]:.1f} [{b.points[(a, x)][1]:.1f}, "
             f"{b.points[(a, x)][2]:.1f}]" for a in ("rl", "success") for x in BUDGETS]
    per = "; ".join(f"seed {sd} " + "/".join(f"{v:g}" for v in vals)
                    for sd, vals in budget_seeds(b, "rl", seeds))
    return (budget_title(b) + ". " + budget_subtitle(b, start) + " " + "; ".join(parts)
            + f". RL's seeds, each a thin line labelled at its end, at E/4, E/2 and E: {per}."
            f" {PROSE_ARM['success'].capitalize()}'s seeds as thin lines, unlabelled.")



def figure_budget_curve(theme: Theme, b: Budget, start: float, seeds: tuple[int, ...],
                        out: Path | None = None) -> Path:
    pal = check_palette(theme)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    if set(b.read) != set(BUDGETS):
        raise CaptureError(f"{BUDGET}: the steps each budget read are unknown")
    xs = [b.read[x][1] for x in BUDGETS]
    ax.plot([0, b.e * 1.03], [start, start], color=pal["start"], lw=1.2, ls=(0, (4, 3)))
    right = [(start, f"start {start:.1f}", "start")]
    for a in ("rl", "success"):
        ys = [b.points[(a, x)][0] for x in BUDGETS]
        lo = [b.points[(a, x)][1] for x in BUDGETS]
        hi = [b.points[(a, x)][2] for x in BUDGETS]
        ax.fill_between(xs, lo, hi, color=pal[a], alpha=0.18, lw=0)
        ax.plot(xs, ys, color=pal[a], lw=2.0)
        ax.plot(xs, ys, **marker(a, pal))
        for _, vals in budget_seeds(b, a, seeds):  # each seed, a thin line
            ax.plot(xs, vals, color=pal[a], lw=0.9, alpha=0.75 if a == "rl" else 0.5,
                    marker="o", ms=2.8, zorder=1.5)
        for x, bud in zip(xs, BUDGETS, strict=True):
            if bud != "E":
                # RL's value right of its marker; filter-and-imitate's above-left of its band's
                # top, clear of the marker, the band and the seed ticks
                hi_ = b.points[(a, bud)][2]
                ax.annotate(f"{b.points[(a, bud)][0]:.1f}",
                            (x, b.points[(a, bud)][0] if a == "rl" else hi_),
                            xytext=(10, 0) if a == "rl" else (-9, 3),
                            textcoords="offset points",
                            ha="left" if a == "rl" else "right",
                            va="center" if a == "rl" else "bottom", fontsize=9,
                            color=pal[a], zorder=6,
                            bbox=None if a == "rl" else dict(  # over its seeds' lines
                                boxstyle="square,pad=0.1", facecolor=theme.surface,
                                edgecolor="none"))
        right.append((ys[-1], f"{LABEL[a]} {ys[-1]:.1f}", a))
    top = nice_top(max(max(v[2], *v[3]) for v in b.points.values()), 10)
    # RL's seeds labelled at their ends, beside the points; the means further right
    rs = budget_seeds(b, "rl", seeds)
    for (sd, vals), ly in zip(rs, spread([v[-1] for _, v in rs], top * 0.06, 0, top),
                              strict=True):
        ax.text(b.e * 1.02, ly, budget_seed_label(sd, vals), color=pal["rl"], fontsize=8.5,
                va="center", ha="left")
    x0 = b.e * 1.12
    for (y, text, a), ly in zip(right, spread([r[0] for r in right], top * 0.08, 0, top),
                                strict=True):
        ax.plot([x0, x0 + b.e * 0.025], [y, ly], color=pal[a], lw=0.6)
        ax.text(x0 + b.e * 0.035, ly, text, color=pal[a], fontsize=10,
                fontweight="normal" if a == "start" else "bold", va="center")
    ax.set_xlim(0, b.e * 1.40)
    ax.set_xticks(xs)
    ax.set_xticklabels([budget_tick(b, n) for n in BUDGETS])
    ax.set_ylim(-top * 0.03, top)
    ax.set_yticks(range(0, int(top) + 1, 10))
    ax.set_yticklabels([f"{t}%" for t in range(0, int(top) + 1, 10)])
    ax.set_xlabel("tries in the environment (episodes)", fontsize=10)
    ax.set_ylabel("held-out success", fontsize=10)
    ax.grid(axis="x", visible=False)
    top_text(fig, budget_title(b), budget_subtitle(b, start), theme, width_in=8.5)
    return save_both(fig, "budget-curve", theme, out)


# --------------------------------------------------------------------------
# reward-vs-heldout (§5): RL's training reward against its held-out success, one axis
# --------------------------------------------------------------------------

REWARD_START = "R"  # the training reward drawn: tries from the request, as test is scored
REWARD_TITLE = ("RL's training reward kept rising to the end; its held-out success peaked "
                "halfway")


def reward_rising(b: Budget, rows, seeds: tuple[int, ...]) -> None:
    """The annotation's claim, "training reward still rising (slope over the last N steps
    > 0 on every seed)": the verdict's own reading (:func:`improving_fires`, every seed's
    slope above 0) and the drawn series' (each RL seed's last-N slope from the request,
    ep-report's Training table), both above 0."""
    if not improving_fires(b) or not all(x > 0 for x in b.seed_slopes):
        raise CaptureError(f"reward-vs-heldout: the verdict's slopes {b.seed_slopes} do not "
                           "say the training reward was still rising")
    drawn = [rows[("rl", sd, REWARD_START)][2] for sd in seeds]
    if not all(x > 0 for x in drawn):
        raise CaptureError(f"reward-vs-heldout: RL's last-{b.window} slopes from the "
                           f"request are {drawn}, not all above 0")


def reward_title(b: Budget, rows, seeds: tuple[int, ...]) -> str:
    """Pure: REWARD_TITLE once both halves hold: :func:`reward_rising`, and RL's held-out
    success highest at E/2 with E's interval below E/2's."""
    reward_rising(b, rows, seeds)
    rl = {x: b.points[("rl", x)] for x in BUDGETS}
    if max(BUDGETS, key=lambda x: rl[x][0]) != "E/2" or not rl["E"][2] < rl["E/2"][1]:
        raise CaptureError("reward-vs-heldout: RL's held-out success did not peak at E/2 and "
                           "fall by E")
    return REWARD_TITLE


def reward_subtitle(b: Budget, start: float, seeds: tuple[int, ...]) -> str:
    return (f"RL, {number_word(len(seeds))} seeds. Line: training reward from the request "
            f"(the share of training tries that succeed), the seeds' mean per {WINDOW} steps, "
            "band their range. Points: held-out success at the saved adapters, 95% "
            f"intervals. Dashed: the start's held-out success, {start:.1f}%.")


def reward_points(b: Budget) -> list[tuple[int, str, float, float, float, str]]:
    """(training step, budget, held-out mean, lo, hi, label) at E/4, E/2 and E; the peak's
    label says so. Pure."""
    peak = max(BUDGETS, key=lambda x: b.points[("rl", x)][0])
    out = []
    for x in BUDGETS:
        m, lo, hi, _ = b.points[("rl", x)]
        out.append((b.read[x][0], x, m, lo, hi, f"{m:.1f}%" + (" (peak)" if x == peak
                                                                else "")))
    return out


def reward_notes(b: Budget, rows, seeds) -> tuple[str, str]:
    """The two annotations: at the peak, at the end. Pure."""
    reward_rising(b, rows, seeds)
    return ("held-out success peaked here",
            f"training reward still rising (slope over the last {b.window} steps > 0 on "
            "every seed)")


def reward_caption(b: Budget, rows, seeds) -> str:
    reward_title(b, rows, seeds)
    pts = {x: s for s, x, *_ in reward_points(b)}
    return (f"Training reward (line) kept climbing to step {pts['E']}, but held-out success "
            f"(points) peaked at step {pts['E/2']} and fell by the end.")


def reward_alt(b: Budget, start: float, rows, seeds: tuple[int, ...]) -> str:
    f = mean(rows[("rl", sd, REWARD_START)][0] for sd in seeds)
    la = mean(rows[("rl", sd, REWARD_START)][1] for sd in seeds)
    pts = "; ".join(f"step {s} ({x}) {m:.1f}% [{lo:.1f}, {hi:.1f}]"
                    for s, x, m, lo, hi, _ in reward_points(b))
    at_peak, at_end = reward_notes(b, rows, seeds)
    return (f"{reward_title(b, rows, seeds)}. {reward_subtitle(b, start, seeds)} One axis, "
            "success as a share of tries, against the training step, with E/4, E/2 and E "
            f"marked over the steps their adapters were saved at. The training reward from "
            f"the request rises from {f:.2f} in the first 10 steps to {la:.2f} in the last 10 "
            f"(seed means); a note at its end: {at_end}. Held-out success: {pts}; a note at "
            f"the peak: {at_peak}.")


def figure_reward_vs_heldout(theme: Theme, series: dict[int, list[tuple[float, float]]],
                             b: Budget, start: float, rows, seeds: tuple[int, ...],
                             out: Path | None = None) -> Path:
    """``series``: RL's windowed training reward from the request per seed
    (:func:`load_training`'s ("rl", "R"))."""
    pal = check_palette(theme)
    c = pal["rl"]
    n = max(s for s, *_ in reward_points(b))
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.12, top=0.72)
    xs = sorted({x for ser in series.values() for x, _ in ser})
    lo, hi, mid = [], [], []
    for x in xs:
        v = [y for ser in series.values() for xx, y in ser if xx == x]
        if len(v) != len(seeds):
            raise CaptureError(f"reward-vs-heldout: step {x} has {len(v)} seeds")
        lo.append(min(v))
        hi.append(max(v))
        mid.append(mean(v))
    ax.fill_between(xs, lo, hi, color=c, alpha=0.16, lw=0)
    ax.plot(xs, mid, color=c, lw=2.2)
    ax.plot([0, n], [start / 100] * 2, color=pal["start"], lw=1.3, ls=(0, (4, 3)))
    ax.text(n * 0.01, start / 100 - 0.035, f"the start, held out: {start:.1f}%", ha="left",
            va="center", fontsize=9.5, color=pal["start"])
    pts = reward_points(b)
    ax.plot([s for s, *_ in pts], [m / 100 for _, _, m, *_ in pts], color=c, lw=1.2,
            ls=(0, (3, 3)), zorder=3)
    peak = max(pts, key=lambda p: p[2])
    for s, _, m, lo_, hi_, lab in pts:
        ax.plot([s, s], [lo_ / 100, hi_ / 100], color=c, lw=2.6, solid_capstyle="butt",
                zorder=4)
        ax.plot(s, m / 100, "o", ms=8.5, mfc=theme.surface, mec=c, mew=2.2, zorder=5)
        up = s == peak[0]  # the peak's label above-right, clear of the falling dashes
        ax.annotate(lab, (s, m / 100), xytext=(10, 5 if up else -2),
                    textcoords="offset points", ha="left", va="bottom" if up else "top",
                    fontsize=10, fontweight="bold", color=c, zorder=6)
    at_peak, at_end = reward_notes(b, rows, seeds)
    ax.annotate(at_peak, (peak[0], peak[3] / 100), xytext=(0, -12),
                textcoords="offset points", ha="center", va="top", fontsize=9.5,
                color=theme.secondary)
    # the line's label and its end note, top right, over the band's last steps
    tail = max(hi[-6:])
    lines = _wrap_sans(at_end, 2.6, 9.5)
    ax.text(xs[-1], tail + 0.04, "\n".join(lines), ha="right", va="bottom", fontsize=9.5,
            color=theme.secondary, linespacing=1.25)
    ax.annotate("training reward, from the request", (xs[-1], tail + 0.04),
                xytext=(0, len(lines) * 9.5 * 1.25 + 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=10, fontweight="bold", color=c)
    mx = (peak[0] + pts[-1][0]) / 2  # under the dashes between the peak and E
    my = (peak[2] + pts[-1][2]) / 200
    ax.text(mx, my - 0.03, "held-out success", ha="center", va="top", fontsize=10,
            fontweight="bold", color=c)
    ax.set_xlim(0, n + 1)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(range(0, n + 1, 10))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("training step", fontsize=10)
    ax.set_ylabel("success (share of tries)", fontsize=10)
    ax.grid(axis="x", visible=False)
    top = ax.secondary_xaxis("top")
    top.set_xticks([s for s, *_ in pts], labels=[x for _, x, *_ in pts])
    top.tick_params(length=3, labelsize=9.5, colors=theme.muted, labelcolor=theme.secondary)
    for s, *_ in pts:
        ax.axvline(s, color=theme.grid, lw=0.9, zorder=0)
    top_text(fig, reward_title(b, rows, seeds), reward_subtitle(b, start, seeds), theme,
             width_in=9.3)
    return save_both(fig, "reward-vs-heldout", theme, out)


# --------------------------------------------------------------------------
# F15: the turn cap (a reading after the results; turncost_diagnose.py's capture)
# --------------------------------------------------------------------------

TURNCOST = OUTPUTS / "followup-turncost-seed1-diagnosis.txt"
TURNCAP_SEEDS = (1, 2)  # the seeds whose held-out success fell from E/2 to E
TURNCAP_HELD = 3  # the seed that held: one line under the panel
WIN_SHAPE = "CCQCCF"  # RL's held-out winning string on seeds 1 and 2
# the three worked rows of the left panel: (label, turn string, outcome). Each is checked
# against the capture: the trained-kind string succeeds in training, the winning shape
# succeeds held out, the second-question string only fails held out
CAP_ROWS = (("trained kind (F1-F4), asks once", "CQCF", "fits: {spare} turns spare"),
            ("held out (H1/H3), RL's winning shape", WIN_SHAPE, "fills the cap; success"),
            ("same, a second question", "CCQCQC", "no final message, so it fails"))
WIN_WHERE = "the episode in §6"  # the winning row's worked example: COMPARE's RL episode
CALL_SHORT = {"search_contacts": "search contacts", "search_documents": "search documents",
              "share_document": "share"}
TURN_LETTER = {"call": "C", "question": "Q", "final": "F"}


@dataclass(frozen=True)
class WinSlots:
    """The winning row's worked example: §6's RL episode, slot by slot."""
    labels: tuple[str, ...]  # one per turn, under its slot
    failed: int  # the failed call's slot (0-based)
    needed: int  # the calls H1 and H3's chain needs
    calls: int  # the calls the episode made


def turncap_needed(text: str) -> int:
    """The calls H1 and H3's chain needs (``tasks --workflows``' chains); the two must
    agree."""
    tm = parse_task_map(TASKS_CAPTURE.read_text(), text)
    n = {len(tm.chains[k]) for k in ("H1", "H3")}
    if len(n) != 1:
        raise CaptureError(f"turn-cap: H1 and H3's chains differ in length ({sorted(n)})")
    return n.pop()


def win_slots(ep: ViewEpisode, needed: int, cap: int) -> WinSlots:
    """Pure: §6's episode as the winning row's labels, once every claim the row and its
    note make is checked: the episode is a success whose turns spell WIN_SHAPE; exactly one
    call failed, a share whose title no search had returned yet and that the later
    successful share does not use (a guessed title); the episode made one call more than
    the chain needs; and that leaves room for exactly one question under the cap."""
    where = f"turn-cap, {ep.task} ({ep.arm}, seed {ep.seed})"
    if ep.arm != "rl":
        raise CaptureError(f"{where}: the winning row's example is RL's episode")
    shape = "".join(TURN_LETTER[t.kind] for t in ep.turns)
    if not ep.success or shape != WIN_SHAPE:
        raise CaptureError(f"{where}: {shape}, success {ep.success}; not a {WIN_SHAPE} win")
    calls = [(i, t, *view_call(t.text, where)) for i, t in enumerate(ep.turns)
             if t.kind == "call"]
    bad = [c for c in calls if call_failed(c[1])]
    if len(bad) != 1 or bad[0][2] != "share_document":
        raise CaptureError(f"{where}: not one failed share")
    fi, _, _, fargs = bad[0]
    later = [a for i, _, nm, a in calls if i > fi and nm == "share_document"]
    searched = any(nm == "search_documents" for i, _, nm, _ in calls if i < fi)
    if searched or not later or later[-1].get("title") == fargs.get("title"):
        raise CaptureError(f"{where}: the failed share's title was not a guess")
    if len(calls) != needed + 1:
        raise CaptureError(f"{where}: {len(calls)} calls, not the {needed} needed plus one")
    if cap - (needed + 1) - 1 != 1:  # the calls, the wasted one, the final message
        raise CaptureError(f"turn-cap: a {cap}-turn cap leaves room for "
                           f"{cap - needed - 2} questions, not one")
    labels = []
    for i, t in enumerate(ep.turns):
        if t.kind == "call":
            nm = view_call(t.text, where)[0]
            short = CALL_SHORT.get(nm, nm.replace("_", " "))
            labels.append(f"{short}, failed\n(guessed title)" if i == fi
                          else short.replace(" ", "\n"))
        else:
            labels.append("question" if t.kind == "question" else "final\nmessage")
    return WinSlots(tuple(labels), fi, needed, len(calls))


def win_note(ws: WinSlots) -> str:
    """The line under the left panel (its claims checked by :func:`win_slots`)."""
    return (f"{number_word(ws.needed).capitalize()} calls are needed; the guessed share "
            f"wastes a {ORDINAL[ws.calls]}, so only one question fits.")


ORDINAL = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}


def turncap_caption(ts: TurnStrings, cap: int, ws: WinSlots) -> str:
    """The post's caption. Its claims checked: on each seed most held-out wins at every
    budget are WIN_SHAPE (the shape that fills the cap), and failures with a second
    question rose from E/2 to E."""
    bars = turncap_bars(ts)
    for s in TURNCAP_SEEDS:
        for b in BUDGETS:
            if not 2 * bars[(s, b)][0] > ts.held[(s, b)].succeed:
                raise CaptureError(f"turn-cap caption: {WIN_SHAPE} is not most of seed {s}'s "
                                   f"held-out wins at {b}")
        if not bars[(s, "E")][1] > bars[(s, "E/2")][1]:
            raise CaptureError(f"turn-cap caption: seed {s}'s second-question failures did "
                               "not rise from E/2 to E")
    seeds = join_names([str(s) for s in TURNCAP_SEEDS])
    return (f"Why more training lowered held-out success on seeds {seeds}. Most of their "
            f"held-out wins used all {number_word(cap)} turns: the {number_word(ws.needed)} "
            f"calls the task needs, a wasted {ORDINAL[ws.calls]} (here §6's failed share) and "
            "one question. By the full budget a second question was common, and the episode "
            f"hit the {cap}-turn cap before the final message. A reading made after the "
            "results, outside the pre-registration.")


@dataclass(frozen=True)
class TurnTable:
    succeed: int
    episodes: int
    rows: tuple[tuple[str, int, int], ...]  # (turn string, successes, failures)

    def count(self, s: str, ok: bool) -> int:
        return sum((w if ok else f) for t, w, f in self.rows if t == s)


@dataclass(frozen=True)
class TurnStrings:
    held: dict[tuple[int, str], TurnTable]  # (rl seed, budget) -> H1+H3 at that budget
    train: dict[int, TurnTable]  # rl seed -> training F1-F4, steps 51-70


def parse_turn_strings(text: str) -> TurnStrings:
    """turncost_diagnose.py's sections 1 and 2 for each ``=== rl-seed<s>`` block: per
    budget, H1+H3's successes and its turn-string table; then training's table. Each
    table's rows are checked to sum to no more than the episodes and the successes."""
    held: dict[tuple[int, str], TurnTable] = {}
    train: dict[int, TurnTable] = {}
    seed = None
    cur: tuple | None = None
    rows: list[tuple[str, int, int]] = []

    def close():
        nonlocal cur, rows
        if cur is None:
            return
        kind, key, ok, n = cur
        if sum(w + f for _, w, f in rows) > n or sum(w for _, w, _ in rows) > ok:
            raise CaptureError(f"turn strings, {key}: the rows exceed the totals")
        t = TurnTable(ok, n, tuple(rows))
        (held if kind == "held" else train)[key] = t
        cur, rows = None, []

    for line in text.splitlines():
        m = re.fullmatch(r"=== (\w+)-seed(\d+)", line)
        if m:
            close()
            seed = int(m.group(2)) if m.group(1) == "rl" else None
            continue
        if seed is None:
            continue
        m = re.fullmatch(r"  (E(?:/\d)?): (\d+) of (\d+) succeed", line)
        if m:
            close()
            cur = ("held", (seed, m.group(1)), int(m.group(2)), int(m.group(3)))
            continue
        m = re.fullmatch(r"2\. training F1-F4, steps 51-70 \((\d+) episodes\)", line)
        if m:
            close()
            cur = ("train", seed, 10 ** 9, int(m.group(1)))
            continue
        m = re.fullmatch(r"    ([CQAF]+)\s+(\d+)\s+(\d+)", line)
        if m and cur is not None:
            rows.append((m.group(1), int(m.group(2)), int(m.group(3))))
        elif cur is not None and not line.startswith("    turns"):
            close()
    close()
    for s in (*TURNCAP_SEEDS, TURNCAP_HELD):
        for b in BUDGETS:
            if (s, b) not in held:
                raise CaptureError(f"turn strings: no rl seed {s} at {b}")
    return TurnStrings(held, train)


def second_question(s: str) -> bool:
    """Pure: the winning shape's first three turns (call, call, question), then a second
    question before the last turn, so the calls left run into the cap."""
    return s.startswith(WIN_SHAPE[:3]) and "Q" in s[3:-1]


def second_question_fails(t: TurnTable) -> tuple[tuple[str, int], ...]:
    """Pure: the failing strings of :func:`second_question`'s shape, with their counts."""
    return tuple((s, f) for s, w, f in t.rows if second_question(s) and f and not w)


def turncap_checks(ts: TurnStrings, cap: int) -> None:
    """The left panel's three strings, against the capture (CAP_ROWS' comment)."""
    trained, win, second = (s for _, s, _ in CAP_ROWS)
    if not all(ts.train[s].count(trained, True) for s in TURNCAP_SEEDS):
        raise CaptureError(f"turn-cap: {trained} doesn't succeed in training")
    if not all(ts.held[(s, b)].count(win, True) for s in TURNCAP_SEEDS for b in BUDGETS):
        raise CaptureError(f"turn-cap: {win} isn't a held-out win at every budget")
    for (s, b), t in ts.held.items():
        if t.count(second, True):
            raise CaptureError(f"turn-cap: {second} succeeds (seed {s}, {b})")
    if len(win) != cap or len(second) != cap or len(trained) >= cap:
        raise CaptureError(f"turn-cap: the strings don't fit a {cap}-turn cap as drawn")


def turncap_bars(ts: TurnStrings) -> dict[tuple[int, str], tuple[int, int]]:
    """Pure: per (seed, budget), (WIN_SHAPE's successes, failures with a second question
    among the printed strings)."""
    return {(s, b): (ts.held[(s, b)].count(WIN_SHAPE, True),
                     sum(n for _, n in second_question_fails(ts.held[(s, b)])))
            for s in TURNCAP_SEEDS for b in BUDGETS}


def held_note(ts: TurnStrings) -> str:
    """Pure: the seed that held: its successes at E, and its most common string at E/2."""
    e, half = ts.held[(TURNCAP_HELD, "E")], ts.held[(TURNCAP_HELD, "E/2")]
    top, w, _ = max(half.rows, key=lambda r: r[1] + r[2])
    asked = "no question" if "Q" not in top else "a question"
    return (f"Seed {TURNCAP_HELD} held: {e.succeed} of {e.episodes} at E; at E/2 its most "
            f"common string was {top}, {w} wins with {asked}.")


def turn_cap() -> int:
    """The turn cap every episode is played under (training and scoring)."""
    from .episodes import MAX_TURNS

    return MAX_TURNS


def user_nothing() -> str:
    """The simulated user's reply on every task that needs no question."""
    from .episodes import USER_NOTHING

    return USER_NOTHING


def turncap_key() -> tuple[tuple[tuple[str, bool, str], ...], ...]:
    """The left panel's key, above the rows, two lines of (letter, cross-hatched, words)."""
    return ((("C", False, "a call"), ("C", True, "cross-hatched C: the call failed"),
             ("F", False, "the final message, which success needs")),
            (("Q", False, f"a question the user answered '{user_nothing()}'"),))


def turncap_title(cap: int) -> str:
    return (f"A held-out win used all {number_word(cap)} turns; one more question left no "
            "turn for the final message")


def turncap_subtitle(ts: TurnStrings, cap: int, read: dict[str, tuple[int, int]]) -> str:
    n = ts.held[(TURNCAP_SEEDS[0], "E")].episodes
    return (f"RL, after the results (not pre-registered). Hatching marks a failure in both "
            f"panels. Left: turns as boxes, the {cap}-turn cap after the last (key above the "
            f"rows). Right: RL's {n} H1 and H3 test episodes per budget, greedy from the "
            "request; counts among each budget's six most common strings; hatched bars, "
            f"failed episodes. E = the full budget, {read['E'][1]:,} tries.")


def second_note(ts: TurnStrings) -> str:
    """Pure: the strings each hatched bar sums where it sums more than one."""
    parts = []
    for s in TURNCAP_SEEDS:
        for b in BUDGETS:
            got = second_question_fails(ts.held[(s, b)])
            if len(got) > 1:
                parts.append(f"seed {s} at {b}: " + ", ".join(f"{x} {n}" for x, n in got))
    return "; ".join(parts)


def turncap_alt(ts: TurnStrings, cap: int, ws: WinSlots) -> str:
    bars = turncap_bars(ts)
    trained, win, second = (s for _, s, _ in CAP_ROWS)
    sp = " ".join

    def seq(s, k):
        return ", ".join(str(bars[(s, b)][k]) for b in BUDGETS)

    return (turncap_title(cap) + ". Hatching marks a failure in both panels. Left: a key "
            "(C a call, filled; a cross-hatched C, a call that failed; Q a question the user "
            f"answered '{user_nothing()}', a plain box; F the final message, outlined in "
            "orange), then three rows of {5} turn slots with the turn cap "
            "after slot {0}. A trained-kind episode {1} leaves {2} slots spare. RL's held-out "
            "win {3} fills all {5}. In the winning row, the second call is a share that "
            "failed on a guessed title, as in section 6's episode; each slot is labelled with "
            "that episode's turn: {6}. With a second question, {4}, slot {0} is a call and the "
            "final message would fall past the cap, so it fails. ".format(
                cap, sp(trained), number_word(cap - len(trained)), sp(win), sp(second),
                number_word(cap), "; ".join(x.replace("\n", " ") for x in ws.labels))
            + win_note(ws) + " "
            + "Right: RL's held-out H1 and H3 episodes by budget (a quarter, half and the "
            "full budget); solid bars, wins; hatched bars, failures. "
            f"Seed {TURNCAP_SEEDS[0]}: winning {win} episodes "
            f"{seq(TURNCAP_SEEDS[0], 0)}; failures with a second question "
            f"{seq(TURNCAP_SEEDS[0], 1)}. Seed {TURNCAP_SEEDS[1]}: {win} wins "
            f"{seq(TURNCAP_SEEDS[1], 0)}; failures with a second question "
            f"{seq(TURNCAP_SEEDS[1], 1)} ({second_note(ts)}). " + held_note(ts))


def figure_turn_cap(theme: Theme, ts: TurnStrings, cap: int, read: dict[str, tuple[int, int]],
                    ws: WinSlots, out: Path | None = None) -> Path:
    """Left: CAP_ROWS as turn slots against the cap; right: :func:`turncap_bars` for
    TURNCAP_SEEDS, one small multiple each; under it :func:`held_note` and
    :func:`second_note`."""
    from matplotlib.patches import FancyBboxPatch

    pal = check_palette(theme)
    rl = pal["rl"]
    W, H = 12.4, 6.4
    fig = plt.figure(figsize=(W, H))
    # the panel grows upward by the key's two lines, at the rows' scale (5.5 units in 0.84)
    key_top = 5.25
    left = fig.add_axes([0.0, 0.02, 0.5, 0.84 * (key_top + 1.0) / 5.5])
    left.set_xlim(0, 5.3)
    left.set_ylim(-1.0, key_top)
    left.axis("off")
    # the mechanism: three rows of turn slots. Hatching means failure only: a question is
    # a plain box (the surface, a solid outline), a call filled, the final message
    # outlined in orange
    bw, gap, x0 = 0.62, 0.08, 0.15
    fill = {"C": tint(theme), "Q": theme.surface, "F": theme.surface}
    edge = {"C": theme.secondary, "Q": theme.secondary, "F": rl}

    def key_box(x, yc, ch, failed, w=0.3, h=0.26):
        left.add_patch(FancyBboxPatch((x, yc - h / 2), w, h,
                                      boxstyle="round,pad=0,rounding_size=0.04", fc=fill[ch],
                                      ec=edge[ch], lw=1.6 if ch == "F" else 1.0))
        if failed:
            left.add_patch(Rectangle((x, yc - h / 2), w, h, fc="none", ec=theme.ink,
                                     hatch="xxx", lw=0, alpha=0.35))
        left.text(x + w / 2, yc, ch, ha="center", va="center", fontsize=9, fontweight="bold",
                  color=rl if ch == "F" else theme.ink, zorder=4,
                  bbox=dict(fc=fill[ch], ec="none", pad=0.8) if failed else None)

    for li, items in enumerate(turncap_key()):
        yc, kx = key_top - 0.22 - li * 0.36, x0
        for ch, failed, words in items:
            key_box(kx, yc, ch, failed)
            t = left.text(kx + 0.38, yc, words, ha="left", va="center", fontsize=9,
                          color=theme.secondary)
            kx += 0.38 + text_width(fig, t) * 5.3 / (0.5 * W) + 0.3
    for i in range(cap):
        left.text(x0 + i * (bw + gap) + bw / 2, 4.3, f"turn {i + 1}", ha="center",
                  va="center", fontsize=8.5, color=theme.muted)
    rule_x = x0 + cap * (bw + gap) - gap / 2
    rows_y = (3.25, 1.95, 0.15)  # the winning row's slot labels need room under it
    left.plot([rule_x, rule_x], [rows_y[-1] - 0.4, 4.15], color=theme.ink, lw=2.2)
    left.text(rule_x, rows_y[-1] - 0.55, "turn cap", ha="center", va="center", fontsize=9,
              fontweight="bold", color=theme.ink)
    trained = CAP_ROWS[0][1]
    for r, (label, s, outcome) in enumerate(CAP_ROWS):
        yb = rows_y[r]
        head = label + ": " + " ".join(s) + (f" ({WIN_WHERE})" if r == 1 else "")
        left.text(x0, yb + 0.68, head, ha="left", va="bottom", fontsize=9.5, color=theme.ink,
                  fontweight="bold")
        for i in range(cap + (1 if r == 2 else 0)):
            x = x0 + i * (bw + gap)
            if i < len(s):
                ch = s[i]
                left.add_patch(FancyBboxPatch(
                    (x, yb), bw, 0.55, boxstyle="round,pad=0,rounding_size=0.06",
                    fc=fill[ch], ec=edge[ch], lw=2.0 if ch == "F" else 1.0))
                if r >= 1 and i == ws.failed:  # the guessed share, cross-hatched as in §6
                    left.add_patch(Rectangle((x, yb), bw, 0.55, fc="none", ec=theme.ink,
                                             hatch="xxx", lw=0, alpha=0.35))
                if r == 1:
                    left.text(x + bw / 2, yb - 0.06, ws.labels[i], ha="center", va="top",
                              fontsize=7.5, color=theme.secondary, linespacing=1.15)
                hatched = r >= 1 and i == ws.failed
                left.text(x + bw / 2, yb + 0.275, ch, ha="center", va="center",
                          fontsize=12, fontweight="bold",
                          color=rl if ch == "F" else theme.ink, zorder=4,
                          bbox=dict(fc=fill[ch], ec="none", pad=1.2) if hatched else None)
            else:
                left.add_patch(Rectangle((x, yb), bw, 0.55, fc="none", ec=theme.muted,
                                         lw=1.0, ls=(0, (3, 2))))
                if i >= cap:
                    left.text(x + bw / 2, yb + 0.275, "F", ha="center", va="center",
                              fontsize=12, color=theme.muted)
        note = outcome.format(spare=cap - len(trained))
        if r == 2:
            note = "F would fall past the cap: " + note
        left.text(x0, yb - (0.5 if r == 1 else 0.1), note, ha="left", va="top", fontsize=9,
                  color=theme.secondary, style="italic")
    left.text(x0, rows_y[-1] - 0.85, win_note(ws), ha="left", va="top", fontsize=9.5,
              color=theme.ink)
    # the measurement: two small multiples, seed 1 over seed 2
    bars = turncap_bars(ts)
    peak = max(v for pair in bars.values() for v in pair)
    top = nice_top(peak, 50, 1.25)
    axes = [fig.add_axes([0.6, 0.52, 0.38, 0.32]), fig.add_axes([0.6, 0.08, 0.38, 0.32])]
    xs = range(len(BUDGETS))
    for ax, s in zip(axes, TURNCAP_SEEDS, strict=True):
        wins = [bars[(s, b)][0] for b in BUDGETS]
        fails = [bars[(s, b)][1] for b in BUDGETS]
        ax.bar([x - 0.19 for x in xs], wins, 0.36, color=rl, label=f"{WIN_SHAPE} successes")
        ax.bar([x + 0.19 for x in xs], fails, 0.36, color="none", edgecolor=rl, hatch="////",
               lw=1.2, label=f"failures (hatched): {' '.join(WIN_SHAPE[:3])}, then a second Q "
               f"before turn {cap}")
        for x, v in zip(xs, wins, strict=True):
            ax.text(x - 0.19, v + top * 0.02, str(v), ha="center", va="bottom", fontsize=9,
                    color=text_colour("rl", pal), fontweight="bold")
        for x, v in zip(xs, fails, strict=True):
            ax.text(x + 0.19, v + top * 0.02, str(v), ha="center", va="bottom", fontsize=9,
                    color=text_colour("rl", pal))
        ax.set_ylim(0, top)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([f"{b} ({read[b][0]} steps)" for b in BUDGETS], fontsize=9.5)
        ax.set_ylabel(f"episodes of {ts.held[(s, 'E')].episodes}", fontsize=9)
        ax.set_title(f"RL seed {s}, H1 and H3", loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=False)
    notes = [held_note(ts), "Seed 2's hatched bar at E sums " + second_note(ts)
             .split(": ", 1)[1] + "."] if second_note(ts) else [held_note(ts)]
    for i, line in enumerate(x for n in notes for x in _wrap_sans(n, 4.8, 8.5)):
        fig.text(0.6, -0.03 - 0.035 * i, line, fontsize=8.5, color=theme.secondary, va="top")
    top_text(fig, turncap_title(cap), turncap_subtitle(ts, cap, read), theme, width_in=12.0)
    return save_both(fig, "turn-cap", theme, out)


# --------------------------------------------------------------------------
# F11: one held-out episode, RL against filter-and-imitate (episode-view, turn by turn)
# --------------------------------------------------------------------------

# (arm, capture); the pre-registered pick: the first held-out task in id order where RL
# and filter-and-imitate differ, seed 1 (the post's section 6)
COMPARE = (("rl", "episode-view-rl-seed1-wf-test-0008.txt"),
           ("success", "episode-view-success-seed1-wf-test-0008.txt"))
COMPARE_KINDS = ("call", "question", "final")


@dataclass(frozen=True)
class ViewTurn:
    n: int
    kind: str  # call, question, final
    tokens: int
    text: str  # what the model wrote
    result: str | None  # the tool's result (a call)
    user: str | None  # the user's reply (a question)


@dataclass(frozen=True)
class ViewEpisode:
    arm: str
    seed: int
    task: str
    family: str
    start: str
    verdict: str
    success: bool
    turns: tuple[ViewTurn, ...]


def _unwrap(parts: list[str]) -> str:
    """Wrapped capture lines joined: a line that ends in a hyphen was broken there (the
    report wraps on hyphens), any other at a space. Pure."""
    out = ""
    for p in parts:
        out += p if not out or out.endswith("-") else " " + p
    return out


def parse_turn_view(text: str, arm: str, seed: int) -> ViewEpisode:
    """An ``episode-view`` capture of a scored episode ("turn N (kind)  T tokens" blocks,
    "-> " results, "user: " replies). Refuses turns out of order, a call without a
    parseable tool call and result, a question without the user's reply, a final message
    that is not last, and a turn count that disagrees with the verdict."""
    from . import episodes as EP

    hits = [(t, b) for t, b in _sections(text) if t.startswith("Episode ")]
    if len(hits) != 1:
        raise CaptureError(f"episode-view: expected one Episode section, found {len(hits)}")
    title, lines = hits[0]
    m = re.fullmatch(r"Episode (\S+) \((\w+)\)", title)
    if not m:
        raise CaptureError(f"episode-view: title {title!r}")
    start = kv(lines, "start", "episode-view")
    vm = re.fullmatch(r"(.+) \(success: (yes|no)\)", kv(lines, "verdict", "episode-view"))
    if not vm:
        raise CaptureError("episode-view: verdict line")
    raw, cur = [], None
    for line in lines:
        hm = re.fullmatch(r"  turn (\d+) \((\w+)\)\s{2,}(\d+) tokens", line)
        if hm:
            cur = [int(hm.group(1)), hm.group(2), int(hm.group(3)), [], [], []]
            raw.append(cur)
            part = 3
        elif cur is not None and line.startswith("     ") and line.strip():
            body = line[5:]
            if body.startswith("-> "):
                part, body = 4, body[3:]
            elif body.startswith("user: "):
                part, body = 5, body[6:]
            cur[part].append(body.strip())
        elif line.strip():
            cur = None
    if not raw:
        raise CaptureError("episode-view: no turns")
    turns = []
    for i, (n, kind, tok, said, res, usr) in enumerate(raw, 1):
        where = f"episode-view turn {n}"
        if n != i or kind not in COMPARE_KINDS or not said:
            raise CaptureError(f"{where}: out of order, kind {kind!r}, or empty")
        result = _unwrap(res) if res else None
        user = _unwrap(usr) if usr else None
        if kind == "call":
            if result is None or user is not None:
                raise CaptureError(f"{where}: a call needs a result and no user reply")
            view_call(_unwrap(said), where)
            json.loads(result)
        elif kind == "question" and (user is None or result is not None):
            raise CaptureError(f"{where}: a question needs the user's reply, no result")
        elif kind == "final" and (i != len(raw) or result or user):
            raise CaptureError(f"{where}: a final message must be last, with no reply")
        turns.append(ViewTurn(n, kind, tok, _unwrap(said), result, user))
    success = vm.group(2) == "yes"
    capped = vm.group(1) == EP.CAPPED[EP.END_TURN_CAP]
    if capped and len(turns) != EP.MAX_TURNS:
        raise CaptureError(f"episode-view: hit the turn cap after {len(turns)} turns, the cap "
                           f"is {EP.MAX_TURNS}")
    if success and turns[-1].kind != "final":
        raise CaptureError("episode-view: a success that does not end in a final message")
    return ViewEpisode(arm, seed, m.group(1), m.group(2), start, vm.group(1), success,
                       tuple(turns))


def view_call(said: str, where: str) -> tuple[str, dict]:
    m = re.fullmatch(r"<tool_call> (\{.*\}) </tool_call>", said)
    if not m:
        raise CaptureError(f"{where}: no tool call in {said[:40]!r}")
    call = json.loads(m.group(1))
    return call["name"], call.get("arguments", {})


def result_words(result: str) -> str:
    """A call's result in a few words: the error, the id or title found, or what changed.
    Pure."""
    r = json.loads(result)
    if "error" in r:
        return f"error: {r['error']}"
    if len(r) != 1:
        return ", ".join(r)
    key, val = next(iter(r.items()))
    if isinstance(val, list):
        if len(val) != 1:
            return f"{len(val)} {key}"
        v = val[0]
        return f"{v['id']} ({v['name']})" if "name" in v else f'"{v["title"]}"'
    if key == "shared":
        return "shared with " + ", ".join(val.get("shared_with", []))
    return key


def call_failed(t: ViewTurn) -> bool:
    return t.kind == "call" and "error" in json.loads(t.result)


def compare_story(ep: ViewEpisode) -> str:
    """Pure: what an episode did after its first failed state change, by rule. 'recovers':
    a failed call, then a search_documents call, then the same tool succeeding, and a
    success. 'keeps asking': two or more questions after the failed call and the turn cap.
    Otherwise the verdict."""
    fail = next((t for t in ep.turns if call_failed(t)), None)
    if fail is None:
        return ep.verdict
    tool = view_call(fail.text, "story")[0]
    after = [t for t in ep.turns if t.n > fail.n]
    calls = [(t, view_call(t.text, "story")[0]) for t in after if t.kind == "call"]
    search = next((t.n for t, name in calls if name == "search_documents"), None)
    redo = next((t for t, name in calls if name == tool and not call_failed(t)
                 and search is not None and t.n > search), None)
    word = tool.split("_")[0]
    if ep.success and redo is not None:
        return f"recovers from the failed {word} by searching the documents and finishes"
    if not ep.success and ep.verdict == "hit the turn cap" and sum(
            t.kind == "question" for t in after) >= 2:
        return "keeps asking and hits the turn cap"
    return ep.verdict


def compare_title(eps: list[ViewEpisode]) -> str:
    return "; ".join(f"{PROSE_ARM[e.arm]} {compare_story(e)}" for e in eps)


def compare_subtitle(eps: list[ViewEpisode]) -> str:
    e = eps[0]
    return (f"The pre-registered episode, {e.task} ({e.family}: "
            f"{FAMILY[e.family].replace(chr(10), ' ')}), seed {e.seed}, both from the request. "
            "A box per turn, every one written by the model, labelled by what the turn is; "
            "cross-hatched: a failed call. Under each box, the call or the question, and the "
            "tool's result or the user's reply. Outlined: the turn after each "
            f"model's document search, where they part. Episodes end after {_max_turns()} "
            "turns.")


def _max_turns() -> int:
    from . import episodes as EP
    return EP.MAX_TURNS


# the label inside each box (every box is a turn the model wrote, drawn in TRAINED)
BOX_WORDS = {"call worked": "call", "call failed": "call, failed", "question": "question",
             "final message": "final message"}


def turn_head(t: ViewTurn) -> str:
    if t.kind == "call":
        return "call failed" if call_failed(t) else "call worked"
    return {"question": "question", "final": "final message"}[t.kind]


def turn_detail(t: ViewTurn) -> tuple[str, str]:
    """(what the model wrote, what came back) in a few words. Pure."""
    if t.kind == "call":
        name, args = view_call(t.text, "detail")
        arg = args.get("query", args.get("title", ""))
        key = "query" if "query" in args else "title"
        return f'{name}\n{key} "{arg}"', result_words(t.result)
    if t.kind == "question":
        # the question: from its last question word (the model's text before it can run
        # on without a full stop, e.g. a contact card), else from the last sentence break
        q = t.text[:t.text.rindex("?") + 1]
        starts = [m.start() for m in re.finditer(
            r"\b(?:Would|Could|Can|Do|Does|Should|Shall|Is|Are|Will|Which|What|Who)\b", q)]
        if starts:
            return q[starts[-1]:], f"user: {t.user}"
        cut = max(q.rfind(". ", 0, len(q) - 1), q.rfind(": ", 0, len(q) - 1))
        return q[cut + 2:] if cut >= 0 else q, f"user: {t.user}"
    return t.text, ""


def clipped_lines(text: str, width: int, most: int) -> list[str]:
    """``text`` wrapped to ``width``, at most ``most`` lines, the last ending in an
    ellipsis when anything was cut. Pure."""
    import textwrap

    lines = []
    for chunk in text.split("\n"):
        lines += textwrap.wrap(chunk, width)
    if len(lines) > most:
        lines = lines[:most]
        lines[-1] = _clip(lines[-1] + " …", width)
    return lines


def after_search(ep: ViewEpisode) -> int | None:
    """The turn after the episode's first successful search_documents call. Pure."""
    for t in ep.turns:
        if t.kind == "call" and view_call(t.text, "x")[0] == "search_documents" \
                and not call_failed(t):
            return t.n + 1 if t.n < len(ep.turns) else None
    return None


def compare_alt(eps: list[ViewEpisode]) -> str:
    lanes = []
    for e in eps:
        turns = "; ".join(f"{t.n} {turn_head(t)}: " + " -> ".join(
            x.replace("\n", " ") for x in turn_detail(t) if x).rstrip(".") for t in e.turns)
        lanes.append(f"{upfirst(PROSE_ARM[e.arm])}, seed {e.seed}, {e.verdict}: {turns}")
    return compare_title(eps) + ". " + compare_subtitle(eps) + " " + ". ".join(lanes) + "."


def load_compare(outputs: Path = OUTPUTS) -> list[ViewEpisode]:
    eps = []
    for arm, name in COMPARE:
        p = outputs / name
        if not p.exists():
            raise CaptureError(f"episode compare: {name} is missing")
        m = re.fullmatch(r"episode-view-(\w+)-seed(\d+)-(wf-[a-z]+-\d+)\.txt", name)
        if not m or m.group(1) != arm:
            raise CaptureError(f"episode compare: {name} is not {arm}'s")
        ep = parse_turn_view(p.read_text(), arm, int(m.group(2)))
        if ep.task != m.group(3) or not ep.start.startswith("R"):
            raise CaptureError(f"episode compare: {name} holds {ep.task} from {ep.start}")
        eps.append(ep)
    if len({(e.task, e.seed) for e in eps}) != 1:
        raise CaptureError("episode compare: the captures are not one task and seed")
    if eps[0].success == eps[1].success:
        raise CaptureError("episode compare: the two episodes do not differ in success")
    return eps


def figure_episode_compare(theme: Theme, eps: list[ViewEpisode],
                           out: Path | None = None) -> Path:
    from .plotting import ink_for

    pal = check_palette(theme)
    ink, sec, muted = theme.ink, theme.secondary, theme.muted
    # section 1's key: every box is a turn the model wrote (TRAINED, as the trained
    # segments in episode-masking); the label inside says what the turn is, and a failed
    # call is cross-hatched in the label's ink over the same fill
    tr = TRAINED[theme.name]
    box_ink = ink_for(tr)
    W = 14.9
    fig, ax = canvas(W, 10.0)
    y = header(ax, 0.2, 9.8, compare_title(eps), compare_subtitle(eps), theme, W - 0.4)

    def turn_box(x, yc, w, h, failed, z=3):
        ax.add_patch(Rectangle((x, yc - h / 2), w, h, facecolor=tr, edgecolor=tr, lw=1.0,
                               zorder=z))
        if failed:
            ax.add_patch(Rectangle((x, yc - h / 2), w, h, facecolor="none", hatch="xxx",
                                   edgecolor=box_ink, lw=0, alpha=0.45, zorder=z + 0.1))
    y -= 0.15
    kx = 0.2
    for failed, label in ((False, "every box is a turn the model wrote;"),
                          (True, "cross-hatched: the call returned an error")):
        turn_box(kx, y, 0.34, 0.18, failed)
        t = ax.text(kx + 0.42, y, label, ha="left", va="center", fontsize=9.5, color=sec)
        kx += 0.42 + text_width(fig, t) + 0.3
    y -= 0.5
    x0, bw, gap, bh = 2.55, 1.78, 0.2, 0.36
    n_max = max(len(e.turns) for e in eps)
    cap = _max_turns()
    for x in range(n_max):
        ax.text(x0 + x * (bw + gap) + bw / 2, y, f"turn {x + 1}"
                + (" (the last allowed)" if x + 1 == cap else ""), ha="center", va="center",
                fontsize=9.5, color=muted, fontweight="bold")
    cap_x = x0 + cap * (bw + gap) - gap / 2
    cap_top = y - 0.2
    y -= 0.42
    for i, e in enumerate(eps):
        yb = y - 0.2
        ax.text(0.2, yb + 0.1, PROSE_ARM[e.arm], ha="left", va="center", fontsize=11,
                fontweight="bold", color=text_colour(e.arm, pal))
        ax.text(0.2, yb - 0.17, f"seed {e.seed}: {e.verdict}", ha="left", va="center",
                fontsize=9.5, color=sec)
        part = after_search(e)
        lowest = yb
        for t in e.turns:
            x = x0 + (t.n - 1) * (bw + gap)
            head = turn_head(t)
            turn_box(x, yb, bw, bh, head == "call failed")
            if t.n == part:
                ax.add_patch(Rectangle((x - 0.06, yb - bh / 2 - 0.06), bw + 0.12, bh + 0.12,
                                       facecolor="none", edgecolor=ink, lw=2.0, zorder=4))
            ax.text(x + bw / 2, yb, BOX_WORDS[head], ha="center", va="center", fontsize=9.5,
                    color=box_ink, fontweight="bold", zorder=5,
                    bbox={"boxstyle": "square,pad=0.15", "facecolor": tr, "edgecolor": "none"})
            said, back = turn_detail(t)
            ly = yb - bh / 2 - 0.2
            for line in clipped_lines(said, 24, 5 if t.kind == "final" else 4):
                ax.text(x + bw / 2, ly, line, ha="center", va="center", fontsize=7.6,
                        family="DejaVu Sans Mono", color=ink)
                ly -= 0.16
            if back:
                ly -= 0.04
                for line in clipped_lines(("-> " if t.kind == "call" else "") + back, 24, 3):
                    ax.text(x + bw / 2, ly, line, ha="center", va="center", fontsize=7.6,
                            family="DejaVu Sans Mono", color=sec)
                    ly -= 0.16
            lowest = min(lowest, ly)
        if part is not None:
            px = x0 + (part - 1) * (bw + gap) + bw / 2
            ax.text(px, yb + bh / 2 + 0.12, "after the document search", ha="center",
                    va="bottom", fontsize=8.5, color=ink)
        if i < len(eps) - 1:
            y = lowest - 0.35
            ax.plot([0.2, cap_x - 0.1], [y + 0.12, y + 0.12], color=theme.axis, lw=0.6)
            y -= 0.3
        else:
            y = lowest
    # the turn cap: no episode takes a turn past this line
    ax.plot([cap_x, cap_x], [y, cap_top], color=muted, lw=1.6, ls=(0, (4, 3)))
    ax.text(cap_x + 0.08, (y + cap_top) / 2, f"turn cap: {cap} turns", rotation=90,
            ha="left", va="center", fontsize=9, color=muted)
    ax.set_ylim(y - 0.15, 10.0)
    fig.set_size_inches(W, 10.0 - (y - 0.15))
    return save_both(fig, "episode-compare", theme, out)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

ALT_CAPTURE = OUTPUTS / "figures11-alt.txt"
CAPTURE_WIDTH = 74  # the series' receipt width (report.WIDTH)


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


@dataclass(frozen=True)
class FigureText:
    name: str
    title: str
    alt: str
    sources: tuple[str, ...]
    drawn: tuple[tuple[str, str], ...]  # (what, value as drawn or derived)
    caption: str = ""  # the post's caption, for the figures whose caption is built here


def figure_texts(text: str, report: Path = REPORT) -> list[FigureText]:
    """Every figure's title, alt text, the captures it reads and the numbers it draws
    (derived ones with how), in NAMES' order. Parses only: no figure is rendered, and the
    training figure's per-step records are not read (its alt reads ep-report)."""
    prim, settings = parse_primaries(text), parse_settings(text)
    parse_abbreviations(text)  # read and checked, though no figure spells a name since round 7
    b = parse_budget(text, settings, prim)
    rep = _rel(report)
    out = []

    ro = read_rollout()
    ex = [f"{c.tag}: {c.text}" for c in episode_chips(ro)]
    code = ("src/tinytools/episodes.py", "src/tinytools/epgrpo.py", "src/tinytools/gates.py")
    record = (_rel(GROUP_RUN / "episodes.jsonl"), _rel(GROUP_RUN / "run.json"))
    out.append(FigureText(
        "rollout-loop", loop_title(ro), loop_alt(ro),
        (_rel(HEAD_START_FULL), _rel(EPISODE_VIEW)) + code + record,
        (("episodes a step", f"{ro.n.episodes} ({ro.n.group} epgrpo.MAIN.group x "
          f"{ro.n.tasks} gates.GROUPS_PER_STEP)"),
         ("turn limit", f"{ro.n.max_turns} turns (episodes.MAX_TURNS)"),
         ("the request", request_of(ro.fe.prompt)),
         ("the workspace", f"{workspace_words()} (tools.State's fields)"),
         ("the hidden goal", f"{goal_words(ro)} (the episode succeeded; its one "
          "change, the removal)"),
         *((f"chip {k}", e) for k, e in enumerate(ex, 1)),
         ("outcome", outcome_words(ro)),
         ("checked", f"{ro.task}'s turns and reward in the capture are sample "
          f"{ro.mine} of the run record's group"))))
    g = ro.group
    out.append(FigureText(
        "grpo-step", step_title(ro), step_alt(ro),
        record + (_rel(HEAD_START_FULL),) + code + ("src/tinytools/grpo.py",),
        (("tasks x episodes", f"{ro.n.tasks} x {ro.n.group} = {ro.n.episodes} "
          "(gates.GROUPS_PER_STEP, epgrpo.MAIN.group; the run's run.json the same)"),
         ("one update a step", "epgrpo.MAIN.inner_steps = 1"),
         ("the group", f"{ro.task}, step {g.step} of {ro.run}"),
         ("rewards", " ".join(reward_word(x) for x in g.rewards)
          + f" (mean {g.mean:g})"),
         ("advantages", " ".join(signed(a) for a in g.advantages).replace("\u2212", "-")
          + " (as stored; = grpo.group_advantages of the rewards)"),
         ("trained segments", f"{sum(s_.mark == 'trained' for s_ in ro.fe.ep.segments)} of "
          f"{len(ro.fe.ep.segments)}, from the capture"),
         ("strip order", " ".join(s_.role for s_ in ro.fe.ep.segments)
          + " (the capture's segments)"))))

    fe = read_masking()
    ep = fe.ep
    out.append(FigureText("episode-masking", masking_title(ep), masking_alt(fe),
                          (_rel(HEAD_START_FULL), _rel(EPISODE_VIEW)),
                          tuple((f"segment {i}, {s_.role}", f"{s_.tokens} tokens, {s_.mark}")
                                for i, s_ in enumerate(ep.segments, 1))
                          + (("tools", f"{len(tool_names(fe.prompt))}: "
                              f"{', '.join(tool_names(fe.prompt))}"),
                             ("trained", f"{ep.trained} of {ep.total} "
                              f"({100 * ep.trained / ep.total:.1f}%)"),
                             ("masked", f"{ep.masked} ({100 * ep.masked / ep.total:.1f}%)"),
                             ("the reward reaches", "turns " + join_names(
                                 [str(k) for k in trained_turns(ep)])))))

    cols, sh = read_shapes(), parse_start_share(text)
    n = sum(sh.groups.values())
    picks = {c.pick.start: c.pick for c in cols}
    drawn = [("selection", shapes_rule(picks))]
    for c in cols:
        p_, st = c.pick, c.pick.start
        drawn += [(f"{st}: the episode", f"{shape_where(p_)} (the run's group {p_.order} "
                   f"of {p_.groups:,})"),
                  (f"{st}: its group", f"{p_.wins} of {p_.size} tries succeeded"),
                  (f"{st}: given by the script", f"chips 2-{c.own}" if c.own > 1
                   else "none"),
                  (f"{st}: the model starts", f"at chip {c.own + 1}, "
                   f"{shapes_starts_after(c)}"),
                  (f"{st}: trained (not drawn)", shape_tally(c.fe.ep))]
        drawn += [(f"{st}, chip {i}", f"{ch.text}, {ch.side} ({s_.tokens} tokens, "
                   f"{s_.mark})") for i, (ch, s_) in
                  enumerate(zip(shape_chips(c), c.fe.ep.segments, strict=True), 1)]
    # not drawn since the figure became three episodes; the post's receipt fig-shapes-groups
    for k in ("R", "L", "X"):
        drawn.append((f"RL groups from {k} (seeds pooled)",
                      f"{sh.groups[k]:,} of {n:,} = {100 * sh.groups[k] / n:.1f}%"))
    out.append(FigureText("episode-shapes", SHAPES_TITLE, shapes_alt(cols),
                          (_rel(SHAPES_RUN / "episodes.jsonl"),)
                          + tuple(f"outputs/{nm}" for c in cols for nm in (c.cut, c.full))
                          + (rep,),
                          tuple(drawn), shapes_caption(cols)))

    tm = parse_task_map(TASKS_CAPTURE.read_text(), text)
    out.append(FigureText("task-map", task_map_title(tm), task_map_alt(tm),
                          (_rel(TASKS_CAPTURE), rep),
                          tuple((task_map_row(k), f"{' -> '.join(tm.chains[k])}; "
                                 f"{tm.test[k]} test")
                                for k in TRAIN_KINDS + HELD_OUT)))

    out.append(FigureText("experiment-design", design_title(settings), design_alt(settings),
                          (rep,), (("tries per arm (E)", f"{settings.e:,}"),
                                   ("RL / control optimiser steps", str(settings.rl_steps)),
                                   ("SFT then RL: tries sampled, then GRPO",
                                    f"{settings.e - settings.half:,}, {settings.half:,}"))))

    sh_ = read_scripted()
    wx = sh_.wx
    out.append(FigureText(
        "scripted-help", SCRIPTED_TITLE, scripted_alt(sh_),
        (_rel(WARMUP_FULL), _rel(HEAD_START_FULL), _rel(WARMUP_EXAMPLE), _rel(EPISODE_VIEW)),
        tuple((f"{h.split(':')[0]}, card {i}, {s_.role}", f"{s_.tokens} tokens, {s_.mark}")
              for h, rows in scripted_rows(wx, sh_.ep) for i, (_, s_) in enumerate(rows, 1))
        + tuple((f"{h.split(':')[0]}, tools", f"{len(tool_names(pp))}: "
                 f"{', '.join(tool_names(pp))}")
                for h, pp in ((WARMUP_HEADING, sh_.warm_prompt),
                              (HEAD_START_HEADING, sh_.head_prompt)))
        + (("warm-up example", f"{wx.id}, number {wx.number} of {wx.examples}"),
           ("warm-up trained", f"{wx.trained} of {wx.total} "
            f"({100 * wx.trained / wx.total:.1f}%)"))))

    gate = GATE_REPORT.read_text()
    ss = read_start_signal()
    out.append(FigureText(
        "start-signal", signal_title(ss), signal_alt(ss),
        (_rel(GATE_REPORT), _rel(GATE_SPLIT), _rel(M1_JSON)),
        tuple((f"after the look-up, {k}", f"{a_} of {b_}") for k, (a_, b_) in ss.from_l.items())
        + tuple((f"from the request, {k}", f"{a_} of {b_}") for k, (a_, b_) in ss.from_r.items())
        + (("pooled after the look-up", f"{ss.pooled_l[0]} of {ss.pooled_l[1]} = "
            f"{100 * ss.pooled_l[0] / ss.pooled_l[1]:.1f}% (line {ss.pooled_l_line:g}%)"),
           ("pooled from the request", f"{ss.pooled_r[0]} of {ss.pooled_r[1]} = "
            f"{100 * ss.pooled_r[0] / ss.pooled_r[1]:.1f}% (line {ss.pooled_r_line:g}%)")),
        signal_caption(ss)))

    wc = read_warmup_compare()
    out.append(FigureText(
        "warmup-compare", WARMUP_COMPARE_TITLE, warmup_compare_alt(wc),
        tuple(_rel(p) for full, cut, _, _ in warmup_compare_paths().values()
              for p in (full, cut))
        + tuple(f"outputs/{st}.txt" for k, _, st in DOSE_STARTS if k in COMPARE_KEYS),
        tuple((f"{h.split('-')[0].lower()}, card {i}, {lab}", f"{s_.tokens} tokens, {s_.mark}")
              for h, _, rows in warmup_compare_rows(wc)
              for i, (lab, s_) in enumerate(rows, 1))
        + (("whole-episode tally", warmup_tally(wc.whole)),
           ("first-move tally", warmup_tally(wc.first)),
           ("example", f"{wc.whole.id}, number {wc.whole.number} of {wc.whole.examples} "
            f"(whole), {wc.first.number} of {wc.first.examples} (first move)"),
           ("checkpoints", "; ".join(f"{lab} dose {d}" for _, _, lab, d
                                     in warmup_compare_paths().values())
            + " (rows hash to each train.json's data_sha256; adapters the dose figure's "
            f"“{wc.starts[0]}” and “{wc.starts[1]}”)")),
        warmup_compare_caption(wc)))

    dots, line = load_dose(), g23_line(gate)
    chosen = dose_chosen(dots, gate)
    inside = {j: g[0] for g in overlap_groups(dose_points(dots), DOSE_NEAR) for j in g[1:]}
    lab = {d.key: d.label.replace("\n", " ") for d in dots}
    out.append(FigureText(
        "dose-dial", dose_title(dots, line), dose_alt(dots, line, chosen),
        tuple(f"outputs/{st}.txt" for _, _, st in DOSE_STARTS)
        + tuple(f"outputs/{st.replace('k0-', 'probe-after-search-', 1)}.txt"
                for _, _, st in DOSE_STARTS) + (_rel(GATE_REPORT),),
        tuple((d.label.replace("\n", " "),
               f"look-up first {d.first[0]}/{d.first[1]} (sum over kinds of search 1st x "
               f"eps), solved {d.solved[0]}/{d.solved[1]}"
               + (f"; overlaps {lab[inside[d.key]]}, one label for both" if d.key in inside
                  else "") + ("; the start" if d.key == chosen else ""))
              for d in dots)
        + (("line for searching first", f"{line:g}% (the gate's G2.3)"),),
        dose_caption(dots, chosen)))

    rows = parse_training(text)
    out.append(FigureText(
        "training", training_title(rows), training_alt(rows, settings.seeds),
        (rep, "outputs/epgrpo/<run>/steps.jsonl"),
        tuple((f"{PROSE_ARM[a]}, {nm}", "first 10 steps "
               f"{mean(rows[(a, sd, st)][0] for sd in settings.seeds):.2f}, last 10 "
               f"{mean(rows[(a, sd, st)][1] for sd in settings.seeds):.2f} (seed mean)")
              for a in GRPO_ARMS for st, nm in SERIES_STARTS)))

    bh = parse_behaviour(text, settings, prim)
    out.append(FigureText(
        "rl-behaviour", behaviour_title(bh), behaviour_alt(bh, settings.seeds),
        (rep, "outputs/epgrpo/<run>/steps.jsonl", "outputs/epscore/<run>/R.jsonl"),
        tuple((f"{label.split(' (')[0]}, steps {band_word(bd)}", f"{v:.1f}%")
              for key, _, label, _ in behaviour_drawn()
              for bd, v in zip(bh.bands, bh.rates[key], strict=True))
        + (("dashed line", (f"step {bh.half_step} (E/2): {bh.half:.1f}% held out, "
                             f"{bh.full:.1f}% at E")),)))

    v = parse_verdict(text)
    d = prim["1"].diffs["RL - SFT-s"]
    drawn = []
    for key in ("1", "2"):
        p_ = prim[key]
        for a in ARMS:
            if a == "start":
                drawn.append((f"{key}. start", f"{p_.means[a]:.1f}"))
                continue
            dd = p_.diffs[f"{SHORT_ARM[a]} - start"]
            s0 = p_.means["start"]
            drawn.append((f"{key}. {PROSE_ARM[a]}", f"{p_.means[a]:.1f}; bar "
                          f"{s0 + dd.lo:.1f} to {s0 + dd.hi:.1f} (start + [{dd.lo:+.1f}, "
                          f"{dd.hi:+.1f}])"))
    drawn.append(("bracket, held-out", f"RL - {PROSE_ARM['success']} {d.pts:+.1f} "
                  f"[{d.lo:+.1f}, {d.hi:+.1f}]" + (", every seed" if every_seed(d) else "")))
    hk = parse_heldout_kinds(text, settings, prim)
    drawn.append(("note, panel 1", main_result_note(hk) + " (heldout-by-kind's zero kinds)"))
    out.append(FigureText("main-result", main_result_title(prim), main_result_alt(prim, hk),
                          (rep,), tuple(drawn), main_result_caption(prim)))

    out.append(FigureText("heldout-by-kind", heldout_kinds_title(hk), heldout_kinds_alt(hk),
                          (rep,), heldout_kinds_drawn(hk)))

    out.append(FigureText("verdict-flow", verdict_flow_title(v),
                          verdict_flow_alt(v, b.window), (rep,),
                          tuple((plain_cond(k), "yes" if v.held[k] else "no")
                                for k in ES.COND_KEYS if k not in FLOW_HIDDEN)
                          + (("outcome", v.outcome),)))

    vp = verdict_path(v, prim)
    out.append(FigureText(
        "verdict-path", PATH_TITLE, verdict_path_alt(vp), (rep,),
        tuple((f"{s.question} {yes_no(s.answer)}",
               f"{s.diff.pts:+.1f} [{s.diff.lo:+.1f}, {s.diff.hi:+.1f}]; pairs {_pairs(s.diff)}"
               f" (primary 1, {s.diff.name})") for s in (vp.pre, *vp.test1))
        + (("verdict", vp.verdict),),
        verdict_path_caption(vp)))

    start = prim["1"].means["start"]
    out.append(FigureText(
        "budget-curve", budget_title(b), budget_alt(b, start, settings.seeds), (rep,),
        tuple((f"{LABEL[a]} at {x}", f"{b.points[(a, x)][0]:.1f} [{b.points[(a, x)][1]:.1f}, "
               f"{b.points[(a, x)][2]:.1f}]") for a in ("rl", "success") for x in BUDGETS)
        + tuple((f"x for {x}", budget_tick(b, x).replace("\n", " ")) for x in BUDGETS)))

    rows_ = parse_training(text)
    sd_ = settings.seeds
    out.append(FigureText(
        "reward-vs-heldout", reward_title(b, rows_, sd_), reward_alt(b, start, rows_, sd_),
        (rep, "outputs/epgrpo/rl-seed<N>/steps.jsonl"),
        tuple((f"held out at step {s} ({x})", f"{m:.1f} [{lo:.1f}, {hi:.1f}]; label {lab}")
              for s, x, m, lo, hi, lab in reward_points(b))
        + (("the start, held out", f"{start:.1f}%"),
           ("training reward from the request", "first 10 steps "
            f"{mean(rows_[('rl', sd, REWARD_START)][0] for sd in sd_):.2f}, last 10 "
            f"{mean(rows_[('rl', sd, REWARD_START)][1] for sd in sd_):.2f} (seed means; "
            f"drawn per {WINDOW} steps from each run's steps.jsonl, checked against these)"),
           ("last-50 slopes, from the request", ", ".join(
               f"{rows_[('rl', sd, REWARD_START)][2]:+.4f}" for sd in sd_)),
           ("last-50 slopes, the verdict's", ", ".join(f"{x:+.5f}" for x in b.seed_slopes))),
        reward_caption(b, rows_, sd_)))

    ts = parse_turn_strings(TURNCOST.read_text())
    cap = turn_cap()
    turncap_checks(ts, cap)
    bars = turncap_bars(ts)
    ws = win_slots(load_compare()[0], turncap_needed(text), cap)
    out.append(FigureText(
        "turn-cap", turncap_title(cap), turncap_alt(ts, cap, ws),
        (_rel(TURNCOST), f"outputs/{COMPARE[0][1]}", _rel(TASKS_CAPTURE)),
        tuple((f"seed {s_}, {b_}", f"{WIN_SHAPE} successes {bars[(s_, b_)][0]}, failures "
               "with a second question " + (" + ".join(
                   f"{x} {n}" for x, n in second_question_fails(ts.held[(s_, b_)])) or "0"))
              for s_ in TURNCAP_SEEDS for b_ in BUDGETS)
        + (("turn cap", f"{cap} turns (episodes.MAX_TURNS)"),
           ("winning row's labels", "; ".join(x.replace("\n", " ") for x in ws.labels)
            + f" ({COMPARE[0][1]})"),
           ("calls needed", f"{ws.needed} (H1 and H3's chains, tasks --workflows)")),
        turncap_caption(ts, cap, ws)))

    out.append(FigureText(
        "recovery", recovery_title(prim), recovery_alt(prim), (rep,),
        tuple((PROSE_ARM[a], f"{prim['3b'].means[a]:.1f} no failure, "
               f"{prim['3'].means[a]:.1f} failure injected") for a in ARMS),
        recovery_caption(prim)))

    ask, sc = parse_asking(text), parse_ask_shortcuts(TASKS_CAPTURE.read_text())
    errs = ask_errors(prim, ask)
    g_, n_ = rl_guessed(prim, ask)
    out.append(FigureText(
        "asking", asking_title(prim), asking_alt(prim, ask, sc, settings.seeds),
        (rep, _rel(TASKS_CAPTURE)),
        tuple((f"{PROSE_ARM[a]}, asking", f"solved {prim['4'].means[a]:.1f}, needless "
               f"{prim['4b'].means[a]:.1f}") for a in ARMS)
        + tuple((f"RL seed {sd}, asking", f"solved {y:g}, needless {x:g}") for sd, x, y in
                zip(settings.seeds, prim["4b"].seeds["rl"], prim["4"].seeds["rl"],
                    strict=True))
        + tuple((f"guessed right + wrong time, {PROSE_ARM[a]}",
                 f"{g:.1f}% + {w:.1f}% ({ask.guessed[a]} + {ask.wrong_time[a]} of "
                 f"{prim['4'].tasks * ask.n_seeds[a]})") for a, (g, w) in errs.items())
        + (("RL guessed right, seeds pooled", f"{g_} of {n_} (Descriptive's guessed column "
            "summed, receipt ep-errs; of primary 4's tasks x seeds, ep-p4 and ep-p4b)"),),
        asking_caption(prim, ask)))

    eps = load_compare()
    out.append(FigureText(
        "episode-compare", compare_title(eps), compare_alt(eps),
        tuple(f"outputs/{nm}" for _, nm in COMPARE),
        tuple((f"{PROSE_ARM[e.arm]}, turn {t.n}", turn_head(t)) for e in eps
              for t in e.turns)))
    if [f.name for f in out] != list(NAMES):
        raise CaptureError("figure texts: not every figure, or out of order")
    return out


def _wrapped(label: str, value: str, width: int = 34) -> list[str]:
    """``label`` and ``value`` as the receipts' kv line, the value wrapped at its column.
    Pure."""
    import textwrap

    vals = textwrap.wrap(value, CAPTURE_WIDTH - width - 3, break_on_hyphens=False) or [""]
    lead = " " * (len(label) - len(label.lstrip(" ")))
    lab = textwrap.wrap(label.strip(), width - len(lead), break_on_hyphens=False) or [""]
    lab = [lead + x for x in lab]
    out = []
    for i in range(max(len(vals), len(lab))):
        left = lab[i] if i < len(lab) else ""
        right = vals[i] if i < len(vals) else ""
        out.append(f"  {left:<{width}} {right}".rstrip())
    return out


def alt_capture_lines(texts: list[FigureText]) -> list[str]:
    """The capture: per figure, its title, the captures it reads, the numbers it draws and
    its alt text, at the receipts' width. Pure."""
    import textwrap

    rule = "-" * CAPTURE_WIDTH
    out = ["=" * CAPTURE_WIDTH, "tinytools figures11: alt texts and the numbers drawn",
           "=" * CAPTURE_WIDTH]
    for f in texts:
        out += ["", rule, f"Figure {f.name}", rule]
        out += _wrapped("title", f.title)
        out.append("  reads")
        out += [f"    {src}" for src in f.sources]  # whole, so a path can be copied
        out.append("")
        out.append("  numbers drawn")
        for what, val in f.drawn:
            out += _wrapped("  " + what, val)
        out.append("")
        if f.caption:
            out.append("  caption")
            out += ["  " + x for x in textwrap.wrap(f.caption, CAPTURE_WIDTH - 2,
                                                    break_on_hyphens=False)]
            out.append("")
        out.append("  alt text")
        out += ["  " + x for x in textwrap.wrap(f.alt, CAPTURE_WIDTH - 2,
                                                break_on_hyphens=False)]
    paths = {f"    {src}" for f in texts for src in f.sources}
    wide = [x for x in out if len(x) > CAPTURE_WIDTH and x not in paths]
    if wide:
        raise CaptureError(f"figures11 alt capture: a line is {len(wide[0])} columns")
    return out


def make_figures(only: str | None = None, *, report: Path = REPORT,
                 out: Path | None = None) -> list[Path]:
    """Render every figure in NAMES (both themes); print each one's size and alt text on
    stderr."""
    from PIL import Image

    if only is not None and only not in NAMES:
        raise SystemExit(f"unknown figure {only!r}; choose from {list(NAMES)}")
    if not report.exists():
        raise SystemExit(f"{report} is missing: run tinytools ep-report first")
    alt_path = ALT_CAPTURE if out is None else out / ALT_CAPTURE.name
    out = out or FIGURES
    out.mkdir(parents=True, exist_ok=True)
    text = report.read_text()
    # every figure's title, alt text and drawn numbers, whatever --only renders
    alt_path.write_text("\n".join(alt_capture_lines(figure_texts(text, report))) + "\n")
    _say(f"alt texts: {_rel(alt_path)}")
    want = [only] if only else list(NAMES)
    written: list[Path] = []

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

    prim = parse_primaries(text)
    parse_abbreviations(text)
    settings = parse_settings(text)
    if "rollout-loop" in want or "grpo-step" in want:
        ro = read_rollout()
        if "rollout-loop" in want:
            render("rollout-loop", figure_rollout_loop, loop_alt(ro), ro)
        if "grpo-step" in want:
            render("grpo-step", figure_grpo_step, step_alt(ro), ro)
    if "episode-masking" in want:
        fe = read_masking()
        render("episode-masking", figure_episode_masking, masking_alt(fe), fe)
    if "episode-shapes" in want:
        cols = read_shapes()
        render("episode-shapes", figure_episode_shapes, shapes_alt(cols), cols)
        _say(f"episode-shapes caption: {shapes_caption(cols)}")
    if "task-map" in want:
        tm = parse_task_map(TASKS_CAPTURE.read_text(), text)
        render("task-map", figure_task_map, task_map_alt(tm), tm)
    if "experiment-design" in want:
        render("experiment-design", figure_experiment_design, design_alt(settings), settings)
    if "scripted-help" in want:
        sh_ = read_scripted()
        render("scripted-help", figure_scripted_help, scripted_alt(sh_), sh_)
    if "start-signal" in want:
        ss = read_start_signal()
        render("start-signal", figure_start_signal, signal_alt(ss), ss)
        _say(f"start-signal caption: {signal_caption(ss)}")
    if "warmup-compare" in want:
        wc = read_warmup_compare()
        render("warmup-compare", figure_warmup_compare, warmup_compare_alt(wc), wc)
        _say(f"warmup-compare caption: {warmup_compare_caption(wc)}")
    if "dose-dial" in want:
        dots = load_dose()
        gate_ = GATE_REPORT.read_text()
        chosen = dose_chosen(dots, gate_)
        line = g23_line(gate_)
        render("dose-dial", figure_dose_dial, dose_alt(dots, line, chosen), dots, chosen, line)
        _say(f"dose-dial caption: {dose_caption(dots, chosen)}")
    if "training" in want:
        rows = parse_training(text)
        tr = load_training(settings, rows)
        render("training", figure_training, training_alt(rows, settings.seeds), tr, rows,
               settings)
    if "rl-behaviour" in want:
        printed = parse_behaviour(text, settings, prim)
        drawn = load_behaviour(settings)
        if not behaviour_matches(drawn, printed):
            raise CaptureError("rl-behaviour: the runs' numbers are not ep-report's "
                               f"(runs {drawn}, ep-report {printed})")
        render("rl-behaviour", figure_rl_behaviour, behaviour_alt(printed, settings.seeds),
               drawn, settings.seeds)
    if "main-result" in want:
        hk = parse_heldout_kinds(text, settings, prim)
        render("main-result", figure_main_result, main_result_alt(prim, hk), prim, hk)
    if "heldout-by-kind" in want:
        hk = parse_heldout_kinds(text, settings, prim)
        render("heldout-by-kind", figure_heldout_by_kind, heldout_kinds_alt(hk), hk)
    if "verdict-flow" in want:
        v = parse_verdict(text)
        w = parse_budget(text, settings, prim).window
        render("verdict-flow", figure_verdict_flow, verdict_flow_alt(v, w), v, w)
    if "verdict-path" in want:
        vp = verdict_path(parse_verdict(text), prim)
        render("verdict-path", figure_verdict_path, verdict_path_alt(vp), vp)
        _say(f"verdict-path caption: {verdict_path_caption(vp)}")
    if "budget-curve" in want:
        b = parse_budget(text, settings, prim)
        start = prim["1"].means["start"]
        render("budget-curve", figure_budget_curve, budget_alt(b, start, settings.seeds), b,
               start, settings.seeds)
    if "reward-vs-heldout" in want:
        b = parse_budget(text, settings, prim)
        start = prim["1"].means["start"]
        rows = parse_training(text)
        series = load_training(settings, rows)[("rl", REWARD_START)]
        render("reward-vs-heldout", figure_reward_vs_heldout,
               reward_alt(b, start, rows, settings.seeds), series, b, start, rows,
               settings.seeds)
        _say(f"reward-vs-heldout caption: {reward_caption(b, rows, settings.seeds)}")
    if "turn-cap" in want:
        ts = parse_turn_strings(TURNCOST.read_text())
        cap = turn_cap()
        turncap_checks(ts, cap)
        ws = win_slots(load_compare()[0], turncap_needed(text), cap)
        render("turn-cap", figure_turn_cap, turncap_alt(ts, cap, ws), ts, cap,
               budget_read(settings), ws)
        _say(f"turn-cap caption: {turncap_caption(ts, cap, ws)}")
    if "recovery" in want:
        render("recovery", figure_recovery, recovery_alt(prim), prim)
        _say(f"recovery caption: {recovery_caption(prim)}")
    if "asking" in want:
        ask = parse_asking(text)
        sc = parse_ask_shortcuts(TASKS_CAPTURE.read_text())
        render("asking", figure_asking, asking_alt(prim, ask, sc, settings.seeds), prim, ask,
               sc, settings.seeds)
        _say(f"asking caption: {asking_caption(prim, ask)}")
    if "episode-compare" in want:
        eps = load_compare()
        render("episode-compare", figure_episode_compare, compare_alt(eps), eps)
    return written


def cli(args) -> None:
    """``tinytools figures11``."""
    for p in make_figures(args.only, report=args.report or REPORT, out=args.out):
        print(p)
