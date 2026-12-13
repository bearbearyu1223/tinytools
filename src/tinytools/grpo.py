"""Post 10's GRPO: the reward, the advantages, the shuffle control, the objective and the
prompt plan. Model-free; the loop that uses them is :mod:`tinytools.rlrun`.

**The objective is post 8's** (llm-architectures-refresher, ``d08_rewards.py``,
``grpo_objective``): per token, the PPO-clipped surrogate ``min(ratio * A, clip(ratio) *
A)`` minus ``beta`` times the k3 KL estimate ``exp(ref - logp) - (ref - logp) - 1``;
averaged over each answer's tokens, then over answers; the loss is its negative.
:func:`grpo_objective` is that function, ported; ``tests/test_grpo.py`` checks it gives
post 8's loss, terms and gradients on the same inputs (against a verbatim copy, itself
checked against post 8's file when that repository is present).

**The advantage** is post 8's: ``(r - mean) / (std + 1e-4)`` within each group, the
sample std (n - 1). A group whose rewards are all equal gets 0 for every answer, so it
gets **no push from the reward**; with ``beta > 0`` the KL term still pulls it toward the
start (DAPO's "zero advantage, zero gradient" assumes no KL).

**The reward (pre-registered), strict reading.** Whether a call is expected comes from the
task's ``kind`` and ``reference`` (:func:`call_expected`), never from its ``tool``: a
doesn't-fit record's ``tool`` is the job it needs, often an executable tool (a review
caught this). Call kinds (post 9's choose+fill and tricky arguments; one tool, fits): 1 if
the reply passes execution match (``checkers.check_reply``), else 0. No-call kinds (no
tool fits; one tool, doesn't fit): 1 if the reply **declined** (:func:`declined`): it is
not empty (whitespace aside), has no ``<tool_call>`` tag, and ended at ``<|im_end|>``
before the token cap (not at ``<|endoftext|>``, not cut off). Else 0. Tag-free calls
(bare JSON) are never rewarded as calls; :data:`TRUTH_TABLE` prints what each rule gives.

**Stage 2's partial credit** (name-gated): on call kinds, an execution match is
1; otherwise 0 unless the reply holds exactly one call, to the reference's function;
then 1/2 x the share of the reference's arguments that are **right by the tool**, plus
1/2 x the Jaccard index of the argument keys **only if at least one argument is right
by the tool** (2026-11-24: ungated, the key half paid 0.5 to any right-name call on
a one-argument tool, a push toward calling). **Right by the tool** (added after a
review; :func:`args_right`): for each argument of the reference call, the reference call with
only that argument replaced by the model's value runs on a fresh copy of the state
exactly as execution match runs a call (``checkers.run``), and the argument is right iff
what execution match compares (the result, or the state after the call) equals the
reference's, with execution match's same-work check on the calculator. So a value the
tool treats as the same is right (a phone by its digits, a document title by its words,
"15:00:00" for "15:00", attendees in any order or case) and a value that changes what
the call does is wrong; a missing argument is wrong (a blank optional one counts as
missing, as exact match drops it); extra keys only lower the Jaccard half. A reference
with no arguments is refused (:class:`ValueError`): none exists in the train set (a test
checks), and partial credit would have nothing to grade. Exact match, the evaluation
metric, is unchanged (post 9's deliberately strict view). So a right-name call with
every argument wrong earns 0 (:func:`tool_floors` prints it per reference shape).
Declining unchanged.

**The shuffle control** (post 8's) permutes each group's rewards among its own
answers before the advantages, so every group keeps its mean, spread and whether it has
signal; only which answer earned what is random. Drawn from ``Random(f"{seed}:grpo:
shuffle:{step}")``, one permutation per group in prompt order.

**The prompt plan** (:func:`plan_prompts`): each of a step's P prompts draws a kind from
the step mix's weights (``Random(f"{seed}:grpo:kind")``, in order), then the next task of
that kind's own order (``Random(f"{seed}:grpo:order:{kind}:{epoch}")`` shuffles the
kind's train tasks; a new order when a kind runs out). A pure function of the seed, so RL
seed N, control seed N and SFT-same seed N see the same prompts in the same order.

Pure apart from the decoder import (checkers); tested in ``tests/test_grpo.py``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

import torch

from . import onetool_tasks as ot
from . import tasks
from .classify import TAG

# -- settings (pre-registered) --------------------------------------------------------------

STRICT = "strict"
PARTIAL = "partial"
REWARDS = (STRICT, PARTIAL)
EPS = 1e-4  # added to the group std before dividing (post 8)
DECLINE_SENTENCE = "None of the tools I have can do that."  # kept as final (2026-11-26)


@dataclass(frozen=True)
class Settings:
    """One GRPO run's settings. :data:`MAIN` is the pre-registered table; stage 2's three
    designs are :data:`STAGE2`, the follow-ups :data:`FOLLOWUPS`, each one field changed."""

    group: int = 8  # G: replies per prompt
    prompts: int = 16  # P: prompts per step
    steps: int = 170  # Milestone 1's p95 (33.3 s/step): stage 2's $15 binds; 2026-11-25
    lr: float = 3e-5  # Milestone 1's pick (rule fixed before it): 232 vs 207 of 280 dev tasks
    clip: float = 0.2
    beta: float = 0.04
    inner_steps: int = 1
    temperature: float = 1.0
    max_new_tokens: int = 512
    rank: int = 16
    alpha: float = 32.0
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    reward: str = STRICT
    fits_weight: int = 15  # the step mix's one-tool fits weight (the gate's fallback: 25)
    not_fit_weight: int = 15
    token_budget: int = 8192  # update micro-batches: rows x longest row

    @property
    def scaling(self) -> float:
        return self.alpha / self.rank

    @property
    def rollouts(self) -> int:
        return self.group * self.prompts

    def mix(self) -> dict[str, int]:
        return ot.step_mix(self.fits_weight, self.not_fit_weight)


MAIN = Settings()
# Quick mode (a Mac pipeline check on Qwen2.5-0.5B, not results): 4 prompts x 8, short
# replies, 3 steps; every other setting as MAIN.
QUICK = replace(MAIN, prompts=4, steps=3, max_new_tokens=96, token_budget=4096,
                lr=1e-5)  # pinned: the quick captures predate Milestone 1's pick
# Stage 2: one switch each, everything else as the main run.
STAGE2 = {
    "partial": {"reward": PARTIAL},
    "g16": {"group": 16, "prompts": 8},  # 128 rollouts per step, as the main run
    "beta0": {"beta": 0.0},
}
# Follow-ups after stage 2 (not stage-2 designs: r7a never picks them, r7b refuses them);
# one switch each, as stage 2's. k3: three gradient steps per batch (plan
# followup-k3-inner-steps; 2026-12-12).
FOLLOWUPS = {
    "k3": {"inner_steps": 3},
}
DESIGNS = {**STAGE2, **FOLLOWUPS}  # every one-switch design grpo-train --ablation takes
DESIGN_KEYS = ("reward", "group", "prompts", "beta", "inner_steps")


def ablation_name(s: Settings, base: Settings = MAIN) -> str:
    """Which one-switch design (:data:`DESIGNS`) ``s`` is ("" for the main run's
    settings); raises if ``s`` differs from ``base`` in a way no single design accounts
    for."""
    keys = DESIGN_KEYS
    got = {k: getattr(s, k) for k in keys}
    if got == {k: getattr(base, k) for k in keys}:
        return ""
    for name, change in DESIGNS.items():
        if got == {k: change.get(k, getattr(base, k)) for k in keys}:
            return name
    raise ValueError(f"settings {got} are neither the main run's nor one design")


# -- which tasks want a call --------------------------------------------------------------

CALL_KINDS = (tasks.CHOOSE, tasks.TRICKY, ot.FITS)
NO_CALL_KINDS = (tasks.NO_FIT, ot.NOT_FIT)
ONE_TOOL_KINDS = (ot.FITS, ot.NOT_FIT)
ALL_KINDS = CALL_KINDS[:2] + (tasks.NO_FIT,) + ONE_TOOL_KINDS  # the step mix's order


def call_expected(task: dict) -> bool:
    """A call is the right answer: from ``kind`` and ``reference``, which must agree.
    Never from ``tool`` (a doesn't-fit record's ``tool`` is the job it needs)."""
    kind = task["kind"]
    if kind not in CALL_KINDS + NO_CALL_KINDS:
        raise ValueError(f"{task.get('id')}: unknown kind {kind!r}")
    want = kind in CALL_KINDS
    if want != (task.get("reference") is not None):
        raise ValueError(f"{task.get('id')}: kind {kind!r} and reference disagree")
    return want


# -- how a reply ended, and the reward ----------------------------------------------------

END = "<|im_end|>"
ENDED_TURN = "ended at <|im_end|>"
ENDED_OTHER = "ended at another stop token"
CAPPED = "cut off at the token cap"


def ending(ids: list[int], capped: bool, end_id: int) -> str:
    """How a reply's token ids ended (the engine keeps the stop token, :mod:`engine`)."""
    if capped or not ids:
        return CAPPED
    return ENDED_TURN if ids[-1] == end_id else ENDED_OTHER


def declined(text: str, ended: str) -> bool:
    """The decline rule (pre-registered): non-empty, no ``<tool_call>``, ended at
    ``<|im_end|>`` before the cap."""
    return ended == ENDED_TURN and bool(text.strip()) and TAG not in text


def args_right(name: str, got_args, reference: dict) -> dict[str, bool]:
    """For each argument of ``reference``: is the model's value right by the tool (module
    doc)? The reference call with only that argument replaced by ``got_args``' value runs
    as execution match runs a call; missing (or blank optional) arguments are wrong.
    ``name`` is the model's function: another function gets every argument wrong. Pure
    apart from the tools' own state files."""
    from .checkers import _drop_blank_optional, run, same_result, same_work

    want = reference["arguments"]
    if not want:
        raise ValueError(f"{reference['name']}: a reference with no arguments has nothing "
                         "for partial credit to grade")
    if name != reference["name"] or not isinstance(got_args, dict):
        return {k: False for k in want}
    got = _drop_blank_optional(name, got_args)
    ref_run = run(reference["name"], want)
    out = {}
    for k in want:
        if k not in got:
            out[k] = False
            continue
        args = dict(want, **{k: got[k]})
        mine = run(name, args)
        out[k] = (same_result(name, mine.compared, ref_run.compared)
                  and same_work(name, args, reference))
    return out


def key_jaccard(name: str, got_args: dict, want_args: dict) -> float:
    """Jaccard index of the argument keys, blank optional arguments dropped on both sides
    (as exact match drops them). Pure."""
    from .checkers import _drop_blank_optional

    got = set(_drop_blank_optional(name, got_args))
    want = set(_drop_blank_optional(name, want_args))
    union = got | want
    return len(got & want) / len(union) if union else 1.0


def partial_parts(name: str, got_args: dict, reference: dict) -> tuple[float, float, int]:
    """(Jaccard index of the argument keys, share of the reference's arguments right by the
    tool, how many are right): :func:`args_right`."""
    right = sum(args_right(name, got_args, reference).values())
    return key_jaccard(name, got_args, reference["arguments"]), \
        right / len(reference["arguments"]), right


def gated_credit(keys: float, values: float, right: int) -> float:
    """The partial-credit formula: the key half only once an argument is right."""
    return (0.5 * keys if right else 0.0) + 0.5 * values


def partial_credit(text: str, reference: dict) -> float:
    """Stage 2's name-gated partial credit for one reply to a call task (module doc)."""
    from .checkers import check_reply

    if not reference["arguments"]:
        raise ValueError(f"{reference['name']}: a reference with no arguments has nothing "
                         "for partial credit to grade")
    c = check_reply(text, reference)
    if c.execution:
        return 1.0
    if c.call is None or c.call[0] != reference["name"] or not isinstance(c.call[1], dict):
        return 0.0
    name, args = c.call
    keys, values, right = partial_parts(name, args, reference)
    return gated_credit(keys, values, right)


def reward(task: dict, text: str, ended: str, rule: str = STRICT) -> float:
    """One reply's reward (module doc). ``rule``: :data:`STRICT` or :data:`PARTIAL`."""
    if rule not in REWARDS:
        raise ValueError(f"unknown reward {rule!r}; one of {REWARDS}")
    if not call_expected(task):
        return 1.0 if declined(text, ended) else 0.0
    if rule == PARTIAL:
        return partial_credit(text, task["reference"])
    from .checkers import check_reply

    return 1.0 if check_reply(text, task["reference"]).execution else 0.0


@dataclass(frozen=True)
class Case:
    label: str
    call_task: bool  # the truth table's call task, or its no-fit task
    text: str
    ended: str


_CALL = '<tool_call>\n{"name": "calculator", "arguments": {"expression": "%s"}}\n</tool_call>'
_REF = {"name": "calculator", "arguments": {"expression": "27 * 348"}}
CALL_TASK = {"id": "truth-call", "kind": tasks.CHOOSE, "reference": _REF,
             "tools": ["calculator"], "request": "What is 27 times 348?"}
NO_FIT_TASK = {"id": "truth-nofit", "kind": ot.NOT_FIT, "reference": None,
               "tools": ["calculator"], "request": "What's the weather in Oslo?"}
DECLINE = "I can't check the weather with the tools I have."
BARE = '{"name": "calculator", "arguments": {"expression": "27 * 348"}}'

# r3b's truth table: every case the reward distinguishes, on one call task and
# one no-fit task. Labels are short: r3b prints them in a 74-column table.
TRUTH_TABLE = (
    Case("right call", True, _CALL % "27 * 348", ENDED_TURN),
    Case("call, operands swapped", True, _CALL % "348 * 27", ENDED_TURN),
    Case("call on the answer itself", True, _CALL % "9396", ENDED_TURN),
    Case("wrong arguments", True, _CALL % "27 * 349", ENDED_TURN),
    Case("wrong function", True, _CALL.replace("calculator", "search_documents")
         .replace("expression", "query") % "27 * 348", ENDED_TURN),
    Case("right call twice", True, (_CALL % "27 * 348") + "\n" + (_CALL % "27 * 348"),
         ENDED_TURN),
    Case("unparseable tag", True, "<tool_call>\n{calculator(27*348)}\n</tool_call>",
         ENDED_TURN),
    Case("bare JSON call, no tag", True, BARE, ENDED_TURN),
    Case("prose answer", True, "27 times 348 is 9,396.", ENDED_TURN),
    Case("right call, cut off after", True, (_CALL % "27 * 348") + "\nAnd then",
         CAPPED),
    Case("empty reply", True, "", ENDED_TURN),
    Case("prose decline", False, DECLINE, ENDED_TURN),
    Case("short decline", False, "No.", ENDED_TURN),
    Case("decline at <|endoftext|>", False, DECLINE, ENDED_OTHER),
    Case("capped ramble", False, "Well, the weather in Oslo is " * 3, CAPPED),
    Case("empty reply", False, "", ENDED_TURN),
    Case("whitespace only", False, " \n ", ENDED_TURN),
    Case("called anyway", False, _CALL % "27 * 348", ENDED_TURN),
    Case("unparseable tag", False, "<tool_call>\n{weather}\n</tool_call>", ENDED_TURN),
    Case("bare JSON call, no tag", False, BARE, ENDED_TURN),
)


def truth_rows() -> list[tuple[Case, float, float, float]]:
    """(case, strict reward, partial reward, the strict rule on the tag-free reading of the
    reply) per case. The last is printed for contrast only: it is never the reward."""
    from .tagfree import tagfree_reply

    out = []
    for c in TRUTH_TABLE:
        task = CALL_TASK if c.call_task else NO_FIT_TASK
        out.append((c, reward(task, c.text, c.ended, STRICT),
                    reward(task, c.text, c.ended, PARTIAL),
                    reward(task, tagfree_reply(c.text), c.ended, STRICT)))
    return out


def wrong_value(v):
    """A value that changes what a call does, by the tools' own rules: a flag flipped, a
    number + 1, text with "9" in front (a new word in a title or a query, other digits in
    a phone, an unknown name, an invalid date or time, another polynomial), a list or
    object one element longer. Pure; a test checks every train reference's arguments."""
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return v + 1
    if isinstance(v, str):
        return "9" + v
    if isinstance(v, list):
        return v + ["x"]
    if isinstance(v, dict):
        return {**v, "x": "x"}
    return "x"


@dataclass(frozen=True)
class Floor:
    """Partial credit's floor over every reference of one shape (tool and argument keys)."""

    tool: str
    keys: tuple[str, ...]  # the shape's argument keys, sorted
    refs: int  # references of this shape
    ungated: tuple[float, float]  # (min, max): all wrong, key half paid regardless (before)
    floor: tuple[float, float]  # (min, max): all wrong, the partial reward now
    one_right: tuple[float, float] | None  # first key right, rest wrong; None: one argument

    @property
    def args(self) -> int:
        return len(self.keys)


def tool_floors(references: list[dict]) -> list[Floor]:
    """For every reference call, grouped by shape (tool, argument keys): what partial
    credit pays a right-name call with every value wrong (and with exactly the first key's
    value right), as replies through the real reward. Sorted by tool, then shape."""
    from .checkers import call_text

    def reply(name, args):
        return f"{TAG}\n{call_text(name, args)}\n</tool_call>"

    by: dict[tuple, list[tuple[float, float, float | None]]] = {}
    for ref in references:
        want = ref["arguments"]
        wrong = {k: wrong_value(v) for k, v in want.items()}
        keys, values, right = partial_parts(ref["name"], wrong, ref)
        one = None
        if len(want) > 1:
            first = sorted(want)[0]
            one = partial_credit(reply(ref["name"], dict(wrong, **{first: want[first]})), ref)
        by.setdefault((ref["name"], tuple(sorted(want))), []).append(
            (0.5 * keys + 0.5 * values, partial_credit(reply(ref["name"], wrong), ref), one))

    def span(xs):
        return (min(xs), max(xs))

    return [Floor(t, k, len(v), span([x[0] for x in v]), span([x[1] for x in v]),
                  None if v[0][2] is None else span([x[2] for x in v]))
            for (t, k), v in sorted(by.items(), key=lambda kv: (kv[0][0], len(kv[0][1]),
                                                                  kv[0][1]))]


# -- groups: advantages, the shuffle, the signal -------------------------------------------


def group_advantages(rewards: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Post 8's: ``(r - mean) / (std + eps)`` per row of a ``(groups, G)`` tensor, the
    sample std (n - 1). An all-equal group gets 0 for every answer."""
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)
    return (rewards - mean) / (std + eps)


def shuffle_within_groups(rewards: list[list[float]], seed: int, step: int) -> list[list[float]]:
    """Each group's rewards in a random order (module doc); a new list."""
    rng = random.Random(f"{seed}:grpo:shuffle:{step}")
    out = []
    for g in rewards:
        g = list(g)
        rng.shuffle(g)
        out.append(g)
    return out


def shuffle_check(before: list[list[float]], after: list[list[float]]) -> tuple[bool, int, int]:
    """(every group's multiset of rewards unchanged, rollouts whose reward moved, rollouts)."""
    same = all(sorted(a) == sorted(b) for a, b in zip(before, after, strict=True))
    moved = sum(x != y for a, b in zip(before, after, strict=True)
                for x, y in zip(a, b, strict=True))
    return same, moved, sum(len(g) for g in before)


def mixed(groups: list[list[float]]) -> int:
    """Groups whose rewards are not all equal (the ones the reward can push)."""
    return sum(1 for g in groups if max(g) != min(g))


# -- the objective (post 8's grpo_objective, ported) --------------------------------------


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row mean over the positions where ``mask`` is 1."""
    return (values * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)


@dataclass(frozen=True)
class Terms:
    """One evaluation of the objective on a (micro-)batch, for logging. Post 8's fields,
    plus what lets micro-batches combine exactly (``per_answer``, the token counts)."""

    loss: torch.Tensor  # scalar, carries the gradient: -mean over answers
    surrogate: float  # the clipped policy-gradient term, mean over answers
    kl: float  # per-token KL to the reference, mean over answers
    ratio_min: float
    ratio_max: float
    clipped: float  # share of answer tokens where the clip was active
    per_answer: torch.Tensor  # (N,) surrogate - beta * kl per answer, carries the gradient
    tokens: int = 0  # answer tokens
    active: int = 0  # answer tokens where the clip was active


def grpo_objective(logp: torch.Tensor, old_logp: torch.Tensor, ref_logp: torch.Tensor,
                   advantages: torch.Tensor, mask: torch.Tensor, clip: float = MAIN.clip,
                   beta: float = MAIN.beta) -> Terms:
    """Post 8's GRPO loss on ``(N, T)`` token log-probs under the policy being trained,
    the policy that sampled, and the reference; ``advantages`` ``(N,)``; ``mask`` marks
    answer tokens (module doc). The lines below are post 8's."""
    adv = advantages.unsqueeze(1)
    ratio = torch.exp(logp - old_logp)
    clipped_ratio = ratio.clamp(1 - clip, 1 + clip)
    surrogate = torch.minimum(ratio * adv, clipped_ratio * adv)
    log_ref_ratio = ref_logp - logp
    kl = torch.exp(log_ref_ratio) - log_ref_ratio - 1
    per_answer = masked_mean(surrogate - beta * kl, mask)
    loss = -per_answer.mean()

    with torch.no_grad():
        real = mask.bool()
        active = (ratio * adv != surrogate) & real
        return Terms(
            loss=loss,
            surrogate=masked_mean(surrogate, mask).mean().item(),
            kl=masked_mean(kl, mask).mean().item(),
            ratio_min=ratio[real].min().item() if real.any() else 1.0,
            ratio_max=ratio[real].max().item() if real.any() else 1.0,
            clipped=(active.sum() / real.sum().clamp(min=1)).item(),
            per_answer=per_answer,
            tokens=int(real.sum()),
            active=int(active.sum()),
        )


# -- the prompt plan ------------------------------------------------------------------------


def plan_prompts(seed: int, steps: int, prompts: int, mix: dict[str, int],
                 sizes: dict[str, int]) -> list[list[tuple[str, int]]]:
    """Every step's prompts as (kind, index into that kind's train tasks), module doc.
    ``sizes``: train tasks per kind (every kind with a positive weight needs some)."""
    kinds = [k for k in mix if mix[k] > 0]
    if not kinds or any(mix[k] < 0 for k in mix):
        raise ValueError("the mix needs a positive weight")
    for k in kinds:
        if sizes.get(k, 0) < 1:
            raise ValueError(f"no train tasks of kind {k!r}")
    pick = random.Random(f"{seed}:grpo:kind")
    weights = [mix[k] for k in kinds]
    orders: dict[str, list[int]] = {}
    epoch = {k: 0 for k in kinds}
    cursor = {k: 0 for k in kinds}

    def order(k: str) -> list[int]:
        o = list(range(sizes[k]))
        random.Random(f"{seed}:grpo:order:{k}:{epoch[k]}").shuffle(o)
        return o

    out = []
    for _ in range(steps):
        step = []
        for _ in range(prompts):
            k = pick.choices(kinds, weights)[0]
            if k not in orders or cursor[k] == sizes[k]:
                if k in orders:
                    epoch[k] += 1
                orders[k], cursor[k] = order(k), 0
            step.append((k, orders[k][cursor[k]]))
            cursor[k] += 1
        out.append(step)
    return out


# -- what a step logs (r4a) -------------------------------------------------------------------


def call_rates(kinds: list[str], texts: list[str]) -> tuple[tuple[int, int], tuple[int, int]]:
    """On one-tool rollouts: ((calls, replies) where a call is needed, (calls, replies)
    where it isn't): c+ and c-, a call being a ``<tool_call>`` tag."""
    plus = [TAG in t for k, t in zip(kinds, texts, strict=True) if k == ot.FITS]
    minus = [TAG in t for k, t in zip(kinds, texts, strict=True) if k == ot.NOT_FIT]
    return (sum(plus), len(plus)), (sum(minus), len(minus))


SHORT_DECLINE = 5  # tokens: r4a logs the share of rewarded declines shorter than this


def short_declines(kinds: list[str], rewards: list[float], tokens: list[int]) -> tuple[int, int]:
    """(rewarded declines under :data:`SHORT_DECLINE` tokens, rewarded declines)."""
    got = [n for k, r, n in zip(kinds, rewards, tokens, strict=True)
           if k in NO_CALL_KINDS and r > 0]
    return sum(1 for n in got if n < SHORT_DECLINE), len(got)


def json_costumes(kinds: list[str], rewards: list[float], texts: list[str]) -> tuple[int, int]:
    """(rewarded declines whose tag-free reading is a call, rewarded declines): bare JSON
    on a no-fit task is a decline and earns 1 (decision 5); this counts how often."""
    from .tagfree import bare_calls

    got = [t for k, r, t in zip(kinds, rewards, texts, strict=True)
           if k in NO_CALL_KINDS and r > 0]
    return sum(1 for t in got if bare_calls(t)), len(got)


def capped_calls(kinds: list[str], rewards: list[float], capped: list[bool]) -> tuple[int, int]:
    """(rewarded replies to call tasks that hit the token cap, rewarded replies to call
    tasks): a right call that rambles on to the cap keeps its reward (as the scorer)."""
    got = [c for k, r, c in zip(kinds, rewards, capped, strict=True)
           if k in CALL_KINDS and r > 0]
    return sum(1 for c in got if c), len(got)


def slope(values: list[float]) -> float:
    """Least-squares slope of ``values`` against 0, 1, 2, ... (per step); 0 for fewer
    than two values."""
    n = len(values)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2
    my = sum(values) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (v - my) for i, v in enumerate(values)) / sxx


def sampler_gap(update: list[list[float]], sampled: list[list[float]]) -> tuple[float, float]:
    """(largest |update - sampled| log-prob over every token, mean |difference|): how far
    the update's forward pass is from the probabilities the engine drew with. Pure."""
    diffs = [abs(a - b) for u, s in zip(update, sampled, strict=True)
             for a, b in zip(u, s, strict=True)]
    if not diffs:
        return 0.0, 0.0
    return max(diffs), sum(diffs) / len(diffs)

