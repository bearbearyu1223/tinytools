"""Post 8's GRPO functions, copied verbatim from llm-architectures-refresher
(``src/llmrefresher/demos/d08_rewards.py`` at commit 21ac4a5) for post 10's agreement test.

``tests/test_grpo.py`` checks each function here is byte-identical to that file's when
the repository is next to this one, and that ``tinytools.grpo`` gives the same results.
Only the constants the functions use are added (post 8's values).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

CLIP = 0.2
BETA = 0.04
EPS = 1e-4

FUNCTIONS = ['group_advantages', 'masked_mean', 'Token', 'Extremes', 'token_extremes', 'Terms', 'grpo_objective', 'shuffle_within_groups']


def group_advantages(rewards: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """GRPO's advantage: each reward against its own group, ``(r - mean)/(std + eps)``.

    ``rewards`` is ``(groups, G)``. The std is the sample std (n - 1), as in
    DeepSeekMath's and TRL's implementations. A group whose rewards are all
    equal gets zero advantage for every answer.
    """
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)
    return (rewards - mean) / (std + eps)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row mean over the positions where ``mask`` is 1."""
    return (values * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)


@dataclass(frozen=True)
class Token:
    """One answer token of a batch, for printing: where it is and what it scored."""

    row: int          # the answer, as a row of the batch
    position: int     # the token's index within that answer
    ratio: float      # its probability now over its probability when sampled
    r: float          # ref - logp, the KL estimate's argument
    kl: float         # its KL estimate, exp(r) - r - 1


@dataclass(frozen=True)
class Extremes:
    """The answer tokens with the smallest ratio, the largest ratio and the largest
    KL estimate in a batch."""

    min_ratio: Token
    max_ratio: Token
    max_kl: Token


def token_extremes(ratio: torch.Tensor, log_ref_ratio: torch.Tensor, kl: torch.Tensor,
                   mask: torch.Tensor) -> Extremes | None:
    """The extreme answer tokens of an ``(N, T)`` batch, or None if it has none.

    Only positions where ``mask`` is 1 count. Ties go to the first token in
    row-major order.
    """
    real = mask.bool()
    if not real.any():
        return None
    width = ratio.shape[1]

    def pick(values: torch.Tensor, largest: bool) -> Token:
        fill = float("-inf") if largest else float("inf")
        masked = values.detach().masked_fill(~real, fill)
        flat = int(masked.argmax() if largest else masked.argmin())
        row, pos = divmod(flat, width)
        return Token(row, pos, ratio[row, pos].item(),
                     log_ref_ratio[row, pos].item(), kl[row, pos].item())

    return Extremes(pick(ratio, False), pick(ratio, True), pick(kl, True))


@dataclass(frozen=True)
class Terms:
    """One evaluation of the GRPO objective, for printing."""

    loss: torch.Tensor     # scalar, carries the gradient
    surrogate: float       # the clipped policy-gradient term, batch mean
    kl: float              # per-token KL to the reference, batch mean
    ratio_min: float
    ratio_max: float
    clipped: float         # share of answer tokens where the clip was active
    tokens: Extremes | None = None  # only when asked for (``detail``)


def grpo_objective(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip: float = CLIP,
    beta: float = BETA,
    *,
    detail: bool = False,
) -> Terms:
    """The GRPO loss on a batch of answers, token by token.

    ``logp``, ``old_logp`` and ``ref_logp`` are ``(N, T)`` log-probabilities of
    each answer token under the policy being trained, the policy that sampled
    the answers, and the frozen reference. ``advantages`` is ``(N,)``, one per
    answer, shared by all its tokens. ``mask`` marks the answer tokens.

    Per token: the PPO clipped surrogate ``min(ratio * A, clip(ratio) * A)``,
    minus ``beta`` times the KL estimate ``exp(ref - logp) - (ref - logp) - 1``
    (always >= 0, and 0 when the two agree). Averaged over each answer's tokens,
    then over answers, as in DeepSeekMath. The loss is its negative.

    ``detail`` also records the extreme tokens (:func:`token_extremes`), for
    printing; it changes nothing that is computed for the loss.
    """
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
            tokens=token_extremes(ratio, log_ref_ratio, kl, mask) if detail else None,
        )


def shuffle_within_groups(rewards: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Each row's rewards in a random order, drawn from ``generator``.

    Every group keeps its own rewards, so its mean, its spread and whether it
    has any signal at all are unchanged; only which answer gets which reward
    is random.
    """
    order = torch.rand(rewards.shape, generator=generator).argsort(dim=1)
    return rewards.gather(1, order)
