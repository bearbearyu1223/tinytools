"""Post 11's observation-token masking (T2m): the SFT and GRPO losses on multi-turn episodes.

An episode is a list of token-id segments (:mod:`tinytools.eprun`): the prompt, then each
assistant turn's ids **exactly as sampled** (its stop token included), each answered by a
tool segment (one user turn holding every ``<tool_response>`` of that call turn, the
template's newlines included) or a user segment (the simulated user's reply). Training
sees the concatenated ids. **Only assistant ids are scored**: the prompt, the tool
results and the user's replies never get a loss or a gradient, because they are not the
model's actions. The mask comes from the segments' roles (:func:`segment_mask`), never
from role names in the text (tool results and the simulated user are both user turns in
Qwen's template).

**Position convention** (post 9's trainer): token t is scored when ``mask[t]``; its
log-prob comes from the logits at position t - 1. So the first assistant token is
predicted from the prompt's last token (``<|im_start|>assistant\\n``), and an assistant
segment's stop token ``<|im_end|>`` is scored (as post 9 and 10 score it), while the
``\\n`` after it, which the template writes, is not.

**SFT** (:func:`sft_loss_sum`, :func:`sft_step`): the summed cross-entropy over the
scored tokens, divided by the step's scored (assistant) tokens: post 9's
:func:`train.token_loss_sum` and :func:`train.accumulate`, fed an episode's ids and
mask (:func:`encode_runs`). Nothing in post 9's trainer changes.

**GRPO** (:func:`grpo_terms`): post 10's objective (:func:`grpo.grpo_objective`, post 8's
lines) with the whole episode as one sequence and its assistant tokens as the "answer":
per-token ratios to the sampling policy on assistant tokens only, clipped, minus beta
times the per-token KL to the reference, averaged over the episode's **assistant**
tokens (the normaliser counts assistant tokens only, however long the tool results).
The advantage is given per episode by the caller (how it is computed, the episode-level
advantage, is T2's, not this module's).

The tensor-level core (:func:`token_logprobs`, :func:`masked_logprobs`) is pure torch
and tested on hand-made logits: changing an observation position's logits leaves both
losses unchanged and its gradient exactly zero. Post 9's and 10's single-turn losses are
not touched (their own modules; the guard tests regenerate their captures).
"""

from __future__ import annotations

from . import eprun as R
from . import train as T

# -- the mask --------------------------------------------------------------------------------


def segment_mask(segments: list[R.Segment]) -> list[bool]:
    """One entry per token: True on assistant segments' ids (the stop token included),
    False on the prompt, tool results and user replies. Pure."""
    return [s.role == R.ASSISTANT for s in segments for _ in s.ids]


def target_keep(mask: list[bool]) -> list[bool]:
    """Which logit positions are scored: position t predicts token t + 1, so ``keep[t] =
    mask[t + 1]`` (length ``len(mask) - 1``). Token 0 is never scored. Pure."""
    if mask and mask[0]:
        raise ValueError("the first token can't be scored: nothing predicts it")
    return list(mask[1:])


def encode_runs(runs: list[R.EpisodeRun]) -> T.Encoded:
    """Episodes as post 9's :class:`train.Encoded` (ids, scored mask, lengths, scored
    counts), the mask from the segments."""
    enc = T.Encoded([], [], [], [])
    for r in runs:
        mask = segment_mask(r.segments)
        target_keep(mask)  # checks the first token isn't scored
        enc.ids.append(r.ids)
        enc.masks.append(mask)
        enc.lengths.append(len(mask))
        enc.scored.append(sum(mask))
    return enc


# -- the tensor-level core ------------------------------------------------------------------------


def token_logprobs(logits, ids):
    """``log p(ids[:, t + 1] | ...)`` from full logits ``(N, L, V)``: ``(N, L - 1)``,
    float32. Pure torch."""
    import torch.nn.functional as F

    lp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    return lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def masked_logprobs(logits, ids, mask):
    """The scored tokens' log-probs, flat in row-major order, from full logits: what the
    model path (:func:`episode_logprobs`) computes from scored positions only. ``mask``
    ``(N, L)`` bool, token-aligned. Pure torch."""
    return token_logprobs(logits, ids)[mask[:, 1:]]


def sft_loss_from_logits(logits, ids, mask):
    """(summed cross-entropy over scored tokens, scored tokens). Pure torch."""
    lp = masked_logprobs(logits, ids, mask)
    return -lp.sum(), int(mask[:, 1:].sum())


def padded(flat, counts: list[int]):
    """(rows, longest) from a flat row-major vector, and its float mask: post 10's
    ``rlrun._padded``."""
    from .rlrun import _padded

    return _padded(flat, counts)


def grpo_terms(logp_flat, old_flat, ref_flat, counts: list[int], advantages, clip: float,
               beta: float):
    """Post 10's :func:`grpo.grpo_objective` on episodes: ``*_flat`` are the assistant
    tokens' log-probs, flat row-major (``counts[i]`` per episode); per-token ratios on
    assistant tokens only, averaged per episode over its assistant tokens."""
    from . import grpo as G

    logp, m = padded(logp_flat, counts)
    old, _ = padded(old_flat, counts)
    ref, _ = padded(ref_flat, counts)
    return G.grpo_objective(logp, old, ref, advantages, m, clip, beta)


# -- the model path ------------------------------------------------------------------------------


def collate(enc: T.Encoded, rows: list[int], pad: int, device):
    """Right-padded ids, the 4-D attention mask, and ``keep`` ``(N, L - 1)`` (position t
    predicts a scored token), for episodes ``rows``: post 9's padding and mask, moved to
    the device only (no dtype change in the move: the MPS bug)."""
    import torch

    width = max(enc.lengths[i] for i in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.int64)
    keep = torch.zeros((len(rows), width - 1), dtype=torch.bool)
    for k, i in enumerate(rows):
        n = enc.lengths[i]
        ids[k, :n] = torch.tensor(enc.ids[i], dtype=torch.int64)
        keep[k, :n - 1] = torch.tensor(target_keep(enc.masks[i]), dtype=torch.bool)
    attn = T.attention_mask_4d([enc.lengths[i] for i in rows], width)
    return ids.to(device), attn.to(device), keep.to(device)


def episode_logprobs(model, ids, attn, keep):
    """The scored (assistant) tokens' log-probs, flat row-major, float32: post 10's
    :func:`rlrun.reply_logprobs` with the episode's keep mask (logits only where kept)."""
    from .rlrun import reply_logprobs

    return reply_logprobs(model, ids, attn, keep)


def sft_loss_sum(model, enc: T.Encoded, rows: list[int], pad: int, device):
    """Summed cross-entropy over episodes ``rows``' assistant tokens: post 9's
    :func:`train.token_loss_sum` on :func:`train._collate` (labels -100 off the mask)."""
    ids, attn, labels = T._collate(enc, rows, pad, device)
    return T.token_loss_sum(model, ids, attn, labels)


def sft_step(model, enc: T.Encoded, rows: list[int], budget: int, pad: int, device) -> float:
    """Forward and backward of one optimizer step over episodes ``rows`` (micro-batched
    by ``budget`` tokens, gradients accumulated, the loss divided by the step's assistant
    tokens): post 9's :func:`train.accumulate`. Returns the step's mean token loss."""
    mbs = T.micro_batches(list(rows), enc.lengths, budget)
    n_scored = sum(enc.scored[i] for i in rows)
    total = T.accumulate(model, enc, mbs, n_scored, pad, device)
    return total / n_scored
