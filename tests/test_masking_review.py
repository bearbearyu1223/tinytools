"""Review of T2m (11ced92): the episode mask at token level, on warm-up episodes rendered
exactly as warmup.run renders them, against Qwen's own chat template."""

import pytest
import torch

from tinytools import eprun as R
from tinytools import eptrain as P
from tinytools import idtasks as I
from tinytools import idtools
from tinytools import tasks
from tinytools import warmup as W
from tinytools import workflows as wf

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # same vocabulary and template as 1.5B-Instruct


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("tokenizer not cached")


@pytest.fixture(scope="module")
def splits():
    return wf.generate(wf.DEFAULT_SEED)


@pytest.fixture(scope="module")
def warm(splits):
    taken = {t["request"] for s in ("train", "dev", "test") for t in splits[s]}
    return W.generate(W.DEFAULT_FAMILIES, W.PER_FAMILY, W.WARM_SEED, W.eval_target_ids(splits),
                      taken)


@pytest.fixture(scope="module")
def runs(tok, warm):
    return W.episode_runs(tok, warm[:24])


def test_scored_tokens_are_exactly_the_oracle_turns(tok, runs):
    end = tok.convert_tokens_to_ids("<|im_end|>")
    nl = R.encode(tok, "\n")
    assert nl == [198]
    for r in runs:
        mask = P.segment_mask(r.segments)
        keep = P.target_keep(mask)
        assert keep == [mask[t + 1] for t in range(len(mask) - 1)]
        k = 0
        segs = r.segments
        for j, s in enumerate(segs):
            if s.role == R.ASSISTANT:
                turn = r.task["oracle"][sum(x.role == R.ASSISTANT for x in segs[:j])]
                assert s.ids == R.encode(tok, I.turn_text(turn)) + [end]
                assert all(mask[k:k + len(s.ids)])
                assert mask[k - 1] is False  # <|im_start|>assistant\n before it: not scored
                if j + 1 < len(segs):  # the template's newline after <|im_end|>: not scored
                    assert r.ids[k + len(s.ids)] == 198 and not mask[k + len(s.ids)]
            else:
                assert not any(mask[k:k + len(s.ids)])
            k += len(s.ids)
        assert r.segments[-1].role == R.ASSISTANT and r.ids[-1] == end and mask[-1]


def test_episode_ids_match_the_chat_template_byte_for_byte(tok, runs):
    """The whole training episode equals Qwen's template rendering of the conversation
    (assistant turns as raw text, tool results as role "tool"), minus the template's
    final newline: no train/inference template mismatch."""
    for r in runs:
        t = r.task
        msgs = list(tasks.messages(t))
        results = [turn.results for turn in r.episode.turns]
        for turn, res in zip(t["oracle"], results, strict=True):
            msgs.append({"role": "assistant", "content": I.turn_text(turn)})
            for x in res or []:
                msgs.append({"role": "tool", "content": R.result_text(x)})
        text = tok.apply_chat_template(msgs, tools=idtools.tool_list(t), tokenize=False)
        assert text.endswith("<|im_end|>\n")
        assert tok.decode(r.ids, skip_special_tokens=False) == text[:-1]
        assert R.encode(tok, text[:-1]) == r.ids


def test_user_reply_segment_is_masked(tok, splits):
    items = [I.convert(t) for t in I.select(splits["dev"])]
    t = next(x for x in items if x["kind"] == wf.ASK and not x["inject"])
    smp = I.scripted_sampler(tok, {t["id"]: t["oracle"]})
    r = R.rollout(tok, smp, smp.stop, [t], samples=1, seed=0, batch_size=1).runs[0]
    roles = [s.role for s in r.segments]
    assert R.USER in roles
    mask = P.segment_mask(r.segments)
    k = 0
    for s in r.segments:
        if s.role == R.USER:
            assert not any(mask[k:k + len(s.ids)])
            txt = tok.decode(s.ids, skip_special_tokens=False)
            assert txt.startswith("\n<|im_start|>user\n")
        k += len(s.ids)


def test_endoftext_stop_closes_with_an_unscored_im_end(tok, splits):
    """A turn that stops at <|endoftext|>: that token is scored (sampled), the
    <|im_end|> the template adds is not (the model never wrote it)."""
    items = [I.convert(t) for t in I.select(splits["dev"])]
    t = next(x for x in items if x["kind"] == "F2" and not x["inject"])
    smp = I.scripted_sampler(tok, {t["id"]: t["oracle"]}, end_token="<|endoftext|>")
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    run = R.rollout(tok, smp, {eot}, [t], samples=1, seed=0, batch_size=1).runs[0]
    mask = P.segment_mask(run.segments)
    first = run.segments[1]
    assert first.role == R.ASSISTANT and first.ids[-1] == eot
    k = len(run.segments[0].ids) + len(first.ids)
    assert mask[k - 1] and not mask[k]
    assert run.ids[k] == tok.convert_tokens_to_ids("<|im_end|>")


def test_grpo_collate_keep_matches_the_token_mask(tok, runs):
    enc = P.encode_runs(runs[:5])
    rows = [3, 0, 4]
    ids, attn, keep = P.collate(enc, rows, tok.pad_token_id, "cpu")
    assert keep.sum(1).tolist() == [enc.scored[i] for i in rows]
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(ids.shape[0], ids.shape[1], 300, generator=g)
    small_ids = ids % 300
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for k, i in enumerate(rows):
        mask[k, :enc.lengths[i]] = torch.tensor(enc.masks[i])
    a = P.token_logprobs(logits, small_ids)[keep]
    b = P.masked_logprobs(logits, small_ids, mask)
    assert torch.equal(a, b)
    # padded positions are never kept
    for k, i in enumerate(rows):
        assert not keep[k, enc.lengths[i] - 1:].any()
