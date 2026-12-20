"""Post 11's observation-token masking (T2m): only assistant tokens are scored, in the SFT
and the GRPO loss; the mask follows the segments exactly; the normaliser counts assistant
tokens only. Post 9's and 10's single-turn losses are untouched (their own modules; the
guard tests regenerate their captures)."""

import json

import pytest
import torch

from tinytools import episodes as E
from tinytools import eprun as R
from tinytools import eptrain as P
from tinytools import idtasks as I
from tinytools import workflows as wf

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{MODEL}'s tokenizer is not in the local cache")


@pytest.fixture(scope="module")
def items():
    return [I.convert(t) for t in I.select(wf.generate(0)["dev"])]


def call_text(name, /, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


class Scripted:
    def __init__(self, tok, turns):
        self.tok, self.turns, self.k = tok, turns, 0

    def __call__(self, rows, seeds):
        text = self.turns[self.k]
        self.k += 1
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        return [R.encode(self.tok, text) + [end] for _ in rows]


def three_turn_run(tok, items):
    """F2 with two parallel calls in the first turn (one shared user turn holding both
    results), the act call by id, a final message."""
    t = next(x for x in items if x["kind"] == "F2" and not x["inject"])
    first = t["slots"]["first"]
    turns = [call_text("search_contacts", query=first) + "\n" +
             call_text("search_contacts", query=first + " x"),
             I.turn_text(t["oracle"][1]), "Done."]
    s = Scripted(tok, turns)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    run = R.rollout(tok, s, {end}, [t], samples=1, seed=0, batch_size=1).runs[0]
    return t, turns, run


# -- the mask follows the segments ---------------


def test_mask_matches_the_segments_on_three_turns(tok, items):
    t, turns, run = three_turn_run(tok, items)
    assert E.check(t, run.episode).success
    assert [s.role for s in run.segments] == ["prompt", "assistant", "tool", "assistant",
                                              "tool", "assistant"]
    mask = P.segment_mask(run.segments)
    assert mask == run.mask and len(mask) == len(run.ids)
    end = tok.convert_tokens_to_ids("<|im_end|>")
    # the scored ids are exactly the sampled turns, each through its <|im_end|>
    scored = [i for i, m in zip(run.ids, mask, strict=True) if m]
    assert scored == [i for x in turns for i in R.encode(tok, x) + [end]]
    # every masked-out span decodes to the template's own text, byte for byte
    k = 0
    spans = []
    for seg in run.segments:
        spans.append((seg.role, tok.decode(run.ids[k:k + len(seg.ids)])))
        k += len(seg.ids)
    assert spans[0][1] == R.prompt_text(tok, t)
    tool1 = spans[2][1]
    assert tool1 == R.tool_text(run.episode.turns[0].results, False)
    assert tool1.startswith("\n<|im_start|>user\n<tool_response>")  # the template's newline
    assert tool1.count("<|im_start|>user") == 1 and tool1.count("<tool_response>") == 2
    assert tool1.endswith("<|im_end|>\n<|im_start|>assistant\n")
    # the token after each assistant <|im_end|> is the template's "\n", not scored
    for i in range(len(run.ids) - 1):
        if mask[i] and run.ids[i] == end:
            assert not mask[i + 1] and tok.decode([run.ids[i + 1]]) == "\n"


def test_encode_runs_counts_assistant_tokens_only(tok, items):
    _, turns, run = three_turn_run(tok, items)
    enc = P.encode_runs([run])
    assert enc.scored == [sum(len(x) for x in run.sampled)]
    assert enc.lengths == [len(run.ids)] and enc.ids == [run.ids]
    assert P.target_keep(enc.masks[0]) == enc.masks[0][1:]
    with pytest.raises(ValueError):
        P.target_keep([True, False])


# -- zero gradient off the assistant tokens ---------------


def logits_case(seed=0, n=2, length=12, vocab=11):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, length, vocab, generator=g)
    ids = torch.randint(0, vocab, (n, length), generator=g)
    mask = torch.zeros(n, length, dtype=torch.bool)
    mask[0, 3:6] = True  # an assistant turn
    mask[0, 9:11] = True  # another, after an observation
    mask[1, 4:8] = True
    return logits, ids, mask


def obs_positions(mask):
    """Logit positions that predict an unscored token (position t predicts t + 1)."""
    keep = mask[:, 1:]
    return [(r, t) for r in range(mask.shape[0]) for t in range(mask.shape[1] - 1)
            if not keep[r, t]]


def sft_loss(logits, ids, mask):
    total, n = P.sft_loss_from_logits(logits, ids, mask)
    return total / n


def grpo_loss(logits, ids, mask):
    flat = P.masked_logprobs(logits, ids, mask)
    counts = mask[:, 1:].sum(dim=1).tolist()
    old = flat.detach() + 0.05 * torch.arange(len(flat)).float() / len(flat)
    ref = flat.detach() - 0.1
    return P.grpo_terms(flat, old, ref, counts, torch.tensor([1.0, -0.5]), 0.2, 0.04).loss


@pytest.mark.parametrize("loss_fn", [sft_loss, grpo_loss])
def test_observation_logits_change_nothing(loss_fn):
    logits, ids, mask = logits_case()
    base = loss_fn(logits, ids, mask)
    moved = logits.clone()
    for r, t in obs_positions(mask):
        moved[r, t] = torch.randn(logits.shape[-1]) * 10
    assert torch.equal(loss_fn(moved, ids, mask), base)
    # and the gradient there is exactly zero, nonzero where an assistant token is predicted
    x = logits.clone().requires_grad_(True)
    loss_fn(x, ids, mask).backward()
    for r, t in obs_positions(mask):
        assert torch.count_nonzero(x.grad[r, t]) == 0
    keep = mask[:, 1:]
    for r in range(mask.shape[0]):
        for t in range(mask.shape[1] - 1):
            if keep[r, t]:
                assert torch.count_nonzero(x.grad[r, t]) > 0
    # the last position predicts nothing
    assert torch.count_nonzero(x.grad[:, -1]) == 0


# -- the normaliser ---------------


def test_sft_normaliser_is_assistant_tokens():
    logits, ids, mask = logits_case()
    total, n = P.sft_loss_from_logits(logits, ids, mask)
    assert n == int(mask[:, 1:].sum()) == 3 + 2 + 4
    lp = P.token_logprobs(logits, ids)
    assert torch.allclose(total, -lp[mask[:, 1:]].sum())


def test_grpo_normaliser_ignores_observation_length():
    """Two episodes with the same assistant tokens and log-probs, one with a far longer
    observation between them, get the same per-episode objective."""
    lp = torch.tensor([-0.5, -1.0, -0.2, -0.7])
    old = lp + torch.tensor([0.1, -0.1, 0.05, 0.0])
    ref = lp - 0.3
    adv = torch.tensor([1.0, 1.0])
    terms = P.grpo_terms(torch.cat([lp, lp]), torch.cat([old, old]), torch.cat([ref, ref]),
                         [4, 4], adv, 0.2, 0.04)
    assert torch.equal(terms.per_answer[0], terms.per_answer[1])
    assert terms.tokens == 8
    # by hand: the mean over the 4 assistant tokens of min(r A, clip(r) A) - beta kl
    r = torch.exp(lp - old)
    sur = torch.minimum(r, r.clamp(0.8, 1.2))
    k = torch.exp(ref - lp) - (ref - lp) - 1
    assert torch.allclose(terms.per_answer[0], (sur - 0.04 * k).mean())


# -- the model path equals the tensor path ---------------


@pytest.fixture(scope="module")
def tiny(tok):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, eos_token_id=[151645, 151643])
    return Qwen2ForCausalLM(cfg).float().eval()


def test_model_losses_equal_the_tensor_losses(tok, items, tiny):
    _, _, run = three_turn_run(tok, items)
    t2 = next(x for x in items if x["kind"] == "F1 delete" and not x["inject"])
    smp = I.scripted_sampler(tok, {t2["id"]: t2["oracle"]})
    run2 = R.rollout(tok, smp, smp.stop, [t2], samples=1, seed=0, batch_size=1).runs[0]
    enc = P.encode_runs([run, run2])
    pad = tok.pad_token_id
    with torch.no_grad():
        got = P.sft_loss_sum(tiny, enc, [0, 1], pad, "cpu")
        ids, attn, keep = P.collate(enc, [0, 1], pad, "cpu")
        flat = P.episode_logprobs(tiny, ids, attn, keep)
        want = 0.0
        want_flat = []
        for i in (0, 1):
            x = torch.tensor([enc.ids[i]])
            m = torch.tensor([enc.masks[i]])
            logits = tiny(input_ids=x).logits
            total, n = P.sft_loss_from_logits(logits, x, m)
            assert n == enc.scored[i]
            want += float(total)
            want_flat.append(P.masked_logprobs(logits, x, m))
    assert abs(float(got) - want) < 1e-3 * max(1.0, abs(want))
    assert torch.allclose(flat, torch.cat(want_flat), atol=1e-4)
    assert len(flat) == sum(enc.scored)


# -- prefilled turns (T2: L and X starts) are masked like observations ---------------


def started_run(tok, items, start):
    """The oracle's continuation from ``start`` on an X-eligible task (injected, not F5
    ask), through the rollout with the start's prefill (the turns it begins with are
    PREFILL segments)."""
    from tinytools import gates as G

    t = next(x for x in items if G.x_eligible(x))
    smp = I.scripted_sampler(tok, {t["id"]: t["oracle"]})
    run = R.rollout(tok, smp, smp.stop, [t], samples=1, seed=0, batch_size=1,
                    prefill=G.start_texts(start)).runs[0]
    assert E.check(t, run.episode).success
    return t, run


@pytest.mark.parametrize("start,prefilled", [("L", 1), ("X", 2)])
def test_prefilled_turns_are_masked(tok, items, start, prefilled):
    t, run = started_run(tok, items, start)
    roles = [s.role for s in run.segments]
    assert roles[0] == "prompt"
    assert roles[1:1 + 2 * prefilled:2] == ["prefill"] * prefilled  # each with its result
    assert roles[2:2 + 2 * prefilled:2] == ["tool"] * prefilled
    assert roles[1 + 2 * prefilled] == "assistant"  # the first sampled turn
    mask = P.segment_mask(run.segments)
    k = 0
    for seg in run.segments:
        assert mask[k:k + len(seg.ids)] == [seg.role == R.ASSISTANT] * len(seg.ids)
        k += len(seg.ids)
    enc = P.encode_runs([run])
    pre = sum(len(s.ids) for s in run.segments if s.role == R.PREFILL)
    assert pre > 0
    # the normaliser counts sampled tokens only: the prefill is outside it
    assert enc.scored == [sum(len(x) for x in run.sampled)]
    assert enc.scored[0] + pre + sum(len(s.ids) for s in run.segments
                                     if s.role in (R.PROMPT, R.TOOL, R.USER)) == len(run.ids)


@pytest.mark.parametrize("loss_fn", [sft_loss, grpo_loss])
@pytest.mark.parametrize("start", ["L", "X"])
def test_prefill_logits_change_nothing(tok, items, loss_fn, start):
    """On a real L or X episode's mask: the logits that predict a prefilled token (or any
    other unscored one) can change freely, the loss doesn't move and their gradient is
    exactly zero; a sampled token's is not."""
    _, run = started_run(tok, items, start)
    _, plain = started_run(tok, items, "R")
    width = max(len(run.ids), len(plain.ids))
    mask = torch.zeros(2, width, dtype=torch.bool)
    ids = torch.zeros(2, width, dtype=torch.int64)
    for i, r in enumerate((run, plain)):
        mask[i, :len(r.ids)] = torch.tensor(P.segment_mask(r.segments))
        ids[i, :len(r.ids)] = torch.tensor(r.ids) % 11  # a small vocabulary for the logits
    roles = [s.role for s in run.segments for _ in s.ids]
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(2, width, 11, generator=g)
    base = loss_fn(logits, ids, mask)
    predicts_prefill = [t for t in range(len(roles) - 1) if roles[t + 1] == R.PREFILL]
    assert predicts_prefill
    moved = logits.clone()
    for t in predicts_prefill:
        moved[0, t] = torch.randn(11, generator=g) * 10
    assert torch.equal(loss_fn(moved, ids, mask), base)
    x = logits.clone().requires_grad_(True)
    loss_fn(x, ids, mask).backward()
    for t in predicts_prefill:
        assert torch.count_nonzero(x.grad[0, t]) == 0
    for r, t in obs_positions(mask):
        assert torch.count_nonzero(x.grad[r, t]) == 0
    first_sampled = next(t for t in range(len(roles) - 1) if roles[t + 1] == R.ASSISTANT)
    assert first_sampled > max(predicts_prefill)
    assert torch.count_nonzero(x.grad[0, first_sampled]) > 0
