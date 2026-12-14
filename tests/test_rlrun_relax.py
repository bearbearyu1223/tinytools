"""update_or_relax: a nondeterminism error mid-update is redone in warn_only mode, and
the batch still gets exactly K optimizer steps with the clean update's adapter.

At K = 1 the error can only come before opt.step, so the whole update is redone (as
before). At K = 3 an error in inner step 2 or 3 comes after inner step 1 has stepped the
optimizer; redoing the whole update would train the batch 1 + 3 times and take its "old"
log-probs from the moved model, so the redo resumes at the inner step that failed.
"""

import pytest
import torch
from test_rlrun import _wrapped, rows, tiny_model

from tinytools import grpo as G
from tinytools import rlrun
from tinytools.lora import adapter_state

ADV = [1.0, -1.0, 0.5, -0.5, 0.0, 0.0]
ERR = "index_add_cuda_ does not have a deterministic implementation"


def _setup():
    m = tiny_model()
    w = _wrapped(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    return m, w, opt


def _clean(s):
    prompts, replies = rows()
    m, w, opt = _setup()
    h, first = rlrun.grpo_update(m, w, opt, prompts, replies, ADV, s, 0, "cpu")
    return adapter_state(w), h, first


# reply_logprobs calls: 1 = the reference pass, then one per inner step (one micro-batch)
@pytest.mark.parametrize("inner_steps, fail_call, redone_from", [
    (1, 1, None), (1, 2, None), (3, 2, None), (3, 3, 2), (3, 4, 3)])
def test_relaxed_redo_takes_exactly_k_optimizer_steps(monkeypatch, inner_steps, fail_call,
                                                      redone_from):
    s = G.Settings(token_budget=10_000, inner_steps=inner_steps)
    clean, clean_h, clean_first = _clean(s)

    prompts, replies = rows()
    m, w, opt = _setup()
    steps = {"n": 0}
    real_step = opt.step

    def counting_step(*a, **k):
        steps["n"] += 1
        return real_step(*a, **k)

    opt.step = counting_step
    real_lp = rlrun.reply_logprobs
    calls = {"n": 0, "raised": False}

    def flaky(model, ids, attn, keep):
        calls["n"] += 1
        if calls["n"] == fail_call and not calls["raised"]:
            calls["raised"] = True
            raise RuntimeError(ERR)
        return real_lp(model, ids, attn, keep)

    monkeypatch.setattr(rlrun, "reply_logprobs", flaky)
    was = torch.is_deterministic_algorithms_warn_only_enabled()
    det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        h, first, note = rlrun.update_or_relax(m, w, opt, prompts, replies, ADV, s, 0, "cpu",
                                               "step 1")
    finally:
        torch.use_deterministic_algorithms(det, warn_only=was)
    assert calls["raised"]
    assert note.startswith("warn_only from step 1: index_add_cuda_")
    assert note.endswith(f"(redone from inner step {redone_from})") == (redone_from is not None)
    assert steps["n"] == inner_steps, f"{steps['n']} optimizer steps on one batch"
    assert len(h) == inner_steps
    assert first == clean_first
    for a, b in zip(h, clean_h, strict=True):
        assert a.loss.item() == pytest.approx(b.loss.item(), abs=1e-6)
        assert a.clipped == b.clipped
    got = adapter_state(w)
    for k in clean:
        torch.testing.assert_close(got[k], clean[k])


def test_no_error_no_note():
    s = G.Settings(token_budget=10_000, inner_steps=3)
    clean, _, _ = _clean(s)
    prompts, replies = rows()
    m, w, opt = _setup()
    _, _, note = rlrun.update_or_relax(m, w, opt, prompts, replies, ADV, s, 0, "cpu", "x")
    assert note == ""
    got = adapter_state(w)
    for k in clean:
        torch.testing.assert_close(got[k], clean[k])


def test_other_errors_are_raised(monkeypatch):
    s = G.Settings(token_budget=10_000, inner_steps=3)
    prompts, replies = rows()
    m, w, opt = _setup()

    def broken(*a, **k):
        raise RuntimeError("out of something else")

    monkeypatch.setattr(rlrun, "reply_logprobs", broken)
    with pytest.raises(RuntimeError, match="something else"):
        rlrun.update_or_relax(m, w, opt, prompts, replies, ADV, s, 0, "cpu", "x")
