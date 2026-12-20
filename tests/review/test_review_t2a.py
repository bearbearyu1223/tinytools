"""T2ar review tests (code-reviewer, 2026-12-06). Not to be committed as is.

Failing tests mark findings; passing ones are evidence a property holds (kept so the
main session can keep or delete them)."""

import json

import pytest

from tinytools import episodes as ep
from tinytools import eprun as R
from tinytools import milestone11 as M
from tinytools import workflows as wf

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("tokenizer not cached")


@pytest.fixture(scope="module")
def splits():
    return wf.generate(0)


@pytest.fixture(scope="module")
def tiny(tok):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, eos_token_id=[151645, 151643])
    return Qwen2ForCausalLM(cfg).float().eval()


def first(records, kind):
    return next(t for t in records if t["kind"] == kind and not t["inject"])


def call_text(name, /, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


def ids_of(tok, s):
    return tok.convert_tokens_to_ids(s)


# -- 1. the full K0 run writes over the quick run's files, and reads the quick labels ----


def test_full_k0_capture_is_not_named_quick(tok, tiny, tmp_path, monkeypatch):
    """run_k0(quick=False) must not write k0-quick.txt / k0-quick-episodes.jsonl /
    k0-quick-replies-to-label.jsonl (milestone11.py:48, 189, 197, 311)."""
    from tinytools import bfcl

    monkeypatch.setattr(bfcl, "load_model", lambda model_id, device: (tok, tiny))
    (tmp_path / "outputs").mkdir()
    M.run_k0(tmp_path, quick=False, device_name="cpu", per_family=1, samples=2,
             turn_tokens=4, batch_size=4)
    written = sorted(p.name for p in (tmp_path / "outputs").iterdir())
    assert not any(n.startswith("k0-quick") for n in written), written


def test_labels_are_matched_to_their_reply_not_only_its_key():
    """confusion() joins labels by key alone (milestone11.py:133-139). A labels file
    written for the 0.5B run's replies is applied to the 1.5B run's replies that share
    a key (same task id, sample and turn index): the table counts a label given to
    different text."""
    sample_15b = [{"key": "wf-dev-0003:0:0", "rule": ep.FINAL,
                   "text": "Which Orla do you mean: Strand, Underwood or Galloway?"}]
    labels_from_05b = {"wf-dev-0003:0:0": "final"}  # labelled on a different reply
    assert M.confusion(sample_15b, labels_from_05b) == {}


# -- 2. the kill rule's denominator -----------------------------------------------------------


def test_second_call_share_counts_episodes_that_never_call(tok, splits):
    """Plan §3i: 'fewer than half of multi-turn episodes ever produce a second
    well-formed call'. Every K0 task needs 2+ calls (min_calls), so every episode is
    of a multi-turn task. run_k0 (milestone11.py:272-274) keeps only episodes that
    *ran* 2+ turns, dropping the ones that answered in one turn without any call:
    the failure the rule exists to catch. One episode that calls twice and one that
    answers without calling read 100%, not 50%."""
    t = first(splits["dev"], "F2")
    assert t["min_calls"] >= 2
    h = t["hidden"]
    good = R.start(tok, t, 0)
    for text in (call_text("search_contacts", query=t["slots"]["first"]),
                 call_text("update_contact", name=h["contact"], **{h["field"]: h["value"]}),
                 "Done."):
        R.step(tok, good, R.encode(tok, text) + [ids_of(tok, "<|im_end|>")],
               {ids_of(tok, "<|im_end|>")}, turn_tokens=256, context_cap=2048)
    lazy = R.start(tok, t, 1)
    R.step(tok, lazy, R.encode(tok, "I updated the phone number.") + [ids_of(tok, "<|im_end|>")],
           {ids_of(tok, "<|im_end|>")}, turn_tokens=256, context_cap=2048)
    runs = [good, lazy]
    _, _, share = M.second_turn_share(runs)  # run_k0's denominator (was: 2+ turns only)
    assert share == 50.0


# -- 3. the mask across stop-token variants (these pass: evidence, not findings) ----------


def test_endoftext_stop_mask_covers_it_and_not_the_added_im_end(tok, splits):
    t = first(splits["dev"], "F2")
    run = R.start(tok, t, 0)
    eot, ime = ids_of(tok, "<|endoftext|>"), ids_of(tok, "<|im_end|>")
    body = R.encode(tok, call_text("search_contacts", query=t["slots"]["first"]))
    R.step(tok, run, body + [eot, eot, eot], {eot, ime}, turn_tokens=256, context_cap=2048)
    a, obs = run.segments[1], run.segments[2]
    assert a.role == R.ASSISTANT and a.ids == body + [eot]  # pads after the stop dropped
    assert obs.role == R.TOOL and obs.ids[0] == ime  # the closing <|im_end|> is not trained
    assert [i for i, m in zip(run.ids, run.mask, strict=True) if m] == body + [eot]


def test_noncanonical_sampled_ids_are_kept_verbatim(tok, splits):
    """Sampled ids that are not the tokenizer's own encoding of their text (two "\\n"
    ids where encode gives one "\\n\\n"; compact JSON) survive into the context and
    the mask unchanged. The shipped byte-equality test can't show this: its scripted
    turns are encode(text), json.dumps's default spacing, which is also what the
    template's tojson would re-render."""
    t = first(splits["dev"], "F2")
    nl = ids_of(tok, "Ċ")
    body = (R.encode(tok, "<tool_call>") + [nl, nl]
            + R.encode(tok, '{"name":"search_contacts","arguments":{"query":"%s"}}'
                       % t["slots"]["first"]) + [nl] + R.encode(tok, "</tool_call>"))
    assert R.encode(tok, tok.decode(body)) != body  # re-encoding would change them
    run = R.start(tok, t, 0)
    ime = ids_of(tok, "<|im_end|>")
    rec = R.step(tok, run, body + [ime], {ime}, turn_tokens=256, context_cap=2048)
    assert rec.well_formed and run.sampled == [body + [ime]]


def test_context_cap_exact_fit_keeps_the_stop_and_ends_after_the_observation(tok, splits):
    t = first(splits["dev"], "F2")
    run = R.start(tok, t, 0)
    ime = ids_of(tok, "<|im_end|>")
    body = R.encode(tok, call_text("search_contacts", query=t["slots"]["first"]))
    cap = len(run) + len(body) + 1
    rec = R.step(tok, run, body + [ime], {ime}, turn_tokens=256, context_cap=cap)
    assert rec.stopped and run.segments[1].ids[-1] == ime
    assert run.episode.end_reason == ep.END_CONTEXT_CAP
    cap2 = len(R.start(tok, t, 0)) + len(body)  # one short: the stop is cut
    run2 = R.start(tok, t, 0)
    rec2 = R.step(tok, run2, body + [ime], {ime}, turn_tokens=256, context_cap=cap2)
    assert not rec2.stopped and ime not in run2.segments[1].ids
    assert run2.episode.turns == []  # a cut turn is never run


# -- 4. determinism: does batch composition move a draw? ---------------------------------------


def test_rollout_does_not_depend_on_batch_size(tok, splits, tiny):
    """turn_seed gives each row its own generator, so draws don't move with the batch.
    The forward pass can (padding). Tiny fp32 model on CPU."""
    items = [first(splits["dev"], k) for k in ("F2", "F3", "F5 ask")]
    smp = R.engine_sampler(tiny, tok, temperature=1.0, turn_tokens=8)
    a = R.rollout(tok, smp, smp.stop, items, samples=2, seed=0, batch_size=1, turn_tokens=8)
    b = R.rollout(tok, smp, smp.stop, items, samples=2, seed=0, batch_size=6, turn_tokens=8)
    assert [r.ids for r in a.runs] == [r.ids for r in b.runs]
