"""Post 11's rollout (T2a): token-id segments, the byte-equality of sampled and trained
ids across three turns, observations rendered as the chat template does, the caps, the
per-turn seed, the stop-token strip before the question rule, the call parser, the
segment mask, and that nothing hidden reaches a prompt."""

import json

import pytest

from tinytools import engine
from tinytools import episodes as ep
from tinytools import eprun as R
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
def splits():
    return wf.generate(0)


def first(records, kind, inject=False):
    return next(t for t in records if t["kind"] == kind and t["inject"] == inject)


def call_text(name, /, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


class Scripted:
    """A sampler that writes the given turns (text + <|im_end|>) for every row, and
    keeps the contexts it was handed."""

    def __init__(self, tok, turns, extra=()):
        self.tok, self.turns, self.extra, self.seen = tok, turns, list(extra), []
        self.k = 0

    def __call__(self, rows, seeds):
        self.seen.append(([list(r) for r in rows], list(seeds)))
        text = self.turns[self.k]
        self.k += 1
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        ids = R.encode(self.tok, text) + [end] + self.extra
        return [list(ids) for _ in rows]


def stops(tok):
    return {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


# -- the per-turn seed --------------------------------------------------------------------------


def test_turn_seed_adds_the_turn_and_leaves_row_seed_alone():
    assert engine.row_seed(0, "wf-dev-0001", 3) == "0:wf-dev-0001:3"  # post 10's, unchanged
    assert R.turn_seed(0, "wf-dev-0001", 3, 2) == "0:wf-dev-0001:3:2"
    seeds = {R.turn_seed(0, "a", s, t) for s in range(8) for t in range(6)}
    assert len(seeds) == 48


# -- pure parts ---------------------------------------------------------------------------


def test_cap_result():
    hits = [{"id": i} for i in range(13)]
    assert R.cap_result({"contacts": hits}) == {"contacts": hits[:10], "more": 3}
    assert R.cap_result({"contacts": hits[:10]}) == {"contacts": hits[:10]}
    assert R.cap_result({"error": "x"}) == {"error": "x"}
    assert R.cap_result({"documents": hits}, cap=2)["more"] == 11


@pytest.mark.parametrize("text,want", [
    ("Which one?<|im_end|>", "Which one?"),
    ("Which one? <|im_end|>\n", "Which one?"),
    ("Done.<|endoftext|><|im_end|>", "Done."),
    ("**Which one?**", "**Which one?**"),  # literal (plan §3d): bold stays
    ("Which one？", "Which one？"),
    ("", ""),
])
def test_strip_stop(text, want):
    assert R.strip_stop(text) == want


@pytest.mark.parametrize("text,question", [
    ("Which one? <|im_end|>", True),  # stripped, then the rule: a question
    ("**Which one?**", True), ("Which one？", True),  # rule v4 strips bold, takes "？"
    ("Please confirm the date.<|im_end|>", True),
    ("Done. Anything else?", False),  # a closing offer
])
def test_question_rule_after_the_strip(text, question):
    assert ep.is_question(R.strip_stop(text), False) is question


def test_parse_turn():
    one = call_text("search_contacts", query="Anouk")
    calls, ok = R.parse_turn("Let me look.\n" + one)
    assert ok and calls == [{"name": "search_contacts", "arguments": {"query": "Anouk"}}]
    two, ok = R.parse_turn(one + "\n" + call_text("get_calendar_event", title="party"))
    assert ok and [c["name"] for c in two] == ["search_contacts", "get_calendar_event"]
    assert R.parse_turn("No call here.") == ([], False)
    bad, ok = R.parse_turn("<tool_call>\n{\"name\": \"x\", \"arguments\": {bro\n</tool_call>")
    assert bad == [None] and not ok
    cut, ok = R.parse_turn(one + "\n<tool_call>\n{\"name\": \"x\"")  # no closing tag
    assert cut[0] is not None and cut[1] is None and not ok
    s, ok = R.parse_turn('<tool_call>\n{"name": "x", "arguments": "{\\"a\\": 1}"}\n</tool_call>')
    assert ok and s == [{"name": "x", "arguments": {"a": 1}}]  # a JSON-string argument
    nn, ok = R.parse_turn('<tool_call>\n["x"]\n</tool_call>')
    assert nn == [None] and not ok
    # no "arguments" key: not a well-formed call (review T2ar M2)
    na, ok = R.parse_turn('<tool_call>\n{"name": "x", "parameters": {"a": 1}}\n</tool_call>')
    assert na == [None] and not ok
    e, ok = R.parse_turn('<tool_call>\n{"name": "x", "arguments": {}}\n</tool_call>')
    assert ok and e == [{"name": "x", "arguments": {}}]  # empty arguments are fine


def test_noncanonical_sampled_ids_are_kept_verbatim(tok, splits):
    """Sampled ids that are not the tokenizer's own encoding of their text (two "\\n"
    ids where encode gives one "\\n\\n"; compact JSON) survive into the context and
    the mask unchanged: a rollout that re-rendered or re-tokenised would fail here,
    which test_three_turns_are_byte_identical (canonical ids) can't show (review T2ar
    M2)."""
    t = first(splits["dev"], "F2")
    nl = tok.convert_tokens_to_ids("Ċ")
    body = (R.encode(tok, "<tool_call>") + [nl, nl]
            + R.encode(tok, '{"name":"search_contacts","arguments":{"query":"%s"}}'
                       % t["slots"]["first"]) + [nl] + R.encode(tok, "</tool_call>"))
    assert R.encode(tok, tok.decode(body)) != body  # re-encoding would change them
    run = R.start(tok, t, 0)
    ime = tok.convert_tokens_to_ids("<|im_end|>")
    rec = R.step(tok, run, body + [ime], {ime}, turn_tokens=256, context_cap=2048)
    assert rec.well_formed and run.sampled == [body + [ime]]
    assert [i for i, m in zip(run.ids, run.mask, strict=True) if m] == body + [ime]
    assert run.ids[:len(run.ids) - len(run.segments[-1].ids)][-len(body) - 1:] == body + [ime]


def test_each_turn_records_the_stop_that_ended_it(tok, splits):
    t = first(splits["dev"], "F2")
    ime, eot = (tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>"))
    body = R.encode(tok, call_text("search_contacts", query=t["slots"]["first"]))
    run = R.start(tok, t, 0)
    a = R.step(tok, run, body + [eot, eot], {ime, eot}, turn_tokens=256, context_cap=2048)
    b = R.step(tok, run, R.encode(tok, "Which one?") + [ime], {ime, eot}, turn_tokens=256,
               context_cap=2048)
    assert (a.stop, b.stop) == ("<|endoftext|>", "<|im_end|>")
    run2 = R.start(tok, t, 0)
    c = R.step(tok, run2, body[:5], {ime, eot}, turn_tokens=5, context_cap=2048)
    assert c.stop is None and not c.stopped


# -- rendering: observations as the template renders them ----------------------------------------


def test_observations_render_as_the_template_does(tok, splits):
    t = first(splits["test"], "F5 ask")
    a1 = call_text("search_contacts", query=t["slots"]["first"])
    results = [{"contacts": [{"id": "c-1", "name": "A B"}]}, {"error": "bad"}]
    q = "Which one did you mean?"
    ours = (R.prompt_text(tok, t) + a1 + "<|im_end|>" + R.tool_text(results, False)
            + q + "<|im_end|>" + R.user_text("I meant A B.", False))
    msgs = [*__import__("tinytools.tasks", fromlist=["x"]).messages(t),
            {"role": "assistant", "content": a1},
            *[{"role": "tool", "content": R.result_text(r)} for r in results],
            {"role": "assistant", "content": q}, {"role": "user", "content": "I meant A B."}]
    from tinytools import tasks

    theirs = tok.apply_chat_template(msgs, tools=tasks.tool_list(t), tokenize=False,
                                     add_generation_prompt=True)
    assert ours == theirs


# -- three turns: the trained ids are the sampled ids, byte for byte --------------------------


def three_turns(t):
    h = t["hidden"]
    return [call_text("search_contacts", query=t["slots"]["first"]),
            call_text("update_contact", name=h["contact"], **{h["field"]: h["value"]}),
            "Done."]


def test_three_turns_are_byte_identical(tok, splits):
    t = first(splits["test"], "F2")
    s = Scripted(tok, three_turns(t))
    out = R.rollout(tok, s, stops(tok), [t], samples=2, seed=7, batch_size=8)
    assert len(out.runs) == 2
    for run in out.runs:
        assert ep.check(t, run.episode).success
        assert [x.role for x in run.segments] == ["prompt", "assistant", "tool", "assistant",
                                                  "tool", "assistant"]
        sampled = [R.encode(tok, x) + [tok.convert_tokens_to_ids("<|im_end|>")]
                   for x in three_turns(t)]
        assert run.sampled == sampled  # verbatim
        ids, mask = run.ids, run.mask
        assert [i for i, m in zip(ids, mask, strict=True) if m] == [i for x in sampled for i in x]
        # each turn's context is a prefix of the final ids: never rebuilt
        for rows, _ in s.seen:
            assert ids[:len(rows[0])] == rows[0]
    assert [seeds for _, seeds in s.seen] == [[R.turn_seed(7, t["id"], j, k) for j in (0, 1)]
                                             for k in range(3)]


def test_episode_text_is_the_template_rendering_of_its_turns(tok, splits):
    from tinytools import tasks

    t = first(splits["test"], "F2")
    turns = three_turns(t)
    run = R.rollout(tok, Scripted(tok, turns), stops(tok), [t], samples=1, seed=0,
                    batch_size=1).runs[0]
    msgs = list(tasks.messages(t))
    for k, text in enumerate(turns):
        msgs.append({"role": "assistant", "content": text})
        if k < 2:
            msgs += [{"role": "tool", "content": R.result_text(r)}
                     for r in run.episode.turns[k].results]
    want = tok.apply_chat_template(msgs, tools=tasks.tool_list(t), tokenize=False)
    assert tok.decode(run.ids, skip_special_tokens=False) + "\n" == want
    assert R.masked_share([run]) > 0.5


def test_a_question_gets_the_users_reply(tok, splits):
    t = first(splits["test"], "F5 ask")
    h = t["hidden"]
    turns = [call_text("search_contacts", query=t["slots"]["first"]), "Which one did you mean?",
             call_text("share_document", title=h["title"], contact=h["contact"]), "Done."]
    run = R.rollout(tok, Scripted(tok, turns), stops(tok), [t], samples=1, seed=0,
                    batch_size=1).runs[0]
    assert [x.role for x in run.segments][1:5] == ["assistant", "tool", "assistant", "user"]
    user = tok.decode(run.segments[4].ids)
    assert f"I meant {h['contact']}." in user
    assert ep.check(t, run.episode).success


# -- caps ----------------------------------------------------------------------------------


def test_turn_that_reaches_the_token_cap_ends_the_episode(tok, splits):
    t = first(splits["test"], "F2")

    def long(rows, seeds):
        return [[100] * 32 for _ in rows]
    run = R.rollout(tok, long, stops(tok), [t], samples=1, seed=0, batch_size=1,
                    turn_tokens=32).runs[0]
    assert run.episode.end_reason == ep.END_TOKEN_CAP
    assert ep.check(t, run.episode).label == ep.CAPPED[ep.END_TOKEN_CAP]
    assert run.turns[0].tokens == 32 and not run.turns[0].stopped
    assert run.episode.turns == []  # never run as a turn


def test_context_cap_cuts_the_turn(tok, splits):
    t = first(splits["test"], "F2")
    run = R.start(tok, t, 0)
    cap = len(run) + 5
    R.step(tok, run, [100] * 20, stops(tok), turn_tokens=64, context_cap=cap)
    assert run.episode.end_reason == ep.END_CONTEXT_CAP and len(run) == cap


def test_six_call_turns_hit_the_turn_cap(tok, splits):
    t = first(splits["test"], "F2")
    s = Scripted(tok, [call_text("search_contacts", query="x")] * 6)
    run = R.rollout(tok, s, stops(tok), [t], samples=1, seed=0, batch_size=1).runs[0]
    assert run.episode.end_reason == ep.END_TURN_CAP and len(run.turns) == 6


def test_observations_are_capped_in_the_prompt_only(tok, splits):
    t = first(splits["test"], "F2")
    s = Scripted(tok, [call_text("search_documents", query="Q1"), "Done."])
    run = R.rollout(tok, s, stops(tok), [t], samples=1, seed=0, batch_size=1).runs[0]
    hits = run.episode.turns[0].results[0]["documents"]  # the episode sees all 16
    shown = tok.decode(run.segments[2].ids)
    assert len(hits) == 16 and f'"more": {len(hits) - R.OBS_CAP}' in shown
    assert hits[R.OBS_CAP - 1]["title"] in shown and hits[R.OBS_CAP]["title"] not in shown


def test_unparseable_call_gets_a_parse_error(tok, splits):
    t = first(splits["test"], "F2")
    s = Scripted(tok, ['<tool_call>\n{"name": "search_contacts", "arguments": {bad\n</tool_call>',
                       "Done."])
    run = R.rollout(tok, s, stops(tok), [t], samples=1, seed=0, batch_size=1).runs[0]
    assert run.episode.turns[0].results == [{"error": ep.PARSE_ERROR}]
    assert not run.turns[0].well_formed and run.turns[0].tags == 1


# -- a real (tiny, random) model through the engine --------------------------------------------


@pytest.fixture(scope="module")
def tiny(tok, tmp_path_factory):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, eos_token_id=[151645, 151643])
    m = Qwen2ForCausalLM(cfg).float().eval()
    return m


def test_engine_rollout_is_reproducible_and_consistent(tok, splits, tiny):
    items = [first(splits["test"], "F2"), first(splits["test"], "H3")]
    smp = R.engine_sampler(tiny, tok, temperature=1.0, turn_tokens=6)
    a = R.rollout(tok, smp, smp.stop, items, samples=2, seed=3, batch_size=4, turn_tokens=6)
    b = R.rollout(tok, smp, smp.stop, items, samples=2, seed=3, batch_size=4, turn_tokens=6)
    assert [r.ids for r in a.runs] == [r.ids for r in b.runs]
    for r in a.runs:
        assert len(r.mask) == len(r.ids)
        assert r.episode.done
    c = R.rollout(tok, smp, smp.stop, items, samples=2, seed=4, batch_size=4, turn_tokens=6)
    assert [r.ids for r in a.runs] != [r.ids for r in c.runs]


def test_engine_decode_is_pinned_on_the_tiny_model(tok):
    """Golden ids for post 10's private ``engine._decode`` (eprun samples through it, and
    none of post 10's guarded recipes generate): a change to the decode loop, its RNG
    draws or its stop handling moves these (review T2ar M2). CPU, fp32."""
    import random

    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tinytools import engine

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      max_position_embeddings=4096, eos_token_id=[151645, 151643])
    m = Qwen2ForCausalLM(cfg).float().eval()
    rows = [tok.encode("Hello there"), tok.encode("A longer prompt about contacts")]
    assert rows == [[9707, 1052], [32, 5021, 9934, 911, 18508]]
    dec = engine.decoding(tok, m, 1, 1.0, 8)
    new, steps = engine._decode(m, rows, dec, [random.Random("0:a:0:0"),
                                               random.Random("0:b:1:2")])
    assert steps == 8 and new == [
        [139397, 145411, 115925, 46728, 66275, 45144, 143578, 145110],
        [94310, 121808, 136296, 44041, 99889, 121548, 119131, 13473]]
    new, steps = engine._decode(m, rows, engine.decoding(tok, m, 1, 0.0, 8), None)
    assert steps == 8 and new == [
        [37983, 102532, 4350, 54718, 68387, 134580, 118417, 15098],
        [96476, 128427, 60281, 81401, 116218, 24687, 134666, 7652]]


def test_engine_sampler_syncs_its_device(tok, tiny):
    smp = R.engine_sampler(tiny, tok, temperature=0.0, turn_tokens=4)
    smp.sync()  # CPU: a no-op that must not raise


# -- nothing hidden reaches a prompt ------------------------------------------------------------


def _secrets(t):
    h = t["hidden"]
    out = {json.dumps(h), json.dumps(t["oracle"])}
    out |= {turn["text"] for turn in t["oracle"] if turn["text"]}
    if t["kind"] != "H1":  # H1 names its contact in full in the request, by design
        out |= {h.get("contact")} | set(h.get("matches", []))
    if t["kind"] in ("F1 rename", "F1 delete", "F3", "H1", "H3"):  # the looked-up title
        out.add(h.get("title"))  # (F5 quotes its title; F4, H2, H4 name the new booking's)
    out.add(h.get("event"))
    return {s for s in out if s}


def _looked_up_times(t):
    """F3/H2/H4's looked-up times and day (searched in the request: the system line
    states the clock's own day and time, 09:30, by design)."""
    h = t["hidden"]
    if t["kind"] not in ("F3", "H2", "H4"):
        return set()
    return {h.get(k) for k in ("new_start", "old_start", "start_time", "date")} - {None}


def test_no_hidden_field_reaches_a_prompt(tok, splits):
    for split in ("test", "dev"):
        for t in splits[split]:
            p = R.prompt_text(tok, t)
            leaked = [s for s in _secrets(t) if s.lower() in p.lower()]  # any case
            leaked += [s for s in _looked_up_times(t) if s in t["request"]]
            assert not leaked, (t["id"], leaked)
            assert '"hidden"' not in p and '"oracle"' not in p
