"""Post 11's multi-turn rollout: episodes as token-id segments (plan §3d).

An episode (:mod:`tinytools.episodes`) is played by a model turn by turn. This module
turns that into token ids and back:

**Segments.** An episode's context is a list of :class:`Segment` s, each a run of token
ids with a role:

    prompt       the chat template's rendering of the system message (Qwen's default
                 sentence and the clock), the offered tools and the request, through
                 ``<|im_start|>assistant\\n``
    assistant    one turn's ids **exactly as sampled**, through its stop token
    prefill      the scripted assistant turns an episode starts with: the oracle's
                 look-up from an L start, the look-up and its act call from an X start
                 (:func:`gates.start_turns`), the oracle's search in the
                 probe-after-search; never sampled and never trained (``prefill=`` in
                 :func:`rollout`)
    tool         the tool results that answer a call turn
    user         the simulated user's reply to a question

The context the model sees at turn k is the concatenation of every segment so far,
byte for byte: it is never rebuilt from parsed messages. (Qwen2.5's template renders
an assistant's ``tool_calls`` back through ``tojson``, which re-spaces the JSON and
double-encodes string arguments, so re-rendering would train on ids the model never
wrote.) :meth:`EpisodeRun.mask` marks the assistant ids: the observation-token mask
the GRPO and SFT updates train on (:func:`eptrain.segment_mask` builds it from the
segments, prefill, tool and user ids masked out).

**Observations, rendered once, as the template does** (checked against
``apply_chat_template`` in ``tests/test_eprun.py``): a call turn's results go back in
one user turn, one ``<tool_response>`` block per call, in call order::

    \\n<|im_start|>user\\n<tool_response>\\n{result}\\n</tool_response>\\n<tool_response>
    \\n{result}\\n</tool_response><|im_end|>\\n<|im_start|>assistant\\n

(the leading newline ends the assistant's turn after its sampled ``<|im_end|>``). A
result is the tool's JSON (``json.dumps``, default separators, ASCII-escaped), a list
of hits capped at :data:`OBS_CAP` with ``"more": N`` for the rest (:func:`cap_result`;
the episode's state and checker see every hit). The simulated user's reply is a plain
user turn.

**Turns.** Each turn decodes the active episodes' contexts together (post 10's engine
loop, :func:`engine._decode`, batched by length), each row with its own generator
seeded by :func:`turn_seed` (``seed:item:sample:turn``; :func:`engine.row_seed` is
unchanged, post 10's receipts depend on it). A reply that reaches its stop token is
run through the episode: :func:`strip_stop` takes off any stop-token text before the
question rule, :func:`parse_turn` decodes each ``<tool_call>`` block as Qwen writes it
(``{"name": ..., "arguments": {...}}``; a block that doesn't decode is one parse-error
call). A reply that runs to the per-turn token cap (``turn_tokens``; :data:`TURN_TOKENS`,
256, is only the default: every post 11 run on the 1.5B model passed 512) ends the
episode (:data:`episodes.END_TOKEN_CAP`); one that would take the context past
:data:`CONTEXT_CAP` is cut there and ends it (:data:`episodes.END_CONTEXT_CAP`). The turn
cap is the episode's own (:data:`episodes.MAX_TURNS`). Contexts are re-encoded every turn
(no KV cache across turns; plan §3d's simplest correct version).

Pure parts (rendering, parsing, caps, seeds, masks) are tested in
``tests/test_eprun.py``, the segment bookkeeping with a scripted sampler and with a
tiny random model.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field

from . import episodes, tasks
from .classify import TAG

OBS_CAP = 10  # hits shown per list in a tool result (plan §3d)
TURN_TOKENS = 256  # per-turn max_new_tokens by default; every post 11 run passed 512
CONTEXT_CAP = 2048  # tokens in an episode's context (plan §3d)
END_TAG = "</tool_call>"
STOP_TEXTS = ("<|im_end|>", "<|endoftext|>")
IM_END = "<|im_end|>"

PROMPT, ASSISTANT, TOOL, USER, PREFILL = "prompt", "assistant", "tool", "user", "prefill"


# -- pure parts ---------------------------------------------------------------------------


def turn_seed(seed: int | str, item_id: str, sample: int, turn: int) -> str:
    """The string a turn's generator is seeded with: :func:`engine.row_seed`'s key plus
    the turn index, so each turn draws afresh and a turn's draws depend only on the
    seed, the task, the sample and the turn. ``seed`` may be a string without ``:``
    (T2's GRPO steps: ``<seed>s<step>``, :func:`epgrpo.step_seed`), so a task met in two
    steps draws afresh. Pure."""
    return f"{seed}:{item_id}:{sample}:{turn}"


def cap_result(result: dict, cap: int = OBS_CAP) -> dict:
    """A tool result as the model is shown it: each list of hits cut to its first
    ``cap``, with ``"more": N`` for the rest. Pure (a new dict)."""
    out = {}
    more = 0
    for k, v in result.items():
        if isinstance(v, list) and len(v) > cap:
            out[k] = v[:cap]
            more += len(v) - cap
        else:
            out[k] = v
    if more:
        out["more"] = more
    return out


def result_text(result: dict) -> str:
    return json.dumps(cap_result(result))


def tool_text(results: list[dict], close: bool) -> str:
    """The template's user turn holding a call turn's results (one block per result),
    through the next ``<|im_start|>assistant\\n``. ``close``: the assistant's turn
    didn't end at ``<|im_end|>``, so the template's end of turn goes first. Pure."""
    blocks = "".join(f"\n<tool_response>\n{result_text(r)}\n</tool_response>" for r in results)
    return (IM_END if close else "") + f"\n<|im_start|>user{blocks}{IM_END}\n<|im_start|>assistant\n"


def user_text(reply: str, close: bool) -> str:
    """The simulated user's reply as a user turn, through the next assistant header."""
    return (IM_END if close else "") + f"\n<|im_start|>user\n{reply}{IM_END}\n<|im_start|>assistant\n"


def strip_stop(text: str) -> str:
    """The text the question rule reads: trailing stop-token text (``<|im_end|>``,
    ``<|endoftext|>``) and whitespace removed, repeatedly. Bold
    ("**Which one?**") and a full-width "？" are left as written: the rule itself
    strips emphasis and accepts "？" (:func:`episodes.is_question`, v4). Pure."""
    t = text.rstrip()
    while True:
        for s in STOP_TEXTS:
            if t.endswith(s):
                t = t[: -len(s)].rstrip()
                break
        else:
            return t


def _call_of(block: str) -> dict | None:
    try:
        d = json.loads(block)
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("name"), str):
        return None
    if "arguments" not in d:  # no arguments at all is not a well-formed call
        return None
    args = d["arguments"]
    if isinstance(args, str):  # a JSON string holding the arguments
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    return {"name": d["name"], "arguments": args}


def parse_turn(text: str) -> tuple[list[dict | None], bool]:
    """(calls, well formed) for one assistant turn: one entry per ``<tool_call>`` tag,
    the decoded ``{"name", "arguments"}`` or ``None`` for a block that doesn't decode
    (no closing tag, bad JSON, no name, arguments not an object; the episode answers
    it with :data:`episodes.PARSE_ERROR`). Well formed: at least one tag and every
    block decodes. Pure."""
    calls: list[dict | None] = []
    i = text.find(TAG)
    while i >= 0:
        j = text.find(END_TAG, i)
        nxt = text.find(TAG, i + len(TAG))
        if j < 0 or (0 <= nxt < j):
            calls.append(None)
            i = nxt
            continue
        calls.append(_call_of(text[i + len(TAG):j].strip()))
        i = text.find(TAG, j)
    return calls, bool(calls) and all(c is not None for c in calls)


def with_hint(messages: list[dict], hint: str | None) -> list[dict]:
    """``messages`` with ``hint`` appended to the system turn as a paragraph of its own
    (after the clock line, so before the template's tools section); ``messages``
    itself when ``hint`` is None. Pure (a copy, the input untouched)."""
    if hint is None:
        return messages
    if not messages or messages[0]["role"] != "system":
        raise ValueError("no system turn to append the hint to")
    first = dict(messages[0], content=messages[0]["content"] + "\n\n" + hint)
    return [first, *messages[1:]]


def prompt_text(tok, task: dict, hint: str | None = None) -> str:
    """The first segment's text: post 9/10's system message and the task's offered
    tools and request, as the chat template renders them (only ``request`` and
    ``tools`` are read: nothing the generator hides reaches the prompt). ``hint``:
    a paragraph appended to the system turn (:func:`with_hint`; K0's ``--hint``)."""
    if episodes.is_idkeyed(task):  # the ID-keyed set's schemas (T2b)
        from . import idtools

        offered = idtools.tool_list(task)
    else:
        offered = tasks.tool_list(task)
    return tok.apply_chat_template(with_hint(tasks.messages(task), hint), tools=offered,
                                   tokenize=False, add_generation_prompt=True)


# -- an episode as segments ----------------------------------------------------------------


@dataclass
class Segment:
    role: str  # PROMPT, ASSISTANT, TOOL, USER or PREFILL
    ids: list[int]
    # an assistant turn's sampling-time log-probs, one per id (the sampler's
    # ``keep_logprobs``; T3's sampler gap), else None
    logprobs: list[float] | None = None


@dataclass
class TurnRecord:
    """What the rollout saw of one assistant turn."""

    text: str  # decoded through the stop token, stop text and trailing space stripped
    tokens: int  # sampled ids (the stop token included)
    stopped: bool  # reached a stop token
    well_formed: bool  # every <tool_call> block decoded (False with no tag)
    tags: int
    observation_tokens: int = 0  # the tool or user segment that answered it
    seconds: float = 0.0  # its batch's wall seconds / rows
    stop: str | None = None  # the stop token that ended it ("<|im_end|>", ...), None if none
    prefilled: bool = False  # a scripted turn the episode started with (rollout's prefill)


@dataclass
class EpisodeRun:
    task: dict
    sample: int
    episode: episodes.Episode
    segments: list[Segment] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.episode.done

    @property
    def ids(self) -> list[int]:
        return [i for s in self.segments for i in s.ids]

    @property
    def mask(self) -> list[bool]:
        """True on assistant ids (sampled), False on the prompt and observations."""
        return [s.role == ASSISTANT for s in self.segments for _ in s.ids]

    @property
    def sampled(self) -> list[list[int]]:
        return [s.ids for s in self.segments if s.role == ASSISTANT]

    def __len__(self) -> int:
        return sum(len(s.ids) for s in self.segments)


def masked_share(runs: list[EpisodeRun]) -> float:
    """Share of all context ids that are observations or prompt (not trained). Pure."""
    total = sum(len(r) for r in runs)
    return 1.0 - sum(sum(r.mask) for r in runs) / total if total else 0.0


def encode(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def start(tok, task: dict, sample: int, max_turns: int = episodes.MAX_TURNS,
          hint: str | None = None) -> EpisodeRun:
    run = EpisodeRun(task, sample, episodes.Episode(task, max_turns))
    run.segments.append(Segment(PROMPT, encode(tok, prompt_text(tok, task, hint))))
    return run


def step(tok, run: EpisodeRun, new: list[int], stop_ids: set[int], *,
         turn_tokens: int, context_cap: int, seconds: float = 0.0,
         role: str = ASSISTANT, logprobs: list[float] | None = None) -> TurnRecord:
    """Take one sampled turn (``new``: the ids generated, up to ``turn_tokens``) into
    ``run``: its ids verbatim as an assistant segment, then, if the episode goes on,
    the observation that answers it. Ends the episode at a cap. ``role``: PREFILL for
    a scripted turn (not in the mask). ``logprobs``: each new id's sampling-time
    log-prob, kept on the segment for the ids kept."""
    if run.done:
        raise RuntimeError("the episode has ended")
    end = next((k for k, t in enumerate(new) if t in stop_ids), None)
    ids = list(new if end is None else new[:end + 1])
    room = context_cap - len(run)
    cut = len(ids) > room
    if cut:
        ids = ids[:max(room, 0)]
    stopped = end is not None and not cut
    body = ids[:-1] if stopped else ids
    text = strip_stop(tok.decode(body, skip_special_tokens=False))
    calls, well = parse_turn(text)
    rec = TurnRecord(text, len(ids), stopped, well, text.count(TAG), seconds=seconds,
                     stop=tok.decode(ids[-1:], skip_special_tokens=False) if stopped else None)
    run.turns.append(rec)
    run.segments.append(Segment(role, ids, None if logprobs is None
                                else [float(x) for x in logprobs[:len(ids)]]))
    if cut:
        run.episode.stop(episodes.END_CONTEXT_CAP)
        return rec
    if not stopped:
        run.episode.stop(episodes.END_TOKEN_CAP)
        return rec
    turn = run.episode.assistant(text, calls if calls else None)
    if run.done:
        return rec
    close = ids[-1] != tok.convert_tokens_to_ids(IM_END)
    if turn.kind == episodes.CALL:
        obs = Segment(TOOL, encode(tok, tool_text(turn.results, close)))
    else:  # a question: the simulated user answers
        obs = Segment(USER, encode(tok, user_text(turn.reply or "", close)))
    run.segments.append(obs)
    rec.observation_tokens = len(obs.ids)
    if len(run) >= context_cap:
        run.episode.stop(episodes.END_CONTEXT_CAP)
    return rec


# -- the batched rollout ----------------------------------------------------------------------


def engine_sampler(model, tok, *, temperature: float, turn_tokens: int,
                   keep_logprobs: bool = False):
    """``sampler(rows, seeds) -> new ids per row`` over post 10's decode loop: greedy
    with ``temperature`` 0, else T-sampling with one generator per row seeded by its
    string. ``sampler.sync()`` waits for the model's device (the rollout's timer calls it).

    ``keep_logprobs`` (sampling only): after each call ``sampler.last`` holds each row's
    sampling-time log-probs (``engine._decode``'s), which :func:`rollout` keeps on the
    assistant segments. GRPO's old log-probs stay the update's own forward (post 10);
    these only measure the sampler gap (T3). Off, nothing changes (``last`` is None)."""
    from . import device as dv
    from . import engine

    dec = engine.decoding(tok, model, 1, temperature, turn_tokens)
    where = next(model.parameters()).device

    def sample(rows: list[list[int]], seeds: list[str]) -> list[list[int]]:
        rngs = None if temperature == 0 else [random.Random(s) for s in seeds]
        lps = [] if keep_logprobs and rngs is not None else None
        new, _ = engine._decode(model, rows, dec, rngs, lps)
        sample.last = lps  # type: ignore[attr-defined]
        return new
    sample.last = None  # type: ignore[attr-defined]
    sample.stop = set(dec.stop)  # type: ignore[attr-defined]
    sample.sync = lambda: dv.sync(where)  # type: ignore[attr-defined]
    return sample


@dataclass
class Rollout:
    runs: list[EpisodeRun]
    turn_batches: list[tuple[int, int, int, float]]  # (turn, rows, longest context, seconds)
    seconds: float


def rollout(tok, sampler, stop_ids: set[int], items: list[dict], *, samples: int,
            seed: int | str,
            batch_size: int, turn_tokens: int = TURN_TOKENS, context_cap: int = CONTEXT_CAP,
            max_turns: int = episodes.MAX_TURNS, on_turn=None,
            hint: str | None = None, prefill=None) -> Rollout:
    """Play ``samples`` episodes of every task in ``items``. Each turn, the episodes
    still running are decoded together, longest context first, ``batch_size`` rows at a
    time; ``sampler(rows, seeds)`` returns each row's new ids (:func:`engine_sampler`,
    or a scripted one in tests). ``on_turn(turn, running)`` reports progress. ``hint``:
    appended to every prompt's system turn (:func:`with_hint`). ``prefill(task)``: the
    texts of scripted assistant turns each episode starts with (P-AS: the oracle's
    search), each taken as ``encode(text) + <|im_end|>`` through :func:`step` with role
    PREFILL, so its real tool result follows as any turn's would; they count toward
    ``max_turns`` and the turn index, so the first sampled turn of an episode with one
    prefilled turn is turn 1 (seed ``seed:item:sample:1``). Without it nothing changes."""
    from .engine import plan_batches

    sync = getattr(sampler, "sync", None) or (lambda: None)
    sync()
    t_all = time.perf_counter()
    runs = [start(tok, t, j, max_turns, hint) for t in items for j in range(samples)]
    if prefill is not None:
        end = tok.convert_tokens_to_ids(IM_END)
        for r in runs:
            for text in prefill(r.task):
                if r.done:
                    raise RuntimeError(f"{r.task['id']}: the prefill ended the episode")
                rec = step(tok, r, encode(tok, text) + [end], stop_ids,
                           turn_tokens=turn_tokens, context_cap=context_cap, role=PREFILL)
                rec.prefilled = True
    stats = []
    for turn in range(max_turns):
        running = [r for r in runs if not r.done]
        if not running:
            break
        active = [r for r in running if len(r.turns) == turn]  # all of them, unprefilled
        if not active:
            continue
        if on_turn:
            on_turn(turn, len(active))
        for batch in plan_batches([len(r) for r in active], 1, batch_size):
            rs = [active[i] for i in batch]
            sync()
            t0 = time.perf_counter()
            new = sampler([r.ids for r in rs],
                          [turn_seed(seed, r.task["id"], r.sample, turn) for r in rs])
            sync()
            secs = time.perf_counter() - t0
            stats.append((turn, len(rs), max(len(r) for r in rs), secs))
            lps = getattr(sampler, "last", None)
            for k, (r, ids) in enumerate(zip(rs, new, strict=True)):
                step(tok, r, ids[:turn_tokens], stop_ids, turn_tokens=turn_tokens,
                     context_cap=context_cap, seconds=secs / len(rs),
                     logprobs=None if lps is None else lps[k][:turn_tokens])
    for r in runs:  # every turn allowed was a call or a question: the turn cap
        if not r.done:
            r.episode.stop(episodes.END_TURN_CAP)
    return Rollout(runs, stats, time.perf_counter() - t_all)
