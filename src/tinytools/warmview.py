"""``tinytools warmup-example``: one example a warm-up checkpoint was trained on, laid out
as ``episode-view`` lays out an episode (:mod:`tinytools.epview`). No model; the
tokenizer only.

The warm-up run saves no examples, only its checkpoint's ``train.json``: the run's
seed, families, mix, size and the sha256 of every training row's token ids
(:func:`warmup.data_sha256`). This view rebuilds the split and its rows exactly as
:func:`warmup.run` does (the same generator, scripted rollout and, for firstmove, the cut
after the first assistant turn), refuses unless the rows hash to the checkpoint's
``data_sha256``, then replays the run's step plan (:func:`warmup.train_plan`) up to the
checkpoint's dose to find which rows it trained on. ``--index N`` is the N-th distinct
example in the order training first saw it (1: step 1's first row). ``--full`` prints the
prompt uncut (as ``episode-view --full`` does) into ``<capture>-full.txt``; the default
capture, the post's receipt, keeps the cut.

Pure parts (:func:`trained_rows`, :func:`per_family`, :func:`capture_name`) are tested in
``tests/test_warmview.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import epview as V
from . import warmup as W

DEFAULT_LABEL = "F1F2-firstmove-seed1-low"  # WU4, the chosen start
DEFAULT_DOSE = 3
DEFAULT_INDEX = 1  # step 1's first row: no choosing (an F2, not the post's F1 delete)
STOP_NOTE = ("The example stops after the first call: no search result, no act call, "
             "no final message. The update trains the search call only.")


def trained_rows(steps: list[tuple[int, ...]], dose: int) -> list[tuple[int, int, int]]:
    """(split row, step, position in the step), both 1-based, for each distinct row the
    first ``dose`` steps train on, in the order first seen. Pure."""
    out, seen = [], set()
    for k, rows in enumerate(steps[:dose]):
        for p, i in enumerate(rows):
            if i not in seen:
                seen.add(i)
                out.append((i, k + 1, p + 1))
    return out


def per_family(meta: dict) -> int:
    """The run's episodes per family, from its ``train.json`` (episodes over families;
    the hash check catches any other split). Pure."""
    fams = meta["families"].split(",")
    n = int(meta["episodes"])
    if n % len(fams):
        raise ValueError(f"{n} episodes do not split over {fams}")
    return n // len(fams)


def capture_name(label: str, dose: int, index: int, full: bool = False) -> str:
    """``warmup-example.txt`` for the defaults (the post's receipt), else
    ``warmup-example-<label>-dose<D>-<N>.txt``; ``-full`` before ``.txt`` with ``full``.
    Pure."""
    end = "-full.txt" if full else ".txt"
    if (label, dose, index) == (DEFAULT_LABEL, DEFAULT_DOSE, DEFAULT_INDEX):
        return "warmup-example" + end
    return f"warmup-example-{label}-dose{dose}-{index}{end}"


def rebuild(meta: dict, tok) -> tuple[list[dict], list]:
    """The run's split and training rows, as :func:`warmup.run` builds them. No model."""
    from . import workflows as wf

    splits = wf.generate(wf.DEFAULT_SEED)
    eval_ids = W.eval_target_ids(splits)
    taken = {t["request"] for sp in ("train", "dev", "test") for t in splits[sp]}
    mix = meta.get("mix", W.DEFAULT_MIX)
    warm = W.generate_mix(mix, tuple(meta["families"].split(",")), per_family(meta),
                          W.WARM_SEED, eval_ids, taken)
    runs = W.episode_runs(tok, warm)
    if W.first_move_only(mix):
        runs = W.first_move_runs(runs)
    return warm, runs


def warmup_example_view(root: Path, label: str = DEFAULT_LABEL, dose: int = DEFAULT_DOSE,
                        index: int = DEFAULT_INDEX, quick: bool = False,
                        out_capture: Path | None = None, full: bool = False) -> int:
    from . import progress
    from .report import Report
    from .train import load_tokenizer

    meta_path = (root / "outputs" / ("warmup-quick" if quick else "warmup") / label
                 / f"dose-{dose:03d}" / "train.json")
    if not meta_path.exists():
        sys.exit(f"no checkpoint metadata at {meta_path}")
    meta = json.loads(meta_path.read_text())
    mix = meta.get("mix", W.DEFAULT_MIX)
    progress.status(f"rebuilding {label}'s {meta['episodes']} rows")
    tok = load_tokenizer(meta["base_model"])
    warm, runs = rebuild(meta, tok)
    sha = W.data_sha256(runs)
    if sha != meta["data_sha256"]:
        progress.status(f"refused: the rebuilt rows hash to {sha}, the checkpoint's "
                        f"data_sha256 is {meta['data_sha256']}")
        return 2
    steps = W.train_plan(warm, mix, int(meta["seed"]), dose, int(meta["batch_rows"]))
    got = trained_rows(steps, dose)
    if not 1 <= index <= len(got):
        sys.exit(f"--index is 1 to {len(got)}")
    row, step, pos = got[index - 1]
    t, r = warm[row], runs[row]
    segments = [[s.role, s.ids] for s in r.segments]

    rep = Report("tinytools warmup-example" + (" --quick" if quick else "")
                 + (" --full" if full else ""),
                 out=out_capture or root / "outputs" / capture_name(label, dose, index, full))
    rep.header()
    rep.section(f"Warm-up example {t['id']} ({t['kind']})")
    rep.kv("checkpoint", f"{label}, dose {dose}")
    rep.kv("trained examples", f"{len(got)} ({dose} steps of {meta['batch_rows']})")
    rep.kv("this one", f"number {index}: step {step}, row {pos}")
    rep.kv("request", t["request"], wrap=True)
    rep.kv("rebuilt rows' sha256", "the checkpoint's data_sha256: yes")
    rep.note("   " + sha)
    rep.blank()

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=False)
    for k, (role, n, what, text) in enumerate(V.segment_lines(segments, decode, full)):
        rep.kv(f"{k + 1}. {role}", f"{n} tokens, {what}")
        V.print_text(rep, text, full)
    a, n = V.masked_share(segments)
    rep.blank()
    if W.first_move_only(mix):
        rep.note(STOP_NOTE, wrap=True)
    rep.kv("assistant tokens (trained)", f"{a} of {n} ({100 * a / n:.1f}%)")
    rep.close()
    return 0
