"""Where post 10's RL starts: a post 9 SFT adapter merged into its base model, verified first.

**Starts (plan 3a).** ``A`` (chosen, subject to Milestone 1's gate): Qwen2.5-1.5B (base)
+ post 9's base-arm SFT, real seeds 1-3 (``runs/2026-11-23-base-2``, LoRA r16 and the four
embedding rows), prompts in the Instruct tokenizer's chat template. ``B`` (fallback):
Qwen2.5-1.5B-Instruct + post 9's main-run SFT, real seeds 1-3 (``runs/2026-11-23-main``).
RL seed N starts from SFT seed N. Quick mode (a Mac check, not results) has the same two
shapes on 0.5B: ``quick-A`` is Qwen2.5-0.5B + the quick base-arm adapter
``outputs/base-quick/real-seed1`` (``sft-train --profile base --quick``: embedding rows
merged too), ``quick-B`` Qwen2.5-0.5B-Instruct + ``outputs/main-quick/real-seed1``
(``sft-train --quick``), each checked against the tensor digest its own ``train.json``
recorded (seed 1 only).

**Verified at load, refused on any mismatch** (T-LFS found no loader did): the adapter
file's sha256 (when the manifest records one), the digest of its tensors
(``train.tensors_sha256``, embedding rows included), and its ``base_model`` metadata
against the manifest's (``checkpoints.json`` for A and B). Then the base model loads at
the manifest's ``base_revision`` (A and B; quick: the cache's), the tokenizer whose chat
template the prompts use at a pinned revision (A: the Instruct repo at
:data:`TOKENIZER_REVISIONS`, the commit B's manifest pins for that repo; B: its own
``base_revision``; quick: the cache's), its resolved commit recorded and refused if it is
not the pin; the adapter is merged in
(``lora.merge_into``: ``W + (alpha / r) B A`` in float32, cast once; the embedding rows'
delta into the tied embedding), and generation stops at ``<|im_end|>`` or
``<|endoftext|>`` (set on the model, as post 9's base arm did; the Instruct model's own
config lists the same two).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import train as T

STARTS = ("A", "B")
LABELS = {"A": "base + SFT", "B": "Instruct + SFT", "quick-A": "0.5B base + quick SFT",
          "quick-B": "0.5B Instruct + quick SFT"}
MANIFESTS = {"A": "runs/2026-11-23-base-2/outputs/base/checkpoints.json",
             "B": "runs/2026-11-23-main/outputs/main/checkpoints.json"}
TOKENIZERS = {"A": T.MAIN.model, "B": None}  # A: the Instruct chat template (post 9's base arm)
# A's tokenizer revision: Qwen2.5-1.5B-Instruct at the commit B's manifest pins for that
# repo (tests check they agree); B's is its base_revision. None: the cache's (quick).
TOKENIZER_REVISIONS = {"A": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "B": None}
# quick mode's starts: sft-train --profile base --quick, and sft-train --quick
QUICK_DIRS = {"A": "outputs/base-quick/real-seed1", "B": "outputs/main-quick/real-seed1"}
QUICK_TOKENIZERS = {"A": T.QUICK.model, "B": None}


class StartMismatch(RuntimeError):
    """The start on disk is not the one the manifest names: refuse to train from it."""


@dataclass(frozen=True)
class Start:
    name: str  # "A", "B", "quick-A" or "quick-B"
    seed: int  # the SFT seed (RL seed N starts from SFT seed N)
    base_model: str
    revision: str | None  # None: whatever the cache holds (quick mode only)
    tokenizer: str | None  # whose chat template; None: the model's own
    adapter: Path
    file_sha256: str | None  # None: not recorded (quick mode's train.json)
    tensor_digest: str
    manifest: Path
    tokenizer_revision: str | None = None  # the chat template's commit; None: the cache's

    @property
    def label(self) -> str:
        return LABELS[self.name]


def start_for(root: Path, name: str, seed: int, quick: bool = False) -> Start:
    """The start ``name`` ("A" or "B"; with ``quick`` its 0.5B stand-in) at SFT seed
    ``seed``, from its manifest."""
    if name not in STARTS:
        raise ValueError(f"unknown start {name!r}; one of {STARTS}")
    if quick:
        d = root / QUICK_DIRS[name]
        if not (d / "train.json").exists():
            raise StartMismatch(f"{d} has no train.json: run `tinytools sft-train --quick --arm "
                                f"real --seed 1{' --profile base' if name == 'A' else ''}`")
        rec = json.loads((d / "train.json").read_text())
        if rec["seed"] != seed:
            raise StartMismatch(f"{d} is seed {rec['seed']}; quick mode has only that seed")
        return Start(f"quick-{name}", seed, rec["settings"]["model"], None,
                     QUICK_TOKENIZERS[name], d / "adapter.safetensors", None,
                     rec["adapter_sha256"], d / "train.json")
    path = root / MANIFESTS[name]
    man = json.loads(path.read_text())
    rows = [a for a in man["adapters"] if a["seed"] == seed]
    if len(rows) != 1:
        raise StartMismatch(f"{path}: {len(rows)} adapters for seed {seed}")
    a = rows[0]
    return Start(name, seed, man["base_model"], man["base_revision"], TOKENIZERS[name],
                 root / a["path"], a["file_sha256"], a["tensor_digest_sha256"], path,
                 TOKENIZER_REVISIONS[name] or man["base_revision"])


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class Verified:
    start: Start
    state: dict  # the adapter's tensors (CPU)
    meta: dict
    file_sha256: str
    tensor_digest: str

    def lines(self) -> list[tuple[str, str]]:
        """(label, value) pairs r3a prints: what was checked, and that it matched."""
        s = self.start
        file_line = (f"{self.file_sha256[:16]}... matches" if s.file_sha256 else
                     f"{self.file_sha256[:16]}... (no file sha256 recorded)")
        rows = "yes" if "embed_rows.delta" in self.state else "none"
        return [("start", f"{s.name}: {s.label}, SFT seed {s.seed}"),
                ("manifest", _short_path(s.manifest)),
                ("base model", s.base_model + (f" @ {s.revision[:12]}" if s.revision else "")),
                ("adapter file sha256", file_line),
                ("adapter tensor digest", f"{self.tensor_digest[:16]}... matches"),
                ("embedding rows in the adapter", rows)]


def _short_path(p: Path) -> str:
    parts = p.parts
    i = parts.index("runs") if "runs" in parts else (
        parts.index("outputs") if "outputs" in parts else 0)
    return "/".join(parts[i:])


def verify(start: Start) -> Verified:
    """Check the adapter against its manifest (module doc); raise :class:`StartMismatch`."""
    from .lora import load_adapter

    if not start.adapter.exists():
        raise StartMismatch(f"{start.adapter} is missing (git lfs pull?)")
    got_file = file_sha256(start.adapter)
    if start.file_sha256 is not None and got_file != start.file_sha256:
        raise StartMismatch(f"{start.adapter}: file sha256 {got_file[:16]}..., the manifest "
                            f"says {start.file_sha256[:16]}... (an LFS pointer, or another file)")
    state, meta = load_adapter(start.adapter)
    got = T.tensors_sha256(state)
    if got != start.tensor_digest:
        raise StartMismatch(f"{start.adapter}: tensor digest {got[:16]}..., the manifest says "
                            f"{start.tensor_digest[:16]}...")
    if meta.get("base_model") != start.base_model:
        raise StartMismatch(f"{start.adapter} was trained on {meta.get('base_model')}, the "
                            f"manifest says {start.base_model}")
    return Verified(start, state, meta, got_file, got)


@dataclass(frozen=True)
class Loaded:
    tok: object
    model: object
    verified: Verified
    modules_merged: int
    rows_merged: int
    stop_ids: list[int]
    tokenizer: str = ""  # whose chat template the prompts use
    tokenizer_commit: str = ""  # the revision it loaded from (checked against the pin)

    def tokenizer_line(self) -> str:
        return f"{self.tokenizer} @ {self.tokenizer_commit[:12]}"


def pinned_tokenizer(name: str, revision: str | None):
    """``name``'s tokenizer at ``revision`` (None: the cache's / the hub's main), and the
    commit it came from; :class:`StartMismatch` if that is not ``revision``."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    commit = Path(hf_hub_download(name, "tokenizer_config.json", revision=revision)).parent.name
    if revision is not None and commit != revision:
        raise StartMismatch(f"{name}'s tokenizer resolved to {commit[:12]}, pinned "
                            f"{revision[:12]}")
    return AutoTokenizer.from_pretrained(name, revision=commit), commit


def start_tokenizer(start: Start):
    """(tokenizer, the commit it loaded from, whose it is) as RL on ``start`` uses it: the
    pinned revision (refused if it resolves elsewhere); for A, the Instruct template, which
    must split text as the base model's tokenizer does."""
    name = start.tokenizer or start.base_model
    tok, commit = pinned_tokenizer(name, start.tokenizer_revision)
    if name != start.base_model:  # A: the Instruct template must split text as the base does
        own, _ = pinned_tokenizer(start.base_model, start.revision)
        if not T.tokenizers_match(tok, own):
            raise StartMismatch(f"{name}'s tokenizer is not {start.base_model}'s: ids differ")
    return tok, commit, name


def load_start(start: Start, device, dtype=None) -> Loaded:
    """Verify, then load the base at its revision, merge the adapter, set the stops.
    ``dtype``: the weights' (default :func:`device.preferred_dtype`, what training uses;
    ``grpo-kl32`` passes the dtype a run recorded, so it rebuilds that run's start)."""
    from transformers import AutoModelForCausalLM

    from .device import preferred_dtype
    from .lora import merge_into, split_rows

    v = verify(start)
    tok, commit, name = start_tokenizer(start)
    lm = AutoModelForCausalLM.from_pretrained(start.base_model, revision=start.revision,
                                              dtype=dtype or preferred_dtype(device))
    lm.to(device)
    lm.eval()
    scaling = float(v.meta["alpha"]) / int(v.meta["rank"])
    n = merge_into(lm, v.state, scaling)
    _, rows = split_rows(v.state)
    ids = T.token_ids(tok, T.STOP_TOKENS)
    lm.generation_config.eos_token_id = list(ids)
    return Loaded(tok, lm, v, n, 0 if rows is None else len(rows[0]), ids, name, commit)


def weights_sha256(model) -> str:
    """A digest of a model's weights (its ``state_dict``: names, dtypes, shapes, bytes).
    ``grpo-train`` records the merged start's (the KL reference) in run.json, before the
    new LoRA goes in; ``grpo-kl32`` recomputes it on the start it rebuilds and refuses a
    different one."""
    return T.tensors_sha256(model.state_dict())
