"""Turn-cost follow-up: why arm A (turnpen) seed 1 scored 0 held-out. A laptop check.

Reads committed receipts only (no model, no Lambda): the training episodes
(outputs/epgrpo/<arm>-seed<s>/episodes.jsonl) and the greedy scores from request
(outputs/epscore/<arm>-seed<s>{-E4,-E2,}/R.jsonl) of each run, newest runs/ dir first.

Each episode is written as a string of turns:
  C  a tool call (the turn holds a <tool_call> tag)
  Q  a question the simulated user answered "You have everything you need."
  A  a question the simulated user answered with the hidden choice (F5 ask only)
  F  the final message (no call, no user reply)
Training turn strings include the turns a start state prefills (L 1, X 2; R none).

Sections, per arm and seed:
  1. Held-out H1+H3, greedy from request: the most common turn strings at E/4, E/2, E,
     split by success.
  2. Training, F1-F4: the most common turn strings over steps 51-70.
  3. Training, F1-F4: successful episodes with no unneeded question, per step 1-30
     (the "call, call, done" habit and its first appearance).
  4. turnpen only: the mean size of the success advantage and of the penalty term,
     and the mean total advantage of successful 0-question vs 1-question episodes.

  uv run python scripts/turncost_diagnose.py > outputs/followup-turncost-seed1-diagnosis.txt
"""

import collections
import json
import statistics
import sys
import textwrap
from pathlib import Path

USER_NOTHING = "You have everything you need."
F1_F4 = ("F1 delete", "F1 rename", "F2", "F3", "F4")
RUNS = [("rl", 1), ("rl", 2), ("rl", 3), ("turnpen", 1)]
WIDTH = 74  # the receipts' width: every printed line fits
BUDGETS = [("E/4", "-E4"), ("E/2", "-E2"), ("E", "")]


def find(rel: str) -> Path:
    """The newest runs/<run>/<rel>, else <rel>; stops with a message if neither."""
    hits = sorted(Path("runs").glob(f"*/{rel}"))
    if hits:
        return hits[-1]
    if Path(rel).exists():
        return Path(rel)
    sys.exit(f"missing receipt: {rel}")


def load(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def turn_string(e: dict) -> str:
    out = ""
    # an episode cut by the per-turn token cap has no reply slot for its last turn
    replies = e["replies"] + [None] * (len(e["turns"]) - len(e["replies"]))
    for t, r in zip(e["turns"], replies, strict=True):
        if "<tool_call>" in (t["text"] or ""):
            out += "C"
        elif r == USER_NOTHING:
            out += "Q"
        elif r:
            out += "A"
        else:
            out += "F"
    return out


def unneeded(e: dict) -> int:
    return sum(r == USER_NOTHING for r in e["replies"])


def table(counter: collections.Counter, top: int) -> None:
    print(f"    {'turns':<8} {'success':>8} {'fail':>6}")
    by = collections.defaultdict(lambda: [0, 0])
    for (s, ok), n in counter.items():
        by[s][0 if ok else 1] += n
    for s, (ok, bad) in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:top]:
        print(f"    {s:<8} {ok:>8} {bad:>6}")


def wrapped(text: str, indent: str = "") -> None:
    """Print ``text`` wrapped at WIDTH, later lines indented by ``indent``."""
    for line in textwrap.wrap(text, WIDTH, subsequent_indent=indent,
                              break_on_hyphens=False):
        print(line)


def advantage_rows(eps: list[dict]) -> list[tuple[str, list[tuple[int, str]]]]:
    """Per step range, for successful episodes with 0 and 1 unneeded question(s): how
    many, and their mean advantage (``n/a`` when none)."""
    out = []
    for a, b in ((1, 17), (18, 35), (36, 70)):
        cells = []
        for n in (0, 1):
            adv = [e["advantage"] for e in eps
                   if a <= e["step"] <= b and e["success"] and unneeded(e) == n]
            cells.append((len(adv), f"{statistics.mean(adv):+.3f}" if adv else "n/a"))
        out.append((f"{a}-{b}", cells))
    return out


def main() -> None:
    wrapped(__doc__.split("\n\n")[0])
    wrapped("Turn strings: C call, Q question answered 'You have everything you need.', "
            "A question answered with the hidden choice, F final.", "  ")
    print()
    for arm, seed in RUNS:
        name = f"{arm}-seed{seed}"
        print(f"=== {name}")
        print("1. held-out H1+H3, greedy from request (300 episodes per budget)")
        for label, suf in BUDGETS:
            rows = [e for e in load(find(f"outputs/epscore/{name}{suf}/R.jsonl"))
                    if e["kind"] in ("H1", "H3")]
            ok = sum(e["success"] for e in rows)
            print(f"  {label}: {ok} of {len(rows)} succeed")
            table(collections.Counter((turn_string(e), e["success"]) for e in rows), 6)
        eps = [e for e in load(find(f"outputs/epgrpo/{name}/episodes.jsonl"))
               if e["kind"] in F1_F4]
        late = [e for e in eps if e["step"] > 50]
        print(f"2. training F1-F4, steps 51-70 ({len(late)} episodes)")
        table(collections.Counter((turn_string(e), e["success"]) for e in late), 8)
        per = collections.Counter(e["step"] for e in eps if e["success"] and unneeded(e) == 0)
        print("3. training F1-F4: successful episodes with no unneeded question, per step")
        for a in (1, 11, 21):
            print("   " + " ".join(f"{s}:{per[s]}" for s in range(a, a + 10)))
        print(f"   all 70 steps: {sum(per.values())}")
        if arm == "turnpen":
            succ = statistics.mean(abs(e["advantage_success"]) for e in eps)
            pen = statistics.mean(abs(e["advantage_penalty"]) for e in eps)
            print("4. advantage (turnpen), training F1-F4")
            print(f"   mean |success advantage| {succ:.3f}; mean |penalty term| {pen:.3f}")
            print("   successful episodes by unneeded questions: how many, mean advantage")
            print(f"   {'steps':<8} {'0 questions':>16} {'1 question':>16}")
            for rng, cells in advantage_rows(eps):
                print(f"   {rng:<8}" + "".join(f" {n:>8} {adv:>7}" for n, adv in cells))
        print()


if __name__ == "__main__":
    main()
