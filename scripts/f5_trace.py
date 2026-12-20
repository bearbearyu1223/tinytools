"""F5 ask through training, seeds 1 and 2 (post 11): a laptop check.

Reads the committed rl training episodes of seeds 1 and 2 (no model, no Lambda).
An episode "asked" if any of its turns drew a user reply (the same count the
question verdicts use). A group is one task's 8 episodes at one step; it is
"mixed" when some but not all succeed - only mixed groups carry a GRPO signal.

  1. F5 ask by 10-step band: groups, mixed groups, episodes that asked,
     successes, "guessed right" (picked the right twin without asking: reward 0).
  2. Steps 1-10, mixed groups only: how often winners and losers asked, per
     family and start. This is the direction the update pushed asking.
  3. Question rate on F1-F4 per step, steps 1-12, six steps to a line (74 columns).

  uv run python scripts/f5_trace.py > outputs/post11-f5-trace.txt
"""

import collections
import json
from pathlib import Path

RUNS = {1: "runs/2026-12-12-post11-seed1-rl", 2: "runs/2026-12-13-post11-seed2-rl"}


def episodes(seed):
    p = Path(RUNS[seed]) / f"outputs/epgrpo/rl-seed{seed}/episodes.jsonl"
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def asked(e):
    return any(r is not None for r in e["replies"])


def family(kind):
    if "ask" in kind:
        return "F5 ask"
    if "twin" in kind:
        return "F5 twin"
    return kind.split()[0]


def groups(seed, keep):
    g = collections.defaultdict(list)
    for e in episodes(seed):
        if keep(e):
            g[(e["step"], e["id"], e["kind"], e["start"])].append(e)
    return g


def band_table(seed):
    print(f"\nseed {seed}: F5 ask in training, by 10-step band")
    print("  steps   groups  mixed  asked        success  guessed right")
    b = collections.defaultdict(collections.Counter)
    for (step, *_), eps in groups(seed, lambda e: "ask" in e["kind"]).items():
        c = b[(step - 1) // 10]
        k = sum(e["success"] for e in eps)
        c["groups"] += 1
        c["mixed"] += 0 < k < len(eps)
        c["eps"] += len(eps)
        c["asked"] += sum(asked(e) for e in eps)
        c["succ"] += k
        c["guess"] += sum(e["label"] == "guessed right" for e in eps)
    for i in sorted(b):
        c = b[i]
        print(f"  {i*10+1:>2}-{i*10+10:<3}  {c['groups']:>6}  {c['mixed']:>5}  "
              f"{c['asked']:>3} of {c['eps']:>3}   {c['succ']:>7}  {c['guess']:>13}")


def push_table(seed):
    print(f"\nseed {seed}: steps 1-10, mixed groups only - winners vs losers who asked")
    t = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for (_, _, kind, start), eps in groups(seed, lambda e: e["step"] <= 10).items():
        k = sum(e["success"] for e in eps)
        if not 0 < k < len(eps):
            continue
        fam = family(kind)
        for key in ((fam, start), ("F1-F4 all" if fam[:2] in ("F1", "F2", "F3", "F4") else fam, "all")):
            x = t[key]
            x[0] += 1
            for e in eps:
                if e["success"]:
                    x[1] += asked(e); x[2] += 1
                else:
                    x[3] += asked(e); x[4] += 1
    for key in sorted(t):
        v = t[key]
        print(f"  {key[0]:<9} {key[1]:<3}  {v[0]:>2} groups   winners asked {v[1]:>3}/{v[2]:<3}"
              f"  losers asked {v[3]:>3}/{v[4]}")


def rate_table(seed):
    c = collections.defaultdict(lambda: [0, 0])
    for e in episodes(seed):
        if e["step"] <= 12 and family(e["kind"]) in ("F1", "F2", "F3", "F4"):
            c[e["step"]][0] += asked(e)
            c[e["step"]][1] += 1
    print(f"\nseed {seed}: F1-F4 episodes that asked, per step 1-12")
    cells = [f"{s}:{a}/{n}" for s, (a, n) in sorted(c.items())]
    for i in range(0, len(cells), 6):
        print("  " + "  ".join(cells[i:i + 6]))


if __name__ == "__main__":
    print("F5 ask through training, seeds 1 and 2 (scripts/f5_trace.py)")
    for s in RUNS:
        band_table(s)
    for s in RUNS:
        push_table(s)
    for s in RUNS:
        rate_table(s)
