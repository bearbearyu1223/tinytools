"""Turn-cost follow-up: does post 11's rl held-out drop come from questions? A laptop check.

Reads committed receipts (no model, no Lambda). Each file is read from the newest
runs/<run>/outputs/... that holds it (a relaunch's directory sorts after the first), else
from outputs/... (a run copied in by hand); an arm with neither stops with a message.

--report step1 (the default; with no arguments it prints exactly what
outputs/post11-turncost-check.txt holds): per seed of the arm (rl by default),

  1. Held-out successes out of 150 (greedy, from request) at E/4, E/2 and E.
  2. H1+H3 tasks that succeed at E/2 and fail at E (and the other way); how the
     E/2-only wins fail at E (the score's label); questions per episode on those
     tasks at E/2 and at E.
  3. Training: share of F1-F4 episodes that asked a question (any turn drew a
     user reply), by step band. The bands are the ones seed 1's first look used.
  4. The go rule set before the follow-up (the turn-cost follow-up, post 11 §5; printed
     as "plans/followup-turn-cost.md §2", the author's plan, not in this repo), read off 1-3:
     (a) H1+H3 at E below E/2; (b) "hit the turn cap" is the main label of the
     E/2-only wins at E; (c) the late question rate (steps 51-70) is above the
     lowest band after steps 1-10.

--report prediction1: per seed, section 1, then prediction 1's numbers
(the turn-cost follow-up, post 11 §5): over ALL H1 and H3 episodes (greedy, from request),
questions per episode and episodes ending "hit the turn cap", at E (the prediction's
budget) with E/4 and E/2 beside it; then section 3 (the training rate, reported per
band, not predicted).

  uv run python scripts/turncost_check.py > outputs/post11-turncost-check.txt
  uv run python scripts/turncost_check.py --report prediction1 > outputs/post11-turncost-baseline.txt
  uv run python scripts/turncost_check.py --arm turnpen --seeds 1 --report prediction1
"""

import argparse
import collections
import json
import sys
from pathlib import Path

BUDGETS = [("E/4", "-E4"), ("E/2", "-E2"), ("E", "")]
HELD_OUT = ["H1", "H2", "H3", "H4"]
BANDS = [(1, 10), (11, 20), (21, 35), (36, 50), (51, 70)]
TURN_CAP = "hit the turn cap"  # episodes.CAPPED[episodes.END_TURN_CAP]


def locate(rel):
    """The newest runs/*/<rel>, else <rel>; None if neither exists."""
    found = sorted(Path("runs").glob(f"*/{rel}"))
    if found:
        return found[-1]
    return Path(rel) if Path(rel).exists() else None


def need(rel):
    p = locate(rel)
    if p is None:
        sys.exit(f"no {rel} under runs/*/ or in the repo: has this arm and seed run?")
    return p


def run_dir(path, rel):
    """The runs/<run> directory a located file came from ('.' for the repo's outputs/)."""
    return str(path)[: -len(rel)].rstrip("/") or "."


def read_jsonl(p):
    with Path(p).open() as f:
        return [json.loads(line) for line in f]


def scores(arm, seed, suffix):
    rows = read_jsonl(need(f"outputs/epscore/{arm}-seed{seed}{suffix}/R.jsonl"))
    return {(r["kind"], r["id"]): r for r in rows if r["kind"] in HELD_OUT}


def asked(e):
    return any(r is not None for r in e["replies"])


def held_out_table(by_budget):
    print("\n1. held-out successes of 150 (greedy, R)")
    print("  kind  " + "".join(f"{name:>6}" for name, _ in BUDGETS))
    for kind in HELD_OUT:
        counts = [sum(r["success"] for (k, _), r in by_budget[name].items() if k == kind) for name, _ in BUDGETS]
        print(f"  {kind:<6}" + "".join(f"{c:>6}" for c in counts))


def training_rates(eps):
    rates = {}
    print("\n3. training: F1-F4 episodes that asked a question")
    print("  steps    episodes  asked   rate")
    for lo, hi in BANDS:
        band = [e for e in eps if lo <= e["step"] <= hi and e["kind"][:2] in ("F1", "F2", "F3", "F4")]
        if not band:
            continue
        n_asked = sum(asked(e) for e in band)
        rates[(lo, hi)] = n_asked / len(band)
        print(f"  {lo:>2}-{hi:<2}   {len(band):>8}  {n_asked:>5}  {rates[(lo, hi)]:.2f}")
    return rates


def report(arm, seed):
    eps_rel = f"outputs/epgrpo/{arm}-seed{seed}/episodes.jsonl"
    eps_path = need(eps_rel)
    print(f"\n=== seed {seed} ({run_dir(eps_path, eps_rel)})")
    by_budget = {name: scores(arm, seed, suffix) for name, suffix in BUDGETS}
    held_out_table(by_budget)

    mid, end = by_budget["E/2"], by_budget["E"]
    keys = [k for k in mid if k[0] in ("H1", "H3")]
    assert set(keys) == {k for k in end if k[0] in ("H1", "H3")}, "E/2 and E score different tasks"
    lost = [k for k in keys if mid[k]["success"] and not end[k]["success"]]
    won = [k for k in keys if not mid[k]["success"] and end[k]["success"]]
    labels = collections.Counter(end[k]["label"] for k in lost)
    q_mid = sum(mid[k]["verdict"]["questions"] for k in lost) / max(len(lost), 1)
    q_end = sum(end[k]["verdict"]["questions"] for k in lost) / max(len(lost), 1)

    print("\n2. H1+H3 tasks that flip between E/2 and E")
    print(f"  succeed at E/2, fail at E: {len(lost)}   (H1 {sum(k[0] == 'H1' for k in lost)}, "
          f"H3 {sum(k[0] == 'H3' for k in lost)})")
    print(f"  fail at E/2, succeed at E: {len(won)}")
    print("  how the E/2-only wins fail at E:")
    for label, n in labels.most_common():
        print(f"    {n:>4}  {label}")
    print(f"  questions per episode on them: E/2 {q_mid:.2f}, E {q_end:.2f}")

    rates = training_rates(read_jsonl(eps_path))

    h13 = {name: sum(r["success"] for (k, _), r in by_budget[name].items() if k in ("H1", "H3")) for name, _ in BUDGETS}
    mids = [rates[b] for b in BANDS[1:-1] if b in rates]  # a partial run lacks late bands
    low = min(mids) if mids else None
    late = rates.get(BANDS[-1])
    a = h13["E"] < h13["E/2"]
    b = bool(lost) and labels.most_common(1)[0][0] == TURN_CAP
    c = late is not None and low is not None and late > low
    print("\n4. go rule (plans/followup-turn-cost.md §2)")
    print(f"  (a) H1+H3 at E below E/2:                 {h13['E']} vs {h13['E/2']} -> {'yes' if a else 'no'}")
    top = f"{labels.most_common(1)[0][1]} of {len(lost)} '{labels.most_common(1)[0][0]}'" if lost else "no lost tasks"
    print(f"  (b) main E-only failure is the turn cap:  {top} -> {'yes' if b else 'no'}")
    shown = "n/a" if late is None or low is None else f"{late:.2f} vs {low:.2f}"
    print(f"  (c) late question rate above mid-run low: {shown} -> {'yes' if c else 'no'}")
    print(f"  seed {seed} shows the pattern: {'YES' if a and b and c else 'NO'}")
    return a and b and c


def question_counts(rows):
    """(episodes, successes, questions, ended by the turn cap) over score rows."""
    return (len(rows), sum(r["success"] for r in rows),
            sum(r["verdict"]["questions"] for r in rows),
            sum(r["label"] == TURN_CAP for r in rows))


def h13_at_e(arm, seed):
    """(episodes, successes, questions, turn-cap endings) over H1+H3 at E, read quietly."""
    rows = [r for (k, _), r in scores(arm, seed, "").items() if k in ("H1", "H3")]
    return question_counts(rows)


def stop_rule(arm, rows):
    """The rule set before the run (prediction 1): go on past these seeds only if, on
    H1+H3 at E, both questions per episode and turn-cap endings are below the rl arm's
    for the same seed. Prints both rows per seed and what the rule says."""
    print("\nthe rule set before the run (followup-turn-cost.md §3, prediction 1):")
    print(f"go on to more seeds only if, on H1+H3 at E, {arm}'s q/episode and")
    print("turn cap are both below rl's for the same seed")
    print("  seed  arm       q/episode  turn cap")
    go = True
    for s, got in rows.items():
        n, _, q, cap = got[("H1+H3", "E")]
        bn, _, bq, bcap = h13_at_e("rl", s)
        print(f"  {s:>4}  {arm:<8}  {q / max(n, 1):>9.2f}  {cap:>8}")
        print(f"  {s:>4}  {'rl':<8}  {bq / max(bn, 1):>9.2f}  {bcap:>8}")
        q_below = q / max(n, 1) < bq / max(bn, 1)
        cap_below = cap < bcap
        go = go and q_below and cap_below
        print(f"  seed {s}: q/episode below rl {'yes' if q_below else 'no'}, turn cap "
              f"below rl {'yes' if cap_below else 'no'}")
    print(f"  -> {'go on' if go else 'stop'}")


def prediction1(arm, seed):
    """Prediction 1's numbers for one seed; returns {(kind, budget): counts}."""
    eps_rel = f"outputs/epgrpo/{arm}-seed{seed}/episodes.jsonl"
    eps_path = need(eps_rel)
    print(f"\n=== {arm}, seed {seed} ({run_dir(eps_path, eps_rel)})")
    by_budget = {name: scores(arm, seed, suffix) for name, suffix in BUDGETS}
    held_out_table(by_budget)

    print("\n2. prediction 1: questions and turn-cap endings, all H1 and H3 episodes")
    print("   (greedy, from request; E is the prediction's budget)")
    print("  kind    budget  episodes  success  questions  q/episode  turn cap")
    out = {}
    for kind, kinds in (("H1", ("H1",)), ("H3", ("H3",)), ("H1+H3", ("H1", "H3"))):
        for name, _ in BUDGETS:
            rows = [r for (k, _), r in by_budget[name].items() if k in kinds]
            n, s, q, cap = question_counts(rows)
            out[(kind, name)] = (n, s, q, cap)
            print(f"  {kind:<7} {name:<6} {n:>9}  {s:>7}  {q:>9}  {q / max(n, 1):>9.2f}  {cap:>8}")

    training_rates(read_jsonl(eps_path))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", default="rl", help="the ep-grpo arm (default rl)")
    ap.add_argument("--seeds", default="1,2,3", help="comma-separated (default 1,2,3)")
    ap.add_argument("--report", choices=("step1", "prediction1"), default="step1",
                    help="step1: the go rule (default); prediction1: the follow-up's prediction 1")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.report == "step1":
        print(f"Turn-cost check over post 11's {args.arm} arm (receipts only; question = a turn that drew a user reply)")
        shown = [s for s in seeds if report(args.arm, s)]
        print(f"\nseeds meeting (a)-(c): {len(shown)} of {len(seeds)} {shown}; go rule needs 2 of 3 -> "
              f"{'GO' if len(shown) >= 2 else 'NO GO'}")
        print("The rule as written sets no margin: a drop of 1 or a rise of 0.01 counts. Read the sizes above.")
        return
    print(f"Turn-cost follow-up, prediction 1's numbers: the {args.arm} arm, seeds "
          f"{', '.join(map(str, seeds))} (receipts only)")
    print("question: a turn the question rule read as one (the score's verdict count);")
    print(f"turn cap: the score's label '{TURN_CAP}'. ep-score plays 6 turns for every arm.")
    rows = {s: prediction1(args.arm, s) for s in seeds}
    print(f"\nsummary: H1+H3 at E, {args.arm} (prediction 1 compares a new arm's row with")
    print("the rl row of the same seed: q/episode and turn cap both below it)")
    print("  seed  episodes  success  q/episode  turn cap")
    for s in seeds:
        n, ok, q, cap = rows[s][("H1+H3", "E")]
        print(f"  {s:>4}  {n:>8}  {ok:>7}  {q / max(n, 1):>9.2f}  {cap:>8}")
    if args.arm != "rl":
        stop_rule(args.arm, rows)


if __name__ == "__main__":
    main()
