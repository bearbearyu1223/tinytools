"""Why H2, H4 and F3-from-R score 0 for every arm (post 11, seed 1): a laptop check.

Reads the committed seed 1 score files (no model, no Lambda) and, per arm, counts on
each kind's 150 R tasks: episodes whose event look-up (get_calendar_event) returned an
event; episodes that passed a date to the look-up; episodes that called the act tool
(create/update_calendar_event); and, on H2 and H4, act calls with the task's date,
start, and both. It also replays every held-out task's oracle (ID-keyed, as scored) to
show the tasks are solvable. Last, per arm and kind, the dates the event look-ups
passed: how many episodes passed today's date (the clock the system prompt states),
how many another date, and the most common date passed. And per arm and kind, whether
the episodes looked the event up at all, and what their first call was.

    uv run python scripts/h24_check.py > outputs/post11-h24-check.txt
"""
from __future__ import annotations

import collections
import json
import textwrap
from pathlib import Path

from tinytools import episodes as E
from tinytools import idtasks as I
from tinytools import tools
from tinytools import workflows as wf
from tinytools.report import WIDTH

ROOT = Path(__file__).resolve().parent.parent
SRCS = {
    "start": "runs/2026-12-12-post11-seed1-sft/outputs/epscore/start/R.jsonl",
    "oracle-SFT": "runs/2026-12-12-post11-seed1-sft/outputs/epscore/oracle-seed1/R.jsonl",
    "SFT-success E": "runs/2026-12-12-post11-seed1-sft/outputs/epscore/success-seed1/R.jsonl",
    "RL E/2": "runs/2026-12-12-post11-seed1-rl/outputs/epscore/rl-seed1-E2/R.jsonl",
    "RL E": "runs/2026-12-12-post11-seed1-rl/outputs/epscore/rl-seed1/R.jsonl",
    "SFT->RL E": "runs/2026-12-13-post11-seed1-sftrl/outputs/epscore/sftrl-seed1/R.jsonl",
}
ACT = ("create_calendar_event", "update_calendar_event")


def say(text: str) -> None:
    """A legend or note, wrapped to the report width (74 columns)."""
    print(textwrap.fill(text, WIDTH))


def turn_results(r: dict) -> list[tuple[dict, list | None]]:
    """Each turn with its tool results; a last turn the episode ended on before any
    result (a cap) pairs with None, so its calls still count."""
    res = r["results"]
    if len(res) > len(r["turns"]):
        raise ValueError(f"{r['id']}: more results than turns")
    return [(turn, res[i] if i < len(res) else None) for i, turn in enumerate(r["turns"])]


def calls(text: str) -> list[dict]:
    out = []
    for blk in text.split("<tool_call>")[1:]:
        try:
            out.append(json.loads(blk.split("</tool_call>")[0]))
        except (json.JSONDecodeError, ValueError):
            pass
    return out


def lookup_flags(r: dict) -> dict[str, bool]:
    """One episode's event look-up: looked = any get_calendar_event call; undated = it
    looked, and no look-up passed a date; first = its first call is the look-up;
    contacts first = its first call is search_contacts. Pure."""
    cs = [c for turn in r["turns"] for c in calls(turn["text"])]
    ev = [c for c in cs if c.get("name") == "get_calendar_event"]
    first = cs[0].get("name") if cs else None
    return {"looked": bool(ev),
            "undated": bool(ev) and not any((c.get("arguments") or {}).get("date") for c in ev),
            "first": first == "get_calendar_event",
            "contacts first": first == "search_contacts"}


def main() -> None:
    splits = wf.generate()
    held = I.heldout_tasks([t for t in splits["test"] if t["held_out"]])
    by_id = {t["id"]: t for t in held}
    ok = collections.Counter()
    for t in held:
        ok[t["kind"]] += E.check(t, E.replay(t, t["oracle"])).success
    say("Oracle replay (ID-keyed, as scored): " +
        ", ".join(f"{k} {ok[k]}/150" for k in sorted(ok)))
    print()
    say("Per arm, of 150 R tasks: hit = the event look-up returned an event; dated = a "
        "look-up passed a date; acted = called create/update_calendar_event; date, "
        "start, both = an act call with the task's date / start / both (H2, H4 only); "
        "success = the episode checker's.")
    for kind in ("H2", "H4", "F3"):
        print()
        print(f"{kind}")
        print(f"  {'arm':14s} {'hit':>4s} {'dated':>6s} {'acted':>6s} {'date':>5s} "
              f"{'start':>6s} {'both':>5s} {'success':>8s}")
        for name, rel in SRCS.items():
            c = collections.Counter()
            for r in map(json.loads, open(ROOT / rel)):
                if r["kind"] != kind:
                    continue
                h = by_id[r["id"]]["hidden"] if kind != "F3" else None
                f = dict.fromkeys(("hit", "dated", "acted", "date", "start", "both"), False)
                for turn, res in turn_results(r):
                    for call in calls(turn["text"]):
                        a = call.get("arguments") or {}
                        if call.get("name") == "get_calendar_event" and "date" in a:
                            f["dated"] = True
                        if call.get("name") in ACT:
                            f["acted"] = True
                            if h:
                                d = a.get("date") == h["date"]
                                s = a.get("start_time") == h["start_time"]
                                f["date"] |= d
                                f["start"] |= s
                                f["both"] |= d and s
                    if any(isinstance(x, dict) and x.get("events") for x in res or []):
                        f["hit"] = True
                for k, v in f.items():
                    c[k] += v
                c["success"] += r["success"]
                c["n"] += 1
            if not c["n"]:
                print(f"  {name:14s} (not scored on this set)")
                continue
            dash = "-" if kind == "F3" else None
            print(f"  {name:14s} {c['hit']:4d} {c['dated']:6d} {c['acted']:6d} "
                  f"{dash or c['date']:>5} {dash or c['start']:>6} {dash or c['both']:>5} "
                  f"{c['success']:8d}")

    today = tools.clock()["date"]
    print()
    say(f"Dates passed to the event look-up (get_calendar_event), per episode with a "
        f"dated look-up: today = the system prompt's date ({today}); other = any other "
        f"date only; top = the date passed most often, with its count.")
    for kind in ("H2", "H4", "F3"):
        print()
        print(f"{kind}")
        print(f"  {'arm':14s} {'dated':>6s} {'today':>6s} {'other':>6s}  top")
        for name, rel in SRCS.items():
            n = n_today = n_other = 0
            top = collections.Counter()
            for r in map(json.loads, open(ROOT / rel)):
                if r["kind"] != kind:
                    continue
                n += 1
                dates = [(call.get("arguments") or {}).get("date")
                         for turn in r["turns"] for call in calls(turn["text"])
                         if call.get("name") == "get_calendar_event"]
                dates = [d for d in dates if d]
                if not dates:
                    continue
                top.update(set(dates))
                if today in dates:
                    n_today += 1
                else:
                    n_other += 1
            if not n:
                print(f"  {name:14s} (not scored on this set)")
                continue
            t = top.most_common(1)
            print(f"  {name:14s} {n_today + n_other:6d} {n_today:6d} {n_other:6d}  "
                  + (f"{t[0][0]} ({t[0][1]})" if t else "-"))

    print()
    say("Whether each episode looked the event up, per arm, of 150 R tasks: looked = any "
        "get_calendar_event call; undated = it looked, and no look-up passed a date; "
        "first = its first call is the look-up; contacts = its first call is "
        "search_contacts.")
    for kind in ("H2", "H4", "F3"):
        print()
        print(f"{kind}")
        print(f"  {'arm':14s} {'looked':>7s} {'undated':>8s} {'first':>6s} {'contacts':>9s}")
        for name, rel in SRCS.items():
            c = collections.Counter()
            with open(ROOT / rel) as fh:
                rows = [json.loads(x) for x in fh]
            for r in rows:
                if r["kind"] == kind:
                    c.update(k for k, v in lookup_flags(r).items() if v)
                    c["n"] += 1
            if not c["n"]:
                print(f"  {name:14s} (not scored on this set)")
                continue
            print(f"  {name:14s} {c['looked']:7d} {c['undated']:8d} {c['first']:6d} "
                  f"{c['contacts first']:9d}")


if __name__ == "__main__":
    main()
