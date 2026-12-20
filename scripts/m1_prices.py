"""Milestone 1's prices for the author when the 70-step floor fires (plan §3h, critique B4).

Reads the fetched record (outputs/milestone11-m1.json: item (5)'s fp32 and bf16 timing,
item (9)'s s/episode scored) and every fp32 step record of the runs Milestone 1 timed
(attempt 2's lr runs, resumed, and attempt 3's), and prints, with epstats' own cost model
(seed_hours, fit_steps, the median x 1.25 sizing): the steps E that fit $52, and the price
of the main run at 70 and 100 steps, in fp32 and on the bf16 path (option (a)).

    uv run python scripts/m1_prices.py runs/2026-12-12-post11-milestone1 \
        runs/2026-12-11-post11-milestone1-2 > runs/2026-12-12-post11-milestone1/outputs/m1/prices.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tinytools import epstats as X
from tinytools import rlstats as S
from tinytools.epprereg import m1_step_seconds


def step_seconds(dirs: list[Path]) -> list[float]:
    """Every fp32 step's seconds (epprereg.m1_step_seconds: ep-prereg sizes from the same)."""
    return m1_step_seconds(dirs)[0]


def main(run: Path, earlier: Path) -> None:
    rec = json.loads((run / "outputs" / "milestone11-m1.json").read_text())["parts"]
    t5 = rec["(5) throughput and memory"]
    s_scored = rec["(9) one scoring of a trained adapter"]["s_per_episode"]
    every = step_seconds([run, earlier])
    med, p95 = S.quantile(every, 0.5), S.quantile(every, 0.95)
    paths = {"fp32": (med, p95, t5["fp32"]["gen"]),
             "bf16, option (a)": (t5["bf16"]["median"], t5["bf16"]["p95"], t5["bf16"]["gen"])}
    print("Milestone 1: the main run's prices (epstats' cost model, 3 seeds)")
    print(f"fp32 steps timed {len(every)}: median {med:.1f} s, p95 {p95:.1f} s; "
          f"bf16 steps timed {t5['bf16']['steps']} (timing only)")
    print(f"scoring {s_scored:.3f} s an episode (greedy, item (9)); ${X.PRICE:.2f}/h; "
          f"sizing median x {X.SIZING:g}; per seed {X.SFT_TRAININGS_H} h SFT + {X.SETUP_H} h setup")
    print()
    print(f"{'path':<18}{'steps':>6}{'h a seed':>10}{'3 seeds':>10}{'max_hours':>11}")
    for name, (m, p, g) in paths.items():
        b = X.fit_steps(m, p, g, s_scored)
        rows = [("fits $52", b.steps)] + [(f"{k}", k) for k in (70, 100)]
        for label, k in rows:
            h = X.seed_hours(k, m * X.SIZING, g * X.SIZING, s_scored)
            mh = X.seed_hours(k, p, g * p / max(m, 1e-9), s_scored)
            print(f"{name:<18}{k:>6}{h:>10.1f}{'$' + format(X.SEEDS * h * X.PRICE, '.2f'):>10}{mh:>11.1f}"
                  + (f"   <- {label}" if label == "fits $52" else ""))
    print()
    print("3 seeds = 3 x hours a seed x price (median x 1.25); max_hours from the p95. "
          "bf16 is option (a): the plan rejected it for precision (B3), priced here only.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
