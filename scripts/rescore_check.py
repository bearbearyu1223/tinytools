"""Did post11-seed2-sft-rescore reproduce what the interrupted post11-seed2-sft printed?

post11-seed2-sft was interrupted (2026-12-13) while scoring its fifth SFT model
(oracle-seed2), and its score files were lost with the instance; but its console log,
runs/2026-12-13-post11-seed2-sft/log.txt, holds the ep-score reports the first four
scorings printed (success-seed2, -E4, -E2, unfiltered-seed2). post11-seed2-sft-rescore
scored the same five adapters again. This compares, table by table, the four reports in
the log with the rescore's captures (runs/2026-12-13-post11-seed2-sft-rescore/outputs/
ep-score-<label>.txt): each report's "Setup" table (the adapters merged, with their
sha256) and its "Success per kind" table. The "wall" line (wall-clock seconds) is printed
beside, not compared. A laptop check: no model, no Lambda.

Run logs are gitignored (runs/*/log.txt); this one is committed by an exception in
.gitignore. The four reports are also saved, as extracted (progress and stderr lines
removed), to outputs/post11-seed2-sft-lost-tables.txt. With the log present the script
extracts from it and rewrites that file; without it, it reads that file. Either way the
comparison is the same.

    uv run python scripts/rescore_check.py > outputs/post11-rescore-check.txt
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

from tinytools.report import WIDTH

ROOT = Path(__file__).resolve().parent.parent
LOG = "runs/2026-12-13-post11-seed2-sft/log.txt"
SAVED = "outputs/post11-seed2-sft-lost-tables.txt"
RESCORE = "runs/2026-12-13-post11-seed2-sft-rescore/outputs"
LABELS = ("success-seed2", "success-seed2-E4", "success-seed2-E2", "unfiltered-seed2")
TABLES = ("Setup", "Success per kind")
WALL = "  wall "
RULE = "-" * WIDTH
# console lines that are not part of the report: progress ([0:15:21] ...), the runner's
# clock ([14:37:24] ...) and the width folder's stderr notice
NOISE = re.compile(r"^(\[\d+:\d{2}:\d{2}\] |report: folded )")
SAVED_HEADER = (
    f"# The ep-score reports the interrupted post11-seed2-sft printed, extracted by\n"
    f"# scripts/rescore_check.py from {LOG}\n"
    "# (its console log, gitignored), progress and stderr lines removed. Its fifth\n"
    "# scoring (oracle-seed2) was cut off before it printed. One block per scoring,\n"
    "# after a line '@@ <label> (log.txt lines <first>-<last>)'.\n")


def log_reports(text: str, labels: tuple[str, ...] = LABELS) -> dict[str, tuple[int, int,
                                                                                 list[str]]]:
    """Each label's ep-score report in a console log: {label: (first line, last line,
    the report's lines)}, 1-based line numbers. A report runs from the '=' rule above its
    title to the line before the next shell trace ('+ ...') or the end; noise lines
    (:data:`NOISE`) are dropped and trailing blank lines cut. Pure."""
    lines = text.splitlines()
    out = {}
    for label in labels:
        title = f"tinytools ep-score ({label})"
        hits = [i for i, x in enumerate(lines) if x == title]
        if len(hits) != 1:
            raise ValueError(f"{label}: {len(hits)} report titles in the log")
        start = hits[0] - 1
        if lines[start] != "=" * WIDTH:
            raise ValueError(f"{label}: no rule above the title")
        end = next((j for j in range(start, len(lines)) if lines[j].startswith("+ ")),
                   len(lines))
        body = [x for x in lines[start:end] if not NOISE.match(x)]
        while body and not body[-1]:
            body.pop()
        out[label] = (start + 1, end, body)
    return out


def saved_text(reports: dict[str, tuple[int, int, list[str]]]) -> str:
    """The saved file's text (:data:`SAVED_HEADER`, then one block per label). Pure."""
    parts = [SAVED_HEADER]
    for label, (first, last, body) in reports.items():
        parts.append(f"@@ {label} (log.txt lines {first}-{last})\n")
        parts.append("".join(f"{x}\n" for x in body))
    return "".join(parts)


def read_saved(text: str) -> dict[str, list[str]]:
    """:func:`saved_text`'s blocks back: {label: the report's lines}. Pure."""
    out: dict[str, list[str]] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith("@@ "):
            cur = line[3:].split(" ", 1)[0]
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return out


def sections(lines: list[str]) -> dict[str, list[str]]:
    """A report's sections: {title: its lines}, a title being the line between two
    :data:`RULE` lines; a section ends at the blank line before the next title, or at the
    end. Trailing blank lines are cut. Pure."""
    starts = [i for i in range(len(lines) - 2)
              if lines[i] == RULE and lines[i + 2] == RULE]
    out = {}
    for n, i in enumerate(starts):
        end = starts[n + 1] - 1 if n + 1 < len(starts) else len(lines)
        body = lines[i + 3:end]
        while body and not body[-1]:
            body.pop()
        out[lines[i + 1]] = body
    return out


def compare(a: list[str], b: list[str]) -> tuple[int, bool, tuple[int, str, str] | None]:
    """(lines compared, identical, the first difference as (1-based line, a's, b's); a
    missing line reads ''). Pure."""
    n = max(len(a), len(b))
    for i in range(n):
        x = a[i] if i < len(a) else ""
        y = b[i] if i < len(b) else ""
        if x != y or (i >= len(a)) != (i >= len(b)):
            return n, False, (i + 1, x, y)
    return n, True, None


def split_wall(body: list[str]) -> tuple[list[str], str]:
    """A section's lines without its wall-clock line, and that line's value. Pure."""
    wall = [x for x in body if x.startswith(WALL)]
    return [x for x in body if not x.startswith(WALL)], (wall[0][len(WALL):].strip()
                                                         if wall else "-")


def say(text: str, indent: str = "") -> None:
    print(textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent,
                        break_on_hyphens=False))


def main() -> None:
    log, saved = ROOT / LOG, ROOT / SAVED
    if log.exists():
        reports = log_reports(log.read_text())
        saved.write_text(saved_text(reports))
        lost = {k: v[2] for k, v in reports.items()}
        source = f"extracted from {LOG} (gitignored) and saved to {SAVED}"
    else:
        lost = read_saved(saved.read_text())
        source = f"read from {SAVED} (extracted from {LOG}, not in this copy)"

    print("Seed 2's SFT scorings: the interrupted run's printed tables against")
    print("post11-seed2-sft-rescore's captures")
    print()
    say(f"original: the four ep-score reports post11-seed2-sft printed before it was "
        f"interrupted (oracle-seed2's was cut off), {source}.", "  ")
    say(f"rescore: the captures {RESCORE}/ep-score-<label>.txt.", "  ")
    print()
    rows, diffs, walls = [], [], []
    for label in LABELS:
        a_secs = sections(lost[label])
        b_secs = sections((ROOT / RESCORE / f"ep-score-{label}.txt").read_text().splitlines())
        for table in TABLES:
            if table not in a_secs or table not in b_secs:
                raise SystemExit(f"refused: {label} has no '{table}' table in the "
                                 f"{'original' if table not in a_secs else 'rescore'}")
            a, wa = split_wall(a_secs[table])
            b, wb = split_wall(b_secs[table])
            n, same, first = compare(a, b)
            rows.append((label, table, n, "yes" if same else "NO"))
            if first:
                diffs.append((label, table, first))
            if wa != "-" or wb != "-":
                walls.append((label, wa, wb))
    head = f"  {'run':18s} {'table':18s} {'lines':>5s}  identical"
    print(head)
    print("  " + "-" * (len(head) - 2))
    for label, table, n, same in rows:
        print(f"  {label:18s} {table:18s} {n:5d}  {same}")
    print()
    if not diffs:
        say("First difference: none. Every table, line for line, the same.", "  ")
    for label, table, (i, x, y) in diffs:
        say(f"First difference, {label} {table}, line {i}: original {x.strip()!r}, "
            f"rescore {y.strip()!r}.", "  ")
    say("Setup holds the adapters merged and their sha256, so 'yes' there also says the "
        "same four SFT models were scored; lines: of the longer of the two.", "  ")
    print()
    print("  Wall clock (not compared): original vs rescore")
    for label, wa, wb in walls:
        print(f"  {label:18s} {wa} vs {wb}")


if __name__ == "__main__":
    main()
