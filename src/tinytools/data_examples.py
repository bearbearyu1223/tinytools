"""A few records of the fixed data, as the tools hold them (``tinytools tasks``).

Pure: given the three record lists (``tools.contacts()``, ``tools.calendar()``,
``tools.documents()``), :func:`example_lines` returns the report lines. The rule:
the first two contacts plus the first with a tricky spelling, the first two calendar
events, the first three documents. Every cell and count comes from the records.
"""

from __future__ import annotations

from typing import Sequence

N_CONTACTS, N_EVENTS, N_DOCUMENTS = 2, 2, 3

# (record key, column label), in printed order
CONTACT_COLUMNS = [("id", "id"), ("name", "name"), ("team", "team"), ("email", "email"),
                   ("phone", "phone"), ("tricky_spelling", "tricky spelling")]
EVENT_COLUMNS = [("id", "id"), ("date", "date"), ("start_time", "start"),
                 ("duration_minutes", "minutes"), ("title", "title"),
                 ("attendees", "attendees")]
DOCUMENT_COLUMNS = [("id", "id"), ("title", "title"), ("updated", "updated")]

# every field is shown (Han, 2026-11-25: the post scrolls sideways, so no field is left
# out for width); the block is printed with Report.print(wide_ok=True)
CONTACT_LEFT_OUT: tuple[str, ...] = ()


def pick_contacts(contacts: Sequence[dict]) -> list[dict]:
    """The first two contacts, plus the first with a tricky spelling if not among them."""
    out = list(contacts[:N_CONTACTS])
    tricky = next((c for c in contacts if c["tricky_spelling"]), None)
    if tricky is not None and tricky not in out:
        out.append(tricky)
    return out


def cell(value: object) -> str:
    """A record value as printed: lists joined with ", ", an empty list "(none)",
    True/False as yes/no."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) if value else "(none)"
    return str(value)


def table_lines(columns: Sequence[tuple[str, str]], records: Sequence[dict],
                indent: int = 4) -> list[str]:
    """Header and rows, every column left-aligned, sized to content, 2-space gaps."""
    rows = [[label for _, label in columns]]
    rows += [[cell(r[key]) for key, _ in columns] for r in records]
    widths = [max(len(row[i]) for row in rows) for i in range(len(columns))]
    pad = " " * indent
    return [(pad + "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True))).rstrip()
            for row in rows]


def extra_fields(records: Sequence[dict], columns: Sequence[tuple[str, str]],
                 left_out: Sequence[str] = ()) -> list[str]:
    """Record keys neither shown nor deliberately left out, sorted."""
    shown = {k for k, _ in columns} | set(left_out)
    return sorted({k for r in records for k in r} - shown)


def example_lines(contacts: Sequence[dict], calendar: Sequence[dict],
                  documents: Sequence[dict]) -> list[str]:
    picked = pick_contacts(contacts)
    tricky_added = len(picked) > N_CONTACTS
    head = f"contacts ({len(picked)} of {len(contacts)}"
    head += ": the first two, and the first with a tricky spelling)" if tricky_added else ")"
    lines = ["  " + head, *table_lines(CONTACT_COLUMNS, picked)]
    events = list(calendar[:N_EVENTS])
    lines += [f"  calendar events ({len(events)} of {len(calendar)})",
              *table_lines(EVENT_COLUMNS, events)]
    docs = list(documents[:N_DOCUMENTS])
    lines += [f"  documents ({len(docs)} of {len(documents)})",
              *table_lines(DOCUMENT_COLUMNS, docs)]
    extras = [(what, extra_fields(recs, cols, left))
              for what, recs, cols, left in
              [("Contacts", contacts, CONTACT_COLUMNS, CONTACT_LEFT_OUT),
               ("Calendar events", calendar, EVENT_COLUMNS, ()),
               ("Documents", documents, DOCUMENT_COLUMNS, ())]]
    for what, fields in extras:
        if fields:
            lines.append(f"  {what} also have: {', '.join(fields)} (not shown).")
    return lines
