"""episode-view (tinytools.epview): picking an episode, and a segment's role, size, what
the update does with it and its text."""

import pytest

from tinytools import eprun as R
from tinytools import epview as V


def test_pick():
    rows = [{"id": "a", "kind": "F2", "sample": 0}, {"id": "b", "kind": "F1 rename",
                                                      "sample": 0},
            {"id": "b", "kind": "F1 rename", "sample": 1}]
    assert V.pick(rows)["id"] == "a"  # no filter: the first row
    assert V.pick(rows, kind="F2")["id"] == "a"
    assert V.pick(rows, task="b", sample=1)["sample"] == 1
    assert V.pick(rows, task="c") is None


def test_segment_lines_and_masked_share():
    segs = [[R.PROMPT, [1, 2, 3]], [R.PREFILL, [4]], [R.TOOL, [5, 6]],
            [R.ASSISTANT, [7, 8]]]
    lines = V.segment_lines(segs, lambda ids: " ".join(f"t{i}  " for i in ids))
    assert [(r, n) for r, n, _, _ in lines] == [(R.PROMPT, 3), (R.PREFILL, 1), (R.TOOL, 2),
                                                (R.ASSISTANT, 2)]
    assert lines[1][2].startswith("given, not trained") and lines[3][2] == "trained"
    assert lines[0][3] == "t1 t2 t3"  # whitespace folded
    long = V.segment_lines([[R.PROMPT, [1]]], lambda ids: "x" * 2000)[0][3]
    assert long.endswith(" ...") and len(long) == V.TEXT_CHARS + 4
    assert V.masked_share(segs) == (2, 8)


def test_full_keeps_the_text_and_wraps_only_at_spaces():
    long = V.segment_lines([[R.PROMPT, [1]]], lambda ids: "ab " * 700, full=True)[0][3]
    assert len(long) == 2099 and not long.endswith(" ...")  # nothing cut
    text = "a 2026-03-11 call-with-hyphens " * 10 + "end"
    lines = V.full_lines(text.strip(), 30)
    assert " ".join(lines) == text.strip()  # joins back exactly: no hyphen breaks
    assert all(len(x) <= 30 for x in lines)
    with pytest.raises(ValueError, match="wider"):
        V.full_lines("x" * 31, 30)
    with pytest.raises(ValueError, match="single-spaced"):
        V.full_lines("a  b", 30)
