"""scripts/rescore_check.py: the reports cut out of a console log (noise dropped), the
saved file read back, the sections and the line-by-line comparison; and the check on
the committed files alone (no log.txt, as in a clone) finds every table identical."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("rescore_check",
                                               ROOT / "scripts" / "rescore_check.py")
RC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RC)
EQ, RULE = "=" * 74, "-" * 74


def _report(label, n):
    return [EQ, f"tinytools ep-score ({label})", EQ, "device : cpu", "[0:00:01] Setup", "",
            RULE, "Setup", RULE, "  arm   x", "report: folded a line", "", RULE,
            "Success per kind", RULE, f"  F2  R  {n}  150", "  wall    R 3 s", ""]


def _log():
    return "\n".join(["+ uv run tinytools ep-score --arm a", "[0:00:10] loading",
                      *_report("a-seed2", 5), "+ uv run tinytools ep-score --arm b",
                      *_report("b-seed2", 7), "+ uv run tinytools ep-score --arm c",
                      "[15:27:22] status: interrupted"]) + "\n"


def test_log_reports_cut_each_report_and_drop_noise():
    got = RC.log_reports(_log(), ("a-seed2", "b-seed2"))
    first, last, body = got["a-seed2"]
    assert (first, last) == (3, 20)
    assert body[0] == EQ and body[1] == "tinytools ep-score (a-seed2)"
    assert not any(x.startswith(("[0:", "report: folded")) for x in body)
    assert body[-1] == "  wall    R 3 s"
    assert RC.read_saved(RC.saved_text(got)) == {k: v[2] for k, v in got.items()}


def test_sections_compare_and_wall():
    secs = RC.sections(RC.log_reports(_log(), ("a-seed2",))["a-seed2"][2])
    assert list(secs) == ["Setup", "Success per kind"]
    assert secs["Setup"] == ["  arm   x"]
    rows, wall = RC.split_wall(secs["Success per kind"])
    assert rows == ["  F2  R  5  150"] and wall == "R 3 s"
    assert RC.compare(["a", "b"], ["a", "b"]) == (2, True, None)
    assert RC.compare(["a", "b"], ["a", "c"]) == (2, False, (2, "b", "c"))
    assert RC.compare(["a"], ["a", ""]) == (2, False, (2, "", ""))


def test_the_committed_files_alone_give_every_table_identical(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RC, "LOG", str(tmp_path / "no-log.txt"))  # a clone: no log.txt
    RC.main()
    out = capsys.readouterr().out
    rows = [w for w in map(str.split, out.splitlines())
            if w[:1] and w[0] in RC.LABELS and w[1] in ("Setup", "Success")]
    assert len(rows) == 8 and all(r[-1] == "yes" for r in rows)
    assert "First difference: none" in out
    assert all(len(x) <= 74 for x in out.splitlines())
