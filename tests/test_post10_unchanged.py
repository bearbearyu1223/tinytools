"""Post 11's code must not move post 10's receipts (critique M7): post 10's captures
regenerate byte for byte from the committed runs, beside post 11's new modules.

* ``outputs/grpo-report.txt`` (post 10's results; ``grpo-report``, no model),
* ``outputs/tasks-onetool.txt`` (post 10's r2a; ``tasks --onetool``),
* ``outputs/bfcl-functions.txt`` (r2b's first part; skipped with a notice if bfcl-eval's
  data isn't installed), and
* ``outputs/grpo-check.txt`` (r3a / r3b without a model; it reads the start adapters'
  bytes under ``runs/``, about 30 s; skipped with a notice if they aren't there) (review
  T1r M4: all four of post 10's GPU-free recipes).

Only the header's hardware lines (device, torch, platform, memory) may differ, since
they describe the machine the report runs on. ``data/`` is not in git, so the task
files the report reads are regenerated into a temporary root, whose ``outputs/`` and
``runs/`` are links to the repo's.
"""

from pathlib import Path

import pytest

from tinytools import onetool_tasks as ot
from tinytools import rlreport, tasks

ROOT = Path(__file__).resolve().parents[1]


def body(text: str) -> list[str]:
    """The report without its hardware lines (between the title block and the first
    blank line)."""
    lines = text.splitlines()
    assert lines[0] == lines[2] == "=" * 74
    blank = lines.index("")
    return lines[:3] + lines[blank:]


def test_body_drops_only_the_hardware_lines():
    text = "\n".join(["=" * 74, "title", "=" * 74, "device : x", "torch : y", "",
                      "-" * 74, "Setup"])
    assert body(text) == ["=" * 74, "title", "=" * 74, "", "-" * 74, "Setup"]


def test_grpo_report_regenerates_byte_identical(tmp_path):
    (tmp_path / "outputs").symlink_to(ROOT / "outputs")
    (tmp_path / "runs").symlink_to(ROOT / "runs")
    post9 = tasks.generate(tasks.DEFAULT_SEED)
    tasks.write(post9, tmp_path / "data" / "tasks")
    ot.write(ot.generate(tasks.DEFAULT_SEED, post9=post9), tmp_path / "data" / "tasks")
    out = tmp_path / "grpo-report.txt"
    assert rlreport.run_report(tmp_path, False, "A", out_capture=out) == 0
    want = (ROOT / "outputs" / "grpo-report.txt").read_text()
    assert body(out.read_text()) == body(want)


def test_tasks_onetool_regenerates_byte_identical(tmp_path, monkeypatch, capsys):
    from tinytools import cli

    monkeypatch.setattr(cli, "TASKS_DIR", tmp_path / "data" / "tasks")  # the repo's layout
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "OUTPUTS", tmp_path / "outputs")
    # its last table reads post 9's files on disk ("same"), as the repo's data/ has them
    tasks.write(tasks.generate(tasks.DEFAULT_SEED), tmp_path / "data" / "tasks")
    cli.main(["tasks", "--onetool"])
    capsys.readouterr()
    got = (tmp_path / "outputs" / "tasks-onetool.txt").read_text()
    assert body(got) == body((ROOT / "outputs" / "tasks-onetool.txt").read_text())


def test_bfcl_functions_regenerates_byte_identical(tmp_path, monkeypatch, capsys):
    from tinytools import cli

    try:
        from tinytools import bfclfuncs as bf

        missing = [c for c in bf.ORDER if not bf.data_file(c).exists()]
    except Exception as e:  # bfcl-eval absent
        pytest.skip(f"bfcl-eval's data is not available here: {e}")
    if missing:
        pytest.skip(f"bfcl-eval's files are missing: {missing}")
    monkeypatch.setattr(cli, "OUTPUTS", tmp_path)
    cli.main(["bfcl-functions"])
    capsys.readouterr()
    got = (tmp_path / "bfcl-functions.txt").read_text()
    assert body(got) == body((ROOT / "outputs" / "bfcl-functions.txt").read_text())


def test_grpo_check_regenerates_byte_identical(tmp_path):
    from tinytools import rlrun
    from tinytools.grpo import DECLINE_SENTENCE
    from tinytools.rlstart import STARTS, start_for

    try:
        starts = [start_for(ROOT, name, seed, False) for name in STARTS for seed in (1, 2, 3)]
    except Exception as e:
        pytest.skip(f"the start adapters' manifests are not available here: {e}")
    absent = [str(s.adapter) for s in starts
              if not s.adapter.exists() or s.adapter.stat().st_size < 1 << 20]  # LFS stubs
    if absent:
        pytest.skip(f"the start adapters are not here (or are LFS pointers): {absent}")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "runs").symlink_to(ROOT / "runs")
    post9 = tasks.generate(tasks.DEFAULT_SEED)
    tasks.write(post9, tmp_path / "data" / "tasks")
    ot.write(ot.generate(tasks.DEFAULT_SEED, post9=post9), tmp_path / "data" / "tasks")
    assert rlrun.run_check(tmp_path, False, DECLINE_SENTENCE) == 0
    got = (tmp_path / "outputs" / "grpo-check.txt").read_text()
    assert body(got) == body((ROOT / "outputs" / "grpo-check.txt").read_text())
