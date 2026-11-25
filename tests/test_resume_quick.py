"""A GRPO run stopped and resumed equals the uninterrupted run (T2 review F3; T3).

Slow (two quick runs of 3 steps on 0.5B, ~10-25 min on a Mac): runs only with
``TINYTOOLS_SLOW=1``. Last run 2026-11-24 on the Mac (MPS): steps, rollouts and the adapter's
tensor digest identical; resumed after step 2.
"""

import json
import os
import shutil
from pathlib import Path

import pytest

from tinytools import rlrun

ROOT = Path(__file__).resolve().parents[1]
TREE = "resumetest"

pytestmark = pytest.mark.skipif(os.environ.get("TINYTOOLS_SLOW") != "1",
                                reason="slow: set TINYTOOLS_SLOW=1")


def _steps(d: Path) -> list[dict]:
    return [{k: v for k, v in json.loads(x).items()
             if k not in ("gen_seconds", "update_seconds")}
            for x in (d / "steps.jsonl").read_text().split("\n") if x]


def test_a_stopped_and_resumed_run_is_the_uninterrupted_run():
    if not (ROOT / "outputs" / "base-quick" / "real-seed1" / "train.json").exists():
        pytest.skip("the quick start (sft-train --quick --profile base) is not built")
    base = rlrun.tree_dir(ROOT, TREE, True)
    shutil.rmtree(base, ignore_errors=True)
    try:
        caps = base / "captures"
        run = dict(root=ROOT, quick=True, start_name="A", seed=1, arm="rl",
                   overrides={"steps": 3}, batch_size=None, tree=TREE)
        assert rlrun.run_grpo(**run, tag="full", out_capture=caps / "full.txt") == 0
        assert rlrun.run_grpo(**run, tag="res", stop_after=2,
                              out_capture=caps / "a.txt") == rlrun.STOPPED
        assert rlrun.run_grpo(**run, tag="res", out_capture=caps / "b.txt") == 0
        a, b = base / "quick-A-rl-seed1-full", base / "quick-A-rl-seed1-res"
        assert _steps(a) == _steps(b)
        assert (a / "rollouts.jsonl").read_bytes() == (b / "rollouts.jsonl").read_bytes()
        ra, rb = (json.loads((d / "run.json").read_text()) for d in (a, b))
        assert ra["adapter_sha256"] == rb["adapter_sha256"] and rb["resumed_after"] == 2
        assert not (b / "checkpoint").exists()  # a finished run drops its checkpoint
    finally:
        shutil.rmtree(base, ignore_errors=True)
