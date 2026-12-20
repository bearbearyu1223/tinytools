"""T3's scoring (tinytools.epscore): the test items per set, the limit per kind, the
descriptive L set, how held-out is played (ID-keyed in both modes, D26 (a)), labels, and where a trained arm's adapters come from."""

import json

import pytest

from tinytools import epscore as SC
from tinytools import idtasks as IT
from tinytools import workflows as wf


@pytest.fixture(scope="module")
def splits():
    return wf.generate(wf.DEFAULT_SEED)


def test_limit_per_kind_takes_the_first_by_id():
    items = [{"id": f"t{i:02d}", "kind": "AB"[i % 2]} for i in range(10)]
    got = SC.limit_per_kind(list(reversed(items)), 2)
    assert [t["id"] for t in got] == ["t00", "t01", "t02", "t03"]
    assert SC.limit_per_kind(items, None) == items


def test_trained_items_are_test_training_kinds_id_keyed(splits):
    got = SC.trained_items(splits, limit=2)
    assert {t["kind"] for t in got} == set(IT.KINDS)
    assert len(got) == 2 * len(IT.KINDS)
    assert all(t["split"] == "test" and not t["held_out"] for t in got)
    assert all(t["id"] in {x["id"] for x in splits["test"]} for t in got)
    full = SC.trained_items(splits)
    assert len(full) == 750  # primary 2's 750


def test_heldout_is_id_keyed_in_main_and_quick_mode(splits):
    """D26 (a): H1-H4 converted at load time in both modes (tests/test_idtasks_heldout.py
    checks the conversion)."""
    assert SC.HELDOUT_TOOLS == "idkeyed" == SC.heldout_mode(False) == SC.heldout_mode(True)
    assert len(SC.heldout_items(splits, False)) == 600
    q = SC.heldout_items(splits, True, limit=1)
    assert sorted(t["kind"] for t in q) == ["H1", "H2", "H3", "H4"]
    assert all(t["tool_set"] == "idkeyed" for t in q)


def test_l_items_are_f5_and_injected(splits):
    trained = SC.trained_items(splits, limit=6)
    got = SC.l_items(trained)
    assert got and all(t["family"] == "F5" or t["inject"] for t in got)
    assert all(t in got for t in trained if t["family"] == "F5")


def test_labels():
    assert SC.score_label("start", None, False) == "start"
    assert SC.score_label("rl", 2, True, "E/4") == "quick-rl-seed2-E4"
    assert SC.score_label("rl", 1, False, "E", "lr1e-5") == "rl-seed1-lr1e-5"


def test_arm_chain_reads_runs_and_checkpoints(tmp_path):
    from tinytools import epgrpo as P

    d = P.out_dir(tmp_path, False) / P.label_of("rl", 1, False)
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"merged": [{"path": "/x/start.safetensors"}],
                                            "settings": {"steps": 20}}))
    paths, _ = SC.arm_chain(tmp_path, False, "rl", 1)
    assert [p.name for p in paths] == ["start.safetensors", "adapter.safetensors"]
    with pytest.raises(FileNotFoundError):
        SC.arm_chain(tmp_path, False, "rl", 1, "E/2")  # step 10's adapter isn't there
    (d / "adapter-step-010.safetensors").write_bytes(b"")
    paths, _ = SC.arm_chain(tmp_path, False, "rl", 1, "E/2")
    assert paths[-1].name == "adapter-step-010.safetensors"
    with pytest.raises(FileNotFoundError):
        SC.arm_chain(tmp_path, False, "control", 1)
