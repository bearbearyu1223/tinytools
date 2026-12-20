"""Review of e33f090: --tag separates only the capture; and the split note reads the mix
from the file name, so the cold model's dose-0 file is described as having seen retries."""

from pathlib import Path

from tinytools import milestone11 as M
from tinytools import warmup as W


def test_tag_separates_checkpoints_and_episodes(tmp_path):
    fams = ("F1", "F2")
    assert W.capture_path(tmp_path, False, fams, 1, "askretry", "low") != \
        W.capture_path(tmp_path, False, fams, 1, "askretry")
    # a tagged (low) run and an untagged run that share a dose write the same files
    for fn in (W.out_dir, ):
        assert "tag" in fn.__code__.co_varnames, "out_dir has no tag: dose-005 is shared"
    assert "tag" in W.episodes_path.__code__.co_varnames, "episodes files are shared"


def test_dose0_file_is_not_a_mix():
    name = W.episodes_path(Path("."), False, ("F1", "F2"), 1, 0, "askretry").name
    assert M.mix_of_name(name) == "clean"  # the cold model saw no retry episode
