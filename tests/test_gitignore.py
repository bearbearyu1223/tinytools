""".gitignore against .gitattributes: no path stored in Git LFS may be ignored, or
`git add` of a new run would skip its adapter without a word."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _git(*args: str, stdin: str = "") -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, input=stdin, capture_output=True,
                          text=True)


def lfs_paths(text: str) -> list[str]:
    """The paths .gitattributes stores in LFS (one per line, ``filter=lfs``)."""
    return [line.split()[0] for line in text.splitlines()
            if "filter=lfs" in line and not line.lstrip().startswith("#")]


def test_lfs_paths_parse():
    text = "# c\na/b.safetensors filter=lfs diff=lfs merge=lfs -text\nruns/x export-ignore\n"
    assert lfs_paths(text) == ["a/b.safetensors"]


def test_no_lfs_path_is_ignored():
    if _git("rev-parse", "--is-inside-work-tree").returncode != 0:
        pytest.skip("not a git checkout (a ZIP download)")
    paths = lfs_paths((ROOT / ".gitattributes").read_text())
    assert paths
    # --no-index: judge tracked paths by the rules too, as a fresh `git add` would
    r = _git("check-ignore", "--no-index", "-v", "--stdin", stdin="\n".join(paths) + "\n")
    assert r.returncode in (0, 1), r.stderr
    # -v also reports a path whose last matching rule is a negation ("!pattern"), which un-ignores it
    ignored = [ln for ln in r.stdout.splitlines()
               if not ln.split("\t", 1)[0].split(":", 2)[2].startswith("!")]
    assert not ignored, "LFS paths ignored by .gitignore:\n" + "\n".join(ignored)
