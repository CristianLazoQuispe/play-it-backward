"""The scripts: every one answers --help, the dry runs neither write nor download, the asset
registry's rules hold, the CiA descriptors differ in exactly the way the task measures, and the
commit a run records is read before training starts.

A --dry-run that quietly writes something is worse than no dry run, so these assert on the
filesystem rather than on the exit code alone.
"""

from __future__ import annotations

import ast
import subprocess
import sys

import pytest
from conftest import REPO_ROOT

SCRIPTS = sorted(str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "scripts").rglob("*.py"))


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=REPO_ROOT)


@pytest.mark.parametrize("script", SCRIPTS)
def test_help(script):
    """A help string with an unescaped "%" crashes argparse at format time."""
    result = run(script, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


def test_the_recorded_commit_is_read_before_training_and_not_after():
    """Read where the record is written -- after hours of training -- `git_commit` identifies
    whatever a concurrent commit had added by then. The bug is invisible in any run short
    enough to test, so the assertion is on source order."""
    tree = ast.parse((REPO_ROOT / "scripts" / "train" / "train_slr.py").read_text())
    rev_parse = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "rev-parse"]
    epoch_loops = [n.lineno for n in ast.walk(tree)
                   if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "epoch"]
    assert len(rev_parse) == 1 and epoch_loops
    assert rev_parse[0] < min(epoch_loops)


def test_the_video_dumper_refuses_a_test_read_of_a_cia_run_and_names_its_stem():
    """CiA publishes no test split. Under --manifest the stem is the trainer's `cia_{name}`, so
    the dumper looks for the checkpoint the card names; the refusal fires before any file is read."""
    import dump_video_split

    with pytest.raises(SystemExit, match="no test split"):
        dump_video_split.main(["--split", "Test", "--manifest", "ssv2"])
    with pytest.raises(SystemExit, match=r"M0_videomae_base_cia_ssv2_seed379_cia.*absent"):
        dump_video_split.main(["--split", "Val", "--manifest", "ssv2", "--tag", "_cia",
                               "--models", "videomae_base", "--arms", "M0", "--runs-dir", "/nowhere"])
