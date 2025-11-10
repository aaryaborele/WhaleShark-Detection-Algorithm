import os, json, subprocess, sys

def test_synth_build():
    # Build small dataset quickly
    cmd = [sys.executable, "scripts/build_synth_dataset.py", "--n", "40", "--img", "32"]
    assert subprocess.call(cmd) == 0
    assert os.path.exists("data/train/shark")
    assert os.path.exists("data/train/other")
