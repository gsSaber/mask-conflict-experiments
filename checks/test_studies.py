"""The two studies ship different versions of the mask_conflict package."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("study", ["core", "source"])
def test_study(study):
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests"],
        cwd=ROOT / study,
        check=True,
    )


def test_equalizer_inputs():
    experiment = ROOT / "verification"
    evidence = experiment / "equalizer_results" / "locked-inputs.json"
    for name, digest in json.loads(evidence.read_text())["source_sha256"].items():
        assert hashlib.sha256((experiment / name).read_bytes()).hexdigest() == digest, name


def test_interventions():
    subprocess.run([sys.executable, "replay.py"], cwd=ROOT / "verification" / "replay", check=True)
