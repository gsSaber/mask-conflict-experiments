"""Check the archived experiment summaries and the two Dream interventions offline."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable
references = json.loads((HERE / "checks" / "expected.json").read_text())


def replay(work, numeric_only=False):
    # These studies write reports alongside the measured inputs. Redirect those
    # writes to disposable copies, preserving the originals even on failure.
    studies = ("source", "temporal", "interfaces")
    ignore = shutil.ignore_patterns(
        ".venv*",
        "__pycache__",
        ".pytest_cache",
        "pretrained-assets",
        "weights",
        "*.pt",
        "*.safetensors",
    )
    for study in studies:
        shutil.copytree(HERE / study, work / study, ignore=ignore)

    def location(relative):
        root = work if Path(relative).parts[0] in studies else HERE
        return root / relative

    def run(folder, *cmd):
        print(f"[{folder}] {' '.join(cmd)}", flush=True)
        subprocess.run(
            [PYTHON, "-B", *cmd],
            cwd=location(folder),
            check=True,
            env={**os.environ, "MPLBACKEND": "Agg"},
        )

    run("core", "-m", "analysis.reproduce")
    run(
        "core", "-m", "mask_conflict.marker_ablation", "--summarize", "evidence/marker-ablation.csv"
    )
    run("core", "verify_wording.py")
    run("source", "-m", "mask_conflict.mixture_prediction", "--summarize")
    run("source", "-m", "mask_conflict.mixture_report")
    run("source", "labels_replay.py")
    run("source", "-m", "mask_conflict.source_policy_report")
    directory = HERE / "verification"
    exact = json.loads(subprocess.check_output([PYTHON, "minimax.py"], cwd=directory, text=True))
    if exact != json.loads((HERE / "checks" / "reference_minimax.json").read_text()):
        raise ValueError("Analytic minimax result differs from reference_minimax.json")
    run("verification", "replay_equalizer.py")
    run("verification", "replay/replay.py")
    for mod, *args in [
        ("analysis", "selectors"),
        ("analysis", "situated"),
        ("analysis", "templama"),
        ("order_budget", "selectors"),
        ("order_budget", "situated"),
        ("order_budget", "templama"),
        ("audit",),
        ("report",),
    ]:
        run("temporal", "-m", "temporal_confirm." + mod, *args)
    for mod, *args in [
        ("analysis", "qwen"),
        ("layout",),
        ("analysis", "generation"),
        ("decision",),
        ("presentation",),
        ("report",),
        ("figure",),
    ]:
        run("interfaces", "-m", "interface_transfer." + mod, *args)
    verified = 0
    for rel, expected in references.items():
        if numeric_only and rel.endswith(".pdf"):
            print(f"Skipping renderer-specific PDF hash: {rel}")
            continue
        actual = hashlib.sha256(location(rel).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Replay mismatch in {rel}: {actual}")
        verified += 1
    print(
        f"Verified {verified} file hashes, the analytic minimax value, "
        "15 equalizer fits and both Dream interventions."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Replay requires Python assertions. Disable -O and PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--numeric-only",
        action="store_true",
        help="Skip the two renderer-specific PDF checksums only.",
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="mask-conflict-") as directory:
        replay(Path(directory), args.numeric_only)
