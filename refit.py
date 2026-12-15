"""Fresh CPU training checks for three controlled studies, in scratch space."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def compare(a, b, path):
    if isinstance(b, dict):
        if not isinstance(a, dict) or a.keys() != b.keys():
            raise ValueError(f"{path}: keys differ")
        for k in b:
            compare(a[k], b[k], f"{path}/{k}")
    elif isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{path}/{i}")
    elif isinstance(b, float):
        if not math.isclose(a, b, rel_tol=0, abs_tol=1e-7):
            raise ValueError(f"{path}: {a} vs. {b}")
    elif a != b:
        raise ValueError(f"{path}: {a} vs. {b}")


def main(work):
    def run(study, *args):
        subprocess.run([sys.executable, "-B", *args], cwd=ROOT / study, check=True)

    run("core", "-m", "mask_conflict.marker_ablation", "--out", work / "markers.csv")
    reference = ROOT / "core/evidence/marker-ablation.csv"
    with (work / "markers.csv").open(newline="") as a, reference.open(newline="") as b:
        rows = 0
        for x, y in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
            for key in ("A_ce", "B_ce", "A_excess", "B_excess"):
                x[key], y[key] = float(x[key]), float(y[key])
            compare(x, y, "marker ablation")
            rows += 1
        if rows != 30:
            raise ValueError("Expected 30 marker fits")
    run("verification", "equalizer_fit.py", "--out", work / "equalizer")
    run(
        "source", "-m", "mask_conflict.mixture_prediction", "--summarize", "--out", work / "mixture"
    )
    for study, ref, count in [
        ("equalizer", "verification/equalizer_results", 15),
        ("mixture", "source/results/mixture-prediction", 40),
    ]:
        incoming = work / study
        fits = [
            p
            for p in incoming.glob("*.json")
            if p.name not in ("summary.json", "locked-inputs.json")
        ]
        if len(fits) != count:
            raise ValueError(f"{study}: expected {count} fits, found {len(fits)}")
        for path in fits + [incoming / "summary.json"]:
            observed = json.loads(path.read_text())
            expected = json.loads((ROOT / ref / path.name).read_text())
            # Build suffixes in the torch distribution vary between platforms.
            for record in (observed, expected):
                if "torch" in record:
                    record["torch"] = record["torch"].split("+")[0]
            compare(observed, expected, path.name)
    print("Verified 85 fresh CPU fits (30 marker, 15 equalizer, 40 mixture).")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without Python optimization.")
    with TemporaryDirectory(prefix="masked-refit-") as directory:
        main(Path(directory))
