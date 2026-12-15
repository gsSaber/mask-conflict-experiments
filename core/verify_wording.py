"""Check both wording studies from archived predictions on CPU, without writes."""

import csv
import json
from hashlib import sha256
from math import isclose
from pathlib import Path

from mask_conflict.template_controls_report import analyze
from mask_conflict.template_width_report import aggregate

ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "evidence" / "wording"
REFERENCE = ROOT.parent / "verification" / "wording-evidence"


def compare(actual, expected, key):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"{key}: missing or extra fields")
        for name, value in expected.items():
            compare(actual[name], value, f"{key}/{name}")
    elif isinstance(expected, float):
        if not isclose(actual, expected, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{key}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"{key}: {actual} != {expected}")


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    for line in (SCORES / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if sha256((SCORES / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected raw input: {name}")
    controls = analyze(SCORES / "controls", shifts=4)
    expanded, by_domain = aggregate(SCORES / "expanded", SCORES / "controls")
    for name, summary in [("adapter-controls", controls), ("expanded", expanded)]:
        compare(summary, json.loads((REFERENCE / f"{name}.json").read_text()), name)
    with (REFERENCE / "by-wording-domain.csv").open(newline="") as f:
        for i, (observed, row) in enumerate(zip(by_domain, csv.DictReader(f), strict=True)):
            for key in ("family", "domain", "n"):
                row[key] = int(row[key])
            for key in ("mean", "lo", "hi"):
                row[key] = float(row[key])
            compare(observed, row, f"domain row {i}")
    print(f"Verified both wording studies and {len(by_domain)} wording/domain contrasts.")


if __name__ == "__main__":
    main()
