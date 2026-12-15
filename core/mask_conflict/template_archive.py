"""Store the first wording study as synthetic records and candidate log probabilities.

The raw model ran log_softmax in float32, then saved exp(float64(log_p)).
Check the conversion in both directions before shipping any compact arrays.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .template_controls_data import permute_row
from .template_controls_metrics import extraction_metrics, inference_metrics
from .template_controls_postcheck import check_probe
from .template_controls_report import ARMS, MODELS, SEEDS

BRANCHES = ("joint", "only_A", "only_B")


def unpack(path):
    """Reconstruct per-record metrics without checkpoint files or model inference."""
    with gzip.open(path / "data.json.gz", "rt") as f:
        data = json.load(f)
    rows = [permute_row(r, j) for j in range(4) for r in data["test_base"]]
    ids = [r["id"] for r in data["extraction"]]
    targets = [r["targets"] for r in data["extraction"]]
    meta = json.loads((path / "training.json").read_text())
    with np.load(path / "scores.npz", allow_pickle=False) as z:

        def stage(key, extract=True):
            answer = {"inference": inference_metrics(rows, z[key])}
            if extract:
                answer["extraction"] = {
                    "id": ids,
                    **extraction_metrics(z[key + "_extract"], targets),
                }
            return answer

        base = stage("base")
        records, cross = {}, {}
        for seed in SEEDS:
            note = meta[str(seed)]
            check_probe(note["probe"])
            records[seed] = {
                "init_sha256": note["init_sha256"],
                "train": note["train"],
                "probe": note["probe"],
                "step160": stage(f"{seed}_step160"),
                "branches": {
                    b: {"train": note[b], **stage(f"{seed}_{b}", b == "joint")} for b in BRANCHES
                },
            }
            cross[str(seed)] = {
                arm: inference_metrics(rows, z[f"{seed}_cross_{arm}"]) for arm in ARMS
            }
    return base, records, cross


def pack_cell(src, dst):
    dst.mkdir(parents=True, exist_ok=False)
    with gzip.open(src / "data.json.gz", "rt") as f:
        inputs = json.load(f)
    samples = {key: inputs[key] for key in ("test_base", "extraction")}
    (dst / "data.json.gz").write_bytes(gzip.compress(json.dumps(samples).encode(), mtime=0))
    arrays = {}

    def store(key, p):
        prob = np.asarray(p, dtype=np.float64)
        lp = np.log(prob).astype(np.float32)
        np.testing.assert_allclose(np.exp(lp.astype(float)), prob, rtol=1e-14, atol=0)
        arrays[key] = lp

    def inference(key, predictions):
        store(key, np.stack([predictions["probs_" + v] for v in ("a", "b", "cf")], axis=1))

    def stage(key, scores):
        inference(key, scores["inference"])
        if "extraction" in scores:
            store(key + "_extract", scores["extraction"]["probs"])

    def schedule(trace):
        return {k: trace[k] for k in ("schedule_sha256", "input_tokens")}

    stage("base", json.loads((src / "base.json").read_text()))
    cross = json.loads((src / "cross.json").read_text())
    meta = {}
    for seed in SEEDS:
        row = json.loads((src / f"{seed}.json").read_text())
        stage(f"{seed}_step160", row["step160"])
        meta[seed] = {
            "probe": row["probe"],
            "init_sha256": row["init_sha256"],
            "train": schedule(row["train"]),
        }
        for branch in BRANCHES:
            endpoint = row["branches"][branch]
            stage(f"{seed}_{branch}", endpoint)
            meta[seed][branch] = schedule(endpoint["train"])
        for arm in ARMS:
            inference(f"{seed}_cross_{arm}", cross[str(seed)][arm])
    np.savez_compressed(dst / "scores.npz", **arrays)
    (dst / "training.json").write_text(json.dumps(meta, indent=2) + "\n")


def pack(source, destination):
    destination.mkdir(parents=True, exist_ok=False)
    audit = json.loads((source / "data-verification.json").read_text())
    field = "fresh_base_overlap_with_historical_test"
    overlaps = {model: {field: audit["models"][model][field]} for model in MODELS}
    (destination / "data-verification.json").write_text(
        json.dumps({"models": overlaps}, indent=2) + "\n"
    )
    for model in MODELS:
        for arm in ARMS:
            pack_cell(source / model / arm, destination / model / arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="completed template-controls-v1 run")
    parser.add_argument("destination", type=Path, help="new archive directory")
    args = parser.parse_args()
    pack(args.source, args.destination)
