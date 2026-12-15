"""Investigate the failed first-token readout using validation questions only."""

import importlib.util
import subprocess

import torch

from mask_conflict.fetch_assets import checksum

from .evaluate import evaluate
from .runtime import masked_view, save

GENERATOR_URL = (
    "https://raw.githubusercontent.com/ML-GSAI/LLaDA/"
    "9182493720ed723ef8031210d85959364e51cbe0/generate.py"
)
GENERATOR_SHA256 = "d4d2d3c015511e63fe9237cd3197346148fb0c795b6c89e0b5ef4846be25252e"


def official_sampler(directory):
    path = directory / "generate.py"
    if not path.exists():
        tmp = path.with_suffix(".download")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", GENERATOR_URL, "-o", str(tmp)], check=True
        )
        if checksum(tmp) != GENERATOR_SHA256:
            raise ValueError("Unexpected upstream iLLaDA generator")
        tmp.replace(path)
    if checksum(path) != GENERATOR_SHA256:
        raise ValueError("Unexpected upstream iLLaDA generator")
    spec = importlib.util.spec_from_file_location("illada_generation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate


@torch.no_grad()
def format_audit(model, tokenizer, rows, run):
    generate = official_sampler(run)
    sample = [
        row for label in (0, 1) for row in [r for r in rows if r["label"] == label][:4]
    ]
    generations = []
    for row in sample:
        prompt = torch.tensor(
            [masked_view(row, 0, "full", 5)[:-1]], device=model.device
        )
        output = generate(
            model,
            prompt,
            steps=32,
            gen_length=128,
            block_length=128,
            temperature=0.0,
            mask_id=5,
        )
        text = tokenizer.decode(
            output[0, prompt.size(1) :].tolist(), skip_special_tokens=False
        )
        generations.append({"id": row["id"], "label": row["label"], "text": text})
    save(run / "format-diagnostic.json", {"generations": generations})

    # Apply the same empty reasoning prefix to both wordings on the entire validation split.
    prefix = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    for row in rows:
        for variant in row["variants"]:
            variant["clean"][-1:-1] = prefix
            variant["answer"] = len(variant["clean"]) - 1
    save(run / "readout-audit-val.json", evaluate(model, tokenizer, rows))
