"""Score two planned conditions with the development implementation and fixed anchors."""

import argparse, os, tempfile, time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from temporal_pilot import inference as engine
from .common import OUT, ROOT, REPORT, STATES, read, sha, save


def evaluate(panel):
    directory = OUT / panel
    path = directory / "pairs.json"
    frozen = read(directory / "freeze.json")
    assert sha(path) == frozen["pairs_sha256"]
    torch.set_num_threads(4)
    tk = AutoTokenizer.from_pretrained(
        engine.WEIGHTS, trust_remote_code=True, local_files_only=True
    )
    for name, spec in read(engine.WEIGHTS / "verified.json")["files"].items():
        assert engine.file_hash(engine.WEIGHTS / name) == spec["sha256"]
    rows, all_tokens, letters = engine.make_inputs(read(path), tk)
    rows = [r for r in rows if r["condition"] in ("single", "both")]
    inputs = {r["input_sha256"]: all_tokens[r["input_sha256"]] for r in rows}
    sentinels = engine.load_sentinel(inputs)
    for state in STATES:
        sig = {
            "panel": panel,
            "protocol": sha(REPORT / "PROTOCOL.md"),
            "selector": sha(OUT / "dev-selectors.json"),
            "analysis": sha(Path(__file__).with_name("analysis.py")),
            "pairs_sha256": sha(path),
            "inference_code": [sha(Path(__file__)), sha(Path(engine.__file__))],
            "weights": engine.model_signature(state),
            "letters": letters,
        }
        target = directory / "scores" / f"{state}.json"
        if target.exists():
            if read(target)["signature"] != sig:
                raise FileExistsError(target)
            continue
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="dream-confirm-") as scratch:
            scores, diag = engine.forward(
                state, inputs, letters, sentinels, 6, Path(scratch)
            )
        assert (
            diag["sentinel_max_abs_error"]["ce"] < 0.0005
            and diag["sentinel_max_abs_error"]["candidate_ce"] < 0.0001
        )
        result = [
            engine.summarize_row(r, scores[r["input_sha256"]], letters) for r in rows
        ]
        save(
            target,
            dict(
                signature=sig,
                diagnostics=diag,
                seconds=time.monotonic() - start,
                rows=result,
            ),
        )
        print(
            "COMPLETE",
            panel,
            state,
            round(time.monotonic() - start, 1),
            len(inputs),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=("templama", "situated"))
    evaluate(p.parse_args().panel)
