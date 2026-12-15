"""Independently reconstruct inputs/outputs and spot-check native decoding without padding."""

import argparse, gc, hashlib
import torch
from transformers import AutoTokenizer
from temporal_pilot import inference as engine
from .common import OUT, PANELS, STATES, read, save, sha, pairs
from .generate import batch_inputs, decode


def main(replay):
    tk = AutoTokenizer.from_pretrained(
        engine.WEIGHTS, local_files_only=True, trust_remote_code=True
    )
    inputs = batch_inputs(tk)
    lookup = {
        (m["panel"], str(m["pair_id"]), m["condition"], m["target"]): (s, m)
        for s, m in inputs
    }
    audit = {"qwen": {}, "dream": {}}
    qhash = {}
    qpanels = {p: len(pairs(p)) for p in PANELS}
    for s in STATES:
        d = read(OUT / "qwen" / f"{s}.json")
        r = d["rows"]
        h = [x["input_sha256"] for x in r]
        assert all(
            sum(q["panel"] == p for q in r) == 12 * n for p, n in qpanels.items()
        )
        if s != "base":
            assert h == qhash["base"]
        qhash[s] = h
        audit["qwen"][s] = {
            "observations": len(r),
            "anchor_ce_max_abs_error": d["parity_error"],
            "adapter_step": d["signature"]["step"],
        }
    for state in ("base", "11"):
        dr = OUT / "generation" / state
        sig = read(dr / "signature.json")
        done = read(dr / "completed.json")
        assert done["signature_sha256"] == sha(dr / "signature.json")
        rows = {}
        for path in sorted((dr / "batches").glob("*.json")):
            for r in read(path):
                key = (r["panel"], str(r["pair_id"]), r["condition"], r["target"])
                seq, meta = lookup[key]
                assert (
                    key not in rows
                    and r["input_sha256"] == engine.token_hash(seq)
                    and r["length"] == len(seq)
                    and r["doc_order"] == meta["doc_order"]
                )
                ids = r["token_ids"]
                assert len(ids) == sig["slots"]
                j = next((i for i, v in enumerate(ids) if v in sig["stops"]), len(ids))
                assert r["stop_index"] == j and r["remaining_masks"] == ids.count(
                    engine.MASK
                )
                assert r["response"] == tk.decode(
                    ids[:j],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                assert r["raw_suffix"] == tk.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                rows[key] = r
        assert set(rows) == set(lookup)
        audit["dream"][state] = {
            "verified_outputs": len(rows),
            "summarized_training_step": sig["weight_spec"]["state"],
            "anchor_ce_max_abs_error": done["anchor_error"],
        }
        if replay:
            model = engine.model_for_stage(
                0,
                28,
                state,
                read(engine.WEIGHTS / "verified.json"),
                read(engine.WEIGHTS / "model.safetensors.index.json")["weight_map"],
            )
            engine.head(
                model,
                read(engine.WEIGHTS / "model.safetensors.index.json")["weight_map"],
            )
            model.config.use_cache = False
            checkpoints = []
            for p in PANELS:
                candidates = [
                    key for key in lookup if key[0] == p and key[2:] == ("both", 1)
                ]
                key = min(
                    candidates,
                    key=lambda x: hashlib.sha256(
                        ("audit|" + "|".join(map(str, x))).encode()
                    ).hexdigest(),
                )
                original = rows[key]
                ids = decode(model, [lookup[key][0]], tk)[0]
                j = next((i for i, v in enumerate(ids) if v in sig["stops"]), len(ids))
                reply = tk.decode(
                    ids[:j],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                checkpoints.append(
                    {
                        "item": key,
                        "all_16_ids_identical": ids == original["token_ids"],
                        "visible_reply_identical": reply == original["response"],
                        "individual_reply": reply,
                        "batched_reply": original["response"],
                    }
                )
            audit["dream"][state]["single_example_replays"] = checkpoints
            del model
            gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()
    save(OUT / ("audit-with-model.json" if replay else "audit.json"), audit)
    print(audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-replay", action="store_true")
    main(p.parse_args().model_replay)
