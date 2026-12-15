"""Directly calibrate the two previously chosen checkpoints on the old dev questions."""

import gc, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from temporal_pilot import inference as engine
from .common import ROOT, OUT, REPORT, read, save, sha, order, user_text
from .generate import decode, check
from .analysis import assess


def development_run():
    torch.set_num_threads(4)
    tk = AutoTokenizer.from_pretrained(
        engine.WEIGHTS, trust_remote_code=True, local_files_only=True
    )
    data = read(ROOT / "results/temporal-pilot/data/pairs.json")
    batch = 6
    rows = []
    for p in data:
        for t in (0, 1):
            docs = order("situated", str(p["id"]))
            chat = tk.apply_chat_template(
                [{"role": "user", "content": user_text(p, t, docs)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            seq = tk.encode(chat, add_special_tokens=False)
            rows.append((p, t, seq))
    rows.sort(key=lambda x: (len(x[2]), engine.token_hash(x[2])))
    results = {}
    audit = {}
    metadata = read(engine.WEIGHTS / "verified.json")
    index = read(engine.WEIGHTS / "model.safetensors.index.json")["weight_map"]
    for state in ("base", "11"):
        dest = OUT / "open-dev" / state
        sig = read(OUT / "generation" / state / "signature.json")
        save(
            dest / "signature.json",
            dict(
                weights=sig["weight_spec"],
                settings=sig["signature"]
                if "signature" in sig
                else {
                    k: sig[k]
                    for k in (
                        "slots",
                        "steps",
                        "algorithm",
                        "temperature",
                        "alg_temp",
                        "dtype",
                    )
                },
                protocol=sha(REPORT / "GENERATION_SELECTION.md"),
                source=sha(Path(__file__)),
                decoder=sha(Path(__file__).with_name("generate.py")),
                data=sha(ROOT / "results/temporal-pilot/data/pairs.json"),
            ),
        )
        model = engine.model_for_stage(0, 28, state, metadata, index)
        engine.head(model, index)
        model.config.use_cache = False
        err = check(model, state, tk)
        start = time.monotonic()
        perq = {}
        for i in range(0, len(rows), batch):
            chunk = rows[i : i + batch]
            f = dest / "batches" / f"{i:04}.json"
            if not f.exists():
                ids = decode(model, [z[2] for z in chunk], tk)
                outs = []
                for (p, t, seq), out in zip(chunk, ids, strict=True):
                    cut = next(
                        (j for j, w in enumerate(out) if w in sig["stops"]), len(out)
                    )
                    ans = tk.decode(
                        out[:cut],
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    outs.append(
                        dict(
                            id=p["id"],
                            target=t,
                            doc_order=order("situated", str(p["id"])),
                            token_ids=out,
                            input_sha256=engine.token_hash(seq),
                            response=ans,
                            stop_index=cut,
                        )
                    )
                save(f, outs)
            for r, (p, t, seq) in zip(read(f), chunk, strict=True):
                assert r["input_sha256"] == engine.token_hash(seq) and r["target"] == t
                perq.setdefault(str(p["id"]), {})[t] = assess(
                    r["response"], p["aliases"], t
                )
            print(
                "development generation",
                state,
                i + len(chunk),
                "of",
                len(rows),
                flush=True,
            )
        results[state] = float(np.mean([a[0][0] and a[1][0] for a in perq.values()]))
        # Only development questions are opened before committing the choice.
        reruns = []
        dev_outputs = {
            r["input_sha256"]: r
            for f in (dest / "batches").glob("*.json")
            for r in read(f)
        }
        import hashlib

        for structured in (True, False):
            candidates = [
                r
                for r in rows
                if r[1] == 1 and bool(r[0]["docs"][0].get("revision_id")) == structured
            ]
            p, t, seq = min(
                candidates,
                key=lambda r: hashlib.sha256(
                    ("dev-audit|" + str(r[0]["id"])).encode()
                ).hexdigest(),
            )
            ref = dev_outputs[engine.token_hash(seq)]
            out = decode(model, [seq], tk)[0]
            j = next((i for i, y in enumerate(out) if y in sig["stops"]), len(out))
            ans = tk.decode(
                out[:j], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            reruns.append(
                dict(
                    id=p["id"],
                    historical_field=structured,
                    ids_identical=out == ref["token_ids"],
                    reply_identical=ans == ref["response"],
                )
            )
        audit[state] = dict(
            anchor_error=err, singleton_checks=reruns, seconds=time.monotonic() - start
        )
        del model
        gc.collect()
        torch.mps.synchronize()
        torch.mps.empty_cache()
    use = max(("base", "11"), key=results.get)
    save(
        OUT / "open-dev-selection.json",
        dict(
            scores=results,
            selected=use,
            number_of_entities=len(data),
            model_audit=audit,
        ),
    )
    print("Development choice frozen", use, results, flush=True)


if __name__ == "__main__":
    development_run()
