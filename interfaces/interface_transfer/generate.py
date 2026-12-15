"""Actual candidate-free short-answer decoding with Dream's upstream diffusion generator."""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from temporal_pilot import inference as engine
from .common import OUT, ROOT, REPORT, PANELS, read, save, sha, pairs, order, user_text

SLOTS = 16
STEPS = 8


def batch_inputs(tk):
    rows = []
    for panel in PANELS:
        for p in pairs(panel):
            for ans in p["answers"]:
                assert len(tk.encode(ans, add_special_tokens=False)) <= SLOTS
            joint = order(panel, str(p["id"]))
            for t in (0, 1):
                for cond, docs in (("single", (t,)), ("both", joint)):
                    msg = user_text(p, t, docs)
                    rendered = tk.apply_chat_template(
                        [{"role": "user", "content": msg}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    seq = tk.encode(rendered, add_special_tokens=False)
                    assert engine.MASK not in seq
                    meta = dict(
                        panel=panel,
                        pair_id=p["id"],
                        entity=p["cluster"],
                        target=t,
                        condition=cond,
                        doc_order=list(docs),
                        length=len(seq),
                        input_sha256=engine.token_hash(seq),
                    )
                    rows.append((seq, meta))
    return sorted(rows, key=lambda x: (len(x[0]), x[1]["input_sha256"]))


@torch.inference_mode()
def check(model, state, tk):
    # Full native resident forward, compared to prior archived scores from the streamed forward.
    tokens = {}
    anchors = engine.load_sentinel(tokens)
    saved = read(ROOT / f"results/semantic-followup/{state}/baseline.json")["0"]["A"][
        "rows"
    ]
    errors = []
    for h, index, candidates, label in anchors:
        ids = torch.tensor([tokens[h]], device="mps")
        hidden = model.model(
            ids, attention_mask="full", use_cache=False
        ).last_hidden_state
        y = model.lm_head(hidden[:, -2]).float()[0].cpu().double()
        errors.append(
            max(
                abs(float(y.logsumexp(0) - y[candidates[label]]) - saved["ce"][index]),
                abs(
                    float(y[candidates].logsumexp(0) - y[candidates[label]])
                    - saved["candidate_ce"][index]
                ),
            )
        )
    if max(errors) > 0.0005:
        raise RuntimeError(f"Engineering parity failed {errors}")
    # A single new slot, one step and no padding must select the same vocabulary word as the
    # shifted native mask-site readout. This checks the real generation entry point.
    text = tk.apply_chat_template(
        [{"role": "user", "content": "Complete the phrase: one plus one is"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt = torch.tensor([tk.encode(text, add_special_tokens=False)], device="mps")
    inp = torch.cat([prompt, torch.full((1, 1), engine.MASK, device="mps")], dim=1)
    gold = (
        model.lm_head(
            model.model(inp, attention_mask="full", use_cache=False).last_hidden_state[
                :, -2
            ]
        )
        .argmax()
        .item()
    )
    output = model.diffusion_generate(
        prompt,
        max_new_tokens=1,
        steps=1,
        alg="maskgit_plus",
        temperature=0.0,
        alg_temp=0.0,
        mask_token_id=engine.MASK,
        return_dict_in_generate=False,
    )
    assert output[0, -1].item() == gold
    return max(errors)


@torch.inference_mode()
def decode(model, seqs, tk):
    width = max(map(len, seqs))
    ids = torch.tensor(
        [[tk.pad_token_id] * (width - len(v)) + v for v in seqs], device="mps"
    )
    attention = torch.tensor(
        [[0] * (width - len(v)) + [1] * len(v) for v in seqs], device="mps"
    )
    output = model.diffusion_generate(
        ids,
        attention_mask=attention,
        max_new_tokens=SLOTS,
        steps=STEPS,
        alg="maskgit_plus",
        temperature=0.0,
        alg_temp=0.0,
        top_k=None,
        top_p=None,
        mask_token_id=engine.MASK,
        return_dict_in_generate=False,
    )
    assert torch.equal(output[:, :width], ids) and output.shape[1] == width + SLOTS
    return output[:, width:].cpu().tolist()


def run(state, batch):
    tk = AutoTokenizer.from_pretrained(
        engine.WEIGHTS, local_files_only=True, trust_remote_code=True
    )
    modelinfo = read(engine.WEIGHTS / "verified.json")
    index = read(engine.WEIGHTS / "model.safetensors.index.json")["weight_map"]
    for name, item in modelinfo["files"].items():
        assert sha(engine.WEIGHTS / name) == item["sha256"]
    samples = batch_inputs(tk)
    dest = OUT / "generation" / state
    sig = dict(
        state=state,
        weight_spec=engine.model_signature(state),
        generation_source_sha256=sha(engine.WEIGHTS / "generation_utils.py"),
        model_source_sha256=sha(engine.WEIGHTS / "modeling_dream.py"),
        protocol=sha(REPORT / "PROTOCOL.md"),
        inputs=[
            sha(ROOT / "results/temporal-confirm" / p / "pairs.json") for p in PANELS
        ],
        method=sha(Path(__file__)),
        prompt_method=sha(Path(__file__).with_name("common.py")),
        slots=SLOTS,
        steps=STEPS,
        batch=batch,
        algorithm="maskgit_plus",
        temperature=0,
        alg_temp=0,
        dtype="float32",
        torch=str(torch.__version__),
        stops=sorted({tk.eos_token_id, tk.convert_tokens_to_ids("<|im_end|>")}),
    )
    save(dest / "signature.json", sig)
    if (dest / "completed.json").exists():
        return
    start = time.monotonic()
    model = engine.model_for_stage(0, 28, state, modelinfo, index)
    engine.head(model, index)
    model.config.use_cache = False
    err = check(model, state, tk)
    print(state, "anchor and native generation parity OK", err, flush=True)
    maxmem = 0
    for i in range(0, len(samples), batch):
        group = samples[i : i + batch]
        fn = dest / "batches" / f"{i:04}.json"
        if fn.exists():
            assert [r["input_sha256"] for r in read(fn)] == [
                r["input_sha256"] for _, r in group
            ]
            continue
        idslist = decode(model, [seq for seq, _ in group], tk)
        output = []
        for (_, meta), ids in zip(group, idslist, strict=True):
            cut = next((j for j, v in enumerate(ids) if v in sig["stops"]), len(ids))
            response = tk.decode(
                ids[:cut], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            output.append(
                dict(
                    **meta,
                    token_ids=ids,
                    raw_suffix=tk.decode(
                        ids,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    ),
                    response=response,
                    stop_index=cut,
                    remaining_masks=ids.count(engine.MASK),
                )
            )
        save(fn, output)
        maxmem = max(maxmem, torch.mps.driver_allocated_memory())
        if i == 0 or (i // batch) % 4 == 0:
            print(
                state,
                "sequences",
                i + len(group),
                "of",
                len(samples),
                "seconds",
                round(time.monotonic() - start, 1),
                "MPS driver GiB",
                round(maxmem / 2**30, 1),
                flush=True,
            )
    save(
        dest / "completed.json",
        dict(
            state=state,
            records=len(samples),
            signature_sha256=sha(dest / "signature.json"),
            anchor_error=err,
            seconds_this_invocation=time.monotonic() - start,
            max_sampled_driver_bytes=maxmem,
        ),
    )
    del model
    gc.collect()
    torch.mps.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=6)
    args = p.parse_args()
    torch.set_num_threads(4)
    for s in ("base", "11"):
        run(s, args.batch)
