"""Native same-site Qwen verification and blinded second-family forward evaluation."""

import hashlib, json, time
from pathlib import Path
import torch
from mask_conflict.hardware_preflight import AllLayerAdapters
from mask_conflict.qwen_mdlm import get_qwen_tokens, REV
from mask_conflict.local_data import eval_input
from .common import OUT, ROOT, PANELS, STATES, REPORT, read, sha, save, pairs, user_text

TRAIN = ROOT / "results/local-validation/qwen06-v2"
ASSETS = ROOT / "results/pretrained-assets"


def tokhash(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


@torch.inference_mode()
def logits(net, sequences):
    lens = torch.tensor([len(s) for s in sequences], device=net.device)
    n = max(map(len, sequences))
    x = torch.tensor(
        [s + [net.pad_id] * (n - len(s)) for s in sequences], device=net.device
    )
    h = net.hidden(x, lens)
    return net.decode(h[torch.arange(len(x), device=net.device), lens - 1]).float()


def sentinel(net, state, mask):
    idx = (0, 1, 96, 97)
    data = read(TRAIN / "data.json")["test"]
    rec = read(
        TRAIN
        / (
            "baseline-test.json"
            if state == "base"
            else f"random-{state}/test-final.json"
        )
    )["0"]["A"]["rows"]
    y = logits(net, [eval_input(data[j], 0, "A", mask) for j in idx]).cpu().double()
    errs = []
    for k, j in enumerate(idx):
        r = data[j]
        cls = r["label"]
        c = r["candidates"]
        truth = c[cls]
        errs.append(
            [
                abs(float(y[k].logsumexp(0) - y[k, truth]) - rec["ce"][j]),
                abs(float(y[k, c].logsumexp(0) - y[k, truth]) - rec["candidate_ce"][j]),
            ]
        )
    maximum = max(max(e) for e in errs)
    if maximum > 0.001:
        raise ValueError(f"{state} historical score mismatch: {errs}")
    return maximum


def build(tk, mask):
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    letters = [enc(" " + s)[0] for s in ("A", "B")]
    assert [enc(" A"), enc(" B")] == [[letters[0]], [letters[1]]]
    rows = []
    for panel in PANELS:
        for p in pairs(panel):
            for t in (0, 1):
                for c, orders in [("single", [(t,)]), ("both", [(0, 1), (1, 0)])]:
                    for ds in orders:
                        for opts in ((0, 1), (1, 0)):
                            prompt = (
                                "<|im_start|>user\n"
                                + user_text(p, t, ds, opts)
                                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
                            )
                            prefix = enc(prompt)
                            assert mask not in prefix and all(
                                enc(prompt + " " + word) == prefix + [i]
                                for word, i in zip(("A", "B"), letters)
                            )
                            tokens = prefix + [mask]
                            r = dict(
                                panel=panel,
                                pair_id=p["id"],
                                cluster=p["cluster"],
                                condition=c,
                                target_date_index=t,
                                doc_order=ds,
                                option_order=opts,
                                input_sha256=tokhash(tokens),
                            )
                            rows.append((tokens, r))
    return rows, letters


def main():
    torch.set_num_threads(4)
    weights = ASSETS / "qwen/model.safetensors"
    info = read(TRAIN / "data-info.json")["files_sha256"]
    assert all(
        sha(ASSETS / f) == info[f]
        for f in ("qwen/model.safetensors", "qwen/tokenizer.json")
    )
    net = AllLayerAdapters(weights, "mps")
    tk, mask = get_qwen_tokens(ASSETS)
    samples, letters = build(tk, mask)
    samples.sort(key=lambda v: (len(v[0]), v[1]["input_sha256"]))
    for state in STATES:
        stamp = time.monotonic()
        target = OUT / "qwen" / f"{state}.json"
        sig = {
            "state": state,
            "protocol": sha(REPORT / "PROTOCOL.md"),
            "base_revision": REV,
            "base_sha256": info["qwen/model.safetensors"],
            "runner": sha(Path(__file__)),
            "prompts": sha(Path(__file__).with_name("common.py")),
            "letters": letters,
            "dtype": "float32",
            "step": 0,
            "panels": {
                p: sha(ROOT / "results/temporal-confirm" / p / "pairs.json")
                for p in PANELS
            },
        }
        if state != "base":
            path = TRAIN / f"random-{state}/latest.pt"
            ck = torch.load(path, map_location="cpu", weights_only=True)
            assert ck["step"] == 160
            net.adapters.load_state_dict(ck["adapter"])
            sig.update(step=160, adapter_sha256=sha(path))
        if target.exists():
            assert read(target)["signature"] == sig
            continue
        err = sentinel(net, state, mask)
        results = []
        peak = 0
        print("parity", state, err, flush=True)
        for lo in range(0, len(samples), 12):
            group = samples[lo : lo + 12]
            y = logits(net, [v[0] for v in group])
            z = y.logsumexp(-1).cpu().tolist()
            top = y.argmax(-1).cpu().tolist()
            ab = y[:, letters]
            probs = ab.softmax(-1).cpu().tolist()
            masses = (ab.logsumexp(-1) - y.logsumexp(-1)).exp().cpu().tolist()
            ab = ab.cpu().tolist()
            for j, (_, r) in enumerate(group):
                a = r["option_order"].index(r["target_date_index"])
                import math

                la, lb = ab[j]
                pa = math.exp(la - (max(la, lb) + math.log1p(math.exp(-abs(la - lb)))))
                results.append(
                    dict(
                        **r,
                        logits=ab[j],
                        top1_id=top[j],
                        log_z_full=z[j],
                        p_correct=pa if a == 0 else 1 - pa,
                        option_mass=masses[j],
                    )
                )
            peak = max(peak, torch.mps.driver_allocated_memory())
        save(
            target,
            dict(
                signature=sig,
                parity_error=err,
                seconds=time.monotonic() - stamp,
                driver_bytes_sampled=peak,
                rows=results,
            ),
        )
        print(
            "finished",
            state,
            len(results),
            round(time.monotonic() - stamp, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
