"""Score frozen v1 adapters on fresh latent draws under old and previously unused wording."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .public_data import DOMAINS, NAMES, get_tokenizer
from .public_model import Adapter, Denoiser, digest
from .template_controls_data import _one_token, _prototype
from .template_controls_run import atomic_json
from .template_width_data import ARMS, NEW, SEEDS, prompt, records, values

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/template-width-v2"
REPORT = ROOT / "reports/template-width-v2"
V1 = ROOT / "results/template-controls-v1"
MODELS = ("mdlm", "diffugpt")


class Renderer:
    def __init__(self, tk, mask):
        self.tk, self.mask = tk, mask
        self.names = {n: _one_token(tk, n) for n in NAMES}
        self.candidates = [tuple(_one_token(tk, w) for w in vs) for _, vs in DOMAINS]

        self._prototypes = {}

    def prototype(self, text, domain):
        key = text, domain
        if key not in self._prototypes:
            self._prototypes[key] = _prototype(self.tk, text, domain)
        return self._prototypes[key]

    def inputs(self, text, r, shift, extraction=False):
        ref, pos = self.prototype(text, r["domain"])
        x = ref.copy()
        ids = self.candidates[r["domain"]]
        names = [self.names[n] for n in r["names"]]
        role = r["designated"]
        physical = [r["d"], r["d"]]
        physical[role] = r["e"]
        x[pos["a"]], x[pos["b"]] = names
        x[pos["r"]] = ids[(physical[0] + shift) % 4]
        x[pos["s"]] = ids[(physical[1] + shift) % 4]
        x[pos["y"]] = self.mask
        if extraction:
            assert physical[0] != physical[1]
            x[pos["q"]] = names[0]
            other = x.copy()
            other[pos["q"]] = names[1]
            return [x, other], pos["y"]
        x[pos["p"]] = ids[(r["s"] + shift) % 4]
        x[pos["q"]] = names[role]
        slots = [pos["r"], pos["s"]]
        a, b = x.copy(), x.copy()
        a[slots[1 - role]] = self.mask
        b[slots[role]] = self.mask
        cf = a.copy()
        cf[pos["q"]] = names[1 - role]
        return [a, b, cf], pos["y"]

    def verify(self, text, r, shift, extraction):
        seqs, target = self.inputs(text, r, shift, extraction)
        # Compare slot substitution with independent full-string encoding. Obtain mask
        # locations by changing one value at a time rather than using prototype offsets.
        for view, seq in enumerate(seqs):
            fields, _ = values(r, shift, flip=(view == 2))
            if extraction:
                fields["q"] = r["names"][view]

            def encode(f):
                return [50256] + self.tk.encode(text.format(**f), add_special_tokens=False).ids

            full = encode(fields)
            active = ["y"]
            if not extraction:
                phys = r["designated"] if view == 1 else 1 - r["designated"]
                active.append(("r", "s")[phys])
            encoded = full.copy()
            for slot in active:
                altered = fields.copy()
                vs = DOMAINS[r["domain"]][1]
                altered[slot] = " " + vs[(vs.index(fields[slot].strip()) + 1) % 4]
                alt = encode(altered)
                diffs = [i for i, (a, b) in enumerate(zip(full, alt, strict=True)) if a != b]
                assert len(diffs) == 1
                if slot == "y":
                    assert diffs[0] == target
                encoded[diffs[0]] = self.mask
            assert encoded == seq and seq.count(self.mask) == len(active)
        assert sum(a != b for a, b in zip(seqs[0], seqs[-1], strict=True)) == 1


@torch.inference_mode()
def score(net, ads, renderer, rows, text, extraction):
    ix = {}
    unique = []
    take = []
    for r in rows:
        for shift in range(1 if extraction else 4):
            seqs, pos = renderer.inputs(text, r, shift, extraction)
            for seq in seqs:
                key = (r["domain"], pos, tuple(seq))
                uid = ix.get(key)
                if uid is None:
                    uid = len(unique)
                    ix[key] = uid
                    unique.append(key)
                take.append(uid)
    buckets = defaultdict(list)
    for i, (domain, pos, seq) in enumerate(unique):
        buckets[(domain, pos, len(seq))].append(i)
    pred = np.empty((len(unique), len(ads), 4), np.float32)
    for (domain, pos, _length), bucket in buckets.items():
        for start in range(0, len(bucket), 64):
            batch = bucket[start : start + 64]
            x = torch.tensor([unique[i][2] for i in batch], device=net.device)
            c = torch.tensor(renderer.candidates[domain], device=net.device).expand(len(batch), -1)
            h = net.hidden(x, stop=11)
            logits = [
                net.decode(net.block(h, 11, adapter=ad)[:, pos - int(not net.md)], c) for ad in ads
            ]
            pred[batch] = torch.stack(logits, dim=1).log_softmax(-1).cpu().numpy()
    assert np.isfinite(pred).all() and np.abs(np.exp(pred).sum(-1) - 1).max() < 1e-5
    shape = (len(rows), 1 if extraction else 4, 2 if extraction else 3, len(ads), 4)
    return pred[take].reshape(shape), len(unique)


def put_npz(path, **kw):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **kw)
    tmp.replace(path)


def families(panel):
    return (2, 3) if panel == "old" else range(len(NEW))


def get_jobs(natural, extract):
    for panel in ("old", "new"):
        key = "template" if panel == "old" else "new_family"
        for family in families(panel):
            for arm in (*ARMS, "extract"):
                is_extract = arm == "extract"
                source = extract if is_extract else natural
                idx = np.array([i for i, r in enumerate(source) if r[key] == family], np.int32)
                yield panel, family, arm, is_extract, idx, [source[i] for i in idx]


def check_data(natural, extract, renderer):
    assert len({r["id"] for r in natural}) == len(natural) == 4800
    assert len({r["id"] for r in extract}) == len(extract) == 1536
    assert {r["id"] for r in natural}.isdisjoint(r["id"] for r in extract)
    nconf = sum(r["s"] != r["e"] for r in natural)
    assert nconf >= 1200, "Add fixed independent conflict-only supplement before scoring"
    for panel, fam, arm, ex, _, rows in get_jobs(natural, extract):
        text = prompt(panel, arm, fam, ex)
        seen = set()
        for r in rows:
            key = r["domain"], r["designated"], r["s"] != r["e"]
            if key not in seen:
                for shift in range(1 if ex else 4):
                    renderer.verify(text, r, shift, ex)
                seen.add(key)
        assert len({r["domain"] for r in rows}) == 3
    return nconf


def assets_and_adapters(model):
    weights = ROOT / "results/pretrained-assets" / model / "model.safetensors"
    paths = [V1 / model / arm / f"{seed}-joint.pt" for arm in ARMS for seed in SEEDS]
    return weights, paths


def run(smoke=False, device="mps"):
    import fcntl

    out = OUT.parent / "template-width-smoke-v2" if smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for model in MODELS:
        weights, paths = assets_and_adapters(model)
        baseline = json.loads((ROOT / f"results/round3-{model}/model.json").read_text())
        assert digest(weights) == baseline["weight_sha256"]
        tokenfile = weights.parent / "tokenizer.json"
        assert digest(tokenfile) == baseline["tokenizer_sha256"]
        artifacts.update(
            {str(p.relative_to(ROOT)): digest(p) for p in [tokenfile, weights, *paths]}
        )
    mainfiles = [
        Path(__file__),
        Path(__file__).with_name("template_width_data.py"),
        REPORT / "PROTOCOL.md",
        *[
            Path(__file__).with_name(n + ".py")
            for n in ("public_model", "public_data", "template_controls_data", "text_data")
        ],
    ]
    manifest = {
        "files": {str(p.relative_to(ROOT)): digest(p) for p in mainfiles},
        "weights": artifacts,
        "torch": str(torch.__version__),
        "smoke": smoke,
        "device": device,
    }
    with (out / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock = out / "locked.json"
        if lock.exists() and json.loads(lock.read_text()) != manifest:
            raise RuntimeError("Different study already exists at this output path")
        atomic_json(lock, manifest)
        for model in MODELS:
            tk, mask = get_tokenizer(ROOT / "results/pretrained-assets", model)
            renderer = Renderer(tk, mask)
            natural, extract = records(tk, mask)
            incoming = {"natural": natural, "extraction": extract}
            if (out / "records.json").exists():
                assert incoming == json.loads((out / "records.json").read_text())
            else:
                atomic_json(out / "records.json", incoming)
            conflict = check_data(natural, extract, renderer)
            print(
                model,
                "input audit passed;",
                len(natural),
                "natural records;",
                conflict,
                "discordant",
                flush=True,
            )
            weights, paths = assets_and_adapters(model)
            net = Denoiser(model, weights, device)
            adapters = []
            for path in paths:
                ad = Adapter().to(device)
                ad.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
                adapters.append(ad.eval())
            folder = out / model
            folder.mkdir(exist_ok=True)
            for panel, fam, arm, ex, idx, rows in get_jobs(natural, extract):
                path = folder / f"{panel}-{fam}-{arm}.npz"
                if smoke:
                    idx, rows = idx[:3], rows[:3]
                if path.exists():
                    with np.load(path) as data:
                        assert np.array_equal(data["ids"], idx)
                    continue
                text = prompt(panel, arm, fam, ex)
                block = adapters if ex else adapters[3 * ARMS.index(arm) : 3 * ARMS.index(arm) + 3]
                lp, n = score(net, block, renderer, rows, text, ex)
                put_npz(path, ids=idx, lp=lp, unique=n)
                print(
                    model,
                    panel,
                    fam,
                    arm,
                    len(rows),
                    "records,",
                    n,
                    "unique forward inputs",
                    flush=True,
                )
            del net, adapters
            if device == "mps":
                torch.mps.empty_cache()
        atomic_json(
            out / "completed.json",
            {"input_manifest": digest(lock), "n_files": len(list(out.glob("*/*.npz")))},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.smoke, args.device)
