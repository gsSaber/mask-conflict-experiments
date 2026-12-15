"""Equal-budget source-attribution training on frozen public denoisers."""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fetch_assets import ASSETS as PINNED, checksum
from .mixture_prediction import atomic_save
from .public_data import get_tokenizer
from .public_model import Adapter, Denoiser
from .qwen_mdlm import QwenMDLM, get_qwen_tokens
from .source_policy_data import ASSETS, OUT, ROOT, examples

POLICIES = {"ordinary": (2,3), "order": (4,5), "source": (6,7)}
SEEDS = (11,22,33)
STATES = (0,64,192)


class QwenWithAdapters(QwenMDLM):
    """Reuse the checkpoint's native forward, adding LoRA only inside the last block."""
    active = None

    def linear(self, x, name):
        value = super().linear(x, name)
        if self.active is not None and name in self.proj_names:
            value = value + 2 * self.active[self.proj_names[name]](x)
        return value

    def block(self, x, i, adapter=None, mask=None):
        assert self.active is None
        if adapter is not None:
            assert i == self.cache_layers
        self.active = adapter
        try:
            return super().block(x, i, mask=mask)
        finally:
            self.active = None

    def adapter(self):
        layers = nn.ModuleDict()
        self.proj_names = {}
        for key in self.probe_keys:
            name = key.removesuffix(".weight")
            short = name.split(".")[-1]
            output, inputs = self.w[key].shape
            down, up = nn.Linear(inputs,8,bias=False), nn.Linear(8,output,bias=False)
            nn.init.kaiming_uniform_(down.weight,a=math.sqrt(5))
            nn.init.zeros_(up.weight)
            layers[short] = nn.Sequential(down,up)
            self.proj_names[name] = short
        return layers


class Bank:
    def __init__(self, net, rows, split, tokenizer, mask, bos, choices):
        self.net = net
        seqs, labels, lengths = [], [], []
        for row in rows:
            start = len(seqs)
            for prompt, y in examples(row, split):
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                assert mask not in ids
                seqs.append([bos, *ids, mask])
                labels.append(y)
            group = seqs[start:]
            self.stride = len(group)
            lengths.append([len(x) for x in group])
            if split=="train":
                assert lengths[-1][2:4] == lengths[-1][4:6] == lengths[-1][6:8]
                assert labels[start+2:start+4] == labels[start+4:start+6] == [1,0]
                assert labels[start+6:start+8] == ([1,0] if row["agree"] else [0,1])
        self.lengths = np.asarray(lengths)
        self.n = len(rows)
        self.device = net.device
        self.y = torch.tensor(labels,device=self.device)
        self.lens = torch.tensor(self.lengths.flatten(),device=self.device)
        width = int(self.lengths.max())
        self.choices = torch.tensor(choices,device=self.device)
        self.h = torch.empty((len(seqs),width,net.width),device=self.device)
        layers = getattr(net, "cache_layers",11)
        with torch.no_grad():
            for lo in range(0,len(seqs),16):
                group = seqs[lo:lo+16]
                x = torch.tensor([s+[bos]*(width-len(s)) for s in group],device=self.device)
                lens = self.lens[lo:lo+len(group)]
                h = net.hidden(x,lens,stop=layers)
                self.h[lo:lo+len(group)].copy_(h)
                if lo==0:
                    idx = lens-1-int(not net.md)
                    choices = self.choices.expand(len(lens),-1)
                    full = net.decode(net.hidden(x,lens)[torch.arange(len(lens),device=self.device),idx], choices)
                    cached = net.suffix(h,lens,idx,None,choices)
                    torch.testing.assert_close(cached,full,rtol=2e-4,atol=3e-4)

    def logits(self, indices, adapter):
        lens = self.lens[indices]
        idx = lens - 1 - int(not self.net.md)
        return self.net.suffix(self.h[indices],lens,idx,adapter,self.choices.expand(len(lens),-1))

    @torch.no_grad()
    def predict(self, adapter):
        positive = []
        for lo in range(0,len(self.y),32):
            subset = slice(lo,min(lo+32,len(self.y)))
            positive.append(self.logits(subset,adapter).float().softmax(-1)[:,1].cpu())
        return torch.cat(positive).reshape(self.n,self.stride).tolist()


def schedule(bank, seed, steps):
    return np.random.default_rng(seed).integers(bank.n,size=(steps,4))


def fit(adapter, bank, documents, offset, opt=None):
    opt = opt or torch.optim.AdamW(adapter.parameters(),lr=.001,weight_decay=0.)
    columns = np.array([0,1,*offset])
    budget = 0
    for chosen in documents:
        ids = (chosen[:,None] * bank.stride + columns).ravel()
        budget += int(bank.lengths[chosen[:,None],columns].sum())
        ids = torch.as_tensor(ids,device=bank.device)
        opt.zero_grad(set_to_none=True)
        objective = F.cross_entropy(bank.logits(ids,adapter),bank.y[ids])
        if not torch.isfinite(objective):
            raise FloatingPointError("non-finite adaptation loss")
        objective.backward()
        opt.step()
    return budget


def fingerprint():
    h=hashlib.sha256()
    for path in [ROOT/"reports/source-policy/PROTOCOL.md",ROOT/"reports/source-policy/DATA_CORRECTION.md",OUT/"data.json",Path(__file__),
                 *(Path(__file__).with_name(f) for f in ("source_policy_data.py","public_model.py","qwen_mdlm.py","public_data.py"))]:
        h.update(path.read_bytes())
    return h.hexdigest()


def run(kind, device):
    start=time.monotonic()
    dest=OUT/kind
    dest.mkdir(exist_ok=True)
    sign=fingerprint()
    path=ASSETS/kind/"model.safetensors"
    for rel,_,expected in PINNED:
        if rel in (f"{kind}/model.safetensors",f"{kind}/tokenizer.json"):
            assert checksum(ASSETS/rel)==expected
    if kind=="qwen":
        tokenizer,mask=get_qwen_tokens(ASSETS)
        net=QwenWithAdapters(path,device)
        bos=151643
    else:
        tokenizer,mask=get_tokenizer(ASSETS,kind)
        net=Denoiser(kind,path,device)
        bos=50256
    options=[tokenizer.encode(" "+s,add_special_tokens=False).ids for s in ("no","yes")]
    assert all(len(v)==1 for v in options)
    rows=json.loads((OUT/"data.json").read_text())
    banks={}
    for split, records in rows.items():
        banks[split]=Bank(net,records,split,tokenizer,mask,bos,[v[0] for v in options])
        print(kind,"cached",split,"width",banks[split].h.shape[1],round(time.monotonic()-start,1),flush=True)
    source_hash=checksum(path)
    for seed in SEEDS:
        torch.manual_seed(seed)
        adapter=(net.adapter() if kind=="qwen" else Adapter()).to(device)
        test_ids=torch.arange(4,device=device)
        with torch.no_grad():
            torch.testing.assert_close(banks["warm"].logits(test_ids,adapter),banks["warm"].logits(test_ids,None))
        warm=schedule(banks["warm"],48000+seed,192)
        continuation=schedule(banks["train"],59000+seed,64)
        opt=torch.optim.AdamW(adapter.parameters(),lr=.001,weight_decay=0.)
        previous=0
        for state in STATES:
            if state:
                fit(adapter,banks["warm"],warm[previous:state],POLICIES["ordinary"],opt)
            previous=state
            output=dest/f"seed-{seed}-state-{state}.json"
            if output.exists():
                if json.loads(output.read_text())["fingerprint"]!=sign:
                    raise RuntimeError(f"Stale result {output}")
                continue
            rec={"seed":seed,"warm_steps":state,"fingerprint":sign,"model_hash":source_hash,
                 "torch":str(torch.__version__),"device":device,"diagnostic":banks["diagnostic"].predict(adapter),
                 "initial_test":banks["test"].predict(adapter),"policies":{}}
            for policy,offset in POLICIES.items():
                branch=copy.deepcopy(adapter)
                budget=fit(branch,banks["train"],continuation,offset)
                rec["policies"][policy]={"input_tokens":budget,"examples":1024,"steps":64,
                    "test":banks["test"].predict(branch)}
            assert len({r["input_tokens"] for r in rec["policies"].values()})==1
            atomic_save(output,rec)
            print(kind,"completed",seed,state,round(time.monotonic()-start,1),flush=True)
    atomic_save(dest/"completed.json",{"seconds":time.monotonic()-start,"fingerprint":sign,
                 "peak_or_end_driver_allocated_bytes":torch.mps.driver_allocated_memory() if device=="mps" else None})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("mdlm","diffugpt","qwen"))
    p.add_argument("--device",choices=("mps","cpu","cuda"),default="mps")
    a=p.parse_args()
    torch.set_num_threads(4)
    run(a.kind,a.device)
