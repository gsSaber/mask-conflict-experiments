"""Pinned iLLaDA all-layer LoRA capacity check, not an efficacy experiment.

--tiny tests the real architecture on CPU with random small weights. Real 8B
CUDA performance is only measured when explicitly run without --tiny.
"""
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/'cloud/illada-reference'
META=json.loads((REFERENCE/'metadata.json').read_text())


class LoRA(nn.Module):
    def __init__(self,base,rank=8,alpha=16):
        super().__init__()
        self.base=base
        self.a=nn.Linear(base.in_features,rank,bias=False,device=base.weight.device,dtype=torch.float32)
        self.b=nn.Linear(rank,base.out_features,bias=False,device=base.weight.device,dtype=torch.float32)
        nn.init.kaiming_uniform_(self.a.weight,a=math.sqrt(5))
        nn.init.zeros_(self.b.weight)
        self.scale=alpha/rank
    def forward(self,x):
        y=self.base(x)
        return y+(self.scale*self.b(self.a(x.float()))).to(y.dtype)


def attach(model):
    model.requires_grad_(False)
    names=[name for name,m in model.named_modules() if isinstance(m,nn.Linear)
           and '.self_attn.' in name and name.rsplit('.',1)[-1] in ('q_proj','k_proj','v_proj','o_proj')]
    assert len(names)==model.config.num_hidden_layers*4,names
    for name in names:
        parent,field=name.rsplit('.',1)
        module=model.get_submodule(parent)
        setattr(module,field,LoRA(getattr(module,field)))
    return names,[p for p in model.parameters() if p.requires_grad]


def sync(device):
    if device=='cuda':torch.cuda.synchronize()


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(11)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists() or (out/'steps.jsonl').exists():raise FileExistsError(out)
    if not args.tiny and args.device!='cuda':
        raise ValueError('Real 8B preflight requires explicit --device cuda; use --tiny for CPU code validation')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('No CUDA device')
    if args.device=='cuda' and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
    tokenizer=AutoTokenizer.from_pretrained(REFERENCE,trust_remote_code=True)
    mask=tokenizer.convert_tokens_to_ids('<[MASK]>')
    assert mask==5,(mask,tokenizer.convert_ids_to_tokens(5))
    dtype=torch.float32 if args.tiny else torch.bfloat16
    if args.tiny:
        config=AutoConfig.from_pretrained(REFERENCE,trust_remote_code=True)
        config.hidden_size=64
        config.intermediate_size=128
        config.num_hidden_layers=2
        config.num_attention_heads=4
        config.num_key_value_heads=2
        model=AutoModel.from_config(config,trust_remote_code=True,attn_implementation='sdpa').to(dtype=dtype,device=args.device)
    else:
        local_weights=ROOT/'weights/illada8b'
        if (local_weights/'verified.json').exists():
            model=AutoModel.from_pretrained(local_weights,local_files_only=True,trust_remote_code=True,
                   torch_dtype=dtype,attn_implementation='sdpa').to(args.device)
        else:
            model=AutoModel.from_pretrained(META['repo'],revision=META['revision'],trust_remote_code=True,
                   torch_dtype=dtype,attn_implementation='sdpa').to(args.device)
    names,params=attach(model)
    model.eval()
    sample=torch.tensor([[0,184,612,5,2,0,5,2]],device=args.device)
    with torch.no_grad():
        full=model(sample).logits
        hidden=model.model(sample).last_hidden_state
        selected=model.get_output_embeddings()(hidden[:,[3,6]])
        torch.testing.assert_close(selected,full[:,[3,6]],rtol=1e-3 if not args.tiny else 1e-5,atol=1e-3 if not args.tiny else 1e-5)
    del full,hidden,selected
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
    raw=json.loads((ROOT/'results/local-validation/qwen06-v2/raw-splits-for-transfer.json').read_text())['train'][:64]
    text='\n\n'.join('\n'.join(r['support'])+'\n'+r['question']+'\n'+('yes' if r['label'] else 'no') for r in raw)
    ids=tokenizer.encode(text,add_special_tokens=False)
    assert len(ids)>args.length+100
    rng=np.random.default_rng(459011)
    rows=[]
    frozen_example=next(p for p in model.parameters() if not p.requires_grad)
    before=frozen_example.detach().flatten()[:512].cpu().clone()
    for step in range(args.steps+2):
        optimizer.zero_grad(set_to_none=True)
        if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
        sync(args.device)
        start=time.perf_counter()
        values=[]
        for doc in range(2):
            offset=((step*2+doc)*83)%(len(ids)-args.length)
            clean=np.array(ids[offset:offset+args.length])
            eligible=~np.isin(clean,tokenizer.all_special_ids+[mask])
            t=float(rng.uniform(.001,1))
            picked=(rng.random((2,args.length))<t)&eligible
            noisy=np.broadcast_to(clean,picked.shape).copy()
            noisy[picked]=mask
            x=torch.tensor(noisy,device=args.device)
            selected=torch.tensor(picked,device=args.device)
            gold=torch.tensor(clean,device=args.device).expand(2,-1)
            h=model.model(x).last_hidden_state
            if selected.any():
                logits=model.get_output_embeddings()(h[selected]).float()
                loss=F.cross_entropy(logits,gold[selected],reduction='sum')/(2*int(eligible.sum())*t)
            else:
                loss=h.sum()*0
            (loss/2).backward()
            values.append(float(loss.detach()))
            del x,selected,gold,h,loss
            if 'logits' in locals():del logits
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        assert torch.isfinite(norm),norm
        optimizer.step()
        sync(args.device)
        row={'step':step,'warmup':step<2,'seconds':time.perf_counter()-start,'loss':sum(values)/2,
             'gradient_norm':float(norm),'allocated_peak':torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
             'reserved_peak':torch.cuda.max_memory_reserved() if args.device=='cuda' else None}
        rows.append(row)
        with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(row,flush=True)
    assert torch.equal(before,frozen_example.detach().flatten()[:512].cpu())
    assert all(torch.isfinite(p).all() for p in params)
    result={'scope':'RANDOM TINY WEIGHTS: architecture plumbing only' if args.tiny else '8B CUDA hardware preflight only; not scientific efficacy',
            'model':META,'tiny':args.tiny,'device':args.device,'dtype':str(dtype),'platform':platform.platform(),
            'torch':torch.__version__,'length':args.length,'effective_sequences_per_step':4,
            'gradient_checkpointing':'non-reentrant','lora_modules':len(names),'trainable_parameters':sum(p.numel() for p in params),
            'steps_measured':args.steps,'median_effective_step_seconds':float(np.median([r['seconds'] for r in rows[2:]])),
            'maximum_allocated_bytes':max([r['allocated_peak'] or 0 for r in rows]),
            'maximum_reserved_bytes':max([r['reserved_peak'] or 0 for r in rows]),
            'head_selection_parity':True,'same_position_loss':True,'frozen_parameter_slice_unchanged':True,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tiny',action='store_true')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--length',type=int,default=512)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--out',required=True)
    run(p.parse_args())
