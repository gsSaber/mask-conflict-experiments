"""Hardware-only smoke timing: all-layer LoRA and newly sampled random masks.

Not a scientific result, convergence run, or test of the manuscript's hypothesis.
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .experiment import save_json
from .qwen_mdlm import QwenMDLM, get_qwen_tokens


class AllLayerAdapters(QwenMDLM):
    def __init__(self, path, device):
        super().__init__(path, device)
        self.adapters = nn.ModuleDict()
        for i in range(self.layers):
            for proj in ('q','k','v','o'):
                name=f'model.layers.{i}.self_attn.{proj}_proj'
                outputs, inputs = self.w[name+'.weight'].shape
                pair=nn.ModuleDict({'a':nn.Linear(inputs,8,bias=False),
                                    'b':nn.Linear(8,outputs,bias=False)}).to(device)
                nn.init.kaiming_uniform_(pair['a'].weight,a=5**.5)
                nn.init.zeros_(pair['b'].weight)
                self.adapters[name.replace('.','_')]=pair

    def linear(self,x,name):
        y=super().linear(x,name)
        key=name.replace('.','_')
        if key in self.adapters:
            pair=self.adapters[key]
            return y+2*pair['b'](pair['a'](x))
        return y


def run(args):
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':
        raise RuntimeError('Disable CPU fallback for preflight')
    torch.set_num_threads(4)
    torch.manual_seed(11)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():
        raise FileExistsError(out)
    assets=Path(args.assets)
    tk,mask=get_qwen_tokens(assets)
    model=AllLayerAdapters(assets/'qwen'/'model.safetensors','mps')
    path=assets/'lambada.jsonl'
    with path.open() as f:
        texts=[json.loads(next(f))['text'] for _ in range(24)]
    ids=tk.encode('\n\n'.join(texts),add_special_tokens=False).ids
    result={'purpose':'hardware smoke only; not a convergence experiment',
            'torch':torch.__version__,'platform':platform.platform(),'device':'mps',
            'dtype':'float32','base_stored_parameters':model.count,
            'trainable_parameters':sum(p.numel() for p in model.adapters.parameters()),
            'batch_size':1,'checkpointing':False,'cached_prefix':False,
            'masking':'fresh iid Bernoulli each step; cyclic rates 0.2,0.5,0.8,0.3,0.6,0.4',
            'loss':'full-vocabulary masked CE sum / (eligible_count * mask_rate)',
            'recommended_gpu_working_set_bytes':torch.mps.recommended_max_memory(),
            'measurements':{}}
    rng=np.random.default_rng(113)
    for length in args.lengths:
        optimizer=torch.optim.AdamW(model.adapters.parameters(),lr=1e-4,weight_decay=0.)
        rows=[]
        for step in range(args.warmup+args.reps):
            rate=(.2,.5,.8,.3,.6,.4)[step%6]
            offset=(step*29)%(len(ids)-length)
            clean=torch.tensor([ids[offset:offset+length]],device='mps')
            selected=torch.from_numpy(rng.random((1,length))<rate).to('mps')
            selected[:,0]=False
            if not bool(selected.any()):
                selected[:,-1]=True
            x=clean.masked_fill(selected,mask)
            optimizer.zero_grad(set_to_none=True)
            torch.mps.synchronize()
            start=time.perf_counter()
            h=model.hidden(x)
            logits=model.decode(h[selected])
            value=F.cross_entropy(logits,clean[selected],reduction='sum')/((length-1)*rate)
            allocated_forward=torch.mps.current_allocated_memory()
            driver_forward=torch.mps.driver_allocated_memory()
            value.backward()
            allocated_backward=torch.mps.current_allocated_memory()
            grad_norm=torch.nn.utils.clip_grad_norm_(model.adapters.parameters(),1.)
            optimizer.step()
            torch.mps.synchronize()
            elapsed=time.perf_counter()-start
            if not bool(torch.isfinite(value)) or not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError('Nonfinite preflight loss or gradient')
            row={'step':step,'warmup':step<args.warmup,'tokens':length,'mask_rate':rate,
                 'masked_tokens':int(selected.sum()),'seconds':elapsed,'loss':float(value.detach()),
                 'gradient_norm':float(grad_norm),'allocated_after_forward':allocated_forward,
                 'allocated_after_backward':allocated_backward,
                 'driver_after_forward':driver_forward,'driver_at_step_end':torch.mps.driver_allocated_memory()}
            rows.append(row)
            print(length,step,round(elapsed,3),'s','loss',round(row['loss'],3),
                  'sampled alloc',round(max(allocated_forward,allocated_backward)/2**30,2),'GiB',flush=True)
            del h,logits,value,clean,x,selected
        measured=[r['seconds'] for r in rows if not r['warmup']]
        result['measurements'][str(length)]={'steps':rows,'median_seconds':float(np.median(measured)),
                        'min_seconds':min(measured),'max_seconds':max(measured),
                        'sampled_allocated_max_bytes':max(max(r['allocated_after_forward'],r['allocated_after_backward']) for r in rows),
                        'sampled_driver_max_bytes':max(max(r['driver_after_forward'],r['driver_at_step_end']) for r in rows)}
        save_json(out/'results.partial.json',result)
    result['process_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['memory_note']='MPS values are sampled at stage boundaries, not a measured absolute peak; RSS includes CPU pages.'
    result['adapter_up_norm']=float(torch.stack([p['b'].weight.square().sum().detach() for p in model.adapters.values()]).sum().sqrt())
    result['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save_json(out/'results.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--assets',default='results/pretrained-assets')
    p.add_argument('--out',required=True)
    p.add_argument('--lengths',type=int,nargs='+',default=[256,512])
    p.add_argument('--reps',type=int,default=5)
    p.add_argument('--warmup',type=int,default=2)
    run(p.parse_args())
