"""Dream-specific shifted readout using the upstream model architecture."""
import argparse,json,time
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer
import strong_validation as sv
from preflight_illada import attach

sv.OUT=sv.ROOT/'results/remote-validation/dream7b'
sv.MODEL=sv.ROOT/'weights/dream7b'
CACHE_NATIVE_PROBE=False
TRAINING_ROOT=sv.OUT/'training-v2'

def special_ids(tk):
    return sorted(set(tk.all_special_ids)|{i for i,t in tk.added_tokens_decoder.items() if t.special})

def load(dtype):
    assert (sv.MODEL/'verified.json').exists()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    tk=AutoTokenizer.from_pretrained(sv.MODEL,trust_remote_code=True,local_files_only=True)
    m=AutoModel.from_pretrained(sv.MODEL,trust_remote_code=True,local_files_only=True,torch_dtype=dtype,
                               attn_implementation='sdpa').to('cuda').eval()
    m.reset_rope_parameters()
    m.config.use_cache=False
    m.requires_grad_(False)
    m._use_native_probe_cache=CACHE_NATIVE_PROBE
    return m,tk

def view(r,style,condition):
    v=r['variants'][style];ids=v['clean'].copy();ids[-1]=151666
    for s in {'A':['2'],'B':['0'],'C':['3'],'full':[],'none':['0','1']}[condition]:
        a,b=v['spans'][s];ids[a:b]=[151666]*(b-a)
    return ids

def logits_at_target(m,rows,style,condition,pad):
    xs=[view(r,style,condition) for r in rows]
    lens=torch.tensor([len(x) for x in xs],device=m.device)
    x=torch.tensor([v+[pad]*(int(lens.max())-len(v)) for v in xs],device=m.device)
    padding=torch.arange(x.shape[1],device=m.device)[None,:]<lens[:,None]
    if getattr(m,'_use_native_probe_cache',False):
        # Only last-block weights are perturbed by this FP32 diagnostic.
        # Earlier hidden states and rotary/mask inputs are exactly unchanged.
        key=(style,condition,tuple(r['id'] for r in rows))
        if not hasattr(m,'_native_prefix_cache'):m._native_prefix_cache={}
        if key not in m._native_prefix_cache:
            captured={}
            class PrefixCaptured(Exception):pass
            def capture(module,args,kwargs):
                captured['args']=args;captured['kwargs']=kwargs
                raise PrefixCaptured()
            hook=m.model.layers[-1].register_forward_pre_hook(capture,with_kwargs=True)
            try:
                with torch.no_grad():
                    m.model(x,attention_mask=padding[:,None,None,:],use_cache=False)
            except PrefixCaptured:pass
            finally:hook.remove()
            assert captured
            m._native_prefix_cache[key]=(captured['args'],captured['kwargs'])
        args,kwargs=m._native_prefix_cache[key]
        h=m.model.norm(m.model.layers[-1](*args,**kwargs)[0])
    else:
        h=m.model(x,attention_mask=padding[:,None,None,:],use_cache=False).last_hidden_state
    selected=m.get_output_embeddings()(h[torch.arange(len(rows),device=m.device),lens-2]).float()
    if getattr(m,'_use_native_probe_cache',False) and not getattr(m,'_prefix_cache_verified',False):
        with torch.no_grad():
            refh=m.model(x,attention_mask=padding[:,None,None,:],use_cache=False).last_hidden_state
            reference=m.lm_head(refh[torch.arange(len(rows),device=m.device),lens-2]).float()
            torch.testing.assert_close(reference,selected,atol=4e-4,rtol=1e-4)
            sv.save(sv.OUT/'native-prefix-parity.json',{'max_error':float((reference-selected).abs().max()),'dtype':'float32','prefix_frozen_only':True})
        m._prefix_cache_verified=True
    return selected

sv.load=load;sv.view=view;sv.logits_at_target=logits_at_target
import train_strong as tr

def corrupt(r,tk,rng):
    clean=np.asarray(r['variants'][0]['clean'])
    eligible=~np.isin(clean,special_ids(tk)+[151666]);eligible[0]=False
    t=float(rng.uniform(.001,1))
    picked=(rng.random((2,len(clean)))<t)&eligible
    noisy=np.broadcast_to(clean,picked.shape).copy();noisy[picked]=151666
    return clean,noisy,picked,int(eligible.sum()),t

def objective(m,tk,r,rng):
    clean,x,picked,n,t=corrupt(r,tk,rng)
    x=torch.tensor(x,device=m.device);sel=torch.tensor(picked[:,1:],device=m.device)
    y=torch.tensor(clean[1:],device=m.device).expand(2,-1)
    h=m.model(x,use_cache=False).last_hidden_state[:,:-1]
    if sel.any():
        logits=m.get_output_embeddings()(h[sel]).float()
        loss=F.cross_entropy(logits,y[sel],reduction='sum')/(2*n*t)
    else:loss=h.sum()*0
    return loss,int(sel.sum()),t
tr.corrupt=corrupt;tr.objective=objective

def confirm():
    runs=[TRAINING_ROOT/f'random-{seed}' for seed in (11,22,33)]
    assert all((r/'completed.json').exists() for r in runs)
    m,tk=load(torch.bfloat16)
    d=json.loads((sv.OUT/'data.json').read_text())
    sv.save(TRAINING_ROOT/'baseline-confirm.json',sv.evaluate(m,tk,d['confirm']))
    attach(m)
    for r in runs:
        completed=json.loads((r/'completed.json').read_text())
        for endpoint,filename in (('final','latest.pt'),('selected','best.pt')):
            if endpoint=='selected' and completed['best_step']==400:
                sv.save(r/'confirm-selected.json',json.loads((r/'confirm-final.json').read_text()))
                continue
            checkpoint=torch.load(r/filename,map_location='cpu',weights_only=False)
            with torch.no_grad():
                for name,p in m.named_parameters():
                    if p.requires_grad:p.copy_(checkpoint['adapter'][name].to(p.device))
            sv.save(r/f'confirm-{endpoint}.json',sv.evaluate(m,tk,d['confirm']))
    sv.save(TRAINING_ROOT/'confirmation-completed.json',{'seeds':[11,22,33],'all_training_selections_fixed_first':True})

def preflight():
    m,tk=load(torch.bfloat16)
    d=json.loads((sv.OUT/'data.json').read_text())
    x=torch.tensor([view(d['val'][0],0,'A')],device='cuda')
    with torch.no_grad():
        identical_mask=torch.ones((1,1,1,x.shape[1]),device=m.device,dtype=torch.bool)
        upstream=m(x,attention_mask=identical_mask,use_cache=False).logits[:, -2].float()
        selected=logits_at_target(m,[d['val'][0]],0,'A',tk.pad_token_id)
        torch.testing.assert_close(upstream,selected,atol=.1,rtol=.02)
        multi=logits_at_target(m,d['val'][:2],0,'A',tk.pad_token_id)
        single=logits_at_target(m,d['val'][:1],0,'A',tk.pad_token_id)
        difference=float((multi[0]-single[0]).abs().max())
        c=d['val'][0]['candidates']
        assert multi[0,c].argmax()==single[0,c].argmax()
    torch.manual_seed(11)
    names,params=attach(m)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    m.train();opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0)
    rng=np.random.default_rng(459011);logs=[]
    # Repeat input to an exact 512-token hardware workload; not task training.
    base=d['train'][0]['variants'][0]['clean']
    r={'variants':[{'clean':(base*((512//len(base))+1))[:512]}]}
    for step in range(22):
        opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
        values=[]
        for _ in range(2):
            loss,_,_=objective(m,tk,r,rng);(loss/2).backward();values.append(float(loss.detach()));del loss
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        assert torch.isfinite(norm)
        opt.step();torch.cuda.synchronize()
        row={'step':step,'warmup':step<2,'seconds':time.monotonic()-start,'loss':sum(values)/2,'gradient_norm':float(norm),
             'allocated_peak':torch.cuda.max_memory_allocated(),'reserved_peak':torch.cuda.max_memory_reserved()}
        logs.append(row);print('PREFLIGHT',row,flush=True)
    sv.save(sv.OUT/'preflight.json',{'steps':logs,'median_effective_step_seconds':float(np.median([x['seconds'] for x in logs[2:]])),
            'max_allocated':max(x['allocated_peak'] for x in logs),'max_reserved':max(x['reserved_peak'] for x in logs),
            'trainable_parameters':sum(p.numel() for p in params),'lora_modules':len(names),'shift':1,
            'output_selection_parity':True,'padding_max_logit_difference':difference,'padding_candidate_consistent':True})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('preflight','baseline','probe','train','confirm'));p.add_argument('--seed',type=int);p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    if a.action=='preflight':preflight()
    elif a.action=='baseline':sv.baseline(a)
    elif a.action=='probe':
        CACHE_NATIVE_PROBE=True
        sv.probe(a)
    elif a.action=='confirm':confirm()
    else:
        a.defer_confirm=True
        tr.OUT=TRAINING_ROOT
        tr.main(a)
