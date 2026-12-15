"""Locked 400-step random-masking continuation after the ability gate."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from preflight_illada import attach
from strong_validation import ROOT,OUT,load,evaluate,save


def corrupt(r,tk,rng):
    clean=np.asarray(r['variants'][0]['clean'])
    eligible=~np.isin(clean,tk.all_special_ids+[5])
    t=float(rng.uniform(.001,1.))
    selected=(rng.random((2,len(clean)))<t)&eligible
    x=np.broadcast_to(clean,selected.shape).copy();x[selected]=5
    return clean,x,selected,int(eligible.sum()),t


def objective(m,tk,r,rng):
    clean,x,sel,n,t=corrupt(r,tk,rng)
    x=torch.tensor(x,device=m.device);sel=torch.tensor(sel,device=m.device)
    y=torch.tensor(clean,device=m.device).expand(2,-1)
    h=m.model(x).last_hidden_state
    if sel.any():
        logits=m.get_output_embeddings()(h[sel]).float()
        loss=F.cross_entropy(logits,y[sel],reduction='sum')/(2*n*t)
    else:loss=h.sum()*0
    return loss,int(sel.sum()),t


@torch.no_grad()
def denoising(m,tk,rs):
    rng=np.random.default_rng(991127)
    values=[float(objective(m,tk,r,rng)[0]) for r in rs]
    return {'mean':float(np.mean(values)),'rows':values,'fixed_mask_rng':991127}


def main(a):
    assert json.loads((OUT/'capability.json').read_text())['passed']
    out=OUT/f'random-{a.seed}';out.mkdir(exist_ok=True)
    assert not (out/'train.jsonl').exists()
    torch.manual_seed(a.seed)
    m,tk=load(torch.bfloat16)
    names,params=attach(m)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    d=json.loads((OUT/'data.json').read_text())
    score=lambda v:sum(v[s][k]['candidate_ce']['mean'] for s in ('0','1') for k in ('A','B'))/4
    base=json.loads((OUT/'baseline-val.json').read_text())
    best,bstep=score(base),0
    def state():return {n:p.detach().cpu().clone() for n,p in m.named_parameters() if p.requires_grad}
    def restore(weights):
        with torch.no_grad():
            for n,p in m.named_parameters():
                if p.requires_grad:p.copy_(weights[n].to(p.device))
    best_state=state()
    base_denoise=denoising(m,tk,d['val'])
    save(out/'baseline-denoising.json',base_denoise)
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
    rng=np.random.default_rng(459000+a.seed)
    chosen=np.random.default_rng(459100+a.seed).integers(len(d['train']),size=(400,2))
    evaluations={'0':{'score':best,'val':base,'denoising':base_denoise}}
    times=[];start=time.monotonic()
    for step in range(1,401):
        m.train();opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=1e-4*(.1+.45*(1+math.cos(math.pi*(step-1)/399)))
        torch.cuda.synchronize();begin=time.monotonic();torch.cuda.reset_peak_memory_stats()
        losses=[];counts=[];rates=[]
        for idx in chosen[step-1]:
            loss,n,t=objective(m,tk,d['train'][int(idx)],rng)
            (loss/2).backward();losses.append(float(loss.detach()));counts.append(n);rates.append(t)
            del loss
        norm=torch.nn.utils.clip_grad_norm_(params,1.)
        if not torch.isfinite(norm):raise FloatingPointError((a.seed,step))
        opt.step();torch.cuda.synchronize();times.append(time.monotonic()-begin)
        row={'step':step,'loss':sum(losses)/2,'masked':counts,'rates':rates,'gradient_norm':float(norm),'seconds':times[-1],
             'peak_allocated':torch.cuda.max_memory_allocated(),'lr':opt.param_groups[0]['lr']}
        with (out/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if step%20==0:print('TRAIN',a.seed,step,row,flush=True)
        if step in (100,200,400):
            m.eval()
            val=evaluate(m,tk,d['val'],conditions=('A','B'))
            dl=denoising(m,tk,d['val'])
            metric=score(val)
            evaluations[str(step)]={'score':metric,'val':val,'denoising':dl}
            if metric<best:best,bstep,best_state=metric,step,state()
            save(out/'validation.json',evaluations)
            torch.save({'adapter':state(),'optimizer':opt.state_dict(),'step':step,'seed':a.seed,'numpy_rng':rng.bit_generator.state},out/'latest.pt')
            print('VALIDATION',a.seed,step,metric,'best',bstep,flush=True)
    torch.save({'adapter':best_state,'step':bstep},out/'best.pt')
    m.eval()
    endpoint_splits=('test',) if getattr(a,'defer_confirm',False) else ('test','confirm')
    for split in endpoint_splits:
        final=evaluate(m,tk,d[split])
        save(out/f'{split}-final.json',final)
        if bstep==400:save(out/f'{split}-selected.json',final)
    if bstep!=400:
        restore(best_state)
        for split in endpoint_splits:save(out/f'{split}-selected.json',evaluate(m,tk,d[split]))
    save(out/'completed.json',{'steps':400,'seed':a.seed,'best_step':bstep,'best_val':best,'train_seconds':sum(times),
         'wall_seconds':time.monotonic()-start,'median_step_seconds':float(np.median(times)),
         'trainable_parameters':sum(p.numel() for p in params),'modules':len(names)})
    print('FINISHED',a.seed,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);main(p.parse_args())
