"""Pinned 8B ability screen and held-out finite-update tests on RTX6000D."""
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel,AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/remote-validation/illada8b'
MODEL=ROOT/'weights/illada8b'

def save(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def summary(x):
    a=np.asarray(x,dtype=float);rng=np.random.default_rng(62480)
    means=a[rng.integers(len(a),size=(10000,len(a)))].mean(1)
    return {'mean':float(a.mean()),'ci95':np.quantile(means,[.025,.975]).tolist()}

def view(r,style,condition):
    v=r['variants'][style];ids=v['clean'].copy();ids[-1]=5
    for s in {'A':['2'],'B':['0'],'C':['3'],'full':[],'none':['0','1']}[condition]:
        a,b=v['spans'][s];ids[a:b]=[5]*(b-a)
    return ids

def tensors(rows,style,condition,device,pad):
    xs=[view(r,style,condition) for r in rows]
    lens=torch.tensor([len(x) for x in xs],device=device)
    x=torch.tensor([a+[pad]*(int(lens.max())-len(a)) for a in xs],device=device)
    padding=torch.arange(x.shape[1],device=device)[None,:]<lens[:,None]
    return x,padding,lens

def logits_at_target(m,rows,style,condition,pad):
    x,padding,lens=tensors(rows,style,condition,m.device,pad)
    h=m.model(x,attention_mask=padding.long()).last_hidden_state
    return m.get_output_embeddings()(h[torch.arange(len(rows),device=m.device),lens-1]).float()

@torch.no_grad()
def evaluate(m,tk,records,styles=(0,1),conditions=('A','B','C','full','none'),batch=4):
    out={}
    for style in styles:
        res={}
        for condition in conditions:
            saved={n:[] for n in ('ce','candidate_ce','accuracy','candidate_accuracy','normalized_accuracy','candidate_mass')}
            predicted=[]
            for start in range(0,len(records),batch):
                rs=records[start:start+batch]
                logits=logits_at_target(m,rs,style,condition,tk.pad_token_id)
                c=torch.tensor([r['candidates'] for r in rs],device=m.device)
                label=torch.tensor([r['label'] for r in rs],device=m.device)
                target=c.gather(1,label[:,None]).squeeze(1)
                opts=logits.gather(1,c)
                pred=logits.argmax(-1);predicted+=pred.cpu().tolist()
                texts=[tk.decode([p],skip_special_tokens=False).strip().casefold() for p in pred.cpu().tolist()]
                norm=torch.tensor([t==('yes' if r['label'] else 'no') for t,r in zip(texts,rs)],device=m.device)
                values=[F.cross_entropy(logits,target,reduction='none'),F.cross_entropy(opts,label,reduction='none'),
                        pred.eq(target),opts.argmax(-1).eq(label),norm,
                        torch.exp(torch.logsumexp(opts,-1)-torch.logsumexp(logits,-1))]
                for k,v in zip(saved,values):saved[k]+=v.cpu().double().tolist()
            res[condition]={k:summary(v) for k,v in saved.items()}
            res[condition]['rows']=saved;res[condition]['top1_token_ids']=predicted
            print('EVAL',style,condition,len(records),'candidate',res[condition]['candidate_accuracy']['mean'],'normalized',res[condition]['normalized_accuracy']['mean'],flush=True)
        if 'A' in res and 'B' in res:
            res['evidence_accuracy_A_minus_B']=summary(np.array(res['A']['rows']['candidate_accuracy'])-np.array(res['B']['rows']['candidate_accuracy']))
            res['evidence_ce_B_minus_A']=summary(np.array(res['B']['rows']['candidate_ce'])-np.array(res['A']['rows']['candidate_ce']))
        out[str(style)]=res
    return out

def load(dtype):
    assert (MODEL/'verified.json').exists(),'Verify all weights first'
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    tk=AutoTokenizer.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True)
    m=AutoModel.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True,
          torch_dtype=dtype,attn_implementation='sdpa').to('cuda').eval()
    m.requires_grad_(False)
    return m,tk

def baseline(args):
    if (OUT/'baseline-val.json').exists():raise FileExistsError('baseline-val')
    m,tk=load(torch.bfloat16)
    data=json.loads((OUT/'data.json').read_text())
    start=time.monotonic()
    result=evaluate(m,tk,data['val'],batch=args.batch)
    save(OUT/'baseline-val.json',result)
    gates={s:(v['A']['candidate_accuracy']['mean']>=.7 and v['evidence_accuracy_A_minus_B']['mean']>=.05
                 and v['evidence_accuracy_A_minus_B']['ci95'][0]>0) for s,v in result.items()}
    save(OUT/'capability.json',{'gates':gates,'passed':all(gates.values()),'seconds':time.monotonic()-start,
         'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'dtype':'bfloat16','peak_allocated':torch.cuda.max_memory_allocated(),
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print('CAPABILITY',gates,flush=True)

def probe(args):
    gate=json.loads((OUT/'capability.json').read_text())
    assert gate['passed'],'Capability gate failed; no dependent mechanism experiment'
    out=OUT/'native-probe'
    out.mkdir(exist_ok=True)
    assert not (out/'completed.json').exists()
    m,tk=load(torch.float32)
    data=json.loads((OUT/'data.json').read_text())
    last=m.config.num_hidden_layers-1
    params=[p for n,p in m.named_parameters() if n.startswith(f'model.layers.{last}.self_attn.')
            and n.rsplit('.',2)[-2] in ('q_proj','k_proj','v_proj','o_proj') and n.endswith('.weight')]
    assert len(params)==4
    for p in params:p.requires_grad_(True)
    originals=[p.detach().clone() for p in params]
    grads={}
    start=time.monotonic()
    for condition in ('A','B'):
        m.zero_grad(set_to_none=True)
        for rs in [data['probe'][i:i+2] for i in range(0,len(data['probe']),2)]:
            logits=logits_at_target(m,rs,0,condition,tk.pad_token_id)
            y=torch.tensor([r['candidates'][r['label']] for r in rs],device=m.device)
            (F.cross_entropy(logits,y,reduction='sum')/len(data['probe'])).backward()
        grads[condition]=[p.grad.detach().clone() for p in params]
        print('GRADIENT',condition,flush=True)
    m.zero_grad(set_to_none=True)
    def dot(a,b):return sum(float((x.double()*y.double()).sum().cpu()) for x,y in zip(a,b))
    ga,gb=grads['A'],grads['B']
    ng={k:math.sqrt(dot(v,v)) for k,v in grads.items()}
    cosine=dot(ga,gb)/(ng['A']*ng['B'])
    before=evaluate(m,tk,data['test'],styles=(0,),conditions=('A','B','C'),batch=args.batch)
    save(out/'baseline.json',before)
    results=[]
    try:
        for source,g in [('A',ga),('B',gb),('joint',[(a+b)/2 for a,b in zip(ga,gb)])]:
            norm=math.sqrt(dot(g,g))
            for radius in (.02,.1):
                entry={'source':source,'radius':radius}
                for sign,label in ((-1,'descent'),(1,'ascent')):
                    with torch.no_grad():
                        for p,w,d in zip(params,originals,g):p.copy_(w+sign*radius/norm*d)
                    after=evaluate(m,tk,data['test'],styles=(0,),conditions=('A','B','C'),batch=args.batch)
                    save(out/f'{source}-{radius}-{label}.json',after)
                    entry[label]={v:{metric:summary(np.array(after['0'][v]['rows'][metric])-before['0'][v]['rows'][metric])
                           for metric in ('ce','candidate_ce','candidate_accuracy')} for v in ('A','B','C')}
                    entry[label+'_rows']={v:np.array(after['0'][v]['rows']['ce']).tolist() for v in ('A','B','C')}
                entry['central_ce']={v:summary((np.array(entry['descent_rows'][v])-entry['ascent_rows'][v])/2) for v in ('A','B','C')}
                results.append(entry)
                save(out/'effects.json',{'cosine':cosine,'gradient_norms':ng,'updates':results})
    finally:
        with torch.no_grad():
            for p,w in zip(params,originals):p.copy_(w)
    save(out/'completed.json',{'cosine':cosine,'parameter_count':sum(p.numel() for p in params),'seconds':time.monotonic()-start,
              'peak_allocated':torch.cuda.max_memory_allocated(),'dtype':'float32','restored':all(torch.equal(p,w) for p,w in zip(params,originals))})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('baseline','probe'));p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    if a.action=='baseline':baseline(a)
    else:probe(a)
