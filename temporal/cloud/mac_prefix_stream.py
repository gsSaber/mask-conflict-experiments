"""Compute frozen Dream prefix activations while later weight shards download.

Each stage consumes already hash-verified whole shards. The eventual FP32
replay validates the resulting target logits against the full model.
"""
import gc, hashlib, json, os, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel
from preflight_illada import LoRA
from dream_validation import view

ROOT=Path(__file__).resolve().parents[1]; MODEL=ROOT/'weights/dream7b'; CACHE=ROOT/'tmp/semantic-mac/prefix'; CHUNK=32*2**20
STATES=('base','11','22','33')

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def key(style,v,records):
    ids=','.join(r['id'] for r in records)
    return f'{style}-{v}-'+hashlib.sha256(ids.encode()).hexdigest()+'.safetensors'

def wait_for_shard(filename, info):
    path=MODEL/filename
    parts=[MODEL/'partial-chunks'/f'{filename}.{n:04d}' for n,_ in enumerate(range(0,info['size'],CHUNK))]
    while not path.exists() and not all(p.is_file() for p in parts):time.sleep(30)
    if not path.exists():
        tmp=path.with_suffix('.prefix-assembly');h=hashlib.sha256()
        with tmp.open('wb') as f:
            for part in parts:
                data=part.read_bytes();f.write(data);h.update(data)
        assert tmp.stat().st_size==info['size'] and h.hexdigest()==info['sha256'],filename
        tmp.replace(path)
    else:assert sha(path)==info['sha256'],filename
    return path

def model_for_stage(start,end,name,metadata,index):
    cfg=AutoConfig.from_pretrained(MODEL,trust_remote_code=True,local_files_only=True);cfg.use_cache=False
    with torch.device('meta'):model=AutoModel.from_config(cfg,trust_remote_code=True,attn_implementation='sdpa')
    selected={k:shard for k,shard in index.items() if (start==0 and k=='model.embed_tokens.weight') or
              (k.startswith('model.layers.') and start<=int(k.split('.')[2])<end)}
    for shard in sorted(set(selected.values())):
        with safe_open(MODEL/shard,framework='pt') as file:
            for k,s in selected.items():
                if s!=shard:continue
                module,field=k.rsplit('.',1)
                setattr(model.get_submodule(module),field,torch.nn.Parameter(file.get_tensor(k).to('mps',dtype=torch.float32),requires_grad=False))
    rope=model.model.rotary_emb;rope.inv_freq=torch.empty(rope.inv_freq.shape,device='mps');rope.reset_parameters()
    if name!='base':
        adapter=torch.load(ROOT/f'results/remote-validation/dream7b/training-v2/random-{name}/latest.pt',map_location='cpu',weights_only=False)['adapter']
        for layer in range(start,end):
            owner=f'model.layers.{layer}.self_attn';attn=model.get_submodule(owner)
            for proj in 'qkvo':
                field=proj+'_proj';lora=LoRA(getattr(attn,field));setattr(attn,field,lora)
                with torch.no_grad():
                    for sub in ('a','b'):
                        getattr(lora,sub).weight.copy_(adapter[f'{owner}.{field}.{sub}.weight'])
    return model.eval().requires_grad_(False)

@torch.no_grad()
def compute_stage(start,end,name,docs,metadata,index,*,background=True):
    directory=CACHE/name/str(end);directory.mkdir(parents=True,exist_ok=True)
    if (directory/'complete.json').is_file():return
    model=model_for_stage(start,end,name,metadata,index);count=0;begin=time.monotonic()
    for records,styles,batch in docs:
        for s in styles:
            for v in ('A','B','C'):
                for i in range(0,len(records),batch):
                    if background and (MODEL/'verified.json').exists():return
                    rs=records[i:i+batch];file=directory/key(s,v,rs)
                    if file.is_file():count+=1;continue
                    seqs=[view(r,s,v) for r in rs];width=max(map(len,seqs));pos=torch.arange(width,device='mps')[None,:];lens=torch.tensor(list(map(len,seqs)),device='mps');valid=pos<lens[:,None]
                    if start==0:
                        inputs=torch.tensor([x+[151643]*(width-len(x)) for x in seqs],device='mps');h=model.model.embed_tokens(inputs)
                    else:
                        previous=CACHE/name/str(start)/file.name
                        h=load_file(previous)['h'].to('mps')
                    rot=model.model.rotary_emb(h,pos)
                    for layer in model.model.layers[start:end]:
                        h=layer(h,attention_mask=valid[:,None,None,:],position_ids=pos,position_embeddings=rot,use_cache=False)[0]
                    if not h.isfinite().all():raise FloatingPointError(file.name)
                    partial=file.with_suffix('.part');save_file({'h':h.contiguous().cpu()},str(partial));partial.replace(file);count+=1
                    if count%12==0:
                        torch.mps.synchronize()
                        torch.mps.empty_cache()
    assert count==sum((len(rs)+batch-1)//batch*len(styles)*3 for rs,styles,batch in docs)
    inputs={'fresh':sha(ROOT/'results/semantic-followup/data.json'),'probe':sha(ROOT/'results/remote-validation/dream7b/data.json')}
    if name!='base':inputs['adapter']=sha(ROOT/f'results/remote-validation/dream7b/training-v2/random-{name}/latest.pt')
    (directory/'complete.json').write_text(json.dumps({'state':name,'start_layer':start,'end_exclusive':end,'batches':count,'seconds':time.monotonic()-begin,'dtype':'float32','device':'mps','inputs':inputs,'weights_revision':metadata['revision']},indent=2)+'\n')
    print('Cached verified-weight prefix',name,start,end,'seconds',round(time.monotonic()-begin,1),flush=True)

def main():
    torch.set_num_threads(4); CACHE.mkdir(parents=True,exist_ok=True)
    meta=json.loads((MODEL/'weights-manifest.json').read_text());index=json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    probe=json.loads((ROOT/'results/remote-validation/dream7b/data.json').read_text())['probe'];test=json.loads((ROOT/'results/semantic-followup/data.json').read_text())
    docs=[(probe,(0,),2),(test,(0,1),4)]
    for (start,end),shard in zip(((0,8),(8,18)),sorted(meta['files'])[:2],strict=True):
        wait_for_shard(shard,meta['files'][shard]);print('Verified shard and started prefix',shard,flush=True)
        for name in STATES:
            # Full replay has priority. Unfinished cache stages are simply ignored.
            if (MODEL/'verified.json').exists():return
            compute_stage(start,end,name,docs,meta,index);gc.collect();torch.mps.empty_cache()

if __name__=='__main__':main()
