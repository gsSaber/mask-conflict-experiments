"""All-layer random masked denoising validation for a concrete GPU-rental decision."""
import argparse
import copy
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .experiment import save_json, synchronize
from .hardware_preflight import AllLayerAdapters
from .local_data import build, eval_input
from .public_model import digest
from .qwen_mdlm import get_qwen_tokens


def raw_summary(values):
    a = np.asarray(values)
    rng = np.random.default_rng(62480)
    means = a[rng.integers(len(a), size=(5000, len(a)))].mean(1)
    return {"mean": float(a.mean()), "ci95": np.quantile(means, [.025,.975]).tolist()}


@torch.no_grad()
def evaluate(model, records, mask, conditions=("A","B"), batch=6):
    result = {}
    for style in (0,1):
        res = {}
        for condition in conditions:
            saved = {"ce": [], "candidate_ce": [], "accuracy": [], "candidate_accuracy": [], "candidate_mass": []}
            predicted_ids = []
            for offset in range(0, len(records), batch):
                rows = records[offset:offset+batch]
                sequences = [eval_input(r,style,condition,mask) for r in rows]
                lens = torch.tensor([len(x) for x in sequences], device=model.device)
                max_len = int(lens.max())
                x = torch.tensor([s+[model.pad_id]*(max_len-len(s)) for s in sequences],device=model.device)
                h = model.hidden(x,lens)
                last = h[torch.arange(len(h),device=model.device),lens-1]
                logits = model.decode(last)
                answer = torch.tensor([r["variants"][style]["clean"][-1] for r in rows],device=model.device)
                classes = torch.tensor([r["label"] for r in rows],device=model.device)
                candidates = torch.tensor([r["candidates"] for r in rows],device=model.device)
                options = logits.gather(1,candidates)
                ce = F.cross_entropy(logits,answer,reduction="none")
                cce = F.cross_entropy(options,classes,reduction="none")
                acc = logits.argmax(-1).eq(answer)
                predicted_ids += logits.argmax(-1).cpu().tolist()
                cacc = options.argmax(-1).eq(classes)
                mass = torch.exp(torch.logsumexp(options,-1)-torch.logsumexp(logits,-1))
                for name,v in zip(saved,(ce,cce,acc,cacc,mass),strict=True):
                    saved[name] += v.cpu().double().tolist()
            res[condition] = {name:raw_summary(vals) for name,vals in saved.items()}
            res[condition]["rows"] = saved
            res[condition]["top1_token_ids"] = predicted_ids
        if "A" in res and "B" in res:
            res["evidence_accuracy_A_minus_B"] = raw_summary(
                np.array(res["A"]["rows"]["candidate_accuracy"])-np.array(res["B"]["rows"]["candidate_accuracy"]))
            res["evidence_ce_B_minus_A"] = raw_summary(
                np.array(res["B"]["rows"]["candidate_ce"])-np.array(res["A"]["rows"]["candidate_ce"]))
        result[str(style)] = res
    return result


def snapshot(root, args):
    root.mkdir(parents=True,exist_ok=True)
    if (root/"manifest.json").exists():
        raise FileExistsError(root)
    source=Path(__file__).resolve().parents[1]
    files=[*source.glob("mask_conflict/*.py"),*source.glob("tests/*.py"),source/"LOCAL_VALIDATION_PROTOCOL.md",source/"pyproject.toml",source/"uv.lock"]
    hashes={}
    for p in files:
        rel=p.relative_to(source)
        target=root/"source"/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(p.read_bytes())
        hashes[str(rel)]=hashlib.sha256(p.read_bytes()).hexdigest()
    save_json(root/"manifest.json",{"settings":vars(args),"source_sha256":hashes,
                                   "torch":torch.__version__,"platform":platform.platform()})


def prepare(args):
    out=Path(args.out)
    snapshot(out,args)
    data,info=build(Path(args.assets),Path(args.results))
    save_json(out/"data.json",data)
    assets=Path(args.assets)
    info["files_sha256"]={str(p.relative_to(assets)):digest(p) for p in [
        assets/"qwen"/"model.safetensors",assets/"qwen"/"tokenizer.json",assets/"hotpot"/"dev.parquet",
        *sorted((assets/"hotpot").glob("train-*.parquet"))]}
    save_json(out/"data-info.json",info)
    print(info,flush=True)


def baseline(args):
    out=Path(args.out)
    data=json.loads((out/"data.json").read_text())
    m=AllLayerAdapters(Path(args.assets)/"qwen"/"model.safetensors",args.device)
    _,mask=get_qwen_tokens(Path(args.assets))
    # No checkpoint selection depends on this baseline test.
    for key in ("val","test"):
        got=evaluate(m,data[key],mask,conditions=("A","B","C","full","none"))
        save_json(out/f"baseline-{key}.json",got)
        print("BASELINE",key,{st:{"A":v["A"]["candidate_accuracy"]["mean"],"B":v["B"]["candidate_accuracy"]["mean"],
                  "effect":v["evidence_accuracy_A_minus_B"]} for st,v in got.items()},flush=True)


def corrupt_pair(record, mask, rng, scheme):
    # Every strategy consumes the same random stream, regardless of scheme.
    clean=np.array(record["variants"][0]["clean"],dtype=np.int64)
    eligible=clean<151643
    t=float(rng.uniform(.001,1.))
    u,v=rng.random(len(clean)),rng.random(len(clean))
    aa=(u<t)&eligible
    bb=((1-u)<t)&eligible if scheme=="antithetic" else (v<t)&eligible
    chosen=np.stack((aa,bb))
    x=np.broadcast_to(clean,chosen.shape).copy()
    x[chosen]=mask
    return clean,x,chosen,int(eligible.sum()),t


def train(args):
    out=Path(args.out)
    data=json.loads((out/"data.json").read_text())
    _,mask=get_qwen_tokens(Path(args.assets))
    torch.manual_seed(args.seed)
    m=AllLayerAdapters(Path(args.assets)/"qwen"/"model.safetensors",args.device)
    optimizer=torch.optim.AdamW(m.adapters.parameters(),lr=1e-4,weight_decay=0.)
    rng=np.random.default_rng(459000+args.seed)
    choose=np.random.default_rng(459100+args.seed).integers(len(data["train"]),size=(args.steps,2))
    run_dir=out/f"{args.scheme}-{args.seed}"
    run_dir.mkdir(exist_ok=True)
    if (run_dir/"completed.json").exists() or (run_dir/"train.jsonl").exists():
        raise FileExistsError(run_dir)
    val_path=out/"baseline-val.json"
    base=json.loads(val_path.read_text())
    def objective(x):
        return sum(x[s][v]["candidate_ce"]["mean"] for s in ("0","1") for v in ("A","B"))/4
    best=objective(base)
    best_step=0
    best_state={k:v.detach().cpu().clone() for k,v in m.adapters.state_dict().items()}
    vals={"0":{"metric":best,"val":base}}
    train_times=[]
    mem=[]
    start=time.monotonic()
    for step in range(1,args.steps+1):
        optimizer.param_groups[0]["lr"]=1e-4*(.1+.45*(1+math.cos(math.pi*(step-1)/max(1,args.steps-1))))
        optimizer.zero_grad(set_to_none=True)
        synchronize(args.device)
        t0=time.monotonic()
        losses,ns,ts=[],[],[]
        for idx in choose[step-1]:
            clean,x,chosen,count,t=corrupt_pair(data["train"][int(idx)],mask,rng,args.scheme)
            gold=torch.tensor(clean,device=args.device).expand(2,-1)
            x=torch.tensor(x,device=args.device)
            selected=torch.tensor(chosen,device=args.device)
            h=m.hidden(x)
            if bool(selected.any()):
                pred=m.decode(h[selected])
                l=F.cross_entropy(pred,gold[selected],reduction="sum")/(2*count*t)
            else:
                l=h.sum()*0
            (l/2).backward()
            losses.append(float(l.detach()))
            ns.append(int(selected.sum()))
            ts.append(t)
            mem.append(torch.mps.driver_allocated_memory() if args.device=="mps" else 0)
            del h,l,x,gold,selected
            if "pred" in locals():
                del pred
        norm=torch.nn.utils.clip_grad_norm_(m.adapters.parameters(),1.)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError((args.scheme,args.seed,step))
        optimizer.step()
        synchronize(args.device)
        train_times.append(time.monotonic()-t0)
        row={"step":step,"loss":sum(losses)/2,"mask_rate":ts,"masked":ns,"gradient_norm":float(norm),
             "seconds":train_times[-1],"lr":optimizer.param_groups[0]["lr"]}
        with (run_dir/"train.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n")
        if step%10==0:
            print(args.scheme,args.seed,"TRAIN",step,round(row["loss"],4),round(np.median(train_times[-10:]),3),"sec",flush=True)
        if step in {40,80,args.steps}:
            val=evaluate(m,data["val"],mask)
            score=objective(val)
            vals[str(step)]={"metric":score,"val":val}
            print(args.scheme,args.seed,"VAL",step,score,flush=True)
            save_json(run_dir/"validation.json",vals)
            if score<best:
                best,best_step=score,step
                best_state={k:v.detach().cpu().clone() for k,v in m.adapters.state_dict().items()}
            torch.save({"adapter":{k:v.detach().cpu() for k,v in m.adapters.state_dict().items()},
                        "optimizer":optimizer.state_dict(),"step":step,"scheme":args.scheme,
                        "seed":args.seed,"numpy_rng":rng.bit_generator.state,"best_step":best_step},
                        run_dir/"latest.pt")
    torch.save({"adapter":best_state,"step":best_step},run_dir/"best.pt")
    final_test=evaluate(m,data["test"],mask,conditions=("A","B","C","full","none"))
    save_json(run_dir/"test-final.json",final_test)
    m.adapters.load_state_dict(best_state)
    test=(final_test if best_step==args.steps else
          evaluate(m,data["test"],mask,conditions=("A","B","C","full","none")))
    save_json(run_dir/"test.json",test)
    save_json(run_dir/"completed.json",{"best_step":best_step,"best_val":best,
              "train_seconds":sum(train_times),"median_step_seconds":float(np.median(train_times)),
              "wall_seconds":time.monotonic()-start,"driver_sample_max_bytes":max(mem),
              "steps":args.steps,"forward_sequences":args.steps*4,"trainable_parameters":sum(p.numel() for p in m.adapters.parameters())})
    print("FINISHED",args.scheme,args.seed,best_step,{s:{"A":v["A"]["candidate_accuracy"]["mean"],
            "B":v["B"]["candidate_accuracy"]["mean"],"effect":v["evidence_accuracy_A_minus_B"]["mean"]} for s,v in test.items()},flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","baseline","train"))
    p.add_argument("--out",required=True)
    p.add_argument("--assets",default="results/pretrained-assets")
    p.add_argument("--results",default="results")
    p.add_argument("--device",default="mps")
    p.add_argument("--scheme",choices=("random","antithetic"),default="random")
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--steps",type=int,default=160)
    a=p.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="1":
        raise ValueError("Disable fallback")
    torch.set_num_threads(4)
    if a.action=="prepare":prepare(a)
    elif a.action=="baseline":baseline(a)
    else:train(a)


if __name__=="__main__":
    main()
