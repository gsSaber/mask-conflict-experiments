"""Per-question losses and paired evidence sensitivity."""

import numpy as np
import torch
from torch.nn import functional as F

from .runtime import logits_at_target, summary


@torch.no_grad()
def evaluate(
    m,
    tk,
    records,
    styles=(0, 1),
    conditions=("A", "B", "C", "full", "none"),
    batch=4,
    readout=logits_at_target,
):
    out = {}
    for style in styles:
        res = {}
        for condition in conditions:
            saved = {
                n: []
                for n in (
                    "ce",
                    "candidate_ce",
                    "accuracy",
                    "candidate_accuracy",
                    "normalized_accuracy",
                    "candidate_mass",
                )
            }
            predicted = []
            for start in range(0, len(records), batch):
                rs = records[start : start + batch]
                logits = readout(m, rs, style, condition, tk.pad_token_id)
                c = torch.tensor([r["candidates"] for r in rs], device=m.device)
                label = torch.tensor([r["label"] for r in rs], device=m.device)
                target = c.gather(1, label[:, None]).squeeze(1)
                opts = logits.gather(1, c)
                pred = logits.argmax(-1)
                predicted += pred.cpu().tolist()
                texts = [
                    tk.decode([p], skip_special_tokens=False).strip().casefold()
                    for p in pred.cpu().tolist()
                ]
                norm = torch.tensor(
                    [t == ("yes" if r["label"] else "no") for t, r in zip(texts, rs)],
                    device=m.device,
                )
                values = [
                    F.cross_entropy(logits, target, reduction="none"),
                    F.cross_entropy(opts, label, reduction="none"),
                    pred.eq(target),
                    opts.argmax(-1).eq(label),
                    norm,
                    torch.exp(torch.logsumexp(opts, -1) - torch.logsumexp(logits, -1)),
                ]
                for k, v in zip(saved, values):
                    saved[k] += v.cpu().double().tolist()
            res[condition] = {k: summary(v) for k, v in saved.items()}
            res[condition]["rows"] = saved
            res[condition]["top1_token_ids"] = predicted
            print(
                "EVAL",
                style,
                condition,
                len(records),
                "candidate",
                res[condition]["candidate_accuracy"]["mean"],
                "normalized",
                res[condition]["normalized_accuracy"]["mean"],
                flush=True,
            )
        if "A" in res and "B" in res:
            res["evidence_accuracy_A_minus_B"] = summary(
                np.array(res["A"]["rows"]["candidate_accuracy"])
                - np.array(res["B"]["rows"]["candidate_accuracy"])
            )
            res["evidence_ce_B_minus_A"] = summary(
                np.array(res["B"]["rows"]["candidate_ce"])
                - np.array(res["A"]["rows"]["candidate_ce"])
            )
        out[str(style)] = res
    return out
