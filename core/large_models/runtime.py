"""Read, score and perturb the released checkpoints at their native alignment."""

import json

import numpy as np
import torch


def save(p, d):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


# 对输入行有放回抽样 10,000 次，取均值的百分位区间。传入逐题差值时保留同一题的配对关系。
def summary(x):
    a = np.asarray(x, dtype=float)
    rng = np.random.default_rng(62480)
    means = a[rng.integers(len(a), size=(10000, len(a)))].mean(1)
    return {
        "mean": float(a.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def load(base, kind, dtype, device="cuda"):
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(
        base, trust_remote_code=True, local_files_only=True
    )
    model = (
        AutoModel.from_pretrained(
            base,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=dtype,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    if kind == "dream":
        model.reset_rope_parameters()
        model.config.use_cache = False
    model.requires_grad_(False)
    return model, tokenizer


def masked_view(record, style, condition, mask_id):
    variant = record["variants"][style]
    tokens = variant["clean"].copy()
    tokens[-1] = mask_id
    # 答案始终隐藏。A、C 遮不同的等长干扰段，B 遮第一段支持证据。full 和 none 分别保留或隐藏全部支持证据。
    spans = {"A": ["2"], "B": ["0"], "C": ["3"], "full": [], "none": ["0", "1"]}
    for span in spans[condition]:
        start, stop = variant["spans"][span]
        tokens[start:stop] = [mask_id] * (stop - start)
    return tokens


def logits_at_target(model, rows, style, condition, pad):
    dream = model.config.model_type.lower() == "dream"
    seqs = [masked_view(r, style, condition, 151666 if dream else 5) for r in rows]
    lens = torch.tensor([len(v) for v in seqs], device=model.device)
    width = max(map(len, seqs))
    tokens = torch.tensor(
        [v + [pad] * (width - len(v)) for v in seqs], device=model.device
    )
    valid = torch.arange(width, device=model.device)[None, :] < lens[:, None]
    if dream:
        hidden = model.model(
            tokens, attention_mask=valid[:, None, None, :], use_cache=False
        ).last_hidden_state
    else:
        hidden = model.model(tokens, attention_mask=valid.long()).last_hidden_state
    # Dream shifts logits to the right before decoding; iLLaDA reads the mask site.
    # 按每条样本的有效长度定位答案，避免读到填充位。Dream 用答案前一位的状态，iLLaDA 用答案位本身。
    index = lens - (2 if dream else 1)
    return model.get_output_embeddings()(
        hidden[torch.arange(len(rows), device=model.device), index]
    ).float()
