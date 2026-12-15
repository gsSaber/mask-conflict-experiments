"""Stream frozen Dream layers in FP32 and reuse their outputs for the native probe."""

import gc
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .adapters import LoRA
from .runtime import masked_view


def _layout(rows, style, condition, pad):
    seqs = [masked_view(r, style, condition, 151666) for r in rows]
    lengths = torch.tensor(list(map(len, seqs)), device="mps")
    width = max(map(len, seqs))
    positions = torch.arange(width, device="mps")[None, :]
    inputs = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device="mps")
    return inputs, lengths, positions, positions < lengths[:, None]


def _key(rows, style, condition):
    ids = ",".join(r["id"] for r in rows)
    return f"{style}-{condition}-{hashlib.sha256(ids.encode()).hexdigest()}.safetensors"


def _model_slice(weights, config, index, start, stop, adapter, last=False):
    from transformers import AutoModel

    with torch.device("meta"):
        model = AutoModel.from_config(
            config, trust_remote_code=True, attn_implementation="sdpa"
        )
    groups = {}
    for key, shard in index.items():
        is_layer = (
            key.startswith("model.layers.") and start <= int(key.split(".")[2]) < stop
        )
        if (
            is_layer
            or (start == 0 and key == "model.embed_tokens.weight")
            or (last and key in {"model.norm.weight", "lm_head.weight"})
        ):
            groups.setdefault(shard, []).append(key)
    for shard, keys in groups.items():
        with safe_open(weights / shard, framework="pt") as f:
            for key in keys:
                owner, field = key.rsplit(".", 1)
                materialized = f.get_tensor(key).to(device="mps", dtype=torch.float32)
                setattr(
                    model.get_submodule(owner),
                    field,
                    torch.nn.Parameter(materialized, requires_grad=False),
                )
    rope = model.model.rotary_emb
    rope.inv_freq = torch.empty(rope.inv_freq.shape, device="mps")
    rope.reset_parameters()
    if adapter is not None:
        for i in range(start, stop):
            prefix = f"model.layers.{i}.self_attn"
            attention = model.get_submodule(prefix)
            for suffix in ("q_proj", "k_proj", "v_proj", "o_proj"):
                layer = LoRA(getattr(attention, suffix))
                with torch.no_grad():
                    for projection in ("a", "b"):
                        getattr(layer, projection).weight.copy_(
                            adapter[f"{prefix}.{suffix}.{projection}.weight"]
                        )
                setattr(attention, suffix, layer)
    return model.eval().requires_grad_(False)


class LastBlock(torch.nn.Module):
    """Keep the same parameter names as the full model for the update directions."""

    @property
    def device(self):
        return torch.device("mps")


@contextmanager
def streamed_readout(run, weights, state, probe, test):
    from transformers import AutoConfig, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("The streamed backend requires MPS.")
    torch.set_num_threads(4)
    config = AutoConfig.from_pretrained(
        weights, trust_remote_code=True, local_files_only=True
    )
    config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(
        weights, trust_remote_code=True, local_files_only=True
    )
    index = json.loads((weights / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    adapter = None
    if state != "base":
        checkpoint = torch.load(
            run / f"random-{state}/latest.pt", map_location="cpu", weights_only=True
        )
        if checkpoint["step"] != 400:
            raise ValueError("Expected a fixed 400-step checkpoint.")
        adapter = checkpoint["adapter"]
        del checkpoint
    # Only the current FP32 activations are kept on disk. The directory is private
    # to this invocation so another checkpoint cannot reuse stale activations.
    with TemporaryDirectory(dir=run, prefix=".prefix-") as name:
        directory = Path(name)
        last = config.num_hidden_layers - 1
        for start in range(0, last, 3):
            stop = min(start + 3, last)
            model = _model_slice(weights, config, index, start, stop, adapter)
            for rows, styles, batch in [(probe, (0,), 2), (test, (0, 1), 4)]:
                for style in styles:
                    for condition in ("A", "B", "C"):
                        for pos in range(0, len(rows), batch):
                            subset = rows[pos : pos + batch]
                            path = directory / _key(subset, style, condition)
                            x, _, positions, valid = _layout(
                                subset, style, condition, tokenizer.pad_token_id
                            )
                            with torch.no_grad():
                                hidden = (
                                    model.model.embed_tokens(x)
                                    if start == 0
                                    else load_file(path)["h"].to("mps")
                                )
                                rotary = model.model.rotary_emb(hidden, positions)
                                for layer in model.model.layers[start:stop]:
                                    hidden = layer(
                                        hidden,
                                        attention_mask=valid[:, None, None, :],
                                        position_ids=positions,
                                        position_embeddings=rotary,
                                        use_cache=False,
                                    )[0]
                                pending = path.with_suffix(".part")
                                save_file(
                                    {"h": hidden.cpu().contiguous()}, str(pending)
                                )
                                pending.replace(path)
                            if pos // batch % 12 == 0:
                                torch.mps.synchronize()
                                torch.mps.empty_cache()
            del model, layer, hidden
            gc.collect()
            torch.mps.empty_cache()
        skeleton = _model_slice(
            weights, config, index, last, last + 1, adapter, last=True
        )
        model = LastBlock()
        model.model = skeleton.model
        model.config = config
        model.lm_head = skeleton.lm_head

        def readout(model, rows, style, condition, pad):
            cached = load_file(directory / _key(rows, style, condition))["h"].to("mps")
            _, lens, positions, valid = _layout(rows, style, condition, pad)
            rotary = model.model.rotary_emb(cached, positions)
            h = model.model.layers[-1](
                cached,
                attention_mask=valid[:, None, None, :],
                position_ids=positions,
                position_embeddings=rotary,
                use_cache=False,
            )[0]
            selected = h[torch.arange(len(rows), device="mps"), lens - 2]
            return model.lm_head(model.model.norm(selected)).float()

        yield model, tokenizer, readout
