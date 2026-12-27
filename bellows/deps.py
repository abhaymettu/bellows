"""Derive the cut from Gemma's live modules and verify the checkpoint inventory."""

import hashlib
import inspect
import json
import math
import re
from pathlib import Path

import torch
from transformers.models.gemma4 import modeling_gemma4 as hf

PREFIX = "model.language_model."
EMBED = "embed_tokens.weight"
PLE = "embed_tokens_per_layer.weight"
PROJ = "per_layer_model_projection.weight"
LM = "lm_head.weight"
FINAL_INPUTS = ("input_layernorm.", "self_attn.k_", "self_attn.v_")


def graph(raw, attn="eager"):
    cfg = hf.Gemma4TextConfig(**raw)
    cfg._attn_implementation = attn
    if (
        cfg.enable_moe_block
        or cfg.attention_k_eq_v
        or cfg.attention_bias
        or cfg.use_bidirectional_attention
        or not cfg.tie_word_embeddings
        or not cfg.hidden_size_per_layer_input
        or cfg.sliding_window < 2
        or cfg.vocab_size_per_layer_input != cfg.vocab_size
        or set(cfg.layer_types) != {"full_attention", "sliding_attention"}
        or any(
            cfg.rope_parameters[k]["rope_type"] != t
            for k, t in [
                ("full_attention", "proportional"),
                ("sliding_attention", "default"),
            ]
        )
    ):
        raise ValueError("requires dense causal Gemma 4 text with PLE and tied weights")
    with torch.device("meta"):
        model = hf.Gemma4TextModel(cfg)
    return model


def inspect_graph(model):
    cfg = model.config
    first = cfg.num_hidden_layers - cfg.num_kv_shared_layers
    stores = {}
    reads = {}
    writers = []
    for i, (layer, mode) in enumerate(
        zip(model.layers, cfg.kv_sharing_modes, strict=True)
    ):
        a = layer.self_attn
        produces = all(hasattr(a, x) for x in ("k_proj", "v_proj", "k_norm", "v_norm"))
        empty = all(not hasattr(a, x) for x in ("k_proj", "v_proj", "k_norm", "v_norm"))
        if (
            a.is_kv_shared_layer != (mode == "reuse")
            or a.store_full_length_kv != (mode == "store")
            or (i < first and not produces)
            or (i >= first and not empty)
            or a.sliding_window != (cfg.sliding_window if a.is_sliding else None)
        ):
            raise ValueError(f"unrecognized cache graph at layer {i}")
        if mode == "reuse":
            reads[str(i)] = stores[a.layer_type]
        else:
            writers.append(i)
            if mode == "store":
                stores[a.layer_type] = i
    if writers != list(range(first)) or not reads or not writers:
        raise ValueError("expected a nonempty writer prefix and reuse suffix")
    # Record the audited implementation to detect library drift at load time.
    classes = [
        type(cfg),
        type(model),
        hf.Gemma4TextDecoderLayer,
        hf.Gemma4TextAttention,
        hf.Gemma4TextMLP,
        hf.Gemma4TextRotaryEmbedding,
        hf.Gemma4RMSNorm,
        hf.DynamicCache,
    ]
    digest = hashlib.sha256(
        "".join(map(inspect.getsource, classes)).encode()
    ).hexdigest()
    return {
        "writers": writers,
        "stores": stores,
        "reads": reads,
        "window": cfg.sliding_window,
        "rope": cfg.rope_parameters,
        "source_sha256": digest,
    }


def source_header(f):
    size = int.from_bytes(f.read(8), "little")
    if not 0 < size < 100_000_000:
        raise ValueError("bad safetensors header")
    data = f.read(size)
    return json.loads(data), size + 8, hashlib.sha256(data).hexdigest()


def inventory(snapshot):
    snapshot = Path(snapshot)
    config = json.loads((snapshot / "config.json").read_text())
    raw = config["text_config"]
    model = graph(raw)
    report = inspect_graph(model)
    cut = report["writers"][-1]
    path = snapshot / "model.safetensors"
    with path.open("rb") as f:
        header, start, digest = source_header(f)
    text = {
        k.removeprefix(PREFIX): v for k, v in header.items() if k.startswith(PREFIX)
    }
    state = model.state_dict()
    ignored = sorted(text.keys() - state.keys())
    for name in ignored:
        match = re.fullmatch(
            r"layers\.(\d+)\.self_attn\.[kv]_(?:proj|norm)\.weight", name
        )
        if not match or match[1] not in report["reads"]:
            raise ValueError(f"unknown text tensor {name}")
    if "lm_head.weight" in header or not config.get("tie_word_embeddings", True):
        raise ValueError("untied checkpoint")
    tensors = {}

    def add(key, shape, offset, layer, tail):
        if len(shape) == 2 and key not in (EMBED, PLE) and shape[1] % 32:
            raise ValueError(f"{key} input width must be divisible by 32")
        tensors[key] = {
            "shape": list(shape),
            "source": offset,
            "layer": layer,
            "tail": tail,
        }

    for name, value in state.items():
        src = text[name]
        lo, hi = src["data_offsets"]
        if (
            src["dtype"] != "BF16"
            or tuple(src["shape"]) != tuple(value.shape)
            or hi - lo != value.numel() * 2
            or lo < 0
            or start + hi > path.stat().st_size
        ):
            raise ValueError(f"unexpected tensor {name}")
        offset = start + lo
        if name == PROJ:
            # PLE projection RMS is across the final dimension only.
            # Rows for cut..end never reach a writer.
            width = value.shape[1]
            rows = cut * model.config.hidden_size_per_layer_input
            add("ple_head", [rows, width], offset, -1, False)
            add(
                "ple_tail",
                [value.shape[0] - rows, width],
                offset + 2 * rows * width,
                cut,
                True,
            )
        elif name.startswith("layers."):
            _, idx, part = name.split(".", 2)
            i = int(idx)
            add(
                name,
                value.shape,
                offset,
                i,
                i > cut or (i == cut and not part.startswith(FINAL_INPUTS)),
            )
        elif name in (EMBED, PLE, "per_layer_projection_norm.weight", "norm.weight"):
            add(name, value.shape, offset, -1, name == "norm.weight")
            if name == EMBED:
                add(LM, value.shape, offset, len(model.layers), True)
        else:
            raise ValueError(name)
    report.update(
        ignored=ignored,
        ignored_bytes=sum(math.prod(text[k]["shape"]) * 2 for k in ignored),
    )
    for tail, key in [(False, "head_bytes"), (True, "tail_bytes")]:
        report[key] = sum(
            2 * math.prod(t["shape"])
            for k, t in tensors.items()
            if t["tail"] == tail and k not in (EMBED, PLE)
        )
    return {
        "version": 1,
        "snapshot": str(snapshot.absolute()),
        "config": raw,
        "header_sha256": digest,
        "audit": report,
        "tensors": tensors,
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(inventory(sys.argv[1]), indent=2))
