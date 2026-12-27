"""Single-shard Gemma 4 text-only BF16 reference with exact out-of-core input rows."""

import json
import mmap
import os
from pathlib import Path

import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

BF = torch.bfloat16
EMBED = "model.embed_tokens.weight"
PLE = "model.embed_tokens_per_layer.weight"


def tiny(directory):
    """Seeded, genuine shared sliding/full attention model for offline tests."""
    from safetensors.torch import save_file

    torch.manual_seed(31415)
    config = Gemma4TextConfig(
        vocab_size=320,
        vocab_size_per_layer_input=320,
        hidden_size=64,
        hidden_size_per_layer_input=16,
        num_hidden_layers=6,
        num_kv_shared_layers=2,
        head_dim=32,
        global_head_dim=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=128,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention"] * 3,
    )
    config._attn_implementation = "eager"
    model = Gemma4ForCausalLM(config).to(BF).eval()
    model.model.rotary_emb = Gemma4TextRotaryEmbedding(config)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config.to_json_file(directory / "config.json", use_diff=False)
    save_file(
        {"model.language_model." + k: v for k, v in model.model.state_dict().items()},
        directory / "model.safetensors",
    )
    return model


class Source:
    def __init__(self, directory):
        path = Path(directory)
        conf = json.loads((path / "config.json").read_text())
        self.config = Gemma4TextConfig(**conf.get("text_config", conf))
        self.config._attn_implementation = "eager"
        self.file = (path / "model.safetensors").open("rb", buffering=0)
        size = int.from_bytes(self.file.read(8), "little")
        header = json.loads(self.file.read(size))
        self.entries = {}
        for key, entry in header.items():
            if key.startswith("model.language_model."):
                if entry["dtype"] != "BF16":
                    raise ValueError(key)
                start, end = entry["data_offsets"]
                self.entries[key.replace("model.language_model.", "model.")] = (
                    8 + size + start,
                    end - start,
                    entry["shape"],
                )
        if not self.config.tie_word_embeddings:
            raise ValueError("Requires tied Gemma 4 embeddings")

    def weight(self, name, mapping=None):
        offset, size, shape = self.entries[EMBED if name == "lm_head.weight" else name]
        if mapping is not None:
            return torch.frombuffer(
                mapping, dtype=BF, count=size // 2, offset=offset
            ).view(shape)
        data = torch.empty(shape, dtype=BF)
        if (
            data.nbytes != size
            or os.preadv(self.file.fileno(), [data.view(torch.uint8).numpy()], offset)
            != size
        ):
            raise OSError(name)
        return data

    def rows(self, key, ids):
        offset, _, (n, width) = self.entries[key]
        data = torch.empty((len(ids), width), dtype=BF)
        buf = data.view(torch.uint8).numpy()
        for i, token in enumerate(ids):
            if not 0 <= token < n:
                raise ValueError(token)
            if (
                os.preadv(self.file.fileno(), [buf[i]], offset + token * width * 2)
                != 2 * width
            ):
                raise OSError(key)
        return data.unsqueeze(0)


class Reference:
    def __init__(self, source, mapped=False, skip=()):
        self.source = source
        cfg = source.config
        with torch.device("meta"):
            self.model = Gemma4ForCausalLM(cfg).to(BF)
        # Only nonpersistent buffers used by the HF text forward are RoPE.
        self.model.model.rotary_emb = Gemma4TextRotaryEmbedding(cfg)
        self.mapping = (
            mmap.mmap(source.file.fileno(), 0, access=mmap.ACCESS_COPY)
            if mapped
            else None
        )
        weights = {
            k: source.weight(k, self.mapping)
            for k in self.model.state_dict()
            if k not in (EMBED, PLE) and k not in skip
        }
        missing, unexpected = self.model.load_state_dict(
            weights, strict=False, assign=True
        )
        if set(missing) != {EMBED, PLE, *skip} or unexpected:
            raise ValueError((missing, unexpected))
        self.model.requires_grad_(False).eval()
        self.cache = None
        self.calls = []

    @torch.inference_mode()
    def forward(self, ids):
        cfg = self.source.config
        x = self.source.rows(EMBED, ids) * torch.tensor(cfg.hidden_size**0.5, dtype=BF)
        p = self.source.rows(PLE, ids) * torch.tensor(
            cfg.hidden_size_per_layer_input**0.5, dtype=BF
        )
        out = self.model(
            inputs_embeds=x,
            per_layer_inputs=p.view(1, len(ids), cfg.num_hidden_layers, -1),
            cache=self.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        self.cache = out.cache
        self.calls.append(len(ids))
        return out.logits[0, -1].float()
