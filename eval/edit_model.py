"""Dense BF16 GPU/CPU simulation of Bellows' decoded matrices and dependency cut."""

import json
import math

import torch
from safetensors.torch import save_file
from torch import nn
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

from bellows import deps

from .reference import BF, PLE, Reference, Source


def synthetic(path):
    torch.manual_seed(753)
    raw = {
        "vocab_size": 320,
        "vocab_size_per_layer_input": 320,
        "hidden_size": 64,
        "hidden_size_per_layer_input": 32,
        "num_hidden_layers": 6,
        "num_kv_shared_layers": 2,
        "head_dim": 32,
        "global_head_dim": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 128,
        "sliding_window": 32,
        "layer_types": ["sliding_attention", "full_attention"] * 3,
    }
    cfg = Gemma4TextConfig(**raw)
    cfg._attn_implementation = "eager"
    model = Gemma4ForCausalLM(cfg).to(BF).eval()
    path.mkdir(exist_ok=True, parents=True)
    save_file(
        {deps.PREFIX + k: v for k, v in model.model.state_dict().items()},
        path / "model.safetensors",
    )
    (path / "config.json").write_text(json.dumps({"text_config": raw}))
    return path


def decoded(weight, bits):
    """Mirror encode/narrow/decode, including ties, literal groups and signed zeros."""
    if bits not in (4, 8) or weight.dtype != BF or weight.shape[-1] % 32:
        raise ValueError("expected BF16 groups of 32 and bits 4/8")
    out = torch.empty_like(weight, memory_format=torch.contiguous_format)
    src = weight.reshape(-1, 32)
    dst = out.view(-1, 32)
    invalid = torch.zeros((), device=weight.device, dtype=torch.bool)
    for start in range(0, len(src), 65536):
        x = src[start : start + 65536]
        mag = x.view(torch.int16) & 32767
        peak = mag.amax(1, keepdim=True)
        invalid |= (peak >= 0x7F80).any()
        literal = peak - mag.masked_fill(mag == 0, 32767).amin(1, keepdim=True) > 3966
        maximum = peak.view(BF).float()
        denominator = maximum.masked_fill(peak == 0, 1).double()
        absolute = mag.view(BF).double()

        def rounded(n, denominator=denominator, absolute=absolute):
            mul = torch.full_like(denominator, n) / denominator
            return (absolute * mul + 0.5).int()

        code = rounded(7)
        if bits == 8:
            code *= 16
            code += (rounded(112) - code).clamp(-8, 7)
        high_nibble = (mag >> 12).int()
        code = torch.where(
            literal,
            high_nibble if bits == 4 else (high_nibble * 16 - 8).clamp_min(0),
            code,
        )
        code = torch.where(x.view(torch.int16) < 0, -code, code)
        divisor = torch.full_like(maximum, 7 if bits == 4 else 112)
        scale = (maximum / divisor).masked_fill(literal, 0)
        dst[start : start + len(x)] = (code.float() * scale).to(BF)
    if invalid.item():
        raise ValueError("nonfinite weight")
    return out


def parity(device):
    """Run also on the actual inference device before accepting results."""
    from bellows.native import address, kernel

    w = torch.randn((2048, 32), generator=torch.Generator().manual_seed(241), dtype=BF)
    w[0] = 0
    w[1, :3] = torch.tensor([1e-20, 1e4, -0.0], dtype=BF)
    w[2] = torch.arange(-16, 16)
    w[2, 0] = 112
    w[3] = torch.tensor([-7, 0.5, -1.5, 2.5] * 8)
    groups = len(w)
    base, ref, delta = (bytearray(n * groups) for n in [18, 48, 16])
    k = kernel()
    if k.encode(w.data_ptr(), address(base), address(ref), groups, 2):
        raise ValueError("native encoding failed")
    k.narrow(address(base), address(ref), address(delta), groups, 2)
    errors = {}
    for bits, detail in [(4, 0), (8, address(delta))]:
        expected = torch.empty_like(w)
        k.decode(address(base), detail, expected.data_ptr(), groups, bits, 2)
        actual = decoded(w.to(device), bits).cpu()
        errors[str(bits)] = (expected.float() - actual.float()).abs().max().item()
        if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
            raise ArithmeticError(f"Q{bits} native mismatch: {errors}")
    return errors


def logical_bytes(meta):
    """Active packed payload, no alignment, cache, or input tables."""
    totals = {
        "bf16": 0,
        "tail4": 0,
        "full4": 0,
        "full8": 0,
        "progressive_high": 0,
        "progressive_low": 0,
    }
    excluded = {}
    for name, t in meta["tensors"].items():
        count = math.prod(t["shape"])
        if name in (deps.EMBED, deps.PLE):
            excluded[name] = 2 * count
            continue

        def size(stride, count=count, t=t):
            return count // 32 * stride if len(t["shape"]) == 2 else 2 * count

        totals["bf16"] += size(64)
        totals["tail4"] += size(18 if t["tail"] else 64)
        totals["full4"] += size(18)
        totals["full8"] += size(34)
        totals["progressive_high"] += size(66 if t["tail"] else 64)
        totals["progressive_low"] += size(18 if t["tail"] else 64)
    return {
        "active_payload_bytes": totals,
        "excluded_input_table_bytes": excluded,
        "physical_reclaim_bytes": None,
        "method": "Dense decoded banks coexist. Packed payload only.",
    }


class Engine:
    def __init__(self, snapshot, device, q8=False):
        self.meta = deps.inventory(snapshot)
        tensors = self.meta["tensors"]
        self.device = torch.device(device)
        source = Source(snapshot)
        self.cfg = source.config
        ref = Reference(source, mapped=True)
        self.ple = source.weight(PLE, ref.mapping)
        self.model = ref.model
        self.model.model.embed_tokens = self.model.model.embed_tokens_per_layer = (
            nn.Identity()
        )
        self.model.to(device)
        self.embedding = self.model.lm_head.weight
        self.banks = {}
        seen = set()
        for key, module in self.model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            name = key.removeprefix("model.") + ".weight"
            hi = module.weight
            lo = nn.Parameter(decoded(hi, 4), requires_grad=False)
            if name == deps.PROJ:
                end = tensors["ple_head"]["shape"][0]
                mixed = nn.Parameter(
                    torch.cat((hi[:end], lo[end:])), requires_grad=False
                )
                seen.update(["ple_head", "ple_tail"])
            else:
                mixed = lo if tensors[name]["tail"] else hi
                seen.add(name)
            bank = {"bf16": hi, "tail4": mixed, "full4": lo}
            if q8:
                bank["full8"] = nn.Parameter(decoded(hi, 8), requires_grad=False)
            self.banks[module] = bank
        expected = {k for k, v in tensors.items() if len(v["shape"]) == 2} - {
            deps.EMBED,
            deps.PLE,
        }
        if seen != expected:
            raise ValueError(f"matrix coverage mismatch: {seen ^ expected}")
        self.mode = "bf16"
        self.scales = [
            torch.tensor(dim**0.5, device=device, dtype=BF)
            for dim in (self.cfg.hidden_size, self.cfg.hidden_size_per_layer_input)
        ]
        source.file.close()

    def switch(self, mode):
        if self.mode != mode:
            for module, bank in self.banks.items():
                module.weight = bank[mode]
            self.mode = mode

    def forward(self, ids, mask, positions, cache=None):
        # The exact input table remains tied to the high lm_head even in full4.
        x = (
            nn.functional.embedding(ids.to(self.device), self.embedding)
            * self.scales[0]
        )
        p = nn.functional.embedding(ids, self.ple).to(self.device) * self.scales[1]
        out = self.model(
            inputs_embeds=x,
            per_layer_inputs=p.view(*ids.shape, self.cfg.num_hidden_layers, -1),
            cache=cache,
            attention_mask=mask,
            position_ids=positions,
            use_cache=True,
            logits_to_keep=1,
        )
        return out.logits[:, -1].float(), out.cache
