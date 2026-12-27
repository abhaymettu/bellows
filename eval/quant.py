"""Block-quantized linear alternatives for x86-64 Linux with AVX2, FMA and F16C."""

import ctypes as ct
import functools
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from torch import nn

from .reference import BF, EMBED


@functools.lru_cache(maxsize=1)
def backend():
    with tempfile.TemporaryDirectory() as d:
        lib = str(Path(d) / "blocks.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-mavx2",
                "-mf16c",
                "-mfma",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("blocks.cpp")),
                "-o",
                lib,
            ],
            check=True,
        )
        api = ct.CDLL(lib)
    ptr, integer = ct.c_void_p, ct.c_int
    api.pack.argtypes = [ptr, ptr, ct.c_int64, integer]
    api.compute.argtypes = [ptr, integer, integer, ptr, ptr, integer]
    api.pack.restype = api.compute.restype = None
    return api


def pack(weight, bits):
    if (
        bits not in (2, 4, 8)
        or weight.dtype != BF
        or not weight.is_contiguous()
        or weight.shape[1] % 32
    ):
        raise ValueError("Expected block-aligned BF16 weights")
    data = torch.empty(weight.numel() // 32 * (4 * bits + 2), dtype=torch.uint8)
    backend().pack(weight.data_ptr(), data.data_ptr(), weight.numel() // 32, bits)
    return data


class Packed(nn.Module):
    def __init__(self, data, shape, bits):
        super().__init__()
        self.data, self.shape, self.bits = data, shape, bits

    def forward(self, x):
        rows, cols = self.shape
        if x.shape[-1] != cols or x.device.type != "cpu":
            raise ValueError("Expected CPU activations")
        vec = x.numel() == cols
        out = torch.empty(rows if vec else (rows, cols), dtype=torch.float32)
        inp = x.float().contiguous()
        backend().compute(
            self.data.data_ptr(),
            rows,
            cols,
            out.data_ptr(),
            inp.data_ptr() if vec else None,
            self.bits,
        )
        if vec:
            return out.view(*x.shape[:-1], rows).to(x.dtype)
        return nn.functional.linear(inp, out).to(x.dtype)


def eligible(model, tail):
    first = model.model.first_kv_shared_layer_idx
    for name, module in model.named_modules():
        if (
            not isinstance(module, nn.Linear)
            or module.bias is not None
            or module.in_features % 32
        ):
            continue
        if tail and name != "lm_head":
            parts = name.split(".")
            if parts[:2] != ["model", "layers"]:
                continue
            index = int(parts[2])
            if index < first - 1 or (
                index == first - 1 and parts[-1] in ("k_proj", "v_proj")
            ):
                continue
        yield name + ".weight"


class Archive:
    """Write once offline, then read only the selected layers into anonymous RAM."""

    def __init__(self, source, directory, bits):
        from transformers import Gemma4ForCausalLM

        self.source, self.bits = source, bits
        with torch.device("meta"):
            shell = Gemma4ForCausalLM(source.config)
        self.keys = list(eligible(shell, False))
        self.tail = list(eligible(shell, True))
        self.entries = {}
        total = 0
        for key in self.keys:
            _, size, shape = source.entries[EMBED if key == "lm_head.weight" else key]
            length = size // 64 * (4 * bits + 2)
            self.entries[key] = (total, length, shape)
            total += length
        stat = os.fstat(source.file.fileno())
        path = (
            Path(directory) / f"blocks-v1-{stat.st_ino}-{stat.st_mtime_ns}-q{bits}.bin"
        )
        backend()
        if not path.exists():
            tmp = path.with_suffix(f".{os.getpid()}.part")
            with tmp.open("wb") as f:
                for key in self.keys:
                    weight = source.weight(key)
                    for chunk in weight.split(4096):
                        f.write(pack(chunk, bits).numpy())
                    del chunk, weight
            tmp.replace(path)
        if path.stat().st_size != total:
            raise OSError(path)
        self.file = path.open("rb")

    def install(self, model, keys, low):
        for key in keys:
            name = key.removesuffix(".weight")
            offset, size, shape = self.entries[key]
            if low:
                buf = torch.empty(size, dtype=torch.uint8)
                if os.preadv(self.file.fileno(), [buf.numpy()], offset) != size:
                    raise OSError(key)
                module = Packed(buf, shape, self.bits)
            else:
                module = nn.Linear(
                    shape[1], shape[0], bias=False, device="meta", dtype=BF
                )
                module.weight = nn.Parameter(
                    self.source.weight(key), requires_grad=False
                )
            model.set_submodule(name, module)
