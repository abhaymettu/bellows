"""One contiguous base region and one contiguous layer-ordered refinement region."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from .deps import EMBED, PLE, inventory
from .native import address, kernel

MAGIC = b"BELLOWS1"
PAGE = 16384  # also an integer number of Linux x86 pages
CHUNK = 262144  # groups


def align(n):
    return (n + PAGE - 1) // PAGE * PAGE


def layout(meta):
    dense = {k: v for k, v in meta["tensors"].items() if k not in (PLE, EMBED)}
    ordered = sorted(
        dense.items(), key=lambda kv: (kv[1]["tail"], kv[1]["layer"], kv[0])
    )
    pos = 0
    for plane, stride in [("base", 18), ("ref", 48)]:
        for key, t in ordered:
            n = math.prod(t["shape"])
            if len(t["shape"]) == 1 and plane == "ref":
                continue
            size = n // 32 * stride if len(t["shape"]) == 2 else n * 2
            t[plane] = [pos, size]
            pos += align(size)
    return pos


def identity(f):
    s = os.fstat(f.fileno())
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def fingerprint(f):
    f.seek(0)
    return hashlib.file_digest(f, "sha256").hexdigest()


def pack(snapshot, dest, threads=4):
    meta = inventory(snapshot)
    end = layout(meta)
    path = Path(snapshot) / "model.safetensors"
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    k = kernel()
    with path.open("rb") as src, tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        meta["identity"] = identity(src)
        meta["sha256"] = fingerprint(src)
        blob = Path(os.readlink(path)).name if path.is_symlink() else ""
        if len(blob) == 64 and blob != meta["sha256"]:
            raise ValueError(
                f"source digest differs from snapshot blob name {blob} {meta['sha256']}"
            )
        staging = Path(tmp) / "pack"
        with staging.open("w+b", buffering=0) as out:
            out.truncate(end)
            for key, t in meta["tensors"].items():
                if "base" not in t:
                    continue
                src.seek(t["source"])
                if "ref" not in t:
                    out.seek(t["base"][0])
                    out.write(src.read(t["base"][1]))
                    continue
                groups = math.prod(t["shape"]) // 32
                for g in range(0, groups, CHUNK):
                    n = min(groups - g, CHUNK)
                    raw = bytearray(src.read(n * 64))
                    if len(raw) != n * 64:
                        raise EOFError(key)
                    base, ref = bytearray(18 * n), bytearray(48 * n)
                    if k.encode(address(raw), address(base), address(ref), n, threads):
                        raise ValueError(f"nonfinite weights in {key}")
                    # Check every reconstructed bit before publishing an artifact.
                    check = bytearray(n * 64)
                    k.decode(
                        address(base), address(ref), address(check), n, 16, threads
                    )
                    if raw != check:
                        raise ArithmeticError(f"round-trip failed at {key} group {g}")
                    for data, plane, stride in [(base, "base", 18), (ref, "ref", 48)]:
                        out.seek(t[plane][0] + g * stride)
                        if out.write(data) != len(data):
                            raise OSError("incomplete write")
            if identity(src) != meta["identity"]:
                raise OSError("source changed during packing")
            out.seek(end)
            footer = json.dumps(meta, separators=(",", ":")).encode()
            out.write(footer + len(footer).to_bytes(8, "little") + MAGIC)
            os.fsync(out.fileno())
        os.link(staging, dest)
    return meta


def manifest(f):
    f.seek(-16, 2)
    n = int.from_bytes(f.read(8), "little")
    if f.read(8) != MAGIC or not 0 < n < 16_000_000:
        raise ValueError("invalid Bellows artifact")
    pos = f.seek(-16 - n, 2)
    meta = json.loads(f.read(n))
    if meta["version"] != 1 or layout(meta) != pos:
        raise ValueError("incompatible Bellows layout")
    return meta
