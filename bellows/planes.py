"""Bounded scratch, explicit mappings and fused low-precision GEMV."""

import errno
import mmap
import os
import threading

import torch
from torch import nn

from .native import address, kernel

BF = torch.bfloat16
BLOCK = 4 << 20


def open_direct(fd):
    """Use a separate open description so metadata reads stay buffered."""
    if hasattr(os, "O_DIRECT") and hasattr(os, "preadv"):
        try:
            return os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_DIRECT)
        except OSError as e:
            if e.errno not in (
                errno.ENOENT,
                errno.EINVAL,
                errno.EACCES,
                errno.EPERM,
                errno.EOPNOTSUPP,
            ):
                raise
    return None


def discard(fd, pos, size):
    if hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, pos, size, os.POSIX_FADV_DONTNEED)
        except OSError as e:
            if e.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                raise


def read_into(fd, pos, target, cancel=None, *, direct=None, stream=False):
    """Fill anonymous pages directly from the file, with bounded cancellation."""
    with memoryview(target) as view:
        offset = 0
        while offset < len(view):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("load cancelled")
            chunk = view[offset : offset + BLOCK]
            try:
                at = pos + offset
                n = None
                # Only aligned anonymous mappings are passed with a direct fd.
                if direct is not None and not (at % 4096 or len(chunk) % 4096):
                    try:
                        n = os.preadv(direct, [chunk], at)
                    except OSError as e:
                        if e.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                            raise
                        direct = None
                if n is None:
                    if hasattr(os, "preadv"):
                        n = os.preadv(fd, [chunk], at)
                    else:
                        data = os.pread(fd, len(chunk), at)
                        n = len(data)
                        chunk[:n] = data
                    if stream and n:
                        discard(fd, at, n)
                if not n:
                    raise EOFError("short plane read")
                offset += n
            finally:
                chunk.release()


def mapping(fd, pos, size, backing="anon", cancel=None, direct=None):
    if backing == "file":
        buf = mmap.mmap(fd, size, access=mmap.ACCESS_COPY, offset=pos)
        try:
            if hasattr(buf, "madvise"):
                buf.madvise(mmap.MADV_WILLNEED)
            for start in range(0, size, BLOCK):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("load cancelled")
                buf[start : min(size, start + BLOCK) : mmap.PAGESIZE]
        except BaseException:
            buf.close()
            raise
    else:
        buf = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        try:
            if hasattr(mmap, "MADV_HUGEPAGE") and size >= (2 << 20):
                buf.madvise(mmap.MADV_HUGEPAGE)
            read_into(fd, pos, buf, cancel, direct=direct, stream=backing == "anon")
        except BaseException:
            buf.close()
            raise
    return buf


def release(buf, fd, region, backing):
    buf.close()  # munmap is synchronous, including anonymous private pages
    if backing == "file":
        discard(fd, *region)


class Workspace:
    def __init__(self, threads):
        self.kernel = kernel()
        self.threads = threads
        self.owner = threading.get_ident()
        self.tile = torch.empty(2 << 20, dtype=BF)


class Matrix(nn.Module):
    def __init__(self, t, workspace, fd, backing, high, direct=None):
        super().__init__()
        self.t = t
        self.ws = workspace
        self.fd = fd
        self.backing = backing
        self.high = high
        self.direct = direct
        self.base = mapping(fd, *t["base"], backing, direct=direct)
        self.ref = None
        self.active = False

    def load(self, cancel):
        pos, size = self.t["ref"]
        if self.high == "bf16":
            return mapping(self.fd, pos, size, self.backing, cancel, self.direct)
        # The background loader shares cores with generation. Only use
        # the full compute team for synchronous Q8 conversion.
        threads = self.ws.threads if threading.get_ident() == self.ws.owner else 1
        out = mmap.mmap(-1, size // 3, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        try:
            with mmap.mmap(
                -1, min(size, 65536 * 48), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            ) as tmp:
                for g in range(0, size // 48, 65536):
                    n = min(65536, size // 48 - g)
                    with memoryview(tmp)[: n * 48] as chunk:
                        read_into(
                            self.fd,
                            pos + g * 48,
                            chunk,
                            cancel,
                            direct=self.direct,
                            stream=self.backing == "anon",
                        )
                    self.ws.kernel.narrow(
                        address(self.base, g * 18),
                        address(tmp),
                        address(out, g * 16),
                        n,
                        threads,
                    )
            return out
        except BaseException:
            out.close()
            raise

    def drop(self):
        if self.ref is not None:
            old, self.ref = self.ref, None
            release(old, self.fd, self.t["ref"], self.backing)

    def forward(self, x):
        rows, cols = self.t["shape"]
        if x.shape[-1] != cols or x.dtype != BF or x.device.type != "cpu":
            raise ValueError("expected CPU BF16 input with the packed width")
        bits = 4 if not self.active else 16 if self.high == "bf16" else 8
        base = address(self.base)
        ref = address(self.ref) if self.active else 0
        ws = self.ws
        if bits != 16 and x.numel() == cols:
            xf = x.contiguous().float()
            y = torch.empty(rows, dtype=torch.float32)
            ws.kernel.gemv(
                base, ref, xf.data_ptr(), y.data_ptr(), rows, cols, ws.threads
            )
            return y.to(BF).view(*x.shape[:-1], rows)
        # Keep the original BF16 reduction order (a float dot rounded once
        # to BF16 can differ by one ULP, which matters at the next layer).
        step = ws.tile.numel() // cols // 32 * 32
        if not step:
            raise ValueError("matrix too wide")
        out = torch.empty((*x.shape[:-1], rows), dtype=BF)
        for row in range(0, rows, step):
            n = min(step, rows - row)
            g = row * cols // 32
            weight = ws.tile[: n * cols].view(n, cols)
            delta = ref + g * (48 if bits == 16 else 16) if ref else 0
            ws.kernel.decode(
                base + 18 * g,
                delta,
                weight.data_ptr(),
                n * cols // 32,
                bits,
                ws.threads,
            )
            out[..., row : row + n] = nn.functional.linear(x, weight)
        return out


class Projection(nn.Module):
    def __init__(self, head, tail):
        super().__init__()
        self.head, self.tail = head, tail

    def forward(self, x):
        return torch.cat((self.head(x), self.tail(x)), dim=-1)


class Rows(nn.Module):
    def __init__(self, t, fd, scale):
        super().__init__()
        self.t = t
        self.fd = fd
        self.scale = torch.tensor(scale, dtype=BF)
        self.read_bytes = 0

    def forward(self, ids):
        count, width = self.t["shape"]
        size = width * 2
        buf = bytearray(ids.numel() * size)
        for i, index in enumerate(ids.flatten().tolist()):
            if not 0 <= index < count:
                raise IndexError(index)
            read_into(
                self.fd,
                self.t["source"] + size * index,
                memoryview(buf)[i * size : (i + 1) * size],
            )
            self.read_bytes += size
        return torch.frombuffer(buf, dtype=BF).view(*ids.shape, width) * self.scale
