import os
import sys

import pytest
import torch

from bellows.native import address, kernel
from bellows.planes import mapping, release


def test_round_trip_and_fused_gemv():
    k = kernel()
    torch.manual_seed(7)
    groups = 256
    w = torch.randn((64, 128), dtype=torch.bfloat16)
    w[0, :32] = 0
    w[0, 2] = -0.0
    w[0, 32:34] = torch.tensor([1e-25, 1e5], dtype=w.dtype)
    b = bytearray(18 * groups)
    r = bytearray(48 * groups)
    d = bytearray(16 * groups)
    assert not k.encode(w.data_ptr(), address(b), address(r), groups, 2)
    decoded = torch.empty_like(w)
    k.decode(address(b), address(r), decoded.data_ptr(), groups, 16, 2)
    assert torch.equal(w.view(torch.int16), decoded.view(torch.int16))
    k.narrow(address(b), address(r), address(d), groups, 2)
    x = torch.randn(128)
    out = torch.empty(64)
    for bits, p in [(4, 0), (8, address(d))]:
        k.decode(address(b), p, decoded.data_ptr(), groups, bits, 2)
        k.gemv(address(b), p, x.data_ptr(), out.data_ptr(), 64, 128, 2)
        torch.testing.assert_close(out, decoded.float() @ x, atol=0.12, rtol=0.005)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux accounting")
def test_release(tmp_path):
    from bellows.verify import sample

    size = int(os.environ.get("BELLOWS_RECLAIM_MIB", "64")) << 20
    with (tmp_path / "plane").open("w+b") as f:
        f.truncate(size)
        buf = mapping(f.fileno(), 0, size)
        high = sample()
        release(buf, f.fileno(), (0, size), "anon")
        low = sample()
        for name in ("Rss", "Pss", "Anonymous"):
            assert high[name] - low[name] > size * 0.95
        assert high["Swap"] == low["Swap"] == 0
        if "BELLOWS_RECLAIM_MIB" in os.environ:
            assert low["MemAvailable"] - high["MemAvailable"] > size * 0.5


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="needs preadv")
def test_direct_and_bounded_fallback(tmp_path, monkeypatch):
    import errno

    from bellows import planes

    pattern = bytes(range(256)) * ((planes.BLOCK + 4096) // 256)
    file = tmp_path / "aligned"
    file.write_bytes(pattern)
    with file.open("rb") as f:
        direct = planes.open_direct(f.fileno())
        try:
            buf = mapping(f.fileno(), 0, len(pattern), direct=direct)
            with buf:
                assert buf[:] == pattern
        finally:
            if direct is not None:
                os.close(direct)
        read = os.preadv
        evicted = []

        def unsupported(fd, *args):
            if fd == -1:
                raise OSError(errno.EINVAL, "unaligned direct I/O")
            return read(fd, *args)

        monkeypatch.setattr(os, "preadv", unsupported)
        monkeypatch.setattr(
            planes, "discard", lambda fd, start, n: evicted.append((start, n))
        )
        with mapping(f.fileno(), 0, len(pattern), direct=-1) as buf:
            assert buf[:] == pattern
        assert evicted == [(0, planes.BLOCK), (planes.BLOCK, 4096)]
