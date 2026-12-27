"""Local C++ extension build. Pointers never outlive the caller's tensor or mapping."""

import ctypes as C
import hashlib
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path


@lru_cache
def kernel():
    source = Path(__file__).with_name("kernel.cpp")
    root = Path(os.environ.get("BELLOWS_CACHE", Path.home() / ".cache/bellows"))
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    name = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    lib = root / f"kernel-{name}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=root) as staging:
            target = Path(staging) / "kernel.so"
            subprocess.run(
                [
                    os.getenv("CXX", "g++"),
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-O3",
                    "-march=native",
                    "-fopenmp",
                    str(source),
                    "-o",
                    str(target),
                ],
                check=True,
            )
            target.replace(lib)
    k = C.CDLL(str(lib))
    ptr, n, i = C.c_void_p, C.c_long, C.c_int
    k.encode.argtypes = k.narrow.argtypes = [ptr, ptr, ptr, n, i]
    k.decode.argtypes = [ptr, ptr, ptr, n, i, i]
    k.gemv.argtypes = [ptr, ptr, ptr, ptr, i, i, i]
    k.encode.restype = i
    k.narrow.restype = k.decode.restype = k.gemv.restype = None
    return k


def address(buffer, offset=0):
    return C.addressof(C.c_char.from_buffer(buffer, offset))
