# AGENTS.md

Bellows is a Linux/CPU runtime and evaluation suite for shrinking a running Gemma 4 language model under memory pressure and restoring exact BF16 precision without replaying the KV cache.

## Repository layout

- `bellows/` — Core runtime and codec:
  - `deps.py` — Automated `Gemma4TextModel` KV-dependency analyzer and 8-class source-hash guard.
  - `kernel.cpp`, `native.py` — Native C++17 x86-64 AVX2/FMA/F16C/OpenMP progressive 4.5-bit + 12-bit BF16 decode/GEMV kernels.
  - `planes.py`, `artifact.py` — Packed `.bellows` file format, private anonymous `mmap`/`munmap` reclaim, and `O_DIRECT` refinement refill.
  - `runtime.py` — Streaming `Runtime` (`prefill`, `step`, `shrink`, `expand`, `wait`, `stats`, async layer-by-layer restore).
  - `control.py`, `__main__.py` — CLI (`audit`, `pack`, `generate`, `control`), `SIGUSR1`/`SIGUSR2`, Unix datagram socket, and cgroup-v2-aware `--pressure` watcher.
  - `verify.py` — Post-run Hugging Face BF16 reference verifier.
- `examples/` — Offline isolated cgroup competing-build demo (`pressure_demo.py` + 4-file C++ `concordance/` workload).
- `eval/` — Independent oracle, Linux OS-reclaim & rival baselines (`eval/README.md`), and 60-task executable Python code-edit benchmark (`eval/EDITS.md`, `edit_*.py`).
- `tests/` — Automated unit, codec parity, runtime exactness, edit-benchmark, and isolated pressure tests.
- `docs/` — Hero SVGs (`hero.svg`, `hero-small.svg`), quantitative summary (`results.md`), and sanitized run data (`data/`).

## Setup, run, and verify

Requires Linux x86-64 (AVX2/FMA/F16C), Python 3.11+, `torch>=2.5`, `transformers==5.27.1`, `g++` (C++17 + OpenMP), GNU Make, `libseccomp` + `zoneinfo` data (for edit-benchmark tests), and `pytest`.

```sh
python -m pip install -e . pytest
python -m pytest -q tests/
python -m examples.pressure_demo
```

Run `python -m pytest` (not bare `pytest`) from the checkout root so `eval/` is importable alongside the installed `bellows` package.

To run the opt-in live systemd cgroup integration test (Linux cgroup v2 with delegated memory controller):

```sh
BELLOWS_ISOLATED=1 python -m pytest -q tests/test_pressure_isolated.py
```

## Invariants to preserve

1. **Zero-KV-write cut**: Never shrink a layer or projection whose output feeds a written KV cache entry without updating `bellows/deps.py` and re-verifying exactness. Always validate `source_sha256` against the audited `transformers` classes.
2. **Exact recovery without replay**: After `H -> L -> H`, recovered BF16 logits (`max_abs == 0.0`, `KL == 0.0`) and all KV cache SHA-256 digests must match an unmodified Hugging Face BF16 forward over the exact emitted token sequence with `replayed_tokens == 0`.
3. **Real OS-visible reclaim**: Refinement planes must use private anonymous memory (unmapped via `buf.close()` on shrink) and `O_DIRECT` (with per-chunk `POSIX_FADV_DONTNEED` fallback) on refill. Do not replace with buffered `pread` (double-charges Linux cgroup `memory.current`) or file-backed `mmap` (fails `MemAvailable`).
4. **Honest measurements**: Keep utility, OS memory reclaim, stalls, and exact state recovery separate. Keep model weights and large artifacts outside version control.
