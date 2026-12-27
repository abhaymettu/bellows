# Bellows

When a compiler or test suite starts alongside a local language model, keeping full BF16 weights resident risks an out-of-memory kill, while running permanently at whole-model 4-bit quantization degrades code-edit quality. Bellows splits Gemma 4 at its KV-cache dependency boundary so the runtime can unmap its refinement plane mid-generation to return OS-usable RAM, continue decoding in 4.5-bit mode, and reload exact BF16 weights via `O_DIRECT` without replaying a single token of the KV cache.

Three separate experiments measure distinct parts of that claim: (1) real `google/gemma-4-E4B-it` on Linux CPU returned `3,495.94 MiB` (`3.41 GiB`) RSS/PSS across five runs (`73.5–96.5 ms` in the 10-token runtime trial; `255.2 ms` in the 44-token direct-I/O JSON run where a separate process faulted `3,495.02 MiB` afterward with zero swap); (2) a 12-layer **synthetic** Gemma 4 model survived four concurrent `g++ -O2` compilations inside an isolated `1,152 MiB` zero-swap cgroup where fixed BF16 triggered an OOM kill on inference; and (3) real Gemma 4 E4B on an NVIDIA L4 verified `232 / 232` bit-exact recoveries across 60 executable single-function Python edit tasks (simulated switching with coexisting weight banks; no GPU reclaim measured).

<p>
  <picture>
    <source media="(max-width: 767px)" srcset="docs/hero-small.svg">
    <img src="docs/hero.svg" alt="Isolated 1,152 MiB cgroup with zero swap running a 12-layer synthetic Gemma 4 model alongside four parallel g++ -O2 jobs. Under fixed BF16 (--fixed), inference receives SIGKILL (OOM kill) and Make stops (exit 2) at 0.48 s with 0 build tokens. Under Bellows (automatic pressure mode), unmapping the refinement plane (Q4 base stays resident) returns 471 MiB RSS in 53.6 ms, 17 tokens run during the build while Make passes (exit 0) in 1.39 s, and async reload finishes in 314.5 ms with 29/29 trace KV digests exact, 0.0 high-mode logit error, and 0 replayed tokens.">
  </picture>
</p>

## When to use Bellows — and when `static-tail4` is simpler

Across 60 original executable single-function Python edit tasks on `google/gemma-4-E4B-it` (420 runs, sanitized per-task outcomes in [docs/data/edits_outcomes.csv](docs/data/edits_outcomes.csv)):

- **Whole-model 4-bit (`static-q4`, `2.43 GiB`) collapsed**: **2 / 60** (`3.3%`) vs uninterrupted `bf16` (`8.65 GiB`) at **9 / 60** (`15.0%`, exploratory unadjusted McNemar `p = 0.0156`).
- **Permanent mixed precision (`static-tail4`, `5.38 GiB`) scored 10 / 60 (`16.7%`)**: keeping the KV-writing head in BF16 and the zero-KV-write tail permanently at 4.5-bit beat `static-q4` (`p = 0.0078`, though `static-tail4` also uses more bits, so this does not isolate layer placement from model size) and scored at or above Bellows' dynamic schedules (`7–9 / 60`, paired `p = 0.25–1.0`). If you never want to spare the extra `3.41 GiB` for BF16 refinement planes, `static-tail4` is simpler and requires no runtime switching.
- **Reach for Bellows** when you want unmodified BF16 precision (`0.0` logit error relative to HF BF16) while the machine is idle, and automatic OS memory reclaim during bursts without restarting or replaying the KV cache.

## How it works

1. **Automated KV-boundary audit** ([`bellows/deps.py`](bellows/deps.py)): inspects `transformers==5.27.1` `Gemma4TextModel` and the snapshot header to separate the KV-writing head (`layers 0–22`, layer `23` `input_layernorm`/`k_proj`/`v_proj`/`k_norm`/`v_norm`, and PLE projection rows `0–22`: `4.098 GiB`) from the zero-KV-write tail (layer `23` post-KV `q_proj`/`o_proj`/MLP/PLE — `q_proj` runs before K/V, but K/V do not depend on `q_proj` — KV-reusing layers `24–41`, PLE rows `23–41`, and `lm_head`: `4.552 GiB`). `embed_tokens_per_layer` (`5.250 GiB`) and layer-0 `embed_tokens` input lookups (`1.250 GiB`, `5 KiB/token`) are read out-of-core by row from the original snapshot. At load time, `deps.py` verifies known Gemma 4 topology and hashes eight selected `transformers` classes, failing closed on drift.
2. **16.5-bit lossless progressive layout** ([`bellows/kernel.cpp`](bellows/kernel.cpp), [`bellows/planes.py`](bellows/planes.py)): packs each shrinkable weight into a resident **4.5-bit** sign-magnitude Q4 base plane (`18 B / 32 weights`) plus an evictable **12-bit** exact BF16 prediction-error refinement plane (`48 B / 32 weights`), run by native AVX2/FMA/OpenMP kernels (`0.0` max abs error vs BF16).
3. **True Linux OS reclaim without cgroup double-charging** ([`bellows/planes.py`](bellows/planes.py), [`bellows/runtime.py`](bellows/runtime.py)): shrinking flips to the resident Q4 base plane and closes the private anonymous refinement mapping (`munmap`; `madvise` is applied when mapping). File-backed `mmap` was rejected because `MemAvailable` moved `-23 MiB` even after RSS dropped. Expanding reloads aligned refinement planes via `O_DIRECT` (falling back to per-chunk `POSIX_FADV_DONTNEED`), cutting the cold-restore cgroup `memory.current` peak from `+6,771 MiB` (buffered `pread`) to **`+3,444–3,585 MiB`**, synchronously or asynchronously layer-by-layer while tokens keep streaming (`0.50 ms` dispatch in the 10-token runtime trial).
4. **Cgroup-v2-aware pressure watcher** ([`bellows/control.py`](bellows/control.py)): monitors `min(host MemAvailable, visible cgroup v2 ancestor headroom)` between forwards, plus `SIGUSR1`/`SIGUSR2` and local Unix datagram socket commands (`low`/`high`).

## Measured results

Per-run CSVs, seed-753 bootstrap intervals, rival baselines, and sanitized task outcomes live in [docs/results.md](docs/results.md) and [docs/data/](docs/data/).

### Real Gemma 4 E4B on Linux CPU (4 threads, matched 44-tok JSON / 8 predictions)

| Check | Bellows `tail` (`O_DIRECT`) vs rival |
|---|---|
| Shrink reclaim | **3,495.94 MiB** (`3.41 GiB`) RSS/PSS in **255.2 ms** (10-tok trial: `73.5–96.5 ms`; file `mmap`: -23 MiB `MemAvailable`) |
| OS headroom | **+3,213 MiB** `MemAvailable`, **-3,508 MiB** cgroup (OS paging: +404 MiB, 1,246 faults, 16.87 s) |
| Post-shrink fault-in | Separate process faulted **3,495.02 MiB** in **2.67 s** (0 swap, 0 major faults) |
| Cold restore | **2.89 s** `O_DIRECT` sync (3-tok suffix repair: 8.15 s; in-process unload+replay: 42.30 s restore + 26.78 s first switch, 93 tokens) |
| Exact recovery | **0.0** logit diff, **0.0** KL, **100%** KV match, **0** replay (naive swap: 5.328 drift, 0% KV match) |

*Limits on CPU*: 713-token CPU prefill took 190 s (`148–203 ms` shrink, `2.92–2.94 s` restore across 2 cycles); token-boundary polling cannot interrupt a single long prefill forward; async loading (`0.50 ms` dispatch / `3.25 s` complete in the 10-tok trial) shares memory bandwidth with active decode; the E4B competitor process ran after shrink rather than concurrently during compilation.

### 60 executable single-function Python edits under pressure (Gemma 4 E4B, NVIDIA L4)

| Arm | Passed (95% CI) | Recovery / exploratory p |
|---|---:|---|
| `bf16` | **9/60** (15.0% [8.1, 26.1]) | baseline · 0 replay |
| `static-tail4` | **10/60** (16.7% [9.3, 28.0]) | p=1.0 vs bf16 · p=0.0078 vs q4 |
| `bellows-multi` | **9/60** (15.0% [8.1, 26.1]) | **116/116** exact · p=0.0156 vs q4 |
| `bellows-early` | **7/60** (11.7% [5.8, 22.2]) | **59/59** exact · p=0.0625 vs q4 |
| `bellows-mid` | **7/60** (11.7% [5.8, 22.2]) | **57/57** exact · p=0.0625 vs q4 |
| `full-q4-pressure` | **6/60** (10.0% [4.7, 20.1]) | **36,132** replayed tokens |
| `static-q4` | **2/60** (3.3% [0.9, 11.4]) | p=0.0156 vs bf16 |

**The catch with exact recovery**: across all **232 / 232** GPU recovery boundaries, Bellows matched BF16 bit-for-bit (`0.0` max abs, `0.0` KL, `100%` KV match, `0` replayed tokens) conditioned on the emitted prefix. Exact state recovery cannot erase bad tokens already written during Mode L: among the `8–9` tasks that `bf16` solved and that diverged under pressure, **2 to 4 still failed** after exact restoration (see [docs/data/moving_mean_excerpt.txt](docs/data/moving_mean_excerpt.txt): one stray leading space emitted at token 28 locked in an `IndentationError` that exact BF16 at token 112 could not undo).

*Limits on the edit suite*: `google/gemma-4-E4B-it` at `max_new_tokens=384` (greedy, thinking disabled) solved `9/60` edits (`0/15` feature, `0/15` algorithm; `34/60` hit the budget), leaving wide paired CIs vs `bf16` (`[-11.7, +5.0] pp` early, `[-8.3, 0.0] pp` mid, `[-8.3, +8.3] pp` multi; unadjusted McNemar p-values). `static-q8` was omitted on the 23 GB L4 because the evaluator keeps BF16, decoded Q4, and optional decoded Q8 banks resident concurrently in VRAM.

## Quickstart (runs offline after installing dependencies)

Requires Linux on x86-64 (AVX2/FMA/F16C for native kernels; cgroup v2 + systemd user manager for the isolated build demo; `libseccomp` and `zoneinfo` data for the edit-benchmark tests), Python 3.11+, `torch>=2.5`, `transformers==5.27.1`, GNU Make, and `g++` with OpenMP.

```sh
git clone https://github.com/abhaymettu/bellows.git
cd bellows
python -m pip install -e . pytest
python -m examples.pressure_demo
python -m pytest -q tests/
```

Captured output from `python -m examples.pressure_demo` (creates a temporary 6-layer synthetic Gemma 4 model, runs four parallel `g++ -O2` compilations inside an isolated 2,048 MiB swap-free scope, verifies exact full-trace KV and high-mode BF16 logits, then cleans up):

```text
Generating at BF16 under a 2048 MiB cap.
Building a word counter with four parallel compilers.
g++ -std=c++17 -O2   -c -o main.o main.cpp
g++ -std=c++17 -O2   -c -o histogram.o histogram.cpp
g++ -std=c++17 -O2   -c -o rank.o rank.cpp
g++ -std=c++17 -O2   -c -o tokenize.o tokenize.cpp
Headroom 1262.6 MiB. H → L
g++ main.o histogram.o rank.o tokenize.o -o concordance
Make exited 0.
Headroom 1466.7 MiB. L → loading
Checking against the BF16 reference.
Worker 0, peak 811.7 MiB, swap 0, events {'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0, 'oom_group_kill': 0}
Build exit 0 in 1.27s, output 'beta 2\nalpha 1\ngamma 1\n'
44 tokens during build, 139 total, 0 replayed
H → L released 54.5 MiB RSS in 8.8 ms. L → H took 91.6 ms asynchronously.
KV 139/139, high BF16 max error 0.0
```

For real Gemma 4 E4B CLI usage (`bellows audit`, `bellows pack`, `bellows generate --pressure`, Unix sockets, signals), see [RUNTIME.md](RUNTIME.md). For the independent OS-reclaim harness and 60-task edit benchmark, see [eval/README.md](eval/README.md) and [eval/EDITS.md](eval/EDITS.md).

## License

MIT ([LICENSE](LICENSE)).
