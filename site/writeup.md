# Bellows: Shrinking a Local LLM Under Memory Pressure Without Replaying the KV Cache

A local language model and a parallel C++ build compete for the same RAM. Keeping full BF16 weights resident risks an out-of-memory kill when compilation spikes, while running permanently at whole-model 4-bit quantization degrades code-edit quality. Bellows splits `google/gemma-4-E4B-it` at its KV-cache dependency boundary so the runtime can unmap its refinement plane mid-generation to hand OS-usable RAM back, continue generating at 4.5-bit precision, and reload exact BF16 weights via `O_DIRECT` without replaying a single token of the KV cache.

Three separate experiments measure distinct parts of that claim: (1) real Gemma 4 E4B on Linux CPU released **3,495.94 MiB** (`3.41 GiB`) RSS/PSS across five runs (`73.5–96.5 ms` in the 10-token runtime trial; `255.2 ms` in the 44-token direct-I/O JSON run before a separate anonymous-memory process faulted `3,495.02 MiB` cleanly); (2) a 12-layer synthetic Gemma 4 model survived four concurrent `g++ -O2` compilations inside an isolated `1,152 MiB` zero-swap cgroup where fixed BF16 triggered an OOM kill on inference; and (3) real Gemma 4 E4B on an NVIDIA L4 verified **232 / 232** bit-exact recoveries across 60 executable single-function Python edit tasks using coexisting decoded weight banks (no physical GPU reclaim measured).

## Where zero-replay shrinking comes from

In Gemma 4 E4B (`transformers==5.27.1`), layers `24–41` reuse KV caches written by earlier layers (`kv_mode="reuse"`). In layer `23`, `q_proj` executes before `k_proj` and `v_proj`, but `k_proj`, `v_proj`, `k_norm`, and `v_norm` depend only on `input_layernorm(hidden_states)` and are independent of `q_proj`. An automated analyzer ([`bellows/deps.py`](https://github.com/abhaymettu/bellows/blob/main/bellows/deps.py)) checks the known Gemma 4 topology and hashes eight selected `transformers` classes so load time fails closed if those classes drift:

- **Out-of-core input lookups**: `embed_tokens_per_layer` (`5.250 GiB`) and layer-0 `embed_tokens` (`1.250 GiB`, `5 KiB/token`, tied to output `lm_head`) are read directly by row from the original snapshot in all modes.
- **KV-writing head (4.098 GiB, 47.38% of active dense text weights)**: layers `0–22`, layer `23` `input_layernorm`/`k_proj`/`v_proj`/`k_norm`/`v_norm`, and PLE projection rows `0–22` stay BF16 in RAM.
- **Zero-KV-write tail (4.552 GiB, 52.62%)**: layer `23` post-KV weights (`q_proj`, `o_proj`, MLP, PLE), layers `24–41`, PLE rows `23–41`, and `lm_head` never write a KV cache entry.

Because the KV cache only ever sees exact BF16 values from the head, quantizing the tail changes sampled tokens during pressure without corrupting cached keys or values. Bellows packs each shrinkable weight into a single **16.5-bit lossless progressive format** ([`bellows/kernel.cpp`](https://github.com/abhaymettu/bellows/blob/main/bellows/kernel.cpp)): a resident **4.5-bit** sign-magnitude Q4 base plane (`18 B / 32 weights`) plus an evictable **12-bit** exact BF16 prediction-error residual (`48 B / 32 weights`). Native x86-64 AVX2/FMA/OpenMP kernels reconstruct BF16 with `0.0` max absolute error.

## Real OS reclaim requires anonymous pages and `O_DIRECT`

Allocator statistics and process RSS drops can mislead about whether another process actually receives RAM. Measuring real `google/gemma-4-E4B-it` on Linux CPU against cgroup v2 and host `MemAvailable` counters eliminated two intuitive designs ([`docs/data/e4b_cpu_summary.csv`](https://github.com/abhaymettu/bellows/blob/main/docs/data/e4b_cpu_summary.csv)):

- **File-backed `mmap` failed `MemAvailable`**: advising or unmapping file-backed refinement pages dropped `3,496 MiB` of process RSS, but host `MemAvailable` moved `-23 MiB` and shrink took `1,347 ms`.
- **Buffered `pread` double-charged cgroups on cold restore**: reloading `3.41 GiB` of refinement planes into anonymous memory through the Linux page cache spiked cgroup `memory.current` by `+6,771 MiB`.

Switching to private anonymous mappings (closed via `munmap` on shrink; `madvise` applied at map time) paired with `O_DIRECT` on 4 KiB-aligned packed planes fixed both. Across the five CPU runs, shrink returned `3,495.94 MiB` in `73.46–96.46 ms` (10-token runtime trial, where async restore dispatched in `0.50 ms` and finished in `3.25 s` while streaming 5 tokens, cgroup cold-restore peak `+3,444–3,585 MiB`, decode `2.17` low vs `1.16` high tok/s), `98.96 ms` (buffered JSON cached run), `175.97 ms` (76-token debug), `147.97–203.16 ms` (713-token two-cycle edit crossing `sliding_window=512`), and `255.24 ms` (the matched direct-I/O JSON competitor run below).

| Matched 44-tok JSON prompt (8 predictions, Gemma 4 E4B, 4 CPU threads) | RSS Released | Transition / Restore Time | Max Logit Error | Replayed Tokens |
|---|---:|---:|---:|---:|
| **Bellows native `tail` (`O_DIRECT`)** | **3,495.94 MiB** (255.24 ms shrink) | **2.89 s** cold restore | **0.0** | **0** |
| Naive full-model hot-swap | 6,643 MiB | — | 5.328 | 0 (0% KV match) |
| Full shrink + suffix KV repair | 6,643 MiB | 8.15 s (3-tok suffix) | 0.0 | 3 |
| In-process unload + reload + full replay | in-process | 42.30 s restore (+26.78 s first switch) | 0.0 | 93 |
| OS demand-paging (no shrink) | 8,866 MiB (+404 MiB `MemAvailable`) | 16.87 s first token (`1,246` faults) | 0.0 | 0 |

In the matched direct-I/O JSON run (`+3,212.65 MiB` `MemAvailable`, `-3,507.70 MiB` cgroup), a separate process immediately faulted in `3,495.02 MiB` of anonymous RAM in `2.67 s` (`0` major faults, `0` swap; `2.46 s` in the earlier cached run). Separately, on a longer 53-prediction run replaying 48 tokens, suffix repair took `51.73 s`; in an exploratory `N=45` compute sweep, sequential suffix repair first crossed batched full replay around `K/N ≈ 0.42–0.44` (first of four observed crossings, with non-identical batched cache digests).

## Surviving a real competing C++ build (synthetic 12-layer model)

To test live automatic pressure control against a real compiler without risking the host, [`examples/pressure_demo.py`](https://github.com/abhaymettu/bellows/blob/main/examples/pressure_demo.py) runs a **12-layer synthetic Gemma 4 model** alongside four parallel `g++ -O2` compilations inside a disposable `systemd-run --user --scope` capped at `MemoryMax=1152M` with `MemorySwapMax=0` and `OOMPolicy=stop` ([`docs/data/isolated_build_summary.csv`](https://github.com/abhaymettu/bellows/blob/main/docs/data/isolated_build_summary.csv)).

| Measurement (1,152 MiB cap, 0 swap, synthetic 12-layer model) | Fixed BF16 (`--fixed`) | Bellows (automatic pressure, default) |
|---|---:|---:|
| Competing Make build | **Failed (exit 2 at 0.48 s)** | **Passed (exit 0 in 1.39 s)** |
| OOM kills | 1 (`SIGKILL` on inference) | **0** |
| Peak cgroup memory | 1,152 MiB | **1,076.6 MiB** |
| Tokens generated during build | 0 | **17** |
| RSS / PSS returned | 0 MiB | **471.13 MiB** (53.6 ms to unmap) |
| Full-trace KV / high BF16 max error / replay | — | **29/29 exact / 0.0 / 0** |

## Do executable Python edits still pass after a stretch under pressure?

Exact recovery conditioned on the emitted token prefix cannot undo a bad token written while the model was shrunk. To measure developer utility on code edits, we evaluated `google/gemma-4-E4B-it` across **60 original executable single-function Python edit tasks** (15 each: `bugfix`, `debug`, `feature`, `algorithm`; `60/60` gold pass, `60/60` starter fail) and **7 arms** (420 runs on an NVIDIA L4 using coexisting decoded weight banks, greedy, `max_new_tokens=384`, `--verify-all`). Sanitized per-task outcomes and exact seed-753 paired intervals are tracked in [`docs/data/edits_outcomes.csv`](https://github.com/abhaymettu/bellows/blob/main/docs/data/edits_outcomes.csv) and [`docs/data/edits_pairs_all.csv`](https://github.com/abhaymettu/bellows/blob/main/docs/data/edits_pairs_all.csv).

| Arm | Logical Payload | Passed (Wilson 95% CI) | Δ vs `bf16` (seed-753 95% CI, McNemar p) | Δ vs `static-q4` (seed-753 95% CI, McNemar p) | Exact Recovery | Replayed Tokens |
|---|---:|---:|---:|---:|---|---:|
| `bf16` | 8.65 GiB | 9 / 60 (15.0% [8.1%, 26.1%]) | baseline | +11.7 pp [+5.0, +20.0], p = 0.0156 | — | 0 |
| `static-tail4` | 5.38 GiB | 10 / 60 (16.7% [9.3%, 28.0%]) | +1.7 pp [-3.3, +8.3], p = 1.000 | **+13.3 pp [+5.0, +21.7], p = 0.0078** | — | 0 |
| `bellows-multi` | 8.79 ↔ 5.38 GiB | 9 / 60 (15.0% [8.1%, 26.1%]) | 0.0 pp [-8.3, +8.3], p = 1.000 | **+11.7 pp [+5.0, +20.0], p = 0.0156** | **116/116 (`0.0`)** | 0 |
| `bellows-early` | 8.79 ↔ 5.38 GiB | 7 / 60 (11.7% [5.8%, 22.2%]) | -3.3 pp [-11.7, +5.0], p = 0.6875 | +8.3 pp [+1.7, +16.7], p = 0.0625 | **59/59 (`0.0`)** | 0 |
| `bellows-mid` | 8.79 ↔ 5.38 GiB | 7 / 60 (11.7% [5.8%, 22.2%]) | -3.3 pp [-8.3, 0.0], p = 0.5000 | +8.3 pp [+1.7, +16.7], p = 0.0625 | **57/57 (`0.0`)** | 0 |
| `full-q4-pressure` | 8.65 ↔ 2.43 GiB | 6 / 60 (10.0% [4.7%, 20.1%]) | -5.0 pp [-13.3, +3.3], p = 0.4531 | +6.7 pp [+1.7, +13.3], p = 0.1250 | — | **36,132** |
| `static-q4` | 2.43 GiB | 2 / 60 (3.3% [0.9%, 11.4%]) | **-11.7 pp [-20.0, -5.0], p = 0.0156** | baseline | — | 0 |

Two results stood out when inspecting the raw failing edits:

- **Whole-model Q4 collapsed (`2/60`), while keeping the head in BF16 (`static-tail4`, `10/60`) did not**: `static-q4` hit the 384-token budget on `54/60` tasks (`28` syntax errors) and trailed `bf16` (`p = 0.0156`), `bellows-multi` (`p = 0.0156`), and `static-tail4` (`p = 0.0078`; unadjusted exploratory McNemar tests; `bellows-early` and `bellows-mid` each gave `p = 0.0625`). Because `static-tail4` (`5.38 GiB`) also carries more bits than `static-q4` (`2.43 GiB`), this benchmark does not isolate layer placement from parameter-bit budget.
- **Exact state recovery still lost 2–4 of 8–9 passing edits after pressure divergence**: across all `232/232` GPU recovery boundaries, Bellows matched BF16 with `0.0` logit error and `100%` KV equality (`0` replay vs `36,132` replayed tokens for `full-q4-pressure`). Even so, `4/9` diverging `bf16` passes failed on `bellows-early` (`2/8` on `bellows-mid`, `3/9` on `bellows-multi`). In [`moving_mean_excerpt.txt`](https://github.com/abhaymettu/bellows/blob/main/docs/data/moving_mean_excerpt.txt), Mode L emitted one extra leading space at token 28 (`     window = deque(maxlen=width)`); bit-exact BF16 restoration at token 112 could not erase the `IndentationError` already in the output.

## Limits

- **`static-tail4` scored at or above Bellows on single-turn edits**: dynamic restoration (`7–9/60`) did not beat keeping the tail permanently at 4.5-bit (`10/60`, paired `p = 0.25–1.0`) on these 60 short single-turn edits. If a host never wants to spare `3.41 GiB` for BF16 refinement planes, `static-tail4` is simpler. Bellows earns its complexity when you want exact BF16 on idle turns plus OS reclaim during bursts.
- **Low baseline pass rate and wide intervals**: `google/gemma-4-E4B-it` at `max_new_tokens=384` (greedy, thinking disabled) solved `9/60` tasks (`0/15` feature, `0/15` algorithm; `34/60` hit the budget), leaving paired 95% CIs vs `bf16` spanning `[-11.7, +5.0] pp` (early), `[-8.3, 0.0] pp` (mid), and `[-8.3, +8.3] pp` (multi).
- **Separate experiments, omitted `static-q8`, and prefill stalls**: the L4 edit run omitted `static-q8` because the evaluator holds BF16, decoded Q4, and optional decoded Q8 banks concurrently in VRAM (exceeding 23 GB); the isolated `1,152 MiB` competing-build proof used 12-layer synthetic weights rather than real E4B; and token-boundary polling cannot interrupt a single long prefill forward (713-token CPU prefill took `190 s`).

## Try it

The offline build-survival demo and automated test suite require no downloaded model weights once dependencies are installed (Linux x86-64 AVX2/FMA/F16C, Python 3.11+, cgroup v2 with systemd user manager, GNU Make, `g++` with OpenMP, `libseccomp`, and `zoneinfo`):

```sh
git clone https://github.com/abhaymettu/bellows.git
cd bellows
python -m pip install -e . pytest
python -m examples.pressure_demo
python -m pytest -q tests/
```

Full tables, sanitized per-task outcomes, and reproduction commands are in [docs/results.md](https://github.com/abhaymettu/bellows/blob/main/docs/results.md).
