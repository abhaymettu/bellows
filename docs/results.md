# Bellows Evaluation Results

This document records three separate experiments against `google/gemma-4-E4B-it` (`revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, `transformers==5.27.1`) and an isolated Linux cgroup v2 synthetic workload:

1. **Real Gemma 4 E4B on Linux CPU**: physical OS memory reclaim, post-shrink anonymous-memory fault-in, transition stalls, and exact state recovery across strong rivals ([docs/data/e4b_cpu_summary.csv](data/e4b_cpu_summary.csv)).
2. **12-layer synthetic Gemma 4 in an isolated Linux cgroup v2**: live automatic `--pressure` response during four concurrent `g++ -O2` compilations under a hard `1,152 MiB` zero-swap cap ([docs/data/isolated_build_summary.csv](data/isolated_build_summary.csv)).
3. **Real Gemma 4 E4B on an NVIDIA L4 GPU**: executable single-function Python edit utility across 60 original tasks × 7 arms (420 runs) using coexisting decoded weight banks (no physical GPU reclaim measured; [docs/data/edits_outcomes.csv](data/edits_outcomes.csv), [docs/data/edits_manifest_summary.json](data/edits_manifest_summary.json)).

Utility, OS memory reclaim, stalls, and exact state recovery are reported separately. Binary units (`MiB`, `GiB`, powers of `1,024`) are used for OS and tensor footprints; decimal `GB` is noted where raw byte counts are shown.

## 1. Automated KV-Dependency Cut (Gemma 4 E4B)

Command: `python -m bellows audit <snapshot>` ([bellows/deps.py](../bellows/deps.py))

| Region | Size (BF16) | Share of active dense text | Residency |
|---|---:|---:|---|
| `embed_tokens_per_layer.weight` | 5.250 GiB (`5,637,144,576 B`) | excluded (out-of-core) | Exact single-row `pread` per token |
| Layer-0 `embed_tokens.weight` input lookup | 1.250 GiB (`1,342,177,280 B`) | excluded (out-of-core; tied output weights in `lm_head`) | Exact single-row `pread` (`5 KiB/token`) |
| Multimodal towers + ignored shared-layer K/V | 0.994 GiB | excluded | Never loaded |
| **KV-writing head** (layers `0–22`, layer `23` `input_layernorm`/`k_proj`/`v_proj`/`k_norm`/`v_norm`, PLE proj rows `0–22`) | **4.098 GiB** | **47.38%** | Always BF16 in RAM |
| **Zero-KV-write shrinkable tail** (layer `23` `q_proj`/`o_proj`/MLP/PLE, layers `24–41` `kv_mode="reuse"`, PLE proj rows `23–41`, `lm_head`) | **4.552 GiB** | **52.62%** | Progressive 16.5-bit (`4.5`-bit Q4 base stays resident + `12`-bit exact BF16 residual evictable) |

In layer `23`, `q_proj` executes before `k_proj`/`v_proj`, but `k_proj`, `v_proj`, `k_norm`, and `v_norm` depend only on `input_layernorm(hidden_states)` and are independent of `q_proj`. Active dense text payload is `8.651 GiB` (`9,288,882,260 B`) in BF16; progressive high mode is `8.793 GiB` (`9,441,622,100 B`), progressive low (`tail4`) is `5.379 GiB` (`5,775,865,940 B`), and the evictable refinement payload is `3,665,756,160 B` = **`3,495.94 MiB`** (`3.414 GiB`).

## 2. Real Gemma 4 E4B on Linux CPU (4 Threads): Per-Run Reclaim & Rivals

Reported runs (per-run records in [docs/data/e4b_cpu_summary.csv](data/e4b_cpu_summary.csv)); commands in [eval/README.md](../eval/README.md) and [RUNTIME.md](../RUNTIME.md).

### Native Bellows (`tail` policy) broken down by actual run

| Run | RSS / PSS Released | Shrink Time | Restore Time | Post-Shrink Competitor | Cgroup / `MemAvailable` & Exactness |
|---|---:|---:|---:|---|---|
| **44-tok JSON, `O_DIRECT`** (`eval.alternatives --methods native-tail --pressure auto --backing anon --cold-expand`) | **3,495.94 MiB** | **255.24 ms** | **2.89 s** cold sync | `3,495.02 MiB` in **2.67 s** (`0` swap, `0` major faults) | `+3,212.65 MiB` `MemAvailable`, `-3,507.70 MiB` cgroup, `+0.73 MiB` RSS peak over H; `0.0` err, `100%` KV, `0` replay |
| **10-tok runtime trial, `O_DIRECT`** | **3,495.94 MiB** | **73.46–96.46 ms** | **3.31 s** sync / **3.25 s** async (`0.50 ms` dispatch) | none | `+3,338–3,506 MiB` `MemAvailable`, `+3,444–3,585 MiB` cgroup cold-restore peak; 5 tokens streamed mid-async (`0→8→14→18→19` of 20 groups high); `1.16` high / `2.17` low tok/s; `0` swap, `0` `VmHWM` growth; `0.0` err, `100%` KV, `0` replay |
| **44-tok JSON, buffered cached** | **3,495.94 MiB** | **98.96 ms** | **1.88 s** warm (`1.86 s` warm / `5.46 s` cold pair) | `3,495.02 MiB` in **2.46 s** (`0` swap, `0` major faults) | `+3,398.82 MiB` `MemAvailable`, `-3,504.23 MiB` cgroup; cold buffered restore spiked cgroup `+6,771 MiB`; `0.0` err, `100%` KV, `0` replay |
| **76-tok debug, `O_DIRECT`** | **3,495.94 MiB** | **175.97 ms** | **2.89 s** cold sync | none | `0.0` err, `100%` KV, `0` replay |
| **713-tok coding edit, `O_DIRECT`** (2 cycles crossing `sliding_window=512`) | **3,495.94 MiB** | **147.97–203.16 ms** | **2.92–2.94 s** cold sync | none | All 5 recovered rows and every KV digest exact (`0.0` err, `0` replay) |

### Head-to-Head Alternatives on the Matched 44-Token JSON Prompt (8 Predicted Tokens)

| Strategy | RSS Released | Replayed Tokens | Transition / Restore Time | Max Recovered Logit Error | Post-Recovery KV Match | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Bellows native `tail` (`O_DIRECT`)** | **3,495.94 MiB** | **0** | **2.89 s** cold restore (`255.24 ms` shrink) | **0.0** | **100%** | `+3,212.65 MiB` `MemAvailable`, `-3,507.70 MiB` cgroup |
| Naive full-model hot-swap | 6,643 MiB | 0 | — | 5.328125 | 0% | Corrupted every post-recovery KV digest despite matching greedy top-1 |
| Full shrink + suffix-only KV repair | 6,643 MiB | 3 | **8.15 s** (3-tok suffix repair) | 0.0 | 100% | Exact on the matched 8-prediction prompt |
| In-process unload + reload + full replay | in-process unload | 93 (across both switches) | **42.30 s** restore (`26.78 s` first switch) | 0.0 | 100% | Unloads model and cache in-process, then reloads and replays |
| OS demand-paging (`madvise`/`fadvise`, no shrink) | 8,866 MiB | 0 | **16.87 s** first token (incl. eviction) | 0.0 | 100% | Only `+404 MiB` `MemAvailable`; re-faulted `9.29 GB` (`1,246` major faults) |
| File-backed `mmap` refinement (`--backing file`) | 3,496 MiB | 0 | `1,347 ms` shrink | 0.0 | 100% | Rejected: `MemAvailable` changed `-23 MiB` |
| Static quantization (Q8 / Q4 / 2-bit) | fixed | 0 | — | permanent drift | — | Mean KL: Q8 `7.3e-5`, Q4 `3.06e-3`; 2-bit collapsed (`0/8` top-1) |

*Separate longer-suffix measurement*: on a separate 53-prediction run replaying a 48-token low-mode suffix, full shrink + suffix-only repair took **51.73 s** (`0.0` error). In an exploratory `N=45` compute-only crossover sweep (`eval/crossover.py`), sequential suffix repair first crossed batched full replay around `K/N ≈ 0.42–0.44` (the first of four observed crossings across the sweep, and batched replay did not match single-token cache bit-for-bit across the nine refined points).

## 3. Isolated Competing-Build Survival (12-Layer Synthetic Gemma 4, Linux Cgroup v2)

Commands ([docs/data/isolated_build_summary.csv](data/isolated_build_summary.csv)):
```sh
python -m examples.pressure_demo --large --cap-mib 1152 --fixed --trace /tmp/fixed.jsonl
python -m examples.pressure_demo --large --cap-mib 1152 --trace /tmp/auto.jsonl
```

Both trials run a 12-layer synthetic Gemma 4 model alongside four parallel `g++ -O2` compilations (`examples/concordance/`) inside a disposable `systemd-run --user --scope` with `MemoryMax=1152M`, `MemorySwapMax=0`, and `OOMPolicy=stop`.

| Measurement | Fixed BF16 (`--fixed`) | Bellows (automatic pressure, default) |
|---|---:|---:|
| Competing Make build | **Failed (exit 2 at `0.48 s`)** | **Passed (exit 0 in `1.39 s`, verified binary)** |
| OOM kills | 1 (`SIGKILL` on inference) | **0** |
| Peak cgroup memory | 1,152 MiB | **1,076.6 MiB** |
| Tokens generated during build | 0 | **17** |
| RSS / PSS returned on shrink | 0 MiB | **471.13 MiB** (`53.6 ms` from first sampled low to unmap) |
| Async restore completion | — | **314.5 ms** (`2.05 ms` dispatch) |
| Full-trace KV match / high BF16 max error / replay | — | **29/29 exact / 0.0 / 0** |

*Limit*: Uses synthetic weights and token-boundary headroom polling. Longer single-forward prefills and steeper allocation bursts require wider headroom margins.

## 4. Executable Single-Function Python Edit Utility Under Pressure (60 Tasks, Real Gemma 4 E4B, NVIDIA L4)

Command: `python -m eval.edit_bench --colab --batch-size 4 --verify-all --out /content/edits` ([eval/EDITS.md](../eval/EDITS.md))

Evaluated `google/gemma-4-E4B-it` (greedy, `max_new_tokens=384`, eager attention, deterministic CUDA on an NVIDIA L4 23 GB, native C++ vs Torch decoded weight parity `0.0`) across **60 original executable single-function Python edit tasks** (15 each: `bugfix`, `debug`, `feature`, `algorithm`; `60/60` gold pass, `60/60` starter fail) × **7 arms** = **420 runs**. All 420 sanitized per-task outcomes, manifest metadata, and exact statistics are tracked in [docs/data/edits_outcomes.csv](data/edits_outcomes.csv), [docs/data/edits_manifest_summary.json](data/edits_manifest_summary.json), [docs/data/edits_utility.csv](data/edits_utility.csv), [docs/data/edits_pairs_all.csv](data/edits_pairs_all.csv), [docs/data/edits_recovery.csv](data/edits_recovery.csv), and [docs/data/edits_failure_after_recovery.csv](data/edits_failure_after_recovery.csv).

All paired 95% bootstrap confidence intervals below use the shipped `eval.edit_stats.paired` procedure (10,000 resamples, `seed=753`), paired with unadjusted exploratory two-sided exact McNemar p-values.

### Utility, Exact Recovery, and Paired Comparisons (`n = 60`, seed 753)

| Arm | Pressure Window(s) | Logical Payload | Passed (Wilson 95% CI) | By Category (`bug/dbg/alg/feat`) | Δ vs `bf16` (95% boot CI, McNemar p) | Δ vs `static-q4` (95% boot CI, McNemar p) | Exact Recovery (`kv_match`, `max_abs`, `KL`) | Replayed Tokens |
|---|---|---:|---:|---|---:|---:|---|---:|
| `bf16` | none | 8.65 GiB (9.29 GB) | **9 / 60** (15.0% [8.1%, 26.1%]) | 5 / 4 / 0 / 0 | baseline | +11.7 pp [+5.0, +20.0], p = 0.0156 | — | 0 |
| `static-tail4` | always tail Q4 | 5.38 GiB (5.78 GB) | **10 / 60** (16.7% [9.3%, 28.0%]) | 6 / 4 / 0 / 0 | +1.7 pp [-3.3, +8.3], p = 1.000 | **+13.3 pp [+5.0, +21.7], p = 0.0078** | — | 0 |
| `bellows-multi` | `[24,72)+[104,152)` | 8.79 ↔ 5.38 GiB | **9 / 60** (15.0% [8.1%, 26.1%]) | 5 / 3 / 1 / 0 | 0.0 pp [-8.3, +8.3], p = 1.000 | **+11.7 pp [+5.0, +20.0], p = 0.0156** | **116/116** (`0.0`, `0.0`) | **0** |
| `bellows-early` | `[16, 112)` | 8.79 ↔ 5.38 GiB | **7 / 60** (11.7% [5.8%, 22.2%]) | 4 / 3 / 0 / 0 | -3.3 pp [-11.7, +5.0], p = 0.6875 | +8.3 pp [+1.7, +16.7], p = 0.0625 | **59/59** (`0.0`, `0.0`) | **0** |
| `bellows-mid` | `[48, 144)` | 8.79 ↔ 5.38 GiB | **7 / 60** (11.7% [5.8%, 22.2%]) | 4 / 3 / 0 / 0 | -3.3 pp [-8.3, 0.0], p = 0.5000 | +8.3 pp [+1.7, +16.7], p = 0.0625 | **57/57** (`0.0`, `0.0`) | **0** |
| `full-q4-pressure` | `[48, 144)` + replay | 8.65 ↔ 2.43 GiB | **6 / 60** (10.0% [4.7%, 20.1%]) | 2 / 3 / 1 / 0 | -5.0 pp [-13.3, +3.3], p = 0.4531 | +6.7 pp [+1.7, +13.3], p = 0.1250 | — | **36,132** (602.2/task) |
| `static-q4` | always full Q4 | 2.43 GiB (2.61 GB) | **2 / 60** (3.3% [0.9%, 11.4%]) | 1 / 1 / 0 / 0 | **-11.7 pp [-20.0, -5.0], p = 0.0156** | baseline | — | 0 |

### Failure After Exact Recovery (`diverged_during_low` with `≥ 20` low tokens)

| Arm | Diverged in Mode L | `bf16` Passed | Failed Despite Exact Recovery | Failed Task IDs |
|---|---:|---:|---:|---|
| `bellows-early` | 58 / 60 | 9 | **4 / 9** | `paths`, `utf8_chunks`, `checkpoint`, `moving_mean` |
| `bellows-mid` | 58 / 60 | 8 | **2 / 8** | `paths`, `moving_mean` |
| `bellows-multi` | 59 / 60 | 9 | **3 / 9** | `paths`, `checkpoint`, `moving_mean` |

Every failed recovery case above had `kv_match=True`, `max_abs=0.0`, and `kl=0.0` at restoration. Full extracted code for `moving_mean` is saved in [docs/data/moving_mean_excerpt.txt](data/moving_mean_excerpt.txt): at token 28 during Mode L, `bellows-early` emitted one extra leading space (`     window = deque(maxlen=width)`), locking in an `IndentationError` that bit-exact BF16 restoration at token 112 could not erase. Conversely, divergence during Mode L occasionally shifted a failing `bf16` run into a passing edit (`reservations` and `aliases` on `bellows-early`/`bellows-multi`, `grid_route` on `bellows-multi`).

### Benchmark Limits

- **Baseline ceiling & statistical precision**: `google/gemma-4-E4B-it` at `max_new_tokens=384` (greedy, thinking disabled) solved `9/60` tasks (`0/15` feature, `0/15` algorithm; `34/60` hit the token budget). Paired 95% CIs vs `bf16` span `[-11.7, +5.0] pp` (`bellows-early`), `[-8.3, 0.0] pp` (`bellows-mid`), and `[-8.3, +8.3] pp` (`bellows-multi`); p-values are exploratory and unadjusted for multiple comparisons.
- **No matched-size control for `static-tail4` vs `static-q4`**: `static-tail4` (`10/60`, `5.38 GiB`) both protects the KV-writing head in BF16 *and* uses a larger payload than `static-q4` (`2/60`, `2.43 GiB`). This benchmark does not isolate layer placement from parameter-bit budget.
- **Why `static-q8` was omitted on L4**: `eval/edit_model.py` keeps BF16, decoded Q4, and optional decoded Q8 banks resident concurrently in GPU VRAM, which exceeds the 23 GB L4 cap when `--q8` is enabled.
- **Simulated switching on GPU**: GPU runs measure logical payload and state/utility behavior using coexisting decoded banks; physical Linux OS reclaim was measured separately on CPU (Sections 2 and 3).
