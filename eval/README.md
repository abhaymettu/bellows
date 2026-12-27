# Independent Gemma 4 checks

Run from the repository root on Linux x86-64. These experiments use Python 3.12, CPU PyTorch, Transformers 5.27.1, safetensors, g++ with OpenMP, AVX2, FMA and F16C. No downloads or OS tuning. Set `TMPDIR` and `BELLOWS_CACHE` outside the checkout. Use a fresh output directory per experiment or distinct method and prompt pairs. Serialize large runs on the same host.

```sh
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$(mktemp -d)" BELLOWS_CACHE="$HOME/.cache/bellows"
python -m pytest -q -p no:cacheprovider tests/test_eval_harness.py
python -m eval.alternatives --out "$TMPDIR/small" --pressure 16
python -m eval.report "$TMPDIR/small/json"
```

The small run creates a seeded six-layer Gemma 4 with PLE, two dummy cache layers, sliding and global attention, and a prompt longer than its window. In `json/tail/quality.json` expect exact post-recovery scores and matching KV. Compare `json/naive` and `json/repair`. Byte IDs and random weights check execution only.

For a local single-shard E4B snapshot and an independently packed runtime artifact, set `SNAPSHOT`, `ARTIFACT` and `OUT`. Keep enough room for about 9 GB of offline block weights and 1 MiB per saved prediction. No second full BF16 copy is written. The native methods alone need the sibling runtime.

```sh
python -m eval.alternatives --snapshot "$SNAPSHOT" --out "$OUT" \
  --artifact "$ARTIFACT" --methods native-tail native-naive native-repair reload --pressure auto
python -m eval.alternatives --snapshot "$SNAPSHOT" --out "$OUT" \
  --methods bf16 q8 q4 q2 tail4 tail2 paging
python -m eval.alternatives --snapshot "$SNAPSHOT" --out "$OUT" \
  --methods repair --pressure auto
python -m eval.report "$OUT/json"
python -m eval.alternatives --snapshot "$SNAPSHOT" --out "$OUT/cold" \
  --artifact "$ARTIFACT" --methods native-tail --steps 2 5 8 11 --n 14 --backing cached --cold-expand
python -m eval.alternatives --snapshot "$SNAPSHOT" --out "$OUT/direct" \
  --artifact "$ARTIFACT" --methods native-tail --pressure auto --backing anon --cold-expand
python -m eval.alternatives --snapshot "$SNAPSHOT" --out "$OUT" \
  --artifact "$ARTIFACT" --methods native-tail --prompts edit debug
python -m eval.oracle "$SNAPSHOT" "$OUT/json/native-tail/trace.json" \
  --logits "$OUT/json/native-tail/scores.pt"
```

## What counts as recovery

Step zero predicts the first output from the whole prompt. Step i consumes output i−1 and predicts i. A transition at i happens **before** that call. Thus steps 2 and 5 give three low calls and the first recovered prediction at index 5. After eight predictions the cache contains the prompt plus seven outputs. The CLI greedily emits a fixed count to keep schedules comparable. `edit` is a multi-turn code patch request that crosses E4B's 512-token sliding window before decoding.

The oracle runs the stock HF Gemma4ForCausalLM text wrapper and Gemma4TextModel in eager BF16, with the HF cache, softcap and FP32 rotary frequencies. It supplies exact BF16 rows through the supported inputs_embeds and per_layer_inputs arguments. The tied output matrix is separate from input reads. Both input tables use pread in **all** independent methods. The 5.64 GB PLE table never becomes a resident tensor. No tower, unused K/V or PLE bytes enter the reported savings. Reads can still populate the OS page cache.

Each transcript needs `prompt_ids`, `emitted_ids`, `transition_steps` and one full vocabulary row per prediction, inline as `per_step_logits_or_top_k` or as a separate torch tensor. Sorted top-k rows like `{"ids":[7,4,1,3,2]}` support rank metrics only. Full scores give KL(reference || actual) in nats, set agreement and overlap at five, maximum absolute error and actual minus reference NLL and perplexity. These are conditional on each method's own emitted tokens. Greedy NLL is not held-out task accuracy. Compare the first recovered row and all later rows separately. Grouped runs share only a newly computed HF prompt across identical inputs, forking the dynamic cache before decoding each exact continuation. Standalone replay starts from scratch.

The first decoder layer records actual batch lengths. A single prompt batch plus one singleton per later prediction is required for observed no-replay. Runtime counters are checked separately. Neither a transcript without those observations nor identical scores alone establishes zero extra work. The SHA-256 digest includes logical K/V, positions, dtype, shapes and dummy-layer boundaries on every call. It covers Gemma 4 dynamic attention caches, not arbitrary recurrent state or work in an unrelated model instance.

## What each alternative does

* `bf16` uses HF directly. `q8` and `q4` use 32-weight Q8_0 and Q4_0 blocks with FP16 scale. `q2` is the analogous signed two-bit format, not GGUF Q2_K. The C++ kernel unpacks directly into an FP32 dot for decode. Multi-token prefill materializes one dequantized FP32 matrix at a time. These timings characterize this kernel and backend. Offline packing is outside inference.
* `tail4` and `tail2` statically change the shared layers, safe linear branches of the final KV producer and output head. The independent implementation leaves the combined PLE projection intact. `tail`, `naive` and `repair` swap these or all block-eligible linear weights in place with prepacked weights. Norms and exact input rows remain BF16. Native policies use the actual packed runtime.
* `reload` drops the model and KV, loads the new model and rebuilds from exact IDs in **both** directions. To isolate BF16 shape effects it uses the original prompt batch and singleton decode history. `repair` saves prefix layer views and positions before low mode. Dynamic layers replace tensors when appending, so wrapped sliding entries survive. The extra retained storage counts in RSS. Expansion recomputes only the calls made while low.
* `paging` uses a private file mapping of the original weights, drops its PTEs with madvise and advises eviction of the active text ranges only. The final `--cold-expand` uses file-local fadvise on the packed artifact before the last native expansion. Both hints are advisory and affect shared page-cache state. Inspect read_bytes and stalls. A drop in file RSS can disappear on the next token.
* Native `--backing cached` uses buffered reads into anonymous memory. The default `anon` requests direct I/O with an advisory fallback. The `file` policy maps the planes. Inspect `stats`, physical read bytes and cgroup peaks for each experiment. A warm cache can hide storage latency, and refilling it can raise cgroup usage beyond the process RSS increase.

## Evidence and limitations

Each case writes scores, trace, quality, raw JSONL samples and marks. The grader never conditions on a clean BF16 continuation. The sampler targets 75 ms, recording actual gaps. A second status stream keeps sampling while smaps_rollup walks large page tables. Counters in /proc use KiB for memory and bytes for I/O. Cgroup counters are bytes at the nearest ancestor with a finite high or max. Peak deltas are sampled lower bounds. VmHWM is process-lifetime and can include prior cases. System and cgroup deltas include other jobs. The Linux RssAnon and RssFile fields come from status.

`--pressure auto` starts a separate process after shrink, targeting the integer MiB of observed PSS release up to a safety check against available memory. It writes every anonymous page and stays alive during subsequent low calls. Inspect success, residency, elapsed time, faults and swap. This demonstrates usable allocation under these conditions. It does not prove the same allocation would fail before shrink. The pressure-free runs isolate baseline latency.

The transition timings include model work and the first token. They exclude synchronous OS measurement, competitor coordination and cache hashing. The trace also records instrumented emission gaps including those waits. Use latency distributions with their sample counts. Percentiles are nearest-rank, and a single observation gives no tail estimate. A loading step in asynchronous mode cannot establish recovery before the next fully high forward.

`summary.csv` shows the first cycle and per-phase quality. `curve.csv` compares exact prefix length N and suffix K in repair and full replay. It sums measured singleton costs through each K and holds observed loading overhead fixed. Only the complete K is a separately observed expansion endpoint. A positive advantage favors suffix repair. An absent sign change means no measured crossover in that range. Different hardware, batch shapes and page residency change the curve.

For a wider K/N sweep with a faster full-batch alternative, use a fresh output directory.

```sh
python -m eval.alternatives --snapshot "$SNAPSHOT" --artifact "$ARTIFACT" \
  --out "$OUT/sweep" --methods native-repair --steps 2 50 --n 53
python -m eval.crossover "$OUT/sweep/json/native-repair/trace.json" --k 0 3 8 16 24 32 40 48
```

`crossover.csv` times BF16 compute on the first low interval of the saved history. Both routes start with weights resident. Suffix repair starts with the exact retained prefix. Full replay starts empty. The shape-matched route always needs the extra prefix work by construction. A single batched prefill may run faster, but different arithmetic can change KV or the next token's scores. Each point compares the cache immediately before recovery and logits immediately after consuming the same pending token. Sign changes bound observed crossovers only. Neither load time nor the first recovered token is in these compute timings.
