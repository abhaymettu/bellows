# Bellows on CPU

Bellows runs one unpadded text stream on CPU. It requires Python
3.11+, Torch, Transformers 5.27.1 and a C++17 compiler with OpenMP. It never
downloads weights.

## Offline pressure demo

From the checkout, with the Python dependencies above already installed, run

```sh
python -m examples.pressure_demo
```

This uses Linux cgroup v2, a running systemd user manager with the memory
controller delegated, GNU Make and g++ with OpenMP. Choose local disk for
TMPDIR. The demo creates a random six-layer Gemma 4 model, a 91 MiB pack
and a temporary build directory, then removes all three. It needs no
network, credentials or downloaded weights. The kernel build is cached.
The workload only starts after checking an isolated 2 GiB scope with swap
disabled for that scope. The model and all four parallel C++ compilations
share that limit.

Look for H → L during compilation, then loading → H after the build.
The executable must print the expected word counts. A separate unmodified
BF16 Hugging Face model then consumes the emitted IDs and checks every
KV digest and every high-precision logit. It runs *after* Bellows closes.
The live stream must process each input once. The random model excludes
immediate repetitions when picking tokens. This tests state and resource
sharing. Random tokens carry no language quality signal.

Add `--trace /tmp/bellows.jsonl` for per-token timing, sampled process RSS,
cgroup charges, transitions and the reference checks. Set
`BELLOWS_ISOLATED=1` to include the live test in
`python -m pytest -q tests/test_pressure_isolated.py`.

The demo uses the same `Controls.poll` as `bellows generate --pressure`.
After two warm-up predictions it sets LOW 48 MiB below measured headroom
and HIGH 24 MiB below expected low-mode headroom. It requires 300 ms of
healthy samples before restoring. The compiler starts independently.
Only memory measurements control mode changes.

For a tighter comparison, the following pair creates a temporary 12-layer
model in a separate 3 GiB preparation scope before each trial. Allow 1.5 GB
of local scratch space. Both trials run with `MemoryMax=1152M`,
`MemorySwapMax=0` and `OOMPolicy=stop`. The fixed run deliberately risks
an out-of-memory kill **inside the disposable scope**. The demo exits
nonzero if the workload fails. Use a new trace path on each run.

```sh
python -m examples.pressure_demo --large --cap-mib 1152 --fixed --trace /tmp/fixed.jsonl
python -m examples.pressure_demo --large --cap-mib 1152 --trace /tmp/auto.jsonl
```

The kernel may choose either workload as the OOM victim. Here the fixed
model was killed and systemd stopped the build. With pressure control
enabled, the build and the model both finished. The result depends on
compiler memory use, Python’s footprint and the charging of shared pages.
The compact demo checks automatic switching under a real build with more
margin. It does not require triggering an OOM.

## Run with local E4B weights

Use an existing local, unsharded BF16 Gemma 4 E4B snapshot. Use the original snapshot throughout a run. Use a local working directory with about 10 GB free in addition to the snapshot.

```sh
export SNAPSHOT=/absolute/path/to/snapshot
export RUN=/absolute/path/to/work
mkdir -p "$RUN"
export BELLOWS_CACHE="$RUN/native"
python -m bellows audit "$SNAPSHOT" > "$RUN/audit.json"
python -m bellows pack "$SNAPSHOT" "$RUN/e4b.bellows"
python -m bellows generate "$RUN/e4b.bellows" 'Write a Python palindrome test.' \
    --socket "$RUN/control" --tokens 120
```

The generator writes greedy output to stdout and its PID and state to stderr.
While generating, send SIGUSR1 to shrink or SIGUSR2 to restore. Alternatively use
`python -m bellows control "$RUN/control" low` or replace `low` with `high`.
The socket accepts local Unix datagrams and must start at an unused path.
Requests take effect between forwards. A long prefill is one forward.
On Linux, `--pressure 4 10` shrinks below 4 GiB available and restores at
10 GiB or the low threshold plus the evicted payload, whichever is greater.
Bellows takes the minimum of host `MemAvailable` and each visible cgroup v2
ancestor’s headroom, including the current group. Each finite `memory.high`
or `memory.max` is reduced by that group’s own `memory.current`, clamped at
zero. This counts siblings against shared limits and conservatively includes
charged file cache. Ancestors hidden by a container cannot be measured.
Uncapped hosts use `MemAvailable` alone.

Optional `--pressure-settle 0.3` waits for healthy samples spanning 300 ms
before restoration to ride out gaps between compiler jobs. The default is
immediate restoration. Explicit requests win for the current boundary.
Allow enough margin for allocations during the longest forward and the
unmap itself. A background sampler cannot safely unmap a live matrix.
Start with `--low` if the initial load or prompt could exceed the budget.

## Why the cache survives

`bellows.deps` instantiates the installed text graph on meta tensors and checks
the checkpoint against its full inventory. It records source fingerprints,
the sliding window, rotary settings, writer indices, shared-state sources and
the split for every tensor. Unknown text keys fail packing. Ignored K/V weights
are allowed only for consumers without those modules.

For a fixed sequence of ordinary text IDs, both exact input tables are read by
row from the snapshot. The tied output projection uses a separate access path.
Its low precision can change which token is sampled. It cannot change how
that token is embedded next. PLE scales, its projection and RMS across the
per-layer dimension, gated residuals, layer scalars, full and windowed masks
and RoPE use the installed Gemma implementation.

E4B writes at 0–23. The last sliding and global producers are 22 and 23.
Their complete attention inputs are handed to the consumers within the same
forward. Only the normal dynamic cache crosses forward boundaries. In 23 the
query executes before K/V but neither key nor value depends on the query.
Its input normalization, K/V projections and K/V norms stay exact. Its query,
output, MLP and PLE branches, PLE projection rows 23–41, consumers 24–41
and output projection can change without reaching any cache write. Small
vectors stay exact everywhere. Induction on the emitted token prefix then
preserves the cache at every transition. Changing the prefix, multimodal
placeholders, adapters, a new attention backend or a different cache
implementation requires a separate comparison.

## Storage and transitions

A group of 32 weights uses a BF16 absolute maximum and 16 packed Q4 bytes.
The optional exact plane holds 48 bytes of BF16 magnitude prediction errors.
The sign lives in the base. Normal groups use a 12-bit error with a reserved
zero code. Groups with extreme dynamic range use a literal bit split and give
zero low-mode output for that group. Packing checks the bitwise inverse on
every block. The combined representation costs 16.5 bits per weight. It has
one copy of each plane, plus alignment, with no second dense model in RAM.
Fixed BF16 head matrices are read directly from the source for faster startup.
Their packed planes are used by the whole-model controls. The file references
the original snapshot by path, header digest and file identity. Changing
identity triggers full SHA-256 verification. Use only trusted local artifacts.

Default refinements use private anonymous mappings. Closing them unmaps
the pages synchronously. On Linux, Bellows advises away the packed file's
old clean cache at startup and opens a separate O_DIRECT descriptor. Aligned
reads go straight into the destination in chunks of at most 4 MiB. This
requires real disk I/O on each expansion. Unaligned reads and filesystems
without direct I/O use positional reads and advise DONTNEED per chunk
where available. The advice is best effort. Token lookups remain buffered.

`--backing cached` retains the buffered read path for comparison. It can
charge both cached file contents and anonymous pages to a memory cgroup
on a cold restore. `--backing file` prefaults private file mappings and
advises DONTNEED after unmapping. File cache already counts toward available
memory, so an RSS drop alone does not establish a gain in available memory.
On macOS use an OpenMP-capable CXX. The positional-read fallback works
without preadv. Linux accounting and the pressure watcher require procfs.

`Runtime.expand(async_=True)` loads one group of matrices per layer off the
generation thread. It publishes each group only when complete. A token takes
a consistent snapshot of ready groups before entering the graph. Concurrent
shrink cancels the loader between bounded reads and waits for it before
unmapping. In-flight I/O, bandwidth contention and CPU scheduling can still
increase token latency. `stats()` counts published payload bytes, excluding
pending reads, allocator overhead, scratch, activations, KV and file cache.
Use process and system samples to measure actual consumption.

`high="q8"` derives a 4-bit residual at load time and compares against its own
Q8 trajectory. Exact BF16 recovery applies to `high="bf16"` only. Q4 and Q8
decode use fused native GEMV. Batched projections and exact BF16 decode use
bounded reconstruction tiles followed by Torch linear for matching rounding.
The CPU thread setting is process-wide. Keep one runtime per inference process.

## Reproduction

```sh
python -m pytest -q tests
python -m bellows.verify "$RUN/e4b.bellows" > "$RUN/anon.jsonl"
python -m bellows.verify "$RUN/e4b.bellows" --backing cached > "$RUN/cached.jsonl"
python -m bellows.verify "$RUN/e4b.bellows" --backing file > "$RUN/file.jsonl"
python -m bellows.verify "$RUN/e4b.bellows" --high q8 > "$RUN/q8.jsonl"
python -m bellows.verify "$RUN/e4b.bellows" --policy naive > "$RUN/drift.jsonl"
python -m bellows.verify "$RUN/e4b.bellows" --policy repair > "$RUN/repair.jsonl"
```

The verifier samples the nearest constrained cgroup v2 ancestor during
expansion at roughly 20 ms intervals. Its counters include other processes
sharing that limit. Compare `expand_peak` values to the preceding `expand`
record's `before` values. Also compare RSS, PSS, MemAvailable, read_bytes,
swap and the process high-water mark. Sampling may miss short peaks.

It runs greedy predictions and then a separate reference on the
same input IDs with the same batch boundaries. Compare high-mode logits
exactly. Inspect low-mode differences separately. A one-token match does
not establish general output quality. The BF16 reference loads the original
conditional model after closing the runtime. Do not attribute its memory or
wall time to a transition. The naive control changes cache writers. The
repair control retains a reference to the pre-shrink cache (including the
old sliding tail), then recomputes only low-mode inputs with the original
batch boundaries. Its extra cache and work are real costs. Both controls
require synchronous restoration. To test system memory on a quiet machine
set BELLOWS_RECLAIM_MIB=512 when running the tests. Shared-host MemAvailable
and swap counters can move independently of this process.
