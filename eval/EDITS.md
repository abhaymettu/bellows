# Does the completed edit work?

Each task asks for a replacement Python function or method in an existing module.
The prompt contains the ticket, starter and, for debugging, the observed failing
assertion. Only the grader sees the other checks. The 60 original tickets are
balanced across bug fixes, features, algorithms and debugging. These are
single-edit fixtures, not a sample of repository-scale changes.

## Run

From a checkout on Linux with PyTorch, Transformers 5.27.1, g++,
libseccomp.so.2 and system zoneinfo, the offline smoke test needs no weights.

```sh
python -m pytest -q tests/test_edit_bench.py
python -m eval.edit_bench --synthetic --limit 2 --max-new-tokens 154 --q8 --out /tmp/edit-smoke
```

The second command creates a random six-layer shared-KV Gemma 4. It exercises
16 task/arm pairs, eight recovery events and two full replay boundaries per
full-pressure task. Synthetic token IDs are arbitrary and task scores meaningless.

On a fresh approved Colab GPU VM, unpack the source archive and run from its root.
Use a G4 or A100 with ample VRAM for the three concurrent dense weight banks.

```sh
python -u -m eval.edit_bench --colab --q8 --batch-size 20 --verify-all --out /content/edits
```

Only `--colab` installs the Transformers pin if needed and fetches the pinned
public snapshot into the VM's ephemeral cache. For an already local snapshot,
substitute `--snapshot /path/to/snapshot --device cuda`. Use a separate output
directory for a reduced smoke run or different batch size. An L4 may require
omitting Q8 and reducing batch size. Keep the VM and output directory until the
results are copied back. No automatic upload takes place.

Each task is graded in a fresh isolated Python subprocess. The Linux syscall
allowlist denies new file opens, network access and process creation after
preloading common standard library modules. Imports outside that set may fail.
The worker has a 256 MiB address-space limit, a four-second CPU cap and a
five-second wall timeout. Use only in a disposable research environment.
The first Python, py or unlabeled fence wins, with raw fallback. The replacement
must be a single def with the requested name. Failures include format violations.
Preflight runs all selected gold and starter cases before inference.

Rerun the same command after interruption. A manifest checks inputs, geometry,
software and source versions. The log commits each complete line to disk.
A torn final line is preserved separately. A partial batch runs again at the
original shape and must reproduce its committed IDs. Completed batches are
skipped. Rebuild tables from committed records with
`python -m eval.edit_stats /content/edits`.

## Protocol

Greedy decoding uses a budget of 384 tokens including EOS. Every arm gets
identical chat-template IDs, left padding, explicit positions and batch
composition. Finished rows are inert for grading and remain in the batch.
Prediction t consumes the prompt for t=0, otherwise token t-1. Windows exclude
their right endpoint.

| Arm | Active weights | Live cache work |
|---|---|---|
| bf16 | BF16 throughout | none |
| bellows-early | tail Q4 [16,112) | none |
| bellows-mid | tail Q4 [48,144) | none |
| bellows-multi | tail Q4 [24,72), [104,152) | none |
| static-q4 | all dense matrices Q4 | none |
| static-tail4 | tail Q4 throughout | none |
| full-q4-pressure | all dense matrices Q4 [48,144) | full replay on each switch |
| static-q8 | all dense matrices Q8 | none |

The live full replay at t rebuilds the cache from prompt + t-1 consumed tokens
in one prefill and then consumes the pending token normally. Replay counts
exclude padding. The reference check builds a separate fresh BF16 cache on
the exact emitted prefix with identical singleton calls through t. It compares
each writer's K/V bits and logical length, maximum absolute logit error and
KL(BF16 || recovered) before sampling. Default coverage includes batches
containing the first 12 tickets, three per category. `--verify-all` includes
every reached recovery. EOS before a recovery yields no check for that event.

The runner uses the native dependency inventory including the last writer's
post-KV work, the corresponding PLE projection rows and the output matrix.
Input embeddings and PLE lookups stay exact in every arm. The device must
pass the Q4/Q8 decoded-weight comparison with the C++ kernel. CUDA dense BF16
matrix products can round differently from the CPU fused GEMV. Dense banks
coexist to simulate weight changes. Timing covers compute and pointer changes,
excluding separate oracle calls and grading. It omits native weight I/O.
Packed payloads omit alignment, KV, runtime overhead and both exact input
tables. They cannot establish physical memory return.

## Read the evidence

- `records.jsonl` keeps IDs, raw text with and without special tokens, extracted
  code, grader outcome, switches, replay counts and recovery checks. See
  `manifest.json` for prompt IDs, arm windows, software and payload accounting.
- `utility.csv` gives completed-edit pass counts with Wilson 95% intervals.
  `pairs.csv` uses Bellows minus rival on common tasks, two-sided exact McNemar,
  and a percentile paired bootstrap of task differences using 10,000 draws
  with seed 753. Wins and losses are the discordant pairs. Intervals describe
  variation across these tasks. P-values are unadjusted and exploratory.
- `conditional.csv` compares matching tasks with at least 20 low tokens and
  a first token disagreement with BF16 inside the pressure window.
  `failure_after_recovery.csv` identifies BF16 passes that failed despite an
  observed exact recovery after divergence. Conditioning on generated outcomes
  makes this descriptive. It does not identify a causal effect of one token.
- `cost.csv` counts batch wall time once. Per-record wall time and decode
  throughput refer to the shared batch. Transition time is experienced by
  active tasks. Oracle time is separate. `memory.csv` gives logical payloads.
  `recovery.csv` reports observed matches and denominators separately.
  `summary.json` collects these tables and expected versus actual row counts.
