"""Compare K singleton repairs with one batched N+K prefill on the same history."""

import argparse
import itertools
import json
import time
from pathlib import Path

import torch

from .oracle import cache_digest, compare
from .reference import Reference, Source
from .report import write_csv


def measure(source, trace, checkpoints):
    """Time BF16 compute only. Inspect both rebuilt cache and first recovered row."""
    steps = trace["transition_steps"]
    prompt, outputs = trace["prompt_ids"], trace["emitted_ids"]
    if len(steps) < 2 or trace.get("initial", "H") != "H":
        raise ValueError("Need a shrink followed by an expansion")
    start, end = steps[:2]
    if not 1 <= start < end < len(outputs):
        raise ValueError("Invalid transition steps")
    size = len(prompt) + start - 1
    history = prompt + outputs
    if (
        not checkpoints
        or sorted(set(checkpoints)) != checkpoints
        or not (0 <= checkpoints[0] <= checkpoints[-1] <= end - start)
    ):
        raise ValueError("Use increasing K within the first low interval")

    ref = Reference(source)
    # This is the exact path from a retained BF16 prefix. Record the cost of
    # shape-matched full replay too, with identical singleton calls in its suffix.
    t = time.monotonic()
    ref.forward(prompt)
    for token in outputs[: start - 1]:
        ref.forward([token])
    prefix_s = time.monotonic() - t
    saved = {}
    elapsed = 0.0
    for k in range(checkpoints[-1] + 1):
        digest = cache_digest(ref.cache) if k in checkpoints else None
        t = time.monotonic()
        scores = ref.forward([history[size + k]])
        duration = time.monotonic() - t
        if digest:
            saved[k] = digest, scores, elapsed
        elapsed += duration

    rows = []
    for k in checkpoints:
        digest, expected, repair_s = saved[k]
        ref.cache = None
        t = time.monotonic()
        ref.forward(history[: size + k])
        batch_s = time.monotonic() - t
        same = digest == cache_digest(ref.cache)
        actual = ref.forward([history[size + k]])
        metrics = compare(expected, actual, history[size + k + 1])
        rows.append(
            {
                "n": size,
                "k": k,
                "ratio": k / size,
                "repair_s": repair_s,
                "shape_matched_replay_s": prefix_s + repair_s,
                "batch_s": batch_s,
                "batch_minus_repair_s": batch_s - repair_s,
                "batch_cache_equal": same,
                **{"batch_next_" + key: value for key, value in metrics.items()},
            }
        )
    return rows


def brackets(rows):
    """Observed sign changes. No assumption of monotonicity or interpolation."""
    return [
        [a["ratio"], b["ratio"]]
        for a, b in itertools.pairwise(rows)
        if a["batch_minus_repair_s"] * b["batch_minus_repair_s"] <= 0
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("transcript", type=Path)
    cli.add_argument("--k", type=int, nargs="+", required=True)
    args = cli.parse_args()
    trace = json.loads(args.transcript.read_text())
    torch.set_num_threads(trace["threads"])
    rows = measure(Source(trace["snapshot"]), trace, args.k)
    write_csv(args.transcript.with_name("crossover.csv"), rows)
    print(json.dumps({"k_over_n_brackets": brackets(rows), "points": rows}, indent=2))


if __name__ == "__main__":
    main()
