"""Independent replay. Step i predicts emitted_ids[i] from prompt + emitted_ids[:i]."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from .reference import Reference, Source


def cache_digest(cache):
    """Hash logical K/V, position and layer boundaries, not unused backing storage."""
    h = hashlib.sha256()
    for i, layer in enumerate(cache.layers):
        if layer.keys is None and layer.values is None:
            h.update(f"{i}:no-kv".encode())
            continue
        h.update(f"{i}:{layer.get_seq_length()}".encode())
        for tensor in (layer.keys, layer.values):
            h.update(str((tensor.dtype, tensor.shape)).encode())
            h.update(tensor.detach().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def phases(n, steps, initial="H"):
    if (
        initial not in ("H", "L")
        or not all(type(i) is int and 0 <= i < n for i in steps)
        or sorted(set(steps)) != steps
    ):
        raise ValueError("Transitions must be unique ordered prediction indices")
    mode = initial
    result = []
    for i in range(n):
        if i in steps:
            mode = "L" if mode != "L" else "post"
        result.append(mode)
    return result


def compare(expected, actual, emitted):
    ref = expected.flatten().double()
    if not torch.isfinite(ref).all() or not 0 <= emitted < len(ref):
        raise ValueError("Invalid reference or token")
    top = ref.topk(5).indices.tolist()
    if isinstance(actual, dict):
        # A truncated distribution cannot establish parity, KL or NLL.
        guess = actual["ids"]
        if (
            not guess
            or len(set(guess)) != len(guess)
            or any(type(i) is not int or i < 0 or i >= len(ref) for i in guess)
        ):
            raise ValueError("Invalid top-k indices")
        metrics = {}
        first = guess[0]
    else:
        y = torch.as_tensor(actual, dtype=torch.float64).flatten()
        if y.shape != ref.shape or not torch.isfinite(y).all():
            raise ValueError("Invalid logits")
        guess = y.topk(5).indices.tolist()
        first = int(y.argmax())
        lp = ref.log_softmax(0)
        lq = y.log_softmax(0)
        metrics = {
            "max_abs": (y - ref).abs().max().item(),
            "exact": torch.equal(y, ref),
            "kl": (lp.exp() * (lp - lq)).sum().item(),
            "nll": -lq[emitted].item(),
            "nll_ref": -lp[emitted].item(),
            "nll_delta": (lp[emitted] - lq[emitted]).item(),
        }
    # topk does not break ties the same way greedy decoding does.
    metrics["top1"] = first == int(ref.argmax())
    if len(guess) >= 5:
        metrics["top5_overlap"] = len(set(top).intersection(guess[:5])) / 5
        metrics["top5_set"] = set(top) == set(guess[:5])
    return metrics


def summarize(rows):
    if not rows:
        return None
    summary = {"n": len(rows)}
    for key in (
        "nll",
        "nll_ref",
        "nll_delta",
        "kl",
        "top1",
        "top5_overlap",
        "top5_set",
        "cache_equal",
    ):
        if all(key in row for row in rows):
            summary[key] = fmean(r[key] for r in rows)
    if "kl" in summary:
        summary.update(
            max_abs=max(r["max_abs"] for r in rows),
            max_kl=max(r["kl"] for r in rows),
            exact=all(r["exact"] for r in rows),
            ppl=math.exp(summary["nll"]),
            ppl_ref=math.exp(summary["nll_ref"]),
        )
        summary["ppl_delta"] = summary["ppl"] - summary["ppl_ref"]
    return summary


class ReplayGroup:
    """Share exactly one fresh HF prefill across cases with identical prompt IDs."""

    def __init__(self, source):
        self.reference = Reference(source)
        self.prompt = None

    def begin(self, ids):
        if self.prompt != tuple(ids):
            self.reference.cache = None
            self.scores = self.reference.forward(ids)
            self.prefix = self.reference.cache
            self.prompt = tuple(ids)
        # Dynamic layers replace tensors instead of modifying them in place.
        state = copy.copy(self.prefix)
        state.layers = [copy.copy(layer) for layer in self.prefix.layers]
        self.reference.cache = state
        return self.scores


def replay(source, transcript, logits=None, group=None):
    prompt, tokens = transcript["prompt_ids"], transcript["emitted_ids"]
    steps = transcript["transition_steps"]
    modes = phases(len(tokens), steps, transcript.get("initial", "H"))
    if "actual_phases" in transcript:
        active = transcript["actual_phases"]
        if len(active) != len(modes) or any(
            a != m and (m != "post" or a != "loading") for a, m in zip(active, modes)
        ):
            raise ValueError("Inconsistent transition phases")
        modes = active
    if logits is None:
        logits = transcript["per_step_logits_or_top_k"]
    if not tokens or not prompt or len(logits) != len(tokens):
        raise ValueError("Missing token scores")
    group = group if group is not None else ReplayGroup(source)
    model = group.reference
    rows = []
    for i, token in enumerate(tokens):
        expected = group.begin(prompt) if i == 0 else model.forward([tokens[i - 1]])
        row = dict(step=i, phase=modes[i], **compare(expected, logits[i], token))
        if "cache_digests" in transcript:
            row["cache_equal"] = (
                cache_digest(model.cache) == transcript["cache_digests"][i]
            )
        rows.append(row)
    work = transcript.get("work")
    # Logits alone cannot detect replay. Demand cumulative counts on every step.
    no_replay = None
    if work is not None:
        no_replay = len(work) == len(rows) and all(
            w["forward_tokens"] == len(prompt) + i and w["replayed_tokens"] == 0
            for i, w in enumerate(work)
        )
    observed = transcript.get("observed_batches")
    observed_no_replay = (
        None
        if observed is None
        else observed == [len(prompt)] + [1] * (len(tokens) - 1)
    )
    return {
        "rows": rows,
        "reported_no_replay": no_replay,
        "observed_no_replay": observed_no_replay,
        "by_phase": {
            p: summarize([r for r in rows if r["phase"] == p])
            for p in sorted(set(modes))
        },
        "recoveries": [
            {
                "step": i,
                "first": rows[i],
                "subsequent": summarize(
                    rows[i + 1 : next((j for j in steps if j > i), len(rows))]
                ),
            }
            for i, m in enumerate(modes)
            if m == "post" and (i == 0 or modes[i - 1] != "post")
        ],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot")
    cli.add_argument("transcript", type=Path)
    cli.add_argument("--logits", type=Path, help="Optional [steps,vocab] torch tensor")
    args = cli.parse_args()
    scores = (
        torch.load(args.logits, weights_only=True, map_location="cpu")
        if args.logits
        else None
    )
    print(
        json.dumps(
            replay(
                Source(args.snapshot), json.loads(args.transcript.read_text()), scores
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
