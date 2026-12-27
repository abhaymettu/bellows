"""Independent E4B experiments. See eval/README.md for the event convention."""

import argparse
import copy
import ctypes
import gc
import json
import mmap
import os
import time
from pathlib import Path

import torch

from .oracle import ReplayGroup, cache_digest, phases, replay
from .os_reclaim import Competitor, Monitor, distribution
from .prompts import TASKS, prompt_ids
from .quant import Archive
from .reference import PLE, Reference, Source, tiny

STATIC = ("bf16", "q8", "q4", "q2", "tail4", "tail2")
DYNAMIC = ("tail", "naive", "repair", "reload", "paging")
NATIVE = ("native-tail", "native-naive", "native-repair")


def trim():
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)


def snapshot(cache):
    # DynamicLayer and DynamicSlidingWindowLayer append with torch.cat. Preserve
    # the old views AND the old cumulative_length, including already-wrapped KV.
    result = copy.copy(cache)
    result.layers = [copy.copy(layer) for layer in cache.layers]
    return result


def watch(model, calls):
    # Observe actual attention inputs, independently of runtime telemetry.
    def record(module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        calls.append(int(x.shape[-2]))

    model.layers[0].register_forward_pre_hook(record, with_kwargs=True)


class Baseline:
    def __init__(self, source, method, archive=None):
        self.source, self.method, self.archive = source, method, archive
        self.forward_tokens = self.replayed_tokens = 0
        self.transitions = []
        self.observed = []
        self.keys = (
            []
            if archive is None
            else (archive.tail if method.startswith("tail") else archive.keys)
        )
        self.load(method in STATIC and method != "bf16")

    def load(self, low):
        self.ref = Reference(
            self.source, mapped=self.method == "paging", skip=self.keys if low else ()
        )
        if low:
            self.archive.install(self.ref.model, self.keys, True)
        watch(self.ref.model.model, self.observed)

    @property
    def cache(self):
        return self.ref.cache

    def prefill(self, ids):
        self.prompt = list(ids)
        self.history = []
        self.forward_tokens += len(ids)
        return self.ref.forward(ids)

    def step(self, token):
        self.forward_tokens += 1
        self.history.append(token)
        return self.ref.forward([token])

    def switch(self, low):
        start = time.monotonic()
        event = {"to": "L" if low else "H", "prefix": int(self.cache.get_seq_length())}
        if self.method == "paging":
            if low:
                self.ref.mapping.madvise(mmap.MADV_DONTNEED)
                # Advisory only, limited to active BF16 text tensors. Exclude PLE,
                # multimodal weights and unused K/V projections on reuse layers.
                for key in self.ref.model.model.state_dict():
                    name = "model." + key
                    if name != PLE:
                        off, size, _ = self.source.entries[name]
                        os.posix_fadvise(
                            self.source.file.fileno(), off, size, os.POSIX_FADV_DONTNEED
                        )
        elif self.method == "reload":
            self.ref = None
            trim()
            event["unload_s"] = time.monotonic() - start
            t = time.monotonic()
            self.load(low)
            event["load_s"] = time.monotonic() - t
            t = time.monotonic()
            self.ref.forward(self.prompt)
            event["prompt_s"] = time.monotonic() - t
            self.replayed_tokens += len(self.prompt)
            self.forward_tokens += len(self.prompt)
            self.rebuild(self.history, event)
        else:
            if self.method == "repair" and low:
                self.saved = snapshot(self.cache)
                self.cut = len(self.history)
                event["saved_kv_bytes"] = sum(
                    x.untyped_storage().nbytes()
                    for layer in self.saved.layers
                    for x in (layer.keys, layer.values)
                    if x is not None
                )
            self.archive.install(self.ref.model, self.keys, low)
            if self.method == "repair" and not low:
                self.ref.cache, self.saved = self.saved, None
                self.rebuild(self.history[self.cut :], event)
        trim()
        event["total_s"] = time.monotonic() - start
        self.transitions.append(event)

    def rebuild(self, tokens, event):
        event["token_s"] = []
        for token in tokens:
            t = time.monotonic()
            self.ref.forward([token])
            event["token_s"].append(time.monotonic() - t)
            self.forward_tokens += 1
            self.replayed_tokens += 1

    def close(self):
        self.ref = None


def run(
    model, ids, steps, n, initial, pressure, monitor, asynchronous=False, cold=None
):
    modes = phases(n, steps, initial)
    trace = {
        "prompt_ids": ids,
        "emitted_ids": [],
        "transition_steps": steps,
        "initial": initial,
        "work": [],
        "cache_digests": [],
        "latency_s": [],
        "competitors": [],
        "switch_s": [],
    }
    logits = []
    child = None
    native = not isinstance(model, Baseline)
    if native:
        observed = []
        watch(model.model, observed)
    else:
        observed = model.observed
    trace["observed_batches"] = observed
    last_emit = time.monotonic()
    trace["emit_gap_s"] = []
    trace["cold_advice"] = []
    trace["actual_phases"] = []
    try:
        for i, mode in enumerate(modes):
            switching = i in steps
            suffix = "H_to_L" if mode == "L" else "L_to_H"
            if i == 0:
                monitor.mark("prefill")
            if switching:
                if child:
                    child.close()
                    child = None
                if cold and mode == "post" and i == steps[-1]:
                    monitor.mark("evict")
                    stamp = time.monotonic()
                    with open(cold, "rb") as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    trace["cold_advice"].append(
                        {"step": i, "s": time.monotonic() - stamp}
                    )
                high = monitor.mark(suffix)
            t = time.monotonic()
            overhead = 0
            if switching:
                if native:
                    if mode == "L":
                        model.shrink()
                    else:
                        model.expand(async_=asynchronous)
                else:
                    model.switch(mode == "L")
                trace["switch_s"].append(time.monotonic() - t)
                stamp = time.monotonic()
                after = monitor.mark(mode)
                if mode == "L" and pressure:
                    released = int((high["Pss"] - after["Pss"]) / 1024)
                    mib = max(0, released) if pressure == "auto" else int(pressure)
                    child = Competitor(mib)
                    trace["competitors"].append(child.result)
                overhead = time.monotonic() - stamp
            active = "loading" if native and model.mode == "loading" else mode
            trace["actual_phases"].append(active)
            y = model.prefill(ids) if i == 0 else model.step(trace["emitted_ids"][-1])
            token = int(y.argmax())
            emitted_at = time.monotonic()
            duration = emitted_at - t - overhead
            trace["emit_gap_s"].append(emitted_at - last_emit)
            last_emit = emitted_at
            trace["latency_s"].append(
                {
                    "phase": "prefill" if i == 0 else suffix if switching else mode,
                    "s": duration,
                }
            )
            trace["emitted_ids"].append(token)
            logits.append(y.detach().flatten().float().clone())
            trace["work"].append(
                {
                    "forward_tokens": model.forward_tokens,
                    "replayed_tokens": model.replayed_tokens,
                    "observed_tokens": sum(observed),
                }
            )
            trace["cache_digests"].append(cache_digest(model.cache))
            if native:
                trace.setdefault("stats", []).append(model.stats())
            if i == 0:
                monitor.mark(mode)
            if child and switching:
                child.ready()
                monitor.mark("L_live")
        monitor.mark("finish")
        if native:
            model.wait()
        else:
            trace["transitions"] = model.transitions
    finally:
        if child:
            child.close()
    phases_seen = {r["phase"] for r in trace["latency_s"]}
    trace["latency_summary_s"] = {
        p: distribution([r["s"] for r in trace["latency_s"] if r["phase"] == p])
        for p in sorted(phases_seen)
    }
    return trace, torch.stack(logits)


def benchmark(args, method, source, ids, path):
    static = method in STATIC
    steps = [] if static else args.steps
    initial = "L" if static and method != "bf16" else "H"
    archive = None
    if method not in ("bf16", "paging", *NATIVE):
        bits = int(method[-1]) if static else args.bits
        archive = Archive(source, args.out, bits)
    trim()
    with Monitor(path / "samples.jsonl") as monitor:
        if method in NATIVE:
            from bellows import Runtime

            model = Runtime(
                args.artifact,
                policy=method.split("-")[1],
                threads=args.threads,
                high=args.high,
                backing=args.backing,
            )
            model.__enter__()
        else:
            model = Baseline(source, method, archive)
        try:
            trace, scores = run(
                model,
                ids,
                steps,
                args.n,
                initial,
                args.pressure,
                monitor,
                args.asynchronous,
                args.artifact if args.cold_expand else None,
            )
        finally:
            if method in NATIVE:
                model.__exit__(None, None, None)
            else:
                model.close()
    trace.update(
        method=method,
        os=monitor.summary(),
        snapshot=str(args.snapshot),
        ple_excluded_bytes=source.entries[PLE][1],
        threads=args.threads,
        bits=archive.bits if archive else None,
        high=args.high if method in NATIVE else "bf16",
        asynchronous=args.asynchronous,
    )
    torch.save(scores, path / "scores.pt")
    (path / "trace.json").write_text(json.dumps(trace, indent=2))
    trim()
    return trace, scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--snapshot", type=Path, help="Omit for synthetic Gemma")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--artifact", type=Path)
    cli.add_argument(
        "--backing",
        choices=("anon", "cached", "file"),
        default="anon",
        help="Native weight I/O policy. Use cached for warm vs cold page-cache reads.",
    )
    cli.add_argument("--high", choices=("bf16", "q8"), default="bf16")
    cli.add_argument("--asynchronous", action="store_true")
    cli.add_argument(
        "--cold-expand",
        action="store_true",
        help="Advise eviction on the packed artifact before the last expansion",
    )
    cli.add_argument(
        "--methods",
        choices=(*STATIC, *DYNAMIC, *NATIVE),
        nargs="+",
        default=[*STATIC, *DYNAMIC],
    )
    cli.add_argument("--prompts", choices=TASKS, nargs="+", default=["json"])
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--bits", type=int, choices=(2, 4, 8), default=4)
    cli.add_argument("--steps", type=int, nargs="+", default=[2, 5])
    cli.add_argument("--n", type=int, default=8)
    cli.add_argument(
        "--pressure",
        help="MiB for the anonymous competitor or auto for measured PSS drop",
    )
    args = cli.parse_args()
    if args.steps[0] < 1 or args.threads < 1 or args.n < 1:
        cli.error("Need positive steps, threads and prediction count")
    if args.pressure and args.pressure != "auto" and not args.pressure.isdecimal():
        cli.error("Pressure must be 'auto' or a positive number")
    if any(m in NATIVE for m in args.methods) and not args.artifact:
        cli.error("Native methods need --artifact")
    if args.cold_expand and (
        len(args.steps) % 2 or any(m not in NATIVE for m in args.methods)
    ):
        cli.error("--cold-expand needs native methods and a final expansion")
    if args.asynchronous and args.methods != ["native-tail"]:
        cli.error("Asynchronous expansion requires native-tail")
    torch.set_num_threads(args.threads)
    args.out.mkdir(exist_ok=True, parents=True)
    synthetic = not args.snapshot
    if synthetic:
        args.snapshot = args.out / "tiny"
        if not (args.snapshot / "model.safetensors").exists():
            tiny(args.snapshot)
    source = Source(args.snapshot)
    for prompt in args.prompts:
        ids = prompt_ids(prompt, None if synthetic else args.snapshot)
        cases = []
        for method in args.methods:
            path = args.out / prompt / method
            path.mkdir(parents=True, exist_ok=False)
            print("running", prompt, len(ids), method, flush=True)
            trace, scores = benchmark(args, method, source, ids, path)
            cases.append((path, trace, scores))
            print(method, trace["latency_summary_s"], flush=True)
        print("independent replay", flush=True)
        oracle = ReplayGroup(source)
        for path, trace, scores in cases:
            result = replay(source, trace, scores, group=oracle)
            (path / "quality.json").write_text(json.dumps(result, indent=2))
            print(path.name, result["by_phase"], flush=True)
        del oracle
        trim()


if __name__ == "__main__":
    main()
