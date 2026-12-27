"""Offline E4B trial. One JSON record per boundary, forward and replay."""

import argparse
import hashlib
import json
import resource
import threading
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

from .control import memory_groups
from .runtime import Runtime, hf


def cgroup():
    # Use the nearest constrained v2 ancestor. The leaf can omit other
    # processes that share our memory budget.
    leaf = None
    for path in memory_groups():
        if leaf is None:
            leaf = path
        for name in ("memory.high", "memory.max"):
            limit = path / name
            if limit.is_file() and limit.read_text().strip() != "max":
                return path
    return leaf


def charges(path):
    if path is None:
        return {}
    out = {"memory.current": int((path / "memory.current").read_text())}
    for line in (path / "memory.stat").read_text().splitlines():
        name, value = line.split()
        if name in ("file", "anon"):
            out["memory." + name] = int(value)
    return out


class ChargePeak:
    """Sample cold-read page cache too, including while the loader runs."""

    def __init__(self):
        self.path = cgroup()
        self.stop = threading.Event()
        self.worker = None

    def start(self):
        self.stop.clear()
        self.peak = charges(self.path)
        self.samples = 0
        self.worker = threading.Thread(target=self.watch, daemon=True)
        self.worker.start()

    def watch(self):
        while True:
            self.samples += 1
            for name, value in charges(self.path).items():
                self.peak[name] = max(self.peak[name], value)
            if self.stop.wait(0.02):
                break

    def finish(self):
        self.stop.set()
        self.worker.join()
        final = charges(self.path)
        for name, value in final.items():
            self.peak[name] = max(self.peak[name], value)
        log("expand_peak", samples=self.samples, peak=self.peak, final=final)


def sample():
    out = charges(cgroup())
    for path, fields in [
        ("/proc/meminfo", ["MemAvailable", "MemFree", "Cached", "SwapFree"]),
        (
            "/proc/self/smaps_rollup",
            ["Rss", "Pss", "Swap", "Anonymous", "AnonHugePages"],
        ),
        ("/proc/self/status", ["VmHWM"]),
        ("/proc/self/io", ["read_bytes", "rchar"]),
        ("/proc/vmstat", ["pswpin", "pswpout", "pgmajfault"]),
    ]:
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            name = parts[0].rstrip(":")
            if name in fields:
                out[name] = int(parts[1]) * (1024 if parts[-1] == "kB" else 1)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    out.update(minflt=usage.ru_minflt, majflt=usage.ru_majflt)
    return out


def digest(cache):
    """Include both logical sliding tails and their absolute positions."""
    h = hashlib.sha256()
    for i, layer in enumerate(cache.layers):
        h.update(
            str(
                (i, layer.get_seq_length() if layer.keys is not None else None)
            ).encode()
        )
        for value in (layer.keys, layer.values):
            if value is None:
                h.update(b"empty")
                continue
            h.update(str(tuple(value.shape)).encode())
            h.update(value.contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def log(event, **values):
    print(json.dumps(dict(event=event, wall=time.time(), **values)), flush=True)


@torch.inference_mode()
def trial(args):
    t = time.perf_counter()
    log("before", memory=sample())
    with Runtime(
        args.artifact,
        threads=args.threads,
        policy=args.policy,
        high=args.high,
        backing=args.backing,
    ) as r:
        snapshot = r.snapshot
        log("open", sec=time.perf_counter() - t, memory=sample(), **r.stats())
        prompt = AutoTokenizer.from_pretrained(snapshot, local_files_only=True).encode(
            args.prompt
        )
        trace = []
        batches = []

        def count(_module, inputs):
            batches.append(inputs[0].shape[1])

        r.model.layers[0].register_forward_pre_hook(count)

        def forward(ids):
            before = r.mode
            start = time.perf_counter()
            y = r.prefill(ids).clone()
            sec = time.perf_counter() - start
            token = int(y.argmax())
            trace.append((ids, before, y, digest(r.cache)))
            log(
                "prefill" if len(ids) > 1 else "decode",
                ids=ids,
                prediction=token,
                sec=sec,
                tokens_per_sec=len(ids) / sec,
                before=before,
                memory=sample(),
                **r.stats(),
            )
            return [token]

        monitor = ChargePeak()

        def switch(action, **kw):
            before = sample()
            if action == "expand":
                monitor.start()
            start = time.perf_counter()
            getattr(r, action)(**kw)
            sec = time.perf_counter() - start
            log(action, before=before, sec=sec, memory=sample(), **r.stats())
            if action == "expand" and not kw.get("async_"):
                monitor.finish()

        ids = forward(prompt)
        ids = forward(ids)
        switch("shrink")
        for _ in range(args.low_tokens):
            ids = forward(ids)
        switch("expand")
        ids = forward(ids)
        if args.policy == "tail" and not args.sync_only:
            switch("shrink")
            ids = forward(ids)
            switch("expand", async_=True)
            while r.mode == "loading":
                ids = forward(ids)
            r.wait()
            monitor.finish()
            ids = forward(ids)
        log("finish", memory=sample(), observed_batches=batches, **r.stats())
        if sum(batches) != r.forward_tokens or (
            args.policy == "tail" and batches != [len(item[0]) for item in trace]
        ):
            raise AssertionError("unexpected decoder work")
        if r.forward_tokens != sum(len(x[0]) for x in trace) + r.replayed_tokens:
            raise AssertionError("unaccounted replay")
    if args.skip_oracle:
        return
    if args.high == "bf16":
        oracle = Gemma4ForConditionalGeneration.from_pretrained(
            snapshot,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        ).eval()
        cache = hf.DynamicCache(config=oracle.config.text_config)
        log(
            "oracle",
            rope=str(
                oracle.model.language_model.rotary_emb.full_attention_inv_freq.dtype
            ),
        )

        def reference(ids):
            return oracle(
                input_ids=torch.tensor([ids]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits.flatten()
    else:
        oracle = Runtime(args.artifact, threads=args.threads, high=args.high)
        reference = oracle.prefill
    errors = []
    try:
        for ids, before, actual, saved_cache in trace:
            start = time.perf_counter()
            expected = reference(ids)
            same_cache = (
                digest(cache if args.high == "bf16" else oracle.cache) == saved_cache
            )
            diff = float((expected.float() - actual.float()).abs().max())
            log(
                "oracle_step",
                cache_equal=same_cache,
                mode=before,
                max_abs=diff,
                equal=torch.equal(expected, actual),
                same_argmax=bool(expected.argmax() == actual.argmax()),
                sec=time.perf_counter() - start,
            )
            if (args.policy == "tail" or before == "H") and not same_cache:
                errors.append("cache mismatch")
            if before == "H" and not torch.equal(expected, actual):
                errors.append(diff)
    finally:
        if isinstance(oracle, Runtime):
            oracle.close()
    if args.policy != "naive" and errors:
        raise AssertionError(f"mismatch on high steps {errors}")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("artifact")
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--policy", choices=["tail", "repair", "naive"], default="tail")
    cli.add_argument("--high", choices=["bf16", "q8"], default="bf16")
    cli.add_argument("--backing", choices=["anon", "cached", "file"], default="anon")
    cli.add_argument("--prompt", default="def add(a, b):\n    return")
    cli.add_argument("--low-tokens", type=int, default=2)
    cli.add_argument("--sync-only", action="store_true")
    cli.add_argument("--skip-oracle", action="store_true")
    trial(cli.parse_args())


if __name__ == "__main__":
    main()
