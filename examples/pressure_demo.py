"""Offline Linux smoke test. Run from the checkout with python -m examples.pressure_demo."""

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bellows.control import Controls, available, memory_groups

MIB = 1 << 20
clock = time.monotonic


def emit(event, **data):
    print(json.dumps(dict(t=clock(), event=event, **data)), flush=True)


def counters(path):
    return {
        k: int(v) for k, v in (s.split()[:2] for s in path.read_text().splitlines())
    }


def scope(cap):
    leaf = next(memory_groups(), None)
    if (
        leaf is None
        or not leaf.name.endswith(".scope")
        or (leaf / "memory.max").read_text().strip() != str(cap * MIB)
        or (leaf / "memory.swap.max").read_text().strip() != "0"
    ):
        raise RuntimeError(
            "expected a private systemd user scope with memory and swap limits"
        )
    return leaf


def prepare(work, large):
    import torch
    from safetensors.torch import save_file

    from bellows import pack
    from bellows.deps import PREFIX, hf

    torch.set_num_threads(2)
    torch.manual_seed(40)
    depth = 12 if large else 6
    raw = {
        "hidden_size": 768,
        "intermediate_size": 12800 if large else 3072,
        "num_hidden_layers": depth,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "global_head_dim": 64,
        "layer_types": ["sliding_attention", "full_attention"] * (depth // 2),
        "sliding_window": 8,
        "num_kv_shared_layers": depth - 2,
        "hidden_size_per_layer_input": 32,
        "vocab_size": 1024,
        "vocab_size_per_layer_input": 1024,
        "final_logit_softcapping": 30.0,
    }
    text = hf.Gemma4TextModel(hf.Gemma4TextConfig(**raw)).eval().bfloat16()
    src = work / "model.safetensors"
    save_file({PREFIX + k: v for k, v in text.state_dict().items()}, src)
    del text
    (work / "config.json").write_text(json.dumps({"text_config": raw}))
    dst = work / "test.bellows"
    pack(work, dst, threads=2)
    for path in (src, dst):
        with path.open("rb") as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    emit("pack", source=src.stat().st_size, packed=dst.stat().st_size)


def oracle(work, trace):
    import torch

    from bellows.deps import hf
    from bellows.verify import digest

    config = hf.Gemma4Config(
        **json.loads((work / "config.json").read_text()),
        vision_config=None,
        audio_config=None,
    )
    config._attn_implementation = config.text_config._attn_implementation = "eager"
    ref = hf.Gemma4ForConditionalGeneration.from_pretrained(
        work,
        config=config,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    cache = hf.DynamicCache(config=config.text_config)
    with torch.inference_mode():
        for i, (token, output, kv, mode) in enumerate(trace):
            logits = ref(
                input_ids=torch.tensor([[token]]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits.flatten()
            emit(
                "reference",
                i=i,
                mode=mode,
                kv=digest(cache),
                error=float((logits.float() - output.float()).abs().max()),
            )


def stream(work, fixed):
    from bellows import Runtime
    from bellows.verify import digest, sample

    trace, batches = [], []
    with Runtime(work / "test.bellows", threads=2) as r:
        r.model.layers[0].register_forward_pre_hook(
            lambda _, inputs: batches.append(inputs[0].shape[1])
        )
        groups = len(r.stats()["layers_high"])
        token = 2
        controls = Controls()
        deadline = clock() + 30
        recovered = 0
        while clock() < deadline:
            i = len(trace)
            start = clock()
            before = r.mode
            if controls.poll(r):
                emit(
                    "switch",
                    mode=r.mode,
                    before=before,
                    free=controls.last_available,
                    dispatch_ms=(clock() - start) * 1000,
                    memory=sample(),
                )
            y = r.step(token)
            end = clock()
            mode = (
                "H"
                if len(r.last_forward_high) == groups
                else "loading"
                if r.last_forward_high
                else "L"
            )
            kv = digest(r.cache)
            trace.append((token, y, kv, mode))
            # Ban immediate repetition so the random tied model visits new rows.
            best, second = y.topk(2).indices.tolist()
            token = best if best != token else second
            emit(
                "token",
                i=i,
                mode=mode,
                kv=kv,
                prediction=token,
                start=start,
                end=end,
                ms=(end - start) * 1000,
                transition_ms=r.last_transition_ms,
                free=controls.last_available,
            )
            if i == 1:
                memory = sample()
                free = available()
                plane = r.stats()["refinement_bytes"]
                low, high = free - 48 * MIB, free + plane - 24 * MIB
                if not fixed:
                    controls = Controls(
                        pressure=(low / 2**30, high / 2**30), settle=0.3
                    )
                emit(
                    "ready", low=low, high=high, plane=plane, memory=memory, fixed=fixed
                )
                (work / "ready").touch()
            if (work / "done").exists() and mode == "H":
                recovered += 1
                if recovered == 2:
                    break
        emit(
            "finish",
            memory=sample(),
            batches=batches,
            forward=r.forward_tokens,
            replayed=r.replayed_tokens,
            recovered=recovered,
        )
    (work / "checked").touch()
    if not fixed and recovered == 2:
        oracle(work, trace)


def supervise(work, group, command):
    # With systemd OOMPolicy=stop the supervisor also gets SIGTERM.
    # Reap the two actual subprocesses and record the kernel counters.
    # Both children have default SIGTERM handling after exec.
    terminated = False

    def stopping(*_):
        nonlocal terminated
        terminated = True

    signal.signal(signal.SIGTERM, stopping)

    def sample():
        procs = {}
        for pid in (group / "cgroup.procs").read_text().split():
            try:
                status = (Path("/proc") / pid / "status").read_text().splitlines()
                name = status[0].split()[-1]
                rss = next(
                    (
                        int(s.split()[1]) * 1024
                        for s in status
                        if s.startswith("VmRSS:")
                    ),
                    0,
                )
                procs[pid] = [name, rss]
            except (OSError, IndexError):
                continue
        emit(
            "sample",
            current=int((group / "memory.current").read_text()),
            procs=procs,
            swap=int((group / "memory.swap.current").read_text()),
            free=available(),
        )

    emit(
        "scope",
        path=str(group),
        cap=int((group / "memory.max").read_text()),
        swap_max=int((group / "memory.swap.max").read_text()),
    )
    with subprocess.Popen(command) as worker:
        job = None
        while worker.poll() is None or job:
            if (work / "ready").exists() and not (work / "done").exists():
                sample()
                if job is None and not terminated:
                    start = clock()
                    emit("build_start")
                    job = subprocess.Popen(
                        ["make", "-j4"], cwd=work / "cpp", stdout=sys.stderr
                    )
                elif job and job.poll() is not None:
                    wall = clock() - start
                    output = None
                    if not job.returncode:
                        output = subprocess.check_output(
                            [work / "cpp/concordance"],
                            text=True,
                            input="Beta alpha! BETA. gamma\n",
                        )
                    emit("build_end", code=job.returncode, seconds=wall, output=output)
                    (work / "done").touch()
                    job = None
            elif (work / "done").exists() and not (work / "checked").exists():
                sample()
            time.sleep(0.01)
        emit(
            "exit",
            worker=worker.returncode,
            terminated=terminated,
            events=counters(group / "memory.events"),
            peak=int((group / "memory.peak").read_text()),
            swap=int((group / "memory.swap.peak").read_text()),
        )


def report(rows):
    def event(name):
        return next(r for r in rows if r["event"] == name)

    exit = event("exit")
    print(
        f"Worker {exit['worker']}, peak {exit['peak'] / MIB:.1f} MiB, swap {exit['swap']}, events {exit['events']}"
    )
    if not any(r["event"] == "build_end" for r in rows):
        print("Scope ended before the build completed.")
        return False
    build = event("build_end")
    print(
        f"Build exit {build['code']} in {build['seconds']:.2f}s, output {build['output']!r}"
    )
    if (
        exit["worker"]
        or exit["events"]["oom_kill"]
        or exit["swap"]
        or build["code"]
        or build["output"] != "beta 2\nalpha 1\ngamma 1\n"
    ):
        return False
    finish = event("finish")
    tokens = [r for r in rows if r["event"] == "token"]
    refs = [r for r in rows if r["event"] == "reference"]
    switches = [r for r in rows if r["event"] == "switch"]
    during = [
        r
        for r in tokens
        if event("build_start")["t"] < r["start"] < r["end"] < build["t"]
    ]
    print(
        f"{len(during)} tokens during build, {len(tokens)} total, {finish['replayed']} replayed"
    )
    if event("ready")["fixed"]:
        return all(r["mode"] == "H" for r in tokens)
    if [s["mode"] for s in switches] != ["L", "loading"] or not refs:
        print("Expected exactly one automatic shrink and restore with a reference run.")
        return False
    shrink, restore = switches
    ready = event("ready")
    dropped = (ready["memory"]["Rss"] - shrink["memory"]["Rss"]) / MIB
    print(
        f"H → L released {dropped:.1f} MiB RSS in {shrink['dispatch_ms']:.1f} ms. "
        f"L → H took {tokens[-1]['transition_ms']:.1f} ms asynchronously."
    )
    matches = sum(a["kv"] == b["kv"] for a, b in zip(tokens, refs, strict=True))
    errors = [r["error"] for r in refs if r["mode"] == "H"]
    print(f"KV {matches}/{len(tokens)}, high BF16 max error {max(errors)}")
    for mode in ("H", "L", "loading"):
        ms = sorted(r["ms"] for r in tokens if r["mode"] == mode)
        if ms:
            print(
                f"{mode} n={len(ms)} p50/p95/max ms "
                + "/".join(
                    f"{ms[math.ceil(q * len(ms)) - 1]:.1f}" for q in (0.5, 0.95, 1)
                )
            )
    return (
        event("build_start")["t"] < shrink["t"] < build["t"] < restore["t"]
        and shrink["free"] < ready["low"]
        and restore["free"] >= max(ready["high"], ready["low"] + ready["plane"])
        and dropped > 0.8 * ready["plane"] / MIB
        and any(r["mode"] == "L" and r["error"] > 0 for r in refs)
        and any(r["mode"] == "L" for r in during)
        and finish["recovered"] == 2
        and finish["forward"] == matches == len(tokens)
        and finish["batches"] == [1] * len(tokens)
        and finish["replayed"] == 0
        and max(errors) == 0
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, help="write measurements to a new JSONL file")
    p.add_argument(
        "--large",
        action="store_true",
        help="use 471 MiB of removable weights, needs 1.5 GB temporary disk",
    )
    p.add_argument(
        "--fixed",
        action="store_true",
        help="disable pressure control (may OOM inside the scope)",
    )
    p.add_argument(
        "--cap-mib",
        type=int,
        default=2048,
        help="limit for the model and compiler together (default 2048 MiB)",
    )
    p.add_argument(
        "--stage", choices=["prepare", "scope", "stream"], help=argparse.SUPPRESS
    )
    p.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not 512 <= args.cap_mib <= 3072:
        p.error("cap must be between 512 and 3072 MiB")
    if args.stage:
        group = scope(3072 if args.stage == "prepare" else args.cap_mib)
        if args.stage == "prepare":
            prepare(args.work, True)
        elif args.stage == "scope":
            supervise(
                args.work,
                group,
                [
                    sys.executable,
                    "-m",
                    "examples.pressure_demo",
                    *sys.argv[1:],
                    "--stage",
                    "stream",
                ],
            )
        else:
            if not args.large:
                prepare(args.work, False)
            stream(args.work, args.fixed)
        return
    if not all(shutil.which(tool) for tool in ("systemd-run", "make", "g++")):
        p.error("requires systemd-run, GNU Make and g++ on Linux")
    if args.trace:
        if args.trace.exists():
            p.error("--trace needs a new file path")
        args.trace.touch(exist_ok=False)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(Path(__file__).parent / "concordance", work / "cpp")
        for stage in ["prepare", "scope"] if args.large else ["scope"]:
            cap = 3072 if stage == "prepare" else args.cap_mib
            cmd = [
                "systemd-run",
                "--user",
                "--scope",
                "-p",
                f"MemoryMax={cap}M",
                "-p",
                "MemorySwapMax=0",
                "-p",
                "OOMPolicy=stop",
                sys.executable,
                "-m",
                "examples.pressure_demo",
                *sys.argv[1:],
                "--stage",
                stage,
                "--work",
                tmp,
            ]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as child:
                for line in child.stdout:
                    row = json.loads(line)
                    rows.append(row)
                    if args.trace:
                        with args.trace.open("a") as f:
                            f.write(line)
                    match row["event"]:
                        case "ready":
                            print(
                                f"Generating at BF16 under a {cap} MiB cap.", flush=True
                            )
                        case "build_start":
                            print(
                                "Building a word counter with four parallel compilers.",
                                flush=True,
                            )
                        case "switch":
                            print(
                                f"Headroom {row['free'] / MIB:.1f} MiB. "
                                f"{row['before']} → {row['mode']}",
                                flush=True,
                            )
                        case "build_end":
                            print(f"Make exited {row['code']}.", flush=True)
                        case "finish" if not args.fixed:
                            print("Checking against the BF16 reference.", flush=True)
                if child.wait():
                    raise SystemExit(child.returncode)
    if not report(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
