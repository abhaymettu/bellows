"""Run once per output directory. Resume with the same arguments after interruption."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .edit_grade import grade
from .edit_tasks import TASKS

REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
TRANSFORMERS = "5.27.1"


def colab_snapshot():
    # The offline entry points never install anything or resolve a remote model.
    import torch

    if not Path("/content").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("--colab requires a Colab GPU VM")
    try:
        installed = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed != TRANSFORMERS:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "transformers==" + TRANSFORMERS,
            ]
        )
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            "google/gemma-4-E4B-it",
            revision=REVISION,
            allow_patterns=[
                "*.json",
                "*.jinja",
                "*.model",
                "tokenizer*",
                "model.safetensors",
            ],
            cache_dir="/content/bellows-hub",
            token=False,
        )
    )


def ordered_tasks():
    groups = [
        [t for t in TASKS if t.category == c]
        for c in ("bugfix", "feature", "algorithm", "debug")
    ]
    return [t for group in zip(*groups, strict=True) for t in group]


def validate_tasks(tasks):
    for task in tasks:
        good = grade(task, task.definition(task.solution))
        bad = grade(task, task.definition(task.starter_body))
        if not good["passed"] or bad["passed"]:
            raise RuntimeError(
                f"grader preflight failed {task.task_id}: {good['stderr_excerpt']}"
            )
    print(
        f"Grader preflight: {len(tasks)} gold passes and starter failures", flush=True
    )


def resume(out, manifest):
    out.mkdir(exist_ok=True, parents=True)
    path = out / "manifest.json"
    log = out / "records.jsonl"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("manifest changed, choose another output directory")
    else:
        if log.exists():
            raise ValueError("records without manifest")
        tmp = out / "manifest.tmp"
        tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    rows = {}
    if log.exists():
        with log.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    # Treat newline as the commit marker. Preserve all partial bytes.
                    with tempfile.NamedTemporaryFile(
                        dir=out, suffix=".partial", delete=False
                    ) as f:
                        f.write(line)
                    stream.truncate(stream.tell() - len(line))
                    break
                row = json.loads(line)
                key = row["task_id"], row["arm"]
                if (
                    key in rows
                    or key[0] not in manifest["tasks"]
                    or key[1] not in manifest["arms"]
                ):
                    raise ValueError(f"invalid or duplicate record {key}")
                rows[key] = row
    return rows


def tokenizer_setup(path, tasks):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": t.prompt()}],
            add_generation_prompt=True,
            return_dict=False,
            enable_thinking=False,
        )
        for t in tasks
    ]
    config = path / "generation_config.json"
    stop = (
        json.loads(config.read_text()).get("eos_token_id") if config.exists() else None
    )
    eos = set(stop if isinstance(stop, list) else [stop])
    eos.add(tokenizer.eos_token_id)
    eos.add(tokenizer.get_vocab().get("<turn|>"))
    eos.discard(None)
    if not eos:
        raise ValueError("missing EOS")

    def decode(ids, skip=True):
        return tokenizer.decode(
            ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False
        )

    return prompts, decode, eos, tokenizer.pad_token_id or 0


def run(args):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    device = args.device or ("cuda" if args.colab else "cpu")
    if args.colab and device != "cuda":
        raise ValueError("Colab runs require CUDA")
    tasks = ordered_tasks()[: args.limit]
    validate_tasks(tasks)
    snapshot = colab_snapshot() if args.colab else args.snapshot

    from .edit_generate import WINDOWS, divergence, generate
    from .edit_model import Engine, logical_bytes, parity, synthetic
    from .edit_stats import report

    if args.synthetic:
        snapshot = synthetic(args.out / "synthetic")
        # Deliberately exercise unequal padding and the tiny sliding window.
        prompts = [
            [2] + [b + 3 for b in t.prompt().encode()[: 40 + i % 9]]
            for i, t in enumerate(tasks)
        ]

        def decode(ids, skip=True):
            return bytes((i - 3) % 256 for i in ids).decode(errors="replace")

        eos, pad = set(), 0
    else:
        prompts, decode, eos, pad = tokenizer_setup(snapshot, tasks)
    errors = parity(device)
    print("Native decoded weight max abs", errors, flush=True)
    engine = Engine(snapshot, device, args.q8)
    audit = engine.meta["audit"]
    if args.colab and (
        audit["writers"] != list(range(24)) or len(audit["reads"]) != 18
    ):
        raise ValueError("unexpected E4B dependency cut")
    arms = [a for a in WINDOWS if args.q8 or a != "static-q8"]
    files = sorted(Path(__file__).parent.glob("*edit*.py"))
    manifest = {
        "synthetic": args.synthetic,
        "revision": REVISION if args.colab else None,
        "torch": str(torch.__version__),
        "transformers": importlib.metadata.version("transformers"),
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "cuda": torch.version.cuda,
        "attn": "eager",
        "deterministic": True,
        "codec_max_abs": errors,
        "source_sha256": audit["source_sha256"],
        "benchmark_sha256": hashlib.sha256(
            b"".join(f.read_bytes() for f in files)
        ).hexdigest(),
        "header_sha256": engine.meta["header_sha256"],
        "writers": audit["writers"],
        "reads": audit["reads"],
        "batch_size": args.batch_size,
        "budget": args.max_new_tokens,
        "verify_all": args.verify_all,
        "tasks": [t.task_id for t in tasks],
        "prompt_ids": prompts,
        "eos": sorted(eos),
        "pad": pad,
        "arms": arms,
        "windows": {a: [list(w) for w in WINDOWS[a]] for a in arms},
        "memory": logical_bytes(engine.meta),
    }
    rows = resume(args.out, manifest)
    with (args.out / "records.jsonl").open("a") as log:
        for start in range(0, len(tasks), args.batch_size):
            group = tasks[start : start + args.batch_size]
            ids = prompts[start : start + args.batch_size]
            for arm in arms:
                if all((t.task_id, arm) in rows for t in group):
                    continue
                outputs = generate(
                    engine,
                    ids,
                    arm,
                    args.max_new_tokens,
                    eos,
                    pad,
                    args.verify_all or start < 12,
                )
                for task, result in zip(group, outputs, strict=True):
                    key = task.task_id, arm
                    if key in rows:
                        if rows[key]["emitted_ids"] != result["emitted_ids"]:
                            raise ValueError(f"nonreproducible partial batch {key}")
                        continue
                    emitted = result["emitted_ids"]
                    baseline = (
                        emitted
                        if arm == "bf16"
                        else rows[task.task_id, "bf16"]["emitted_ids"]
                    )
                    row = dict(
                        task_id=task.task_id,
                        category=task.category,
                        batch=start,
                        raw_with_special=decode(emitted, False),
                        **result,
                        **divergence(arm, emitted, baseline),
                        **grade(task, decode(emitted)),
                    )
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    os.fsync(log.fileno())
                    rows[key] = row
                print(
                    f"{len(rows)}/{len(tasks) * len(arms)} {arm} batch={start} "
                    f"{outputs[0]['wall_s']:.3f}s",
                    flush=True,
                )
    result = report(args.out)
    if result["rows"] != result["expected"]:
        raise RuntimeError("incomplete run")
    print(args.out / "summary.json", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--colab", action="store_true")
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--q8", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 60 or args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("expected 1..60 tasks, positive batch size and token budget")
    run(args)


if __name__ == "__main__":
    main()
