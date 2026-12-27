import argparse
import json
import os
import sys

from .control import Controls, send


def generate(args):
    from transformers import AutoTokenizer

    from .runtime import Runtime

    with (
        Controls(args.socket, args.pressure, settle=args.pressure_settle) as controls,
        Runtime(
            args.artifact,
            policy=args.policy,
            threads=args.threads,
            high=args.high,
            backing=args.backing,
            start_low=args.low,
        ) as r,
    ):
        tok = AutoTokenizer.from_pretrained(r.snapshot, local_files_only=True)
        config = json.loads((r.snapshot / "generation_config.json").read_text())
        stop = config["eos_token_id"]
        stop = {stop} if isinstance(stop, int) else set(stop)
        if args.raw:
            ids = tok.encode(args.prompt)
        else:
            ids = tok.apply_chat_template(
                [{"role": "user", "content": args.prompt}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        print(
            json.dumps(dict(pid=os.getpid(), **r.stats())), file=sys.stderr, flush=True
        )
        emitted = []
        shown = ""
        for _ in range(args.tokens):
            if controls.poll(r):
                print(json.dumps(r.stats()), file=sys.stderr, flush=True)
            token = int(r.prefill(ids).argmax())
            if token in stop:
                break
            ids = [token]
            emitted.append(token)
            text = tok.decode(
                emitted, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if not text.endswith("\ufffd") and text.startswith(shown):
                print(text[len(shown) :], end="", flush=True)
                shown = text
        print()
        print(json.dumps(r.stats()), file=sys.stderr)


def main():
    p = argparse.ArgumentParser(prog="bellows")
    sub = p.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("snapshot")
    packer = sub.add_parser("pack")
    packer.add_argument("snapshot")
    packer.add_argument("artifact")
    packer.add_argument("--threads", type=int, default=4)
    gen = sub.add_parser("generate")
    gen.add_argument("artifact")
    gen.add_argument("prompt")
    gen.add_argument("--threads", type=int, default=4)
    gen.add_argument("--tokens", type=int, default=64)
    gen.add_argument("--low", action="store_true")
    gen.add_argument("--raw", action="store_true")
    gen.add_argument("--socket")
    gen.add_argument("--pressure", type=float, nargs=2, metavar=("LOW_GIB", "HIGH_GIB"))
    gen.add_argument(
        "--pressure-settle",
        type=float,
        default=0,
        metavar="SECONDS",
        help="require this long above the recovery threshold before restoring",
    )
    gen.add_argument("--policy", choices=("tail", "naive", "repair"), default="tail")
    gen.add_argument("--high", choices=("bf16", "q8"), default="bf16")
    gen.add_argument("--backing", choices=("anon", "cached", "file"), default="anon")
    control = sub.add_parser("control")
    control.add_argument("socket")
    control.add_argument("action", choices=("low", "high"))
    args = p.parse_args()
    if args.command == "pack":
        from .artifact import pack

        print(
            json.dumps(
                pack(args.snapshot, args.artifact, args.threads)["audit"], indent=2
            )
        )
    elif args.command == "audit":
        from .deps import inventory

        print(json.dumps(inventory(args.snapshot), indent=2))
    elif args.command == "control":
        send(args.socket, args.action)
    else:
        generate(args)


if __name__ == "__main__":
    main()
