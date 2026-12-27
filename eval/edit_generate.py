"""Greedy matched batches. Time t predicts emitted_ids[t] using emitted_ids[:t]."""

import time

import torch

WINDOWS = {
    "bf16": (),
    "bellows-early": ((16, 112),),
    "bellows-mid": ((48, 144),),
    "bellows-multi": ((24, 72), (104, 152)),
    "static-q4": (),
    "static-tail4": (),
    "full-q4-pressure": ((48, 144),),
    "static-q8": (),
}
STATIC = {"static-q4": "full4", "static-tail4": "tail4", "static-q8": "full8"}


def mode(arm, t):
    if any(a <= t < b for a, b in WINDOWS[arm]):
        return "full4" if arm == "full-q4-pressure" else "tail4"
    return STATIC.get(arm, "bf16")


def divergence(arm, ids, reference):
    n = min(len(ids), len(reference))
    first = next((i for i in range(n) if ids[i] != reference[i]), None)
    if first is None and len(ids) != len(reference):
        first = n
    return {
        "first_diverge_step_vs_bf16": first,
        "diverged_during_low": first is not None
        and first < n
        and any(a <= first < b for a, b in WINDOWS[arm]),
    }


def compare(cache, oracle, actual, expected, writers):
    if len(cache.layers) != len(oracle.layers) or len(cache.layers) < len(writers):
        raise ValueError("missing KV writers")
    same = []
    for i in writers:
        a, b = cache.layers[i], oracle.layers[i]
        for x, y in [(a.keys, b.keys), (a.values, b.values)]:
            if x is None or y is None:
                raise ValueError("uninitialized KV")
            same.append(
                (x.view(torch.int16) == y.view(torch.int16)).flatten(1).all(1)
                if x.shape == y.shape and a.get_seq_length() == b.get_seq_length()
                else torch.zeros(len(actual), dtype=torch.bool, device=actual.device)
            )
    matches = torch.stack(same).all(0)
    max_abs = (actual - expected).abs().amax(1)
    p, q = expected.double().log_softmax(-1), actual.double().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(1)
    return [
        {"kv_match": m, "max_abs": d, "kl": k}
        for m, d, k in zip(matches.tolist(), max_abs.tolist(), kl.tolist())
    ]


@torch.inference_mode()
def generate(engine, prompts, arm, budget, eos, pad, verify):
    """Keep geometry fixed even after individual EOS. Replays never touch live Bellows KV."""
    n = len(prompts)
    width = max(map(len, prompts))
    ids = torch.full((n, width + budget), pad, dtype=torch.long)
    mask = torch.ones_like(ids)
    for i, prompt in enumerate(prompts):
        ids[i, width - len(prompt) : width] = torch.tensor(prompt)
        mask[i, : width - len(prompt)] = 0
    mask = mask.to(engine.device)
    positions = (mask.cumsum(1) - 1).clamp_min(0)

    def forward(start, end, cache=None):
        return engine.forward(
            ids[:, start:end], mask[:, :end], positions[:, start:end], cache
        )

    def clock():
        if engine.device.type == "cuda":
            torch.cuda.synchronize(engine.device)
        return time.perf_counter()

    answers = [[] for _ in prompts]
    done = set()
    recovery = [[] for _ in prompts]
    transitions = []
    timings = {}
    engine.switch(mode(arm, 0))
    cache = None
    started = clock()
    check_s = 0
    for t in range(budget):
        end = width + t
        start = end - 1 if t else 0
        next_mode = mode(arm, t)
        changed = next_mode != engine.mode
        if changed:
            tick = clock()
            engine.switch(next_mode)
            replay = arm == "full-q4-pressure"
            if replay:
                cache = None
                _, cache = forward(0, start)
            transitions.append(
                {
                    "step": t,
                    "mode": next_mode,
                    "replay": replay,
                    "wall_s": clock() - tick,
                }
            )
        logits, cache = forward(start, end, cache)
        if verify and changed and next_mode == "bf16" and arm.startswith("bellows-"):
            tick = clock()
            # Use the same left padding, batch size and singleton decode geometry.
            expected, oracle = forward(0, width)
            for col in range(width, end):
                expected, oracle = forward(col, col + 1, oracle)
            checks = compare(
                cache, oracle, logits, expected, engine.meta["audit"]["writers"]
            )
            for i, result in enumerate(checks):
                if i not in done:
                    recovery[i].append(
                        dict(step=t, oracle_tokens=len(prompts[i]) + t, **result)
                    )
            del oracle, expected
            check_s += clock() - tick
        tokens = logits.argmax(-1).cpu().tolist()
        for i, token in enumerate(tokens):
            if i not in done:
                answers[i].append(token)
                ids[i, end] = token
                if token in eos:
                    done.add(i)
        if t == 0:
            prefill = clock() - started
        if len(done) == n:
            break
    elapsed = clock() - started - check_s
    timings.update(
        wall_s=elapsed,
        batch_size=n,
        batch_emitted_tokens=sum(map(len, answers)),
        batch_steps=t + 1,
        oracle_wall_s=check_s,
        prefill_first_token_s=prefill,
        decode_tok_s=(sum(map(len, answers)) - n) / max(1e-9, elapsed - prefill),
    )
    results = []
    for i, answer in enumerate(answers):
        events = [e for e in transitions if e["step"] < len(answer)]
        replayed = sum(len(prompts[i]) + e["step"] - 1 for e in events if e["replay"])
        results.append(
            dict(
                arm=arm,
                prompt_tokens=len(prompts[i]),
                emitted_tokens=len(answer),
                emitted_ids=answer,
                stop="eos" if i in done else "budget",
                transition_steps=[e["step"] for e in events],
                transitions=events,
                replayed_tokens=replayed,
                transition_wall_s=sum(e["wall_s"] for e in events),
                low_tokens_actual=sum(
                    mode(arm, j) != "bf16" for j in range(len(answer))
                ),
                recovery=recovery[i],
                **timings,
            )
        )
    return results
