"""Offline conversations. Synthetic runs use byte IDs, never their quality scores."""

TASKS = {
    "json": [
        (
            "user",
            'Given HTTP 429 and Retry-After: 12, emit only JSON with keys "retry" (bool) and "delay_s" (int).',
        )
    ],
    "debug": [
        (
            "user",
            """Explain this asyncio traceback and patch the caller without blocking the loop.
worker.py:44 in flush
    asyncio.run(client.send(records))
RuntimeError: asyncio.run() cannot be called from a running event loop
flush() is async. Preserve cancellation and let the caller observe send failures.""",
        )
    ],
    "edit": [
        (
            "user",
            """We run a small event processor in Python. A device can resend the same packet
after a timeout. Sequence numbers restart at zero when a device reboots. Explain why
we can't use sequence alone for idempotency, then suggest a key that will survive retries.""",
        ),
        (
            "assistant",
            """Two devices can both emit sequence zero. A reboot can also reuse a sequence
on the same device. Include device ID and a stable per-boot ID with the sequence.
Store that composite key atomically with the work that should happen only once.""",
        ),
        (
            "user",
            """Please implement that suggestion in the code below. Return a unified diff.
Fix ingest and flush together, keep caller signatures unchanged, and add regression tests.
The sink accepts a stable idempotency key, so retries may call send more than once.
Do not assume callbacks run under a lock. A single worker owns this object.
Only advance the cursor when a batch is fully durable. Malformed input must fail
without changing the queue. Duplicate payloads can arrive out of order.

# spool.py
from dataclasses import dataclass

@dataclass(frozen=True)
class Packet:
    device: str
    boot: str
    seq: int
    payload: bytes

class Spool:
    def __init__(self, sink):
        self.sink = sink
        self.seen = set()
        self.pending = []
        self.cursor = 0

    def ingest(self, packets):
        for packet in packets:
            if packet.seq in self.seen:
                continue
            self.pending.append(packet)
            self.seen.add(packet.seq)

    def flush(self):
        while self.pending:
            packet = self.pending.pop(0)
            self.sink.send(packet.payload, key=str(packet.seq))
            self.cursor += 1

# test_spool.py
from spool import Packet, Spool

class Sink:
    def __init__(self):
        self.saved = {}
        self.calls = 0

    def send(self, payload, *, key):
        self.calls += 1
        if self.calls == 2:
            raise TimeoutError('ACK lost')
        self.saved.setdefault(key, payload)

def test_reboot():
    sink = Sink()
    spool = Spool(sink)
    spool.ingest([Packet('a', 'first', 0, b'x'), Packet('a', 'second', 0, b'y')])
    try:
        spool.flush()
    except TimeoutError:
        spool.flush()
    assert len(sink.saved) == 2
    assert spool.cursor == 2

# CI output
E       AssertionError: assert 1 == 2
E        +  where 1 = len({'0': b'x'})
test_spool.py:22: AssertionError

Also cover delimiter collisions in keys, a duplicate inside one batch, negative sequence
numbers and a timeout on the final packet. Avoid new dependencies. Treat the first
occurrence of an ID as authoritative. Keep the fix readable for a teammate.""",
        ),
    ],
}


def prompt_ids(name, snapshot=None):
    if snapshot is None:
        return [2, *[x + 3 for _, s in TASKS[name] for x in s.encode()]]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    messages = [{"role": r, "content": s} for r, s in TASKS[name]]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=False
    )
    if name == "edit" and len(ids) <= 600:
        raise ValueError("Edit prompt failed to cross sliding window")
    return ids
