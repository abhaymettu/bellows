"""Single-stream Gemma text inference with atomic token-boundary policy changes."""

import copy
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

from .artifact import fingerprint, identity, manifest
from .deps import EMBED, LM, PLE, PROJ, graph, hf, inspect_graph, source_header
from .planes import (
    BF,
    Matrix,
    Projection,
    Rows,
    Workspace,
    discard,
    mapping,
    open_direct,
    read_into,
    release,
)


def elapsed(start):
    return (time.perf_counter() - start) * 1000


class Runtime:
    def __init__(
        self,
        artifact,
        policy="tail",
        threads=4,
        high="bf16",
        backing="anon",
        attn_implementation="eager",
        start_low=False,
    ):
        if (
            policy not in ("tail", "naive", "repair")
            or high not in ("bf16", "q8")
            or threads < 1
        ):
            raise ValueError("invalid policy, high precision or thread count")
        if backing not in ("anon", "cached", "file") or attn_implementation not in (
            "eager",
            "sdpa",
        ):
            raise ValueError("invalid backing or attention backend")
        torch.set_num_threads(threads)
        self.policy, self.high, self.backing = policy, high, backing
        self._control = threading.RLock()
        self._state = threading.Lock()
        self._worker = self._failure = self._prefix = None
        self._cancel = threading.Event()
        self._closed = False
        self.mode = "L"
        self.forward_tokens = self.replayed_tokens = self.last_transition_ms = 0
        self._suffix = []
        self._groups = defaultdict(list)
        self._fixed = []
        self._raw = []
        self._file = open(artifact, "rb")  # noqa: SIM115 - owned by Runtime.close
        self._direct = self._snapshot = None
        try:
            self.meta = manifest(self._file)
            self.model = graph(self.meta["config"], attn_implementation)
            current = inspect_graph(self.model)
            if any(self.meta["audit"][k] != v for k, v in current.items()):
                raise ValueError(
                    "Gemma source or cache graph changed. Re-audit and repack."
                )
            self.snapshot = Path(self.meta["snapshot"])
            self._snapshot = (self.snapshot / "model.safetensors").open("rb")
            _, _, digest = source_header(self._snapshot)
            if digest != self.meta["header_sha256"] or (
                identity(self._snapshot) != self.meta["identity"]
                and fingerprint(self._snapshot) != self.meta["sha256"]
            ):
                raise ValueError("snapshot changed")
            self._install(threads)
            self.cache = hf.DynamicCache(config=self.model.config)
            if start_low:
                self._checkpoint()
            else:
                self.expand()
        except BaseException:
            self.close()
            raise

    def _install(self, threads):
        model = self.model
        cfg = model.config
        ws = Workspace(threads)
        fd = self._file.fileno()
        source = self._snapshot.fileno()
        if self.backing == "anon":
            # Discard only this packed file's old clean cache (e.g. after
            # packing). Direct reads then populate anonymous pages once.
            discard(fd, 0, 0)
            self._direct = open_direct(fd)
        tensors = self.meta["tensors"]
        model.rotary_emb = hf.Gemma4TextRotaryEmbedding(cfg)
        model.embed_tokens = Rows(tensors[EMBED], source, cfg.hidden_size**0.5)
        model.embed_tokens_per_layer = Rows(
            tensors[PLE], source, cfg.hidden_size_per_layer_input**0.5
        )
        self._small_bytes = 0
        parts = {}
        for key, t in tensors.items():
            if key in (EMBED, PLE):
                continue
            if len(t["shape"]) == 1:
                owner, field = key.rsplit(".", 1)
                offset, size = t["base"]
                buf = bytearray(size)
                read_into(fd, offset, buf)
                self._small_bytes += size
                v = torch.frombuffer(buf, dtype=BF)
                setattr(
                    model.get_submodule(owner),
                    field,
                    nn.Parameter(v, False) if field == "weight" else v,
                )
                continue
            fixed = self.policy == "tail" and not t["tail"]
            if fixed and self.high == "bf16":
                # The immutable head never has two representations resident.
                # Direct read of the snapshot avoids decoding it at startup.
                rows, cols = t["shape"]
                buf = mapping(
                    source,
                    t["source"],
                    2 * rows * cols,
                    "cached" if self.backing == "cached" else "anon",
                )
                self._raw.append(buf)
                with torch.device("meta"):
                    op = nn.Linear(cols, rows, bias=False)
                op.weight = nn.Parameter(
                    torch.frombuffer(buf, dtype=BF).view(rows, cols), False
                )
            else:
                op = Matrix(t, ws, fd, self.backing, self.high, self._direct)
                if fixed:
                    self._fixed.append(op)
                    op.ref = op.load(self._cancel)
                    op.active = True
                else:
                    self._groups[t["layer"]].append(op)
            if key == LM:
                self.lm_head = op
            elif key.startswith("ple_"):
                parts[key] = op
            else:
                model.set_submodule(key.removesuffix(".weight"), op)
        model.set_submodule(
            PROJ.removesuffix(".weight"),
            Projection(parts["ple_head"], parts["ple_tail"]),
        )
        if any(v.is_meta for v in (*model.parameters(), *model.buffers())):
            raise RuntimeError("incomplete model")
        model.eval()
        self._groups = dict(sorted(self._groups.items()))
        self._changing = [m for group in self._groups.values() for m in group]
        self._base_bytes = (
            sum(map(len, self._raw))
            + self._small_bytes
            + sum(len(m.base) for m in self._changing + self._fixed)
            + sum(len(m.ref) for m in self._fixed)
        )
        self._ref_bytes = sum(m.t["ref"][1] for m in self._changing) // (
            3 if self.high == "q8" else 1
        )
        self._loaded = 0
        self.last_forward_high = ()
        # Avoid speculative large reads for token lookups.
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(source, 0, 0, os.POSIX_FADV_RANDOM)

    def _check(self):
        if self._closed:
            raise RuntimeError("closed runtime")
        if self._failure is not None:
            raise RuntimeError("asynchronous expansion failed") from self._failure

    def _checkpoint(self):
        if self.policy == "repair" and self._prefix is None:
            # Dynamic layers replace tensors with cat/slice. Keep the old
            # references, including sliding tails that crop() cannot recover.
            self._prefix = copy.copy(self.cache)
            self._prefix.layers = [copy.copy(layer) for layer in self.cache.layers]

    def shrink(self):
        with self._control:
            self._check()
            if self.mode == "L":
                return
            start = time.perf_counter()
            self._cancel.set()
            self.wait()
            self._checkpoint()
            with self._state:
                for m in self._changing:
                    m.active = False
                    m.drop()
                self._loaded = 0
                self.mode = "L"
                self.last_transition_ms = elapsed(start)

    def _restore(self, start):
        pending = []
        try:
            for group in self._groups.values():
                for m in group:
                    pending.append((m, m.load(self._cancel)))
                # I/O is outside the lock. The next token sees all or none
                # of this layer, including row slices of the PLE projection.
                with self._state:
                    if self._cancel.is_set():
                        return
                    for m, buf in pending:
                        m.ref = buf
                        self._loaded += len(buf)
                    pending.clear()
            if self._prefix is not None:
                self.cache, self._prefix = self._prefix, None
                for ids in self._suffix:
                    self._run(ids, replay=True)
                self._suffix.clear()
            with self._state:
                self.mode = "H"
                self.last_transition_ms = elapsed(start)
        except BaseException as error:  # noqa: BLE001 - surface worker errors in wait()
            if not (isinstance(error, InterruptedError) and self._cancel.is_set()):
                self._failure = error
        finally:
            for m, buf in pending:
                buf.close()

    def expand(self, async_=False):
        with self._control:
            self._check()
            if async_ and self.policy != "tail":
                raise ValueError("async expansion only supports cache-invariant tail")
            if self.mode != "L":
                if not async_:
                    self.wait()
                return
            start = time.perf_counter()
            self.mode = "loading"
            self._cancel.clear()
            if async_:
                self._worker = threading.Thread(
                    target=self._restore, args=(start,), name="bellows-load"
                )
                self._worker.start()
            else:
                self._restore(start)
                self._check()

    def wait(self):
        with self._control:
            if self._worker:
                self._worker.join()
                self._worker = None
            self._check()

    @torch.inference_mode()
    def _run(self, ids, replay=False):
        with self._state:
            for m in self._changing:
                m.active = m.ref is not None
            self.last_forward_high = tuple(
                i for i, group in self._groups.items() if group[0].active
            )
        result = self.model(
            input_ids=torch.tensor([ids]),
            cache=self.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        self.forward_tokens += len(ids)
        if replay:
            self.replayed_tokens += len(ids)
            return
        if self._prefix is not None:
            self._suffix.append(ids)
        logits = self.lm_head(result.last_hidden_state[:, -1:, :]).flatten()
        cap = self.model.config.final_logit_softcapping
        return torch.tanh(logits / cap) * cap if cap is not None else logits

    def prefill(self, token_ids):
        ids = tuple(int(i) for i in token_ids)
        with self._control:
            self._check()
            cfg = self.model.config
            if not ids or min(ids) < 0 or max(ids) >= cfg.vocab_size:
                raise ValueError("expected nonempty text token IDs")
            if self.cache.get_seq_length() + len(ids) > cfg.max_position_embeddings:
                raise ValueError("context length exceeded")
            try:
                return self._run(ids)
            except BaseException:
                # A failed forward may have written a prefix of the cache.
                self.close()
                raise

    def step(self, token_id):
        return self.prefill((token_id,))

    def stats(self):
        self._check()
        with self._state:
            return {
                "policy": self.policy,
                "high": self.high,
                "mode": self.mode,
                "backing": self.backing,
                "direct_fd": self._direct is not None,
                "bytes_mapped": self._base_bytes + self._loaded,
                "bytes_evicted": self._ref_bytes - self._loaded,
                "refinement_bytes": self._ref_bytes,
                "last_forward_high": self.last_forward_high,
                "layers_high": [
                    i for i, g in self._groups.items() if g[0].ref is not None
                ],
                "layers_low": [i for i, g in self._groups.items() if g[0].ref is None],
                "last_transition_ms": self.last_transition_ms,
                "forward_tokens": self.forward_tokens,
                "replayed_tokens": self.replayed_tokens,
                "lookup_bytes": self.model.embed_tokens.read_bytes
                + self.model.embed_tokens_per_layer.read_bytes,
            }

    def close(self):
        with self._control:
            if self._closed:
                return
            self._closed = True
            self._cancel.set()
            if self._worker:
                self._worker.join()
            for group in [self._fixed, *self._groups.values()]:
                for m in group:
                    m.drop()
                    release(m.base, m.fd, m.t["base"], m.backing)
            # torch.frombuffer keeps the anonymous head alive until the
            # owning model (including any external references) is gone.
            self.model = self.cache = self._prefix = None
            self._raw.clear()
            if self._direct is not None:
                os.close(self._direct)
            self._file.close()
            if self._snapshot:
                self._snapshot.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
