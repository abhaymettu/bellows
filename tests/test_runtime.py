import json

import pytest
import torch
from safetensors.torch import save_file
from transformers.models.gemma4 import modeling_gemma4 as hf

from bellows import Runtime, pack
from bellows.deps import PREFIX, inventory


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    path = tmp_path_factory.mktemp("gemma")
    torch.manual_seed(40)
    torch.set_num_threads(2)
    raw = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "global_head_dim": 64,
        "layer_types": ["sliding_attention", "full_attention"] * 3,
        "sliding_window": 4,
        "num_kv_shared_layers": 2,
        "hidden_size_per_layer_input": 32,
        "vocab_size": 256,
        "vocab_size_per_layer_input": 256,
        "final_logit_softcapping": 30.0,
    }
    cfg = hf.Gemma4Config(text_config=raw, vision_config=None, audio_config=None)
    cfg._attn_implementation = cfg.text_config._attn_implementation = "eager"
    oracle = hf.Gemma4ForConditionalGeneration(cfg).eval()
    # Keep nonpersistent RoPE frequencies in fp32, as in from_pretrained.
    text = oracle.model.language_model
    text.layers[2].layer_scalar.fill_(0.875)
    oracle.bfloat16()
    text.rotary_emb = hf.Gemma4TextRotaryEmbedding(text.config)
    state = {PREFIX + k: v for k, v in text.state_dict().items()}
    state[PREFIX + "layers.4.self_attn.k_proj.weight"] = torch.ones(
        32, 64, dtype=torch.bfloat16
    )
    save_file(state, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps({"text_config": raw}))
    artifact = path / "tiny.bellows"
    pack(path, artifact, threads=2)
    return artifact, oracle


def test_dependency_cut(fixture):
    artifact, _ = fixture
    meta = inventory(artifact.parent)
    assert meta["audit"]["reads"] == {"4": 2, "5": 3}
    assert meta["audit"]["ignored"] == ["layers.4.self_attn.k_proj.weight"]
    t = meta["tensors"]
    for k in (
        "input_layernorm",
        "self_attn.k_proj",
        "self_attn.k_norm",
        "self_attn.v_proj",
    ):
        assert not t[f"layers.3.{k}.weight"]["tail"]
    for k in (
        "self_attn.q_proj",
        "self_attn.o_proj",
        "mlp.down_proj",
        "per_layer_projection",
    ):
        assert t[f"layers.3.{k}.weight"]["tail"]
    assert t["lm_head.weight"]["tail"]
    assert not t["embed_tokens.weight"]["tail"]


def check_cache(a, b):
    from bellows.verify import digest

    assert digest(a) == digest(b)
    assert a.get_seq_length() == b.get_seq_length()
    for left, right in zip(a.layers, b.layers, strict=True):
        for key in ("keys", "values"):
            x, y = getattr(left, key, None), getattr(right, key, None)
            if x is not None or y is not None:
                torch.testing.assert_close(x, y, atol=0, rtol=0)


@torch.inference_mode()
def test_repeated_transitions(fixture):
    artifact, oracle = fixture
    ids = [2, 10, 4, 6, 15]
    cache = hf.DynamicCache(config=oracle.config.text_config)
    with Runtime(artifact, threads=2) as r:
        updates = []
        update = r.cache.update

        def trace(k, v, i, *args, **kwargs):
            updates.append((i, k.shape[-2]))
            return update(k, v, i, *args, **kwargs)

        r.cache.update = trace
        for mode in "HLLLHHLLH":
            if mode == "L":
                r.shrink()
            else:
                r.expand()
            updates.clear()
            y = r.prefill(ids)
            true = oracle(
                input_ids=torch.tensor([ids]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            assert updates == [(i, len(ids)) for i in range(4)]
            check_cache(r.cache, cache)
            if mode == "H":
                torch.testing.assert_close(y, true.logits.flatten(), atol=0, rtol=0)
            else:
                assert not torch.equal(y, true.logits.flatten())
            ids = [y.argmax().item()]
        assert (
            r.forward_tokens == cache.get_seq_length() == 13 and r.replayed_tokens == 0
        )
        assert r.stats()["lookup_bytes"] == 13 * (64 + 6 * 32) * 2


@pytest.mark.parametrize("policy", ["naive", "repair"])
@torch.inference_mode()
def test_control_drift_and_repair(fixture, policy):
    artifact, oracle = fixture
    cache = hf.DynamicCache(config=oracle.config.text_config)
    with Runtime(artifact, threads=2, policy=policy) as r:
        for n, ids in enumerate([[2, 3, 4, 5, 6], [8], [13, 21, 34, 55], [89], [144]]):
            if n == 1:
                r.shrink()
            if n == 4:
                r.expand()
            y = r.prefill(ids)
            ref = oracle(
                input_ids=torch.tensor([ids]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        if policy == "repair":
            assert r.replayed_tokens == 6
            check_cache(r.cache, cache)
            assert torch.equal(y, ref.logits.flatten())
        else:
            assert r.replayed_tokens == 0
            assert not torch.equal(r.cache.layers[1].keys, cache.layers[1].keys)
            assert not torch.equal(y, ref.logits.flatten())


@pytest.mark.parametrize("high,backing", [("q8", "anon"), ("bf16", "file")])
def test_async(fixture, monkeypatch, high, backing):
    import threading

    from bellows.planes import Matrix

    artifact, _ = fixture
    with Runtime(artifact, high=high, threads=2, backing=backing) as r:
        x = r.step(2)
        r.shrink()
        budget = r.stats()["bytes_mapped"] + r.stats()["bytes_evicted"]
        ready, go = threading.Event(), threading.Event()
        load = Matrix.load

        def blocked(self, cancel):
            if self.t["layer"] == 4:
                ready.set()
                assert go.wait(10)
            return load(self, cancel)

        monkeypatch.setattr(Matrix, "load", blocked)
        r.expand(async_=True)
        try:
            assert ready.wait(10)
            assert r.stats()["layers_high"] == [3]
            assert r.mode == "loading"
            y = r.step(3)
        finally:
            go.set()
        r.wait()
        assert r.mode == "H" and r.stats()["bytes_mapped"] == budget
        z = r.step(4)
        r.shrink()
        r.expand(async_=True)
        r.shrink()
        assert r.mode == "L" and not r.stats()["layers_high"]
        assert r.forward_tokens == 3 and not r.replayed_tokens
    with Runtime(artifact, high=high, threads=2) as ref:
        assert torch.equal(x, ref.step(2))
        assert not torch.equal(y, ref.step(3))
        assert torch.equal(z, ref.step(4))


def test_control_socket_and_pressure(fixture, tmp_path, monkeypatch):

    from bellows.control import Controls, send

    artifact, _ = fixture
    path = tmp_path / "request"
    with Runtime(artifact, threads=2) as r, Controls(path, (1, 2)) as c:
        monkeypatch.setattr("bellows.control.available", lambda: 0)
        assert c.poll(r) and r.mode == "L"
        monkeypatch.setattr("bellows.control.available", lambda: 1500000000)
        assert not c.poll(r)
        send(path, "high")
        assert c.poll(r)
        r.wait()
        assert r.mode == "H"
    assert not path.exists()


def test_corrupted_snapshot(fixture, tmp_path):
    import shutil

    artifact, _ = fixture
    path = tmp_path / "broken"
    shutil.copytree(artifact.parent, path)
    with (path / "model.safetensors").open("r+b") as f:
        f.seek(-2, 2)
        f.write(b"\x00\x00")
    # Repacking the copy is valid, but changing its bytes afterwards isn't.
    pack(path, path / "copy")
    with (path / "model.safetensors").open("r+b") as f:
        f.seek(-2, 2)
        f.write(b"\x01\x00")
    with pytest.raises(ValueError, match="snapshot changed"):
        Runtime(path / "copy", threads=2)


@torch.inference_mode()
def test_512_window_and_real_layer_pattern(tmp_path):
    """All 42 stages at reduced width, crossing the real window twice."""
    torch.manual_seed(42)
    torch.set_num_threads(2)
    raw = {
        "num_hidden_layers": 42,
        "num_kv_shared_layers": 18,
        "sliding_window": 512,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "head_dim": 32,
        "global_head_dim": 64,
        "hidden_size_per_layer_input": 32,
        "vocab_size": 128,
        "vocab_size_per_layer_input": 128,
    }
    cfg = hf.Gemma4TextConfig(**raw)
    cfg._attn_implementation = "eager"
    text = hf.Gemma4TextModel(cfg).eval().bfloat16()
    text.rotary_emb = hf.Gemma4TextRotaryEmbedding(cfg)
    save_file(
        {PREFIX + k: v for k, v in text.state_dict().items()},
        tmp_path / "model.safetensors",
    )
    (tmp_path / "config.json").write_text(json.dumps({"text_config": raw}))
    path = tmp_path / "layers.bellows"
    pack(tmp_path, path, threads=2)
    cache = hf.DynamicCache(config=cfg)
    with Runtime(path, threads=2) as r:
        assert r.meta["audit"]["stores"] == {
            "sliding_attention": 22,
            "full_attention": 23,
        }
        assert r.meta["audit"]["writers"] == list(range(24))
        ids = [2] + [i % 127 for i in range(510)]
        for mode in "HLLHLH":
            if mode == "L":
                r.shrink()
            else:
                r.expand()
            y = r.prefill(ids)
            out = text(
                input_ids=torch.tensor([ids]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            expected = torch.nn.functional.linear(
                out.last_hidden_state[:, -1, :], text.embed_tokens.weight
            )
            check_cache(r.cache, cache)
            if mode == "H":
                torch.testing.assert_close(y, expected.flatten(), atol=0, rtol=0)
            ids = [int(y.argmax())]
        assert cache.layers[22].keys.shape[-2] == 511
        assert cache.layers[23].keys.shape[-2] == 516
        assert r.forward_tokens == 516 and not r.replayed_tokens


def test_async_read_failure_is_visible(fixture, monkeypatch):
    from bellows.planes import Matrix

    artifact, _ = fixture
    with Runtime(artifact, threads=2, start_low=True) as r:

        def fail(self, cancel):
            raise OSError("unavailable refinement")

        monkeypatch.setattr(Matrix, "load", fail)
        r.expand(async_=True)
        with pytest.raises(RuntimeError, match="asynchronous expansion failed") as err:
            r.wait()
        assert isinstance(err.value.__cause__, OSError)
        with pytest.raises(RuntimeError):
            r.step(1)


def test_no_duplicate_resident_planes(fixture, monkeypatch):
    """Count even unpublished mmap payloads during cancel and re-expansion."""
    from bellows import planes

    artifact, _ = fixture
    track = []
    real_mapping = planes.mapping
    peak = 0

    def tracked(*args, **kwargs):
        nonlocal peak
        buf = real_mapping(*args, **kwargs)
        track.append(buf)
        peak = max(peak, sum(len(m) for m in track if not m.closed))
        return buf

    # Fixed BF16 head mappings do not change during a transition. Count
    # the base and every refinement, including partial worker loads.
    monkeypatch.setattr(planes, "mapping", tracked)
    with Runtime(artifact, threads=2, start_low=True) as r:
        low = peak
        high = low + r.stats()["refinement_bytes"]
        for _ in range(3):
            r.expand(async_=True)
            r.shrink()
            assert sum(len(m) for m in track if not m.closed) == low
            r.expand()
            assert peak == high
            r.shrink()
        r.expand(async_=True)
        r.wait()
        assert peak == high
    assert all(m.closed for m in track)


def test_verifier_accounts_for_all_steps_and_peaks(fixture, monkeypatch, capsys):
    from types import SimpleNamespace

    from bellows import verify

    artifact, model = fixture
    monkeypatch.setattr(
        verify.AutoTokenizer,
        "from_pretrained",
        lambda *_args, **_kw: SimpleNamespace(encode=lambda text: [2, 4, 8]),
    )
    monkeypatch.setattr(
        verify.Gemma4ForConditionalGeneration,
        "from_pretrained",
        lambda *_args, **_kw: model,
    )
    verify.trial(
        SimpleNamespace(
            artifact=artifact,
            threads=2,
            policy="tail",
            high="bf16",
            backing="anon",
            prompt="prompt",
            low_tokens=2,
            sync_only=False,
            skip_oracle=False,
        )
    )
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    peaks = [r for r in records if r["event"] == "expand_peak"]
    assert len(peaks) == 2 and all(r["samples"] for r in peaks)
    steps = [r for r in records if r["event"] == "oracle_step"]
    assert all(r["cache_equal"] and (r["mode"] != "H" or r["equal"]) for r in steps)
    done = next(r for r in records if r["event"] == "finish")
    assert done["observed_batches"] == [3] + [1] * (len(steps) - 1)
    assert done["replayed_tokens"] == 0
