"""Offline system tests, including real HF shared attention and Linux RSS."""

import json
import sys

import pytest
import torch

from eval.alternatives import Baseline, run
from eval.oracle import compare, phases, replay
from eval.os_reclaim import Competitor, Monitor, sample
from eval.prompts import prompt_ids
from eval.quant import Archive, Packed, pack
from eval.reference import BF, Reference, Source, tiny

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux /proc counters"
)


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    torch.set_num_threads(1)
    directory = tmp_path_factory.mktemp("gemma4")
    hf = tiny(directory)
    source = Source(directory)
    return source, hf, Archive(source, directory, 4)


def test_exact_rows_and_prefill(fixture):
    source, hf, _ = fixture
    ids = prompt_ids("json")
    assert len(ids) > source.config.sliding_window
    ref = Reference(source)
    with torch.inference_mode():
        direct = hf(input_ids=torch.tensor([ids]), logits_to_keep=1, use_cache=True)
        assert torch.equal(direct.logits[0, -1], ref.forward(ids))
        assert sum(layer.keys is not None for layer in ref.cache.layers) == 4
        assert ref.cache.layers[0].keys.shape[-2] == 31
        assert ref.cache.layers[1].keys.shape[-2] == len(ids)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_blocks(bits):
    torch.manual_seed(1)
    weight = torch.randn(48, 64, dtype=BF)
    weight[0].zero_()
    data = pack(weight, bits)
    assert data.nbytes == weight.numel() // 32 * (4 * bits + 2)
    linear = Packed(data, weight.shape, bits)
    x = torch.randn(1, 64)
    dense = linear(torch.eye(64)).T
    assert torch.allclose(linear(x), x @ dense.T, atol=1e-5)
    assert torch.equal(dense[0], torch.zeros(64))
    assert (dense - weight).abs().mean() < 1.3 / (2 ** (bits - 1))


@pytest.mark.parametrize("method", ["tail", "naive", "repair", "reload"])
def test_cycles(fixture, tmp_path, method):
    source, _, archive = fixture
    ids = prompt_ids("json")
    engine = Baseline(source, method, archive)
    with Monitor(tmp_path / "samples.jsonl") as monitor:
        trace, logits = run(engine, ids, [1, 3, 5, 7], 9, "H", None, monitor)
    result = replay(source, trace, logits)
    assert len(result["recoveries"]) == 2
    assert result["by_phase"]["L"]["max_abs"] > 0
    exact = method != "naive"
    assert result["by_phase"]["post"]["exact"] is exact
    assert (result["by_phase"]["post"]["cache_equal"] == 1) == exact
    assert result["reported_no_replay"] == (method in ("tail", "naive"))
    if method == "repair":
        assert trace["work"][-1]["replayed_tokens"] == 4
    trace["work"][3]["forward_tokens"] += 1
    assert replay(source, trace, logits)["reported_no_replay"] is False
    json.dumps(monitor.summary())


def test_truncation():
    y = torch.arange(10.0)
    scores = compare(y, {"ids": [9, 8, 7, 6, 5]}, 9)
    assert scores == {"top1": True, "top5_overlap": 1.0, "top5_set": True}
    with pytest.raises(ValueError):
        compare(y, torch.tensor([float("nan")] * 10), 0)
    with pytest.raises(ValueError):
        phases(2, [1, 1])
    assert compare(torch.zeros(10), {"ids": [0]}, 0)["top1"]


def test_real_anonymous_pages():
    required = {
        "Pss",
        "Rss",
        "RssAnon",
        "RssFile",
        "VmRSS",
        "MemAvailable",
        "majflt",
        "minflt",
        "read_bytes",
    }
    assert required <= sample("self").keys()
    child = Competitor(16)
    try:
        child.ready()
    finally:
        child.close()
    assert child.result["success"]
    assert child.result["exit"] == 0


def test_external_transcript_and_non_greedy_prefix(fixture):
    source, _, _ = fixture
    ids = prompt_ids("json")
    engine = Reference(source)
    # Deliberately emit non-argmax tokens, then tamper only with the first recovery.
    scores = [
        engine.forward(ids),
        engine.forward([4]),
        engine.forward([7]),
        engine.forward([13]),
    ]
    data = {
        "prompt_ids": ids,
        "emitted_ids": [4, 7, 13, 2],
        "transition_steps": [1, 2],
        "per_step_logits_or_top_k": [y.tolist() for y in scores],
    }
    result = replay(source, data)
    assert result["by_phase"]["post"]["exact"]
    assert result["reported_no_replay"] is None and result["observed_no_replay"] is None
    data["per_step_logits_or_top_k"][2][0] += 0.5
    data["observed_batches"] = [len(ids), 1, len(ids) + 1, 1]
    result = replay(source, data)
    assert result["observed_no_replay"] is False
    assert result["recoveries"][0]["first"]["max_abs"] == 0.5
    assert result["recoveries"][0]["subsequent"]["exact"]


def test_curve_uses_pending_token_convention():
    from eval.report import curve

    base = {
        "prompt_ids": [1] * 4,
        "emitted_ids": [1, 2, 3, 4, 5],
        "transition_steps": [2, 4],
        "bits": 4,
        "snapshot": "fake",
        "threads": 1,
    }
    repair = {**base, "transitions": [{"prefix": 5}, {"token_s": [1, 2], "total_s": 5}]}
    reload = {
        **base,
        "transitions": [
            {"prefix": 5},
            {"prefix": 7, "token_s": [1, 1, 2], "prompt_s": 3, "total_s": 9},
        ],
    }
    points = curve(repair, reload)
    assert [p["ratio"] for p in points] == [0, 0.2, 0.4]
    assert points[0]["replay_s"] == 4
    assert points[-1]["expansion_advantage_s"] == 4
    reload["emitted_ids"] = [1, 2, 6, 4, 5]
    assert [p["identical_history"] for p in curve(repair, reload)] == [
        True,
        True,
        False,
    ]


def test_batch_replay_on_identical_history(fixture):
    from eval.crossover import brackets, measure

    source, _, _ = fixture
    prompt = prompt_ids("json")
    t = {
        "prompt_ids": prompt,
        "emitted_ids": [20, 16, 11, 7, 8, 5],
        "transition_steps": [2, 5],
    }
    points = measure(source, t, [0, 1, 3])
    assert points[0]["n"] == len(prompt) + 1 and points[0]["repair_s"] == 0
    assert points[-1]["ratio"] == 3 / (len(prompt) + 1)
    assert points[-1]["repair_s"] < points[-1]["shape_matched_replay_s"]
    with pytest.raises(ValueError):
        measure(source, t, [4])
    for point, difference in zip(points, [1, -1, -2]):
        point["batch_minus_repair_s"] = difference
    assert brackets(points) == [[0, 1 / (len(prompt) + 1)]]
