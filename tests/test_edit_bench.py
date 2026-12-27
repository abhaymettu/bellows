"""Offline acceptance tests for the standalone edit experiment."""

import json
from collections import Counter

import pytest
import torch

from eval.edit_bench import main, ordered_tasks, resume
from eval.edit_generate import divergence, generate
from eval.edit_grade import extract, grade
from eval.edit_model import Engine, decoded, parity, synthetic
from eval.edit_stats import paired, rate, summarize
from eval.edit_tasks import TASKS
from eval.reference import Reference, Source


def test_coverage():
    assert len({t.task_id for t in TASKS}) == len(TASKS) == 60
    assert Counter(t.category for t in TASKS) == {
        "bugfix": 15,
        "feature": 15,
        "algorithm": 15,
        "debug": 15,
    }
    assert set(Counter(t.category for t in ordered_tasks()[:12]).values()) == {3}


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_gold_and_starter(task):
    assert task.checks.count("assert ") + task.checks.count("raises(") >= 2
    assert task.solution not in task.prompt()
    raw = "Proposed\n```python\n" + task.definition(task.solution) + "\n```\n"
    good = grade(task, raw)
    assert good["passed"], good["stderr_excerpt"]
    assert good["raw_text"] == raw
    bad = grade(task, task.definition(task.starter_body))
    assert bad["failure_kind"] in ("assertion_failure", "runtime_error")
    if task.category == "debug":
        assert "test_edit.py:1 AssertionError" in bad["stderr_excerpt"]
        assert task.checks.splitlines()[0] in task.prompt()


def test_grading():
    task = TASKS[0]
    assert extract("  def foo():\n    pass") == "def foo():\n  pass"
    assert extract("```py\nfirst\n```\n```python\nsecond\n```") == "first"
    for code, kind in [
        ("", "extraction_empty"),
        ("def !", "syntax_error"),
        (task.definition("raise RuntimeError"), "runtime_error"),
        (task.definition("return None"), "assertion_failure"),
        (task.definition("while True: pass"), "timeout"),
    ]:
        result = grade(task, code, timeout=0.5 if kind == "timeout" else 5)
        assert (
            not result["passed"]
            and result["failure_kind"] == kind
            and result["stderr_excerpt"]
        )


def test_native():
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        assert parity(device) == {"4": 0.0, "8": 0.0}
    with pytest.raises(ValueError):
        decoded(torch.full((2, 32), float("nan"), dtype=torch.bfloat16), 4)


@torch.inference_mode()
def test_boundary_and_eos(tmp_path):
    snapshot = synthetic(tmp_path)
    engine = Engine(snapshot, "cpu")
    model = engine.model.model
    assert engine.meta["audit"]["writers"] == [0, 1, 2, 3]
    ids = torch.arange(5, 48)[None]
    positions = torch.arange(ids.shape[1])[None]
    logits, _ = engine.forward(ids, torch.ones_like(ids), positions)
    ref = Reference(Source(snapshot))
    assert torch.equal(logits[0], ref.forward(ids[0].tolist()))
    prefix = model.layers[3].self_attn
    saved = prefix.k_proj.weight
    query = prefix.q_proj.weight
    projection = model.per_layer_model_projection.weight
    engine.switch("tail4")
    assert prefix.k_proj.weight is saved and prefix.q_proj.weight is not query
    assert engine.embedding is not engine.model.lm_head.weight
    assert torch.equal(projection[:96], model.per_layer_model_projection.weight[:96])
    assert not torch.equal(
        projection[96:], model.per_layer_model_projection.weight[96:]
    )
    engine.switch("full4")
    assert prefix.k_proj.weight is not saved
    r = generate(
        engine, ids.tolist(), "bellows-mid", 154, {logits.argmax().item()}, 0, True
    )[0]
    assert r["stop"] == "eos" and r["emitted_tokens"] == 1
    assert r["transition_steps"] == [] and r["low_tokens_actual"] == 0


def test_all_arms_and_resume(tmp_path):
    args = [
        "--synthetic",
        "--out",
        str(tmp_path),
        "--limit",
        "2",
        "--max-new-tokens",
        "154",
        "--q8",
    ]
    main(args)
    log = tmp_path / "records.jsonl"
    raw = log.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 16
    for row in rows:
        if row["arm"].startswith("bellows"):
            assert row["low_tokens_actual"] == 96 and not row["replayed_tokens"]
            assert [c["step"] for c in row["recovery"]] == row["transition_steps"][1::2]
            assert all(
                c["kv_match"] and c["max_abs"] == c["kl"] == 0 for c in row["recovery"]
            )
        if row["arm"] == "full-q4-pressure":
            assert row["replayed_tokens"] == 2 * row["prompt_tokens"] + 47 + 143
    assert sum(len(r["recovery"]) for r in rows) == 8
    assert any(r["diverged_during_low"] for r in rows)
    assert len((tmp_path / "utility.csv").read_text().splitlines()) == 25
    with log.open("ab") as f:
        f.write(b'{"cut":')
    main(args)
    assert log.read_bytes() == raw
    assert next(tmp_path.glob("*.partial")).read_bytes() == b'{"cut":'
    with pytest.raises(ValueError, match="manifest changed"):
        resume(tmp_path, {})
    bellows = next(r for r in rows if r["arm"] == "bellows-early")
    bellows.update(
        passed=False, diverged_during_low=True, first_diverge_step_vs_bf16=22
    )
    rows[0]["passed"] = True
    result = summarize(rows, {"active_payload_bytes": {}})
    assert result["failure_after_recovery"][0]["failed_despite_exact"] == 1


def test_statistics():
    assert rate(0, 0)["rate"] is None
    assert rate(0, 10)["hi95"] == pytest.approx(0.2775328)
    pairs = [(True, False)] * 6 + [(True, True)] * 4
    result = paired(pairs)
    assert result["wins"] == 6 and result["losses"] == 0
    assert result["difference"] == 0.6 and result["p_exact"] == 0.03125
    assert result == paired(pairs)
    assert result["lo95"] < 0.6 < result["hi95"]
    assert paired([])["p_exact"] is None
    assert not divergence("bellows-early", [1] * 16, [1] * 17)["diverged_during_low"]
    assert divergence("bellows-early", [1] * 16 + [2], [1] * 17)["diverged_during_low"]
