"""Paired, task-level utility and separate memory, replay and recovery summaries."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np


def rate(k, n):
    if not n:
        return {"n": n, "passed": k, "rate": None, "lo95": None, "hi95": None}
    p = k / n
    z = 1.959963984540054
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return {
        "n": n,
        "passed": k,
        "rate": p,
        "lo95": max(0, center - half),
        "hi95": min(1, center + half),
    }


def paired(pairs):
    """Bootstrap by resampling the three possible within-task differences."""
    n = len(pairs)
    wins = sum(a and not b for a, b in pairs)
    losses = sum(b and not a for a, b in pairs)
    d = wins + losses
    result = {
        "n": n,
        "wins": wins,
        "losses": losses,
        "difference": None,
        "lo95": None,
        "hi95": None,
        "p_exact": None,
    }
    if n:
        p = min(
            1, 2 * sum(math.comb(d, i) for i in range(min(wins, losses) + 1)) / 2**d
        )
        samples = np.random.default_rng(753).multinomial(
            n, [wins / n, losses / n, 1 - d / n], size=10000
        )
        lo, hi = np.quantile((samples[:, 0] - samples[:, 1]) / n, [0.025, 0.975])
        result.update(
            difference=(wins - losses) / n, lo95=float(lo), hi95=float(hi), p_exact=p
        )
    return result


def summarize(records, memory):
    data = {}
    for r in records:
        arm = data.setdefault(r["arm"], {})
        if r["task_id"] in arm:
            raise ValueError("duplicate task/arm")
        arm[r["task_id"]] = r
    tables = {
        k: []
        for k in (
            "utility",
            "pairs",
            "conditional",
            "recovery",
            "failure_after_recovery",
            "cost",
        )
    }
    for arm, index in data.items():
        items = list(index.values())
        cats = sorted({r["category"] for r in items})
        for category in ["all", *cats]:
            rows = [r for r in items if category == "all" or r["category"] == category]
            tables["utility"].append(
                dict(
                    arm=arm,
                    category=category,
                    **rate(sum(r["passed"] for r in rows), len(rows)),
                )
            )
        batches = {r["batch"]: r for r in items}.values()
        tables["cost"].append(
            {
                "arm": arm,
                "n": len(items),
                "batches": len(batches),
                "total_batch_wall_s": sum(r["wall_s"] for r in batches),
                "mean_low_tokens": mean(r["low_tokens_actual"] for r in items),
                "mean_replayed_tokens": mean(r["replayed_tokens"] for r in items),
                "total_replayed_tokens": sum(r["replayed_tokens"] for r in items),
                "mean_task_transition_s": mean(r["transition_wall_s"] for r in items),
                "total_oracle_s": sum(r["oracle_wall_s"] for r in batches),
            }
        )
        if not arm.startswith("bellows-"):
            continue
        for rival in [
            "bf16",
            "static-q4",
            "static-tail4",
            "full-q4-pressure",
            "static-q8",
        ]:
            if rival not in data:
                continue
            pairs = [
                (r["passed"], data[rival][k]["passed"])
                for k, r in index.items()
                if k in data[rival]
            ]
            tables["pairs"].append(dict(arm=arm, rival=rival, **paired(pairs)))
        subset = [
            r
            for r in items
            if r["low_tokens_actual"] >= 20 and r["diverged_during_low"]
        ]
        for label, rows in [("all", items), ("diverged_low_ge20", subset)]:
            checks = [c for r in rows for c in r["recovery"]]
            tables["recovery"].append(
                {
                    "arm": arm,
                    "subset": label,
                    "n": len(rows),
                    "checked_tasks": sum(bool(r["recovery"]) for r in rows),
                    "events": len(checks),
                    "kv_matches": sum(c["kv_match"] for c in checks),
                    "kv_match_rate": mean(c["kv_match"] for c in checks)
                    if checks
                    else None,
                    "max_abs": max((c["max_abs"] for c in checks), default=None),
                    "max_kl": max((c["kl"] for c in checks), default=None),
                    "mean_kl": mean(c["kl"] for c in checks) if checks else None,
                    "replayed_tokens": sum(r["replayed_tokens"] for r in rows),
                }
            )
        # Use precisely the same matched subset for all three rates, even on resume.
        common = [
            r
            for r in subset
            if all(r["task_id"] in data.get(x, {}) for x in ("bf16", "static-tail4"))
        ]
        for rival in [arm, "bf16", "static-tail4"]:
            outcomes = [
                (r["passed"], data[rival][r["task_id"]]["passed"]) for r in common
            ]
            result = rate(sum(b for _, b in outcomes), len(common))
            result.update({"paired_" + k: v for k, v in paired(outcomes).items()})
            tables["conditional"].append(dict(window=arm, arm=rival, **result))
        wins = [
            r
            for r in subset
            if data.get("bf16", {}).get(r["task_id"], {}).get("passed")
        ]

        def recovered(r):
            checks = [
                c for c in r["recovery"] if c["step"] > r["first_diverge_step_vs_bf16"]
            ]
            return (
                bool(checks)
                and not r["replayed_tokens"]
                and all(c["kv_match"] and c["max_abs"] == 0 for c in checks)
            )

        exact = [r for r in wins if recovered(r)]
        tables["failure_after_recovery"].append(
            {
                "arm": arm,
                "diverged_low_ge20": len(subset),
                "bf16_pass": len(wins),
                "bellows_fail": sum(not r["passed"] for r in wins),
                "exact_after_divergence": len(exact),
                "failed_despite_exact": sum(not r["passed"] for r in exact),
                "task_ids": " ".join(r["task_id"] for r in exact if not r["passed"]),
            }
        )
    tables["memory"] = [
        {"mode": k, "packed_payload_bytes": v, "physical_reclaim_bytes": None}
        for k, v in memory["active_payload_bytes"].items()
    ]
    return tables


def report(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    records = [
        json.loads(line)
        for line in (directory / "records.jsonl").read_text().splitlines()
    ]
    tables = summarize(records, manifest["memory"])
    for name, rows in tables.items():
        with (directory / (name + ".csv")).open("w", newline="") as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    result = dict(
        synthetic=manifest["synthetic"],
        rows=len(records),
        expected=len(manifest["arms"]) * len(manifest["tasks"]),
        **tables,
    )
    (directory / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    report(parser.parse_args().directory)
