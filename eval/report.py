"""Summarize saved observations without rerunning, smoothing or discarding failures."""

import argparse
import csv
import json
from itertools import accumulate
from pathlib import Path


def curve(repair, reload):
    """Cumulative repair cost versus measured, shape-matched BF16 model replay."""
    if any(
        repair[k] != reload[k]
        for k in ("prompt_ids", "transition_steps", "bits", "snapshot", "threads")
    ):
        raise ValueError("Different workloads")
    series = []
    for cycle, (r, c) in enumerate(
        zip(repair["transitions"][1::2], reload["transitions"][1::2], strict=True)
    ):
        n = repair["transitions"][2 * cycle]["prefix"]
        k = len(r["token_s"])
        prior = n - len(repair["prompt_ids"])
        if (
            prior < 0
            or reload["transitions"][2 * cycle]["prefix"] != n
            or c["prefix"] != n + k
            or len(c["token_s"]) != prior + k
        ):
            raise ValueError("Replay history length changed")
        full = c["prompt_s"] + sum(c["token_s"][:prior])
        fixed_r = r["total_s"] - sum(r["token_s"])
        fixed_c = c["total_s"] - sum(c["token_s"][prior:])
        rs = list(accumulate(r["token_s"], initial=0))
        cs = list(accumulate(c["token_s"][prior:], initial=0))
        for i in range(k + 1):
            series.append(
                {
                    "cycle": cycle,
                    "n": n,
                    "k": i,
                    "ratio": i / n,
                    "identical_history": (
                        repair["emitted_ids"][: prior + i]
                        == reload["emitted_ids"][: prior + i]
                    ),
                    "repair_s": rs[i],
                    "replay_s": full + cs[i],
                    "repair_expand_s": fixed_r + rs[i],
                    "reload_expand_s": fixed_c + cs[i],
                    "expansion_advantage_s": fixed_c + cs[i] - fixed_r - rs[i],
                    "observed_endpoint": (i == k),
                }
            )
    return series


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def summarize(directory):
    rows = []
    cases = {}
    for case in sorted(directory.iterdir()):
        if not case.is_dir():
            continue
        row = {"method": case.name}
        rows.append(row)
        if not (case / "trace.json").exists():
            row["status"] = "missing trace"
            continue
        t = json.loads((case / "trace.json").read_text())
        cases[case.name] = t
        row.update(
            n_prompt=len(t["prompt_ids"]),
            n_predictions=len(t["emitted_ids"]),
            replayed=t["work"][-1]["replayed_tokens"],
            observed_tokens=sum(t["observed_batches"]),
            ple_excluded_bytes=t["ple_excluded_bytes"],
        )
        for index, duration in enumerate(t["switch_s"]):
            row[f"switch_{index}_s"] = duration
        if "emit_gap_s" in t:
            row["max_decode_gap_s"] = max(t["emit_gap_s"][1:], default=None)
        for phase, stat in t["latency_summary_s"].items():
            for key, value in stat.items():
                row[f"{phase}_{key}"] = value
        for event in t["os"]["phases"]:
            phase = event["phase"]
            for key in (
                "Rss_peak_mib",
                "Pss_peak_mib",
                "Pss_released_since_H_mib",
                "Rss_released_since_H_mib",
                "Rss_peak_above_H_mib",
                "Pss_peak_above_H_mib",
                "MemAvailable_delta_mib",
                "memory.current_delta_mib",
                "memory.current_peak_above_H_mib",
                "read_bytes",
                "rchar",
                "majflt",
                "minflt",
            ):
                if key in event:
                    row.setdefault(f"{phase}_{key}", event[key])
        if t["competitors"]:
            for key in (
                "success",
                "mib",
                "allocation_s",
                "majflt",
                "host_swap_used_delta_mib",
                "anon_gain_mib",
            ):
                row[f"competitor_{key}"] = t["competitors"][0].get(key)
        if not (case / "quality.json").exists():
            row["status"] = "missing replay"
            continue
        q = json.loads((case / "quality.json").read_text())
        row["status"] = "measured"
        row["no_replay"] = q.get("observed_no_replay")
        for phase, stats in q["by_phase"].items():
            row.update({f"{phase}_{key}": v for key, v in stats.items()})
    write_csv(directory / "summary.csv", rows)
    if {"repair", "reload"} <= cases.keys():
        write_csv(directory / "curve.csv", curve(cases["repair"], cases["reload"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prompt_dir", type=Path)
    summarize(cli.parse_args().prompt_dir)
