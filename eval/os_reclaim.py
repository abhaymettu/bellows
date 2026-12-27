"""Linux process and host counters. Sampling and the memory user run in separate processes."""

import functools
import itertools
import json
import math
import mmap
import os
import subprocess
import sys
import time
from pathlib import Path

MIB = 1 << 20


def fields(path, keys):
    result = {}
    for line in Path(path).read_text().splitlines():
        name, _, value = line.partition(":")
        if name in keys:
            result[name] = int(value.split()[0])
    return result


@functools.lru_cache(maxsize=8)
def boundary(pid):
    group = Path("/proc", str(pid), "cgroup").read_text().strip()
    if not group.startswith("0::/"):
        return None
    root = Path("/sys/fs/cgroup")
    path = root / group[4:]
    for parent in [path, *path.parents]:
        high = parent / "memory.high"
        limit = parent / "memory.max"
        if high.exists() and (
            high.read_text().strip() != "max" or limit.read_text().strip() != "max"
        ):
            return parent
        if parent == root:
            break


def sample(pid, rollup=True):
    root = Path("/proc") / str(pid)
    row = {"t": time.monotonic()}
    if rollup:
        row.update(
            fields(
                root / "smaps_rollup", {"Rss", "Pss", "SwapPss", "Pss_Anon", "Pss_File"}
            )
        )
    # RssAnon and RssFile are status fields on Linux.
    row.update(
        fields(root / "status", {"VmRSS", "VmHWM", "VmSwap", "RssAnon", "RssFile"})
    )
    row.update(fields(root / "io", {"read_bytes", "rchar", "write_bytes"}))
    stat = (root / "stat").read_text().rsplit(")", 1)[1].split()
    row.update(minflt=int(stat[7]), majflt=int(stat[9]))
    row.update(
        fields(
            "/proc/meminfo",
            {"MemAvailable", "MemFree", "Cached", "Inactive(file)", "SwapFree"},
        )
    )
    group = boundary(pid)
    if group:
        for key in (
            "memory.current",
            "memory.swap.current",
            "memory.max",
            "memory.high",
        ):
            file = group / key
            if file.exists():
                value = file.read_text().strip()
                if value.isdecimal():
                    row[key] = int(value)
    row["duration"] = time.monotonic() - row["t"]
    return row


def monitor(pid, path, interval, rollup):
    with open(path, "w", buffering=1) as f:
        while True:
            try:
                row = sample(pid, rollup)
            except (ProcessLookupError, FileNotFoundError):
                return
            print(json.dumps(row), file=f)
            time.sleep(max(0.015, interval - row["duration"]))


def touch(mib):
    before = sample("self")
    data = mmap.mmap(-1, mib * MIB, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    # Touch each page for real. No MAP_POPULATE, overcommit assumptions or mlock.
    for offset in range(0, len(data), mmap.PAGESIZE):
        data[offset] = 113
    live = sample("self")
    print(json.dumps({"before": before, "live": live}), flush=True)
    sys.stdin.readline()
    print(json.dumps(sample("self")), flush=True)


class Competitor:
    def __init__(self, mib):
        self.result = {"mib": mib, "success": False}
        self.process = None
        if mib <= 0 or mib > sample("self")["MemAvailable"] / 2048:
            self.result["reason"] = "zero target or above half of MemAvailable"
            return
        self.process = subprocess.Popen(
            [sys.executable, __file__, "touch", str(mib)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    def ready(self):
        if self.process is None:
            return
        line = self.process.stdout.readline()
        if not line:
            self.result["exit"] = self.process.wait()
            return
        readings = json.loads(line)
        before, live = readings["before"], readings["live"]
        gain = (live["RssAnon"] - before["RssAnon"]) / 1024
        self.result.update(
            **readings,
            anon_gain_mib=gain,
            success=gain >= self.result["mib"] * 0.98,
            allocation_s=live["t"] - before["t"],
        )

    def close(self):
        if self.process is None:
            return
        out, _ = self.process.communicate("\n")
        self.result["exit"] = self.process.returncode
        if self.process.returncode or "before" not in self.result or not out.strip():
            self.result["success"] = False
            return
        end = json.loads(out)
        start = self.result["before"]
        self.result.update(
            end=end,
            wall_s=end["t"] - start["t"],
            majflt=end["majflt"] - start["majflt"],
            process_swap_mib=(end["VmSwap"] - start["VmSwap"]) / 1024,
            host_swap_used_delta_mib=(start["SwapFree"] - end["SwapFree"]) / 1024,
        )


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return {
        "count": len(values),
        "p50": values[math.ceil(0.50 * len(values)) - 1],
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "max": values[-1],
    }


class Monitor:
    def __init__(self, path, interval=0.075):
        self.path = path
        self.interval = interval
        self.marks = []
        self.processes = []

    def __enter__(self):
        # smaps_rollup must walk page tables. During a large preadv it can
        # block longer than one interval. Keep an independent status stream.
        for name, path in (
            ("monitor", self.path),
            ("fast", self.path.with_suffix(".fast.jsonl")),
        ):
            path.touch()
            self.processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        __file__,
                        name,
                        str(os.getpid()),
                        str(path),
                        str(self.interval),
                    ]
                )
            )
        self.mark("load")
        return self

    def mark(self, name):
        row = sample("self")
        self.marks.append(dict(name=name, **row))
        return row

    def __exit__(self, *args):
        self.mark("end")
        for process in self.processes:
            process.terminate()
            process.wait()
        self.path.with_suffix(".marks.json").write_text(
            json.dumps(self.marks, indent=2)
        )

    def summary(self):
        rows = [
            json.loads(line)
            for line in self.path.read_text().splitlines(keepends=True)
            if line.endswith("\n")
        ]
        fast = [
            json.loads(line)
            for line in self.path.with_suffix(".fast.jsonl")
            .read_text()
            .splitlines(keepends=True)
            if line.endswith("\n")
        ]
        if (not rows or not fast) and self.marks[-1]["t"] - self.marks[0]["t"] > 1:
            raise RuntimeError("OS sampler failed")
        output = []
        high = None
        for a, b in zip(self.marks, self.marks[1:]):
            if a["name"] == "H_to_L":
                high = a
            window = [a, *[r for r in rows if a["t"] <= r["t"] < b["t"]], b]
            item = dict(
                phase=a["name"],
                wall_s=b["t"] - a["t"],
                samples=len(window),
                **{k: b[k] - a[k] for k in ("minflt", "majflt", "read_bytes", "rchar")},
            )
            for k in (
                "Rss",
                "Pss",
                "RssAnon",
                "RssFile",
                "VmSwap",
                "MemAvailable",
                "SwapFree",
            ):
                item[k + "_delta_mib"] = (b[k] - a[k]) / 1024
            fast_window = [a, *[r for r in fast if a["t"] <= r["t"] < b["t"]], b]
            item["VmRSS_peak_mib"] = max(r["VmRSS"] for r in fast_window) / 1024
            item["VmHWM_mib"] = b["VmHWM"] / 1024
            if high:
                item["VmRSS_peak_above_H_mib"] = max(
                    0, item["VmRSS_peak_mib"] - high["VmRSS"] / 1024
                )
            for k in ("memory.current", "memory.swap.current"):
                if k in a and k in b:
                    item[k + "_delta_mib"] = (b[k] - a[k]) / MIB
                    peak = max(row[k] for row in window + fast_window if k in row)
                    item[k + "_peak_mib"] = peak / MIB
                    if high and k in high:
                        item[k + "_peak_above_H_mib"] = max(0, peak - high[k]) / MIB
            for k in ("Rss", "Pss"):
                peak = max(r[k] for r in window)
                item[k + "_peak_mib"] = peak / 1024
                if high:
                    item[k + "_released_since_H_mib"] = (high[k] - b[k]) / 1024
                    item[k + "_peak_above_H_mib"] = max(0, peak - high[k]) / 1024
            output.append(item)
        return {
            "phases": output,
            "fast_gap_s": distribution(
                [b["t"] - a["t"] for a, b in itertools.pairwise(fast)]
            ),
            "sample_gap_s": distribution(
                [b["t"] - a["t"] for a, b in itertools.pairwise(rows)]
            ),
        }


if __name__ == "__main__":
    if sys.argv[1] in ("monitor", "fast"):
        monitor(
            int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[1] == "monitor"
        )
    elif sys.argv[1] == "touch":
        touch(int(sys.argv[2]))
