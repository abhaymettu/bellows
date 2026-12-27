"""The end-to-end test never launches an uncapped pressure workload."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from bellows import control

GIB = 1 << 30


@pytest.fixture
def proc(tmp_path):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text("MemTotal: 8000 kB\nMemAvailable: 4000 kB\n")
    mount = tmp_path / "with spaces"
    escaped = str(mount).replace(" ", r"\040")
    (proc / "self/mountinfo").write_text(
        f"11 1 0:3 / /sys rw - sysfs sysfs rw\n12 1 0:5 /slice {escaped} rw - cgroup2 cgroup rw\n"
    )
    (proc / "self/cgroup").write_text("5:cpu:/v1\n0::/slice/team/job\n")
    return proc, mount


def budget(group, current=0, high="max", limit="max"):
    group.mkdir(parents=True, exist_ok=True)
    for name, value in [("current", current), ("high", high), ("max", limit)]:
        (group / f"memory.{name}").write_text(str(value) + "\n")


@pytest.mark.parametrize("membership", ("/slice/team/job", "/team/job"))
def test_tightest_visible_budget(proc, membership):
    path, mount = proc
    (path / "self/cgroup").write_text(f"0::{membership}\n")
    budget(mount / "team/job", current=10, limit=3000)
    budget(mount / "team", current=5000, high=6000, limit=7000)
    budget(mount, current=6000, limit=6500)
    assert list(control.memory_groups(path)) == [
        mount / "team/job",
        mount / "team",
        mount,
    ]
    assert control.memory_headroom(path) == 500
    budget(mount)
    assert control.memory_headroom(path) == 1000
    budget(mount / "team", current=6100, high=6000)
    assert control.memory_headroom(path) == 0
    budget(mount / "team")
    assert control.memory_headroom(path) == 2990


def test_host_and_missing_controllers(proc):
    path, mount = proc
    budget(mount, current=500)
    assert control.memory_headroom(path) == 4000 * 1024
    budget(mount, current=800, limit=8000000)
    (mount / "memory.high").unlink()
    assert control.memory_headroom(path) == 4000 * 1024
    budget(mount, current=800, limit=900)
    (path / "self/cgroup").write_text("5:cpu:/v1\n")
    assert control.memory_headroom(path) == 4000 * 1024
    (path / "self/cgroup").write_text("0::/../../not-visible\n")
    assert control.memory_headroom(path) == 4000 * 1024
    (path / "self/mountinfo").unlink()
    assert control.memory_headroom(path) == 4000 * 1024


def test_namespace_root(proc):
    path, mount = proc
    budget(mount, current=200, high=500)
    (path / "self/cgroup").write_text("0::/\n")
    assert control.memory_headroom(path) == 300


class Model:
    policy = "tail"
    mode = "H"

    def stats(self):
        return {"bytes_evicted": 3 * GIB if self.mode == "L" else 0}

    def shrink(self):
        self.mode = "L"

    def expand(self, async_):
        assert async_
        self.mode = "loading"


def test_no_oscillation_or_early_expand(monkeypatch):
    r = Model()
    c = control.Controls(pressure=(1, 2), settle=0.25)

    def poll(t, free):
        monkeypatch.setattr(control.time, "monotonic", lambda: t)
        monkeypatch.setattr(control, "available", lambda: free)
        return c.poll(r)

    assert not poll(0, GIB)
    assert poll(1, GIB - 1) and r.mode == "L"
    # The released three GiB take us above HIGH, yet leave too little
    # margin to restore. The healthy timer must reset on a second dip.
    assert not poll(2, 4 * GIB - 1)
    assert not poll(3, 4 * GIB)
    assert not poll(3.1, 4 * GIB - 1)
    assert not poll(4, 4 * GIB)
    assert poll(4.25, 4 * GIB) and r.mode == "loading"
    assert not poll(5, 5 * GIB)
    assert poll(6, 0) and r.mode == "L"
    c.requests.append("high")
    assert poll(7, 0) and r.mode == "loading"


@pytest.mark.skipif(
    os.getenv("BELLOWS_ISOLATED") != "1", reason="opt in to a private systemd scope"
)
def test_isolated_pressure(tmp_path):
    for exe in ("systemd-run", "make", "g++"):
        assert shutil.which(exe)
    trace = tmp_path / "trace.jsonl"
    subprocess.run(
        [sys.executable, "-m", "examples.pressure_demo", "--trace", str(trace)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=90,
    )
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    events = {r["event"]: r for r in rows}
    assert events["scope"]["cap"] == 2 * GIB and events["scope"]["swap_max"] == 0
    assert events["exit"]["events"]["oom_kill"] == events["exit"]["swap"] == 0
    assert events["finish"]["replayed"] == events["build_end"]["code"] == 0
    assert events["ready"]["memory"]["Rss"] - next(
        r["memory"]["Rss"] for r in rows if r["event"] == "switch"
    ) > 40 * (1 << 20)
    changes = [r for r in rows if r["event"] == "switch"]
    assert [r["mode"] for r in changes] == ["L", "loading"]
    assert (
        events["build_start"]["t"]
        < changes[0]["t"]
        < events["build_end"]["t"]
        < changes[1]["t"]
    )
    assert any(
        any(name == "cc1plus" for name, _ in r["procs"].values())
        for r in rows
        if r["event"] == "sample"
    )
    tokens = [r for r in rows if r["event"] == "token"]
    refs = [r for r in rows if r["event"] == "reference"]
    assert [r["kv"] for r in refs] == [r["kv"] for r in tokens]
    assert tokens[-1]["mode"] == tokens[0]["mode"] == "H"
    assert all(r["error"] == 0 for r in refs if r["mode"] == "H")
    assert any(r["error"] > 0 for r in refs if r["mode"] == "L")


def test_default_restores_at_higher_threshold(monkeypatch):
    r = Model()
    r.mode = "L"
    c = control.Controls(pressure=(1, 5))
    monkeypatch.setattr(control, "available", lambda: 5 * GIB - 1)
    assert not c.poll(r)
    monkeypatch.setattr(control, "available", lambda: 5 * GIB)
    assert c.poll(r) and r.mode == "loading"
    assert c.last_available == 5 * GIB


@pytest.mark.parametrize("seconds", [-1, float("inf"), float("nan")])
def test_invalid_settle(seconds):
    with pytest.raises(ValueError):
        control.Controls(pressure=(1, 2), settle=seconds)
