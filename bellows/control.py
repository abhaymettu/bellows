"""All external requests are applied by the generation loop between tokens."""

import math
import os
import re
import signal
import socket
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def socket_name(path):
    # Linux sockaddr_un limits the path to 107 bytes. Use an open parent
    # directory for deep worktrees, for both the sender and receiver.
    path = Path(path)
    if len(os.fsencode(path)) < 104 or not Path("/proc/self/fd").exists():
        yield str(path)
        return
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        yield f"/proc/self/fd/{fd}/{path.name}"
    finally:
        os.close(fd)


def send(path, action):
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock,
        socket_name(path) as name,
    ):
        sock.sendto(action.encode(), name)


def _unescape(field):
    # mountinfo escapes spaces, tabs, newlines and backslashes as octal.
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), field)


def memory_groups(proc=Path("/proc")):
    """Yield visible cgroup v2 ancestors, leaf first, stopping at the mount."""
    try:
        membership = (proc / "self/cgroup").read_text().splitlines()
        mounts = (proc / "self/mountinfo").read_text().splitlines()
    except FileNotFoundError:
        return
    name = next((s[3:] for s in membership if s.startswith("0::/")), None)
    if not name or ".." in Path(name).parts:
        return
    for line in mounts:
        if " - cgroup2 " not in line:
            continue
        root, mount = map(_unescape, line.split()[3:5])
        if ".." in Path(mount).parts:
            continue
        # A subtree bind mount can have a non-root source. A cgroup
        # namespace may instead report membership relative to its own root.
        path = Path(name)
        if path.is_relative_to(root):
            path = path.relative_to(root)
        else:
            path = path.relative_to("/")
        leaf = Path(mount) / path
        while True:
            if (leaf / "memory.current").is_file():
                yield leaf
            if leaf == Path(mount):
                break
            leaf = leaf.parent


def memory_headroom(proc=Path("/proc")):
    """Conservative available bytes, including siblings in shared budgets."""
    for line in (proc / "meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            free = int(line.split()[1]) * 1024
            break
    else:
        raise RuntimeError("MemAvailable unavailable")
    for group in memory_groups(proc):
        limits = []
        for field in ("memory.high", "memory.max"):
            try:
                value = (group / field).read_text().strip()
            except FileNotFoundError:
                continue
            if value != "max":
                limits.append(int(value))
        if limits:
            try:
                used = int((group / "memory.current").read_text())
            except FileNotFoundError:  # migrated while sampling
                continue
            free = min(free, max(0, min(limits) - used))
    return free


def available():
    return memory_headroom()


class Controls:
    def __init__(self, path=None, pressure=None, *, settle=0):
        if not math.isfinite(settle) or settle < 0:
            raise ValueError("expected nonnegative settle time in seconds")
        self.settle = settle
        self.last_available = None
        self._ready_since = None
        self.path = Path(path) if path else None
        self.pressure = pressure
        if pressure and not 0 < pressure[0] < pressure[1] < math.inf:
            raise ValueError("expected 0 < shrink GiB < expand GiB")
        self.requests = deque()
        self.sock = None
        self.saved = {}

    def __enter__(self):
        if self.path:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                with socket_name(self.path) as name:
                    self.sock.bind(name)
            except BaseException:
                self.sock.close()
                raise
            self.path.chmod(0o600)
            self.sock.setblocking(False)
        for sig, action in [(signal.SIGUSR1, "low"), (signal.SIGUSR2, "high")]:
            self.saved[sig] = signal.signal(
                sig, lambda *_, a=action: self.requests.append(a)
            )
        return self

    def __exit__(self, *exc):
        for sig, handler in self.saved.items():
            signal.signal(sig, handler)
        if self.sock:
            self.sock.close()
            self.path.unlink(missing_ok=True)

    def poll(self, runtime):
        if self.sock:
            for _ in range(32):
                try:
                    request = self.sock.recv(32).strip()
                except BlockingIOError:
                    break
                if request in (b"low", b"high"):
                    self.requests.append(request.decode())
        action = None
        while self.requests:
            action = self.requests.popleft()
        if action or runtime.mode != "L":
            self._ready_since = None
        if not action and self.pressure:
            low, high = (int(x * 2**30) for x in self.pressure)
            free = self.last_available = available()
            if free < low:
                self._ready_since = None
                action = "low"
            elif runtime.mode == "L":
                needed = max(high, low + runtime.stats()["bytes_evicted"])
                if free < needed:
                    self._ready_since = None
                else:
                    # Gaps between compiler jobs are often shorter than a
                    # restore. Require consecutive healthy samples first.
                    now = time.monotonic()
                    if self._ready_since is None:
                        self._ready_since = now
                    if now - self._ready_since >= self.settle:
                        action = "high"
        if action == "low" and runtime.mode != "L":
            runtime.shrink()
        elif action == "high" and runtime.mode == "L":
            runtime.expand(async_=runtime.policy == "tail")
        else:
            return False
        return True
