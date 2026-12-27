"""One isolated, resource-limited Linux child per candidate. No inherited secrets."""

import ast
import ctypes
import json
import os
import resource
import sys
from zoneinfo import ZoneInfo


def lock_down():
    # No file opens after this point, including lazy stdlib imports.
    for module in [
        "bisect",
        "calendar",
        "collections.abc",
        "copy",
        "csv",
        "dataclasses",
        "datetime",
        "decimal",
        "difflib",
        "enum",
        "fnmatch",
        "fractions",
        "functools",
        "heapq",
        "io",
        "itertools",
        "math",
        "operator",
        "pathlib",
        "pprint",
        "queue",
        "random",
        "re",
        "shlex",
        "statistics",
        "string",
        "textwrap",
        "time",
        "typing",
        "unicodedata",
        "urllib.parse",
        "uuid",
        "weakref",
    ]:
        __import__(module)
    zones = [ZoneInfo(name) for name in ("America/New_York", "UTC")]
    for limit, cap in [
        (resource.RLIMIT_AS, 256 << 20),
        (resource.RLIMIT_CPU, 4),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
    ]:
        resource.setrlimit(limit, (cap, cap))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    context = ctypes.c_void_p(lib.seccomp_init(0x00050001))  # EPERM
    if not context:
        raise OSError("seccomp_init")
    for name in [
        "read",
        "write",
        "close",
        "brk",
        "mmap",
        "mremap",
        "munmap",
        "mprotect",
        "madvise",
        "rt_sigaction",
        "rt_sigreturn",
        "rt_sigprocmask",
        "clock_gettime",
        "clock_nanosleep",
        "getrandom",
        "futex",
        "getpid",
        "gettid",
        "exit",
        "exit_group",
    ]:
        num = lib.seccomp_syscall_resolve_name(name.encode())
        if num >= 0 and lib.seccomp_rule_add(context, 0x7FFF0000, num, 0):
            raise OSError(name)
    if lib.seccomp_load(context):
        raise OSError("seccomp_load")
    return zones


def raises(expected, fn, *args):
    try:
        fn(*args)
    except expected:
        return
    raise AssertionError(f"expected {expected.__name__}")


def check(job):
    try:
        body = ast.parse(job["definition"]).body
        if (
            len(body) != 1
            or not isinstance(body[0], ast.FunctionDef)
            or body[0].name != job["name"]
        ):
            raise ValueError("expected only the requested replacement def")
        scope = {"__name__": "edit"}
        exec(compile(job["module"], "edit.py", "exec"), scope)  # noqa: S102
        exec(compile(job["checks"], "test_edit.py", "exec"), dict(scope, raises=raises))  # noqa: S102
    except BaseException as error:  # noqa: BLE001 - classify candidate exits too
        where = []
        tb = error.__traceback__
        while tb:
            f = tb.tb_frame.f_code.co_filename
            if f in ("edit.py", "test_edit.py"):
                where.append(f"{f}:{tb.tb_lineno}")
            tb = tb.tb_next
        kind = (
            "syntax_error"
            if isinstance(error, SyntaxError)
            else "assertion_failure"
            if isinstance(error, AssertionError)
            else "runtime_error"
        )
        return [kind, " ".join(where + [type(error).__name__, str(error)[:500]])]
    return [None, ""]


if __name__ == "__main__":
    job = json.load(sys.stdin)
    result = os.dup(1)
    os.dup2(2, 1)
    zones = lock_down()
    os.write(result, json.dumps(check(job)).encode())
