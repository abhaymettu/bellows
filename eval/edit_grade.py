"""Strict single-def edits. Grade the first Python/plain fence or the raw reply."""

import json
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path


def extract(text):
    fence = re.search(
        r"^[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)(?:^[ \t]*```|\Z)",
        text,
        re.MULTILINE | re.IGNORECASE | re.DOTALL,
    )
    return textwrap.dedent(fence[1] if fence else text).strip()


def grade(task, text, timeout=5):
    code = extract(text)
    kind, error = "extraction_empty", "no replacement code"
    if code:
        payload = {
            "name": task.signature.partition("(")[0],
            "module": task.compose(code),
            "definition": code,
            "checks": task.checks,
        }
        with tempfile.TemporaryDirectory() as tmp:
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        "-S",
                        str(Path(__file__).resolve().with_name("_edit_worker.py")),
                    ],
                    input=json.dumps(payload).encode(),
                    cwd=tmp,
                    env={"LC_ALL": "C.UTF-8"},
                    timeout=timeout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                if proc.returncode or not proc.stdout:
                    kind = (
                        "timeout" if proc.returncode in (-9, -24) else "runtime_error"
                    )
                    error = f"grader exited {proc.returncode}"
                else:
                    kind, error = json.loads(proc.stdout)
            except subprocess.TimeoutExpired:
                kind, error = "timeout", f"exceeded {timeout}s"
    return {
        "raw_text": text,
        "extracted_code": code,
        "passed": kind is None,
        "failure_kind": kind,
        "stderr_excerpt": error,
    }
