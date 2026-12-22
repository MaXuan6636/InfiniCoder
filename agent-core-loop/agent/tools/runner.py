"""Shell test runner. Captures exit code and at most 4KB of output tail."""

from __future__ import annotations

import os
import re
import subprocess

MAX_TAIL = 4096


def run(command: str, repo_path: str, timeout_s: float = 120.0) -> dict:
    if not isinstance(command, str) or not command.strip():
        return {"exit_code": 2, "output_tail": "empty command", "passed": False}
    # Windows cmd.exe (used by shell=True) does not honor single quotes; a
    # pattern like -p 'test_*.py' is passed literally and matches no files.
    # Normalize single-quoted tokens to double quotes on Windows.
    if os.name == "nt":
        command = re.sub(r"'([^']*)'", r'"\1"', command)
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        combined = (proc.stdout or "") + (proc.stderr or "")
        return {
            "exit_code": proc.returncode,
            "output_tail": combined[-MAX_TAIL:],
            "passed": proc.returncode == 0,
        }
    except subprocess.TimeoutExpired as exc:
        tail = ((exc.stdout or b"") + (exc.stderr or b""))
        if isinstance(tail, bytes):
            tail = tail.decode("utf-8", errors="replace")
        return {"exit_code": 124, "output_tail": tail[-MAX_TAIL:], "passed": False}
