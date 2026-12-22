"""InfiniCoder tool-name compatibility.

Implements teammate A's tool names (list_files, read_file, search_code,
apply_patch, write_file, delete_file, run_command, finish, git_diff) on top of
this chain's primitives, so a mock script or model prompt written for
InfiniCoder can drive this orchestrator unchanged.

Returns the same result dict shape as our native tools (with `exit_code`,
`output_tail`) so main.py's logging/backfill path stays uniform.
"""

from __future__ import annotations

import os
from pathlib import Path

from . import repo_scan as repo_scan_tool
from . import runner as runner_tool

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}


def _resolve(repo_path: str, rel: str) -> Path:
    root = Path(repo_path).resolve()
    candidate = (root / rel).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"path escapes repository root: {rel}")
    return candidate


def _ok(output: str, **metadata) -> dict:
    return {"exit_code": 0, "passed": True, "output_tail": output, **metadata}


def _err(message: str) -> dict:
    return {"exit_code": 1, "passed": False, "output_tail": message, "error": message}


def list_files(args: dict, ctx: dict) -> dict:
    result = repo_scan_tool.scan(ctx["repo_path"], args.get("path", "."))
    paths = [f["path"] for f in result.get("files", [])]
    return _ok("\n".join(paths) if paths else "(empty)", files=paths)


def read_file(args: dict, ctx: dict) -> dict:
    rel = args.get("path", "")
    try:
        path = _resolve(ctx["repo_path"], rel)
    except ValueError as exc:
        return _err(str(exc))
    if not path.is_file():
        return _err(f"file not found: {rel}")
    text = path.read_text(encoding="utf-8", errors="replace")
    start, end = args.get("start_line"), args.get("end_line")
    if start is not None and end is not None:
        lines = text.splitlines()
        text = "\n".join(lines[max(0, int(start) - 1): int(end)])
    return _ok(text, path=rel)


def search_code(args: dict, ctx: dict) -> dict:
    import re
    pattern = args.get("pattern", "")
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return _err(f"invalid regex: {exc}")
    hits = []
    for dirpath, dirnames, filenames in os.walk(ctx["repo_path"]):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            full = os.path.join(dirpath, name)
            try:
                for lineno, line in enumerate(
                    open(full, "r", encoding="utf-8", errors="replace"), start=1
                ):
                    if regex.search(line):
                        rel = os.path.relpath(full, ctx["repo_path"]).replace("\\", "/")
                        hits.append(f"{rel}:{lineno}:{line.rstrip()}")
            except OSError:
                continue
            if len(hits) >= int(args.get("max_results", 50)):
                break
        if len(hits) >= int(args.get("max_results", 50)):
            break
    return _ok("\n".join(hits) if hits else "(no matches)", matches=len(hits))


def apply_patch(args: dict, ctx: dict) -> dict:
    """Exact old->new replacement (InfiniCoder ApplyPatchTool semantics)."""
    rel = args.get("path", "")
    try:
        path = _resolve(ctx["repo_path"], rel)
    except ValueError as exc:
        return _err(str(exc))
    if not path.is_file():
        return _err(f"file not found: {rel}")
    old, new = args.get("old", ""), args.get("new", "")
    if not isinstance(old, str) or not old:
        return _err("old must be a non-empty string")
    if not isinstance(new, str):
        return _err("new must be a string")
    text = path.read_text(encoding="utf-8", errors="replace")
    count = text.count(old)
    if count == 0:
        return _err("old text not found in file; read the file again and copy exact text")
    replace_all = bool(args.get("replace_all", False))
    if count > 1 and not replace_all:
        return _err(f"old text occurs {count} times; provide more context or set replace_all=true")
    updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    path.write_text(updated, encoding="utf-8", newline="")
    import hashlib
    sha = hashlib.sha256(updated.encode("utf-8")).hexdigest()
    return _ok(f"patched {rel} ({count if replace_all else 1} replacement(s))",
               path=rel, files=[rel], diff_sha256=sha)


def write_file(args: dict, ctx: dict) -> dict:
    rel = args.get("path", "")
    try:
        path = _resolve(ctx["repo_path"], rel)
    except ValueError as exc:
        return _err(str(exc))
    path.parent.mkdir(parents=True, exist_ok=True)
    content = args.get("content", "")
    path.write_text(content, encoding="utf-8", newline="")
    import hashlib
    return _ok(f"wrote {rel}", path=rel, files=[rel],
               diff_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest())


def delete_file(args: dict, ctx: dict) -> dict:
    rel = args.get("path", "")
    try:
        path = _resolve(ctx["repo_path"], rel)
    except ValueError as exc:
        return _err(str(exc))
    if not path.is_file():
        return _err(f"file not found: {rel}")
    path.unlink()
    return _ok(f"deleted {rel}", path=rel, files=[rel])


def run_command(args: dict, ctx: dict) -> dict:
    return runner_tool.run(args.get("command", ""), ctx["repo_path"],
                           timeout_s=ctx["cfg"].timeout_s)


def git_diff(args: dict, ctx: dict) -> dict:
    import subprocess
    proc = subprocess.run(["git", "diff"], cwd=ctx["repo_path"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    return _ok(proc.stdout or "(no changes)")


def finish(args: dict, ctx: dict) -> dict:
    summary = args.get("summary", "")
    status = args.get("status", "success")
    return _ok(f"finished: {summary}", finished=True, summary=summary, finish_status=status)


DISPATCH = {
    "list_files": list_files,
    "read_file": read_file,
    "search_code": search_code,
    "apply_patch": apply_patch,
    "write_file": write_file,
    "delete_file": delete_file,
    "run_command": run_command,
    "git_diff": git_diff,
    "finish": finish,
}
