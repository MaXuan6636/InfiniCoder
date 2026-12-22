"""Diff application tool. Writes every diff to output-dir, applies it with
`git apply` in the target working tree, and supports reverting only the files
touched by that diff (never earlier iterations' changes)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from typing import Any


class PatchError(Exception):
    pass


def diff_sha256(diff: str) -> str:
    return hashlib.sha256(diff.encode("utf-8")).hexdigest()


def _touched_files(diff: str) -> list[str]:
    paths: list[str] = []
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            path = line[6:].strip()
            if path and path != "/dev/null" and path not in paths:
                paths.append(path)
    return paths


def _git(repo_path: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=repo_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def snapshot(repo_path: str, diff: str, snapshot_root: str, iteration: int) -> dict:
    """Back up exactly the files this diff will touch."""
    dest = os.path.join(snapshot_root, f"iter_{iteration}")
    saved: dict[str, str] = {}
    for rel in _touched_files(diff):
        src = os.path.join(repo_path, rel.replace("/", os.sep))
        if not os.path.isfile(src):
            continue
        out = os.path.join(dest, rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy2(src, out)
        saved[rel] = out
    return saved


def revert(saved: dict[str, str], repo_path: str) -> None:
    for rel, backup in saved.items():
        dst = os.path.join(repo_path, rel.replace("/", os.sep))
        if os.path.isfile(backup):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(backup, dst)


def apply(diff: str, repo_path: str, output_dir: str, iteration: int) -> dict:
    if not isinstance(diff, str) or not diff.strip():
        raise PatchError("empty diff")

    sha = diff_sha256(diff)
    patch_dir = os.path.join(output_dir, "patches")
    os.makedirs(patch_dir, exist_ok=True)
    # git apply runs with cwd=repo_path, so the patch path must be absolute;
    # a relative output-dir would otherwise resolve inside the repo.
    patch_file = os.path.abspath(os.path.join(patch_dir, f"iter_{iteration}.patch"))
    with open(patch_file, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(diff)

    check = _git(repo_path, "apply", "--check", patch_file)
    if check.returncode != 0:
        raise PatchError(f"git apply --check failed: {check.stderr.strip()}")

    result = _git(repo_path, "apply", patch_file)
    if result.returncode != 0:
        raise PatchError(f"git apply failed: {result.stderr.strip()}")

    return {
        "applied": True,
        "diff_sha256": sha,
        "files": _touched_files(diff),
        "patch_file": patch_file,
    }
