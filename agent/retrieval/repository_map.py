"""仓库地图：为系统提示词提供紧凑的仓库结构概览（成员 B）。"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_IGNORED = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".mypy_cache", ".pytest_cache"}


def build_repo_map(repo_path: Path, max_files: int = 150, ignored_dirs: set[str] | None = None) -> str:
    root = repo_path.resolve()
    ignored = ignored_dirs or DEFAULT_IGNORED
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ignored)
        for name in sorted(filenames):
            rel = (Path(dirpath) / name).relative_to(root).as_posix()
            files.append(rel)
            if len(files) >= max_files:
                break
        if len(files) >= max_files:
            break

    if not files:
        return "(empty repository)"
    lines = "\n".join(files)
    if len(files) >= max_files:
        lines += f"\n... (showing first {max_files} files)"
    return lines
