"""第一层检索：关键词 / 正则搜索（成员 B）。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_IGNORED = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".mypy_cache", ".pytest_cache"}
MAX_FILE_BYTES = 1_000_000
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".pdf", ".zip", ".gz", ".tar", ".7z",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".pyc", ".woff", ".woff2", ".ttf", ".mp4", ".mp3",
}


@dataclass
class KeywordMatch:
    path: str  # relative to repo root, posix style
    line: int
    text: str


def _iter_files(root: Path, sub_path: Path, ignored: set[str]):
    if sub_path.is_file():
        yield sub_path
        return
    for dirpath, dirnames, filenames in os.walk(sub_path):
        dirnames[:] = sorted(d for d in dirnames if d not in ignored)
        for name in sorted(filenames):
            yield Path(dirpath) / name


def keyword_search(
    repo_path: Path,
    pattern: str,
    *,
    sub_path: Path | None = None,
    use_regex: bool = False,
    case_sensitive: bool = True,
    max_results: int = 50,
    ignored_dirs: set[str] | None = None,
) -> list[KeywordMatch]:
    root = repo_path.resolve()
    target = (sub_path or root).resolve()
    ignored = ignored_dirs or DEFAULT_IGNORED
    flags = 0 if case_sensitive else re.IGNORECASE
    compiled = re.compile(pattern if use_regex else re.escape(pattern), flags)
    matches: list[KeywordMatch] = []

    for file_path in _iter_files(root, target, ignored):
        if file_path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            if file_path.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = file_path.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            text = raw.decode("utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if compiled.search(line):
                try:
                    rel = file_path.resolve().relative_to(root).as_posix()
                except ValueError:
                    rel = file_path.as_posix()
                matches.append(KeywordMatch(path=rel, line=lineno, text=line))
                if len(matches) >= max_results:
                    return matches
    return matches
