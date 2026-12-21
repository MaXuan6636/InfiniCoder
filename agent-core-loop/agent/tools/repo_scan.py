"""Read-only repository scanner tool."""

from __future__ import annotations

import os

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}
MAX_FILE_BYTES = 8192


def scan(repo_path: str, subpath: str = ".") -> dict:
    root = os.path.abspath(repo_path)
    target = os.path.normpath(os.path.join(root, subpath))
    if not target.startswith(root):
        # Give the model a recoverable observation instead of a dead end.
        listing = scan(repo_path, ".")
        return {
            "error": "path escapes repository; use a path relative to repo root, e.g. '.'",
            "files": listing.get("files", []),
            "hint": "call repo_scan with path='.'",
        }

    files = []
    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in sorted(filenames):
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root).replace("\\", "/")
            try:
                size = os.path.getsize(full)
                if size > MAX_FILE_BYTES:
                    content = f"<omitted: {size} bytes>"
                else:
                    with open(full, "r", encoding="utf-8", errors="replace") as fh:
                        content = fh.read()
            except OSError as exc:
                content = f"<read error: {exc}>"
            files.append({"path": rel, "size": size, "content": content})

    return {"root": root, "subpath": subpath, "file_count": len(files), "files": files}
