"""文件系统工具：list_files / read_file / write_file / delete_file。"""

from __future__ import annotations

import os
from pathlib import Path

from .base import Tool, ToolContext, ToolError, ToolResult, rel_path, resolve_repo_path

DEFAULT_IGNORED = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".mypy_cache", ".pytest_cache"}
MAX_READ_BYTES = 200_000


def _ignored(ctx: ToolContext) -> set[str]:
    return set((ctx.config.get("ignored_dirs") or [])) or DEFAULT_IGNORED


class ListFilesTool(Tool):
    name = "list_files"
    description = "List files and directories under a path in the repository (relative paths)."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory relative to repo root, default '.'"},
            "max_depth": {"type": "integer", "description": "Maximum recursion depth, default 3"},
            "max_entries": {"type": "integer", "description": "Maximum entries to return, default 200"},
        },
        "required": [],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        base = resolve_repo_path(ctx, arguments.get("path", ".") or ".")
        if not base.exists():
            raise ToolError(f"path does not exist: {arguments.get('path', '.')}")
        if not base.is_dir():
            raise ToolError(f"not a directory: {arguments.get('path', '.')}")
        max_depth = int(arguments.get("max_depth", 3))
        max_entries = int(arguments.get("max_entries", 200))
        ignored = _ignored(ctx)
        lines: list[str] = []
        truncated = False

        def walk(directory: Path, depth: int) -> None:
            nonlocal truncated
            if depth > max_depth or truncated:
                return
            try:
                entries = sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
            except OSError:
                return
            for entry in entries:
                if entry.name in ignored:
                    continue
                if len(lines) >= max_entries:
                    truncated = True
                    return
                display = rel_path(ctx, entry)
                if entry.is_dir():
                    lines.append(display + "/")
                    walk(entry, depth + 1)
                else:
                    lines.append(display)

        walk(base, 1)
        output = "\n".join(lines) or "(empty directory)"
        if truncated:
            output += f"\n... [truncated at {max_entries} entries]"
        return ToolResult(ok=True, output=output, metadata={"count": len(lines)})


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read a text file in the repository, optionally a line range (1-indexed, inclusive)."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to repo root"},
            "start_line": {"type": "integer", "description": "First line to read (1-indexed), default 1"},
            "end_line": {"type": "integer", "description": "Last line to read (inclusive), default end of file"},
        },
        "required": ["path"],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        path = resolve_repo_path(ctx, arguments["path"])
        if not path.is_file():
            raise ToolError(f"file not found: {arguments['path']}")
        data = path.read_bytes()
        if b"\x00" in data[:4096]:
            raise ToolError(f"binary file is not supported: {arguments['path']}")
        if len(data) > MAX_READ_BYTES:
            data = data[:MAX_READ_BYTES]
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(arguments.get("start_line", 1)))
        end = min(total, int(arguments.get("end_line", total)))
        if start > total or end < start:
            raise ToolError(f"invalid line range {start}-{end} for file with {total} lines")
        numbered = [f"{i:>5}\t{lines[i - 1]}" for i in range(start, end + 1)]
        header = f"{rel_path(ctx, path)} (lines {start}-{end} of {total})"
        return ToolResult(ok=True, output=header + "\n" + "\n".join(numbered), metadata={"total_lines": total})


class WriteFileTool(Tool):
    name = "write_file"
    description = "Create a new file or overwrite an existing file in the repository with the given content."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to repo root"},
            "content": {"type": "string", "description": "Full file content (UTF-8)"},
        },
        "required": ["path", "content"],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        path = resolve_repo_path(ctx, arguments["path"])
        if path.is_dir():
            raise ToolError(f"path is a directory: {arguments['path']}")
        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        content = arguments["content"]
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        path.write_text(content, encoding="utf-8", newline="")
        action = "overwrote" if existed else "created"
        return ToolResult(
            ok=True,
            output=f"{action} {rel_path(ctx, path)} ({len(content)} chars)",
            metadata={"path": rel_path(ctx, path), "created": not existed},
        )


class DeleteFileTool(Tool):
    name = "delete_file"
    description = "Delete a file from the repository."
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "File path relative to repo root"}},
        "required": ["path"],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        path = resolve_repo_path(ctx, arguments["path"])
        if not path.exists():
            raise ToolError(f"file not found: {arguments['path']}")
        if path.is_dir():
            raise ToolError("delete_file only deletes files, not directories")
        path.unlink()
        return ToolResult(ok=True, output=f"deleted {rel_path(ctx, path)}", metadata={"path": rel_path(ctx, path)})
