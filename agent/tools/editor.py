"""精确编辑工具：apply_patch（基于精确文本替换，匹配失败时给出明确错误）。"""

from __future__ import annotations

from .base import Tool, ToolContext, ToolError, ToolResult, rel_path, resolve_repo_path


class ApplyPatchTool(Tool):
    name = "apply_patch"
    description = (
        "Edit an existing file by replacing an exact text fragment `old` with `new`. "
        "`old` must match exactly (including indentation) and be unique unless replace_all=true."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to repo root"},
            "old": {"type": "string", "description": "Exact existing text to replace"},
            "new": {"type": "string", "description": "Replacement text"},
            "replace_all": {"type": "boolean", "description": "Replace all occurrences, default false"},
        },
        "required": ["path", "old", "new"],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        path = resolve_repo_path(ctx, arguments["path"])
        if not path.is_file():
            raise ToolError(f"file not found: {arguments['path']}")
        old = arguments["old"]
        new = arguments["new"]
        if not isinstance(old, str) or not isinstance(new, str) or old == "":
            raise ToolError("old and new must be strings and old must be non-empty")
        if old == new:
            raise ToolError("old and new are identical; nothing to change")
        text = path.read_text(encoding="utf-8")
        count = text.count(old)
        if count == 0:
            raise ToolError("old text not found in file; read the file again and copy the exact text")
        replace_all = bool(arguments.get("replace_all", False))
        if count > 1 and not replace_all:
            raise ToolError(f"old text occurs {count} times; provide more context or set replace_all=true")
        updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        path.write_text(updated, encoding="utf-8", newline="")
        replaced = count if replace_all else 1
        return ToolResult(
            ok=True,
            output=f"patched {rel_path(ctx, path)} ({replaced} replacement(s))",
            metadata={"path": rel_path(ctx, path), "replacements": replaced},
        )
