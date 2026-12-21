"""任务结束工具：finish。"""

from __future__ import annotations

from .base import Tool, ToolContext, ToolResult


class FinishTool(Tool):
    name = "finish"
    description = "Signal that the task is complete (or that you are blocked). Provide a concise summary."
    parameters = {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "Summary of changes made and verification performed"},
            "status": {"type": "string", "description": "'success', 'partial' or 'blocked'", "enum": ["success", "partial", "blocked"]},
        },
        "required": ["summary"],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        summary = str(arguments.get("summary", "")).strip() or "Task finished."
        status = str(arguments.get("status", "success")).lower()
        if status not in ("success", "partial", "blocked"):
            status = "success"
        ctx.finished = True
        ctx.finish_status = status
        ctx.finish_summary = summary
        return ToolResult(ok=True, output=f"finished ({status}): {summary}", metadata={"status": status})
