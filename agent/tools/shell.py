"""Shell 命令工具：run_command（编译、测试及终端命令，带超时与输出截断）。"""

from __future__ import annotations

import subprocess

from ..context import truncate_text
from .base import Tool, ToolContext, ToolError, ToolResult, resolve_repo_path


class RunCommandTool(Tool):
    name = "run_command"
    description = "Run a shell command inside the repository (e.g. build, tests). Returns exit code, stdout and stderr."
    parameters = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute"},
            "timeout": {"type": "integer", "description": "Timeout in seconds, default from config"},
            "cwd": {"type": "string", "description": "Working directory relative to repo root, default '.'"},
        },
        "required": ["command"],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        command = arguments["command"]
        if not isinstance(command, str) or not command.strip():
            raise ToolError("command must be a non-empty string")
        cwd = resolve_repo_path(ctx, arguments.get("cwd", ".") or ".")
        if not cwd.is_dir():
            raise ToolError(f"working directory does not exist: {arguments.get('cwd', '.')}")
        timeout = int(arguments.get("timeout", ctx.config.get("command_timeout_seconds", 180)))
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
            return ToolResult(
                ok=False,
                output=out,
                error=f"command timed out after {timeout}s",
                metadata={"command": command, "returncode": None, "timed_out": True},
            )
        returncode = completed.returncode
        sections = [f"$ {command}", f"exit_code: {returncode}"]
        if completed.stdout:
            sections.append("--- stdout ---\n" + completed.stdout)
        if completed.stderr:
            sections.append("--- stderr ---\n" + completed.stderr)
        full_output = "\n".join(sections)
        rendered_output = truncate_text(full_output, 20_000, keep_tail=True)
        return ToolResult(
            ok=(returncode == 0),
            output=rendered_output,
            error="" if returncode == 0 else f"command exited with code {returncode}",
            metadata={
                "command": command,
                "returncode": returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "output_truncated": len(rendered_output) != len(full_output),
            },
        )
