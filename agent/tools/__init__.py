"""工具注册：默认注册全部基础工具。"""

from __future__ import annotations

from .base import Tool, ToolContext, ToolError, ToolExecutor, ToolResult
from .editor import ApplyPatchTool
from .filesystem import DeleteFileTool, ListFilesTool, ReadFileTool, WriteFileTool
from .finish import FinishTool
from .git import CheckpointTool, GitDiffTool, RollbackTool
from .search import GetSymbolTool, SearchCodeTool
from .shell import RunCommandTool

DEFAULT_TOOLS = [
    ListFilesTool,
    SearchCodeTool,
    GetSymbolTool,
    ReadFileTool,
    WriteFileTool,
    ApplyPatchTool,
    DeleteFileTool,
    RunCommandTool,
    GitDiffTool,
    CheckpointTool,
    RollbackTool,
    FinishTool,
]


def build_default_executor(ctx: ToolContext) -> ToolExecutor:
    executor = ToolExecutor(ctx)
    for tool_cls in DEFAULT_TOOLS:
        executor.register(tool_cls())
    return executor


__all__ = [
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolExecutor",
    "ToolResult",
    "build_default_executor",
    "DEFAULT_TOOLS",
]
