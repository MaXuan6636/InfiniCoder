"""工具执行接口（成员 B 实现，成员 A 使用）。"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("infinicoder")


@dataclass
class ToolContext:
    repo_path: Path
    output_dir: Path
    config: dict = field(default_factory=dict)
    finished: bool = False
    finish_status: str = ""
    finish_summary: str = ""
    checkpoints: list[dict] = field(default_factory=list)

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    error: str = ""
    duration_ms: float = 0.0
    metadata: dict = field(default_factory=dict)

    def render(self) -> str:
        """渲染为反馈给模型的观测文本。"""
        parts = []
        if self.error:
            parts.append(f"ERROR: {self.error}")
        if self.output:
            parts.append(self.output)
        if not parts:
            parts.append("(no output)")
        status = "ok" if self.ok else "failed"
        return f"[tool {status}]\n" + "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 3),
            "metadata": self.metadata,
        }


class ToolError(Exception):
    """工具参数/执行错误，会被 ToolExecutor 转换为失败的 ToolResult。"""


class Tool(ABC):
    name: str = ""
    description: str = ""
    parameters: dict = {"type": "object", "properties": {}, "required": []}

    @abstractmethod
    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        ...

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def resolve_repo_path(ctx: ToolContext, relative_path: str) -> Path:
    """将工具参数中的相对路径解析为仓库内绝对路径，禁止越界。"""
    root = ctx.repo_path.resolve()
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ToolError("path must be a non-empty string relative to the repository root")
    candidate = (root / relative_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise ToolError(f"path escapes repository root: {relative_path}")
    return candidate


def rel_path(ctx: ToolContext, path: Path) -> str:
    try:
        return path.resolve().relative_to(ctx.repo_path.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


class ToolExecutor:
    """工具注册与执行器：参数校验、异常捕获、耗时统计。"""

    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError("tool must define a name")
        self._tools[tool.name] = tool

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, name: str, arguments: dict | None = None) -> ToolResult:
        started = time.perf_counter()
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, error=f'unknown tool "{name}". Available tools: {", ".join(self._tools)}')
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return ToolResult(ok=False, error="arguments must be a JSON object")
        try:
            required = tool.parameters.get("required", [])
            missing = [key for key in required if key not in arguments]
            if missing:
                raise ToolError(f"missing required argument(s): {', '.join(missing)}")
            result = tool.run(arguments, self.ctx)
        except ToolError as exc:
            result = ToolResult(ok=False, error=str(exc))
        except FileNotFoundError as exc:
            result = ToolResult(ok=False, error=f"file not found: {exc}")
        except Exception as exc:  # noqa: BLE001 - 工具层必须捕获所有异常并反馈给模型
            logger.exception("tool %s raised an unexpected error", name)
            result = ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}")
        result.duration_ms = (time.perf_counter() - started) * 1000.0
        return result
