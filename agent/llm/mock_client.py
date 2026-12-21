"""Mock Client：开发期占位后端，用于在 InfiniLM 不可用时验证 Agent 流程。

脚本中的每一项是一次 generate 的响应：
  - str: 作为模型文本内容返回（工具调用会通过 <tool_call> 文本协议解析）
  - dict: {"content": str, "tool_calls": [{"name": ..., "arguments": {...}}]}
脚本耗尽后默认返回 finish 调用。

注意：Mock Client 的运行结果仅用于开发验证，不得作为指定模型 + InfiniLM 的正式实验结果。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .base import LLMClient, LLMResponse


def _estimate_tokens(text: str) -> int:
    # 粗略估算：约 4 字符 / token（仅用于 Mock 统计）
    return max(1, len(text) // 4)


class MockClient(LLMClient):
    backend_name = "mock"
    is_official = False

    def __init__(self, script: list[Any] | None = None, default_finish_summary: str = "Mock task completed."):
        self.script = list(script or [])
        self.default_finish_summary = default_finish_summary
        self.calls: list[dict] = []

    @classmethod
    def from_script_file(cls, path: str | Path) -> "MockClient":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return cls(script=data.get("script"), default_finish_summary=data.get("finish_summary", "Mock task completed."))
        return cls(script=data)

    def generate(self, messages: list[dict], **options: Any) -> LLMResponse:
        started = time.perf_counter()
        index = len(self.calls)
        self.calls.append({"messages": messages, "options": dict(options)})

        if index < len(self.script):
            item = self.script[index]
        else:
            item = {"content": "", "tool_calls": [{"name": "finish", "arguments": {"summary": self.default_finish_summary}}]}

        if isinstance(item, str):
            content, tool_calls = item, []
        else:
            content = item.get("content", "")
            tool_calls = list(item.get("tool_calls", []))

        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        completion_text = content + json.dumps(tool_calls, ensure_ascii=False)
        usage = {
            "prompt_tokens": _estimate_tokens(prompt_text),
            "completion_tokens": _estimate_tokens(completion_text),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
