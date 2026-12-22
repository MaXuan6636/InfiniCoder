"""Scripted client that consumes InfiniCoder's `--mock-script` JSON format.

InfiniCoder's MockClient script: each item is one generate() response, either
  - str: model text, from which <tool_call> tags are parsed; or
  - {"content": str, "tool_calls": [{"name":..., "arguments": {...}}]}
After the script is exhausted it returns a `finish` call by default.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .compat import LLMResponse, parse_text_tool_calls


class ScriptedClient:
    backend_name = "mock"
    is_official = False

    def __init__(self, script: list[Any] | None = None,
                 default_finish_summary: str = "Mock task completed."):
        self.script = list(script or [])
        self.default_finish_summary = default_finish_summary
        self.calls: list[dict] = []

    @classmethod
    def from_file(cls, path: str | Path) -> "ScriptedClient":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            return cls(
                script=data.get("script"),
                default_finish_summary=data.get("finish_summary", "Mock task completed."),
            )
        return cls(script=data)

    def generate(self, messages: list[dict], **options: Any) -> LLMResponse:
        started = time.perf_counter()
        index = len(self.calls)
        self.calls.append({"messages": messages, "options": dict(options)})
        if index < len(self.script):
            item = self.script[index]
        else:
            item = {
                "content": "",
                "tool_calls": [{"name": "finish",
                                "arguments": {"summary": self.default_finish_summary}}],
            }
        if isinstance(item, str):
            content, tool_calls = item, []
        else:
            content = item.get("content", "")
            tool_calls = list(item.get("tool_calls", []))
        if not tool_calls:
            tool_calls = parse_text_tool_calls(content)
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        completion_text = content + json.dumps(tool_calls, ensure_ascii=False)
        def est(text: str) -> int:
            return max(1, len(text) // 4)
        usage = {
            "prompt_tokens": est(prompt_text),
            "completion_tokens": est(completion_text),
            "total_tokens": est(prompt_text) + est(completion_text),
        }
        return LLMResponse(
            content=content, tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
