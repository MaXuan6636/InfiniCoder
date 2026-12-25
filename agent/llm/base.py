"""模型调用统一接口（成员 C 实现，成员 A 使用）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LLMResponse:
    """一次模型生成的返回结果。"""

    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # [{"name": str, "arguments": dict}]
    finish_reason: str = "stop"
    usage: dict = field(default_factory=dict)  # prompt_tokens / completion_tokens / total_tokens
    latency_ms: float = 0.0
    raw: Any = None
    attempts: int = 1  # 底层 HTTP 尝试次数（区分逻辑调用与重试）
    timings: dict = field(default_factory=dict)  # TTFT / TPOT / ITL / 吞吐等推理性能指标


class LLMClient(ABC):
    """统一模型客户端接口。

    generate 接受额外关键字参数（如 max_tokens / temperature / stage 等 recipe 参数）；
    不支持的参数由具体实现忽略。

    backend_name / is_official 用于在日志与结果文件中区分正式推理后端与临时替代后端：
    只有 InfiniLM 后端标记为正式（is_official=True），云端 API / Mock 结果必须分开记录。
    """

    backend_name: str = "unknown"
    is_official: bool = False

    @abstractmethod
    def generate(self, messages: list[dict], **options: Any) -> LLMResponse:
        """返回模型文本、工具调用、结束状态和可用的统计信息。"""
