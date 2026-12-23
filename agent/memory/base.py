"""记忆管理接口（成员 A）。

后续分层记忆、相关性检索、动态压缩均在此基础上替换实现，主控流程不直接依赖具体实现。
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class MemoryManager(ABC):
    @abstractmethod
    def reset(self, system_prompt: str, task: str) -> None:
        """初始化任务记忆。"""

    @abstractmethod
    def add_assistant(self, content: str) -> None:
        """记录模型输出。"""

    @abstractmethod
    def add_observation(self, content: str) -> None:
        """记录工具执行结果/环境反馈。"""

    @abstractmethod
    def add_assistant_tool_calls(self, content: str | None, tool_calls: list[dict]) -> None:
        """记录带原生 tool_calls 的 assistant 消息（InfiniLM 原生工具调用协议）。"""

    @abstractmethod
    def add_tool_result(self, tool_call_id: str, name: str, content: str) -> None:
        """记录 role:"tool" 的回填消息，需携带与调用匹配的 tool_call_id 与 name。"""

    @abstractmethod
    def build_messages(self) -> list[dict]:
        """返回发送给模型的完整消息列表（含系统提示词）。"""

    @abstractmethod
    def compress(self) -> None:
        """压缩/截断历史以控制上下文长度。"""
