"""执行轨迹记忆（MVP：滑动窗口 + 文本截断）。

中期后的改进方向：分层记忆、摘要压缩、相关性检索（见 docs/technical_report.md 第 5 章）。
"""

from __future__ import annotations

from ..context import truncate_text
from .base import MemoryManager
from .task_memory import TaskMemory


class ExecutionMemory(MemoryManager):
    def __init__(self, max_history_messages: int = 40, max_observation_chars: int = 6000):
        self.max_history_messages = max_history_messages
        self.max_observation_chars = max_observation_chars
        self.system_prompt: str = ""
        self.task_memory = TaskMemory()
        self.messages: list[dict] = []

    def reset(self, system_prompt: str, task: str) -> None:
        self.system_prompt = system_prompt
        self.task_memory.set_task(task)
        self.messages = [{"role": "user", "content": self.task_memory.render()}]

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content or ""})

    def add_observation(self, content: str) -> None:
        content = truncate_text(content, self.max_observation_chars, keep_tail=True)
        self.messages.append({"role": "user", "content": f"[observation]\n{content}"})

    def build_messages(self) -> list[dict]:
        return [{"role": "system", "content": self.system_prompt}] + self.messages

    def compress(self) -> None:
        """保留第一条任务消息，其余超出窗口的旧消息折叠为一条占位提示。"""
        limit = self.max_history_messages
        if limit <= 0 or len(self.messages) <= limit:
            return
        head = self.messages[:1]
        tail = self.messages[-(limit - 2):]
        dropped = len(self.messages) - len(head) - len(tail)
        placeholder = {"role": "user", "content": f"[memory] {dropped} earlier messages were truncated to save context."}
        self.messages = head + [placeholder] + tail
