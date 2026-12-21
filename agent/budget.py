"""运行预算管理（成员 A）：步数、Token、耗时。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, usage: dict) -> None:
        self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        self.total_tokens += int(usage.get("total_tokens", 0) or 0)

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class Budget:
    max_steps: int = 30
    max_tokens: int = 200_000
    max_wall_time_seconds: float = 1800.0
    started_at: float = field(default_factory=time.monotonic)

    steps_used: int = 0
    usage: Usage = field(default_factory=Usage)

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.usage.total_tokens)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.max_wall_time_seconds - self.elapsed_seconds)

    @property
    def remaining_steps(self) -> int:
        return max(0, self.max_steps - self.steps_used)

    def exhausted_reason(self) -> str | None:
        if self.steps_used >= self.max_steps:
            return "max_steps_exhausted"
        if self.max_tokens > 0 and self.usage.total_tokens >= self.max_tokens:
            return "token_budget_exhausted"
        if self.elapsed_seconds >= self.max_wall_time_seconds:
            return "time_budget_exhausted"
        return None

    def record_step(self, usage: dict | None = None) -> None:
        self.steps_used += 1
        if usage:
            self.usage.add(usage)

    def to_dict(self) -> dict:
        return {
            "steps_used": self.steps_used,
            "max_steps": self.max_steps,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "max_wall_time_seconds": self.max_wall_time_seconds,
            "max_tokens": self.max_tokens,
            **self.usage.to_dict(),
        }
