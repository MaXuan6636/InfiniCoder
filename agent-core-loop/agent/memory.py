"""Memory manager for the Agent loop (P1: replaceable memory boundary).

This module deliberately keeps a small, explicit interface so the memory layer
can be swapped later (layered memory / relevance retrieval / dynamic
compression) without touching the orchestrator:

    MemoryManager.reset(system_prompt, task_text)
    MemoryManager.build_messages()          -> list[dict]
    MemoryManager.add_assistant(message)    -> None
    MemoryManager.add_tool_result(id, name, observation) -> None
    MemoryManager.add_observation(text)     -> None
    MemoryManager.compress()                -> int  (messages removed)

The default implementation stores task memory + an execution trajectory and
performs a SAFE truncation: it never splits an assistant.tool_calls message
from the role:"tool" results that satisfy it (InfiniLM rejects orphan tool
results with 400).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class TaskMemory:
    """Task-level state that should survive context compression."""

    task_text: str
    summary: str = ""
    facts: list[str] = field(default_factory=list)

    def add_fact(self, text: str) -> None:
        text = str(text).strip()
        if text and text not in self.facts:
            self.facts.append(text)


class MemoryManager:
    """Default in-memory manager with safe, boundary-aware truncation."""

    def __init__(self, max_history_messages: int = 0, max_observation_chars: int = 0):
        self.max_history_messages = max(0, int(max_history_messages))
        self.max_observation_chars = max(0, int(max_observation_chars))
        self.task: TaskMemory | None = None
        self.system_prompt = ""
        self.messages: list[dict] = []
        self.trajectory: list[dict] = []

    # ---- lifecycle ------------------------------------------------------
    def reset(self, system_prompt: str, task_text: str) -> None:
        self.system_prompt = system_prompt
        self.task = TaskMemory(task_text=task_text)
        self.messages = [{"role": "system", "content": system_prompt}]
        self.trajectory = []

    # ---- writes ---------------------------------------------------------
    def add_assistant(self, message: dict | str) -> None:
        if isinstance(message, str):
            message = {"role": "assistant", "content": message}
        self.messages.append(message)
        self.trajectory.append({"type": "assistant", "message": message})

    def add_tool_result(self, tool_call_id: str, name: str, observation: str) -> None:
        if self.max_observation_chars:
            observation = observation[-self.max_observation_chars:]
        self.messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": observation,
        })
        self.trajectory.append({
            "type": "tool", "tool_call_id": tool_call_id,
            "name": name, "observation_tail": observation[-200:],
        })

    def add_observation(self, text: str) -> None:
        if self.max_observation_chars:
            text = text[-self.max_observation_chars:]
        self.messages.append({"role": "user", "content": text})
        self.trajectory.append({"type": "observation", "content_tail": text[-200:]})

    # ---- reads ----------------------------------------------------------
    def build_messages(self) -> list[dict]:
        """Return a shallow copy so callers cannot mutate internal state."""
        return list(self.messages)

    # ---- compression ----------------------------------------------------
    @staticmethod
    def _is_safe_prefix(msgs: list[dict]) -> bool:
        """A prefix is safe if it does not end with an unresolved tool_calls.

        We only cut between whole user turns after the system message; this
        keeps assistant.tool_calls -> role:tool pairs intact.
        """
        pending: set[str] = set()
        for msg in msgs:
            if msg.get("role") == "tool":
                cid = msg.get("tool_call_id")
                if cid in pending:
                    pending.discard(cid)
            for call in msg.get("tool_calls") or []:
                cid = call.get("id")
                if cid:
                    pending.add(cid)
        return not pending

    def compress(self) -> int:
        """Drop oldest non-system messages at safe user-turn boundaries.

        Returns the number of messages removed. No-op by default unless
        max_history_messages > 0 (opt-in via AGENT_MAX_HISTORY_MESSAGES).
        """
        if not self.max_history_messages or len(self.messages) <= self.max_history_messages + 1:
            return 0
        system = self.messages[0]
        rest = self.messages[1:]
        keep = self.max_history_messages
        # Walk backwards from the newest; find the most recent user message such
        # that everything after it is a complete turn and no tool pair is split.
        cut = 0
        for i in range(len(rest) - 1, -1, -1):
            if rest[i].get("role") == "user" and i > 0:
                candidate = rest[i:]
                if self._is_safe_prefix(candidate) and len(candidate) <= keep:
                    cut = i
                    break
        if cut <= 0:
            return 0
        removed = cut
        self.messages = [system] + rest[cut:]
        return removed


def from_env() -> MemoryManager:
    """Build a manager from env, defaulting to no truncation (backward safe)."""
    return MemoryManager(
        max_history_messages=int(os.environ.get("AGENT_MAX_HISTORY_MESSAGES", "0")),
        max_observation_chars=int(os.environ.get("AGENT_MAX_OBSERVATION_CHARS", "0")),
    )
