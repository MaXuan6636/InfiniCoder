"""分层记忆管理器（成员 A，中期后优化）。

在 MVP 滑动窗口基础上实现：
  1. 分层状态：任务记忆 / 工作记忆（执行轨迹）/ 长期记忆（仓库知识、失败指纹）；
  2. 相关性筛选：被裁掉的旧消息按与任务关键词、已改文件、失败 fingerprints 的重合度打分；
  3. 结构化摘要压缩：高相关片段提炼为一条摘要消息，而非简单丢弃；
  4. 安全截断：绝不在 assistant.tool_calls 与 role:"tool" 配对中间切分，兼容 InfiniLM 原生协议；
  5. 稳定前缀与动态压缩：system 提示词与首条任务消息保持不变，动态长期记忆只追加在消息列表尾部
     （不插入历史前部），并按消息数与上下文字符预算双阈值触发自适应压缩，利于前缀缓存复用。

完全实现 MemoryManager 接口，可在 controller 中直接替换 ExecutionMemory。
"""

from __future__ import annotations

import re
from typing import Any

from ..context import truncate_text
from .base import MemoryManager
from .layers import FailureRecord, MemoryStats, RepositoryKnowledge, TaskState

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{2,}")
_PATH_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+")


class HierarchicalMemory(MemoryManager):
    def __init__(
        self,
        max_history_messages: int = 40,
        max_observation_chars: int = 6000,
        summary_max_chars: int = 1200,
        summary_top_k: int = 5,
        max_context_chars: int = 48000,
    ):
        self.max_history_messages = max(0, int(max_history_messages))
        self.max_observation_chars = max(0, int(max_observation_chars))
        self.summary_max_chars = max(0, int(summary_max_chars))
        self.summary_top_k = max(0, int(summary_top_k))
        self.max_context_chars = max(0, int(max_context_chars))
        self.system_prompt: str = ""
        self.task_state = TaskState()
        self.repo_knowledge = RepositoryKnowledge()
        self.failure_record = FailureRecord()
        self.stats = MemoryStats()
        self.messages: list[dict] = []
        self._summaries: list[str] = []

    # ---------- 接口实现 ----------
    def reset(self, system_prompt: str, task: str) -> None:
        self.system_prompt = system_prompt
        self.task_state = TaskState()
        self.task_state.set_task(task)
        self.repo_knowledge = RepositoryKnowledge()
        self.failure_record = FailureRecord()
        self.stats = MemoryStats()
        self._summaries = []
        self.messages = [{"role": "user", "content": self.task_state.render()}]

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content or ""})
        self._observe(content or "")

    def add_observation(self, content: str) -> None:
        content = self._truncate_observation(content)
        self.messages.append({"role": "user", "content": f"[observation]\n{content}"})
        self._observe(content)

    def add_assistant_tool_calls(self, content: str | None, tool_calls: list[dict]) -> None:
        self.messages.append({
            "role": "assistant",
            "content": content if content else None,
            "tool_calls": tool_calls,
        })
        self._observe(content or "")

    def add_tool_result(self, tool_call_id: str, name: str, content: str) -> None:
        content = self._truncate_observation(content)
        self.messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": content,
        })
        self._observe(content)

    def build_messages(self) -> list[dict]:
        # 缓存感知：system + 首条任务消息 + 工作记忆保持只追加，不重写；
        # 动态长期记忆只放在尾部，避免前缀中间变动导致前缀缓存失效。
        messages = [{"role": "system", "content": self.system_prompt}] + list(self.messages)
        long_term = self._render_long_term()
        if long_term:
            messages.append({"role": "user", "content": long_term})
        return messages

    @staticmethod
    def _msg_chars(msg: dict) -> int:
        total = 0
        content = msg.get("content")
        if isinstance(content, list):
            total += sum(len(str(p.get("text", ""))) for p in content if isinstance(p, dict))
        else:
            total += len(str(content or ""))
        for call in msg.get("tool_calls") or []:
            func = call.get("function") or {}
            total += len(str(func.get("name", ""))) + len(str(func.get("arguments", "")))
        return total

    def _context_chars(self) -> int:
        """粗估当前发送消息的字符总量，用于触发动态压缩。"""
        return len(self.system_prompt or "") + sum(self._msg_chars(m) for m in self.messages)

    def compress(self) -> None:
        """安全截断 + 相关性摘要压缩（消息数 / 上下文字符预算双阈值动态触发）。"""
        limit = self.max_history_messages
        chars = self._context_chars()
        char_pressure = self.max_context_chars > 0 and chars > self.max_context_chars
        if limit <= 0 and not char_pressure:
            return
        effective_limit = limit if limit > 0 else len(self.messages)
        if len(self.messages) <= effective_limit and not char_pressure:
            return

        head = self.messages[:1]
        body = self.messages[1:]
        keep = max(0, effective_limit - 3)  # 为结构化摘要与占位消息预留空间
        if char_pressure:
            # 按字符预算从尾部反推保留窗口，至少保留 2 条工作消息
            target_chars = int(self.max_context_chars * 0.75)
            reserved = len(self.system_prompt or "") + self._msg_chars(head[0]) + 400
            budget = max(0, target_chars - reserved)
            used, dynamic_keep = 0, 0
            for msg in reversed(body):
                size = self._msg_chars(msg)
                if dynamic_keep >= 2 and used + size > budget:
                    break
                used += size
                dynamic_keep += 1
            keep = max(2, min(keep, dynamic_keep))
        tail = body[-keep:] if keep > 0 else []
        # 安全边界：保证开头不是孤立的 role:"tool" 消息，且窗口内无未配对 tool_calls
        while tail and tail[0].get("role") == "tool":
            tail = tail[1:]
        again = True
        while again and tail:
            again = False
            pending: set[str] = set()
            for msg in tail:
                if msg.get("role") == "tool":
                    cid = msg.get("tool_call_id")
                    if cid:
                        pending.discard(cid)
                for call in msg.get("tool_calls") or []:
                    cid = call.get("id")
                    if cid:
                        pending.add(cid)
            if pending and len(tail) > 1:
                tail = tail[1:]
                again = True

        dropped = body[:len(body) - len(tail)]
        if not dropped:
            return

        summary = self._summarize(dropped)
        parts: list[dict] = []
        if summary:
            self._summaries.append(summary)
            self._summaries = self._summaries[-3:]
            self.stats.summary_chars = sum(len(s) for s in self._summaries)
            parts.append({"role": "user", "content": "\n".join(self._summaries)})
        parts.append({
            "role": "user",
            "content": f"[memory] {len(dropped)} earlier messages were compressed to save context.",
        })
        self.messages = head + parts + tail
        self.stats.compressions += 1
        if char_pressure:
            self.stats.char_based_compressions += 1
        self.stats.messages_dropped += len(dropped)

    # ---------- 供控制器调用的增强接口 ----------
    def record_edit(self, path: str, action: str = "modified") -> None:
        self.task_state.add_edit(path)

    def record_failure(self, fingerprint: str, error_lines: list[str] | None = None) -> None:
        # 先按已有计数判定是否为重复失败，再递增计数
        if fingerprint and self.failure_record.fingerprints.get(fingerprint, 0) >= 1:
            self.stats.repeated_explorations += 1
        self.failure_record.record(fingerprint, error_lines)

    def stats_dict(self) -> dict[str, Any]:
        data = self.stats.to_dict()
        data.update({
            "stage": self.task_state.stage,
            "edited_files": len(self.task_state.edited_files),
            "known_paths": len(self.repo_knowledge.paths),
            "known_symbols": len(self.repo_knowledge.symbols),
            "failure_fingerprints": len(self.failure_record.fingerprints),
            "keywords": len(self.task_state.keywords),
        })
        return data

    # ---------- 内部实现 ----------
    def _truncate_observation(self, text: str) -> str:
        if self.max_observation_chars > 0 and len(text or "") > self.max_observation_chars:
            self.stats.observation_truncations += 1
        return truncate_text(text, self.max_observation_chars, keep_tail=True)

    def _failure_context(self, max_lines: int = 2) -> str:
        """结构化失败上下文：错误指纹 + 关键错误行，给模型可行动的反馈。"""
        items = []
        if self.failure_record.fingerprints:
            fps = [f for f, _ in self.failure_record.fingerprints.most_common(3)]
            items.append("Failure fingerprints: " + ", ".join(fps))
        if self.failure_record.error_lines:
            items.append("Recent errors: " + " | ".join(self.failure_record.error_lines[-max_lines:]))
        return "; ".join(items)

    def _observe(self, text: str) -> None:
        if not text:
            return
        self.repo_knowledge.observe(text)
        for path in set(_PATH_RE.findall(text)):
            if self.task_state.edited_files and any(path.endswith(e) or e.endswith(path) for e in self.task_state.edited_files):
                self.stats.relevance_hits += 1

    def _relevance(self, msg: dict) -> float:
        """按任务关键词、已改文件、失败指纹与消息类型计算相关性得分。"""
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        text = (str(content) + " " + str(msg.get("name") or "")).lower()
        tokens = set(_WORD_RE.findall(text))
        score = 0.0
        # 任务关键词重合
        if self.task_state.keywords:
            score += 1.5 * len(tokens & set(self.task_state.keywords))
        # 已改文件 / 仓库高频路径重合
        for path in self.task_state.edited_files:
            if path.lower() in text or path.lower().split("/")[-1] in text:
                score += 3.0
                break
        for path in self.repo_knowledge.top_paths(5):
            if path.lower() in text:
                score += 1.0
                break
        # 失败指纹 / 错误特征
        for fp in list(self.failure_record.fingerprints)[:5]:
            if fp and fp in text:
                score += 2.0
                break
        if any(k in text for k in ("error", "fail", "traceback", "exception", "assertion")):
            score += 2.0
        # 消息类型权重：补丁/错误 > 普通观测
        if msg.get("role") == "tool" and msg.get("name") in ("apply_patch", "write_file", "delete_file"):
            score += 2.0
        return score

    def _summarize(self, dropped: list[dict]) -> str:
        if self.summary_max_chars <= 0 or self.summary_top_k <= 0:
            return ""
        ranked = sorted(
            ((self._relevance(m), i, m) for i, m in enumerate(dropped) if m.get("content")),
            key=lambda x: (-x[0], x[1]),
        )
        selected = [(score, m) for score, _, m in ranked if score > 0][:self.summary_top_k]
        if not selected:
            return ""
        lines = ["[memory summary] Key facts from compressed history:"]
        for score, m in selected:
            role = m.get("role", "message")
            name = m.get("name") or ""
            snippet = str(m.get("content") or "").replace("\n", " ").strip()
            snippet = snippet[:220] + ("..." if len(snippet) > 220 else "")
            lines.append(f"- ({role}{':' + name if name else ''}, score={score:.1f}) {snippet}")
        if self.task_state.edited_files:
            lines.append("- Edited files: " + ", ".join(self.task_state.edited_files[-8:]))
        failure_ctx = self._failure_context()
        if failure_ctx:
            lines.append("- " + failure_ctx)
        return truncate_text("\n".join(lines), self.summary_max_chars)

    def _render_long_term(self) -> str:
        parts = []
        if self.task_state.edited_files:
            parts.append("Edited files: " + ", ".join(self.task_state.edited_files[-10:]))
        syms = self.repo_knowledge.top_symbols(6)
        if syms:
            parts.append("Observed symbols: " + ", ".join(syms))
        failure_ctx = self._failure_context()
        if failure_ctx:
            parts.append(failure_ctx)
        return "[long-term memory] " + " | ".join(parts) if parts else ""
