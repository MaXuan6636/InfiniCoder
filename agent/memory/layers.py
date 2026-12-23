"""分层记忆的数据结构（成员 A，中期后优化）。

对应 docs/research.md 第 4 节与 docs/tech_selection.md 表 6：
将任务记忆、工作记忆（执行轨迹）与长期记忆（仓库知识、失败指纹）分离，
为上下文筛选、结构化摘要压缩与动态压缩提供结构化状态。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class TaskState:
    """任务记忆：任务描述、目标关键词、已改文件与阶段笔记。"""

    task: str = ""
    keywords: list[str] = field(default_factory=list)
    edited_files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    stage: str = "explore"

    def set_task(self, task: str) -> None:
        self.task = task
        # 提取有意义关键词（长度 >= 3 的字母数字词），供相关性检索使用
        import re
        words = re.findall(r"[A-Za-z_][A-Za-z0-9_-]{2,}", task.lower())
        stop = {"the", "and", "for", "with", "from", "that", "this", "into", "should", "must"}
        seen: set[str] = set()
        self.keywords = [w for w in words if w not in stop and not (w in seen or seen.add(w))][:40]

    def add_edit(self, path: str) -> None:
        if path and path not in self.edited_files:
            self.edited_files.append(path)

    def add_note(self, note: str) -> None:
        if note and note not in self.notes:
            self.notes.append(note)

    def render(self) -> str:
        parts = [self.task]
        if self.edited_files:
            parts.append("Edited files: " + ", ".join(self.edited_files[-12:]))
        if self.notes:
            parts.append("Notes:\n" + "\n".join(f"- {n}" for n in self.notes[-10:]))
        return "\n\n".join(parts)


@dataclass
class RepositoryKnowledge:
    """长期记忆：仓库知识（已观测路径与高频符号）。"""

    paths: Counter = field(default_factory=Counter)
    symbols: Counter = field(default_factory=Counter)

    def observe(self, text: str) -> None:
        """从工具观测中轻量提取文件路径与定义符号，不引入额外依赖。"""
        import re
        for m in re.finditer(r"(?:^|[\s\"'`(\[])([A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)", text):
            self.paths[m.group(1)] += 1
        for m in re.finditer(r"(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", text):
            self.symbols[m.group(1)] += 1

    def top_paths(self, n: int = 8) -> list[str]:
        return [p for p, _ in self.paths.most_common(n)]

    def top_symbols(self, n: int = 8) -> list[str]:
        return [s for s, _ in self.symbols.most_common(n)]


@dataclass
class FailureRecord:
    """长期记忆：失败指纹与错误行，用于抑制重复踩坑。"""

    fingerprints: Counter = field(default_factory=Counter)
    error_lines: list[str] = field(default_factory=list)

    def record(self, fingerprint: str, lines: list[str] | None = None) -> None:
        if fingerprint:
            self.fingerprints[fingerprint] += 1
        for line in lines or []:
            line = line.strip()
            if line and line not in self.error_lines:
                self.error_lines.append(line)
        self.error_lines = self.error_lines[-20:]

    def repeated(self, fingerprint: str) -> bool:
        return bool(fingerprint) and self.fingerprints[fingerprint] > 1


@dataclass
class MemoryStats:
    """记忆管理可观测指标，用于评测与消融实验。

    对应 docs/research.md 第 4.2 节评测指标：
    上下文截断触发次数（observation_truncations / compressions）、重复探索次数（repeated_explorations）。
    """

    compressions: int = 0
    char_based_compressions: int = 0
    messages_dropped: int = 0
    summary_chars: int = 0
    relevance_hits: int = 0
    observation_truncations: int = 0
    repeated_explorations: int = 0

    def to_dict(self) -> dict:
        return {
            "compressions": self.compressions,
            "char_based_compressions": self.char_based_compressions,
            "messages_dropped": self.messages_dropped,
            "summary_chars": self.summary_chars,
            "relevance_hits": self.relevance_hits,
            "observation_truncations": self.observation_truncations,
            "repeated_explorations": self.repeated_explorations,
        }
