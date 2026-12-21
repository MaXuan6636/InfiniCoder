"""任务记忆：任务描述与模型记录的阶段笔记。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TaskMemory:
    task: str = ""
    notes: list[str] = field(default_factory=list)

    def set_task(self, task: str) -> None:
        self.task = task

    def add_note(self, note: str) -> None:
        if note and note not in self.notes:
            self.notes.append(note)

    def render(self) -> str:
        if not self.notes:
            return self.task
        return self.task + "\n\nNotes:\n" + "\n".join(f"- {n}" for n in self.notes[-10:])
