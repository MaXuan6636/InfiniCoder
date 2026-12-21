"""回归对比（骨架）：记录修改前基线测试结果，与修改后对比，区分既有失败与新增失败（成员 B）。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RegressionTracker:
    baseline: dict[str, bool] = field(default_factory=dict)  # command -> ok
    latest: dict[str, bool] = field(default_factory=dict)

    def record_baseline(self, command: str, ok: bool) -> None:
        self.baseline[command] = ok

    def record_latest(self, command: str, ok: bool) -> None:
        self.latest[command] = ok

    def regressions(self) -> list[str]:
        """修改前通过、修改后失败的命令。"""
        return [cmd for cmd, ok in self.latest.items() if not ok and self.baseline.get(cmd, True)]

    def summary(self) -> dict:
        return {
            "baseline": dict(self.baseline),
            "latest": dict(self.latest),
            "regressions": self.regressions(),
        }
