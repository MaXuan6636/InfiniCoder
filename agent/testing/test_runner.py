"""测试执行与报告（成员 B）。

run_command 工具执行命令时，由主控把命令与返回码记录到 TestReport，
最终落盘为 output/test_report.json。
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class TestReport:
    commands: list[dict] = field(default_factory=list)

    def record(self, command: str, returncode: int | None, ok: bool, duration_ms: float, stdout: str = "", stderr: str = "", timed_out: bool = False) -> None:
        self.commands.append(
            {
                "command": command,
                "returncode": returncode,
                "ok": ok,
                "timed_out": timed_out,
                "duration_ms": round(duration_ms, 3),
                "stdout": stdout[-4000:],
                "stderr": stderr[-4000:],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    @property
    def has_runs(self) -> bool:
        return bool(self.commands)

    def to_dict(self) -> dict:
        passed = sum(1 for c in self.commands if c["ok"])
        return {
            "total_commands": len(self.commands),
            "passed_commands": passed,
            "failed_commands": len(self.commands) - passed,
            "commands": self.commands,
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def run_command_captured(command: str, cwd: Path, timeout: int = 180) -> dict:
    """独立运行一条命令并返回结构化结果（供评测脚本或回归对比使用）。"""
    try:
        proc = subprocess.run(
            command, shell=True, cwd=str(cwd), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        return {"command": command, "returncode": proc.returncode, "ok": proc.returncode == 0,
                "stdout": proc.stdout, "stderr": proc.stderr, "timed_out": False}
    except subprocess.TimeoutExpired as exc:
        return {"command": command, "returncode": None, "ok": False,
                "stdout": str(exc.stdout or ""), "stderr": str(exc.stderr or ""), "timed_out": True}
