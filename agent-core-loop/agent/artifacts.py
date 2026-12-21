"""Output artifacts compatible with InfiniCoder's README / controller.run().

InfiniCoder writes six files into output-dir; a shared report generator may
read them regardless of which Agent implementation produced them:
  agent.log, trajectory.jsonl, metrics.json, result.json,
  test_report.json, final.patch
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from .compat import RunResult, compat_view


class ArtifactWriter:
    def __init__(self, output_dir: str, started_at: float):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.started_at = started_at
        self.trajectory: list[dict] = []
        self.test_runs: list[dict] = []
        self.edit_log: list[dict] = []
        self.llm_calls = 0
        self.llm_latency_ms = 0.0
        self.tool_counts: dict[str, int] = {}
        self.steps = 0

    def record(self, event: dict) -> None:
        self.trajectory.append(event)

    def tool(self, name: str, ok: bool, arguments: dict, result: dict,
             step: int) -> None:
        self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
        if name in ("patch", "apply_patch", "write_file"):
            self.edit_log.append({
                "step": step, "tool": name,
                "files": result.get("files", []),
                "diff_sha256": result.get("diff_sha256"),
            })
        if name in ("runner", "run_command"):
            self.test_runs.append({
                "command": arguments.get("command", ""),
                "returncode": result.get("exit_code"),
                "ok": bool(ok),
                "output_tail": result.get("output_tail", ""),
            })
        self.record({
            "type": "tool", "step": step, "name": name,
            "arguments": arguments, "result": result, "ok": ok,
        })

    def write(self, repo_path: str, status: str, reason: str, summary: str,
              exit_code: int, tokens: int, backend: str, is_official: bool) -> RunResult:
        compat_status, compat_code = compat_view(status)
        out = self.output_dir

        # trajectory.jsonl
        with open(out / "trajectory.jsonl", "w", encoding="utf-8") as fh:
            for event in self.trajectory:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")

        # final.patch (the real modification stays in the working tree)
        patch_text = ""
        try:
            proc = subprocess.run(
                ["git", "diff"], cwd=repo_path, capture_output=True, text=True,
                encoding="utf-8", errors="replace",
            )
            patch_text = proc.stdout or ""
        except OSError:
            pass
        (out / "final.patch").write_text(patch_text, encoding="utf-8")

        # test_report.json
        passed = sum(1 for run in self.test_runs if run["ok"])
        report = {
            "total_commands": len(self.test_runs),
            "passed_commands": passed,
            "failed_commands": len(self.test_runs) - passed,
            "runs": self.test_runs,
        }
        (out / "test_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # metrics.json
        metrics = {
            "task_started_at": self.started_at,
            "elapsed_seconds": round(time.time() - self.started_at, 3),
            "exit_code": exit_code,
            "status": status,
            "llm": {
                "calls": self.llm_calls,
                "total_latency_ms": round(self.llm_latency_ms, 3),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": tokens,
            },
            "steps": self.steps,
            "tools": dict(self.tool_counts),
            "tool_calls_total": sum(self.tool_counts.values()),
            "edit_operations": self.edit_log,
            "backend_name": backend,
            "model_backend": backend,
            "is_official_backend": bool(is_official),
        }
        (out / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        files = ["agent.log", "trajectory.jsonl", "metrics.json", "result.json",
                 "final.patch", "test_report.json"]
        result = RunResult(
            status=status, reason=reason, summary=summary,
            state="finalize" if status in ("passed", "completed") else "error",
            steps=self.steps, exit_code=exit_code,
            backend=backend, is_official_backend=bool(is_official),
            output_files=files,
            compat_status=compat_status, compat_exit_code=compat_code,
        )
        (out / "result.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result
