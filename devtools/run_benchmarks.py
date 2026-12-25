#!/usr/bin/env python3
"""统一基准评测脚本：对 benchmarks/tasks 下的任务运行 Agent 并收集验收与资源指标。

用法：
    python3 -m devtools.run_benchmarks --backend infinilm --output-dir /tmp/infinicoder-benchmarks
    python3 -m devtools.run_benchmarks --list
    python3 -m devtools.run_benchmarks --dry-run --backend mock

每个任务在独立的时间戳目录中执行：
  1. 复制任务 repo/ 到干净副本；
  2. 调用统一入口 run_agent.sh（默认 InfiniLM 后端，也支持 mock/cloud）；
  3. 在副本上运行任务自带的独立验收脚本 test.sh；
  4. 汇总功能/兼容性验收结果与成功任务的 Token、步数、耗时等指标。

说明：任务 test.sh 将功能验收与兼容性验收合并为一个退出码，因此汇总字段
acceptance_pass_rate 表示二者同时通过的比例，与报告中的“完整任务成功率”口径一致。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASKS_DIR = PROJECT_ROOT / "benchmarks" / "tasks"
DEFAULT_AGENT_SCRIPT = PROJECT_ROOT / "run_agent.sh"
VALID_BACKENDS = ("infinilm", "cloud", "mock")


@dataclass
class TaskSpec:
    task_id: str
    directory: Path
    task_file: Path
    repo_dir: Path
    test_script: Path
    meta: dict


def discover_tasks(tasks_dir: Path, selected: list[str] | None = None) -> list[TaskSpec]:
    root = Path(tasks_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"tasks directory does not exist: {root}")
    wanted = set(selected or [])
    tasks: list[TaskSpec] = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        task_file = directory / "task.md"
        repo_dir = directory / "repo"
        test_script = directory / "test.sh"
        if not (task_file.is_file() and repo_dir.is_dir() and test_script.is_file()):
            continue
        if wanted and directory.name not in wanted:
            continue
        meta_path = directory / "meta.json"
        meta: dict = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                meta = {}
        tasks.append(TaskSpec(directory.name, directory, task_file, repo_dir, test_script, meta))
    if wanted:
        found = {task.task_id for task in tasks}
        missing = sorted(wanted - found)
        if missing:
            raise ValueError(f"unknown task(s): {', '.join(missing)}")
    if not tasks:
        raise ValueError(f"no benchmark tasks found in {root}")
    return tasks


def build_agent_command(
    agent_script: Path,
    task: TaskSpec,
    work_repo: Path,
    output_dir: Path,
    *,
    backend: str = "infinilm",
    config: str | Path | None = None,
    model_config: str | Path | None = None,
    prompts_config: str | Path | None = None,
    mock_script: str | Path | None = None,
) -> list[str]:
    command = [
        "bash",
        str(agent_script),
        "--repo-path",
        str(work_repo),
        "--task-file",
        str(task.task_file),
        "--output-dir",
        str(output_dir),
        "--backend",
        backend,
    ]
    if config:
        command += ["--config", str(config)]
    if model_config:
        command += ["--model-config", str(model_config)]
    if prompts_config:
        command += ["--prompts-config", str(prompts_config)]
    if mock_script:
        command += ["--mock-script", str(mock_script)]
    return command


def build_agent_env(backend: str, base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["AGENT_LLM_BACKEND"] = backend
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _run_process(command: list[str], *, cwd: Path, timeout: int, env: dict[str, str]) -> tuple[int | None, bool, str, float]:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, False, (proc.stdout or "") + (proc.stderr or ""), time.monotonic() - started
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
        return None, True, stdout + stderr, time.monotonic() - started


def run_task(
    task: TaskSpec,
    run_root: Path,
    *,
    agent_script: Path,
    backend: str,
    agent_timeout: int,
    acceptance_timeout: int,
    config: str | Path | None = None,
    model_config: str | Path | None = None,
    prompts_config: str | Path | None = None,
    mock_script: str | Path | None = None,
    base_env: dict[str, str] | None = None,
) -> dict:
    task_dir = run_root / task.task_id
    work_repo = task_dir / "repo"
    output_dir = task_dir / "output"
    if task_dir.exists():
        shutil.rmtree(task_dir)
    shutil.copytree(task.repo_dir, work_repo)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = build_agent_env(backend, base_env)
    agent_cmd = build_agent_command(
        agent_script, task, work_repo, output_dir,
        backend=backend, config=config, model_config=model_config,
        prompts_config=prompts_config, mock_script=mock_script,
    )
    agent_exit, agent_timed_out, agent_log, agent_seconds = _run_process(
        agent_cmd, cwd=PROJECT_ROOT, timeout=agent_timeout, env=env,
    )
    (task_dir / "agent_console.log").write_text(agent_log, encoding="utf-8")

    acceptance_cmd = ["bash", str(task.test_script), str(work_repo)]
    acceptance_exit, acceptance_timed_out, acceptance_log, acceptance_seconds = _run_process(
        acceptance_cmd, cwd=task.directory, timeout=acceptance_timeout, env=env,
    )
    (task_dir / "acceptance.log").write_text(acceptance_log, encoding="utf-8")

    metrics = _read_json(output_dir / "metrics.json")
    result = _read_json(output_dir / "result.json")
    llm = metrics.get("llm") or {}
    recipe = metrics.get("recipe") or {}
    inference_metrics = llm.get("inference_metrics") or {}
    accepted = acceptance_exit == 0 and not acceptance_timed_out

    record = {
        "task_id": task.task_id,
        "type": task.meta.get("type"),
        "difficulty": task.meta.get("difficulty"),
        "long_horizon": bool(task.meta.get("long_horizon", False)),
        "agent_exit": agent_exit,
        "agent_timed_out": agent_timed_out,
        "acceptance_exit": acceptance_exit,
        "acceptance_timed_out": acceptance_timed_out,
        "accepted": accepted,
        "status": result.get("status"),
        "stop_reason": metrics.get("stop_reason") or result.get("reason"),
        "steps": metrics.get("steps"),
        "llm_calls": llm.get("calls"),
        "prompt_tokens": llm.get("prompt_tokens"),
        "completion_tokens": llm.get("completion_tokens"),
        "total_tokens": llm.get("total_tokens"),
        "usage_missing": llm.get("usage_missing"),
        "http_retries": llm.get("http_retries"),
        "agent_elapsed_seconds": metrics.get("elapsed_seconds"),
        "agent_seconds": round(agent_seconds, 3),
        "acceptance_seconds": round(acceptance_seconds, 3),
        "backend_name": metrics.get("backend_name"),
        "is_official_backend": bool(metrics.get("is_official_backend", False)),
        "run_kind": metrics.get("run_kind"),
        "inference_metrics": inference_metrics,
        "recipe_policy": metrics.get("recipe_policy"),
        "memory": metrics.get("memory"),
        "regression": metrics.get("regression"),
        "recipe": {
            key: recipe.get(key)
            for key in (
                "interventions", "clamp_count", "truncations", "usage_missing",
                "context_compactions", "prompt_guard_stops", "stop_reason",
            )
            if key in recipe
        },
    }
    (task_dir / "task_result.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return record


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def aggregate(records: list[dict]) -> dict:
    total = len(records)
    accepted = [r for r in records if r.get("accepted")]
    agent_success = [r for r in records if r.get("agent_exit") == 0]
    accepted_success = [r for r in accepted if r.get("agent_exit") == 0]

    def numbers(rows: list[dict], key: str) -> list[float]:
        return [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]

    def nested_means(rows: list[dict], key: str) -> list[float]:
        values: list[float] = []
        for row in rows:
            node = (row.get("inference_metrics") or {}).get(key)
            if isinstance(node, dict) and isinstance(node.get("mean"), (int, float)):
                values.append(float(node["mean"]))
        return values

    return {
        "total_tasks": total,
        "accepted_tasks": len(accepted),
        "acceptance_pass_rate": round(len(accepted) / total, 4) if total else None,
        "agent_exit_zero_tasks": len(agent_success),
        "agent_exit_zero_rate": round(len(agent_success) / total, 4) if total else None,
        "non_zero_agent_exit_rate": round((total - len(agent_success)) / total, 4) if total else None,
        "accepted_mean_prompt_tokens": _mean(numbers(accepted, "prompt_tokens")),
        "accepted_mean_completion_tokens": _mean(numbers(accepted, "completion_tokens")),
        "accepted_mean_total_tokens": _mean(numbers(accepted, "total_tokens")),
        "accepted_mean_steps": _mean(numbers(accepted, "steps")),
        "accepted_mean_agent_seconds": _mean(numbers(accepted, "agent_seconds")),
        "accepted_success_mean_total_tokens": _mean(numbers(accepted_success, "total_tokens")),
        "mean_agent_seconds": _mean(numbers(records, "agent_seconds")),
        "accepted_mean_request_latency_ms": _mean(nested_means(accepted, "request_latency_ms")),
        "accepted_mean_ttft_ms": _mean(nested_means(accepted, "ttft_ms")),
        "accepted_mean_tpot_ms": _mean(nested_means(accepted, "tpot_ms")),
        "accepted_mean_itl_ms": _mean(nested_means(accepted, "itl_ms_mean")),
        "accepted_mean_prefill_tokens_per_s": _mean(nested_means(accepted, "prefill_tokens_per_s")),
        "accepted_mean_decode_tokens_per_s": _mean(nested_means(accepted, "decode_tokens_per_s")),
        "accepted_mean_output_tokens_per_s": _mean(nested_means(accepted, "output_tokens_per_s")),
        "official_backend_runs": sum(1 for r in records if r.get("is_official_backend")),
        "usage_missing_runs": sum(
            1 for r in records if isinstance(r.get("usage_missing"), (int, float)) and r["usage_missing"] > 0
        ),
    }


def _markdown_summary(summary: dict) -> str:
    agg = summary["aggregate"]

    def metric_mean(record: dict, key: str) -> str:
        node = (record.get("inference_metrics") or {}).get(key)
        if isinstance(node, dict) and node.get("mean") is not None:
            return str(node["mean"])
        return "-"

    lines = [
        f"# Benchmark summary ({summary['run_id']})",
        "",
        f"- backend: `{summary['backend']}`",
        f"- tasks: {agg['total_tasks']}, accepted: {agg['accepted_tasks']} "
        f"({agg['acceptance_pass_rate']})",
        f"- agent exit 0: {agg['agent_exit_zero_tasks']} ({agg['agent_exit_zero_rate']})",
        f"- accepted mean total tokens: {agg['accepted_mean_total_tokens']}",
        f"- accepted mean steps: {agg['accepted_mean_steps']}",
        f"- accepted mean agent seconds: {agg['accepted_mean_agent_seconds']}",
        f"- accepted mean TTFT ms: {agg['accepted_mean_ttft_ms']}",
        f"- accepted mean TPOT ms: {agg['accepted_mean_tpot_ms']}",
        f"- accepted mean ITL ms: {agg['accepted_mean_itl_ms']}",
        f"- accepted mean decode tokens/s: {agg['accepted_mean_decode_tokens_per_s']}",
        f"- accepted mean output tokens/s: {agg['accepted_mean_output_tokens_per_s']}",
        f"- accepted mean prefill tokens/s: {agg['accepted_mean_prefill_tokens_per_s']}",
        "",
        "| task | agent_exit | acceptance_exit | accepted | steps | llm_calls | total_tokens | "
        "agent_seconds | ttft_ms | tpot_ms | decode_tokens/s | backend |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in summary["tasks"]:
        lines.append(
            "| {task_id} | {agent_exit} | {acceptance_exit} | {accepted} | {steps} | {llm_calls} | "
            "{total_tokens} | {agent_seconds} | {ttft} | {tpot} | {decode} | {backend_name} |".format(
                ttft=metric_mean(r, "ttft_ms"),
                tpot=metric_mean(r, "tpot_ms"),
                decode=metric_mean(r, "decode_tokens_per_s"),
                **{k: v for k, v in r.items() if k not in ("inference_metrics",)},
            )
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run InfiniCoder benchmark tasks and collect metrics")
    parser.add_argument("--tasks-dir", default=str(DEFAULT_TASKS_DIR))
    parser.add_argument("--task", action="append", default=None, help="Task id to run; repeatable")
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "output" / "benchmarks"))
    parser.add_argument("--backend", choices=VALID_BACKENDS, default="infinilm")
    parser.add_argument("--agent-script", default=str(DEFAULT_AGENT_SCRIPT))
    parser.add_argument("--config", default=None)
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--prompts-config", default=None)
    parser.add_argument("--mock-script", default=None)
    parser.add_argument("--agent-timeout", type=int, default=900)
    parser.add_argument("--acceptance-timeout", type=int, default=120)
    parser.add_argument("--list", action="store_true", help="List discovered tasks and exit")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing")
    args = parser.parse_args(argv)

    tasks = discover_tasks(Path(args.tasks_dir), args.task)
    if args.list:
        for task in tasks:
            print(f"{task.task_id}\t{task.meta.get('difficulty', '')}\t{task.task_file}")
        return 0

    agent_script = Path(args.agent_script).resolve()
    if args.dry_run:
        for task in tasks:
            placeholder = Path(args.output_dir) / "run_dryrun" / task.task_id
            cmd = build_agent_command(
                agent_script, task, placeholder / "repo", placeholder / "output",
                backend=args.backend, config=args.config, model_config=args.model_config,
                prompts_config=args.prompts_config, mock_script=args.mock_script,
            )
            print(" ".join(cmd))
            print(f"acceptance: bash {task.test_script} {placeholder / 'repo'}")
        return 0

    if args.backend != "mock" and not Path(args.agent_script).is_file():
        print(f"agent script not found: {agent_script}", file=sys.stderr)
        return 2

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = Path(args.output_dir).resolve()
    run_id = f"run_{timestamp}"
    run_root = output_root / run_id
    suffix = 1
    while run_root.exists():
        run_id = f"run_{timestamp}_{suffix}"
        run_root = output_root / run_id
        suffix += 1
    run_root.mkdir(parents=True)

    records: list[dict] = []
    for task in tasks:
        print(f"[benchmark] running {task.task_id} ...", flush=True)
        record = run_task(
            task, run_root,
            agent_script=agent_script,
            backend=args.backend,
            agent_timeout=args.agent_timeout,
            acceptance_timeout=args.acceptance_timeout,
            config=args.config,
            model_config=args.model_config,
            prompts_config=args.prompts_config,
            mock_script=args.mock_script,
        )
        records.append(record)
        print(
            f"[benchmark] {task.task_id}: agent_exit={record['agent_exit']} "
            f"acceptance_exit={record['acceptance_exit']} steps={record['steps']} "
            f"tokens={record['total_tokens']} backend={record['backend_name']}",
            flush=True,
        )

    summary = {
        "run_id": run_id,
        "started_at": timestamp,
        "backend": args.backend,
        "tasks_dir": str(Path(args.tasks_dir).resolve()),
        "agent_script": str(agent_script),
        "acceptance_note": "test.sh combines functional and compatibility acceptance; accepted = acceptance_exit 0",
        "tasks": records,
        "aggregate": aggregate(records),
    }
    (run_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_root / "summary.md").write_text(_markdown_summary(summary), encoding="utf-8")
    print(f"[benchmark] summary: {run_root / 'summary.json'}")
    return 0 if all(r["accepted"] for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
