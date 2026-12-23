"""Agent 主控（成员 A）：模型调用 -> 工具执行 -> 结果反馈 的自主决策循环。

负责统一协调：状态机、预算、记忆、推理策略、工具执行、测试反馈与结果落盘。
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .budget import Budget
from .config import DEFAULT_AGENT_CONFIG, DEFAULT_MODEL_CONFIG, build_llm_client, load_yaml_config
from .context import build_system_prompt, load_prompts, truncate_text
from .llm.base import LLMClient
from .llm.tool_parser import parse_tool_calls
from .memory.base import MemoryManager
from .memory.execution_memory import ExecutionMemory
from .recipe.budget_policy import InferenceBudgetPolicy, build_policy
from .retrieval.repository_map import build_repo_map
from .state import AgentState, next_state
from .testing.error_analyzer import analyze_failure
from .testing.test_runner import TestReport
from .tools import ToolContext, ToolExecutor, build_default_executor
from .tools.git import collect_patch

EDIT_TOOLS = {"write_file", "apply_patch", "delete_file"}
_EDIT_ACTIONS = {"write_file": "created", "apply_patch": "modified", "delete_file": "deleted"}

EXIT_CODES = {"success": 0, "partial": 0, "blocked": 3, "budget_exhausted": 1, "max_steps_exhausted": 1, "error": 4}


@dataclass
class RunResult:
    status: str
    reason: str = ""
    summary: str = ""
    state: str = ""
    steps: int = 0
    exit_code: int = 0
    output_files: list[str] = field(default_factory=list)
    backend: str = "unknown"
    is_official_backend: bool = False

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "summary": self.summary,
            "final_state": self.state,
            "steps": self.steps,
            "exit_code": self.exit_code,
            "backend": self.backend,
            "is_official_backend": self.is_official_backend,
            "output_files": self.output_files,
        }


class AgentController:
    def __init__(
        self,
        repo_path: Path,
        output_dir: Path,
        llm: LLMClient,
        executor: ToolExecutor,
        memory: MemoryManager,
        budget: Budget,
        policy: InferenceBudgetPolicy,
        prompts: dict,
        agent_config: dict | None = None,
        logger: logging.Logger | None = None,
    ):
        self.repo_path = Path(repo_path).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.llm = llm
        self.executor = executor
        self.memory = memory
        self.budget = budget
        self.policy = policy
        self.prompts = prompts
        self.agent_config = agent_config or {}
        self.logger = logger or logging.getLogger("infinicoder")

        agent_cfg = self.agent_config.get("agent", {})
        self.max_tool_output_chars = int(agent_cfg.get("max_tool_output_chars", 8000))
        self.max_tool_calls_per_step = int(agent_cfg.get("max_tool_calls_per_step", 4))

        self.test_report = TestReport()
        self.native_tool_calls = bool(getattr(self.llm, "native_tool_calls", False))
        self.state = AgentState.INIT
        self.tool_counts: Counter = Counter()
        self.llm_calls = 0
        self.llm_latency_ms = 0.0
        self.failure_count = 0
        self.failure_fingerprints: Counter = Counter()
        self.repeated_actions: Counter = Counter()
        self.edit_log: list[dict] = []
        self._trajectory_fh = None

    # ---------- 日志与轨迹 ----------
    def _trajectory(self, record: dict) -> None:
        if self._trajectory_fh is not None:
            self._trajectory_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trajectory_fh.flush()

    def _write_json(self, name: str, data: dict) -> None:
        (self.output_dir / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 原生工具调用协议 ----------
    def _build_native_tool_schemas(self) -> list[dict]:
        """将工具定义转换为 OpenAI / InfiniLM function calling 的 tools 列表。"""
        tools: list[dict] = []
        for schema in self.executor.schemas():
            parameters = schema.get("parameters")
            if not isinstance(parameters, dict) or parameters.get("type") != "object":
                parameters = {"type": "object", "properties": {}}
            tools.append({
                "type": "function",
                "function": {
                    "name": schema["name"],
                    "description": schema.get("description", ""),
                    "parameters": parameters,
                },
            })
        return tools

    @staticmethod
    def _raw_assistant_tool_call(call: dict) -> dict:
        arguments = call.get("arguments", {})
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        return {
            "id": call["id"],
            "type": "function",
            "function": {"name": str(call.get("name", "")), "arguments": arguments},
        }

    # ---------- 主循环 ----------
    def run(self, task_text: str) -> RunResult:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._trajectory_fh = open(self.output_dir / "trajectory.jsonl", "a", encoding="utf-8")
        started_at = time.time()
        status, reason = "error", ""
        try:
            status, reason = self._run_loop(task_text)
        except Exception as exc:  # noqa: BLE001 - 主循环兜底，保证进程自动退出并落盘日志
            self.logger.exception("Agent loop crashed: %s", exc)
            status, reason = "error", f"{type(exc).__name__}: {exc}"
        finally:
            self._trajectory_fh.close()
            self._trajectory_fh = None

        if status in ("success", "partial", "blocked"):
            self.state = AgentState.FINALIZE
        exit_code = EXIT_CODES.get(status, 1)
        ctx = self.executor.ctx
        summary = ctx.finish_summary

        # 落盘：final.patch / test_report.json / metrics.json / result.json
        output_files = ["agent.log", "trajectory.jsonl", "metrics.json", "result.json"]
        try:
            patch = collect_patch(self.repo_path)
            (self.output_dir / "final.patch").write_text(patch, encoding="utf-8")
            output_files.append("final.patch")
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("failed to generate final.patch: %s", exc)
        if self.test_report.has_runs:
            self.test_report.write(self.output_dir / "test_report.json")
            output_files.append("test_report.json")

        self._write_json(
            "metrics.json",
            {
                "task_started_at": started_at,
                "elapsed_seconds": round(self.budget.elapsed_seconds, 3),
                "exit_code": exit_code,
                "status": status,
                "llm": {
                    "calls": self.llm_calls,
                    "total_latency_ms": round(self.llm_latency_ms, 3),
                    **self.budget.usage.to_dict(),
                },
                "steps": self.budget.steps_used,
                "tools": dict(self.tool_counts),
                "tool_calls_total": sum(self.tool_counts.values()),
                "edit_operations": self.edit_log,
                "failed_command_fingerprints": dict(self.failure_fingerprints),
                "repeated_action_count": sum(1 for v in self.repeated_actions.values() if v > 1),
                "memory": getattr(self.memory, "stats_dict", lambda: {})(),
                "recipe_policy": self.policy.name,
                "model_backend": type(self.llm).__name__,
                "backend_name": getattr(self.llm, "backend_name", "unknown"),
                "is_official_backend": bool(getattr(self.llm, "is_official", False)),
                "budget": self.budget.to_dict(),
            },
        )

        result = RunResult(
            status=status,
            reason=reason,
            summary=summary,
            state=self.state.value,
            steps=self.budget.steps_used,
            exit_code=exit_code,
            output_files=output_files,
            backend=getattr(self.llm, "backend_name", type(self.llm).__name__),
            is_official_backend=bool(getattr(self.llm, "is_official", False)),
        )
        self._write_json("result.json", result.to_dict())
        self.logger.info(
            "AGENT FINISHED status=%s reason=%s exit_code=%s steps=%s tokens=%s elapsed=%.2fs",
            status, reason or "-", exit_code, self.budget.steps_used,
            self.budget.usage.total_tokens, self.budget.elapsed_seconds,
        )
        return result

    def _run_loop(self, task_text: str) -> tuple[str, str]:
        agent_cfg = self.agent_config.get("agent", {})
        ctx_cfg = self.agent_config.get("context", {})
        ctx = self.executor.ctx

        repo_map = build_repo_map(
            self.repo_path,
            max_files=int(ctx_cfg.get("repo_map_max_files", 150)),
            ignored_dirs=set(ctx_cfg.get("ignored_dirs") or self.executor.ctx.config.get("ignored_dirs") or []) or None,
        )
        system_prompt = build_system_prompt(
            self.prompts, repo_map, self.executor.schemas(), task_text,
            native_tools=self.native_tool_calls,
        )
        self.memory.reset(system_prompt, task_text)
        self.state = AgentState.EXPLORE
        self.logger.info("AGENT START repo=%s output=%s", self.repo_path, self.output_dir)
        self.logger.info("TOOL PROTOCOL: %s", "native function calling" if self.native_tool_calls else "text <tool_call>")
        backend_name = getattr(self.llm, "backend_name", type(self.llm).__name__)
        is_official = bool(getattr(self.llm, "is_official", False))
        if is_official:
            self.logger.info("MODEL BACKEND: %s (%s, official)", backend_name, type(self.llm).__name__)
        else:
            self.logger.warning(
                "MODEL BACKEND: %s (%s, NON-OFFICIAL temporary backend) — results are for development only "
                "and must be recorded separately from formal InfiniLM results",
                backend_name, type(self.llm).__name__,
            )
        self.logger.info("TASK: %s", truncate_text(task_text, 500).replace("\n", " "))

        consecutive_llm_errors = 0
        max_llm_errors = int(agent_cfg.get("max_consecutive_llm_errors", 3))

        while True:
            reason = self.budget.exhausted_reason()
            if reason:
                self.logger.warning("Budget exhausted before step %s: %s", self.budget.steps_used + 1, reason)
                return reason, reason

            # 同步任务记忆中的当前执行阶段，供结构化摘要与指标输出使用
            if hasattr(self.memory, "task_state"):
                self.memory.task_state.stage = self.state.value

            options = self.policy.build_options(
                stage=self.state.value,
                remaining_tokens=self.budget.remaining_tokens,
                failure_count=self.failure_count,
                remaining_time=self.budget.remaining_seconds,
            )
            if self.native_tool_calls:
                options["tools"] = self._build_native_tool_schemas()
                options["tool_choice"] = "auto"
            messages = self.memory.build_messages()
            try:
                response = self.llm.generate(messages, **options)
                consecutive_llm_errors = 0
            except Exception as exc:  # noqa: BLE001 - 模型异常需要重试/恢复
                consecutive_llm_errors += 1
                self.logger.error("LLM call failed (%d/%d): %s", consecutive_llm_errors, max_llm_errors, exc)
                self._trajectory({"type": "llm_error", "step": self.budget.steps_used + 1, "error": str(exc)})
                self.budget.record_step()
                if consecutive_llm_errors >= max_llm_errors:
                    return "error", f"llm_error: {exc}"
                continue

            self.budget.record_step(response.usage)
            self.llm_calls += 1
            self.llm_latency_ms += response.latency_ms
            tool_calls = list(response.tool_calls)
            if not tool_calls:
                tool_calls = [{"name": c.name, "arguments": c.arguments} for c in parse_tool_calls(response.content)]
            # 原生协议回填要求每个 assistant tool_call 都有匹配 id 与对应的 role:"tool" 结果
            use_native = (
                self.native_tool_calls
                and bool(tool_calls)
                and all(isinstance(c.get("id"), str) and c.get("id") for c in tool_calls)
            )

            self.logger.info(
                "STEP %s | state=%s | llm_calls=%s | tokens=%s | latency=%.1fms | tool_calls=%s",
                self.budget.steps_used, self.state.value, self.llm_calls,
                response.usage.get("total_tokens", 0), response.latency_ms,
                [c["name"] for c in tool_calls] or "none",
            )
            if response.content.strip():
                self.logger.info("MODEL: %s", truncate_text(response.content.strip(), 600).replace("\n", " "))
            self._trajectory(
                {
                    "type": "llm",
                    "step": self.budget.steps_used,
                    "state": self.state.value,
                    "options": options,
                    "content": response.content,
                    "tool_calls": tool_calls,
                    "finish_reason": response.finish_reason,
                    "usage": response.usage,
                    "latency_ms": round(response.latency_ms, 3),
                }
            )

            if not tool_calls:
                self.memory.add_assistant(response.content)
                obs_key = "no_tool_call_observation_native" if self.native_tool_calls else "no_tool_call_observation"
                observation = self.prompts.get(obs_key) or self.prompts["no_tool_call_observation"]
                self.memory.add_observation(observation)
                self.logger.warning("No tool call in model response; asked model to retry.")
                self._trajectory({"type": "observation", "step": self.budget.steps_used, "content": observation})
                self.memory.compress()
                if ctx.finished:
                    break
                continue

            if use_native:
                self.memory.add_assistant_tool_calls(
                    response.content,
                    [self._raw_assistant_tool_call(call) for call in tool_calls],
                )
                for index, call in enumerate(tool_calls):
                    if index >= self.max_tool_calls_per_step or ctx.finished:
                        observation = self.prompts.get(
                            "skipped_tool_call_observation",
                            "Tool call skipped: maximum tool calls per step reached or task already finished.",
                        )
                    else:
                        observation = self._handle_tool_call(call)
                    self.memory.add_tool_result(str(call["id"]), str(call.get("name", "")), observation)
            else:
                self.memory.add_assistant(response.content or json.dumps(tool_calls, ensure_ascii=False))
                for call in tool_calls[: self.max_tool_calls_per_step]:
                    observation = self._handle_tool_call(call)
                    self.memory.add_observation(observation)
                    if ctx.finished:
                        break

            self.memory.compress()
            if ctx.finished:
                break

        status = ctx.finish_status or "success"
        return status, "finish_tool"

    def _handle_tool_call(self, call: dict) -> str:
        """执行单个工具调用并返回反馈给模型的观测文本（由调用方写入记忆）。"""
        name = str(call.get("name", ""))
        arguments = call.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        ctx = self.executor.ctx
        signature = f"{name}:{json.dumps(arguments, ensure_ascii=False, sort_keys=True)[:200]}"
        self.repeated_actions[signature] += 1
        if self.repeated_actions[signature] >= 3:
            self.logger.warning("Repeated identical action detected (x%d): %s", self.repeated_actions[signature], signature[:120])

        if name not in self.executor.tool_names:
            result_error = self.prompts["unknown_tool_observation"].format(
                name=name, available=", ".join(self.executor.tool_names)
            )
            self.logger.warning("Unknown tool requested: %s", name)
            self._trajectory({"type": "tool", "step": self.budget.steps_used, "name": name, "arguments": arguments,
                              "ok": False, "error": "unknown tool"})
            return result_error

        result = self.executor.execute(name, arguments)
        self.tool_counts[name] += 1
        observation = result.render()
        observation = truncate_text(observation, self.max_tool_output_chars, keep_tail=True)

        if name in EDIT_TOOLS and result.ok:
            self.edit_log.append({"step": self.budget.steps_used, "action": _EDIT_ACTIONS[name], **result.metadata})
            self.logger.info("CODE CHANGE: %s %s", _EDIT_ACTIONS[name], result.metadata.get("path", arguments.get("path", "?")))
            if hasattr(self.memory, "record_edit"):
                self.memory.record_edit(str(result.metadata.get("path", arguments.get("path", ""))), _EDIT_ACTIONS[name])
        if name == "run_command":
            meta = result.metadata
            self.test_report.record(
                command=str(meta.get("command", arguments.get("command", ""))),
                returncode=meta.get("returncode"),
                ok=result.ok,
                duration_ms=result.duration_ms,
                stdout=str(meta.get("stdout", "")),
                stderr=str(meta.get("stderr", "")),
                timed_out=bool(meta.get("timed_out", False)),
            )
            if not result.ok:
                self.failure_count += 1
                fingerprint = analyze_failure((meta.get("stdout", "") or "") + "\n" + (meta.get("stderr", "") or "") or result.error)
                if fingerprint.fingerprint:
                    self.failure_fingerprints[fingerprint.fingerprint] += 1
                    if hasattr(self.memory, "record_failure"):
                        self.memory.record_failure(fingerprint.fingerprint, fingerprint.error_lines)
                self.logger.info("TEST/COMMAND FAILED (failure_count=%d, fingerprint=%s): %s",
                                 self.failure_count, fingerprint.fingerprint, " | ".join(fingerprint.error_lines[:3])[:300])
                self._trajectory({"type": "failure", "step": self.budget.steps_used,
                                  "fingerprint": fingerprint.fingerprint, "error_lines": fingerprint.error_lines})

        self.state = next_state(self.state, name, result.ok)
        self.logger.info(
            "TOOL %s ok=%s duration=%.1fms state->%s%s",
            name, result.ok, result.duration_ms, self.state.value,
            f" error={truncate_text(result.error, 200)}" if result.error else "",
        )
        self._trajectory(
            {
                "type": "tool",
                "step": self.budget.steps_used,
                "name": name,
                "arguments": arguments,
                "result": result.to_dict(),
                "state": self.state.value,
            }
        )
        return observation


def build_controller(
    repo_path: str | Path,
    output_dir: str | Path,
    *,
    agent_config_path: str | Path | None = None,
    model_config_path: str | Path | None = None,
    prompts_config_path: str | Path | None = None,
    backend_override: str | None = None,
    mock_script: list | None = None,
    logger: logging.Logger | None = None,
) -> AgentController:
    agent_cfg = load_yaml_config(agent_config_path, DEFAULT_AGENT_CONFIG)
    model_cfg = load_yaml_config(model_config_path, DEFAULT_MODEL_CONFIG)
    prompts = load_prompts(prompts_config_path)

    agent_section = agent_cfg["agent"]
    context_section = agent_cfg["context"]
    tools_section = agent_cfg["tools"]

    budget = Budget(
        max_steps=int(agent_section.get("max_steps", 30)),
        max_tokens=int(agent_section.get("max_tokens", 200_000)),
        max_wall_time_seconds=float(agent_section.get("max_wall_time_seconds", 1800)),
    )
    ctx = ToolContext(repo_path=Path(repo_path).resolve(), output_dir=Path(output_dir).resolve(), config=tools_section)
    executor = build_default_executor(ctx)
    _mem_kwargs = dict(
        max_history_messages=int(context_section.get("max_history_messages", 40)),
        max_observation_chars=int(context_section.get("max_observation_chars", 6000)),
    )
    mode = str(os.environ.get("AGENT_MEMORY_MODE") or context_section.get("memory_mode", "hierarchical")).lower()
    if mode == "hierarchical":
        from .memory.hierarchical_memory import HierarchicalMemory
        memory = HierarchicalMemory(
            **_mem_kwargs,
            summary_max_chars=int(context_section.get("summary_max_chars", 1200)),
            summary_top_k=int(context_section.get("summary_top_k", 5)),
            max_context_chars=int(context_section.get("max_context_chars", 48000)),
        )
    else:
        memory = ExecutionMemory(**_mem_kwargs)
    llm = build_llm_client(model_cfg, backend_override=backend_override, mock_script=mock_script)
    policy = build_policy(agent_cfg, model_cfg)
    return AgentController(
        repo_path=ctx.repo_path,
        output_dir=ctx.output_dir,
        llm=llm,
        executor=executor,
        memory=memory,
        budget=budget,
        policy=policy,
        prompts=prompts,
        agent_config=agent_cfg,
        logger=logger,
    )


def run_agent(
    repo_path: str | Path,
    task_file: str | Path,
    output_dir: str | Path,
    **kwargs,
) -> RunResult:
    """自主执行任务，将最终修改保留在仓库中（统一入口契约，见 README）。"""
    project_root = Path(__file__).resolve().parent.parent
    kwargs.setdefault("agent_config_path", project_root / "configs" / "agent.yaml")
    kwargs.setdefault("model_config_path", project_root / "configs" / "model.yaml")
    kwargs.setdefault("prompts_config_path", project_root / "configs" / "prompts.yaml")
    from .logging_utils import setup_logger

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    logger = kwargs.pop("logger", None) or setup_logger(output_path)
    task_text = Path(task_file).read_text(encoding="utf-8")
    controller = build_controller(repo_path, output_dir, logger=logger, **kwargs)
    return controller.run(task_text)
