"""Agent 主控（成员 A）：模型调用 -> 工具执行 -> 结果反馈 的自主决策循环。

负责统一协调：状态机、预算、记忆、推理策略、工具执行、测试反馈与结果落盘。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .budget import Budget
from .config import DEFAULT_AGENT_CONFIG, DEFAULT_MODEL_CONFIG, build_llm_client, load_yaml_config
from .context import build_system_prompt, load_prompts, truncate_text
from .context_budget import compact_messages_for_budget
from .inference_metrics import summarize_inference_metrics
from .llm.base import LLMClient
from .llm.prompt_tokenizer import build_prompt_tokenizer
from .llm.tool_parser import parse_tool_calls
from .memory.base import MemoryManager
from .memory.execution_memory import ExecutionMemory
from .memory.hierarchical_memory import HierarchicalMemory
from .recipe.budget_policy import InferenceBudgetPolicy, build_policy
from .recipe.feedback import Decision, Observation, REFLECTION_PROMPT, estimate_prompt_tokens, parse_unittest_evidence
from .retrieval.repository_map import build_repo_map
from .state import AgentState, next_state
from .testing.error_analyzer import analyze_failure
from .testing.regression import RegressionTracker
from .testing.test_discovery import discover_project
from .testing.test_runner import TestReport
from .tools import ToolContext, ToolExecutor, build_default_executor
from .tools.git import collect_patch

EDIT_TOOLS = {"write_file", "apply_patch", "delete_file"}
_EDIT_ACTIONS = {"write_file": "created", "apply_patch": "modified", "delete_file": "deleted"}

EXIT_CODES = {"success": 0, "partial": 0, "blocked": 3, "budget_exhausted": 1, "max_steps_exhausted": 1, "error": 4}
VALID_RUN_KINDS = ("offline_fixture", "mock_http", "infinilm_dev")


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
    run_kind: str = "infinilm_dev"
    run_id: str = ""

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
            "run_kind": self.run_kind,
            "run_id": self.run_id,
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
        run_kind: str = "infinilm_dev",
        token_counter=None,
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
        if run_kind not in VALID_RUN_KINDS:
            raise ValueError(f"invalid run_kind: {run_kind!r} (expected one of: {', '.join(VALID_RUN_KINDS)})")
        self.run_kind = run_kind
        self.run_id = uuid.uuid4().hex[:12]

        agent_cfg = self.agent_config.get("agent", {})
        self.max_tool_output_chars = int(agent_cfg.get("max_tool_output_chars", 8000))
        self.max_tool_calls_per_step = int(agent_cfg.get("max_tool_calls_per_step", 4))
        context_cfg = self.agent_config.get("context", {})
        self.max_cache_len = int(context_cfg.get("max_cache_len", 8192) or 0)
        self.max_prompt_tokens = int(context_cfg.get("max_prompt_tokens", 6080) or 0)
        self.prompt_safety_margin = int(context_cfg.get("prompt_safety_margin", 64) or 0)
        self.enforce_estimated_budget = bool(context_cfg.get("enforce_estimated_budget", False))
        self.token_counter = token_counter

        self.test_report = TestReport()
        self.native_tool_calls = bool(getattr(self.llm, "native_tool_calls", False))
        self.project_info = discover_project(self.repo_path)
        self.regression_tracker = RegressionTracker()
        self._regression_warned: set[str] = set()
        self.state = AgentState.INIT
        self.tool_counts: Counter = Counter()
        self.llm_calls = 0
        self.llm_latency_ms = 0.0
        self.request_latencies_ms: list[float] = []
        self.request_timings: list[dict] = []
        self.failure_count = 0
        self.failure_fingerprints: Counter = Counter()
        self.repeated_actions: Counter = Counter()
        self.edit_log: list[dict] = []
        self._trajectory_fh = None
        self._recipe_fh = None
        # 推理策略 / 反馈观测状态
        self.edit_revision = 0
        self.last_finish_reason = ""
        self.last_test_evidence: dict = {}
        self.last_observation_class = "none"
        self.stop_reason = ""
        self.recipe_decision_count = 0
        self.recipe_clamp_count = 0
        self.recipe_interventions = 0
        self.recipe_truncations = 0
        self.recipe_usage_missing = 0
        self.recipe_reflections = 0
        self.recipe_http_retries = 0
        self.recipe_last_count_source = ""
        self.context_compactions = 0
        self.context_messages_dropped = 0
        self.prompt_guard_stops = 0
        self.context_rejections = 0
        self.last_prompt_tokens = 0
        self.recent_tool_actions: list[str] = []
        self.test_success_revision: int | None = None

    # ---------- 日志与轨迹 ----------
    def _trajectory(self, record: dict) -> None:
        if self._trajectory_fh is not None:
            self._trajectory_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trajectory_fh.flush()

    def _write_json(self, name: str, data: dict) -> None:
        (self.output_dir / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_recipe(self, record: dict) -> None:
        if self._recipe_fh is not None:
            self._recipe_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._recipe_fh.flush()

    # ---------- 推理策略记录与预算观测 ----------
    @staticmethod
    def _normalize_usage(usage: dict | None) -> tuple[dict, str]:
        if not isinstance(usage, dict) or not usage:
            return {}, "missing"
        normalized: dict[str, int] = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key)
            if value is None:
                continue
            try:
                normalized[key] = int(value)
            except (TypeError, ValueError):
                return {}, "missing"
        if normalized.get("total_tokens", 0) > 0:
            return normalized, "server"
        if normalized.get("prompt_tokens", 0) > 0 or normalized.get("completion_tokens", 0) > 0:
            normalized["total_tokens"] = normalized.get("prompt_tokens", 0) + normalized.get("completion_tokens", 0)
            return normalized, "reconstructed"
        return {}, "missing"

    def _count_prompt_tokens(self, messages: list[dict], tools: list[dict]) -> tuple[int, str]:
        """使用注入计数器 / 策略计数器 / tokenizer，否则回退紧凑 JSON 字节估算。"""
        try:
            if self.token_counter is not None:
                result = self.token_counter(messages, tools or [])
                if isinstance(result, tuple):
                    return int(result[0]), str(result[1])
                return int(result), "injected"
            policy_counter = getattr(self.policy, "count_prompt_tokens", None)
            if callable(policy_counter):
                return policy_counter(messages, tools or [])
        except Exception as exc:  # noqa: BLE001 - 计数失败回退估算
            self.logger.warning("Prompt token counting failed (%s: %s); falling back to estimated_bytes",
                                type(exc).__name__, exc)
        return estimate_prompt_tokens(messages, tools or [])

    def _prompt_guard_enabled(self, count_source: str) -> bool:
        # estimated_bytes 可能严重高估，默认只预警不强制；配置 enforce_estimated_budget 可在离线强约束
        return count_source != "estimated_bytes" or self.enforce_estimated_budget

    def _prompt_target_tokens(self, reserve_output_tokens: int) -> int:
        targets: list[int] = []
        if self.max_prompt_tokens > 0:
            targets.append(self.max_prompt_tokens)
        if self.max_cache_len > 0:
            targets.append(self.max_cache_len - max(0, int(reserve_output_tokens)) - self.prompt_safety_margin)
        if not targets:
            return 0
        return min(targets)

    def _compaction_state_summary(self) -> str:
        """裁剪摘要：保留任务状态、已改文件、最近工具动作与最近测试证据，减少长程任务信息丢失。"""
        parts = [f"stage={self.state.value}"]
        if self.edit_log:
            files: list[str] = []
            for item in self.edit_log[-12:]:
                path = str(item.get("path") or item.get("file") or "").strip()
                if path and path not in files:
                    files.append(path)
            if files:
                parts.append("edited_files=" + ", ".join(files[-8:]))
        if self.recent_tool_actions:
            parts.append("recent_actions=" + " | ".join(self.recent_tool_actions[-5:]))
        evidence = self.last_test_evidence or {}
        if evidence:
            classification = evidence.get("classification", "unknown")
            failed = list(evidence.get("failed_cases", ()) or ())
            failed_short = ", ".join(str(case).split(".")[-1] for case in failed[:4])
            parts.append(
                f"last_test={classification}"
                + (f"(failed={failed_short})" if failed_short else "")
                + (f" fp={evidence.get('fingerprint')}" if evidence.get("fingerprint") else "")
            )
        if self.failure_fingerprints:
            parts.append(f"failure_fingerprints={len(self.failure_fingerprints)}")
        if self.test_report.has_runs:
            parts.append(f"test_commands={len(self.test_report.commands)}")
        return "; ".join(parts)

    def _completion_tail_messages(self) -> list[dict]:
        """长程任务防循环提示：测试已通过且之后无修改时提示及时 finish；重复动作过多时提示避免重复读取。"""
        evidence = self.last_test_evidence or {}
        if evidence.get("classification") == "success" and self.test_success_revision == self.edit_revision:
            return [{
                "role": "user",
                "content": (
                    "Latest test run passed and no files have changed since then. "
                    "If the task requirements are satisfied, call the finish tool now instead of "
                    "re-reading files or repeating commands."
                ),
            }]
        if any(count >= 3 for count in self.repeated_actions.values()):
            return [{
                "role": "user",
                "content": (
                    "Repeated identical tool calls detected. Avoid re-reading the same files or re-running "
                    "the same command: use the information already in context, make a targeted edit, run a "
                    "focused test command, or call finish if the task is complete."
                ),
            }]
        return []

    def _remember_action(self, name: str, arguments: dict, ok: bool, detail: str = "") -> None:
        path = arguments.get("path") if isinstance(arguments, dict) else None
        target = path or (str(arguments.get("command", ""))[:60] if isinstance(arguments, dict) and arguments.get("command") else "")
        label = f"{name}({target})={'ok' if ok else 'failed'}"
        if detail:
            label += f":{detail[:60]}"
        self.recent_tool_actions.append(label)
        if len(self.recent_tool_actions) > 12:
            self.recent_tool_actions = self.recent_tool_actions[-12:]

    def _compact_request_messages(self, base_messages, tail_messages, tools, target_tokens: int, count_source: str):
        result = compact_messages_for_budget(
            base_messages,
            tail_messages,
            lambda msgs: self._count_prompt_tokens(msgs, tools)[0],
            target_tokens,
            state_summary=self._compaction_state_summary(),
        )
        if result.compacted and result.feasible:
            self.context_compactions += 1
            self.context_messages_dropped += result.dropped_messages
            self.logger.warning(
                "PROMPT COMPACTED dropped=%d kept=%d tokens=%d->%d target=%d source=%s",
                result.dropped_messages, result.kept_messages, result.before_tokens,
                result.after_tokens, target_tokens, count_source,
            )
            self._trajectory({
                "type": "context_compaction",
                "step": self.budget.steps_used + 1,
                "dropped_messages": result.dropped_messages,
                "kept_messages": result.kept_messages,
                "before_tokens": result.before_tokens,
                "after_tokens": result.after_tokens,
                "target_tokens": target_tokens,
                "count_source": count_source,
            })
        return result

    def _prompt_guard_stop_decision(self, reason: str, observation: Observation, base_decision: Decision | None = None) -> Decision:
        limits = dict(base_decision.limits) if base_decision else {}
        limits.update({
            "prompt_tokens": int(observation.prompt_tokens),
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_cache_len": self.max_cache_len,
            "prompt_safety_margin": self.prompt_safety_margin,
            "count_source": observation.count_source,
            "guard": "prompt_budget",
        })
        return Decision(
            action="stop_context",
            mode=base_decision.mode if base_decision else "direct",
            reason=reason,
            max_tokens=0,
            thinking_requested=None,
            intervention=False,
            event_key=base_decision.event_key if base_decision else "",
            limits=limits,
            count_source=observation.count_source,
            observation_class="context_budget",
        )

    def _emit_stop_decision(self, decision: Decision, observation: Observation, step: int, *,
                            extra_usage: dict | None = None, usage_source: str = "not_requested",
                            latency_ms: float = 0.0, finish_reason: str = "stopped") -> None:
        self.recipe_decision_count += 1
        if decision.limits.get("clamped"):
            self.recipe_clamp_count += 1
        record = self._recipe_record(
            decision, observation, step=step,
            extra={
                "finish_reason": finish_reason,
                "usage": extra_usage or {},
                "usage_source": usage_source,
                "latency_ms": latency_ms,
            },
        )
        self._emit_recipe_record(record, trajectory_type="recipe_decision")
        self.logger.warning(
            "RECIPE STOP step=%s action=%s reason=%s max_tokens=%s limits=%s",
            step, decision.action, decision.reason, decision.max_tokens,
            json.dumps(decision.limits, ensure_ascii=False, sort_keys=True),
        )
        self.stop_reason = decision.reason

    def _build_observation(
        self,
        *,
        prompt_tokens: int,
        count_source: str,
        time_budget_enabled: bool,
    ) -> Observation:
        ev = self.last_test_evidence or {}
        limits: dict = {}
        limits_fn = getattr(self.policy, "observation_limits", None)
        if callable(limits_fn):
            try:
                limits = dict(limits_fn() or {})
            except Exception:  # noqa: BLE001 - 策略扩展失败时保持基础观测
                limits = {}
        allowed = {
            "context_limit", "output_limit", "reserve_tokens", "safety_margin", "min_output_tokens",
        }
        extra = {k: v for k, v in limits.items() if k in allowed}
        return Observation(
            stage=self.state.value,
            last_finish_reason=self.last_finish_reason,
            edit_revision=self.edit_revision,
            test_scope=str(ev.get("test_scope", "") or ""),
            collected_cases=tuple(ev.get("collected_cases", ()) or ()),
            failed_cases=tuple(ev.get("failed_cases", ()) or ()),
            fingerprint=str(ev.get("fingerprint", "") or ""),
            evidence_complete=bool(ev.get("evidence_complete", False)),
            remaining_tokens=self.budget.remaining_tokens,
            remaining_seconds=self.budget.remaining_seconds,
            prompt_tokens=int(prompt_tokens),
            count_source=str(count_source),
            failure_count=self.failure_count,
            token_budget_enabled=self.budget.max_tokens > 0,
            time_budget_enabled=time_budget_enabled,
            **extra,
        )

    def _recipe_record(
        self,
        decision: Decision,
        observation: Observation,
        *,
        step: int,
        extra: dict | None = None,
    ) -> dict:
        record = {
            "run_id": self.run_id,
            "step": int(step),
            "policy": getattr(self.policy, "name", "unknown"),
            "stage": observation.stage,
            "observation_class": decision.observation_class,
            "action": decision.action,
            "mode": decision.mode,
            "reason": decision.reason,
            "limits": dict(decision.limits),
            "count_source": decision.count_source,
            "max_tokens": int(decision.max_tokens),
            "intervention": bool(decision.intervention),
            "thinking_requested": decision.thinking_requested,
            "thinking_effective": "unknown",
            "event_key": decision.event_key,
            "test_scope": observation.test_scope,
            "failed_cases": list(observation.failed_cases),
            "fingerprint": observation.fingerprint,
            "last_finish_reason": observation.last_finish_reason,
            "prompt_tokens": int(observation.prompt_tokens),
        }
        if extra:
            record.update(extra)
        return record

    def _emit_recipe_record(self, record: dict, *, trajectory_type: str | None = None) -> None:
        self._write_recipe(record)
        if trajectory_type:
            payload = dict(record)
            payload["type"] = trajectory_type
            self._trajectory(payload)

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
    def _reset_run_state(self) -> None:
        """每次任务开始时重置策略会话与观测状态。"""
        reset_fn = getattr(self.policy, "reset", None)
        if callable(reset_fn):
            reset_fn()
        self.edit_revision = 0
        self.last_finish_reason = ""
        self.last_test_evidence = {}
        self.last_observation_class = "none"
        self.stop_reason = ""
        self.recipe_decision_count = 0
        self.recipe_clamp_count = 0
        self.recipe_interventions = 0
        self.recipe_truncations = 0
        self.recipe_usage_missing = 0
        self.recipe_reflections = 0
        self.recipe_http_retries = 0
        self.recipe_last_count_source = ""
        self.context_compactions = 0
        self.context_messages_dropped = 0
        self.prompt_guard_stops = 0
        self.context_rejections = 0
        self.last_prompt_tokens = 0
        self.recent_tool_actions: list[str] = []
        self.test_success_revision: int | None = None
        self.tool_counts.clear()
        self.llm_calls = 0
        self.llm_latency_ms = 0.0
        self.request_latencies_ms = []
        self.request_timings = []
        self.failure_count = 0
        self.failure_fingerprints.clear()
        self.repeated_actions.clear()
        self.edit_log.clear()
        self.test_report = TestReport()
        self.state = AgentState.INIT
        ctx = self.executor.ctx
        ctx.finished = False
        ctx.finish_status = ""
        ctx.finish_summary = ""
        self.budget.steps_used = 0
        self.budget.usage = self.budget.usage.__class__()
        self.budget.started_at = time.monotonic()
        self.run_id = uuid.uuid4().hex[:12]

    def run(self, task_text: str) -> RunResult:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._reset_run_state()
        self._trajectory_fh = open(self.output_dir / "trajectory.jsonl", "a", encoding="utf-8")
        self._recipe_fh = open(self.output_dir / "recipe.jsonl", "a", encoding="utf-8")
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
            if self._recipe_fh is not None:
                self._recipe_fh.close()
                self._recipe_fh = None

        if status in ("success", "partial", "blocked"):
            self.state = AgentState.FINALIZE
        exit_code = EXIT_CODES.get(status, 1)
        ctx = self.executor.ctx
        summary = ctx.finish_summary

        # 落盘：final.patch / test_report.json / metrics.json / result.json
        output_files = ["agent.log", "trajectory.jsonl", "recipe.jsonl", "metrics.json", "result.json"]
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
                    "inference_metrics": summarize_inference_metrics(
                        self.request_timings, self.request_latencies_ms
                    ),
                    "usage_missing": self.recipe_usage_missing,
                    "http_retries": self.recipe_http_retries,
                    "retry_cost": "unknown" if self.recipe_http_retries else 0,
                    **self.budget.usage.to_dict(),
                },
                "steps": self.budget.steps_used,
                "tools": dict(self.tool_counts),
                "tool_calls_total": sum(self.tool_counts.values()),
                "edit_operations": self.edit_log,
                "failed_command_fingerprints": dict(self.failure_fingerprints),
                "repeated_action_count": sum(1 for v in self.repeated_actions.values() if v > 1),
                "memory": getattr(self.memory, "stats_dict", lambda: {})(),
                "regression": self.regression_tracker.summary(),
                "test_discovery": {
                    "languages": list(self.project_info.languages),
                    "suggested_test_commands": list(self.project_info.suggested_test_commands),
                },
                "recipe_policy": self.policy.name,
                "stop_reason": self.stop_reason or reason or status,
                "run_kind": self.run_kind,
                "run_id": self.run_id,
                "recipe": {
                    "policy": self.policy.name,
                    "feedback_enabled": bool(getattr(self.policy, "feedback_enabled", False)),
                    "thinking_mode": getattr(self.policy, "thinking_mode", None),
                    "thinking_effective": "unknown",
                    "clamp_count": self.recipe_clamp_count,
                    "interventions": self.recipe_interventions,
                    "truncations": self.recipe_truncations,
                    "usage_missing": self.recipe_usage_missing,
                    "reflections_committed": self.recipe_reflections,
                    "http_retries": self.recipe_http_retries,
                    "decision_count": self.recipe_decision_count,
                    "count_source": self.recipe_last_count_source or "unknown",
                    "context_compactions": self.context_compactions,
                    "context_messages_dropped": self.context_messages_dropped,
                    "prompt_guard_stops": self.prompt_guard_stops,
                    "context_rejections": self.context_rejections,
                    "last_prompt_tokens": self.last_prompt_tokens,
                    "max_prompt_tokens": self.max_prompt_tokens,
                    "max_cache_len": self.max_cache_len,
                    "stop_reason": self.stop_reason or reason or status,
                },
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
            run_kind=self.run_kind,
            run_id=self.run_id,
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
            suggested_test_commands=self.project_info.suggested_test_commands,
        )
        self.memory.reset(system_prompt, task_text)
        self.state = AgentState.EXPLORE
        self.logger.info("AGENT START repo=%s output=%s", self.repo_path, self.output_dir)
        self.logger.info("TOOL PROTOCOL: %s", "native function calling" if self.native_tool_calls else "text <tool_call>")
        self.logger.info("MEMORY: %s", type(self.memory).__name__)
        if self.project_info.suggested_test_commands:
            self.logger.info("TEST DISCOVERY: languages=%s suggested=%s",
                             self.project_info.languages, self.project_info.suggested_test_commands)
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
                self.stop_reason = reason
                self.logger.warning("Budget exhausted before step %s: %s", self.budget.steps_used + 1, reason)
                return reason, reason

            if hasattr(self.memory, "task_state"):
                self.memory.task_state.stage = self.state.value

            options = self.policy.build_options(
                stage=self.state.value,
                remaining_tokens=self.budget.remaining_tokens,
                failure_count=self.failure_count,
                remaining_time=self.budget.remaining_seconds,
            )
            tools: list[dict] = []
            if self.native_tool_calls:
                tools = self._build_native_tool_schemas()
                options["tools"] = tools
                options["tool_choice"] = "auto"

            time_budget_enabled = self.budget.max_wall_time_seconds > 0
            reflect_fn = getattr(self.policy, "reflection_due", None)
            planned_reflection = bool(reflect_fn(self.budget.remaining_seconds, time_budget_enabled)) if callable(reflect_fn) else False
            reflection_tail = [{"role": "user", "content": REFLECTION_PROMPT}] if planned_reflection else []
            completion_tail = self._completion_tail_messages()
            tail_messages = reflection_tail + completion_tail
            if completion_tail:
                self.logger.info("TAIL REMINDER: %s", completion_tail[0]["content"])
            base_messages = self.memory.build_messages()
            messages = list(base_messages) + tail_messages
            prompt_tokens, count_source = self._count_prompt_tokens(messages, tools)
            self.last_prompt_tokens = prompt_tokens
            guard_enabled = self._prompt_guard_enabled(count_source)

            if guard_enabled:
                target_initial = self._prompt_target_tokens(int(options.get("max_tokens", 2048)))
                if target_initial <= 0:
                    observation = self._build_observation(
                        prompt_tokens=prompt_tokens, count_source=count_source,
                        time_budget_enabled=time_budget_enabled,
                    )
                    self.prompt_guard_stops += 1
                    stop_decision = self._prompt_guard_stop_decision(
                        f"prompt_budget_too_small: target={target_initial} "
                        f"(reserve={options.get('max_tokens')}, max_cache_len={self.max_cache_len}, "
                        f"margin={self.prompt_safety_margin})",
                        observation,
                    )
                    self._emit_stop_decision(stop_decision, observation, self.budget.steps_used + 1)
                    return "budget_exhausted", stop_decision.reason
                compaction = self._compact_request_messages(
                    base_messages, tail_messages, tools, target_initial, count_source
                )
                if compaction.feasible:
                    messages = compaction.messages
                    prompt_tokens = compaction.after_tokens
                    self.last_prompt_tokens = prompt_tokens
                else:
                    observation = self._build_observation(
                        prompt_tokens=compaction.after_tokens or prompt_tokens,
                        count_source=count_source,
                        time_budget_enabled=time_budget_enabled,
                    )
                    self.prompt_guard_stops += 1
                    stop_decision = self._prompt_guard_stop_decision(
                        f"prompt_budget_exceeded: prompt_tokens={compaction.after_tokens or prompt_tokens} "
                        f"> target={target_initial} (source={count_source})",
                        observation,
                    )
                    self._emit_stop_decision(stop_decision, observation, self.budget.steps_used + 1)
                    return "budget_exhausted", stop_decision.reason

            observation = self._build_observation(
                prompt_tokens=prompt_tokens,
                count_source=count_source,
                time_budget_enabled=time_budget_enabled,
            )
            decide_fn = getattr(self.policy, "decide", None)
            if callable(decide_fn):
                decision = decide_fn(observation)
            else:
                decision = Decision(
                    action="generate",
                    mode="direct",
                    reason=f"policy:{getattr(self.policy, 'name', 'custom')}",
                    max_tokens=int(options.get("max_tokens", 2048)),
                    count_source=count_source,
                    observation_class="not_applicable",
                )

            # 二次校验：按策略最终 max_tokens 重新确认窗口预算；必要时再裁剪并重新决策
            if decision.action == "generate" and guard_enabled:
                for _guard_attempt in range(3):
                    target_final = self._prompt_target_tokens(decision.max_tokens)
                    fits = (
                        target_final > 0
                        and prompt_tokens <= target_final
                        and (self.max_cache_len <= 0
                             or prompt_tokens + decision.max_tokens + self.prompt_safety_margin <= self.max_cache_len)
                    )
                    if fits:
                        break
                    if target_final <= 0:
                        self.prompt_guard_stops += 1
                        stop_decision = self._prompt_guard_stop_decision(
                            f"prompt_budget_too_small: target={target_final} (max_tokens={decision.max_tokens})",
                            observation, decision,
                        )
                        self._emit_stop_decision(stop_decision, observation, self.budget.steps_used + 1)
                        return "budget_exhausted", stop_decision.reason
                    compaction = self._compact_request_messages(
                        base_messages, tail_messages, tools, target_final, count_source
                    )
                    if not compaction.feasible:
                        self.prompt_guard_stops += 1
                        stop_decision = self._prompt_guard_stop_decision(
                            f"prompt_budget_exceeded: prompt_tokens={compaction.after_tokens} "
                            f"> target={target_final} (source={count_source})",
                            observation, decision,
                        )
                        self._emit_stop_decision(stop_decision, observation, self.budget.steps_used + 1)
                        return "budget_exhausted", stop_decision.reason
                    messages = compaction.messages
                    prompt_tokens = compaction.after_tokens
                    self.last_prompt_tokens = prompt_tokens
                    observation = self._build_observation(
                        prompt_tokens=prompt_tokens, count_source=count_source,
                        time_budget_enabled=time_budget_enabled,
                    )
                    decision = decide_fn(observation) if callable(decide_fn) else decision
                    if decision.action != "generate":
                        break
                if decision.action == "generate":
                    target_final = self._prompt_target_tokens(decision.max_tokens)
                    fits = (
                        target_final > 0
                        and prompt_tokens <= target_final
                        and (self.max_cache_len <= 0
                             or prompt_tokens + decision.max_tokens + self.prompt_safety_margin <= self.max_cache_len)
                    )
                    if not fits:
                        self.prompt_guard_stops += 1
                        stop_decision = self._prompt_guard_stop_decision(
                            f"prompt_budget_exceeded: prompt_tokens={prompt_tokens} "
                            f"> target={target_final} (source={count_source})",
                            observation, decision,
                        )
                        self._emit_stop_decision(stop_decision, observation, self.budget.steps_used + 1)
                        return "budget_exhausted", stop_decision.reason

            if decision.action != "generate":
                self._emit_stop_decision(decision, observation, self.budget.steps_used + 1)
                return "budget_exhausted", decision.reason

            self.recipe_decision_count += 1
            if decision.limits.get("clamped"):
                self.recipe_clamp_count += 1

            options["max_tokens"] = int(decision.max_tokens)
            if decision.thinking_requested is not None:
                options["chat_template_kwargs"] = {"enable_thinking": bool(decision.thinking_requested)}
            if decision.intervention:
                self.recipe_interventions += 1
            if decision.count_source:
                self.recipe_last_count_source = decision.count_source
            commit_fn = getattr(self.policy, "commit_request", None)
            if callable(commit_fn) and commit_fn(decision):
                self.recipe_reflections += 1

            try:
                response = self.llm.generate(messages, **options)
                consecutive_llm_errors = 0
            except Exception as exc:  # noqa: BLE001 - 模型异常需要重试/恢复
                consecutive_llm_errors += 1
                self.logger.error("LLM call failed (%d/%d): %s", consecutive_llm_errors, max_llm_errors, exc)
                record = self._recipe_record(
                    decision, observation, step=self.budget.steps_used + 1,
                    extra={"finish_reason": "error", "usage": {}, "usage_source": "missing",
                           "latency_ms": 0.0, "error": str(exc)},
                )
                self._emit_recipe_record(record)
                self._trajectory({"type": "llm_error", "step": self.budget.steps_used + 1, "error": str(exc)})
                self.budget.record_step()
                if consecutive_llm_errors >= max_llm_errors:
                    self.stop_reason = f"llm_error: {exc}"
                    return "error", f"llm_error: {exc}"
                continue

            usage, usage_source = self._normalize_usage(response.usage)
            if usage_source == "missing":
                self.recipe_usage_missing += 1
            self.budget.record_step(usage if usage else None)
            self.llm_calls += 1
            self.llm_latency_ms += response.latency_ms
            self.request_latencies_ms.append(float(response.latency_ms or 0.0))
            timings = dict(getattr(response, "timings", {}) or {})
            self.request_timings.append(timings)
            if timings:
                self.logger.info(
                    "INFERENCE TIMING measurement=%s e2e_ms=%s ttft_ms=%s tpot_ms=%s itl_ms=%s decode_tps=%s output_tps=%s",
                    timings.get("measurement"), timings.get("e2e_latency_ms"), timings.get("ttft_ms"),
                    timings.get("tpot_ms"), timings.get("itl_ms_mean"),
                    timings.get("decode_tokens_per_s"), timings.get("output_tokens_per_s"),
                )
            attempts = int(getattr(response, "attempts", 1) or 1)
            self.recipe_http_retries += max(0, attempts - 1)
            self.last_finish_reason = str(response.finish_reason or "")
            truncated = self.last_finish_reason in ("length", "max_tokens", "max_length")

            raw_tool_calls = list(response.tool_calls)
            tool_calls = list(raw_tool_calls)
            if not raw_tool_calls and not truncated:
                # 先检查结束原因再进入文本协议兜底；达到长度上限时不解析残缺文本
                tool_calls = [{"name": c.name, "arguments": c.arguments} for c in parse_tool_calls(response.content)]
            elif truncated and not raw_tool_calls:
                tool_calls = []
            if truncated:
                self.recipe_truncations += 1

            # 原生协议回填要求每个 assistant tool_call 都有匹配 id 与对应的 role:"tool" 结果
            use_native = (
                self.native_tool_calls
                and bool(tool_calls)
                and all(isinstance(c.get("id"), str) and c.get("id") for c in tool_calls)
            )

            self.logger.info(
                "STEP %s | state=%s | llm_calls=%s | tokens=%s | latency=%.1fms | tool_calls=%s",
                self.budget.steps_used, self.state.value, self.llm_calls,
                usage.get("total_tokens", 0), response.latency_ms,
                [c["name"] for c in tool_calls] or "none",
            )
            if response.content.strip():
                self.logger.info("MODEL: %s", truncate_text(response.content.strip(), 600).replace("\n", " "))
            recipe_record = self._recipe_record(
                decision, observation, step=self.budget.steps_used,
                extra={
                    "finish_reason": response.finish_reason,
                    "usage": usage,
                    "usage_source": usage_source,
                    "latency_ms": round(response.latency_ms, 3),
                    "http_attempts": attempts,
                },
            )
            self._write_recipe(recipe_record)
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
                    "usage_source": usage_source,
                    "latency_ms": round(response.latency_ms, 3),
                    "timings": timings,
                    "recipe": recipe_record,
                }
            )

            server_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            server_completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            effective_prompt_tokens = server_prompt_tokens or int(observation.prompt_tokens)
            input_context_rejected = (
                truncated
                and not tool_calls
                and not (response.content or "").strip()
                and (usage_source == "missing" or server_completion_tokens == 0)
                and self.max_cache_len > 0
                and effective_prompt_tokens >= self.max_cache_len
            )
            if input_context_rejected:
                reason = (
                    f"input_context_exceeded_by_server: prompt_tokens={effective_prompt_tokens} "
                    f">= max_cache_len={self.max_cache_len} "
                    f"(content empty, finish_reason={response.finish_reason})"
                )
                self.logger.error("CONTEXT REJECTED %s", reason)
                self.context_rejections += 1
                self.prompt_guard_stops += 1
                stop_decision = Decision(
                    action="stop_context",
                    mode=decision.mode,
                    reason=reason,
                    max_tokens=0,
                    thinking_requested=None,
                    intervention=False,
                    event_key=decision.event_key,
                    limits={
                        **decision.limits,
                        "prompt_tokens": int(observation.prompt_tokens),
                        "server_prompt_tokens": server_prompt_tokens,
                        "max_cache_len": self.max_cache_len,
                        "count_source": observation.count_source,
                        "guard": "server_context_length",
                    },
                    count_source=observation.count_source,
                    observation_class="context_rejected",
                )
                self._emit_stop_decision(
                    stop_decision, observation, self.budget.steps_used,
                    extra_usage=usage, usage_source=usage_source,
                    latency_ms=round(response.latency_ms, 3), finish_reason="context_rejected",
                )
                return "budget_exhausted", reason

            if not tool_calls:
                self.memory.add_assistant(response.content)
                if truncated:
                    observation_text = (
                        f"Error: model output reached max_tokens (finish_reason={response.finish_reason}) "
                        "before a complete tool call. Shorten the response or split the edit into smaller steps."
                    )
                else:
                    obs_key = "no_tool_call_observation_native" if self.native_tool_calls else "no_tool_call_observation"
                    observation_text = self.prompts.get(obs_key) or self.prompts["no_tool_call_observation"]
                self.memory.add_observation(observation_text)
                self.logger.warning("No complete tool call in model response; asked model to retry.")
                self._trajectory({"type": "observation", "step": self.budget.steps_used, "content": observation_text})
                self.memory.compress()
                if ctx.finished:
                    break
                continue

            if use_native:
                self.memory.add_assistant_tool_calls(
                    response.content,
                    [self._raw_assistant_tool_call(call) for call in tool_calls],
                )
                executed_edits: set[str] = set()
                for index, call in enumerate(tool_calls):
                    skip_observation: str | None = None
                    call_name = str(call.get("name", ""))
                    parsed_args, parse_error, missing_required = self._check_call_arguments(call)
                    if index >= self.max_tool_calls_per_step or ctx.finished:
                        skip_observation = self.prompts.get(
                            "skipped_tool_call_observation",
                            "Tool call skipped: maximum tool calls per step reached or task already finished.",
                        )
                    elif truncated and (parse_error or missing_required):
                        detail = parse_error or f"missing required argument(s): {', '.join(missing_required)}"
                        skip_observation = (
                            "[tool failed]\nERROR: model output was truncated "
                            f"(finish_reason={response.finish_reason}) and tool call arguments are incomplete: "
                            f"{detail}. Shorten or split the next edit."
                        )
                    elif call_name in EDIT_TOOLS and parsed_args is not None:
                        signature = call_name + ":" + json.dumps(parsed_args, ensure_ascii=False, sort_keys=True)
                        if signature in executed_edits:
                            skip_observation = (
                                "[tool failed]\nERROR: duplicate edit call in the same response was skipped "
                                "to avoid repeating an already applied write."
                            )
                    if skip_observation is not None:
                        observation_text = skip_observation
                        self.logger.info("TOOL %s skipped: %s", call_name, skip_observation.replace("\n", " "))
                        self._trajectory({
                            "type": "tool",
                            "step": self.budget.steps_used,
                            "name": call_name,
                            "arguments": call.get("arguments"),
                            "ok": False,
                            "error": skip_observation,
                            "state": self.state.value,
                        })
                    else:
                        observation_text = self._handle_tool_call(call)
                        if call_name in EDIT_TOOLS and observation_text.startswith("[tool ok]"):
                            if parsed_args is not None:
                                executed_edits.add(call_name + ":" + json.dumps(parsed_args, ensure_ascii=False, sort_keys=True))
                    self.memory.add_tool_result(str(call["id"]), call_name, observation_text)
            else:
                self.memory.add_assistant(response.content or json.dumps(tool_calls, ensure_ascii=False))
                executed_edits_text: set[str] = set()
                for call in tool_calls[: self.max_tool_calls_per_step]:
                    skip_observation = None
                    call_name = str(call.get("name", ""))
                    parsed_args, parse_error, missing_required = self._check_call_arguments(call)
                    if truncated and (parse_error or missing_required):
                        detail = parse_error or f"missing required argument(s): {', '.join(missing_required)}"
                        skip_observation = (
                            "[tool failed]\nERROR: model output was truncated "
                            f"(finish_reason={response.finish_reason}) and tool call arguments are incomplete: "
                            f"{detail}. Shorten or split the next edit."
                        )
                    elif call_name in EDIT_TOOLS and parsed_args is not None:
                        signature = call_name + ":" + json.dumps(parsed_args, ensure_ascii=False, sort_keys=True)
                        if signature in executed_edits_text:
                            skip_observation = (
                                "[tool failed]\nERROR: duplicate edit call in the same response was skipped "
                                "to avoid repeating an already applied write."
                            )
                    if skip_observation is not None:
                        observation_text = skip_observation
                        self._trajectory({
                            "type": "tool",
                            "step": self.budget.steps_used,
                            "name": call_name,
                            "arguments": call.get("arguments"),
                            "ok": False,
                            "error": skip_observation,
                            "state": self.state.value,
                        })
                    else:
                        observation_text = self._handle_tool_call(call)
                        if call_name in EDIT_TOOLS and observation_text.startswith("[tool ok]") and parsed_args is not None:
                            executed_edits_text.add(call_name + ":" + json.dumps(parsed_args, ensure_ascii=False, sort_keys=True))
                    self.memory.add_observation(observation_text)
                    if ctx.finished:
                        break

            self.memory.compress()
            if ctx.finished:
                break

        status = ctx.finish_status or "success"
        return status, "finish_tool"

    def _check_call_arguments(self, call: dict) -> tuple[dict | None, str, list[str]]:
        """解析并检查一次工具调用的参数，返回 (args, parse_error, missing_required)。"""
        raw_arguments = call.get("arguments", {})
        if raw_arguments is None:
            raw_arguments = {}
        if isinstance(raw_arguments, str):
            try:
                raw_arguments = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                return None, f"invalid tool arguments JSON: {exc}", []
        if not isinstance(raw_arguments, dict):
            return None, "tool arguments must be a JSON object", []
        name = str(call.get("name", ""))
        missing: list[str] = []
        for schema in self.executor.schemas():
            if schema.get("name") == name:
                required = (schema.get("parameters") or {}).get("required") or []
                missing = [key for key in required if key not in raw_arguments or raw_arguments.get(key) is None]
                break
        return raw_arguments, "", missing

    def _change_state(self, name: str, arguments: dict) -> str | None:
        """记录编辑目标的内容状态，用于判断工具是否真的改变了仓库内容。"""
        if name == "rollback":
            return self._worktree_fingerprint()
        path_arg = arguments.get("path")
        if not isinstance(path_arg, str) or not path_arg.strip():
            return None
        try:
            root = self.repo_path.resolve()
            target = (root / path_arg).resolve()
            if target != root and root not in target.parents:
                return None
            if target.is_file():
                return hashlib.sha256(target.read_bytes()).hexdigest()
            return "<missing>"
        except OSError:
            return None

    def _worktree_fingerprint(self) -> str | None:
        try:
            ignored = set(self.executor.ctx.config.get("ignored_dirs") or []) | {
                ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".venv", "venv",
                "node_modules", "dist", "build",
            }
            digest = hashlib.sha256()
            for path in sorted(self.repo_path.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(self.repo_path)
                if any(part in ignored for part in rel.parts):
                    continue
                digest.update(rel.as_posix().encode("utf-8"))
                digest.update(path.read_bytes())
            return digest.hexdigest()
        except OSError:
            return None

    def _handle_tool_call(self, call: dict) -> str:
        """执行单个工具调用并返回反馈给模型的观测文本（由调用方写入记忆）。"""
        name = str(call.get("name", ""))
        arguments_raw = call.get("arguments", {})
        arguments, parse_error, _missing = self._check_call_arguments(call)
        if parse_error or arguments is None:
            error_text = parse_error or "invalid tool arguments"
            self.logger.warning("TOOL %s arguments invalid: %s", name, error_text)
            self._trajectory({
                "type": "tool", "step": self.budget.steps_used, "name": name,
                "arguments": arguments_raw, "ok": False, "error": error_text,
                "state": self.state.value,
            })
            return (
                f"[tool failed]\nERROR: {error_text}. The tool was not executed so the repository is unchanged; "
                "shorten or split the next edit."
            )
        ctx = self.executor.ctx
        signature = f"{name}:{json.dumps(arguments, ensure_ascii=False, sort_keys=True)[:200]}"
        self.repeated_actions[signature] += 1
        if self.repeated_actions[signature] >= 3:
            self.logger.warning("Repeated identical action detected (x%d): %s", self.repeated_actions[signature], signature[:120])

        if name not in self.executor.tool_names:
            result_error = self.prompts["unknown_tool_observation"].format(
                name=name, available=", ".join(self.executor.tool_names)
            )
            self._remember_action(name, arguments, False, "unknown tool")
            self.logger.warning("Unknown tool requested: %s", name)
            self._trajectory({"type": "tool", "step": self.budget.steps_used, "name": name, "arguments": arguments,
                              "ok": False, "error": "unknown tool"})
            return result_error

        track_change = name in EDIT_TOOLS or name == "rollback"
        before_state = self._change_state(name, arguments) if track_change else None
        result = self.executor.execute(name, arguments)
        self.tool_counts[name] += 1
        observation = result.render()
        observation = truncate_text(observation, self.max_tool_output_chars, keep_tail=True)

        if track_change and result.ok:
            after_state = self._change_state(name, arguments)
            if before_state is not None and after_state is not None and after_state != before_state:
                self.edit_revision += 1
                self.logger.info("EDIT REVISION -> %d (%s)", self.edit_revision, name)

        if name in EDIT_TOOLS and result.ok:
            self.edit_log.append({"step": self.budget.steps_used, "action": _EDIT_ACTIONS[name], **result.metadata})
            self.logger.info("CODE CHANGE: %s %s", _EDIT_ACTIONS[name], result.metadata.get("path", arguments.get("path", "?")))
            if hasattr(self.memory, "record_edit"):
                self.memory.record_edit(
                    str(result.metadata.get("path", arguments.get("path", ""))),
                    _EDIT_ACTIONS[name],
                )
        if name == "run_command":
            meta = result.metadata
            command = str(meta.get("command", arguments.get("command", "")))
            self.test_report.record(
                command=command,
                returncode=meta.get("returncode"),
                ok=result.ok,
                duration_ms=result.duration_ms,
                stdout=str(meta.get("stdout", "")),
                stderr=str(meta.get("stderr", "")),
                timed_out=bool(meta.get("timed_out", False)),
            )
            # 回归对比：记录首次编辑前的命令基线，编辑后同一命令由通过变为失败时提示模型。
            if self.edit_revision == 0:
                self.regression_tracker.record_baseline(command, result.ok)
            elif command in self.regression_tracker.baseline:
                self.regression_tracker.record_latest(command, result.ok)
                if (
                    not result.ok
                    and command in self.regression_tracker.regressions()
                    and command not in self._regression_warned
                ):
                    self._regression_warned.add(command)
                    note = (
                        "\n[regression] This command passed before the edits but now fails. "
                        "Check that existing behavior and interfaces were not broken."
                    )
                    observation += note
                    self.logger.warning("REGRESSION DETECTED: %s", command)
                    self._trajectory({
                        "type": "regression",
                        "step": self.budget.steps_used,
                        "command": command,
                    })
            observe_fn = getattr(self.policy, "observe_test", None)
            try:
                if callable(observe_fn):
                    evidence_summary = observe_fn(
                        command=str(meta.get("command", arguments.get("command", ""))),
                        cwd=str(arguments.get("cwd", ".") or "."),
                        stdout=str(meta.get("stdout", "") or ""),
                        stderr=str(meta.get("stderr", "") or ""),
                        returncode=meta.get("returncode"),
                        timed_out=bool(meta.get("timed_out", False)),
                        output_truncated=bool(meta.get("output_truncated", False)) or "[truncated]" in observation,
                        edit_revision=self.edit_revision,
                        stage=self.state.value,
                    )
                else:
                    # baseline / stage_aware 也需要最近测试证据用于长程任务防循环与摘要
                    parsed = parse_unittest_evidence(
                        command=str(meta.get("command", arguments.get("command", ""))),
                        cwd=str(arguments.get("cwd", ".") or "."),
                        stdout=str(meta.get("stdout", "") or ""),
                        stderr=str(meta.get("stderr", "") or ""),
                        returncode=meta.get("returncode"),
                        timed_out=bool(meta.get("timed_out", False)),
                        output_truncated=bool(meta.get("output_truncated", False)) or "[truncated]" in observation,
                    )
                    if parsed.evidence_complete:
                        classification = "success" if not parsed.failed_cases else "failure"
                    else:
                        classification = "unknown"
                    evidence_summary = {
                        "classification": classification,
                        "evidence_complete": parsed.evidence_complete,
                        "error_kind": parsed.error_kind,
                        "test_scope": parsed.scope,
                        "collected_cases": parsed.collected_cases,
                        "failed_cases": parsed.failed_cases,
                        "fingerprint": parsed.fingerprint,
                        "event_key": "",
                        "summary": parsed.summary,
                    }
            except Exception as exc:  # noqa: BLE001 - 证据解析失败不影响主流程
                self.logger.warning("Failed to extract test evidence: %s", exc)
                evidence_summary = {"classification": "unknown", "evidence_complete": False,
                                    "error_kind": f"parser_error:{type(exc).__name__}", "test_scope": "",
                                    "collected_cases": (), "failed_cases": (), "fingerprint": "", "event_key": ""}
            self.last_test_evidence = evidence_summary
            self.last_observation_class = str(evidence_summary.get("classification", "unknown"))
            if self.last_observation_class == "success":
                self.test_success_revision = self.edit_revision
            self.logger.info(
                "TEST EVIDENCE classification=%s complete=%s failed=%s fingerprint=%s scope=%s error_kind=%s",
                evidence_summary.get("classification"), evidence_summary.get("evidence_complete"),
                list(evidence_summary.get("failed_cases", ())), evidence_summary.get("fingerprint", ""),
                evidence_summary.get("test_scope", ""), evidence_summary.get("error_kind", ""),
            )
            self._trajectory({
                "type": "test_evidence",
                "step": self.budget.steps_used,
                "stage": self.state.value,
                **evidence_summary,
            })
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

        self._remember_action(name, arguments, result.ok, result.error if not result.ok else "")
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
    token_counter=None,
    run_kind: str | None = None,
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
    memory_kwargs = dict(
        max_history_messages=int(context_section.get("max_history_messages", 40)),
        max_observation_chars=int(context_section.get("max_observation_chars", 6000)),
    )
    memory_mode = str(os.environ.get("AGENT_MEMORY_MODE") or context_section.get("memory_mode", "hierarchical")).strip().lower()
    if memory_mode == "hierarchical":
        memory = HierarchicalMemory(
            **memory_kwargs,
            summary_max_chars=int(context_section.get("summary_max_chars", 1200)),
            summary_top_k=int(context_section.get("summary_top_k", 5)),
            max_context_chars=int(context_section.get("max_context_chars", 48000)),
        )
    else:
        memory = ExecutionMemory(**memory_kwargs)
    llm = build_llm_client(model_cfg, backend_override=backend_override, mock_script=mock_script)
    if token_counter is None:
        token_counter = build_prompt_tokenizer(agent_cfg, model_cfg)
    policy = build_policy(agent_cfg, model_cfg, token_counter=token_counter)
    if run_kind is None:
        env_kind = os.environ.get("AGENT_RUN_KIND")
        if env_kind:
            run_kind = env_kind.strip().lower()
        elif getattr(llm, "backend_name", "") == "mock":
            run_kind = "offline_fixture"
        else:
            run_kind = "infinilm_dev"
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
        run_kind=run_kind,
        token_counter=token_counter,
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
