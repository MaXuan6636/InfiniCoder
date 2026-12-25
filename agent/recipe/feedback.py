"""反馈驱动的自适应推理策略（成员 C，feedback_v1）。

本模块只处理结构化输入，不读取文件、不调用模型、不执行工具。
包含三部分：
  1. 测试证据解析：从 Python unittest verbose 输出中提取测试范围、收集用例、
     失败用例与主错误指纹；证据不完整时一律标记为 unknown；
  2. 联合预算：按阶段目标、单轮上限、上下文容量与任务剩余额度计算本轮输出上限；
  3. 停滞事件识别：两次可比测试之间完成过修改且失败集合与主指纹相同，
     为同一事件最多生成一次反思干预。

策略私有字段（stage / reason / event_key / limits 等）不会由客户端透传到 HTTP 请求。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

REFLECTION_PROMPT = (
    "同一测试在修改后仍以相同方式失败。请检查原假设，选择一个能区分原因的最小验证操作，"
    "再决定是否继续修改。"
)

STATUS_VALUES = ("ok", "FAIL", "ERROR", "expected failure", "unexpected success")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_NOISE_RE = re.compile(r"0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?\b")
_CASE_RE = re.compile(
    r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s+\((?P<qual>[^)]+)\)"
    r"(?:\s+\.\.\.\s*(?P<status>.*))?\s*$"
)
_FAIL_HEADER_RE = re.compile(r"^(?P<kind>FAIL|ERROR):\s+(?P<name>\S+)\s+\((?P<qual>[^)]+)\)\s*$")
_RAN_RE = re.compile(r"^Ran\s+(?P<n>\d+)\s+tests?\s+in\s+", re.MULTILINE)
_FAILED_COUNTS_RE = re.compile(r"^FAILED\s*\((?P<body>[^)]*)\)", re.MULTILINE)
_TRUNCATION_MARKERS = ("...[truncated]...", " [truncated", "... [truncated")


@dataclass(frozen=True)
class Observation:
    """一次请求前主控提供给策略的结构化状态。"""

    stage: str = "init"
    last_finish_reason: str = ""
    edit_revision: int = 0
    test_scope: str = ""
    collected_cases: tuple[str, ...] = ()
    failed_cases: tuple[str, ...] = ()
    fingerprint: str = ""
    evidence_complete: bool = False
    remaining_tokens: int = 0
    remaining_seconds: float = 0.0
    prompt_tokens: int = 0
    count_source: str = "estimated_bytes"
    context_limit: int = 0
    output_limit: int = 0
    reserve_tokens: int = 0
    safety_margin: int = 0
    min_output_tokens: int = 0
    target_tokens: int = 0
    failure_count: int = 0
    token_budget_enabled: bool = True
    time_budget_enabled: bool = True
    observe_mode: bool = False


@dataclass
class Decision:
    """策略对下一轮请求的决策。action=generate 时才允许调用模型。"""

    action: str = "generate"  # generate / stop_budget / stop_context
    mode: str = "direct"      # direct / analyze / reflect
    reason: str = ""
    max_tokens: int = 0
    thinking_requested: bool | None = None
    intervention: bool = False
    event_key: str = ""
    limits: dict[str, Any] = field(default_factory=dict)
    count_source: str = "estimated_bytes"
    observation_class: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "mode": self.mode,
            "reason": self.reason,
            "max_tokens": self.max_tokens,
            "thinking_requested": self.thinking_requested,
            "intervention": self.intervention,
            "event_key": self.event_key,
            "limits": dict(self.limits),
            "count_source": self.count_source,
            "observation_class": self.observation_class,
        }


@dataclass
class TestEvidence:
    command: str = ""
    cwd: str = "."
    scope: str = ""
    collected_cases: tuple[str, ...] = ()
    failed_cases: tuple[str, ...] = ()
    fingerprint: str = ""
    evidence_complete: bool = False
    error_kind: str = ""
    summary: str = ""


def _normalize_for_fingerprint(text: str) -> str:
    text = _ANSI_RE.sub("", text or "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    normalized = "\n".join(_NOISE_RE.sub("#", line) for line in lines)
    return normalized


def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12] if text else ""


def _make_scope(command: str, cwd: str, collected_cases: tuple[str, ...]) -> str:
    key = "|".join([
        str(cwd or ".").replace("\\", "/").strip() or ".",
        re.sub(r"\s+", " ", str(command or "").strip()),
        ",".join(sorted(collected_cases)),
    ])
    return _hash_text(key)


def make_event_key(scope: str, failed_cases: tuple[str, ...] | list[str], fingerprint: str) -> str:
    key = "||".join([str(scope or ""), ",".join(sorted(failed_cases)), str(fingerprint or "")])
    return _hash_text(key)


def _parse_case_lines(text: str) -> tuple[dict[str, str], list[str]]:
    """解析 verbose 测试状态行，返回 (qual -> status, 输出中的失败块起始位置)。"""
    lines = text.splitlines()
    statuses: dict[str, str] = {}
    pending: tuple[str, str] | None = None  # (qual, name)
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        match = _CASE_RE.match(line)
        if match:
            qual = match.group("qual").strip()
            rest = (match.group("status") or "").strip()
            if rest:
                low = rest.lower()
                if low.startswith("ok") or low.startswith("fail") or low.startswith("error") or low.startswith("skipped") or "expected failure" in low or "unexpected success" in low:
                    statuses[qual] = _canonical_status(rest)
                    pending = None
                    continue
            pending = (qual, match.group("name"))
            continue
        if pending:
            low = line.lower()
            if low.startswith(("ok", "fail", "error", "skipped", "expected failure", "unexpected success")):
                statuses[pending[0]] = _canonical_status(line)
                pending = None
                continue
            # 测试自带 docstring 或打印输出后，状态可能出现在同一行末尾的 "... status"
            tail = re.search(r"\.\.\.\s*(ok\b|fail\b|error\b|skipped\b.*|expected failure\b.*|unexpected success\b.*)$", line, re.IGNORECASE)
            if tail:
                statuses[pending[0]] = _canonical_status(tail.group(1))
                pending = None
                continue
            # 测试自身打印的输出：继续等待状态行
            if len(line) < 400:
                continue
    return statuses, []


def _canonical_status(status: str) -> str:
    low = status.strip().lower()
    if low.startswith("ok"):
        return "ok"
    if low.startswith("fail"):
        return "FAIL"
    if low.startswith("error"):
        return "ERROR"
    if low.startswith("skipped"):
        return "skipped"
    if "expected failure" in low:
        return "expected failure"
    if "unexpected success" in low:
        return "unexpected success"
    return status.strip()


def _parse_failure_blocks(text: str) -> dict[str, list[str]]:
    """提取每个失败/错误用例块中的错误行。"""
    lines = text.splitlines()
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    for raw in lines:
        line = _ANSI_RE.sub("", raw)
        stripped = line.strip()
        header = _FAIL_HEADER_RE.match(stripped)
        if header:
            current = header.group("qual").strip()
            blocks.setdefault(current, [])
            continue
        if current is None:
            continue
        if stripped.startswith("Ran ") or stripped.startswith("FAILED (") or stripped.startswith("OK"):
            current = None
            continue
        if stripped.startswith("===="):
            # 分隔线：可能是下一个失败块前，也可能是结果摘要
            current = None
            continue
        if not stripped:
            continue
        # 跳过分隔线与 unittest 头部信息
        if stripped.startswith("---") or stripped.startswith("Traceback") or stripped.startswith("File "):
            continue
        if any(hint in stripped for hint in ("Error", "Exception", "assert", "AssertionError", "FAILED")):
            blocks[current].append(stripped)
    # 没有任何明显错误行时，保留该块最后一行非空文本
    for key, error_lines in list(blocks.items()):
        if not error_lines:
            fallback: list[str] = []
            capture = False
            for raw in lines:
                stripped = _ANSI_RE.sub("", raw).strip()
                header = _FAIL_HEADER_RE.match(stripped)
                if header:
                    capture = header.group("qual").strip() == key
                    continue
                if capture:
                    if stripped.startswith(("Ran ", "FAILED (", "OK", "====", "FAIL:", "ERROR:")):
                        break
                    if stripped and not stripped.startswith("---") and not stripped.startswith("Traceback") and not stripped.startswith("File "):
                        fallback.append(stripped)
            blocks[key] = fallback[-1:] if fallback else []
    return blocks


def parse_unittest_evidence(
    *,
    command: str,
    cwd: str = ".",
    stdout: str = "",
    stderr: str = "",
    returncode: int | None = None,
    timed_out: bool = False,
    output_truncated: bool = False,
) -> TestEvidence:
    """从一次 run_command 输出中提取可比较的 unittest 证据。

    只有同时具备逐用例状态/名称、完整摘要计数且无截断/超时/环境错误时，
    evidence_complete 才为 True；否则 error_kind 说明原因，调用方据此判为 unknown。
    """
    combined = _ANSI_RE.sub("", (stdout or "") + "\n" + (stderr or ""))
    statuses, _ = _parse_case_lines(combined)
    failure_blocks = _parse_failure_blocks(combined)
    collected = set(statuses) | set(failure_blocks)
    failed: set[str] = set()
    for qual, status in statuses.items():
        if status in ("FAIL", "ERROR", "unexpected success"):
            failed.add(qual)
    # 失败块可能没有对应状态行（例如输出格式差异）：只要块存在也计入失败集合
    for qual in failure_blocks:
        failed.add(qual)
    collected |= failed

    error_kind = ""
    if timed_out:
        error_kind = "timeout"
    elif output_truncated or any(marker in combined for marker in _TRUNCATION_MARKERS):
        error_kind = "output_truncated"
    elif "unittest.loader._FailedTest" in combined or "ImportError while loading test" in combined:
        error_kind = "collection_error"
    elif returncode is None:
        error_kind = "missing_exit_code"
    elif returncode not in (0, 1):
        error_kind = f"command_error_exit_{returncode}"
    elif not collected:
        error_kind = "no_test_cases"
    elif len(statuses) < len(collected) and not failure_blocks:
        error_kind = "missing_test_names"
    else:
        ran_match = _RAN_RE.search(combined)
        if not ran_match:
            error_kind = "missing_summary"
        elif int(ran_match.group("n")) != len(collected):
            error_kind = "summary_count_mismatch"
    if not error_kind:
        failed_counts = _FAILED_COUNTS_RE.search(combined)
        if failed_counts:
            body = failed_counts.group("body")
            total = 0
            for part in body.split(","):
                mo = re.search(r"(\w+)\s*=\s*(\d+)", part.strip())
                if mo and mo.group(1) in ("failures", "errors", "unexpected successes"):
                    total += int(mo.group(2))
            if total != len(failed):
                error_kind = "failure_count_mismatch"
        elif returncode == 1:
            error_kind = "summary_ok_but_nonzero_exit"
        elif returncode == 0 and failed:
            error_kind = "zero_exit_with_failures"
    if not error_kind and returncode == 1 and not failed:
        error_kind = "nonzero_exit_without_failed_cases"

    failed_sorted = tuple(sorted(failed))
    collected_sorted = tuple(sorted(collected))
    scope = _make_scope(command, cwd, collected_sorted)
    fingerprint = ""
    if failed_sorted:
        parts: list[str] = []
        for qual in failed_sorted:
            lines = failure_blocks.get(qual, [])
            parts.append(qual + "::" + _normalize_for_fingerprint("\n".join(lines)))
        fingerprint = _hash_text("\n".join(parts))

    return TestEvidence(
        command=command,
        cwd=str(cwd or "."),
        scope=scope,
        collected_cases=collected_sorted,
        failed_cases=failed_sorted,
        fingerprint=fingerprint,
        evidence_complete=not bool(error_kind),
        error_kind=error_kind,
        summary=f"cases={len(collected_sorted)} failed={len(failed_sorted)}",
    )


def estimate_prompt_tokens(messages: list[dict], tools: list[dict] | None = None) -> tuple[int, str]:
    """无 tokenizer 时的保守估算：紧凑 JSON UTF-8 字节数，显式标注 estimated_bytes。"""
    payload = json.dumps({"messages": messages, "tools": tools or []}, ensure_ascii=False, separators=(",", ":"))
    return len(payload.encode("utf-8")), "estimated_bytes"


def compute_joint_budget(
    *,
    target_tokens: int,
    output_limit: int,
    context_limit: int,
    prompt_tokens: int,
    remaining_tokens: int,
    reserve_tokens: int,
    safety_margin: int,
    min_output_tokens: int,
    token_budget_enabled: bool = True,
    count_source: str = "injected",
    enforce_estimated_budget: bool = False,
) -> tuple[str, int, str, dict[str, Any]]:
    """计算联合预算，返回 (action, max_tokens, reason, limits)。

    M = max(0, min(D, H, L - P - δ, R - P - V - δ))。
    预算项未启用（Token 总预算关闭 / 上下文上限<=0 / 输出上限<=0）时对应约束不参与。
    estimated_bytes 估算默认只进入显式标记的观测模式，仅执行阶段与单轮上限；
    注入真实计数器或 enforce_estimated_budget=True 时才强制窗口约束。
    """
    D = max(0, int(target_tokens))
    H = int(output_limit) if int(output_limit) > 0 else None
    L = int(context_limit) if int(context_limit) > 0 else None
    P = max(0, int(prompt_tokens))
    R = int(remaining_tokens)
    V = max(0, int(reserve_tokens))
    delta = max(0, int(safety_margin))
    min_out = max(0, int(min_output_tokens))

    context_room = (L - P - delta) if L is not None else None
    task_room = (R - P - V - delta) if token_budget_enabled else None
    observe_mode = (count_source == "estimated_bytes") and not enforce_estimated_budget

    limits: dict[str, Any] = {
        "target_tokens": D,
        "output_limit": H,
        "context_limit": L,
        "prompt_tokens": P,
        "remaining_tokens": R,
        "reserve_tokens": V,
        "safety_margin": delta,
        "min_output_tokens": min_out,
        "context_room": context_room,
        "task_room": task_room,
        "count_source": count_source,
        "window_enforced": not observe_mode,
        "observe_mode": observe_mode,
        "reserve_released": False,
        "reserve_note": "validation/finish reserve kept conservatively; no observable release condition",
        "clamped": False,
        "clamp_reason": "",
    }

    hard_candidates: list[tuple[str, int]] = [("target_tokens", D)]
    if H is not None:
        hard_candidates.append(("output_limit", H))
    if observe_mode:
        hard_name, hard_value = min(hard_candidates, key=lambda item: item[1])
        M = max(0, hard_value)
        if min_out > 0 and M < min_out:
            limits["computed_max_tokens"] = M
            limits["limiting_constraint"] = hard_name
            return "stop_budget", 0, f"insufficient_min_output_tokens: {hard_name}={M} < {min_out}", limits
        if M <= 0:
            limits["computed_max_tokens"] = M
            limits["limiting_constraint"] = hard_name
            return "stop_budget", 0, f"output_limit_too_small: {hard_name}={M}", limits
        limits["computed_max_tokens"] = M
        limits["limiting_constraint"] = hard_name
        limits["window_constraints_unenforced"] = {
            "context_room": context_room,
            "task_room": task_room,
            "note": "estimated_bytes observe mode: window constraints recorded but not enforced",
        }
        return "generate", M, "generate:estimated_bytes_observe_mode", limits

    candidates = list(hard_candidates)
    if context_room is not None:
        candidates.append(("context_room", context_room))
    if task_room is not None:
        candidates.append(("task_room", task_room))
    limiting_name, limiting_value = min(candidates, key=lambda item: item[1])
    M = max(0, limiting_value)
    limits["computed_max_tokens"] = M
    limits["limiting_constraint"] = limiting_name

    # 裁剪幅度：与阶段/单轮上限比较，便于统计
    baseline_limit = min(v for _, v in hard_candidates if v > 0) if any(v > 0 for _, v in hard_candidates) else 0
    if M < baseline_limit:
        limits["clamped"] = True
        limits["clamp_reason"] = f"{limiting_name} limited max_tokens from {baseline_limit} to {M}"

    if M <= 0:
        if limiting_name == "context_room":
            return "stop_context", 0, f"context_budget_exhausted: context_room={limiting_value}", limits
        return "stop_budget", 0, f"task_budget_exhausted: {limiting_name}={limiting_value}", limits
    if min_out > 0 and M < min_out:
        if limiting_name == "context_room":
            return "stop_context", 0, f"insufficient_min_output_tokens: context_room={M} < {min_out}", limits
        return "stop_budget", 0, f"insufficient_min_output_tokens: {limiting_name}={M} < {min_out}", limits
    return "generate", M, f"generate:budget_within_limits({limiting_name})", limits


@dataclass
class _TestRecord:
    scope: str
    stage: str
    edit_revision: int
    failed_cases: tuple[str, ...]
    collected_cases: tuple[str, ...]
    fingerprint: str
    event_key: str


def classify_observations(prev: _TestRecord | dict | None, curr: _TestRecord | dict) -> str:
    """比较两次同范围测试观测，返回 progress / regression / stalled / rerun / changed_failure / first_failure。"""
    if prev is None:
        return "first_failure"
    if isinstance(prev, dict):
        prev_failed = tuple(prev.get("failed_cases", ()))
        prev_fp = str(prev.get("fingerprint", ""))
        prev_rev = int(prev.get("edit_revision", 0))
    else:
        prev_failed = prev.failed_cases
        prev_fp = prev.fingerprint
        prev_rev = prev.edit_revision
    if isinstance(curr, dict):
        curr_failed = tuple(curr.get("failed_cases", ()))
        curr_fp = str(curr.get("fingerprint", ""))
        curr_rev = int(curr.get("edit_revision", 0))
    else:
        curr_failed = curr.failed_cases
        curr_fp = curr.fingerprint
        curr_rev = curr.edit_revision
    prev_set, curr_set = set(prev_failed), set(curr_failed)
    if curr_rev == prev_rev:
        return "rerun"
    if curr_set - prev_set:
        return "regression"
    if curr_set < prev_set and not (curr_set - prev_set):
        return "progress"
    if curr_set == prev_set and curr_fp == prev_fp:
        return "stalled"
    if curr_set == prev_set:
        return "changed_failure"
    return "changed_failure"


class FeedbackPolicy:
    """feedback_v1：联合预算 + 停滞测试反馈策略。"""

    name = "feedback_v1"

    def __init__(
        self,
        *,
        config: dict | None = None,
        stages: dict | None = None,
        default_max_tokens: int = 2048,
        default_temperature: float = 0.0,
        token_counter: Callable[[list[dict], list[dict]], int | tuple[int, str]] | None = None,
    ):
        cfg = dict(config or {})
        self.feedback_enabled = bool(cfg.get("feedback_enabled", True))
        raw_thinking = cfg.get("thinking_mode", "off")
        if isinstance(raw_thinking, bool):
            self.thinking_mode = "on" if raw_thinking else "off"
        else:
            self.thinking_mode = str(raw_thinking).strip().lower()
        if self.thinking_mode not in ("off", "on", "auto"):
            raise ValueError(
                f"invalid feedback_v1.thinking_mode: {raw_thinking!r} (expected quoted string 'off', 'on' or 'auto')"
            )
        self.context_limit = int(cfg.get("context_limit", 8192))
        self.output_limit = int(cfg.get("output_limit", 512))
        self.reserve_tokens = int(cfg.get("reserve_tokens", 1024))
        self.safety_margin = int(cfg.get("safety_margin", 64))
        self.min_output_tokens = int(cfg.get("min_output_tokens", 128))
        self.reserve_seconds = float(cfg.get("reserve_seconds", 30))
        self.max_reflections_per_task = int(cfg.get("max_reflections_per_task", 2))
        self.enforce_estimated_budget = bool(cfg.get("enforce_estimated_budget", False))
        self.stages = dict(stages or {})
        self.default_max_tokens = int(default_max_tokens)
        self.default_temperature = float(default_temperature)
        self.token_counter = token_counter
        self.reset()

    # ---------- 会话状态 ----------
    def reset(self) -> None:
        self.scope_history: dict[str, list[_TestRecord]] = {}
        self.pending_reflection: dict[str, Any] | None = None
        self.reflected_events: set[str] = set()
        self.reflections_used = 0
        self.last_classification = "none"
        self.last_signal_event_key = ""
        self.last_test_evidence: TestEvidence | None = None

    def observation_limits(self) -> dict[str, int]:
        return {
            "context_limit": self.context_limit,
            "output_limit": self.output_limit,
            "reserve_tokens": self.reserve_tokens,
            "safety_margin": self.safety_margin,
            "min_output_tokens": self.min_output_tokens,
        }

    def stage_target_tokens(self, stage: str) -> int:
        stage_cfg = self.stages.get(stage) or {}
        return int(stage_cfg.get("max_tokens", self.default_max_tokens))

    def stage_temperature(self, stage: str) -> float:
        stage_cfg = self.stages.get(stage) or {}
        return float(stage_cfg.get("temperature", self.default_temperature))

    # ---------- 兼容旧接口 ----------
    def build_options(
        self,
        *,
        stage: str,
        remaining_tokens: int = 0,
        failure_count: int = 0,
        remaining_time: float = 0.0,
    ) -> dict:
        return {
            "max_tokens": self.stage_target_tokens(stage),
            "temperature": self.stage_temperature(stage),
            "stage": stage,
        }

    # ---------- 测试观测记录 ----------
    def observe_test(
        self,
        *,
        command: str,
        cwd: str = ".",
        stdout: str = "",
        stderr: str = "",
        returncode: int | None = None,
        timed_out: bool = False,
        output_truncated: bool = False,
        edit_revision: int = 0,
        stage: str = "",
    ) -> dict[str, Any]:
        evidence = parse_unittest_evidence(
            command=command,
            cwd=cwd,
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            timed_out=timed_out,
            output_truncated=output_truncated,
        )
        self.last_test_evidence = evidence
        self.last_signal_event_key = ""
        scope = evidence.scope

        if not evidence.evidence_complete:
            # 未知证据（失败集合/摘要不可核实）保守地打断当前任务的连续比较
            self.scope_history.clear()
            self.pending_reflection = None
            self.last_classification = "unknown"
            return {
                "classification": "unknown",
                "evidence_complete": False,
                "error_kind": evidence.error_kind,
                "test_scope": scope,
                "collected_cases": evidence.collected_cases,
                "failed_cases": evidence.failed_cases,
                "fingerprint": evidence.fingerprint,
                "event_key": "",
                "summary": evidence.summary,
            }

        if not evidence.failed_cases:
            self.scope_history.pop(scope, None)
            if self.pending_reflection and self.pending_reflection.get("test_scope") == scope:
                self.pending_reflection = None
            self.last_classification = "success"
            return {
                "classification": "success",
                "evidence_complete": True,
                "error_kind": "",
                "test_scope": scope,
                "collected_cases": evidence.collected_cases,
                "failed_cases": (),
                "fingerprint": "",
                "event_key": "",
                "summary": evidence.summary,
            }

        record = _TestRecord(
            scope=scope,
            stage=stage,
            edit_revision=int(edit_revision),
            failed_cases=evidence.failed_cases,
            collected_cases=evidence.collected_cases,
            fingerprint=evidence.fingerprint,
            event_key=make_event_key(scope, evidence.failed_cases, evidence.fingerprint),
        )
        history = self.scope_history.get(scope, [])
        prev = history[-1] if history else None
        classification = classify_observations(prev, record)
        event_key = record.event_key

        if classification == "stalled":
            self.last_signal_event_key = event_key
            if self.feedback_enabled and event_key not in self.reflected_events:
                self.pending_reflection = {
                    "event_key": event_key,
                    "test_scope": scope,
                    "stage": stage,
                    "reason": "same_failure_after_edit",
                    "failed_cases": evidence.failed_cases,
                    "fingerprint": evidence.fingerprint,
                }
            elif event_key in self.reflected_events and self.pending_reflection:
                if self.pending_reflection.get("event_key") == event_key:
                    self.pending_reflection = None
        elif classification in ("progress", "regression"):
            if self.pending_reflection and self.pending_reflection.get("test_scope") == scope:
                self.pending_reflection = None
        # rerun / changed_failure 不新增反思机会；保留已有 pending（若有）

        history = (history + [record])[-2:]
        self.scope_history[scope] = history
        self.last_classification = classification
        return {
            "classification": classification,
            "evidence_complete": True,
            "error_kind": "",
            "test_scope": scope,
            "collected_cases": evidence.collected_cases,
            "failed_cases": evidence.failed_cases,
            "fingerprint": evidence.fingerprint,
            "event_key": event_key,
            "summary": evidence.summary,
        }

    # ---------- 反思干预 ----------
    def reflection_due(self, remaining_seconds: float, time_budget_enabled: bool = True) -> bool:
        if not self.feedback_enabled:
            return False
        pending = self.pending_reflection
        if not pending:
            return False
        if pending.get("event_key") in self.reflected_events:
            return False
        if self.reflections_used >= self.max_reflections_per_task:
            return False
        if time_budget_enabled and remaining_seconds < self.reserve_seconds:
            return False
        return True

    def commit_request(self, decision: Decision) -> bool:
        """仅在请求实际发出时登记反思事件；重复提交同一决策不会重复消耗。"""
        if decision.action != "generate" or not decision.intervention:
            return False
        key = decision.event_key
        if not key or key in self.reflected_events:
            return False
        self.reflected_events.add(key)
        self.reflections_used += 1
        if self.pending_reflection and self.pending_reflection.get("event_key") == key:
            self.pending_reflection = None
        return True

    # ---------- Token 计数 ----------
    def count_prompt_tokens(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[int, str]:
        if self.token_counter is not None:
            result = self.token_counter(messages, tools or [])
            if isinstance(result, tuple):
                return int(result[0]), str(result[1])
            return int(result), "injected"
        return estimate_prompt_tokens(messages, tools or [])

    # ---------- 决策 ----------
    def decide(self, observation: Observation) -> Decision:
        target = observation.target_tokens if observation.target_tokens > 0 else self.stage_target_tokens(observation.stage)
        reflect = self.reflection_due(observation.remaining_seconds, observation.time_budget_enabled)
        action, max_tokens, reason, limits = compute_joint_budget(
            target_tokens=target,
            output_limit=observation.output_limit if observation.output_limit > 0 else self.output_limit,
            context_limit=observation.context_limit if observation.context_limit > 0 else self.context_limit,
            prompt_tokens=observation.prompt_tokens,
            remaining_tokens=observation.remaining_tokens,
            reserve_tokens=observation.reserve_tokens if observation.reserve_tokens > 0 else self.reserve_tokens,
            safety_margin=observation.safety_margin if observation.safety_margin > 0 else self.safety_margin,
            min_output_tokens=observation.min_output_tokens if observation.min_output_tokens > 0 else self.min_output_tokens,
            token_budget_enabled=observation.token_budget_enabled,
            count_source=observation.count_source,
            enforce_estimated_budget=self.enforce_estimated_budget,
        )
        mode = "reflect" if reflect else "direct"
        intervention = bool(reflect and action == "generate")
        if intervention:
            reason = f"{reason};reflect:stalled_test"
        event_key = (
            self.pending_reflection.get("event_key", "")
            if reflect and self.pending_reflection
            else self.last_signal_event_key
        )
        if self.thinking_mode == "on":
            thinking_requested: bool | None = True
        elif self.thinking_mode == "off":
            thinking_requested = False
        else:  # auto (逐轮切换仅在实测协议兼容后启用；默认不声称已生效)
            thinking_requested = mode in ("analyze", "reflect")
        return Decision(
            action=action,
            mode=mode,
            reason=reason,
            max_tokens=max_tokens,
            thinking_requested=thinking_requested,
            intervention=intervention,
            event_key=event_key,
            limits=limits,
            count_source=observation.count_source,
            observation_class=self.last_classification,
        )
