"""Prompt 预算裁剪（成员 C）。

长程多轮任务中，历史消息会持续增长；在调用推理服务前按精确 Token 预算裁剪
旧消息，始终保留 system 提示词、初始任务消息与末尾反馈提示，并避免留下孤立工具消息。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class CompactionResult:
    messages: list[dict]
    compacted: bool = False
    feasible: bool = True
    dropped_messages: int = 0
    before_tokens: int = 0
    after_tokens: int = 0
    kept_messages: int = 0
    summary_text: str = ""


def _strip_leading_tool_messages(messages: list[dict]) -> list[dict]:
    start = 0
    while start < len(messages) and messages[start].get("role") == "tool":
        start += 1
    return messages[start:]


def compact_messages_for_budget(
    base_messages: list[dict],
    tail_messages: list[dict] | None,
    count_fn: Callable[[list[dict]], int],
    target_tokens: int,
    *,
    state_summary: str = "",
) -> CompactionResult:
    """按 token 预算从头部裁剪 base_messages，保留 head（system + 初始任务）与末尾 tail。

    返回的 messages 包含 tail_messages；不可能满足预算时 feasible=False。
    """
    tail = list(tail_messages or [])
    if not base_messages:
        total = count_fn(tail)
        return CompactionResult(messages=tail, feasible=total <= target_tokens, before_tokens=total,
                                after_tokens=total, kept_messages=len(tail))
    head_count = min(2, len(base_messages))
    head = list(base_messages[:head_count])
    body = list(base_messages[head_count:])
    full = base_messages + tail
    before = count_fn(full)
    if before <= target_tokens:
        return CompactionResult(messages=full, before_tokens=before, after_tokens=before,
                                kept_messages=len(full), feasible=True)

    def candidate(start: int) -> tuple[list[dict], int, str]:
        tail_body = _strip_leading_tool_messages(body[start:])
        dropped = len(body) - len(tail_body)
        placeholder: list[dict] = []
        summary = ""
        if dropped > 0:
            summary = f"[context compacted] {dropped} earlier messages were omitted to fit the prompt token budget."
            if state_summary:
                summary += " " + state_summary
            placeholder = [{"role": "user", "content": summary}]
        return head + placeholder + tail_body, dropped, summary

    def evaluate(start: int) -> tuple[bool, int, list[dict], int, str]:
        candidate_base, dropped, summary = candidate(start)
        candidate_full = candidate_base + tail
        tokens = count_fn(candidate_full)
        return tokens <= target_tokens, tokens, candidate_full, dropped, summary

    ok, tokens, full_msgs, dropped, summary = evaluate(0)
    if ok:
        return CompactionResult(messages=full_msgs, before_tokens=before, after_tokens=tokens,
                                kept_messages=len(full_msgs), feasible=True)
    # 即使只保留 head 也无法满足预算 -> 不可行
    ok_end, tokens_end, full_end, dropped_end, summary_end = evaluate(len(body))
    if not ok_end:
        return CompactionResult(messages=full, feasible=False, before_tokens=before, after_tokens=tokens_end,
                                dropped_messages=0, kept_messages=0, summary_text=summary_end)
    lo, hi = 0, len(body)
    best = (tokens_end, full_end, dropped_end, summary_end)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        ok_mid, tokens_mid, full_mid, dropped_mid, summary_mid = evaluate(mid)
        if ok_mid:
            hi = mid
            best = (tokens_mid, full_mid, dropped_mid, summary_mid)
        else:
            lo = mid
    # 保证 hi 候选可行（考虑 placeholder 引起的轻微非单调）
    ok_hi, tokens_hi, full_hi, dropped_hi, summary_hi = evaluate(hi)
    if ok_hi:
        best = (tokens_hi, full_hi, dropped_hi, summary_hi)
    tokens_final, full_final, dropped_final, summary_final = best
    return CompactionResult(
        messages=full_final,
        compacted=True,
        feasible=True,
        dropped_messages=dropped_final,
        before_tokens=before,
        after_tokens=tokens_final,
        kept_messages=len(full_final),
        summary_text=summary_final,
    )
