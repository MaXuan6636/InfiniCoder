"""推理性能指标汇总工具（成员 C）。

定义并汇总流式/非流式推理请求的专业指标：
  - request latency（端到端请求延迟，ms）
  - TTFT（Time To First Token，首 token 延迟，ms）
  - TPOT（Time Per Output Token，输出每 token 平均耗时，ms/token）
  - ITL（Inter-Token Latency，流式分片间隔，ms，mean/p50/p95）
  - Decode throughput（解码阶段输出吞吐，tokens/s，不含首 token 等待）
  - Output throughput（端到端输出吞吐，tokens/s，全部请求延迟）
  - Prefill throughput（输入预填充吞吐，prompt tokens/s，按 TTFT 估算）

仅使用标准库；无样本的指标返回 None，不伪造数值。
"""

from __future__ import annotations

from typing import Any, Iterable

TIMING_FIELDS = (
    "ttft_ms",
    "tpot_ms",
    "itl_ms_mean",
    "itl_ms_p50",
    "itl_ms_p95",
    "e2e_latency_ms",
    "decode_window_ms",
    "decode_tokens_per_s",
    "output_tokens_per_s",
    "prefill_tokens_per_s",
    "stream_chunks",
)


def percentile(values: Iterable[float], p: float) -> float | None:
    """线性插值分位数（p 取 0–100）；空样本返回 None。"""
    ordered = sorted(float(v) for v in values if isinstance(v, (int, float)))
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    p = max(0.0, min(100.0, float(p)))
    position = (len(ordered) - 1) * p / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _round(value: float | None, digits: int = 3) -> float | None:
    return round(value, digits) if value is not None else None


def summarize_values(values: Iterable[float]) -> dict[str, Any] | None:
    numbers = [float(v) for v in values if isinstance(v, (int, float))]
    if not numbers:
        return None
    return {
        "count": len(numbers),
        "mean": _round(sum(numbers) / len(numbers)),
        "min": _round(min(numbers)),
        "max": _round(max(numbers)),
        "p50": _round(percentile(numbers, 50)),
        "p95": _round(percentile(numbers, 95)),
    }


def summarize_inference_metrics(
    timings: Iterable[dict[str, Any]] | None,
    latencies_ms: Iterable[float] | None = None,
) -> dict[str, Any]:
    """把逐请求 timings 汇总为可落盘的指标字典。"""
    items = [dict(t) for t in (timings or []) if isinstance(t, dict)]
    result: dict[str, Any] = {}
    for field in TIMING_FIELDS:
        values = [t.get(field) for t in items if isinstance(t.get(field), (int, float))]
        result[field] = summarize_values(values)
    latencies = [float(v) for v in (latencies_ms or []) if isinstance(v, (int, float))]
    result["request_latency_ms"] = summarize_values(latencies)
    result["streamed_calls"] = sum(1 for t in items if str(t.get("measurement", "")) == "stream")
    result["non_streaming_calls"] = sum(1 for t in items if str(t.get("measurement", "")) != "stream")
    result["stream_chunks_total"] = sum(
        int(t.get("stream_chunks") or 0) for t in items if isinstance(t.get("stream_chunks"), (int, float))
    )
    return result
