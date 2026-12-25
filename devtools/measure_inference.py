#!/usr/bin/env python3
"""InfiniLM 推理性能测量工具（流式 SSE）。

测量并汇总与推理阶段直接相关的专业指标：
  - TTFT（Time To First Token，首 token 延迟）
  - TPOT（Time Per Output Token，每输出 token 平均耗时）
  - ITL（Inter-Token Latency，流式分片间隔，mean/p50/p95）
  - Decode throughput（解码阶段输出吞吐，tokens/s）
  - Output throughput（端到端输出吞吐，tokens/s）
  - Prefill throughput（输入预填充吞吐，prompt tokens/s）
  - E2E request latency（端到端请求延迟）

用法：
    python3 -m devtools.measure_inference --runs 5 --max-tokens 128 \
        --output-dir /tmp/infinicoder-inference-metrics
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agent.inference_metrics import summarize_inference_metrics  # noqa: E402
from agent.llm import InfiniLMClient  # noqa: E402

DEFAULT_PROMPTS = [
    ("short", "用一句话解释什么是二分查找。"),
    ("medium", "请用三段中文说明二分查找的前提条件、基本步骤和时间复杂度，并给出一个包含重复元素的边界案例注意事项。"),
]


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _render_markdown(summary: dict) -> str:
    overall = summary["overall"]
    lines = [
        f"# Inference metrics ({summary['run_id']})",
        "",
        f"- model: `{summary['model']}`",
        f"- endpoint: `{summary['base_url']}`",
        f"- stream: true (SSE, `stream_options.include_usage`)",
        f"- prompts: {len(summary['prompts'])}, runs per prompt: {summary['runs_per_prompt']}, "
        f"warmup: {summary['warmup']}",
        f"- generation: max_tokens={summary['max_tokens']}, temperature={summary['temperature']}",
        "",
        "| prompt | runs | TTFT mean ms | TPOT mean ms | ITL mean ms | ITL p95 ms | "
        "decode tokens/s | output tokens/s | prefill tokens/s | E2E mean ms | completion tokens |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def pick(node, key: str, stat: str = "mean") -> str:
        value = (node or {}).get(key)
        if isinstance(value, dict) and value.get(stat) is not None:
            return str(value[stat])
        return "-"

    for prompt in summary["prompts"]:
        node = prompt["summary"]
        run_tokens = [r["usage"].get("completion_tokens") for r in prompt["runs"]]
        lines.append(
            "| {pid} | {runs} | {ttft} | {tpot} | {itl} | {itl_p95} | {decode} | {output} | "
            "{prefill} | {e2e} | {tokens} |".format(
                pid=prompt["id"],
                runs=len(prompt["runs"]),
                ttft=pick(node, "ttft_ms"),
                tpot=pick(node, "tpot_ms"),
                itl=pick(node, "itl_ms_mean"),
                itl_p95=pick(node, "itl_ms_p95"),
                decode=pick(node, "decode_tokens_per_s"),
                output=pick(node, "output_tokens_per_s"),
                prefill=pick(node, "prefill_tokens_per_s"),
                e2e=pick(node, "request_latency_ms"),
                tokens=_mean([float(x) for x in run_tokens if isinstance(x, (int, float))]),
            )
        )
    lines += [
        "",
        "## Overall",
        "",
        f"- requests: {overall['request_latency_ms']['count'] if overall.get('request_latency_ms') else 0}, "
        f"streamed: {overall['streamed_calls']}, non-streaming: {overall['non_streaming_calls']}",
        f"- TTFT mean/p50/p95 ms: {pick(overall, 'ttft_ms')} / {pick(overall, 'ttft_ms', 'p50')} / "
        f"{pick(overall, 'ttft_ms', 'p95')}",
        f"- TPOT mean/p50/p95 ms: {pick(overall, 'tpot_ms')} / {pick(overall, 'tpot_ms', 'p50')} / "
        f"{pick(overall, 'tpot_ms', 'p95')}",
        f"- ITL mean/p50/p95 ms: {pick(overall, 'itl_ms_mean')} / {pick(overall, 'itl_ms_p50')} / "
        f"{pick(overall, 'itl_ms_p95')}",
        f"- decode throughput mean tokens/s: {pick(overall, 'decode_tokens_per_s')}",
        f"- output throughput mean tokens/s: {pick(overall, 'output_tokens_per_s')}",
        f"- prefill throughput mean tokens/s: {pick(overall, 'prefill_tokens_per_s')}",
        f"- request latency mean ms: {pick(overall, 'request_latency_ms')}",
        "",
        "> 说明：TTFT 为首个非空 content/tool_call delta 的到达时间；TPOT=(E2E-TTFT)/(completion_tokens-1)；"
        "ITL 为连续流式分片的到达间隔；decode 吞吐按 (completion_tokens-1)/(末 token 时间-首 token 时间) 计算；"
        "prefill 吞吐按 prompt_tokens/TTFT 估算；数值包含本地客户端与网络/SSH 隧道开销。",
        "",
    ]
    return "\n".join(lines)


def run_measurement(args: argparse.Namespace) -> dict:
    client = InfiniLMClient(
        base_url=args.base_url,
        model=args.model,
        timeout_seconds=args.timeout,
        max_retries=args.retries,
        stream=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    prompts = args.prompt or [text for _, text in DEFAULT_PROMPTS]
    if len(prompts) == 1 and not args.prompt:
        prompt_ids = [DEFAULT_PROMPTS[0][0]]
    elif len(prompts) == len(DEFAULT_PROMPTS) and not args.prompt:
        prompt_ids = [pid for pid, _ in DEFAULT_PROMPTS]
    else:
        prompt_ids = [f"prompt_{i + 1}" for i in range(len(prompts))]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"inference_{timestamp}"
    prompt_results: list[dict] = []
    all_timings: list[dict] = []
    all_latencies: list[float] = []
    for prompt_id, prompt in zip(prompt_ids, prompts):
        for _ in range(max(0, args.warmup)):
            client.generate(
                [{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
        runs: list[dict] = []
        for index in range(max(1, args.runs)):
            started = time.perf_counter()
            response = client.generate(
                [{"role": "user", "content": prompt}],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            wall_ms = (time.perf_counter() - started) * 1000.0
            timings = dict(response.timings or {})
            timings.setdefault("measurement", "non_streaming")
            runs.append({
                "run": index + 1,
                "timings": timings,
                "usage": response.usage or {},
                "finish_reason": response.finish_reason,
                "content_chars": len(response.content or ""),
                "content_preview": (response.content or "")[:200],
                "client_wall_ms": round(wall_ms, 3),
            })
            all_timings.append(timings)
            all_latencies.append(float(response.latency_ms or wall_ms))
            print(
                f"[measure] {prompt_id} run {index + 1}/{args.runs}: "
                f"ttft={timings.get('ttft_ms')}ms tpot={timings.get('tpot_ms')}ms "
                f"itl={timings.get('itl_ms_mean')}ms decode={timings.get('decode_tokens_per_s')} tok/s "
                f"output={timings.get('output_tokens_per_s')} tok/s "
                f"tokens={response.usage.get('prompt_tokens')}/{response.usage.get('completion_tokens')}",
                flush=True,
            )
        prompt_results.append({
            "id": prompt_id,
            "prompt": prompt,
            "runs": runs,
            "summary": summarize_inference_metrics(
                [run["timings"] for run in runs],
                [run["client_wall_ms"] for run in runs],
            ),
        })

    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "measurement": "streaming_chat_completions",
        "base_url": args.base_url,
        "model": args.model,
        "prompts": prompt_results,
        "runs_per_prompt": max(1, args.runs),
        "warmup": max(0, args.warmup),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "overall": summarize_inference_metrics(all_timings, all_latencies),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure InfiniLM streaming inference metrics")
    parser.add_argument("--base-url", default=os.environ.get("INFINILM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.environ.get("INFINILM_MODEL", "default"))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--prompt", action="append", default=None)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)

    try:
        summary = run_measurement(args)
    except Exception as exc:  # noqa: BLE001
        print(f"[measure] failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    markdown = _render_markdown(summary)
    print()
    print(markdown)
    if args.output_dir:
        root = Path(args.output_dir).resolve()
        run_root = root / summary["run_id"]
        suffix = 1
        while run_root.exists():
            run_root = root / f"{summary['run_id']}_{suffix}"
            suffix += 1
        run_root.mkdir(parents=True)
        (run_root / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (run_root / "summary.md").write_text(markdown, encoding="utf-8")
        print(f"[measure] output: {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
