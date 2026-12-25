# Inference metrics (inference_20261225T113933Z)

- model: `Qwen3.8-27B-GPTQ-G128-iinlm`
- endpoint: `local SSH tunnel -> http://127.0.0.1:8000/v1`
- stream: true (SSE, `stream_options.include_usage`)
- prompts: 2, runs per prompt: 5, warmup: 1
- generation: max_tokens=128, temperature=0.0

| prompt | runs | TTFT mean ms | TPOT mean ms | ITL mean ms | ITL p95 ms | decode tokens/s | output tokens/s | prefill tokens/s | E2E mean ms | completion tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short | 5 | 109.518 | 15.386 | 15.356 | 15.821 | 67.952 | 52.217 | 173.554 | 478.886 | 25.0 |
| medium | 5 | 124.63 | 15.675 | 15.675 | 15.983 | 63.797 | 60.51 | 288.935 | 2115.497 | 128.0 |

## Overall

- requests: 10, streamed: 10, non-streaming: 0
- TTFT mean/p50/p95 ms: 117.074 / 117.327 / 127.05
- TPOT mean/p50/p95 ms: 15.531 / 15.566 / 15.688
- ITL mean/p50/p95 ms: 15.516 / 15.634 / 15.902
- decode throughput mean tokens/s: 65.874
- output throughput mean tokens/s: 56.363
- prefill throughput mean tokens/s: 231.245
- request latency mean ms: 1297.07

> 说明：TTFT 为首个非空 content/tool_call delta 的到达时间；TPOT=(E2E-TTFT)/(completion_tokens-1)；ITL 为连续流式分片的到达间隔；decode 吞吐按 (completion_tokens-1)/(末 token 时间-首 token 时间) 计算；prefill 吞吐按 prompt_tokens/TTFT 估算；数值包含本地客户端与网络/SSH 隧道开销。
