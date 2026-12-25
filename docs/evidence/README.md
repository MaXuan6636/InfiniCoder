# 实测证据归档

本目录保存中期报告引用的真实 InfiniLM 实测结果（脱敏，不含服务器地址或凭据）。

## 2026-12-25

环境：RTX 5090 32GB，Qwen3.8-27B-GPTQ-G128-iinlm，InfiniLM（上游 `1510c26` + `deploy/infinilm/overlay/`），
通过本机 SSH 隧道访问 `http://127.0.0.1:8000/v1`；请求启用流式 SSE
（`stream: true`、`stream_options.include_usage: true`），温度 0，关闭思考模式。

- `inference_measurement.{json,md}`：由 `devtools/measure_inference.py` 采集的独立推理微基准
  （2 个提示、每个 5 次有效运行、1 次预热），包含 TTFT、TPOT、ITL、decode/output/prefill 吞吐量与 E2E 延迟。
- `benchmark_summary.{json,md}`：由 `devtools/run_benchmarks.py --backend infinilm` 运行 3 个自建任务
  （`add-mul-feature`、`shop-coupon-feature`、`shop-order-pipeline`）的端到端结果，
  含独立验收退出码、Token、步数、上下文裁剪次数与逐任务推理性能指标。运行时配置
  `INFINILM_TOKENIZER_PATH` 指向同版本 Qwen tokenizer，启用精确 Prompt Token 计数。

复现命令（需先启动 InfiniLM 并建立本地端口转发，具体连接参数由环境变量/管理员提供）：

```bash
export INFINILM_BASE_URL=http://127.0.0.1:8000/v1
export INFINILM_MODEL=Qwen3.8-27B-GPTQ-G128-iinlm
export INFINILM_TOKENIZER_PATH=<同版本 tokenizer 目录>

python3 -m devtools.measure_inference --runs 5 --warmup 1 --max-tokens 128 \
  --output-dir /tmp/infinicoder-inference-metrics

python3 -m devtools.run_benchmarks --backend infinilm \
  --output-dir /tmp/infinicoder-real-bench
```

> 原始运行目录中的 `agent.log`、`trajectory.jsonl`、`recipe.jsonl` 与各任务仓库副本未纳入版本库；
> 本目录只保留脱敏汇总。`inference_measurement` 的短提示数值与 `benchmark_summary` 的任务级指标
> 口径不同（后者包含多轮长上下文与工具回填），不应混用。
