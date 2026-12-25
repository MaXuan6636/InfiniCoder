# Benchmark summary (run_20261225T114519Z)

- backend: `infinilm`
- tasks: 3, accepted: 3 (1.0)
- agent exit 0: 3 (1.0)
- accepted mean total tokens: 21397.0
- accepted mean steps: 5.333
- accepted mean agent seconds: 54.188
- accepted mean TTFT ms: 7485.865
- accepted mean TPOT ms: 5.294
- accepted mean ITL ms: 426.148
- accepted mean decode tokens/s: 125.451
- accepted mean output tokens/s: 24.277
- accepted mean prefill tokens/s: 601.505

| task | agent_exit | acceptance_exit | accepted | steps | llm_calls | total_tokens | agent_seconds | ttft_ms | tpot_ms | decode_tokens/s | backend |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| add-mul-feature | 0 | 0 | True | 5 | 5 | 12143 | 25.918 | 4016.105 | 3.218 | 134.64 | infinilm |
| shop-coupon-feature | 0 | 0 | True | 6 | 6 | 27752 | 75.281 | 11160.117 | 4.17 | 167.484 | infinilm |
| shop-order-pipeline | 0 | 0 | True | 5 | 5 | 24296 | 61.364 | 7281.373 | 8.494 | 74.229 | infinilm |
