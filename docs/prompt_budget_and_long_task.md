# Prompt 预算压力测试与长程任务验证记录

日期：2026-12-24
环境：RTX 5090 32GB（32607 MiB），InfiniLM 静态 KV cache（`--max-cache-len 8192`，容量 2 行），
模型 `Qwen3.8-27B-GPTQ-G128-iinlm`，`--max-new-tokens 512`、温度 0、`qwen3_coder`、
`--disable-prefix-caching`。

## 1. 单轮 Prompt 长度压测

通过本地 tokenizer 构造精确长度的单轮 prompt，直接请求 `/v1/chat/completions`，
同时轮询 `nvidia-smi` 记录 GPU 显存峰值（单位 MiB）。

### 1.1 冷启动服务（基线 22330 MiB）

| Prompt Token | 峰值显存 | 空闲显存 | 结果 |
| --- | --- | --- | --- |
| 4096 | 24614 | 7993 | 200 / stop |
| 4800 | 25766 | 6841 | 200 / stop |
| 5600 | 25542 | 7065 | 200 / stop |

### 1.2 已运行多轮任务后的服务（基线约 26950 MiB，分配器高水位已累积）

| Prompt Token | 峰值显存 | 空闲显存 | 结果 |
| --- | --- | --- | --- |
| 999 | 27078 | 5529 | 200 / stop |
| 1987 | 27078 | 5529 | 200 / stop |
| 2994 | 27078 | 5529 | 200 / stop |
| 3982 | 27814 | 4793 | 200 / stop |
| 4989 | 28934 | 3673 | 200 / stop |
| 5996 | 31110 | 1497 | 200 / stop，余量过小 |
| 6984 | 31750 | 857 | HTTP 200 但 `finish_reason=error`、`completion_tokens=0`；服务日志 `allocate large/exact block failed with error code 2`，随后 `/health` unhealthy |

结论：

- 6984 Token 会触发引擎层 OOM，不能作为请求长度；
- 5996 Token 仅剩约 1.5 GiB，存在 OOM 风险；
- 融合 native tools schema 后，系统提示词 + 任务 + 工具定义固定开销约 2.7k Token；
- 默认 `context.max_prompt_tokens` 设为 **5600**（并保留 `max_cache_len=8192` 与
  `prompt_safety_margin=64` 的联合校验），配合重启回收分配器高水位使用；
- 长任务前可用 `devtools/infinilm_ctl.sh restart`（在 GPU 主机执行）把显存恢复到冷启动水平。

## 2. 长程多文件任务验证

新增基准任务 `benchmarks/tasks/shop-order-pipeline/`：包含 5 个模块（pricing/tax/orders/inventory/checkout）
与 4 个已有测试文件，初始存在折扣边界和库存原子预扣两个失败点；要求跨文件修复并新增优惠券、
订单优惠券和结账流程，由 `test.sh` 在仓库外独立验收。

### 2.1 演进过程

1. 初始 4096 Token 预算：系统+任务+工具约 3050 Token，剩余工作窗口不足，单条大消息
   （write_file 测试文件）放不进窗口，压缩退化为仅保留 system+task+占位，模型反复读取同一批文件，
   命中 `max_steps_exhausted`（30 步）但外部验收已通过；
2. 优化 native 模式提示（不重复文本工具清单）并把预算调到 5600 后，大消息可保留，
   但模型测试通过后仍反复读取/尝试 `git_diff`，缺少 `finish` 触发，仍 30 步耗尽；
3. 增加长程防循环提示并让 baseline 策略也解析 unittest 证据：
   - 最近测试成功且之后无修改时，在请求尾部提示及时 `finish`；
   - 同一动作重复 ≥3 次时，提示避免重复读取；
4. 最终结果（默认配置 + tokenizer）：

| 指标 | 结果 |
| --- | --- |
| 策略 | baseline（默认） |
| 模型调用 / 工具调用 | 6 / 16 |
| 压缩次数 / 丢弃消息 | 3 / 38 |
| 最大单轮 Prompt Token | 5316（≤ 5600） |
| Prompt / Completion / Total Token | 27508 / 3123 / 30631 |
| 端到端耗时 | 90.64 s |
| GPU 显存峰值 | 25990 MiB（基线 25990，无新增峰值） |
| 智能体退出码 | 0（finish_tool） |
| 独立验收退出码 | 0（功能与兼容性均通过） |

说明：上一轮无完成提示的版本在同一任务上以 11 次模型调用、54792 Token 完成（独立验收通过），
证明模型和压缩链路能跨多轮保留工作集；加入提示后步数进一步收敛。

## 3. 服务生命周期管理

`devtools/infinilm_ctl.sh`（在运行推理服务的机器上执行）：

```bash
devtools/infinilm_ctl.sh status|health|start|stop|restart|ensure-healthy|logs [N]
```

- 通过 `PID_FILE` / `LOG_FILE` 管理进程与日志，启动后轮询 `/health` 直到健康；
- `restart` 会等待旧进程退出、确认显存释放后重新加载模型；
- `ensure-healthy` 可在长任务前调用，服务不健康时自动重启；
- 所有连接信息、账号与密码均通过外部环境提供，脚本本身不包含凭据。
