# benchmarks

自建评测任务集（成员 B 主导，三人共建）。

## 任务目录格式

```text
benchmarks/tasks/<task-id>/
├── task.md          # 自然语言开发需求（与 --task-file 一致）
├── repo/            # 初始代码仓库（或脚本准备方式说明）
├── test.sh          # 验收测试命令（功能测试 + 兼容性测试）
└── meta.json        # 任务类型（feature / bugfix / refactor）、语言、难度
```

## 评测流程

1. 复制 `repo/` 到临时工作目录。
2. 运行 `./run_agent.sh --repo-path <work> --task-file task.md --output-dir <out>`。
3. 在隔离环境中执行 `test.sh`，记录功能通过率、兼容性通过率、完整任务成功率。
4. 从 `metrics.json` 汇总成功任务平均 Token、平均耗时、异常退出率。

### 统一评测脚本

```bash
# 列出任务
python3 -m devtools.run_benchmarks --list

# 查看将执行的命令（不实际运行）
python3 -m devtools.run_benchmarks --dry-run --backend mock

# 使用真实 InfiniLM 后端运行全部任务
python3 -m devtools.run_benchmarks --backend infinilm --output-dir /tmp/infinicoder-benchmarks

# 只运行某个任务
python3 -m devtools.run_benchmarks --task shop-order-pipeline --backend infinilm
```

脚本会为每个任务复制干净仓库、调用统一入口 `run_agent.sh`、运行任务自带 `test.sh`，并在输出目录生成时间戳运行目录，其中包含每个任务的 `task_result.json`、`agent_console.log`、`acceptance.log` 以及汇总的 `summary.json` / `summary.md`。汇总同时包含任务级 `inference_metrics`（TTFT、TPOT、ITL、decode/output/prefill 吞吐量与请求延迟，来自 `metrics.json` 的 `llm.inference_metrics`）及成功任务均值；运行真实 InfiniLM 长任务前建议设置 `INFINILM_TOKENIZER_PATH` 以启用精确 Prompt Token 计数与上下文裁剪。

## 评测指标（六项核心指标）

- 功能通过率
- 兼容性通过率
- 完整任务成功率
- 成功任务平均 Token
- 平均执行时间
- 异常退出率

> 说明：任务 `test.sh` 将功能验收与兼容性验收合并为一个退出码，`summary.json` 中的 `acceptance_pass_rate` 表示二者同时通过的比例，对应完整任务成功率口径。

## 已有任务

- `tasks/add-mul-feature/`：Python 小型仓库，新增函数并补充测试（easy）。
- `tasks/shop-coupon-feature/`：多文件电商仓库，修复折扣边界并实现优惠券与订单总额扩展（medium，long_horizon）。
- `tasks/shop-order-pipeline/`：多文件电商长程任务，修复折扣与库存原子预扣、实现优惠券与结账流程并新建 `checkout.py`（medium，long_horizon）。
