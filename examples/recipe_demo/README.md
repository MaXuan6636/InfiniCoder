# 离线推理策略演示样例（成员 C）

本目录保存 `feedback_v1` 策略离线演示的脱敏精简样例：

- `summary.json`：各组结果摘要（`run_kind=mock_http`，模型响应与 Token 用量均为本地脚本化模拟服务生成，标记为模拟值）；
- `key_decisions.json`：各组逐轮策略决策（仅保留策略字段、额度、动作与用量，去掉运行 ID 等本地字段）；
- `fixture/`：确定性小仓库副本（`ledger.py`、`caller.py`、`test_ledger.py`）与任务文件 `task.md`。

## 复现命令

在仓库根目录运行（无 GPU、无推理服务也可执行）：

```bash
python3 -m unittest discover -s tests -v
python3 -m devtools.run_recipe_demo --offline --output-dir /tmp/infinicoder-recipe-demo
```

`run_recipe_demo.py` 只在 `127.0.0.1` 临时端口启动脚本化 HTTP 模拟服务，复用
`devtools/mock_infinilm_server.py` 的原生工具回填校验，并显式清空 `.env` 相关环境变量，
不会连接真实后端。若 `--output-dir` 已存在且非空，脚本会自动创建时间戳子目录，不覆盖旧数据。

每组独立复制仓库副本，独立验收脚本 `devtools/recipe_demo_validator.py` 在副本外运行；
预检会先确认未修改副本的功能验收失败、原有接口兼容性通过，防止假阳性。

## 组别与预期

| 组别 | 策略 | 预期行为 |
| --- | --- | --- |
| `B0_baseline` | 固定额度，思考关闭 | 请求额度 2048，无反馈干预，独立验收通过 |
| `B2_stage_aware` | 现有阶段感知预算 | 请求额度随阶段变化，无反馈干预，独立验收通过 |
| `V1_budget` | `feedback_v1`，`feedback_enabled=false` | 联合预算裁剪到单轮上限 512，无反馈干预 |
| `V1_full` | `feedback_v1`，`feedback_enabled=true` | 在第二次相同失败后，下一次请求（第 4 次）出现一次反思提示，独立验收通过 |
| `V1_budget_stop` | `feedback_v1`，上下文上限设为 50 | 预算退出，退出码非零、模型调用 0 次、无 HTTP 请求，产物可读 |

固定脚本模型动作：运行测试（失败）→ 一次无效但真实的代码修改 → 再测同一错误 →
读取调用者 → 正确修复 → 复测（通过）→ `finish`。脚本化模拟只比较策略决策与最终 HTTP
请求内容，**不构成真实模型能力提升或真实 Token 节省的证据**，也不能把模拟用量当作真实推理数据。

## 输出产物

每次运行在 `--output-dir` 下生成：

- `summary.json`：组别摘要（`run_kind`、`task_id`、`policy`、`feedback_enabled`、`agent_exit`、
  `acceptance_exit`、`functional_pass`、`compatibility_pass`、步数、模型调用数、干预次数、
  裁剪次数、停止原因、Token、`usage_source`、耗时等）；
- 每组 `output/`：`agent.log`、`trajectory.jsonl`、`recipe.jsonl`、`metrics.json`、`result.json`、
  `test_report.json`、`final.patch`、独立验收输出、`code_diff.patch`、`changed_files.json`、
  `requests_summary.json`；
- 每组 `repo/`：该组实际修改后的仓库副本。

模拟凭证与脚本服务均不写入交付件；报告正文不引用本目录或内部计划文档。
