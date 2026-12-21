# 真实案例与联调指南

## 1. 这个案例是什么

`textkit-truncate-feature` 是一个**功能开发类**真实案例（不是修两行 bug）：

- 目标仓库：`cases/textkit-truncate-feature/repo/`（含 `textkit.py` 与原有测试）
- 任务书：`cases/textkit-truncate-feature/task.md` —— 新增 `truncate(text, limit)`，四条行为 + 补测试 + 保持兼容
- 验收：`cases/textkit-truncate-feature/test.sh` —— **独立于 Agent 自报结果**，测新功能 + 原有函数兼容性

案例结构对齐队友仓库 `benchmarks/tasks/add-mul-feature/`，可直接搬过去。

## 2. 一键运行

```bash
# A) 开发期：用 mock 脚本验证“案例 + 验收 + 运行入口”链路（无需模型/GPU）
./run_case.sh --mock-script cases/textkit-truncate-feature/mock_script.json

# B) 联调期：真实 InfiniLM 起来后，只改 env，命令不变
source deploy/agent.env
export INFINILM_BASE_URL="http://<4090-host>:8000/v1"
export INFINILM_MODEL="<InfiniLM served model id>"   # = 模型目录 basename
./run_case.sh
```

每次运行写入一个**新的时间戳目录** `case_runs/run_<时间>/`，不删除任何旧数据：
- `repo/`：被 Agent 修改过的工作副本（原始案例始终不变）
- `evidence/summary.json`：Agent 退出码 + 验收退出码 + `case_passed`
- `evidence/acceptance.txt`：验收原始输出
- `evidence/final.diff`：真实代码变更
- `evidence/agent.log`、`trajectory.jsonl`、`metrics.json`、`result.json`、`test_report.json`

**成功判据**：`acceptance_exit_code == 0`。Agent 自称成功不算数。

## 3. 联调前必须确认（来自源码核实）

队友 `start_model.sh` 需补三个 flag（否则工具调用不工作 / 精度不对）：

```bash
--dtype bfloat16 --tool-call-parser qwen3_coder --disable-prefix-caching
```

服务起来后先探活：

```bash
curl http://<4090-host>:8000/health          # {"status":"healthy"}
curl http://<4090-host>:8000/v1/models       # 看 served model id
```

## 4. 两个 mock 脚本的区别

| 文件 | 格式 | 给谁用 |
|---|---|---|
| `mock_script.json` | 原生 tool_calls 字典 | 我的链（`/v1/chat/completions` + native tools） |
| `mock_script_teammate.json` | `<tool_call>...` 文本 | 队友的 `MockClient --mock-script` / 文本协议 |

两个脚本都能让案例通过验收，用来验证**两套实现都适配同一个案例**。

## 5. Windows 路径注意（联调必读）

在 Git Bash 里，Python 不认 `/e/...`、`/d/...` 形式的 PYTHONPATH。队友的 `run_agent.sh` 用 `$(cd ... && pwd)` 得到 `/e/...`，在 Windows 上会导致 `ModuleNotFoundError: No module named 'agent'`。

- 我的 `run_agent.sh` 已修：用 `pwd -W` 转成 `D:/...`
- 队友的需要他那边修（只读约束，我没动）：把 `ROOT_DIR` 用 `pwd -W` 转换，或直接用 Windows 路径调用
- 临时绕过：把工作目录设成队友仓库根目录，或手动 `export PYTHONPATH="E:/.../InfiniCoder-main"`

## 6. 当前状态与边界

- 已验证：案例框架在 mock 下端到端通过（agent 0 / acceptance 0 / 6 tests OK）
- 未验证：**真实模型自主产生工具调用** —— 环境无 API key、无本地模型，需等明天联调或提供云端 key
- mock 结果不是正式 InfiniLM 验证，报告中必须分开写
