# Agent Core Loop（成员 A 历史原型）

> **定位说明（2026-12-23）**：本目录是成员 A 前期的独立隔离原型，用于 Qwen2.5-7B 真案例与环境联调验证，**已不再作为主线开发**。
> 当前主线为仓库根目录的 `agent/` + `run_agent.sh` + `configs/`（基于队友 C 的推理基线，集成成员 A 的分层记忆与动态压缩），统一入口为根目录 `run_agent.sh`。
> 本目录仅保留案例与验证记录：`docs/infinilm_deployment_progress.md` 引用了 `agent-core-loop/cases/textkit-truncate-feature`；请勿使用本目录下的 `agent/` 或 `run_agent.sh` 作为项目主线入口。

轻量、可替换的 Coding Agent 主链路：读任务 → 检索仓库 → LLM 工具调用 → 执行回填 → 修改代码 → 跑测试 → 失败带 stderr 迭代 → 写日志/产物 → 退出。

## 接口契约

```bash
./run_agent.sh --repo-path <仓库> --task-file <任务.md> --output-dir <输出目录>
```

三参数必填。脚本探活 `/health`，`exec` 透传退出码。

Python 接口（可替换边界）：
- `LLMClient.generate(messages, **options) -> LLMResponse`
- `ToolExecutor.execute(name, args) -> result dict`
- `MemoryManager`（`agent/memory.py`）：任务记忆 + 执行轨迹 + 安全截断，可整体替换

退出码：`0` 通过 / `1` 参数环境错 / `2` 服务不可用 / `3` 迭代上限未通过 / `4` 工具补丁异常。

## 后端切换（只改 env，代码不动）

```bash
# 本地/云端兼容服务
export AGENT_BASE_URL="http://127.0.0.1:8000"
export AGENT_MODEL="qwen2.5-7b-local"
# 或队友命名
export INFINILM_BASE_URL="http://127.0.0.1:8000/v1"
export INFINILM_MODEL="<served model id>"
```

`AGENT_LLM_BACKEND` 可选 `infinilm`（正式）/ `cloud` / `mock`。支持 `/v1` 后缀 base URL。

## 工具集（7 类基本能力）

| 工具 | 能力 |
| --- | --- |
| `list_files` / `repo_scan` | 目录浏览 |
| `search_code` | 代码搜索（正则） |
| `read_file` | 文件读取（可指定行范围） |
| `apply_patch` / `write_file` | 代码修改 / 文件创建 |
| `delete_file` | 文件删除 |
| `runner` / `run_command` | Shell / 测试执行 |
| `finish` | 任务结束 |

编辑用 `apply_patch`（精确字符串替换），不用 unified diff。每次响应只发一个工具调用。

## 运行演示

```bash
# 1) 一键跑真实案例（含独立验收，成功判据 acceptance_exit_code==0）
bash run_case.sh

# 2) 零模型依赖的协议自测
bash run_case.sh --mock-script cases/textkit-truncate-feature/mock_script.json

# 3) 直接调 Agent
./run_agent.sh --repo-path cases/textkit-truncate-feature/repo \
  --task-file cases/textkit-truncate-feature/task.md --output-dir /tmp/out
```

## 输出产物

`--output-dir` 下：`agent.log`（JSONL 事件，含 token 累计）、`trajectory.jsonl`、`metrics.json`、`result.json`、`test_report.json`、`final.patch`、`final_answer.txt`。

成功判据：`acceptance_exit_code==0`（独立验收），不看 Agent 自报。

## 已验证

- 原生协议端到端：exit 0、6 轮、1 轮修复、8881 tokens，测试 FAIL→PASS。
- 真实案例（恒源云 4090 + Qwen2.5-7B，`run_20261222_062946`）：3 轮、315 tokens、真实新增 `truncate()`、双 0。
- 退出码 0/1/2/3/4 全部实测覆盖；队友真实 `InfiniLMClient` 连上本链 mock。

## 边界

不宣称完整 Agent 完成；云端 7B 是开发验证，正式 InfiniLM + Qwen3.8-27B 联调待完成；统一入口用队友的 `run_agent.sh`，本实现为独立/dev 验证原型。
