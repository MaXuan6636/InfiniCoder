# 总体架构（中期）

依据 `docs/plan/中期执行计划.md` 与 `docs/赛题一：仓库级自主功能开发智能体.md` 搭建。

```mermaid
flowchart TD
    R[代码仓库] --> O[Agent Orchestrator<br/>agent/controller.py]
    T[自然语言任务] --> O
    O <--> M[Memory Manager<br/>agent/memory]
    O <--> U[Tool Manager<br/>agent/tools + retrieval + testing]
    M --- M1[任务/工作/长期三层记忆]
    M --- M2[安全配对截断与摘要压缩]
    U --- U1[代码检索与精确编辑]
    U --- U2[测试运行、错误反馈与回归保护]
    U <--> R
    O <--> I[Agent-aware Inference Layer<br/>agent/recipe + agent/llm]
    I --- I1[模型协议适配与推理统计]
    I --- I2[推理策略与 Prompt 预算保护]
    I <--> E[InfiniLM]
    O --> F[最终代码修改与执行日志]
```

## 一次任务的运行流程

1. `run_agent.sh` 探测 InfiniLM `/health`（mock / cloud 跳过），随后调用 `python -m agent.main`，解析 `--repo-path / --task-file / --output-dir` 以及可选 `--backend`。
2. `build_controller` 加载 `configs/*.yaml`，组装 LLMClient、ToolExecutor、记忆（默认 `HierarchicalMemory`，可用 `context.memory_mode` 或 `AGENT_MEMORY_MODE` 切换为 `sliding`）、Budget、推理策略 `build_policy`（`baseline` / `stage_aware` / `feedback_v1`）与 Prompt tokenizer。
3. `AgentController.run(task)`：
   - 生成仓库地图，运行 `test_discovery` 得到项目语言与建议测试命令，构建系统提示词，初始化记忆；
   - 循环：检查预算 → 同步记忆阶段 → 策略层生成推理参数 → Prompt 预算计数 / 裁剪 → 调用模型 → 解析工具调用（`<tool_call>` 文本协议或原生 tool_calls）→ 执行工具 → 更新状态机 / 预算 / 测试报告 / 错误指纹 / 回归对比 → 将观测写回记忆（分层摘要压缩或滑动窗口截断）；
   - `finish` 工具或预算耗尽时退出循环；
   - 落盘 `agent.log`、`trajectory.jsonl`、`metrics.json`、`result.json`、`test_report.json`、`final.patch` 与 `recipe.jsonl`，返回退出码。

## 状态机

`init → explore → implement → test ⇄ diagnose → review → finalize`

状态转移见 `agent/state.py`，完全由工具调用及结果确定性推导，便于日志审计与统计。

## 核心接口

| 接口 | 位置 | 负责人 | 说明 |
| --- | --- | --- | --- |
| `LLMClient.generate(messages, **options) -> LLMResponse` | `agent/llm/base.py` | 成员 C | `InfiniLMClient`（正式）/ `CloudLLMClient`（云端临时）/ `MockClient`（流程测试） |
| `ToolExecutor.execute(name, arguments) -> ToolResult` | `agent/tools/base.py` | 成员 B | 注册、参数校验、异常捕获、耗时统计 |
| `MemoryManager` | `agent/memory/base.py` | 成员 A | 七方法接口；默认分层记忆，可选滑动窗口 |
| `InferenceBudgetPolicy.build_options(...)` | `agent/recipe/budget_policy.py` | 成员 C | `baseline` / `stage_aware` / `feedback_v1` 策略 |
| `run_agent(repo_path, task_file, output_dir)` | `agent/controller.py` | 成员 A | 统一入口 |

## 工具清单

`list_files`、`search_code`、`get_symbol`、`read_file`、`write_file`、`apply_patch`、`delete_file`、`run_command`、`git_diff`、`checkpoint`、`rollback`、`finish`。

## 评测入口

`python3 -m devtools.run_benchmarks --backend infinilm --output-dir <dir>` 统一运行 `benchmarks/tasks/` 下的任务，调用 `run_agent.sh` 与独立验收 `test.sh`，汇总 `summary.json` / `summary.md`。

## 模块边界与后续演进

| 模块 | 中期（当前） | 中期后 |
| --- | --- | --- |
| 主控 | 自主循环 + 状态机 + 预算 + 反馈策略 + Prompt 预算保护 | 动态规划、错误恢复、任务分解 |
| 记忆 | 分层记忆（任务/工作/长期）+ 相关性摘要压缩 + 安全配对截断 | 跨任务持久化、语义检索、多任务压缩阈值消融 |
| 工具/检索 | 12 个工具、关键词搜索、Python AST 符号、测试发现提示、回归对比 | 依赖图影响范围分析、Tree-sitter、工具路由、分级测试 |
| 推理层 | InfiniLM 客户端（含 SSE 流式）+ baseline/stage_aware/feedback_v1 + 上下文预算 + TTFT/TPOT/ITL/吞吐量指标 | 逐轮思考验证、缓存感知优化、并发吞吐与缓存命中测量 |
| 评测 | 3 个自建任务 + 统一评测脚本 + 离线策略演示 | 多语言任务集、多任务配对消融实验 |
