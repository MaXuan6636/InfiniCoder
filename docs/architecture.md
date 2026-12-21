# 总体架构（中期框架）

依据 `docs/plan/中期执行计划.md` 与 `docs/赛题一：仓库级自主功能开发智能体.md` 搭建。

```mermaid
flowchart TD
    R[代码仓库] --> O[Agent Orchestrator<br/>agent/controller.py]
    T[自然语言任务] --> O
    O <--> M[Memory Manager<br/>agent/memory]
    O <--> U[Tool Manager<br/>agent/tools + retrieval + testing]
    M --- M1[任务记忆与执行轨迹]
    M --- M2[滑动窗口截断]
    U --- U1[代码检索与精确编辑]
    U --- U2[测试运行与错误反馈]
    U <--> R
    O <--> I[Agent-aware Inference Layer<br/>agent/recipe + agent/llm]
    I --- I1[模型协议适配与推理统计]
    I --- I2[阶段感知预算策略]
    I <--> E[InfiniLM]
    O --> F[最终代码修改与执行日志]
```

## 一次任务的运行流程

1. `run_agent.sh` 调用 `python -m agent.main`，解析 `--repo-path / --task-file / --output-dir`。
2. `build_controller` 加载 `configs/*.yaml`，组装 LLMClient、ToolExecutor、ExecutionMemory、Budget、InferenceBudgetPolicy。
3. `AgentController.run(task)`：
   - 生成仓库地图，构建系统提示词（含工具说明），初始化记忆；
   - 循环：检查预算 → 策略层生成推理参数 → 调用模型 → 解析工具调用（`<tool_call>` 文本协议或原生 tool_calls）→ 执行工具 → 更新状态机 / 预算 / 测试报告 / 错误指纹 → 将观测写回记忆（截断）；
   - `finish` 工具或预算耗尽时退出循环；
   - 落盘 `agent.log`、`trajectory.jsonl`、`metrics.json`、`result.json`、`test_report.json`、`final.patch`，返回退出码。

## 状态机

`init → explore → implement → test ⇄ diagnose → review → finalize`

状态转移见 `agent/state.py`，完全由工具调用及结果确定性推导，便于日志审计与统计。

## 核心接口

| 接口 | 位置 | 负责人 | 说明 |
| --- | --- | --- | --- |
| `LLMClient.generate(messages, **options) -> LLMResponse` | `agent/llm/base.py` | 成员 C | `InfiniLMClient`（正式）/ `CloudLLMClient`（云端临时）/ `MockClient`（流程测试） |
| `ToolExecutor.execute(name, arguments) -> ToolResult` | `agent/tools/base.py` | 成员 B | 注册、参数校验、异常捕获、耗时统计 |
| `MemoryManager` | `agent/memory/base.py` | 成员 A | 任务记忆、执行轨迹、压缩 |
| `InferenceBudgetPolicy.build_options(...)` | `agent/recipe/budget_policy.py` | 成员 C | `baseline` / `stage_aware` 两种策略 |
| `run_agent(repo_path, task_file, output_dir)` | `agent/controller.py` | 成员 A | 统一入口 |

## 工具清单

`list_files`、`search_code`、`get_symbol`、`read_file`、`write_file`、`apply_patch`、`delete_file`、`run_command`、`git_diff`、`checkpoint`、`rollback`、`finish`。

## 模块边界与后续演进

| 模块 | 中期原型（当前） | 中期后 |
| --- | --- | --- |
| 主控 | 自主循环 + 状态机 + 预算 | 动态规划、错误恢复、任务分解 |
| 记忆 | 任务描述 + 滑动窗口截断 | 分层记忆、摘要压缩、相关性检索 |
| 工具/检索 | 纯 Python 关键词搜索、Python AST 符号 | Tree-sitter、依赖图排序、工具路由、分级测试 |
| 推理层 | InfiniLM 客户端 + 阶段感知预算骨架 | 缓存感知上下文组织、动态预算实验 |
| 评测 | 单个示例任务 | 多语言任务集、自动评测、消融实验 |
