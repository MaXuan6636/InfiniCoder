# 中期技术报告（提纲）

> 历史提纲，最新中期主报告以 `docs/中期报告.md` 为准。章节与负责人依据 `docs/plan/中期执行计划.md` 第 5 节。文中需明确区分「已实现」「进行中」「计划实现」，未经验证的收益不得写成已取得成果。

## 1. 项目背景与赛题分析（成员 B）
- 赛题任务、评测维度（功能完成、兼容性、推理资源开销）
- 研究挑战：仓库定位、循环抑制、模型适配

## 2. 相关工作与技术选型（成员 B，A/C 补充）
- SWE-agent / mini-SWE-agent / OpenHands
- 记忆、工具、推理协同、评测基准对比

## 3. 总体架构（全员，B 整理）
- 见 `docs/architecture.md`：Orchestrator / Memory / Tools / Inference Layer

## 4. Agent 原型（成员 A）
- 已实现：主循环（`agent/controller.py`）、状态机（`agent/state.py`）、预算（`agent/budget.py`）、工具协议解析
- 演示案例：`examples/demo_task.md`，运行日志与补丁

## 5. 记忆管理方案（成员 A）
- 已实现：任务记忆、执行轨迹、滑动窗口截断（`agent/memory/`）
- 计划：分层记忆、相关性检索、动态压缩

## 6. 工具管理方案（成员 B）
- 已实现：文件/搜索/符号/编辑/Shell/Git/checkpoint/rollback/finish 工具，错误指纹（`agent/testing/error_analyzer.py`），测试报告
- 计划：Tree-sitter 符号级检索、工具路由、分级测试、回归对比

## 7. 推理引擎协同方案（成员 C）
- InfiniLM 部署与统一客户端（`agent/llm/infinilm_client.py`）
- Recipe 骨架：阶段感知推理预算（`agent/recipe/budget_policy.py`）、Token/耗时统计
- 计划：缓存感知上下文组织、动态预算消融实验

## 8. 阶段性成果及演示案例（全员）
- 代码变更、`agent.log`、`trajectory.jsonl`、`test_report.json`、`metrics.json`、`final.patch`

## 9. 实验评测设计（全员）
- 六项核心指标：功能通过率、兼容性通过率、完整任务成功率、成功任务平均 Token、平均执行时间、异常退出率
- 消融实验矩阵：Baseline / +阶段感知预算 / +上下文优化 / +完整 Recipe

## 10. 后续计划与风险（全员，B 整理）
- 分层记忆、工具升级、推理协同优化、可复现容器、多任务评测
- 风险：InfiniLM 环境阻塞（以 Mock Client 解耦）、硬件限制、指定模型能力
