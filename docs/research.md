# 技术调研报告（中期）

> 负责人：成员 B（技术调研与方案设计）
> 状态：初稿，2026-12-22。对应计划 `docs/plan/中期执行计划.md` 第 3.2 节。
> 配套文档：`docs/tech_selection.md`（技术选型对比表）、`docs/architecture.md`（总体架构）、`docs/technical_report.md`（中期报告提纲）。

## 0. 结论摘要

1. **Agent 架构**：不直接套用重型平台（OpenHands），也不只做裸 ReAct 基线（mini-SWE-agent）。采用**自研轻量主循环 + 借鉴 SWE-agent 的 ACI（Agent-Computer Interface）约束**：统一工具协议、受限动作空间、精简观测、路径与超时护栏；保持零重型依赖（当前仅 `PyYAML`），便于组委会离线复现。
2. **工具管理**：以「文件/搜索/编辑/Shell/Git 检查点/测试」为核心工具面；检索先用纯 Python 关键词 + AST 符号 + 依赖图，中期后升级 Tree-sitter 多语言符号级检索与工具路由；编辑用 `apply_patch`（unified diff）+ `write_file`，后续加入 search-replace 块编辑与语法校验。
3. **记忆管理**：中期采用任务记忆 + 执行轨迹 + 滑动窗口截断（成员 A 已实现），中期后向分层记忆、结构化摘要、相关性检索演进；Repository Map 作为系统提示词的稳定前缀。
4. **推理协同**：统一 `LLMClient` 抽象，以 OpenAI 兼容协议对接 InfiniLM（正式后端）；云端 API 仅作开发期临时后端，Mock 仅做流程测试，三者严格标记、结果不混用。推理侧先做阶段感知 Token 预算与调用/耗时统计，缓存感知上下文优化作为待验证项。
5. **评测**：借鉴 SWE-bench 的 `FAIL_TO_PASS / PASS_TO_PASS` 判定思想，映射为功能通过率与兼容性通过率；以自建轻量任务集（`benchmarks/tasks/`）为主，六项核心指标衡量效果与开销。

---

## 1. 赛题分析与研究挑战

### 1.1 任务定义与评测维度

赛题要求基于 InfiniLM 与组委会指定模型，构建能对给定代码仓库和自然语言任务自主完成「仓库理解 → 定位 → 修改 → 测试 → 迭代修复 → 输出」的 Coding Agent，并通过统一入口 `run_agent.sh --repo-path --task-file --output-dir` 自动运行、自动退出、将修改保留在仓库中。

| 评分维度 | 含义 | 对本项目的约束 |
| --- | --- | --- |
| 功能完成情况 | 修改后代码通过功能验收测试 | 任务成功率优先，工具必须能真实改代码并跑测试 |
| 原有功能兼容性 | 不破坏既有接口与测试 | 需要回归对比、检查点/回滚、最小化改动 |
| 推理资源开销 | 任务成功前提下的 Token 与推理资源效率 | 控制上下文长度、调用轮数、无效工具往返 |

### 1.2 关键挑战

1. **仓库级定位**：真实仓库文件多、模块耦合，模型需要在有限轮数内找到相关文件与符号；纯 `grep` 在大型仓库中噪声高。
2. **长程闭环与循环抑制**：多轮「模型调用 → 工具执行 → 观测反馈」容易陷入重复操作、无效编辑、无法收敛；需要步数/Token/时间预算、状态机与重复检测。
3. **工具调用可靠性**：指定模型（经 InfiniLM）的工具调用能力取决于服务端 parser 与模型模板；同时存在文本协议、原生 `tool_calls`、DSML 等格式，需要统一解析与错误恢复。
4. **上下文与成本**：测试输出、文件内容、历史观测膨胀迅速；而 Token 数直接计入评分，需要截断、摘要与阶段化预算。
5. **测试反馈闭环**：失败日志长且噪声大，模型需要「可行动的反馈」而非原始堆栈；同时要区分目标测试通过（功能）与既有测试不回归（兼容）。

---

## 2. 调研方法与评价维度

- **来源**：计划指定的 5 个参考方向与 6 个参考项目（见第 8 节），结合本项目仓库现有实现（`agent/`、`benchmarks/`、`tests/`）逐项比对。
- **每个方向的输出结构**：技术机制、优缺点、适用条件、可复用模块、拟优化问题、推荐实施方案、评测指标。
- **版本记录**：2026-12-22 通过 `git ls-remote` 记录的默认分支 HEAD commit 见第 8 节；引用论文/文档时标明出处，未核实的内容不写入结论。

---

## 3. 方向一：Coding Agent 架构

### 3.1 SWE-agent

- **技术机制**：提出 Agent-Computer Interface（ACI）概念，为模型设计专用命令（打开文件、跳转、搜索、编辑等）与受约束的观测格式，并在工具层加入护栏（如编辑语法校验），减少模型犯低级错误的概率；配置化组织提示词、工具与运行模板，支持多种模型后端与 SWE-bench 评测。
- **优点**：ACI 设计经过系统消融验证，「工具接口设计即 Prompt 设计」的思路可直接借鉴；评测与轨迹检查工具成熟。
- **缺点**：配置与工具集偏重，面向 SWE-bench 场景定制较多；接入新推理后端（InfiniLM）仍需适配工具调用协议。
- **适用条件**：需要成熟工具协议与评测脚手架、团队人力充足时。
- **可复用模块/思想**：ACI 原则；工具参数与反馈的精简设计；配置化提示词；轨迹记录方式。
- **拟优化问题**：在轻量实现中保留 ACI 核心约束，降低配置与依赖复杂度。
- **评测指标**：任务成功率、平均工具调用轮数、无效工具调用占比、平均 Token。

### 3.2 mini-SWE-agent

- **技术机制**：极简 ReAct 循环，核心代码约百行量级；只给模型一个 bash 执行工具，不提供专用检索/编辑工具，让模型在 shell 中自行完成探索与修改；可替换任意 LLM 后端，适合做基线与教学参考。
- **优点**：实现极简、易审计、易替换模型；证明「简单循环 + 强模型 + shell」在 SWE-bench 类任务上是有竞争力的基线。
- **缺点**：能力高度依赖基座模型与模型自身的 shell 使用能力；缺少检索/编辑护栏，弱模型更容易出现上下文膨胀、误操作、循环；对 Token 预算不敏感。
- **适用条件**：做基线对照；模型能力强且工具生态不可用时。
- **可复用模块/思想**：最小循环结构；消息组织方式；评测对照基线。
- **拟优化问题**：在极简循环上增加检索、护栏与预算控制，降低对模型能力的单点依赖。

### 3.3 OpenHands

- **技术机制**：平台化 Coding Agent 系统，以沙箱运行时隔离执行环境，采用事件流驱动 Agent 与环境交互，内置代码操作 Agent、文件编辑、终端、浏览器等能力，支持多 Agent 协作与前端界面。
- **优点**：能力全面、工程化程度高、社区活跃；沙箱隔离完善。
- **缺点**：组件多、部署重（容器与多服务），离线受限环境复现成本高；代码量大，难以按赛题统一入口裁剪；Token 开销与可审计性不易控制。
- **适用条件**：需要通用研发平台、运行资源充足时。
- **可复用模块/思想**：沙箱隔离思想、事件流日志、工具权限控制。
- **拟优化问题**：在轻量单进程架构下实现足够的隔离（路径白名单、超时、检查点回滚）。

### 3.4 对比与选型结论

见 `docs/tech_selection.md` 表 1。**结论**：以 mini-SWE-agent 式轻量循环为骨架（成员 A 已实现 `agent/controller.py` 状态机与预算），吸收 SWE-agent 的 ACI 护栏（成员 B 的工具层），不引入 OpenHands 的重型平台。理由：赛题要求统一入口、离线可复现、按 Token 与成功率评分，轻量自研更可控，也便于后续对记忆/工具/推理三层做消融实验。

---

## 4. 方向二：记忆管理

### 4.1 主要做法对比

| 方案 | 机制 | 优点 | 缺点 | 适用 |
| --- | --- | --- | --- | --- |
| 滑动窗口截断 | 只保留最近 N 条消息，单条观测截断 | 实现简单、确定性强、控 Token 有效 | 早期关键信息丢失；任务漂移 | 中期 MVP（已采用） |
| 摘要压缩 | 用模型/规则把旧轨迹压缩成摘要 | 保留语义、显著减 Token | 额外模型调用；摘要可能失真 | 中期后 |
| 分层记忆 | 任务记忆 / 工作记忆 / 长期经验（仓库知识、失败指纹）分离 | 结构清晰，便于按需检索 | 设计与维护成本高 | 中期后（成员 A 主攻） |
| 检索式上下文 | 按相关性从历史/仓库知识中选择片段 | 信息密度高 | 依赖检索质量，存在漏检风险 | 中期后 |
| Repository Map | 解析仓库符号与引用关系，按图排序后放入提示词 | 提供稳定仓库全貌，减少盲目探索 | 解析成本；大仓库需裁剪 | 已以简化版作为系统提示词前缀 |

### 4.2 对本项目的落地

- **已实现（成员 A）**：`agent/memory/task_memory.py`（任务描述与笔记）、`agent/memory/execution_memory.py`（消息历史 + 滑动窗口截断，`max_history_messages=40`、`max_observation_chars=6000`）；`agent/retrieval/repository_map.py` 生成文件级仓库地图（上限 150 文件）放入系统提示词。
- **计划（中期后）**：分层记忆、结构化状态摘要（已改文件、失败测试、错误指纹）、相关性检索、动态压缩。
- **拟优化问题**：在「保留稳定前缀以利缓存复用」与「压缩历史以省 Token」之间取平衡；摘要压缩的保真度评估。
- **评测指标**：成功任务平均 Token、平均步数、上下文截断触发次数、重复探索次数。

---

## 5. 方向三：工具管理与代码检索（成员 B 主攻）

### 5.1 ACI 设计原则

1. **受限动作空间**：工具数量适中、语义单一、参数用 JSON Schema 约束，降低模型误用概率。
2. **精简且可行动的观测**：工具输出截断（当前 `max_tool_output_chars=8000`），测试失败提取错误指纹（异常类型、文件、行号、关键帧），而非整段堆栈。
3. **护栏**：所有路径经 `resolve_repo_path` 限制在仓库内；忽略 `.git`/`node_modules` 等目录；命令超时（`command_timeout_seconds=180`）；每轮最多执行 `max_tool_calls_per_step=4` 个调用。
4. **可回退**：`checkpoint` / `rollback` 提供 Git 级快照与恢复，避免错误修改累积。

### 5.2 代码检索方案对比

| 方案 | 机制 | 优点 | 缺点 | 本项目 |
| --- | --- | --- | --- | --- |
| 关键词/正则检索 | 逐文件按关键词/正则匹配 | 零依赖、快、通用 | 无语义、噪声高、难区分定义与引用 | 已实现 `search_code` |
| Python AST 符号提取 | `ast` 解析函数/类/方法及其行号 | 标准库、准确 | 仅 Python | 已实现 `get_symbol` |
| 依赖图 | 解析 import 关系构建模块图 | 辅助找影响范围 | 仅覆盖静态 import；动态引用弱 | 已实现骨架 `dependency_graph.py` |
| Tree-sitter 符号级检索 | 多语言语法树提取定义/引用 | 多语言、精确、可增量 | 引入依赖与构建成本 | 计划（中期后） |
| LSP / 语言服务器 | 跳转定义、引用、诊断 | 语言级精确 | 各语言环境依赖重、启动慢 | 计划评估 |
| 向量/语义检索 | 嵌入相似度召回 | 语义泛化 | 需嵌入模型与索引，成本高、可解释性弱 | 暂不采用 |

**选型结论**：中期保持纯 Python 实现（关键词 + AST + 仓库地图），符合「零重型依赖、可离线复现」；中期后优先 Tree-sitter 做多语言符号检索与精确编辑，再考虑工具路由（按任务类型/阶段选择工具子集）。

### 5.3 代码编辑方案对比

| 方案 | 机制 | 优点 | 缺点 | 本项目 |
| --- | --- | --- | --- | --- |
| 整文件写入 `write_file` | 模型给出完整文件内容 | 简单直接 | 大文件 Token 浪费、易截断 | 已实现（适合新建/小文件） |
| Unified diff `apply_patch` | 模型输出补丁，工具校验并应用 | 改动最小、便于审计与回滚 | 行号/上下文格式要求高，弱模型易失败 | 已实现（主推） |
| Search-replace 块编辑 | 给出旧片段与新片段 | 比 diff 更稳、Token 省 | 需处理多处匹配/歧义 | 计划（中期后） |
| AST/结构化编辑 | 基于语法树重写节点 | 最精确 | 实现复杂、语言相关 | 暂不采用 |

### 5.4 测试与错误反馈

- **已实现**：`agent/testing/test_discovery.py`（识别 Python 项目测试方式）、`test_runner.py`（执行命令、记录退出码/耗时/输出、生成 `test_report.json`）、`error_analyzer.py`（失败指纹）、`regression.py`（基线 vs 最近一次结果，标记回归）。
- **计划**：分级测试（先目标测试 → 相关模块测试 → 全量测试）、失败用例级解析（如 pytest `-q` 摘要）、超时与并行控制。
- **评测指标**：测试命令成功率、回归检出率、错误指纹命中率、修复轮数。

---

## 6. 方向四：Agent 与推理引擎协同（InfiniLM）

### 6.1 InfiniLM 服务能力与协议约束

依据实读源码笔记 `docs/infinilm_protocol_notes.md`（核实 commit `1510c26`）：

- HTTP 接口：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（OpenAI 兼容）。
- 工具调用：`tools` 置于请求顶层，`tool_choice` 控制；需要服务端开启 tool-call parser（如 `--tool-call-parser qwen3_coder`）；服务端**不执行工具**，工具闭环完全在客户端；`role:"tool"` + `tool_call_id` 回填时服务端严格校验 pending id 与 name。
- 已知约束：`strict=true` 不支持；`parameters` 仅接受本地 `$ref` 的 JSON Schema；部分模型需 `--dtype bfloat16`、`--disable-prefix-caching` 等启动参数；模型输出被 `max_tokens` 截断时可能降级为纯文本而丢失 `tool_calls`；错误码 400/502/503/504 需客户端区分处理。

### 6.2 客户端与协议适配（成员 C 已实现）

- `LLMClient.generate(messages, **options) -> LLMResponse` 统一抽象；`OpenAICompatibleClient` 提供请求、重试、超时、Token 与耗时统计；`InfiniLMClient`（正式）、`CloudLLMClient`（开发期临时，`is_official_backend=false`）、`MockClient`（流程测试）。
- 工具调用解析兼容：原生 `tool_calls`、`<tool_call>{json}</tool_call>` 文本协议、```json 代码块、裸 JSON、DeepSeek DSML 格式（`agent/llm/tool_parser.py`）。
- 结果输出中记录实际后端与 `is_official_backend` 标记，云端/Mock 数据不得混入正式实验。

### 6.3 推理协同优化方向

| 方向 | 机制 | 现状 | 备注 |
| --- | --- | --- | --- |
| 阶段感知推理预算 | 按状态机阶段设置 `max_tokens` / `temperature`（explore 512、implement 2048、test 1024 等） | 骨架已实现（`agent/recipe/budget_policy.py`，`policy=baseline/stage_aware`） | 需消融验证是否影响成功率 |
| Token/耗时统计 | 记录输入/输出 Token、模型调用次数、延迟、工具耗时 | 已实现（`metrics.json`） | 作为评分口径基础 |
| 缓存感知上下文组织 | 保持 system prompt + 仓库地图为稳定前缀、历史只追加不重写、减少无谓前缀变化 | 计划 | 前缀缓存受启动参数与模型结构影响（如 Qwen3.5 recurrent 需禁用），须先实测再宣称收益 |
| 输出截断防护 | 监控 `finish_reason`，对工具调用被 `max_tokens` 截断的情况重试或提示缩短 | 计划 | 对应服务端已知限制 |
| 错误分层处理 | 对 400/502/504 区分重试、降级、回退工具协议 | 部分（重试/超时） | 待补全 |

### 6.4 DeepSeek Recipe

计划将其列为参考，用于了解推理配方（预算、缓存、调度）的组织方式。**截至本稿尚未完成源码核实**，其与 InfiniLM 及组委会指定模型的兼容性、可复用范围待成员 C 确认后补入，不将其描述为已采用方案。

**评测指标**：成功任务平均 Token、模型调用次数、平均延迟、异常退出率、预算策略消融成功率。

---

## 7. 方向五：评测基准

### 7.1 SWE-bench 及变体

- **机制**：来自真实 GitHub issue 的任务集，模型产出补丁后在隔离环境中运行仓库测试，以 `FAIL_TO_PASS`（修复前失败、修复后应通过）和 `PASS_TO_PASS`（既有测试不得回归）判定。
- **优点**：贴近真实软件工程、判定自动化、与赛题评分维度高度一致。
- **缺点**：完整评测依赖 Docker 镜像与较大算力；任务多为 Python 且模型需较强能力；与赛题隐藏任务分布未必一致。
- **可借鉴点**：`FAIL_TO_PASS / PASS_TO_PASS` 双集合映射到「功能通过率 / 兼容性通过率」；轨迹与补丁留档方式；harness 的隔离评测流程。

### 7.2 自建评测任务集

- **已有**：`benchmarks/tasks/add-mul-feature/`（Python 小型仓库，新增函数并补测试）、`examples/demo_task.md`、`agent-core-loop/cases/textkit-truncate-feature/`（含 Mock 脚本）。
- **格式**：`task.md`、`repo/`、`test.sh`、`meta.json`（任务类型/语言/难度），见 `benchmarks/README.md`。
- **六项核心指标**：功能通过率、兼容性通过率、完整任务成功率、成功任务平均 Token、平均执行时间、异常退出率。
- **消融矩阵**：Baseline / +阶段感知预算 / +上下文优化 / +完整 Recipe。
- **计划**：扩充 bugfix / refactor / 多文件修改等类型任务；接入统一评测脚本，保证每个结果标注后端与 `is_official_backend`。

**选型结论**：以自建轻量任务集保证开发期高频迭代，以 SWE-bench 的判定思想规范测试设计；暂不搭建完整 SWE-bench 评测环境（资源与时间成本高）。

---

## 8. 参考来源与版本记录

检索日期均为 2026-12-22；HEAD 通过 `git ls-remote <repo> HEAD` 记录，正式引用时建议在复现文档中补充对应版本/commit。

| 项目 | 链接 | HEAD commit（2026-12-22） | 用途 |
| --- | --- | --- | --- |
| InfiniLM | https://github.com/InfiniTensor/InfiniLM | `336b7604ca8c`（协议核实基线 `1510c26127ce`） | 正式推理后端与协议 |
| SWE-agent | https://github.com/SWE-agent/SWE-agent | `3ea751c087f3` | ACI 设计参考 |
| mini-SWE-agent | https://github.com/SWE-agent/mini-swe-agent | `eea7bc9f9c5e` | 极简循环基线参考 |
| OpenHands | https://github.com/All-Hands-AI/OpenHands | `c49f1584b0b1` | 平台化方案对比 |
| SWE-bench | https://github.com/SWE-bench/SWE-bench | `02e7a74ffd0b` | 评测基准与判定思想 |
| DeepSeek Recipe | https://github.com/deepseek-ai/deepseek-recipe | `935817c66f5d` | 推理协同参考（待核实） |

补充参考：SWE-agent 论文（Agent-Computer Interfaces Enable Automated Software Engineering）；Aider Repository Map 实现（符号图排序 + Token 预算裁剪，作为 Repository Map 设计参考，待补链接与版本）。

---

## 9. 调研结论对应的实现状态

| 方向 | 已实现（仓库位置） | 进行中/计划 | 负责人 |
| --- | --- | --- | --- |
| Agent 主循环 | `agent/controller.py`、`state.py`、`budget.py`、`context.py` | 动态规划、错误恢复 | A |
| 记忆管理 | `agent/memory/`（任务记忆、执行轨迹、滑动窗口截断） | 分层记忆、摘要、相关性检索 | A |
| 工具管理 | `agent/tools/`（12 个工具）、`agent/retrieval/`（关键词/AST/依赖图/仓库地图）、`agent/testing/`（发现/执行/错误指纹/回归） | Tree-sitter、工具路由、分级测试、search-replace 编辑 | B |
| 推理协同 | `agent/llm/`（统一客户端与多格式解析）、`agent/recipe/budget_policy.py`、Token/耗时统计 | 缓存感知上下文、错误分层处理、消融实验；DeepSeek Recipe 核实 | C |
| 评测 | `benchmarks/tasks/add-mul-feature/`、`tests/` 单元与冒烟测试 | 扩充任务集、自动评测脚本、消融矩阵 | 全员（B 主导） |

## 10. 待验证事项与风险

1. **正式环境未验证**：InfiniLM 服务与指定模型尚未在组委会硬件上联调，`docs/deployment.md` 中启动脚本为模板；协议细节以指定版本为准。
2. **后端隔离**：Mock/云端结果必须与正式 InfiniLM 结果分开记录（已有 `is_official_backend` 标记）。
3. **缓存优化的前提**：前缀缓存是否启用取决于模型与启动参数，不能把「理论省 Token」当作已取得收益，需消融实测。
4. **工具依赖成本**：Tree-sitter 等新增依赖需评估离线安装与镜像体积，必要时设为可选增强。
5. **任务分布偏差**：小型自建任务可能高估成功率，需补充更接近真实的多文件任务并如实报告失败案例。
