# InfiniCoder

仓库级自主功能开发智能体（赛题一）。基于 InfiniLM 推理服务，对给定代码仓库与自然语言任务自主完成仓库理解、代码修改、测试验证与迭代修复，并将最终修改保留在原仓库中。

> 当前状态：**中期 MVP 框架**。核心链路（模型调用 → 工具执行 → 结果反馈 → 测试修复 → 结果输出）已打通；已通过 Mock Client、云端 OpenAI 兼容 API（开发期临时后端）以及真实 InfiniLM 服务完成端到端验证（真实 InfiniLM 已在 RTX 5090 32GB 开发服务器上部署并通过 Agent case，详见 `docs/infinilm_deployment_progress.md`）；组委会指定硬件环境仍待最终确认。

参考文档：`docs/赛题一：仓库级自主功能开发智能体.md`（赛题要求）、`docs/plan/中期执行计划.md`（分工与交付）、`docs/architecture.md`（架构说明）、`docs/deployment.md`（部署说明）、`docs/research.md`（技术调研）、`docs/tech_selection.md`（技术选型对比）。

## 快速开始

```bash
# 0. 准备环境变量：复制模板并按需填写（选择 infinilm / cloud / mock 后端）
cp .env.example .env

# 1. 安装依赖（已安装的依赖会自动跳过；脚本自动读取 .env）
./install.sh

# 2. 启动 InfiniLM 推理服务（在 .env 或环境变量中设置 MODEL_PATH / INFINILM_HOME）
./start_model.sh

# 3. 运行 Agent（统一评测入口）
./run_agent.sh \
  --repo-path /workspace/repo \
  --task-file /workspace/task.md \
  --output-dir /workspace/output

# 开发期无推理服务时：在 .env 中配置 AGENT_LLM_BACKEND=cloud + CLOUD_API_* 使用云端 API，
# 或用 Mock Client 验证流程（结果标记为非正式后端，不得混入正式实验数据）
./run_agent.sh --repo-path /tmp/demo-repo --task-file examples/demo_task.md \
  --output-dir /tmp/demo-out --mock

# 4. 一键离线策略演示（无需 GPU/推理服务；验证策略决策与 HTTP 请求行为）
python3 -m devtools.run_recipe_demo --offline --output-dir /tmp/infinicoder-recipe-demo

# 5. 统一基准评测（真实 InfiniLM 后端；--dry-run / --list / --backend mock 可先验证脚本）
python3 -m devtools.run_benchmarks --backend infinilm --output-dir /tmp/infinicoder-benchmarks
```

## 目录结构

```text
.
├── .env.example          # 环境变量模板（复制为 .env 填写，区分 InfiniLM 与云端 API）
├── install.sh / start_model.sh / run_agent.sh   # 组委会统一接口脚本
├── Dockerfile / requirements.txt / pyproject.toml
├── configs/
│   ├── agent.yaml        # Agent 预算、循环、工具配置
│   ├── model.yaml        # 推理后端配置（infinilm 正式 / cloud 云端临时 / mock）
│   └── prompts.yaml      # 系统提示词与观测模板
├── agent/
│   ├── main.py           # 统一入口（run_agent CLI）
│   ├── config.py         # 配置加载、.env 读取、LLMClient 工厂
│   ├── controller.py     # Agent 主循环（成员 A）
│   ├── state.py          # 分阶段状态机（成员 A）
│   ├── budget.py         # Token / 步数 / 时间预算（成员 A）
│   ├── context.py        # 提示词与上下文工具（成员 A）
│   ├── logging_utils.py  # agent.log 日志配置
│   ├── llm/              # 推理接口（成员 C）：LLMClient 抽象、OpenAICompatibleClient 基类、
│   │                     #   InfiniLMClient（正式）、CloudLLMClient（临时）、MockClient、工具调用解析
│   ├── recipe/           # Agent-Aware Recipe（成员 C）：baseline / stage_aware / feedback_v1
│   ├── tools/            # 工具执行（成员 B）：文件、搜索、编辑、Shell、Git、finish
│   ├── retrieval/        # 代码检索（成员 B）：仓库地图、关键词搜索、AST 符号、依赖图
│   ├── testing/          # 测试闭环（成员 B）：测试发现、执行、错误分析、回归对比
│   └── memory/           # 记忆管理（成员 A）：分层记忆、相关性摘要压缩、安全配对截断（可选滑动窗口）
├── devtools/             # 本地协议 mock 服务、脚本化 HTTP 服务、离线策略演示与统一基准评测脚本
├── deploy/infinilm/      # InfiniLM 本地修改 overlay、模型转换脚本与离线构建依赖归档
├── benchmarks/           # 自建评测任务集与独立验收脚本
├── examples/             # 演示任务与 recipe_demo 脱敏样例
├── tests/                # 单元测试与端到端冒烟测试
└── docs/                 # 架构、部署说明、中期报告、赛题与计划文档（plan/）
```

## 统一接口契约

```python
class LLMClient:                 # agent/llm/base.py
    def generate(self, messages: list[dict], **options) -> LLMResponse: ...
    # 实现：InfiniLMClient（正式后端）/ CloudLLMClient（云端临时后端）/ MockClient（流程测试）

class ToolExecutor:              # agent/tools/base.py
    def execute(self, name: str, arguments: dict) -> ToolResult: ...

def run_agent(repo_path, task_file, output_dir):   # agent/controller.py -> run_agent()
    """自主执行任务，将最终修改保留在仓库中。"""
```

- 模型输出工具调用的统一文本协议（所有后端兼容；此外也兼容 ```json 代码块、裸 JSON 以及 DeepSeek DSML 格式）：

  ```text
  <tool_call>
  {"name": "read_file", "arguments": {"path": "src/app.py"}}
  </tool_call>
  ```

- 工具清单与参数定义见 `agent/tools/` 各工具类的 `description` / `parameters`。

## 运行输出

`--output-dir` 下会生成：

| 文件 | 说明 |
| --- | --- |
| `agent.log` | 执行日志（必需）：模型调用、工具执行、修改、测试、异常、退出状态 |
| `trajectory.jsonl` | 结构化模型与工具调用轨迹 |
| `metrics.json` | Token、耗时、调用次数、工具次数、后端名称与 `is_official_backend` 标记 |
| `result.json` | 完成状态、结束原因、最终状态、退出码、后端与 `is_official_backend` 标记 |
| `test_report.json` | 测试命令执行记录（有执行测试时生成） |
| `final.patch` | `git diff` 辅助补丁（实际修改保留在仓库中） |
| `recipe.jsonl` | 逐轮推理策略决策记录（策略、阶段、观测分类、动作、原因、额度、是否干预、思考请求值、结束原因、用量与延迟） |

`metrics.json` 中额外记录：`run_kind`（`offline_fixture` / `mock_http` / `infinilm_dev`）、
`recipe`（`policy`、`clamp_count`、`interventions`、`truncations`、`usage_missing`、
`reflections_committed`、`http_retries`、`decision_count`、`count_source`、`stop_reason`）、
`memory`（分层记忆压缩 / 截断 / 相关性统计）、`test_discovery`（检测到的项目语言与建议测试命令）
与 `regression`（修改前基线与回归命令列表）。
`llm.inference_metrics` 汇总每次请求的流式性能指标（`agent/inference_metrics.py`）：
TTFT（首 token 延迟）、TPOT（每输出 token 耗时）、ITL（流式分片间隔 mean/p50/p95）、
decode/output/prefill 吞吐量、请求延迟 mean/p50/p95，以及流式调用数与分片总数。
`usage_missing` 表示服务端未返回可用 usage（无法从输入/输出重建时记为缺失，不伪造 Token）；
`http_retries` 统计底层 HTTP 重试，重试消耗的 Token 标记为 `unknown`。

## 推理性能指标与流式请求

`configs/model.yaml` 中 `model.infinilm.stream: true` 启用 SSE 流式请求
（自动携带 `stream_options.include_usage=true`）。客户端逐请求记录
`timings` 到 `trajectory.jsonl` 与 `metrics.json`；若服务端返回普通 JSON
（如 mock 服务）会自动回退为非流式解析。指标定义：

- **TTFT**（ms）：请求发出到首个非空 `content`/`tool_call` delta；
- **TPOT**（ms/token）：`(E2E - TTFT) / (completion_tokens - 1)`；
- **ITL**（ms）：相邻流式分片到达间隔；
- **decode throughput**（tokens/s）：`(completion_tokens - 1) / (末 token 时间 - 首 token 时间)`；
- **output throughput**（tokens/s）：`completion_tokens / E2E`；
- **prefill throughput**（tokens/s）：`prompt_tokens / TTFT`（含客户端/网络开销）。

独立微基准工具：

```bash
python3 -m devtools.measure_inference --runs 5 --warmup 1 --max-tokens 128 \
  --output-dir /tmp/infinicoder-inference-metrics
```

真实基准评测结果见 `docs/evidence/2026-12-25/`。

## 记忆管理

默认启用分层记忆 `HierarchicalMemory`，在 `configs/agent.yaml` 的 `context` 中配置：

- `memory_mode`: `hierarchical`（默认）/ `sliding`，也可用环境变量 `AGENT_MEMORY_MODE` 覆盖；
- `max_history_messages` / `max_observation_chars`：消息窗口与单条观测上限；
- `max_context_chars`：上下文字符预算阈值（默认 48000），与消息数双阈值触发动态压缩；
- `summary_max_chars` / `summary_top_k`：相关性摘要的长度与保留片段数。

分层记忆维护任务层（TaskState：关键词、已改文件、阶段）、工作记忆（消息历史）与长期层
（仓库路径/符号与失败指纹）；压缩时保留 system 与首条任务，剥离孤立工具消息并扫描待回填
`tool_call_id` 集合以保证回填配对完整，再将高相关旧消息提炼为结构化摘要，长期记忆追加在
消息列表末尾以保持前缀稳定。`sliding` 模式使用较简单的滑动窗口 `ExecutionMemory`。

## 统一基准评测与测试发现

- 运行入口 `run_agent.sh` 在 InfiniLM 后端会先探测 `/health`（不可用返回退出码 2；mock / cloud
  跳过；`SKIP_HEALTH_CHECK=1` 可跳过）；可选 `--backend infinilm|cloud|mock` 覆盖后端配置。
- 主控启动时通过 `agent/testing/test_discovery.py` 检测项目语言与建议测试命令并写入系统提示词；
  首次编辑前的 `run_command` 结果记录为回归基线，编辑后同一命令由通过变为失败时追加
  `[regression]` 观测提示。
- `python3 -m devtools.run_benchmarks --backend infinilm --output-dir <dir>` 依次运行
  `benchmarks/tasks/` 下任务（干净副本 → `run_agent.sh` → 独立 `test.sh`），输出
  `summary.json` / `summary.md`（含任务级 TTFT/TPOT/ITL 与吞吐量汇总）；详见 `benchmarks/README.md`。
- `python3 -m devtools.measure_inference` 可对真实流式接口做独立推理性能微基准，输出
  `summary.json` / `summary.md`。

## 推理策略（feedback_v1）

默认策略保持 `baseline`（固定输出额度）。可在 `configs/agent.yaml` 的 `recipe.policy` 切换：

- `baseline`：固定 `max_tokens` / `temperature`（默认行为兼容）；
- `stage_aware`：按执行阶段调整输出额度（复用原有实现）；
- `feedback_v1`：反馈驱动自适应策略，配置位于 `recipe.feedback_v1`，未知策略名会直接报错。

`feedback_v1` 在每轮请求前按当前请求的完整输入、工具定义与可能的反馈提示计算联合预算
`M = max(0, min(D, H, L - P - δ, R - P - V - δ))`（阶段目标 / 单轮上限 / 上下文余量 / 任务余量）。
预算不足时直接以非零退出码停止，不会把 `0` 发给模型；`thinking_mode` 使用明确字符串
`"off"` / `"on"` / `"auto"`。当前无模型同版本 tokenizer 时按紧凑 JSON 的 UTF-8 字节数估算
并标记 `estimated_bytes`，此时窗口约束只进入显式标记的观测模式（仅执行阶段与单轮上限，
未生效的窗口约束记录在决策 `limits` 中）；注入真实/固定计数器时才强制窗口约束。

反馈触发依据独立的 unittest verbose 证据：在同一测试范围下完成过真实内容修改、失败用例集合
不变且主错误指纹相同时判定停滞，同一事件最多反思一次（另受单任务上限与剩余时间余量约束），
在完整工具回填之后仅向本轮请求消息副本追加一条提示，不污染历史。证据不完整（超时、截断、
收集错误、摘要不完整等）一律判为 `unknown`；达到长度上限的残缺工具调用不执行编辑，原生多工具
回填保持配对并跳过重复写操作。`thinking_mode=auto` 的逐请求开关只说明请求值，实际生效状态在
缺少真实模板验证时记为 `unknown`。

### 服务生命周期管理

在运行 InfiniLM 的机器上可使用 `devtools/infinilm_ctl.sh` 管理服务：

```bash
devtools/infinilm_ctl.sh status|health|start|stop|restart|ensure-healthy|logs [N]
```

`restart` / `ensure-healthy` 可用于长任务前回收显存分配器高水位或恢复异常服务；
压力测试与长程任务实测记录见 `docs/prompt_budget_and_long_task.md`。

### 长程任务的 Prompt 预算保护

长程多轮任务中历史会持续增长，单轮请求可能逼近或超过推理服务的 `--max-cache-len`（默认 8192）。
主控在每次请求前按 `configs/agent.yaml` 的 `context` 配置执行 Prompt 预算保护：

- `context.max_cache_len`：推理服务上下文容量（与 `start_model.sh` 的 `MAX_CACHE_LEN` 一致）；
- `context.max_prompt_tokens`：单轮 prompt Token 上限（默认 5600；压力测试显示 6000 Token 仅余约 1.5 GiB 显存且 7000 Token 触发引擎 OOM；5600 Token 冷启动实测峰值约 25.5 GiB / 32.6 GiB）；
- `context.prompt_safety_margin`：计数安全余量（默认 64）；
- `context.tokenizer_path` 或环境变量 `INFINILM_TOKENIZER_PATH`：模型 tokenizer 目录，
  使用同版本 tokenizer + Qwen 聊天模板做精确计数，`count_source=tokenizer_chat_template`；
  未配置或加载失败时回退为紧凑 JSON 字节估算 `estimated_bytes`。

当预算受限时，主控先按精确计数裁剪旧历史（保留 system、初始任务与末尾反馈提示，并保持
`assistant.tool_calls` 与 `role:"tool"` 配对，插入压缩占位提示），重新计数后再按策略决定
`max_tokens` 并二次校验；若裁剪后仍无法满足预算，则返回 `stop_context`，以非零退出码结束并
落盘产物，不发送超限请求。`estimated_bytes` 估算可能严重高估，默认只记录窗口约束（观测模式），
仅在 `context.enforce_estimated_budget: true` 时强制。

服务端对超长输入的返回（`finish_reason=length`、内容为空、`completion_tokens=0` 且
`prompt_tokens >= max_cache_len`）会被识别为输入上下文超限，记录 `context_rejections` 并立即
停止，不再当作空工具调用继续重试。`metrics.json` 的 `recipe` 中新增 `context_compactions`、
`context_messages_dropped`、`prompt_guard_stops`、`context_rejections`、`last_prompt_tokens`、
`max_prompt_tokens`、`max_cache_len`。真实推理若要启用精确计数，请在 `.env` 中配置
`INFINILM_TOKENIZER_PATH=<模型目录或本地 tokenizer 目录>`（目录需包含 `tokenizer.json` 与
`tokenizer_config.json`）。

演示组 `V1_budget_stop` 的预期预算退出单独断言；离线演示使用脚本化本地 HTTP 模拟服务
（`run_kind=mock_http`），不可作为真实模型或正式 InfiniLM 结果。真实对照运行条件：
通过 SSH 隧道或本地服务启动 InfiniLM（见 `docs/deployment.md`），`.env` 配置
`AGENT_LLM_BACKEND=infinilm`、`INFINILM_BASE_URL`、`INFINILM_MODEL`，确认 `/health` 与
`/v1/models` 可用，再按同一任务在干净副本上分别运行 `baseline` 与 `feedback_v1` 并保留外部
验收退出码与用量；本地未连通服务时如实记录阻塞。

## 报告 PDF 构建（WSL / Pandoc + XeLaTeX）

中期报告 PDF 由 `docs/中期报告.md` 生成，输出为 `docs/中期报告.pdf`。整个流程在 WSL2
Ubuntu 24.04 上验证，使用系统 Noto CJK 字体，不依赖 Windows 字体，也不需要安装体积庞大的
`texlive-full`。

### 1. 环境检测与最小依赖安装

```bash
# 检测发行版、磁盘、已有工具与中文字体
cat /etc/os-release
df -h / /home
for t in pandoc xelatex dot fc-list pdftoppm pdfinfo; do
  printf '%-10s: ' "$t"; command -v "$t" || echo MISSING
done
fc-list :lang=zh family | sort -u

# 安装最小依赖集合（Ubuntu 24.04 / Debian 系）
# 若 sudo 需要密码，请在 WSL 终端中执行以下两条命令
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  pandoc texlive-xetex texlive-lang-chinese \
  texlive-latex-recommended texlive-latex-extra \
  texlive-fonts-recommended lmodern poppler-utils \
  graphviz fonts-noto-cjk
```

依赖说明：`pandoc` 负责 Markdown→LaTeX；`texlive-xetex` 提供 XeLaTeX；`texlive-lang-chinese`
提供 `xeCJK` 等中文宏包；`texlive-latex-recommended`/`texlive-latex-extra` 提供
`titlesec`、`titletoc`、`caption`、`tcolorbox`、`enumitem`、`needspace` 等排版宏包；
`lmodern` 提供 `lmodern.sty`；`fonts-noto-cjk` 提供思源宋体/黑体（Noto Serif/Sans CJK SC）；
`poppler-utils` 提供 `pdftoppm`/`pdfinfo`/`pdftotext` 用于逐页渲染检查；`graphviz` 将报告中的
Mermaid 架构图转换为矢量 PDF。

### 2. 验证编译链路

```bash
# 检查构建脚本所需命令、Noto CJK 字体与 LaTeX 宏包
python3 docs/report/build_report.py --check

# 构建包含中文、英文、数学公式、表格与代码块的最小测试文档并渲染 PNG
bash docs/report/toolchain_smoke_test.sh
```

### 3. 构建正式报告

```bash
python3 docs/report/build_report.py           # 生成 docs/中期报告.pdf
python3 docs/report/build_report.py --strict  # 出现缺字警告时直接失败
```

构建过程会：解析封面元数据并生成封面；将手工目录替换为自动目录与页码；依据内容估算并
重写表格列宽，≤8 行的小表尽量保持整页；把 `**表 X-Y　标题**` 转为图表标题；将 Mermaid
架构图经 Graphviz 渲染为矢量图；执行三遍 XeLaTeX 解析目录与交叉引用；最后报告 Overfull
box 与缺字警告。中间文件位于 `docs/report/.build/`（已加入 `.gitignore`），其中包含
`processed.md`、`report.tex`、`report.log` 与 `figures/architecture-1.*`，便于排查。

可调文件：`docs/report/preamble.tex`（版式、配色、页眉页脚、封面）、
`docs/report/table_filter.lua`（表格字号与内联代码断行）、
`docs/report/mermaid_layout.json`（架构图分层与打印换行标签）、
`docs/report/build_report.py`（预处理与构建流程）。

## 开发与测试

```bash
python3 -m pytest -q tests
python3 -m devtools.run_recipe_demo --offline --output-dir /tmp/infinicoder-recipe-demo
python3 -m devtools.run_benchmarks --list
python3 -m devtools.measure_inference --help
```

离线演示脱敏样例与复现说明见 `examples/recipe_demo/`。

分支约定：`feat/agent-core`（成员 A）、`feat/research-tools`（成员 B）、`feat/inference`（成员 C）。

> 提示：Mock Client 仅用于开发期验证程序流程，其结果不得作为指定模型 + InfiniLM 的正式实验结果。
