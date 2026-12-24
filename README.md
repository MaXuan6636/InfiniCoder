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
│   ├── recipe/           # Agent-Aware Recipe（成员 C）：阶段感知推理预算
│   ├── tools/            # 工具执行（成员 B）：文件、搜索、编辑、Shell、Git、finish
│   ├── retrieval/        # 代码检索（成员 B）：仓库地图、关键词搜索、AST 符号、依赖图
│   ├── testing/          # 测试闭环（成员 B）：测试发现、执行、错误分析、回归对比
│   └── memory/           # 记忆管理（成员 A）：任务记忆、执行轨迹、基础截断
├── benchmarks/           # 自建评测任务集
├── examples/             # 演示任务
├── tests/                # 单元测试与端到端冒烟测试
└── docs/                 # 架构、部署说明、技术报告提纲、赛题与计划文档（plan/）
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

## 开发与测试

```bash
python -m unittest discover -s tests -v
```

分支约定：`feat/agent-core`（成员 A）、`feat/research-tools`（成员 B）、`feat/inference`（成员 C）。

> 提示：Mock Client 仅用于开发期验证程序流程，其结果不得作为指定模型 + InfiniLM 的正式实验结果。
