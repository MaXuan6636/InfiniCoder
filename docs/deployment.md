# 部署说明

> 当前 InfiniLM 启动脚本为参考模板，尚未在组委会指定硬件与模型环境中验证。实际入口脚本名与参数请以所用 InfiniLM 版本为准。

## 1. 运行环境准备

```bash
./install.sh
```

- 安装 Agent 依赖（`requirements.txt`，当前仅 `PyYAML`）。
- 若设置了 `INFINILM_HOME`，会尝试执行 `$INFINILM_HOME/install.sh`（`SKIP_INFINILM_INSTALL=1` 可跳过）。

## 2. 启动 InfiniLM 模型服务

```bash
MODEL_PATH=/path/to/model \
INFINILM_HOME=/path/to/InfiniLM \
DEVICE=nvidia \
PORT=8000 \
TP_SIZE=1 \
MAX_NEW_TOKENS=4096 \
./start_model.sh
```

可选环境变量：`HOST`（默认 127.0.0.1）、`INFINILM_SERVER_ENTRY`（默认 `python/infinilm/server/inference_server.py`）。

Agent 侧通过 `configs/model.yaml` 或环境变量连接服务。**后端分为三类，配置与环境变量相互独立：**

| 后端 | 配置位置 | 环境变量 | 说明 |
| --- | --- | --- | --- |
| `infinilm` | `model.infinilm` | `INFINILM_BASE_URL`、`INFINILM_MODEL`、`INFINILM_API_KEY` | 本地 InfiniLM 推理服务，**正式后端**（`is_official_backend=true`） |
| `cloud` | `model.cloud` | `CLOUD_API_BASE_URL`、`CLOUD_MODEL`、`CLOUD_API_KEY` | OpenAI 兼容云端 API，开发期临时后端（`is_official_backend=false`） |
| `mock` | — | — | 脚本化占位后端，仅流程测试（`is_official_backend=false`） |

选择后端：`AGENT_LLM_BACKEND` 环境变量 > `configs/model.yaml` 中 `model.backend` > 默认 `infinilm`。

InfiniLM 后端默认启用原生工具调用（`model.infinilm.native_tool_calls: true`）：请求顶层携带 `tools` 与 `tool_choice: "auto"`，历史中保留带 `id` 的 `assistant.tool_calls`，并以 `role: "tool"` + `tool_call_id` + `name` 回填执行结果。若需回退到 `<tool_call>` 文本协议，将其设为 `false` 即可。

| 通用环境变量 | 说明 | 默认值 |
| --- | --- | --- |
| `LLM_TIMEOUT_SECONDS` | 单次请求超时（留空用各后端配置） | infinilm 300 / cloud 120 |
| `LLM_MAX_RETRIES` | 失败重试次数 | `2` |

云端后端可使用 `model.cloud.max_tokens_field`（如 `max_completion_tokens`）、`supports_temperature: false`、`extra_body` 适配不同厂商接口。

所有运行结果（`agent.log`、`metrics.json`、`result.json`）都会记录实际使用的后端及 `is_official_backend` 标记；云端 / Mock 的结果不得作为正式 InfiniLM 实验数据。

## 3. 运行 Agent

```bash
./run_agent.sh \
  --repo-path /workspace/repo \
  --task-file /workspace/task.md \
  --output-dir /workspace/output
```

开发期无推理服务时，可在 `.env` 中设置 `AGENT_LLM_BACKEND=cloud` 并填写 `CLOUD_API_BASE_URL / CLOUD_API_KEY / CLOUD_MODEL`，或使用 Mock：

```bash
./run_agent.sh --repo-path <repo> --task-file <task.md> --output-dir <out> --mock
```

## 4. 输出文件

见根目录 `README.md`「运行输出」一节。

## 5. 推理服务契约测试

`tests/test_infinilm_service.py` 会在本地随机端口启动 `devtools/mock_infinilm_server.py`，按 InfiniLM 协议笔记校验客户端与服务端的契约：

```bash
python -m unittest tests.test_infinilm_service -v
```

覆盖内容：`/health`、`/v1/models`、原生 `tool_calls` 与 `tool_call_id` 回填、`400 invalid_request_error`（缺少/错配回填）、`502 invalid_model_output`、`504 timeout_error`。

启动真实 InfiniLM 服务后，可用同一测试中的 live 用例做连通性检查：

```bash
INFINILM_LIVE_TEST=1 \
INFINILM_BASE_URL=http://127.0.0.1:8000/v1 \
INFINILM_MODEL=<model-id> \
python -m unittest tests.test_infinilm_service.LiveInfiniLMServiceTest -v
```

客户端对服务端错误的处理：`4xx`（除 `429`）视为确定性请求错误不重试，`429 / 5xx` 按 `max_retries` 指数退避重试；最终失败抛出 `LLMHTTPError`，保留 `status`、`error_type`（如 `invalid_model_output`）与服务端 `message`。

## 6. 待办（正式交付前）

- [ ] 确认组委会指定模型、硬件、驱动、InfiniLM 版本及服务接口路径。
- [ ] 用真实环境替换 `start_model.sh` 入口与参数，并记录验证结果。
- [ ] 构建并验证 `Dockerfile` 镜像；记录模型权重来源、版本与校验信息。
- [ ] 将 Mock Client 与正式 InfiniLM 的实验结果分开记录。
