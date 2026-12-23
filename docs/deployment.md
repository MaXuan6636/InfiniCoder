# 部署说明

> 已在自有 RTX 5090 32GB 开发服务器（Qwen3.8-27B-GPTQ-G128 + InfiniLM 本地修复版）上完成真实部署和端到端验证，记录见 `docs/infinilm_deployment_progress.md`；组委会正式评测硬件与模型环境仍需最终核对。实际入口脚本名与参数请以所用 InfiniLM 版本为准。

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
MAX_NEW_TOKENS=512 \
MAX_CACHE_LEN=8192 \
./start_model.sh
```

可选环境变量：`HOST`（默认 127.0.0.1）、`INFINILM_SERVER_ENTRY`（默认 `python/infinilm/server/inference_server.py`）、`MAX_CACHE_LEN`（默认 8192）、`MAX_NEW_TOKENS`（默认 512）、`TEMPERATURE`（默认 0.0）。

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

## 6. 通过 SSH 隧道连接远程 InfiniLM 服务（团队开发）

远程推理服务部署在 GPU 服务器上，仅开放 SSH 端口 `32222`，不直接暴露公网 `8000`。每位开发者在自己本机 / WSL 中建立 SSH 本地端口转发，然后通过本机 HTTP 地址访问远程 InfiniLM：

### 6.1 建立 SSH 隧道

在 WSL / Linux / macOS 终端执行（将 `<服务器密码>` 替换为管理员单独私发的服务器密码，不要提交真实密码）：

```bash
sshpass -p '<服务器密码>' ssh -N \
  -o ServerAliveInterval=30 \
  -p 32222 \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  root+vm-CtNTK1O9tZ3WdLgz@39.145.28.59
```

若本机未安装 `sshpass`（WSL 可执行 `sudo apt-get install sshpass`），也可以省略 `sshpass`，按提示交互输入密码：

```bash
ssh -N \
  -o ServerAliveInterval=30 \
  -p 32222 \
  -L 127.0.0.1:8000:127.0.0.1:8000 \
  root+vm-CtNTK1O9tZ3WdLgz@39.145.28.59
```

说明：

- 首次连接按提示输入服务器密码；建议后续配置 SSH 公钥登录。
- 该命令会占用当前终端，保持运行即可；按 `Ctrl+C` 关闭隧道。
- 若本机 `8000` 已被本地服务占用，可改为 `-L 127.0.0.1:18000:127.0.0.1:8000`，并相应修改 `.env` 中的 `INFINILM_BASE_URL`。
- 团队多人可以各自建立隧道，共同访问同一台推理服务器；当前静态缓存下请求会排队串行处理。

### 6.2 配置项目环境变量

在与本仓库同级的 `.env` 中写入（`.env` 已被 git 忽略）：

```dotenv
AGENT_LLM_BACKEND=infinilm
INFINILM_BASE_URL=http://127.0.0.1:8000/v1
INFINILM_MODEL=Qwen3.8-27B-GPTQ-G128-iinlm
PYTHON_BIN=python3
```

### 6.3 验证连通性

```bash
curl -sS http://127.0.0.1:8000/health
# 期望：{"status":"healthy"}

curl -sS http://127.0.0.1:8000/v1/models
# 期望返回模型 Qwen3.8-27B-GPTQ-G128-iinlm
```

发起一次 HTTP 对话请求：

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-GPTQ-G128-iinlm",
    "messages": [{"role": "user", "content": "请只输出两个字母：OK"}],
    "max_tokens": 32,
    "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### 6.4 运行 Agent

```bash
chmod +x run_agent.sh   # 若文件无可执行权限
./run_agent.sh \
  --repo-path <repo> \
  --task-file <task.md> \
  --output-dir <output>
```

若 `run_agent.sh` 因文件权限无法直接执行，也可以使用 `bash run_agent.sh ...`。

## 7. 待办（正式交付前）

### 已在本轮开发验证中完成

- [x] 已记录当前开发验证环境与接口路径：RTX 5090 32GB、Ubuntu 24.04、CUDA 12.8、PyTorch 2.6.0a0、InfiniLM commit `1510c26127cefce87056cab15386e75e135e4aad`（含本地修复）、模型 `Qwen3.8-27B-GPTQ-G128`（转换为 `Qwen3.8-27B-GPTQ-G128-iinlm`），以及 OpenAI 兼容接口 `/health`、`/v1/models`、`/v1/chat/completions` 与原生工具调用协议。
- [x] 已按验证环境更新 `start_model.sh` 入口与参数（`--max-cache-len 8192`、`--max-new-tokens 512`、`--temperature 0.0`、`--tool-call-parser qwen3_coder`、`--disable-prefix-caching` 等）；等价启动参数已在真实 InfiniLM + RTX 5090 环境通过端到端 Agent case 验证，验证记录见 `docs/infinilm_deployment_progress.md`。
- [x] 正式 InfiniLM 与 Mock / 云端结果已通过输出中的 `backend`、`is_official_backend` 字段区分，并在部署进展文档中明确 Mock / 云端结果不得混入正式实验数据。
- [ ] 模型权重来源与转换步骤已写入部署进展文档，但模型文件校验信息尚未补充完整。

### 仍需完成（正式交付前）

- [ ] 与组委会最终确认指定模型权重版本、评测硬件、驱动与 InfiniLM 版本，并在组委会正式环境中复核。
- [ ] 在组委会环境中完整回归 `start_model.sh`、`install.sh` 与 `run_agent.sh` 自动化接口。
- [ ] 构建并验证 `Dockerfile` / 可复现运行环境镜像；补充模型权重来源、版本与文件校验信息（如 SHA256）。
- [ ] 为 Mock、云端和正式 InfiniLM 实验结果建立独立归档记录，避免不同后端结果混用。
