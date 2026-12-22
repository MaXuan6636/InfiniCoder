# InfiniLM 推理服务协议核实笔记

> 用途：记录通过**实读源码**确认的 InfiniLM HTTP / 工具调用契约，供 Agent 客户端与推理服务联调时引用。
> 本文件是 `docs/infinilm_protocol_notes.md` 的建议**markdown 包装版**；若队友仓库里已有同名文件（裸 JSON 片段），
> 请勿直接覆盖，先确认用哪版。本文同时补齐了启动 flag 与已知限制。

## 1. 源码依据

- 仓库：`https://github.com/InfiniTensor/InfiniLM`
- 核实 commit：`1510c26127cefce87056cab15386e75e135e4aad`（2026-12-21T06:30:38Z）
- 实读文件：
  - `python/infinilm/server/inference_server.py`
  - `python/infinilm/server/agent_protocol.py`
  - `python/infinilm/server/tool_parsers/__init__.py`

## 2. HTTP 端点

| Method | Path | 说明 |
|---|---|---|
| GET | `/health` | 返回 `{"status":"healthy"}`，不健康为 503 |
| GET | `/v1/models`、`/models` | OpenAI 风格模型列表 |
| POST | `/v1/chat/completions`、`/chat/completions` | 对话补全 |

## 3. 工具调用契约

**请求**（`tools` 放顶层，不放 `chat_template_kwargs`）：

```json
{"tools": [{"type": "function",
            "function": {"name": "...", "description": "...", "parameters": {}}}],
 "tool_choice": "auto"}
```

- `strict=true` 被拒绝；`parameters` 必须是 JSON Schema，只允许本地 `$ref`。
- `chat_template_kwargs.enable_thinking=false` 会透传给模板；`tools` 不能放在 kwargs 里。

**响应**（parser 开启时）：

```json
{"choices": [{"message": {"role": "assistant", "content": null,
   "tool_calls": [{"id": "call_<hex>", "type": "function",
                   "function": {"name": "...", "arguments": "<JSON 字符串>"}}]},
  "finish_reason": "tool_calls"}]}
```

**回填**：客户端发回 `role:"tool"` + `tool_call_id` + `content`。服务端严格校验 pending id 与 name，
缺失或错配 → 400。服务端**从不执行工具**，闭环全在客户端。

## 4. 错误码

| 状态 | 含义 |
|---|---|
| 400 | invalid_request_error（参数错、回填错配） |
| 502 | invalid_model_output（模型输出畸形工具调用，parser 开启时） |
| 504 | timeout_error（请求超时） |
| 503 | unhealthy |

## 5. 启动 flag（关键，当前 `start_model.sh` 缺失）

```bash
--dtype bfloat16 \
--tool-call-parser qwen3_coder \
--disable-prefix-caching
```

- `--dtype` 默认 float16，必须显式改 bfloat16；
- `--tool-call-parser qwen3_coder` 对应 Qwen3.8 官方 chat template 的 `transform.type=function`；
- `--disable-prefix-caching` 是 Qwen3.5 recurrent 必需。

## 6. 切换到真实 InfiniLM

客户端只依赖 OpenAI 兼容 JSON，切换是 env-only：
`INFINILM_BASE_URL`（可带 `/v1` 后缀）+ `INFINILM_MODEL`（= InfiniLM 服务的 model id，即模型目录 basename）。

## 7. 已知限制

- 生成的工具调用被 max_tokens 截断时，服务端降级为纯 `content`，不产生 `tool_calls`；
- Qwen3.8-27B 是 VLM，`vision_config` 非空即加载视觉塔，纯文本也省不掉显存；
- W4 Marlin 硬校验 NVIDIA，其它平台无 fallback。
