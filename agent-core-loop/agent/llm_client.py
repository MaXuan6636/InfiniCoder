"""OpenAI-compatible HTTP client for InfiniLM, with InfiniCoder-compatible
`generate()` interface.

Two request modes are supported:
  1. native tools (this chain's default): `tools` at top level, rely on
     InfiniLM's --tool-call-parser qwen3_coder to emit OpenAI tool_calls;
  2. text protocol (InfiniCoder default): no `tools` sent, the model emits
     <tool_call>{"name":...,"arguments":{...}}</tool_call> in content, which is
     parsed locally by compat.parse_text_tool_calls().

The request shape in native mode matches what prepare_agent_request() in
InfiniLM's agent_protocol.py validates:
  - tools at top level (not inside chat_template_kwargs)
  - tool_choice auto
  - chat_template_kwargs.enable_thinking = False
  - role:"tool" results carrying tool_call_id are appended by main.py
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from .compat import LLMResponse, normalize_tool_call, parse_text_tool_calls
from .config import Config


class ServiceUnavailable(Exception):
    """Maps to exit code 2 / InfiniCoder status 'blocked'."""


class ProtocolError(Exception):
    """Maps to exit code 4 (malformed tool patch from model/server)."""


def health_check(cfg: Config) -> bool:
    url = cfg.base_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            return payload.get("status") == "healthy"
    except Exception:
        return False


class LLMClient:
    backend_name: str = "unknown"
    is_official: bool = False

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.url = cfg.base_url.rstrip("/") + "/" + cfg.chat_path.lstrip("/")
        self.backend_name = cfg.backend_name
        self.is_official = cfg.is_official

    # ---------- low-level request ----------

    def _payload(self, messages: list[dict], tools: list[dict] | None,
                 options: dict | None) -> dict:
        opts = dict(options or {})
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        # teammate's openai_client passes through only these fields
        for key in ("temperature", "top_p", "stop", "seed"):
            value = opts.get(key)
            if value is not None:
                if key == "temperature" and not self.cfg.supports_temperature:
                    continue
                payload[key] = value
        max_tokens = opts.get("max_tokens", self.cfg.max_new_tokens)
        payload[self.cfg.max_tokens_field] = max_tokens
        payload["stream"] = False
        payload.update(self.cfg.extra_body)
        return payload

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")

        last_error: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="replace")
                if exc.code == 504:
                    raise ServiceUnavailable(f"timeout 504: {raw}") from exc
                if exc.code == 502:
                    raise ProtocolError(f"invalid model output 502: {raw}") from exc
                # 4xx client errors are not retryable (mirrors teammate's client)
                if 400 <= exc.code < 500:
                    raise ServiceUnavailable(f"HTTP {exc.code}: {raw}") from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
            if attempt < self.cfg.max_retries:
                time.sleep(min(2 ** attempt, 2))

        raise ServiceUnavailable(f"cannot reach {self.url}: {last_error}")

    # ---------- InfiniCoder-compatible interface ----------

    def generate(self, messages: list[dict], **options: Any) -> LLMResponse:
        """Teammate contract: LLMClient.generate(messages, **options) -> LLMResponse."""
        tools = options.pop("tools", None)
        started = time.perf_counter()
        data = self._post(self._payload(messages, tools, options))
        choices = data.get("choices") or []
        if not choices:
            raise ProtocolError(f"empty choices in response: {str(data)[:500]}")
        choice = choices[0] or {}
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )

        calls: list[dict] = []
        for raw_call in message.get("tool_calls") or []:
            normalized = normalize_tool_call(raw_call)
            if normalized:
                # keep the server-issued id so role:"tool" backfill validates
                if isinstance(raw_call, dict) and raw_call.get("id"):
                    normalized["id"] = raw_call["id"]
                calls.append(normalized)
        if not calls:
            # InfiniCoder text protocol fallback (their clients never send `tools`)
            calls = parse_text_tool_calls(content)

        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            tool_calls=calls,
            finish_reason=choice.get("finish_reason", "stop"),
            usage=usage,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            raw=data,
        )

    # ---------- original interface (kept for this chain's main.py) ----------

    def chat(self, messages: list[dict], tools: list[dict], logger: Any,
             iteration: int) -> tuple[dict, dict]:
        """Legacy shape: returns (OpenAI message, usage dict)."""
        response = self.generate(
            messages, tools=tools,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            max_tokens=self.cfg.max_new_tokens,
        )
        openai_calls = []
        for index, call in enumerate(response.tool_calls):
            raw = (response.raw.get("choices") or [{}])[0].get("message", {}).get("tool_calls")
            if raw and index < len(raw) and normalize_tool_call(raw[index]):
                openai_calls.append(raw[index])
            else:
                openai_calls.append({
                    "id": f"call_text_{iteration}_{index}",
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                    },
                })
        message: dict[str, Any] = {"role": "assistant", "content": response.content}
        if openai_calls:
            message["tool_calls"] = openai_calls

        usage = response.usage
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))

        logger.log(
            "llm_call",
            iteration=iteration,
            model=(response.raw.get("model") or self.cfg.model),
            finish_reason=response.finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=round(response.latency_ms, 3),
            has_tool_calls=bool(openai_calls),
            tool_protocol="native" if any("function" in c for c in openai_calls) else (
                "text" if openai_calls else "none"
            ),
        )
        logger.total_tokens += total_tokens
        logger.total_latency_ms += response.latency_ms
        return message, usage
