"""OpenAI 兼容 /chat/completions HTTP 客户端的公共实现（成员 C）。

InfiniLMClient（本地 InfiniLM 推理服务）与 CloudLLMClient（云端模型 API）共用本类的请求、
重试、解析与统计逻辑，各自在子类中定义默认配置与后端标识。
仅依赖 Python 标准库。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from .base import LLMClient, LLMResponse
from .tool_parser import normalize_tool_call, parse_tool_calls

# 仅这些参数会透传给 /chat/completions（recipe 私有字段如 stage 不会发送）
_PASSTHROUGH_OPTIONS = ("max_tokens", "temperature", "top_p", "stop", "seed")


class LLMRequestError(RuntimeError):
    pass


class OpenAICompatibleClient(LLMClient):
    backend_name: str = "openai_compatible"
    is_official: bool = False

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 300.0,
        max_retries: int = 2,
        chat_completions_path: str = "/chat/completions",
        default_options: dict | None = None,
        max_tokens_field: str = "max_tokens",
        supports_temperature: bool = True,
        extra_body: dict | None = None,
    ):
        self.base_url = (base_url or "").rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self.chat_completions_path = chat_completions_path
        self.default_options = dict(default_options or {})
        self.max_tokens_field = max_tokens_field
        self.supports_temperature = supports_temperature
        self.extra_body = dict(extra_body or {})

    def _payload(self, messages: list[dict], options: dict) -> dict:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        merged = {**self.default_options, **options}
        for key in _PASSTHROUGH_OPTIONS:
            value = merged.get(key)
            if value is None:
                continue
            if key == "temperature" and not self.supports_temperature:
                continue
            if key == "max_tokens":
                payload[self.max_tokens_field] = value
                continue
            payload[key] = value
        payload.update(self.extra_body)
        return payload

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, payload: dict) -> dict:
        if not self.base_url:
            raise LLMRequestError(f"{type(self).__name__}: base_url is not configured")
        url = self.base_url + self.chat_completions_path
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)

    def generate(self, messages: list[dict], **options: Any) -> LLMResponse:
        payload = self._payload(messages, options)
        last_error: Exception | None = None
        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                data = self._post(payload)
                return self._parse(data, time.perf_counter() - started)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError,
                    LLMRequestError) as exc:
                last_error = exc
                if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500 and exc.code != 429:
                    break  # 客户端错误（鉴权/参数/模型名）重试无意义
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 8))
        raise LLMRequestError(
            f"{type(self).__name__} request failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def _parse(self, data: dict, latency_s: float) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise LLMRequestError(f"response has no choices: {str(data)[:500]}")
        choice = choices[0] or {}
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):  # 少数兼容接口返回分段内容
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        tool_calls: list[dict] = []
        for raw_call in message.get("tool_calls") or []:
            normalized = normalize_tool_call(raw_call)
            if normalized:
                tool_calls.append(normalized)
        if not tool_calls:
            tool_calls = [{"name": c.name, "arguments": c.arguments} for c in parse_tool_calls(content)]
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason", "stop"),
            usage=data.get("usage") or {},
            latency_ms=latency_s * 1000.0,
            raw=data,
        )
