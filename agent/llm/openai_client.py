"""OpenAI 兼容 /chat/completions HTTP 客户端的公共实现（成员 C）。

InfiniLMClient（本地 InfiniLM 推理服务）与 CloudLLMClient（云端模型 API）共用本类的请求、
重试、解析与统计逻辑，各自在子类中定义默认配置与后端标识。
仅依赖 Python 标准库。

当启用流式请求（stream=True）时，客户端按 SSE 解析响应并记录专业推理性能指标：
TTFT（首 token 延迟）、TPOT（每输出 token 耗时）、ITL（token 间延迟）、
decode/output/prefill 吞吐量；服务端若返回普通 JSON，则自动回退为非流式解析。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from ..inference_metrics import percentile
from .base import LLMClient, LLMResponse
from .tool_parser import normalize_tool_call, parse_tool_calls

# 仅这些参数会透传给 /chat/completions（recipe 私有字段如 stage 不会发送）
# tools / tool_choice / chat_template_kwargs 按 InfiniLM 协议放在请求顶层（不塞进 chat_template_kwargs）。
_PASSTHROUGH_OPTIONS = (
    "max_tokens", "temperature", "top_p", "stop", "seed",
    "tools", "tool_choice", "chat_template_kwargs",
)


class LLMRequestError(RuntimeError):
    pass


class LLMHTTPError(LLMRequestError):
    """服务端返回的非 2xx 响应，保留状态码与 InfiniLM 错误类型（error.type）。"""

    def __init__(self, status: int, error_type: str, message: str, body: str = ""):
        self.status = status
        self.error_type = error_type
        self.message = message
        self.body = body
        text = f"HTTP {status} {error_type}: {message}".strip()
        super().__init__(text)


def _parse_error_body(raw: str) -> tuple[str, str]:
    """解析 InfiniLM / OpenAI 风格错误体：{"error": {"message": ..., "type": ...}}。"""
    text = (raw or "").strip()
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return "http_error", text[:500]
    error = data.get("error") if isinstance(data, dict) else data
    if isinstance(error, dict):
        message = str(error.get("message") or error.get("detail") or "")
        error_type = str(error.get("type") or error.get("code") or "http_error")
        return error_type, message or json.dumps(error, ensure_ascii=False)[:500]
    if isinstance(error, str):
        return "http_error", error
    return "http_error", text[:500]


def _round3(value: float | None) -> float | None:
    return round(float(value), 3) if value is not None else None


def _build_timings(
    *,
    measurement: str,
    e2e_ms: float,
    ttft_ms: float | None,
    usage: dict,
    token_times: list[float] | None = None,
) -> dict:
    """计算单次请求的 TTFT/TPOT/ITL 与吞吐量（无可用字段时为 None）。"""
    completion = int(usage.get("completion_tokens", 0) or 0)
    prompt = int(usage.get("prompt_tokens", 0) or 0)
    times = list(token_times or [])
    first = times[0] if times else None
    last = times[-1] if times else None
    decode_window_ms = (last - first) * 1000.0 if first is not None and last is not None and last > first else None
    intervals_ms = [
        (later - earlier) * 1000.0
        for earlier, later in zip(times, times[1:])
        if later >= earlier
    ] if len(times) >= 2 else []
    tpot_ms = None
    if ttft_ms is not None and completion >= 2 and e2e_ms >= ttft_ms:
        tpot_ms = (e2e_ms - ttft_ms) / (completion - 1)
    decode_tps = None
    if completion >= 2 and decode_window_ms and decode_window_ms > 0:
        decode_tps = (completion - 1) / (decode_window_ms / 1000.0)
    output_tps = completion / (e2e_ms / 1000.0) if completion > 0 and e2e_ms > 0 else None
    prefill_tps = prompt / (ttft_ms / 1000.0) if prompt > 0 and ttft_ms and ttft_ms > 0 else None
    return {
        "measurement": measurement,
        "e2e_latency_ms": _round3(e2e_ms),
        "ttft_ms": _round3(ttft_ms),
        "tpot_ms": _round3(tpot_ms),
        "itl_ms_mean": _round3(sum(intervals_ms) / len(intervals_ms)) if intervals_ms else None,
        "itl_ms_p50": _round3(percentile(intervals_ms, 50)) if intervals_ms else None,
        "itl_ms_p95": _round3(percentile(intervals_ms, 95)) if intervals_ms else None,
        "decode_window_ms": _round3(decode_window_ms),
        "decode_tokens_per_s": _round3(decode_tps),
        "output_tokens_per_s": _round3(output_tps),
        "prefill_tokens_per_s": _round3(prefill_tps),
        "stream_chunks": len(times),
    }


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
        stream: bool = False,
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
        self.stream = bool(stream)

    def _payload(self, messages: list[dict], options: dict) -> dict:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        merged = {**self.default_options, **options}
        for key in _PASSTHROUGH_OPTIONS:
            if key == "chat_template_kwargs":
                continue  # 单独按字段合并，避免 extra_body 整体覆盖请求级开关
            value = merged.get(key)
            if value is None:
                continue
            if key == "temperature" and not self.supports_temperature:
                continue
            if key == "max_tokens":
                payload[self.max_tokens_field] = value
                continue
            payload[key] = value
        # extra_body 与请求级 chat_template_kwargs 逐字段合并：请求级优先，其余 extra 字段保留
        extra = dict(self.extra_body or {})
        extra_ctk = extra.pop("chat_template_kwargs", None)
        payload.update(extra)
        ctk: dict[str, Any] = {}
        if isinstance(extra_ctk, dict):
            ctk.update(extra_ctk)
        request_ctk = merged.get("chat_template_kwargs")
        if isinstance(request_ctk, dict):
            ctk.update(request_ctk)
        if ctk:
            payload["chat_template_kwargs"] = ctk
        return payload

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, payload: dict) -> urllib.request.Request:
        if not self.base_url:
            raise LLMRequestError(f"{type(self).__name__}: base_url is not configured")
        url = self.base_url + self.chat_completions_path
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return urllib.request.Request(url, data=body, headers=self._headers(), method="POST")

    @staticmethod
    def _http_error_from(exc: urllib.error.HTTPError) -> LLMHTTPError:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - 错误体读取失败时保留状态码即可
            pass
        error_type, message = _parse_error_body(raw)
        return LLMHTTPError(exc.code, error_type, message, raw)

    def _post(self, payload: dict) -> dict:
        request = self._request(payload)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise self._http_error_from(exc) from exc
        return json.loads(raw)

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """4xx（除 429）为确定性客户端错误，不重试；5xx / 429 / 网络与解析错误可重试。"""
        if isinstance(exc, LLMHTTPError):
            return exc.status == 429 or exc.status >= 500
        return isinstance(
            exc,
            (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, LLMRequestError),
        )

    def generate(self, messages: list[dict], **options: Any) -> LLMResponse:
        stream_override = options.pop("stream", None)
        use_stream = self.stream if stream_override is None else bool(stream_override)
        payload = self._payload(messages, options)
        if use_stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        last_error: Exception | None = None
        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                if use_stream:
                    return self._post_stream(payload, started, attempts=attempt + 1)
                data = self._post(payload)
                return self._parse(data, time.perf_counter() - started, attempts=attempt + 1)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError,
                    LLMRequestError) as exc:
                last_error = exc
                if not self._is_retryable(exc):
                    break
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt, 8))
        if isinstance(last_error, LLMHTTPError):
            raise LLMHTTPError(
                last_error.status,
                last_error.error_type,
                f"failed after {self.max_retries + 1} attempts: {last_error.message}",
                last_error.body,
            ) from last_error
        raise LLMRequestError(
            f"{type(self).__name__} request failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def _post_stream(self, payload: dict, started: float, attempts: int = 1) -> LLMResponse:
        """发送流式请求；若服务端返回普通 JSON 则自动回退为非流式解析。"""
        request = self._request(payload)
        try:
            resp = urllib.request.urlopen(request, timeout=self.timeout_seconds)
        except urllib.error.HTTPError as exc:
            raise self._http_error_from(exc) from exc
        with resp:
            content_type = (resp.headers.get_content_type() or "").lower()
            if content_type != "text/event-stream":
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw)
                return self._parse(data, time.perf_counter() - started, attempts=attempts)

            content_parts: list[str] = []
            tool_acc: dict[int, dict] = {}
            token_times: list[float] = []
            finish_reason = "stop"
            usage: dict = {}
            raw_id = ""
            model_name = self.model
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_text = line[5:].strip()
                elif line.startswith("{"):
                    data_text = line
                else:
                    continue
                if data_text == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("id"):
                    raw_id = str(chunk["id"])
                if chunk.get("model"):
                    model_name = str(chunk["model"])
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                got_token = False
                delta_content = delta.get("content")
                if isinstance(delta_content, str) and delta_content:
                    content_parts.append(delta_content)
                    got_token = True
                for raw_call in delta.get("tool_calls") or []:
                    if not isinstance(raw_call, dict):
                        continue
                    index = raw_call.get("index")
                    if not isinstance(index, int):
                        index = len(tool_acc)
                    current = tool_acc.setdefault(index, {
                        "id": raw_call.get("id") or "",
                        "type": raw_call.get("type") or "function",
                        "function": {"name": "", "arguments": ""},
                    })
                    if raw_call.get("id"):
                        current["id"] = str(raw_call["id"])
                    function = raw_call.get("function") or {}
                    if isinstance(function, dict):
                        name = function.get("name")
                        if isinstance(name, str) and name:
                            if not current["function"]["name"]:
                                current["function"]["name"] = name
                            elif name != current["function"]["name"]:
                                current["function"]["name"] += name
                            got_token = True
                        arguments = function.get("arguments")
                        if isinstance(arguments, str) and arguments:
                            current["function"]["arguments"] += arguments
                            got_token = True
                if got_token:
                    token_times.append(time.perf_counter())

            finished = time.perf_counter()
            content = "".join(content_parts)
            raw_calls = [tool_acc[key] for key in sorted(tool_acc)]
            message: dict[str, Any] = {"role": "assistant", "content": content or None}
            if raw_calls:
                message["tool_calls"] = raw_calls
            tool_calls = self._normalize_tool_calls(message.get("tool_calls") or [], content)
            e2e_ms = (finished - started) * 1000.0
            ttft_ms = (token_times[0] - started) * 1000.0 if token_times else None
            timings = _build_timings(
                measurement="stream" if token_times else "stream_no_tokens",
                e2e_ms=e2e_ms,
                ttft_ms=ttft_ms,
                usage=usage,
                token_times=token_times,
            )
            raw_data = {
                "id": raw_id,
                "object": "chat.completion",
                "model": model_name,
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                "usage": usage,
                "stream": True,
            }
            return LLMResponse(
                content=content,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage,
                latency_ms=e2e_ms,
                raw=raw_data,
                attempts=max(1, int(attempts)),
                timings=timings,
            )

    @staticmethod
    def _normalize_tool_calls(raw_calls: list[dict], content: str) -> list[dict]:
        tool_calls: list[dict] = []
        for raw_call in raw_calls:
            normalized = normalize_tool_call(raw_call)
            if normalized:
                if isinstance(raw_call, dict) and raw_call.get("id"):
                    normalized["id"] = raw_call["id"]  # 原生工具调用回填需要原始 id
                tool_calls.append(normalized)
        if not tool_calls:
            tool_calls = [{"name": c.name, "arguments": c.arguments} for c in parse_tool_calls(content)]
        return tool_calls

    def _parse(self, data: dict, latency_s: float, attempts: int = 1) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise LLMRequestError(f"response has no choices: {str(data)[:500]}")
        choice = choices[0] or {}
        message = choice.get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):  # 少数兼容接口返回分段内容
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        usage = data.get("usage") or {}
        tool_calls = self._normalize_tool_calls(message.get("tool_calls") or [], content)
        latency_ms = latency_s * 1000.0
        timings = _build_timings(
            measurement="non_streaming",
            e2e_ms=latency_ms,
            ttft_ms=None,
            usage=usage,
        )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason", "stop"),
            usage=usage,
            latency_ms=latency_ms,
            raw=data,
            attempts=max(1, int(attempts)),
            timings=timings,
        )
