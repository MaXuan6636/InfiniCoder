"""脚本化本地 InfiniLM HTTP 模拟服务（成员 C 离线演示/测试复用）。

复用 devtools/mock_infinilm_server.py 中的原生工具回填校验与响应结构，
按顺序返回预设的对话响应，并把收到的每个请求 JSON 保存在 `requests` 中。
仅监听 127.0.0.1 临时端口，不访问任何外部服务，也不使用凭据。
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MOCK_PATH = _PROJECT_ROOT / "devtools" / "mock_infinilm_server.py"
_spec = importlib.util.spec_from_file_location("mock_infinilm_server", _MOCK_PATH)
MOCK_SERVER = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MOCK_SERVER)


def _est_tokens(obj) -> int:
    return max(1, len(json.dumps(obj, ensure_ascii=False)) // 4)


class ScriptedInfiniLMService:
    """按脚本顺序返回响应的本地 OpenAI 兼容服务。"""

    def __init__(self, script: list[dict] | None = None, model_id: str = "mock-Qwen3.8-27B", host: str = "127.0.0.1"):
        self.script = list(script or [])
        self.model_id = model_id
        self.host = host
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def root_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def base_url(self) -> str:
        return self.root_url + "/v1"

    def start(self) -> "ScriptedInfiniLMService":
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _send(self, status: int, payload: dict) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == "/health":
                    self._send(200, {"status": "healthy"})
                elif path in ("/v1/models", "/models"):
                    self._send(200, {"object": "list", "data": [{
                        "id": service.model_id, "object": "model", "created": int(time.time()), "owned_by": "infinilm",
                    }]})
                else:
                    self._send(404, {"error": "Not found"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                if path not in ("/v1/chat/completions", "/chat/completions"):
                    self._send(404, {"error": "Not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    data = json.loads(self.rfile.read(length).decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    self._send(400, {"error": {"message": "Invalid JSON", "type": "invalid_request_error"}})
                    return
                with service._lock:
                    index = len(service.requests)
                    service.requests.append(json.loads(json.dumps(data, ensure_ascii=False)))
                messages = data.get("messages")
                if not messages:
                    self._send(400, {"error": {"message": "No message provided", "type": "invalid_request_error"}})
                    return
                try:
                    MOCK_SERVER.validate_backfill(messages)
                except ValueError as exc:
                    self._send(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
                if index < len(service.script):
                    item = dict(service.script[index])
                else:
                    item = {"tool_calls": [{"name": "finish", "arguments": {"summary": "scripted finish", "status": "success"}}]}
                if item.get("status", 200) != 200:
                    self._send(int(item["status"]), {
                        "error": {"message": item.get("message", "scripted error"),
                                  "type": item.get("error_type", "server_error")},
                    })
                    return
                script_tool_calls = item.get("tool_calls") or []
                message: dict = {"role": "assistant", "content": item.get("content")}
                if script_tool_calls:
                    built_calls = []
                    for call_index, call in enumerate(script_tool_calls):
                        arguments = call.get("arguments", {})
                        if not isinstance(arguments, str):
                            arguments = json.dumps(arguments, ensure_ascii=False)
                        built_calls.append({
                            "id": call.get("id") or f"call_script_{index}_{call_index}_{uuid.uuid4().hex[:6]}",
                            "type": "function",
                            "function": {"name": call["name"], "arguments": arguments},
                        })
                    message["tool_calls"] = built_calls
                    finish_reason = item.get("finish_reason", "tool_calls")
                else:
                    finish_reason = item.get("finish_reason", "stop")
                usage = item.get("usage")
                if usage is None:
                    prompt_tokens = _est_tokens(messages) + _est_tokens(data.get("tools") or [])
                    completion_tokens = _est_tokens(message)
                    usage = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    }
                payload = {
                    "id": "cmpl-" + uuid.uuid4().hex,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": service.model_id,
                    "choices": [{
                        "index": 0,
                        "message": message,
                        "logprobs": None,
                        "finish_reason": finish_reason,
                    }],
                    "usage": usage,
                }
                self._send(200, payload)

        self._server = ThreadingHTTPServer((self.host, 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "ScriptedInfiniLMService":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
