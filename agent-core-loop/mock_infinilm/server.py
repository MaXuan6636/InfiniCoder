#!/usr/bin/env python3
"""
Mock InfiniLM HTTP service — contract-compatible with InfiniTensor/InfiniLM `main`.

This is NOT a model. It is a deterministic stub that reproduces the exact
server-side contract verified by reading the InfiniLM source:

  python/infinilm/server/inference_server.py
  python/infinilm/server/agent_protocol.py
  python/infinilm/server/tool_parsers/__init__.py

Endpoints (identical to the real server):
  GET  /health            -> {"status": "healthy"} (503 when unhealthy)
  GET  /v1/models, /models -> OpenAI-style model list
  POST /v1/chat/completions, /chat/completions

Request contract reproduced:
  - tools: [{type:"function", function:{name, description, parameters}}]
  - chat_template_kwargs: {...} (accepted; enable_thinking preserved)
  - role:"tool" messages MUST carry a tool_call_id that matches a pending
    assistant tool_call, and `name` must match. Missing/mismatch -> 400.
    This is the exact validation in prepare_agent_request().

Response contract reproduced:
  - assistant tool_calls: [{id:"call_<hex>", type:"function",
                            function:{name, arguments:"<json string>"}}]
  - finish_reason:"tool_calls"
  - usage:{prompt_tokens, completion_tokens, total_tokens}

Error contract reproduced:
  - 400 invalid_request_error (missing messages, bad tool backfill)
  - 502 invalid_model_output  (MOCK_FAIL_MODE=malformed)
  - 504 timeout_error         (MOCK_FAIL_MODE=timeout)

The scripted conversation exercises one full agent iteration:
  turn 1 -> tool_calls(repo_scan)
  turn 2 -> tool_calls(patch, diff #1 fixing only `add`)
  turn 3 -> tool_calls(runner)  -> test FAILS on `multiply`
  turn 4 -> tool_calls(patch, diff #2 fixing `multiply`)
  turn 5 -> tool_calls(runner)  -> test PASSES
  turn 6 -> final text answer

Start:
  MOCK_DEMO_REPO=<path> MOCK_LOG_FILE=<path> python -m mock_infinilm.server --port 8000
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

MODEL_ID = os.environ.get("MOCK_MODEL", "mock-Qwen3.8-27B")
DEMO_REPO = os.environ.get("MOCK_DEMO_REPO", "")
FAIL_MODE = os.environ.get("MOCK_FAIL_MODE", "")
LOG_FILE = os.environ.get("MOCK_LOG_FILE", "")

TOOL_SCHEMAS: dict[str, dict] = {}


def log(line: str) -> None:
    sys.stderr.write(line.rstrip() + "\n")
    sys.stderr.flush()
    if LOG_FILE:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as fh:
                fh.write(line.rstrip() + "\n")
        except OSError:
            pass


def est_tokens(obj) -> int:
    return max(1, len(json.dumps(obj, ensure_ascii=False)) // 4)


# ---------------------------------------------------------------------------
# Diff construction — generated from the live demo repo with difflib so that
# `git apply` always succeeds regardless of exact whitespace/newlines.
# ---------------------------------------------------------------------------

def _build_diffs() -> tuple[str, str]:
    if not DEMO_REPO:
        return ("", "")
    path = os.path.join(DEMO_REPO, "solution.py")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            original = fh.read()
    except OSError:
        return ("", "")

    fixed_add = original.replace("return a - b", "return a + b", 1)
    fixed_both = fixed_add.replace(
        "def multiply(a, b):\n    return a + b",
        "def multiply(a, b):\n    return a * b",
        1,
    )

    def unified(old: str, new: str) -> str:
        body = "".join(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile="a/solution.py",
                tofile="b/solution.py",
            )
        )
        return "diff --git a/solution.py b/solution.py\n" + body

    return unified(original, fixed_add), unified(fixed_add, fixed_both)


DIFF_1, DIFF_2 = _build_diffs()


# ---------------------------------------------------------------------------
# Protocol validation — mirrors prepare_agent_request() in agent_protocol.py
# ---------------------------------------------------------------------------

def validate_backfill(messages: list) -> None:
    pending: dict[str, str] = {}
    seen: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("messages must contain objects")
        role = msg.get("role")
        if role == "tool":
            call_id = msg.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in pending:
                raise ValueError("Tool result has no pending tool_call_id")
            name = pending.pop(call_id)
            if msg.get("name", name) != name:
                raise ValueError("Tool result name does not match its call")
        elif pending:
            raise ValueError("Missing tool results before next message")

        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                raise ValueError("tool_calls must be an array of objects")
            cid = call.get("id")
            if not isinstance(cid, str) or not cid or cid in seen:
                raise ValueError("Tool call IDs must be nonempty and unique")
            if call.get("type") != "function":
                raise ValueError("Only function tool calls are supported")
            fn = call.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                raise ValueError("Invalid function tool call")
            seen.add(cid)
            pending[cid] = fn["name"]

    if pending:
        raise ValueError("Missing tool results")


# ---------------------------------------------------------------------------
# Scripted decision logic — state inferred purely from message history
# ---------------------------------------------------------------------------

def tool_call(name: str, arguments: dict) -> dict:
    return {
        "id": "call_" + uuid.uuid4().hex,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


def last_tool_payload(messages: list) -> dict:
    """Read a tool result, accepting both raw JSON (this chain's original
    format) and InfiniCoder's ToolResult.render() text '[tool ok]\\n{json}'."""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "tool":
            raw = msg.get("content", "")
            if not isinstance(raw, str):
                continue
            candidates = [raw]
            # Our observation appends '__result_json: {..}' as the last line;
            # also accept a bare JSON line from ToolResult.render()/raw JSON.
            for line in reversed(raw.splitlines()):
                line = line.strip()
                if line.startswith("__result_json:"):
                    candidates.append(line.split(":", 1)[1].strip())
                elif line.startswith("{"):
                    candidates.append(line)
            for candidate in candidates:
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                except ValueError:
                    continue
    return {}


def decide(messages: list):
    """Return (message, finish_reason)."""
    n_calls = 0
    for msg in messages:
        if isinstance(msg, dict):
            n_calls += len(msg.get("tool_calls") or [])

    if n_calls == 0:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call("repo_scan", {"path": "."})],
        }, "tool_calls"

    if n_calls == 1:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call("patch", {"diff": DIFF_1})],
        }, "tool_calls"

    if n_calls == 2:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                tool_call("runner", {"command": "python -m unittest test_solution -v"})
            ],
        }, "tool_calls"

    if n_calls == 3:
        payload = last_tool_payload(messages)
        log(f"[mock] decide n_calls=3 last_tool_exit={payload.get('exit_code', 0)!r} "
            f"payload_keys={list(payload)[:5]}")
        if payload.get("exit_code", 0) != 0:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [tool_call("patch", {"diff": DIFF_2})],
            }, "tool_calls"
        return {
            "role": "assistant",
            "content": "All tests passed; task complete.",
        }, "stop"

    if n_calls == 4:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                tool_call("runner", {"command": "python -m unittest test_solution -v"})
            ],
        }, "tool_calls"

    if n_calls == 5:
        payload = last_tool_payload(messages)
        status = "passed" if payload.get("exit_code", 0) == 0 else "failed"
        return {
            "role": "assistant",
            "content": f"Final verification: tests {status}. Task finished.",
        }, "stop"

    return {
        "role": "assistant",
        "content": "Task finished (iteration budget reached).",
    }, "stop"


def completion_response(request_id: str, message: dict, finish_reason: str,
                        messages: list, tools: list) -> dict:
    prompt_tokens = est_tokens(messages) + est_tokens(tools)
    completion_tokens = est_tokens(message)
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "system_fingerprint": None,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # keep stderr clean; we log ourselves
        pass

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
            self._send(200, {
                "object": "list",
                "data": [{
                    "id": MODEL_ID,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "infinilm",
                }],
            })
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
            self._send(400, {"error": "Invalid JSON"})
            return
        if not isinstance(data, dict):
            self._send(400, {"error": "Request must be an object"})
            return

        messages = data.get("messages")
        if not messages:
            if data.get("prompt"):
                messages = [{"role": "user", "content": data["prompt"]}]
            else:
                self._send(400, {
                    "error": {"message": "No message provided",
                              "type": "invalid_request_error"}
                })
                return
        if not isinstance(messages, list):
            self._send(400, {
                "error": {"message": "messages must be an array",
                          "type": "invalid_request_error"}
            })
            return

        log(f"[mock] POST {path} messages={len(messages)} "
            f"tools={len(data.get('tools') or [])} "
            f"kwargs={json.dumps(data.get('chat_template_kwargs') or {}, ensure_ascii=False)}")

        if FAIL_MODE == "malformed":
            self._send(502, {
                "error": {"message": "invalid tool call syntax",
                          "type": "invalid_model_output"}
            })
            return
        if FAIL_MODE == "timeout":
            self._send(504, {
                "error": {"message": "Request deadline exceeded",
                          "type": "timeout_error"}
            })
            return

        try:
            validate_backfill(messages)
        except ValueError as exc:
            self._send(400, {
                "error": {"message": str(exc), "type": "invalid_request_error"}
            })
            return

        message, finish_reason = decide(messages)
        request_id = "cmpl-" + uuid.uuid4().hex
        self._send(200, completion_response(
            request_id, message, finish_reason, messages, data.get("tools") or []
        ))


def main() -> int:
    parser = argparse.ArgumentParser(description="Mock InfiniLM HTTP service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    log(f"[mock] starting on {args.host}:{args.port} model={MODEL_ID} "
        f"demo_repo={DEMO_REPO or '<unset>'}")
    log(f"[mock] diff1_len={len(DIFF_1)} diff2_len={len(DIFF_2)} "
        f"fail_mode={FAIL_MODE or 'none'}")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
