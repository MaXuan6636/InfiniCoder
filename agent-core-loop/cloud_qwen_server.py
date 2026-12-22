#!/usr/bin/env python3
"""Qwen server for Hengyuan Cloud (has GPU + 64GB RAM).

Two modes via QWEN_MODEL_PATH:
  - Qwen2.5-7B-Instruct (fp16 on GPU)  -> my / real case verification
  - (later) point Agent at teammate C's InfiniLM instead; this server is optional

Exposes OpenAI-compatible /health /v1/models /v1/chat/completions with
tolerant tool-call parsing (small/medium models add garbage prefixes).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

MODEL_PATH = os.environ.get("QWEN_MODEL_PATH", "")
MODEL_ID = os.environ.get("QWEN_MODEL_ID", "qwen2.5-7b-cloud")
PORT = int(os.environ.get("QWEN_PORT", "8000"))
MAX_NEW_TOKENS = int(os.environ.get("QWEN_MAX_NEW_TOKENS", "512"))
DEVICE = os.environ.get("QWEN_DEVICE", "cuda")  # cuda on cloud, cpu fallback

_tokenizer = None
_model = None
_device = None

_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def load_model():
    global _tokenizer, _model, _device
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not MODEL_PATH:
        raise RuntimeError("QWEN_MODEL_PATH not set")
    _device = "cuda" if (DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[qwen-cloud] loading {MODEL_PATH} device={_device} "
          f"cuda={torch.cuda.is_available()}", flush=True)
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    dtype = torch.float16 if _device == "cuda" else torch.float32
    try:
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, trust_remote_code=True, dtype=dtype, low_cpu_mem_usage=True,
        )
    except TypeError:
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, trust_remote_code=True, torch_dtype=dtype, low_cpu_mem_usage=True,
        )
    _model.to(_device)
    _model.eval()
    print("[qwen-cloud] model loaded", flush=True)


def build_messages(payload: dict) -> list[dict]:
    messages = payload.get("messages") or []
    tools = payload.get("tools") or []
    if not tools:
        return messages
    lines = ["You are a coding agent. You MUST call tools to act on the repository."]
    lines.append("CRITICAL RULES:")
    lines.append("- Emit EXACTLY ONE <tool_call> per response. Never two in one response.")
    lines.append("- To edit an existing file, ALWAYS use apply_patch with exact old/new strings copied verbatim from repo_scan. Do NOT use patch with unified diffs.")
    lines.append("- NEVER create a file that already exists. textkit.py already exists.")
    lines.append("- Sequence: repo_scan -> apply_patch -> runner -> finish. One tool per turn.")
    lines.append("Available tools:")
    for t in tools:
        fn = t.get("function", {}) if isinstance(t, dict) else {}
        params = fn.get("parameters", {})
        props = params.get("properties", {})
        required = set(params.get("required", []))
        args = ", ".join(
            f"{k}{'' if k in required else '?'}:{v.get('type','any')}"
            for k, v in props.items()
        )
        lines.append(f"- {fn.get('name','?')}({args}): {fn.get('description','')}")
    lines.append('Format: <tool_call>{"name": "TOOL", "arguments": { ... }}</tool_call>')
    lines.append("When the task is fully done, call finish with a summary.")
    tool_text = "\n".join(lines)
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = (msgs[0].get("content") or "") + "\n\n" + tool_text
    else:
        msgs.insert(0, {"role": "system", "content": tool_text})
    return msgs


def parse_calls(text: str) -> list[dict]:
    """Parse at most ONE tool call per response.

    Handles: <tool_call>{json}</tool_call>, bare JSON, JSON with raw newlines
    inside strings (strict=False), and a model emitting two calls by taking
    only the first (we enforce one-call-per-response in the prompt).
    """
    dec = json.JSONDecoder()
    candidates = []

    # 1) Prefer the content of <tool_call> tags.
    for m in _TAG_RE.finditer(text):
        candidates.append(m.group(1).strip())
    # 2) If a tag is unterminated (model emits two <tool_call> but no closing),
    #    take the slice from the first tag up to the next tag.
    starts = [m.start() for m in re.finditer(r"<tool_call>", text, re.IGNORECASE)]
    if starts and not candidates:
        end = starts[1] if len(starts) > 1 else len(text)
        candidates.append(text[starts[0] + len("<tool_call>"):end].strip())
    elif starts:
        # also add the raw slice after the first tag for robustness
        end = starts[1] if len(starts) > 1 else len(text)
        candidates.append(text[starts[0] + len("<tool_call>"):end].strip())
    # 3) Fallback: any JSON object starting with {"name".
    for m in re.finditer(r'\{"name"', text):
        candidates.append(text[m.start():].strip())

    for raw in candidates:
        if not raw:
            continue
        # raw_decode tolerates trailing junk (e.g. a second tool call).
        try:
            data, _ = dec.raw_decode(raw)
        except ValueError:
            # retry allowing raw control chars inside JSON strings
            try:
                data, _ = json.JSONDecoder(strict=False).raw_decode(raw)
            except ValueError:
                continue
        if not isinstance(data, dict):
            continue
        name = data.get("name") or data.get("tool")
        args = data.get("arguments", data.get("args", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args, strict=False)
            except ValueError:
                continue
        if isinstance(name, str) and isinstance(args, dict):
            return [{"id": "call_" + uuid.uuid4().hex, "type": "function",
                     "function": {"name": name,
                                  "arguments": json.dumps(args, ensure_ascii=False)}}]
    return []


def generate(messages: list[dict], max_new_tokens: int) -> str:
    import torch
    text = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer([text], return_tensors="pt").to(_device)
    with torch.no_grad():
        out = _model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=_tokenizer.eos_token_id,
        )
    new = out[0][inputs["input_ids"].shape[1]:]
    return _tokenizer.decode(new, skip_special_tokens=True).strip()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            self._send(200, {"status": "healthy" if _model is not None else "unhealthy"})
        elif path in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "created": int(time.time()),
                 "owned_by": "cloud-qwen"}]})
        else:
            self._send(404, {"error": "Not found"})

    def do_POST(self):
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
        if _model is None:
            self._send(503, {"error": "model not loaded"})
            return
        messages = build_messages(data)
        max_new = int(data.get("max_tokens") or data.get("max_completion_tokens") or MAX_NEW_TOKENS)
        started = time.time()
        try:
            content = generate(messages, max_new)
        except Exception as exc:
            self._send(500, {"error": str(exc)})
            return
        calls = parse_calls(content)
        visible = _TAG_RE.sub("", content).strip()
        message = {"role": "assistant", "content": visible or None}
        if calls:
            message["tool_calls"] = calls
        in_tok = len(_tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        out_tok = len(_tokenizer.encode(content))
        print(f"[qwen-cloud] {time.time()-started:.1f}s calls={[c['function']['name'] for c in calls]}", flush=True)
        self._send(200, {
            "id": "cmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_ID,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok,
                      "total_tokens": in_tok + out_tok},
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    load_model()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[qwen-cloud] serving on 0.0.0.0:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
