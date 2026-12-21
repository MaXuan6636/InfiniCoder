"""Compatibility layer for teammate A's InfiniCoder contracts.

InfiniCoder (https://github.com/MaXuan6636/InfiniCoder) defines:
  LLMClient.generate(messages, **options) -> LLMResponse
  ToolExecutor.execute(name, arguments) -> ToolResult
  run_agent(repo_path, task_file, output_dir) -> RunResult
and a model-output protocol of <tool_call>{"name":...,"arguments":{...}}</tool_call>.

This module reproduces those shapes without importing InfiniCoder (so our two
codebases stay independent), and lets this chain consume InfiniCoder-style
mock scripts and tool calls natively.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

# --- LLM interface (matches agent/llm/base.py in InfiniCoder) ---


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # [{"name": str, "arguments": dict}]
    finish_reason: str = "stop"
    usage: dict = field(default_factory=dict)
    latency_ms: float = 0.0
    raw: Any = None


@dataclass
class RunResult:
    status: str
    reason: str = ""
    summary: str = ""
    state: str = ""
    steps: int = 0
    exit_code: int = 0              # native exit code (this chain's documented contract)
    backend: str = "unknown"
    is_official_backend: bool = False
    output_files: list[str] = field(default_factory=list)
    compat_exit_code: int = 0       # InfiniCoder EXIT_CODES mapping
    compat_status: str = "success"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "summary": self.summary,
            "final_state": self.state,
            "steps": self.steps,
            "exit_code": self.exit_code,
            "backend": self.backend,
            "is_official_backend": self.is_official_backend,
            "output_files": self.output_files,
            # InfiniCoder-compatible view; their harness reads these fields.
            "compat": {
                "status": self.compat_status,
                "exit_code": self.compat_exit_code,
            },
        }


# InfiniCoder: EXIT_CODES = {success:0, partial:0, blocked:3,
#                            budget_exhausted:1, max_steps_exhausted:1, error:4}
STATUS_TO_COMPAT = {
    # status values InfiniCoder itself uses (e.g. from the finish tool)
    "success": ("success", 0),
    "partial": ("partial", 0),
    "blocked": ("blocked", 3),
    # status values native to this chain
    "passed": ("success", 0),
    "completed": ("partial", 0),
    "service_unavailable": ("blocked", 3),
    "repo_not_found": ("blocked", 3),
    "task_not_found": ("blocked", 3),
    "repair_limit": ("max_steps_exhausted", 1),
    "iteration_limit": ("max_steps_exhausted", 1),
    "protocol_error": ("error", 4),
    "malformed_arguments": ("error", 4),
    "arguments_not_object": ("error", 4),
    "patch_exception": ("error", 4),
    "unexpected_exception": ("error", 4),
}


def compat_view(status: str) -> tuple[str, int]:
    return STATUS_TO_COMPAT.get(status, ("error", 4))


# --- Tool-call text protocol (matches agent/llm/tool_parser.py) ---

_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _coerce_calls(data: Any) -> list[dict]:
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []
    calls: list[dict] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("tool")
        arguments = item.get("arguments", item.get("args", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                continue
        if isinstance(name, str) and name.strip() and isinstance(arguments, dict):
            calls.append({"name": name.strip(), "arguments": arguments})
    return calls


def parse_text_tool_calls(text: str) -> list[dict]:
    """Parse InfiniCoder's text tool protocol from model content."""
    if not text:
        return []
    candidates = [m.group(1) for m in _TAG_RE.finditer(text)]
    candidates += [m.group(1) for m in _FENCE_RE.finditer(text)]
    candidates.append(text.strip())
    for candidate in candidates:
        candidate = (candidate or "").strip()
        if not candidate:
            continue
        try:
            calls = _coerce_calls(json.loads(candidate))
        except json.JSONDecodeError:
            continue
        if calls:
            return calls
    return []


def normalize_tool_call(raw: dict) -> dict | None:
    """OpenAI tool_call -> InfiniCoder {name, arguments}."""
    try:
        name = raw.get("name") or (raw.get("function") or {}).get("name")
        arguments = raw.get("arguments")
        if arguments is None and "function" in raw:
            arguments = raw["function"].get("arguments")
        if isinstance(arguments, str):
            arguments = json.loads(arguments or "{}")
        if not name or not isinstance(arguments, dict):
            return None
        return {"name": str(name), "arguments": arguments}
    except (json.JSONDecodeError, TypeError, AttributeError):
        return None


def to_openai_call(call: dict, index: int = 0) -> dict:
    """InfiniCoder {name, arguments} -> OpenAI tool_call for role:tool backfill."""
    return {
        "id": "call_" + f"{int(time.time() * 1000):x}" + f"{index:x}",
        "type": "function",
        "function": {
            "name": call["name"],
            "arguments": json.dumps(call.get("arguments", {}), ensure_ascii=False),
        },
    }


# --- Tool interface (matches agent/tools/base.py in InfiniCoder) ---


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    error: str = ""
    duration_ms: float = 0.0
    metadata: dict = field(default_factory=dict)

    def render(self) -> str:
        parts = []
        if self.error:
            parts.append(f"ERROR: {self.error}")
        if self.output:
            parts.append(self.output)
        if not parts:
            parts.append("(no output)")
        return f"[tool {'ok' if self.ok else 'failed'}]\n" + "\n".join(parts)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "output": self.output,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 3),
            "metadata": self.metadata,
        }


def format_tool_schemas(schemas: list[dict]) -> str:
    lines: list[str] = []
    for schema in schemas:
        params = schema.get("parameters", {})
        props = params.get("properties", {})
        required = set(params.get("required", []))
        sig = []
        for key, spec in props.items():
            suffix = "" if key in required else "?"
            sig.append(f"{key}{suffix}: {spec.get('type', 'any')}")
        lines.append(f"- {schema['name']}({', '.join(sig)}): {schema.get('description', '')}")
    return "\n".join(lines)
