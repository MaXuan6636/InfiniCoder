"""工具调用解析与校验。

模型无关的文本协议：模型在回复中给出
    <tool_call>
    {"name": "read_file", "arguments": {"path": "a.py"}}
    </tool_call>
兼容 ```json 代码块、整条消息即 JSON 对象的写法，
以及部分 DeepSeek 模型自行输出的 DSML 格式（<｜｜DSML｜｜ invoke name="...">...）。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

# DSML 标记：<｜｜DSML｜｜ invoke ...> / </｜｜DSML｜｜ invoke>（兼容全角 ｜ 与 ASCII |）
_DSML = r"[｜|]+\s*DSML\s*[｜|]+"
_DSML_INVOKE_RE = re.compile(
    rf"<(/?){_DSML}\s*invoke\b([^>]*)>(.*?)</{_DSML}\s*invoke>", re.DOTALL | re.IGNORECASE
)
_DSML_PARAM_RE = re.compile(
    rf"<{_DSML}\s*parameter\b([^>]*?)(?:/>|>(.*?)</{_DSML}\s*parameter>)", re.DOTALL | re.IGNORECASE
)


def _dsml_attr(attrs: str, attr: str) -> str | None:
    match = re.search(rf"""{attr}\s*=\s*(?:"([^"]*)"|'([^']*)')""", attrs)
    if not match:
        return None
    return match.group(1) if match.group(1) is not None else match.group(2)


def _dsml_param_value(attrs: str, raw_value: str) -> object:
    """string="true" 时保持字符串；否则尝试按 JSON 解析数字/布尔/列表等类型。"""
    is_string = (_dsml_attr(attrs, "string") or "").lower() == "true"
    value = raw_value or ""
    if is_string:
        return value
    stripped = value.strip()
    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def parse_dsml_tool_calls(text: str) -> list[ParsedToolCall]:
    """解析 DeepSeek DSML 形式的工具调用（支持单条回复中多个 invoke）。"""
    if not text or "DSML" not in text:
        return []
    calls: list[ParsedToolCall] = []
    for match in _DSML_INVOKE_RE.finditer(text):
        if match.group(1) == "/":  # 跳过闭合标签（正常不会匹配到）
            continue
        attrs, body = match.group(2), match.group(3)
        name = _dsml_attr(attrs, "name")
        if not name:
            continue
        arguments: dict = {}
        for param in _DSML_PARAM_RE.finditer(body):
            param_attrs = param.group(1)
            param_name = _dsml_attr(param_attrs, "name")
            if not param_name:
                continue
            arguments[param_name] = _dsml_param_value(param_attrs, param.group(2) or "")
        calls.append(ParsedToolCall(name=name.strip(), arguments=arguments))
    return calls


@dataclass
class ParsedToolCall:
    name: str
    arguments: dict


def _coerce(data: object) -> list[ParsedToolCall] | None:
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return None
    calls: list[ParsedToolCall] = []
    for item in data:
        if not isinstance(item, dict):
            return None
        name = item.get("name") or item.get("tool")
        arguments = item.get("arguments", item.get("args", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                return None
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return None
        calls.append(ParsedToolCall(name=name.strip(), arguments=arguments))
    return calls


def parse_tool_calls(text: str) -> list[ParsedToolCall]:
    """解析模型回复中的工具调用；无法解析时返回空列表。"""
    if not text:
        return []
    dsml_calls = parse_dsml_tool_calls(text)
    if dsml_calls:
        return dsml_calls
    candidates: list[str] = [m.group(1) for m in _TAG_RE.finditer(text)]
    candidates += [m.group(1) for m in _FENCE_RE.finditer(text)]
    candidates.append(text.strip())

    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        calls = _coerce(data)
        if calls:
            return calls
    return []


def normalize_tool_call(raw: dict) -> dict | None:
    """将 OpenAI 风格 tool_call（含 json.loads(arguments)）标准化为 {name, arguments}。"""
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


def format_tool_schemas(schemas: list[dict]) -> str:
    """将工具定义渲染为提示词中的工具说明。"""
    lines: list[str] = []
    for schema in schemas:
        params = schema.get("parameters", {})
        props = params.get("properties", {})
        required = set(params.get("required", []))
        sig_parts = []
        for key, spec in props.items():
            suffix = "" if key in required else "?"
            sig_parts.append(f"{key}{suffix}: {spec.get('type', 'any')}")
        lines.append(f"- {schema['name']}({', '.join(sig_parts)}): {schema.get('description', '')}")
    return "\n".join(lines)
