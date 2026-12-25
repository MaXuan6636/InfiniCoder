"""上下文与提示词构建（成员 A）。"""

from __future__ import annotations

import yaml
from pathlib import Path

from .llm.tool_parser import format_tool_schemas

DEFAULT_PROMPTS = {
    "system_prompt": (
        "You are InfiniCoder, an autonomous coding agent.\n"
        "{tool_protocol}\n"
        "# Repository map\n{repo_map}\n# Available tools\n{tool_descriptions}\n"
        "{test_hints}# Current task\n{task}\n"
    ),
    "tool_protocol_text": (
        "Emit exactly one tool call per response using "
        '<tool_call>{"name": "...", "arguments": {...}}</tool_call>.'
    ),
    "tool_protocol_native": (
        "Use the native function-calling interface to call the provided tools. "
        "Do not wrap tool calls in <tool_call> text tags."
    ),
    "user_message_template": "Task:\n{task}",
    "no_tool_call_observation": "No valid tool call found. Emit exactly one <tool_call>...</tool_call> block.",
    "no_tool_call_observation_native": "No valid tool call found. Call one of the provided tools using the function-calling interface.",
    "unknown_tool_observation": 'Error: unknown tool "{name}". Available tools: {available}',
    "finish_observation": "Task finished: {summary}",
}


def load_prompts(path: str | Path | None) -> dict:
    prompts = dict(DEFAULT_PROMPTS)
    if path and Path(path).is_file():
        with open(path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
        prompts.update({k: v for k, v in loaded.items() if isinstance(v, str)})
    return prompts


def build_system_prompt(
    prompts: dict,
    repo_map: str,
    tool_schemas: list[dict],
    task: str,
    *,
    native_tools: bool = False,
    suggested_test_commands: list[str] | None = None,
) -> str:
    protocol_key = "tool_protocol_native" if native_tools else "tool_protocol_text"
    # 原生模式已通过 tools 字段提供完整 JSON Schema，系统提示中不再重复文本工具清单，节省上下文预算
    tool_descriptions = (
        "Tools are provided through the native function-calling interface; refer to the tool schemas in the request."
        if native_tools else format_tool_schemas(tool_schemas)
    )
    test_hints = ""
    if suggested_test_commands:
        commands = list(dict.fromkeys(str(cmd) for cmd in suggested_test_commands if cmd))
        if commands:
            test_hints = (
                "\n# Suggested test commands (auto-detected; verify before use)\n"
                + "\n".join(f"- {cmd}" for cmd in commands)
                + "\n\n"
            )
    return prompts["system_prompt"].format(
        repo_map=repo_map,
        tool_descriptions=tool_descriptions,
        task=task,
        tool_protocol=prompts.get(protocol_key) or DEFAULT_PROMPTS[protocol_key],
        test_hints=test_hints,
    )


def truncate_text(text: str, max_chars: int, keep_tail: bool = False) -> str:
    """按字符数截断文本；keep_tail=True 时保留尾部（错误输出通常尾部最关键）。"""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n...[truncated]...\n"
    budget = max(0, max_chars - len(marker))
    if keep_tail:
        return marker + text[-budget:] if budget else marker
    return text[:budget] + marker
