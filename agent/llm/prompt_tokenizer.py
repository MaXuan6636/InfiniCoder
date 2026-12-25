"""Prompt Token 精确计数（成员 C）。

复用模型同版本 tokenizer 与 Qwen 聊天模板，对最终发送的 messages + tools 计数，
返回 (tokens, count_source)。未配置 tokenizer 时由调用方回退 estimated_bytes。
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger("infinicoder")

TOKENIZER_SOURCE = "tokenizer_chat_template"


class PromptTokenizer:
    """基于 transformers AutoTokenizer + apply_chat_template 的计数实现。"""

    def __init__(self, path: str | Path, *, enable_thinking: bool = False):
        from transformers import AutoTokenizer  # 延迟导入，未安装/不需要时不阻塞

        self.path = str(path)
        self.enable_thinking = bool(enable_thinking)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.source = TOKENIZER_SOURCE

    @staticmethod
    def _normalize_messages(messages: list[dict]) -> list[dict]:
        """匹配 InfiniLM 服务端渲染前的归一化：把 assistant tool_calls 的 JSON 字符串参数转为对象。"""
        normalized: list[dict] = []
        for message in messages:
            item = dict(message)
            tool_calls = item.get("tool_calls")
            if isinstance(tool_calls, list):
                new_calls: list[dict] = []
                for call in tool_calls:
                    if not isinstance(call, dict):
                        new_calls.append(call)
                        continue
                    new_call = dict(call)
                    function = new_call.get("function")
                    if isinstance(function, dict):
                        new_fn = dict(function)
                        arguments = new_fn.get("arguments")
                        if isinstance(arguments, str):
                            try:
                                parsed = json.loads(arguments)
                            except (ValueError, TypeError):
                                parsed = arguments
                            if isinstance(parsed, dict):
                                new_fn["arguments"] = parsed
                        new_call["function"] = new_fn
                    new_calls.append(new_call)
                item["tool_calls"] = new_calls
            normalized.append(item)
        return normalized

    def count(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        kwargs = {
            "tools": tools or None,
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": self.enable_thinking,
        }
        normalized_messages = self._normalize_messages(messages)
        try:
            encoded = self.tokenizer.apply_chat_template(normalized_messages, **kwargs)
        except TypeError:
            # 某些模板/transformers 版本不接受 enable_thinking 关键字
            kwargs.pop("enable_thinking", None)
            encoded = self.tokenizer.apply_chat_template(normalized_messages, **kwargs)
        ids = encoded
        if not isinstance(ids, list):
            try:
                ids = ids["input_ids"]
            except (TypeError, KeyError):
                ids = getattr(ids, "input_ids", ids)
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return len(ids)

    def __call__(self, messages: list[dict], tools: list[dict] | None = None) -> tuple[int, str]:
        return self.count(messages, tools), self.source


def resolve_tokenizer_path(agent_config: dict, model_config: dict) -> str:
    """解析 tokenizer 路径：环境变量 > context.tokenizer_path > model.infinilm.tokenizer_path。"""
    env_path = os.environ.get("INFINILM_TOKENIZER_PATH", "").strip()
    if env_path:
        return env_path
    context_cfg = agent_config.get("context") or {}
    path = str(context_cfg.get("tokenizer_path") or "").strip()
    if path:
        return path
    model_section = model_config.get("model") or {}
    infinilm = model_section.get("infinilm")
    if isinstance(infinilm, dict):
        path = str(infinilm.get("tokenizer_path") or "").strip()
        if path:
            return path
    return ""


def build_prompt_tokenizer(agent_config: dict, model_config: dict) -> PromptTokenizer | None:
    raw_path = resolve_tokenizer_path(agent_config, model_config)
    if not raw_path:
        return None
    candidate = Path(raw_path).expanduser()
    if candidate.is_file():
        candidate = candidate.parent
    if not candidate.is_dir():
        logger.warning("Prompt tokenizer path does not exist: %s; falling back to estimated_bytes", raw_path)
        return None
    try:
        return PromptTokenizer(candidate)
    except Exception as exc:  # noqa: BLE001 - tokenizer 不可用时回退估算
        logger.warning(
            "Failed to load prompt tokenizer from %s (%s: %s); falling back to estimated_bytes",
            raw_path, type(exc).__name__, exc,
        )
        return None
