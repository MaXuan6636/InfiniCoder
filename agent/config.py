"""配置加载：YAML + 环境变量占位符展开 + LLMClient 工厂。"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path

import yaml

from .llm.base import LLMClient
from .llm.cloud_client import CloudLLMClient
from .llm.infinilm_client import InfiniLMClient
from .llm.mock_client import MockClient

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: str | Path | None = None) -> None:
    """加载项目根目录 .env 文件；已存在的环境变量优先，不被 .env 覆盖。"""
    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


load_dotenv()

DEFAULT_AGENT_CONFIG = {
    "agent": {
        "max_steps": 30,
        "max_tokens": 200_000,
        "max_wall_time_seconds": 1800,
        "max_tool_output_chars": 8000,
        "max_tool_calls_per_step": 4,
    },
    "context": {
        "max_history_messages": 40,
        "max_observation_chars": 6000,
        "repo_map_max_files": 150,
        "memory_mode": "hierarchical",
        "summary_max_chars": 1200,
        "summary_top_k": 5,
        "max_context_chars": 48000,
        "max_cache_len": 8192,
        "max_prompt_tokens": 5600,
        "prompt_safety_margin": 64,
        "enforce_estimated_budget": False,
        "tokenizer_path": "",
    },
    "tools": {"command_timeout_seconds": 180, "search_max_results": 50, "ignored_dirs": []},
    "recipe": {
        "policy": "baseline",
        "feedback_v1": {
            "feedback_enabled": True,
            "thinking_mode": "off",
            "context_limit": 8192,
            "output_limit": 512,
            "reserve_tokens": 1024,
            "safety_margin": 64,
            "min_output_tokens": 128,
            "reserve_seconds": 30,
            "max_reflections_per_task": 2,
        },
    },
}

DEFAULT_MODEL_CONFIG = {
    "model": {
        "backend": "infinilm",
        "infinilm": {
            "base_url": "http://127.0.0.1:8000/v1",
            "model": "default",
            "api_key": "",
            "timeout_seconds": 300,
            "max_retries": 2,
            "chat_completions_path": "/chat/completions",
            "temperature": 0.0,
            "max_tokens": 2048,
            "max_tokens_field": "max_tokens",
            "supports_temperature": True,
            "extra_body": {},
            "native_tool_calls": True,
            "stream": False,
        },
        "cloud": {
            "base_url": "",
            "model": "",
            "api_key": "",
            "timeout_seconds": 120,
            "max_retries": 2,
            "chat_completions_path": "/chat/completions",
            "temperature": 0.0,
            "max_tokens": 2048,
            "max_tokens_field": "max_tokens",
            "supports_temperature": True,
            "extra_body": {},
            "stream": False,
        },
    },
    "llm": {"timeout_seconds": None, "max_retries": None},
    "stages": {},
}


def _expand_str(value: str) -> str:
    def replace(match: re.Match) -> str:
        var, default = match.group(1), match.group(2)
        return os.environ.get(var, default if default is not None else "")

    return _ENV_RE.sub(replace, value)


def expand_env(obj):
    if isinstance(obj, str):
        return _expand_str(obj)
    if isinstance(obj, dict):
        return {k: expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env(v) for v in obj]
    return obj


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_yaml_config(path: str | Path | None, defaults: dict) -> dict:
    loaded: dict = {}
    if path and Path(path).is_file():
        with open(path, "r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
    return expand_env(_deep_merge(defaults, loaded))


_CLOUD_ALIASES = {"cloud", "cloud_llm", "openai", "openai_compatible"}
_INFINILM_ALIASES = {"infinilm", "local_infinilm"}


def resolve_backend(model_config: dict, backend_override: str | None = None) -> str:
    """确定实际使用的后端名称：参数 > 环境变量 AGENT_LLM_BACKEND > model.yaml 的 model.backend。"""
    model_section = model_config.get("model") or {}
    raw = backend_override or os.environ.get("AGENT_LLM_BACKEND") or model_section.get("backend") or "infinilm"
    return str(raw).strip().lower()


def build_llm_client(
    model_config: dict,
    *,
    backend_override: str | None = None,
    mock_script: list | None = None,
) -> LLMClient:
    defaults = DEFAULT_MODEL_CONFIG["model"]
    model_section = model_config.get("model") or {}
    llm_section = model_config.get("llm") or {}
    backend = resolve_backend(model_config, backend_override)

    if backend in ("mock", "mock_client"):
        return MockClient(script=mock_script)

    def _common(section_name: str) -> dict:
        section = {**defaults[section_name], **(model_section.get(section_name) or {})}
        timeout = os.environ.get("LLM_TIMEOUT_SECONDS") or llm_section.get("timeout_seconds") or section["timeout_seconds"]
        retries = os.environ.get("LLM_MAX_RETRIES")
        if retries in (None, ""):
            retries = llm_section.get("max_retries")
        if retries in (None, ""):
            retries = section["max_retries"]
        return {
            "timeout_seconds": float(timeout),
            "max_retries": int(retries),
            "chat_completions_path": section.get("chat_completions_path", "/chat/completions"),
            "default_options": {
                "temperature": float(section.get("temperature", 0.0)),
                "max_tokens": int(section.get("max_tokens", 2048)),
            },
            "max_tokens_field": section.get("max_tokens_field", "max_tokens"),
            "supports_temperature": bool(section.get("supports_temperature", True)),
            "extra_body": dict(section.get("extra_body") or {}),
            "stream": bool(section.get("stream", False)),
        }

    if backend in _INFINILM_ALIASES:
        section = {**defaults["infinilm"], **(model_section.get("infinilm") or {})}
        base_url = os.environ.get("INFINILM_BASE_URL") or section.get("base_url") or "http://127.0.0.1:8000/v1"
        model_name = os.environ.get("INFINILM_MODEL") or section.get("model") or "default"
        api_key = os.environ.get("INFINILM_API_KEY", section.get("api_key", ""))
        return InfiniLMClient(
            base_url=base_url, model=model_name, api_key=api_key,
            native_tool_calls=bool(section.get("native_tool_calls", True)),
            **_common("infinilm"),
        )

    if backend in _CLOUD_ALIASES:
        section = {**defaults["cloud"], **(model_section.get("cloud") or {})}
        base_url = os.environ.get("CLOUD_API_BASE_URL") or section.get("base_url") or ""
        model_name = os.environ.get("CLOUD_MODEL") or section.get("model") or ""
        api_key = os.environ.get("CLOUD_API_KEY") or section.get("api_key") or ""
        return CloudLLMClient(base_url=base_url, model=model_name, api_key=api_key, **_common("cloud"))

    raise ValueError(f"unknown model backend: {backend!r} (expected 'infinilm', 'cloud' or 'mock')")
