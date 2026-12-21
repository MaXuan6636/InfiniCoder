"""Configuration for the Agent chain.

Env naming supports BOTH this chain's original names and teammate A's
InfiniCoder names, so the same .env / model.yaml values work for either:

  this chain          InfiniCoder (.env.example / configs/model.yaml)
  AGENT_BASE_URL   <-  INFINILM_BASE_URL  (may end with /v1)
  AGENT_MODEL      <-  INFINILM_MODEL
  AGENT_API_KEY    <-  INFINILM_API_KEY
  AGENT_TIMEOUT_S  <-  LLM_TIMEOUT_SECONDS
  AGENT_LLM_BACKEND (infinilm=official, cloud/mock=non-official)

Switching from the mock to the real InfiniLM deployment is then an env-only
change with zero code edits.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass


def _first(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return default


def _normalize_base_url(url: str) -> str:
    """Strip any trailing /v1 and /chat/completions so callers can append their own path."""
    url = url.rstrip("/")
    for suffix in ("/chat/completions", "/v1"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    return url


@dataclass(frozen=True)
class Config:
    base_url: str
    model: str
    api_key: str
    max_iterations: int          # hard cap on LLM turns (safety)
    max_repair_rounds: int       # cap on patch->test retries (the "<=3 rounds" rule)
    timeout_s: float
    temperature: float
    top_p: float
    max_new_tokens: int
    chat_path: str               # teammate default: /chat/completions under /v1 base
    max_tokens_field: str
    supports_temperature: bool
    extra_body: dict
    backend_name: str
    is_official: bool
    max_retries: int

    @classmethod
    def from_env(cls) -> "Config":
        base_url = _normalize_base_url(_first(
            "AGENT_BASE_URL", "INFINILM_BASE_URL", "CLOUD_API_BASE_URL",
            default="http://127.0.0.1:8000",
        ))
        backend = _first("AGENT_LLM_BACKEND", default="infinilm").lower()
        is_official = backend in ("infinilm", "local_infinilm")
        backend_name = backend if backend in ("infinilm", "cloud", "mock") else (
            "infinilm" if is_official else "cloud"
        )
        extra_raw = _first("AGENT_EXTRA_BODY", default="{}")
        try:
            extra = json.loads(extra_raw)
            if not isinstance(extra, dict):
                extra = {}
        except (ValueError, TypeError):
            extra = {}

        return cls(
            base_url=base_url,
            model=_first("AGENT_MODEL", "INFINILM_MODEL", "CLOUD_MODEL", default="Qwen3.8-27B"),
            api_key=_first("AGENT_API_KEY", "INFINILM_API_KEY", "CLOUD_API_KEY"),
            max_iterations=int(_first("AGENT_MAX_ITERATIONS", default="8")),
            max_repair_rounds=int(_first("AGENT_MAX_REPAIR_ROUNDS", default="3")),
            timeout_s=float(_first("AGENT_TIMEOUT_S", "LLM_TIMEOUT_SECONDS", default="120")),
            temperature=float(_first("AGENT_TEMPERATURE", default="0.7")),
            top_p=float(_first("AGENT_TOP_P", default="0.8")),
            max_new_tokens=int(_first("AGENT_MAX_NEW_TOKENS", default="512")),
            chat_path=_first("AGENT_CHAT_PATH", default="/v1/chat/completions"),
            max_tokens_field=_first("AGENT_MAX_TOKENS_FIELD", default="max_tokens"),
            supports_temperature=_first("AGENT_SUPPORTS_TEMPERATURE", default="1") not in ("0", "false", "False"),
            extra_body=extra,
            backend_name=backend_name,
            is_official=is_official,
            max_retries=int(_first("AGENT_MAX_RETRIES", "LLM_MAX_RETRIES", default="2")),
        )
