"""云端模型 API 客户端（成员 C，开发期临时后端）。

用于 InfiniLM 尚未部署时以 OpenAI 兼容云端 API 做端到端联调：
- 必须显式配置 base_url、api_key、model；
- 标记为非正式后端（is_official=False），运行结果会带 dev 标记，不得混入正式 InfiniLM 实验数据。
"""

from __future__ import annotations

from .openai_client import OpenAICompatibleClient


class CloudLLMClient(OpenAICompatibleClient):
    backend_name = "cloud"
    is_official = False

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        chat_completions_path: str = "/chat/completions",
        default_options: dict | None = None,
        max_tokens_field: str = "max_tokens",
        supports_temperature: bool = True,
        extra_body: dict | None = None,
        stream: bool = False,
    ):
        if not base_url:
            raise ValueError("CloudLLMClient requires base_url (set CLOUD_API_BASE_URL or model.cloud.base_url)")
        if not api_key:
            raise ValueError("CloudLLMClient requires api_key (set CLOUD_API_KEY or model.cloud.api_key)")
        if not model:
            raise ValueError("CloudLLMClient requires model (set CLOUD_MODEL or model.cloud.model)")
        super().__init__(
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            chat_completions_path=chat_completions_path,
            default_options=default_options,
            max_tokens_field=max_tokens_field,
            supports_temperature=supports_temperature,
            extra_body=extra_body,
            stream=stream,
        )
