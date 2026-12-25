"""InfiniLM 推理服务客户端（成员 C，正式后端）。

面向本地部署的 InfiniLM（OpenAI 兼容 /chat/completions 接口）：
- 不需要 API Key（默认无鉴权）；
- 标记为正式后端（is_official=True），其运行结果才可作为正式实验数据；
- InfiniLM 特有的扩展（如缓存统计、recipe 参数映射）后续在本类中扩展。
"""

from __future__ import annotations

from .openai_client import LLMHTTPError, LLMRequestError, OpenAICompatibleClient

__all__ = ["InfiniLMClient", "LLMRequestError", "LLMHTTPError"]


class InfiniLMClient(OpenAICompatibleClient):
    backend_name = "infinilm"
    is_official = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "default",
        api_key: str = "",
        timeout_seconds: float = 300.0,
        max_retries: int = 2,
        chat_completions_path: str = "/chat/completions",
        default_options: dict | None = None,
        max_tokens_field: str = "max_tokens",
        supports_temperature: bool = True,
        extra_body: dict | None = None,
        native_tool_calls: bool = True,
        stream: bool = False,
    ):
        # 原生工具调用：请求顶层携带 tools，并把 assistant tool_calls 与 role:"tool" 回填进历史。
        self.native_tool_calls = bool(native_tool_calls)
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
