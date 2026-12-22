import json
import os
import unittest
from unittest import mock

from agent.config import build_llm_client, resolve_backend
from agent.llm import CloudLLMClient, InfiniLMClient, LLMResponse, MockClient


class LLMClientSelectionTest(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in ("AGENT_LLM_BACKEND", "INFINILM_BASE_URL", "INFINILM_MODEL", "INFINILM_API_KEY",
                    "CLOUD_API_BASE_URL", "CLOUD_MODEL", "CLOUD_API_KEY", "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES"):
            os.environ.pop(key, None)
        self.model_cfg = {
            "model": {
                "backend": "infinilm",
                "infinilm": {"base_url": "http://127.0.0.1:8000/v1", "model": "local-m", "timeout_seconds": 300, "max_retries": 2,
                             "temperature": 0.0, "max_tokens": 2048},
                "cloud": {"base_url": "", "model": "", "api_key": "", "timeout_seconds": 120, "max_retries": 2,
                          "temperature": 0.0, "max_tokens": 1024, "max_tokens_field": "max_completion_tokens",
                          "supports_temperature": False, "extra_body": {"reasoning_effort": "low"}},
            },
            "llm": {"timeout_seconds": None, "max_retries": None},
            "stages": {},
        }

    def tearDown(self):
        self._env.stop()

    def test_backend_resolution_priority(self):
        self.assertEqual(resolve_backend(self.model_cfg), "infinilm")
        os.environ["AGENT_LLM_BACKEND"] = "cloud"
        self.assertEqual(resolve_backend(self.model_cfg), "cloud")
        self.assertEqual(resolve_backend(self.model_cfg, "mock"), "mock")

    def test_build_infinilm_client(self):
        os.environ["INFINILM_MODEL"] = "qwen"
        client = build_llm_client(self.model_cfg)
        self.assertIsInstance(client, InfiniLMClient)
        self.assertTrue(client.is_official)
        self.assertEqual(client.backend_name, "infinilm")
        self.assertEqual(client.model, "qwen")
        self.assertEqual(client.api_key, "")
        self.assertEqual(client.timeout_seconds, 300.0)
        self.assertTrue(client.native_tool_calls)

    def test_build_infinilm_client_can_disable_native_tool_calls(self):
        self.model_cfg["model"]["infinilm"]["native_tool_calls"] = False
        client = build_llm_client(self.model_cfg)
        self.assertIsInstance(client, InfiniLMClient)
        self.assertFalse(client.native_tool_calls)

    def test_build_cloud_client(self):
        os.environ.update({"AGENT_LLM_BACKEND": "cloud", "CLOUD_API_BASE_URL": "https://api.example.com/v1",
                           "CLOUD_API_KEY": "sk-test", "CLOUD_MODEL": "some-model"})
        client = build_llm_client(self.model_cfg)
        self.assertIsInstance(client, CloudLLMClient)
        self.assertFalse(client.is_official)
        self.assertEqual(client.backend_name, "cloud")
        self.assertEqual(client.default_options["max_tokens"], 1024)
        self.assertEqual(client.max_tokens_field, "max_completion_tokens")
        self.assertFalse(client.supports_temperature)

    def test_cloud_requires_credentials(self):
        with self.assertRaises(ValueError):
            build_llm_client(self.model_cfg, backend_override="cloud")

    def test_mock_backend(self):
        client = build_llm_client(self.model_cfg, backend_override="mock", mock_script=["hi"])
        self.assertIsInstance(client, MockClient)
        self.assertFalse(client.is_official)

    def test_cloud_payload_options(self):
        client = CloudLLMClient(
            base_url="https://api.example.com/v1", model="m", api_key="k",
            default_options={"temperature": 0.0, "max_tokens": 100},
            max_tokens_field="max_completion_tokens", supports_temperature=False,
            extra_body={"reasoning_effort": "low"},
        )
        payload = client._payload([{"role": "user", "content": "hi"}], {"stage": "explore", "max_tokens": 64, "temperature": 0.7})
        self.assertEqual(payload["max_completion_tokens"], 64)
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("temperature", payload)
        self.assertNotIn("stage", payload)
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(client._headers()["Authorization"], "Bearer k")

    def test_infinilm_payload_places_tools_at_top_level(self):
        client = InfiniLMClient(
            base_url="http://127.0.0.1:8000/v1", model="m",
            default_options={"temperature": 0.0, "max_tokens": 2048},
        )
        tools = [{"type": "function", "function": {"name": "finish", "description": "done", "parameters": {}}}]
        payload = client._payload(
            [{"role": "user", "content": "hi"}],
            {
                "stage": "explore",
                "max_tokens": 128,
                "temperature": 0.0,
                "tools": tools,
                "tool_choice": "auto",
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        self.assertEqual(payload["tools"], tools)
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("stage", payload)
        self.assertEqual(payload["max_tokens"], 128)
        self.assertEqual(payload["model"], "m")

    def test_http_error_body_parsing(self):
        from agent.llm import LLMHTTPError
        from agent.llm.openai_client import _parse_error_body

        error_type, message = _parse_error_body(json.dumps({
            "error": {"message": "Request deadline exceeded", "type": "timeout_error"}
        }))
        self.assertEqual((error_type, message), ("timeout_error", "Request deadline exceeded"))
        error_type, message = _parse_error_body('{"error": "Not found"}')
        self.assertEqual((error_type, message), ("http_error", "Not found"))
        error_type, message = _parse_error_body("plain failure")
        self.assertEqual(error_type, "http_error")
        self.assertIn("plain failure", message)

        err = LLMHTTPError(502, "invalid_model_output", "bad syntax")
        self.assertIsInstance(err, RuntimeError)
        self.assertEqual(err.status, 502)
        self.assertIn("invalid_model_output", str(err))

    def test_parse_native_and_text_tool_calls(self):
        client = InfiniLMClient()
        resp = client._parse({"choices": [{"message": {"content": "thinking"}, "finish_reason": "tool_calls"}],
                              "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}}, 0.01)
        self.assertIsInstance(resp, LLMResponse)
        self.assertEqual(resp.usage["total_tokens"], 7)
        resp2 = client._parse({"choices": [{"message": {"content": '<tool_call>{"name": "finish", "arguments": {"summary": "ok"}}</tool_call>'}}]}, 0.0)
        self.assertEqual(resp2.tool_calls[0]["name"], "finish")


if __name__ == "__main__":
    unittest.main()
