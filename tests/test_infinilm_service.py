"""InfiniLM 推理服务契约测试（成员 C）。

默认使用 devtools/mock_infinilm_server.py 在本地随机端口启动一个与
InfiniTensor/InfiniLM 服务端契约一致的 mock 服务，覆盖：
  - GET /health、GET /v1/models
  - POST /v1/chat/completions 返回原生 tool_calls 及 usage
  - role:"tool" 按 tool_call_id + name 正确回填
  - 400 invalid_request_error（缺少/错配 tool 回填）
  - 502 invalid_model_output、504 timeout_error

设置 INFINILM_LIVE_TEST=1 后，LiveInfiniLMServiceTest 会额外对
INFINILM_BASE_URL 指向的真实 InfiniLM 服务执行基础连通性检查。
"""

from __future__ import annotations

import importlib.util
import json
import os
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from agent.llm import InfiniLMClient, LLMHTTPError

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_mock_server():
    path = PROJECT_ROOT / "devtools" / "mock_infinilm_server.py"
    spec = importlib.util.spec_from_file_location("mock_infinilm_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOCK_SERVER = _load_mock_server()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "repo_scan",
            "description": "Scan repository files.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


class MockInfiniLMServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_log = MOCK_SERVER.log
        MOCK_SERVER.log = lambda line: None
        cls.server = MOCK_SERVER.ThreadingHTTPServer(("127.0.0.1", 0), MOCK_SERVER.Handler)
        cls.host, cls.port = cls.server.server_address[:2]
        cls.root_url = f"http://{cls.host}:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        MOCK_SERVER.log = cls._orig_log

    def setUp(self):
        self.fail_mode = mock.patch.object(MOCK_SERVER, "FAIL_MODE", "")
        self.fail_mode.start()
        self.client = InfiniLMClient(
            base_url=f"{self.root_url}/v1",
            model=MOCK_SERVER.MODEL_ID,
            timeout_seconds=5,
            max_retries=0,
        )

    def tearDown(self):
        self.fail_mode.stop()

    @staticmethod
    def _get_json(url: str) -> dict:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_health_and_models(self):
        health = self._get_json(f"{self.root_url}/health")
        self.assertEqual(health["status"], "healthy")
        models = self._get_json(f"{self.root_url}/v1/models")
        self.assertEqual(models["data"][0]["id"], MOCK_SERVER.MODEL_ID)

    def test_native_tool_call_and_backfill_roundtrip(self):
        first = self.client.generate(
            [{"role": "user", "content": "scan the repository"}],
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=64,
        )
        self.assertEqual(first.finish_reason, "tool_calls")
        self.assertEqual(len(first.tool_calls), 1)
        self.assertEqual(first.tool_calls[0]["name"], "repo_scan")
        self.assertEqual(first.tool_calls[0]["arguments"], {"path": "."})
        self.assertGreater(first.latency_ms, 0)
        self.assertIn("total_tokens", first.usage)

        assistant_message = first.raw["choices"][0]["message"]
        call = assistant_message["tool_calls"][0]
        tool_message = {
            "role": "tool",
            "tool_call_id": call["id"],
            "name": call["function"]["name"],
            "content": json.dumps({"ok": True, "files": ["solution.py"]}),
        }
        second = self.client.generate(
            [
                {"role": "user", "content": "scan the repository"},
                assistant_message,
                tool_message,
            ],
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=64,
        )
        self.assertEqual(second.finish_reason, "tool_calls")
        self.assertEqual(second.tool_calls[0]["name"], "patch")

    def test_tool_backfill_missing_result_is_400(self):
        assistant_message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_test_missing",
                    "type": "function",
                    "function": {"name": "repo_scan", "arguments": '{"path": "."}'},
                }
            ],
        }
        with self.assertRaises(LLMHTTPError) as ctx:
            self.client.generate(
                [{"role": "user", "content": "scan"}, assistant_message],
                tools=TOOLS,
            )
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.error_type, "invalid_request_error")
        self.assertIn("Missing tool results", ctx.exception.message)

    def test_tool_backfill_mismatched_id_is_400(self):
        messages = [
            {"role": "user", "content": "scan"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_expected",
                        "type": "function",
                        "function": {"name": "repo_scan", "arguments": '{"path": "."}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_wrong",
                "name": "repo_scan",
                "content": "{}",
            },
        ]
        with self.assertRaises(LLMHTTPError) as ctx:
            self.client.generate(messages, tools=TOOLS)
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.error_type, "invalid_request_error")
        self.assertIn("no pending tool_call_id", ctx.exception.message)

    def test_missing_messages_is_400_and_not_retried(self):
        client = InfiniLMClient(
            base_url=f"{self.root_url}/v1",
            model=MOCK_SERVER.MODEL_ID,
            timeout_seconds=5,
            max_retries=3,
        )
        with self.assertRaises(LLMHTTPError) as ctx:
            client.generate([])
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.error_type, "invalid_request_error")
        self.assertIn("No message provided", ctx.exception.message)

    def test_malformed_model_output_is_502(self):
        with mock.patch.object(MOCK_SERVER, "FAIL_MODE", "malformed"):
            with self.assertRaises(LLMHTTPError) as ctx:
                self.client.generate([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.error_type, "invalid_model_output")

    def test_timeout_is_504(self):
        with mock.patch.object(MOCK_SERVER, "FAIL_MODE", "timeout"):
            with self.assertRaises(LLMHTTPError) as ctx:
                self.client.generate([{"role": "user", "content": "hi"}])
        self.assertEqual(ctx.exception.status, 504)
        self.assertEqual(ctx.exception.error_type, "timeout_error")


@unittest.skipUnless(os.environ.get("INFINILM_LIVE_TEST") == "1", "set INFINILM_LIVE_TEST=1 to test a live InfiniLM service")
class LiveInfiniLMServiceTest(unittest.TestCase):
    """对真实 InfiniLM 服务的最小连通性检查（默认跳过）。"""

    def test_health_models_and_chat(self):
        base_url = os.environ.get("INFINILM_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
        root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
        with urllib.request.urlopen(f"{root_url}/health", timeout=10) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(health.get("status"), "healthy")

        client = InfiniLMClient(
            base_url=base_url,
            model=os.environ.get("INFINILM_MODEL", "default"),
            timeout_seconds=120,
            max_retries=0,
        )
        resp = client.generate(
            [{"role": "user", "content": "Reply with the single word: pong"}],
            max_tokens=16,
        )
        self.assertTrue(resp.content.strip() or resp.tool_calls)


if __name__ == "__main__":
    unittest.main()
