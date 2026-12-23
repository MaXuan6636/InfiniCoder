"""InfiniLM 原生工具调用协议集成测试（controller + memory）。

验证 controller 在原生模式下的行为：
  - 请求顶层携带 tools 与 tool_choice=auto（不放入 chat_template_kwargs）
  - assistant 消息保留 tool_calls（含 id，arguments 为 JSON 字符串）
  - 每个 tool_call 都有匹配的 role:"tool" 消息（tool_call_id + name + content）
  - 记忆截断不会留下孤立的 role:"tool" 消息
"""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from agent.controller import build_controller
from agent.llm.base import LLMClient, LLMResponse
from agent.memory.execution_memory import ExecutionMemory

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ScriptedNativeClient(LLMClient):
    backend_name = "infinilm"
    is_official = True
    native_tool_calls = True

    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.calls: list[dict] = []

    def generate(self, messages: list[dict], **options) -> LLMResponse:
        self.calls.append({"messages": copy.deepcopy(messages), "options": copy.deepcopy(options)})
        item = self.script[len(self.calls) - 1]
        return LLMResponse(
            content=item.get("content", ""),
            tool_calls=copy.deepcopy(item.get("tool_calls", [])),
            finish_reason="tool_calls" if item.get("tool_calls") else "stop",
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            latency_ms=1.0,
        )


def _assert_backfill_complete(testcase: unittest.TestCase, messages: list[dict]) -> None:
    """模拟 InfiniLM 的 pending tool_call 校验：每个调用必须有匹配的回填。"""
    pending: dict[str, str] = {}
    for message in messages:
        role = message.get("role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            testcase.assertIn(call_id, pending, f"orphan tool message: {message}")
            testcase.assertEqual(message.get("name"), pending.pop(call_id))
        else:
            testcase.assertFalse(pending, "pending tool calls were not resolved before next message")
        for call in message.get("tool_calls") or []:
            pending[call["id"]] = call["function"]["name"]
    testcase.assertFalse(pending, "pending tool calls were not resolved")


class NativeToolCallIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_native_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        self.output = self.tmp / "out"
        self.task = "读取 calc.py 并确认任务完成。"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_native_tool_call_roundtrip_and_backfill(self):
        stub = ScriptedNativeClient([
            {"tool_calls": [{"id": "call_1", "name": "list_files", "arguments": {}}]},
            {
                "tool_calls": [
                    {"id": "call_2", "name": "read_file", "arguments": {"path": "calc.py"}},
                    {"id": "call_3", "name": "finish", "arguments": {"summary": "verified", "status": "success"}},
                ]
            },
        ])
        controller = build_controller(
            self.repo, self.output,
            agent_config_path=PROJECT_ROOT / "configs" / "agent.yaml",
            model_config_path=PROJECT_ROOT / "configs" / "model.yaml",
            prompts_config_path=PROJECT_ROOT / "configs" / "prompts.yaml",
            backend_override="mock",
        )
        controller.llm = stub
        controller.native_tool_calls = True

        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(len(stub.calls), 2)

        # 1) 请求顶层携带 tools（OpenAI function 格式）与 tool_choice，不塞进 chat_template_kwargs
        options = stub.calls[0]["options"]
        self.assertEqual(options["tool_choice"], "auto")
        tool_names = [tool["function"]["name"] for tool in options["tools"]]
        self.assertIn("list_files", tool_names)
        self.assertIn("finish", tool_names)
        for tool in options["tools"]:
            self.assertEqual(tool["type"], "function")
            self.assertEqual(tool["function"]["parameters"]["type"], "object")
            self.assertNotIn("strict", tool["function"])
        self.assertNotIn("tools", options.get("chat_template_kwargs", {}))

        # 2) 第二次请求的历史包含 assistant.tool_calls 与匹配的 role:"tool" 回填
        messages = stub.calls[1]["messages"]
        _assert_backfill_complete(self, messages)
        assistant_msgs = [m for m in messages if m.get("role") == "assistant" and m.get("tool_calls")]
        self.assertEqual(len(assistant_msgs), 1)
        call = assistant_msgs[0]["tool_calls"][0]
        self.assertEqual(call["id"], "call_1")
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "list_files")
        self.assertEqual(json.loads(call["function"]["arguments"]), {})
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "call_1")
        self.assertEqual(tool_msgs[0]["name"], "list_files")
        self.assertIn("[tool ok]", tool_msgs[0]["content"])

        # 3) 原生模式的系统提示不要求 <tool_call> 文本协议
        system_prompt = stub.calls[0]["messages"][0]["content"]
        self.assertNotIn("followed by exactly one tool call in this exact format", system_prompt)
        self.assertIn("native function-calling interface", system_prompt)

    def test_skipped_calls_still_get_tool_results(self):
        stub = ScriptedNativeClient([
            {
                "tool_calls": [
                    {"id": "call_a", "name": "list_files", "arguments": {}},
                    {"id": "call_b", "name": "read_file", "arguments": {"path": "calc.py"}},
                ]
            },
            {"tool_calls": [{"id": "call_c", "name": "finish", "arguments": {"summary": "done", "status": "success"}}]},
        ])
        controller = build_controller(
            self.repo, self.output,
            agent_config_path=PROJECT_ROOT / "configs" / "agent.yaml",
            model_config_path=PROJECT_ROOT / "configs" / "model.yaml",
            prompts_config_path=PROJECT_ROOT / "configs" / "prompts.yaml",
            backend_override="mock",
        )
        controller.llm = stub
        controller.native_tool_calls = True
        controller.max_tool_calls_per_step = 1

        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        messages = stub.calls[1]["messages"]
        _assert_backfill_complete(self, messages)
        tool_ids = [m["tool_call_id"] for m in messages if m.get("role") == "tool"]
        self.assertEqual(tool_ids, ["call_a", "call_b"])
        skipped = next(m for m in messages if m.get("tool_call_id") == "call_b")
        self.assertIn("skipped", skipped["content"].lower())


class ExecutionMemoryCompressTest(unittest.TestCase):
    def test_compress_drops_orphan_tool_messages(self):
        memory = ExecutionMemory(max_history_messages=4, max_observation_chars=1000)
        memory.reset("system", "task")
        memory.add_assistant_tool_calls("", [{
            "id": "call_1", "type": "function",
            "function": {"name": "list_files", "arguments": "{}"},
        }])
        memory.add_tool_result("call_1", "list_files", "ok-1")
        memory.add_observation("observation 1")
        memory.add_assistant_tool_calls("", [{
            "id": "call_2", "type": "function",
            "function": {"name": "list_files", "arguments": "{}"},
        }])
        memory.add_tool_result("call_2", "list_files", "ok-2")
        memory.add_observation("observation 2")

        memory.compress()
        roles = [m["role"] for m in memory.messages]
        self.assertNotEqual(roles[2], "tool")
        self.assertFalse(memory.messages[2].get("role") == "tool")


if __name__ == "__main__":
    unittest.main()
