"""Prompt 预算保护与长上下文处理测试（成员 C）。

覆盖：
  - 消息裁剪保留 system / 初始任务 / 末尾反馈，且不产生孤立 role:"tool" 消息；
  - 注入真实/固定 Token 计数器时强制窗口约束，超限先裁剪，裁剪后仍超限则明确停止；
  - estimated_bytes 默认仅观测，不强制窗口；
  - 服务端返回空内容 + finish_reason=length 且输入超过上下文容量时按输入超限停止，不进入重试；
  - tokenizer 工厂在未配置或路径不存在时安全回退。
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from agent.context_budget import compact_messages_for_budget
from agent.controller import build_controller
from agent.llm.base import LLMClient, LLMResponse
from agent.llm.prompt_tokenizer import build_prompt_tokenizer, resolve_tokenizer_path
from agent.logging_utils import setup_logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _simple_counter(messages, tools):
    # 每条消息 100 tokens，工具定义 50 tokens：便于精确控制预算
    return len(messages) * 100 + (50 if tools else 0), "injected"


def _assert_backfill_complete(testcase, messages):
    pending = {}
    for message in messages:
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            testcase.assertIn(call_id, pending, f"orphan tool message: {message}")
            testcase.assertEqual(message.get("name"), pending.pop(call_id))
        else:
            testcase.assertFalse(pending, "pending tool calls not resolved")
        for call in message.get("tool_calls") or []:
            pending[call["id"]] = call["function"]["name"]
    testcase.assertFalse(pending)


class CompactionUnitTest(unittest.TestCase):
    def _messages(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
        ]
        for i in range(6):
            msgs.append({"role": "assistant", "content": f"a{i}"})
            msgs.append({"role": "user", "content": f"obs{i}"})
        return msgs

    def test_no_compaction_when_within_budget(self):
        msgs = self._messages()
        result = compact_messages_for_budget(msgs, [], lambda m: len(m) * 100, 2000)
        self.assertTrue(result.feasible)
        self.assertFalse(result.compacted)
        self.assertEqual(result.messages, msgs)

    def test_compaction_drops_middle_and_keeps_head_and_tail(self):
        msgs = self._messages()
        result = compact_messages_for_budget(msgs, [{"role": "user", "content": "tail"}], lambda m: len(m) * 100, 900)
        self.assertTrue(result.feasible)
        self.assertTrue(result.compacted)
        self.assertEqual(result.messages[0], {"role": "system", "content": "sys"})
        self.assertEqual(result.messages[1], {"role": "user", "content": "task"})
        self.assertIn("[context compacted]", result.messages[2]["content"])
        self.assertEqual(result.messages[-1], {"role": "user", "content": "tail"})
        self.assertLessEqual(len(result.messages) * 100, 900)
        self.assertGreater(result.dropped_messages, 0)

    def test_compaction_never_leaves_orphan_tool_message(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "x"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "y"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "obs"},
        ]
        for limit in range(200, 900, 100):
            result = compact_messages_for_budget(msgs, [], lambda m: len(m) * 100, limit)
            if not result.feasible:
                continue
            _assert_backfill_complete(self, result.messages)

    def test_infeasible_when_head_alone_exceeds_budget(self):
        msgs = self._messages()
        result = compact_messages_for_budget(msgs, [], lambda m: len(m) * 100, 100)
        self.assertFalse(result.feasible)


class TokenizerFactoryTest(unittest.TestCase):
    def test_no_path_returns_none(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("INFINILM_TOKENIZER_PATH", None)
            self.assertIsNone(build_prompt_tokenizer({"context": {}}, {"model": {}}))

    def test_resolve_priority(self):
        with mock.patch.dict(os.environ, {"INFINILM_TOKENIZER_PATH": "/env/tok"}, clear=False):
            self.assertEqual(resolve_tokenizer_path({"context": {"tokenizer_path": "/ctx/tok"}}, {"model": {}}), "/env/tok")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("INFINILM_TOKENIZER_PATH", None)
            self.assertEqual(resolve_tokenizer_path({"context": {"tokenizer_path": "/ctx/tok"}}, {"model": {}}), "/ctx/tok")
            self.assertEqual(
                resolve_tokenizer_path({"context": {}}, {"model": {"infinilm": {"tokenizer_path": "/model/tok"}}}),
                "/model/tok",
            )

    def test_missing_path_falls_back(self):
        self.assertIsNone(build_prompt_tokenizer({"context": {"tokenizer_path": "/nonexistent/tokenizer"}}, {"model": {}}))

    def test_normalize_tool_call_arguments_for_template(self):
        from agent.llm.prompt_tokenizer import PromptTokenizer

        messages = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}},
                {"id": "c2", "type": "function", "function": {"name": "no_args", "arguments": "{}"}},
            ]},
        ]
        normalized = PromptTokenizer._normalize_messages(messages)
        args = normalized[0]["tool_calls"][0]["function"]["arguments"]
        self.assertEqual(args, {"path": "a.py"})
        self.assertEqual(normalized[0]["tool_calls"][1]["function"]["arguments"], {})
        # 原始消息不被修改
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["arguments"], '{"path": "a.py"}')


class ScriptedClient(LLMClient):
    backend_name = "infinilm"
    is_official = True
    native_tool_calls = True

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def generate(self, messages, **options):
        self.calls.append({"messages": copy.deepcopy(messages), "options": copy.deepcopy(options)})
        item = self.script[len(self.calls) - 1]
        return LLMResponse(
            content=item.get("content", ""),
            tool_calls=copy.deepcopy(item.get("tool_calls", [])),
            finish_reason=item.get("finish_reason", "tool_calls" if item.get("tool_calls") else "stop"),
            usage=item.get("usage", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
            latency_ms=1.0,
        )


class ControllerPromptGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_ctx_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        self.output = self.tmp / "out"
        self.task = "读取 calc.py 并确认任务完成。"
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in ("AGENT_LLM_BACKEND", "INFINILM_BASE_URL", "INFINILM_MODEL", "INFINILM_API_KEY",
                    "INFINILM_TOKENIZER_PATH", "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES", "AGENT_RUN_KIND"):
            os.environ.pop(key, None)

    def tearDown(self):
        self._env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_configs(self, context=None, feedback=None):
        agent_cfg = {
            "context": {"max_history_messages": 100, "max_observation_chars": 100, "repo_map_max_files": 20},
            "recipe": {"policy": "baseline"},
        }
        if context:
            agent_cfg["context"].update(context)
        if feedback is not None:
            agent_cfg["recipe"] = {"policy": "feedback_v1", "feedback_v1": feedback}
        agent_path = self.tmp / "agent.yaml"
        agent_path.write_text(yaml.safe_dump(agent_cfg, allow_unicode=True), encoding="utf-8")
        model_path = self.tmp / "model.yaml"
        model_path.write_text(yaml.safe_dump({
            "model": {"backend": "infinilm", "infinilm": {
                "base_url": "http://127.0.0.1:1/v1", "model": "m", "max_retries": 0,
                "temperature": 0.0, "max_tokens": 2048, "native_tool_calls": True,
            }},
            "stages": {"explore": {"max_tokens": 256}},
        }, allow_unicode=True), encoding="utf-8")
        return agent_path, model_path

    def _controller(self, agent_path, model_path, llm=None, token_counter=None, mock_script=None,
                    backend_override="mock"):
        kwargs = dict(
            agent_config_path=agent_path, model_config_path=model_path,
            prompts_config_path=PROJECT_ROOT / "configs" / "prompts.yaml",
            backend_override=backend_override, mock_script=mock_script,
            token_counter=token_counter, run_kind="offline_fixture", logger=setup_logger(self.output),
        )
        controller = build_controller(self.repo, self.output, **kwargs)
        if llm is not None:
            controller.llm = llm
            controller.native_tool_calls = bool(getattr(llm, "native_tool_calls", False))
        return controller

    def test_compacts_history_before_request_and_preserves_tool_pairs(self):
        agent_path, model_path = self._write_configs(context={"max_prompt_tokens": 950, "max_cache_len": 8192})
        script = []
        for i in range(8):
            script.append({"tool_calls": [{"id": f"c{i}", "name": "read_file", "arguments": {"path": "calc.py"}}]})
        script.append({"tool_calls": [{"id": "c8", "name": "finish", "arguments": {"summary": "done", "status": "success"}}]})
        stub = ScriptedClient(script)
        controller = self._controller(agent_path, model_path, llm=stub, token_counter=_simple_counter)
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        self.assertGreater(controller.context_compactions, 0)
        self.assertEqual(controller.context_messages_dropped > 0, True)
        # 所有实际请求都满足 prompt token 上限（100 * 消息数 + 50 工具 <= 950）
        for call in stub.calls:
            self.assertLessEqual(len(call["messages"]) * 100 + 50, 950)
            _assert_backfill_complete(self, call["messages"])
        trajectory = [
            json.loads(line)
            for line in (self.output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(any(event["type"] == "context_compaction" for event in trajectory))
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertGreater(metrics["recipe"]["context_compactions"], 0)
        self.assertEqual(metrics["recipe"]["count_source"], "injected")

    def test_stops_when_minimum_context_exceeds_budget_without_llm_call(self):
        agent_path, model_path = self._write_configs(context={"max_prompt_tokens": 100, "max_cache_len": 8192})
        stub = ScriptedClient([{"tool_calls": [{"id": "x", "name": "finish", "arguments": {"summary": "no"}}]}])
        controller = self._controller(agent_path, model_path, llm=stub, token_counter=_simple_counter)
        result = controller.run(self.task)
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.status, "budget_exhausted")
        self.assertIn("prompt_budget", result.reason)
        self.assertEqual(len(stub.calls), 0)
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["recipe"]["prompt_guard_stops"], 1)
        recipes = [
            json.loads(line)
            for line in (self.output / "recipe.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(recipes[-1]["action"], "stop_context")
        self.assertEqual(recipes[-1]["max_tokens"], 0)

    def test_estimated_bytes_observe_mode_does_not_force_guard(self):
        agent_path, model_path = self._write_configs(context={"max_prompt_tokens": 50, "max_cache_len": 8192})
        stub = ScriptedClient([{"tool_calls": [{"id": "x", "name": "finish", "arguments": {"summary": "ok", "status": "success"}}]}])
        # 不注入 token_counter：走 estimated_bytes，默认观测模式不强制窗口约束
        controller = self._controller(agent_path, model_path, llm=stub)
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        self.assertEqual(len(stub.calls), 1)

        # 显式 enforce_estimated_budget 后才强制
        agent_path, model_path = self._write_configs(context={
            "max_prompt_tokens": 50, "max_cache_len": 8192, "enforce_estimated_budget": True})
        stub2 = ScriptedClient([{"tool_calls": [{"id": "x", "name": "finish", "arguments": {"summary": "ok"}}]}])
        controller2 = self._controller(agent_path, model_path, llm=stub2)
        result2 = controller2.run(self.task)
        self.assertEqual(result2.exit_code, 1)
        self.assertEqual(len(stub2.calls), 0)

    def test_server_length_rejection_stops_immediately(self):
        agent_path, model_path = self._write_configs(context={"max_cache_len": 100, "max_prompt_tokens": 0, "tokenizer_path": ""})
        stub = ScriptedClient([
            {
                "finish_reason": "length",
                "content": "",
                "tool_calls": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 0, "total_tokens": 100},
            },
            {"tool_calls": [{"id": "never", "name": "finish", "arguments": {"summary": "should not call"}}]},
        ])
        controller = self._controller(agent_path, model_path, llm=stub)
        result = controller.run(self.task)
        self.assertEqual(result.exit_code, 1)
        self.assertIn("input_context_exceeded_by_server", result.reason)
        self.assertEqual(len(stub.calls), 1)
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["recipe"]["context_rejections"], 1)
        self.assertEqual(metrics["recipe"]["prompt_guard_stops"], 1)

    def test_feedback_policy_compacts_then_decides_with_updated_prompt_tokens(self):
        feedback = {
            "feedback_enabled": False, "thinking_mode": "off", "context_limit": 8192,
            "output_limit": 512, "reserve_tokens": 1024, "safety_margin": 64,
            "min_output_tokens": 128, "reserve_seconds": 30, "max_reflections_per_task": 2,
        }
        agent_path, model_path = self._write_configs(
            context={"max_prompt_tokens": 650, "max_cache_len": 1200}, feedback=feedback)
        script = [{"tool_calls": [{"id": f"f{i}", "name": "read_file", "arguments": {"path": "calc.py"}}]} for i in range(6)]
        script.append({"tool_calls": [{"id": "f6", "name": "finish", "arguments": {"summary": "done", "status": "success"}}]})
        stub = ScriptedClient(script)
        controller = self._controller(agent_path, model_path, llm=stub, token_counter=_simple_counter)
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        for call in stub.calls:
            self.assertLessEqual(len(call["messages"]) * 100 + 50, 650)
            self.assertEqual(call["options"]["max_tokens"], 256)
            self.assertNotIn("reason", call["options"])
            self.assertNotIn("event_key", call["options"])
        recipes = [
            json.loads(line)
            for line in (self.output / "recipe.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for record in recipes:
            self.assertIn("prompt_tokens", record)
            self.assertLessEqual(record["prompt_tokens"], 650)


class ControllerLongTaskGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_guard_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "dummy.py").write_text("def value():\n    return 1\n", encoding="utf-8")
        (self.repo / "test_dummy.py").write_text(
            "import unittest\nfrom dummy import value\n\n\nclass DummyTest(unittest.TestCase):\n"
            "    def test_value(self):\n        self.assertEqual(value(), 1)\n",
            encoding="utf-8",
        )
        self.output = self.tmp / "out"
        self.task = "读取 dummy.py 并确认任务完成。"
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in ("AGENT_LLM_BACKEND", "INFINILM_BASE_URL", "INFINILM_MODEL", "INFINILM_API_KEY",
                    "INFINILM_TOKENIZER_PATH", "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES", "AGENT_RUN_KIND"):
            os.environ.pop(key, None)
        self.agent_path = self.tmp / "agent.yaml"
        self.agent_path.write_text(yaml.safe_dump({"recipe": {"policy": "baseline"}}), encoding="utf-8")
        self.model_path = self.tmp / "model.yaml"
        self.model_path.write_text(yaml.safe_dump({
            "model": {"backend": "infinilm", "infinilm": {
                "base_url": "http://127.0.0.1:1/v1", "model": "m", "max_retries": 0,
                "temperature": 0.0, "max_tokens": 2048, "native_tool_calls": True,
            }},
            "stages": {},
        }, allow_unicode=True), encoding="utf-8")

    def tearDown(self):
        self._env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _controller(self, stub):
        controller = build_controller(
            self.repo, self.output,
            agent_config_path=self.agent_path, model_config_path=self.model_path,
            prompts_config_path=PROJECT_ROOT / "configs" / "prompts.yaml",
            backend_override="mock", token_counter=_simple_counter,
            run_kind="offline_fixture", logger=setup_logger(self.output),
        )
        controller.llm = stub
        controller.native_tool_calls = True
        return controller

    def test_completion_reminder_after_passing_tests_for_baseline(self):
        stub = ScriptedClient([
            {"tool_calls": [{"id": "g1", "name": "run_command", "arguments": {"command": "python3 -m unittest test_dummy -v"}}]},
            {"tool_calls": [{"id": "g2", "name": "finish", "arguments": {"summary": "done", "status": "success"}}]},
        ])
        controller = self._controller(stub)
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        self.assertEqual(len(stub.calls), 2)
        second_messages = stub.calls[1]["messages"]
        self.assertTrue(any(
            "Latest test run passed" in str(m.get("content", "")) for m in second_messages
        ))
        trajectory = [
            json.loads(line)
            for line in (self.output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        evidence_events = [e for e in trajectory if e.get("type") == "test_evidence"]
        self.assertEqual(evidence_events[-1]["classification"], "success")

    def test_repeated_action_reminder(self):
        stub = ScriptedClient([
            {"tool_calls": [{"id": "r1", "name": "read_file", "arguments": {"path": "dummy.py"}}]},
            {"tool_calls": [{"id": "r2", "name": "read_file", "arguments": {"path": "dummy.py"}}]},
            {"tool_calls": [{"id": "r3", "name": "read_file", "arguments": {"path": "dummy.py"}}]},
            {"tool_calls": [{"id": "r4", "name": "finish", "arguments": {"summary": "done", "status": "success"}}]},
        ])
        controller = self._controller(stub)
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        last_messages = stub.calls[3]["messages"]
        self.assertTrue(any(
            "Repeated identical tool calls" in str(m.get("content", "")) for m in last_messages
        ))


if __name__ == "__main__":
    unittest.main()
