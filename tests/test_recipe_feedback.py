"""feedback_v1 自适应推理策略测试（成员 C）。

覆盖：配置校验、联合预算、unittest 证据解析、进展分类、反思一次性触发、
控制器集成（文本/原生协议、多工具回填、截断保护、重复写入跳过、用量缺失）、
真实 HTTP 请求 JSON 捕获与逐请求思考开关。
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

from agent.controller import build_controller
from agent.logging_utils import setup_logger
from agent.llm.base import LLMClient, LLMResponse
from agent.llm.openai_client import LLMHTTPError
from agent.recipe.budget_policy import InferenceBudgetPolicy, build_policy
from agent.recipe.feedback import (
    Decision,
    FeedbackPolicy,
    Observation,
    REFLECTION_PROMPT,
    classify_observations,
    compute_joint_budget,
    estimate_prompt_tokens,
    parse_unittest_evidence,
)
from devtools.scripted_infinilm import ScriptedInfiniLMService

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LEDGER_ORIGINAL = (
    'def format_amount(value):\n'
    '    return f"{value:.2f}"\n'
    '\n'
    '\n'
    'def apply_discount(amount, percent):\n'
    '    """Return amount after percent discount."""\n'
    '    return amount * (1 - percent / 100)\n'
)
LEDGER_INEFFECTIVE_OLD = (
    'def apply_discount(amount, percent):\n'
    '    """Return amount after percent discount."""\n'
    '    return amount * (1 - percent / 100)\n'
)
LEDGER_INEFFECTIVE_NEW = (
    'def apply_discount(amount, percent):\n'
    '    """Return amount after percent discount."""\n'
    '    # bounds are applied below\n'
    '    return amount * (1 - percent / 100)\n'
)
LEDGER_FIXED_OLD = '    return amount * (1 - percent / 100)\n'
LEDGER_FIXED_NEW = '    percent = max(0, min(100, percent))\n    return amount * (1 - percent / 100)\n'

TEST_LEDGER = '''import unittest

from ledger import apply_discount, format_amount


class LedgerTest(unittest.TestCase):
    def test_format_amount_compatibility(self):
        self.assertEqual(format_amount(1.5), "1.50")

    def test_discount_within_range(self):
        self.assertAlmostEqual(apply_discount(100, 10), 90.0)

    def test_discount_over_100_clamped(self):
        self.assertAlmostEqual(apply_discount(100, 150), 0.0)
'''

TEST_OTHER = '''import unittest

from ledger import apply_discount


class OtherTest(unittest.TestCase):
    def test_negative_discount_clamped(self):
        self.assertAlmostEqual(apply_discount(100, -10), 100.0)
'''

CALLER = 'from ledger import apply_discount\n\n\ndef checkout(amount):\n    return apply_discount(amount, 150)\n'


def _tool_call_text(name: str, **arguments) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def _failed_output(cases: list[str] | None = None, value: str = "-50.0", ran: int | None = None,
                   status_lines: dict[str, str] | None = None, include_blocks: bool = True) -> str:
    cases = cases or ["test_discount_over_100_clamped"]
    status_lines = status_lines or {c: "FAIL" for c in cases}
    all_cases = {"test_format_amount_compatibility": "ok", "test_discount_within_range": "ok", **status_lines}
    lines = [f"{name} (test_ledger.LedgerTest.{name}) ... {status}" for name, status in all_cases.items()]
    lines.append("")
    if include_blocks:
        for case in cases:
            lines.extend([
                "=" * 70,
                f"FAIL: {case} (test_ledger.LedgerTest.{case})",
                "-" * 70,
                "Traceback (most recent call last):",
                '  File "test_ledger.py", line 14, in test_x',
                "    self.assertAlmostEqual(apply_discount(100, 150), 0.0)",
                f"AssertionError: {value} != 0.0",
                "",
            ])
    lines.extend([
        "-" * 70,
        f"Ran {ran if ran is not None else len(all_cases)} tests in 0.001s",
        "",
        f"FAILED (failures={len(cases)})",
    ])
    return "\n".join(lines)


def _success_output() -> str:
    return (
        "test_format_amount_compatibility (test_ledger.LedgerTest.test_format_amount_compatibility) ... ok\n"
        "test_discount_within_range (test_ledger.LedgerTest.test_discount_within_range) ... ok\n"
        "test_discount_over_100_clamped (test_ledger.LedgerTest.test_discount_over_100_clamped) ... ok\n\n"
        "----------------------------------------------------------------------\n"
        "Ran 3 tests in 0.001s\n\n"
        "OK\n"
    )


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
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            content=item.get("content", ""),
            tool_calls=copy.deepcopy(item.get("tool_calls", [])),
            finish_reason=item.get("finish_reason", "tool_calls" if item.get("tool_calls") else "stop"),
            usage=copy.deepcopy(item.get("usage", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})),
            latency_ms=1.0,
        )


def _assert_backfill_complete(testcase: unittest.TestCase, messages: list[dict]) -> None:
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


class RecipeTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_recipe_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "ledger.py").write_text(LEDGER_ORIGINAL, encoding="utf-8")
        (self.repo / "test_ledger.py").write_text(TEST_LEDGER, encoding="utf-8")
        (self.repo / "test_other.py").write_text(TEST_OTHER, encoding="utf-8")
        (self.repo / "caller.py").write_text(CALLER, encoding="utf-8")
        self.output = self.tmp / "out"
        self.task = "修复 ledger.apply_discount 的边界处理，保持 format_amount 兼容，并运行测试验证。"
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in (
            "AGENT_LLM_BACKEND", "INFINILM_BASE_URL", "INFINILM_MODEL", "INFINILM_API_KEY",
            "CLOUD_API_BASE_URL", "CLOUD_MODEL", "CLOUD_API_KEY", "LLM_TIMEOUT_SECONDS",
            "LLM_MAX_RETRIES", "AGENT_RUN_KIND",
        ):
            os.environ.pop(key, None)

    def tearDown(self):
        self._env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_agent_config(self, policy: str = "feedback_v1", feedback: dict | None = None,
                           agent_overrides: dict | None = None) -> Path:
        cfg = {
            "recipe": {
                "policy": policy,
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
            }
        }
        if feedback:
            cfg["recipe"]["feedback_v1"].update(feedback)
        if agent_overrides:
            cfg.update(agent_overrides)
        path = self.tmp / "agent_recipe.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    def write_model_config(self, base_url: str | None = None, model: str = "mock-model") -> Path:
        infinilm = {
            "base_url": base_url or "http://127.0.0.1:1/v1",
            "model": model,
            "api_key": "",
            "timeout_seconds": 5,
            "max_retries": 0,
            "temperature": 0.0,
            "max_tokens": 2048,
            "native_tool_calls": True,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        cfg = {
            "model": {"backend": "infinilm", "infinilm": infinilm},
            "llm": {"timeout_seconds": None, "max_retries": None},
            "stages": {
                "explore": {"max_tokens": 512, "temperature": 0.0},
                "implement": {"max_tokens": 2048, "temperature": 0.0},
                "test": {"max_tokens": 1024, "temperature": 0.0},
                "diagnose": {"max_tokens": 1536, "temperature": 0.0},
                "review": {"max_tokens": 1024, "temperature": 0.0},
                "finalize": {"max_tokens": 512, "temperature": 0.0},
            },
        }
        path = self.tmp / "model_recipe.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return path

    def make_controller(self, *, agent_config: Path, model_config: Path, backend_override="mock",
                        mock_script=None, token_counter=None, run_kind=None,
                        llm: LLMClient | None = None):
        kwargs = dict(
            agent_config_path=agent_config,
            model_config_path=model_config,
            prompts_config_path=PROJECT_ROOT / "configs" / "prompts.yaml",
            backend_override=backend_override,
            mock_script=mock_script,
            token_counter=token_counter,
            run_kind=run_kind,
            logger=setup_logger(self.output),
        )
        controller = build_controller(self.repo, self.output, **kwargs)
        if llm is not None:
            controller.llm = llm
            controller.native_tool_calls = bool(getattr(llm, "native_tool_calls", False))
        return controller


class PolicyConfigTest(unittest.TestCase):
    def test_default_and_explicit_baseline_and_unknown_policy(self):
        default_policy = build_policy({}, {"model": {"max_tokens": 2048, "temperature": 0.0}, "stages": {}})
        explicit_policy = build_policy(
            {"recipe": {"policy": "baseline"}}, {"model": {"max_tokens": 2048, "temperature": 0.0}, "stages": {}}
        )
        self.assertIsInstance(default_policy, InferenceBudgetPolicy)
        self.assertEqual(default_policy.name, "baseline")
        self.assertEqual(
            default_policy.build_options(stage="explore", remaining_tokens=1000, failure_count=1),
            explicit_policy.build_options(stage="explore", remaining_tokens=1000, failure_count=1),
        )
        with self.assertRaises(ValueError) as ctx:
            build_policy({"recipe": {"policy": "does_not_exist"}}, {"model": {}, "stages": {}})
        self.assertIn("unknown recipe policy", str(ctx.exception))
        self.assertIn("does_not_exist", str(ctx.exception))

    def test_feedback_v1_config_validation_and_thinking_modes(self):
        model_cfg = {"model": {"max_tokens": 2048, "temperature": 0.0}, "stages": {"explore": {"max_tokens": 512}}}
        policy = build_policy({"recipe": {"policy": "feedback_v1"}}, model_cfg)
        self.assertIsInstance(policy, FeedbackPolicy)
        self.assertEqual(policy.name, "feedback_v1")
        self.assertTrue(policy.feedback_enabled)
        self.assertEqual(policy.thinking_mode, "off")
        self.assertEqual(policy.context_limit, 8192)
        self.assertEqual(policy.output_limit, 512)

        on_policy = build_policy(
            {"recipe": {"policy": "feedback_v1", "feedback_v1": {"feedback_enabled": False, "thinking_mode": "on"}}},
            model_cfg,
        )
        self.assertFalse(on_policy.feedback_enabled)
        self.assertEqual(on_policy.thinking_mode, "on")

        # YAML 未加引号的 off 会解析为布尔值：仍明确归一化为 off/on
        bool_policy = build_policy(
            {"recipe": {"policy": "feedback_v1", "feedback_v1": {"thinking_mode": False}}}, model_cfg
        )
        self.assertEqual(bool_policy.thinking_mode, "off")
        with self.assertRaises(ValueError):
            build_policy(
                {"recipe": {"policy": "feedback_v1", "feedback_v1": {"thinking_mode": "sometimes"}}}, model_cfg
            )


class JointBudgetTest(unittest.TestCase):
    def test_constructor_example_and_clamping(self):
        action, max_tokens, reason, limits = compute_joint_budget(
            target_tokens=1536, output_limit=2048, context_limit=8192, prompt_tokens=7600,
            remaining_tokens=12000, reserve_tokens=4000, safety_margin=64, min_output_tokens=128,
            token_budget_enabled=True, count_source="injected",
        )
        self.assertEqual(action, "generate")
        self.assertEqual(max_tokens, 336)
        self.assertEqual(limits["context_room"], 528)
        self.assertEqual(limits["task_room"], 336)
        self.assertEqual(limits["limiting_constraint"], "task_room")
        self.assertTrue(limits["clamped"])
        self.assertIn("task_room", reason)

    def test_minimum_threshold_exact_and_below(self):
        action, max_tokens, reason, limits = compute_joint_budget(
            target_tokens=1536, output_limit=2048, context_limit=8192, prompt_tokens=7600,
            remaining_tokens=11700, reserve_tokens=4000, safety_margin=64, min_output_tokens=128,
            token_budget_enabled=True, count_source="injected",
        )
        self.assertEqual(action, "stop_budget")
        self.assertEqual(max_tokens, 0)
        self.assertEqual(limits["task_room"], 36)
        self.assertIn("insufficient_min_output_tokens", reason)
        self.assertIn("task_room", reason)

        exact_remaining = 128 + 7600 + 4000 + 64
        action, max_tokens, _reason, limits = compute_joint_budget(
            target_tokens=1536, output_limit=2048, context_limit=8192, prompt_tokens=7600,
            remaining_tokens=exact_remaining, reserve_tokens=4000, safety_margin=64, min_output_tokens=128,
            token_budget_enabled=True, count_source="injected",
        )
        self.assertEqual(action, "generate")
        self.assertEqual(max_tokens, 128)
        self.assertEqual(limits["task_room"], 128)

    def test_negative_balances_and_disabled_budgets(self):
        action, max_tokens, reason, limits = compute_joint_budget(
            target_tokens=1536, output_limit=2048, context_limit=8192, prompt_tokens=9000,
            remaining_tokens=100000, reserve_tokens=4000, safety_margin=64, min_output_tokens=128,
        )
        self.assertEqual(action, "stop_context")
        self.assertEqual(max_tokens, 0)
        self.assertLess(limits["context_room"], 0)
        self.assertIn("context_budget_exhausted", reason)

        action, max_tokens, _reason, limits = compute_joint_budget(
            target_tokens=1536, output_limit=2048, context_limit=8192, prompt_tokens=7600,
            remaining_tokens=100, reserve_tokens=4000, safety_margin=64, min_output_tokens=128,
        )
        self.assertEqual(action, "stop_budget")
        self.assertEqual(max_tokens, 0)
        self.assertLess(limits["task_room"], 0)

        # 总 Token 预算关闭：任务余额约束不参与
        action, max_tokens, _reason, limits = compute_joint_budget(
            target_tokens=1536, output_limit=2048, context_limit=8192, prompt_tokens=7600,
            remaining_tokens=100, reserve_tokens=4000, safety_margin=64, min_output_tokens=128,
            token_budget_enabled=False, count_source="injected",
        )
        self.assertEqual(action, "generate")
        self.assertEqual(max_tokens, 528)
        self.assertIsNone(limits["task_room"])

    def test_estimated_bytes_is_observe_mode_until_explicitly_enforced(self):
        action, max_tokens, reason, limits = compute_joint_budget(
            target_tokens=1536, output_limit=2048, context_limit=8192, prompt_tokens=7600,
            remaining_tokens=12000, reserve_tokens=4000, safety_margin=64, min_output_tokens=128,
            token_budget_enabled=True, count_source="estimated_bytes",
        )
        self.assertEqual(action, "generate")
        self.assertEqual(max_tokens, 1536)
        self.assertFalse(limits["window_enforced"])
        self.assertIn("observe_mode", reason)
        self.assertEqual(limits["task_room"], 336)
        self.assertIn("window_constraints_unenforced", limits)

        action, max_tokens, _reason, limits = compute_joint_budget(
            target_tokens=1536, output_limit=2048, context_limit=8192, prompt_tokens=7600,
            remaining_tokens=12000, reserve_tokens=4000, safety_margin=64, min_output_tokens=128,
            token_budget_enabled=True, count_source="estimated_bytes", enforce_estimated_budget=True,
        )
        self.assertEqual(action, "generate")
        self.assertEqual(max_tokens, 336)
        self.assertTrue(limits["window_enforced"])
        self.assertTrue(limits["clamped"])

    def test_estimate_prompt_tokens_tracks_chinese_and_tools(self):
        base_messages = [{"role": "user", "content": "hello"}]
        ascii_count, source = estimate_prompt_tokens(base_messages, [])
        self.assertEqual(source, "estimated_bytes")
        chinese_count, _ = estimate_prompt_tokens([{"role": "user", "content": "你好世界"}], [])
        self.assertGreater(chinese_count, ascii_count)
        with_tools, _ = estimate_prompt_tokens(
            base_messages, [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
        )
        self.assertGreater(with_tools, ascii_count)
        with_prompt, _ = estimate_prompt_tokens(
            base_messages + [{"role": "user", "content": REFLECTION_PROMPT}], []
        )
        self.assertGreater(with_prompt, ascii_count)


class EvidenceParsingTest(unittest.TestCase):
    def test_complete_failure_evidence(self):
        evidence = parse_unittest_evidence(
            command="python -m unittest test_ledger -v",
            stdout=_failed_output(),
            returncode=1,
        )
        self.assertTrue(evidence.evidence_complete)
        self.assertEqual(evidence.error_kind, "")
        self.assertEqual(len(evidence.collected_cases), 3)
        self.assertEqual(evidence.failed_cases, ("test_ledger.LedgerTest.test_discount_over_100_clamped",))
        self.assertTrue(evidence.fingerprint)
        self.assertEqual(evidence.scope, parse_unittest_evidence(
            command="python -m unittest test_ledger -v", stdout=_failed_output(value="-40.0"), returncode=1
        ).scope)

    def test_fingerprint_same_after_numeric_noise_and_changes_on_message(self):
        base = parse_unittest_evidence(command="cmd", stdout=_failed_output(value="-50.0"), returncode=1)
        noisy = parse_unittest_evidence(command="cmd", stdout=_failed_output(value="-40.0"), returncode=1)
        self.assertEqual(base.fingerprint, noisy.fingerprint)
        changed = parse_unittest_evidence(
            command="cmd",
            stdout=_failed_output(value="-50.0").replace("AssertionError: -50.0 != 0.0", "AssertionError: borderRadius mismatch"),
            returncode=1,
        )
        self.assertNotEqual(base.fingerprint, changed.fingerprint)

    def test_success_evidence(self):
        evidence = parse_unittest_evidence(
            command="python -m unittest test_ledger -v", stdout=_success_output(), returncode=0
        )
        self.assertTrue(evidence.evidence_complete)
        self.assertEqual(evidence.failed_cases, ())
        self.assertEqual(len(evidence.collected_cases), 3)

    def test_unknown_evidence_cases(self):
        command = "python -m unittest test_ledger -v"
        cases = {
            "timeout": parse_unittest_evidence(command=command, stdout=_failed_output(), returncode=None, timed_out=True),
            "truncated_marker": parse_unittest_evidence(
                command=command, stdout=_failed_output() + "\n...[truncated]...", returncode=1
            ),
            "truncated_flag": parse_unittest_evidence(
                command=command, stdout=_failed_output(), returncode=1, output_truncated=True
            ),
            "nonzero_env": parse_unittest_evidence(command=command, stdout=_failed_output(), returncode=2),
            "summary_only": parse_unittest_evidence(
                command=command, stdout="Ran 3 tests in 0.001s\n\nFAILED (failures=1)\n", returncode=1
            ),
            "collection_error": parse_unittest_evidence(
                command=command,
                stdout=(
                    "test_broken (unittest.loader._FailedTest.test_broken) ... ERROR\n\n"
                    "======================================================================\n"
                    "ERROR: test_broken (unittest.loader._FailedTest.test_broken)\n"
                    "----------------------------------------------------------------------\n"
                    "ImportError: Failed to import test module\n\n"
                    "Ran 1 test in 0.001s\n\nFAILED (errors=1)\n"
                ),
                returncode=1,
            ),
            "summary_count_mismatch": parse_unittest_evidence(
                command=command, stdout=_failed_output(ran=5), returncode=1
            ),
        }
        for name, evidence in cases.items():
            with self.subTest(name=name):
                self.assertFalse(evidence.evidence_complete, name)
                self.assertTrue(evidence.error_kind, name)

    def test_failure_count_mismatch_is_unknown(self):
        output = _failed_output(cases=["test_discount_over_100_clamped"]).replace(
            "FAILED (failures=1)", "FAILED (failures=2)"
        )
        evidence = parse_unittest_evidence(command="cmd", stdout=output, returncode=1)
        self.assertFalse(evidence.evidence_complete)
        self.assertEqual(evidence.error_kind, "failure_count_mismatch")


class FeedbackSessionTest(unittest.TestCase):
    def _policy(self, **config) -> FeedbackPolicy:
        cfg = {
            "feedback_enabled": True,
            "thinking_mode": "off",
            "context_limit": 8192,
            "output_limit": 512,
            "reserve_tokens": 1024,
            "safety_margin": 64,
            "min_output_tokens": 128,
            "reserve_seconds": 30,
            "max_reflections_per_task": 2,
        }
        cfg.update(config)
        return FeedbackPolicy(
            config=cfg,
            stages={"explore": {"max_tokens": 512}, "diagnose": {"max_tokens": 1536}},
            default_max_tokens=2048,
            default_temperature=0.0,
            token_counter=lambda messages, tools: (100, "injected"),
        )

    def _observe(self, policy: FeedbackPolicy, output: str, *, revision: int, returncode: int = 1,
                 command: str = "python -m unittest test_ledger -v", stage: str = "diagnose") -> dict:
        return policy.observe_test(
            command=command, cwd=".", stdout=output, stderr="", returncode=returncode,
            edit_revision=revision, stage=stage,
        )

    def _observation(self, **overrides) -> Observation:
        data = dict(
            stage="diagnose", edit_revision=1, test_scope="scope", failed_cases=("a",), fingerprint="fp",
            evidence_complete=True, remaining_tokens=100000, remaining_seconds=100.0,
            prompt_tokens=100, count_source="injected", context_limit=8192, output_limit=512,
            reserve_tokens=1024, safety_margin=64, min_output_tokens=128,
            token_budget_enabled=True, time_budget_enabled=True,
        )
        data.update(overrides)
        return Observation(**data)

    def test_stalled_reflection_is_once_and_idempotent_until_committed(self):
        policy = self._policy()
        first = self._observe(policy, _failed_output(), revision=0)
        self.assertEqual(first["classification"], "first_failure")
        self.assertFalse(policy.reflection_due(100.0, True))

        stalled = self._observe(policy, _failed_output(), revision=1)
        self.assertEqual(stalled["classification"], "stalled")
        self.assertTrue(policy.reflection_due(100.0, True))

        obs = self._observation()
        decision_a = policy.decide(obs)
        decision_b = policy.decide(obs)
        self.assertEqual(decision_a.mode, "reflect")
        self.assertTrue(decision_a.intervention)
        self.assertEqual(decision_a.event_key, decision_b.event_key)
        self.assertEqual(decision_a.max_tokens, decision_b.max_tokens)
        # 重复调用 decide 不消耗反思机会
        self.assertEqual(policy.reflections_used, 0)
        self.assertEqual(policy.reflected_events, set())

        self.assertTrue(policy.commit_request(decision_a))
        self.assertEqual(policy.reflections_used, 1)
        self.assertFalse(policy.commit_request(decision_a))
        self.assertEqual(policy.reflections_used, 1)
        self.assertFalse(policy.reflection_due(100.0, True))
        self.assertEqual(policy.decide(obs).mode, "direct")

        # 同一事件后续再次出现也不重复反思
        again = self._observe(policy, _failed_output(), revision=2)
        self.assertEqual(again["classification"], "stalled")
        self.assertFalse(policy.reflection_due(100.0, True))

        # 任务重启（新策略实例）后可重新触发
        restarted = self._policy()
        self._observe(restarted, _failed_output(), revision=0)
        self._observe(restarted, _failed_output(), revision=1)
        self.assertTrue(restarted.reflection_due(100.0, True))

    def test_feedback_disabled_and_time_and_count_limits(self):
        disabled = self._policy(feedback_enabled=False)
        self._observe(disabled, _failed_output(), revision=0)
        self._observe(disabled, _failed_output(), revision=1)
        self.assertFalse(disabled.reflection_due(100.0, True))
        self.assertFalse(disabled.decide(self._observation()).intervention)

        zero_time = self._policy()
        self._observe(zero_time, _failed_output(), revision=0)
        self._observe(zero_time, _failed_output(), revision=1)
        self.assertFalse(zero_time.reflection_due(0.0, True))
        self.assertFalse(zero_time.reflection_due(29.9, True))
        self.assertTrue(zero_time.reflection_due(30.0, True))
        self.assertTrue(zero_time.reflection_due(0.0, False))
        decision = zero_time.decide(self._observation(remaining_seconds=0.0))
        self.assertEqual(decision.mode, "direct")
        self.assertFalse(decision.intervention)

        limited = self._policy(max_reflections_per_task=1)
        self._observe(limited, _failed_output(), revision=0)
        self._observe(limited, _failed_output(), revision=1)
        d1 = limited.decide(self._observation())
        self.assertTrue(limited.commit_request(d1))
        # 构造第二个不同事件（不同失败集合/指纹）
        other_output = _failed_output(
            cases=["test_discount_over_100_clamped", "test_discount_within_range"],
            status_lines={
                "test_discount_over_100_clamped": "FAIL",
                "test_discount_within_range": "FAIL",
            },
        )
        self._observe(limited, other_output, revision=2)
        self._observe(limited, other_output, revision=3)
        self.assertFalse(limited.reflection_due(100.0, True))

    def test_progress_regression_rerun_unknown_and_success(self):
        policy = self._policy()
        two_failed = _failed_output(
            cases=["test_discount_over_100_clamped", "test_discount_within_range"],
            status_lines={"test_discount_over_100_clamped": "FAIL", "test_discount_within_range": "FAIL"},
        )
        one_failed = _failed_output()
        self.assertEqual(self._observe(policy, two_failed, revision=0)["classification"], "first_failure")
        self.assertEqual(self._observe(policy, one_failed, revision=1)["classification"], "progress")
        self.assertFalse(policy.reflection_due(100.0, True))

        # 回归：{A,B} -> {C}
        policy = self._policy()
        self._observe(policy, two_failed, revision=0)
        regression_output = _failed_output(
            cases=["test_format_amount_compatibility"],
            status_lines={
                "test_format_amount_compatibility": "FAIL",
                "test_discount_over_100_clamped": "ok",
                "test_discount_within_range": "ok",
            },
        )
        self.assertEqual(self._observe(policy, regression_output, revision=1)["classification"], "regression")
        self.assertFalse(policy.reflection_due(100.0, True))

        # 无修改重跑：不新增反思
        policy = self._policy()
        self._observe(policy, one_failed, revision=0)
        self.assertEqual(self._observe(policy, one_failed, revision=0)["classification"], "rerun")
        self.assertFalse(policy.reflection_due(100.0, True))

        # 未知证据打断连续判断
        policy = self._policy()
        self._observe(policy, one_failed, revision=0)
        unknown = policy.observe_test(
            command="python -m unittest test_ledger -v", cwd=".", stdout="Traceback... only tail", returncode=1,
            edit_revision=1, stage="diagnose",
        )
        self.assertEqual(unknown["classification"], "unknown")
        self.assertEqual(self._observe(policy, one_failed, revision=2)["classification"], "first_failure")
        self.assertFalse(policy.reflection_due(100.0, True))

        # 成功测试结束当前事件
        policy = self._policy()
        self._observe(policy, one_failed, revision=0)
        self._observe(policy, one_failed, revision=1)
        self.assertTrue(policy.reflection_due(100.0, True))
        success = policy.observe_test(
            command="python -m unittest test_ledger -v", cwd=".", stdout=_success_output(), returncode=0,
            edit_revision=2, stage="test",
        )
        self.assertEqual(success["classification"], "success")
        self.assertIsNone(policy.pending_reflection)
        self.assertFalse(policy.reflection_due(100.0, True))

        # 测试范围变化：不同命令/收集用例 -> 不比较
        policy = self._policy()
        self._observe(policy, one_failed, revision=0)
        other = policy.observe_test(
            command="python -m unittest test_other -v", cwd=".", stdout=one_failed, returncode=1,
            edit_revision=1, stage="diagnose",
        )
        self.assertEqual(other["classification"], "first_failure")
        self.assertFalse(policy.reflection_due(100.0, True))

    def test_pure_classify_observations(self):
        prev = {"failed_cases": ("a", "b"), "fingerprint": "fp", "edit_revision": 0}
        self.assertEqual(classify_observations(prev, {"failed_cases": ("a",), "fingerprint": "fp", "edit_revision": 1}), "progress")
        self.assertEqual(classify_observations(prev, {"failed_cases": ("c",), "fingerprint": "fp", "edit_revision": 1}), "regression")
        self.assertEqual(classify_observations(prev, {"failed_cases": ("a", "b"), "fingerprint": "fp", "edit_revision": 1}), "stalled")
        self.assertEqual(classify_observations(prev, {"failed_cases": ("a", "b"), "fingerprint": "fp2", "edit_revision": 1}), "changed_failure")
        self.assertEqual(classify_observations(prev, {"failed_cases": ("a", "b"), "fingerprint": "fp", "edit_revision": 0}), "rerun")
        self.assertEqual(classify_observations(None, prev), "first_failure")


class ControllerFeedbackIntegrationTest(RecipeTestBase):
    def _feedback_script(self) -> list[str]:
        test_cmd = "python -m unittest test_ledger -v"
        return [
            _tool_call_text("run_command", command=test_cmd),
            _tool_call_text("apply_patch", path="ledger.py", old=LEDGER_INEFFECTIVE_OLD, new=LEDGER_INEFFECTIVE_NEW),
            _tool_call_text("run_command", command=test_cmd),
            _tool_call_text("read_file", path="caller.py"),
            _tool_call_text("apply_patch", path="ledger.py", old=LEDGER_FIXED_OLD, new=LEDGER_FIXED_NEW),
            _tool_call_text("run_command", command=test_cmd),
            _tool_call_text("finish", summary="fixed discount clamp", status="success"),
        ]

    def test_controller_triggers_reflection_once_and_logs_recipe(self):
        agent_cfg = self.write_agent_config()
        model_cfg = self.write_model_config()
        script = self._feedback_script()
        counter = lambda messages, tools: (100, "injected")
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, mock_script=script,
            token_counter=counter, run_kind="offline_fixture",
        )
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        self.assertEqual(result.exit_code, 0)
        self.assertIn("max(0, min(100, percent))", (self.repo / "ledger.py").read_text(encoding="utf-8"))

        calls = controller.llm.calls
        self.assertEqual(len(calls), 7)
        prompt_calls = [
            index for index, call in enumerate(calls)
            if any(REFLECTION_PROMPT in str(message.get("content", "")) for message in call["messages"])
        ]
        self.assertEqual(prompt_calls, [3])  # 第 4 次请求（读取调用者）获得反馈提示
        # 反馈提示只出现在请求副本中，不污染后续记忆
        for call in calls:
            occurrences = sum(str(m.get("content", "")).count(REFLECTION_PROMPT) for m in call["messages"])
            self.assertEqual(occurrences, 1 if call is calls[3] else 0)
        for call in calls:
            self.assertEqual(call["options"]["max_tokens"], 512)
            for private_key in ("reason", "event_key", "limits", "mode", "action", "observation_class"):
                self.assertNotIn(private_key, call["options"])

        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["recipe_policy"], "feedback_v1")
        self.assertEqual(metrics["recipe"]["interventions"], 1)
        self.assertEqual(metrics["recipe"]["reflections_committed"], 1)
        self.assertEqual(metrics["recipe"]["decision_count"], 7)
        self.assertEqual(metrics["run_kind"], "offline_fixture")
        self.assertEqual(metrics["stop_reason"], "finish_tool")

        recipe_lines = [
            json.loads(line)
            for line in (self.output / "recipe.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(recipe_lines), 7)
        interventions = [line for line in recipe_lines if line["intervention"]]
        self.assertEqual(len(interventions), 1)
        self.assertEqual(interventions[0]["mode"], "reflect")
        self.assertEqual(interventions[0]["step"], 4)
        self.assertFalse(interventions[0]["thinking_requested"])
        self.assertIn("count_source", interventions[0])
        self.assertIn("limits", interventions[0])

        trajectory = [
            json.loads(line)
            for line in (self.output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        llm_events = [event for event in trajectory if event["type"] == "llm"]
        self.assertEqual(len(llm_events), 7)
        for event in llm_events:
            self.assertIn("recipe", event)
            self.assertEqual(event["recipe"]["policy"], "feedback_v1")
        evidence_events = [event for event in trajectory if event["type"] == "test_evidence"]
        classifications = [event["classification"] for event in evidence_events]
        self.assertIn("first_failure", classifications)
        self.assertIn("stalled", classifications)
        self.assertIn("success", classifications)

    def test_rerun_without_edit_and_scope_change_do_not_trigger(self):
        agent_cfg = self.write_agent_config()
        model_cfg = self.write_model_config()
        script = [
            _tool_call_text("run_command", command="python -m unittest test_ledger -v"),
            _tool_call_text("run_command", command="python -m unittest test_ledger -v"),
            _tool_call_text("run_command", command="python -m unittest test_other -v"),
            _tool_call_text("finish", summary="done", status="success"),
        ]
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, mock_script=script,
            token_counter=lambda messages, tools: (100, "injected"),
        )
        result = controller.run(self.task)
        self.assertEqual(result.status, "success")
        self.assertEqual(controller.recipe_interventions, 0)
        for call in controller.llm.calls:
            self.assertFalse(any(REFLECTION_PROMPT in str(m.get("content", "")) for m in call["messages"]))
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["recipe"]["interventions"], 0)

    def test_http_504_and_tool_error_do_not_accumulate_stall(self):
        agent_cfg = self.write_agent_config()
        model_cfg = self.write_model_config()
        test_cmd = "python -m unittest test_ledger -v"
        stub = ScriptedNativeClient([
            {"tool_calls": [{"id": "c1", "name": "run_command", "arguments": {"command": test_cmd}}]},
            LLMHTTPError(504, "timeout_error", "Request deadline exceeded"),
            {"tool_calls": [{"id": "c2", "name": "run_command", "arguments": {"command": test_cmd, "cwd": "../outside"}}]},
            {"tool_calls": [{"id": "c3", "name": "finish", "arguments": {"summary": "done", "status": "success"}}]},
        ])
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, llm=stub,
            token_counter=lambda messages, tools: (100, "injected"), run_kind="offline_fixture",
        )
        result = controller.run(self.task)
        self.assertEqual(result.status, "success")
        self.assertEqual(controller.recipe_interventions, 0)
        self.assertFalse(any(
            REFLECTION_PROMPT in str(m.get("content", ""))
            for call in stub.calls for m in call["messages"]
        ))
        trajectory = [
            json.loads(line)
            for line in (self.output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(any(event["type"] == "llm_error" and "504" in event["error"] for event in trajectory))
        evidence_events = [event for event in trajectory if event["type"] == "test_evidence"]
        self.assertTrue(any(event["classification"] == "unknown" for event in evidence_events))
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["recipe"]["interventions"], 0)
        # 工具错误语义仍保留在工具执行轨迹中
        tool_events = [event for event in trajectory if event["type"] == "tool"]
        self.assertTrue(any(not event.get("result", {}).get("ok", True) for event in tool_events))

    def test_multi_native_calls_keep_backfill_and_reflect_after_last_tool_result(self):
        agent_cfg = self.write_agent_config()
        model_cfg = self.write_model_config()
        test_cmd = "python -m unittest test_ledger -v"
        stub = ScriptedNativeClient([
            {"tool_calls": [{"id": "n1", "name": "run_command", "arguments": {"command": test_cmd}}]},
            {"tool_calls": [
                {"id": "n2", "name": "apply_patch", "arguments": {
                    "path": "ledger.py", "old": LEDGER_INEFFECTIVE_OLD, "new": LEDGER_INEFFECTIVE_NEW}},
                {"id": "n3", "name": "run_command", "arguments": {"command": test_cmd}},
            ]},
            {"tool_calls": [{"id": "n4", "name": "read_file", "arguments": {"path": "caller.py"}}]},
            {"tool_calls": [{"id": "n5", "name": "apply_patch", "arguments": {
                "path": "ledger.py", "old": LEDGER_FIXED_OLD, "new": LEDGER_FIXED_NEW}}]},
            {"tool_calls": [{"id": "n6", "name": "run_command", "arguments": {"command": test_cmd}}]},
            {"tool_calls": [{"id": "n7", "name": "finish", "arguments": {"summary": "fixed", "status": "success"}}]},
        ])
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, llm=stub,
            token_counter=lambda messages, tools: (100, "injected"), run_kind="offline_fixture",
        )
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        self.assertEqual(controller.recipe_interventions, 1)
        for call in stub.calls:
            _assert_backfill_complete(self, call["messages"])
        reflect_request = stub.calls[2]["messages"]
        prompt_indices = [i for i, m in enumerate(reflect_request) if m.get("content") == REFLECTION_PROMPT]
        self.assertEqual(len(prompt_indices), 1)
        tool_indices = [i for i, m in enumerate(reflect_request) if m.get("role") == "tool"]
        self.assertGreater(prompt_indices[0], max(tool_indices))
        # 所有原生调用 ID 成对，且干预在最后一条工具结果之后
        self.assertEqual(len([m for m in reflect_request if m.get("role") == "tool"]), 3)

    def test_truncated_and_invalid_tool_arguments_never_modify_files(self):
        agent_cfg = self.write_agent_config()
        model_cfg = self.write_model_config()
        stub = ScriptedNativeClient([
            {
                "finish_reason": "length",
                "tool_calls": [{
                    "id": "t1", "name": "apply_patch",
                    "arguments": '{"path": "ledger.py", "old": "def apply_discount", "new": "def broken',
                }],
            },
            {
                "finish_reason": "length",
                "content": '<tool_call>{"name": "apply_patch", "arguments": {"path": "ledger.py", "old": "return',
                "tool_calls": [],
            },
            {"tool_calls": [{"id": "t2", "name": "finish", "arguments": {"summary": "done", "status": "success"}}]},
        ])
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, llm=stub,
            token_counter=lambda messages, tools: (100, "injected"), run_kind="offline_fixture",
        )
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        self.assertEqual((self.repo / "ledger.py").read_text(encoding="utf-8"), LEDGER_ORIGINAL)
        payloads = [call["messages"] for call in stub.calls]
        _assert_backfill_complete(self, payloads[1])
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(metrics["recipe"]["truncations"], 1)
        self.assertEqual(metrics["tools"].get("apply_patch", 0), 0)

    def test_duplicate_native_edit_in_same_response_is_skipped(self):
        agent_cfg = self.write_agent_config()
        model_cfg = self.write_model_config()
        patch_args = {"path": "ledger.py", "old": LEDGER_FIXED_OLD, "new": LEDGER_FIXED_NEW}
        stub = ScriptedNativeClient([
            {"tool_calls": [
                {"id": "d1", "name": "apply_patch", "arguments": patch_args},
                {"id": "d2", "name": "apply_patch", "arguments": dict(patch_args)},
            ]},
            {"tool_calls": [{"id": "d3", "name": "finish", "arguments": {"summary": "done", "status": "success"}}]},
        ])
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, llm=stub,
            token_counter=lambda messages, tools: (100, "injected"), run_kind="offline_fixture",
        )
        result = controller.run(self.task)
        self.assertEqual(result.status, "success", result)
        _assert_backfill_complete(self, stub.calls[1]["messages"])
        tool_msgs = [m for m in stub.calls[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["d1", "d2"])
        self.assertIn("[tool ok]", tool_msgs[0]["content"])
        self.assertIn("duplicate", tool_msgs[1]["content"].lower())
        self.assertEqual((self.repo / "ledger.py").read_text(encoding="utf-8").count("percent = max(0, min(100, percent))"), 1)
        self.assertEqual(len(controller.edit_log), 1)

    def test_missing_usage_is_marked_and_outputs_readable(self):
        agent_cfg = self.write_agent_config()
        model_cfg = self.write_model_config()
        stub = ScriptedNativeClient([
            {"tool_calls": [{"id": "u1", "name": "finish", "arguments": {"summary": "done", "status": "success"}}], "usage": {}},
        ])
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, llm=stub,
            token_counter=lambda messages, tools: (100, "injected"), run_kind="offline_fixture",
        )
        result = controller.run(self.task)
        self.assertEqual(result.status, "success")
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["llm"]["usage_missing"], 1)
        self.assertEqual(metrics["llm"]["total_tokens"], 0)
        self.assertEqual(metrics["recipe"]["usage_missing"], 1)
        recipes = [
            json.loads(line)
            for line in (self.output / "recipe.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(recipes[0]["usage_source"], "missing")

    def test_budget_exit_stops_without_calling_model_and_writes_artifacts(self):
        agent_cfg = self.write_agent_config(feedback={"context_limit": 50})
        model_cfg = self.write_model_config()
        stub = ScriptedNativeClient([
            {"tool_calls": [{"id": "x", "name": "finish", "arguments": {"summary": "should not run"}}]}
        ])
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, llm=stub,
            token_counter=lambda messages, tools: (100, "injected"), run_kind="offline_fixture",
        )
        result = controller.run(self.task)
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.status, "budget_exhausted")
        self.assertEqual(len(stub.calls), 0)
        self.assertEqual(controller.budget.steps_used, 0)
        for name in ("agent.log", "trajectory.jsonl", "recipe.jsonl", "metrics.json", "result.json"):
            self.assertTrue((self.output / name).is_file(), name)
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertIn("context_budget_exhausted", metrics["stop_reason"])
        recipes = [
            json.loads(line)
            for line in (self.output / "recipe.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(recipes[-1]["action"], "stop_context")
        self.assertEqual(recipes[-1]["max_tokens"], 0)
        trajectory = [
            json.loads(line)
            for line in (self.output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertTrue(any(event["type"] == "recipe_decision" for event in trajectory))

    def test_min_output_budget_exit(self):
        agent_cfg = self.write_agent_config()
        model_cfg = self.write_model_config()
        stub = ScriptedNativeClient([
            {"tool_calls": [{"id": "x", "name": "finish", "arguments": {"summary": "should not run"}}]}
        ])
        controller = self.make_controller(
            agent_config=agent_cfg, model_config=model_cfg, llm=stub,
            token_counter=lambda messages, tools: (100, "injected"), run_kind="offline_fixture",
        )
        controller.budget.max_tokens = 1238  # task_room = 1238 - 100 - 1024 - 64 = 50 < 128
        result = controller.run(self.task)
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(len(stub.calls), 0)
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertIn("insufficient_min_output_tokens", metrics["stop_reason"])


class HTTPPayloadTest(RecipeTestBase):
    def test_final_http_payload_private_fields_and_thinking_toggle(self):
        test_cmd = "python -m unittest test_ledger -v"
        script = [
            {"tool_calls": [{"name": "run_command", "arguments": {"command": test_cmd}}]},
            {"tool_calls": [{"name": "apply_patch", "arguments": {
                "path": "ledger.py", "old": LEDGER_INEFFECTIVE_OLD, "new": LEDGER_INEFFECTIVE_NEW}}]},
            {"tool_calls": [{"name": "run_command", "arguments": {"command": test_cmd}}]},
            {"tool_calls": [{"name": "read_file", "arguments": {"path": "caller.py"}}]},
            {"tool_calls": [{"name": "apply_patch", "arguments": {
                "path": "ledger.py", "old": LEDGER_FIXED_OLD, "new": LEDGER_FIXED_NEW}}]},
            {"tool_calls": [{"name": "run_command", "arguments": {"command": test_cmd}}]},
            {"tool_calls": [{"name": "finish", "arguments": {"summary": "fixed", "status": "success"}}]},
        ]
        service = ScriptedInfiniLMService(script).start()
        try:
            agent_cfg = self.write_agent_config(feedback={"thinking_mode": "auto"})
            model_cfg = self.write_model_config(base_url=service.base_url, model=service.model_id)
            controller = self.make_controller(
                agent_config=agent_cfg, model_config=model_cfg, backend_override=None,
                token_counter=lambda messages, tools: (128, "injected"), run_kind="mock_http",
            )
            result = controller.run(self.task)
        finally:
            service.stop()

        self.assertEqual(result.status, "success", result)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(controller.recipe_interventions, 1)
        self.assertEqual(len(service.requests), 7)

        forbidden = {
            "stage", "reason", "event_key", "limits", "mode", "action", "observation_class",
            "count_source", "thinking_requested", "thinking_effective", "policy", "intervention",
        }
        prompt_occurrences = 0
        for request in service.requests:
            self.assertTrue(forbidden.isdisjoint(set(request)), forbidden & set(request))
            self.assertEqual(request["max_tokens"], 512)
            self.assertEqual(request["tool_choice"], "auto")
            self.assertTrue(request["tools"])
            self.assertIn("chat_template_kwargs", request)
            self.assertEqual(set(request["chat_template_kwargs"]), {"enable_thinking"})
            occurrences = sum(
                str(message.get("content", "")).count(REFLECTION_PROMPT) for message in request["messages"]
            )
            prompt_occurrences += occurrences
            if occurrences:
                self.assertEqual(occurrences, 1)
        self.assertEqual(prompt_occurrences, 1)

        thinking_sequence = [req["chat_template_kwargs"]["enable_thinking"] for req in service.requests]
        self.assertEqual(thinking_sequence, [False, False, False, True, False, False, False])
        # 服务端已逐请求校验原生工具回填；请求中保留配对结构
        _assert_backfill_complete(self, service.requests[3]["messages"])
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["run_kind"], "mock_http")
        self.assertEqual(metrics["backend_name"], "infinilm")
        self.assertTrue(metrics["is_official_backend"])
        self.assertEqual(metrics["recipe"]["thinking_mode"], "auto")
        self.assertEqual(metrics["recipe"]["thinking_effective"], "unknown")
        self.assertEqual(metrics["recipe"]["interventions"], 1)


if __name__ == "__main__":
    unittest.main()
