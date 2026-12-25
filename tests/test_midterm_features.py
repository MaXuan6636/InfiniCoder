"""中期新增功能测试：分层记忆接入、测试发现提示与回归对比。"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent.controller import build_controller
from agent.memory import ExecutionMemory, HierarchicalMemory
from agent.testing.test_discovery import discover_project

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _call(name: str, **arguments) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


CONFIG = dict(
    agent_config_path=PROJECT_ROOT / "configs" / "agent.yaml",
    model_config_path=PROJECT_ROOT / "configs" / "model.yaml",
    prompts_config_path=PROJECT_ROOT / "configs" / "prompts.yaml",
    backend_override="mock",
)


class MemoryModeWiringTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_memory_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        self.output = self.tmp / "out"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_default_memory_is_hierarchical_and_reported_in_metrics(self):
        controller = build_controller(
            self.repo, self.output, mock_script=[_call("finish", summary="done", status="success")], **CONFIG
        )
        self.assertIsInstance(controller.memory, HierarchicalMemory)
        result = controller.run("修复 calc.add")
        self.assertEqual(result.exit_code, 0)
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertIn("memory", metrics)
        self.assertIn("compressions", metrics["memory"])
        self.assertIn("test_discovery", metrics)

    def test_env_override_selects_sliding_memory(self):
        with mock.patch.dict(os.environ, {"AGENT_MEMORY_MODE": "sliding"}, clear=False):
            controller = build_controller(
                self.repo, self.output, mock_script=[_call("finish", summary="done", status="success")], **CONFIG
            )
        self.assertIsInstance(controller.memory, ExecutionMemory)


class TestDiscoveryWiringTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_discovery_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (self.repo / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        self.output = self.tmp / "out"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_discover_project_fixes_marker_bug_and_detects_python(self):
        info = discover_project(self.repo)
        self.assertIn("python", info.languages)
        self.assertTrue(any("unittest" in cmd for cmd in info.suggested_test_commands))

    def test_system_prompt_contains_suggested_test_commands(self):
        controller = build_controller(
            self.repo, self.output, mock_script=[_call("finish", summary="done", status="success")], **CONFIG
        )
        controller.run("修复 calc.add")
        prompt = controller.memory.system_prompt
        self.assertIn("Suggested test commands", prompt)
        self.assertIn("unittest", prompt)
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertIn("python", metrics["test_discovery"]["languages"])


class RegressionTrackingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_regression_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        self.output = self.tmp / "out"
        # -B 避免同一秒内同长度补丁复用旧 .pyc（测试的改动为等长替换）
        self.command = 'python3 -B -c "import calc; assert calc.add(2, 3) == 5"'

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_regression_after_edit_is_reported_to_model_and_metrics(self):
        script = [
            _call("run_command", command=self.command),
            _call("apply_patch", path="calc.py", old="return a + b", new="return a - b"),
            _call("run_command", command=self.command),
            _call("finish", summary="done", status="success"),
        ]
        controller = build_controller(self.repo, self.output, mock_script=script, **CONFIG)
        result = controller.run("重构 calc.add 并保持原有行为")
        self.assertEqual(result.exit_code, 0)

        self.assertIn(self.command, controller.regression_tracker.regressions())
        messages = controller.memory.build_messages()
        self.assertTrue(any("[regression]" in str(msg.get("content") or "") for msg in messages))
        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertIn(self.command, metrics["regression"]["regressions"])
        self.assertEqual(metrics["regression"]["baseline"][self.command], True)
        self.assertEqual(metrics["regression"]["latest"][self.command], False)
        trajectory = [
            json.loads(line)
            for line in (self.output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(any(item.get("type") == "regression" for item in trajectory))

    def test_command_that_never_passed_is_not_marked_regression(self):
        script = [
            _call("apply_patch", path="calc.py", old="return a + b", new="return a - b"),
            _call("run_command", command=self.command),
            _call("finish", summary="done", status="success"),
        ]
        controller = build_controller(self.repo, self.output, mock_script=script, **CONFIG)
        controller.run("修改 calc.add")
        self.assertEqual(controller.regression_tracker.regressions(), [])


if __name__ == "__main__":
    unittest.main()
