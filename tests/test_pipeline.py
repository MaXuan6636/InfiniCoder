import json
import shutil
import tempfile
import unittest
from pathlib import Path

from agent.controller import build_controller, run_agent
from agent.llm.mock_client import MockClient
from agent.recipe.budget_policy import InferenceBudgetPolicy

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _call(name: str, **arguments) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_pipeline_"))
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (self.repo / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        self.task = self.tmp / "task.md"
        self.task.write_text("修复 calc.add，使其返回两数之和。", encoding="utf-8")
        self.output = self.tmp / "out"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_end_to_end_fix_loop_with_mock(self):
        script = [
            _call("list_files"),
            _call("read_file", path="calc.py"),
            # 第一次错误修复 -> 测试失败
            _call("apply_patch", path="calc.py", old="return a - b", new="return a - b + 1"),
            _call("run_command", command="python -m unittest test_calc -v"),
            # 根据失败反馈再次修复 -> 测试通过
            _call("apply_patch", path="calc.py", old="return a - b + 1", new="return a + b"),
            _call("run_command", command="python -m unittest test_calc -v"),
            _call("finish", summary="Fixed add() to return a + b; tests pass.", status="success"),
        ]
        result = run_agent(
            self.repo, self.task, self.output,
            agent_config_path=PROJECT_ROOT / "configs" / "agent.yaml",
            model_config_path=PROJECT_ROOT / "configs" / "model.yaml",
            prompts_config_path=PROJECT_ROOT / "configs" / "prompts.yaml",
            backend_override="mock",
            mock_script=script,
        )
        self.assertEqual(result.status, "success", result)
        self.assertEqual(result.exit_code, 0)
        self.assertIn("return a + b", (self.repo / "calc.py").read_text(encoding="utf-8"))

        for name in ("agent.log", "trajectory.jsonl", "metrics.json", "result.json", "test_report.json", "final.patch"):
            self.assertTrue((self.output / name).is_file(), name)

        metrics = json.loads((self.output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["llm"]["calls"], 7)
        self.assertEqual(metrics["tools"]["run_command"], 2)
        self.assertEqual(len(metrics["edit_operations"]), 2)
        report = json.loads((self.output / "test_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["total_commands"], 2)
        self.assertEqual(report["passed_commands"], 1)
        self.assertEqual(report["failed_commands"], 1)
        result_json = json.loads((self.output / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(result_json["status"], "success")
        self.assertEqual(result_json["final_state"], "finalize")
        log_text = (self.output / "agent.log").read_text(encoding="utf-8")
        self.assertIn("AGENT START", log_text)
        self.assertIn("AGENT FINISHED", log_text)
        traj = [json.loads(line) for line in (self.output / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(t["type"] == "failure" for t in traj))

    def test_budget_exhaustion_returns_nonzero(self):
        script = [_call("list_files")] * 10
        controller = build_controller(
            self.repo, self.output,
            agent_config_path=PROJECT_ROOT / "configs" / "agent.yaml",
            model_config_path=PROJECT_ROOT / "configs" / "model.yaml",
            prompts_config_path=PROJECT_ROOT / "configs" / "prompts.yaml",
            backend_override="mock",
            mock_script=script,
        )
        controller.budget.max_steps = 3
        result = controller.run(self.task.read_text(encoding="utf-8"))
        self.assertEqual(result.status, "max_steps_exhausted")
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(controller.budget.steps_used, 3)

    def test_stage_aware_policy(self):
        cfg = {"recipe": {"policy": "stage_aware"}}
        model_cfg = {"model": {"max_tokens": 2048, "temperature": 0.0},
                     "stages": {"explore": {"max_tokens": 512, "temperature": 0.0}, "diagnose": {"max_tokens": 1536}}}
        from agent.recipe.budget_policy import build_policy
        policy = build_policy(cfg, model_cfg)
        self.assertEqual(policy.build_options(stage="explore")["max_tokens"], 512)
        self.assertEqual(policy.build_options(stage="diagnose", failure_count=4)["max_tokens"], 3072)
        self.assertEqual(policy.build_options(stage="diagnose", remaining_tokens=100)["max_tokens"], 128)


if __name__ == "__main__":
    unittest.main()
