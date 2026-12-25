"""统一基准评测脚本测试（devtools/run_benchmarks.py）。"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from devtools import run_benchmarks


class BenchmarkRunnerUnitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="infinicoder_bench_"))
        self.tasks_dir = self.tmp / "tasks"
        for task_id, long_horizon in (("task-a", False), ("task-b", True)):
            task_dir = self.tasks_dir / task_id
            (task_dir / "repo").mkdir(parents=True)
            (task_dir / "task.md").write_text(f"# {task_id}\n", encoding="utf-8")
            (task_dir / "repo" / "app.py").write_text("x = 1\n", encoding="utf-8")
            (task_dir / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            (task_dir / "meta.json").write_text(
                json.dumps({"id": task_id, "difficulty": "easy", "long_horizon": long_horizon}),
                encoding="utf-8",
            )
        self.output = self.tmp / "runs"
        self.agent = self.tmp / "fake_agent.sh"
        self.agent.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "out=\"\"\n"
            "while [[ $# -gt 0 ]]; do\n"
            "  case \"$1\" in\n"
            "    --output-dir) out=\"$2\"; shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            "mkdir -p \"$out\"\n"
            "cat > \"$out/metrics.json\" <<'JSON'\n"
            "{\"steps\": 3, \"llm\": {\"calls\": 3, \"prompt_tokens\": 100, \"completion_tokens\": 20, "
            "\"total_tokens\": 120, \"usage_missing\": 0, \"http_retries\": 0}, "
            "\"backend_name\": \"mock\", \"is_official_backend\": false, \"run_kind\": \"offline_fixture\", "
            "\"stop_reason\": \"finish_tool\", \"recipe_policy\": \"baseline\", "
            "\"memory\": {\"compressions\": 0}, \"regression\": {\"regressions\": []}}\n"
            "JSON\n"
            "echo '{\"status\": \"success\", \"reason\": \"finish_tool\"}' > \"$out/result.json\"\n",
            encoding="utf-8",
        )
        os.chmod(self.agent, 0o755)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_discover_tasks_and_filter(self):
        tasks = run_benchmarks.discover_tasks(self.tasks_dir)
        self.assertEqual([t.task_id for t in tasks], ["task-a", "task-b"])
        only = run_benchmarks.discover_tasks(self.tasks_dir, ["task-b"])
        self.assertEqual([t.task_id for t in only], ["task-b"])
        self.assertTrue(only[0].meta["long_horizon"])
        with self.assertRaises(ValueError):
            run_benchmarks.discover_tasks(self.tasks_dir, ["missing"])

    def test_build_agent_command_and_env(self):
        task = run_benchmarks.discover_tasks(self.tasks_dir, ["task-a"])[0]
        cmd = run_benchmarks.build_agent_command(
            self.agent, task, self.tmp / "repo", self.tmp / "out",
            backend="mock", mock_script=self.tmp / "script.json",
        )
        self.assertEqual(cmd[:2], ["bash", str(self.agent)])
        self.assertIn("--backend", cmd)
        self.assertEqual(cmd[cmd.index("--backend") + 1], "mock")
        self.assertEqual(cmd[cmd.index("--mock-script") + 1], str(self.tmp / "script.json"))
        env = run_benchmarks.build_agent_env("infinilm", {"PATH": "/bin"})
        self.assertEqual(env["AGENT_LLM_BACKEND"], "infinilm")
        self.assertEqual(env["PATH"], "/bin")

    def test_aggregate_metrics(self):
        records = [
            {"accepted": True, "agent_exit": 0, "prompt_tokens": 100, "completion_tokens": 20,
             "total_tokens": 120, "steps": 3, "agent_seconds": 1.0, "is_official_backend": True,
             "usage_missing": 0},
            {"accepted": True, "agent_exit": 0, "prompt_tokens": 200, "completion_tokens": 40,
             "total_tokens": 240, "steps": 5, "agent_seconds": 3.0, "is_official_backend": True,
             "usage_missing": 0},
            {"accepted": False, "agent_exit": 1, "prompt_tokens": None, "completion_tokens": None,
             "total_tokens": None, "steps": 30, "agent_seconds": 9.0, "is_official_backend": False,
             "usage_missing": 2},
        ]
        agg = run_benchmarks.aggregate(records)
        self.assertEqual(agg["total_tasks"], 3)
        self.assertEqual(agg["accepted_tasks"], 2)
        self.assertAlmostEqual(agg["acceptance_pass_rate"], 0.6667)
        self.assertEqual(agg["agent_exit_zero_tasks"], 2)
        self.assertAlmostEqual(agg["non_zero_agent_exit_rate"], 0.3333)
        self.assertEqual(agg["accepted_mean_total_tokens"], 180.0)
        self.assertEqual(agg["accepted_mean_steps"], 4.0)
        self.assertEqual(agg["official_backend_runs"], 2)
        self.assertEqual(agg["usage_missing_runs"], 1)

    def test_dry_run_and_cli_execution(self):
        self.assertEqual(
            run_benchmarks.main(["--tasks-dir", str(self.tasks_dir), "--output-dir", str(self.output), "--list"]),
            0,
        )
        self.assertEqual(
            run_benchmarks.main([
                "--tasks-dir", str(self.tasks_dir), "--output-dir", str(self.output),
                "--backend", "mock", "--agent-script", str(self.agent), "--dry-run",
            ]),
            0,
        )
        self.assertFalse(self.output.exists())

        rc = run_benchmarks.main([
            "--tasks-dir", str(self.tasks_dir), "--output-dir", str(self.output),
            "--backend", "mock", "--agent-script", str(self.agent),
        ])
        self.assertEqual(rc, 0)
        summaries = list(self.output.glob("run_*/summary.json"))
        self.assertEqual(len(summaries), 1)
        summary = json.loads(summaries[0].read_text(encoding="utf-8"))
        self.assertEqual(summary["aggregate"]["accepted_tasks"], 2)
        self.assertEqual(summary["aggregate"]["accepted_mean_total_tokens"], 120.0)
        self.assertTrue((summaries[0].parent / "summary.md").is_file())
        task_result = summaries[0].parent / "task-a" / "task_result.json"
        self.assertTrue(task_result.is_file())
        record = json.loads(task_result.read_text(encoding="utf-8"))
        self.assertTrue(record["accepted"])
        self.assertEqual(record["agent_exit"], 0)


if __name__ == "__main__":
    unittest.main()
