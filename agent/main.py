"""统一命令行入口：python -m agent.main（通常由 run_agent.sh 调用）。

用法：
    python -m agent.main --repo-path <repo> --task-file <task.md> --output-dir <output>
可选：
    --config <agent.yaml> --model-config <model.yaml> --prompts-config <prompts.yaml>
    --mock [--mock-script <script.json>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .controller import run_agent
from .llm.mock_client import MockClient


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="run_agent", description="InfiniCoder autonomous coding agent")
    parser.add_argument("--repo-path", required=True, help="代码仓库工作目录")
    parser.add_argument("--task-file", required=True, help="包含自然语言开发需求的 UTF-8 文本文件")
    parser.add_argument("--output-dir", required=True, help="执行日志及相关记录的输出目录")
    parser.add_argument("--config", default=None, help="Agent 配置文件路径（默认 configs/agent.yaml）")
    parser.add_argument("--model-config", default=None, help="模型配置文件路径（默认 configs/model.yaml）")
    parser.add_argument("--prompts-config", default=None, help="提示词配置文件路径（默认 configs/prompts.yaml）")
    parser.add_argument("--mock", action="store_true", help="使用 Mock Client（仅开发期验证流程）")
    parser.add_argument("--mock-script", default=None, help="Mock Client 响应脚本 JSON 文件路径")
    parser.add_argument("--backend", choices=("infinilm", "cloud", "mock"), default=None,
                        help="覆盖模型后端（优先于 AGENT_LLM_BACKEND 与 model.yaml；用于评测脚本）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    project_root = Path(__file__).resolve().parent.parent

    repo_path = Path(args.repo_path).resolve()
    task_file = Path(args.task_file).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not repo_path.is_dir():
        print(f"[run_agent] repo path does not exist: {repo_path}", file=sys.stderr)
        return 2
    if not task_file.is_file():
        print(f"[run_agent] task file does not exist: {task_file}", file=sys.stderr)
        return 2

    mock_script = None
    backend_override = args.backend
    if args.mock or args.mock_script:
        backend_override = "mock"
        if args.mock_script:
            client = MockClient.from_script_file(args.mock_script)
            mock_script = client.script

    result = run_agent(
        repo_path=repo_path,
        task_file=task_file,
        output_dir=output_dir,
        agent_config_path=args.config or project_root / "configs" / "agent.yaml",
        model_config_path=args.model_config or project_root / "configs" / "model.yaml",
        prompts_config_path=args.prompts_config or project_root / "configs" / "prompts.yaml",
        backend_override=backend_override,
        mock_script=mock_script,
    )
    return result.exit_code


if __name__ == "__main__":
    sys.exit(main())
