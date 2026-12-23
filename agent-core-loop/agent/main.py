"""Agent closed-loop orchestrator.

Loop: read task -> inspect repo -> LLM(tools) -> execute tool_calls and backfill
role:"tool" -> patch -> git apply -> runner -> on failure feed stderr back and
retry (<=3 repair rounds) -> write logs/artifacts -> exit with defined code.

Supports both this chain's native tool protocol (OpenAI tool_calls from
InfiniLM's qwen3_coder parser) and InfiniCoder's text protocol + tool names,
and accepts InfiniCoder's CLI flags (--config/--model-config/--prompts-config/
--mock/--mock-script) so either run_agent.sh can drive it.

Exit codes:
  0  passed / completed
  1  argument / environment error
  2  service unavailable
  3  iteration limit reached without pass
  4  tool/patch protocol exception
result.json additionally carries InfiniCoder's compat.status / compat.exit_code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

from .artifacts import ArtifactWriter
from .compat import LLMResponse, RunResult, compat_view, to_openai_call
from .config import Config
from .llm_client import LLMClient, ProtocolError, ServiceUnavailable, health_check
from .logger import JsonlLogger
from .memory import from_env as memory_from_env
from .mock_script_client import ScriptedClient
from .planner import TOOLS, initial_messages
from .tools import patch as patch_tool
from .tools import repo_scan as repo_scan_tool
from .tools import runner as runner_tool
from .tools.infinicoder_compat import DISPATCH as COMPAT_DISPATCH

EXIT_OK = 0
EXIT_CONFIG = 1
EXIT_SERVICE = 2
EXIT_ITER_LIMIT = 3
EXIT_PATCH = 4

NATIVE_TOOLS = {"repo_scan", "patch", "runner"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agent closed-loop orchestrator")
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--task-file", required=True)
    parser.add_argument("--output-dir", required=True)
    # InfiniCoder-compatible flags; accepted for a shared entrypoint.
    parser.add_argument("--config", default=None, help="accepted for InfiniCoder compatibility")
    parser.add_argument("--model-config", default=None, help="accepted for InfiniCoder compatibility")
    parser.add_argument("--prompts-config", default=None, help="accepted for InfiniCoder compatibility")
    parser.add_argument("--mock", action="store_true", help="use built-in scripted mock client")
    parser.add_argument("--mock-script", default=None, help="InfiniCoder-format mock script JSON")
    return parser.parse_args(argv)


def tail(text: str, limit: int = 4096) -> str:
    return text[-limit:] if isinstance(text, str) else str(text)[-limit:]


def execute_tool(name: str, args: dict, ctx: dict) -> dict:
    """Unified dispatch for native and InfiniCoder tool names."""
    if name == "repo_scan":
        return repo_scan_tool.scan(ctx["repo_path"], args.get("path", "."))
    if name == "patch":
        return patch_tool.apply(
            diff=args.get("diff", ""), repo_path=ctx["repo_path"],
            output_dir=ctx["output_dir"], iteration=ctx["iteration"],
        )
    if name == "runner":
        return runner_tool.run(command=args.get("command", ""),
                               repo_path=ctx["repo_path"], timeout_s=ctx["cfg"].timeout_s)
    handler = COMPAT_DISPATCH.get(name)
    if handler is not None:
        return handler(args, ctx)
    return {"error": f"unknown tool: {name}", "exit_code": 1}


def _result_to_msg(result: dict) -> str:
    """InfiniCoder ToolResult-style observation string.

    The final line is always the full JSON result so protocol bridges that
    read the tool payload back (e.g. our mock's scripted decision logic) can
    recover exit_code / diff_sha256 regardless of the human-readable body.
    """
    ok = int(result.get("exit_code", 0)) == 0
    body = result.get("output_tail") or "(no output)"
    if result.get("error"):
        body = f"ERROR: {result['error']}\n{body}"
    return (f"[tool {'ok' if ok else 'failed'}]\n{body}\n"
            f"__result_json: {json.dumps(result, ensure_ascii=False)}")


def run(args: argparse.Namespace, logger: JsonlLogger) -> int:
    started_at = time.time()
    cfg = Config.from_env()
    artifacts = ArtifactWriter(args.output_dir, started_at)

    # -- backend selection -------------------------------------------------
    client: Any
    if args.mock or args.mock_script:
        client = (ScriptedClient.from_file(args.mock_script)
                  if args.mock_script else ScriptedClient())
        backend, is_official = client.backend_name, client.is_official
    else:
        if not health_check(cfg):
            logger.log("final", status="service_unavailable", exit_code=EXIT_SERVICE,
                       total_tokens=logger.total_tokens)
            artifacts.write(args.repo_path, "service_unavailable", "health check failed", "",
                            EXIT_SERVICE, logger.total_tokens, cfg.backend_name, cfg.is_official)
            return EXIT_SERVICE
        client = LLMClient(cfg)
        backend, is_official = client.backend_name, client.is_official

    # -- argument validation ----------------------------------------------
    status = "error"
    reason = ""
    exit_code = EXIT_PATCH
    summary = ""
    final_iteration = 0

    if not os.path.isdir(args.repo_path):
        status, reason, exit_code = "repo_not_found", "repo path is not a directory", EXIT_CONFIG
    elif not os.path.isfile(args.task_file):
        status, reason, exit_code = "task_not_found", "task file not found", EXIT_CONFIG
    else:
        with open(args.task_file, "r", encoding="utf-8") as fh:
            task_text = fh.read()

        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "snapshots"), exist_ok=True)

        messages = initial_messages(task_text, args.repo_path)
        # Optional replaceable memory layer: records task/trajectory and can
        # safely truncate history at user-turn boundaries. By default
        # max_history_messages=0 so behaviour is identical to before.
        memory = memory_from_env()
        memory.reset(messages[0]["content"], task_text)
        for msg in messages[1:]:
            memory.messages.append(msg)
        messages = memory.messages  # manager owns the list from here on
        logger.log("task_loaded", repo_path=args.repo_path,
                   task_file=args.task_file, task_chars=len(task_text))

        repair_rounds = 0
        last_runner: dict | None = None

        for iteration in range(1, cfg.max_iterations + 1):
            final_iteration = iteration
            artifacts.steps = iteration
            logger.log("iteration", iteration=iteration, repair_round=repair_rounds)
            ctx: dict[str, Any] = {
                "repo_path": args.repo_path,
                "output_dir": args.output_dir,
                "iteration": iteration,
                "cfg": cfg,
            }

            options = dict(max_tokens=cfg.max_new_tokens, temperature=cfg.temperature,
                           top_p=cfg.top_p)
            if not args.mock and not args.mock_script:
                options["tools"] = TOOLS
            try:
                response: LLMResponse = client.generate(messages, **options)
            except ServiceUnavailable as exc:
                status, reason, exit_code = "service_unavailable", str(exc), EXIT_SERVICE
                break
            except ProtocolError as exc:
                status, reason, exit_code = "protocol_error", str(exc), EXIT_PATCH
                break

            usage = response.usage
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            completion_tokens = int(usage.get("completion_tokens", 0))
            total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))
            logger.log(
                "llm_call", iteration=iteration, model=getattr(client, "backend_name", "unknown"),
                finish_reason=response.finish_reason,
                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                total_tokens=total_tokens, latency_ms=round(response.latency_ms, 3),
                has_tool_calls=bool(response.tool_calls),
            )
            logger.total_tokens += total_tokens
            logger.total_latency_ms += response.latency_ms
            artifacts.llm_calls += 1
            artifacts.llm_latency_ms += response.latency_ms
            artifacts.record({
                "type": "llm", "step": iteration, "content": response.content,
                "tool_calls": response.tool_calls, "finish_reason": response.finish_reason,
                "usage": usage, "latency_ms": round(response.latency_ms, 3),
            })

            tool_calls = list(response.tool_calls)
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": response.content or ""}
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": c.get("id") or to_openai_call(c, i)["id"],
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                        },
                    }
                    for i, c in enumerate(tool_calls)
                ]
            messages.append(assistant_msg)

            if not tool_calls:
                # No tool call: treat as final answer if tests passed, else ask again.
                content = response.content or ""
                with open(os.path.join(args.output_dir, "final_answer.txt"), "w",
                          encoding="utf-8") as fh:
                    fh.write(content)
                summary = content
                status = "passed" if last_runner and last_runner.get("passed") else "completed"
                reason = "final_text"
                exit_code = EXIT_OK
                break

            iteration_had_failure = False
            finished = False

            for index, call in enumerate(tool_calls):
                name = str(call.get("name", ""))
                parsed = call.get("arguments", {})
                if isinstance(parsed, str):
                    try:
                        parsed = json.loads(parsed or "{}")
                    except ValueError as exc:
                        status, reason, exit_code = "malformed_arguments", str(exc), EXIT_PATCH
                        break
                if not isinstance(parsed, dict):
                    status, reason, exit_code = "arguments_not_object", name, EXIT_PATCH
                    break

                saved: dict[str, str] = {}
                if name == "patch":
                    saved = patch_tool.snapshot(
                        args.repo_path, parsed.get("diff", ""),
                        os.path.join(args.output_dir, "snapshots"), iteration,
                    )

                try:
                    result = execute_tool(name, parsed, ctx)
                except patch_tool.PatchError as exc:
                    if saved:
                        patch_tool.revert(saved, args.repo_path)
                    logger.log("tool_exec", iteration=iteration, name=name,
                               exit_code=1, output_tail=tail(str(exc)), applied=False)
                    status, reason, exit_code = "patch_exception", str(exc), EXIT_PATCH
                    break

                result_ok = int(result.get("exit_code", 0)) == 0
                if name in ("patch", "apply_patch", "write_file"):
                    logger.log("patch_apply", iteration=iteration, name=name,
                               applied=result_ok, diff_sha256=result.get("diff_sha256"),
                               files=result.get("files", []))
                logger.log("tool_exec", iteration=iteration, name=name,
                           exit_code=int(result.get("exit_code", 0)),
                           output_tail=tail(result.get("output_tail", "")))

                call_id = call.get("id") or to_openai_call(call, index)["id"]
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": _result_to_msg(result),
                })
                artifacts.tool(name, result_ok, parsed, result, iteration)

                if name in ("runner", "run_command"):
                    last_runner = result
                    if not result_ok:
                        iteration_had_failure = True
                if name == "finish":
                    finished = True
                    summary = result.get("summary", "")
                    status = str(result.get("finish_status", "success"))
                    if status not in ("success", "partial", "blocked"):
                        status = "success"
                    reason = "finish_tool"
                    exit_code = EXIT_OK if status in ("success", "partial") else EXIT_ITER_LIMIT

            if finished:
                break
            if exit_code == EXIT_PATCH and reason in (
                "malformed_arguments", "arguments_not_object", "patch_exception"
            ):
                break

            if iteration_had_failure:
                repair_rounds += 1
                if repair_rounds > cfg.max_repair_rounds:
                    status, reason, exit_code = "repair_limit", "repair rounds exhausted", EXIT_ITER_LIMIT
                    break
                stderr_tail = tail((last_runner or {}).get("output_tail", ""))
                messages.append({
                    "role": "user",
                    "content": ("The test run failed. Here is the output tail:\n"
                                f"{stderr_tail}\n\nEmit a corrected patch and run the tests again."),
                })
                artifacts.record({"type": "failure", "step": iteration,
                                  "output_tail": stderr_tail[:2000]})

            # Optional safe history compression (opt-in via env). It never
            # splits assistant.tool_calls from their role:"tool" results.
            removed = memory.compress()
            if removed:
                logger.log("memory_compress", iteration=iteration, removed_messages=removed)
        else:
            status, reason, exit_code = "iteration_limit", "LLM turn cap reached", EXIT_ITER_LIMIT

    if status == "error" and not reason:
        reason = "unfinished"

    logger.log("final", status=status, reason=reason, summary=tail(summary, 2000),
               exit_code=exit_code, iterations=final_iteration,
               total_tokens=logger.total_tokens,
               compat_status=compat_view(status)[0],
               compat_exit_code=compat_view(status)[1])
    # Persist final answer for finish-tool runs too.
    final_path = os.path.join(args.output_dir, "final_answer.txt")
    if not os.path.exists(final_path):
        with open(final_path, "w", encoding="utf-8") as fh:
            fh.write(summary or reason)

    artifacts.write(args.repo_path, status, reason, summary, exit_code,
                    logger.total_tokens, backend, is_official)
    return exit_code


def run_agent(repo_path: str | Path, task_file: str | Path, output_dir: str | Path,
              **kwargs: Any) -> RunResult:
    """InfiniCoder-compatible entrypoint contract.

    run_agent(repo_path, task_file, output_dir) -> RunResult
    with .exit_code, .status and .to_dict().
    """
    args = parse_args([
        "--repo-path", str(repo_path),
        "--task-file", str(task_file),
        "--output-dir", str(output_dir),
    ])
    if kwargs.get("mock_script") is not None:
        args.mock_script = str(kwargs["mock_script"])
    if kwargs.get("backend_override") == "mock" and not args.mock_script:
        args.mock = True

    logger = JsonlLogger(os.path.join(str(output_dir), "agent.log"))
    try:
        code = run(args, logger)
    finally:
        logger.close()
    with open(os.path.join(str(output_dir), "result.json"), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    compat = data.get("compat") or {}
    return RunResult(
        status=data.get("status", "error"),
        reason=data.get("reason", ""),
        summary=data.get("summary", ""),
        state=data.get("final_state", ""),
        steps=int(data.get("steps", 0)),
        exit_code=code,
        backend=data.get("backend", "unknown"),
        is_official_backend=bool(data.get("is_official_backend", False)),
        output_files=data.get("output_files", []),
        compat_status=compat.get("status", "success"),
        compat_exit_code=int(compat.get("exit_code", 0)),
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger = JsonlLogger(os.path.join(args.output_dir, "agent.log"))
    try:
        return run(args, logger)
    except Exception as exc:  # keep raw exception text in log
        logger.log("final", status="unexpected_exception", detail=tail(repr(exc)),
                   exit_code=EXIT_PATCH, total_tokens=logger.total_tokens)
        return EXIT_PATCH
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
