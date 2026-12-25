#!/usr/bin/env python3
"""一键离线演示：baseline / stage_aware / feedback_v1 在固定脚本模型下的行为差异。

用法：
    python3 -m devtools.run_recipe_demo --offline --output-dir /tmp/infinicoder-recipe-demo

说明：
  - 只连接本机临时端口上的脚本化 HTTP 模拟服务（devtools/scripted_infinilm.py，
    复用 devtools/mock_infinilm_server.py 的原生工具回填校验），不继承 .env 的真实后端；
  - 模拟模型按固定脚本执行相同工具动作，用于比较策略决策与最终 HTTP 请求，
    不作为模型能力提升或真实 Token 节省的证据；
  - 每组使用独立仓库副本，独立验收脚本在副本外运行。
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# 防止导入 agent.config 时 load_dotenv() 注入真实后端配置：
# 预先写入空值键，load_dotenv 的 setdefault 不会覆盖已存在键。
_SCRUB_ENV_KEYS = (
    "AGENT_LLM_BACKEND", "AGENT_RUN_KIND",
    "INFINILM_BASE_URL", "INFINILM_MODEL", "INFINILM_API_KEY",
    "CLOUD_API_BASE_URL", "CLOUD_MODEL", "CLOUD_API_KEY",
    "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES",
)
for _key in _SCRUB_ENV_KEYS:
    os.environ[_key] = ""

import yaml  # noqa: E402

from agent.controller import build_controller  # noqa: E402
from agent.logging_utils import setup_logger  # noqa: E402
from agent.recipe.feedback import REFLECTION_PROMPT  # noqa: E402
from devtools.scripted_infinilm import ScriptedInfiniLMService  # noqa: E402

FIXTURE_DIR = _PROJECT_ROOT / "examples" / "recipe_demo" / "fixture"
TASK_ID = "ledger-discount-clamp"
VALIDATOR = _PROJECT_ROOT / "devtools" / "recipe_demo_validator.py"
PROMPTS_CONFIG = _PROJECT_ROOT / "configs" / "prompts.yaml"

TEST_CMD = "python3 -m unittest test_ledger -v"
EFFECTIVE = {
    "path": "ledger.py",
    "old": 'def apply_discount(amount, percent):\n    """Return amount after percent discount."""\n    return amount * (1 - percent / 100)\n',
    "new": 'def apply_discount(amount, percent):\n    """Return amount after percent discount."""\n    # bounds are applied below\n    return amount * (1 - percent / 100)\n',
}
FIX = {
    "path": "ledger.py",
    "old": "    return amount * (1 - percent / 100)\n",
    "new": "    percent = max(0, min(100, percent))\n    return amount * (1 - percent / 100)\n",
}


def build_model_script() -> list[dict]:
    """固定工具动作：跑测试 → 无效但真实的修改 → 再测 → 读取调用者 → 正确修复 → 复测 → finish。"""
    return [
        {"tool_calls": [{"name": "run_command", "arguments": {"command": TEST_CMD}}]},
        {"tool_calls": [{"name": "apply_patch", "arguments": dict(EFFECTIVE)}]},
        {"tool_calls": [{"name": "run_command", "arguments": {"command": TEST_CMD}}]},
        {"tool_calls": [{"name": "read_file", "arguments": {"path": "caller.py"}}]},
        {"tool_calls": [{"name": "apply_patch", "arguments": dict(FIX)}]},
        {"tool_calls": [{"name": "run_command", "arguments": {"command": TEST_CMD}}]},
        {"tool_calls": [{"name": "finish", "arguments": {"summary": "clamped discount percent and verified tests", "status": "success"}}]},
    ]


def offline_token_counter(messages: list[dict], tools: list[dict]) -> tuple[int, str]:
    """离线演示用确定性计数：紧凑 JSON 的字符数 / 4，并显式标注来源。"""
    payload = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False, separators=(",", ":"))
    return max(1, len(payload) // 4), "offline_fixture_estimate"


GROUPS = [
    {"label": "B0_baseline", "policy": "baseline", "feedback_enabled": False, "expected": "success"},
    {"label": "B2_stage_aware", "policy": "stage_aware", "feedback_enabled": False, "expected": "success"},
    {
        "label": "V1_budget", "policy": "feedback_v1", "feedback_enabled": False, "expected": "success",
        "feedback": {"feedback_enabled": False},
    },
    {
        "label": "V1_full", "policy": "feedback_v1", "feedback_enabled": True, "expected": "success",
        "feedback": {"feedback_enabled": True},
    },
    {
        "label": "V1_budget_stop", "policy": "feedback_v1", "feedback_enabled": False, "expected": "budget_stop",
        "feedback": {"feedback_enabled": False, "context_limit": 50},
    },
]


def _write_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _write_agent_config(path: Path, group: dict) -> None:
    feedback = {
        "feedback_enabled": bool(group.get("feedback_enabled", True)),
        "thinking_mode": "off",
        "context_limit": 8192,
        "output_limit": 512,
        "reserve_tokens": 1024,
        "safety_margin": 64,
        "min_output_tokens": 128,
        "reserve_seconds": 30,
        "max_reflections_per_task": 2,
    }
    feedback.update(group.get("feedback") or {})
    _write_yaml(path, {
        "agent": {"max_steps": 30, "max_tokens": 200000, "max_wall_time_seconds": 1800},
        "recipe": {"policy": group["policy"], "feedback_v1": feedback},
    })


def _write_model_config(path: Path, base_url: str, model: str) -> None:
    _write_yaml(path, {
        "model": {
            "backend": "infinilm",
            "infinilm": {
                "base_url": base_url,
                "model": model,
                "api_key": "",
                "timeout_seconds": 10,
                "max_retries": 0,
                "temperature": 0.0,
                "max_tokens": 2048,
                "native_tool_calls": True,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            },
        },
        "llm": {"timeout_seconds": 10, "max_retries": 0},
        "stages": {
            "explore": {"max_tokens": 512, "temperature": 0.0},
            "implement": {"max_tokens": 2048, "temperature": 0.0},
            "test": {"max_tokens": 1024, "temperature": 0.0},
            "diagnose": {"max_tokens": 1536, "temperature": 0.0},
            "review": {"max_tokens": 1024, "temperature": 0.0},
            "finalize": {"max_tokens": 512, "temperature": 0.0},
        },
    })


def _copy_fixture_repo(dest: Path) -> None:
    shutil.copytree(FIXTURE_DIR / "repo", dest)
    subprocess.run(["git", "init", "-q"], cwd=str(dest), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(dest), check=True)
    subprocess.run(
        ["git", "-c", "user.name=demo", "-c", "user.email=demo@example.invalid", "commit", "-qm", "baseline"],
        cwd=str(dest), check=True,
    )


def _run_validator(repo: Path, out_dir: Path, label: str) -> tuple[int, bool | None, bool | None, str]:
    outputs: list[str] = []
    results: dict[str, tuple[bool, str]] = {}
    for check in ("functional", "compatibility"):
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), "--repo", str(repo), "--check", check],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        text = (proc.stdout or "") + (proc.stderr or "")
        outputs.append(f"$ validator --check {check} -> exit {proc.returncode}\n{text}")
        results[check] = (proc.returncode == 0, text.strip())
        (out_dir / f"{check}_check.txt").write_text(text, encoding="utf-8")
    all_proc = subprocess.run(
        [sys.executable, str(VALIDATOR), "--repo", str(repo), "--check", "all"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    all_text = (all_proc.stdout or "") + (all_proc.stderr or "")
    outputs.append(f"$ validator --check all -> exit {all_proc.returncode}\n{all_text}")
    (out_dir / "acceptance.txt").write_text("\n".join(outputs), encoding="utf-8")
    return all_proc.returncode, results["functional"][0], results["compatibility"][0], all_text


def _snapshot_repo(repo: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(repo.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo)
        if any(part in (".git", "__pycache__") for part in rel.parts):
            continue
        files[rel.as_posix()] = path.read_text(encoding="utf-8", errors="replace")
    return files


def _write_code_diff(before: dict[str, str], repo: Path, out_dir: Path) -> dict:
    after = _snapshot_repo(repo)
    added = sorted(set(after) - set(before))
    deleted = sorted(set(before) - set(after))
    modified = sorted(name for name in set(before) & set(after) if before[name] != after[name])
    diff_lines: list[str] = []
    for name in sorted(set(before) | set(after)):
        old = before.get(name, "").splitlines(keepends=True)
        new = after.get(name, "").splitlines(keepends=True)
        if old == new:
            continue
        diff_lines.extend(difflib.unified_diff(
            old, new, fromfile=f"a/{name}" if name in before else "/dev/null",
            tofile=f"b/{name}" if name in after else "/dev/null",
        ))
    (out_dir / "code_diff.patch").write_text("".join(diff_lines), encoding="utf-8")
    changed = {
        "added_files": added,
        "modified_files": modified,
        "deleted_files": deleted,
        "new_file_contents": {name: after[name] for name in added},
    }
    (out_dir / "changed_files.json").write_text(
        json.dumps(changed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return changed


def _summarize_requests(requests: list[dict]) -> list[dict]:
    summary: list[dict] = []
    for index, request in enumerate(requests):
        ctk = request.get("chat_template_kwargs") or {}
        messages = request.get("messages") or []
        summary.append({
            "request_index": index,
            "model": request.get("model"),
            "max_tokens": request.get("max_tokens"),
            "temperature": request.get("temperature"),
            "tool_choice": request.get("tool_choice"),
            "tools_count": len(request.get("tools") or []),
            "enable_thinking": ctk.get("enable_thinking"),
            "message_roles": [message.get("role") for message in messages],
            "tool_call_ids": [
                call.get("id")
                for message in messages
                for call in (message.get("tool_calls") or [])
            ],
            "tool_result_ids": [
                message.get("tool_call_id") for message in messages if message.get("role") == "tool"
            ],
            "reflection_prompt_count": sum(
                str(message.get("content", "")).count(REFLECTION_PROMPT) for message in messages
            ),
            "forbidden_top_level_keys": sorted(
                set(request) & {
                    "stage", "reason", "event_key", "limits", "mode", "action", "observation_class",
                    "count_source", "thinking_requested", "thinking_effective", "policy", "intervention",
                }
            ),
        })
    return summary


def _key_decisions(recipe_path: Path) -> list[dict]:
    decisions: list[dict] = []
    for line in recipe_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        record.pop("run_id", None)
        decisions.append(record)
    return decisions


def run_group(group: dict, run_dir: Path) -> tuple[dict, list[str]]:
    label = group["label"]
    group_dir = run_dir / label
    out_dir = group_dir / "output"
    repo_dir = group_dir / "repo"
    group_dir.mkdir(parents=True, exist_ok=True)
    _copy_fixture_repo(repo_dir)
    before = _snapshot_repo(repo_dir)
    task_file = group_dir / "task.md"
    shutil.copy2(FIXTURE_DIR / "task.md", task_file)
    task_text = task_file.read_text(encoding="utf-8")

    agent_cfg = group_dir / "agent.yaml"
    model_cfg = group_dir / "model.yaml"
    _write_agent_config(agent_cfg, group)
    errors: list[str] = []

    service = ScriptedInfiniLMService(build_model_script()).start()
    try:
        _write_model_config(model_cfg, service.base_url, service.model_id)
        logger = setup_logger(out_dir)
        controller = build_controller(
            repo_dir, out_dir,
            agent_config_path=agent_cfg,
            model_config_path=model_cfg,
            prompts_config_path=PROMPTS_CONFIG,
            token_counter=offline_token_counter,
            run_kind="mock_http",
            logger=logger,
        )
        started = time.perf_counter()
        result = controller.run(task_text)
        wall_seconds = time.perf_counter() - started
        requests = list(service.requests)
    finally:
        service.stop()

    acceptance_exit, functional_pass, compatibility_pass, _acceptance_text = _run_validator(repo_dir, out_dir, label)
    changed = _write_code_diff(before, repo_dir, out_dir)
    request_summary = _summarize_requests(requests)
    (out_dir / "requests_summary.json").write_text(
        json.dumps(request_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    required = [
        "agent.log", "trajectory.jsonl", "recipe.jsonl", "metrics.json", "result.json",
        "final.patch", "acceptance.txt", "functional_check.txt", "compatibility_check.txt",
        "code_diff.patch", "changed_files.json", "requests_summary.json",
    ]
    if group["expected"] == "success":
        required.append("test_report.json")
        # 离线演示模型脚本不新增文件；代码差异应来自 ledger.py
        if "ledger.py" not in changed["modified_files"]:
            errors.append("expected ledger.py to be modified by the scripted fix")
    for name in required:
        if not (out_dir / name).is_file():
            errors.append(f"missing artifact: {name}")

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8")) if (out_dir / "metrics.json").is_file() else {}
    recipe_info = metrics.get("recipe") or {}
    llm_info = metrics.get("llm") or {}
    prompt_calls = [entry["request_index"] for entry in request_summary if entry["reflection_prompt_count"]]
    prompt_total = sum(entry["reflection_prompt_count"] for entry in request_summary)
    expected_budget_exit = group["expected"] == "budget_stop"

    if expected_budget_exit:
        if result.exit_code == 0:
            errors.append("expected non-zero exit for budget-stop group")
        if llm_info.get("calls", 0) != 0:
            errors.append(f"expected 0 model calls for budget-stop group, got {llm_info.get('calls')}")
        if requests:
            errors.append(f"expected 0 HTTP requests for budget-stop group, got {len(requests)}")
        if "budget" not in str(metrics.get("stop_reason", "")) and "insufficient" not in str(metrics.get("stop_reason", "")):
            errors.append(f"unexpected stop_reason: {metrics.get('stop_reason')!r}")
    else:
        if result.exit_code != 0:
            errors.append(f"agent_exit={result.exit_code} ({result.reason})")
        if acceptance_exit != 0:
            errors.append(f"acceptance_exit={acceptance_exit}")
        if not functional_pass:
            errors.append("independent functional acceptance failed")
        if not compatibility_pass:
            errors.append("independent compatibility acceptance failed")
        if not requests:
            errors.append("no HTTP request captured")

    if group["label"] == "V1_full":
        if recipe_info.get("interventions") != 1:
            errors.append(f"expected 1 intervention, got {recipe_info.get('interventions')}")
        if prompt_total != 1:
            errors.append(f"expected reflection prompt once across requests, got {prompt_total}")
        if prompt_calls != [3]:
            errors.append(f"expected reflection prompt on request index 3, got {prompt_calls}")
        if recipe_info.get("reflections_committed") != 1:
            errors.append(f"expected 1 committed reflection, got {recipe_info.get('reflections_committed')}")
    else:
        if recipe_info.get("interventions", 0) != 0:
            errors.append(f"unexpected interventions: {recipe_info.get('interventions')}")
        if prompt_total != 0:
            errors.append(f"unexpected reflection prompt count: {prompt_total}")

    if group["label"] in ("V1_budget", "V1_full"):
        for entry in request_summary:
            if entry["max_tokens"] != 512:
                errors.append(f"request {entry['request_index']} max_tokens={entry['max_tokens']} expected 512")
                break
    if group["label"] == "B0_baseline":
        for entry in request_summary:
            if entry["max_tokens"] != 2048:
                errors.append(f"B0 request max_tokens={entry['max_tokens']} expected 2048")
                break
    if group["label"] == "B2_stage_aware" and requests and all(e["max_tokens"] == 2048 for e in request_summary):
        errors.append("B2 stage_aware requests did not differ from fixed 2048 baseline")
    for entry in request_summary:
        if entry["forbidden_top_level_keys"]:
            errors.append(f"request {entry['request_index']} leaked internal fields: {entry['forbidden_top_level_keys']}")

    usage_source = "simulated_mock_server" if llm_info.get("calls", 0) else "not_requested"
    record = {
        "group": label,
        "run_kind": metrics.get("run_kind", "mock_http"),
        "task_id": TASK_ID,
        "policy": metrics.get("recipe_policy", group["policy"]),
        "feedback_enabled": bool(recipe_info.get("feedback_enabled", group["feedback_enabled"])),
        "model": "mock-Qwen3.8-27B (scripted)",
        "revision": "fixture-v1",
        "dirty": bool(changed["modified_files"] or changed["added_files"] or changed["deleted_files"]),
        "agent_exit": result.exit_code,
        "acceptance_exit": acceptance_exit,
        "functional_pass": bool(functional_pass),
        "compatibility_pass": bool(compatibility_pass),
        "steps": metrics.get("steps", result.steps),
        "llm_calls": llm_info.get("calls", 0),
        "interventions": recipe_info.get("interventions", 0),
        "clamp_count": recipe_info.get("clamp_count", 0),
        "stop_reason": metrics.get("stop_reason", result.reason),
        "prompt_tokens": llm_info.get("prompt_tokens", 0),
        "completion_tokens": llm_info.get("completion_tokens", 0),
        "usage_source": usage_source,
        "wall_seconds": round(wall_seconds, 3),
        "expected_budget_exit": expected_budget_exit,
        "reflection_prompt_requests": prompt_calls,
        "count_source": recipe_info.get("count_source", "offline_fixture_estimate"),
        "changed_files": {
            "added": changed["added_files"],
            "modified": changed["modified_files"],
            "deleted": changed["deleted_files"],
        },
    }
    if errors:
        record["passed"] = False
        record["errors"] = errors
    else:
        record["passed"] = True
    return record, errors


def resolve_run_dir(output_dir: Path) -> Path:
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        candidate = output_dir / f"run_{stamp}"
        suffix = 1
        while candidate.exists():
            candidate = output_dir / f"run_{stamp}_{suffix}"
            suffix += 1
        candidate.mkdir(parents=True)
        return candidate
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def write_sample(sample_dir: Path, summary: dict, decisions: dict[str, list[dict]]) -> None:
    sample_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (sample_dir / "key_decisions.json").write_text(
        json.dumps({
            "notice": "Simulated model outputs and token usage from offline mock HTTP server; not real inference results.",
            "task_id": TASK_ID,
            "groups": {
                label: [
                    {k: v for k, v in decision.items() if k not in ("run_id", "event_key", "test_scope")}
                    for decision in items
                ]
                for label, items in decisions.items()
            },
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline one-command evidence demo for recipe policies")
    parser.add_argument("--offline", action="store_true", help="Run against local scripted mock HTTP service only")
    parser.add_argument("--output-dir", required=True, help="Evidence output directory (existing non-empty dir gets a run_ subdir)")
    parser.add_argument("--write-sample", default=None, help="Optional directory to write sanitized summary/key decisions sample")
    args = parser.parse_args(argv)
    if not args.offline:
        print("[recipe-demo] only --offline mode is supported; pass --offline", file=sys.stderr)
        return 2

    run_dir = resolve_run_dir(Path(args.output_dir))
    print(f"[recipe-demo] output: {run_dir}")

    # 1) 未修改副本预检：功能验收必须失败（防假阳性），兼容性应通过
    precheck_repo = run_dir / "precheck_repo"
    shutil.copytree(FIXTURE_DIR / "repo", precheck_repo)
    precheck_out = run_dir / "precheck"
    precheck_out.mkdir(parents=True, exist_ok=True)
    precheck_exit, precheck_func, precheck_compat, _ = _run_validator(precheck_repo, precheck_out, "precheck")
    precheck = {
        "functional_pass_on_unmodified": bool(precheck_func),
        "compatibility_pass_on_unmodified": bool(precheck_compat),
        "acceptance_exit": precheck_exit,
        "expected": "functional FAIL, compatibility PASS",
    }
    errors: list[str] = []
    if precheck_func:
        errors.append("precheck: unmodified fixture unexpectedly passed functional acceptance")
    if not precheck_compat:
        errors.append("precheck: unmodified fixture failed compatibility acceptance")

    # 2) 逐组运行
    records: list[dict] = []
    all_decisions: dict[str, list[dict]] = {}
    for group in GROUPS:
        record, group_errors = run_group(group, run_dir)
        records.append(record)
        recipe_path = run_dir / group["label"] / "output" / "recipe.jsonl"
        if recipe_path.is_file():
            all_decisions[group["label"]] = _key_decisions(recipe_path)
        status = "OK" if record["passed"] else "FAIL"
        print(
            f"[recipe-demo] {status} {group['label']}: policy={record['policy']} "
            f"agent_exit={record['agent_exit']} acceptance_exit={record['acceptance_exit']} "
            f"steps={record['steps']} llm_calls={record['llm_calls']} "
            f"interventions={record['interventions']} clamp_count={record['clamp_count']} "
            f"stop_reason={record['stop_reason']}"
        )
        for err in group_errors:
            print(f"    - {err}", file=sys.stderr)
            errors.append(f"{group['label']}: {err}")

    summary = {
        "offline": True,
        "run_kind": "mock_http",
        "task_id": TASK_ID,
        "simulation_notice": (
            "Model responses and token usage are simulated by a local scripted mock HTTP server. "
            "This demo compares policy decisions and HTTP request transport only; it is not evidence of real model capability or real token savings."
        ),
        "precheck": precheck,
        "groups": records,
        "passed": not errors,
        "errors": errors,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.write_sample:
        write_sample(Path(args.write_sample), summary, all_decisions)

    if errors:
        print(f"[recipe-demo] FAILED ({len(errors)} error(s)); see {run_dir / 'summary.json'}", file=sys.stderr)
        return 1
    print(f"[recipe-demo] PASSED; summary: {run_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
