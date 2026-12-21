"""Git 工具：git_diff / checkpoint / rollback（阶段快照与回滚，MVP 实现）。"""

from __future__ import annotations

import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from .base import Tool, ToolContext, ToolError, ToolResult


def _git(repo: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def is_git_repo(repo: Path) -> bool:
    try:
        return _git(repo, "rev-parse", "--is-inside-work-tree").returncode == 0
    except (OSError, FileNotFoundError):
        return False


_UNTRACKED_IGNORED_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
    "node_modules", ".venv", "venv", ".idea", ".vscode",
}
_UNTRACKED_IGNORED_SUFFIXES = (".pyc", ".pyo", ".pyd", ".class", ".o")


def _is_noise_untracked(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    if any(part in _UNTRACKED_IGNORED_DIRS for part in parts[:-1]):
        return True
    return rel_path.lower().endswith(_UNTRACKED_IGNORED_SUFFIXES)


def list_untracked_source_files(repo: Path) -> list[str]:
    """工作区中未跟踪、且非缓存/构建产物的文件列表。"""
    raw = _git(repo, "ls-files", "--others", "--exclude-standard").stdout.splitlines()
    return [line for line in raw if line.strip() and not _is_noise_untracked(line)]


def collect_patch(repo: Path) -> str:
    """返回当前工作区相对 HEAD 的补丁（含已跟踪修改），并附未跟踪源码文件说明。"""
    if not is_git_repo(repo):
        return ""
    diff = _git(repo, "diff", "HEAD").stdout if _has_head(repo) else _git(repo, "diff").stdout
    untracked = list_untracked_source_files(repo)
    if untracked:
        diff += "\n# Untracked files (new files are kept in the repository directly):\n"
        diff += "".join(f"#   {line}\n" for line in untracked)
    return diff


def _has_head(repo: Path) -> bool:
    return _git(repo, "rev-parse", "--verify", "HEAD").returncode == 0


class GitDiffTool(Tool):
    name = "git_diff"
    description = "Show the current git diff of the repository (modified tracked files and untracked file list)."
    parameters = {
        "type": "object",
        "properties": {
            "staged": {"type": "boolean", "description": "Show staged diff only, default false"},
        },
        "required": [],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        if not is_git_repo(ctx.repo_path):
            return ToolResult(ok=False, error="not a git repository")
        args = ["diff", "--stat"] + (["--cached"] if arguments.get("staged") else [])
        if not arguments.get("staged") and not _has_head(ctx.repo_path):
            args = ["diff", "--stat"]
        stat = _git(ctx.repo_path, *args).stdout
        patch = collect_patch(ctx.repo_path)
        output = (stat.strip() or "(no tracked modifications)") + "\n\n" + patch
        return ToolResult(ok=True, output=output[:20_000])


class CheckpointTool(Tool):
    name = "checkpoint"
    description = "Save a snapshot of the current repository changes so they can be restored with rollback."
    parameters = {
        "type": "object",
        "properties": {"label": {"type": "string", "description": "Optional snapshot label"}},
        "required": [],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        if not is_git_repo(ctx.repo_path):
            return ToolResult(ok=False, error="checkpoint requires a git repository")
        cp_dir = ctx.checkpoint_dir
        cp_dir.mkdir(parents=True, exist_ok=True)
        index = len(ctx.checkpoints) + 1
        label = str(arguments.get("label", "") or f"cp{index}")
        stamp = datetime.now().strftime("%H%M%S")
        patch_file = cp_dir / f"{index:03d}_{label}_{stamp}.patch"
        patch = collect_patch(ctx.repo_path)
        patch_file.write_text(patch, encoding="utf-8")

        # 记录当前未跟踪文件快照（便于回滚时仅清理检查点之后新增的文件）
        untracked = _git(ctx.repo_path, "ls-files", "--others", "--exclude-standard").stdout.splitlines()
        untracked_dir = cp_dir / f"{index:03d}_untracked"
        untracked_dir.mkdir(exist_ok=True)
        copied: list[str] = []
        for rel in untracked:
            src = ctx.repo_path / rel
            if src.is_file():
                dst = untracked_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(rel)

        ctx.checkpoints.append(
            {
                "id": index,
                "label": label,
                "patch_file": str(patch_file),
                "untracked": untracked,
                "copied_untracked": copied,
            }
        )
        return ToolResult(
            ok=True,
            output=f"checkpoint {index} ({label}) saved: {patch_file.name}, untracked files: {len(untracked)}",
            metadata={"checkpoint_id": index},
        )


class RollbackTool(Tool):
    name = "rollback"
    description = "Restore the repository to a previously saved checkpoint (default: the latest one)."
    parameters = {
        "type": "object",
        "properties": {"checkpoint_id": {"type": "integer", "description": "Checkpoint id, default latest"}},
        "required": [],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        if not is_git_repo(ctx.repo_path):
            return ToolResult(ok=False, error="rollback requires a git repository")
        if not ctx.checkpoints:
            return ToolResult(ok=False, error="no checkpoint available")
        cp_id = arguments.get("checkpoint_id")
        if cp_id is None:
            record = ctx.checkpoints[-1]
        else:
            matches = [c for c in ctx.checkpoints if c["id"] == int(cp_id)]
            if not matches:
                return ToolResult(ok=False, error=f"checkpoint {cp_id} not found")
            record = matches[0]

        tracked = _git(ctx.repo_path, "ls-files").stdout.splitlines()
        restore_tracked = [p for p in tracked if (ctx.repo_path / p).exists()]
        if _has_head(ctx.repo_path):
            if restore_tracked:
                _git(ctx.repo_path, "checkout", "HEAD", "--", *restore_tracked)
        # 删除检查点之后新增的未跟踪文件
        current_untracked = set(_git(ctx.repo_path, "ls-files", "--others", "--exclude-standard").stdout.splitlines())
        keep = set(record["untracked"])
        removed = []
        for rel in current_untracked - keep:
            target = ctx.repo_path / rel
            if target.is_file():
                target.unlink()
                removed.append(rel)
        # 恢复检查点时已存在的未跟踪文件内容
        untracked_dir = Path(record["patch_file"]).parent / f"{record['id']:03d}_untracked"
        for rel in record.get("copied_untracked", []):
            src = untracked_dir / rel
            dst = ctx.repo_path / rel
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        # 重新应用检查点补丁
        patch_file = Path(record["patch_file"])
        if patch_file.is_file() and patch_file.read_text(encoding="utf-8").strip():
            raw_patch = patch_file.read_text(encoding="utf-8")
            # 去掉未跟踪文件说明注释，只保留真实 diff
            diff_part = raw_patch.split("# Untracked files")[0]
            if diff_part.strip():
                apply_proc = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    cwd=str(ctx.repo_path),
                    input=diff_part,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if apply_proc.returncode != 0:
                    return ToolResult(
                        ok=False,
                        error=f"failed to re-apply checkpoint patch: {apply_proc.stderr.strip()}",
                    )
        return ToolResult(
            ok=True,
            output=f"rolled back to checkpoint {record['id']} ({record['label']}); removed {len(removed)} new file(s)",
        )
