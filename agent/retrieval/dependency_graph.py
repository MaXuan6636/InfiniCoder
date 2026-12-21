"""第三层检索（骨架）：基于 import 的粗粒度依赖图，供后续调用关系分析与上下文排序扩展。"""

from __future__ import annotations

import ast
from pathlib import Path

DEFAULT_IGNORED = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}


def _module_name(root: Path, file_path: Path) -> str:
    rel = file_path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def build_import_graph(repo_path: Path) -> dict[str, list[str]]:
    """返回 {模块名: [导入的模块名]}，仅覆盖 Python 文件的顶层 import / from import。"""
    root = repo_path.resolve()
    graph: dict[str, list[str]] = {}
    for file_path in root.rglob("*.py"):
        if any(part in DEFAULT_IGNORED for part in file_path.relative_to(root).parts):
            continue
        try:
            tree = ast.parse(file_path.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, OSError):
            continue
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append(node.module)
        graph[_module_name(root, file_path)] = sorted(set(imports))
    return graph
