"""第二层检索：符号提取（成员 B）。

当前支持 Python（标准库 ast）；其他语言可后续接入 Tree-sitter。
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Symbol:
    name: str
    kind: str  # class | function | method
    lineno: int
    end_lineno: int
    qualname: str


def extract_symbols(file_path: Path) -> list[Symbol]:
    """提取 Python 文件中的类、函数与方法定义。"""
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(file_path))
    symbols: list[Symbol] = []

    def visit(node: ast.AST, prefix: str = "") -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qual = f"{prefix}{child.name}"
                symbols.append(Symbol(child.name, "class", child.lineno, child.end_lineno or child.lineno, qual))
                visit(child, qual + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if isinstance(node, ast.ClassDef) else "function"
                qual = f"{prefix}{child.name}"
                symbols.append(Symbol(child.name, kind, child.lineno, child.end_lineno or child.lineno, qual))
                visit(child, qual + ".")

    visit(tree)
    return symbols
