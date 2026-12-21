"""代码搜索工具：search_code（纯 Python 实现，ripgrep 不可用时同样可运行）。"""

from __future__ import annotations

import re

from ..retrieval.keyword_search import keyword_search
from ..retrieval.ast_parser import extract_symbols
from .base import Tool, ToolContext, ToolError, ToolResult, resolve_repo_path


class SearchCodeTool(Tool):
    name = "search_code"
    description = "Search for a literal keyword or regular expression in repository text files; returns path:line: text."
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Keyword or regex to search for"},
            "path": {"type": "string", "description": "Sub-directory or file to search, default '.'"},
            "regex": {"type": "boolean", "description": "Treat pattern as a regular expression, default false"},
            "case_sensitive": {"type": "boolean", "description": "Case sensitive search, default true"},
            "max_results": {"type": "integer", "description": "Maximum matches to return"},
        },
        "required": ["pattern"],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        pattern = arguments["pattern"]
        if not isinstance(pattern, str) or not pattern:
            raise ToolError("pattern must be a non-empty string")
        base = resolve_repo_path(ctx, arguments.get("path", ".") or ".")
        if not base.exists():
            return ToolResult(ok=False, error=f"path does not exist: {arguments.get('path', '.')}")
        max_results = int(arguments.get("max_results", ctx.config.get("search_max_results", 50)))
        try:
            matches = keyword_search(
                ctx.repo_path,
                pattern,
                sub_path=base,
                use_regex=bool(arguments.get("regex", False)),
                case_sensitive=bool(arguments.get("case_sensitive", True)),
                max_results=max_results,
                ignored_dirs=set(ctx.config.get("ignored_dirs") or []),
            )
        except re.error as exc:
            return ToolResult(ok=False, error=f"invalid regular expression: {exc}")
        if not matches:
            return ToolResult(ok=True, output="(no matches)", metadata={"count": 0})
        lines = [f"{m.path}:{m.line}: {m.text.strip()[:200]}" for m in matches]
        output = "\n".join(lines)
        if len(matches) >= max_results:
            output += f"\n... [limited to {max_results} results]"
        return ToolResult(ok=True, output=output, metadata={"count": len(matches)})


class GetSymbolTool(Tool):
    name = "get_symbol"
    description = "Show the definition source of a class/function/method in a Python file, or list its symbols if name is omitted."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Python file path relative to repo root"},
            "name": {"type": "string", "description": "Symbol name (simple or qualified, e.g. 'MyClass.method')"},
        },
        "required": ["path"],
    }

    def run(self, arguments: dict, ctx: ToolContext) -> ToolResult:
        path = resolve_repo_path(ctx, arguments["path"])
        if not path.is_file():
            raise ToolError(f"file not found: {arguments['path']}")
        try:
            symbols = extract_symbols(path)
        except (SyntaxError, UnicodeDecodeError) as exc:
            return ToolResult(ok=False, error=f"failed to parse {arguments['path']}: {exc}")
        name = str(arguments.get("name", "") or "").strip()
        if not name:
            if not symbols:
                return ToolResult(ok=True, output="(no symbols found)")
            listing = "\n".join(f"{s.lineno}-{s.end_lineno}  {s.kind} {s.qualname}" for s in symbols)
            return ToolResult(ok=True, output=listing, metadata={"count": len(symbols)})
        exact = [s for s in symbols if s.qualname == name or s.name == name]
        if not exact:
            return ToolResult(ok=False, error=f"symbol '{name}' not found in {arguments['path']}")
        lines = path.read_text(encoding="utf-8").splitlines()
        chunks = []
        for symbol in exact:
            body = "\n".join(lines[symbol.lineno - 1:symbol.end_lineno])
            chunks.append(f"# {symbol.kind} {symbol.qualname} (lines {symbol.lineno}-{symbol.end_lineno})\n{body}")
        return ToolResult(ok=True, output="\n\n".join(chunks))
