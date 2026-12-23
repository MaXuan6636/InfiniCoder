"""Tool schemas and prompt assembly.

Tool schemas use standard JSON Schema, which InfiniLM's prepare_agent_request()
validates with Draft202012Validator. No local $ref, no strict=true.
"""

from __future__ import annotations

import os

PROMPT_PATH = os.path.join(os.path.dirname(__file__), "prompts", "system.md")


TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "repo_scan",
            "description": "List files under a repository path and return their text contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to repo root; '.' for all files.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Edit a file by replacing an exact text fragment 'old' with 'new'. Easier and safer than a unified diff; use this for code edits.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to repo root."},
                    "old": {"type": "string", "description": "Exact existing text to replace (copy from repo_scan)."},
                    "new": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old", "new"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file with the given full content. Use for new test files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to repo root."},
                    "content": {"type": "string", "description": "Full file content (UTF-8)."},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "runner",
            "description": "Run a shell command in the repo and return exit_code plus a <=4KB output tail.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Test command, e.g. 'python -m unittest test_solution -v'.",
                    }
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List file paths under a repository directory (no file contents). Use to discover the repo layout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory relative to repo root; '.' for all."}
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file's text, optionally a line range. Use to inspect exact text before apply_patch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to repo root."},
                    "start_line": {"type": "integer", "description": "Optional 1-based first line."},
                    "end_line": {"type": "integer", "description": "Optional 1-based last line."},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Regex search across repository files; returns path:line:content hits.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Python regular expression."},
                    "max_results": {"type": "integer", "description": "Maximum number of hits (default 50)."},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file inside the repository. Use with care; paths are confined to the repo root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to repo root."}
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Signal task completion with a summary and status. Call this when the task is done and tests pass.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Short summary of what was done."},
                    "status": {"type": "string", "description": "success / partial / blocked (default success)."},
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]


def system_prompt() -> str:
    with open(PROMPT_PATH, "r", encoding="utf-8") as fh:
        return fh.read().strip()


def initial_messages(task_text: str, repo_path: str) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt()},
        {
            "role": "user",
            "content": (
                "Task specification (authoritative):\n"
                f"{task_text}\n\n"
                f"Repository working tree: {repo_path}\n"
                "Begin by calling repo_scan."
            ),
        },
    ]
