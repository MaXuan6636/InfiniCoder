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
