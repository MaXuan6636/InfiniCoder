"""JSONL event logger. One event per line; token accounting is a scoring item
so every LLM call records prompt / completion / total tokens."""

from __future__ import annotations

import json
import os
import time
from typing import Any


class JsonlLogger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.total_tokens = 0
        self.total_latency_ms = 0.0
        self._fh = open(path, "w", encoding="utf-8")

    def log(self, event: str, **fields: Any) -> None:
        record = {"ts": round(time.time(), 3), "event": event, **fields}
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()
