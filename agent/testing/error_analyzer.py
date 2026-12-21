"""错误分析：从命令输出中提取错误行并生成错误指纹（成员 B，MVP）。

错误指纹用于后续重复操作检测、循环抑制与阶段感知预算（见 docs/technical_report.md）。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_ERROR_HINTS = ("error", "Error", "ERROR", "FAILED", "failed", "FAIL", "Traceback", "Exception", "assert")
_NOISE_RE = re.compile(r"0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?\b")


@dataclass
class FailureFingerprint:
    fingerprint: str
    error_lines: list[str] = field(default_factory=list)


def analyze_failure(output: str, max_lines: int = 8) -> FailureFingerprint:
    text = _ANSI_RE.sub("", output or "")
    lines = text.splitlines()
    error_lines = [line.strip() for line in lines if any(hint in line for hint in _ERROR_HINTS)]
    if not error_lines:
        error_lines = [line.strip() for line in lines[-max_lines:] if line.strip()]
    error_lines = error_lines[:max_lines]
    normalized = "\n".join(_NOISE_RE.sub("#", line) for line in error_lines)
    fingerprint = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12] if normalized else ""
    return FailureFingerprint(fingerprint=fingerprint, error_lines=error_lines)
