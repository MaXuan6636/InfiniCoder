#!/usr/bin/env python3
"""Ensure Qwen3.8-27B config.json contains fields expected by InfiniLM.

Usage:
  python3 ensure_model_config.py /data/models/Qwen3.8-27B-GPTQ-G128
  python3 ensure_model_config.py /data/models/Qwen3.8-27B-GPTQ-G128-iinlm
"""
import json
import os
import sys


def ensure(model_dir: str) -> None:
    path = os.path.join(model_dir, "config.json")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    text = cfg.get("text_config") or {}
    changed = False
    if "partial_rotary_factor" not in text:
        text["partial_rotary_factor"] = 0.25
        cfg["text_config"] = text
        changed = True
    rope = text.get("rope_parameters")
    if rope is not None and cfg.get("rope_parameters") != rope:
        cfg["rope_parameters"] = rope
        changed = True
    if changed:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        print(f"updated {path}")
    else:
        print(f"already ok {path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(f"usage: {sys.argv[0]} <model_dir> [model_dir ...]")
    for path in sys.argv[1:]:
        ensure(path)
