#!/usr/bin/env python3
"""Patch transformers for NVIDIA PyTorch 2.6.0a0 + missing FSDP policies.

Run with the same interpreter used to launch InfiniLM, e.g.:
  /opt/infinilm-env/bin/python patch_transformers_compat.py
"""
import sys
from pathlib import Path

try:
    import transformers
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"cannot import transformers: {exc}")

root = Path(transformers.__file__).resolve().parent


def patch_file(path: Path, old: str, new: str, marker: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        print(f"already patched: {path}")
        return
    if old not in text:
        print(f"WARNING: pattern not found in {path}; inspect manually")
        return
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"patched: {path}")


patch_file(
    root / "utils" / "import_utils.py",
    'return is_available and version.parse(torch_version) >= version.parse("2.6.0")',
    'return is_available and version.parse(version.parse(torch_version).base_version) >= version.parse("2.6.0")',
    'version.parse(version.parse(torch_version).base_version) >= version.parse("2.6.0")',
)

patch_file(
    root / "distributed" / "fsdp.py",
    "    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy",
    "    try:\n"
    "        from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy\n"
    "    except ImportError:\n"
    "        CPUOffloadPolicy = MixedPrecisionPolicy = None",
    "CPUOffloadPolicy = MixedPrecisionPolicy = None",
)

print(f"transformers path: {root}")
