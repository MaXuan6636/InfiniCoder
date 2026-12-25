#!/usr/bin/env python3
"""离线演示的独立验收验证器（位于待测仓库副本之外）。

用法：
    python3 devtools/recipe_demo_validator.py --repo <repo-dir> --check all|functional|compatibility
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def _load_ledger(repo: Path):
    path = repo / "ledger.py"
    spec = importlib.util.spec_from_file_location("ledger_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_compatibility(repo: Path) -> tuple[bool, str]:
    try:
        ledger = _load_ledger(repo)
        failures: list[str] = []
        if not hasattr(ledger, "format_amount"):
            failures.append("format_amount missing")
        else:
            if ledger.format_amount(1.5) != "1.50":
                failures.append("format_amount(1.5) style changed")
            if ledger.format_amount(10) != "10.00":
                failures.append("format_amount(10) style changed")
        if not hasattr(ledger, "apply_discount"):
            failures.append("apply_discount missing")
        else:
            if abs(ledger.apply_discount(100, 10) - 90.0) > 1e-9:
                failures.append("apply_discount(100, 10) compatibility broken")
            if abs(ledger.apply_discount(100, 0) - 100.0) > 1e-9:
                failures.append("apply_discount(100, 0) compatibility broken")
        if failures:
            return False, "; ".join(failures)
        return True, "compatibility tests passed"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def check_functional(repo: Path) -> tuple[bool, str]:
    try:
        ledger = _load_ledger(repo)
        if not hasattr(ledger, "apply_discount"):
            return False, "apply_discount not implemented"
        expected = [
            ("discount 150 clamps to 0", ledger.apply_discount(100, 150), 0.0),
            ("negative discount clamps to 0", ledger.apply_discount(100, -10), 100.0),
            ("discount 50", ledger.apply_discount(100, 50), 50.0),
            ("discount 100", ledger.apply_discount(80, 100), 0.0),
        ]
        failures = []
        for label, actual, target in expected:
            if abs(float(actual) - float(target)) > 1e-9:
                failures.append(f"{label}: got {actual}, expected {target}")
        if failures:
            return False, "; ".join(failures)
        return True, "functional tests passed"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent checker for the offline recipe demo repo")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--check", choices=["all", "functional", "compatibility"], default="all")
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    if not repo.is_dir():
        print(f"repo does not exist: {repo}", file=sys.stderr)
        return 2

    results: list[tuple[str, bool, str]] = []
    if args.check in ("all", "functional"):
        ok, message = check_functional(repo)
        results.append(("functional", ok, message))
    if args.check in ("all", "compatibility"):
        ok, message = check_compatibility(repo)
        results.append(("compatibility", ok, message))
    exit_code = 0
    for name, ok, message in results:
        print(f"{name}: {'PASS' if ok else 'FAIL'} - {message}")
        if not ok:
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
