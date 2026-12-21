#!/usr/bin/env bash
# 验收测试：在待评测仓库目录执行，功能测试 + 兼容性测试
set -euo pipefail

REPO_DIR="${1:?usage: test.sh <repo-dir>}"
cd "$REPO_DIR"

python - <<'PY'
import calc

assert calc.add(2, 3) == 5, "add() compatibility broken"
assert calc.add(-1, 1) == 0
assert hasattr(calc, "mul"), "mul() not implemented"
assert calc.mul(3, 4) == 12
assert calc.mul(0, 7) == 0
assert calc.mul(-2, 5) == -10
print("functional + compatibility tests passed")
PY

python -m unittest discover -s . -p "test_*.py"
