#!/usr/bin/env bash
# 验收测试：在待评测仓库目录执行，功能测试 + 兼容性测试
set -euo pipefail

REPO_DIR="${1:?usage: test.sh <repo-dir>}"
cd "$REPO_DIR"

python - <<'PY'
import textkit

# 兼容性：原有函数行为不变
assert textkit.slugify("Hello World") == "hello-world", "slugify compatibility broken"
assert textkit.word_count("a b c") == 3, "word_count compatibility broken"

# 新功能：truncate 四条行为
assert hasattr(textkit, "truncate"), "truncate() not implemented"
assert textkit.truncate("abcdef", 3) == "abc...", "truncate over limit wrong"
assert textkit.truncate("abc", 10) == "abc", "truncate within limit wrong"
assert textkit.truncate("", 3) == "", "truncate empty wrong"
try:
    textkit.truncate("abc", -1)
except ValueError:
    pass
else:
    raise AssertionError("truncate negative limit should raise ValueError")

print("functional + compatibility tests passed")
PY

python -m unittest discover -s . -p "test_*.py"
