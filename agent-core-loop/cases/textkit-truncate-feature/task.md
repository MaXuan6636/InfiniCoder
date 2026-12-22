# 任务：为 textkit 模块新增 truncate 功能

在 `textkit.py` 中新增一个函数 `truncate(text, limit)`，实现以下行为：

1. 若 `len(text) <= limit`，原样返回 `text`。
2. 否则返回前 `limit` 个字符，再追加省略号 `...`（即 `text[:limit] + "..."`）。
3. `limit` 为负数时抛出 `ValueError`。
4. `text` 为空字符串时原样返回。

## 工具使用提示

- 所有路径都相对于仓库根目录，用 `.` 表示根目录，不要用 `..` 或绝对路径。
- 第一步请调用 `repo_scan`，参数 `path` 填 `.`。

## 约束

- 不要修改已有的 `slugify` 和 `word_count` 的行为。
- 不要修改 `test_textkit.py`。
- 补充你自己的单元测试（可新建 `test_truncate.py`）来验证新功能。
- 运行 `python -m unittest discover -s . -p "test_*.py"` 确保全部测试通过。
