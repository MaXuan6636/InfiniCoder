# 任务：修复折扣边界处理

修复 `ledger.py` 中的 `apply_discount(amount, percent)`：

1. `percent` 超过 100 时按 100 处理，结果不应为负；
2. `percent` 小于 0 时按 0 处理，保持原金额；
3. 保持 `format_amount(value)` 的原有行为不变；
4. 运行 `python3 -m unittest test_ledger -v` 验证全部测试通过。
