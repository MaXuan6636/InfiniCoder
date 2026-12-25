# 任务：修复折扣边界并新增优惠券功能

仓库包含 `pricing.py`、`tax.py`、`orders.py` 以及对应单元测试。

请完成以下需求：

1. 修复 `pricing.apply_discount(amount_cents, percent)` 的边界行为：
   - `percent` 超过 100 时按 100 处理，结果不小于 0；
   - `percent` 小于 0 时按 0 处理，返回原金额；
   - 正常范围（0–100）与原有四舍五入行为保持不变，返回整数 cents。
   现有 `test_orders.py` 中有对应的失败测试，修复后应全部通过。

2. 在 `pricing.py` 新增 `apply_coupon(amount_cents, coupon)`：
   - `coupon is None` 时原样返回 `amount_cents`；
   - 优惠券是 dict，必须包含 `type` 和 `value` 键，否则抛出 `ValueError`；
   - `type == "percent"`：按百分比折扣，使用与 `apply_discount` 相同的边界与取整规则；
   - `type == "fixed"`：`value` 必须是非负数（负数抛出 `ValueError`），从金额中减去并保证结果不小于 0；
   - 未知 `type` 或非数值 `value` 抛出 `ValueError`；
   - 返回整数 cents。

3. 扩展 `orders.order_total(items, discount_percent, tax_rate, coupon=None)`：
   - 先计算小计并按 `discount_percent` 折扣，再应用 `coupon`，最后计税；
   - `coupon` 默认为 `None`，保持原有三参数调用行为兼容；
   - 返回整数 cents。

4. 新增优惠券相关的单元测试（可写入新文件），并确保 `python3 -m unittest discover -s . -p "test_*.py" -v` 全部通过。不要删除或弱化已有测试，不要修改 `format_price` 和 `apply_tax` 的原有行为。
