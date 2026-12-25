# 任务：修复折扣与库存问题并实现优惠券和结账流程

仓库包含 `pricing.py`、`tax.py`、`orders.py`、`inventory.py` 以及对应测试。现有测试中有失败用例，请先运行测试定位并修复。

需求如下：

1. 修复 `pricing.apply_discount(amount_cents, percent)`：
   - `percent` 超过 100 时按 100 处理，结果不小于 0；
   - `percent` 小于 0 时按 0 处理，返回原金额；
   - 正常范围（0–100）与原四舍五入行为保持不变，返回整数 cents。

2. 修复 `inventory.Inventory.reserve(items)`：
   - 任意商品库存不足（含未知 SKU）时抛出 `InsufficientStock`；
   - 必须原子执行：如果某一商品不足，所有商品库存都保持不变，不能部分扣减。

3. 在 `pricing.py` 新增 `apply_coupon(amount_cents, coupon)`：
   - `coupon is None` 时原样返回 `amount_cents`；
   - 优惠券是 dict，必须包含 `type` 和 `value` 键；
   - `type == "percent"`：使用与 `apply_discount` 相同的边界和取整规则；
   - `type == "fixed"`：`value` 必须是非负数，从金额中减去并保证结果不小于 0；
   - 未知类型、缺失键、负 fixed 值或非数值 value 均抛出 `ValueError`；
   - 返回整数 cents。

4. 扩展 `orders.order_total(items, discount_percent, tax_rate, coupon=None)`：
   - 先小计，再按 `discount_percent` 折扣，再应用 `coupon`，最后计税；
   - 默认 `coupon=None` 保持原三参数调用兼容；返回整数 cents。

5. 新建 `checkout.py`，实现 `checkout(inventory, items, discount_percent=0, tax_rate=0.0, coupon=None)`：
   - `items` 中每个元素同时包含 `sku`、`price_cents`、`quantity`；
   - 先通过 `inventory.reserve(items)` 原子预扣库存；库存不足时让 `InsufficientStock` 抛出且库存不变；
   - 预扣成功后用 `orders.order_total(items, discount_percent, tax_rate, coupon)` 计算总额并返回整数 cents。

6. 补充优惠券、库存和结账相关测试（可新增测试文件），确保
   `python3 -m unittest discover -s . -p "test_*.py" -v` 全部通过。
   不要删除或弱化已有测试；不要修改 `format_price` 与 `apply_tax` 的原有行为。
