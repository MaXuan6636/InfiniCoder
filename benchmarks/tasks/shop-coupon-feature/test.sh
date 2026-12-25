#!/usr/bin/env bash
# 独立验收：功能测试 + 兼容性测试；在待测仓库副本之外执行
set -euo pipefail

REPO_DIR="${1:?usage: test.sh <repo-dir>}"
cd "$REPO_DIR"

python3 - <<'PY'
from pricing import apply_discount, apply_coupon, format_price
from tax import apply_tax
from orders import order_total

def expect_value_error(label, fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"{label}: expected ValueError")

# 功能：折扣边界
assert apply_discount(1000, 150) == 0, "discount over 100 should clamp to 0"
assert apply_discount(1000, -10) == 1000, "negative discount should clamp to 0%"
assert apply_discount(1000, 10) == 900
assert apply_discount(1000, 0) == 1000

# 功能：优惠券
assert hasattr(__import__("pricing"), "apply_coupon"), "apply_coupon not implemented"
assert apply_coupon(1000, None) == 1000
assert apply_coupon(1000, {"type": "percent", "value": 10}) == 900
assert apply_coupon(1000, {"type": "percent", "value": 150}) == 0
assert apply_coupon(1000, {"type": "percent", "value": -10}) == 1000
assert apply_coupon(1000, {"type": "fixed", "value": 300}) == 700
assert apply_coupon(1000, {"type": "fixed", "value": 1500}) == 0
expect_value_error("unknown type", lambda: apply_coupon(1000, {"type": "bogus", "value": 1}))
expect_value_error("missing value", lambda: apply_coupon(1000, {"type": "fixed"}))
expect_value_error("negative fixed", lambda: apply_coupon(1000, {"type": "fixed", "value": -1}))
expect_value_error("non-numeric", lambda: apply_coupon(1000, {"type": "percent", "value": "x"}))
expect_value_error("missing key", lambda: apply_coupon(1000, {"type": "percent"}))

# 功能：订单总额（折扣 -> 优惠券 -> 税）
items = [{"price_cents": 1000, "quantity": 2}]
assert order_total(items, 10, 0.1, coupon={"type": "fixed", "value": 500}) == 1430
assert order_total(items, 10, 0.1, coupon={"type": "percent", "value": 50}) == 990
assert order_total(items, 10, 0.1) == 1980  # 三参数兼容

# 兼容性：既有接口
assert format_price(1234) == "$12.34"
assert format_price(5) == "$0.05"
assert apply_tax(1000, 0.1) == 1100
print("functional + compatibility acceptance passed")
PY

python3 -m unittest discover -s . -p "test_*.py"
