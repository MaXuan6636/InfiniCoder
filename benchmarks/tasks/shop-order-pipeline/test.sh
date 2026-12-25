#!/usr/bin/env bash
# 独立验收：功能测试 + 兼容性测试
set -euo pipefail
REPO_DIR="${1:?usage: test.sh <repo-dir>}"
cd "$REPO_DIR"

python3 - <<'PY'
import importlib
from pricing import apply_discount, apply_coupon, format_price
from tax import apply_tax
from orders import order_total
from inventory import Inventory, InsufficientStock

def expect_error(label, exc_type, fn):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"{label}: expected {exc_type.__name__}")

# 1) 折扣边界
assert apply_discount(1000, 150) == 0
assert apply_discount(1000, -10) == 1000
assert apply_discount(1000, 10) == 900
assert apply_discount(1000, 0) == 1000

# 2) 库存原子预扣
inv = Inventory({"A": 3, "B": 2})
inv.reserve([{"sku": "A", "quantity": 2}])
assert inv.available("A") == 1
expect_error("insufficient stock", InsufficientStock, lambda: inv.reserve([{"sku": "A", "quantity": 2}]))
assert inv.available("A") == 1
inv2 = Inventory({"A": 5, "B": 1})
expect_error("atomic reserve", InsufficientStock, lambda: inv2.reserve([{"sku": "A", "quantity": 2}, {"sku": "B", "quantity": 2}]))
assert inv2.available("A") == 5 and inv2.available("B") == 1
expect_error("unknown sku", InsufficientStock, lambda: inv2.reserve([{"sku": "Z", "quantity": 1}]))

# 3) 优惠券
assert apply_coupon(1000, None) == 1000
assert apply_coupon(1000, {"type": "percent", "value": 10}) == 900
assert apply_coupon(1000, {"type": "percent", "value": 150}) == 0
assert apply_coupon(1000, {"type": "percent", "value": -10}) == 1000
assert apply_coupon(1000, {"type": "fixed", "value": 300}) == 700
assert apply_coupon(1000, {"type": "fixed", "value": 1500}) == 0
expect_error("unknown coupon", ValueError, lambda: apply_coupon(1000, {"type": "bogus", "value": 1}))
expect_error("missing key", ValueError, lambda: apply_coupon(1000, {"type": "fixed"}))
expect_error("negative fixed", ValueError, lambda: apply_coupon(1000, {"type": "fixed", "value": -1}))
expect_error("non numeric", ValueError, lambda: apply_coupon(1000, {"type": "percent", "value": "x"}))

# 4) 订单总额
items = [{"sku": "A", "price_cents": 1000, "quantity": 2}]
assert order_total(items, 10, 0.1, coupon={"type": "fixed", "value": 500}) == 1430
assert order_total(items, 10, 0.1, coupon={"type": "percent", "value": 50}) == 990
assert order_total(items, 10, 0.1) == 1980

# 5) 结账流程
checkout_mod = importlib.import_module("checkout")
checkout = checkout_mod.checkout
stock = Inventory({"A": 3})
total = checkout(stock, items, 10, 0.1, coupon={"type": "fixed", "value": 500})
assert total == 1430
assert stock.available("A") == 1
short = Inventory({"A": 1})
expect_error("checkout insufficient", InsufficientStock, lambda: checkout(short, items, 10, 0.1))
assert short.available("A") == 1

# 兼容性
assert format_price(1234) == "$12.34"
assert format_price(5) == "$0.05"
assert apply_tax(1000, 0.1) == 1100
print("functional + compatibility acceptance passed")
PY

python3 -m unittest discover -s . -p "test_*.py"
