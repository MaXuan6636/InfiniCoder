import unittest

from orders import order_total
from pricing import apply_discount


class DiscountClampTest(unittest.TestCase):
    def test_discount_over_100_clamped(self):
        self.assertEqual(apply_discount(1000, 150), 0)

    def test_negative_discount_clamped(self):
        self.assertEqual(apply_discount(1000, -10), 1000)


class OrdersTest(unittest.TestCase):
    def test_order_total_basic(self):
        items = [{"price_cents": 1000, "quantity": 2}]
        self.assertEqual(order_total(items, 10, 0.1), 1980)


if __name__ == "__main__":
    unittest.main()
