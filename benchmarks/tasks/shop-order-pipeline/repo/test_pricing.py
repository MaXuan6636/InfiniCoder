import unittest

from pricing import apply_discount, format_price


class PricingTest(unittest.TestCase):
    def test_format_price(self):
        self.assertEqual(format_price(1234), "$12.34")
        self.assertEqual(format_price(5), "$0.05")

    def test_apply_discount_normal(self):
        self.assertEqual(apply_discount(1000, 10), 900)
        self.assertEqual(apply_discount(1000, 0), 1000)


if __name__ == "__main__":
    unittest.main()
