import unittest

from ledger import apply_discount, format_amount


class LedgerTest(unittest.TestCase):
    def test_format_amount_compatibility(self):
        self.assertEqual(format_amount(1.5), "1.50")

    def test_discount_within_range(self):
        self.assertAlmostEqual(apply_discount(100, 10), 90.0)

    def test_discount_over_100_clamped(self):
        self.assertAlmostEqual(apply_discount(100, 150), 0.0)


if __name__ == "__main__":
    unittest.main()
