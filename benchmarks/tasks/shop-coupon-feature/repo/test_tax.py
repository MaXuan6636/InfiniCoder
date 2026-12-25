import unittest

from tax import apply_tax


class TaxTest(unittest.TestCase):
    def test_apply_tax(self):
        self.assertEqual(apply_tax(1000, 0.1), 1100)


if __name__ == "__main__":
    unittest.main()
