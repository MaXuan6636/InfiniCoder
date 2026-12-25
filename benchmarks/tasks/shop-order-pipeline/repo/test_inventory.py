import unittest

from inventory import InsufficientStock, Inventory


class InventoryTest(unittest.TestCase):
    def test_available_and_reserve(self):
        inv = Inventory({"A": 3})
        self.assertEqual(inv.available("A"), 3)
        inv.reserve([{"sku": "A", "quantity": 2}])
        self.assertEqual(inv.available("A"), 1)

    def test_reserve_insufficient_raises(self):
        inv = Inventory({"A": 1})
        with self.assertRaises(InsufficientStock):
            inv.reserve([{"sku": "A", "quantity": 2}])

    def test_reserve_atomic_on_partial_failure(self):
        inv = Inventory({"A": 5, "B": 1})
        with self.assertRaises(InsufficientStock):
            inv.reserve([{"sku": "A", "quantity": 2}, {"sku": "B", "quantity": 2}])
        self.assertEqual(inv.available("A"), 5)
        self.assertEqual(inv.available("B"), 1)


if __name__ == "__main__":
    unittest.main()
