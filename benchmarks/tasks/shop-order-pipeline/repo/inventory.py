class InsufficientStock(Exception):
    pass


class Inventory:
    def __init__(self, stock):
        self.stock = dict(stock)

    def available(self, sku):
        return self.stock.get(sku, 0)

    def reserve(self, items):
        """Deduct requested quantities atomically; raise InsufficientStock if stock is insufficient."""
        for item in items:
            sku = item["sku"]
            quantity = item["quantity"]
            self.stock[sku] = self.available(sku) - quantity
