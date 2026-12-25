from pricing import apply_discount, format_price
from tax import apply_tax


def order_total(items, discount_percent, tax_rate):
    subtotal = sum(item["price_cents"] * item["quantity"] for item in items)
    discounted = apply_discount(subtotal, discount_percent)
    return apply_tax(discounted, tax_rate)
