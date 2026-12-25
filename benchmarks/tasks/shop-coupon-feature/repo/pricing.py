def format_price(cents):
    return f"${cents / 100:.2f}"


def apply_discount(amount_cents, percent):
    """Apply a percentage discount and return integer cents."""
    return int(round(amount_cents * (1 - percent / 100)))
