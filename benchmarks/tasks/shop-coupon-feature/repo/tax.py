def apply_tax(amount_cents, rate):
    """Apply a tax rate (e.g. 0.1 for 10%) and return integer cents."""
    return int(round(amount_cents * (1 + rate)))
