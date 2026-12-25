def format_amount(value):
    return f"{value:.2f}"


def apply_discount(amount, percent):
    """Return amount after percent discount."""
    return amount * (1 - percent / 100)
