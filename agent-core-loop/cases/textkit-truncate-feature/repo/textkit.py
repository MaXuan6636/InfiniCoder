"""Small text utilities for the demo repository."""


def slugify(text):
    """Lowercase and replace whitespace with hyphens."""
    return "-".join(text.lower().split())


def word_count(text):
    """Return the number of whitespace-separated words."""
    return len(text.split())
