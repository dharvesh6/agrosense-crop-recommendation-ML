"""Custom template filters for clean numeric display across UI tables."""

from __future__ import annotations

import math

from django import template

register = template.Library()


@register.filter
def fmt_num(value: object, decimals: int = 1) -> str:
    """Format numeric sensor readings cleanly while preserving missing/invalid labels."""
    if value is None:
        return "imputed"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(num):
        return "imputed"
    if decimals == 0 or (decimals == 1 and num.is_integer()):
        return f"{int(num)}" if num.is_integer() else f"{num:.1f}"
    return f"{num:.{int(decimals)}f}"
