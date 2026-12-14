from django import template

register = template.Library()


@register.filter
def pct(value, digits=1):
    """0.8361 -> '83.6%'"""
    try:
        return f"{float(value) * 100:.{int(digits)}f}%"
    except (TypeError, ValueError):
        return "–"


@register.filter
def times100(value):
    try:
        return round(float(value) * 100, 1)
    except (TypeError, ValueError):
        return 0


@register.filter
def initials(name):
    parts = str(name).split()
    if not parts:
        return "?"
    return (parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")).upper()
