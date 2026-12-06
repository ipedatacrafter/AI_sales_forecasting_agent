"""Small helpers for turning raw Excel cell values into clean Python values.

Excel files are messy: codes arrive as int, float (406921.0), text ("406921 "),
or blank. These helpers convert them deterministically and *say* when they can't.
"""

from __future__ import annotations

import math
from typing import Any


def is_blank(value: Any) -> bool:
    """True for None, NaN and whitespace-only strings."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


def parse_code(value: Any) -> int | None:
    """Parse a material code into an int.

    Returns None for blank cells. Raises ValueError for values that are present
    but are not a whole number (e.g. "ABC", 406921.5), so callers can report them.
    """
    if is_blank(value):
        return None
    if isinstance(value, bool):  # bool is a subclass of int; never a valid code
        raise ValueError(f"not a material code: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ValueError(f"material code is not a whole number: {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
        raise ValueError(f"material code is not numeric: {value!r}")
    raise ValueError(f"unsupported material code type {type(value).__name__}: {value!r}")


def parse_quantity(value: Any) -> float | None:
    """Parse a quantity into a float. None for blank; ValueError if not numeric."""
    if is_blank(value):
        return None
    if isinstance(value, bool):
        raise ValueError(f"not a quantity: {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError as exc:
            raise ValueError(f"quantity is not numeric: {value!r}") from exc
    raise ValueError(f"unsupported quantity type {type(value).__name__}: {value!r}")


def parse_text(value: Any) -> str | None:
    """Strip text; None for blank."""
    if is_blank(value):
        return None
    return str(value).strip()
