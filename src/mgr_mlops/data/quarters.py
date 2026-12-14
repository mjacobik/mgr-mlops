"""Calendar-quarter helpers. Quarters are strings like ``"2019Q4"`` (sortable as text)."""

from __future__ import annotations

import re

_QUARTER = re.compile(r"^(\d{4})Q([1-4])$")


def validate_quarter(q: str) -> str:
    """Return ``q`` unchanged if it is a valid ``YYYYQn`` string, else raise ``ValueError``."""
    if not isinstance(q, str) or not _QUARTER.match(q):
        raise ValueError(f"Invalid quarter {q!r}; expected format 'YYYYQn'")
    return q


def to_index(q: str) -> int:
    """Map a quarter to a consecutive integer (``year * 4 + quarter - 1``)."""
    m = _QUARTER.match(validate_quarter(q))
    assert m is not None
    return int(m.group(1)) * 4 + int(m.group(2)) - 1


def from_index(i: int) -> str:
    """Inverse of :func:`to_index`."""
    return f"{i // 4}Q{i % 4 + 1}"


def shift(q: str, k: int) -> str:
    """Return the quarter ``k`` steps after ``q`` (negative ``k`` goes back)."""
    return from_index(to_index(q) + k)


def quarter_range(start: str, end: str) -> list[str]:
    """Inclusive list of quarters from ``start`` to ``end``."""
    a, b = to_index(start), to_index(end)
    if a > b:
        raise ValueError(f"start {start} is after end {end}")
    return [from_index(i) for i in range(a, b + 1)]
