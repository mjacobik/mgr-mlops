"""Feature contract: columns that must never enter the model matrix (AGENTS.md §6)."""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable

#: Exact names or glob patterns. Grouped by the reason they are forbidden.
FORBIDDEN_FEATURES: dict[str, tuple[str, ...]] = {
    "target_leakage": ("price", "priceper", "price_*", "*_price", "price_segment", "*mart_*"),
    "temporal_leakage": (
        "transaction_date",
        "date_*",
        "*_date",
        "year",
        "quarter",
        "transaction_quarter",
        "ruc21*",
        "oac21*",
        "*lsoa21*",
        "imd25*",
        "inspectiondate",
        "lodgementdate",
    ),
    "identifiers": (
        "transaction_id",
        "*postcode*",
        "paon",
        "saon",
        "street",
        "locality",
        "town_city",
        "district",
        "county",
        "lsoa11cd",
        "lad*cd",
        "lad_code",
        "ctry_code",
        "epc_lmk_key",
        "epc_match_class",
        "*_key",
    ),
}


def forbidden_matches(columns: Iterable[str]) -> dict[str, str]:
    """Return ``{column: reason}`` for every column that matches a forbidden pattern."""
    hits: dict[str, str] = {}
    for col in columns:
        for reason, patterns in FORBIDDEN_FEATURES.items():
            if any(fnmatch.fnmatchcase(col.lower(), p) for p in patterns):
                hits[col] = reason
                break
    return hits


def assert_no_forbidden_features(columns: Iterable[str]) -> None:
    """Raise ``ValueError`` if any column is on the forbidden list."""
    hits = forbidden_matches(columns)
    if hits:
        raise ValueError(f"Forbidden feature columns: {hits}")
