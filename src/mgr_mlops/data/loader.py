"""Read the gold ML table from the DuckDB warehouse (read-only)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

QUARTER_COLUMN = "transaction_quarter"


def load_gold(
    warehouse: Path,
    table: str,
    columns: Sequence[str],
    start_quarter: str,
    end_quarter: str,
    sample_fraction: float | None = None,
) -> pd.DataFrame:
    """Load selected columns of the gold table for an inclusive quarter range.

    Parameters
    ----------
    warehouse
        Path to the DuckDB file.
    table
        Fully qualified table name, e.g. ``gold.gold_ml_transactions``.
    columns
        Columns to read; ``transaction_quarter`` is always added.
    start_quarter, end_quarter
        Inclusive quarter range (``YYYYQn``).
    sample_fraction
        Optional deterministic sample (hash of ``transaction_id``), identical across runs.

    Returns
    -------
    pandas.DataFrame
        Rows ordered by quarter.
    """
    import duckdb  # local import keeps the rest of the package importable without duckdb

    cols = list(dict.fromkeys([QUARTER_COLUMN, *columns]))
    select = ", ".join(f'"{c}"' for c in cols)
    sql = f"select {select} from {table} where {QUARTER_COLUMN} between ? and ?"
    params: list[object] = [start_quarter, end_quarter]
    if sample_fraction is not None and sample_fraction < 1:
        sql += " and hash(transaction_id) % 10000 < ?"
        params.append(int(round(sample_fraction * 10000)))
    sql += f" order by {QUARTER_COLUMN}"

    with duckdb.connect(str(warehouse), read_only=True) as con:
        return con.execute(sql, params).df()
