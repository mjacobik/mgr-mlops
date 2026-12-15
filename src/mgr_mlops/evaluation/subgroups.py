"""Per-quarter scores split by a boolean flag (e.g. whether a transaction has a linked EPC)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def evaluate_by_flag(
    predict: Callable[[pd.DataFrame], np.ndarray],
    x: pd.DataFrame,
    y: pd.Series,
    quarter: pd.Series,
    flag: pd.Series,
    quarters: Sequence[str],
    n_classes: int,
    flag_name: str = "flag",
) -> pd.DataFrame:
    """Macro F1 per quarter for all rows, rows with the flag and rows without it.

    Returns
    -------
    pandas.DataFrame
        One row per quarter: ``n``, ``<flag_name>_share``, ``macro_f1_all``,
        ``macro_f1_with_<flag_name>``, ``macro_f1_without_<flag_name>`` and the subgroup sizes.
        A subgroup with no rows in a quarter gets NaN, not 0.
    """
    labels = list(range(n_classes))
    y_true = y.to_numpy()
    y_pred = np.asarray(predict(x))
    q = quarter.to_numpy()
    f = flag.astype(bool).to_numpy()

    def macro(mask: np.ndarray) -> float:
        if not mask.any():
            return float("nan")
        return float(
            f1_score(y_true[mask], y_pred[mask], labels=labels, average="macro", zero_division=0)
        )

    rows = []
    for quarter_label in quarters:
        in_q = q == quarter_label
        if not in_q.any():
            raise ValueError(f"No rows for quarter {quarter_label}")
        rows.append(
            {
                "quarter": quarter_label,
                "n": int(in_q.sum()),
                f"{flag_name}_share": float(f[in_q].mean()),
                "macro_f1_all": macro(in_q),
                f"macro_f1_with_{flag_name}": macro(in_q & f),
                f"macro_f1_without_{flag_name}": macro(in_q & ~f),
                f"n_with_{flag_name}": int((in_q & f).sum()),
                f"n_without_{flag_name}": int((in_q & ~f).sum()),
            }
        )
    return pd.DataFrame(rows)
