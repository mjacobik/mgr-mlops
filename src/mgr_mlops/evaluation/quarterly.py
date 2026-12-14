"""Quarter-by-quarter evaluation (the per-step metrics of the walk-forward protocol)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def evaluate_by_quarter(
    predict: Callable[[pd.DataFrame], np.ndarray],
    x: pd.DataFrame,
    y: pd.Series,
    quarter: pd.Series,
    quarters: Sequence[str],
    n_classes: int,
) -> pd.DataFrame:
    """Score ``predict`` separately on each quarter in ``quarters``.

    Returns
    -------
    pandas.DataFrame
        One row per quarter with ``n``, ``macro_f1``, ``accuracy``, per-class F1
        (``f1_class_k``) and true / predicted class shares.
    """
    labels = list(range(n_classes))
    rows = []
    for q in quarters:
        mask = (quarter == q).to_numpy()
        if not mask.any():
            raise ValueError(f"No rows for quarter {q}")
        y_true = y[mask].to_numpy()
        y_pred = np.asarray(predict(x[mask]))
        per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
        row: dict[str, object] = {
            "quarter": q,
            "n": int(mask.sum()),
            "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
            "accuracy": float(accuracy_score(y_true, y_pred)),
        }
        for k in labels:
            row[f"f1_class_{k}"] = float(per_class[k])
            row[f"true_share_{k}"] = float(np.mean(y_true == k))
            row[f"pred_share_{k}"] = float(np.mean(y_pred == k))
        rows.append(row)
    return pd.DataFrame(rows)
