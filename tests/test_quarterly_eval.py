import numpy as np
import pandas as pd
import pytest

from mgr_mlops.evaluation.quarterly import evaluate_by_quarter


def test_perfect_and_constant_predictors() -> None:
    y = pd.Series([0, 1, 2, 0, 1, 2])
    q = pd.Series(["2020Q1"] * 3 + ["2020Q2"] * 3)
    x = pd.DataFrame({"truth": y})
    perfect = evaluate_by_quarter(lambda d: d["truth"].to_numpy(), x, y, q, ["2020Q1", "2020Q2"], 3)
    assert perfect["macro_f1"].tolist() == [1.0, 1.0]
    constant = evaluate_by_quarter(lambda d: np.zeros(len(d)), x, y, q, ["2020Q1"], 3)
    assert constant.loc[0, "macro_f1"] == pytest.approx(1 / 6)  # F1 0.5 for class 0, 0 otherwise
    assert constant.loc[0, "pred_share_0"] == 1.0


def test_missing_quarter_raises() -> None:
    y = pd.Series([0])
    with pytest.raises(ValueError):
        evaluate_by_quarter(
            lambda d: [0], pd.DataFrame({"a": [1]}), y, pd.Series(["2020Q1"]), ["2020Q2"], 3
        )
