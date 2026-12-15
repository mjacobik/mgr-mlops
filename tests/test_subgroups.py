import math

import numpy as np
import pandas as pd
import pytest

from mgr_mlops.evaluation.subgroups import evaluate_by_flag
from mgr_mlops.modeling.preprocessing import FeatureEncoder


def test_scores_are_split_by_flag() -> None:
    y = pd.Series([0, 1, 2, 0, 1, 2])
    flag = pd.Series([True, True, True, False, False, False])
    q = pd.Series(["2023Q1"] * 6)
    pred = np.array([0, 1, 2, 2, 2, 2])  # perfect on flagged rows, poor on the rest
    out = evaluate_by_flag(
        lambda _: pred, pd.DataFrame({"a": range(6)}), y, q, flag, ["2023Q1"], 3, "epc"
    )
    row = out.iloc[0]
    assert row["epc_share"] == 0.5
    assert row["macro_f1_with_epc"] == 1.0
    assert row["macro_f1_without_epc"] < row["macro_f1_all"] < 1.0
    assert row["n_with_epc"] == 3 and row["n_without_epc"] == 3


def test_empty_subgroup_is_nan_not_zero() -> None:
    y = pd.Series([0, 1])
    out = evaluate_by_flag(
        lambda d: np.array([0, 1]),
        pd.DataFrame({"a": [1, 2]}),
        y,
        pd.Series(["2023Q1", "2023Q1"]),
        pd.Series([True, True]),
        ["2023Q1"],
        3,
        "epc",
    )
    assert math.isnan(out.iloc[0]["macro_f1_without_epc"])


def test_missing_quarter_raises() -> None:
    with pytest.raises(ValueError):
        evaluate_by_flag(
            lambda d: np.array([0]),
            pd.DataFrame({"a": [1]}),
            pd.Series([0]),
            pd.Series(["2023Q1"]),
            pd.Series([True]),
            ["2023Q2"],
            3,
        )


def test_encoder_json_roundtrip() -> None:
    df = pd.DataFrame({"c": ["A", "B"], "x": [1.0, 2.0], "y": [3.0, 4.0]})
    enc = FeatureEncoder(["c"], ["x", "y"]).fit(df)
    back = FeatureEncoder.from_json(enc.to_json())
    assert back.columns == enc.columns and back.categories == enc.categories
    pd.testing.assert_frame_equal(back.transform(df), enc.transform(df))
