import numpy as np
import pandas as pd

from mgr_mlops.modeling.preprocessing import FeatureEncoder


def test_categories_come_from_training_only() -> None:
    train = pd.DataFrame({"c": ["A", "B", "A"], "x": [1.0, 2.0, 3.0]})
    future = pd.DataFrame({"c": ["A", "NEW"], "x": [1.0, 2.0]})
    enc = FeatureEncoder(["c"], ["x"]).fit(train)
    out = enc.transform(future)
    assert list(out["c"].cat.categories) == ["A", "B"]
    assert pd.isna(out["c"].iloc[1])  # unseen level -> missing, not a new category


def test_numeric_and_nullable_boolean_become_float32_with_nan() -> None:
    df = pd.DataFrame({"b": pd.array([True, None, False], dtype="boolean"), "x": [1, None, 3]})
    out = FeatureEncoder([], ["b", "x"]).fit(df).transform(df)
    assert out.dtypes.tolist() == [np.float32, np.float32]
    assert np.isnan(out["b"].iloc[1]) and out["b"].iloc[0] == 1.0


def test_column_order_is_fixed() -> None:
    df = pd.DataFrame({"x": [1.0], "c": ["A"], "y": [2.0]})
    enc = FeatureEncoder(["c"], ["y", "x"]).fit(df)
    assert list(enc.transform(df).columns) == ["c", "y", "x"]
