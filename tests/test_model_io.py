"""Saved models load back and predict the same labels (needs the model libraries)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mgr_mlops.modeling.models import build_estimator, fit_estimator, load_estimator, save_estimator


@pytest.mark.parametrize("model_type", ["xgboost", "lightgbm"])
def test_save_load_roundtrip(tmp_path: Path, model_type: str) -> None:
    pytest.importorskip(model_type)
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"c": pd.Categorical(rng.choice(["A", "B"], 300)), "v": rng.normal(size=300)})
    y = pd.Series((x["v"] > 0).astype(int) + (x["c"] == "A").astype(int))
    est = build_estimator(model_type, {"n_estimators": 20}, random_state=0)
    fit_estimator(est, model_type, x, y)
    path = save_estimator(est, model_type, tmp_path)
    loaded = load_estimator(model_type, path)
    np.testing.assert_array_equal(np.asarray(loaded.predict(x)), np.asarray(est.predict(x)))
