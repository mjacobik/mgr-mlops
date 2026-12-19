"""Model factory hiding the API differences between XGBoost and LightGBM."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pandas as pd

ModelType = Literal["xgboost", "lightgbm"]


def build_estimator(model_type: ModelType, params: dict[str, Any], random_state: int) -> Any:
    """Create an unfitted multi-class classifier with native categorical support."""
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        defaults: dict[str, Any] = {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "tree_method": "hist",
            "enable_categorical": True,
            "n_jobs": -1,
        }
        return XGBClassifier(**{**defaults, **params}, random_state=random_state)
    if model_type == "lightgbm":
        from lightgbm import LGBMClassifier

        # subsample_freq=1: without it LightGBM silently ignores `subsample` (bagging off).
        defaults = {"objective": "multiclass", "n_jobs": -1, "verbose": -1, "subsample_freq": 1}
        return LGBMClassifier(**{**defaults, **params}, random_state=random_state)
    raise ValueError(f"Unknown model type: {model_type}")


def fit_estimator(
    estimator: Any,
    model_type: ModelType,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame | None = None,
    y_valid: pd.Series | None = None,
    early_stopping_rounds: int | None = None,
) -> int:
    """Fit ``estimator``; with a validation set, use early stopping.

    Returns
    -------
    int
        Number of boosting rounds actually used (best iteration + 1 with early stopping).
    """
    use_es = x_valid is not None and early_stopping_rounds is not None
    if model_type == "xgboost":
        if use_es:
            estimator.set_params(early_stopping_rounds=early_stopping_rounds)
            estimator.fit(x_train, y_train, eval_set=[(x_valid, y_valid)], verbose=False)
            return int(estimator.best_iteration) + 1
        estimator.fit(x_train, y_train, verbose=False)
        return int(estimator.get_params()["n_estimators"])
    if model_type == "lightgbm":
        import lightgbm

        if use_es:
            estimator.fit(
                x_train,
                y_train,
                eval_set=[(x_valid, y_valid)],
                callbacks=[lightgbm.early_stopping(early_stopping_rounds, verbose=False)],
            )
            return int(estimator.best_iteration_)
        estimator.fit(x_train, y_train)
        return int(estimator.get_params()["n_estimators"])
    raise ValueError(f"Unknown model type: {model_type}")


def save_estimator(estimator: Any, model_type: ModelType, directory: Path) -> Path:
    """Save a fitted model in the library's native format and return the file path."""
    directory.mkdir(parents=True, exist_ok=True)
    if model_type == "xgboost":
        path = directory / "model.json"
        estimator.save_model(path)
    else:
        path = directory / "model.txt"
        estimator.booster_.save_model(str(path))
    return path


class _BoosterClassifier:
    """Wraps a raw LightGBM booster so that ``predict`` returns class labels."""

    def __init__(self, booster: Any) -> None:
        self.booster = booster

    def predict(self, x: pd.DataFrame) -> Any:
        return self.booster.predict(x).argmax(axis=1)


def load_estimator(model_type: ModelType, path: Path) -> Any:
    """Load a model saved by :func:`save_estimator`; the result has ``predict(x)``."""
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        est = XGBClassifier(enable_categorical=True)
        est.load_model(path)
        return est
    if model_type == "lightgbm":
        import lightgbm

        return _BoosterClassifier(lightgbm.Booster(model_file=str(path)))
    raise ValueError(f"Unknown model type: {model_type}")
