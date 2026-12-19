"""Random-search hyperparameter tuning on a fixed train/validation split.

Run once on the baseline period; the result is frozen and reused (docs/decisions.md).
Note: the validation quarters are used both for early stopping and for model selection,
so the resulting ``f1_ref`` is slightly optimistic (documented limitation).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from mgr_mlops.config import ModelCfg, ParamRange, Tuning
from mgr_mlops.modeling.models import build_estimator, fit_estimator


def sample_params(space: dict[str, ParamRange], rng: np.random.Generator) -> dict[str, Any]:
    """Draw one parameter set from ``space`` (uniform or log-uniform, optionally integer)."""
    params: dict[str, Any] = {}
    for name, r in sorted(space.items()):
        if r.log:
            value = math.exp(rng.uniform(math.log(r.low), math.log(r.high)))
        else:
            value = rng.uniform(r.low, r.high)
        params[name] = int(round(value)) if r.integer else float(value)
    return params


@dataclass
class TuningResult:
    """Best parameters (including ``n_estimators``) and the trial history."""

    best_params: dict[str, Any]
    best_score: float
    trials: list[dict[str, Any]] = field(default_factory=list)

    def to_yaml(self, path: Path, metadata: dict[str, Any]) -> None:
        """Persist the frozen parameters with provenance metadata."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "params": self.best_params,
            "validation_macro_f1": float(self.best_score),
            "metadata": metadata,
        }
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def load_tuned_params(path: Path) -> dict[str, Any]:
    """Read frozen parameters written by :meth:`TuningResult.to_yaml`."""
    return dict(yaml.safe_load(path.read_text(encoding="utf-8"))["params"])


def random_search(
    model: ModelCfg,
    tuning: Tuning,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
    random_state: int,
    on_trial: Callable[[int, dict[str, Any], float], None] | None = None,
) -> TuningResult:
    """Evaluate ``tuning.n_trials`` random parameter sets by validation Macro F1."""
    rng = np.random.default_rng(random_state)
    trials: list[dict[str, Any]] = []
    best: tuple[float, dict[str, Any]] = (-1.0, {})
    for i in range(tuning.n_trials):
        sampled = sample_params(tuning.search_space[model.type], rng)
        params = {**model.params, **sampled, "n_estimators": tuning.max_estimators}
        est = build_estimator(model.type, params, random_state)
        n_used = fit_estimator(
            est, model.type, x_train, y_train, x_valid, y_valid, tuning.early_stopping_rounds
        )
        score = float(f1_score(y_valid, est.predict(x_valid), average="macro"))
        final = {**model.params, **sampled, "n_estimators": n_used}
        trials.append({"trial": i, "macro_f1": score, **final})
        if on_trial is not None:
            on_trial(i, final, score)
        if score > best[0]:
            best = (score, final)
    return TuningResult(best_params=best[1], best_score=best[0], trials=trials)
