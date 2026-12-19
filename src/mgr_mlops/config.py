"""Single entry point for loading and validating experiment configs (AGENTS.md §7)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mgr_mlops.data.quarters import quarter_range, shift, validate_quarter
from mgr_mlops.features import assert_no_forbidden_features


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(_Strict):
    warehouse: Path
    mlruns: Path
    gold_table: str
    tuned_params_dir: Path = Path("configs/tuned")


class Periods(_Strict):
    """Study periods. ``tune_train_end`` splits the baseline into tuning-train / validation."""

    base_start: str
    tune_train_end: str
    base_end: str
    eval_start: str
    eval_end: str

    @field_validator("*")
    @classmethod
    def _quarter_format(cls, v: str) -> str:
        return validate_quarter(v)

    @model_validator(mode="after")
    def _ordered(self) -> Periods:
        seq = [self.base_start, self.tune_train_end, self.base_end, self.eval_start, self.eval_end]
        if seq != sorted(seq) or self.tune_train_end == self.base_end:
            raise ValueError(f"Periods must be ordered with tune_train_end < base_end: {seq}")
        if self.base_end >= self.eval_start:
            raise ValueError("base_end must precede eval_start")
        return self


class Target(_Strict):
    column: str
    n_classes: int = Field(ge=2)
    class_names: list[str]

    @model_validator(mode="after")
    def _names_match(self) -> Target:
        if len(self.class_names) != self.n_classes:
            raise ValueError("len(class_names) must equal n_classes")
        return self


class ModelCfg(_Strict):
    type: Literal["xgboost", "lightgbm"]
    #: Fixed parameters applied to every fit (tuned parameters override nothing here).
    params: dict[str, Any] = Field(default_factory=dict)


class ParamRange(_Strict):
    """Search range for one hyperparameter (uniform or log-uniform, float or int)."""

    low: float
    high: float
    log: bool = False
    integer: bool = False

    @model_validator(mode="after")
    def _valid(self) -> ParamRange:
        if self.low >= self.high:
            raise ValueError("low must be < high")
        if self.log and self.low <= 0:
            raise ValueError("log-uniform ranges need low > 0")
        if self.integer and (
            self.low != math.floor(self.low) or self.high != math.floor(self.high)
        ):
            raise ValueError("integer ranges need integer bounds")
        return self


class Tuning(_Strict):
    """Random search on tune-train vs validation quarters; result is frozen (decisions.md)."""

    n_trials: int = Field(ge=1)
    sample_fraction: float = Field(gt=0, le=1)
    max_estimators: int = Field(ge=1)
    early_stopping_rounds: int = Field(ge=1)
    #: One search space per model type (parameter names differ between libraries).
    search_space: dict[Literal["xgboost", "lightgbm"], dict[str, ParamRange]]


class Strategy(_Strict):
    name: Literal["static", "periodic", "drift_triggered"]
    window_type: Literal["sliding", "expanding"]
    window_size_quarters: int = Field(ge=1)


class Drift(_Strict):
    stattest: Literal["ks", "wasserstein", "psi"]
    stattest_threshold: float = Field(gt=0)
    cat_stattest: str
    drift_share: float = Field(gt=0, le=1)


class Evaluation(_Strict):
    tolerance: float = Field(ge=0, lt=1)


class Features(_Strict):
    categorical: list[str]
    numerical: list[str]
    use_epc: bool = True
    epc_numerical: list[str] = Field(default_factory=list)

    @property
    def all(self) -> list[str]:
        """All model input columns (categorical first), honouring ``use_epc``."""
        epc = self.epc_numerical if self.use_epc else []
        return [*self.categorical, *self.numerical, *epc]

    @property
    def active_numerical(self) -> list[str]:
        """Numerical columns honouring ``use_epc``."""
        return [*self.numerical, *(self.epc_numerical if self.use_epc else [])]

    @model_validator(mode="after")
    def _no_leaky_features(self) -> Features:
        assert_no_forbidden_features([*self.categorical, *self.numerical, *self.epc_numerical])
        return self


class ExperimentConfig(_Strict):
    """Validated experiment configuration."""

    experiment_name: str
    run_name: str | None = None
    random_state: int = 42
    sample_fraction: float | None = Field(default=None, gt=0, le=1)
    paths: Paths
    periods: Periods
    target: Target
    model: ModelCfg
    tuning: Tuning
    strategy: Strategy
    drift: Drift
    evaluation: Evaluation
    features: Features

    @model_validator(mode="after")
    def _search_space_for_model(self) -> ExperimentConfig:
        if self.model.type not in self.tuning.search_space:
            raise ValueError(f"tuning.search_space has no entry for model '{self.model.type}'")
        return self

    @property
    def f1_ref_quarters(self) -> list[str]:
        """Validation quarters (after ``tune_train_end`` up to ``base_end``) defining f1_ref."""
        return quarter_range(shift(self.periods.tune_train_end, 1), self.periods.base_end)

    @property
    def variant(self) -> str:
        """Short label of the feature variant, e.g. ``xgboost_epc``."""
        return f"{self.model.type}_{'epc' if self.features.use_epc else 'no_epc'}"

    def config_hash(self) -> str:
        """Return a short, stable hash of the resolved config (logged to MLflow)."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_raw(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _deep_merge(_load_raw(path.parent / parent), raw)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML config (resolving ``extends``) and validate it.

    Parameters
    ----------
    path
        Path to a YAML file in ``configs/``.

    Returns
    -------
    ExperimentConfig
        Validated configuration object.
    """
    return ExperimentConfig.model_validate(_load_raw(Path(path)))
