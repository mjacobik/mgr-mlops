"""Single entry point for loading and validating experiment configs (AGENTS.md §7)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from mgr_mlops.features import assert_no_forbidden_features


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Paths(_Strict):
    warehouse: Path
    mlruns: Path
    gold_table: str


class Periods(_Strict):
    base_start: str
    base_end: str
    eval_start: str
    eval_end: str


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
    params: dict[str, Any] = Field(default_factory=dict)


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
    f1_ref_quarters: list[str]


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

    @model_validator(mode="after")
    def _no_leaky_features(self) -> Features:
        assert_no_forbidden_features([*self.categorical, *self.numerical, *self.epc_numerical])
        return self


class ExperimentConfig(_Strict):
    """Validated experiment configuration."""

    experiment_name: str
    random_state: int = 42
    sample_fraction: float | None = Field(default=None, gt=0, le=1)
    paths: Paths
    periods: Periods
    target: Target
    model: ModelCfg
    strategy: Strategy
    drift: Drift
    evaluation: Evaluation
    features: Features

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
